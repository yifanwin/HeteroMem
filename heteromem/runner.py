"""Run one shared native session per case, without loading reference actions."""
import argparse
import json
import random
from collections import deque
from dataclasses import asdict
from pathlib import Path

import yaml

from .agents import agenda, late_targets, prompt
from .environment import ROLES, Room
from .memory import Notebook
from .model import ChatPolicy, Policy, VllmPolicy
from .scheduler import Router, rotate
from .setup_bench import ROOT, REV
from .v3.episode import Episode as AutonomousEpisode
from .v4.communication import VARIANTS
from .v4.episode import Episode as TaskEpisode
from .v4.frontier import VERSION as FRONTIER_VERSION
from .v4.metrics import local_prices

GROUPS = ("small", "large", "mixed", "recent", "periodic")


class Episode:
    def __init__(self, room, cfg, group, policies, seed):
        self.room, self.cfg = room, cfg
        self.book = Notebook(room.public, simple=group == "recent")
        self.router = Router(cfg, periodic=group == "periodic")
        self.actor = policies["large" if group == "large" else "small"]
        self.expert = policies["small" if group == "small" else "large"]
        self.calls, self.decisions = [], []
        self.rng = random.Random(seed)
        self.previous = "C"
        self.queue = deque()
        self.done, self.deferred = set(), {}
        self.refresh, self.reopened = {}, []
        self.initial = {r: dict(v) for r, v in room.visible.items()}

    def scan(self):
        # Each role can only discover its own visible entities. A hint licenses a rescan.
        start = (ROLES.index(self.previous) + 1) % 3
        for role in ROLES[start:] + ROLES[:start]:
            for node in sorted(self.room.visible[role]):
                if node not in self.book.interfaces:
                    return role, node, "investigate", {}

    def decide(self, task):
        self.rng.shuffle(task.options)
        text, refs = prompt(self.book, task, self.room.goal)
        vote = self.actor.choose(text, len(task.options) + 1)
        self.calls.append(dict(vote, role=task.role, review=False))
        route = self.router.route(task, vote, refs, len(self.calls), len(self.book.events))
        choice = vote["index"]
        d = dict(role=task.role, node=task.node, after=len(self.book.events), options=task.options,
                 retrieved=refs, actor_call=len(self.calls), **route)
        if route["review"]:
            raw, _ = prompt(self.book, task, self.room.goal, expert=True)
            advice = self.expert.choose(raw, len(task.options) + 1)
            self.calls.append(dict(advice, role="expert", review=True))
            d["expert_call"] = len(self.calls)
            choice = advice["index"]
        d["choice"] = choice
        self.decisions.append(d)
        self.refresh.pop(task.node, None)
        if choice == len(task.options):
            self.deferred[task.node] = self.deferred.get(task.node, 0) + 1
            self.router.stalled += 1
            return None
        return task.role, task.node, task.op, task.options[choice]

    def execute(self, role, node, op, refs):
        self.previous = role
        args = self.book.expand(node, refs)
        result = self.room.act(role, node, op, args)
        event = self.book.record(role, node, op, refs, args, result)
        if result.get("is_win"):
            return "win"
        if event["error"]:
            self.router.stalled += 1
            if op == "submit_answer":
                self.done.discard(node)
            if self.router.stalled >= 2:
                self.reopen()
            return
        self.router.stalled = 0
        if op in ("tool_call", "use_item"):
            self.done.add(node)
        if event["published"]:
            self.deferred.clear()
            if self.cfg.get("refresh") and not self.book.simple:
                for target, new_refs in late_targets(self.book, self.done, event).items():
                    self.done.remove(target)
                    self.refresh[target] = new_refs
                    self.reopened.append(dict(event=event["id"], target=target, refs=new_refs))
            if node == self.room.goal:
                self.queue.appendleft((role, node, "submit_answer", {"answer": event["published"][0]}))
        if result.get("investigate_hints"):
            self.queue.append((role, node, "investigate", {}))
        # Public terminal protocol: probe each additional output mode using accepted inputs.
        if node.startswith("terminal_") and len(refs) == 2 and op == "tool_call":
            keys = ["slot_a", "slot_b"] if "slot_a" in refs else ["num1"]
            for key in keys:
                self.queue.append((role, node, op, {key: refs[key]}))

    def reopen(self):
        # A failed downstream action can justify another attempt, never an automatic retraction.
        for attempt in reversed(self.book.events):
            if attempt["error"]:
                for ref in attempt["refs"].values():
                    source = self.book.facts[ref].node
                    if source in self.done and any(
                        self.book.notes[k].state in {"pending", "conflicted"}
                        for k in self.book.lineage.get(ref, ())
                    ):
                        self.done.remove(source)
                        return

    def play(self):
        while len(self.book.events) < self.cfg["max_steps"]:
            action = self.queue.popleft() if self.queue else self.scan()
            if not action:
                if len(self.calls) >= self.cfg["max_calls"]:
                    return "call_limit"
                tasks = [task for task in agenda(self.book, self.cfg, self.done, self.deferred, self.refresh)
                         if self.deferred.get(task.node, 0) < 2]
                if not tasks:
                    return "blocked"
                action = self.decide(rotate(tasks, self.previous))
                if not action:
                    continue
            if self.execute(*action) == "win":
                return "win"
        return "step_limit"

    def trace(self, case, group, seed):
        stop = self.play()
        return dict(case=case, group=group, seed=seed, config=self.cfg, upstream=REV,
                    initial=self.initial, goal=self.room.goal, public=self.room.public,
                    intro=self.room.intro, events=self.book.events, calls=self.calls,
                    decisions=self.decisions, notes={k: asdict(v) for k, v in self.book.notes.items()},
                    reopened=self.reopened, stop=stop)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS[:3]))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--profile", choices=("main", "refresh", "grounded", "v2", "v3", "v4"), default="main")
    parser.add_argument("--suite", choices=("v4b",), help="Use the revised 12 rooms with --profile v4")
    parser.add_argument("--variant", choices=("a", "b", "c", "d", "v32", "v33", "demand", "frontier", *VARIANTS),
                        help="V3 variants or V4B communication, demand or frontier")
    parser.add_argument("--shard", nargs=2, type=int, metavar=("INDEX","COUNT"),
                        help="Run a zero-based slice of the fixed job list")
    parser.add_argument("--paired", action="store_true", help="Zip --cases and --seeds instead of crossing them")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="List pending jobs without loading either model")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--gpu-memory-utilization", type=float)
    args = parser.parse_args()
    autonomous = args.profile in ("v3", "v4")
    if args.variant == "frontier" and set(args.groups) - {"small", "mixed", "large"}:
        parser.error("frontier supports small, mixed and large")
    if args.variant in ("demand", "frontier", *VARIANTS):
        if args.suite != "v4b":
            parser.error("this variant requires --profile v4 --suite v4b")
    elif args.variant and args.profile != "v3":
        parser.error("--variant requires --profile v3")
    if args.shard and not 0 <= args.shard[0] < args.shard[1]:
        parser.error("--shard needs 0 <= INDEX < COUNT")
    if args.paired and (not args.cases or len(args.cases) != len(args.seeds)):
        parser.error("--paired needs one seed per case")
    config = args.config or ROOT / "configs" / (f"{args.profile}.yaml" if autonomous else "experiment.yaml")
    cfg = yaml.safe_load(config.read_text())
    if autonomous:
        cfg["profile"] = args.profile
        if args.variant:
            cfg["variant"] = args.variant
        if args.variant == "frontier":
            cfg["frontier_version"] = FRONTIER_VERSION
        if args.variant in VARIANTS:
            cfg["communication_version"] = 3
        if args.variant in ("v32", "v33"):
            cfg["answer_hint"] = True
    elif args.profile != "main":
        cfg.update(refresh=True, grounded=args.profile in ("grounded", "v2"))
    if args.profile == "v2":
        cfg.update(reserve_reviews=2, reserve_until=30)
    transfer = args.cases == ["transfer"]
    if args.suite:
        if args.profile != "v4" or transfer:
            parser.error("--suite v4b requires the V4 course runner")
        cfg["suite"] = args.suite
    base = ROOT / "outputs"
    if cfg.get("large_base_url"):
        base /= "qwen4-deepseek"
    name = Path("v3.1") / args.variant if args.variant else Path(args.suite or args.profile)
    if args.variant in ("demand", "frontier", *VARIANTS):
        suffix = f"-v{FRONTIER_VERSION}" if args.variant == "frontier" else ""
        name = Path("v4b-" + args.variant + suffix)
    elif args.variant in ("v32", "v33"):
        name = Path("v3." + args.variant[-1])
    folder = args.out or (base / "transfer" if transfer else base) / name
    manifest = "transfer" if transfer else "zones"
    zones = json.loads((ROOT / f"cases/{manifest}.json").read_text())
    if args.profile == "v4" and not transfer:
        course = json.loads((ROOT / "cases" / ((args.suite or "v4")+".json")).read_text())
        cases = args.cases or list(course)
        if any(c not in course for c in cases):
            if args.suite or not all(c in zones for c in cases):
                parser.error("Use one suite per run: V4 course, V3 development or transfer")
            folder = args.out or base / "v4-dev"
        else:
            zones = course
    else:
        cases = list(zones) if transfer else args.cases or list(zones)[1:]
    jobs = []
    for i, seed in enumerate(args.seeds):
        for j, case in enumerate([cases[i]] if args.paired else cases):
            index = i if args.paired else i * len(cases) + j
            if args.shard and index % args.shard[1] != args.shard[0]:
                continue
            for group in args.groups:
                path = folder / group / case / str(seed) / "trace.json"
                if path.exists():
                    saved = json.loads(path.read_text())["config"]
                    if args.profile == "v4":
                        saved.update({k: cfg[k] for k in local_prices()})
                    if saved != cfg:
                        raise ValueError(f"Different config at {path}, use a separate --out")
                    continue
                jobs.append((group, case, seed, path))
    pending = {job[0] for job in jobs}
    print(f"{args.profile} {folder} pending={len(jobs)}", flush=True)
    if args.dry_run:
        for group,case,seed,_ in jobs:
            print(group,case,seed)
        return
    policies = {}
    for size in ("small", "large"):
        if any(g == size or g not in ("small", "large") for g in pending):
            if size == "large" and cfg.get("large_base_url"):
                policy = ChatPolicy(cfg[size], cfg["large_base_url"], cfg["context"])
            else:
                if size == "small" and cfg.get("small_backend") == "vllm":
                    policy = VllmPolicy(cfg[size], cfg["context"], cfg.get("max_output", 1),
                                        args.gpu_memory_utilization)
                else:
                    policy = Policy(cfg[size], "cuda:0", cfg["context"])
                policy.choose("Choose A or B.", 2)  # exclude local cold initialization
            policies[size] = policy
    for group, case, seed, path in jobs:
        print("start", group, case, seed, flush=True)
        room = Room(case, zones[case], f"{group}-{seed}")
        engine = TaskEpisode if args.profile == "v4" else AutonomousEpisode
        episode = (engine(room, cfg, group, policies, seed, verbose=True) if autonomous
                   else Episode(room, cfg, group, policies, seed))
        row = episode.trace(case, group, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2))
        tmp.replace(path)
        print(group, case, seed, row["stop"], len(row["events"]), len(row["calls"]), flush=True)


if __name__ == "__main__":
    main()
