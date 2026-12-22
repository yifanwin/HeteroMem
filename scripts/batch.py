"""Run local Qwen rooms and remote Flash rooms in separate batches."""
from concurrent.futures import Future, ThreadPoolExecutor
import json
from queue import Empty, Queue
from threading import Semaphore
from time import sleep

from heteromem.audit import ReplayPolicy
from heteromem.environment import Room
from heteromem.evaluation import evaluate, handoffs
from heteromem.model import ChatPolicy, VllmPolicy
from heteromem.v4.episode import Episode
from heteromem.v4.metrics import outputs


class LocalQueue:
    def __init__(self):
        self.pending = Queue()

    def generate(self, prompt, limit):
        result = Future()
        self.pending.put((prompt, result))
        return result.result(timeout=600)

    def serve(self, model, jobs, limit):
        batch = 0
        while not all(j.done() for j in jobs):
            try:
                items = [self.pending.get(timeout=.2)]
            except Empty:
                continue
            sleep(.05)
            while not self.pending.empty():
                items.append(self.pending.get_nowait())
            batch += 1
            prompts = [p for p, _ in items]
            rows = model.generate_batch(prompts, limit)
            for (_, result), row in zip(items, rows, strict=True):
                result.set_result(dict(row, batch=batch, batch_size=len(rows)))
            if batch % 5 == 1:
                print('batch', batch, len(rows), 'max_output', max(r['output'] for r in rows), 'done', sum(j.done() for j in jobs), flush=True)


class ReviewPolicy(ChatPolicy):
    slots = Semaphore(3)

    def generate(self, prompt, limit):
        with self.slots:
            return super().generate(prompt, limit)


def run(group, case, seed, path, zones, cfg, policies):
    room = Room(case, zones[case], f"{group}-{seed}")
    if cfg.get("leader_version") in ("v5.6", "v5.7", "v5.8", "v5.9", "v6") and group in ("small", "mixed", "blind"):
        source = path.parents[3] / "independent" / case / str(seed) / "trace.json"
        calls = json.loads(source.read_text())["calls"]
        policies = dict(policies, opening=ReplayPolicy(iter(calls), cfg["small"], cfg["context"]))
    trace = Episode(room, cfg, group, policies, seed).trace(case, group, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(trace, ensure_ascii=False))
    tmp.replace(path)
    print(group, case, seed, trace["stop"], len(trace["calls"]), flush=True)


def compatible_config(cfg, recorded, group):
    if recorded == cfg:
        return True
    if cfg.get("variant") != "v7.2" or group not in ("independent", "small", "large"):
        return False
    # Archived V6.2 controls use the V6 protocol and their original review budget.
    baseline = dict(cfg, variant="v6", leader_version="v6", max_reviews=8)
    baseline.pop("max_large_calls", None)
    return recorded == baseline


def trace_group(cfg, trace):
    if cfg.get("variant") == "v7.2" and trace["group"] == "large_independent":
        return "large"
    return trace["group"]


def run_batch(plan, folder, stage, shard, utilization, concurrency=None):
    cfg = plan["config"]
    jobs = []
    index, count = shard
    if not 0 <= index < count:
        raise ValueError("Expected 0 <= INDEX < COUNT")
    pairs = list(dict.fromkeys((c,s) for _,c,s in plan["jobs"]))
    selected = set(pairs[index::count])
    for group, case, seed in plan["jobs"]:
        if cfg.get("variant") == "v7.2":
            groups = {"mixed": ("mixed",), "local": ("independent", "small"), "large": ("large",)}[stage]
            if group not in groups:
                continue
        elif (group == "large") != (stage == "large"):
            continue
        if (case,seed) not in selected:
            continue
        path = folder / group / case / str(seed) / "trace.json"
        if path.exists():
            assert compatible_config(cfg, json.loads(path.read_text())["config"], group)
        else:
            jobs.append((group,case,seed,path))
    if not jobs:
        return
    local = stage in ("local", "mixed")
    workers = min(len(jobs), concurrency or (36 if local else 18))
    remote = ReviewPolicy if local and cfg.get("variant") != "v7.2" else ChatPolicy
    policies = {"large": remote(cfg["large"], cfg["large_base_url"], cfg["context"], thinking=cfg.get("thinking", False), max_output=cfg.get("remote_max_output"))}
    if local:
        policies["small"] = LocalQueue()
        model = VllmPolicy(cfg["small"], cfg["context"], cfg["max_output"], utilization, workers)
    waves = [jobs]
    if local and cfg.get("leader_version") in ("v5.6", "v5.7", "v5.8", "v5.9", "v6"):
        waves = [[j for j in jobs if j[0] == "independent"], [j for j in jobs if j[0] != "independent"]]
    with ThreadPoolExecutor(workers) as pool:
        for wave in waves:
            runs = [pool.submit(run, *job, plan["zones"], cfg, policies) for job in wave]
            if local:
                policies["small"].serve(model, runs, cfg["max_output"])
            for job in runs:
                job.result()


def score(plan, folder, *, partial=False):
    expected = {(g,c,s) for g,c,s in plan["jobs"]}
    results = {}
    paths = ([folder/g/c/str(s)/"trace.json" for g,c,s in plan["jobs"]] if partial
             else sorted(folder.glob("*/*/*/trace.json")))
    for path in paths:
        trace = json.loads(path.read_text())
        group, case, seed = trace_group(plan["config"], trace), trace["case"], trace["seed"]
        assert compatible_config(plan["config"], trace["config"], group)
        assert path == folder / group / case / str(seed) / "trace.json"
        results[group, case, seed] = trace["stop"]
    if results.keys() != expected:
        raise ValueError(f"Missing {len(expected - results.keys())}, unexpected {len(results.keys() - expected)}")
    aliases = {"large_independent": "large"} if plan["config"].get("variant") == "v7.2" else {}
    return evaluate(folder, paths=paths, group_aliases=aliases)


def first_attempt(trace, request):
    """Number of team decisions to the first executed mode advertising this output."""
    for delay, decision in enumerate(trace["decisions"][request["opened"]:], 1):
        action = decision.get("chosen", {})
        if "event" not in decision or action.get("node_id") != request["node"]:
            continue
        call = trace["calls"][decision.get("final_call", decision["actor_call"]) - 1]
        if any(t["node"] == request["node"] and t["op"] == action["action"]
               and set(t["inputs"]) == action["arguments"].keys() and request["field"] in t["outputs"]
               for t in call["tasks"]):
            return delay
    return None


def stats(trace, reference):
    requests = trace["requests"]
    delays = [d for r in requests if (d := first_attempt(trace, r)) is not None]
    expected = {(a["node"], k): v for a in reference["actions"] for k, v in a["args"].items()}
    produced = set()
    for event in trace["events"]:
        for ref in event["published"]:
            field = ref.split(".", 1)[1]
            produced.add((event["node"], field, outputs(event)[field]))
    ports = handoffs(trace, reference)
    covered = sum((src, field, expected[node, key]) in produced
                  for src, field, node, key in reference["cross"])
    return dict(won=int(trace["stop"] == "win"), opened=len(requests),
                fulfilled=sum(bool(r["fulfilled"]) for r in requests),
                attempted=len(delays), within3=sum(d <= 3 for d in delays), delay_sum=sum(delays),
                ports=len(ports), covered=covered, used=sum(p["eventual"] for p in ports))
