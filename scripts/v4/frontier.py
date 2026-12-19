"""Run the paired V4B comparison with batched local inference and concurrent remote rooms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import random

import yaml

from heteromem.environment import Room
from heteromem.evaluation import evaluate
from heteromem.model import ChatPolicy, VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v4.episode import Episode
from heteromem.v4.frontier import VERSION
from heteromem.v4.tasks import validate
from .talk import LocalQueue, ReviewPolicy


BASE = ROOT / "outputs/qwen4-deepseek"


def run(group, case, seed, path, zones, cfg, policies):
    room = Room(case, zones[case], f"{group}-{seed}")
    trace = Episode(room, cfg, group, policies, seed).trace(case, group, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(trace, ensure_ascii=False))
    tmp.replace(path)
    print(group, case, seed, trace["stop"], len(trace["calls"]), flush=True)


def rules(plan, folder):
    """Negative controls. No model, review, reference labels or access to hidden state."""
    results = []
    for strategy in ("first", "random"):
        for group, case, seed in plan["jobs"]:
            if group != "mixed":
                continue
            rng = random.Random(seed)
            room = Room(case, plan["zones"][case], f"{strategy}-{seed}")
            ep = Episode(room, plan["config"], group, dict(small=None, large=None), seed)
            stop = "step_limit"
            for _ in range(ep.cfg["max_steps"]):
                role = ep.next_role()
                if not role:
                    stop = "blocked"
                    break
                move = ep.moves[0] if strategy == "first" else rng.choice(ep.moves)
                validate(move, role, room, ep.book, move.arguments.values())
                ep.previous = role
                ep.apply(role, move, {})
                if ep.book.events[-1]["result"].get("is_win"):
                    stop = "win"
                    break
            results.append(dict(strategy=strategy, case=case, seed=seed, stop=stop, events=ep.book.events))
    with (folder / "controls.jsonl").open("x") as f:
        for result in results:
            print(json.dumps(result, ensure_ascii=False), file=f)


def score(plan, folder):
    expected = {(g,c,s) for g,c,s in plan["jobs"]}
    results = {}
    for path in folder.glob("*/*/*/trace.json"):
        trace = json.loads(path.read_text())
        assert trace["config"] == plan["config"]
        group, case, seed = trace["group"], trace["case"], trace["seed"]
        assert path == folder / group / case / str(seed) / "trace.json"
        results[group, case, seed] = trace["stop"]
    if results.keys() != expected:
        raise ValueError(f"Missing {len(expected - results.keys())}, unexpected {len(results.keys() - expected)}")
    totals = evaluate(folder)
    wins = {g:t["won"] for g,t in totals.items()}
    comparison = dict(wins=wins, target_met=wins["mixed"] >= wins["large"] and wins["mixed"] > wins["small"])
    pairs = sorted({(c,s) for _,c,s in expected})
    with (folder / "pairs.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "seed", *wins])
        for c,s in pairs:
            writer.writerow([c,s, *(results[g,c,s] for g in wins)])
    for group in sorted(set(wins) - {"mixed"}):
        a = {(c,s) for c,s in pairs if results["mixed",c,s] == "win"}
        b = {(c,s) for c,s in pairs if results[group,c,s] == "win"}
        comparison[group] = dict(mixed_only=sorted(a-b), other_only=sorted(b-a),
                                 both=len(a & b), neither=len(pairs)-len(a | b))
    (folder / "comparison.json").write_text(json.dumps(comparison, indent=2))
    print(comparison)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "local", "large", "rules", "score"])
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1), metavar=("INDEX","COUNT"))
    parser.add_argument("--version", choices=(3, 4, 5), type=int, default=VERSION)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.68)
    args = parser.parse_args()
    folder = BASE / f"v4b-frontier-v{args.version}"
    manifest = folder / "plan.json"
    if args.stage == "freeze":
        cfg = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
        cfg.update(profile="v4", suite="v4b", variant="frontier", frontier_version=args.version)
        zones = json.loads((ROOT / "cases/v4b.json").read_text())
        jobs = [(g,c,s) for s in range(3) for c in zones for g in ("small","mixed","large")]
        folder.mkdir(parents=True, exist_ok=True)
        with manifest.open("x") as f:
            json.dump(dict(config=cfg, zones=zones, jobs=jobs,
                           primary="native wins: mixed >= large and mixed > small",
                           stop="win, blocked, call or step limit"), f, indent=2)
        return
    plan = json.loads(manifest.read_text())
    if args.stage == "rules":
        rules(plan, folder)
        return
    if args.stage == "score":
        score(plan, folder)
        return
    run_batch(plan, folder, args.stage, args.shard, args.gpu_memory_utilization)


def run_batch(plan, folder, stage, shard, utilization, remote_workers=10):
    cfg = plan["config"]
    jobs = []
    local = stage == "local"
    index, count = shard
    if not 0 <= index < count:
        raise ValueError("Expected 0 <= INDEX < COUNT")
    pairs = list(dict.fromkeys((c,s) for _,c,s in plan["jobs"]))
    selected = set(pairs[index::count])
    for group, case, seed in plan["jobs"]:
        if (group == "large") == local or (case,seed) not in selected:
            continue
        path = folder / group / case / str(seed) / "trace.json"
        if path.exists():
            assert json.loads(path.read_text())["config"] == cfg
        else:
            jobs.append((group,case,seed,path))
    if not jobs:
        return
    workers = min(len(jobs), 48 if local else remote_workers)
    remote = ReviewPolicy if local else ChatPolicy
    policies = {"large":remote(cfg["large"], cfg["large_base_url"], cfg["context"])}
    if local:
        model = VllmPolicy(cfg["small"], cfg["context"], cfg["max_output"], utilization, workers)
        policies["small"] = LocalQueue()
    with ThreadPoolExecutor(workers) as pool:
        runs = [pool.submit(run, *job, plan["zones"], cfg, policies) for job in jobs]
        if local:
            policies["small"].serve(model, runs, cfg["max_output"])
        for job in runs:
            job.result()


if __name__ == "__main__":
    main()
