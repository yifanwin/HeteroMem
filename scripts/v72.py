"""V7.2 station-local adaptive routing on the V4B rooms."""
import argparse
import csv
import json

import yaml

from heteromem.audit import verify
from heteromem.setup_bench import ROOT
from .batch import compatible_config, run_batch, score, stats, trace_group
from .v5 import primary_result

VERSION = "v7.2"
OUT = ROOT / "outputs/qwen3-8b-deepseek" / VERSION


def select_jobs(plan, cases=None, seeds=None):
    if cases is not None and not set(cases) <= set(plan["zones"]):
        raise ValueError("Unknown case")
    if seeds is not None and not set(seeds) <= {s for _, _, s in plan["jobs"]}:
        raise ValueError("Unknown seed")
    jobs = [job for job in plan["jobs"]
            if (cases is None or job[1] in cases) and (seeds is None or job[2] in seeds)]
    if not jobs:
        raise ValueError("No selected jobs")
    return dict(plan, jobs=jobs)


def freeze(folder, cases=None, seeds=None):
    cfg = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
    cfg.update(profile="v4", suite="v4b", variant=VERSION, leader_version=VERSION,
               small="Qwen3-VL-8B-Instruct", thinking=True, remote_max_output=16384,
               max_reviews=0, max_large_calls=55)
    zones = json.loads((ROOT / "cases/v4b.json").read_text())
    arms = dict(large="Flash workers", small="Qwen workers (V6.2 captain baseline or V7.2 local)",
                mixed="Adaptive Qwen or Flash station-local worker", independent="Qwen workers")
    jobs = [(group, case, seed) for seed in range(3) for case in zones for group in arms]
    plan = dict(config=cfg, zones=zones, jobs=jobs, arms=arms,
                primary="Mixed native wins > every other arm on the same pairs",
                secondary="Remote cost and local inference time")
    plan = select_jobs(plan, cases, seeds)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.json").open("x") as f:
        json.dump(plan, f, indent=2)


def audit_score(plan, folder, *, partial=False):
    rows = []
    cfg = plan["config"]
    for group, case, seed in plan["jobs"]:
        trace = json.loads((folder/group/case/str(seed)/"trace.json").read_text())
        assert (trace_group(cfg, trace), trace["case"], trace["seed"]) == (group, case, seed)
        recorded, calls = trace["config"], trace["calls"]
        assert compatible_config(cfg, recorded, group)
        verify(trace, plan["zones"][case])
        reviews = [c for c in calls if c["review"]]
        assert len(reviews) <= recorded["max_reviews"]
        assert len(calls) <= cfg["max_calls"] and len(trace["events"]) <= cfg["max_steps"]
        if group == "mixed":
            assert not reviews and len(calls) == len(trace["decisions"])
            assert all(c.get("routed") in ("small", "large") for c in calls)
        if group == "independent":
            assert not reviews
        if trace["group"] == "large_independent":
            assert not reviews
        large_calls = 0
        for call in calls:
            remote = group == "large" or (group == "mixed" and call["routed"] == "large")
            assert call["model"] == cfg["large" if remote else "small"]
            assert call["review"] == (call["role"] == "expert")
            if remote:
                assert call["thinking"] is True and call["backend"] == "api"
                large_calls += 1
            else:
                assert call["backend"] == "vllm"
        if group == "mixed":
            assert large_calls <= cfg["max_large_calls"]
        reference = json.loads((ROOT/"outputs/reference"/f"{case}.json").read_text())
        rows.append(dict(group=group, case=case, seed=seed, **stats(trace, reference),
                         reviews=len(reviews), routed_large=large_calls,
                         routed_small=len(calls)-large_calls,
                         large_ratio=large_calls/len(calls) if calls else 0,
                         truncated=sum(c.get("finish") == "length" for c in calls),
                         reasoning_tokens=sum(c.get("reasoning_tokens") or 0 for c in calls),
                         retries=sum(c.get("retries", 0) for c in calls)))
    with (folder/"team.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return score(plan, folder, partial=partial)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "mixed", "local", "large", "score"))
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1), metavar=("INDEX", "COUNT"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=.72)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--cases", type=lambda s: s.split(","))
    parser.add_argument("--seeds", type=lambda s: [int(n) for n in s.split(",")])
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(OUT, args.cases, args.seeds)
        return
    plan = json.loads((OUT/"plan.json").read_text())
    if plan["config"]["leader_version"] != VERSION:
        raise ValueError("Plan belongs to another version")
    plan = select_jobs(plan, args.cases, args.seeds)
    if args.stage == "score":
        totals = audit_score(plan, OUT, partial=args.cases is not None or args.seeds is not None)
        print(primary_result({g: totals[g]["won"] for g in plan["arms"]}))
    else:
        run_batch(plan, OUT, args.stage, args.shard, args.gpu_memory_utilization, args.concurrency)


if __name__ == "__main__":
    main()
