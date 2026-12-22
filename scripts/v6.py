"""Paired V6 direct-captain experiment on the V4B rooms."""
import argparse
import csv
import json

import yaml

from heteromem.audit import verify
from heteromem.setup_bench import ROOT
from heteromem.v4.captain import V7_TRUNCATION_ALLOWANCE
from .batch import run_batch, score, stats
from .v5 import check_openings, primary_result

VERSION = "v6"
OUT = ROOT / "outputs/qwen3-8b-deepseek" / VERSION


def freeze(folder):
    cfg = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
    cfg.update(profile="v4", suite="v4b", variant=VERSION, leader_version=VERSION,
               small="Qwen3-VL-8B-Instruct", thinking=True, remote_max_output=4096, max_reviews=8)
    zones = json.loads((ROOT / "cases/v4b.json").read_text())
    arms = dict(large="Flash workers and captain", small="Qwen workers and captain",
                mixed="Qwen workers and Flash captain", independent="Qwen workers without captain")
    jobs = [(group, case, seed) for seed in range(3) for case in zones for group in arms]
    plan = dict(config=cfg, zones=zones, jobs=jobs, arms=arms,
                primary="Mixed native wins > every other arm on the same pairs",
                secondary="Remote cost and local inference time")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.json").open("x") as f:
        json.dump(plan, f, indent=2)


def audit_score(plan, folder):
    rows = []
    for group, case, seed in plan["jobs"]:
        trace = json.loads((folder/group/case/str(seed)/"trace.json").read_text())
        cfg, calls = trace["config"], trace["calls"]
        verify(trace, plan["zones"][case])
        reviews = [c for c in calls if c["review"]]
        forgiven = (min(V7_TRUNCATION_ALLOWANCE, sum(c.get("finish") == "length" for c in reviews))
                    if cfg.get("variant") == "v7" else 0)
        assert len(reviews) - forgiven <= cfg["max_reviews"] and len(calls) <= cfg["max_calls"]
        assert len(trace["events"]) <= cfg["max_steps"]
        assert group != "independent" or not reviews
        for call in calls:
            remote = group == "large" or (group == "mixed" and call["review"])
            assert call["model"] == cfg["large" if remote else "small"]
            assert call["review"] == (call["role"] == "expert")
            if remote:
                assert call["thinking"] is True
                assert call["backend"] == "api"
            else:
                assert call["backend"] == "vllm"
        reference = json.loads((ROOT/"outputs/reference"/f"{case}.json").read_text())
        rows.append(dict(group=group, case=case, seed=seed, **stats(trace, reference),
                         reviews=len(reviews), direct=sum(d.get("captain_direct", False) for d in trace["decisions"]),
                         cross_routes=sum(d.get("captain_direct", False) and d["role"] != d["proposer"]
                                          for d in trace["decisions"]),
                         invalid_reviews=sum("error" in c for c in reviews),
                         shared_calls=sum(bool(c.get("shared")) for c in calls),
                         shared_seconds=sum(c["seconds"] for c in calls if c.get("shared")),
                         review_tokens=sum(c["input"] + c["output"] for c in reviews),
                         retries=sum(c.get("retries", 0) for c in calls),
                         reasoning_tokens=sum(c.get("reasoning_tokens") or 0 for c in calls),
                         reasoning_reported=sum(c.get("reasoning_tokens") is not None for c in calls),
                         reasoning_present=sum(bool(c.get("reasoning_present")) for c in calls),
                         truncated=sum(c.get("finish") == "length" for c in calls)))
    with (folder/"team.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "local", "large", "score"))
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1), metavar=("INDEX", "COUNT"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=.72)
    parser.add_argument("--concurrency", type=int)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(OUT)
        return
    plan = json.loads((OUT/"plan.json").read_text())
    if plan["config"]["leader_version"] != VERSION:
        raise ValueError("Plan belongs to another version")
    if args.stage == "score":
        check_openings(OUT, [(c,s) for g,c,s in plan["jobs"] if g=="mixed"])
        audit_score(plan, OUT)
        totals = score(plan, OUT)
        print(primary_result({g: totals[g]["won"] for g in plan["arms"]}))
    else:
        run_batch(plan, OUT, args.stage, args.shard, args.gpu_memory_utilization, args.concurrency)


if __name__ == "__main__":
    main()
