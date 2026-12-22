"""V6.2 ablation: all-DeepSeek thinking workers WITHOUT captain."""
import argparse
import csv
import json
from pathlib import Path

from heteromem.audit import verify
from heteromem.setup_bench import ROOT
from .batch import run_batch, score, stats

OUT = ROOT / "outputs/qwen3-8b-deepseek/v6.2-large-ind"
V62_PLAN = Path("/data_cfs/yejianheng/HeteroMem-v6.2/outputs/qwen3-8b-deepseek/v6.2/plan.json")


def freeze(folder):
    v62 = json.loads(V62_PLAN.read_text())
    cfg = dict(v62["config"])
    zones = v62["zones"]
    arms = {"large_independent": "Flash workers without captain (thinking=True, 16384)"}
    jobs = [("large_independent", case, seed) for seed in range(3) for case in zones]
    plan = dict(config=cfg, zones=zones, jobs=jobs, arms=arms,
                note="Exact v6.2 config parity; compares directly against v6.2 large (27/36, with captain)")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.json").open("x") as f:
        json.dump(plan, f, indent=2)


def audit_score(plan, folder):
    rows = []
    for group, case, seed in plan["jobs"]:
        trace = json.loads((folder / group / case / str(seed) / "trace.json").read_text())
        cfg, calls = trace["config"], trace["calls"]
        verify(trace, plan["zones"][case])
        reviews = [c for c in calls if c["review"]]
        assert not reviews, f"Unexpected captain review in {group}/{case}/{seed}"
        assert len(calls) <= cfg["max_calls"] and len(trace["events"]) <= cfg["max_steps"]
        for call in calls:
            assert call["model"] == cfg["large"]
            assert call["backend"] == "api"
            assert call["thinking"] is True
        reference = json.loads((ROOT / "outputs/reference" / f"{case}.json").read_text())
        rows.append(dict(group=group, case=case, seed=seed, **stats(trace, reference),
                         reviews=0, direct=0, cross_routes=0, invalid_reviews=0,
                         shared_calls=0, shared_seconds=0.0, review_tokens=0,
                         retries=sum(c.get("retries", 0) for c in calls),
                         reasoning_tokens=sum(c.get("reasoning_tokens") or 0 for c in calls),
                         reasoning_reported=sum(c.get("reasoning_tokens") is not None for c in calls),
                         reasoning_present=sum(bool(c.get("reasoning_present")) for c in calls),
                         truncated=sum(c.get("finish") == "length" for c in calls)))
    with (folder / "team.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run", "score"))
    parser.add_argument("--concurrency", type=int, default=24)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(OUT)
        return
    plan = json.loads((OUT / "plan.json").read_text())
    if args.stage == "score":
        audit_score(plan, OUT)
        score(plan, OUT)
    else:
        run_batch(plan, OUT, "large", (0, 1), .72, args.concurrency)


if __name__ == "__main__":
    main()
