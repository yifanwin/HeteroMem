"""Paired V5 leader experiment. Use the V4B rooms and execution budgets."""
import argparse
import csv
import json

import yaml

from heteromem.setup_bench import ROOT
from .batch import run_batch, score, stats

VERSION = "v5.5"
OUT = ROOT / "outputs/qwen4-deepseek" / VERSION


def freeze(folder):
    cfg = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
    cfg.update(profile="v4", suite="v4b", variant="v5", leader_version=VERSION)
    zones = json.loads((ROOT / "cases/v4b.json").read_text())
    arms = dict(large="Flash leads Flash", small="Qwen leads Qwen",
                mixed="Flash leads Qwen", independent="Qwen without a leader")
    jobs = [(group, c, s) for s in range(3) for c in zones for group in arms]
    plan = dict(config=cfg, zones=zones, jobs=jobs, primary="Mixed native wins > every other arm on the same pairs",
                secondary="Remote cost and local inference time",
                arms=arms)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.json").open("x") as f:
        json.dump(plan, f, indent=2)


def primary_result(wins):
    """The paired plan gives each arm the same number of episodes."""
    best = max(n for group, n in wins.items() if group != "mixed")
    rivals = ", ".join(g for g, n in wins.items() if g != "mixed" and n == best)
    margin = wins["mixed"] - best
    verdict = "PASS" if margin > 0 else "FAIL"
    return f"Primary {verdict} | mixed {wins['mixed']} vs {rivals} {best} | margin {margin:+d} wins"


def team_scores(folder):
    """Keep assignments separate from local reviews and verified handoffs."""
    rows = []
    for path in sorted(folder.glob("*/*/*/trace.json")):
        trace = json.loads(path.read_text())
        case, group = trace["case"], trace["group"]
        reference = json.loads((ROOT / "outputs/reference" / f"{case}.json").read_text())
        plans = trace.get("plans", [])
        tasks = [t for p in plans for t in p["tasks"].values()]
        calls = trace["calls"]
        leaders = [c for c in calls if c["role"] == "leader"]
        cfg = trace["config"]
        assert len(leaders) == len(plans)
        assert group != "independent" or not leaders
        for call in calls:
            flash = group == "large" or (group == "mixed" and call["role"] == "leader")
            assert call["model"] == cfg["large" if flash else "small"]
        assert len(plans) + sum(c["review"] for c in calls) <= cfg["max_reviews"]
        assert len(calls) <= cfg["max_calls"] and len(trace["events"]) <= cfg["max_steps"]
        rows.append(dict(group=group, case=case, seed=trace["seed"], **stats(trace, reference),
                         plans=len(plans), valid_plans=sum("active" in p for p in plans),
                         reviewed_plans=sum(bool(p.get("review")) for p in plans),
                         exhausted_after=plans[-1]["after"] if plans and len(plans)==cfg["max_reviews"] else "",
                         assigned=len(tasks), attempted_tasks=sum(bool(t["attempts"]) for t in tasks),
                         delivered=sum(bool(t["delivery"]) for t in tasks),
                         verified=sum(t["status"] == "verified" for t in tasks),
                         withdrawn=sum(len(t["withdrawn"]) for t in tasks),
                         **{key:sum(row[0] == key for p in plans for row in p.get("review", {}).values())
                            for key in ("accept", "test", "revise")},
                         reused=sum(bool(t["delivery"]) and not t["attempts"] for t in tasks),
                         deviations=sum("deviation" in d for d in trace["decisions"]),
                         leader_tokens=sum(c["input"] + c["output"] for c in leaders),
                         retries=sum(c.get("retries", 0) for c in calls)))
    with (folder / "team.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "local", "large", "score"))
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1), metavar=("INDEX", "COUNT"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=.72)
    args = parser.parse_args()
    folder = OUT
    if args.stage == "freeze":
        freeze(folder)
        return
    plan = json.loads((folder / "plan.json").read_text())
    if plan["config"]["leader_version"] != VERSION:
        raise ValueError("Plan belongs to another branch")
    if args.stage == "score":
        score(plan, folder)
        rows = team_scores(folder)
        wins = {g: sum(row["won"] for row in rows if row["group"] == g) for g in plan["arms"]}
        print(primary_result(wins))
    else:
        run_batch(plan, folder, args.stage, args.shard, args.gpu_memory_utilization)


if __name__ == "__main__":
    main()
