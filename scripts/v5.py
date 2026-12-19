"""Paired V5 leader experiment. Use the V4B rooms and execution budgets."""
import argparse
import csv
import json

import yaml

from heteromem.setup_bench import ROOT
from heteromem.v5 import GROUPS
from scripts.v4.demand import stats
from scripts.v4.frontier import BASE, run_batch, score

FOLDERS = {"v5": "v5", "reserve": "v5.1-reserve", "follow": "v5.1-follow", "v51": "v5.1"}


def freeze(folder, policy):
    cfg = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
    cfg.update(profile="v4", suite="v4b", variant="v5")
    if policy != "v5":
        cfg["leader_policy"] = policy
    zones = json.loads((ROOT / "cases/v4b.json").read_text())
    jobs = [(g, c, s) for s in range(3) for c in zones for g in GROUPS]
    plan = dict(config=cfg, zones=zones, jobs=jobs,
                primary="Native wins by case and permutation. Compare mixed to all four controls.",
                arms=dict(independent="Qwen alone", small="Qwen leads Qwen", mixed="Flash leads Qwen",
                          large="Flash leads Flash", expert="Qwen with local Flash review"))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.json").open("x") as f:
        json.dump(plan, f, indent=2)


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
        assert len(plans) + sum(c["review"] for c in calls) <= cfg["max_reviews"]
        assert len(calls) <= cfg["max_calls"] and len(trace["events"]) <= cfg["max_steps"]
        rows.append(dict(group=group, case=case, seed=trace["seed"], **stats(trace, reference),
                         plans=len(plans), valid_plans=sum(bool(p["tasks"]) for p in plans),
                         exhausted_after=plans[-1]["after"] if plans and len(plans)==cfg["max_reviews"] else "",
                         assigned=len(tasks), attempted_tasks=sum(bool(t["event"]) for t in tasks),
                         executed=sum(t["status"] == "executed" for t in tasks),
                         leader_tokens=sum(c["input"] + c["output"] for c in leaders),
                         retries=sum(c.get("retries", 0) for c in calls)))
    with (folder / "team.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "local", "large", "score"))
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1), metavar=("INDEX", "COUNT"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=.72)
    parser.add_argument("--policy", choices=FOLDERS, default="v5")
    args = parser.parse_args()
    folder = BASE / FOLDERS[args.policy]
    if args.stage == "freeze":
        freeze(folder, args.policy)
        return
    plan = json.loads((folder / "plan.json").read_text())
    if args.stage == "score":
        score(plan, folder)
        team_scores(folder)
    else:
        run_batch(plan, folder, args.stage, args.shard, args.gpu_memory_utilization, remote_workers=18)


if __name__ == "__main__":
    main()
