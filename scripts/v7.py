"""Paired V7 uncertainty-routed captain experiment on the V4B rooms."""
import argparse
import json

import yaml

from heteromem.setup_bench import ROOT
from .batch import run_batch, score
from .v6 import audit_score
from .v5 import check_openings

VERSION = "v7"
OUT = ROOT / "outputs/qwen3-8b-deepseek" / VERSION


def freeze(folder):
    cfg = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
    cfg.update(profile="v4", suite="v4b", variant=VERSION, leader_version=VERSION,
               small="Qwen3-VL-8B-Instruct", thinking=True, remote_max_output=16384, max_reviews=22)
    zones = json.loads((ROOT / "cases/v4b.json").read_text())
    arms = dict(large="Flash workers and captain", small="Qwen workers and captain",
                mixed="Qwen workers and Flash captain", independent="Qwen workers without captain")
    jobs = [(group, case, seed) for seed in range(3) for case in zones for group in arms]
    plan = dict(config=cfg, zones=zones, jobs=jobs, arms=arms,
                primary="Mixed wins versus small and gap to large on matched pairs",
                secondary="Remote cost and local inference time")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.json").open("x") as f:
        json.dump(plan, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "local", "large", "score"))
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1), metavar=("INDEX", "COUNT"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=.72)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--groups", nargs="+", choices=("independent", "small", "mixed", "large"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(3))
    parser.add_argument("--partial", action="store_true", help="Score completed traces only")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(OUT)
        return
    plan = json.loads((OUT/"plan.json").read_text())
    if plan["config"]["leader_version"] != VERSION:
        raise ValueError("Plan belongs to another version")
    if args.stage == "score":
        if args.partial:
            jobs = [(g, c, s) for g, c, s in plan["jobs"]
                    if (OUT/g/c/str(s)/"trace.json").exists()]
            if jobs:
                audit_score(dict(plan, jobs=jobs), OUT)
            score(dict(plan, jobs=jobs), OUT)
        else:
            check_openings(OUT, [(c,s) for g,c,s in plan["jobs"] if g=="mixed"])
            audit_score(plan, OUT)
            totals = score(plan, OUT)
            print(f"Mixed - small: {totals['mixed']['won'] - totals['small']['won']:+d} wins; "
                  f"large - mixed: {totals['large']['won'] - totals['mixed']['won']:+d} wins")
    else:
        run_batch(plan, OUT, args.stage, args.shard, args.gpu_memory_utilization, args.concurrency,
                  groups=args.groups, seeds=args.seeds)


if __name__ == "__main__":
    main()
