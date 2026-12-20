"""Paired V5 review experiment. Use the V4B rooms and execution budgets."""
import argparse
import csv
import json

import yaml

from heteromem.setup_bench import ROOT
from .batch import run_batch, score, stats

VERSION = "v5.9"
OUT = ROOT / "outputs/qwen4-deepseek" / VERSION


def freeze(folder):
    cfg = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
    cfg.update(profile="v4", suite="v4b", variant="v5", leader_version=VERSION)
    zones = json.loads((ROOT / "cases/v4b.json").read_text())
    arms = dict(large="Flash reviews Flash", small="Qwen reviews Qwen",
                mixed="Flash reviews Qwen", independent="Qwen without review",
                blind="Qwen reselects with Qwen review hidden")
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


def check_openings(folder, pairs):
    """Compare the proposal that triggers review too. Its outcome can differ."""
    for case, seed in pairs:
        local = [json.loads((folder/group/case/str(seed)/"trace.json").read_text())
                 for group in ("independent", "small", "mixed")]
        base = local[0]
        if base["config"].get("leader_version") in ("v5.7", "v5.8", "v5.9"):
            local.append(json.loads((folder/"blind"/case/str(seed)/"trace.json").read_text()))
        starts = []
        for t in local[1:]:
            first = next((d for d in t["decisions"] if d["review"]), None)
            n = first["actor_call"] if first else len(t["calls"])
            starts.append((n, first["trigger"] if first else None))
            assert t["calls"][:n] == [dict(c, shared=True) for c in base["calls"][:n]]
            assert not any(c.get("shared") for c in t["calls"][n:])
            if first:
                assert t["events"][:first["after"]] == base["events"][:first["after"]]
            else:
                assert t["events"] == base["events"] and len(base["calls"]) == n
        assert all(start == starts[0] for start in starts), (case, seed, starts)
    print("Verified common Qwen openings:", len(pairs))


def team_scores(folder):
    """Check the reviewer and account for shared opening calls separately."""
    rows = []
    for path in sorted(folder.glob("*/*/*/trace.json")):
        trace = json.loads(path.read_text())
        case, group = trace["case"], trace["group"]
        reference = json.loads((ROOT / "outputs/reference" / f"{case}.json").read_text())
        calls = trace["calls"]
        cfg = trace["config"]
        assert not trace.get("plans")
        reviews = [c for c in calls if c["review"]]
        assert group != "independent" or not reviews
        assert all(bool(c.get("hidden")) == (group == "blind") for c in reviews)
        for call in calls:
            assert call["review"] == (call["role"] == "expert") and call["role"] != "leader"
            flash = group == "large" or (group == "mixed" and call["review"])
            assert call["model"] == cfg["large" if flash else "small"]
        assert len(reviews) <= cfg["max_reviews"]
        assert len(calls) <= cfg["max_calls"] and len(trace["events"]) <= cfg["max_steps"]
        rows.append(dict(group=group, case=case, seed=trace["seed"], **stats(trace, reference),
                         shared_calls=sum(bool(c.get("shared")) for c in calls),
                         shared_seconds=sum(c["seconds"] for c in calls if c.get("shared")),
                         reviews=len(reviews), valid_reviews=sum("action" in c for c in reviews),
                         hidden_reviews=sum(bool(c.get("hidden")) for c in reviews),
                         peer_routes=sum(d.get("team_review", False) for d in trace["decisions"]),
                         returns=sum("returned" in d for d in trace["decisions"]),
                         early_reviews=sum(d["review"] and d["trigger"].startswith("early_")
                                           for d in trace["decisions"]),
                         review_tokens=sum(c["input"] + c["output"] for c in reviews),
                         cross_disagreements=sum(d["review"] and d["trigger"] == "cross_disagreement"
                                                 for d in trace["decisions"]),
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
        check_openings(folder, [(c,s) for g,c,s in plan["jobs"] if g=="mixed"])
        totals = score(plan, folder)
        team_scores(folder)
        wins = {g: totals[g]["won"] for g in plan["arms"]}
        print(primary_result(wins))
    else:
        run_batch(plan, folder, args.stage, args.shard, args.gpu_memory_utilization)


if __name__ == "__main__":
    main()
