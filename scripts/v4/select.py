"""Reproduce the two structural substitutions. Never reads any model response."""
import csv
import json

from heteromem.reference import CANDIDATES, DEV, TRANSFER, V4_CASES, prepare
from heteromem.setup_bench import BENCH, ROOT
from .memory_audit import audit, baseline

OUT = ROOT / "outputs/qwen4-deepseek/v4b/structure"


def screen(case, row):
    zones, ref = prepare(case)
    n = len(ref["cross"])
    row.update(steps=len(ref["actions"]), ports=n)
    if n < 7 or not 21 <= row["steps"] <= 29:
        return "outside_stratum"
    tier = "memory" if n < 10 else "complex"
    ref["tier"] = tier
    ports = baseline(case, zones, ref, 0)[3]
    long = [p for p in ports if p["lag"] > 6]
    row.update(tier=tier, long=len(long), multi=sum(p["values"] > 1 for p in long),
               menu=sum(p["menu_values"] > 1 for p in long))
    if len(long) < (2 if n < 10 else 3) or row["multi"] < 2 or not row["menu"]:
        return "few_choices"
    summary, variants, paths = audit(case, zones, ref)
    row.update(shortest=summary["shortest"], avoidable=summary["avoidable"],
               skipped_long=sum(p["seed"] == 0 and p["lag"] > 6 and bool(p["skip_target"] or p["other_source"])
                                for p in variants))
    (OUT / f"{case}.json").write_text(json.dumps(paths, indent=2))
    if row["shortest"] < 15 or row["skipped_long"]:
        return "shortcut"
    return "eligible"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    seen = set([DEV, *CANDIDATES, *TRANSFER, *sum(V4_CASES.values(), [])])
    rows = []
    for path in sorted((BENCH / "questions/15/narrative").glob("skeleton_*_narrative.json")):
        case = path.name.split("_")[1]
        row = dict(case=case)
        try:
            row["status"] = "previous" if case in seen else screen(case, row)
        except (AssertionError, KeyError, IndexError, ValueError, PermissionError) as exc:
            row.update(status="replay_failed", reason=f"{type(exc).__name__} {str(exc)[:120]}")
        rows.append(row)
    for tier in ("memory", "complex"):
        pool = [r for r in rows if r["status"] == "eligible" and r["tier"] == tier]
        if pool:
            best = min(pool, key=lambda r: (r["avoidable"], -r["menu"], -r["multi"], -r["long"], r["case"]))
            best["status"] = "selected"
    with (OUT / "screen.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames="case tier steps ports long multi menu shortest avoidable skipped_long status reason".split())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if "menu" in row and row["menu"]:
            print(row)


if __name__ == "__main__":
    main()
