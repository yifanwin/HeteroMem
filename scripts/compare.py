"""Separate first-use evidence selection from menu filtering across paired runs."""
from collections import Counter
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"


def summarize_profile(profile, group):
    folder = OUT / profile
    states = json.loads((folder / "handoffs.json").read_text())
    counts = Counter()
    rows = {}
    for path in sorted((folder / group).glob("*/*/trace.json")):
        r = json.loads(path.read_text())
        key = (r["case"], r["seed"])
        rows[key] = int(r["stop"] == "win")
        choices = {d["after"] + 1: d for d in r["decisions"] if d["choice"] < len(d["options"])}
        counts["reopened"] += len(r.get("reopened", []))
        counts["reserved"] += sum(d["suppressed"] == "reserved" for d in r["decisions"])
        for port in states[str(path.parent.relative_to(folder))]:
            if not port.get("available"):
                continue
            decision = choices.get(int(port["event"][1:]))
            name = port["target"].split(".", 1)[1]
            if decision:
                refs = {o[name] for o in decision["options"]}
                kind = "single" if len(refs) == 1 else "multiple"
                counts["available_in_menu"] += bool(refs.intersection(port["available"]))
            else:
                kind = "automatic"
            counts[kind] += 1
            counts[kind + "_correct"] += int(port["outcome"] == "correct")
    t = json.loads((folder / "summary.json").read_text())[group]
    assert t["opportunities"] == sum(counts[k] for k in ("single", "multiple", "automatic"))
    assert t["correct"] == sum(counts[k + "_correct"] for k in ("single", "multiple", "automatic"))
    return rows, dict(profile=profile, group=group, **t, **counts)


def main():
    totals = []
    for suite, profiles, n in [
        ("paired", ["main", "refresh", "grounded", "v2"], 36),
        ("additional", ["transfer/main", "transfer/grounded", "transfer/v2"], 9),
    ]:
        paired = {}
        for profile in profiles:
            groups = ["mixed", "small", "large", "periodic", "recent"] if profile == "v2" else ["mixed"]
            for group in groups:
                rows, total = summarize_profile(profile, group)
                assert len(rows) == n and (not paired or next(iter(paired.values())).keys() == rows.keys())
                totals.append(total)
                paired[f"{profile}/{group}"] = rows
        with (OUT / "v2" / f"{suite}.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(["case", "seed", *paired])
            for case, seed in sorted(rows):
                writer.writerow([case, seed, *[part[case, seed] for part in paired.values()]])
    with (OUT / "v2/comparison.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for t in totals for k in t)), restval=0)
        writer.writeheader()
        writer.writerows(totals)
    for r in totals:
        print(r["profile"], r["group"], "single", r.get("single_correct", 0), r.get("single", 0),
              "multiple", r.get("multiple_correct", 0), r.get("multiple", 0),
              "available", r["available_in_menu"], "/", r["opportunities"])


if __name__ == "__main__":
    main()
