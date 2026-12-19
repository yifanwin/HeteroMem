"""Score fixed, paired mixed-model V3.1 runs. Reference labels are offline only."""
import argparse
import csv
import json

from heteromem.evaluation import measure, summarize
from heteromem.setup_bench import ROOT

OUT = ROOT / "outputs/qwen4-deepseek"
PILOT = {("148a2d02", 1): "text_xor_hex", ("041d7853", 0): "calc_modexp",
         ("229db497", 2): "calc_gcd"}


def diagnosis(trace, reference):
    events, decisions = trace["events"], trace["decisions"]
    matches, seen = set(), set()
    for e in events:
        if not e["published"] or e["error"]:
            continue
        for a in reference["actions"]:
            if (a["node"], a["op"], a["args"]) != (e["node"], e["op"], e["args"]):
                continue
            for key in ("output_values", "content"):
                for port, value in (a["result"].get(key) or {}).items():
                    pair = (e["node"], port)
                    if pair not in seen and (e["result"].get(key) or {}).get(port) == value:
                        matches.add(e["id"])
                        seen.add(pair)
            break
    previous, repeated = {}, 0
    for d in decisions:
        if d.get("event") and not d.get("repeated"):
            previous.clear()
        elif "invalid" in d:
            raw = trace["calls"][d.get("final_call", d["actor_call"])-1]["raw"]
            repeated += previous.get(d["role"]) == raw
            previous[d["role"]] = raw
    recovery = [i for i, d in enumerate(decisions) if d.get("recovery") or d.get("team_review")]
    after = {d.get("event") for i in recovery for d in decisions[i:i+3]}
    target = PILOT.get((trace["case"], trace["seed"]))
    return dict(repeat_invalid=repeated, final_invalid=sum("invalid" in d for d in decisions),
                restarts=sum(d.get("restart", False) for d in decisions),
                replans=sum(d.get("team_review", False) for d in decisions),
                recovery_runs=int(bool(recovery)), evidence_after=len(matches & after),
                evidence_runs=int(bool(matches & after)), evidence=len(matches),
                pilot_inspected=int(any(e["node"] == target and e["op"] == "investigate" for e in events)),
                pilot_output=int(any(e["node"] == target and e["id"] in matches for e in events)))


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare(pilot):
    root = OUT / "v3.1"
    keys = list(PILOT) if pilot else [(case, seed)
        for case in list(json.loads((ROOT / "cases/zones.json").read_text()))[1:] for seed in range(3)]
    rows, totals = [], []
    configs, wins = {}, {}
    for name in ("v3", "a", "b", "c", "d"):
        folder = OUT / "v3" if name == "v3" else root / name
        part = []
        for case, seed in keys:
            path = folder / "mixed" / case / str(seed) / "trace.json"
            t = json.loads(path.read_text())
            assert (t["group"], t["case"], t["seed"]) == ("mixed", case, seed)
            cfg = dict(t["config"])
            assert cfg.pop("variant", "v3") == name
            assert configs.setdefault((case, seed), cfg) == cfg
            ref = json.loads((ROOT / f"outputs/reference/{case}.json").read_text())
            row, _ = measure(t, ref)
            baseline = wins.setdefault((case, seed), row["won"])
            row.update(diagnosis(t, ref), gained=int(row["won"] > baseline), lost=int(row["won"] < baseline))
            part.append(row)
            rows.append(dict(variant=name, **row))
        total = summarize(part)
        total.update({s:sum(r["stop"] == s for r in part) for s in ("blocked","call_limit","step_limit")})
        totals.append(dict(variant=name, **total))
        print(name, total["won"], "/", total["runs"], "blocked", total["blocked"],
              "new/lost wins", total["gained"], total["lost"])
    prefix = "pilot" if pilot else "paired"
    write(root / f"{prefix}_episodes.csv", rows)
    write(root / f"{prefix}_summary.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    compare(parser.parse_args().pilot)
