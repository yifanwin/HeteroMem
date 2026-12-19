"""Compare V4B mixed traces by room and permutation, including outstanding requests."""
import csv
import json
from collections import Counter

from heteromem.evaluation import handoffs
from heteromem.setup_bench import ROOT
from heteromem.v4.metrics import outputs


BASE = ROOT / "outputs/qwen4-deepseek/v4b"
OUT = BASE.with_name("v4b-demand")


def first_attempt(trace, request):
    """Number of team decisions to the first executed mode advertising this output."""
    for delay, decision in enumerate(trace["decisions"][request["opened"]:], 1):
        action = decision.get("chosen", {})
        if "event" not in decision or action.get("node_id") != request["node"]:
            continue
        call = trace["calls"][decision.get("final_call", decision["actor_call"]) - 1]
        if any(t["node"] == request["node"] and t["op"] == action["action"]
               and set(t["inputs"]) == action["arguments"].keys() and request["field"] in t["outputs"]
               for t in call["tasks"]):
            return delay
    return None


def stats(trace, reference):
    requests = trace["requests"]
    delays = [d for r in requests if (d := first_attempt(trace, r)) is not None]
    expected = {(a["node"], k): v for a in reference["actions"] for k, v in a["args"].items()}
    produced = set()
    for event in trace["events"]:
        for ref in event["published"]:
            field = ref.split(".", 1)[1]
            produced.add((event["node"], field, outputs(event)[field]))
    ports = handoffs(trace, reference)
    covered = sum((src, field, expected[node, key]) in produced
                  for src, field, node, key in reference["cross"])
    return dict(won=int(trace["stop"] == "win"), opened=len(requests),
                fulfilled=sum(bool(r["fulfilled"]) for r in requests),
                attempted=len(delays), within3=sum(d <= 3 for d in delays), delay_sum=sum(delays),
                ports=len(ports), covered=covered, used=sum(p["eventual"] for p in ports))


def main():
    totals = {"base": Counter(), "demand": Counter()}
    pairs = Counter()
    rows = []
    for path in sorted((OUT / "mixed").glob("*/*/trace.json")):
        rel = path.relative_to(OUT)
        _, case, seed, _ = rel.parts
        ref = json.loads((ROOT / f"outputs/reference/{case}.json").read_text())
        row = dict(case=case, seed=seed)
        base, demand = (json.loads((folder / rel).read_text()) for folder in (BASE, OUT))
        for arm, trace in (("base", base), ("demand", demand)):
            result = stats(trace, ref)
            totals[arm].update(result)
            row.update({f"{arm}_{k}": v for k, v in result.items()})
        for field in ("prompt", "action"):
            calls = zip(base["calls"], demand["calls"])
            row[f"first_{field}_diff"] = next((i for i, (x, y) in enumerate(calls, 1)
                                               if x.get(field) != y.get(field)), None)
        pairs[row["base_won"], row["demand_won"]] += 1
        rows.append(row)
    if rows:
        with (OUT / "paired.csv").open("w") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), "pairs (base, demand)", pairs)
    for arm, total in totals.items():
        print(arm, dict(total))


if __name__ == "__main__":
    main()
