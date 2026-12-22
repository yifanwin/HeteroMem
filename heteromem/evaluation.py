"""Recompute native wins, accounting and port-level first-use scores from traces."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from .setup_bench import ROOT
from .v4 import metrics


def handoffs(trace, reference):
    ports = {(dst, key): (src, field) for src, field, dst, key in reference["cross"]}
    expected = {(a["node"], k): v for a in reference["actions"] for k, v in a["args"].items()}
    facts, states, scored, recovered = {}, {}, {}, set()
    retrieved = {d["event"]: d["retrieved"] for d in trace.get("decisions", []) if "event" in d}
    for event in trace["events"]:
        node = event["node"]
        for key, value in event["args"].items():
            pair = (node, key)
            if pair not in ports:
                continue
            src, field = ports[pair]
            matches = [r for r, (s, p, v) in facts.items() if (s, p, v) == (src, field, expected[pair])]
            selected = event["refs"][key]
            if not matches:
                outcome = "upstream_unavailable"
            elif event["id"] in retrieved and not any(r in retrieved[event["id"]] for r in matches):
                outcome = "not_retrieved"
            elif selected not in matches or value != expected[pair]:
                outcome = "wrong_choice"
            elif any(state in ("rejected", "review") for k, state in states.items()
                     if k.split(".")[0] == selected.split(".")[0]):
                outcome = "withdrawn"
            else:
                outcome = "correct"
                recovered.add(pair)
                if trace.get("config",{}).get("suite") == "v4b" and pair in scored:
                    first = scored[pair]
                    if first["outcome"] in ("wrong_choice","withdrawn","not_retrieved"):
                        first.setdefault("recovery_steps",int(event["id"][1:])-int(first["event"][1:]))
            scored.setdefault(pair, dict(event=event["id"], selected=selected, available=matches, outcome=outcome))
        states.update(event["changes"])
        for ref in event["published"]:
            field = ref.split(".", 1)[1]
            value = (event["result"].get("output_values") or event["result"].get("content"))[field]
            facts[ref] = (node, field, value)
    return [dict(target=f"{node}.{key}", source=f"{src}.{field}", eventual=(node, key) in recovered,
                 **scored.get((node, key), {"outcome": "not_attempted"}))
            for (node, key), (src, field) in ports.items()]


def measure(trace, reference, reviews=None):
    if trace["config"].get("profile") == "v4":
        trace = dict(trace, config=trace["config"] | metrics.local_prices())
    details = handoffs(trace, reference)
    events, cfg, calls = trace["events"], trace["config"], trace["calls"]
    row = dict(group=trace["group"], case=trace["case"], seed=trace["seed"], stop=trace["stop"],
               won=int(any(e["op"] == "submit_answer" and e["result"].get("is_win") is True for e in events)),
               steps=len(events), calls=len(calls), errors=sum(bool(e["error"]) for e in events),
               correct=sum(d["outcome"] == "correct" for d in details),
               opportunities=sum(d["outcome"] in {"correct", "wrong_choice", "withdrawn", "not_retrieved"}
                                 for d in details),
               ports=len(details), reviews=0, changed=0, progress=0)
    row["eventual"] = sum(d["eventual"] for d in details)
    row["complete_win"] = int(row["won"] and row["eventual"] == row["ports"])
    autonomous = cfg.get("profile") in ("v3", "v4")
    if autonomous:
        row.update(won_by_60=int(row["won"] and len(events)<=60),
                   invalid=sum("error" in c for c in calls), requests=0, accepted_advice=0)
        for outcome in ("not_attempted", "upstream_unavailable", "not_retrieved", "wrong_choice", "withdrawn"):
            row[outcome] = sum(d["outcome"] == outcome for d in details)
    for d in trace["decisions"]:
        chosen = d.get("chosen", {})
        if autonomous:
            row["requests"] += chosen.get("action") == "request_evidence"
        if d["review"]:
            row["reviews"] += 1
            actor = calls[d["actor_call"] - 1]
            if d.get("team_review") and not d.get("captain_direct"):
                # Team plans name a station/objective, not an executable action.
                continue
            if autonomous:
                row["changed"] += bool(chosen and chosen != actor.get("action"))
                row["accepted_advice"] += bool(chosen and chosen == calls[d["expert_call"]-1].get("action"))
            else:
                row["changed"] += d["choice"] != actor["index"]
            row["progress"] += any(e["node"] == d["node"] and not e["error"] and
                                   e["op"] in ("tool_call", "use_item")
                                   for e in events[d["after"]:d["after"] + 3])
    for size in ["small", "large"]:
        part = [c for c in calls if c["model"] == cfg[size]]
        row[size + "_calls"] = len(part)
        for side in ("input", "output"):
            row[size + "_" + side] = sum(c[side] for c in part)
        row[size + "_cost"] = sum(row[size + "_" + s] * cfg[size + "_" + s]
                                  for s in ("input", "output")) / 1e6
    assert len(calls) == row["small_calls"] + row["large_calls"]
    row["tokens"] = sum(c["input"] + c["output"] for c in calls)
    row["cost"] = row["small_cost"] + row["large_cost"]
    row["gpu_seconds"] = sum(c["seconds"] for c in calls if c.get("backend") != "api")
    row["gpu_cost"] = row["gpu_seconds"] * cfg["gpu_hour_cny"] / 3600
    if cfg.get("profile") == "v4":
        records = metrics.extend(row, trace, reference, details)
        if reviews is not None:
            reviews.extend(records)
    return row, details


def ratio(num, den):
    return num / den if den else None


def summarize(rows):
    result = {key: sum(r[key] for r in rows) for key in rows[0] if key not in ("group", "case", "seed", "stop")}
    result.update(runs=len(rows), win_rate=result["won"] / len(rows), no_mc=sum(not r["opportunities"] for r in rows),
                  tokens_input=result["small_input"]+result["large_input"],
                  tokens_output=result["small_output"]+result["large_output"],
                  mc=ratio(result["correct"], result["opportunities"]),
                  coverage=ratio(result["opportunities"], result["ports"]),
                  overall=ratio(result["correct"], result["ports"]),
                  large_rate=ratio(result["large_calls"], result["calls"]),
                  mean_cost=result["cost"] / len(rows), cost_per_win=ratio(result["cost"], result["won"]))
    if "review_progress" in result:
        metrics.rates(result, ratio)
    return result


def evaluate(folder, *, paths=None, group_aliases=None):
    rows, groups, ports = [], defaultdict(list), {}
    reviews, tiers, cases = {}, defaultdict(list), defaultdict(list)
    suite = None
    if paths is None:
        paths = folder.glob("*/*/*/trace.json")
    for path in sorted(paths):
        trace = json.loads(path.read_text())
        if group_aliases:
            trace["group"] = group_aliases.get(trace["group"], trace["group"])
        current = trace["config"].get("suite","legacy")
        if suite is not None and current != suite:
            raise ValueError("Keep different case suites in separate output folders")
        suite = current
        ref = json.loads((ROOT / "outputs/reference" / (trace["case"] + ".json")).read_text())
        key = str(path.parent.relative_to(folder))
        records = []
        row, scores = measure(trace, ref, records)
        if trace["config"].get("profile") == "v4":
            reviews[key] = records
            cases[row["case"], row["group"]].append(row)
            tiers[ref.get("tier", "development"),row["group"]].append(row)
        rows.append(row)
        groups[row["group"]].append(row)
        ports[key] = scores
    if not rows:
        print(f"No finished episodes in {folder}")
        return {}
    with (folder / "episodes.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    totals = {group: summarize(part) for group, part in groups.items()}
    reports = dict(summary=totals, handoffs=ports)
    if suite == "v4b":
        reports["common"] = metrics.common_handoffs(ports)
    if reviews:
        reports.update(reviews=reviews, paired_ports=metrics.paired(ports),
                       by_case={f"{case}/{group}":summarize(part) for (case,group),part in cases.items()},
                       tiers={f"{tier}/{group}":summarize(part) for (tier,group),part in tiers.items()})
    for name, data in reports.items():
        (folder / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    if reviews and len(totals) > 1:
        metrics.plot_cost(totals, folder)
    for group, s in totals.items():
        print(group, s["won"], "/", s["runs"], "tokens", s["tokens"], "CNY", round(s["cost"], 5),
              "large", s["large_calls"], "/", s["calls"], "MC", s["correct"], "/", s["opportunities"],
              "of", s["ports"], "N/A", s["no_mc"])
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "outputs/main")
    evaluate(parser.parse_args().folder)
