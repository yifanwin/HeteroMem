"""Score paired mixed-model V3 runs. Reference labels are offline only."""
import argparse
import csv
import json

from heteromem.evaluation import measure, summarize
from heteromem.memory import Notebook
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import port_options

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


def candidate_counts(trace, reference):
    counts = dict(input_actions=0, offered=0, matched=0, matched_first=0,
                  untried_reference=0, legal_reference=0, offered_reference=0,
                  matched_reference=0, other_reference=0,
                  answer_shown=0, submissions=0, matched_submit=0, matched_submit_win=0)
    book = Notebook(trace["public"])
    # Each reference in this suite has at most one solution per device and input mode.
    targets = {(a["node"], frozenset(a["args"])): a["args"] for a in reference["actions"]
               if a["op"] in ("tool_call", "use_item")}
    shown, executed = set(), set()
    for d in trace["decisions"]:
        call = trace["calls"][d.get("final_call", d["actor_call"]) - 1]
        candidates = call.get("candidates", {})
        answers = [o for o in candidates.get(trace["goal"], []) if o.keys() == {"answer"}]
        counts["answer_shown"] += bool(answers)
        offered = {(node, frozenset(o)) for node, options in candidates.items() for o in options
                   if targets.get((node, frozenset(o))) == book.expand(node, o)}
        shown.update(offered)
        if "event" not in d:
            continue
        event = trace["events"][d["after"]]
        node, op = event["node"], event["op"]
        if op == "submit_answer":
            counts["submissions"] += 1
            if event["refs"] in answers:
                counts["matched_submit"] += 1
                counts["matched_submit_win"] += int(event["result"].get("is_win", False))
        if op in ("tool_call", "use_item"):
            counts["input_actions"] += 1
            keys = event["refs"].keys()
            options = [o for o in candidates.get(node, []) if o.keys() == keys]
            match = event["refs"] in options
            counts["offered"] += bool(options)
            counts["matched"] += match
            counts["matched_first"] += match and event["refs"] == options[0]
            # Separate absent inputs from ranking misses at the same device and input mode.
            mode = (node, frozenset(keys))
            if mode in targets and mode not in executed:
                counts["untried_reference"] += 1
                allowed = port_options(node, book.interfaces[node], book, call["retrieved"])
                counts["legal_reference"] += all(
                    any(book.facts[r].value == v for r in allowed[k]) for k, v in targets[mode].items())
                counts["offered_reference"] += mode in offered
                if event["args"] == targets[mode]:
                    counts["matched_reference" if match else "other_reference"] += 1
                    executed.add(mode)
        book.record(event["role"], node, op, event["refs"], event["args"], event["result"])
    counts.update(reference_actions=len(targets), reference_shown=len(shown),
                  reference_executed=len(executed), reference_shown_executed=len(shown & executed))
    return counts


def output_counts(trace, reference):
    """Count a terminal output once per required mode, irrespective of later retries."""
    goal = trace["goal"]
    required = {}
    answers = []
    for a in reference["actions"]:
        result = a["result"]
        if a["node"] == goal:
            answers.extend((result.get("output_values") or result.get("content") or {}).values())
        if a["node"].startswith("terminal_") and len(a["args"]) == 1:
            required[a["node"], next(iter(a["args"]))] = result["output_values"]
    attempted, produced = set(), set()
    reached, wrong = False, 0
    for e in trace["events"]:
        result = e["result"]
        if e["op"] == "submit_answer":
            wrong += not result.get("is_win")
        if e["node"] == goal and not e["error"]:
            values = result.get("output_values") or result.get("content") or {}
            reached |= any(v in answers for v in values.values())
        if e["op"] == "tool_call" and len(e["args"]) == 1:
            mode = (e["node"], next(iter(e["args"])))
            if mode in required:
                attempted.add(mode)
                if not e["error"] and result.get("output_values") == required[mode]:
                    produced.add(mode)
    # Count only NEW objects a regional model actually saw, excluding unrevealed descendants.
    inspected = {e["node"] for e in trace["events"] if e["op"] == "investigate"}
    skipped = {a["node"] for a in reference["actions"] if a["op"] == "investigate"} - inspected
    displayed = set()
    for d in trace["decisions"]:
        call = trace["calls"][d.get("final_call", d["actor_call"]) - 1]
        displayed.update(line.split(" NEW ", 1)[0] for line in call["prompt"].splitlines() if " NEW " in line)
    missing = skipped & displayed
    return dict(single_modes=len(required), single_attempted=len(attempted),
                single_produced=len(produced), goal_reached=int(reached),
                wrong_submissions=wrong, wrong_submit_runs=int(wrong > 0),
                uninspected=len(missing), failed_with_uninspected=int(bool(missing) and trace["stop"] != "win"))


def compare(pilot, version="v31"):
    root = OUT / ("v3." + version[-1])
    keys = list(PILOT) if pilot else [(case, seed)
        for case in list(json.loads((ROOT / "cases/zones.json").read_text()))[1:] for seed in range(3)]
    rows, totals = [], []
    configs, wins = {}, {}
    versions = {"v31": ("v3", "a", "b", "c", "d"), "v32": ("c", "v32"),
                "v33": ("v32", "v33")}[version]
    for name in versions:
        folder = {"v3": OUT / "v3", "v32": OUT / "v3.2", "v33": OUT / "v3.3"}.get(name, OUT / "v3.1" / name)
        part = []
        for case, seed in keys:
            path = folder / "mixed" / case / str(seed) / "trace.json"
            t = json.loads(path.read_text())
            assert (t["group"], t["case"], t["seed"]) == ("mixed", case, seed)
            cfg = dict(t["config"])
            variant = cfg.pop("variant", "v3")
            assert variant == name
            if name in ("v32", "v33"):
                answer_hint = cfg.pop("answer_hint")
                assert answer_hint is True
            assert configs.setdefault((case, seed), cfg) == cfg
            ref = json.loads((ROOT / f"outputs/reference/{case}.json").read_text())
            row, _ = measure(t, ref)
            if version != "v31":
                row.update(candidate_counts(t, ref))
            if version == "v33":
                row.update(output_counts(t, ref))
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
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--v32", dest="version", action="store_const", const="v32", default="v31")
    group.add_argument("--v33", dest="version", action="store_const", const="v33")
    args = parser.parse_args()
    compare(args.pilot, args.version)
