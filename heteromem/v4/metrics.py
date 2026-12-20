"""Offline-only V4 process metrics. Reference actions never enter gameplay."""
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations

import yaml

from ..memory import Notebook
from ..setup_bench import ROOT


@cache
def local_prices():
    """Apply current local rates to archived V4 runs without editing their snapshots."""
    cfg = yaml.safe_load((ROOT / "configs/v4.yaml").read_text())
    return {key: cfg[key] for key in ("small_input", "small_output", "gpu_hour_cny")}


def outputs(action):
    result = action["result"]
    return result.get("output_values") or result.get("content") or {}


def signature(action):
    return action["node"], action["op"], tuple(sorted(action["args"].items()))


def action_grade(action, facts, reference, goal):
    """Compare only operations having a matching reference signature. No counterfactual wins."""
    if not action:
        return None
    node, op, args = action["node_id"], action["action"], action["arguments"]
    values = {k:facts[r][2] for k,r in args.items()}
    if op == "submit_answer":
        return values["answer"] in [v for a in reference["actions"] if a["node"] == goal
                                    for v in outputs(a).values()]
    matches = [a for a in reference["actions"] if a["node"] == node and a["op"] == op
               and a["args"] and a["args"].keys() == args.keys()]
    if not matches:
        return None
    sources = all(facts[args[k]][:2] == (src,field) for src,field,n,k in reference["cross"]
                  if n == node and k in args)
    return sources and any(values == a["args"] for a in matches)


def review_metrics(row, trace, reference, progress):
    cfg, calls = trace["config"], trace["calls"]
    facts = {f"P{i}":("public",str(i),v) for i,v in enumerate(trace["public"])}
    for e in trace["events"]:
        for r in e["published"]:
            field = r.split(".",1)[1]
            facts[r] = (e["node"],field,outputs(e)[field])
    row.update(corrected=0, misled=0, both_right=0, both_wrong=0, ungraded=0, switched=0,
               expert_cost=0., review_early=0, review_middle=0, review_late=0,
               recommendations=0, review_progress=0, local_reviews=0, team_reviews=0,
               adopted_corrections=0, adopted_misleading=0, missing_advice=0, invalid_reviews=0)
    labels = {(False,True):"corrected", (True,False):"misled", (True,True):"both_right",
              (False,False):"both_wrong"}
    records = []
    for d in trace["decisions"]:
        if not d["review"]:
            continue
        i = d["expert_call"]
        expert = calls[i-1]
        size = "small" if expert["model"] == cfg["small"] else "large"
        row["expert_cost"] += sum(expert[s]*cfg[size+"_"+s] for s in ("input","output")) / 1e6
        stage = ("early","middle","late")[min(2, (i-1)*3//cfg["max_calls"])]
        row["review_"+stage] += 1
        before, after = calls[d["actor_call"]-1].get("action"), d.get("chosen")
        suggestion = expert.get("action")
        actionable = bool(suggestion and (suggestion["action"] in ("use_item","tool_call","submit_answer")
                                         or (d.get("captain_direct") and suggestion["action"] == "investigate")))
        adopted = bool(actionable and suggestion == after)
        row["recommendations"] += actionable
        row["missing_advice"] += (suggestion or {}).get("action") == "missing"
        row["invalid_reviews"] += "error" in expert
        target = d["node"]
        if d.get("team_review"):
            row["team_reviews"] += 1
            target = (suggestion or {}).get("node_id")
        else:
            row["local_reviews"] += 1
        advanced = bool(target) and any(n == target for n in progress[d["after"]:d["after"]+3])
        row["review_progress"] += advanced
        old, new = [action_grade(a, facts, reference, trace["goal"]) for a in (before,after)]
        label = "ungraded"
        if before and after and (before["node_id"],before["action"],before["arguments"].keys()) != (
                after["node_id"],after["action"],after["arguments"].keys()):
            label = "switched"
        elif old is not None and new is not None:
            label = labels[old,new]
        row[label] += 1
        row["adopted_corrections"] += adopted and label == "corrected"
        row["adopted_misleading"] += adopted and label == "misled"
        records.append(dict(call=i, target=target, trigger=d["trigger"], stage=stage, outcome=label,
                            recommendation=actionable, adopted=adopted, advice_type=(suggestion or {}).get("action"),
                            executed=d.get("event"), advanced=advanced))
    return records


def memory_metrics(row, trace, details):
    # Loading the native environment is only required for V4 port validation.
    from ..v3.protocol import port_options

    by_event = defaultdict(list)
    for detail in details:
        if detail.get("available"):
            by_event[detail["event"]].append(detail)
    for bucket in ("short","medium","long","single","multiple","none"):
        row[bucket+"_opportunities"] = row[bucket+"_correct"] = 0
    decisions = {d["event"]:d for d in trace["decisions"] if "event" in d}
    revised = trace["config"].get("suite") == "v4b"
    if revised:
        row.update(recovered_inputs=0, recovery_steps=0, long_multi=0, long_multi_correct=0,
                   long_menu_multi=0, long_menu_multi_correct=0)
    book = Notebook(trace["public"])
    for index,e in enumerate(trace["events"],1):
        node = e["node"]
        for detail in by_event[e["id"]]:
            key = detail["target"].split(".",1)[1]
            d = decisions[e["id"]]
            ids = port_options(node, book.interfaces[node], book, d["retrieved"])[key]
            choices = len({book.facts[r].value for r in ids})
            ref = detail["selected"] if detail["outcome"] == "correct" else detail["available"][-1]
            lag = index - int(ref.split(".")[0][1:])
            detail.update(lag=lag, choices=choices)
            if revised:
                call = trace["calls"][d.get("final_call",d["actor_call"])-1]
                menu = call["candidates"].get(node,[])
                values = {book.facts[m[key]].value for m in menu if m.keys()==e["args"].keys()}
                # Fix age before seeing the choice, even if the agent picked an older duplicate.
                age = index - int(detail["available"][-1].split(".")[0][1:])
                detail.update(opportunity_lag=age, menu_values=len(values))
                for label,n in (("long_multi",choices),("long_menu_multi",len(values))):
                    if age > 6 and n > 1:
                        row[label] += 1
                        row[label+"_correct"] += detail["outcome"]=="correct"
                if "recovery_steps" in detail:
                    row["recovered_inputs"] += 1
                    row["recovery_steps"] += detail["recovery_steps"]
            for bucket in ("short" if lag <= 3 else "medium" if lag <= 6 else "long",
                           "none" if not choices else "single" if choices == 1 else "multiple"):
                row[bucket+"_opportunities"] += 1
                row[bucket+"_correct"] += detail["outcome"] == "correct"
        book.record(e["role"], node, e["op"], e["refs"], e["args"], e["result"])


def extend(row, trace, reference, details):
    events, actions = trace["events"], reference["actions"]
    remaining = Counter(signature(a) for a in actions)
    evidence = {(a["node"],k,v) for a in actions for k,v in outputs(a).items()}
    obtained, progress = set(), []
    # A propagated error must be a value from a known source/field which differs
    # from every reference value for that field and is reused by a different role.
    known = {(n,k) for n,k,_ in evidence}
    origin = {}
    row.update(cross_uses=0, propagated=0, investigations=0, operations=0, reference_investigations=sum(a["op"]=="investigate" for a in actions),
               reference_operations=sum(a["op"]!="investigate" for a in actions),
               reference_evidence=len(evidence), goal_visible=0, goal_obtained=0,
               submitted=0, submissions=0, invalid_final=sum("invalid" in d for d in trace["decisions"]))
    row["goal_visible"] = int(any(trace["goal"] in v for v in trace["initial"].values())
                              or any(n == trace["goal"] for d in trace["decisions"] for _,n in d.get("revealed", [])))
    for e in events:
        key = signature(e)
        hit = not e["error"] and remaining[key] > 0
        if hit:
            remaining[key] -= 1
            row["investigations" if e["op"] == "investigate" else "operations"] += 1
        if e["op"] == "submit_answer":
            row["submissions"] += 1
            row["submitted"] = 1
        for r in e["refs"].values():
            if r in origin and origin[r][0] != e["role"]:
                row["cross_uses"] += 1
                row["propagated"] += origin[r][1]
        for r in e["published"]:
            k = r.split(".",1)[1]
            fact = (e["node"],k,outputs(e)[k])
            obtained.add(fact)
            if fact[:2] in known:
                origin[r] = (e["role"], fact not in evidence)
        progress.append(e["node"] if hit or e["result"].get("is_win") else None)
    row["won_steps"] = len(events) if row["won"] else 0
    row["obtained"] = len(obtained & evidence)
    row["goal_obtained"] = int(any(n == trace["goal"] for n,_,_ in obtained & evidence))
    memory_metrics(row, trace, details)
    return review_metrics(row, trace, reference, progress)


def rates(total, ratio):
    for metric, num, den in [
        ("eventual_rate","eventual","ports"), ("investigation_rate","investigations","reference_investigations"),
        ("operation_rate","operations","reference_operations"), ("evidence_rate","obtained","reference_evidence"),
        ("goal_rate","goal_obtained","runs"), ("submission_win_rate","won","submitted"),
        ("adoption_rate","accepted_advice","recommendations"), ("unblock_rate","review_progress","reviews"),
        ("propagation_rate","propagated","cross_uses"),
        ("mean_win_steps","won_steps","won"), ("goal_visible_rate","goal_visible","runs"),
        ("cost_per_correction","expert_cost","adopted_corrections")]:
        total[metric] = ratio(total[num],total[den])
    for bucket in ("short","medium","long","single","multiple","none"):
        total[bucket+"_mc"] = ratio(total[bucket+"_correct"], total[bucket+"_opportunities"])
    if "recovered_inputs" in total:
        total["mean_recovery_steps"] = ratio(total["recovery_steps"], total["recovered_inputs"])
        total["recovery_rate"] = ratio(total["recovered_inputs"], total["opportunities"]-total["correct"])
        for k in ("long_multi","long_menu_multi"):
            total[k+"_mc"] = ratio(total[k+"_correct"],total[k])


def common_handoffs(ports):
    """Compare the same case, order, producer and input field in all three main arms."""
    groups = ("small","large","mixed")
    rows = {g:{} for g in groups}
    episodes = defaultdict(set)
    for path,details in ports.items():
        group,case,seed = path.split("/")
        if group not in rows:
            continue
        episodes[group].add((case,seed))
        for d in details:
            if d.get("available"):
                rows[group][case,seed,d["source"],d["target"]] = d
    complete = set.intersection(*(episodes[g] for g in groups))
    keys = set.intersection(*(set(rows[g]) for g in groups))
    report = dict(complete_triples=len(complete), unmatched=sorted(set.union(*episodes.values())-complete))
    for label,field in (("all",None),("long_multi","choices"),("long_menu_multi","menu_values")):
        common = sorted(k for k in keys if not field or all(
            rows[g][k]["opportunity_lag"]>6 and rows[g][k][field]>1 for g in groups))
        correct = {g:sum(rows[g][k]["outcome"]=="correct" for k in common) for g in groups}
        report[label] = dict(keys=common, n=len(common), correct=correct,
                             mc={g:n/len(common) if common else None for g,n in correct.items()})
    return report


def paired(ports):
    groups = defaultdict(dict)
    for path, details in ports.items():
        group,case,seed = path.split("/")
        groups[group][case,seed] = {(d["source"],d["target"]):d["outcome"] == "correct"
                                    for d in details if d.get("available")}
    pairs = []
    for a,b in combinations(sorted(groups),2):
        left,right = groups[a],groups[b]
        for case,seed in sorted(left.keys() & right.keys()):
            x,y = left[case,seed],right[case,seed]
            shared = x.keys() & y.keys()
            pairs.append(dict(case=case, seed=int(seed), left=a, right=b, common=len(shared),
                              both=sum(x[k] and y[k] for k in shared),
                              gained=sum(not x[k] and y[k] for k in shared),
                              lost=sum(x[k] and not y[k] for k in shared),
                              neither=sum(not x[k] and not y[k] for k in shared),
                              left_only=sum(x[k] for k in x.keys()-shared),
                              right_only=sum(y[k] for k in y.keys()-shared)))
    return pairs


def plot_cost(totals, folder):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(9, 4.3), layout="constrained")
    ax = fig.subplots()
    ax.set(title="Native wins and remote inference cost", xlabel="Estimated CNY per episode",
           ylabel="Native win rate", ylim=(-.04, 1.04))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(color="#d8e3e8", linewidth=.7)
    ax.set_axisbelow(True)
    for group, s in totals.items():
        share = f"{s['large_rate']:.1%}" if s["large_rate"] is not None else "N/A"
        label = f"{group}   {s['won']}/{s['runs']}   /   large {share}   /   ¥{s['mean_cost']:.5f}"
        ax.scatter(s["mean_cost"], s["win_rate"], s=44, label=label,
                   marker="D" if group in ("recent","periodic") else "o")
    ax.margins(x=.05)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    fig.savefig(folder / "cost.png", dpi=160)
