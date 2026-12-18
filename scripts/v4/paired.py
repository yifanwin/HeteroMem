"""Offline, paired model probe on the exposed V4 pilot prefixes only."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from heteromem.environment import Room
from heteromem.model import ChatPolicy, VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import Action, port_options
from heteromem.v4.context import chat, encode, review_view
from heteromem.v4.episode import Episode
from heteromem.v4.metrics import action_grade, local_prices
from heteromem.v4.review import Question, recommendation
from heteromem.v4.tasks import validate


PILOT = ROOT / "outputs/qwen4-deepseek/v4-pilot"
OUT = PILOT.parent / "v4-p0" / "paired"
CHOICE = ('Independently select which of two input combinations best fits the focus device. '
          'Use only the evidence shown. Return JSON only, {"choice":"A"} or {"choice":"B"}.')


def bundles(ep, action, sources, refs):
    """Construct a legal reference bundle and a legal single-port distractor, if available."""
    book = ep.book
    node, values = action["node"], action["args"]
    valid = port_options(node, book.interfaces[node], book, refs)
    good = {}
    for k, value in values.items():
        source = sources.get((node,k))
        hits = [r for r in valid[k] if book.facts[r].value == value
                and (not source or (book.facts[r].node,book.facts[r].port) == source)]
        if not hits:
            return None, None
        good[k] = hits[0]
    if any(e["node"] == node and e["args"] == values for e in book.events):
        return None, None
    validate(Action(action["op"], node, good), action["role"], ep.room, book, refs)
    for k in values:
        if (node,k) not in sources:
            continue
        for r in sorted(valid[k], key=lambda x: book.facts[x].role == "*"):
            if book.facts[r].value == values[k] or book.facts[r].node == node:
                continue
            alt = dict(good, **{k:r})
            try:
                validate(Action(action["op"], node, alt), action["role"], ep.room, book, refs)
            except ValueError:
                continue
            return good, alt
    return good, None


def sites():
    zones = json.loads((ROOT / "cases/v4.json").read_text())
    for path in sorted(PILOT.glob("*/*/*/trace.json")):
        t = json.loads(path.read_text())
        case = t["case"]
        ref = json.loads((ROOT / "outputs/reference" / (case+".json")).read_text())
        actions = [a for a in ref["actions"] if a["args"]]
        sources = {(n,k):(src,f) for src,f,n,k in ref["cross"]}
        room = Room(case,zones[case],"paired-prefix")
        ep = Episode(room,t["config"],t["group"],dict(small=None,large=None),t["seed"])
        seen = set()
        for d in t["decisions"]:
            while len(ep.book.events) < d["after"]:
                e = t["events"][len(ep.book.events)]
                result = room.act(e["role"],e["node"],e["op"],e["args"])
                assert ep.book.record(e["role"],e["node"],e["op"],e["refs"],e["args"],result) == e
            actor = t["calls"][d["actor_call"]-1]
            role = actor["role"]
            base = dict(case=case, group=t["group"], seed=t["seed"], role=role,
                        call=d["actor_call"], after=d["after"])
            if d["review"] and not d.get("team_review"):
                expert = t["calls"][d["expert_call"]-1]
                node, refs = d["node"], expert["retrieved"]
                assert review_view(ep,node,refs) == expert["prompt"]
                reachable = any(bundles(ep,a,sources,refs)[0] for a in actions if a["node"] == node)
                yield dict(base, cohort="actual", node=node, refs=refs, trigger=d["trigger"],
                           reachable=reachable, messages=expert["prompt"]), ep, ref, actor
            refs = actor["retrieved"]
            for a in actions:
                node = a["node"]
                key = node, tuple(sorted(a["args"]))
                if (a["role"] != role or node not in ep.book.interfaces or key in seen
                        or not any((node,k) in sources for k in a["args"])):
                    continue
                good, bad = bundles(ep,a,sources,refs)
                if not bad:
                    continue
                seen.add(key)
                yield dict(base, cohort="choice", node=node, refs=refs, trigger="offline",
                           reachable=True, good=good, bad=bad, messages=review_view(ep,node,refs)), ep, ref, actor


def prompts(site):
    yield "open",site["messages"]
    if site["cohort"] == "choice":
        text = site["messages"][1]["content"]
        for arm, (a,b) in [("AB",("good","bad")), ("BA",("bad","good"))]:
            yield arm,chat(CHOICE,[text,"A "+encode(site[a]),"B "+encode(site[b])])


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    entries, messages = [], []
    for site,ep,ref,actor in sites():
        ids = {}
        for arm,prompt in prompts(site):
            if prompt not in messages:
                messages.append(prompt)
            ids[arm] = messages.index(prompt)
        entries.append(dict(site, ids=ids))
    assert sum(e["cohort"]=="actual" for e in entries)==29
    plan = dict(config=ep.cfg,sites=entries, prompts=messages)
    with (OUT/"plan.json").open("x") as f:
        json.dump(plan,f,ensure_ascii=False,indent=2)
    print(Counter((s["cohort"],s["reachable"]) for s in entries),len(messages),"unique messages/model")


def run(plan, size):
    cfg = plan["config"]
    path = OUT / (size+".jsonl")
    done = read_calls(path,plan) if path.exists() else {}
    if len(done)==len(plan["prompts"]):
        return
    policy = (VllmPolicy(cfg[size], cfg["context"],cfg["max_output"],0.68) if size=="small"
              else ChatPolicy(cfg[size], cfg["large_base_url"],cfg["context"]))
    with path.open("a") as file:
        for i,prompt in enumerate(plan["prompts"]):
            if i in done:
                continue
            call = policy.generate(prompt,cfg["max_output"])
            print(encode(dict(id=i,**call)),file=file,flush=True)
            print(size,i+1,"/",len(plan["prompts"]),call["input"],call["output"],flush=True)


def read_calls(path,plan):
    calls = {}
    with path.open() as f:
        for line in f:
            c = json.loads(line)
            i = c["id"]
            assert c["prompt"] == plan["prompts"][i] and i not in calls
            assert c["model"] == plan["config"][path.stem]
            calls[i] = c
    return calls


def grade(raw,site,ep,ref):
    q = Question(site["trigger"],site["node"],site["refs"],())
    try:
        answer,_ = recommendation(raw,ep,site["role"],q)
    except ValueError:
        return "invalid"
    if answer["action"]=="missing":
        return "missing"
    if "good" in site and answer["arguments"].keys()!=site["good"].keys():
        return "other_mode"
    facts = {r:(f.node,f.port,f.value) for r,f in ep.book.facts.items()}
    hit = action_grade(answer,facts,ref,ep.room.goal)
    return {True:"hit",False:"wrong",None:"other_mode"}[hit]


def paired_hits(outcomes):
    labels = {(True, True):"both", (True, False):"small", (False, True):"large", (False, False):"neither"}
    return Counter(labels[pair] for pair in outcomes)


def compare(rows):
    summary = {"sites": len(rows)}
    for size in ("small", "large"):
        summary[size] = Counter(r[size] for r in rows)
    summary["paired_hits"] = paired_hits((r["small"]=="hit", r["large"]=="hit") for r in rows)
    return summary


def swaps(rows):
    summary = {"sites":len(rows)}
    for size in ("small","large"):
        summary[size] = Counter(r[size+"_AB"] + r[size+"_BA"] for r in rows)
    summary["paired_hits"] = paired_hits(
        (r["small_AB"]+r["small_BA"]=="AB", r["large_AB"]+r["large_BA"]=="AB") for r in rows)
    return summary


def summarize(rows, calls, cfg):
    # Repeated occurrences describe frequency of exposure, not independent draws.
    unique = {(r["cohort"], r["open_id"]): r for r in rows}
    actual = [r for (kind, _), r in unique.items() if kind == "actual"]
    choice = [r for (kind, _), r in unique.items() if kind == "choice"]
    summary = {
        "actual": compare(actual),
        "available": compare([r for r in actual if r["reachable"]]),
        "unavailable": compare([r for r in actual if not r["reachable"]]),
        "choice": compare(choice),
        "swaps": swaps(choice),
        "swaps_public": swaps([r for r in choice if r["public_distractor"]]),
        "swaps_observed": swaps([r for r in choice if not r["public_distractor"]]),
        "usage": {},
    }
    for size, records in calls.items():
        usage = {k:sum(c[k] for c in records.values()) for k in ("input","output")}
        cost = sum(v * cfg[size+"_"+k] for k,v in usage.items()) / 1e6
        summary["usage"][size] = dict(usage, count=len(records), estimated_cny=cost)
    return summary


def score(plan):
    calls = {s:read_calls(OUT/(s+".jsonl"),plan) for s in ("small","large")}
    rows = []
    for entry,(site,ep,ref,actor) in zip(plan["sites"],sites(),strict=True):
        assert entry == dict(site,ids=entry["ids"])
        row = {k:v for k,v in site.items() if k not in ("refs","good","bad","messages")}
        row["open_id"] = entry["ids"]["open"]
        row["public_distractor"] = None
        if "bad" in site:
            changed, = (r for k,r in site["bad"].items() if r != site["good"][k])
            row["public_distractor"] = ep.book.facts[changed].role == "*"
        facts = {r:(f.node,f.port,f.value) for r,f in ep.book.facts.items()}
        row["actor_hit"] = action_grade(actor.get("action"),facts,ref,ep.room.goal) if site["cohort"]=="actual" else None
        for size,records in calls.items():
            row[size] = grade(records[row["open_id"]]["raw"],site,ep,ref)
            for arm in ("AB","BA"):
                answer = ""
                if arm in entry["ids"]:
                    raw = records[entry["ids"][arm]]["raw"]
                    try:
                        answer = json.loads(raw).get("choice")
                    except (json.JSONDecodeError,AttributeError):
                        answer = None
                    if answer not in ("A","B"):
                        answer = "invalid"
                row[size+"_"+arm] = answer
        rows.append(row)
    with (OUT/"paired.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows,calls,plan["config"] | local_prices())
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","small","large","score"))
    stage=parser.parse_args().stage
    if stage=="freeze":
        freeze()
    else:
        plan=json.loads((OUT/"plan.json").read_text())
        if stage=="score":
            score(plan)
        else:
            run(plan,stage)
