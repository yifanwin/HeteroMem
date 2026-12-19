"""Post-hoc test of qualified peer IDs, holding actual history and receiver menus fixed."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from types import SimpleNamespace

from heteromem.memory import Notebook
from heteromem.model import VllmPolicy
from heteromem.v3.protocol import Action, parse, port_options
from heteromem.v4.communication import Channel
from heteromem.v4.metrics import action_grade
from heteromem.v4.tasks import validate
from .talk import OUT
from .talk_probe import batches
from .talk_score import ROOT, message_rows

FOLDER = OUT.parent / "peer"
ARMS = ("base","delivered","repeat")


def inspect(t, arm, reference, responses=None):
    """Replay the observed history without changing actions or permissions."""
    book = Notebook(t["public"])
    room = SimpleNamespace(visible={r:set(nodes) for r,nodes in t["initial"].items()},goal=t["goal"])
    ep = SimpleNamespace(room=room, book=book, waiting=set(), calls=[], decisions=[])
    recovered = Channel(arm,3)
    site = None
    attempts = 0
    for i,d in enumerate(t["decisions"],1):
        ep.decisions.append(d)
        role = d["role"]
        call = t["calls"][d.get("final_call", d["actor_call"])-1]
        if not site and not d["review"] and len(call["inbox"])<2:
            for m in recovered.messages:
                if m.to!=role or m.ref not in d["retrieved"] or not m.port:
                    continue
                legal = port_options(m.node,book.interfaces[m.node],book,d["retrieved"])
                if m.ref not in legal.get(m.port,[]) or (m.node,m.port) in book.accepted:
                    continue
                if any(n["turn"]<i and n["kind"]=="suggest" and
                       (n["node"],n["port"],n["ref"])==(m.node,m.port,m.ref) for n in t["messages"]):
                    continue
                base = call["prompt"]
                note = f"UNVERIFIED Q{m.id} {m.sender} suggest  {m.node}.{m.port} {m.ref} {m.reason}"
                delivered = [base[0], dict(role="user",content=note+"\n"+base[1]["content"])]
                site = dict(turn=i,message=asdict(m),base=base,delivered=delivered,repeat=base)
                if responses:
                    facts = {k:(v.node,v.port,v.value) for k,v in book.facts.items()}
                    for name, response in responses.items():
                        assert response["prompt"] == site[name]
                        try:
                            a = parse(response["raw"])
                            validate(a,role,room,book,d["retrieved"])
                        except ValueError:
                            site[name] = "invalid"
                            continue
                        if a.node_id!=m.node or m.port not in a.arguments:
                            site[name] = "other"
                        else:
                            grade = action_grade(asdict(a),facts,reference,t["goal"])
                            site[name] = dict(matched=a.arguments[m.port]==m.ref,graded=grade)
                break
        if d.get("message_error")=="unknown, stale or unsupported attachment":
            raw = json.loads(call["raw"])
            if raw["msg"].get("type")=="suggest" and "/" in raw["msg"].get("node",""):
                attempts += 1
                ep.calls = [call]
                recovered.send(ep,role,Action(**d["chosen"]),dict(retrieved=d["retrieved"]))
        if "event" in d:
            e = t["events"][d["after"]]
            book.record(e["role"],e["node"],e["op"],e["refs"],e["args"],e["result"])
            for r,n in d.get("revealed",[]):
                room.visible[r].add(n)
    shadow = dict(t,messages=[asdict(m) for m in recovered.messages],feedback=[])
    messages = list(message_rows(shadow,reference,arm))
    if site:
        site["reference_hit"] = messages[int(site["message"]["id"][1:])-1]["reference_hit"]
    return dict(attempts=attempts, unique=len(messages), graded=sum(m["reference_hit"]!="" for m in messages),
                correct=sum(m["reference_hit"]==1 for m in messages),site=site)


def collect(plan,answers=None):
    rows = {}
    for case,seed in plan["pairs"]:
        ref = json.loads((ROOT/"outputs/reference"/f"{case}.json").read_text())
        for arm in ("shared","routed","team"):
            key = f"{arm}/mixed/{case}/{seed}"
            t = json.loads((OUT/key/"trace.json").read_text())
            rows[key] = inspect(t,arm,ref,answers.get(key) if answers else None)
    print("eligible episodes",sum(bool(x["site"]) for x in rows.values()))
    print({k:sum(x[k] for x in rows.values()) for k in ("attempts","unique","graded","correct")})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","run","score"))
    stage = parser.parse_args().stage
    plan = json.loads((OUT/"plan.json").read_text())
    if stage=="freeze":
        FOLDER.mkdir(exist_ok=True)
        rows = collect(plan)
        with (FOLDER/"sites.json").open("x") as f:
            json.dump(rows,f,ensure_ascii=False)
        return
    sites = json.loads((FOLDER/"sites.json").read_text())
    items = [((key,a),r["site"][a]) for key,r in sites.items() if r["site"] for a in ARMS]
    if stage=="run":
        cfg = plan["config"]
        policy = VllmPolicy(cfg["small"],cfg["context"],cfg["max_output"],.68,40)
        with (FOLDER/"answers.jsonl").open("x") as f:
            batches(policy,items,f,cfg["max_output"])
        return
    responses = {}
    for line in (FOLDER/"answers.jsonl").read_text().splitlines():
        (key,a),result = json.loads(line)
        assert sites[key]["site"][a]==result["prompt"]
        responses.setdefault(key,{})[a]=result
    assert len(items)==sum(map(len,responses.values()))
    scored = collect(plan,responses)
    for a in ARMS:
        print(a,Counter(str(v["site"][a]) for v in scored.values() if v["site"]))
    (FOLDER/"scores.json").write_text(json.dumps(scored,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
