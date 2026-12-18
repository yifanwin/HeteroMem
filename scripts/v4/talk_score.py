"""Offline comparison of matched rooms, communication exposure and expert intervention."""
from collections import Counter
import csv
import json

from heteromem.audit import verify
from heteromem.evaluation import measure, summarize
from heteromem.setup_bench import ROOT
from heteromem.v4.metrics import outputs
from .demand import stats
from .talk import OUT, config_for


def message_rows(t, reference, arm):
    # A message can mention an allowed device outside the reference path.
    # Grade only explicit ports with a matching cross-zone reference.
    sources = {(node,k):(src,f) for src,f,node,k in reference["cross"]}
    expected = {(a["node"],k):v for a in reference["actions"] for k,v in a["args"].items()}
    facts = {f"P{i}":("public",str(i),v) for i,v in enumerate(t["public"])}
    for e in t["events"]:
        for ref in e["published"]:
            field = ref.split(".",1)[1]
            facts[ref] = (e["node"],field,outputs(e)[field])
    for m in t.get("messages",[]):
        target = (m["node"],m["port"])
        grade = ""
        if m["kind"] == "suggest" and target in sources:
            grade = int(facts[m["ref"]] == (*sources[target],expected[target]))
        seen = [i for i,d in enumerate(t["decisions"],1) if m["id"] in d.get("inbox",[])]
        matches = [x["event"] for x in t["feedback"]
                   if x["id"]==m["id"] and x["status"]=="used" and x["shown"]]
        yield dict(arm=arm,case=t["case"],seed=t["seed"],**m,first_seen=seen[0] if seen else "",
                   exposures=len(seen), matched=" ".join(matches), reference_hit=grade)


def rejected_messages(t, arm):
    owners = {}
    for turn,d in enumerate(t["decisions"],1):
        if "message_error" in d:
            raw = json.loads(t["calls"][d.get("final_call",d["actor_call"])-1]["raw"])
            msg = raw.get("msg")
            reason = d["message_error"]
            kind = msg.get("type","") if isinstance(msg,dict) else ""
            if reason == "unknown, stale or unsupported attachment" and kind == "suggest":
                node = msg.get("node")
                if node not in owners:
                    reason = "not_inspected_id"
                elif owners[node] == d["role"]:
                    reason = "own_device"
                elif msg.get("ref") not in d["retrieved"]:
                    reason = "ref_not_visible"
                elif not msg.get("reason"):
                    reason = "no_basis"
                else:
                    reason = "incompatible_port_or_ref"
            yield dict(arm=arm, case=t["case"], seed=t["seed"], turn=turn, role=d["role"],
                       kind=kind, reason=reason, raw=json.dumps(raw,ensure_ascii=False))
        if "event" in d:
            e = t["events"][d["after"]]
            if e["op"]=="investigate":
                owners[e["node"]] = e["role"]


def communication(t, messages):
    hints = [m for m in messages if m["kind"]=="suggest"]
    return dict(purposes=sum(m["kind"]=="purpose" for m in messages),
                purposes_seen=sum(m["kind"]=="purpose" and m["exposures"]>0 for m in messages),
                blocked_reports=sum(m["kind"]=="blocked" for m in messages),
                suggestions=len(hints), seen=sum(m["exposures"]>0 for m in hints),
                matched=sum(bool(m["matched"]) for m in hints),
                peer_graded=sum(m["reference_hit"]!="" for m in hints),
                peer_correct=sum(m["reference_hit"]==1 for m in hints),
                rejected=sum(m["state"]=="rejected" for m in hints),
                confirmed=sum(m["state"]=="confirmed" for m in hints),
                withdrawn=sum(m["state"]=="withdrawn" for m in hints),
                message_errors=sum("message_error" in d for d in t["decisions"]),
                retry=sum(c.get("retries",0) for c in t["calls"]),
                truncated=sum(c["finish"]=="length" for c in t["calls"]))


def pair(left,right,x,y):
    common = x.keys() & y.keys()
    prefix = 0
    for a,b in zip(left['calls'],right['calls']):
        if a['prompt']!=b['prompt']:
            break
        if a['raw']!=b['raw']:
            prefix = 1
            break
    return dict(before=int(left['stop']=='win'), after=int(right['stop']=='win'),
                early_divergence=prefix, common=len(common),
                left_correct=sum(x[k] for k in common), right_correct=sum(y[k] for k in common))


def write(name,rows):
    with (OUT / name).open('w') as file:
        writer = csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    plan = json.loads((OUT/'plan.json').read_text())
    zones = json.loads((ROOT/'cases/v4b.json').read_text())
    arms = plan['arms']
    rows, pairs, messages, errors = [], [], [], []
    for case,seed in plan['pairs']:
        reference = json.loads((ROOT/f'outputs/reference/{case}.json').read_text())
        traces, ports = {}, {}
        for arm in arms:
            path = OUT/arm/'mixed'/case/str(seed)/'trace.json'
            t = json.loads(path.read_text())
            assert (t['case'],t['seed'],t['group']) == (case,seed,'mixed')
            assert t['config'] == config_for(plan,arm)
            verify(t,zones[case])
            row, details = measure(t,reference)
            assert row['won']==(t['stop']=='win') and row['calls']<=100 and row['reviews']<=4
            notes = list(message_rows(t,reference,arm))
            messages.extend(notes)
            errors.extend(rejected_messages(t,arm))
            rows.append(dict(row | stats(t,reference) | communication(t,notes), group=arm))
            traces[arm] = t
            ports[arm] = {(d['source'],d['target']):d['outcome']=='correct'
                          for d in details if d.get('available')}
        for a,b in [*zip(arms,arms[1:]),('base','team')]:
            pairs.append(dict(case=case,seed=seed,left=a,right=b,
                              **pair(traces[a],traces[b],ports[a],ports[b])))
    if messages:
        write('messages.csv',messages)
    if errors:
        write('rejected.csv',errors)
    write('episodes.csv',rows)
    write('pairs.csv',pairs)
    totals = {}
    for arm in arms:
        subset = [r for r in rows if r['group']==arm]
        totals[arm] = dict(summarize(subset),stops=Counter(r['stop'] for r in subset))
        print(arm,len(subset),totals[arm]['stops'])
    (OUT/'summary.json').write_text(json.dumps(totals,indent=2))
    print('Replayed',len(rows),'episodes.')


if __name__=='__main__':
    main()
