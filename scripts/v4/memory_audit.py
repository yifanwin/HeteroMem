"""Offline audit over subsets and permutations of the successful reference actions."""
import argparse
from copy import copy
import csv
import json

import yaml
import z3

from heteromem.environment import Room, question
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import Action, port_options
from heteromem.v4.context import actor_view
from heteromem.v4.episode import Episode
from heteromem.v4.metrics import outputs
from heteromem.v4.tasks import validate


OUT = ROOT / "outputs/qwen4-deepseek/v4-p0/rooms"
CFG = dict(yaml.safe_load((ROOT/"configs/v4.yaml").read_text()),profile="v4")


def step(ep, action, refs, visible):
    cmd = Action(action["op"],action["node"],refs)
    validate(cmd,action["role"],ep.room,ep.book,visible)
    d = dict(retrieved=visible)
    ep.decisions.append(d)
    ep.apply(action["role"],cmd,d)
    e = ep.book.events[-1]
    assert not e["error"] and e["args"] == action["args"], e
    return d


def baseline(case, zones, ref, seed):
    """Count allowed values and displayed bundles at each original handoff."""
    room = Room(case,zones,"reference-audit")
    ep = Episode(room,CFG,"mixed",dict(small=None,large=None),seed)
    book = ep.book
    sources = {(n,k):(src,f) for src,f,n,k in ref["cross"]}
    graph = json.loads(question(case).read_text())
    parents = {(e["target_id"],e["target_port"]):(e["source_id"],e["source_port"]) for e in graph["edges"]}
    deps, ports = {}, []
    for i,a in enumerate(ref["actions"],1):
        n, role = a["node"], a["role"]
        view = actor_view(ep,role,"")
        allowed = port_options(n,book.interfaces.get(n,{}),book,view.refs)
        if any((n,k) in sources for k in a["args"]):
            short = copy(ep)
            short.group = "recent"
            recent = port_options(n,book.interfaces[n],book,actor_view(short,role,"").refs)
        args = {}
        for k,v in a["args"].items():
            src = parents.get((n,k))
            ids = allowed[k]
            matches = [r for r in ids if book.facts[r].value == v and
                       (not src or (book.facts[r].node,book.facts[r].port)==src)]
            args[k] = matches[0]
            if (n,k) not in sources:
                continue
            last = max(int(r.split(".")[0][1:]) for r in matches)
            rows = [row for row in view.candidates.get(n,[]) if row.keys()==a["args"].keys()]
            candidates = {book.facts[row[k]].value for row in rows}
            ports.append(dict(case=case,seed=seed,step=i,node=n,port=k,source=".".join(src),
                              lag=i-last, allowed_ids=len(ids),values=len({book.facts[r].value for r in ids}),
                              menu_values=len(candidates),menu_hit=int(v in candidates),
                              recent_source=int(bool(set(recent[k]).intersection(matches))),
                              recent_value=int(any(book.facts[r].value==v for r in recent[k])),
                              alternatives=sum(book.facts[r].value==v and r not in matches for r in ids)))
        d = step(ep,a,args,view.refs)
        for _,node in d.get("revealed",[]):
            deps[node] = i
    assert len(ports)==len(sources)
    answer = next(iter(outputs(ref["actions"][-1]).values()))
    actions = ref["actions"]+[dict(node=room.goal,role=zones[room.goal],op="submit_answer",args={"answer":answer})]
    return book, actions, deps, ports


def suppliers(book,actions):
    """All matching legal IDs, including later producers which might be scheduled earlier."""
    possible = {}
    for i,a in enumerate(actions,1):
        n = a["node"]
        if a["op"]=="submit_answer":
            opts = {"answer":list(book.facts)}
        else:
            opts = port_options(n,book.interfaces[n],book,list(book.facts))
        for k,v in a["args"].items():
            possible[i,k] = [r for r in opts[k] if book.facts[r].value==v]
    return possible


def origin(r):
    return 0 if r.startswith("P") else int(r.split(".")[0][1:])


class Schedule:
    """A positive position selects an action. Zero omits it. Idle gaps can be compressed."""
    def __init__(self, actions, deps, possible):
        self.actions = actions
        self.pos = {i:z3.Int(f"step_{i}") for i in range(1,len(actions)+1)}
        self.solver = z3.Solver()
        self.solver.set(timeout=12000,random_seed=0)
        s,t = self.solver,self.pos
        end = t[len(actions)]
        s.add(end>0, end<=len(actions))
        s.add(z3.Distinct(*[z3.If(x>0,x,-i) for i,x in t.items()]))
        inspections = {a["node"]:i for i,a in enumerate(actions,1) if a["op"]=="investigate"}
        for i,a in enumerate(actions,1):
            n = a["node"]
            s.add(t[i]>=0,t[i]<=end)
            parents = []
            if a["op"] in ("tool_call","use_item"):
                parents.append(inspections[n])
            if n in deps:
                parents.append(deps[n])
            for j in parents:
                s.add(z3.Implies(t[i]>0,z3.And(t[j]>0,t[j]<t[i])))
        self.window = z3.Int("window")
        self.cross_window = z3.Int("cross_window")
        self.used = z3.Sum([z3.If(p>0,1,0) for p in t.values()])
        self.selected = {}
        for (i,k),ids in possible.items():
            sel = self.selected[i,k] = z3.Int(f"source_{i}_{k}")
            choices = []
            for index,r in enumerate(ids):
                j = origin(r)
                rules = [sel==index]
                if j:
                    lag=t[i]-t[j]
                    rules.extend([t[j]>0,lag>0,lag<=self.window])
                    if actions[j-1]["role"]!=actions[i-1]["role"]:
                        rules.append(lag<=self.cross_window)
                choices.append(z3.And(*rules))
            s.add(z3.Implies(t[i]>0,z3.Or(*choices)))
        self.possible = possible

    def solve(self,*extra):
        result = self.solver.check(*extra)
        if result==z3.unknown:
            raise RuntimeError(self.solver.reason_unknown())
        if result==z3.unsat:
            return None
        m=self.solver.model()
        order=sorted((m.eval(x).as_long(),i) for i,x in self.pos.items() if m.eval(x).as_long())
        return [(i,{k:self.possible[i,k][m.eval(self.selected[i,k]).as_long()]
                    for k in self.actions[i-1]["args"]}) for _,i in order]

    def fix_reference(self, book):
        # All original operations and their exact original references remain mandatory.
        for i,e in enumerate(book.events,1):
            self.solver.add(self.pos[i]>0)
            for k,r in e["refs"].items():
                self.solver.add(self.selected[i,k]==self.possible[i,k].index(r))
        self.solver.add(self.selected[len(self.actions),"answer"]==
                        self.possible[len(self.actions),"answer"].index(book.events[-1]["published"][0]))

    def minimum(self, expression):
        lo,hi=0,len(self.actions)
        while lo<hi:
            mid=(lo+hi)//2
            if self.solve(expression<=mid):
                hi=mid
            else:
                lo=mid+1
        return lo, self.solve(expression<=lo)


def replay(case,zones,actions,order,group):
    room = Room(case,zones,"witness")
    ep = Episode(room,CFG,group,dict(small=None,large=None),0)
    ids,records={},[]
    for i,args in order:
        a = actions[i-1]
        refs={k:ids[r] if origin(r) else r for k,r in args.items()}
        view=actor_view(ep,a["role"],"")
        step(ep,a,refs,view.refs)
        e=ep.book.events[-1]
        for r in e["published"]:
            ids[f"E{i}."+r.split(".",1)[1]]=r
        records.append(dict(reference_step=i,event=e["id"],role=a["role"],node=a["node"],op=a["op"],
                            inputs=refs,published=e["published"],is_win=e["result"].get("is_win",False)))
    assert records[-1]["is_win"]
    return records


class ScriptedPolicy:
    """Only for checking schedulability. The offline script knows the proposed path."""
    def __init__(self, records):
        self.records = records
        self.cursor = 0

    def generate(self, messages, limit):
        a = self.records[self.cursor]
        if not messages[0]["content"].startswith("You control station "+a["role"]+"."):
            return {"raw":'{"action":"wait"}'}
        self.cursor += 1
        return dict(raw=json.dumps(dict(action=a["op"],node_id=a["node"],arguments=a["inputs"])))


def scheduled(case,zones,records,seed,group):
    policy=ScriptedPolicy(records)
    ep=Episode(Room(case,zones,"scheduled"),CFG,group,dict(small=policy,large=None),seed)
    stop=ep.play()
    assert stop=="win" and not any("invalid" in d for d in ep.decisions), (case,stop)
    assert len(ep.book.events)==len(records) and not ep.reviewed
    return len(ep.calls)


def audit(case,zones,ref=None):
    if ref is None:
        ref=json.loads((ROOT/"outputs/reference"/(case+".json")).read_text())
    book,actions,deps,ports=baseline(case,zones,ref,0)
    possible=suppliers(book,actions)
    plan=Schedule(actions,deps,possible)
    results={}
    witnesses={}
    for name,expr in [("steps",plan.used),("cross_window",plan.cross_window),("window",plan.window)]:
        value,order=plan.minimum(expr)
        results[name]=value
        group="recent" if name=="window" and value<=CFG["recent"] else "mixed"
        witnesses[name]=replay(case,zones,actions,order,group)
    for p in ports:
        i,k=p["step"],p["port"]
        different=[plan.selected[i,k]==j for j,r in enumerate(possible[i,k])
                   if book.facts[r].node+"."+book.facts[r].port!=p["source"]]
        skip = plan.solve(plan.pos[i]==0)
        alt = plan.solve(plan.pos[i]>0,z3.Or(*different)) if different else None
        p.update(skip_target=int(bool(skip)),other_source=int(bool(alt)))
        for label,order in [("skip",skip),("alternate",alt)]:
            if order:
                witnesses[f"{p['node']}.{k}.{label}"]=replay(case,zones,actions,order,"mixed")
    plan.fix_reference(book)
    full_min,full=plan.minimum(plan.window)
    reordered_group="recent" if full_min<=CFG["recent"] else "mixed"
    witnesses["reorder_only"]=replay(case,zones,actions,full,reordered_group)
    full_cross,order=plan.minimum(plan.cross_window)
    witnesses["reorder_cross"]=replay(case,zones,actions,order,"mixed")
    window_group="recent" if results["window"]<=CFG["recent"] else "mixed"
    for label,group in [("steps","mixed"),("window",window_group),("reorder_only",reordered_group)]:
        witnesses[label+"_turns"]=[scheduled(case,zones,witnesses[label],s,group) for s in range(3)]
    baseline_lag=max(i-origin(r) for i,e in enumerate(book.events,1) for r in e["refs"].values() if origin(r))
    variants = ports[:]
    for seed in (1,2):
        other=baseline(case,zones,ref,seed)[3]
        for p,q in zip(ports,other,strict=True):
            assert (p["node"],p["port"])==(q["node"],q["port"])
            q.update(skip_target=p["skip_target"],other_source=p["other_source"])
        variants.extend(other)
    aged=[p for p in ports if p["lag"]>CFG["recent"]]
    row=dict(case=case,tier=ref["tier"],reference_steps=len(actions)-1,ports=len(ports),
             long=len(aged),single=sum(p["values"]==1 for p in ports),
             multi_long=sum(p["values"]>1 for p in aged),
             menu_single=sum(p["menu_values"]==1 for p in ports),
             menu_multi_long=sum(p["menu_values"]>1 for p in aged),
             avoidable=sum(bool(p["skip_target"] or p["other_source"]) for p in ports),
             shortest=results["steps"]-1,cross_window=results["cross_window"],window=results["window"],
             fixed_lag=baseline_lag,reorder_only=full_min,reorder_cross=full_cross,turns=max(witnesses["reorder_only_turns"]))
    return row, variants, witnesses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4b", action="store_true")
    suite = "v4b" if parser.parse_args().v4b else "v4"
    output = OUT.parents[1] / "v4b/rooms" if suite == "v4b" else OUT
    output.mkdir(exist_ok=True,parents=True)
    summary,ports=[],[]
    for case,zones in json.loads((ROOT/f"cases/{suite}.json").read_text()).items():
        row,variants,witnesses=audit(case,zones)
        print(*row.values(),flush=True)
        summary.append(row)
        ports.extend(variants)
        (output/(case+".json")).write_text(json.dumps(witnesses,ensure_ascii=False,indent=2))
    for name,rows in [("summary",summary),("ports",ports)]:
        with (output/(name+".csv")).open("w") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
