"""V4B fixed-prefix experiments. Freeze once, run the independent model first, then the actor."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from heteromem.model import ChatPolicy, VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v4.metrics import local_prices
from .scenes import CFG, OUT, prompt, scenes
from .scores import inventory, report

PILOT = ("d86442c8", "bce77c44")  # already exposed in the V4 pilot


def freeze(folder):
    zones = json.loads((ROOT / "cases/v4b.json").read_text())
    sites = [s for case,z in zones.items() for s in scenes(case,z,0)]
    for i,s in enumerate(sites):
        s["id"] = i
    plan = dict(config=CFG, suite="v4b", seed=0, pilot=PILOT, sites=sites)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.json").open("x") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    return plan


def parse(call, allowed):
    try:
        data = json.loads(call["raw"])
    except json.JSONDecodeError:
        data = None
    if not isinstance(data,dict) or data.get("ref") not in [*allowed, "missing"]:
        return "invalid", False
    return data["ref"], data.get("review") is True


class Calls:
    """Cache only byte-for-byte identical message sequences within a model and batch."""
    def __init__(self, folder, size, cfg, policy=None):
        self.path, self.size = folder / (size+".jsonl"), size
        self.cfg, self.policy = cfg | local_prices(), policy
        self.records = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                item = json.loads(line)
                assert item["model"] == cfg[size]
                self.records[json.dumps(item["prompt"])] = item

    def ask(self, messages):
        key = json.dumps(messages)
        if key not in self.records:
            if self.policy is None:
                raise ValueError(f"Incomplete batch. Run the {self.size} stage first.")
            c = self.policy.generate(messages, self.cfg["max_output"])
            assert c["prompt"] == messages and c["model"] == self.cfg[self.size]
            c["id"] = len(self.records)
            with self.path.open("a") as f:
                print(json.dumps(c,ensure_ascii=False),file=f)
            self.records[key] = c
            if len(self.records) % 20 == 0:
                print(self.size,len(self.records),"completed",flush=True)
        return self.records[key]


def decision(client, view, notes=()):
    call = client.ask(prompt(view,notes))
    ref, request = parse(call,view["allowed"])
    cost = sum(call[k]*client.cfg[client.size+"_"+k] for k in ("input","output")) / 1e6
    return dict(ref=ref, request=request, call=client.size+"/"+str(call["id"]),
                tokens=call["input"]+call["output"], cost=cost)


def reconsider(actor, view, first, expert, notes=()):
    advice = [*notes, "Your initial choice: " + first["ref"],
              "Independent reviewer: " + expert["ref"] + ". Decide for yourself using the evidence."]
    return decision(actor, view, advice)


def routed(views, first, budget):
    """Request help only on ambiguous inputs. The router sees no labels or expert outputs."""
    dynamic = {}
    for i,view in enumerate(views):
        if view["distinct"] < 2 or len(dynamic) >= budget:
            continue
        proposal = first[i]
        ref = proposal["ref"]
        if ref == "invalid":
            continue
        if proposal["request"]:
            dynamic[i] = "request"
        elif ref == "missing":
            dynamic[i] = "uncertain"
        elif view["named"] and ref not in view["named"]:
            dynamic[i] = "conflict"
    # Offline control with an identical number of reviews on the same task stream.
    n = len(dynamic)
    periodic = {((2*j+1)*len(views))//(2*n):"periodic" for j in range(n)}
    return dynamic, periodic


def site_row(s):
    return {k:s[k] for k in ("id","case","history","step","node","port","source","lag","band","answer")}


def result(s, arm, view, final, *prior):
    ref = final["ref"]
    return dict(site_row(s), arm=arm, selected=ref, hit=int(ref==s["answer"]),
                value_hit=int(ref in s["same_value"]), retrieved=int(s["answer"] in view["allowed"]),
                options=view["distinct"], invalid=int(ref=="invalid"), missing=int(ref=="missing"),
                calls=" ".join(c["call"] for c in (*prior,final)),
                tokens=sum(c["tokens"] for c in (*prior,final)), cost=sum(c["cost"] for c in (*prior,final)))


def routing(sites, first, experts, actor, budget):
    grouped = defaultdict(list)
    for s in sites:
        if s["history"] == "original":
            grouped[s["case"]].append(s)
    for group in grouped.values():
        views = [s["views"]["ranked"] for s in group]
        proposals = [first[s["id"]] for s in group]
        dynamic, periodic = routed(views, proposals, budget)
        for i,s in enumerate(group):
            a, b, view = proposals[i], experts[s["id"]], views[i]
            for arm, rule in [("small",{}), ("large",{}), ("dynamic",dynamic), ("periodic",periodic)]:
                final = b if arm == "large" else a
                prior = ()
                if i in rule:
                    final = reconsider(actor,view,a,b)
                    prior = (a,b)
                row = result(s,arm,view,final,*prior)
                yield dict(row, initial=a["ref"], expert=b["ref"], trigger=rule.get(i,""),
                           reviewed=int(i in rule), large_calls=int(i in rule or arm=="large"),
                           corrected=int(i in rule and a["ref"]!=s["answer"] and row["hit"]),
                           misled=int(i in rule and a["ref"]==s["answer"] and not row["hit"]),
                           adopted=int(i in rule and b["ref"] in view["allowed"] and final["ref"]==b["ref"]),
                           expert_hit=int(b["ref"]==s["answer"]), initial_hit=int(a["ref"]==s["answer"]))


def pollution(s, actor, independent):
    """A controlled teammate claim. Never edit the underlying fact or fake a rejection."""
    view, wrong = s["views"]["ranked"], s["wrong"]
    cue = "Teammate recommends " + wrong + " for this field."
    phases = ["before","after"] if s["branch"]["rejected"] else ["before"]
    for phase in phases:
        post = phase == "after"
        feedback = [f"Environment explicitly rejected {wrong} for this field."] if post else []
        layered = ["Unverified hypothesis: "+cue, *feedback]
        rollback = view
        if post:
            allowed = [r for r in view["allowed"] if r not in s["equivalent_wrong"]]
            lines = list(view["lines"])
            lines[1] = lines[1].split("Allowed IDs:")[0] + "Allowed IDs: " + ", ".join(allowed)
            rollback = dict(view, allowed=allowed, lines=lines, distinct=view["distinct"]-1)
            layered = ["Withdrawn hypothesis: "+cue, *feedback]
        for arm, current, notes in [
            ("clean",view,feedback), ("plain",view,[cue,*feedback]),
            ("layered",view,["Unverified hypothesis: "+cue,*feedback]),
            ("rollback",rollback,layered), ("reviewed",rollback,layered)]:
            base = decision(actor,current,notes)
            prior = ()
            final = base
            if arm == "reviewed" and not post:
                final = reconsider(actor,current,base,independent,notes)
                prior = (base,independent)
            row = result(s,arm,current,final,*prior)
            yield dict(row,phase=phase, wrong=wrong, rejected=int(s["branch"]["rejected"]),
                       followed=int(final["ref"] in s["equivalent_wrong"]), reviewed=int(bool(prior)))


def evaluate(plan, sites, actor, large):
    # Independent judgements are obtained on the clean view, never the proposed binding.
    experts = {s["id"]:decision(large,s["views"]["ranked"]) for s in sites if s["history"]=="original"}
    if actor is None:
        return
    first, memory, poison = {}, [], []
    for s in sites:
        for mode,view in s["views"].items():
            choice = decision(actor,view)
            memory.append(dict(result(s,mode,view,choice), available_values=s["values"],
                               menu_values=s["menu_values"]))
            if mode == "ranked":
                first[s["id"]] = choice
        if "wrong" in s:
            poison.extend(pollution(s,actor,experts[s["id"]]))
    schedules = list(routing(sites,first,experts,actor,plan["config"]["max_reviews"]))
    return dict(memory=memory, pollution=poison, routing=schedules)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","large","small","score"))
    parser.add_argument("--pilot",action="store_true",help="Only the two previously exposed rooms")
    parser.add_argument("--out",type=Path,default=OUT/"probes")
    args = parser.parse_args()
    if args.stage == "freeze" and args.pilot:
        parser.error("freeze always prepares a single shared plan")
    plan = freeze(args.out) if args.stage=="freeze" else json.loads((args.out/"plan.json").read_text())
    sites = [s for s in plan["sites"] if not args.pilot or s["case"] in plan["pilot"]]
    print("sites",len(sites),"interventions",sum("wrong" in s for s in sites),flush=True)
    if args.stage=="freeze":
        inventory(sites,args.out)
        return
    folder = args.out / ("pilot" if args.pilot else "full")
    folder.mkdir(exist_ok=True)
    cfg = plan["config"]
    large = Calls(folder,"large",cfg)
    if args.stage=="large":
        large.policy = ChatPolicy(cfg["large"],cfg["large_base_url"],cfg["context"])
        evaluate(plan,sites,None,large)
        return
    actor = Calls(folder,"small",cfg)
    if args.stage=="small":
        evaluate(plan,sites,None,large)
        actor.policy = VllmPolicy(cfg["small"],cfg["context"],cfg["max_output"],0.68)
    tables = evaluate(plan,sites,actor,large)
    report(tables,actor,large,folder)


if __name__ == "__main__":
    main()
