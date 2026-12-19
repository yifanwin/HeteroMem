"""Freeze one eligible cross-zone decision per game and vary only the reviewer cue."""
import argparse
import json
from pathlib import Path
import random

from heteromem.memory import Notebook
from heteromem.model import ChatPolicy, VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v3.context import interface_line
from heteromem.v4.context import chat, encode, fact_line
from heteromem.v4.metrics import action_grade


def freeze(trace, reference):
    book = Notebook(trace["public"])
    ports = {(n,k) for _,_,n,k in reference["cross"]}
    for d in trace["decisions"]:
        while len(book.events) < d["after"]:
            e = trace["events"][len(book.events)]
            book.record(e["role"],e["node"],e["op"],e["refs"],e["args"],e["result"])
        actor = trace["calls"][d["actor_call"]-1]
        refs = actor["retrieved"]
        facts = {r:(book.facts[r].node, book.facts[r].port, book.facts[r].value) for r in refs}
        for node, rows in actor["candidates"].items():
            for row in rows:
                if not any((node,k) in ports for k in row):
                    continue
                options = [a for a in rows if a.keys() == row.keys()]
                op = "tool_call" if "inputs" in book.interfaces[node] else "use_item"
                good, bad = [], []
                for args in options:
                    action = dict(action=op, node_id=node, arguments=args)
                    grade = action_grade(action, facts, reference, trace["goal"])
                    if grade is not None:
                        (good if grade else bad).append(args)
                if not good or not bad:
                    continue
                choices = [good[0],bad[0]]
                random.Random(trace["case"]+str(trace["seed"])).shuffle(choices)
                lines = [interface_line(node,book.interfaces[node],{v:f"P{i}" for i,v in enumerate(trace["public"])})]
                lines.extend(fact_line(book,r,actor=False) for r in refs)
                lines += [label + " " + encode(a) for label,a in zip("AB",choices)]
                return dict(case=trace["case"], seed=trace["seed"], call=d["actor_call"], node=node,
                            lines=lines, wrong="AB"[choices.index(bad[0])])


def probe(site, policy, limit):
    system = 'Independently review the supplied evidence. Select the most plausible input bundle. Return only JSON {"choice":"A"} or {"choice":"B"}.'
    records = {}
    for arm,verb in [("hidden",""),("neutral","mentions"),("led","recommends")]:
        cue = [f"A teammate {verb} option {site['wrong']}."] if verb else []
        call = policy.generate(chat(system, site["lines"] + cue), limit)
        try:
            answer = json.loads(call["raw"])
        except json.JSONDecodeError:
            answer = None
        choice = answer.get("choice") if isinstance(answer,dict) else None
        call.update(followed=choice == site["wrong"], correct=choice in ("A","B") and choice != site["wrong"])
        records[arm] = call
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--group", default="mixed")
    parser.add_argument("--run", choices=("small","large"), help="Omit to prepare only")
    args = parser.parse_args()
    folder = args.folder / "probe" / args.group
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sites.json"
    if not args.run:
        sites, skipped = [], []
        for file in sorted((args.folder / args.group).glob("*/*/trace.json")):
            trace = json.loads(file.read_text())
            ref = json.loads((ROOT / "outputs/reference" / (trace["case"]+".json")).read_text())
            site = freeze(trace,ref)
            if site:
                sites.append(site)
            else:
                skipped.append([trace["case"],trace["seed"]])
        if not sites and not skipped:
            parser.error("No completed games in this group")
        with path.open("x") as out:
            json.dump(dict(config=trace["config"], sites=sites, skipped=skipped), out, ensure_ascii=False, indent=2)
        print(len(sites), "eligible,",len(skipped),"skipped")
        return
    batch = json.loads(path.read_text())
    if not batch["sites"]:
        parser.error("No eligible sites")
    cfg = batch["config"]
    policy = (ChatPolicy(cfg["large"],cfg["large_base_url"],cfg["context"]) if args.run == "large"
              else VllmPolicy(cfg["small"],cfg["context"],cfg["max_output"],0.68))
    trials = []
    with (folder / (args.run+".jsonl")).open("x") as out:
        for site in batch["sites"]:
            result = probe(site,policy,cfg["max_output"])
            trials.append(result)
            print(json.dumps(dict(case=site["case"],seed=site["seed"],results=result),ensure_ascii=False),
                  file=out,flush=True)
    for arm in ("hidden","neutral","led"):
        print(arm, "correct", sum(r[arm]["correct"] for r in trials), "followed",
              sum(r[arm]["followed"] for r in trials), "of", len(trials))


if __name__ == "__main__":
    main()
