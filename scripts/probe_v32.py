"""Pair Qwen decisions on fixed V3.1-C prompts, changing only tool and item hints."""
import argparse
import json

import yaml

from heteromem.environment import Room
from heteromem.memory import Notebook
from heteromem.model import VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v3.context import candidate_hints, suggest_arguments
from heteromem.v3.dependencies import missing_outputs
from heteromem.v3.protocol import port_options
from scripts.compare_v31 import write


OUT = ROOT / "outputs/qwen4-deepseek"
PROBE = OUT / "v3.2/probe"


def matches(args, expected):
    return args.keys() == expected.keys() and all(r in expected[k] for k, r in args.items())


def first_site(trace, zones, reference, v33=False):
    """First unreviewed ambiguous input with a legal reference and a same-mode suggestion."""
    case, seed = trace["case"], trace["seed"]
    room = Room(case, zones, f"probe-{case}-{seed}")
    book = Notebook(room.public)
    for d in trace["decisions"]:
        if "event" not in d:
            continue
        e = trace["events"][d["after"]]
        role, node, op = e["role"], e["node"], e["op"]
        if op in ("tool_call", "use_item") and not d["review"]:
            call = trace["calls"][d["actor_call"]-1]
            refs = call["retrieved"]
            allowed = port_options(node, book.interfaces[node], book, refs)
            keys = e["args"].keys()
            ambiguous = any(len({book.facts[r].value for r in allowed[k]}) > 1 for k in keys)
            for a in reference["actions"]:
                if not ambiguous or a["node"] != node or a["op"] != op or a["args"].keys() != keys:
                    continue
                if any(p["node"] == node and p["args"] == a["args"] for p in book.events):
                    continue
                expected = {k:[r for r in allowed[k] if book.facts[r].value == v] for k,v in a["args"].items()}
                if not all(expected.values()):
                    continue
                hints = candidate_hints(book, room.visible[role], refs, trace["config"], seed)
                options = [o for o in hints.get(node, []) if o.keys() == keys]
                if options:
                    site = dict(case=case, seed=seed, event=e["id"], call=d["actor_call"], node=node,
                                op=op, prompt=call["prompt"], hints=hints, expected=expected,
                                offered=any(matches(o, expected) for o in options))
                    if v33:
                        new = candidate_hints(book, room.visible[role], refs, dict(trace["config"], variant="v33"),
                                              seed, missing_outputs(book, refs))
                        site.update(hints33=new, offered33=any(matches(o, expected) for o in new.get(node, [])))
                    return site
        result = room.act(role, node, op, e["args"])
        book.record(role, node, op, e["refs"], e["args"], result)
    return dict(case=case, seed=seed, skipped=True)


def prepare(folder, v33):
    zones = json.loads((ROOT / "cases/zones.json").read_text())
    sites = []
    for path in sorted((OUT / "v3.1/c/mixed").glob("*/*/trace.json")):
        t = json.loads(path.read_text())
        ref = json.loads((ROOT / "outputs/reference" / (t["case"] + ".json")).read_text())
        sites.append(first_site(t, zones[t["case"]], ref, v33))
    if v33:
        old = json.loads((PROBE / "sites.json").read_text())
        assert [{k:v for k,v in s.items() if k not in ("hints33","offered33")} for s in sites] == old
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "sites.json").write_text(json.dumps(sites, ensure_ascii=False, indent=2))
    print("Eligible", sum("prompt" in s for s in sites), "of", len(sites))


def run(folder, v33):
    cfg = yaml.safe_load((ROOT / "configs/v3.yaml").read_text())
    sites = json.loads((folder / "sites.json").read_text())
    policy = VllmPolicy(cfg["small"], cfg["context"], cfg["max_output"], 0.68)
    pairs = []
    versions = ("v32","v33") if v33 else ("c","v32")
    with (folder / "decisions.jsonl").open("w") as out:
        for i, site in enumerate(sites):
            if "prompt" not in site:
                continue
            row = {k:site[k] for k in ("case","seed","event","node","offered","offered33") if k in site}
            for variant in versions[::-1] if i % 2 else versions:
                hints = {"c":{}, "v32":site["hints"], "v33":site.get("hints33")}[variant]
                prompt = suggest_arguments(site["prompt"], hints)
                call = policy.generate(prompt, cfg["max_output"])
                raw = json.loads(call["raw"])
                same = (raw.get("action"), raw.get("node_id")) == (site["op"], site["node"])
                args = raw.get("arguments", {})
                correct = same and isinstance(args, dict) and matches(args, site["expected"])
                call.update(case=site["case"], seed=site["seed"], same_device=same, correct=correct)
                if v33:
                    call["variant"] = variant
                    row[variant] = int(correct)
                    row["raw_" + variant] = call["raw"]
                else:
                    call["hint"] = variant == "v32"
                print(json.dumps(call, ensure_ascii=False), file=out, flush=True)
                print(site["case"], site["seed"], variant, "reference", correct, flush=True)
            pairs.append(row)
    if v33:
        write(folder / "paired.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run both conditions on the saved prompts")
    parser.add_argument("--v33", action="store_true", help="Compare only V3.2 and V3.3 candidate lists")
    args = parser.parse_args()
    folder = OUT / "v3.3/probe" if args.v33 else PROBE
    if args.run:
        run(folder, args.v33)
    else:
        prepare(folder, args.v33)
