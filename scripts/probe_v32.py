"""Pair Qwen decisions on fixed V3.1-C prompts, changing only tool and item hints."""
import argparse
import json

import yaml

from heteromem.environment import Room
from heteromem.memory import Notebook
from heteromem.model import VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v3.context import candidate_hints, suggest_arguments
from heteromem.v3.protocol import port_options


OUT = ROOT / "outputs/qwen4-deepseek"
PROBE = OUT / "v3.2/probe"


def matches(args, expected):
    return args.keys() == expected.keys() and all(r in expected[k] for k, r in args.items())


def first_site(trace, zones, reference):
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
                    return dict(case=case, seed=seed, event=e["id"], call=d["actor_call"], node=node,
                                op=op, prompt=call["prompt"], hints=hints, expected=expected,
                                offered=any(matches(o, expected) for o in options))
        result = room.act(role, node, op, e["args"])
        book.record(role, node, op, e["refs"], e["args"], result)
    return dict(case=case, seed=seed, skipped=True)


def prepare():
    zones = json.loads((ROOT / "cases/zones.json").read_text())
    sites = []
    for path in sorted((OUT / "v3.1/c/mixed").glob("*/*/trace.json")):
        t = json.loads(path.read_text())
        ref = json.loads((ROOT / "outputs/reference" / (t["case"] + ".json")).read_text())
        sites.append(first_site(t, zones[t["case"]], ref))
    PROBE.mkdir(exist_ok=True, parents=True)
    (PROBE / "sites.json").write_text(json.dumps(sites, ensure_ascii=False, indent=2))
    print("Eligible", sum("prompt" in s for s in sites), "of", len(sites))


def run():
    cfg = yaml.safe_load((ROOT / "configs/v3.yaml").read_text())
    sites = json.loads((PROBE / "sites.json").read_text())
    policy = VllmPolicy(cfg["small"], cfg["context"], cfg["max_output"], 0.68)
    with (PROBE / "decisions.jsonl").open("w") as out:
        for i, site in enumerate(sites):
            if "prompt" not in site:
                continue
            for hint in (bool(i % 2), not bool(i % 2)):
                prompt = suggest_arguments(site["prompt"], site["hints"] if hint else {})
                call = policy.generate(prompt, cfg["max_output"])
                raw = json.loads(call["raw"])
                same = (raw.get("action"), raw.get("node_id")) == (site["op"], site["node"])
                args = raw.get("arguments", {})
                correct = same and isinstance(args, dict) and matches(args, site["expected"])
                call.update(case=site["case"], seed=site["seed"], hint=hint, same_device=same, correct=correct)
                print(json.dumps(call, ensure_ascii=False), file=out, flush=True)
                print(site["case"], site["seed"], "hints", hint, "reference", correct, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run both conditions on the saved prompts")
    if parser.parse_args().run:
        run()
    else:
        prepare()
