"""Single-step V3.3 actor probes. Never pass reference actions to the model."""
import argparse
import json
import re

from heteromem.environment import Room
from heteromem.memory import Notebook
from heteromem.model import VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import check, parse
from scripts.compare_v31 import write


BASE = ROOT / "outputs/qwen4-deepseek/v3.3"
OUT = BASE / "prompt_probe"
ARMS = ("original", "system", "priority", "system_priority", "remove_repeats")
PRIORITY = (
    "First consider submitting a supported goal answer. Otherwise, if your station has NEW "
    "entities, prefer investigating one before trying more inputs on inspected devices. "
    "An unopened interface must be investigated before use. Skip previously executed inputs "
    "even when listed. Suggestions apply only after choosing a task."
)
EXAMPLES = {("25a3ba06", 0): 88, ("041d7853", 0): 66}


def repeated_lines(prompt, history):
    result = []
    for line in prompt.splitlines():
        if not line.startswith(('{"action":"tool_call"', '{"action":"use_item"')) or "REF" in line:
            continue
        obj = json.loads(line)
        if any(e["node"] == obj["node_id"] and e["op"] == obj["action"]
               and e["refs"] == obj["arguments"] and not e["result"].get("investigate_hints")
               for e in history):
            result.append(line)
    return result


def prepare():
    sites, counts = [], dict(decisions=0, shown=0, rejected=0, copied=0)
    for path in sorted((BASE / "mixed").glob("*/*/trace.json")):
        trace = json.loads(path.read_text())
        case, seed = trace["case"], trace["seed"]
        selected = False
        for d in trace["decisions"]:
            idx = d.get("final_call", d["actor_call"])
            call = trace["calls"][idx-1]
            prompt = call["prompt"]
            stale = repeated_lines(prompt, trace["events"][:d["after"]])
            counts["decisions"] += 1
            counts["shown"] += bool(stale)
            if "already executed" in d.get("invalid", ""):
                counts["rejected"] += 1
                counts["copied"] += json.loads(call["raw"]) in [json.loads(line) for line in stale]
            new = re.findall(r"^(\S+) NEW ", prompt, re.M)
            eligible = not selected and idx >= 50 and not d["review"] and new and stale
            example = EXAMPLES.get((case, seed)) == idx
            if eligible or example:
                sites.append(dict(case=case, seed=seed, call=idx, new=new, stale=stale,
                                  cohort="paired" if eligible else "example", prompt=prompt))
                selected = selected or bool(eligible)
    OUT.mkdir(exist_ok=True)
    (OUT / "sites.json").write_text(json.dumps(sites, indent=2, ensure_ascii=False))
    print(counts, "paired", sum(s["cohort"] == "paired" for s in sites), "total", len(sites))


def messages(site, arm):
    prompt = site["prompt"]
    if arm == "remove_repeats":
        prompt = "\n".join(line for line in prompt.splitlines() if line not in site["stale"])
    split = prompt.index("\nYou control station ")
    rules, state = prompt[:split], prompt[split+1:]
    if "priority" in arm:
        rules += "\n" + PRIORITY
    if "system" in arm:
        return [dict(role="system", content=rules), dict(role="user", content=state)]
    return [dict(role="user", content=rules + "\n" + state)]


def run():
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    sites = json.loads((OUT / "sites.json").read_text())
    cfg = json.loads(next((BASE / "mixed").glob("*/*/trace.json")).read_text())["config"]
    policy = VllmPolicy(cfg["small"], cfg["context"], cfg["max_output"], 0.68)
    params = SamplingParams(temperature=0, max_tokens=cfg["max_output"],
                            structured_outputs=StructuredOutputsParams(json_object=True))
    rows = []
    with (OUT / "decisions.jsonl").open("w") as file:
        for i, site in enumerate(sites):
            row = {k: site[k] for k in ("case", "seed", "call", "cohort")}
            offset = i % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                chat = messages(site, arm)
                result, = policy.engine.chat(chat, sampling_params=params,
                                             chat_template_kwargs={"reasoning_effort": "off"},
                                             use_tqdm=False)
                output = result.outputs[0]
                assert len(result.prompt_token_ids) <= cfg["context"]
                call = dict(case=site["case"], seed=site["seed"], call=site["call"], arm=arm,
                            messages=chat, raw=output.text, input=len(result.prompt_token_ids),
                            output=len(output.token_ids), finish=output.finish_reason)
                print(json.dumps(call, ensure_ascii=False), file=file, flush=True)
                action = json.loads(output.text)
                row[arm] = int(action.get("action") == "investigate" and not action.get("arguments")
                               and action.get("node_id") in site["new"])
                row[arm + "_raw"] = output.text
            rows.append(row)
            print(i+1, site["case"], site["seed"], [row[a] for a in ARMS], flush=True)
    write(OUT / "paired.csv", rows)


def score():
    """Validate proposals at the frozen prefix, without executing new actions."""
    zones = json.loads((ROOT / "cases/zones.json").read_text())
    sites = json.loads((OUT / "sites.json").read_text())
    outputs = [json.loads(line) for line in (OUT / "decisions.jsonl").read_text().splitlines()]
    calls = {(c["case"], c["seed"], c["call"], c["arm"]): c for c in outputs}
    assert len(calls) == len(outputs) == len(sites) * len(ARMS)
    rows = []
    for site in sites:
        case, seed, idx = site["case"], site["seed"], site["call"]
        trace = json.loads((BASE / "mixed" / case / str(seed) / "trace.json").read_text())
        original = trace["calls"][idx-1]
        assert original["prompt"] == site["prompt"]
        decision = next(d for d in trace["decisions"] if d["actor_call"] == idx)
        room = Room(case, zones[case], "probe")
        book = Notebook(room.public)
        for e in trace["events"][:decision["after"]]:
            result = room.act(e["role"], e["node"], e["op"], e["args"])
            assert book.record(e["role"], e["node"], e["op"], e["refs"], e["args"], result) == e
        for arm in ARMS:
            c = calls[case, seed, idx, arm]
            assert c["messages"] == messages(site, arm)
            status = "other"
            try:
                a = parse(c["raw"])
                check(a, original["role"], room, book, original["retrieved"])
                args = book.expand(a.node_id, a.arguments)
                if any(e["op"] == a.action and e["node"] == a.node_id and e["args"] == args
                       and not e["result"].get("investigate_hints") for e in book.events):
                    status = "repeat"
                elif a.action == "investigate" and a.node_id in site["new"]:
                    status = "investigate_new"
            except ValueError as exc:
                status = "invalid: " + str(exc)
            rows.append(dict(case=case, seed=seed, call=idx, cohort=site["cohort"], arm=arm,
                             status=status, matches_old=int(c["raw"] == original["raw"]),
                             tokens=c["input"] + c["output"]))
    write(OUT / "checks.csv", rows)
    for arm in ARMS:
        scores = [r["status"] for r in rows if r["cohort"] == "paired" and r["arm"] == arm]
        print(arm, "NEW", scores.count("investigate_new"), "repeat", scores.count("repeat"),
              "other invalid", sum(s.startswith("invalid") for s in scores), "of", len(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run Qwen on the saved sites")
    mode.add_argument("--score", action="store_true", help="Replay prefixes and check proposed actions")
    args = parser.parse_args()
    if args.run:
        run()
    elif args.score:
        score()
    else:
        prepare()
