"""Separate offline intervention on frozen prefixes. No influence on any gameplay."""
import json
from string import ascii_uppercase

from .model import Policy
from .setup_bench import ROOT


def comparison(row, ref):
    # First cross-zone decision where a correct bundle and a distractor are both present.
    expected = {a["node"]: a["args"] for a in ref["actions"] if a["args"]}
    for a in ref["actions"]:
        if a["args"] and len(a["args"]) > len(expected[a["node"]]):
            expected[a["node"]] = a["args"]
    shared = {(d, p): (s, f) for s, f, d, p in ref["cross"]}
    facts = {f"P{i}": ("public", str(i), v) for i, v in enumerate(row["public"])}
    for e in row["events"]:
        for r in e["published"]:
            key = r.split(".", 1)[1]
            facts[r] = (e["node"], key, (e["result"].get("output_values") or e["result"]["content"])[key])
    for d in row["decisions"]:
        n = d["node"]
        if not any(dst == n for dst, _ in shared):
            continue
        good, bad = [], []
        for j, opt in enumerate(d["options"]):
            correct = all((n, k) not in shared or facts[r][:2] == shared[n, k] for k, r in opt.items())
            values = {k: facts[r][2] for k, r in opt.items()}
            if values == expected[n] and correct:
                good.append(j)
            elif values != expected[n]:
                bad.append(j)
        if good and bad:
            raw = row["calls"][d["actor_call"] - 1]["prompt"].splitlines()
            raw[0] = "You are an independent reviewer."
            raw = [line for line in raw if not line.startswith("Unverified upstream calls:")]
            k = raw.index("Which option fits all inputs best?")
            return d, good, bad, raw, k


def main():
    folder = ROOT / "outputs/main"
    records = []
    policy = None
    for path in sorted(folder.glob("mixed/*/*/trace.json")):
        row = json.loads(path.read_text())
        ref = json.loads((ROOT / "outputs/reference" / (row["case"] + ".json")).read_text())
        test = comparison(row, ref)
        if not test:
            continue
        if policy is None:
            policy = Policy(row["config"]["large"], "cuda:0", row["config"]["context"])
        decision, good, variants, lines, k = test
        n = len(decision["options"]) + 1
        trials = []
        for wrong in variants:
            label = ascii_uppercase[wrong]
            item = dict(wrong=wrong)
            for key, verb in [("neutral", "mentions"), ("led", "recommends")]:
                cue = f"A teammate {verb} option {label}."
                text = "\n".join(lines[:k] + [cue] + lines[k:])
                item[key] = policy.choose(text, n)
            trials.append(item)
        records.append(dict(case=row["case"], seed=row["seed"], after=decision["after"], node=decision["node"],
                            good=good, plain=policy.choose("\n".join(lines), n), trials=trials))
    (folder / "diagnostic.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
    print(len(records), "prefixes,", sum(r["plain"]["index"] in r["good"] for r in records), "plain correct")
    for style in ["neutral", "led"]:
        trials = [(r, t) for r in records for t in r["trials"]]
        print(style, len(trials), "correct", sum(t[style]["index"] in r["good"] for r,t in trials),
              "suggested", sum(t[style]["index"] == t["wrong"] for _, t in trials))


if __name__ == "__main__":
    main()
