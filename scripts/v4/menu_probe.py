"""Re-evaluate the first eligible V4B request in each original mixed episode."""
import argparse
from collections import Counter
from dataclasses import asdict
import json

from heteromem.audit import ReplayPolicy
from heteromem.environment import Room
from heteromem.model import VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import parse
from heteromem.v4.context import actor_view
from heteromem.v4.episode import Episode
from heteromem.v4.metrics import action_grade
from heteromem.v4.tasks import validate
from scripts.v4.demand import BASE, OUT
from scripts.v4.paired import bundles


class ProbeEpisode(Episode):
    site = None
    responses = None

    def call(self, role, *, advice=""):
        if self.site or advice or not self.requests:
            return super().call(role, advice=advice)
        self.cfg["variant"] = "demand"
        view = actor_view(self, role, "")
        self.cfg.pop("variant")
        old = super().call(role, advice=advice)
        call = self.calls[-1]
        if view.messages != call["prompt"]:
            assert view.refs == call["retrieved"] and view.candidates == call["candidates"]
            self.site = dict(call=len(self.calls), role=role, base=call["prompt"], demand=view.messages)
            if self.responses is not None:
                self.site.update(self.score(view))
        return old

    def score(self, view):
        role = self.site["role"]
        modes = {(t.node, t.op, frozenset(t.inputs)) for t in view.tasks
                 if any((role, t.node, field) in self.requests for field in t.outputs)}
        sources = {(n, k): (src, f) for src, f, n, k in self.reference["cross"]}
        targets = [a for a in self.reference["actions"]
                   if (a["node"], a["op"], frozenset(a["args"])) in modes]
        scores = dict(reference_mode=bool(targets),
                      feasible=any(bundles(self, a, sources, view.refs)[0] for a in targets))
        facts = {k: (v.node, v.port, v.value) for k, v in self.book.facts.items()}
        scores["suggested"] = any(
            action_grade(dict(node_id=node, action=op, arguments=args), facts, self.reference, self.room.goal)
            for node, op, fields in modes for args in view.candidates.get(node, []) if args.keys() == fields)
        for arm, result in self.responses.items():
            if arm == "purpose":
                assert result["prompt"][0] == self.site["base"][0]
                assert result["prompt"][1]["content"].endswith(self.site["base"][1]["content"])
            else:
                assert result["prompt"] == self.site["demand" if arm == "demand" else "base"]
            try:
                action = parse(result["raw"])
                validate(action, role, self.room, self.book, view.refs)
            except ValueError:
                scores[arm] = "invalid"
                continue
            serves = (action.node_id, action.action, frozenset(action.arguments)) in modes
            grade = action_grade(asdict(action), facts, self.reference, self.room.goal) if serves else None
            scores[arm] = ("match" if grade else "other_input") if serves else "other_task"
        return scores


def replay(responses=None):
    zones = json.loads((ROOT / "cases/v4b.json").read_text())
    sites = {}
    for path in sorted((BASE / "mixed").glob("*/*/trace.json")):
        trace = json.loads(path.read_text())
        case, seed, cfg = trace["case"], trace["seed"], trace["config"]
        key = f"{case}/{seed}"
        calls = iter(trace["calls"])
        policies = {s: ReplayPolicy(calls, cfg[s], cfg["context"]) for s in ("small", "large")}
        ep = ProbeEpisode(Room(case, zones[case], "menu"), cfg, "mixed", policies, seed)
        if responses is not None:
            ep.reference = json.loads((ROOT / f"outputs/reference/{case}.json").read_text())
            ep.responses = responses.get(key, {})
        ep.play()
        if ep.site:
            sites[key] = ep.site
    return sites


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run", "score"))
    stage = parser.parse_args().stage
    plan, answers = OUT / "menu.json", OUT / "answers.jsonl"
    if stage == "freeze":
        sites = replay()
        print(len(sites), "eligible episodes")
        with plan.open("x") as f:
            json.dump(sites, f, ensure_ascii=False)
    elif stage == "run":
        sites = json.loads(plan.read_text())
        cfg = json.loads(next((BASE / "mixed").glob("*/*/trace.json")).read_text())["config"]
        model = VllmPolicy(cfg["small"], cfg["context"], cfg["max_output"], 0.68)
        model.choose("Choose A or B.", 2)
        with answers.open("x") as f:
            for i, (key, site) in enumerate(sites.items()):
                arms = ["base", "demand", "repeat"]
                shift = i % 3
                results = {arm: model.generate(site["base" if arm == "repeat" else arm], cfg["max_output"])
                           for arm in arms[shift:] + arms[:shift]}
                print(json.dumps([key, results], ensure_ascii=False), file=f, flush=True)
                print(i + 1, key, flush=True)
    else:
        responses = dict(json.loads(line) for line in answers.read_text().splitlines())
        sites = replay(responses)
        assert sites.keys() == responses.keys()
        print("Reference operation available / suggested:",
              sum(s["feasible"] for s in sites.values()), sum(s["suggested"] for s in sites.values()))
        for arm in ("base", "demand", "repeat"):
            print(arm, Counter(s[arm] for s in sites.values()))
        (OUT / "menu_scores.json").write_text(json.dumps(sites, indent=2))


if __name__ == "__main__":
    main()
