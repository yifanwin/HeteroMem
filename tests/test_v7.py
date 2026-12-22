"""V7 uncertainty, memory and captain replay tests using only CPU fixtures."""
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from heteromem.audit import verify
from heteromem.environment import Room
from heteromem.memory import Fact
from heteromem.model import choice_confidence
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import Action
from heteromem.v4 import captain, numbered
from heteromem.v4.episode import Episode
from heteromem.v4.frontier import Menu
from scripts.batch import run
from scripts.v6 import audit_score
from scripts.v7 import OUT, VERSION, freeze

CASE = "420a410f"
ZONES = json.loads((ROOT / "cases/v4b.json").read_text())[CASE]


class Model:
    def __init__(self, name, data, **fields):
        self.name, self.data, self.fields = name, data, fields

    def generate(self, prompt, limit):
        row = dict(model=self.name, prompt=prompt, raw=json.dumps(self.data),
                   input=100, output=20, seconds=1, choice_conf=.5, choice_margin=.2)
        return dict(row, **self.fields)


class TestV7(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            freeze(folder)
            plan = json.loads((folder / "plan.json").read_text())
        self.cfg = plan["config"]
        self.assertEqual(len(plan["jobs"]), 144)
        self.assertEqual(self.cfg["max_reviews"], 14)
        self.assertEqual((self.cfg["variant"], self.cfg["leader_version"]), ("v7", "v7"))
        self.assertEqual((self.cfg["max_steps"], self.cfg["max_calls"]), (80, 100))
        self.assertEqual((VERSION, OUT.name), ("v7.1", "v7.1"))
        self.assertTrue(self.cfg["thinking"])
        self.assertEqual(self.cfg["remote_max_output"], 16384)

    def episode(self, data=None):
        models = {"small": Model(self.cfg["small"], {"choice": 1}),
                  "large": Model(self.cfg["large"], data or {"choice": 1})}
        return Episode(Room(CASE, ZONES, "v7-test"), self.cfg, "mixed", models, 0)

    def test_confidence_extraction(self):
        def entry(token, p):
            return SimpleNamespace(decoded_token=token, logprob=math.log(p))
        output = SimpleNamespace(text='{"choice": 12}', token_ids=[1, 2, 3, 4],
                                 logprobs=[{1: entry('{"choice":', .99)}, {2: entry(' ', .9)},
                                           {3: entry('12', .7), 5: entry('2', .2)},
                                           {4: entry('}', .99)}])
        conf, margin = choice_confidence(output)
        self.assertAlmostEqual(conf, .7)
        self.assertAlmostEqual(margin, .5)
        output.logprobs[2].pop(5)
        self.assertAlmostEqual(choice_confidence(output)[1], .7)
        for bad in (None, [], [object()]):
            output.logprobs = bad
            self.assertEqual(choice_confidence(output), (None, None))

    def test_low_confidence(self):
        ep = self.episode()
        proposal = Action("tool_call", "device", {"x": "P0"})
        ep.moves = [proposal, Action("investigate", "other")]
        d = dict(role="A")
        ep.decisions = [{}, {}, d]
        for conf, margin, expected in ((.94, .9, "low_confidence"), (.99, .84, "low_confidence"),
                                       (.95, .85, ""), (.99, .99, ""), (None, None, "")):
            ep.calls = [dict(choice_conf=conf, choice_margin=margin)]
            self.assertEqual(captain.reason(ep, proposal, d), expected)
        ep.moves = [proposal]
        ep.calls = [dict(choice_conf=.1, choice_margin=.1)]
        self.assertEqual(captain.reason(ep, proposal, d), "")

    def test_review_throttle_and_reserve(self):
        ep = self.episode()
        proposal = Action("tool_call", "device", {"x": "P0"})
        ep.moves = [proposal, Action("investigate", "other")]
        d = dict(role="A")
        ep.calls = [dict(choice_conf=.94, choice_margin=.9)]
        ep.decisions = [{}, d]
        self.assertEqual(captain.reason(ep, proposal, d), "")
        self.assertEqual(captain.reason(ep, proposal, dict(d, restart=True)), "blocked")
        ep.decisions.insert(0, {})
        self.assertEqual(captain.reason(ep, proposal, d), "low_confidence")
        ep.reviewed = ["low_confidence"] * 9
        self.assertEqual(captain.reason(ep, proposal, d), "")
        self.assertEqual(captain.reason(ep, proposal, dict(d, restart=True)), "blocked")
        ep.calls = ep.calls * 60
        self.assertEqual(captain.reason(ep, proposal, d), "low_confidence")

    def test_repeated_rejection_and_priority(self):
        ep = self.episode()
        proposal = Action("tool_call", "device", {"x": "P0"})
        ep.moves = [proposal, Action("investigate", "other")]
        d = dict(role="A")
        ep.book.events = [dict(error="", result={"ok": True}, node="other", op="investigate")]
        progress = dict(event="E1", after=0)
        ep.decisions = [dict(invalid="bad"), progress, progress, progress, d]
        ep.calls = [dict(choice_conf=.99, choice_margin=.99)]
        self.assertEqual(captain.reason(ep, proposal, d), "")
        ep.decisions[2] = dict(progress, repeated=True)
        self.assertEqual(captain.reason(ep, proposal, d), "repeated_rejection")
        ep.calls[-1]["choice_conf"] = .94
        self.assertEqual(captain.reason(ep, proposal, d), "low_confidence")
        ep.calls[-1]["choice_conf"] = .99
        ep.decisions = [{}] * 4 + [d]
        self.assertEqual(captain.reason(ep, proposal, d), "stalled")
        ep.decisions = [progress] * 5 + [d]
        self.assertEqual(captain.reason(ep, Action("wait"), d), "")
        ep.decisions.insert(0, progress)
        self.assertEqual(captain.reason(ep, Action("wait"), d), "pending_request")

    def test_blind_review(self):
        ep = self.episode()
        role = next(r for r in "ABC" if len(ep.room.visible[r]) >= 2)
        _, moves = numbered.view(ep, role)
        first, second = moves[:2]
        d = dict(role=role)
        prompt, choices, _, _ = captain.view(ep, second, d, "low_confidence")
        self.assertLess(choices.index((role, first)), choices.index((role, second)))
        self.assertEqual(prompt, captain.view(ep, first, d, "low_confidence")[0])
        self.assertNotIn("proposed", str(prompt))

    def test_guidance_and_ttl(self):
        ep = self.episode({"choice": 1, "pin": ["P0", {}, "missing", "E1.a", "E1.a", "E1.b", "E1.c"],
                           "reject": ["P1", "E1.d", "E1.e", "E1.f"], "note": "Check source E1.a."})
        ep.book.record("A", "source", "investigate", {}, {},
                       {"details": {}, "content": {key: key for key in "abcdef"}})
        role = next(r for r in "ABC" if ep.room.visible[r])
        proposal = ep.call(role)
        d = dict(role=role, node=proposal.node_id, actor_call=1, after=0)
        with patch.object(captain, "reason", return_value="blocked"):
            move = ep.review(proposal, d)
        self.assertEqual(ep.book.verified_refs, {"E1.a", "E1.b"})
        self.assertEqual(ep.book.rejected_refs, {"E1.d", "E1.e"})
        self.assertEqual(ep.calls[-1]["pinned"], ["E1.a", "E1.b"])
        self.assertEqual(ep.calls[-1]["rejected"], ["E1.d", "E1.e"])
        self.assertEqual(ep.captain_note_ttl, 2)
        ep.apply(d["role"], move, d)
        view, _ = numbered.view(ep, role)
        self.assertIn("Captain guidance: Check source E1.a.", str(view.messages))
        self.assertIn("[VERIFIED]", str(view.messages))
        self.assertIn("[REJECTED]", str(view.messages))
        for remaining in (1, 0):
            ep.apply(role, Action("wait"), {})
            self.assertEqual(ep.captain_note_ttl, remaining)
        self.assertEqual(ep.captain_note, "")
        result = {}
        captain.apply_guidance(ep, {"note": "x" * 150}, result, {})
        self.assertEqual(len(ep.captain_note), 100)
        self.assertEqual(result["captain_note"], ep.captain_note)
        self.assertIn("Never refer to menu choice numbers", captain.V7_SYSTEM)

    def test_menu_trust_and_failed_answer(self):
        ep = self.episode()
        book = ep.book
        book.record("A", "source", "investigate", {}, {},
                    {"details": {}, "content": {"a": "a", "b": "b", "c": "c"}})
        captain.apply_guidance(ep, {"pin": ["E1.a"], "reject": ["E1.b"]}, {}, {})
        node = "device"
        book.interfaces[node] = {}
        actions = [Action("tool_call", node, {"x": r}) for r in ("E1.b", "E1.c", "E1.a")]
        with patch.object(numbered, "bundles", return_value=[Menu(1, actions)]):
            moves, _ = numbered.local_menu(ep, "A", [node], list(book.facts), [])
        self.assertEqual(moves, [actions[2], actions[1], actions[0]])
        goal = ep.room.goal
        book.facts["E2.answer"] = Fact("E2.answer", goal, "answer", "wrong", "", "A")
        book.events.append(dict(node=goal, op="tool_call", role="A", error="", published=["E2.answer"]))
        book.record("A", goal, "submit_answer", {"answer": "E2.answer"}, {"answer": "wrong"}, {"error": "wrong"})
        self.assertIn((goal, "wrong"), book.failed_answers)
        moves, _ = numbered.local_menu(ep, "A", [goal], ["E2.answer"], [])
        self.assertFalse(any(a.action == "submit_answer" for a in moves))

    def test_malformed_optional_fields(self):
        ep = self.episode({"choice": 1, "pin": 4, "reject": {"P0": True}, "note": []})
        role = next(r for r in "ABC" if ep.room.visible[r])
        proposal = ep.call(role)
        d = dict(role=role, node=proposal.node_id, actor_call=1)
        with patch.object(captain, "reason", return_value="blocked"):
            self.assertIsNotNone(ep.review(proposal, d))
        self.assertNotIn("error", ep.calls[-1])
        self.assertTrue(d["captain_direct"])
        self.assertEqual(ep.book.verified_refs, set())
        self.assertEqual(ep.book.rejected_refs, set())

    def test_truncation_budget(self):
        ep = self.episode()
        ep.expert = Model(self.cfg["large"], {}, finish="length", raw="")
        role = next(r for r in "ABC" if ep.room.visible[r])
        for attempt in range(1, 6):
            proposal = ep.call(role)
            d = dict(role=role, node=proposal.node_id, actor_call=len(ep.calls))
            ep.decisions.append(d)
            with patch.object(captain, "reason", return_value="blocked"):
                self.assertEqual(ep.review(proposal, d), proposal)
            self.assertEqual(ep.captain_last, len(ep.decisions))
            self.assertEqual(ep.captain_truncations, min(attempt, 4))
            self.assertEqual(len(ep.reviewed), max(0, attempt - 4))
            self.assertTrue(d["review"])
            self.assertEqual(d["expert_call"], len(ep.calls))
            self.assertEqual(ep.calls[-1]["finish"], "length")
            self.assertIn("error", ep.calls[-1])
            self.assertEqual(captain.reason(ep, proposal, d), "")

    def test_truncated_opening_and_audit(self):
        policies = {"small": Model(self.cfg["small"], {"choice": 1}, backend="vllm"),
                    "large": Model(self.cfg["large"], {}, finish="length", raw="",
                                   backend="api", thinking=True)}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for group in ("independent", "mixed"):
                path = folder / group / CASE / "0" / "trace.json"
                run(group, CASE, 0, path, {CASE: ZONES}, self.cfg, policies)
            trace = json.loads(path.read_text())
            reviews = [c for c in trace["calls"] if c["review"]]
            self.assertGreater(len(reviews), self.cfg["max_reviews"])
            self.assertLessEqual(len(reviews), 18)
            first = next(d for d in trace["decisions"] if d["review"])
            self.assertTrue(all(c.get("shared") for c in trace["calls"][:first["actor_call"]]))
            self.assertFalse(any(c.get("shared") for c in trace["calls"][first["actor_call"]:]))
            verify(trace, ZONES)
            audit_score(dict(jobs=[("mixed", CASE, 0)], zones={CASE: ZONES}), folder)

    def test_replay(self):
        class GuidanceModel(Model):
            def generate(self, prompt, limit):
                evidence = prompt[-1]["content"].split("Shared evidence:")[1].split(
                    "Observed devices and dependencies:")[0]
                refs = re.findall(r"^E[0-9]+\.\S+", evidence, re.MULTILINE)
                self.data = {"choice": 1, "pin": ["P0"] + refs[:1],
                             "reject": ["P1"] + refs[1:2], "note": "Check source."}
                return super().generate(prompt, limit)

        ep = self.episode()
        ep.expert = GuidanceModel(self.cfg["large"], {})
        trace = ep.trace(CASE, "mixed", 0)
        self.assertTrue(any(c.get("pinned") for c in trace["calls"]))
        verify(json.loads(json.dumps(trace)), ZONES)
