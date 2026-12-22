"""V7 uncertainty, memory and captain replay tests using only CPU fixtures."""
import json
import math
from pathlib import Path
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
from scripts.v7 import freeze

CASE = "420a410f"
ZONES = json.loads((ROOT / "cases/v4b.json").read_text())[CASE]


class Model:
    def __init__(self, name, data):
        self.name, self.data = name, data

    def generate(self, prompt, limit):
        return dict(model=self.name, prompt=prompt, raw=json.dumps(self.data),
                    input=100, output=20, seconds=1, choice_conf=.5, choice_margin=.2)


class TestV7(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            freeze(folder)
            plan = json.loads((folder / "plan.json").read_text())
        self.cfg = plan["config"]
        self.assertEqual(len(plan["jobs"]), 144)
        self.assertEqual(self.cfg["max_reviews"], 22)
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
        ep.decisions = [{}, d]
        for conf, margin, expected in ((.77, .6, "low_confidence"), (.9, .44, "low_confidence"),
                                       (.78, .45, ""), (.95, .8, ""), (None, None, "")):
            ep.calls = [dict(choice_conf=conf, choice_margin=margin)]
            self.assertEqual(captain.reason(ep, proposal, d), expected)
        ep.moves = [proposal]
        ep.calls = [dict(choice_conf=.1, choice_margin=.1)]
        self.assertEqual(captain.reason(ep, proposal, d), "")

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
        ep = self.episode({"choice": 1, "pin": ["P0", {}, "missing"],
                           "reject": ["P1"], "note": "Check the source."})
        role = next(r for r in "ABC" if ep.room.visible[r])
        proposal = ep.call(role)
        d = dict(role=role, node=proposal.node_id, actor_call=1, after=0)
        with patch.object(captain, "reason", return_value="blocked"):
            move = ep.review(proposal, d)
        self.assertEqual(ep.book.verified_refs, {"P0"})
        self.assertEqual(ep.book.rejected_refs, {"P1"})
        self.assertEqual(ep.calls[-1]["pinned"], ["P0"])
        self.assertEqual(ep.calls[-1]["rejected"], ["P1"])
        self.assertEqual(ep.captain_note_ttl, 3)
        ep.apply(d["role"], move, d)
        view, _ = numbered.view(ep, role)
        self.assertIn("Captain guidance: Check the source.", str(view.messages))
        self.assertIn("[VERIFIED]", str(view.messages))
        self.assertIn("[REJECTED]", str(view.messages))
        for remaining in (2, 1, 0):
            ep.apply(role, Action("wait"), {})
            self.assertEqual(ep.captain_note_ttl, remaining)
        self.assertEqual(ep.captain_note, "")

    def test_menu_trust_and_failed_answer(self):
        ep = self.episode()
        book = ep.book
        book.verified_refs.add("P0")
        book.rejected_refs.add("P1")
        node = "device"
        book.interfaces[node] = {}
        actions = [Action("tool_call", node, {"x": r}) for r in ("P1", "P2", "P0")]
        with patch.object(numbered, "bundles", return_value=[Menu(1, actions)]):
            moves, _ = numbered.local_menu(ep, "A", [node], list(book.facts), [])
        self.assertEqual(moves, [actions[2], actions[1], actions[0]])
        goal = ep.room.goal
        book.facts["E1.answer"] = Fact("E1.answer", goal, "answer", "wrong", "", "A")
        book.events.append(dict(node=goal, op="tool_call", role="A", error="", published=["E1.answer"]))
        book.record("A", goal, "submit_answer", {"answer": "E1.answer"}, {"answer": "wrong"}, {"error": "wrong"})
        self.assertIn((goal, "wrong"), book.failed_answers)
        moves, _ = numbered.local_menu(ep, "A", [goal], ["E1.answer"], [])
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

    def test_replay(self):
        ep = self.episode({"choice": 1, "pin": ["P0"], "reject": ["P1"], "note": "Check source."})
        trace = ep.trace(CASE, "mixed", 0)
        self.assertTrue(any(c.get("pinned") for c in trace["calls"]))
        verify(json.loads(json.dumps(trace)), ZONES)
