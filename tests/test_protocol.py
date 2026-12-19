import unittest

from heteromem.agents import Task, prompt
from heteromem.environment import Room
from heteromem.evaluation import handoffs
from heteromem.memory import Notebook
from heteromem.reference import CANDIDATES, DEV, prepare
from heteromem.scheduler import Router


class Protocol(unittest.TestCase):
    def test_only_visible_owner(self):
        zones, _ = prepare(DEV)
        room = Room(DEV, zones, "guard")
        with self.assertRaises(PermissionError):
            room.act("B", "zlib_deflate", "investigate", {})
        with self.assertRaises(PermissionError):
            room.act("C", "container_1", "investigate", {})
        self.assertNotIn("item_3", room.visible["A"])
        self.assertNotIn("_template_id", room.act("A", "zlib_deflate", "investigate", {})["details"])

    def test_reference_suite(self):
        for case in CANDIDATES:
            with self.subTest(case=case):
                _, rep = prepare(case)
                self.assertTrue(rep["submit"]["is_win"])
                self.assertGreaterEqual(len(rep["actions"]), 15)
                self.assertGreaterEqual(len(rep["cross"]), 2)

    def test_retract_and_reuse(self):
        b = Notebook(["wrong", "right"])
        b.interfaces = {"x": {}, "y": {}}
        b.record("A", "x", "tool_call", {"a": "P0"}, {"a": "wrong"},
                 {"ok": True, "output_values": {"text": "original"}})
        b.record("B", "y", "tool_call", {"b": "E1.text"}, {"b": "original"},
                 {"ok": True, "output_values": {"text": "dependent"}})
        b.record("A", "x", "tool_call", {"a": "P0"}, {"a": "wrong"},
                 {"ok": True, "output_values": {"text": "original"},
                  "parameter_feedback": {"incorrect_params": ["a"], "message": "incorrect"}})
        self.assertEqual(b.notes["E1.a"].state, "rejected")
        self.assertEqual(b.notes["E2.b"].state, "review")
        self.assertEqual(b.facts["E1.text"].value, "original")
        self.assertTrue(b.blocked("z", "key", "E2.text"))
        self.assertEqual(b.expand("x", {"a": "P1"}), {"a": "right"})

    def test_first_attempt_and_provenance(self):
        b = Notebook(["same"])
        b.interfaces = {"x": {}, "y": {}}
        b.record("A", "x", "tool_call", {}, {}, {"output_values": {"text": "same"}})
        for ref in ["P0", "E1.text"]:
            b.record("B", "y", "tool_call", {"b": ref}, {"b": "same"}, {"ok": True})
        r = {"cross": [["x", "text", "y", "b"]], "actions": b.events}
        self.assertEqual(handoffs({"events": b.events}, r)[0]["outcome"], "wrong_choice")

    def test_review_independent_and_bounded(self):
        task = Task("B", "y", "tool_call", [], [{"x": "P0"}, {"x": "P1"}], 1, 0, "choose")
        text, refs = prompt(Notebook(["a", "b"]), task, "goal", expert=True)
        for private in ("golden", "_template_id", "vote", "recommends", "unrevealed"):
            self.assertNotIn(private, text)
        router = Router({"max_calls": 10, "max_reviews": 2, "uncertain_gap": 0.2})
        vote = {"index": 0, "probs": [0.5, 0.48, 0.02]}
        self.assertTrue(router.route(task, vote, refs, 1)["review"])
        self.assertEqual(router.route(task, vote, refs, 3)["suppressed"], "unchanged")
        self.assertTrue(router.route(task, vote, refs + ["P2"], 4)["review"])
        self.assertEqual(router.route(task, vote, refs + ["P3"], 6)["suppressed"], "budget")
