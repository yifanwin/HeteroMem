import io
import json
import unittest
from unittest.mock import patch

from heteromem.agents import Task, late_targets, named_sources, options_for, prompt
from heteromem.environment import Room
from heteromem.evaluation import handoffs
from heteromem.memory import Notebook
from heteromem.model import ChatPolicy
from heteromem.reference import CANDIDATES, DEV, prepare
from heteromem.scheduler import Router


class Protocol(unittest.TestCase):
    @patch.dict("os.environ", DEEPSEEK_API_KEY="test-key")
    @patch("heteromem.model.urlopen")
    def test_chat_constrains_choices_and_records_usage(self, request):
        top = [dict(token="Z", logprob=-0.5), dict(token="B", logprob=-2), dict(token="A", logprob=-3)]
        choice = dict(message={"content": "Z"}, logprobs={"content": [{"top_logprobs": top}]})
        response = dict(model="resolved", usage=dict(prompt_tokens=22, completion_tokens=1), choices=[choice])
        request.return_value = io.BytesIO(json.dumps(response).encode())
        vote = ChatPolicy("deepseek-flash", "https://example.org/v1", 4096).choose("Choose", 3)
        self.assertEqual((vote["token"], vote["index"], vote["missing_labels"]), ("B", 1, ["C"]))
        self.assertAlmostEqual(sum(vote["probs"]), 1)
        self.assertEqual((vote["input"], vote["output"], vote["resolved_model"]), (22, 1, "resolved"))
        self.assertNotIn("test-key", json.dumps(vote))

    def test_late_source_reopens_only_pending_tool(self):
        b = Notebook(["01", "02"])
        ports = [{"name": k, "type": "Hex_String"} for k in ("left", "right")]
        b.interfaces = {
            "mix": {"narrative": "Needs input from the Silver Key.", "inputs": ports},
            "key": {"narrative": "The Silver Key. A key."},
        }
        b.record("A", "mix", "tool_call", {"left": "P0", "right": "P1"},
                 {"left": "01", "right": "02"}, {"ok": True, "output_values": {"hex": "03"}})
        e = b.record("B", "key", "investigate", {}, {},
                     {"narrative": "The Silver Key.", "content": {"hex": "af"}})
        self.assertEqual(late_targets(b, {"mix"}, e), {"mix": ["E2.hex"]})
        cfg = {"options": 8, "recent": 6, "grounded": True}
        opts, _ = options_for(b, "mix", ports, cfg, ["E2.hex"])
        self.assertTrue(opts and all("E2.hex" in o.values() for o in opts))
        b.interfaces["other"] = {"narrative": "Another Silver Key."}
        self.assertEqual(named_sources(b, "mix"), set())
        self.assertEqual(late_targets(b, {"mix"}, e), {})

    def test_explicit_field_is_binding_only_when_enabled(self):
        b = Notebook(["01"])
        b.interfaces = {"dst": {}}
        b.record("A", "src", "investigate", {}, {}, {"content": {"x": "02", "y": "03"}})
        ports = [{"name": "a", "type": "Hex_String", "upstream_from": "src.x"}]
        cfg = {"options": 8, "recent": 6}
        self.assertEqual(len(options_for(b, "dst", ports, cfg)[0]), 3)
        cfg["grounded"] = True
        self.assertEqual(options_for(b, "dst", ports, cfg)[0], [{"a": "E1.x"}])

    def test_reserved_budget_and_periodic_control(self):
        cfg = dict(max_calls=80, max_reviews=4, uncertain_gap=.2, period=1,
                   reserve_until=30, reserve_reviews=2)
        task = Task("A", "x", "tool_call", [], [{}], 1, 2, "")
        router = Router(cfg)
        vote = dict(index=0, probs=[.52, .48])
        for i in range(2):
            self.assertTrue(router.route(task, vote, [i], i + 1, 20)["review"])
        self.assertEqual(router.route(task, vote, [2], 6, 29)["suppressed"], "reserved")
        self.assertTrue(router.route(task, vote, [2], 7, 30)["review"])
        periodic = Router(cfg, periodic=True)
        self.assertTrue(all(periodic.route(task, vote, [i], i + 1, 20)["review"] for i in range(4)))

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
