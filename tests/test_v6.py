"""V6 captain protocol and replay, without live inference."""
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

from heteromem.audit import verify
from heteromem.environment import Room
from heteromem.model import ChatPolicy
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import Action
from heteromem.v4 import captain, numbered
from heteromem.v4.episode import Episode
from scripts.batch import run
from scripts.v5 import check_openings
from scripts.v6 import freeze

CASE = "420a410f"
ZONES = json.loads((ROOT/"cases/v4b.json").read_text())[CASE]


class Model:
    def __init__(self, name, pick=1):
        self.name, self.pick = name, pick

    def generate(self, prompt, limit):
        return dict(model=self.name, prompt=prompt, raw=json.dumps({"choice":self.pick}),
                    input=100, output=20, seconds=1)


class TestV6(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            freeze(path)
            plan = json.loads((path/"plan.json").read_text())
        self.cfg = plan["config"]
        self.assertEqual(len(plan["jobs"]), 180)
        self.assertEqual((self.cfg["max_steps"], self.cfg["max_calls"], self.cfg["max_reviews"]), (80, 100, 8))
        self.assertEqual(self.cfg["remote_max_output"], 16384)
        self.assertEqual(self.cfg["max_output"], 256)
        self.assertEqual(self.cfg["small"], "Qwen3-VL-32B-Instruct")
        self.assertTrue(self.cfg["thinking"])

    def episode(self, group="mixed", pick=1):
        models = {"small":Model(self.cfg["small"]), "large":Model(self.cfg["large"], pick)}
        return Episode(Room(CASE, ZONES, "v6-test"), self.cfg, group, models, 0)

    def test_cross_station_direct_execution(self):
        ep = self.episode()
        role, other = "A", "B"
        node = next(iter(ep.room.visible[other]))
        move = Action("investigate", node)
        proposal = ep.call(role)
        d = dict(after=0, role=role, node=proposal.node_id, actor_call=1, retrieved=ep.calls[-1]["retrieved"])
        with patch.object(captain, "reason", return_value="initial_orientation"), patch.object(
                captain, "view", return_value=([], [(other, move)], [], [])):
            chosen = ep.review(proposal, d)
        self.assertEqual(chosen, move)
        self.assertEqual(d["role"], other)
        self.assertEqual(d["final_call"], 2)
        self.assertEqual(len(ep.calls), 2)
        ep.apply(other, chosen, d)
        self.assertEqual(ep.book.events[-1]["node"], node)
        self.assertEqual(ep.book.events[-1]["role"], other)

    def test_invalid_captain_falls_back(self):
        ep = self.episode(pick=1000)
        proposal = ep.call("A")
        d = dict(after=0, role="A", node=proposal.node_id, actor_call=1, retrieved=ep.calls[-1]["retrieved"])
        with patch.object(captain, "reason", return_value="initial_orientation"):
            self.assertEqual(ep.review(proposal, d), proposal)
        self.assertEqual(d["final_call"], 1)
        self.assertIn("error", ep.calls[-1])

    def test_replay_and_budget(self):
        ep = self.episode()
        ep.cfg = dict(ep.cfg, max_calls=12, max_steps=10)
        trace = ep.trace(CASE, "mixed", 0)
        self.assertLessEqual(len(trace["calls"]), 12)
        self.assertLessEqual(len(trace["events"]), 10)
        self.assertTrue(any(c["review"] for c in trace["calls"]))
        verify(json.loads(json.dumps(trace)), ZONES)

    def test_blocked_request_reserve_and_submission(self):
        ep = self.episode()
        ep.waiting = {"B", "C"}
        ep.reviewed = ["initial_orientation"] * 6
        ep.captain_last = len(ep.decisions)
        d = dict(role="A")
        request = Action("request_evidence", "supplier", target_agent="B", needed_field="out")
        self.assertEqual(captain.reason(ep, request, d), "blocked")
        self.assertEqual(captain.reason(ep, Action("submit_answer", ep.room.goal), d), "")
        ep.waiting.clear()
        ep.decisions = [{"invalid":"bad proposal"} for _ in range(5)]
        self.assertEqual(captain.reason(ep, None, d), "")
        ep.calls = [None] * 60
        self.assertEqual(captain.reason(ep, None, d), "repeated_invalid")

    def test_bounded_global_menu_has_only_current_legal_moves(self):
        ep = self.episode()
        proposal = ep.call("A")
        d = dict(role="A", retrieved=ep.calls[-1]["retrieved"])
        for role in "ABC":
            for index in range(40):
                node = f"observed-{role}-{index}"
                ep.room.visible[role][node] = {"description":"Observed clue " * 100}
                ep.since[role][node] = "initial"
        prompt, choices, refs, _ = captain.view(ep, proposal, d, "initial_orientation")
        self.assertLessEqual(sum(len(m["content"]) for m in prompt), 6600)
        self.assertEqual({role for role, _ in choices}, {r for r in "ABC" if ep.room.visible[r]})
        self.assertIn(("A", proposal), choices)
        for role, move in choices:
            self.assertIn(move.action, captain.EXECUTABLE)
            self.assertTrue(captain.legal(ep, role, move, refs))
            self.assertTrue(set(move.arguments.values()) <= set(refs))
        for role in "ABC":
            view, moves = numbered.view(ep, role)
            self.assertLessEqual(sum(len(m["content"]) for m in view.messages), 6600)
            self.assertTrue(all(set(move.arguments.values()) <= set(view.refs) for move in moves))

    def test_invalid_worker_and_invalid_captain_preserve_worker_error(self):
        ep = self.episode(pick=1000)
        ep.actor.pick = 1000
        self.assertIsNone(ep.call("A"))
        error = ep.calls[-1]["error"]
        d = dict(role="A", node="", actor_call=1, retrieved=ep.calls[-1]["retrieved"])
        with patch.object(captain, "reason", return_value="blocked"):
            self.assertIsNone(ep.review(None, d))
        ep.apply("A", None, d)
        self.assertEqual(d["invalid"], error)
        self.assertEqual(d["final_call"], 1)

    def test_paired_openings(self):
        cfg = dict(self.cfg, max_calls=12, max_steps=10)
        policies = {"small":Model(cfg["small"]), "large":Model(cfg["large"])}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for group in ("independent", "small", "mixed"):
                path = folder/group/CASE/"0"/"trace.json"
                run(group, CASE, 0, path, {CASE:ZONES}, cfg, policies)
            check_openings(folder, [(CASE,0)])

    def test_remote_reasoning_limit_and_usage(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY":"test"}):
            remote = ChatPolicy("deepseek-flash", "https://example.invalid", 4096,
                                thinking=True, max_output=4096)
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(dict(model="deepseek-flash", usage=dict(
            prompt_tokens=50, completion_tokens=200, completion_tokens_details=dict(reasoning_tokens=150)),
            choices=[dict(message=dict(content='{"choice":1}', reasoning_content="private"),finish_reason="stop")])).encode()
        with patch("heteromem.model.urlopen", return_value=response) as send:
            call = remote.generate([], 256)
        payload = json.loads(send.call_args.args[0].data)
        self.assertEqual(payload["thinking"], {"type":"enabled"})
        self.assertEqual(payload["max_tokens"], 4096)
        self.assertEqual(call["reasoning_tokens"], 150)
        self.assertEqual(call["output"], 200)
        # An exhausted reasoning budget may omit visible content. Keep the failed call for fallback.
        result = json.loads(response.read.return_value)
        result["choices"][0] = dict(message=dict(reasoning_content="private"), finish_reason="length")
        response.read.return_value = json.dumps(result).encode()
        with patch("heteromem.model.urlopen", return_value=response):
            call = remote.generate([], 256)
        self.assertEqual(call["raw"], "")
        self.assertEqual(call["finish"], "length")
