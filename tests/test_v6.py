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
from heteromem.v4 import captain
from heteromem.v4.episode import Episode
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
        self.assertEqual(len(plan["jobs"]), 144)
        self.assertEqual(self.cfg["max_reviews"], 8)
        self.assertEqual(self.cfg["remote_max_output"], 4096)
        self.assertEqual(self.cfg["max_output"], 256)
        self.assertEqual(self.cfg["small"], "Qwen3-VL-8B-Instruct")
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
