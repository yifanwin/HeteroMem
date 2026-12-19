"""V3 protocol, trace and score checks without loading a model."""
import io
import json
import unittest
from unittest.mock import patch

import yaml

from heteromem.audit import verify
from heteromem.environment import Room
from heteromem.evaluation import handoffs, measure
from heteromem.memory import Notebook
from heteromem.model import ChatPolicy
from heteromem.reference import DEV
from heteromem.setup_bench import ROOT
from heteromem.v3.context import view
from heteromem.v3.episode import Episode
from heteromem.v3.protocol import Action, check


CONFIG = dict(yaml.safe_load((ROOT / "configs/v3.yaml").read_text()), profile="v3")
ZONE = json.loads((ROOT / "cases/zones.json").read_text())[DEV]


class Script:
    def __init__(self, size, commands):
        self.name = CONFIG[size]
        self.commands = iter(commands)

    def generate(self, prompt, limit):
        return dict(prompt=prompt, raw=json.dumps(next(self.commands)), input=50, output=15,
                    model=self.name, seconds=1)


class Autonomous(unittest.TestCase):
    def setUp(self):
        self.room = Room(DEV, ZONE, "test-v3")

    @patch.dict("os.environ", DEEPSEEK_API_KEY="stub")
    @patch("heteromem.model.urlopen")
    def test_json_generation(self, request):
        raw = '{"action":"wait"}'
        response = dict(model="resolved", usage=dict(prompt_tokens=22, completion_tokens=8),
                        choices=[dict(message=dict(content=raw), finish_reason="stop")])
        request.return_value = io.BytesIO(json.dumps(response).encode())
        result = ChatPolicy("test", "https://example.org", 4096).generate("JSON", 256)
        body = json.loads(request.call_args.args[0].data)
        self.assertEqual((body["max_tokens"], body["response_format"]["type"]), (256, "json_object"))
        self.assertEqual((result["raw"], result["output"], result["resolved_model"]), (raw, 8, "resolved"))

    def test_autonomy_review_requests_and_replay(self):
        a, b = "zlib_deflate", "text_xor_hex"
        steps = [dict(action="investigate", node_id=a), dict(action="investigate", node_id=b),
                 dict(action="request_expert", node_id=a),
                 dict(action="investigate", node_id="item_8_fcf6"),
                 dict(action="request_evidence", target_agent="A", node_id=a, needed_field="hex"),
                 dict(action="tool_call", node_id=a, arguments={"text":"P1"}),
                 dict(action="tool_call", node_id=b, arguments={"hex_a":"E4.hex", "hex_b":"P0"})]
        policies = {"small": Script("small", steps), "large": Script("large", [dict(action="wait")])}
        ep = Episode(self.room, dict(CONFIG, max_calls=8), "mixed", policies, 0)
        t = ep.trace(DEV, "mixed", 0)
        self.assertEqual(t["stop"], "call_limit")
        self.assertEqual(t["calls"][3]["role"], "expert")
        self.assertNotIn("request_expert", t["calls"][3]["prompt"])
        self.assertEqual(t["events"][2]["node"], "item_8_fcf6")
        self.assertIn("Request from B", t["calls"][6]["prompt"])
        self.assertEqual(t["events"][4]["refs"]["hex_a"], "E4.hex")
        self.assertFalse(ep.requests)
        verify(json.loads(json.dumps(t)), ZONE)
        row, _ = measure(t, {"cross":[], "actions":[]})
        self.assertEqual((row["reviews"], row["requests"], row["accepted_advice"]), (1, 1, 0))
        self.assertEqual(row["large_calls"], 1)
        t["calls"][1]["prompt"] += "tamper"
        with self.assertRaises(AssertionError):
            verify(t, ZONE)

    def test_recent_expiry_and_preserved_rejection(self):
        book = Notebook(self.room.public)
        book.record("B", "source", "investigate", {}, {}, {"content":{"v":"expired-value"}})
        for i in range(6):
            book.record("A", str(i), "investigate", {}, {}, {"narrative":"item"})
        for recent in (False, True):
            prompt, refs = view(self.room, book, "A", 0, CONFIG, recent, (10,10,1))
            self.assertEqual("E1.v" in refs, not recent)
            self.assertEqual("expired-value" in prompt, not recent)
            self.assertNotIn("text_xor_hex", prompt)
            self.assertIn("P0", refs)
        node = "zlib_deflate"
        book.interfaces[node] = {"inputs":[dict(name="text",type="Text_Generic")]}
        with self.assertRaisesRegex(ValueError, "expired"):
            check(Action("tool_call", node, {"text":"E1.v"}), "A", self.room, book, refs)
        book.reject(node, "text", "P0")
        with self.assertRaisesRegex(ValueError, "rejected"):
            check(Action("tool_call", node, {"text":"P0"}), "A", self.room, book, refs)

    def test_invalid_cross_zone_and_wait(self):
        commands = [dict(action="investigate", node_id="text_xor_hex"), dict(action="wait"), dict(action="wait")]
        ep = Episode(self.room, CONFIG, "small", {"small": Script("small", commands)}, 0)
        t = ep.trace(DEV, "small", 0)
        self.assertEqual((t["stop"], len(t["events"]), len(t["calls"])), ("blocked",0,3))
        self.assertIn("invalid", t["decisions"][0])
        verify(t, ZONE)

    def test_periodic_review_and_budget(self):
        for budget, reviews in [(4,1),(2,0)]:
            actors = [dict(action="wait")]*3
            cfg = dict(CONFIG, period=1, max_calls=budget, max_reviews=1)
            policies = {"small": Script("small", actors), "large": Script("large", [dict(action="wait")])}
            ep = Episode(self.room, cfg, "periodic", policies, 0)
            t = ep.trace(DEV, "periodic", 0)
            self.assertEqual(sum(d["review"] for d in t["decisions"]), reviews)
            self.assertEqual(t["decisions"][-1]["suppressed"], "budget")

    def test_two_failures_and_conflict_reopen_only_on_new_evidence(self):
        node = "zlib_deflate"
        for reason in ("two_failures", "conflict"):
            proposal = Action("tool_call", node, {"text": "P1"})
            policies = {size: Script(size, [dict(action="wait")]*2) for size in ("small", "large")}
            ep = Episode(self.room, CONFIG, "mixed", policies, 0)
            b = ep.book
            b.record("A", node, "investigate", {}, {}, self.room.act("A",node,"investigate",{}))
            for ref in ("P0", "P2"):
                result = {"error":"no"} if reason == "two_failures" else {"output_values":{"hex":"aa"}}
                b.record("A",node,"tool_call",{"text":ref},{"text":b.facts[ref].value},result)
            for expected in ("", "unchanged", ""):
                d = dict(role="A",node=node,retrieved=list(b.facts),suppressed="")
                ep.review(proposal,d)
                self.assertEqual((d["trigger"],d["suppressed"]), (reason,expected))
                if expected:
                    b.record("B","other","investigate",{}, {}, {"content":{"key":"new"}})
            self.assertEqual(len(ep.reviewed), 2)

    def test_stalled_invalid_request_does_not_spin(self):
        bad = dict(action="investigate",node_id="invisible")
        ep = Episode(self.room, CONFIG, "small", {"small": Script("small",[bad]*4)}, 0)
        self.assertEqual(ep.play(), "blocked")
        self.assertEqual(len(ep.calls), 4)
        self.assertTrue(ep.decisions[-1]["idle"])

    def test_scoring_distinguishes_retrieval_from_choice(self):
        book = Notebook(["other"])
        book.record("A","x","investigate",{}, {}, {"content":{"key":"correct"}})
        book.interfaces["y"] = {}
        book.record("B","y","use_item",{"pin":"P0"},{"pin":"other"},{"ok":True})
        ref = {"cross":[["x","key","y","pin"]], "actions":[dict(node="y",args={"pin":"correct"})]}
        for refs, expected in [(["P0"],"not_retrieved"), (["P0","E1.key"],"wrong_choice")]:
            t = dict(events=book.events,decisions=[dict(event="E2",retrieved=refs)])
            self.assertEqual(handoffs(t, ref)[0]["outcome"], expected)


if __name__ == "__main__":
    unittest.main()
