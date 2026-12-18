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
from heteromem.v3.context import answer_candidate, candidate_hints, view
from heteromem.v3.dependencies import goal_support, guidance, missing_outputs, output_fields
from heteromem.v3.episode import Episode
from heteromem.v3.protocol import Action, check, port_options
from heteromem.v3.recovery import cycle, parse_plan
from scripts.compare_v31 import candidate_counts, output_counts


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

    def test_port_hints_follow_rejections_and_sources(self):
        book = Notebook(["5", "7"])
        node = "zlib_deflate"
        info = {"inputs": [dict(name="a", type="Big_Int", upstream_from="x.v"),
                           dict(name="b", type="Big_Int", init_value="7")]}
        book.interfaces[node] = info
        book.record("B", "x", "investigate", {}, {}, {"content":{"v":"5"}})
        book.reject(node, "b", "E1.v")
        inputs = port_options(node, info, book, list(book.facts))
        self.assertEqual(inputs, {"a":["E1.v"], "b":["P1"]})
        prompt, refs = view(self.room, book, "A", 1, dict(CONFIG, variant="b"), False, (10,10,1))
        self.assertIn('"arguments":{"a":"E1.v","b":"P1"}', prompt)
        self.assertNotIn("type-compatible IDs", prompt)
        check(Action("tool_call", node, {"a":"E1.v","b":"P1"}), "A", self.room, book, refs)
        book.reject(node, "a", "E1.v")
        prompt, _ = view(self.room, book, "A", 0, dict(CONFIG, variant="b"), False, (10,10,0))
        self.assertIn("zlib_deflate.a missing: x.v", prompt)
        self.assertNotIn('"action":"tool_call"', prompt)

    def test_candidate_scope_and_terminal_modes(self):
        book = Notebook(["5", "7", "9"])
        node = "terminal_1"
        book.interfaces[node] = {"inputs": [dict(name="slot_a", type="Big_Int", init_value="5"),
                                            dict(name="slot_b", type="Big_Int")]}
        book.interfaces["elsewhere"] = book.interfaces[node]
        book.reject(node, "slot_b", "P0")
        # P2 exists in the notebook but was omitted from this model context.
        hints = candidate_hints(book, [node], ["P0","P1"], CONFIG, 0)
        self.assertEqual(hints, {node: [dict(slot_a="P0",slot_b="P1"),
                                        dict(slot_a="P0"),dict(slot_b="P1")]})
        book.record("A", node, "tool_call", {"slot_b":"P1"}, {"slot_b":"7"}, {"error":"try again"})
        hints = candidate_hints(book, [node], ["P0","P1"], CONFIG, 0)
        self.assertNotIn({"slot_b":"P1"}, hints[node])

    def test_candidates_restrict_sources_and_preserve_feedback(self):
        book = Notebook(["1","2"])
        node = "tool"
        book.interfaces[node] = {"inputs": [dict(name="a", type="Big_Int", upstream_from="x.v"),
                                            dict(name="b", type="Big_Int")]}
        book.record("B", "x", "investigate", {}, {}, {"content":{"v":"1"}})
        book.reject(node, "b", "E1.v")
        self.assertEqual(candidate_hints(book, [node], list(book.facts), CONFIG, 0),
                         {node:[{"a":"E1.v","b":"P1"}]})
        self.assertFalse(candidate_hints(book, [node], ["P0","P1"], CONFIG, 0))

    def test_candidates_are_optional_and_recomputed_in_audit(self):
        commands = [dict(action="investigate", node_id="zlib_deflate"),
                    dict(action="wait"), dict(action="investigate", node_id="item_8_fcf6")]
        ep = Episode(self.room, dict(CONFIG, variant="v32", max_calls=3), "small",
                     {"small": Script("small", commands)}, 1)
        trace = ep.trace(DEV,"small",1)
        self.assertTrue(trace["calls"][-1]["candidates"]["zlib_deflate"])
        self.assertEqual(trace["events"][-1]["node"], "item_8_fcf6")
        verify(json.loads(json.dumps(trace)), ZONE)
        trace["calls"][-1]["candidates"].clear()
        with self.assertRaises(AssertionError):
            verify(trace, ZONE)

    def test_candidate_scoring_distinguishes_legal_shown_and_selected(self):
        commands = [dict(action="investigate", node_id="zlib_deflate"), dict(action="wait"),
                    dict(action="tool_call", node_id="zlib_deflate", arguments={"text":"P1"})]
        ep = Episode(self.room, dict(CONFIG, variant="v32", max_calls=3), "small",
                     {"small":Script("small", commands)}, 0)
        trace = ep.trace(DEV,"small",0)
        reference = {"actions":trace["events"]}
        counts = candidate_counts(trace, reference)
        self.assertEqual((counts["matched"], counts["matched_first"], counts["matched_reference"]), (1,0,1))
        self.assertEqual((counts["reference_shown"],counts["reference_shown_executed"]), (1,1))
        trace["calls"][-1]["candidates"]["zlib_deflate"] = [{"text":"P0"}]
        counts = candidate_counts(trace, reference)
        self.assertEqual((counts["legal_reference"], counts["offered_reference"], counts["other_reference"]),
                         (1,0,1))

    def test_answer_hint_stays_local_and_optional(self):
        goal = self.room.goal
        self.room.visible["A"][goal] = {"type":"Item"}
        policy = Script("small", [dict(action="wait")]*2)
        ep = Episode(self.room, dict(CONFIG, variant="v32", answer_hint=True), "small",
                     {"small":policy}, 0)
        b = ep.book
        b.record("A",goal,"investigate",{}, {}, {"content":{"content":"value"}})
        self.assertIsNone(answer_candidate(b,goal,[]))
        self.assertEqual(ep.call("A").action, "wait")
        self.assertEqual(ep.calls[-1]["candidates"][goal], [{"answer":"E1.content"}])
        self.assertIn('"answer":"E1.content"', ep.calls[-1]["prompt"])
        b.record("A",goal,"submit_answer", {"answer":"E1.content"}, {"answer":"value"}, {"is_win":False})
        ep.call("A")
        self.assertNotIn("candidates", ep.calls[-1])

    def test_missing_mode_survives_success_of_a_different_mode(self):
        b = Notebook(["7","9"])
        node = "terminal_2"
        info = dict(inputs=[dict(name=k,type="Big_Int") for k in ("num1","num2")],
                    outputs=[dict(name="text_result",type="Text_Generic",description="Text for partial input"),
                             dict(name="hex_result",type="Hex_String",description="Hex for both inputs")],
                    narrative="The Central Terminal. Requires input from the Outer Engine.")
        b.record("A",node,"investigate",{}, {}, {"details":info})
        b.record("B","reader","investigate",{}, {}, {"inputs":[dict(name="x",type="Text_Generic")],
                 "narrative":"The Reader. It requires input from the Central Terminal."})
        b.record("A",node,"tool_call",{"num1":"P0","num2":"P1"},{"num1":"7","num2":"9"},
                 {"output_values":{"hex_result":"ae"}})
        refs = list(b.facts)
        needs = missing_outputs(b, refs)
        self.assertEqual(needs, {(node,"text_result"):["reader"]})
        self.assertEqual(output_fields(node,info,["num1","num2"]), ["hex_result"])
        hints = candidate_hints(b,[node],refs,dict(CONFIG,variant="v33"),0,needs)
        self.assertEqual(hints[node], [{"num1":"P0"}])
        self.assertIn("text_result for reader",guidance(b,[node],hints,needs))
        b.record("A",node,"tool_call",{"num1":"P0"},{"num1":"7"},{"output_values":{"text_result":"ok"}})
        self.assertFalse(missing_outputs(b,list(b.facts)))

    def test_goal_advice_requires_supported_ancestry(self):
        b = Notebook(["guess"])
        for node, port in [("encoder",dict(name="text",type="Text_Generic")),
                           ("goal",dict(name="input",type="Text_Generic",upstream_from="encoder.value"))]:
            b.record("A",node,"investigate",{}, {}, {"inputs":[port]})
        b.record("A","encoder","tool_call",{"text":"P0"},{"text":"guess"},{"output_values":{"value":"abc"}})
        b.record("A","goal","tool_call",{"input":"E3.value"},{"input":"abc"},{"output_values":{"out":"xyz"}})
        self.assertFalse(goal_support(b,"E4.out",list(b.facts))[0])
        b.notes["E3.text"].state = "confirmed"
        self.assertTrue(goal_support(b,"E4.out",list(b.facts))[0])
        self.assertFalse(goal_support(b,"E4.out",["E4.out"])[0])

    def test_v33_diversity_and_request_priority(self):
        b = Notebook(["1","2","3","4"])
        for node in ("first","second"):
            b.interfaces[node] = dict(inputs=[dict(name=k,type="Big_Int") for k in ("a","b")],
                                      outputs=[dict(name="out",type="Big_Int")])
        needs = missing_outputs(b,list(b.facts),[("A","second","out")])
        result = candidate_hints(b,list(b.interfaces),list(b.facts),dict(CONFIG,variant="v33"),0,needs)
        self.assertEqual(next(iter(result)), "second")
        self.assertEqual(len({r for row in result["second"][:2] for r in row.values()}),4)

    def test_v33_replays_guidance_and_excludes_reviewer(self):
        commands = [dict(action="investigate",node_id="zlib_deflate"),dict(action="wait"),
                    dict(action="request_expert",node_id="zlib_deflate"),dict(action="wait")]
        policies = {"small":Script("small",commands),"large":Script("large",[dict(action="wait")])}
        ep = Episode(self.room,dict(CONFIG,variant="v33",answer_hint=True,max_calls=5),"mixed",policies,0)
        t = ep.trace(DEV,"mixed",0)
        self.assertTrue(t["calls"][-2]["review"])
        self.assertNotIn("guidance",t["calls"][-2])
        self.assertNotIn("candidates",t["calls"][-2])
        self.assertIn("zlib_deflate(text) -> hex", t["calls"][-1]["guidance"][0])
        verify(json.loads(json.dumps(t)),ZONE)
        t["calls"][-1]["guidance"].clear()
        with self.assertRaises(AssertionError):
            verify(t,ZONE)

    def test_count_single_output_once_and_exclude_wrong_values(self):
        goal = "terminal_2"
        expected = dict(node=goal,op="tool_call",args={"num1":"5"},
                        result={"output_values":{"text_result":"right"}},error="")
        wrong = dict(expected,result={"output_values":{"text_result":"wrong"}})
        t = dict(goal=goal,events=[wrong],decisions=[],stop="call_limit")
        ref = dict(actions=[expected])
        row = output_counts(t,ref)
        self.assertEqual((row["single_attempted"],row["single_produced"],row["goal_reached"]),(1,0,0))
        t["events"].extend([expected,expected])
        row = output_counts(t,ref)
        self.assertEqual((row["single_attempted"],row["single_produced"],row["goal_reached"]),(1,1,1))

    def test_pending_request_keeps_independent_work_and_finds_cycle(self):
        ep = Episode(self.room, dict(CONFIG, variant="a"), "small", {"small": None}, 0)
        for role, node in [("A","zlib_deflate"), ("B","text_xor_hex")]:
            ep.apply(role, Action("investigate", node), {})
        d = dict(retrieved=list(ep.book.facts))
        ep.apply("A", Action("request_evidence", "text_xor_hex", {}, "B", "hex"), d)
        self.assertNotIn("A", ep.waiting)
        self.assertEqual(ep.next_role(), "B")
        self.assertFalse(cycle(ep.requests))
        ep.apply("B", Action("request_evidence", "zlib_deflate", {}, "A", "hex"), d)
        self.assertTrue(cycle(ep.requests))
        ep.apply("A", Action("tool_call", "zlib_deflate", {"text":"P1"}), {})
        self.assertFalse(cycle(ep.requests))
        self.assertEqual(len(ep.requests), 1)

    def test_recovery_is_bounded_without_feedback(self):
        for variant, expected in [("a",6), ("b",2), ("c",6)]:
            room = Room(DEV, ZONE, "wait-" + variant)
            ep = Episode(room, dict(CONFIG, variant=variant), "small",
                         {"small":Script("small", [dict(action="wait")]*6)}, 0)
            self.assertEqual(ep.play(), "blocked")
            self.assertEqual(len(ep.calls), expected)
            self.assertEqual(sum(d.get("restart", False) for d in ep.decisions), int(variant != "b"))

    def test_replan_routes_once_and_actor_still_decides(self):
        plan = dict(action="replan", target_agent="B", node_id="NEW", objective="Inspect a new tool")
        ops = [dict(action="wait")]*5 + [dict(action="investigate", node_id="text_xor_hex")]
        policies = {"small":Script("small", ops), "large":Script("large", [plan])}
        ep = Episode(self.room, dict(CONFIG, variant="d", max_calls=7), "mixed", policies, 0)
        trace = ep.trace(DEV, "mixed", 0)
        d = trace["decisions"][-1]
        self.assertEqual((d["trigger"], d["proposer"], d["role"]), ("deadlock","A","B"))
        self.assertEqual((len(ep.reviewed),len(ep.calls),len(ep.book.events)), (1,7,1))
        self.assertNotIn("text_xor_hex", ep.calls[5]["prompt"])
        self.assertEqual(ep.book.events[0]["role"], "B")
        verify(json.loads(json.dumps(trace)), ZONE)
        with self.assertRaisesRegex(ValueError, "Unknown team target"):
            parse_plan(json.dumps(dict(plan,node_id="hidden")), {"B":["NEW"]})

    def test_replan_respects_last_call(self):
        policies = {"small":Script("small", [dict(action="wait")]*5), "large":Script("large", [])}
        ep = Episode(self.room, dict(CONFIG, variant="d", max_calls=5), "mixed", policies, 0)
        self.assertEqual(ep.play(), "call_limit")
        self.assertFalse(ep.reviewed)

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
