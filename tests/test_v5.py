"""Model-free checks for the five V5 policies and team memory."""
import json
import unittest
from unittest.mock import Mock

import yaml

from heteromem.audit import verify
from heteromem.environment import Room
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import Action
from heteromem.v4.context import actor_view
from heteromem.v4.episode import Episode
from heteromem.v5 import GROUPS
from heteromem.assignments import Task, assignments


CASE = "420a410f"
ZONES = json.loads((ROOT / "cases/v4b.json").read_text())[CASE]
CFG = dict(yaml.safe_load((ROOT / "configs/v4.yaml").read_text()), profile="v4", suite="v4b", variant="v5")
PLAN = dict(goal="Find the inputs", first="B", assign={"A": {"pick": 1}, "B": {"pick": 5}})


def episode(group="mixed"):
    policies = {s:Mock(name=s) for s in ("small", "large")}
    return Episode(Room(CASE, ZONES, "v5-test"), CFG.copy(), group, policies, 0)


class Sequence:
    def __init__(self, size, replies):
        self.model = CFG[size]
        self.replies = iter(replies)

    def generate(self, prompt, limit):
        return dict(model=self.model, prompt=prompt, raw=json.dumps(next(self.replies)),
                    input=100, output=20, seconds=1)


class TestV5(unittest.TestCase):
    def test_routing(self):
        for group in GROUPS:
            ep = episode(group)
            self.assertEqual(ep.leader is not None, group in ("mixed", "small", "large"))
            self.assertEqual(ep.actor is ep.expert, group in ("large", "small"))
            ep.apply("A", Action("investigate", "container_1"), {})
            text = actor_view(ep, "A", "").messages[-1]["content"]
            self.assertEqual("request_expert" in text, group == "expert")
            if group != "expert":
                action = Action("wait")
                self.assertIs(ep.review(action, {}), action)

    def test_persistence_budget_and_replay(self):
        cfg = dict(CFG, max_calls=9)
        nodes = ["container_1","num_base_convert_60f7","terminal_2","calc_inv_mod",
                 "item_16_34b4","calc_gcd","calc_bigmul_8a0c","num_base_convert"]
        actors = Sequence("small", [dict(action="investigate", node_id=n) for n in nodes])
        ep = Episode(Room(CASE, ZONES, "v5-test"), cfg, "mixed",
                     dict(small=actors, large=Sequence("large", [dict(PLAN, assign={"A": {"pick": 1}, "B": {"pick": 4}})])), 0)
        trace = ep.trace(CASE, "mixed", 0)
        self.assertEqual(len(trace["calls"]), 9)
        self.assertEqual(trace["stop"], "call_limit")
        self.assertEqual([c["role"] for c in trace["calls"][6:]], ["leader", "B", "C"])
        self.assertEqual(trace["plans"][0]["tasks"]["B"]["status"], "executed")
        self.assertIn("B executed", trace["calls"][-1]["prompt"][-1]["content"])
        self.assertNotIn("Find the inputs", str(ep.book.facts))
        verify(trace, ZONES)

    def test_ownership_and_invalid_replan(self):
        ep = episode()
        with self.assertRaises(ValueError):
            ep.leader.update(dict(PLAN, assign={"B": {"pick": 1}}), *ep.leader.view(ep, "initial")[1:], ep, {})
        ep.decisions = [{}] * 10
        ep.expert = Sequence("large", [PLAN, {}])
        self.assertEqual(ep.next_role(), "B")
        ep.leader.reports["B"] = "Need input"
        ep.decisions.extend([{}]*6)
        ep.next_role()
        self.assertEqual(ep.leader.goal, PLAN["goal"])
        self.assertIn("error", ep.calls[-1])
        ep.cfg["max_reviews"] = 2
        ep.waiting.update("ABC")
        ep.decisions.append({})
        self.assertIsNone(ep.next_role())

    def test_no_plan_without_worker_budget(self):
        ep = episode()
        ep.decisions = [{}]*10
        ep.cfg["max_calls"] = 1
        self.assertEqual(ep.next_role(), "A")
        ep.expert.generate.assert_not_called()

    def test_reserve_gates_and_deadlock(self):
        ep = episode()
        leader = ep.leader
        leader.history = [dict(after=6), dict(after=12)]
        leader.reports["B"] = "Need input"
        ep.decisions = [{}] * 18
        ep.book.events = [{}] * 19
        ep.calls = [{}] * 29
        self.assertEqual(leader.reason(ep), "")
        ep.calls.append({})
        self.assertEqual(leader.reason(ep), "difficulty")
        leader.history.append(dict(after=19))
        self.assertEqual(leader.reason(ep), "")
        ep.waiting.update("ABC")
        self.assertEqual(leader.reason(ep), "")
        ep.book.events.append({})
        self.assertEqual(leader.reason(ep), "blocked")
        ep.waiting.clear()
        ep.book.events = [{}] * 39
        ep.calls = [{}] * 59
        self.assertEqual(leader.reason(ep), "")
        ep.book.events.append({})
        self.assertEqual(leader.reason(ep), "difficulty")
        ep.book.events.pop()
        ep.calls.append({})
        self.assertEqual(leader.reason(ep), "difficulty")

    def test_follow_filters_and_prioritizes_without_forcing(self):
        ep = episode()
        ep.apply("B", Action("investigate", "item_16_34b4"), {})
        ep.apply("A", Action("investigate", "calc_inv_mod"), {})
        _, choices, _ = ep.leader.view(ep, "initial")
        nodes = {m.node for _, m, _ in choices.values()}
        self.assertNotIn("item_16_34b4", nodes)
        self.assertNotIn("calc_inv_mod", nodes)
        ep.leader.tasks["A"] = Task("T1", "container_1", "investigate", [], "", {}, "Check lock")
        text = actor_view(ep, "A", "").messages[1]["content"]
        self.assertIn("Assignment: investigate container_1", text)
        self.assertEqual(json.loads(text.split("Assignment:")[-1].splitlines()[1])["node_id"], "container_1")
        ep.actor = Sequence("small", [
            dict(action="investigate", node_id="calc_bigmul", reason="Check prerequisite"),
            dict(action="investigate", node_id="container_1")])
        ep.apply("A", ep.call("A"), {})
        self.assertIn("Check prerequisite", ep.leader.reports["A"])
        ep.apply("A", ep.call("A"), {})
        self.assertNotIn("A", ep.leader.reports)
        self.assertIsNone(ep.leader.assignment("A"))

    def test_failed_inputs_are_visible_on_retry(self):
        ep = episode()
        ep.apply("A", Action("investigate", "calc_bigmul"), {})
        task = Task("T1", "calc_bigmul", "tool_call", ["a","b"], "product", {}, "Multiply")
        ep.leader.tasks["A"] = task
        ep.actor = Sequence("small", [dict(action="tool_call", node_id=task.node,
                                          arguments=dict(a="P0", b="P7"))])
        ep.apply("A", ep.call("A"), {})
        self.assertEqual(task.status, "failed")
        worker = actor_view(ep, "A", "").messages[1]["content"]
        leader = ep.leader.view(ep, "difficulty")[0][1]["content"]
        self.assertIn("Rejected on calc_bigmul", worker)
        self.assertIn("T1 E2", leader)
        for prompt in (worker, leader):
            self.assertIn("'a': 'P0'", prompt)

    def test_modes_and_evidence_scope(self):
        ep = episode()
        ep.apply("C", Action("investigate", "terminal_2"), {})
        _, choices, refs = ep.leader.view(ep, "initial")
        modes = {out: (k, m.inputs) for k, (r,m,out) in choices.items() if m.node == "terminal_2"}
        self.assertEqual(modes["text_result"][1], ("num1",))
        pick, inputs = modes["hex_result"]
        self.assertEqual(inputs, ("num1", "num2"))
        row = {"C": dict(pick=pick, must={"num1":"P5"})}
        with self.assertRaises(ValueError):
            assignments(row, choices, ep.book, [], 0)
        task = assignments(row, choices, ep.book, refs, 0)["C"]
        self.assertFalse(task.matches({"num1":"P5"}))
        event = dict(id="E2", refs={"num1":"P5","num2":"P2"}, result={}, error="", published=["E2.math_token"])
        self.assertEqual(task.outcome(event), "mismatch")

    def test_alternative_inputs_and_reuse(self):
        ep = episode()
        node = "calc_bigmul_8a0c"
        ep.apply("B", Action("investigate", node), {})
        _, choices, refs = ep.leader.view(ep, "initial")
        pick = next(k for k, (_,m,_) in choices.items() if m.node == node)
        row = {"B":dict(pick=pick, must=dict(a="P5", b="P11"))}
        ep.leader.tasks = assignments(row, choices, ep.book, refs, 0)
        task = ep.leader.tasks["B"]
        for ref in ("P2", "P5", "P0"):
            ep.apply("B", Action("tool_call", node, dict(a=ref, b="P11")), {})
            if ref == "P2":
                self.assertEqual(task.status, "mismatch")
        self.assertEqual(task.attempts, ["E2","E3","E4"])
        self.assertEqual(task.delivery, "E3.product")
        reused = assignments(row, choices, ep.book, refs, 1)["B"]
        self.assertEqual((reused.id, reused.delivery, reused.attempts), ("T2","E3.product",[]))

    def test_two_available_turns_report_deviation(self):
        ep = episode()
        ep.leader.tasks["A"] = Task("T1", "container_1", "investigate", [], "", {}, "Inspect")
        ep.actor = Sequence("small", [dict(action="investigate", node_id=n)
                                      for n in ("calc_bigmul", "calc_inv_mod")])
        for i in (1, 2):
            ep.apply("A", ep.call("A"), {"actor_call":i})
            self.assertEqual("A" in ep.leader.reports, i == 2)
