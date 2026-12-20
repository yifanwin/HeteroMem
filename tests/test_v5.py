"""Model-free checks for the five V5 policies and team memory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import yaml

from heteromem.audit import verify
from heteromem.environment import Room
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import Action
from heteromem.v4 import coordination, numbered
from heteromem.v4.context import actor_view
from heteromem.v4.episode import Episode
from heteromem.v5 import GROUPS
from heteromem.assignments import Task, assignments
from scripts.batch import run, run_batch
from scripts.v5 import check_openings, freeze, primary_result, team_scores


CASE = "420a410f"
ZONES = json.loads((ROOT / "cases/v4b.json").read_text())[CASE]
CFG = dict(yaml.safe_load((ROOT / "configs/v4.yaml").read_text()), profile="v4", suite="v4b", variant="v5")
PLAN = dict(goal="Find the inputs", first="B", assign={"A": {"pick": 1}, "B": {"pick": 5}})


def episode(group="mixed", **overrides):
    policies = {s:Mock(name=s) for s in ("small", "large")}
    return Episode(Room(CASE, ZONES, "v5-test"), dict(CFG, **overrides), group, policies, 0)


class Sequence:
    def __init__(self, size, replies):
        self.model = CFG[size]
        self.replies = iter(replies)

    def generate(self, prompt, limit):
        return dict(model=self.model, prompt=prompt, raw=json.dumps(next(self.replies)),
                    input=100, output=20, seconds=1)


class TestV5(unittest.TestCase):
    def test_early_review_shares_proposal_and_leaves_final_choice_local(self):
        case = "a267e7bf"
        zones = json.loads((ROOT / "cases/v4b.json").read_text())[case]
        cfg = dict(CFG, leader_version="v5.9", max_calls=3)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for group in ("independent", "mixed", "blind", "small", "large"):
                path = folder / group / case / "0" / "trace.json"
                replies = [dict(choice=4), dict(choice=2, reason="review note"), dict(choice=1)]
                policies = {s:Sequence(s, replies) for s in ("small", "large")}
                if group == "mixed":
                    policies["large"] = Sequence("large", replies[1:])
                    policies["small"] = Sequence("small", replies[2:])
                elif group in ("small", "blind"):
                    policies["small"] = Sequence("small", replies[1:])
                run(group, case, 0, path, {case: zones}, cfg, policies)
                t = json.loads(path.read_text())
                verify(t, zones)
                if group == "independent":
                    self.assertFalse(t["decisions"][0]["review"])
                    continue
                d = t["decisions"][0]
                actor, review, final = t["calls"]
                self.assertEqual(d["trigger"], "early_discovery")
                self.assertEqual(d["review_choices"], [1, 2, 3, 4, 5])
                self.assertEqual(review["retrieved"], actor["retrieved"])
                self.assertIn(actor["prompt"][1]["content"], review["prompt"][1]["content"])
                self.assertEqual("review note" in final["prompt"][1]["content"], group != "blind")
                self.assertEqual(d["chosen"], final["action"])
                self.assertNotEqual(d["chosen"], actor["action"])
                self.assertNotEqual(d["chosen"], review.get("action"))
            check_openings(folder, [(case, 0)])
            self.assertEqual(sum(r["early_reviews"] for r in team_scores(folder)), 4)

    def test_early_review_requires_a_live_tradeoff_and_reserves_later_reviews(self):
        ep = episode(leader_version="v5.9")
        operation = Action("tool_call", "local")
        request = Action("request_evidence", "source", target_agent="B", needed_field="output")
        ep.moves = [operation, request]
        self.assertTrue(coordination.early_conflict(ep, request))
        self.assertFalse(coordination.early_conflict(ep, operation))
        ep.moves[0] = Action("submit_answer", "goal")
        self.assertFalse(coordination.early_conflict(ep, request))
        ep.moves[0] = Action("investigate", "new")
        ep.book.events = [{}]*20
        self.assertFalse(coordination.early_conflict(ep, request))
        ep.book.events.clear()
        ep.reviewed = [("early_discovery", "B"), ("early_request", "C")]
        self.assertFalse(coordination.early_conflict(ep, request))

    def test_focused_worker_explicitly_requests_json_for_structured_output(self):
        for group in ("large", "small", "mixed", "independent", "blind"):
            ep = episode(group, leader_version="v5.8")
            view, _ = numbered.view(ep, "A")
            self.assertIn("JSON", view.messages[0]["content"])

    def test_focused_review_maps_supplier_and_returns_only_requested_output(self):
        case = "031b58b6"
        zones = json.loads((ROOT / "cases/v4b.json").read_text())[case]
        cfg = dict(CFG, leader_version="v5.8", max_calls=29)
        policies = dict(small=Sequence("small", [dict(choice=1)]*29),
                        large=Sequence("large", [dict(choice=i) for i in (3, 1, 3, 3)]))
        ep = Episode(Room(case, zones, "focused"), cfg, "mixed", policies, 0)
        t = ep.trace(case, "mixed", 0)
        verify(t, zones)
        reviews = [d for d in t["decisions"] if d["review"]]
        self.assertTrue(all(len(d["review_choices"]) <= 2 for d in reviews))
        first, last = reviews[0], reviews[-1]
        self.assertEqual(first["peer_choices"], [[3, "C", 2]])
        self.assertIn("local choice 2", t["calls"][first["final_call"]-1]["prompt"][1]["content"])
        self.assertNotIn("returned", first)
        self.assertEqual(last["returned"].split(".", 1)[1], last["supply"]["output"])
        next_call = t["calls"][last["final_call"]]
        self.assertEqual(next_call["role"], last["proposer"])
        self.assertIn(last["returned"], next_call["retrieved"])
        self.assertIn(f"Supplier returned {last['returned']} for {last['node']}.{last['supply']['port']}",
                      next_call["prompt"][1]["content"])

    def test_focused_blind_review_cannot_route_or_reveal_reason(self):
        ep = episode("blind", leader_version="v5.8", max_calls=23)
        replies = [dict(choice=1)]*21 + [dict(choice=3, reason="private suggestion"), dict(choice=1)]
        ep.actor = ep.expert = Sequence("small", replies)
        trace = ep.trace(CASE, "blind", 0)
        d = trace["decisions"][-1]
        self.assertTrue(trace["calls"][d["expert_call"]-1]["hidden"])
        self.assertFalse(d["team_review"])
        self.assertNotIn("private suggestion", trace["calls"][-1]["prompt"][1]["content"])
        verify(trace, ZONES)

    def test_peer_advice_and_blind_reselection(self):
        cfg = dict(CFG, leader_version="v5.7", max_calls=23)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for group in ("independent", "small", "mixed", "large", "blind"):
                path = folder / group / CASE / "0" / "trace.json"
                replies = [dict(choice=1)] * 23
                reviewer = dict(choice=10, reason="Check source")
                if group == "blind":
                    replies[21] = reviewer
                policies = dict(small=Sequence("small", replies),
                                large=Sequence("large", [reviewer] if group == "mixed" else replies))
                run(group, CASE, 0, path, {CASE: ZONES}, cfg, policies)
                t = json.loads(path.read_text())
                verify(t, ZONES)
                d = t["decisions"][-1]
                prompt = t["calls"][-1]["prompt"][1]["content"]
                if group == "mixed":
                    self.assertIn([10, "C", 2], d["peer_choices"])
                    self.assertEqual(d["role"], "C")
                    self.assertNotEqual(d["role"], d["proposer"])
                    self.assertIn("local choice 2. Check source", prompt)
                    self.assertNotEqual(t["calls"][-2]["action"], d["chosen"])
                if group == "blind":
                    self.assertTrue(t["calls"][-2]["hidden"])
                    self.assertNotIn("Check source", prompt)
                    self.assertNotIn("Review suggests", prompt)
                    self.assertEqual(d["role"], t["calls"][-3]["role"])
                    self.assertEqual(d["final_call"], 23)
            check_openings(folder, [(CASE, 0)])
            rows = {r["group"]:r for r in team_scores(folder)}
            self.assertEqual(rows["blind"]["hidden_reviews"], 1)
            self.assertEqual(rows["mixed"]["peer_routes"], 1)

    def test_shared_proposal_then_review_and_free_worker_choice(self):
        cfg = dict(CFG, leader_version="v5.6", max_calls=23)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for group in ("independent", "small", "mixed", "large"):
                path = folder / group / CASE / "0"
                policies = {s: Sequence(s, [dict(choice=1)]*23) for s in ("small", "large")}
                if group == "mixed":
                    policies["large"] = Sequence("large", [dict(choice=2, reason="Check source")])
                run(group, CASE, 0, path / "trace.json", {CASE: ZONES}, cfg, policies)
                trace = json.loads((path/"trace.json").read_text())
                verify(trace, ZONES)
                if group == "mixed":
                    decision = trace["decisions"][-1]
                    self.assertEqual(decision["trigger"], "two_failures")
                    self.assertEqual(decision["final_call"], 23)
                    self.assertIn("Review suggests choice 2", trace["calls"][-1]["prompt"][1]["content"])
                    self.assertNotEqual(trace["calls"][-2]["action"], decision["chosen"])
            check_openings(folder, [(CASE, 0)])
            rows = {r["group"]:r for r in team_scores(folder)}
            self.assertEqual(rows["independent"]["reviews"], 0)
            self.assertEqual(rows["mixed"]["shared_calls"], 21)
            self.assertEqual(rows["small"]["shared_calls"], 21)
            self.assertEqual(rows["large"]["shared_calls"], 0)

    def test_cross_disagreement_requires_different_remote_evidence(self):
        ep = staged_episode()
        ep.moves = [Action("tool_call", "terminal_2", {"num1":r}) for r in ("P0","P1","E3.product")]
        d = dict(role="C")
        self.assertIsNone(numbered.challenge(ep, ep.moves[1], d))
        q, messages = numbered.challenge(ep, ep.moves[2], d)
        self.assertEqual(q.reason, "cross_disagreement")
        self.assertIn("E3.product", messages[1]["content"])
        self.assertEqual(d["review_choices"], [1,3])
        with self.assertRaises(ValueError):
            numbered.advice_choice('{"choice":2}', ep.moves, d["review_choices"])

    def test_no_review_without_budget_for_final_worker(self):
        ep = episode(leader_version="v5.6", max_calls=22)
        ep.actor = Sequence("small", [dict(choice=1)]*22)
        trace = ep.trace(CASE,"mixed",0)
        ep.expert.generate.assert_not_called()
        self.assertEqual(trace["decisions"][20]["suppressed"], "budget")
        verify(trace, ZONES)

    def test_mixed_must_beat_every_other_arm(self):
        wins = dict(large=16, small=15, mixed=17, independent=17)
        self.assertIn("FAIL", primary_result(wins))
        wins["mixed"] = 18
        self.assertIn("PASS", primary_result(wins))
        for group in ("large", "small", "independent", "blind"):
            self.assertIn("FAIL", primary_result(dict(wins, **{group:19})))

    def test_selective_leader_waits_for_stalled_work(self):
        ep = episode(leader_version="v5.5")
        ep.decisions = [{} for _ in range(12)]
        self.assertEqual(ep.leader.reason(ep), "pending")
        ep.leader.last = 6
        ep.decisions[-2:] = [{"invalid":"bad number"}] * 2
        self.assertEqual(ep.leader.reason(ep), "stalled")
        ep.apply("A", Action("investigate", "container_1"), ep.decisions[-3])
        ep.decisions[-3]["after"] = 0
        self.assertEqual(ep.leader.reason(ep), "")
        ep.waiting.update("ABC")
        self.assertEqual(ep.leader.reason(ep), "blocked")
        ep.cfg["max_reviews"] = 0
        self.assertEqual(ep.leader.reason(ep), "")

    def test_goal_found_on_bonus_can_submit_before_replanning(self):
        ep = episode(leader_version="v5.5")
        ep.room.goal = "container_1"
        ep.bonus, ep.rotation = True, "A"
        with patch.object(ep.room, "act", return_value=dict(content={"content":"result"})):
            ep.apply("A", Action("investigate", ep.room.goal), {})
        with patch.object(ep.leader, "plan") as plan:
            self.assertEqual(ep.next_role(), "A")
            plan.assert_not_called()
        self.assertEqual(numbered.view(ep, "A")[1][0], Action("submit_answer", ep.room.goal,
                                                             {"answer":"E1.content"}))
        self.assertEqual(len(ep.book.events), 1)
        self.assertEqual(ep.next_role(), "B")

    def test_empty_menu_offers_numbered_wait(self):
        ep = episode(leader_version="v5.5")
        ep.room.visible["A"].clear()
        view, moves = numbered.view(ep, "A")
        self.assertEqual(moves, [Action("wait")])
        self.assertIn("1. wait", view.messages[1]["content"])
        self.assertEqual(numbered.decode('{"choice":"1"}', moves, accept_digits=True), Action("wait"))
        for bad in ('{"choice":"-1"}','{"choice":"0"}','{"choice":"2"}','{"choice":"1","action":"wait"}'):
            with self.assertRaises(ValueError):
                numbered.decode(bad, moves, accept_digits=True)

    def test_ordered_assignments_bind_current_owner(self):
        ep = episode()
        _, choices, refs = ep.leader.view(ep, "initial")
        picks = {r: k for k,(r,_,_) in choices.items()}
        plan = dict(goal="Inspect", assign=[dict(pick=picks[r]) for r in "BA"])
        ep.leader.update(plan, choices, refs, ep, {})
        self.assertEqual(ep.priority, "B")
        self.assertEqual(ep.leader.tasks["A"].node, choices[picks["A"]][1].node)
        with self.assertRaisesRegex(ValueError, "one operation"):
            assignments(plan["assign"] * 2, choices, ep.book, refs, 0)

    def test_numbered_menu_is_local_and_rebuilt_after_inspection(self):
        ep = episode()
        _, moves = numbered.view(ep, "A")
        self.assertTrue(all(a.node_id in ep.room.visible["A"] for a in moves))
        move = numbered.decode('{"choice":1}', moves)
        self.assertEqual(move.action, "investigate")
        ep.apply("A", move, {})
        self.assertNotIn(move, numbered.view(ep, "A")[1])
        for bad in (0, -1, True, "1", len(moves)+1):
            with self.assertRaises(ValueError):
                numbered.decode(json.dumps(dict(choice=bad)), moves)
        with self.assertRaises(ValueError):
            numbered.decode('{"choice":1,"node_id":"E44"}', moves)

    def test_numbered_choices_replay_and_manual_validation(self):
        cfg = dict(CFG, leader_version="v5.4", max_calls=4)
        actor = Sequence("small", [dict(choice=1)]*3 + [dict(action="investigate",node_id="E44")])
        ep = Episode(Room(CASE, ZONES, "numbered"), cfg, "mixed", dict(small=actor,large=None), 0)
        trace = ep.trace(CASE, "mixed", 0)
        self.assertEqual(len(trace["events"]), 3)
        self.assertIn("visible local", trace["calls"][-1]["error"])
        verify(trace, ZONES)

    def test_paired_model_batches(self):
        with TemporaryDirectory() as tmp, patch("scripts.batch.run") as run, \
                patch("scripts.batch.VllmPolicy") as local, patch("scripts.batch.ChatPolicy"), \
                patch("scripts.batch.ReviewPolicy"):
            folder = Path(tmp)
            freeze(folder)
            plan = json.loads((folder / "plan.json").read_text())
            pairs = {(case, seed) for group, case, seed in plan["jobs"]}
            self.assertEqual((len(pairs), len(plan["jobs"])), (36, 180))
            run_batch(plan, folder, "large", (0, 36), .72)
            local.assert_not_called()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], "large")
            run_batch(plan, folder, "local", (0, 36), .72)
            self.assertEqual(run.call_args_list[1].args[0], "independent")
            local.assert_called_once()
            self.assertCountEqual([c.args[0] for c in run.call_args_list],
                                  ["large", "small", "mixed", "independent", "blind"])
            self.assertEqual(len({c.args[1:3] for c in run.call_args_list}), 1)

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
        self.assertEqual(trace["plans"][0]["tasks"]["B"]["status"], "verified")
        self.assertIn("B verified", trace["calls"][-1]["prompt"][-1]["content"])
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

    def test_rejection_feedback_until_next_valid_plan(self):
        ep = episode()
        ep.decisions = [{}] * 10
        ep.expert = Sequence("large", [dict(PLAN, assign={"B": {"pick": 1}}), PLAN])
        ep.leader.plan(ep)
        ep.decisions.extend([{}] * 6)
        ep.leader.plan(ep)
        prompt = ep.calls[-1]["prompt"][1]["content"]
        self.assertIn('No active tasks. Omit "review"', prompt)
        self.assertIn("Pick 1 belonged to A, not B", prompt)
        self.assertEqual(ep.leader.history[-1]["active"], {"A":"T1", "B":"T2"})
        self.assertNotIn("Previous update rejected", ep.leader.view(ep, "pending")[0][1]["content"])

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


def staged_episode():
    ep = episode()
    ep.apply("B", Action("investigate", "calc_bigmul_8a0c"), {})
    ep.apply("C", Action("investigate", "terminal_2"), {})
    _, choices, refs = ep.leader.view(ep, "initial")
    pick = next(k for k, (_,m,_) in choices.items() if m.node == "calc_bigmul_8a0c")
    plan = dict(PLAN, assign={"A":{"pick":1}, "B":{"pick":pick}})
    entry = dict(after=2)
    ep.leader.update(plan, choices, refs, ep, entry)
    ep.leader.history.append(entry)
    ep.apply("B", Action("tool_call", "calc_bigmul_8a0c", dict(a="P5", b="P11")), {})
    return ep


class TestVerification(unittest.TestCase):
    def test_numbered_evidence_visibility_and_withdrawal(self):
        ep = staged_episode()
        view, moves = numbered.view(ep, "C")
        self.assertTrue(any("E3.product" in a.arguments.values() for a in moves))
        for move in moves:
            self.assertTrue(set(move.arguments.values()) <= set(view.refs))
        ep.book.reject("calc_bigmul_8a0c", "a", "P5")
        view, moves = numbered.view(ep, "C")
        self.assertNotIn("E3.product", view.refs)
        self.assertFalse(any("E3.product" in a.arguments.values() for a in moves))

    def test_review_menu_and_port_candidates(self):
        ep = staged_episode()
        messages, choices, refs = ep.leader.view(ep, "difficulty")
        text = messages[1]["content"]
        self.assertIn("T1 | revise | -", text)
        self.assertIn("T2 | accept/test/revise | E3.product", text)
        pick = next(k for k, (_,_,out) in choices.items() if out == "hex_result")
        line = next(s for s in text.splitlines() if s.startswith(f"C pick={pick} "))
        self.assertIn("num2[E3.product", line)
        ep.book.reject("terminal_2", "num2", "E3.product")
        text = ep.leader.view(ep, "difficulty")[0][1]["content"]
        line = next(s for s in text.splitlines() if "-> hex_result " in s and "pick=" in s)
        self.assertNotIn("E3.product", line.split("num2[")[1].split("]")[0])
        with self.assertRaisesRegex(ValueError, "num2=E3.product"):
            assignments({"C":dict(pick=pick, must=dict(num2="E3.product"))}, choices, ep.book, refs, 2)

    def test_trial_accept_and_partial_replan(self):
        ep = staged_episode()
        a, b = ep.leader.tasks.values()
        self.assertEqual(b.status, "delivered")
        _, choices, refs = ep.leader.view(ep, "difficulty")
        pick = next(k for k, (_,_,out) in choices.items() if out == "hex_result")
        update = dict(review={b.id:["test",b.delivery,"try at terminal"]},
                      first="C",assign={"C":dict(pick=pick,must=dict(num2=b.delivery))})
        entry = {}
        ep.leader.update(update, choices, refs, ep, entry)
        self.assertEqual(entry["active"], {"A":"T1","B":"T2","C":"T3"})
        self.assertIs(a, ep.leader.tasks["A"])
        self.assertIn("try at terminal", actor_view(ep,"C","").messages[1]["content"])
        ep.leader.update(dict(review={b.id:["accept",b.event,"proceed"]}), choices, refs, ep, {})
        self.assertEqual(b.status, "accepted")
        self.assertEqual(ep.book.notes["E3.a"].state, "pending")
        self.assertNotIn((b.node,"a"), ep.book.accepted)

    def test_review_rejection_is_atomic(self):
        ep = staged_episode()
        _, choices, refs = ep.leader.view(ep, "difficulty")
        a,b = ep.leader.tasks.values()
        for change in (dict(review={b.id:["accept","E1","OK"]}),
                       dict(review={b.id:["test","E3.wrong","inspect"]}),
                       dict(review={"T7":["revise","-","unknown"]}),
                       dict(review={b.id:["accept","E3","use"]},assign={"A":{"pick":1}},first="A"),
                       dict(review={b.id:["revise","E3","remove"]},first="B")):
            with self.assertRaises(ValueError):
                ep.leader.update(change, choices, refs, ep, {})
            self.assertEqual(ep.leader.tasks, {"A":a,"B":b})
            self.assertEqual(b.status, "delivered")
        ep.leader.update(dict(review={b.id:["revise","E3","wrong source"]}, first="A"),
                         choices, refs, ep, {})
        self.assertEqual(ep.leader.tasks, {"A":a})
        self.assertEqual(b.status, "revised")

    def test_withdrawal_reopens_only_dependencies(self):
        ep = staged_episode()
        a,b = ep.leader.tasks.values()
        ep.book.reject(b.node, "a", "P5")
        with self.assertRaises(ValueError):
            b.check_review(["accept","E3.product","invalid"], ep.book)
        ep.apply("C", Action("investigate", "calc_gcd"), {})
        self.assertEqual(b.status,"withdrawn")
        self.assertEqual(b.withdrawn, ["E3.product"])
        self.assertIs(ep.leader.assignment("A"), a)
        self.assertIs(ep.leader.assignment("B"), b)

    def test_downstream_and_selected_delivery_are_separate(self):
        ep = staged_episode()
        b = ep.leader.tasks["B"]
        ep.apply("B", Action("tool_call", b.node, dict(a="P2",b="P11")), {})
        b.follow_evidence(ep.book, dict(id="E5",refs={"x":"E3.product"},changes={"E5.x":"confirmed"}))
        self.assertEqual(b.delivery,"E3.product")
        self.assertEqual(b.uses["E3.product"], {"E5.x":"confirmed"})
        self.assertEqual(b.status, "delivered")
        b.check_review(["test","E4.product","compare"], ep.book)
        b.review(["test","E4.product","compare"])
        self.assertEqual(b.delivery,"E4.product")
        self.assertIn("E3.product", b.uses)

    def test_reveal_and_native_submission(self):
        t = Task("T1","box","use_item",["key"],"",{}, "Unlock", reveal="door")
        e = dict(id="E1", refs=dict(key="P0"), result=dict(ok=True), published=[], error="")
        t.record(e, [["A","other"]])
        self.assertEqual(t.status,"mismatch")
        t.record(dict(e,id="E2"), [["B","door"]])
        self.assertEqual(t.status,"verified")
        t = Task("T2","goal","submit_answer",["answer"],"",{}, "Submit")
        self.assertEqual(t.outcome(dict(e, refs=dict(answer="P0"))), "failed")
        self.assertEqual(t.outcome(dict(e, refs=dict(answer="P0"), result=dict(is_win=True))), "verified")
