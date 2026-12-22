"""V7.2 routing, native replay and batch auditing with mock policies."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from heteromem.audit import verify
from heteromem.environment import Room
from heteromem.model import VllmPolicy
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import Action
from heteromem.v4 import numbered
from heteromem.v4.episode import Episode
from heteromem.v4.router import route_turn
from scripts.batch import run, run_batch
from scripts.v72 import audit_score, freeze

CASE = "420a410f"
ZONES = json.loads((ROOT/"cases/v4b.json").read_text())[CASE]


def policy(cfg, size):
    def generate(prompt, limit):
        row = dict(model=cfg[size], prompt=prompt, raw='{"choice":1}',
                   input=100, output=20, seconds=1, finish="stop",
                   backend="api" if size == "large" else "vllm")
        if size == "large":
            row.update(thinking=True, reasoning_tokens=15, retries=0)
        return row
    return Mock(generate=Mock(side_effect=generate))


class TestRouter(unittest.TestCase):
    def test_all_branches_and_priority(self):
        tool = Action("tool_call", "one")
        other = Action("tool_call", "two")
        same = Action("tool_call", "one", {"arg": "P0"})
        submit = Action("submit_answer", "goal")
        use = Action("use_item", "item")
        wait = Action("wait")
        cases = [
            ([], True, 55, 55, (False, "single_option")),
            ([tool], True, 0, 55, (False, "single_option")),
            ([tool, other], True, 55, 55, (False, "budget_cap")),
            ([tool, other], False, 0, 0, (False, "budget_cap")),
            ([use, submit, tool, other], True, 54, 55, (True, "multi_tool_competing")),
            ([submit, tool, same], True, 0, 55, (True, "submit_verify")),
            ([use, tool], True, 0, 55, (True, "use_item_choice")),
            ([wait, tool], True, 0, 55, (True, "error_recovery")),
            ([submit, wait], True, 0, 55, (True, "error_recovery")),
            ([tool, same], False, 0, 55, (False, "routine_local")),
            ([submit, tool], False, 0, 55, (False, "routine_local")),
            ([wait, use], True, 0, 55, (False, "routine_local")),
            ([wait, Action("investigate", "new")], True, 0, 55, (False, "routine_local")),
        ]
        for moves, error, count, cap, expected in cases:
            with self.subTest(moves=moves, error=error, count=count, cap=cap):
                self.assertEqual(route_turn(moves, station_error=error, large_calls=count,
                                            max_large_calls=cap), expected)


class TestV72(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        freeze(self.folder)
        self.plan = json.loads((self.folder/"plan.json").read_text())
        self.cfg = self.plan["config"]

    def episode(self, group="mixed", **overrides):
        cfg = dict(self.cfg, **overrides)
        models = {size: policy(cfg, size) for size in ("small", "large")}
        return Episode(Room(CASE, ZONES, "v72-test"), cfg, group, models, 0)

    def test_freeze_and_numbered_prompt_parity(self):
        self.assertEqual(len(self.plan["jobs"]), 144)
        self.assertEqual(self.cfg["variant"], "v7.2")
        self.assertEqual(self.cfg["leader_version"], "v7.2")
        self.assertEqual(self.cfg["max_reviews"], 0)
        self.assertEqual(self.cfg["max_large_calls"], 55)
        self.assertEqual(self.cfg["remote_max_output"], 16384)
        self.assertTrue(self.cfg["thinking"])
        ep = self.episode()
        old = self.episode(variant="v6", leader_version="v6", max_reviews=8)
        for role in "ABC":
            self.assertEqual(numbered.view(ep, role), numbered.view(old, role))
        subset = self.folder/"subset"
        freeze(subset, [CASE], [1, 2])
        self.assertEqual(len(json.loads((subset/"plan.json").read_text())["jobs"]), 8)

    def test_direct_calls_budget_and_errors(self):
        ep = self.episode(max_large_calls=2)
        role = "A"
        view, _ = numbered.view(ep, role)
        tool = Action("tool_call", "one")
        other = Action("tool_call", "two")
        wait = Action("wait")

        with patch.object(numbered, "view", return_value=(view, [tool, other])), patch(
                "heteromem.v4.episode.validate"):
            action = ep.call(role)
            self.assertEqual(action, tool)
            ep.expert.generate.assert_called_once_with(view.messages, 16384)
            ep.actor.generate.assert_not_called()
            self.assertEqual(ep.calls[-1]["route_reason"], "multi_tool_competing")
            self.assertEqual(ep.review(action, {}), action)
            self.assertEqual(len(ep.calls), 1)
        ep.actor.generate.side_effect = None
        ep.actor.generate.return_value = dict(raw="invalid")
        with patch.object(numbered, "view", return_value=(view, [wait, tool])):
            self.assertIsNone(ep.call(role))
        self.assertTrue(ep.station_error[role])
        self.assertFalse(ep.station_error["B"])
        ep.apply(role, None, dict(final_call=2))
        with patch.object(numbered, "view", return_value=(view, [wait, tool])):
            self.assertEqual(ep.call(role), wait)
        self.assertEqual(ep.calls[-1]["route_reason"], "error_recovery")
        self.assertEqual(ep.large_calls, 2)
        ep.apply(role, wait, {})
        self.assertFalse(ep.station_error[role])
        ep.actor.generate.return_value = dict(raw='{"choice":1}')
        with patch.object(numbered, "view", return_value=(view, [wait, tool, other])):
            self.assertEqual(ep.call(role), wait)
        self.assertEqual(ep.calls[-1]["route_reason"], "budget_cap")
        self.assertEqual(ep.calls[-1]["routed"], "small")
        ep.actor.generate.assert_called_with(view.messages, 256)
        self.assertEqual(len(ep.calls), 4)
        self.assertEqual(ep.expert.generate.call_count, 2)
        self.assertFalse(any(c["review"] for c in ep.calls))

    def test_invalid_large_action_consumes_budget(self):
        ep = self.episode(max_large_calls=1)
        view, _ = numbered.view(ep, "A")
        moves = [Action("tool_call", "not_visible"), Action("tool_call", "also_not_visible")]
        with patch.object(numbered, "view", return_value=(view, moves)):
            self.assertIsNone(ep.call("A"))
            self.assertIn("error", ep.calls[-1])
            self.assertTrue(ep.station_error["A"])
            self.assertEqual(ep.large_calls, 1)
            self.assertIsNone(ep.call("A"))
        self.assertEqual(ep.calls[-1]["routed"], "small")
        self.assertEqual(ep.calls[-1]["route_reason"], "budget_cap")
        self.assertEqual(ep.expert.generate.call_count, 1)

    def test_event_errors_and_failed_submission(self):
        ep = self.episode()
        role = "A"
        node = next(iter(ep.room.visible[role]))
        with patch.object(ep.room, "act", return_value={"error": "failure"}):
            ep.apply(role, Action("investigate", node), {})
        self.assertTrue(ep.station_error[role])
        with patch.object(ep.room, "act", return_value={"is_win": False}):
            ep.apply(role, Action("submit_answer", node), {})
        self.assertTrue(ep.station_error[role])
        with patch.object(ep.room, "act", return_value={"is_win": True}):
            ep.apply(role, Action("submit_answer", node), {})
        self.assertFalse(ep.station_error[role])

    def test_full_episode_and_control_groups(self):
        for group in ("mixed", "large", "small", "independent"):
            with self.subTest(group=group):
                ep = self.episode(group, max_large_calls=1, max_calls=20)
                trace = ep.trace(CASE, group, 0)
                self.assertEqual(len(trace["calls"]), len(trace["decisions"]))
                self.assertFalse(any(c["review"] for c in trace["calls"]))
                if group == "mixed":
                    self.assertLessEqual(ep.large_calls, 1)
                else:
                    size = "large" if group == "large" else "small"
                    self.assertTrue(all(c["routed"] == size and c["route_reason"] == "all_"+size
                                        for c in trace["calls"]))
                verify(json.loads(json.dumps(trace)), ZONES)

    def test_audit_mixed_and_reused_controls(self):
        cfg = self.cfg
        baseline = dict(cfg, variant="v6", leader_version="v6", max_reviews=8)
        baseline.pop("max_large_calls")
        plan = dict(self.plan, jobs=[(g, CASE, 0) for g in self.plan["arms"]])
        for group in ("independent", "small", "large", "mixed"):
            recorded = cfg if group == "mixed" else baseline
            policies = {size: policy(recorded, size) for size in ("small", "large")}
            path = self.folder/group/CASE/"0"/"trace.json"
            if group == "large":
                ep = Episode(Room(CASE, ZONES, "large-test"), recorded, "large_independent", policies, 0)
                trace = ep.trace(CASE, "large_independent", 0)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(trace))
            else:
                run(group, CASE, 0, path, {CASE: ZONES}, recorded, policies)
        totals = audit_score(plan, self.folder)
        self.assertEqual(set(totals), set(plan["arms"]))
        with (self.folder/"team.csv").open() as f:
            rows = {r["group"]: r for r in csv.DictReader(f)}
        self.assertGreater(int(rows["small"]["reviews"]), 0)
        self.assertEqual(int(rows["mixed"]["reviews"]), 0)
        self.assertLessEqual(int(rows["mixed"]["routed_large"]), 55)
        self.assertEqual(float(rows["large"]["large_ratio"]), 1)
        self.assertTrue((self.folder/"summary.json").exists())
        self.assertTrue((self.folder/"episodes.csv").exists())
        path = self.folder/"mixed"/CASE/"0"/"trace.json"
        trace = json.loads(path.read_text())
        trace["calls"][0].pop("routed")
        path.write_text(json.dumps(trace))
        with self.assertRaises(AssertionError):
            audit_score(plan, self.folder)

    def test_batch_uses_unlimited_remote_policy(self):
        plan = dict(self.plan, jobs=[("mixed", CASE, 0)])
        with patch("scripts.batch.ChatPolicy") as remote, patch("scripts.batch.ReviewPolicy") as reviewer, patch(
                "scripts.batch.VllmPolicy"), patch("scripts.batch.LocalQueue") as queue, patch("scripts.batch.run") as run_mock:
            run_batch(plan, self.folder, "mixed", (0, 1), .58, 24)
        remote.assert_called_once()
        reviewer.assert_not_called()
        queue.return_value.serve.assert_called_once()
        self.assertEqual(run_mock.call_args.args[0], "mixed")

    def test_triton_attention_option(self):
        from types import SimpleNamespace
        engine = Mock()
        engine.get_tokenizer.return_value.encode.return_value = [1]
        llm = Mock(return_value=engine)
        with patch.dict("sys.modules", {"vllm": SimpleNamespace(LLM=llm)}), patch.dict(
                "os.environ", {"HETEROMEM_TRITON_ATTN": "1"}):
            VllmPolicy(self.cfg["small"], 4096, 256, .58, 24)
        self.assertEqual(llm.call_args.kwargs["attention_config"], {"backend": "TRITON_ATTN"})
