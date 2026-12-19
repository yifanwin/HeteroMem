"""Native replay and model-free protocol tests for the revised evaluation."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from heteromem.audit import verify
from heteromem.environment import Room
from heteromem.evaluation import handoffs, measure
from heteromem.memory import Notebook
from heteromem.reference import V4B_REPLACEMENTS, prepare
from heteromem.setup_bench import ROOT
from heteromem.v4.episode import Episode
from heteromem.v4.metrics import common_handoffs
from scripts.v4.bench import Calls, evaluate, routed
from scripts.v4.scenes import CFG, scenes
from scripts.v4.scores import report


class Response:
    def __init__(self, size):
        self.model = CFG[size]

    def generate(self, messages, limit):
        return dict(raw='{"ref":"missing","review":true}', prompt=messages, model=self.model,
                    input=100, output=10, seconds=0)


class TestV4B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rooms = json.loads((ROOT/"cases/v4b.json").read_text())

    def test_suite_and_noninterference(self):
        old = json.loads((ROOT/"cases/v4.json").read_text())
        self.assertEqual(len(self.rooms),12)
        self.assertEqual(set(old)-set(self.rooms),set(V4B_REPLACEMENTS))
        for case in self.rooms.keys() & old.keys():
            self.assertEqual(old[case],self.rooms[case])
        for case in V4B_REPLACEMENTS.values():
            zones,ref = prepare(case)
            self.assertEqual(zones,self.rooms[case])
            self.assertTrue(ref["submit"]["is_win"])
            self.assertGreaterEqual(len(ref["actions"]),15)

    def test_budget_with_and_without_conflict(self):
        inputs = [dict(distinct=2,named=["E1.x"])]*7
        first = [dict(ref="E1.x",request=False) for _ in inputs]
        self.assertEqual(routed(inputs,first,4),({},{}))
        first[0]["ref"]="P0"
        first[1]["ref"]="missing"
        for row in first[2:]:
            row["request"]=True
        dynamic,periodic = routed(inputs,first,4)
        self.assertEqual(list(dynamic.values()),["conflict","uncertain","request","request"])
        self.assertEqual(len(dynamic),len(periodic))

    def test_matching_and_recovery(self):
        book = Notebook(["same"])
        book.interfaces = {"x":{}, "y":{}}
        book.record("A","x","tool_call",{}, {},dict(output_values={"a":"same"}))
        for ref in ["P0","E1.a","E1.a"]:
            book.record("B","y","tool_call",{"b":ref},{"b":"same"},dict(ok=True))
        details = handoffs(dict(config={"suite":"v4b"},events=book.events),
                           dict(cross=[["x","a","y","b"]],actions=book.events))
        self.assertEqual(details[0]["outcome"],"wrong_choice")
        self.assertEqual(details[0]["recovery_steps"],1)
        details[0].update(opportunity_lag=9,choices=3,menu_values=1)
        data = {g+"/case/0":details for g in ["small","large","mixed"]}
        result = common_handoffs(data)
        self.assertEqual(result["long_multi"]["n"],1)
        self.assertIsNone(result["long_menu_multi"]["mc"]["large"])
        del data["large/case/0"]
        self.assertEqual(common_handoffs(data)["complete_triples"],0)

    def test_native_prefix_and_probes(self):
        case = "bce77c44"
        _,ref = prepare(case)
        sites = list(scenes(case,self.rooms[case],0,dict(ref,tier="complex")))
        self.assertEqual(Counter(s["history"] for s in sites),dict(original=13,short=1,delayed=1))
        for i,s in enumerate(sites):
            s["id"] = i
            if s["lag"]>6:
                self.assertNotIn(s["answer"],s["views"]["recent"]["shown"])
            if "wrong" in s:
                self.assertNotIn(s["wrong"],s["same_value"])
                self.assertIn(s["wrong"],s["views"]["ranked"]["allowed"])
            for view in s["views"].values():
                self.assertTrue(set(view["allowed"]) <= set(view["shown"]))
                self.assertLessEqual(sum(r.startswith("E") for r in view["shown"]),CFG["recent"])
        short,long = sites[-2:]
        self.assertEqual((short["node"],short["port"]),(long["node"],long["port"]))
        self.assertEqual(Counter((a["node"],a["op"]) for a in short["order"]),
                         Counter((a["node"],a["op"]) for a in long["order"]))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            small,large = [Calls(folder,k,CFG,Response(k)) for k in ("small","large")]
            tables = evaluate(dict(config=CFG),sites,small,large)
            self.assertTrue(all("Teammate" not in str(c["prompt"]) for c in large.records.values()))
            totals = report(tables,small,large,folder)
            self.assertEqual(totals["usage"]["small"]["cost"],0)
            self.assertGreater(totals["usage"]["large"]["cost"],0)
            self.assertEqual(totals["routing"]["dynamic"]["reviewed"],4)
            self.assertEqual(totals["routing"]["periodic"]["reviewed"],4)
            self.assertEqual(totals["pollution"]["reviewed"]["after"]["n"],
                             sum(s.get("branch",{}).get("rejected",0) for s in sites))
            self.assertEqual(tables, evaluate(dict(config=CFG),sites,
                             Calls(folder,"small",CFG),Calls(folder,"large",CFG)))

    def test_runner_replay(self):
        case = "bdececa9"
        cfg = dict(CFG,suite="v4b",max_calls=3,small_input=0.1,small_output=0.2,gpu_hour_cny=3)
        ep = Episode(Room(case,self.rooms[case],"test-b"),cfg,"mixed",
                     {s:Response(s) for s in ("small","large")},0)
        trace = ep.trace(case,"mixed",0)
        verify(trace,self.rooms[case])
        row,_ = measure(trace,prepare(case)[1])
        self.assertGreater(row["small_input"],0)
        self.assertEqual((row["small_cost"],row["gpu_cost"],row["cost"]),(0,0,row["large_cost"]))
        self.assertEqual(trace["config"]["small_input"],0.1)
        self.assertEqual((row["long_multi"],row["ports"]),(0,7))
