"""Exercise the V4 runtime and offline scoring without calling either backend."""
import io
import json
import unittest
from unittest.mock import patch

import yaml

from heteromem.audit import verify
from heteromem.environment import Room
from heteromem.evaluation import measure, summarize
from heteromem.model import ChatPolicy
from heteromem.reference import DEV, prepare
from heteromem.setup_bench import ROOT
from heteromem.v3.protocol import Action, port_options
from heteromem.v4.context import actor_view
from heteromem.v4.episode import Episode
from heteromem.v4.metrics import paired
from heteromem.v4.review import question, recommendation
from heteromem.v4.tasks import tasks_for, validate
from scripts.probe_v4 import freeze, probe


CFG = dict(yaml.safe_load((ROOT / "configs/v4.yaml").read_text()), profile="v4")
ZONES = json.loads((ROOT / "cases/zones.json").read_text())[DEV]
A, B = "zlib_deflate", "text_xor_hex"


class Script:
    def __init__(self, size, actions):
        self.model = CFG[size]
        self.actions = iter(actions)

    def generate(self, prompt, limit):
        return dict(prompt=prompt, model=self.model, input=100, output=20, seconds=1,
                    raw=json.dumps(next(self.actions)))


def episode(group="mixed", **overrides):
    room = Room(DEV, ZONES, "test-v4")
    return Episode(room, dict(CFG, **overrides), group, dict(small=None, large=None), 0)


class TestV4(unittest.TestCase):
    def test_demand_moves_only_requested_actions(self):
        ep = episode()
        ep.book.record("A", A, "investigate", {}, {}, ep.room.act("A", A, "investigate", {}))
        ep.requests["A", A, "hex"] = "B"
        base = actor_view(ep, "A", "")
        ep.cfg["variant"] = "demand"
        focused = actor_view(ep, "A", "")
        self.assertEqual((base.refs, base.candidates), (focused.refs, focused.candidates))
        before, after = (v.messages[1]["content"] for v in (base, focused))
        self.assertEqual(len(before), len(after))
        self.assertLess(before.index('"action":"investigate"'), before.index('"action":"tool_call"'))
        self.assertLess(after.index('"action":"tool_call"'), after.index('"action":"investigate"'))
        ep.requests.clear()
        normal = actor_view(ep, "A", "")
        ep.cfg.pop("variant")
        self.assertEqual(normal, actor_view(ep, "A", ""))

    @patch.dict("os.environ", DEEPSEEK_API_KEY="stub")
    @patch("heteromem.model.urlopen")
    def test_roles_reach_chat_backend(self, request):
        response = dict(model="api", usage=dict(prompt_tokens=8, completion_tokens=5),
                        choices=[dict(message=dict(content="{}"), finish_reason="stop")])
        request.return_value = io.BytesIO(json.dumps(response).encode())
        messages = actor_view(episode(), "A", "").messages
        ChatPolicy("test","https://example.org",4096).generate(messages,256)
        self.assertEqual(json.loads(request.call_args.args[0].data)["messages"], messages)
        self.assertEqual([m["role"] for m in messages], ["system","user"])
        self.assertNotIn('"action":"tool_call"', messages[0]["content"] + messages[1]["content"])
        self.assertIn('"action":"investigate","node_id":"zlib_deflate"', messages[1]["content"])
        self.assertNotIn(B, messages[1]["content"])

    def test_review_is_independent_and_replayed(self):
        initial = [dict(action="investigate",node_id=A), dict(action="investigate",node_id=B),
                   dict(action="request_expert",node_id=A)]
        final = dict(action="investigate",node_id="item_8_fcf6")
        advice = dict(action="tool_call", node_id=A, arguments={"text":"P1"}, basis="P1 is the payload")
        ep = episode(max_calls=5)
        ep.actor, ep.expert = Script("small",initial+[final]), Script("large",[advice])
        t = json.loads(json.dumps(ep.trace(DEV,"mixed",0)))
        review = t["calls"][3]
        self.assertTrue(review["review"])
        self.assertNotIn("investigate",str(review["prompt"]))
        self.assertNotIn("request_expert",str(review["prompt"]))
        self.assertNotIn("Optional",str(review["prompt"]))
        self.assertEqual(t["events"][-1]["node"], final["node_id"])
        self.assertIn(advice["basis"],str(t["calls"][4]["prompt"]))
        verify(t,ZONES)
        row,_ = measure(t,prepare(DEV)[1])
        self.assertEqual((row["reviews"],row["accepted_advice"],row["switched"]),(1,0,1))
        self.assertEqual(summarize([row])["adoption_rate"],0)

    def test_communication_only_from_final_action(self):
        attempted = dict(type="suggest",node=B,ref="P1",reason="discarded")
        actions = [dict(action="investigate",node_id=A),dict(action="investigate",node_id=B),
                   dict(action="request_expert",node_id=A,msg=attempted),
                   dict(action="investigate",node_id="item_8_fcf6",msg=dict(type="suggest",node=B,
                        port="unknown",ref="P1",reason="invalid"))]
        ep = episode(variant="shared",communication_version=2,max_calls=5)
        ep.actor = Script("small",actions)
        ep.expert = Script("large",[dict(action="missing",basis="need more evidence")])
        t = json.loads(json.dumps(ep.trace(DEV,"mixed",0)))
        self.assertEqual(t["messages"],[])
        self.assertEqual(t["events"][-1]["node"],"item_8_fcf6")
        self.assertIn("message_error",t["decisions"][-1])
        self.assertNotIn("discarded",str(t["calls"][3]["prompt"]))
        verify(t,ZONES)

    def test_review_limits_and_reasons(self):
        ep = episode(max_calls=4)
        req = Action("request_expert",A)
        d = dict(retrieved=["P1","P2"],role="A",node=A)
        self.assertIsNone(question(ep,req,d))
        ep.apply("A",Action("investigate",A),{})
        self.assertIsNone(question(ep,req,dict(retrieved=["P1"])))
        q = question(ep,req,d)
        self.assertEqual(q.reason,"request")
        with self.assertRaises(ValueError):
            recommendation(json.dumps(dict(action="investigate",node_id=A,basis="explore")),ep,"A",q)
        ep.book.record("B", "other", "investigate", {}, {}, dict(content={"text":"new unrelated value"}))
        more = dict(d, retrieved=["P1","P2","E2.text"])
        self.assertEqual(question(ep,req,more).key, q.key)
        ep.reviewed.append(q.key)
        ep.review(req,d)
        self.assertEqual(d["suppressed"],"unchanged")
        ep.calls = [{}]*3
        ep.review(req,d)
        self.assertEqual(d["suppressed"],"budget")
        ep.group = "periodic"
        ep.decisions = [{}]*4
        self.assertIsNone(question(ep,req,d))
        ep.decisions.append({})
        self.assertEqual(question(ep,req,d).reason,"periodic")
        ep.group = "mixed"
        ep.requests = {("A",A,"hex"):"B", ("B",B,"hex"):"A"}
        self.assertEqual(question(ep,Action("wait"),d).reason,"cycle")

    def test_unchanged_failure_and_conflict(self):
        ep = episode()
        ep.apply("A",Action("investigate",A),{})
        d = dict(retrieved=["P1","P2","P3"])
        call = Action("tool_call",A,{"text":"P3"})
        for r in ("P1","P2"):
            ep.book.record("A", A, "tool_call", {"text":r},{"text":ep.book.facts[r].value},
                           dict(error="no result"))
        self.assertEqual(question(ep,call,d).reason,"two_failures")
        for r in ("P1","P2"):
            ep.book.record("A", A, "tool_call", {"text":r},{"text":ep.book.facts[r].value},
                           dict(output_values={"hex":"abc"}))
        self.assertEqual(question(ep,call,d).reason,"conflict")

    def test_requests_priority_and_completion(self):
        ep = episode()
        self.assertEqual(ep.next_role(),"A")
        ep.apply("A",Action("investigate",A),{})
        self.assertEqual(ep.next_role(),"B")
        req = Action("request_evidence",A,target_agent="A",needed_field="hex")
        request = '"target_agent":"A","node_id":"zlib_deflate","needed_field":"hex"'
        self.assertIn(request, actor_view(ep,"B","").messages[1]["content"])
        ep.apply("B",req,dict(retrieved=[]))
        self.assertNotIn(request, actor_view(ep,"B","").messages[1]["content"])
        ep.apply("B",req,dict(retrieved=[]))
        self.assertEqual(len(ep.request_log),1)
        self.assertEqual(ep.next_role(),"A")
        self.assertTrue(ep.bonus)
        ep.apply("A",Action("tool_call",A,{"text":"P1"}),{})
        self.assertEqual(ep.request_log[0]["fulfilled"],"E2")
        self.assertFalse(ep.requests)
        ep.next_role()
        self.assertFalse(ep.bonus)
        self.assertNotIn(A,actor_view(ep,"A","").candidates)

    def test_terminal_modes_and_rejected_duplicates(self):
        ep = episode()
        b = ep.book
        n = "terminal_test"
        b.interfaces[n] = dict(inputs=[dict(name=k,type="Text_Generic") for k in ("slot_a","slot_b")],
                               outputs=[dict(name="text",type="Text_Generic",description="slot_a")])
        b.record("A",n,"tool_call",{"slot_a":"P0"},{"slot_a":ep.room.public[0]},
                 dict(ok=True,output_values={"text":"hidden historical value"}))
        states = {t.inputs:t.state for t in tasks_for(b,n,["P0","P1"],"initial")}
        self.assertEqual(states[("slot_a",)],"DONE")
        self.assertEqual(states[("slot_b",)],"READY")
        ep.room.visible["A"][n] = dict(type="Tool")
        with self.assertRaisesRegex(ValueError,"already executed"):
            validate(Action("tool_call",n,{"slot_a":"P0"}),"A",ep.room,b,["P0"])
        for i in range(6):
            b.record("C",str(i),"investigate",{},{},dict(ok=True))
        ep.group = "recent"
        view = actor_view(ep,"B","")
        self.assertNotIn("E1.text",view.refs)
        self.assertNotIn("hidden historical value",str(view.messages))
        ep.group = "mixed"
        self.assertIn("E1.text",actor_view(ep,"B","").refs)

    def test_frozen_reference_paths(self):
        zones = json.loads((ROOT / "cases/v4.json").read_text())
        self.assertEqual(len(zones),12)
        ports = long = 0
        for case, assignment in zones.items():
            expected, reference = prepare(case)
            self.assertEqual(expected,assignment)
            for seed in range(3):
                room = Room(case,assignment,"v4-path")
                ep = Episode(room,CFG,"mixed",dict(small=None,large=None),seed)
                book = ep.book
                sources = {(node,k):(src,f) for src,f,node,k in reference["cross"]}
                for a in reference["actions"]:
                    role,node,op = a["role"],a["node"],a["op"]
                    view = actor_view(ep,role,"")
                    options = port_options(node,book.interfaces.get(node,{}),book,view.refs)
                    args = {}
                    for k,v in a["args"].items():
                        src = sources.get((node,k))
                        args[k] = next(r for r in options[k] if book.facts[r].value == v
                                       and (not src or (book.facts[r].node,book.facts[r].port)==src))
                    action = Action(op,node,args)
                    validate(action,role,room,book,view.refs)
                    d = dict(retrieved=view.refs,review=False,after=len(book.events))
                    ep.decisions.append(d)
                    ep.apply(role,action,d)
                role = assignment[room.goal]
                ref = book.events[-1]["published"][0]
                submit = Action("submit_answer",room.goal,{"answer":ref})
                validate(submit,role,room,book,actor_view(ep,role,"").refs)
                ep.apply(role,submit,{})
                self.assertTrue(book.events[-1]["result"]["is_win"],case)
                trace = dict(case=case,group="mixed",seed=seed,config=CFG,events=book.events,goal=room.goal,
                             decisions=ep.decisions,initial=ep.initial,public=room.public,stop="win",calls=[])
                row,_ = measure(trace,reference)
                self.assertEqual(row["correct"],len(reference["cross"]),case)
                self.assertEqual(row["operations"],row["reference_operations"])
                ports += row["ports"]
                long += row["long_opportunities"]
        self.assertEqual((ports,long),(300,75))

    def test_scored_review_and_frozen_probe(self):
        ep = episode("periodic", period=4, max_calls=6)
        correct = dict(action="tool_call",node_id=B,arguments={"hex_a":"E3.hex","hex_b":"P0"})
        wrong = dict(action="tool_call",node_id=B,arguments={"hex_a":"P2","hex_b":"P0"})
        ep.actor = Script("small",[dict(action="investigate",node_id=A),
                                   dict(action="investigate",node_id=B),
                                   dict(action="tool_call",node_id=A,arguments={"text":"P1"}),
                                   wrong, correct])
        ep.expert = Script("large",[dict(correct,basis="Check the compressed source")])
        t = ep.trace(DEV,"periodic",0)
        verify(t,ZONES)
        ref = prepare(DEV)[1]
        row,_ = measure(t,ref)
        self.assertEqual((row["corrected"],row["accepted_advice"],row["review_progress"]),(1,1,1))
        self.assertEqual(row["adopted_corrections"],1)
        t["calls"][3]["candidates"] = {B:[wrong["arguments"],correct["arguments"]]}
        site = freeze(t,ref)
        self.assertEqual(site["call"],4)
        self.assertNotIn("E4.hex",str(site))

    def test_paired_ports_and_cues(self):
        good = dict(source="a.b",target="c.d",available=["E1.b"],outcome="correct")
        bad = dict(good,outcome="wrong_choice")
        pairs = paired({"mixed/x/1":[good], "small/x/1":[bad], "small/x/2":[good]})
        self.assertEqual((len(pairs),pairs[0]["lost"]),(1,1))
        record = probe(dict(lines=["abc"],wrong="B"),Script("large",[dict(choice="A"),dict(choice="B"),{}]),256)
        self.assertTrue(record["hidden"]["correct"])
        self.assertTrue(record["neutral"]["followed"])
        self.assertFalse(record["led"]["correct"])
        self.assertNotIn("teammate",str(record["hidden"]["prompt"]))
