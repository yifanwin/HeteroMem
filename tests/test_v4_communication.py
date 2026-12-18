import json
from types import SimpleNamespace
import unittest

from heteromem.memory import Notebook
from heteromem.v3.protocol import Action
from heteromem.v4.communication import Channel
from heteromem.v4.review import question


class TestCommunication(unittest.TestCase):
    def setUp(self):
        self.channel = Channel("team")
        book = Notebook(["node", "node", "other"])
        self.ep = SimpleNamespace(channel=self.channel, book=book, cfg={"variant":"team"},
                                  room=SimpleNamespace(goal="exit",visible={"A":{"csv":{}}, "B":{"path":{}}, "C":{}}),
                                  calls=[], decisions=[{}], corrections={}, waiting=set(), requests={},
                                  request_log=[], group="mixed", events_in_view=lambda:book.events)
        for node, role in [("csv","A"), ("path","B")]:
            info = dict(inputs=[dict(name=k,type="Text_Generic") for k in ("src","dst")],
                        outputs=[dict(name="rows",type="Text_Generic")])
            book.record(role,node,"investigate",{}, {}, dict(details=info))

    def send(self, msg, role="A", action=Action("wait"), **extra):
        self.ep.calls.append(dict(role=role,raw=json.dumps(dict(msg=msg, **extra))))
        d = dict(retrieved=["P0","P1","P2"], inbox=[])
        self.channel.send(self.ep,role,action,d)
        return d

    def suggest(self, port="src", ref="P0"):
        return self.send(dict(type="suggest",node="path",port=port,ref=ref,reason="possible"))

    def test_dedup_permissions_and_retraction(self):
        self.assertIn("message_error", self.suggest(ref="E99"))
        self.assertIn("message_error", self.suggest(port="unknown"))
        self.assertEqual(self.suggest()["sent"], self.suggest()["sent"])
        self.assertFalse(self.ep.book.notes)
        self.assertFalse(self.channel.inbox(self.ep,"B",["P2"])[0])
        self.assertIn("UNVERIFIED",self.channel.inbox(self.ep,"B",["P0"])[0][0])
        self.assertIn("message_error",self.send(dict(type="retract",id="M1"),"B"))
        self.send(dict(type="retract",id="M1"))
        self.assertFalse(self.channel.inbox(self.ep,"B",["P0"])[0])

    def test_specific_denial_and_descendants(self):
        self.suggest()
        self.suggest("dst")
        book = self.ep.book
        e = book.record("B","path","tool_call",{"src":"P0"},{"src":"node"},
                        dict(output_values=dict(rows="derived")))
        self.channel.update(self.ep,dict(event=e["id"],inbox=["M1"]))
        self.assertEqual(self.channel.messages[0].state,"pending")
        self.assertTrue(self.channel.log[0]["shown"])
        e = book.record("B","path","tool_call",{"src":"P1"},{"src":"node"},
                        dict(error="Incorrect parameters: src"))
        self.channel.update(self.ep,dict(event=e["id"],inbox=[]))
        self.assertEqual([m.state for m in self.channel.messages],["rejected","pending"])
        self.assertTrue(book.withdrawn("E3.rows"))
        self.assertFalse(book.blocked("path","dst","P0"))

    def test_blocked_and_delivered(self):
        self.ep.request_log.append(dict(sender="A", owner="B",node="path",field="rows",
                                        opened=1,fulfilled=None))
        self.channel.update(self.ep, dict(purpose=["csv","need path"]))
        d = self.send(dict(type="blocked",request="R1",port="dst",reason="missing"),"B")
        self.assertEqual(d["sent"], "M2")
        self.ep.request_log[0]["fulfilled"]="E3"
        self.ep.book.record("B","path","tool_call",{}, {}, dict(output_values=dict(rows="new")))
        self.channel.update(self.ep,dict(event="E3",inbox=[]))
        self.assertEqual([m.state for m in self.channel.messages], ["delivered"]*2)

    def test_router_requires_evidence_or_stalled_cycle(self):
        self.ep.requests = {("A","csv","rows"):"B", ("B","path","rows"):"A"}
        d = self.suggest()
        self.assertIsNone(question(self.ep, Action("wait"), d))
        self.ep.waiting.add("B")
        self.assertEqual(question(self.ep, Action("wait"), d).reason,"cycle")
        self.ep.requests.clear()
        self.suggest("dst")
        self.assertIsNone(question(self.ep,Action("request_expert","path"),d))
        self.ep.book.record("B","path","tool_call",{"src":"P2"},{"src":"other"},dict(error="failed"))
        self.assertEqual(question(self.ep,Action("request_expert","path"),d).reason,"conflict")

    def test_reopen_on_invalidated_delivery(self):
        book = self.ep.book
        e = book.record("B","path","tool_call",{"src":"P0"},{"src":"node"},
                        dict(output_values=dict(rows="derived")))
        self.ep.request_log.append(dict(sender="A",owner="B",node="path",field="rows",
                                        opened=1,fulfilled=e["id"]))
        self.ep.decisions.append({})
        e = book.record("B","path","tool_call",{"src":"P1"},{"src":"node"},
                        dict(error="Incorrect parameters: src"))
        self.channel.update(self.ep,dict(event=e["id"],inbox=[]))
        self.assertEqual(self.ep.requests, {("B","path","rows"):"A"})
        self.assertEqual(len(self.ep.request_log),2)
        self.assertIsNone(self.ep.request_log[1]["fulfilled"])

    def test_replanning_for_shared_blocker(self):
        self.ep.requests = {("B","path","rows"):"AC"}
        d = self.suggest()
        for k in ["P0","P2"]:
            self.ep.book.record("B","path","tool_call",{"src":k},
                                {"src":self.ep.book.facts[k].value},dict(error="failed"))
            q = question(self.ep,Action("wait"),d)
            if k=="P0":
                self.assertIsNone(q)
        self.assertEqual(q.reason,"bottleneck")

    def test_qualified_target_must_match_owner(self):
        msg = dict(type="suggest",node="B/path",port="dst",ref="P0",reason="test")
        self.assertEqual(self.send(msg)["sent"], "M1")
        self.assertEqual(self.channel.messages[0].node, "path")
        self.assertIn("message_error",self.send(dict(msg,node="C/path")))
        self.assertIn("message_error",self.send(dict(msg,node="B")))
        self.channel.version = 2
        self.assertIn("message_error",self.send(msg))
