"""Peer reports describe observations or proposed uses. Only native events create facts."""
from dataclasses import asdict, dataclass
import json

from ..environment import ROLES
from ..v3.protocol import port_options


VARIANTS = ('dialogue', 'shared', 'routed', 'team')
GUIDE = """On request_evidence add "consumer":"your inspected device","purpose":"why needed".
If stuck on an incoming request, attach "msg":{"type":"blocked","request":"R1","port":"missing input","reason":"specific gap"} to your action, including wait. Peer reports are unverified."""
SHARE = """
When you have useful evidence for an inspected peer device, attach "msg":{"type":"suggest","node":"peer device","port":"input or empty","ref":"displayed ID","reason":"short basis"}. Use at most one msg, reasons <=80 characters. Retract your suggestion via "msg":{"type":"retract","id":"M1"}."""


def instructions(ep, role, nodes):
    """Use actual interface names rather than placeholders that can be copied verbatim."""
    local = [n for n in nodes if n in ep.book.interfaces]
    hints = []
    if local:
        hints.append('For request_evidence include top-level fields consumer (choose one: '
                     + ', '.join(local) + ') and purpose (short explanation).')
    pending = [f'R{i}' for i,r in enumerate(ep.request_log,1)
               if r['owner']==role and not r['fulfilled']]
    if pending:
        hints.append('When stuck attach msg with type=blocked, request from '
                     + ', '.join(pending) + ', port (missing input name), reason.')
    if ep.channel.share:
        hints.append('Share useful evidence with peers. When applicable prepend msg inside your action JSON '
                     'with type=suggest, node (peer target), port (input name or empty), ref (evidence ID), '
                     'reason (brief justification).')
        own = [m.id for m in ep.channel.messages
               if m.sender == role and m.kind == 'suggest' and m.state == 'pending']
        if own:
            hints.append('Retract your advice with msg type=retract and id from ' + ', '.join(own))
    if hints:
        hints.append('At most one msg object. Keep reasons under 80 characters. Return one action.')
    return hints


@dataclass
class Message:
    id: str
    turn: int
    sender: str
    to: str
    kind: str
    node: str
    port: str = ''
    ref: str = ''
    reason: str = ''
    request: str = ''
    state: str = 'pending'


def inputs(info):
    return [p['name'] for p in info.get('inputs') or info.get('required_inputs', [])]


def peer_target(room, node, version):
    # The peer menu spells a destination as A/device. Both components must agree.
    prefix = ''
    if version >= 3 and isinstance(node, str) and '/' in node:
        prefix, node = node.split('/', 1)
        if prefix not in tuple(ROLES):
            return None, None
    owner = next((r for r in ROLES if node in room.visible[r]), None)
    if prefix and prefix != owner:
        return None, None
    return owner, node


class Channel:
    def __init__(self, variant, version=3):
        self.version = version
        self.share = variant != 'dialogue'
        self.messages: list[Message] = []
        self.log = []

    def header(self, ep, role):
        lines = []
        for i, req in enumerate(ep.request_log, 1):
            if req['owner'] == role and not req['fulfilled']:
                lines.append(f"R{i} {req['sender']} needs {req['node']}.{req['field']}")
        if self.share:
            peers = [f"{e['role']}/{e['node']}({','.join(inputs(ep.book.interfaces[e['node']]))})"
                     for e in ep.book.events if e['op'] == 'investigate' and e['role'] != role
                     and inputs(ep.book.interfaces[e['node']])]
            if peers:
                lines.append('Peer targets (suggest only): ' + ' '.join(dict.fromkeys(peers)))
        return lines

    def inbox(self, ep, role, refs):
        lines, shown = [], []
        for m in reversed(self.messages):
            if role != m.to or m.state != 'pending' or (m.ref and m.ref not in refs):
                continue
            if m.kind == 'blocked' and ep.request_log[int(m.request[1:])-1]['fulfilled']:
                continue
            shown.append(m.id)
            lines.append(f'UNVERIFIED {m.id} {m.sender} {m.kind} {m.request} {m.node}.{m.port} {m.ref} {m.reason}')
            if len(lines) == 2:
                break
        return lines, shown

    def add(self, ep, role, to, kind, node, **fields):
        m = Message(f'M{len(self.messages)+1}', len(ep.decisions), role, to, kind, node, **fields)
        key = (m.to, m.kind, m.node, m.port, m.ref, m.request)
        for old in self.messages:
            if old.state == 'pending' and (old.to,old.kind,old.node,old.port,old.ref,old.request) == key:
                return old.id
        self.messages.append(m)
        return m.id

    def send(self, ep, role, action, d):
        # The last call is always the final regional decision, including after review.
        data = json.loads(ep.calls[-1]['raw'])
        if action.action == 'request_evidence' and 'purpose' in data:
            node, reason = data.get('consumer'), data['purpose']
            if (isinstance(node, str) and node in ep.book.interfaces and node in ep.room.visible[role]
                    and isinstance(reason, str) and reason.strip()):
                d['purpose'] = [node, reason[:80]]
            else:
                d['message_error'] = 'invalid consumer or purpose'
        if 'msg' not in data:
            return
        msg = data['msg']
        if not isinstance(msg, dict) or not all(isinstance(v, str) for v in msg.values()):
            d['message_error'] = 'malformed attachment'
            return
        kind, port, reason = msg.get('type'), msg.get('port', ''), msg.get('reason', '')[:80]
        if kind == 'retract':
            for m in self.messages:
                if m.id == msg.get('id') and m.sender == role and m.kind == 'suggest' and m.state == 'pending':
                    m.state = 'retracted'
                    d['retracted'] = m.id
                    return
        if kind == 'blocked' and reason:
            for i, req in enumerate(ep.request_log, 1):
                if (msg.get('request') == f'R{i}' and role == req['owner'] and not req['fulfilled']
                        and port in inputs(ep.book.interfaces[req['node']])):
                    d['sent'] = self.add(ep, role, req['sender'], kind, req['node'], port=port,
                                         request=f'R{i}', reason=reason)
                    ep.waiting.discard(req['sender'])
                    return
        if kind == 'suggest' and self.share and reason:
            node, ref = msg.get('node'), msg.get('ref')
            owner, node = peer_target(ep.room, node, self.version)
            if (node in ep.book.interfaces and owner and owner != role and ref in d['retrieved']
                    and not ep.book.withdrawn(ref)):
                options = port_options(node, ep.book.interfaces[node], ep.book, d['retrieved'])
                if (ref in options.get(port, []) if port else any(ref in ids for ids in options.values())):
                    d['sent'] = self.add(ep, role, owner, kind, node, port=port, ref=ref, reason=reason)
                    ep.waiting.discard(owner)
                    return
        d['message_error'] = 'unknown, stale or unsupported attachment'

    def update(self, ep, d):
        turn = len(ep.decisions)
        for i, req in enumerate(ep.request_log, 1):
            if req['opened'] == turn and 'purpose' in d:
                node, reason = d['purpose']
                req.update(consumer=node, purpose=reason)
                self.add(ep, req['sender'], req['owner'], 'purpose', node, request=f'R{i}', reason=reason)
        if 'event' not in d:
            return
        book, event = ep.book, ep.book.events[-1]
        for m in self.messages:
            if m.state in ('rejected', 'retracted', 'delivered', 'withdrawn'):
                continue
            if m.request:
                req = ep.request_log[int(m.request[1:])-1]
                if req['fulfilled']:
                    m.state = 'delivered'
                continue
            if m.node == event['node'] and m.ref in event['refs'].values():
                for port, ref in event['refs'].items():
                    if ref == m.ref and (not m.port or port == m.port):
                        self.log.append(dict(id=m.id, event=event['id'], port=port,
                                             shown=m.id in d['inbox'], status='used'))
            if book.withdrawn(m.ref):
                m.state = 'withdrawn'
            elif book.blocked(m.node, m.port, m.ref):
                m.state = 'rejected'
            elif m.state != 'confirmed' and book.accepted.get((m.node, m.port)) == m.ref:
                m.state = 'confirmed'
            else:
                continue
            self.log.append(dict(id=m.id, event=event['id'], status=m.state))
            for role in (m.sender, m.to):
                ep.corrections[role] = (ep.corrections.get(role, '') +
                                        f' {m.id} {m.node}.{m.port} {m.ref} {m.state}.')
        for req in ep.request_log:
            if req['fulfilled'] == event['id']:
                refs = [r for r in event['published'] if book.facts[r].port == req['field']]
                who = req['sender']
                ep.corrections[who] = ep.corrections.get(who, '') + f" Delivered {','.join(refs)}. Verify use."
            if not req['fulfilled'] or req.get('reopened'):
                continue
            key = (req['owner'], req['node'], req['field'])
            if any(f.node == key[1] and f.port == key[2] and not book.withdrawn(r)
                   for r, f in book.facts.items()):
                continue
            req['reopened'] = event['id']
            senders = ep.requests.get(key, '')
            if req['sender'] not in senders:
                ep.requests[key] = senders + req['sender']
                ep.waiting.discard(key[0])
                ep.request_log.append(dict(sender=req['sender'], owner=key[0], node=key[1],
                                           field=key[2], opened=turn, fulfilled=None))

    def trace(self):
        return dict(messages=[asdict(m) for m in self.messages], feedback=self.log)
