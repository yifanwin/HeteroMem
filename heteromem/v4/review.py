"""Eligibility is based on the same evidence the regional agent could use."""
from dataclasses import asdict, dataclass
import json

from ..agents import named_sources
from ..v3.protocol import input_modes, parse, port_options
from ..v3.recovery import cycle, parse_plan
from .tasks import validate


@dataclass(frozen=True)
class Question:
    reason: str
    node: str
    refs: list[str]
    key: tuple


def team_question(ep, proposal, refs):
    """Only actual stalled dependencies qualify. Do not treat a bare request as a conflict."""
    requests = ep.requests
    if not requests:
        return
    blocked = set(ep.waiting)
    if proposal.action in ("wait", "request_evidence"):
        blocked.add(ep.calls[-1]["role"])
    for msg in ep.channel.messages:
        if msg.kind == "blocked" and msg.state == "pending":
            blocked.add(msg.sender)
    edges = {k: "".join(r for r in senders if r in blocked)
             for k, senders in requests.items() if k[0] in blocked}
    reason = "cycle" if cycle(edges) else ""
    nodes = {node for _,node,_ in requests}
    failed = {(e["node"], tuple(sorted(e["args"].items()))) for e in ep.book.events
              if e["node"] in nodes and e["error"] and e["args"]}
    for (_, node, _), senders in requests.items():
        if len(senders) > 1 and sum(n == node for n,_ in failed) >= 2:
            reason = reason or "bottleneck"
    if reason:
        sources = nodes.union(*(named_sources(ep.book, n) for n in nodes))
        evidence = frozenset((f.node, f.port, f.value) for r in refs
                             if (f := ep.book.facts[r]).node in sources)
        return Question(reason, "", refs, (reason, tuple(sorted(requests.items())), evidence, frozenset(failed)))


def question(ep, proposal, d):
    if not proposal:
        return
    book, node, refs = ep.book, proposal.node_id, d["retrieved"]
    routed = ep.cfg.get("variant") in ("routed", "team")
    if routed:
        team = team_question(ep, proposal, refs)
        if team or proposal.action in ("wait", "request_evidence"):
            return team
    periodic = ep.group == "periodic"
    if periodic and len(ep.decisions) % ep.cfg["period"]:
        if proposal.action == "request_expert":
            d.update(trigger="request", suppressed="off_schedule")
        return
    if proposal.action in ("wait", "request_evidence"):
        if not cycle(ep.requests):
            return
        key = ("cycle", tuple(sorted(ep.requests.items())), tuple(sorted(book.interfaces)),
               tuple(sorted(r for r in refs if book.facts[r].role != "*")))
        return Question("cycle", "", refs, key)
    if proposal.action == "investigate" or node not in book.interfaces:
        return
    info = book.interfaces[node]
    options = port_options(node, info, book, refs)
    modes = [mode for mode in input_modes(node, options) if mode and all(options[k] for k in mode)]
    if proposal.action == "submit_answer":
        options = {"answer":[r for r in refs if book.facts[r].node == node and isinstance(book.facts[r].value, str)]}
        modes = [["answer"]] if options["answer"] else []
    if not modes:
        return
    fields = set().union(*modes)
    relevant = {r for k in fields for r in options[k]}
    # Retain failed bundles for diagnosis even when a port was explicitly rejected.
    failures = set()
    for event in ep.events_in_view():
        if (event["node"] == node and event["error"] and event["args"]
                and any(event["args"].keys() == set(m) for m in modes)
                and set(event["refs"].values()) <= set(refs)):
            failures.add(tuple(sorted(event["args"].items())))
            relevant.update(event["refs"].values())
    named = named_sources(book, node)
    supported = {k:[r for r in options[k] if book.facts[r].node != node or k == "answer"]
                 for k in fields}
    if named:
        for k in fields:
            if k != "answer" and any(book.facts[r].node in named for r in supported[k]):
                supported[k] = [r for r in supported[k] if book.facts[r].node in named]
    competing = {k for k, ids in supported.items() if len({book.facts[r].value for r in ids}) > 1}
    conflict = any(len({book.facts[h.ref].value for h in book.notes.values()
                        if h.node == node and h.port == k and h.state == "conflicted"
                        and h.ref in supported[k]}) >= 2 for k in competing)
    if routed:
        attempted = any(e["node"] == node and e["args"] for e in book.events)
        hints = [m for m in ep.channel.messages if m.kind == "suggest" and m.state == "pending"
                 and m.node == node and m.port and m.ref in options.get(m.port, [])]
        aliases = any(a.ref == b.ref and a.port != b.port for a in hints for b in hints)
        disagreement = any(len({book.facts[m.ref].value for m in hints if m.port == k}) >= 2
                           for k in competing)
        if not attempted:
            return
        if conflict or aliases or disagreement:
            reason = "conflict"
        elif len(failures) >= 2 and any(len({book.facts[r].value for r in supported[k]
                                            if book.facts[r].role != "*"}) >= 2 for k in competing):
            reason = "two_failures"
        else:
            return
    elif periodic:
        reason = "periodic"
    elif not competing or (named and not any(book.facts[r].node in named for r in relevant)
                           and proposal.action != "submit_answer"):
        return
    elif conflict:
        reason = "conflict"
    elif len(failures) >= 2:
        reason = "two_failures"
    elif proposal.action == "request_expert":
        reason = "request"
    else:
        return
    if proposal.action == "submit_answer":
        relevant.update(r for e in ep.events_in_view() if e["node"] == node
                        for r in e["refs"].values() if r in refs)
    # Type compatibility alone is insufficient to reopen the same question.
    # A newly confirmed input or a new value from a named supplier is informative.
    origins = {p["upstream_from"] for p in info.get("inputs") or info.get("required_inputs", [])
               if p.get("upstream_from")}
    accepted = {book.accepted.get((node,k)) for k in fields}
    evidence = set()
    for r in relevant:
        f = book.facts[r]
        if (f.node in named or f"{f.node}.{f.port}" in origins or r in accepted
                or (node == ep.room.goal and f.node == node)):
            evidence.add((f.node, f.port, f.value))
    key = (node, tuple(sorted(fields)), frozenset(evidence))
    if routed:
        key += (frozenset(failures), frozenset((m.port, m.ref) for m in hints))
    return Question(reason, node, [r for r in refs if r in relevant], key)


def recommendation(raw, ep, role, q):
    if q.reason in ("cycle", "bottleneck"):
        targets = {r:[n for n in nodes if n in ep.book.interfaces] for r,nodes in ep.room.visible.items()}
        return parse_plan(raw, targets), ""
    data = json.loads(raw)
    basis = data.get("basis") if isinstance(data, dict) else None
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError("Give evidence or a specific gap.")
    if data.get("action") == "missing":
        return {"action":"missing"}, basis[:220]
    action = parse(raw)
    if action.action not in ("tool_call", "use_item", "submit_answer") or action.node_id != q.node:
        raise ValueError("Only review the focus device.")
    validate(action, role, ep.room, ep.book, q.refs)
    return asdict(action), basis[:220]
