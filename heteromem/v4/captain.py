"""V6 captain: choose one executable move from the joint observed station menus."""
from dataclasses import asdict
import json

from ..environment import ROLES
from ..v3.context import compact, interface_line
from . import numbered
from .context import chat, encode, fact_line
from .tasks import validate

SYSTEM = """You are the team captain of A/B/C. Choose ONE numbered action to execute directly at the named station, using shared observed clues, evidence origins and failures. Look across stations for dependencies and missing supplier outputs. Failed inputs and conflicting evidence need a different approach. You can keep the worker's proposal or override it with any listed action. The team resumes autonomous work immediately after this action. Return only JSON {"choice": NUMBER}. The numbers change each intervention."""


def reason(ep, proposal, d):
    if ep.group == "independent" or len(ep.reviewed) >= ep.cfg["max_reviews"] or len(ep.calls) >= ep.cfg["max_calls"]:
        return ""
    if proposal and proposal.action == "submit_answer":
        return ""
    since = len(ep.decisions) - ep.captain_last
    blocked = all(r in ep.waiting or not ep.room.visible[r] or
                  (r == d["role"] and (proposal is None or proposal.action == "wait")) for r in ROLES)
    recent = ep.decisions[-5:-1]
    failures = sum(bool(x.get("invalid") or x.get("repeated") or
                        ("event" in x and ep.book.events[x["after"]]["error"])) for x in recent)
    stalled = len(recent) >= 4 and not any(
        "event" in x and not x.get("repeated") and not ep.book.events[x["after"]]["error"] for x in recent)
    urgent = blocked or (proposal is None and failures >= 1) or failures >= 3
    if not blocked and since < (2 if urgent else 5):
        return ""
    if len(ep.reviewed) >= ep.cfg["max_reviews"] - 2 and not urgent:
        if len(ep.book.events) < 40 and len(ep.calls) < 60:
            return ""
    if blocked:
        return "blocked"
    if proposal is None and failures:
        return "repeated_invalid"
    if failures >= 2:
        return "repeated_rejection"
    if stalled:
        return "stalled"
    if not ep.reviewed and len(ep.decisions) >= 5:
        return "initial_orientation"
    if proposal and proposal.action in ("tool_call", "use_item"):
        if any(h.node == proposal.node_id and h.state == "conflicted" for h in ep.book.notes.values()):
            return "evidence_conflict"
        if proposal in ep.moves and numbered.conflict(ep, proposal, d["role"]):
            return "cross_disagreement"
    if since >= 8 and (ep.requests or (proposal and proposal.action in ("wait", "request_evidence"))):
        return "pending_request"
    return ""


def view(ep, proposal, d, trigger):
    book = ep.book
    lines = [f"Goal {ep.room.goal}; trigger {trigger}. Steps/calls/captain remaining "
             f"{ep.cfg['max_steps']-len(book.events)}/{ep.cfg['max_calls']-len(ep.calls)}/"
             f"{ep.cfg['max_reviews']-len(ep.reviewed)}.",
             f"Worker {d['role']} proposed {encode(asdict(proposal)) if proposal else 'invalid'}."]
    lines.extend(f"{senders} need {owner}/{node}.{field}" for (owner,node,field),senders in ep.requests.items())
    public = {v:f"P{i}" for i,v in enumerate(ep.room.public)}
    stations, tasks = {}, []
    for role in ROLES:
        local, moves = numbered.view(ep, role)
        tasks.extend(dict(asdict(t), inputs=list(t.inputs), outputs=list(t.outputs), role=role) for t in local.tasks)
        stations[role] = [m for m in moves if m.action != "wait" and legal(ep, role, m, local.refs)]
        lines.append(f"Station {role}" + (" (waiting)" if role in ep.waiting else ""))
        for node, info in sorted(ep.room.visible[role].items()):
            text = (interface_line(node, book.interfaces[node], public) if node in book.interfaces
                    else f"NEW {node}: {info.get('description','')}")
            lines.append(compact(text, 140))
    for e in book.events[-5:]:
        lines.append(f"{e['id']} {e['role']} {e['node']} {compact(e['refs'], 100)} "
                     + compact(e["error"] or e["published"], 85))
    choices, shown, menu, facts = [], [], [], []
    if proposal and proposal.action != "wait" and proposal not in stations[d["role"]]:
        stations[d["role"]].insert(0, proposal)
    # Round robin preserves representation of every station. Never show a choice without its evidence.
    for index in range(max(map(len, stations.values()))):
        for role, moves in stations.items():
            if index >= len(moves):
                continue
            action = moves[index]
            refs = [r for r in action.arguments.values() if r not in shown]
            new_facts = [fact_line(book, r) for r in dict.fromkeys(refs)]
            detail = encode(action.arguments) if action.arguments else (
                f"from {action.target_agent} for {action.needed_field}" if action.action == "request_evidence" else "")
            entry = f"{len(choices)+1}. {role} {action.action} {action.node_id} {detail}"
            if len("\n".join(lines + menu + facts + [entry] + new_facts)) > 6600 and index > 0:
                continue
            choices.append((role, action))
            menu.append(entry)
            shown.extend(dict.fromkeys(refs))
            facts.extend(new_facts)
    for ref in reversed(book.facts):
        if ref in shown or book.withdrawn(ref):
            continue
        line = fact_line(book, ref)
        if len("\n".join(lines + menu + facts + [line])) > 6600:
            continue
        shown.append(ref)
        facts.append(line)
    return chat(SYSTEM, lines + ["Current global choices:"] + menu + ["Shared evidence:"] + facts), choices, shown, tasks


def legal(ep, role, move, refs):
    try:
        validate(move, role, ep.room, ep.book, refs)
    except ValueError:
        return False
    return True


def review(ep, proposal, d):
    trigger = reason(ep, proposal, d)
    if not trigger:
        return proposal
    messages, choices, refs, tasks = view(ep, proposal, d, trigger)
    if not choices:
        return proposal
    result = ep.expert.generate(messages, ep.cfg["max_output"])
    candidates = {}
    for _, move in choices:
        candidates.setdefault(move.node_id, []).append(move.arguments)
    result.update(role="expert", review=True, retrieved=refs, tasks=tasks, candidates=candidates,
                  menu=[dict(role=r, action=asdict(a)) for r,a in choices])
    ep.calls.append(result)
    ep.reviewed.append(trigger)
    ep.captain_last = len(ep.decisions)
    d.update(review=True, trigger=trigger, expert_call=len(ep.calls), final_call=d["actor_call"])
    try:
        data = json.loads(result["raw"])
        if not isinstance(data, dict) or data.keys() != {"choice"} or type(data["choice"]) is not int:
            raise ValueError("Choose one numbered global action.")
        index = data["choice"]
        if not 1 <= index <= len(choices):
            raise ValueError("Choice outside current global menu.")
        role, move = choices[index-1]
        validate(move, role, ep.room, ep.book, refs)
    except ValueError as exc:
        result["error"] = str(exc)[:160]
        return proposal
    result.update(action=asdict(move), target_role=role)
    d.update(captain_direct=True, team_review=(role != d["role"]), proposer=d["role"], role=role, proposal_node=d["node"],
             node=move.node_id, retrieved=refs, final_call=len(ep.calls))
    ep.waiting.discard(role)
    return move
