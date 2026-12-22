"""V6 captain: choose one executable move from the joint observed station menus."""
from dataclasses import asdict
import json

from ..environment import ROLES
from ..v3.context import compact, interface_line
from . import numbered
from .context import chat, encode, fact_line
from .tasks import validate

SYSTEM = """You are the team captain of A/B/C. Choose ONE numbered environment action to execute directly at the named station, using shared observed clues, evidence origins and failures. Look across stations for dependencies and missing supplier outputs. Failed inputs and conflicting evidence need a different approach. Submit a fresh goal output promptly. You may keep a listed worker proposal or override it with any listed action. The team resumes autonomous work immediately after this action. Return only JSON {"choice": NUMBER}. The numbers change each intervention."""
EXECUTABLE = ("investigate", "tool_call", "use_item", "submit_answer")


def reason(ep, proposal, d):
    if ep.group in ("independent", "large_independent") or len(ep.reviewed) >= ep.cfg["max_reviews"] or len(ep.calls) >= ep.cfg["max_calls"]:
        return ""
    if proposal and proposal.action == "submit_answer":
        return ""
    since = len(ep.decisions) - ep.captain_last
    # Requests as well as waits and invalid actions can leave the last active worker waiting.
    blocked = d.get("restart", False) or all(r in ep.waiting or not ep.room.visible[r] or
                  (r == d["role"] and (proposal is None or proposal.action not in EXECUTABLE)) for r in ROLES)
    recent = ep.decisions[-5:-1]
    failures = sum(bool(x.get("invalid") or x.get("repeated") or
                        ("event" in x and ep.book.events[x["after"]]["error"])) for x in recent)
    stalled = len(recent) >= 4 and not any(
        "event" in x and not x.get("repeated") and not ep.book.events[x["after"]]["error"] for x in recent)
    urgent = blocked or (proposal is None and failures >= 1) or failures >= 3
    if not blocked and since < (2 if urgent else 5):
        return ""
    # Preserve the last two interventions until late unless the team would otherwise block.
    if len(ep.reviewed) >= ep.cfg["max_reviews"] - 2 and not blocked:
        if len(ep.book.events) < ep.cfg["max_steps"] // 2 and len(ep.calls) < ep.cfg["max_calls"] * 3 // 5:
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
    lines.extend(f"Station {r}" + (" (waiting)" if r in ep.waiting else "") for r in ROLES)
    public = {v:f"P{i}" for i,v in enumerate(ep.room.public)}
    stations, interfaces, tasks = {}, {}, []
    for role in ROLES:
        local, moves = numbered.view(ep, role)
        tasks.extend(dict(asdict(t), inputs=list(t.inputs), outputs=list(t.outputs), role=role) for t in local.tasks)
        stations[role] = [m for m in moves if m.action in EXECUTABLE and legal(ep, role, m, local.refs)]
        for node, info in sorted(ep.room.visible[role].items()):
            text = (interface_line(node, book.interfaces[node], public) if node in book.interfaces
                    else f"NEW {node}: {info.get('description','')}")
            interfaces[role, node] = f"{role}: {compact(text, 140)}"
    # A complete legal worker action might not be in the ranked menu. Keep it eligible.
    if proposal and proposal.action in EXECUTABLE:
        options = stations[d["role"]]
        if proposal in options:
            options.remove(proposal)
        options.insert(0, proposal)
    choices, shown, menu, facts, devices = [], [], [], [], []
    limit = min(6600, ep.cfg["context"] * 2) - len(SYSTEM)
    lines += ["Current global choices:", "Shared evidence:", "Observed devices and dependencies:"]
    used = sum(len(line) + 1 for line in lines)
    lines = lines[:-3]
    # Round robin represents each station. Admit a choice together with every referenced fact and its interface.
    for index in range(max(map(len, stations.values()))):
        for role, moves in stations.items():
            if index >= len(moves):
                continue
            action = moves[index]
            refs = [r for r in dict.fromkeys(action.arguments.values()) if r not in shown]
            new_facts = [numbered.fact_with_lineage(book, r) for r in refs]
            interface = interfaces[role, action.node_id]
            new_devices = [interface] if interface not in devices else []
            detail = encode(action.arguments) if action.arguments else ""
            entry = f"{len(choices)+1}. {role} {action.action} {action.node_id} {detail}"
            needed = sum(len(line) + 1 for line in [entry] + new_facts + new_devices)
            if used + needed > limit - (900 if index > 0 else 0):
                continue
            choices.append((role, action))
            menu.append(entry)
            shown.extend(refs)
            facts.extend(new_facts)
            devices.extend(new_devices)
            used += needed
    # Fill only spare space with requests, other visible interfaces, recent failures and unpinned facts.
    context = [f"{senders} need {owner}/{node}.{field}" for (owner,node,field),senders in ep.requests.items()]
    context += [f"{e['id']} {e['role']} {e['node']} {compact(e['refs'], 100)} "
                + compact(e["error"] or e["published"], 85) for e in book.events[-5:]]
    context += [line for line in interfaces.values() if line not in devices]
    for line in context:
        if used + len(line) + 1 <= limit:
            devices.append(line)
            used += len(line) + 1
    for ref in reversed(book.facts):
        if ref in shown or book.withdrawn(ref):
            continue
        line = fact_line(book, ref)
        if used + len(line) + 1 <= limit:
            shown.append(ref)
            facts.append(line)
            used += len(line) + 1
    return chat(SYSTEM, lines + ["Current global choices:"] + menu + ["Shared evidence:"] + facts +
                ["Observed devices and dependencies:"] + devices), choices, shown, tasks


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
        if move.action not in EXECUTABLE:
            raise ValueError("Captain must choose an executable environment action.")
        validate(move, role, ep.room, ep.book, refs)
    except ValueError as exc:
        result["error"] = str(exc)[:160]
        return proposal
    result.update(action=asdict(move), target_role=role)
    d.update(captain_direct=True, team_review=(role != d["role"]), proposer=d["role"], role=role, proposal_node=d["node"],
             node=move.node_id, retrieved=refs, final_call=len(ep.calls))
    ep.waiting.discard(role)
    return move
