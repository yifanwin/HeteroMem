"""Station-local choices. The worker selects the move and the evidence."""
import json
import random

from ..v3.context import answer_candidate, compact, interface_line
from ..v3.dependencies import missing_outputs, supported_chain
from ..v3.protocol import Action, parse
from .context import View, chat, encode, evidence, fact_line
from .frontier import bundles
from .review import Question
from .tasks import tasks_for


WORKER = """You control one station in a cooperative escape. Select ONE current menu entry by its integer number. Return a JSON object with key "choice". Do not copy an event ID or a device name into choice. You may add a short "reason".
Submit a plausible goal output promptly. Inspect new devices, serve requests, and connect source clues to inputs. Earlier options are suggestions, not proof. Prefer new evidence from the source named in the clue over speculative retries. A pending output already exists. Check its origin before using it.
You may instead send a complete local action JSON with action, node_id and arguments using displayed evidence IDs. If blocked, request missing evidence or return {"action":"wait","reason":"missing source"}."""

RANKED_WORKER = """Choose one action at your station. Return only {"choice":1} for the recommended action, or replace 1 with another current menu number. Omit explanations.
The first option is ranked using observed dependencies. Prefer it unless a specific clue, rejected input or team request supports a better choice. Submit a fresh goal output immediately, before unrelated work. If the only choice is wait, select it.
You may also send a complete local action JSON with action, node_id and arguments using displayed evidence IDs."""

WORKER_REVIEW = """Select one local action. Return only {"choice":1} for the ranked default, or another current number.
Choose the first option for routine discovery, clear inputs, waiting and immediate submission of new goal outputs. Only deviate when concrete source clues, an earlier rejection or a review justify it. Review advice applies to this turn alone. You decide.
You can also send a complete local action JSON using displayed evidence IDs."""

FOCUSED_WORKER = """Choose one listed action for this station. Return only JSON {"choice":1} for the ranked default or another listed integer. No explanation.
The first option already prioritizes fresh goals, discovery and dependencies. Prefer it. Rejected values have been filtered. Change only for a specific source mismatch, requested evidence, or a supported review. Verify returned evidence against the indicated input. Never select 0."""

REVIEWER = """Compare two local actions using inspected interfaces, evidence provenance and prior failures. Prefer the supported upstream source over a speculative recombination. A successful calculation alone does not confirm its inputs. Decide only this turn. Return JSON with integer "choice" from the two listed numbers and a short "reason" citing the decisive clue."""


def local_menu(ep, role, nodes, refs, tasks):
    book, goal = ep.book, ep.room.goal
    reserved = {p["init_value"] for info in book.interfaces.values()
                for p in info.get("inputs", []) if "init_value" in p}
    moves = []
    if goal in nodes and (answer := answer_candidate(book, goal, refs, exclude_failed=ep.cfg.get("variant") == "v7")):
        moves.append(Action("submit_answer", goal, {"answer": answer}))
    moves.extend(Action("investigate", t.node) for t in tasks
                 if t.op == "investigate" and t.state != "DONE")
    menus = [m for n in nodes if n in book.interfaces for m in bundles(book, n, refs, reserved)]
    # Delay reuse of uncertain evidence without removing the option to try it.
    menus.sort(key=lambda m: m.priority + 4 * sum(
        not supported_chain(book, ref) for ref in m.actions[0].arguments.values() if ref in book.lineage))
    # Offer multiple modes at this station. Do not let a single device fill the list.
    options = [m.actions[i] for i in range(3) for m in menus if i < len(m.actions)]
    focus = ep.leader.assignment(role) if ep.leader else None
    assigned = []
    if focus:
        assigned = [a for m in menus for a in m.actions
                    if (a.node_id, a.action) == (focus.node, focus.op) and focus.matches(a.arguments)][:3]
    moves.extend(assigned + [a for a in options if a not in assigned])
    if ep.cfg.get("variant") == "v7":
        moves.sort(key=lambda a: trust_priority(book, a))
    moves = moves[:16]
    available = bool(focus and any((a.node_id, a.action) == (focus.node, focus.op)
                                  and focus.matches(a.arguments) for a in moves))
    needs = missing_outputs(book, refs, ep.requests)
    owners = {e["node"]: e["role"] for e in book.events if e["op"] == "investigate"}
    for (node, field), targets in needs.items():
        owner = owners.get(node)
        if (owner and owner != role and any(t in nodes for t in targets)
                and role not in ep.requests.get((owner, node, field), "")):
            moves.append(Action("request_evidence", node, target_agent=owner, needed_field=field))
    if ep.cfg.get("variant") == "v7":
        moves.sort(key=lambda a: trust_priority(book, a))
    if ep.selective and not moves:
        moves.append(Action("wait"))
    return moves, available


def view(ep, role, advice=""):
    room, book = ep.room, ep.book
    nodes = list(room.visible[role])
    random.Random(ep.seed).shuffle(nodes)
    refs = evidence(book, ep.events_in_view(), nodes, room.goal)
    tasks = [t for n in nodes for t in tasks_for(book, n, refs, ep.since[role][n])]
    moves, available = local_menu(ep, role, nodes, refs, tasks)
    lines = [f"Station {role}. Goal device {room.goal}. Steps left: {ep.cfg['max_steps']-len(book.events)}."]
    if ep.cfg.get("variant") == "v7" and ep.captain_note_ttl > 0:
        lines.append("Captain guidance: " + ep.captain_note)
    if ep.leader and ep.leader.tasks:
        lines.append(ep.leader.briefing())
    if advice:
        lines.append(advice)
    for note in (ep.corrections.get(role), ep.redirect.get(role)):
        if note:
            lines.append(compact(note, 160))
    for (owner, node, field), senders in ep.requests.items():
        if owner == role or role in senders:
            lines.append(f"{senders} need {owner} to produce {node}.{field}")
    public = {v:f"P{i}" for i,v in enumerate(room.public)}
    for node in nodes:
        if node in book.interfaces:
            lines.append(compact(interface_line(node, book.interfaces[node], public), 205))
        else:
            lines.append(f"NEW {node}: " + compact(room.visible[role][node].get("description", "")))
    for event in book.events[-4:]:
        lines.append(f"{event['id']} {event['node']} {event['refs']} " +
                     compact(event["error"] or event["published"], 80))
    worker = RANKED_WORKER if ep.selective else WORKER
    if ep.paired_review:
        worker = FOCUSED_WORKER if ep.focused else WORKER_REVIEW
    if ep.cfg.get("variant") in ("v6", "v7"):
        # Keep every displayed option and all its argument references together, then
        # admit extra observation lines only within the prompt budget.
        limit = min(6600, ep.cfg["context"] * 2) - len(worker)
        while True:
            candidates, menu = format_menu(moves)
            shown = list(dict.fromkeys(r for a in moves for r in a.arguments.values()))
            facts = [fact_with_lineage(book, ref) for ref in shown]
            required = [lines[0], "Evidence:"] + facts + menu
            space = limit - sum(len(line) + 1 for line in required)
            if space >= 800 or len(moves) <= 1:
                break
            moves.pop()
        selected = [lines[0]]
        for line in lines[1:]:
            if len(line) + 1 <= space:
                selected.append(line)
                space -= len(line) + 1
        lines = selected + ["Evidence:"] + facts
        for ref in refs:
            if ref in shown:
                continue
            line = marked_fact(book, ref)
            if len(line) + 1 <= space:
                lines.append(line)
                shown.append(ref)
                space -= len(line) + 1
        return View(chat(worker, lines + menu), shown, tasks, candidates, assignment_ready=available), moves
    candidates, menu = format_menu(moves)
    # Always show the origin of every ID in a choice before filling spare space.
    pinned = dict.fromkeys(r for a in moves for r in a.arguments.values())
    if role in ep.returned:
        node, port, ref = ep.returned[role]
        if not book.blocked(node, port, ref):
            pinned[ref] = None
            lines.append(f"Supplier returned {ref} for {node}.{port}. Check the source before reuse.")
    shown = list(pinned)
    lines.append("Evidence:")
    lines.extend(fact_with_lineage(book, ref) for ref in shown)
    space = 6600 - sum(len(s)+1 for s in lines + menu)
    for ref in refs:
        if ref in pinned:
            continue
        line = marked_fact(book, ref)
        if len(line) < space:
            lines.append(line)
            shown.append(ref)
            space -= len(line)+1
    return View(chat(worker, lines + menu), shown, tasks, candidates, assignment_ready=available), moves



def trust_priority(book, action):
    refs = set(action.arguments.values())
    return (bool(refs & book.rejected_refs), -len(refs & book.verified_refs))


def marked_fact(book, ref):
    line = fact_line(book, ref)
    if ref in book.verified_refs:
        line += " [VERIFIED]"
    if ref in book.rejected_refs:
        line += " [REJECTED]"
    return line


def fact_with_lineage(book, ref):
    line = marked_fact(book, ref)
    if book.lineage.get(ref):
        event = book.events[int(ref.split(".")[0][1:]) - 1]
        line += " via " + compact(event["refs"], 90)
    return line


def format_menu(moves):
    candidates = {}
    menu = ["Current choices (numbers change each turn):"]
    for index, move in enumerate(moves, 1):
        if move.action == "wait":
            menu.append(f"{index}. wait for new evidence")
            continue
        if move.action == "request_evidence":
            detail = f"from {move.target_agent} for {move.needed_field}"
        else:
            detail = encode(move.arguments) if move.arguments else ""
            candidates.setdefault(move.node_id, []).append(move.arguments)
        menu.append(f"{index}. {move.action} {move.node_id} {detail}")
    if not moves:
        menu.append("No suggestions. Wait or send a full legal action.")
    return candidates, menu

def conflict(ep, proposal, role):
    """Identify conflicting evidence or two consecutive rejections."""
    moves, book = ep.moves, ep.book
    if not proposal or proposal.action not in ("tool_call", "use_item") or proposal not in moves:
        return
    if moves[0].action not in ("tool_call", "use_item"):
        return
    node = proposal.node_id
    previous = [e for e in book.events if e["node"] == node and e["op"] == proposal.action][-2:]
    failed = len(previous) == 2 and all(e["error"] or not e["result"].get("ok", True) for e in previous)
    if failed:
        other = next((m for m in moves if m != proposal and m.action in ("tool_call", "use_item")), None)
        if not other and not ep.coordinated:
            return
        reason = "two_failures"
    else:
        other = moves[0]
        different = set(proposal.arguments.items()) ^ set(other.arguments.items())
        if not any(book.facts[r].role not in ("*", role) for _, r in different):
            return
        reason = "cross_disagreement"
    return reason, previous, other


def challenge(ep, proposal, d):
    problem = conflict(ep, proposal, d["role"])
    if not problem:
        return
    reason, previous, other = problem
    moves, book, node = ep.moves, ep.book, proposal.node_id
    pair = sorted([moves.index(proposal)+1, moves.index(other)+1])
    refs = list(dict.fromkeys(r for i in pair for r in moves[i-1].arguments.values()))
    lines = [f"Station {d['role']}. Goal {ep.room.goal}. Trigger {reason}. Worker pick {moves.index(proposal)+1}."]
    public = {v:f"P{i}" for i,v in enumerate(ep.room.public)}
    for i in pair:
        m = moves[i-1]
        lines.append(f"{i}. {m.action} {m.node_id} {encode(m.arguments)}")
        lines.append(compact(interface_line(m.node_id, book.interfaces[m.node_id], public), 380))
    for r in refs:
        lines.append(fact_line(book, r))
        if book.lineage.get(r):
            lines.append("Produced from " + compact(book.events[int(r.split(".")[0][1:])-1]["refs"], 120))
    for e in previous:
        lines.append(f"{e['id']} {node} {e['refs']} " + compact(e["error"] or e["published"], 130))
    d["review_choices"] = pair
    return Question(reason, node, refs, (reason, proposal, other)), chat(REVIEWER, lines)


def advice_choice(raw, moves, pair):
    action = decode(raw, moves, accept_digits=True)
    if action not in [moves[i-1] for i in pair]:
        raise ValueError("Review must choose one of the two candidates.")
    number = moves.index(action)+1
    reason = compact(json.loads(raw).get("reason", ""), 140)
    return action, f"Review suggests choice {number}. {reason}"


def decode(raw, moves, *, accept_digits=False):
    data = json.loads(raw)
    if not isinstance(data, dict) or "choice" not in data:
        return parse(raw)
    index = data["choice"]
    if accept_digits and isinstance(index, str) and index.isascii() and index.isdecimal():
        index = int(index)
    if type(index) is not int or not 1 <= index <= len(moves) or data.keys() - {"choice", "reason"}:
        raise ValueError("Select one current integer choice without action overrides.")
    return moves[index - 1]
