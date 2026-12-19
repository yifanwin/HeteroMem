"""Station-local choices. The worker selects the move and the evidence."""
import json
import random

from ..v3.context import answer_candidate, compact, interface_line
from ..v3.dependencies import missing_outputs, supported_chain
from ..v3.protocol import Action, parse
from .context import View, chat, encode, evidence, fact_line
from .frontier import bundles
from .tasks import tasks_for


WORKER = """You control one station in a cooperative escape. Select ONE current menu entry by its integer number. Return a JSON object with key "choice". Do not copy an event ID or a device name into choice. You may add a short "reason".
Submit a plausible goal output promptly. Inspect new devices, serve requests, and connect source clues to inputs. Earlier options are suggestions, not proof. Prefer new evidence from the source named in the clue over speculative retries. A pending output already exists. Check its origin before using it.
You may instead send a complete local action JSON with action, node_id and arguments using displayed evidence IDs. If blocked, request missing evidence or return {"action":"wait","reason":"missing source"}."""

RANKED_WORKER = """Choose one action at your station. Return only {"choice":1} for the recommended action, or replace 1 with another current menu number. Omit explanations.
The first option is ranked using observed dependencies. Prefer it unless a specific clue, rejected input or team request supports a better choice. Submit a fresh goal output immediately, before unrelated work. If the only choice is wait, select it.
You may also send a complete local action JSON with action, node_id and arguments using displayed evidence IDs."""


def local_menu(ep, role, nodes, refs, tasks):
    book, goal = ep.book, ep.room.goal
    reserved = {p["init_value"] for info in book.interfaces.values()
                for p in info.get("inputs", []) if "init_value" in p}
    moves = []
    if goal in nodes and (answer := answer_candidate(book, goal, refs)):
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
    if ep.selective and not moves:
        moves.append(Action("wait"))
    return moves, available


def view(ep, role):
    room, book = ep.room, ep.book
    nodes = list(room.visible[role])
    random.Random(ep.seed).shuffle(nodes)
    refs = evidence(book, ep.events_in_view(), nodes, room.goal)
    tasks = [t for n in nodes for t in tasks_for(book, n, refs, ep.since[role][n])]
    moves, available = local_menu(ep, role, nodes, refs, tasks)
    lines = [f"Station {role}. Goal device {room.goal}. Steps left: {ep.cfg['max_steps']-len(book.events)}."]
    if ep.leader and ep.leader.tasks:
        lines.append(ep.leader.briefing())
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
    # Always show the origin of every ID in a choice before filling spare space.
    pinned = dict.fromkeys(r for a in moves for r in a.arguments.values())
    shown = list(pinned)
    lines.append("Evidence:")
    for ref in shown:
        line = fact_line(book, ref)
        if book.lineage.get(ref):
            event = book.events[int(ref.split(".")[0][1:]) - 1]
            line += " via " + compact(event["refs"], 90)
        lines.append(line)
    space = 6600 - sum(len(s)+1 for s in lines + menu)
    for ref in refs:
        if ref in pinned:
            continue
        line = fact_line(book, ref)
        if len(line) < space:
            lines.append(line)
            shown.append(ref)
            space -= len(line)+1
    worker = RANKED_WORKER if ep.selective else WORKER
    return View(chat(worker, lines + menu), shown, tasks, candidates, assignment_ready=available), moves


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
