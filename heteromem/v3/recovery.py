"""Local alternatives and team replanning from observations only."""
import json
from math import prod

from ..environment import ROLES
from .context import compact, interface_line
from .protocol import input_modes, port_options


def alternatives(room, book, role, refs):
    """Find unfinished devices without ranking them or enumerating argument tuples."""
    available = []
    for node in room.visible[role]:
        if node not in book.interfaces:
            available.append(node)
            continue
        if node == room.goal and any(book.facts[r].node == node and not book.withdrawn(r)
                                     for r in refs):
            available.append(node)
            continue
        options = port_options(node, book.interfaces[node], book, refs)
        if not options:
            continue
        values = {k: {book.facts[r].value for r in ids} for k, ids in options.items()}
        events = [e for e in book.events if e["node"] == node and e["args"]]
        for mode in input_modes(node, values):
            tried = {tuple(e["args"][k] for k in mode) for e in events
                     if e["args"].keys() == set(mode) and all(e["args"][k] in values[k] for k in mode)}
            if len(tried) < prod(len(values[k]) for k in mode):
                available.append(node)
                break
    return available


def cycle(requests):
    edges = {(sender, owner) for (owner, _, _), senders in requests.items() for sender in senders}
    return any((b, a) in edges or any((b, c) in edges and (c, a) in edges for c in ROLES)
               for a, b in edges)


def team_view(room, book, requests, recent, reason):
    """No candidate proposal, private guesses or unseen peer entities enter the review."""
    lines = [
        "Replan for a cooperative escape. Goal: " + room.goal + ". Block: " + reason + ".",
        "Break dependencies by choosing ONE station and an inspected device there, or NEW "
        "to explore there. Give a short task objective, not an answer or tool arguments.",
        'Return JSON only: {"action":"replan","target_agent":"A","node_id":"NEW","objective":"..."}',
    ]
    targets = {}
    public = {v: f"P{i}" for i, v in enumerate(room.public)}
    for r in ROLES:
        devices = [n for n in room.visible[r] if n in book.interfaces]
        unseen = len(room.visible[r]) - len(devices)
        targets[r] = devices + (["NEW"] if unseen else [])
        lines.append(f"Station {r}: {unseen} NEW")
        for n in devices:
            lines.append(compact(interface_line(n, book.interfaces[n], public), 185))
    for (owner, node, port), senders in requests.items():
        lines.append(f"{senders} need {owner}/{node}.{port}")
    events = book.events[-recent:] if recent else book.events
    for e in events[-6:]:
        if e["error"]:
            lines.append(e["node"] + ": " + compact(e["error"], 100))
    refs = [r for e in reversed(events) for r in e["published"] if not book.withdrawn(r)]
    refs += [r for r, f in book.facts.items() if f.role == "*"]
    shown = []
    space = 7600 - len("\n".join(lines))
    for ref in refs:
        f = book.facts[ref]
        line = f"{ref} {f.node}.{f.port} = {compact(f.value, 48)}"
        if len(line) < space:
            lines.append(line)
            shown.append(ref)
            space -= len(line) + 1
    return "\n".join(lines), shown, targets


def parse_plan(raw, targets):
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("action") != "replan":
        raise ValueError("Expected a team plan.")
    role, node, objective = (data.get(k) for k in ("target_agent", "node_id", "objective"))
    if not isinstance(role, str) or node not in targets.get(role, ()):
        raise ValueError("Unknown team target.")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("Missing objective.")
    return dict(action="replan", target_agent=role, node_id=node, objective=objective[:180])
