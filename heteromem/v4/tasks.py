"""Derive per-mode tasks from local visibility and the append-only shared notebook."""
from dataclasses import dataclass
from math import prod

from ..v3.dependencies import output_fields
from ..v3.protocol import Action, check, check_repeat, input_modes, port_options


@dataclass(frozen=True)
class Task:
    node: str
    op: str
    state: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    event: str = ""


def rescan(book, node):
    for event in reversed(book.events):
        if event["node"] != node:
            continue
        if event["op"] == "investigate":
            return False
        if event["result"].get("investigate_hints"):
            return True
    return False


def validate(action: Action, role, room, book, refs):
    check(action, role, room, book, refs)
    if action.action == "investigate" and rescan(book, action.node_id):
        return
    check_repeat(action, book)


def tasks_for(book, node, refs, visible_since):
    info = book.interfaces.get(node)
    if info is None:
        return [Task(node, "investigate", "NEW", event=visible_since)]
    tasks = []
    if rescan(book, node):
        tasks.append(Task(node, "investigate", "READY"))
    options = port_options(node, info, book, refs)
    history = [e for e in book.events if e["node"] == node]
    if not options:
        return [Task(node, "investigate", "DONE", event=history[-1]["id"])]
    op = "tool_call" if "inputs" in info else "use_item"
    values = {k: {book.facts[r].value for r in ids} for k, ids in options.items()}
    for mode in input_modes(node, options):
        attempts = [e for e in history if e["op"] == op and e["args"].keys() == set(mode)]
        tried = {tuple(e["args"][k] for k in mode) for e in attempts
                 if all(e["args"][k] in values[k] for k in mode)}
        count = prod(len(values[k]) for k in mode)
        outputs = tuple(output_fields(node, info, mode))
        done = next((e for e in reversed(attempts) if not e["error"] and (
            op == "use_item" or node.startswith("terminal_") or
            e["result"].get("parameter_feedback", {}).get("status") == "correct" or
            (count == len(tried) and any(r in refs for r in e["published"])))
            and not any(book.withdrawn(r) for r in e["published"])), None)
        if done:
            state = "DONE"
        elif count == len(tried):
            state = "BLOCKED"
        elif any(h.node == node and h.port in mode and h.state in ("conflicted", "review")
                 for h in book.notes.values()):
            state = "REVIEW"
        elif attempts:
            state = "ACTIVE"
        else:
            state = "READY"
        event = done or (attempts[-1] if attempts else {})
        tasks.append(Task(node, op, state, tuple(mode), outputs, event.get("id", "")))
    return tasks
