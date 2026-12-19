"""V3 action contract. Only published references can become environment arguments."""
from dataclasses import dataclass, field
import json

from ..agents import compatible
from ..environment import ROLES
from ..memory import Notebook


@dataclass(frozen=True)
class Action:
    action: str
    node_id: str = ""
    arguments: dict[str, str] = field(default_factory=dict)
    target_agent: str = ""
    needed_field: str = ""


def parse(raw: str) -> Action:
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("action"), str):
        raise ValueError("Return one JSON object with action.")
    op = data["action"]
    node = data.get("node_id", "")
    args = data.get("arguments", {})
    if not isinstance(node, str) or not isinstance(args, dict) or not all(
            isinstance(v, str) for v in args.values()):
        raise ValueError("Use string node_id and a mapping of input names to reference IDs.")
    if op == "request_evidence":
        target, port = data.get("target_agent"), data.get("needed_field")
        if target not in tuple(ROLES) or not isinstance(port, str) or not port:
            raise ValueError("Specify target_agent and needed_field.")
        return Action(op, node, target_agent=target, needed_field=port)
    if op == "wait":
        return Action(op)
    if op not in ("investigate", "use_item", "tool_call", "submit_answer", "request_expert"):
        raise ValueError("Unknown action. Use the listed actions only.")
    return Action(op, node, args)


def port_error(node, port, ref, book, retrieved):
    """The same public port constraints drive validation and the optional hints."""
    key = port["name"]
    fact = book.facts[ref]
    if book.blocked(node, key, ref):
        return f"{key}: this value or its source has been rejected."
    if "init_value" in port and fact.value != port["init_value"]:
        fixed = [r for r in retrieved if book.facts[r].value == port["init_value"]]
        return f'{node}: "{key}" must be ' + " or ".join(fixed)
    if port.get("upstream_from") and port["upstream_from"] != f"{fact.node}.{fact.port}":
        return f"{key}: requires {port['upstream_from']}."
    if not compatible(port["type"], fact):
        return key + ": requires " + port["type"] + "."
    return ""


def port_options(node, info, book, retrieved):
    ports = info.get("inputs") or info.get("required_inputs", [])
    return {p["name"]: [r for r in retrieved if not port_error(node, p, r, book, retrieved)]
            for p in ports}


def input_modes(node, names):
    yield list(names)
    if node.startswith("terminal_"):
        for name in names:
            if name != "num2":
                yield [name]


def check(action: Action, role, room, book: Notebook, retrieved):
    op, node, args = action.action, action.node_id, action.arguments
    if op == "wait":
        return
    if op == "request_evidence":
        if action.target_agent == role or node not in book.interfaces or node not in room.visible[action.target_agent]:
            raise ValueError("Request an inspected device belonging to another station.")
        outputs = {p["name"] for p in book.interfaces[node].get("outputs", [])}
        if action.needed_field not in (outputs or {"content"}):
            raise ValueError("Request a listed output field.")
        return
    if node not in room.visible[role]:
        raise ValueError("Use an exact visible local node_id.")
    if op in ("investigate", "request_expert"):
        if args:
            raise ValueError("No arguments needed for this action.")
        return
    for key, ref in args.items():
        if ref not in retrieved:
            raise ValueError(f"{key}: use a displayed reference ID, not a literal or expired value.")
        if book.blocked(node, key, ref):
            raise ValueError(f"{key}: this value or its source has been rejected.")
    if op == "submit_answer":
        if node != room.goal or set(args) != {"answer"}:
            raise ValueError("Submit only at the goal with one answer reference.")
        if not isinstance(book.facts[args["answer"]].value, str):
            raise ValueError("The answer must reference a string.")
        return
    interface = book.interfaces.get(node, {})
    inputs = interface.get("inputs" if op == "tool_call" else "required_inputs")
    if not inputs:
        raise ValueError("Inspect first. Use tool_call for tools and use_item for locked items.")
    names = {p["name"] for p in inputs}
    if not any(args.keys() == set(mode) for mode in input_modes(node, names)):
        raise ValueError("Expected inputs: " + ", ".join(sorted(names)))
    for p in inputs:
        key = p["name"]
        if key not in args:
            continue
        error = port_error(node, p, args[key], book, retrieved)
        if error:
            raise ValueError(error)


def check_repeat(action: Action, book: Notebook):
    if action.action not in ("investigate", "tool_call", "use_item", "submit_answer"):
        return
    args = book.expand(action.node_id, action.arguments)
    previous = next((e for e in reversed(book.events) if e["node"] == action.node_id
                     and e["op"] == action.action and e["args"] == args), None)
    if previous and not previous["result"].get("investigate_hints"):
        raise ValueError(f"{action.node_id}: already executed at {previous['id']}. Change inputs or task.")
