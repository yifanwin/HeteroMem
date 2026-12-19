"""V3.3 guidance derived from inspected interfaces, public clues and team requests."""
from collections import defaultdict

from ..agents import named_sources
from ..memory import Notebook


def output_fields(node, info, mode):
    """Interpret the terminal's advertised single-input and full-input outputs."""
    outputs = info.get("outputs", [])
    if not node.startswith("terminal_"):
        return [p["name"] for p in outputs]
    fields = []
    for port in outputs:
        desc = port.get("description", "").lower()
        if len(mode) > 1:
            matches = "both" in desc
        else:
            matches = mode[0] in desc or "partial input" in desc
        if matches:
            fields.append(port["name"])
    return fields


def missing_outputs(book: Notebook, refs, requests=()):
    """A consumer is a clue, never a hard restriction on an action."""
    available = {(book.facts[r].node, book.facts[r].port) for r in refs if not book.withdrawn(r)}
    needs = defaultdict(list)
    for _, node, field in requests:
        if (node, field) not in available:
            needs[node, field].append("team request")
    for target, info in book.interfaces.items():
        ports = info.get("inputs") or info.get("required_inputs", [])
        types = set()
        for port in ports:
            if port.get("upstream_from"):
                key = tuple(port["upstream_from"].rsplit(".", 1))
                if key not in available:
                    needs[key].append(target)
            elif "init_value" not in port:
                types.add(port["type"])
        if types:
            for source in sorted(named_sources(book, target)):
                for port in book.interfaces[source].get("outputs", []):
                    key = (source, port["name"])
                    if port["type"] in types and key not in available and target not in needs[key]:
                        needs[key].append(target)
    return dict(needs)


def guidance(book, local, candidates, needs):
    """Report the output of each terminal mode even if another mode succeeded."""
    lines = []
    for node, rows in candidates.items():
        for mode in dict.fromkeys(tuple(row) for row in rows):
            fields = output_fields(node, book.interfaces[node], mode)
            missing = [f"{f} for {needs[node,f][0]}" for f in fields if (node, f) in needs]
            if fields:
                label = "MISSING " if missing else ""
                priority = 0 if missing else 2 if node.startswith("terminal_") else 3
                lines.append((priority, f"{node}({','.join(mode)}) -> " + label
                              + ", ".join(missing or fields)))
    for (node, field), targets in needs.items():
        for target in targets:
            if target in local:
                lines.append((1, f"{target} may need {node}.{field} first"))
    if not lines:
        return ""
    text = "Prefer missing outputs. Modes produce different fields. Check clue-based links."
    for _, line in sorted(lines, key=lambda x: x[0]):
        if len(text) + len(line) < 460:
            text += "\n" + line
    return text


def supported_chain(book: Notebook, ref):
    pending = list(book.lineage[ref])
    checked = set()
    while pending:
        key = pending.pop()
        if key in checked:
            continue
        checked.add(key)
        note = book.notes[key]
        if note.state == "confirmed":
            continue
        if note.state != "pending":
            return False
        info = book.interfaces[note.node]
        port = next(p for p in info["inputs"] if p["name"] == note.port)
        fact = book.facts[note.ref]
        if ("init_value" not in port and port.get("upstream_from") != f"{fact.node}.{fact.port}"
                and fact.node not in named_sources(book, note.node)):
            return False
        pending.extend(note.dependencies)
    return True


def goal_support(book: Notebook, ref, visible):
    """A working conversion alone cannot validate the material used to produce it."""
    event = book.events[int(ref.split(".")[0][1:]) - 1]
    if event["op"] in ("investigate", "use_item"):
        return True, "Goal item obtained"
    supported = bool(event["refs"]) and supported_chain(book, ref)
    sources = []
    for key, source in event["refs"].items():
        fact = book.facts[source]
        state = book.notes[event["id"] + "." + key].state
        origin = f"{fact.node}.{fact.port}"
        supported &= source in visible
        sources.append(f"{key}={origin} ({state})" if source in visible else f"{key}=not visible")
    return supported, "Goal inputs: " + ", ".join(sources)
