"""Build small legal action menus from shared observations, never the case graph."""
from dataclasses import dataclass
from itertools import product
import json
import re
from string import ascii_uppercase

from .memory import Fact, Notebook


@dataclass
class Task:
    role: str
    node: str
    op: str
    inputs: list[dict]
    options: list[dict]
    priority: int
    failures: int
    clue: str


def compatible(kind: str, fact: Fact):
    if fact.kind:
        return fact.kind == kind
    value = str(fact.value)
    if kind == "Big_Int":
        return bool(re.fullmatch(r"-?\d+", value))
    if kind == "Hex_String":
        return bool(re.fullmatch(r"[\da-fA-F]+", value))
    if kind == "File_Id":
        return bool(re.search(r"\.\w+$", value))
    return True


def keywords(text):
    return set(re.findall("[a-z]{4,}", text.lower())) - {
        "from", "input", "inputs", "both", "this", "that", "with", "data", "requires", "uses"}


def options_for(book: Notebook, node, ports, cfg):
    narrative = book.interfaces[node].get("narrative", "")
    clue = re.split(r"\bfrom\b", narrative, maxsplit=1, flags=re.I)
    related = keywords(clue[-1].split(" to ")[0]) if len(clue) == 2 else set()
    recent = {r for e in book.events[-cfg["recent"]:] for r in e["published"]}
    past = [e for e in book.events if e["node"] == node and e["refs"]]
    initial = {p.get("init_value") for p in ports}
    has_data = False
    pools = []
    for port in ports:
        key = port["name"]
        hints = port.get("upstream_from")
        fixed = book.accepted.get((node, key))
        scored = []
        matched = False
        for r, f in book.facts.items():
            if f.node == node or book.blocked(node, key, r) or not compatible(port["type"], f):
                continue
            if fixed and r != fixed:
                continue
            if "init_value" in port and f.value != port["init_value"]:
                continue
            if book.simple and f.role != "*" and r not in recent:
                continue
            explicit = hints == f"{f.node}.{f.port}"
            if "init_value" not in port and f.role != "*":
                has_data = True
            matched |= explicit
            title = book.interfaces.get(f.node, {}).get("narrative", "").split(".")[0]
            overlap = len(related & keywords(title))
            score = 10 * explicit + 3 * overlap + int(bool(related) == (f.role != "*"))
            if f.role == "*" and "init_value" not in port:
                score -= 2 * (f.value in initial)
                if port["type"] == "Text_Generic":
                    score += int(not compatible("Big_Int", f) and not compatible("File_Id", f))
            scored.append((score, r))
        if not scored or (hints and not matched):
            return [], 0
        pools.append(sorted(scored, key=lambda x: -x[0])[:cfg["options"]])
    if related and not has_data and "input" in narrative.lower():
        return [], 0
    candidates = []
    for combo in product(*pools):
        refs = {port["name"]: item[1] for port, item in zip(ports, combo)}
        args = book.expand(node, refs)
        if any(e["args"] == args for e in past):
            continue
        score = sum(item[0] for item in combo)
        score -= 4 * (len(refs) - len(set(refs.values())))
        candidates.append((score, refs))
    candidates.sort(key=lambda x: -x[0])
    # Prefer public source devices, then stations with matching shared evidence.
    priority = 5 if not related else 1
    if related and candidates and candidates[0][0] >= 4:
        priority = 6
    return [x[1] for x in candidates[:cfg["options"]]], priority


def agenda(book, cfg, done, deferred):
    tasks = []
    for node, interface in book.interfaces.items():
        if node in done:
            continue
        ports = interface.get("inputs") or interface.get("required_inputs")
        if not ports:
            continue
        role = next(e["role"] for e in book.events if e["node"] == node)
        past = [e for e in book.events if e["node"] == node and e["refs"]]
        failures = sum(bool(e["error"]) for e in past)
        opts, priority = options_for(book, node, ports, cfg)
        if not opts:
            continue
        priority -= min(4, failures) + 6 * deferred.get(node, 0)
        op = "use_item" if "required_inputs" in interface else "tool_call"
        tasks.append(Task(role, node, op, ports, opts, priority, failures,
                          interface.get("narrative", "")))
    return tasks


def prompt(book, task, goal, expert=False, suggestion=None):
    """Independent review excludes preferences, scores, prose summaries and votes."""
    lines = [
        "You are an independent reviewer." if expert else f"You control station {task.role}.",
        f"Escape the room. Goal device: {goal}. Select inputs for {task.op} {task.node}.",
        task.clue, "Respect each exact upstream_from source.field and init_value when specified.",
        "Other clues mention source devices by name. Match their outputs, not just the data type.",
        "Inputs: " + json.dumps(task.inputs), "Shared observations (ID | source.field | value | clue):"]
    refs = sorted({r for opt in task.options for r in opt.values()})
    for ref in refs:
        f = book.facts[ref]
        title = book.interfaces.get(f.node, {}).get("narrative", "").split(".")[0]
        value = str(f.value)
        if len(value) > 64:
            value = value[:32] + "…" + value[-12:] + f" (length {len(value)})"
        lines.append(f"{ref} | {f.node}.{f.port} | {value} | {title[:70]}")
    for e in [e for e in book.events if e["node"] == task.node and e["error"]][-2:]:
        lines.append(f'Failed inputs: {e["refs"]}. Environment: {e["error"][:180]}')
    if not expert and not book.simple:
        pending = [r for r in refs if any(book.notes[k].state == "pending" for k in book.lineage.get(r, ()))]
        if pending:
            lines.append("Unverified upstream calls: " + ", ".join(pending))
    if suggestion:
        lines.append("A teammate recommends option " + suggestion + ".")
    lines.append("Which option fits all inputs best?")
    for label, opt in zip(ascii_uppercase, task.options):
        lines.append(label + ". " + ", ".join(f"{k}={r}" for k, r in opt.items()))
    lines.append(ascii_uppercase[len(task.options)] + ". Request more evidence (only if no choice fits).")
    lines.append("Reply with one letter only.")
    return "\n".join(lines), refs
