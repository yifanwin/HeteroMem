"""Bounded actor and independent reviewer views built entirely from public observations."""
import json
import random

from ..agents import compatible
from ..memory import Notebook

RULES = """Cooperate to escape the locked room. Decide the next action at your own station.
Discover devices and hidden items by investigating NEW nodes. Use only inspected interfaces for operations.
Arguments must be EXACT Evidence IDs, never literal values. '=' is fixed, '<-' requires a source.field.
Match source names in clues. Prefer public inputs for standalone tools. All outputs are shared automatically.
Prioritize new discoveries and opening locked containers. Try other untested inputs after errors.
Use wait when your work is complete. Do NOT repeat solved calls or request outputs already in Evidence.
A returned value does not prove a guess. Correct mistakes, do not repeat identical attempts.
When your goal output appears submit its reference immediately."""


def compact(value, width=64):
    text = str(value).replace("\n", " ")
    return text if len(text) <= width else text[:width-20] + "…" + text[-12:] + f"({len(text)})"


def interface_line(node, info, public=None):
    outputs = ",".join(p["name"] + ":" + p["type"] for p in info.get("outputs", []))
    parts = [node]
    if public is not None:
        inputs = []
        for p in info.get("inputs") or info.get("required_inputs", []):
            label = p["name"] + ":" + p["type"]
            if "init_value" in p:
                label += "=" + public.get(p["init_value"], compact(p["init_value"]))
            if p.get("upstream_from"):
                label += "<-" + p["upstream_from"]
            inputs.append(label)
        if inputs:
            parts.extend(["tool_call" if "inputs" in info else "use_item", ",".join(inputs)])
        else:
            parts.append("inspected item")
    if outputs:
        parts.append("-> " + outputs)
    parts.append(info.get("narrative") or info.get("description", ""))
    return " ".join(parts)


def format_event(e, book, shown):
    refs = ",".join(k + "=" + (r if r in shown else "...") for k, r in e["refs"].items())
    status = "ERROR " + compact(e["error"], 110) if e["error"] else "OK " + ",".join(e["published"])
    if e["result"].get("investigate_hints"):
        status += " inspect this device again"
    notes = [book.notes[e["id"]+"."+k].state for k in e["refs"] if e["id"]+"."+k in book.notes]
    return f'{e["id"]} {e["role"]}/{e["node"]} {e["op"]} {refs} {status} {",".join(notes)}'


def operations(node, info, public, book, allowed):
    """Describe public signatures, including optional terminal ports. No candidate bundles."""
    ports = info.get("inputs") or info.get("required_inputs")
    if not ports:
        return []
    op = "tool_call" if "inputs" in info else "use_item"
    labels = {}
    for p in ports:
        key = p["name"]
        confirmed = book.accepted.get((node, key))
        if confirmed not in allowed or book.blocked(node, key, confirmed):
            confirmed = None
        labels[key] = public.get(p.get("init_value"), confirmed or "REF")
    modes = [list(labels)]
    if node.startswith("terminal_"):
        modes.extend([[key] for key in labels if key != "num2"])
    commands = []
    for mode in modes:
        args = {key: labels[key] for key in mode}
        commands.append(json.dumps(dict(action=op, node_id=node, arguments=args), separators=(",", ":")))
    return commands


def view(room, book: Notebook, role, seed, cfg, recent, remaining, *, inbox=(), correction="",
         expert=False, focus="", advice="", can_review=True):
    rng = random.Random(seed)
    public = {v: f"P{i}" for i,v in enumerate(room.public)}
    local = list(room.visible[role])
    rng.shuffle(local)
    header = [RULES, f"You control station {role}. Goal device ID: {room.goal}. Remaining actions/calls/reviews: {remaining}."]
    actions = []
    new = [node for node in local if node not in book.interfaces]
    if new:
        actions.append('{"action":"investigate","node_id":"ID"} ID must be one of: ' + ", ".join(new))
    if room.goal in local:
        actions.append('{"action":"submit_answer","node_id":"' + room.goal + '","arguments":{"answer":"REF"}}')
    if expert:
        header.append("Independent reviewer. Recommend one legal action for this station. "
                      "Re-evaluate the observations yourself. Focus: " + (focus or "next useful move"))
    else:
        if can_review and any(n in book.interfaces for n in local):
            actions.append('When evidence conflicts or you need help with an inspected device: {"action":"request_expert","node_id":"local_id"}')
        header.extend(inbox)
    header.append("Local observation:")
    events = book.events[-cfg["recent"]:] if recent else book.events
    allowed = [r for e in reversed(events) for r in e["published"]]
    initial = [r for r,f in book.facts.items() if f.role == "*"]
    tried = {e["node"]: e for e in events if e["op"] != "investigate"}
    for node in local:
        if node not in book.interfaces:
            item = room.visible[role][node]
            header.append(f'{node} NEW {item["type"]} ' + compact(item.get("description","")))
        else:
            info = book.interfaces[node]
            line = "INSPECTED " + interface_line(node, info, public)
            actions.extend(operations(node, info, public, book, initial + allowed))
            if node.startswith("terminal_"):
                line += " Optional inputs: " + "; ".join(p["description"] for p in info["outputs"])
            if any(e["result"].get("investigate_hints") for e in events if e["node"] == node):
                actions.append('{"action":"investigate","node_id":"' + node + '"} re-inspection')
            if node in tried:
                e = tried[node]
                line += " Last: " + e["id"] + (" failed" if e["error"] else " executed")
                failed = [",".join(x["refs"].values()) for x in events if x["node"] == node
                          and x["error"] and all(r in initial or r in allowed for r in x["refs"].values())]
                if failed:
                    line += " Failed inputs: " + "; ".join(list(dict.fromkeys(failed))[-4:])
            header.append(line)
    known = {(book.facts[r].node, book.facts[r].port) for r in allowed}
    missing = [f'{e["role"]}/{e["node"]}.{p["name"]}' for e in book.events
               if e["op"] == "investigate" and e["role"] != role
               for p in book.interfaces[e["node"]].get("outputs", [])
               if (e["node"],p["name"]) not in known and p["type"] not in ("Item","Hidden_Item")]
    if missing:
        actions.append('Only if blocked on missing peer outputs, request a listed station/device.field: '
                       '{"action":"request_evidence","target_agent":"A or B or C","node_id":"device","needed_field":"field"} '
                       + ", ".join(dict.fromkeys(missing)))
    actions.append('Only if blocked and nothing new to explore: {"action":"wait"}')
    actions.insert(0, f"Legal actions for {role}. Choose ONE JSON object, replace REF with actual evidence IDs. No prose.")
    if not expert:
        if correction:
            actions.append("Feedback on your previous action: " + correction)
        if advice:
            actions.append("Independent suggestion (check it yourself, choose your final action): " + advice)
    return memory_section(header, actions, book, role, local, initial, allowed, events, cfg, rng)


def memory_section(header, actions, book, role, local, initial, allowed, events, cfg, rng):
    # Use the same conservative character allowance for both backends.
    limit = min(8000, cfg["context"]*2)
    space = limit - len("\n".join(header + actions)) - 160
    refs, history, peers = [], [], []
    rng.shuffle(initial)
    for ref in initial + allowed:
        fact = book.facts[ref]
        if fact.role == "*":
            line = f"{ref} = {compact(fact.value)}"
        else:
            states = sorted({book.notes[k].state for k in book.lineage[ref]})
            line = f"{ref} from {fact.role}/{fact.node}.{fact.port} " + fact.kind + f" {','.join(states)} = {compact(fact.value)}"
        if len(line)+1 <= space - 650:
            refs.append((ref,line))
            space -= len(line)+1
    rng.shuffle(refs)
    kinds = sorted({p["type"] for n in local for p in (book.interfaces.get(n, {}).get("inputs")
                                                     or book.interfaces.get(n, {}).get("required_inputs", []))})
    for kind in kinds:
        valid = [r for r, _ in refs if compatible(kind, book.facts[r]) and not book.withdrawn(r)]
        line = kind + " type-compatible IDs: " + (", ".join(valid) or "none yet")
        if len(line)+1 <= space - 300:
            actions.append(line)
            space -= len(line)+1
    shown = [r for r, _ in refs]
    for e in reversed(events):
        line = format_event(e, book, shown)
        if len(line)+1 <= space:
            history.append(line)
            space -= len(line)+1
        if len(history) == 8:
            break
    shared = [(e["role"],e["node"]) for e in book.events
              if e["op"] == "investigate" and e["role"] != role]
    shared = list(dict.fromkeys(shared))
    rng.shuffle(shared)
    for owner,node in shared:
        line = owner + "/" + interface_line(node, book.interfaces[node])
        if len(line)+1 <= space:
            peers.append(line)
            space -= len(line)+1
    body = header + ["Shared inspected peers:"] + peers + ["Evidence (use IDs left of the value):"]
    body += [line for _,line in refs] + ["Actions and feedback:"] + history[::-1]
    body.extend(actions)
    return "\n".join(body), shown
