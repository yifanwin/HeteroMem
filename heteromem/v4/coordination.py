"""Review local alternatives and evidence suppliers visible to the team."""
from dataclasses import dataclass
import json

from ..environment import ROLES
from ..v3.context import compact, interface_line
from ..v3.dependencies import output_fields, supported_chain
from ..v3.protocol import Action
from . import numbered
from .context import chat, encode, fact_line
from .frontier import suppliers
from .review import Question


REVIEWER = """Review one decision using only the listed observations. Return JSON with an integer "choice" and one short "reason".
Prefer the ranked local default when its source and inputs agree with the clues. After repeated failures, check if a needed upstream value is missing or speculative. You may defer the current operation by recommending a supplier's next move. Choose a peer only when its observation would help unblock the local station. The selected worker makes the final decision."""

FOCUSED_REVIEWER = """Choose one listed review number. Return only JSON with integer "choice" and a short "reason" citing a source or feedback.
Preserve the ranked default when supported. Compare the origins of disputed inputs. A past rejection of a different value is not evidence against the default. If a required source is missing or unreliable, prefer a listed supplier that can produce the needed field from better inputs. Its worker will decide whether to act. A successful computation alone does not validate its inputs."""

EARLY_REVIEWER = """Review the next local decision before exploration is complete. Return JSON with integer "choice" from the current menu and a reason of at most twelve words.
Prefer investigating new devices before speculative work. Check for a visible clue that identifies a more useful source or unlock. Request evidence only when a specific missing field blocks progress and there is no useful local task. If the evidence does not distinguish the choices, prefer the ranked default. The worker makes the final choice."""
EARLY_REASONS = ("early_discovery", "early_request")


@dataclass(frozen=True)
class Option:
    role: str
    number: int
    move: Action
    port: str = ""
    output: str = ""


def alternatives(ep, role, proposal, previous):
    """A peer may only act on its own menu at an observed upstream device."""
    options = [Option(role, i, move) for i, move in enumerate(ep.moves, 1)]
    sources = suppliers(ep.book, proposal.node_id)
    info = ep.book.interfaces[proposal.node_id]
    ports = info.get("inputs") or info.get("required_inputs", [])
    sources.update(p["upstream_from"].rsplit(".", 1)[0] for p in ports if p.get("upstream_from"))
    sources.update(move.node_id for move in ep.moves if move.action == "request_evidence")
    for args in [proposal.arguments, ep.moves[0].arguments, *(e["refs"] for e in previous)]:
        sources.update(ep.book.facts[r].node for r in args.values())
    for peer in ROLES:
        if peer == role or not sources.intersection(ep.room.visible[peer]):
            continue
        _, moves = numbered.view(ep, peer)
        upstream = [Option(peer, i, m) for i, m in enumerate(moves, 1)
                    if m.node_id in sources and m.action in ("tool_call", "use_item", "investigate")]
        options.extend(upstream[:2])
    return options


def focused_options(ep, role, proposal, other):
    """Keep the V5.6 pair. Each extra option must supply an unresolved input."""
    options = [Option(role, i, m) for i, m in enumerate(ep.moves, 1) if m in (proposal, other)]
    book, node = ep.book, proposal.node_id
    info = book.interfaces[node]
    named = suppliers(book, node)
    needs = {}
    for p in info.get("inputs") or info.get("required_inputs", []):
        port = p["name"]
        if port not in proposal.arguments or "init_value" in p or (node, port) in book.accepted:
            continue
        current = book.facts[proposal.arguments[port]]
        link = p.get("upstream_from")
        sources = {link.rsplit(".", 1)[0]} if link else named or {current.node}
        for src in sorted(sources):
            if src == node or src not in book.interfaces:
                continue
            for field in book.interfaces[src].get("outputs", []):
                output = field["name"]
                if link and link != f"{src}.{output}":
                    continue
                if not link and p["type"] != field["type"]:
                    continue
                if any(f.node == src and f.port == output and not book.blocked(node, port, ref)
                       and supported_chain(book, ref) for ref, f in book.facts.items()):
                    continue
                needs.setdefault(src, []).append((port, output))
    for peer in ROLES:
        if peer == role or not needs.keys() & ep.room.visible[peer].keys():
            continue
        _, moves = numbered.view(ep, peer)
        for i, move in enumerate(moves, 1):
            src = move.node_id
            if src not in needs or move.action not in ("tool_call", "use_item"):
                continue
            fields = output_fields(src, book.interfaces[src], list(move.arguments))
            match = next(((p, out) for p, out in needs[src] if out in fields), None)
            if match:
                options.append(Option(peer, i, move, *match))
                break
    return options


def early_challenge(ep, proposal, d):
    """Reuse this worker's exact local menu and observations."""
    role = d["role"]
    reason = "early_request" if proposal.action == "request_evidence" else "early_discovery"
    worker = ep.calls[d["actor_call"]-1]
    ep.review_options = [Option(role, i, move) for i, move in enumerate(ep.moves, 1)]
    d["review_choices"] = [o.number for o in ep.review_options]
    d["peer_choices"] = []
    pick = ep.moves.index(proposal)+1
    lines = [f"Worker pick {pick}. Ranked default 1.", worker["prompt"][1]["content"]]
    return Question(reason, proposal.node_id, worker["retrieved"], (reason, role)), chat(EARLY_REVIEWER, lines)


def early_conflict(ep, proposal):
    if not proposal or proposal not in ep.moves or proposal == ep.moves[0]:
        return False
    if len(ep.book.events) >= ep.cfg["max_steps"] // 4:
        return False
    if sum(key[0] in EARLY_REASONS for key in ep.reviewed) >= 2:
        return False
    default = ep.moves[0].action
    return default == "investigate" or (
        proposal.action == "request_evidence" and default in ("tool_call", "use_item"))


def challenge(ep, proposal, d):
    if ep.early_review and early_conflict(ep, proposal):
        return early_challenge(ep, proposal, d)
    role = d["role"]
    problem = numbered.conflict(ep, proposal, role)
    if not problem:
        return
    reason, previous, other = problem
    if ep.focused:
        options = focused_options(ep, role, proposal, other)
    else:
        options = alternatives(ep, role, proposal, previous)
    if len(options) < 2:
        return
    ep.review_options = options
    d["review_choices"] = [o.number for o in options if o.role == role]
    d["peer_choices"] = [[i, o.role, o.number] for i, o in enumerate(options, 1) if o.role != role]
    pick = next(i for i, o in enumerate(options, 1) if o.role == role and o.move == proposal)
    lines = [f"Station {role}. Goal {ep.room.goal}. Trigger {reason}. Worker pick {pick}."]
    public = {v:f"P{i}" for i,v in enumerate(ep.room.public)}
    for e in previous:
        lines.append(f"{e['id']} {proposal.node_id} {e['refs']} " + compact(e["error"] or e["published"], 100))
    refs = {}
    for i, option in enumerate(options, 1):
        move = option.move
        detail = encode(move.arguments)
        if move.action == "request_evidence":
            detail = f"{move.target_agent}/{move.needed_field}"
        if option.port:
            detail += f" -> {move.node_id}.{option.output} for {proposal.node_id}.{option.port}"
        elif ep.focused and option.number == 1:
            detail += " [ranked default]"
        lines.append(f"{i}. {option.role} {move.action} {move.node_id} {detail}")
        refs.update(dict.fromkeys(move.arguments.values()))
    for node in dict.fromkeys(o.move.node_id for o in options):
        if node in ep.book.interfaces:
            lines.append(compact(interface_line(node, ep.book.interfaces[node], public), 245))
    for ref in refs:
        line = fact_line(ep.book, ref)
        if ep.book.lineage.get(ref):
            line += " via " + compact(ep.book.events[int(ref[1:].split('.')[0])-1]["refs"], 90)
        lines.append(line)
    # Reconsider a device after its upstream choices change, not every rejected permutation.
    sources = tuple((o.role, o.move) for o in options if o.role != role or o.move.action == "request_evidence")
    key = (reason, proposal.node_id, sources)
    return Question(reason, proposal.node_id, list(refs), key), chat(FOCUSED_REVIEWER if ep.focused else REVIEWER, lines)


def recommendation(raw, options):
    data = json.loads(raw)
    if not isinstance(data, dict) or data.keys() - {"choice", "reason"}:
        raise ValueError("Use just a review choice and reason.")
    number = data.get("choice")
    if type(number) is not int or not 1 <= number <= len(options):
        raise ValueError("Choose a listed review number.")
    item = options[number-1]
    return item, f"Review suggests local choice {item.number}. " + compact(data.get("reason", ""), 130)
