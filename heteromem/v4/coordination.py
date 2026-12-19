"""V5.7 review of local alternatives and evidence suppliers visible to the team."""
from dataclasses import dataclass
import json

from ..environment import ROLES
from ..v3.context import compact, interface_line
from ..v3.protocol import Action
from . import numbered
from .context import chat, encode, fact_line
from .frontier import suppliers
from .review import Question


REVIEWER = """Review one decision using only the listed observations. Return JSON with an integer "choice" and one short "reason".
Prefer the ranked local default when its source and inputs agree with the clues. After repeated failures, check if a needed upstream value is missing or speculative. You may defer the current operation by recommending a supplier's next move. Choose a peer only when its observation would help unblock the local station. The selected worker makes the final decision."""


@dataclass(frozen=True)
class Option:
    role: str
    number: int
    move: Action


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


def challenge(ep, proposal, d):
    role = d["role"]
    problem = numbered.conflict(ep, proposal, role)
    if not problem:
        return
    reason, previous, _ = problem
    options = alternatives(ep, role, proposal, previous)
    if len(options) < 2:
        return
    ep.review_options = options
    d["review_choices"] = list(range(1, len(ep.moves)+1))
    d["peer_choices"] = [[i, o.role, o.number] for i, o in enumerate(options, 1) if o.role != role]
    lines = [f"Station {role}. Goal {ep.room.goal}. Trigger {reason}. Worker pick {ep.moves.index(proposal)+1}."]
    public = {v:f"P{i}" for i,v in enumerate(ep.room.public)}
    for e in previous:
        lines.append(f"{e['id']} {proposal.node_id} {e['refs']} " + compact(e["error"] or e["published"], 100))
    refs = {}
    for i, option in enumerate(options, 1):
        move = option.move
        detail = encode(move.arguments)
        if move.action == "request_evidence":
            detail = f"{move.target_agent}/{move.needed_field}"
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
    return Question(reason, proposal.node_id, list(refs), key), chat(REVIEWER, lines)


def recommendation(raw, options):
    data = json.loads(raw)
    if not isinstance(data, dict) or data.keys() - {"choice", "reason"}:
        raise ValueError("Use just a review choice and reason.")
    number = data.get("choice")
    if type(number) is not int or not 1 <= number <= len(options):
        raise ValueError("Choose a listed review number.")
    item = options[number-1]
    return item, f"Review suggests local choice {item.number}. " + compact(data.get("reason", ""), 130)
