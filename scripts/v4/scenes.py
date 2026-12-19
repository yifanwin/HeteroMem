"""Offline V4B construction. Reference labels are kept out of decision messages."""
import json
import random

from heteromem.agents import named_sources
from heteromem.environment import Room
from heteromem.memory import Notebook
from heteromem.setup_bench import ROOT
from heteromem.v3.context import compact, interface_line
from heteromem.v3.protocol import Action, port_options
from heteromem.v4.context import chat, evidence, fact_line
from heteromem.v4.tasks import validate
from .memory_audit import CFG, Schedule, baseline, origin, suppliers

OUT = ROOT / "outputs/qwen4-deepseek/v4b"
BANDS = ("1-3", "4-6", "7-12", "13-20", "21+")
SYSTEM = """Resolve one input at an inspected device using only the supplied evidence.
Choose a displayed allowed ID that best matches the source and task, or "missing" if unsupported.
Request independent review only when competing interpretations need reasoning.
Return only JSON {"ref":"ID or missing","review":false}. Never execute actions."""


def band(lag):
    return BANDS[sum(lag > bound for bound in (3, 6, 12, 20))]


def snapshot(book, node, key, goal, mode, seed):
    """Public values stay visible. All arms have the same nonpublic ID budget."""
    public = {v.value:r for r,v in book.facts.items() if v.role == "*"}
    events = book.events
    if mode == "ranked":
        ids = evidence(book, events, [node], goal)
    else:
        if mode == "recent":
            events = events[-CFG["recent"]:]
        ids = [r for e in reversed(events) for r in e["published"] if not book.withdrawn(r)]
    private = [r for r in ids if book.facts[r].role != "*"][:CFG["recent"]]
    refs = sorted([r for r,v in book.facts.items() if v.role == "*"] + private)
    random.Random(seed).shuffle(refs)
    allowed = port_options(node, book.interfaces[node], book, refs)[key]
    names = named_sources(book, node)
    lines = ["Focus: " + interface_line(node, book.interfaces[node], public),
             "Resolve field " + key + ". Allowed IDs: " + (", ".join(allowed) or "none")]
    for n in sorted({book.facts[r].node for r in private}):
        lines.append(compact(interface_line(n, book.interfaces[n]), 155))
    lines.extend(fact_line(book,r,actor=False) for r in refs)
    return dict(lines=lines, allowed=allowed, shown=refs,
                distinct=len({book.facts[r].value for r in allowed}),
                named=[r for r in allowed if book.facts[r].node in names])


def prompt(view, extra=()):
    return chat(SYSTEM, view["lines"] + list(extra))


def counterfactual(case, zones, book, event, key, wrong):
    """Try the single altered binding in a fresh native branch. Only explicit blame counts."""
    room = Room(case, zones, "v4b-feedback")
    branch = Notebook(room.public)
    for e in book.events:
        result = room.act(e["role"], e["node"], e["op"], e["args"])
        assert branch.record(e["role"], e["node"], e["op"], e["refs"], e["args"], result) == e
    n, role, op = event["node"], event["role"], event["op"]
    refs = dict(event["refs"], **{key:wrong})
    validate(Action(op, n, refs), role, room, branch, list(branch.facts))
    args = branch.expand(n, refs)
    result = room.act(role, n, op, args)
    attempt = branch.record(role, n, op, refs, args, result)
    rejected = (n, key, branch.facts[wrong].value) in branch.denied
    return dict(attempt=attempt, rejected=rejected)


def delay(case, zones, ref, book, actions, deps, ports):
    """Pair a 21+ gap with a short one holding the set of preceding operations fixed."""
    plan = Schedule(actions, deps, suppliers(book, actions))
    plan.fix_reference(book)
    t = plan.pos
    end = len(actions)-1
    plan.solver.add(t[end] == end)
    for p in sorted(ports, key=lambda p:-p["lag"]):
        if p["values"] < 2:
            continue
        i = p["step"]
        src = origin(book.events[i-1]["refs"][p["port"]])
        delayed = plan.solve(t[i]-t[src] >= 21)
        if not delayed:
            continue
        position = next(k for k,(j,_) in enumerate(delayed,1) if j == i)
        short = plan.solve(t[i]-t[src] <= 6,
                           *(t[j] == k for k,(j,_) in enumerate(delayed,1) if k >= position))
        if not short:
            continue
        pair = []
        for label,order in [("short",short), ("delayed",delayed)]:
            moved = dict(ref, actions=[actions[j-1] for j,_ in order[:-1]])
            reordered, _, _, new_ports = baseline(case,zones,moved,0)
            target = next(q for q in new_ports if q["step"] == position and q["port"] == p["port"])
            pair.append((label,reordered,[target]))
        assert pair[0][2][0]["lag"] <= 6 and pair[1][2][0]["lag"] >= 21
        return pair
    return []


def scenes(case, zones, seed, ref=None):
    if ref is None:
        ref = json.loads((ROOT / f"outputs/reference/{case}.json").read_text())
    original, actions, deps, ports = baseline(case, zones, ref, seed)
    goal = actions[-1]["node"]
    histories = [("original", original, ports), *delay(case, zones, ref, original, actions, deps, ports)]
    for history, complete, targets in histories:
        book = Notebook([v.value for v in complete.facts.values() if v.role == "*"])
        for p in targets:
            while len(book.events) < p["step"]-1:
                e = complete.events[len(book.events)]
                book.record(e["role"],e["node"],e["op"],e["refs"],e["args"],e["result"])
            node, key = p["node"], p["port"]
            event = complete.events[p["step"]-1]
            answer = event["refs"][key]
            value = book.facts[answer].value
            views = {mode:snapshot(book,node,key,goal,mode,seed) for mode in ("recent","chronological","ranked")}
            scene = dict(case=case, tier=ref["tier"], history=history, step=p["step"], node=node,
                         port=key, role=event["role"], lag=p["lag"], band=band(p["lag"]),
                         source=p["source"], answer=answer, menu_values=p["menu_values"],
                         values=p["values"], views=views,
                         same_value=[r for r,f in book.facts.items() if f.value == value])
            if history != "original":
                scene["order"] = [dict(node=e["node"],op=e["op"],refs=e["refs"]) for e in book.events]
            ranked = views["ranked"]
            distractors = [r for r in ranked["allowed"] if book.facts[r].value != value
                           and book.facts[r].node != node]
            if history == "original" and answer in ranked["allowed"] and distractors:
                wrong = min(distractors, key=lambda r: book.facts[r].role == "*")
                scene.update(wrong=wrong, equivalent_wrong=[r for r in ranked["allowed"]
                             if book.facts[r].value == book.facts[wrong].value],
                             branch=counterfactual(case,zones,book,event,key,wrong))
            yield scene
