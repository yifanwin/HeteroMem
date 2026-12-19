"""Build bounded, role-specific messages from observations. No offline labels."""
from dataclasses import dataclass
import json
import random

from ..agents import named_sources
from ..v3.context import answer_candidate, candidate_hints, compact, format_event, interface_line
from ..v3.dependencies import goal_support, missing_outputs
from ..v3.protocol import port_options
from .communication import GUIDE, SHARE, instructions
from .tasks import Task, tasks_for


ACTOR = """You control station {role}. Cooperate with the other stations to escape. Choose ONE action yourself.
First check feedback and changed tasks. Submit a supported goal string promptly. Investigate newly visible entities and serve evidence requests before speculative retries. Switch away from solved tasks. Each terminal input mode has separate outputs.
Use inspected local interfaces only. Arguments must be displayed evidence IDs, never literal values. '=' fixes a value, '<-' requires a specific source. A successful computation can still use wrong inputs. Treat pending/conflicting interpretations and expert advice as hypotheses. Do not repeat tried values. All results are shared.
Missing evidence? Request an inspected peer output once. Use expert review only for competing supported explanations. Wait if blocked.
NEW means uninspected. The only action on a NEW device is investigate. Return exactly one JSON action from the current action space. No prose."""
EXPERT = """You are an independent evidence reviewer. Resolve a reasoning conflict or identify what evidence is missing. Never explore, execute actions, vote, or assume hidden facts. Use only the supplied observations. A calculation alone does not prove its inputs.
Return one JSON object. Recommend one operation on the focus device with displayed IDs, e.g. {"action":"tool_call","node_id":"ID","arguments":{"port":"REF"},"basis":"brief evidence-based justification"}. use_item and submit_answer are also possible. If unresolved return {"action":"missing","basis":"specific evidence gap or revised approach"}. """
PLANNER = """You are an independent reviewer of a circular dependency. Use only recorded interfaces, requests, observations and failures. Give one station a revised objective on an inspected device. Do not issue actions or assign routine exploration.
Return JSON only: {"action":"replan","target_agent":"A","node_id":"ID","objective":"short plan with evidence"}."""


@dataclass
class View:
    messages: list[dict]
    refs: list[str]
    tasks: list[Task]
    candidates: dict
    inbox: list[str] | None = None
    assignment_ready: bool = False


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def chat(system, lines):
    return [dict(role="system", content=system), dict(role="user", content="\n".join(lines))]


def evidence(book, events, nodes, goal):
    """Retrieve explicit sources, named suppliers and goal provenance before generic matches."""
    refs = [r for r, f in book.facts.items() if f.role == "*"]
    refs.extend(r for e in reversed(events) for r in e["published"] if not book.withdrawn(r))
    important, suppliers, compatible = set(), set(), set()
    for node in nodes:
        if node not in book.interfaces:
            continue
        info = book.interfaces[node]
        suppliers.update(named_sources(book, node))
        for p in info.get("inputs") or info.get("required_inputs", []):
            if p.get("upstream_from"):
                important.add(p["upstream_from"])
        for ids in port_options(node, info, book, refs).values():
            compatible.update(ids)
    goal_refs = {r for e in events if e["node"] == goal for r in e["refs"].values()}
    ranks = {}
    for r in refs:
        f = book.facts[r]
        if f.role == "*":
            ranks[r] = -1
        elif f.node == goal or r in goal_refs:
            ranks[r] = 0
        elif f"{f.node}.{f.port}" in important:
            ranks[r] = 1
        elif f.node in suppliers:
            ranks[r] = 2
        else:
            ranks[r] = 3 if r in compatible else 4
    return sorted(refs, key=ranks.get)


def fact_line(book, ref, actor=True):
    f = book.facts[ref]
    if f.role == "*":
        return f"{ref}={compact(f.value)}"
    states = sorted({book.notes[k].state for k in book.lineage[ref]}) if actor else []
    return f"{ref} {f.role}/{f.node}.{f.port} {f.kind} {','.join(states)}={compact(f.value)}"


def task_menu(ep, role, nodes, refs, public, focus=None):
    room, book, cfg = ep.room, ep.book, ep.cfg
    tasks = [t for n in nodes for t in tasks_for(book, n, refs, ep.since[role][n])]
    needs = missing_outputs(book, refs, ep.requests)
    candidates = candidate_hints(book, nodes, refs, cfg, ep.seed, needs)
    ready = {(t.node, frozenset(t.inputs)) for t in tasks if t.state in ("READY","ACTIVE","REVIEW")}
    candidates = {n:[a for a in rows if (n, frozenset(a)) in ready] for n, rows in candidates.items()}
    candidates = {n:v for n,v in candidates.items() if v}
    if focus and focus.must and focus.matches(focus.must) and (focus.node, frozenset(focus.inputs)) in ready:
        allowed = port_options(focus.node, book.interfaces[focus.node], book, refs)
        if all(r in allowed[k] for k, r in focus.must.items()):
            rows = candidates.setdefault(focus.node, [])
            if focus.must not in rows:
                rows.insert(0, focus.must)
    lines = ["Local tasks (state, last event, operation, inputs -> outputs):"]
    menu = []
    if room.goal in nodes:
        lines.append('Submit via ' + encode(dict(action="submit_answer", node_id=room.goal,
                                                  arguments={"answer":"REF"})))
        answer = answer_candidate(book, room.goal, refs)
        if answer:
            supported, reason = goal_support(book, answer, refs)
            lines.append(f"Goal output {answer}. " + reason)
            if supported:
                args = {"answer":answer}
                candidates.setdefault(room.goal, []).append(args)
                menu.append(encode(dict(action="submit_answer", node_id=room.goal, arguments=args)))
            else:
                lines.append("Check sources before submitting.")
    after_submit = len(menu)
    priority = []
    for task in sorted(tasks, key=lambda t: (t.state == "DONE", t.op != "investigate", t.node != room.goal)):
        n = task.node
        label = task.state + " " + task.event
        if task.op == "investigate":
            if task.state == "DONE":
                lines.append(f"{label} inspected {n}")
            else:
                item = room.visible[role][n]
                lines.append(f"{label} {n} " + compact(item.get("description", "")))
                target = priority if focus and (n, task.op) == (focus.node, focus.op) else menu
                target.append(encode(dict(action="investigate", node_id=n)))
            continue
        fields = [f + (" NEEDED" if (n,f) in needs else "") for f in task.outputs]
        lines.append(f"{label} {task.op} {n}({','.join(task.inputs)}) -> {','.join(fields)}")
    for n in nodes:
        if not any(t.node == n and t.inputs and t.state != "DONE" for t in tasks):
            continue
        info = book.interfaces[n]
        lines.append(interface_line(n, info, public))
        for k, ids in port_options(n, info, book, refs).items():
            lines.append(k + " allowed: " + (",".join(ids) or "missing"))
    for (n, field), targets in needs.items():
        if any(t in nodes for t in targets):
            lines.append(f"{','.join(targets)} may need {n}.{field}")
    lines += ["Shared evidence:"] + [fact_line(book, r) for r in refs]
    if ready:
        requested = set()
        if cfg.get("variant") == "demand":
            requested = {(t.node, frozenset(t.inputs))
                         for t in tasks for field in t.outputs if (role, t.node, field) in ep.requests}
        menu.append("For inspected devices only, use the operations below or other allowed ID combinations.")
        for n, rows in candidates.items():
            op = "tool_call" if "inputs" in book.interfaces[n] else "use_item"
            for args in rows:
                if "answer" in args:
                    continue
                line = encode(dict(action=op, node_id=n, arguments=args))
                assigned = focus and (n, op) == (focus.node, focus.op) and focus.matches(args)
                target = priority if assigned or (n, frozenset(args)) in requested else menu
                target.append(line)
        if not candidates:
            menu.append('Operation format: {"action":"tool_call or use_item","node_id":"ID","arguments":{"port":"REF"}}')
    menu[after_submit:after_submit] = priority
    menu.insert(0, "Choose ONE JSON move. After supported submission, serve PENDING requests first."
                if priority else "Choose ONE action JSON. Prioritize supported submission and NEW investigations.")
    available = False
    if focus:
        available = bool(priority) or any(t.node == focus.node and t.op == focus.op
                                    and list(t.inputs) == focus.inputs and t.state not in ("BLOCKED", "DONE") for t in tasks)
        if any(r not in refs or book.blocked(focus.node, k, r) for k, r in focus.must.items()):
            available = False
        elif focus.op == "submit_answer":
            available = after_submit > 0
        instruction = ("Prioritize this assignment after any supported submission." if available
                       else "No ready assignment here. Request missing evidence or advance another task.")
        menu[0] = f"Assignment: {focus.op} {focus.node}. {instruction} If switching, include a short reason in the action JSON."
    return tasks, needs, candidates, lines, menu, available


def actor_view(ep, role, advice):
    room, book, cfg = ep.room, ep.book, ep.cfg
    events = ep.events_in_view()
    rng = random.Random(ep.seed)
    nodes = list(room.visible[role])
    rng.shuffle(nodes)
    ranked = evidence(book, events, nodes, room.goal)
    if advice and ep.calls and ep.calls[-1].get("action"):
        # Keep suggested IDs visible when the added advice reduces available space.
        pinned = ep.calls[-1]["action"].get("arguments", {}).values()
        ranked.sort(key=lambda r: r not in pinned and book.facts[r].role != "*")
    system = ACTOR.replace("{role}", role)
    v5 = cfg.get("variant") == "v5"
    focus = ep.leader.assignment(role) if v5 and ep.leader else None
    if focus:
        ranked.sort(key=lambda r: r not in focus.must.values())
    local_review = not v5 or ep.group == "expert"
    if not local_review:
        system = system.replace("Use expert review only for competing supported explanations. ", "")
    if v5:
        system += " If blocked use wait with a short reason. Follow pending local objectives when feasible. Check any suggested IDs against current evidence. An executed operation can still need correction."
    contextual = ep.channel and ep.channel.version >= 2
    if contextual:
        system += "\nUse peer messages only as unverified hypotheses. Include communication inside the action object."
    elif ep.channel:
        system += "\n" + GUIDE + (SHARE if ep.channel.share else "")
    remaining = (cfg["max_steps"]-len(book.events), cfg["max_calls"]-len(ep.calls),
                 cfg["max_reviews"]-len(ep.reviewed))
    if v5 and not local_review:
        remaining = (*remaining[:2], 0)
    header = [f"Goal: {room.goal}. Remaining actions/calls/reviews: {remaining}"]
    if v5 and ep.leader and ep.leader.tasks:
        header.append(ep.leader.briefing())
    if focus and focus.status == "failed":
        event = book.events[int(focus.event[1:])-1]
        header.append(f"Rejected on {focus.node}: {event['refs']} {compact(event['error'], 120)}. Change inputs or report the missing source.")
    for note in (ep.corrections.get(role), ep.redirect.get(role), advice):
        if note:
            header.append(note)
    for (owner, node, port), senders in ep.requests.items():
        if owner == role or role in senders:
            header.append(f"PENDING {senders} need {owner} to obtain {node}.{port}. Do not resend.")
    if (local_review and remaining[2] and remaining[1] >= 3 and not advice
            and not ep.corrections.get(role,"").startswith("Review unavailable")
            and any(n in book.interfaces for n in nodes)):
        header.append('For difficult reasoning: {"action":"request_expert","node_id":"inspected_id"}')
    header.append('If blocked: {"action":"wait"}')
    owners = {e["node"]:e["role"] for e in book.events if e["op"] == "investigate"}
    public = {v:f"P{i}" for i,v in enumerate(room.public)}
    if ep.channel:
        header += ep.channel.header(ep, role)
    footer = instructions(ep, role, nodes) if contextual else []
    limit = min(7200, cfg["context"] * 2) - len(system) - len("\n".join(footer))
    count = min(len(ranked), 32)
    floor = min(count, len(public) + 4)
    while True:
        refs = ranked[:count]
        rng.shuffle(refs)
        tasks, needs, candidates, local, menu, available = task_menu(ep, role, nodes, refs, public, focus)
        incoming, inbox = ep.channel.inbox(ep, role, refs) if ep.channel else ([], None)
        lines = header + incoming + local
        space = limit - len("\n".join(lines + menu))
        if space >= 800 or count <= floor:
            break
        count = max(floor, count - 3)
    known = {(book.facts[r].node, book.facts[r].port) for r in refs}
    peers = [n for n in owners if owners[n] != role]
    rng.shuffle(peers)
    extras = []
    for n in peers:
        for p in book.interfaces[n].get("outputs", []):
            key = (owners[n], n, p["name"])
            if (key[1:] in known or role in ep.requests.get(key, "")
                    or p["type"] in ("Item", "Hidden_Item")):
                continue
            request = encode(dict(action="request_evidence", target_agent=owners[n],
                                  node_id=n, needed_field=p["name"]))
            if any(t in nodes for t in needs.get(key[1:], [])):
                extras.insert(0, "If blocked: " + request)
            else:
                extras.append("If needed: " + request)
    extras = extras[:4]
    extras += [format_event(e, book, refs) for e in reversed(events[-6:])]
    extras += ["Station " + owners[n] + ": " + interface_line(n, book.interfaces[n]) for n in peers]
    for line in extras:
        if len(line) < space:
            lines.append(line)
            space -= len(line)+1
    return View(chat(system, lines + menu + footer), refs, tasks, candidates, inbox, available)


def review_view(ep, node, refs, team=False):
    """No proposal, suggested bundles, interpretations or vote enter the review."""
    book = ep.book
    public = {v:f"P{i}" for i,v in enumerate(ep.room.public)}
    owners = {e["node"]:e["role"] for e in book.events if e["op"] == "investigate"}
    lines = ["Goal: " + ep.room.goal]
    if team:
        lines.extend(f"{senders} need {owner}/{n}.{port}" for (owner,n,port),senders in ep.requests.items())
        lines.extend(owner + "/" + compact(interface_line(n, book.interfaces[n], public), 190)
                     for n,owner in owners.items())
    else:
        info = book.interfaces[node]
        lines += ["Focus: " + interface_line(node, info, public)]
        lines.extend(p["description"] for p in info.get("outputs", []) if node.startswith("terminal_"))
        for k, ids in port_options(node, info, book, refs).items():
            lines.append(k + " allowed: " + (",".join(ids) or "missing"))
        for n in sorted({book.facts[r].node for r in refs} - {"public", node}):
            lines.append(compact(interface_line(n, book.interfaces[n]), 140))
    if ep.cfg.get("variant") == "team":
        lines.append("Check how inputs were obtained. State what new observation could resolve the problem.")
        for req in ep.request_log:
            if not req["fulfilled"] and "consumer" in req and (team or node in (req["node"], req["consumer"])):
                lines.append(f"Requested link (unverified): {req['node']}.{req['field']} -> {req['consumer']}")
        for e in reversed(book.events):
            if e["refs"] and set(e["refs"].values()) <= set(refs) and set(e["published"]) & set(refs):
                lines.append(f"{e['id']} {e['node']} from {encode(e['refs'])}")
                if sum(len(line) for line in lines) > 3200:
                    break
    lines.extend(fact_line(book, r, actor=False) for r in refs)
    space = min(7000, ep.cfg["context"]*2) - len("\n".join(lines))
    for e in reversed(ep.events_in_view()):
        if not (team or e["node"] == node) or not e["refs"] or not set(e["refs"].values()) <= set(refs):
            continue
        text = f'{e["node"]} {encode(e["refs"])}: ' + (compact(e["error"], 100) or ",".join(e["published"]) or "ok")
        if len(text) < space:
            lines.append(text)
            space -= len(text)+1
    return chat(PLANNER if team else EXPERT, lines)
