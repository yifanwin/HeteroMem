"""Persistent team objectives for the V5 arms of the autonomous room runner."""
from dataclasses import asdict, dataclass
import json

from .environment import ROLES
from .v3.context import answer_candidate, compact, interface_line
from .v3.dependencies import goal_support
from .v4.context import chat, fact_line
from .v4.tasks import tasks_for

LEADERS = ("small", "mixed", "large")
GROUPS = ("independent", *LEADERS, "expert")

LEADER = """Lead three stations to escape. Plan from public observations only. Identify the critical dependency, choose evidence when ambiguous, diagnose failed inputs and prioritize the station that can unblock the others. Successful arithmetic alone does not verify its inputs. Replace the previous plan. Give each station one local objective, naming useful evidence IDs if supported. Workers choose their own actions. NEW means investigate first. Use only the numbered devices under each station, 0 only when no useful local task exists. Plan parallel investigations even when one task is blocked. Return only JSON:
{"goal":"short shared objective and reason","first":"A","A":[1,"brief task"],"B":[0,"wait for A"],"C":[5,"brief task"]}
Choose first from active assignments. Use at most 18 words per text."""


@dataclass
class Task:
    node: str
    objective: str
    op: str
    status: str = "pending"
    event: str = ""


def assignable_op(ep, node, states, refs):
    """Offer only outstanding work. A goal device can still need another operation."""
    if node == ep.room.goal:
        answer = answer_candidate(ep.book, node, refs)
        if answer and goal_support(ep.book, answer, refs)[0]:
            return "submit_answer"
    return next((t.op for t in states if t.state in ("NEW", "READY", "ACTIVE", "REVIEW")), "")


def original_op(ep, node):
    info = ep.book.interfaces.get(node)
    if not info:
        return "investigate"
    if node == ep.room.goal and any(f.node == node and not ep.book.withdrawn(r)
                                  for r, f in ep.book.facts.items()):
        return "submit_answer"
    if "required_inputs" in info:
        return "use_item"
    return "tool_call" if "inputs" in info else "investigate"


def decode(raw, devices, ep):
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("goal"), str) or not data["goal"].strip():
        raise ValueError("Expected a shared goal.")
    tasks = {}
    for role in ROLES:
        row = data.get(role)
        if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or not isinstance(row[1], str):
            raise ValueError(f"Expected {role}: [number, task].")
        number, objective = row
        if number == 0:
            continue
        node, op = devices.get(number, ("", ""))
        if node not in ep.room.visible[role] or not objective.strip():
            raise ValueError(f"Invalid assignment to {role}.")
        tasks[role] = Task(node, compact(objective, 170), op or original_op(ep, node))
    if not isinstance(data.get("first"), str) or data["first"] not in tasks:
        raise ValueError("First station needs an active assignment.")
    return compact(data["goal"], 180), data["first"], tasks


class Leader:
    def __init__(self, policy="v5"):
        self.reserve = policy in ("reserve", "v51")
        self.follow = policy in ("follow", "v51")
        self.goal = ""
        self.tasks: dict[str, Task] = {}
        self.history = []
        self.last = 0
        self.reports = {}

    def assignment(self, role):
        task = self.tasks.get(role)
        if self.follow and task and task.status in ("pending", "failed", "withdrawn"):
            return task

    def briefing(self):
        if not self.tasks:
            return ""
        lines = ["Team plan (hypotheses only): " + self.goal]
        for role, task in self.tasks.items():
            status = task.status
            lines.append(f"{role} {status} {task.node}: {task.objective}")
        return "\n".join(lines)

    def reason(self, ep):
        if len(self.history) >= ep.cfg["max_reviews"] or len(ep.calls)+2 > ep.cfg["max_calls"]:
            return ""
        if all(r in ep.waiting or not ep.room.visible[r] for r in ROLES):
            if self.reserve and self.history and self.history[-1]["after"] == len(ep.book.events):
                return ""
            return "blocked" if len(ep.decisions) > self.last else ""
        if not self.history:
            return "initial" if len(ep.book.interfaces) >= 6 or len(ep.decisions) >= 10 else ""
        elapsed = len(ep.decisions) - self.last
        if elapsed < 6:
            return ""
        if self.reserve:
            # Release the last two slots as either resource runs down.
            used = len(self.history)
            if used >= 2:
                steps, calls = (20, 30) if used == 2 else (40, 60)
                if len(ep.book.events) < steps and len(ep.calls) < calls:
                    return ""
        if self.tasks and all(t.status == "executed" for t in self.tasks.values()):
            return "stage"
        if self.reports or any(t.status in ("failed", "withdrawn") for t in self.tasks.values()):
            return "difficulty"
        recent = ep.decisions[-6:]
        if not any("event" in d and not ep.book.events[d["after"]]["error"] for d in recent):
            return "stalled"
        if elapsed >= 12 and (ep.requests or any("invalid" in d for d in recent)):
            return "pending"
        if any(n == ep.room.goal for d in ep.decisions[self.last:] for _, n in d.get("revealed", [])):
            return "goal_revealed"
        return ""

    def view(self, ep, reason):
        book = ep.book
        public = {v:f"P{i}" for i,v in enumerate(ep.room.public)}
        refs = [r for r in book.facts if not book.withdrawn(r)]
        lines = [f"Goal device {ep.room.goal}. Trigger {reason}. Remaining steps/calls/plans "
                 f"{ep.cfg['max_steps']-len(book.events)}/{ep.cfg['max_calls']-len(ep.calls)}/"
                 f"{ep.cfg['max_reviews']-len(self.history)}", self.briefing()]
        lines.extend(f"{r} blocked: {msg}" for r,msg in self.reports.items())
        lines.extend(f"{senders} need {owner}/{node}.{port}" for (owner,node,port),senders in ep.requests.items())
        if self.follow:
            lines.append("Assign only numbered operations. '-' is context only. Resolve blocked work via its supplier. Change rejected inputs.")
            for task in self.tasks.values():
                if task.status == "failed":
                    event = book.events[int(task.event[1:])-1]
                    lines.append(f"Rejected {task.node} {event['refs']} {compact(event['error'], 110)}")
        devices = {}
        for role in ROLES:
            for node in sorted(ep.room.visible[role]):
                states = tasks_for(book, node, refs, ep.since[role][node])
                state = "/".join(t.state for t in states)
                op = assignable_op(ep, node, states, refs) if self.follow else ""
                number = "-"
                if op or not self.follow:
                    number = len(devices)+1
                    devices[number] = (node, op)
                if op:
                    state = f"{op} {state}"
                info = book.interfaces.get(node, ep.room.visible[role][node])
                lines.append(f"{role} {number} {state} " + compact(interface_line(node, info, public), 180))
        for e in book.events[-6:]:
            lines.append(f"{e['id']} {e['node']} {e['refs']} " + compact(e["error"] or e["published"], 100))
        space = 6700 - sum(len(line)+1 for line in lines)
        for ref in reversed(refs):
            line = fact_line(book, ref)
            if len(line) < space:
                lines.append(line)
                space -= len(line)+1
        return chat(LEADER, lines), devices

    def plan(self, ep):
        reason = self.reason(ep)
        if not reason:
            return
        messages, devices = self.view(ep, reason)
        if self.follow and not devices:
            return
        result = ep.expert.generate(messages, ep.cfg["max_output"])
        result.update(role="leader", review=False)
        ep.calls.append(result)
        self.last = len(ep.decisions)
        entry = dict(call=len(ep.calls), after=len(ep.book.events), trigger=reason)
        self.history.append(entry)
        try:
            goal, first, tasks = decode(result["raw"], devices, ep)
        except ValueError as exc:
            result["error"] = str(exc)
            return
        self.goal, self.tasks = goal, tasks
        self.reports.clear()
        entry.update(goal=goal, first=first, tasks=tasks)
        ep.waiting.difference_update(tasks)
        ep.priority, ep.bonus = first, False

    def observe(self, ep, role, action, d):
        assignment = self.assignment(role)
        if action and (action.action == "wait" or assignment):
            msg = json.loads(ep.calls[-1]["raw"]).get("reason", "waiting" if action.action == "wait" else "")
            if action.action == "wait" or msg:
                self.reports[role] = compact(msg, 120)
        if "event" not in d:
            return
        e = ep.book.events[-1]
        task = self.tasks.get(role)
        if not assignment or (e["node"], e["op"]) == (assignment.node, assignment.op):
            self.reports.pop(role, None)
        if task and (e["node"], e["op"]) == (task.node, task.op):
            task.status = "failed" if e["error"] else "executed"
            task.event = e["id"]
        for t in self.tasks.values():
            if t.status == "executed" and any(ep.book.withdrawn(r) for r in
                    ep.book.events[int(t.event[1:])-1]["published"]):
                t.status = "withdrawn"

    def trace(self):
        return [dict(p, tasks={r: asdict(t) for r,t in p.get("tasks", {}).items()}) for p in self.history]
