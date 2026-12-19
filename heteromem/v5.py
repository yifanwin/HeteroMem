"""Persistent team objectives for the V5 arms of the autonomous room runner."""
from dataclasses import asdict
import json

from .assignments import Task, assignments
from .environment import ROLES
from .v3.context import answer_candidate, compact, interface_line
from .v3.dependencies import goal_support
from .v4.context import chat, fact_line
from .v4.tasks import Task as Mode, tasks_for

LEADERS = ("small", "mixed", "large")
GROUPS = ("independent", *LEADERS, "expert")

LEADER = """Lead stations A/B/C to escape using only observed evidence. Identify bottlenecks and diagnose failures. Replace the whole plan. Assign at most one numbered operation per station. Omit idle stations. Each number binds the station, device, exact input mode and requested output. Optional must binds specific ports to IDs from Evidence only. Use hint for uncertain advice and intended use. Workers choose their own actions. Computation alone does not prove inputs correct. Choose first from assigned stations. JSON only, short text:
{"goal":"stage goal","first":"B","assign":{"B":{"pick":5,"must":{"a":"P5"},"hint":"supply terminal"},"C":{"pick":9,"hint":"inspect"}}}"""


class Leader:
    def __init__(self):
        self.goal = ""
        self.tasks: dict[str, Task] = {}
        self.history = []
        self.count = 0
        self.last = 0
        self.reports = {}

    def assignment(self, role):
        task = self.tasks.get(role)
        if task and task.status in ("pending", "failed", "mismatch", "withdrawn"):
            return task

    def briefing(self):
        if not self.tasks:
            return ""
        lines = ["Team plan (hypotheses only): " + self.goal]
        for role, task in self.tasks.items():
            lines.append(f"{role} {task.status} {task.describe()}")
        return "\n".join(lines)

    def reason(self, ep):
        if len(self.history) >= ep.cfg["max_reviews"] or len(ep.calls)+2 > ep.cfg["max_calls"]:
            return ""
        if all(r in ep.waiting or not ep.room.visible[r] for r in ROLES):
            if self.history and self.history[-1]["after"] == len(ep.book.events):
                return ""
            return "blocked" if len(ep.decisions) > self.last else ""
        if not self.history:
            return "initial" if len(ep.book.interfaces) >= 6 or len(ep.decisions) >= 10 else ""
        elapsed = len(ep.decisions) - self.last
        if elapsed < 6:
            return ""
        # Release the last two slots as either resource runs down.
        used = len(self.history)
        if used >= 2:
            steps, calls = (20, 30) if used == 2 else (40, 60)
            if len(ep.book.events) < steps and len(ep.calls) < calls:
                return ""
        if self.tasks and all(t.status == "executed" for t in self.tasks.values()):
            return "stage"
        if self.reports or any(t.status in ("failed", "mismatch", "withdrawn") for t in self.tasks.values()):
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
        for task in self.tasks.values():
            for eid in task.attempts[-2:]:
                e = book.events[int(eid[1:])-1]
                lines.append(f"{task.id} {eid} {e['refs']} " + compact(e["error"] or e["published"], 90))
            if task.revealed:
                lines.append(f"{task.id} revealed {task.revealed}")
        choices = {}
        for role in ROLES:
            for node in sorted(ep.room.visible[role]):
                modes = tasks_for(book, node, refs, ep.since[role][node])
                if node == ep.room.goal:
                    answer = answer_candidate(book, node, refs)
                    if answer and goal_support(book, answer, refs)[0]:
                        modes.append(Mode(node, "submit_answer", "READY", ("answer",)))
                info = book.interfaces.get(node, ep.room.visible[role][node])
                lines.append(f"{role} " + compact(interface_line(node, info, public), 145))
                for mode in modes:
                    if mode.state in ("DONE", "BLOCKED"):
                        continue
                    for output in mode.outputs or ("",):
                        number = len(choices)+1
                        choices[number] = role, mode, output
                        lines.append(f"{role} {number} {mode.op}({','.join(mode.inputs)}) -> {output or 'success'}")
        for e in book.events[-4:]:
            lines.append(f"{e['id']} {e['node']} {e['refs']} " + compact(e["error"] or e["published"], 75))
        lines.append("Evidence:")
        space = 6450 - sum(len(line)+1 for line in lines)
        shown = []
        for ref in sorted(reversed(refs), key=lambda r: book.facts[r].role != "*"):
            line = fact_line(book, ref)
            if len(line) < space:
                shown.append(ref)
                lines.append(line)
                space -= len(line)+1
        return chat(LEADER, lines), choices, shown

    def update(self, data, choices, refs, ep, entry):
        if not isinstance(data, dict) or not isinstance(data.get("goal"), str) or not data["goal"].strip():
            raise ValueError("Expected a shared goal.")
        tasks = assignments(data.get("assign"), choices, ep.book, refs, self.count)
        first = data.get("first")
        if not isinstance(first, str) or first not in tasks:
            raise ValueError("First station needs an active assignment.")
        self.goal, self.tasks = compact(data["goal"], 130), tasks
        self.count += len(tasks)
        self.reports.clear()
        entry.update(goal=self.goal, first=first, tasks=tasks)
        ep.waiting.difference_update(tasks)
        ep.priority, ep.bonus = first, False

    def plan(self, ep):
        reason = self.reason(ep)
        if not reason:
            return
        messages, choices, refs = self.view(ep, reason)
        if not choices:
            return
        result = ep.expert.generate(messages, ep.cfg["max_output"])
        result.update(role="leader", review=False)
        ep.calls.append(result)
        self.last = len(ep.decisions)
        entry = dict(call=len(ep.calls), after=len(ep.book.events), trigger=reason)
        self.history.append(entry)
        try:
            self.update(json.loads(result["raw"]), choices, refs, ep, entry)
        except ValueError as exc:
            result["error"] = str(exc)

    def observe(self, ep, role, action, d):
        task = self.tasks.get(role)
        e = ep.book.events[-1] if "event" in d else None
        if task and e and (e["node"], e["op"]) == (task.node, task.op):
            task.record(e, d.get("revealed", []))
            d["task"] = task.id
            self.reports.pop(role, None)
        elif self.assignment(role):
            d["deviation"] = task.id
            msg = json.loads(ep.calls[-1]["raw"]).get("reason", "") if action and ep.calls else ""
            move = d.get("invalid") or f"{action.action} {action.node_id} {action.needed_field}"
            if d.get("actor_call") and ep.calls[d["actor_call"]-1].get("assignment_ready"):
                task.deviations += 1
            if msg or task.deviations >= 2 or not e:
                self.reports[role] = compact(f"{task.id} {move} {msg}", 120)
        elif action and action.action == "wait":
            self.reports[role] = "waiting"
        if e:
            for t in self.tasks.values():
                if t.delivery and (ep.book.withdrawn(t.delivery) or any(
                        ep.book.blocked(t.node, k, r) for k, r in t.must.items())):
                    t.status, t.delivery = "withdrawn", ""

    def trace(self):
        return [dict(p, tasks={r: asdict(t) for r,t in p.get("tasks", {}).items()}) for p in self.history]
