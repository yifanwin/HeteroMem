"""Persistent team objectives for the V5 arms of the autonomous room runner."""
from dataclasses import asdict
import json

from .assignments import Task, assignments, required_options
from .environment import ROLES
from .v3.context import answer_candidate, compact, interface_line
from .v3.dependencies import goal_support
from .v4.context import chat, fact_line
from .v4.tasks import Task as Mode, tasks_for

LEADERS = ("small", "mixed", "large")
GROUPS = ("independent", *LEADERS, "expert")

LEADER = """Lead A/B/C to escape using public observations. Return one short JSON object.
Use "goal" (short text) and "assign" (an ordered array of objects). Each object needs an integer "pick" from the CURRENT menu. A pick uniquely identifies its station. Use at most one pick per station. Put the most urgent pick first. Numbers change. Optional "hint" gives purpose. Workers choose actions.
Omit "must" unless a specific input is necessary. If needed, map port names to single Evidence IDs from that pick's brackets. Candidates fit the port but may be wrong. Never bind a port without candidates. Avoid previously failed combinations. Optional "reveal" on use_item requires discovering that device.
One invalid field rejects the entire update. Assign or review at least one task."""

REVIEW = """Keep unmentioned tasks. Optional "review" maps up to three listed task IDs to [decision, citation, short reason]. Use the exact citation shown. Accept for planning only, test with downstream instructions, or revise to cancel. Use lowercase decisions. To replace unfinished work, revise it or accept its delivery first. Verified and accepted tasks may be replaced directly."""


class Leader:
    def __init__(self):
        self.goal = ""
        self.tasks: dict[str, Task] = {}
        self.history = []
        self.count = 0
        self.last = 0
        self.reports = {}
        self.rejection = ""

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
        elapsed = len(ep.decisions) - self.last
        if ep.selective:
            if elapsed < 6:
                return ""
            # Let discovery and confirmed progress proceed without a new team plan.
            failures = 0
            for d in ep.decisions[-6:]:
                if "event" not in d:
                    failures += "invalid" in d
                    continue
                event = ep.book.events[d["after"]]
                if d.get("revealed") or "confirmed" in event["changes"].values():
                    return ""
                if event["op"] == "investigate" and not event["error"] and not d.get("repeated"):
                    return ""
                failures += bool(event["error"] or d.get("repeated"))
            if failures >= 2:
                return "stalled"
            return "pending" if elapsed >= 12 else ""
        if not self.history:
            return "initial" if len(ep.book.interfaces) >= 6 or len(ep.decisions) >= 10 else ""
        if elapsed < 6:
            return ""
        # Release the last two slots as either resource runs down.
        used = len(self.history)
        if used >= 2:
            steps, calls = (20, 30) if used == 2 else (40, 60)
            if len(ep.book.events) < steps and len(ep.calls) < calls:
                return ""
        if self.tasks and all(t.delivery for t in self.tasks.values()) and any(
                t.status in ("delivered", "verified") and int(t.event[1:]) > self.history[-1]["after"]
                for t in self.tasks.values()):
            return "stage"
        if self.reports or any(t.status in ("mismatch", "withdrawn", "delivered") or
                               (t.status == "failed" and len(t.attempts) >= 2) for t in self.tasks.values()):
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
                 f"{ep.cfg['max_reviews']-len(self.history)}"]
        if ep.selective:
            lines.append("Unblock one station. Prefer one pick for a missing upstream output. "
                         "Keep working assignments. Review an unfinished task before replacing it.")
        if self.rejection:
            lines.append(f"Previous update rejected, nothing applied: {self.rejection}")
        if self.tasks:
            lines.extend([self.briefing(), REVIEW, "Active task ID | allowed decisions | citation"])
            for task in self.tasks.values():
                actions = "accept/test/revise" if task.reviewable else "revise"
                lines.append(f"{task.id} | {actions} | {task.delivery or task.event or '-'}")
        else:
            lines.append('No active tasks. Omit "review". Only assign from the current menu.')
        lines.extend(f"{r} blocked: {msg}" for r,msg in self.reports.items())
        lines.extend(f"{senders} need {owner}/{node}.{port}" for (owner,node,port),senders in ep.requests.items())
        for task in self.tasks.values():
            for eid in task.attempts[-2:]:
                e = book.events[int(eid[1:])-1]
                lines.append(f"{task.id} {eid} {e['refs']} " + compact(e["error"] or e["published"], 90))
            if task.uses:
                lines.append(f"{task.id} downstream " + compact(task.uses, 145))
            if task.withdrawn:
                lines.append(f"{task.id} withdrawn {task.withdrawn[-2:]}")
            if task.revealed:
                lines.append(f"{task.id} revealed {task.revealed}")
        choices = {}
        menu_lines = {}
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
                        menu_lines[number] = len(lines)
                        lines.append(f"{role} pick={number} {mode.op}({','.join(mode.inputs)}) -> {output or 'success'}")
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
        for number, (_, mode, _) in choices.items():
            if not mode.inputs:
                continue
            for key, ids in required_options(mode, book, shown).items():
                confirmed = book.accepted.get((mode.node, key))
                ids.sort(key=lambda r: (r != confirmed, book.facts[r].role == "*"))
                lines[menu_lines[number]] += f" {key}[{','.join(ids[:3])}]"
        return chat(LEADER, lines), choices, shown

    def update(self, data, choices, refs, ep, entry):
        if not isinstance(data, dict):
            raise ValueError("Expected a plan.")
        goal = data.get("goal", self.goal)
        reviews = data.get("review", {})
        if not isinstance(goal, str) or not goal.strip() or not isinstance(reviews, dict) or len(reviews) > 3:
            raise ValueError("Expected a goal and at most three reviews.")
        tasks = assignments(data.get("assign", []), choices, ep.book, refs, self.count)
        current = {t.id: t for t in self.tasks.values()}
        if not (tasks or reviews):
            raise ValueError("Empty update. Assign or review a listed task.")
        if not reviews.keys() <= current.keys():
            raise ValueError(f"Unknown review IDs: {sorted(reviews.keys() - current.keys())}.")
        for tid, row in reviews.items():
            current[tid].check_review(row, ep.book)
        retained = {}
        for role, old in self.tasks.items():
            action = reviews.get(old.id, [""])[0]
            if action == "revise":
                continue
            if role not in tasks:
                retained[role] = old
            elif old.status not in ("accepted", "verified") and action != "accept":
                raise ValueError(f"Review {old.id} before replacement.")
        first = data.get("first", next(iter(tasks), ""))
        if not isinstance(first, str) or ((tasks or first) and first not in (retained | tasks)):
            raise ValueError("First station needs an active assignment.")

        # Apply only after the whole update is valid, including the requested priority.
        for tid, row in reviews.items():
            current[tid].review(row)
        self.tasks = retained | tasks
        self.goal = compact(goal, 130)
        self.count += len(tasks)
        self.reports = {r: msg for r, msg in self.reports.items() if r in retained}
        entry.update(goal=self.goal, first=first, tasks=tasks, review=reviews,
                     active={r:t.id for r,t in self.tasks.items()})
        ep.waiting.difference_update(tasks)
        if first:
            ep.priority, ep.bonus = first, False

    def plan(self, ep):
        reason = self.reason(ep)
        if not reason:
            return
        messages, choices, refs = self.view(ep, reason)
        if not choices and not any(t.reviewable for t in self.tasks.values()):
            return
        result = ep.expert.generate(messages, ep.cfg["max_output"])
        result.update(role="leader", review=False)
        ep.calls.append(result)
        self.last = len(ep.decisions)
        entry = dict(call=len(ep.calls), after=len(ep.book.events), trigger=reason)
        self.history.append(entry)
        try:
            self.update(json.loads(result["raw"]), choices, refs, ep, entry)
            self.rejection = ""
        except ValueError as exc:
            result["error"] = str(exc)
            self.rejection = compact(exc, 160)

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
            for plan in self.history:
                for owner, t in plan.get("tasks", {}).items():
                    before = t.status
                    t.follow_evidence(ep.book, e)
                    if t.status == "withdrawn" and before != "withdrawn":
                        d.setdefault("withdrawn_tasks", []).append(t.id)
                        self.reports[owner] = f"{t.id} lost support at {e['id']}, recheck {t.node}"
                    if t.delivery and any(e["changes"].get(k) == "conflicted"
                                          for k in ep.book.lineage.get(t.delivery, [])):
                        self.reports[owner] = f"{t.id} conflicting inputs at {e['id']}"

    def trace(self):
        return [dict(p, tasks={r: asdict(t) for r,t in p.get("tasks", {}).items()}) for p in self.history]
