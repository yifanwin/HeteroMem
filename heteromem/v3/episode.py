"""One V3 episode. Each action comes from the regional model, including after review."""
from dataclasses import asdict
import json

from ..environment import ROLES
from ..memory import Notebook
from ..setup_bench import REV
from .context import view
from .protocol import Action, check, parse


class Episode:
    def __init__(self, room, cfg, group, policies, seed, verbose=False):
        self.room, self.cfg, self.group, self.seed = room, cfg, group, seed
        self.actor = policies["large" if group == "large" else "small"]
        self.expert = policies["small" if group == "small" else "large"]
        self.book = Notebook(room.public)
        self.initial = {r: dict(v) for r,v in room.visible.items()}
        self.calls, self.decisions = [], []
        self.previous, self.priority = "C", ""
        self.waiting, self.reviewed = set(), []
        self.requests, self.corrections = {}, {}
        self.idle = {role: [] for role in ROLES}
        self.verbose = verbose

    def next_role(self):
        if self.priority:
            role, self.priority = self.priority, ""
            return role
        start = (ROLES.index(self.previous)+1) % len(ROLES)
        return next((r for r in ROLES[start:]+ROLES[:start]
                     if self.room.visible[r] and r not in self.waiting), None)

    def call(self, role, *, expert=False, focus="", advice=""):
        cfg = self.cfg
        remaining = (cfg["max_steps"]-len(self.book.events), cfg["max_calls"]-len(self.calls),
                     cfg["max_reviews"]-len(self.reviewed))
        inbox = [f"Request from {sender}: obtain {node}.{port}"
                 for (owner,node,port),sender in self.requests.items() if owner == role]
        correction = self.corrections.get(role, "")
        prompt, refs = view(self.room, self.book, role, self.seed, cfg, self.group == "recent",
                            remaining, inbox=inbox, correction=correction,
                            expert=expert, focus=focus, advice=advice,
                            can_review=(not advice and remaining[2] > 0 and self.group != "periodic"
                                        and not correction.startswith("Review unavailable")))
        policy = self.expert if expert else self.actor
        result = policy.generate(prompt, cfg["max_output"])
        result.update(role="expert" if expert else role, review=expert, retrieved=refs)
        self.calls.append(result)
        try:
            action = parse(result["raw"])
            check(action, role, self.room, self.book, refs)
            if action.action == "request_expert" and (expert or advice):
                raise ValueError("A review cannot request another review.")
        except ValueError as exc:
            result["error"] = str(exc)[:160]
            return None
        result["action"] = asdict(action)
        return action

    def review(self, proposal: Action | None, d):
        node = d["node"]
        failures = {tuple(sorted(e["args"].items())) for e in self.book.events
                    if e["node"] == node and e["error"] and e["args"]}
        conflict = any(h.node == node and h.state == "conflicted" for h in self.book.notes.values())
        if self.group == "periodic":
            reason = "periodic" if len(self.decisions) % self.cfg["period"] == 0 else ""
            if not reason and proposal and proposal.action == "request_expert":
                d.update(trigger="request", suppressed="off_schedule")
        elif proposal is None:
            return None
        elif proposal.action == "request_expert":
            reason = "request"
        elif proposal.action in ("request_evidence", "wait"):
            reason = ""
        elif conflict:
            reason = "conflict"
        elif len(failures) >= 2:
            reason = "two_failures"
        else:
            reason = ""
        if not reason:
            return proposal
        d["trigger"] = reason
        role = d["role"]
        # Reviewers see the local question, never the proposed answer, vote or rationale.
        focus = "" if reason == "periodic" else node
        evidence = {(f.node,f.port,f.value) for f in self.book.facts.values() if f.ref in d["retrieved"]}
        key = (role, focus, evidence, failures, frozenset(self.book.interfaces))
        if len(self.reviewed) >= self.cfg["max_reviews"] or len(self.calls)+2 > self.cfg["max_calls"]:
            d["suppressed"] = "budget"
        elif reason != "periodic" and key in self.reviewed:
            d["suppressed"] = "unchanged"
        else:
            self.reviewed.append(key)
            recommendation = self.call(role, expert=True, focus=focus)
            d.update(review=True, expert_call=len(self.calls))
            if recommendation:
                advice = json.dumps({k:v for k,v in asdict(recommendation).items() if v})
            else:
                advice = "No valid suggestion. Choose independently."
            final = self.call(role, advice=advice)
            d.update(final_call=len(self.calls), retrieved=self.calls[-1]["retrieved"])
            return final
        return proposal

    def apply(self, role, action, d):
        self.corrections.pop(role, None)
        if action is None:
            issue = self.calls[-1]["error"]
            d["invalid"] = issue
            self.corrections[role] = "Rejected. " + issue + ". Correct it or choose another action."
            return
        d["chosen"] = asdict(action)
        op, node = action.action, action.node_id
        if op == "wait":
            self.waiting.add(role)
        elif op == "request_expert":
            self.corrections[role] = "Review unavailable. Choose a local action, request evidence or wait."
        elif op == "request_evidence":
            target = action.target_agent
            key = (target,node,action.needed_field)
            available = [ref for ref in d["retrieved"] if self.book.facts[ref].node == node
                         and self.book.facts[ref].port == action.needed_field
                         and not self.book.withdrawn(ref)]
            if available:
                d["reply"] = available
                self.corrections[role] = f"Request fulfilled: {node}.{action.needed_field} already in Evidence. Use " + ", ".join(available[:3])
                return
            self.waiting.add(role)
            if key not in self.requests:
                self.requests[key] = role
                self.waiting.discard(target)
                self.priority = target
        else:
            args = self.book.expand(node, action.arguments)
            result = self.room.act(role, node, op, args)
            event = self.book.record(role, node, op, action.arguments, args, result)
            d["event"] = event["id"]
            for ref in event["published"]:
                self.requests.pop((role,node,self.book.facts[ref].port), None)
            if not any(e["node"] == node and e["op"] == op and e["args"] == args
                       and e["result"] == result for e in self.book.events[:-1]):
                self.waiting.clear()
                for attempts in self.idle.values():
                    attempts.clear()
            else:
                d["repeated"] = True
                self.corrections[role] = f"{node}: identical result. Try something different or wait."
            if event["error"]:
                self.corrections[role] = f"{node}: {event['error'][:120]}"

    def play(self):
        while len(self.book.events) < self.cfg["max_steps"]:
            if len(self.calls) >= self.cfg["max_calls"]:
                return "call_limit"
            role = self.next_role()
            if role is None:
                return "blocked"
            self.previous = role
            proposal = self.call(role)
            d = dict(after=len(self.book.events), role=role, actor_call=len(self.calls),
                     node=proposal.node_id if proposal else "", retrieved=self.calls[-1]["retrieved"],
                     review=False, trigger="", suppressed="")
            self.decisions.append(d)
            action = self.review(proposal, d)
            self.apply(role, action, d)
            # Repeating a rejected proposal or an unchanged result is an idle turn.
            if d.get("repeated") or "event" not in d:
                attempt = d.get("chosen", self.calls[-1]["raw"])
                if attempt in self.idle[role]:
                    self.waiting.add(role)
                    d["idle"] = True
                self.idle[role].append(attempt)
            if self.verbose:
                print(f"calls={len(self.calls)} steps={len(self.book.events)} {role}",
                      action.action if action else "invalid", action.node_id if action else d["invalid"],
                      d["trigger"], d["suppressed"], flush=True)
            if d.get("event") and self.book.events[-1]["result"].get("is_win"):
                return "win"
        return "step_limit"

    def trace(self, case, group, seed):
        stop = self.play()
        return dict(case=case, group=group, seed=seed, config=self.cfg, upstream=REV,
                    initial=self.initial, goal=self.room.goal, public=self.room.public,
                    intro=self.room.intro, events=self.book.events, calls=self.calls,
                    decisions=self.decisions, notes={k:asdict(v) for k,v in self.book.notes.items()},
                    stop=stop)
