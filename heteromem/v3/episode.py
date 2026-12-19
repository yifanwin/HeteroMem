"""One V3 episode. Each action comes from the regional model, including after review."""
from dataclasses import asdict
import json

from ..environment import ROLES
from ..memory import Notebook
from ..setup_bench import REV
from .context import answer_candidate, candidate_hints, suggest_arguments, view
from .dependencies import goal_support, guidance, missing_outputs
from .protocol import Action, check, parse
from .recovery import alternatives, cycle, parse_plan, team_view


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
        self.recover = cfg.get("variant") in ("a", "c", "d", "v32", "v33")
        self.diverted = set()
        self.restarted = False
        self.team_reviewed = False
        self.redirect = {}
        self.verbose = verbose

    def next_role(self):
        if self.priority:
            role, self.priority = self.priority, ""
            return role
        start = (ROLES.index(self.previous)+1) % len(ROLES)
        return next((r for r in ROLES[start:]+ROLES[:start]
                     if self.room.visible[r] and r not in self.waiting), None)

    def retry_elsewhere(self, role, refs, reason):
        nodes = alternatives(self.room, self.book, role, refs)
        if not nodes:
            return False
        self.waiting.discard(role)
        self.redirect[role] = (reason + ". Work on a different local task or untried inputs now. "
                               "Do not repeat a pending request. Options: " + ", ".join(nodes))
        return True

    def restart(self):
        if not self.recover or self.restarted:
            return
        self.restarted = True
        reason = "Circular requests" if cycle(self.requests) else "Team stalled"
        for r in ROLES:
            last = next((d for d in reversed(self.decisions) if d["role"] == r), None)
            if last:
                self.retry_elsewhere(r, last["retrieved"], reason)
        if not self.redirect and self.cfg.get("variant") == "d" and self.requests:
            self.waiting.discard(next(iter(self.requests))[0])

    def call(self, role, *, expert=False, focus="", advice=""):
        cfg = self.cfg
        remaining = (cfg["max_steps"]-len(self.book.events), cfg["max_calls"]-len(self.calls),
                     cfg["max_reviews"]-len(self.reviewed))
        inbox = [f"Request from {sender}: obtain {node}.{port}"
                 for (owner,node,port),sender in self.requests.items() if owner == role]
        if self.recover:
            inbox.extend(f"Pending at {owner}: {node}.{port}. Continue other tasks."
                         for (owner,node,port),senders in self.requests.items() if role in senders)
        correction = self.corrections.get(role, "")
        prompt, refs = view(self.room, self.book, role, self.seed, cfg, self.group == "recent",
                            remaining, inbox=inbox, correction=correction,
                            expert=expert, focus=focus, advice=advice,
                            recovery="" if expert else self.redirect.get(role, ""),
                            can_review=(not advice and remaining[2] > 0 and self.group != "periodic"
                                        and not correction.startswith("Review unavailable")))
        candidates = {}
        notes = []
        if cfg.get("variant") in ("v32", "v33") and not expert:
            local = self.room.visible[role]
            planning = cfg["variant"] == "v33"
            needs = missing_outputs(self.book, refs, self.requests) if planning else None
            candidates = candidate_hints(self.book, local, refs, cfg, self.seed, needs)
            prompt = suggest_arguments(prompt, candidates)
            if planning:
                detail = guidance(self.book, local, candidates, needs)
                if detail:
                    notes.append(detail)
            goal = self.room.goal
            if cfg.get("answer_hint") and goal in local:
                ref = answer_candidate(self.book, goal, refs)
                if ref and planning:
                    supported, reason = goal_support(self.book, ref, refs)
                    notes.append(reason if supported else reason + ". Source unverified. Obtain better evidence before submitting.")
                    if not supported:
                        ref = None
                if ref:
                    args = {"answer": ref}
                    candidates.setdefault(goal, []).append(args)
                    submit = dict(action="submit_answer", node_id=goal, arguments=args)
                    notes.append("Your goal device produced a string. If it solves the goal, submit it now. "
                                 "Suggested action: " + json.dumps(submit, separators=(",", ":")))
            if notes:
                prompt += "\n" + "\n".join(notes)
        policy = self.expert if expert else self.actor
        result = policy.generate(prompt, cfg["max_output"])
        result.update(role="expert" if expert else role, review=expert, retrieved=refs)
        if candidates:
            result["candidates"] = candidates
        if cfg.get("variant") == "v33" and notes:
            result["guidance"] = notes
        self.calls.append(result)
        try:
            action = parse(result["raw"])
            check(action, role, self.room, self.book, refs)
            if self.recover and action.action in ("investigate", "tool_call", "use_item", "submit_answer"):
                args = self.book.expand(action.node_id, action.arguments)
                previous = next((e for e in reversed(self.book.events) if e["node"] == action.node_id
                                 and e["op"] == action.action and e["args"] == args), None)
                if previous and not previous["result"].get("investigate_hints"):
                    raise ValueError(f"{action.node_id}: already executed at {previous['id']}. Change inputs or task.")
            if action.action == "request_expert" and (expert or advice):
                raise ValueError("A review cannot request another review.")
        except ValueError as exc:
            result["error"] = str(exc)[:160]
            return None
        result["action"] = asdict(action)
        return action

    def replan(self, d, reason):
        cfg = self.cfg
        prompt, refs, targets = team_view(self.room, self.book, self.requests,
                                         cfg["recent"] if self.group == "recent" else 0, reason)
        result = self.expert.generate(prompt, cfg["max_output"])
        result.update(role="expert", review=True, retrieved=refs)
        self.calls.append(result)
        self.reviewed.append(("team", len(self.calls)))
        self.team_reviewed = True
        d.update(trigger=reason, review=True, expert_call=len(self.calls), team_review=True)
        try:
            plan = parse_plan(result["raw"], targets)
        except ValueError as exc:
            result["error"] = str(exc)
            advice = "No valid plan. Choose independently."
        else:
            result["action"] = plan
            d["proposer"] = d["role"]
            d["role"] = plan["target_agent"]
            self.waiting.discard(d["role"])
            advice = json.dumps(plan) + " Choose your own local action, never output replan."
        final = self.call(d["role"], advice=advice)
        d.update(final_call=len(self.calls), retrieved=self.calls[-1]["retrieved"])
        return final

    def review(self, proposal: Action | None, d):
        node = d["node"]
        if (self.cfg.get("variant") == "d" and self.group != "periodic" and not self.team_reviewed
                and len(self.reviewed) < self.cfg["max_reviews"] and len(self.calls)+2 <= self.cfg["max_calls"]):
            if d.get("restart"):
                return self.replan(d, "deadlock")
            if cycle(self.requests) and (not proposal or proposal.action in ("wait", "request_evidence")):
                return self.replan(d, "cycle")
            if not proposal and any(isinstance(a, str) for a in self.idle[d["role"]]):
                return self.replan(d, "repeated_invalid")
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
        self.redirect.pop(role, None)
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
            fresh = key not in self.requests
            if fresh or (self.recover and role not in self.requests[key]):
                self.requests[key] = self.requests.get(key, "") + role
            if fresh and not self.restarted:
                self.waiting.discard(target)
                self.priority = target
            if self.recover and not self.restarted:
                d["cycle"] = cycle(self.requests)
                if self.retry_elsewhere(role, d["retrieved"], "Request queued"):
                    d["divert"] = "request"
        else:
            args = self.book.expand(node, action.arguments)
            result = self.room.act(role, node, op, args)
            event = self.book.record(role, node, op, action.arguments, args, result)
            d["event"] = event["id"]
            for ref in event["published"]:
                if self.recover and self.book.withdrawn(ref):
                    continue
                self.requests.pop((role,node,self.book.facts[ref].port), None)
            if not any(e["node"] == node and e["op"] == op and e["args"] == args
                       and e["result"] == result for e in self.book.events[:-1]):
                self.waiting.clear()
                self.diverted.clear()
                self.redirect.clear()
                self.restarted = self.team_reviewed = False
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
            restart = role is None
            if restart:
                self.restart()
                role = self.next_role()
            if role is None:
                return "blocked"
            self.previous = role
            proposal = self.call(role)
            d = dict(after=len(self.book.events), role=role, actor_call=len(self.calls),
                     node=proposal.node_id if proposal else "", retrieved=self.calls[-1]["retrieved"],
                     review=False, trigger="", suppressed="")
            self.decisions.append(d)
            if restart:
                d["restart"] = True
            if role in self.redirect:
                d["recovery"] = self.redirect[role]
            action = self.review(proposal, d)
            self.previous = role = d["role"]
            self.apply(role, action, d)
            # Repeating a rejected proposal or an unchanged result is an idle turn.
            if d.get("repeated") or "event" not in d:
                attempt = d.get("chosen", self.calls[-1]["raw"])
                if attempt in self.idle[role]:
                    self.waiting.add(role)
                    d["idle"] = True
                if self.recover and ("idle" in d or "invalid" in d or role in self.waiting):
                    if role in self.diverted or self.restarted:
                        self.waiting.add(role)
                        self.redirect.pop(role, None)
                    elif self.retry_elsewhere(role, d["retrieved"], "No progress"):
                        d["divert"] = "retry"
                        self.diverted.add(role)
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
