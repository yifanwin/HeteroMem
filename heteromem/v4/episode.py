"""V4 shares the native executor, budget loop, request queue and stall recovery with V3."""
from dataclasses import asdict

from ..environment import ROLES
from ..v3.context import answer_candidate
from ..v3.episode import Episode as AutonomousEpisode
from ..v3.protocol import parse, port_error
from .communication import Channel, VARIANTS
from .context import actor_view, encode, review_view
from .review import Question, question, recommendation
from .tasks import validate
from .router import route_turn
from . import captain, coordination, frontier, numbered
from ..v5 import LEADERS, Leader


class Episode(AutonomousEpisode):
    def __init__(self, room, cfg, group, policies, seed, verbose=False):
        super().__init__(room, cfg, group, policies, seed, verbose)
        self.recover = True
        self.since = {r:{n:"initial" for n in nodes} for r,nodes in self.initial.items()}
        self.rotation = "C"
        self.bonus = False
        self.request_log = []
        variant = cfg.get("variant")
        self.v5 = variant == "v5"
        self.v6 = variant == "v6"
        self.v72 = variant == "v7.2"
        self.large_calls = 0
        self.station_error = {r: False for r in ROLES}
        self.captain_last = 0
        self.early_review = self.v5 and cfg.get("leader_version") == "v5.9"
        self.focused = self.early_review or (self.v5 and cfg.get("leader_version") == "v5.8")
        self.coordinated = self.focused or (self.v5 and cfg.get("leader_version") == "v5.7")
        self.returned = {}
        self.paired_review = self.coordinated or (self.v5 and cfg.get("leader_version") == "v5.6")
        if self.coordinated and group == "blind":
            self.expert = self.actor
        self.opening = policies.get("opening")
        self.selective = self.paired_review or (self.v5 and cfg.get("leader_version") == "v5.5")
        self.selective = self.selective or self.v6 or self.v72
        self.numbered = self.selective or (self.v5 and cfg.get("leader_version") == "v5.4")
        self.leader = Leader() if self.v5 and not self.paired_review and group in LEADERS else None
        self.channel = Channel(variant, cfg.get("communication_version", 1)) if variant in VARIANTS else None

    def events_in_view(self):
        return self.book.events[-self.cfg["recent"]:] if self.group == "recent" else self.book.events

    def next_role(self):
        if self.leader and not (self.selective and self.priority):
            self.leader.plan(self)
        if self.cfg.get("variant") == "frontier":
            role, self.moves = frontier.schedule(self)
            return role
        # A bonus does not move the ordinary cursor or create another bonus immediately.
        if self.priority and not self.bonus:
            self.bonus = True
            role, self.priority = self.priority, ""
            self.waiting.discard(role)
            return role
        self.bonus = False
        self.previous = self.rotation
        role = super().next_role()
        if role:
            self.rotation = role
        return role

    def call(self, role, *, advice=""):
        if self.numbered:
            view, self.moves = numbered.view(self, role, advice)
        elif self.cfg.get("variant") == "frontier":
            view = frontier.view(self, role, self.moves, advice)
        else:
            view = actor_view(self, role, advice)
        if self.v72:
            if self.group == "mixed":
                use_large, reason = route_turn(
                    self.moves, station_error=self.station_error[role],
                    large_calls=self.large_calls, max_large_calls=self.cfg.get("max_large_calls", 55))
                actor = self.expert if use_large else self.actor
            else:
                use_large = self.group == "large"
                reason = "all_large" if use_large else "all_small"
                actor = self.actor
            limit = self.cfg["remote_max_output" if use_large else "max_output"]
            result = actor.generate(view.messages, limit)
            self.large_calls += int(use_large)
            result.update(routed="large" if use_large else "small", route_reason=reason)
        else:
            actor = self.opening if self.opening and not self.reviewed else self.actor
            result = actor.generate(view.messages, self.cfg["max_output"])
            if actor is self.opening:
                result["shared"] = True
        result.update(role=role, review=False, retrieved=view.refs, candidates=view.candidates,
                      tasks=[dict(asdict(t), inputs=list(t.inputs), outputs=list(t.outputs)) for t in view.tasks], bonus=self.bonus)
        if self.leader:
            result["assignment_ready"] = view.assignment_ready
        if self.channel:
            result["inbox"] = view.inbox
        self.calls.append(result)
        try:
            if self.numbered:
                action = numbered.decode(result["raw"], self.moves, accept_digits=self.selective)
            elif self.cfg.get("variant") == "frontier":
                action = frontier.decode(self, role, result["raw"])
            else:
                action = parse(result["raw"])
            validate(action, role, self.room, self.book, view.refs)
            if (self.v5 or self.v6 or self.v72) and self.group != "expert" and action.action == "request_expert":
                raise ValueError("No local reviewer. Report a blocker using wait.")
            if advice and action.action == "request_expert":
                raise ValueError("Choose a final action after review.")
        except ValueError as exc:
            result["error"] = str(exc)[:160]
            if self.v72:
                self.station_error[role] = True
            return None
        result["action"] = asdict(action)
        return action

    def review(self, proposal, d):
        if self.v72:
            return proposal
        if self.v6:
            return captain.review(self, proposal, d)
        if self.paired_review:
            if self.group == "independent":
                return proposal
            reviewer = coordination if self.coordinated else numbered
            challenge = reviewer.challenge(self, proposal, d)
            if not challenge:
                return proposal
            q, messages = challenge
        elif self.v5 and self.group != "expert":
            return proposal
        elif self.cfg.get("variant") == "frontier":
            focus = frontier.review_view(self, proposal, d)
            if not focus:
                return proposal
            q = Question("competing_inputs", proposal.node_id, focus.refs, (proposal.node_id, tuple(sorted(proposal.arguments))))
        else:
            focus = None
            q = question(self, proposal, d)
        if self.v5 and q and q.reason in ("cycle", "bottleneck"):
            return proposal
        if not q:
            if proposal and proposal.action == "request_expert" and not d["suppressed"]:
                d.update(trigger="request", suppressed="need_evidence_or_alternatives")
            return proposal
        d.update(trigger=q.reason)
        if len(self.reviewed) >= self.cfg["max_reviews"] or len(self.calls)+2 > self.cfg["max_calls"]:
            d["suppressed"] = "budget"
            return proposal
        if self.group != "periodic" and q.key in self.reviewed:
            d["suppressed"] = "unchanged"
            return proposal
        self.reviewed.append(q.key)
        team = q.reason in ("cycle", "bottleneck")
        if not self.paired_review:
            messages = focus.messages if focus else review_view(self, q.node, q.refs, team)
        result = self.expert.generate(messages, self.cfg["max_output"])
        result.update(role="expert", review=True, retrieved=q.refs)
        self.calls.append(result)
        d.update(review=True, expert_call=len(self.calls), team_review=team)
        if self.coordinated:
            advice = self.coordination_advice(result, proposal, d)
        else:
            advice = self.review_advice(result, q, d, team)
            if advice is None:
                d["final_call"] = d["actor_call"]
                return proposal
        final = self.call(d["role"], advice=advice)
        d.update(final_call=len(self.calls), retrieved=self.calls[-1]["retrieved"])
        return final

    def coordination_advice(self, result, proposal, d):
        neutral = "Reconsider your proposal once. Choose a current local action independently."
        if self.group == "blind" or self.cfg.get("hide_advice"):
            result["hidden"] = True
            return neutral
        try:
            item, basis = coordination.recommendation(result["raw"], self.review_options)
        except ValueError as exc:
            result["error"] = str(exc)[:160]
            return neutral
        result.update(action=asdict(item.move), basis=basis)
        if item.role != d["role"]:
            d.update(proposer=d["role"], role=item.role, team_review=True)
            self.waiting.discard(item.role)
            if self.focused:
                d["supply"] = dict(source=item.move.node_id, output=item.output, port=item.port)
                return (f"Station {d['proposer']} needs {item.move.node_id}.{item.output} "
                        f"for {proposal.node_id}.{item.port}. " + basis)
            return f"Station {d['proposer']} needs upstream evidence for {proposal.node_id}. " + basis
        return basis

    def review_advice(self, result, q, d, team):
        try:
            if self.paired_review:
                move, basis = numbered.advice_choice(result["raw"], self.moves, d["review_choices"])
                action = asdict(move)
            else:
                action, basis = recommendation(result["raw"], self, d["role"], q)
        except ValueError as exc:
            result["error"] = str(exc)[:160]
            if self.paired_review:
                return None
            return "Invalid review. Decide independently."
        result.update(action=action, basis=basis)
        if team:
            d["proposer"], d["role"] = d["role"], action["target_agent"]
            self.waiting.discard(d["role"])
        return basis if self.paired_review else "Independent advice (verify and choose your own action): " + encode(action) + " " + basis

    def apply(self, role, action, d):
        self.returned.pop(role, None)
        if self.channel:
            d["inbox"] = self.calls[-1]["inbox"]
            if action:
                self.channel.send(self, role, action, d)
        pending = dict(self.requests)
        super().apply(role, action, d)
        if self.v72:
            event = self.book.events[-1] if d.get("event") else None
            self.station_error[role] = action is None or bool(event and (
                event["error"] or (event["op"] == "submit_answer" and not event["result"].get("is_win"))))
        if action and action.action == "request_expert":
            self.corrections[role] = f"Review unavailable ({d['suppressed']}). Check evidence or switch tasks."
        for key, senders in self.requests.items():
            for sender in senders:
                if sender not in pending.get(key, ""):
                    self.request_log.append(dict(sender=sender, owner=key[0], node=key[1], field=key[2],
                                                 opened=len(self.decisions), fulfilled=None))
        if "event" in d:
            event = self.book.events[-1]
            for req in self.request_log:
                if not req["fulfilled"] and (req["owner"],req["node"],req["field"]) not in self.requests:
                    req["fulfilled"] = event["id"]
            for r in ROLES:
                for n in self.room.visible[r]:
                    if n not in self.since[r]:
                        self.since[r][n] = event["id"]
                        d.setdefault("revealed", []).append([r,n])
                        if not self.priority or n == self.room.goal:
                            self.priority = r
            if event["node"] == self.room.goal and event["published"] and not event["error"]:
                if not self.selective:
                    self.priority = role
                elif answer_candidate(self.book, self.room.goal, event["published"]):
                    # Even a bonus investigation may need one more turn to submit.
                    self.priority, self.bonus = role, False
            if self.coordinated and d.get("team_review") and event["published"] and not event["error"]:
                if self.focused:
                    self.return_evidence(d, event)
                if not self.priority and (not self.focused or "returned" in d):
                    self.priority, self.bonus = d["proposer"], False
        if self.leader:
            self.leader.observe(self, role, action, d)
        if self.channel:
            self.channel.update(self, d)
        if self.priority:
            self.waiting.discard(self.priority)
        if self.bonus:
            self.priority = ""

    def return_evidence(self, d, event):
        supply, node = d["supply"], d["node"]
        ref = f"{event['id']}.{supply['output']}"
        if event["node"] != supply["source"] or ref not in event["published"]:
            return
        info = self.book.interfaces[node]
        ports = info.get("inputs") or info.get("required_inputs", [])
        port = next(p for p in ports if p["name"] == supply["port"])
        if port_error(node, port, ref, self.book, [ref]):
            return
        d["returned"] = ref
        self.returned[d["proposer"]] = (node, supply["port"], ref)

    def trace(self, case, group, seed):
        trace = super().trace(case, group, seed)
        trace["requests"] = self.request_log
        if self.leader:
            trace["plans"] = self.leader.trace()
        if self.channel:
            trace.update(self.channel.trace())
        return trace
