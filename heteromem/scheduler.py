"""Role selection and bounded independent review."""
from .environment import ROLES


def rotate(tasks, previous):
    start = (ROLES.index(previous) + 1) % len(ROLES)
    return max(tasks, key=lambda t: (t.priority, -((ROLES.index(t.role) - start) % len(ROLES))))


class Router:
    def __init__(self, cfg, periodic=False):
        self.cfg = cfg
        self.periodic = periodic
        self.reviewed = set()
        self.decisions = 0
        self.stalled = 0

    def route(self, task, vote, refs, calls, steps=0):
        self.decisions += 1
        gap = sorted(vote["probs"], reverse=True)
        waiting = vote["index"] == len(task.options)
        if self.periodic:
            reason = "periodic" if self.decisions % self.cfg["period"] == 0 else ""
        elif task.failures >= 2:
            reason = "two_failures"
        elif self.stalled >= 4:
            reason = "stalled"
        elif waiting:
            reason = "request"
        elif gap[0] - gap[1] < self.cfg["uncertain_gap"]:
            reason = "close_choices"
        else:
            reason = ""
        key = (task.node, tuple(refs), task.failures)
        skip = ""
        if reason:
            if len(self.reviewed) >= self.cfg["max_reviews"] or calls >= self.cfg["max_calls"]:
                skip = "budget"
            elif (not self.periodic and steps < self.cfg.get("reserve_until", 0)
                  and len(self.reviewed) >= self.cfg["max_reviews"] - self.cfg["reserve_reviews"]):
                skip = "reserved"
            elif key in self.reviewed:
                skip = "unchanged"
            else:
                self.reviewed.add(key)
        return {"trigger": reason, "suppressed": skip, "review": bool(reason and not skip)}
