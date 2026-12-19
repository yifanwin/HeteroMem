"""Local objectives based only on visible modes and published evidence."""
from dataclasses import dataclass, field

from .v3.context import compact
from .v3.protocol import port_options


@dataclass
class Task:
    id: str
    node: str
    op: str
    inputs: list[str]
    output: str
    must: dict[str, str]
    objective: str
    status: str = "pending"
    event: str = ""
    delivery: str = ""
    attempts: list[str] = field(default_factory=list)
    deviations: int = 0
    revealed: list = field(default_factory=list)

    def matches(self, args):
        return args.keys() == set(self.inputs) and self.must.items() <= args.items()

    def describe(self):
        target = f"{self.op} {self.node}({','.join(self.inputs)})"
        if self.output:
            target += " -> " + self.output
        if self.must:
            target += f" must={self.must}"
        return f"{self.id} {target} {self.delivery or self.event} {self.objective}"

    def outcome(self, event):
        if event["error"] or not event["result"].get("ok", True):
            return "failed"
        if not self.matches(event["refs"]):
            return "mismatch"
        if self.op == "submit_answer" and not event["result"].get("is_win"):
            return "failed"
        if self.output and f"{event['id']}.{self.output}" not in event["published"]:
            return "mismatch"
        return "executed"

    def record(self, event, revealed):
        self.attempts.append(event["id"])
        self.deviations = 0
        if self.delivery:
            return
        self.event = event["id"]
        self.status = self.outcome(event)
        if self.status == "executed":
            self.delivery = self.event + ("." + self.output if self.output else "")
            self.revealed = revealed


def assignments(rows, choices, book, refs, offset):
    if not isinstance(rows, dict):
        raise ValueError("Expected assign by station.")
    tasks = {}
    for role, row in rows.items():
        pick = row.get("pick") if isinstance(row, dict) else None
        if type(pick) is not int or pick not in choices:
            raise ValueError("Unknown operation.")
        owner, mode, output = choices[pick]
        hint, must = row.get("hint", ""), row.get("must", {})
        if owner != role or not isinstance(hint, str) or not isinstance(must, dict):
            raise ValueError("Invalid station or task.")
        if must:
            options = port_options(mode.node, book.interfaces.get(mode.node, {}), book, refs)
            if mode.op == "submit_answer":
                options = {"answer": [r for r in refs if book.facts[r].node == mode.node
                                      and isinstance(book.facts[r].value, str)]}
            if any(k not in mode.inputs or r not in options[k] for k, r in must.items()):
                raise ValueError("Invalid required reference.")
        task = Task(f"T{offset+len(tasks)+1}", mode.node, mode.op, list(mode.inputs),
                    output, must, compact(hint, 100))
        if must and must.keys() == set(mode.inputs):
            args = book.expand(mode.node, must)
            for e in reversed(book.events):
                if (e["node"], e["op"], e["args"]) != (mode.node, mode.op, args):
                    continue
                if task.outcome(e) != "executed" or any(book.withdrawn(r) for r in e["published"]):
                    raise ValueError("Change previously tried inputs.")
                task.record(e, [])
                task.attempts.clear()  # Reused delivery, no new worker attempt.
                break
        tasks[role] = task
    return tasks
