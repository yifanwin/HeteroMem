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
    reveal: str = ""
    uses: dict[str, dict[str, str]] = field(default_factory=dict)
    withdrawn: list[str] = field(default_factory=list)
    decision: str = ""

    def matches(self, args):
        return args.keys() == set(self.inputs) and self.must.items() <= args.items()

    def describe(self):
        target = f"{self.op} {self.node}({','.join(self.inputs)})"
        if self.output:
            target += " -> " + self.output
        if self.must:
            target += f" must={self.must}"
        if self.reveal:
            target += " reveal=" + self.reveal
        return f"{self.id} {target} {self.delivery or self.event or '-'} {self.decision or self.objective}"

    def outcome(self, event):
        if event["error"] or not event["result"].get("ok", True):
            return "failed"
        if not self.matches(event["refs"]):
            return "mismatch"
        if self.op == "submit_answer" and not event["result"].get("is_win"):
            return "failed"
        if self.output and f"{event['id']}.{self.output}" not in event["published"]:
            return "mismatch"
        if self.op == "tool_call":
            confirmed = all(event["changes"].get(f"{event['id']}.{k}") == "confirmed" for k in self.inputs)
            if not confirmed:
                return "delivered"
        return "verified"

    def record(self, event, revealed):
        self.attempts.append(event["id"])
        self.deviations = 0
        if self.delivery:
            return
        self.event = event["id"]
        self.status = self.outcome(event)
        if self.status == "verified" and self.reveal and not any(n == self.reveal for _, n in revealed):
            self.status = "mismatch"
        if self.status in ("verified", "delivered"):
            self.delivery = self.event + ("." + self.output if self.output else "")
        self.revealed = revealed

    def follow_evidence(self, book, event):
        """Only native feedback can confirm a use or invalidate a lineage."""
        for port, ref in event["refs"].items():
            eid, _, field_name = ref.partition(".")
            if field_name == self.output and (ref == self.delivery or eid in self.attempts):
                key = f"{event['id']}.{port}"
                self.uses.setdefault(ref, {})[key] = event["changes"].get(key, "used")
        if self.status in ("withdrawn", "revised"):
            return
        inputs = self.must
        if self.delivery:
            inputs = book.events[int(self.event[1:])-1]["refs"]
        if book.withdrawn(self.delivery) or any(book.blocked(self.node, k, r) for k, r in inputs.items()):
            if self.delivery:
                self.withdrawn.append(self.delivery)
            self.status, self.delivery, self.decision = "withdrawn", "", ""

    def check_review(self, row, book):
        if not isinstance(row, list) or len(row) != 3 or not all(isinstance(v, str) for v in row):
            raise ValueError("Expected [decision, evidence, reason].")
        action, ref, reason = row
        if not reason.strip() or action not in ("accept", "test", "revise"):
            raise ValueError("Invalid review or missing reason.")
        if action == "revise":
            if ref not in (self.delivery or self.event or "-", self.event or "-", *self.withdrawn):
                raise ValueError("Revise the recorded event or delivery.")
            return
        if not self.reviewable:
            raise ValueError("Only unverified deliveries can be reviewed.")
        eid = ref.split(".")[0]
        if eid != self.event and eid not in self.attempts:
            raise ValueError("Unrelated event.")
        event = book.events[int(eid[1:])-1]
        if (ref not in (eid, f"{eid}.{self.output}") or self.outcome(event) != "delivered"
                or book.withdrawn(f"{eid}.{self.output}")
                or any(book.blocked(self.node, k, r) for k,r in event["refs"].items())):
            raise ValueError("Invalid delivery.")

    @property
    def reviewable(self):
        return self.status in ("delivered", "test") and bool(self.delivery)

    def review(self, row):
        action, ref, reason = row
        self.decision = compact(reason, 100)
        if action == "revise":
            self.status = "revised"
        else:
            self.event = ref.split(".")[0]
            self.delivery = self.event + ("." + self.output if self.output else "")
            self.status = "accepted" if action == "accept" else "test"


def required_options(mode, book, refs):
    """Use the same visible references for the leader menu and validation."""
    if mode.op == "submit_answer":
        return {"answer": [r for r in refs if book.facts[r].node == mode.node
                           and isinstance(book.facts[r].value, str)]}
    options = port_options(mode.node, book.interfaces.get(mode.node, {}), book, refs)
    return {key: options[key] for key in mode.inputs}


def assignments(rows, choices, book, refs, offset):
    if isinstance(rows, list):
        entries = ((None, row) for row in rows)
    elif isinstance(rows, dict):
        entries = rows.items()
    else:
        raise ValueError("Expected a list of assignments.")
    tasks = {}
    for role, row in entries:
        pick = row.get("pick") if isinstance(row, dict) else None
        if type(pick) is not int or pick not in choices:
            raise ValueError("Unknown operation.")
        owner, mode, output = choices[pick]
        if role is None:
            role = owner
        if role in tasks:
            raise ValueError(f"Choose just one operation for {role}.")
        hint, must = row.get("hint", ""), row.get("must", {})
        if owner != role:
            raise ValueError(f"Pick {pick} belonged to {owner}, not {role}. Recheck current numbers.")
        if not isinstance(hint, str) or not isinstance(must, dict):
            raise ValueError("Use a string hint and a port-to-ID object for must.")
        if must:
            options = required_options(mode, book, refs)
            for key, ref in must.items():
                if key not in options or ref not in options[key]:
                    raise ValueError(f"Invalid must for {role}/{mode.node}: {key}={ref}. "
                                     "Use current port candidates or omit must.")
        task = Task(f"T{offset+len(tasks)+1}", mode.node, mode.op, list(mode.inputs),
                    output, must, compact(hint, 100))
        if "reveal" in row:
            if mode.op != "use_item" or not isinstance(row["reveal"], str):
                raise ValueError("Only use_item can require discovery.")
            task.reveal = row["reveal"]
        if must and must.keys() == set(mode.inputs):
            args = book.expand(mode.node, must)
            for e in reversed(book.events):
                if (e["node"], e["op"], e["args"]) != (mode.node, mode.op, args):
                    continue
                if task.outcome(e) not in ("verified", "delivered") or any(book.withdrawn(r) for r in e["published"]):
                    raise ValueError("Change previously tried inputs.")
                task.record(e, [])
                task.attempts.clear()  # Reused delivery, no new worker attempt.
                break
        tasks[role] = task
    return tasks
