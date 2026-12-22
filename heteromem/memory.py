"""Append-only observations and a separate, retractable interpretation of inputs."""
from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class Fact:
    ref: str
    node: str
    port: str
    value: str | int
    kind: str
    role: str


@dataclass
class Hypothesis:
    node: str
    port: str
    ref: str
    state: str = "pending"
    dependencies: list[str] = field(default_factory=list)


def feedback(result):
    """Only assign blame when the native response explicitly identifies a port."""
    fb = result.get("parameter_feedback", {})
    error = result.get("error") or result.get("output_values", {}).get("error", "")
    wrong = list(fb.get("incorrect_params", []))
    right = list(fb.get("correct_params", []))
    for label, ports in [("Incorrect", wrong), ("Correct", right)]:
        match = re.search(label + r" parameters: ([\w, ]+)", error)
        if match:
            ports.extend(match[1].split(", "))
    if not error and wrong:
        error = fb["message"]
    return error, wrong, right


class Notebook:
    def __init__(self, public, simple=False):
        self.simple = simple
        self.events = []
        self.facts = {f"P{i}": Fact(f"P{i}", "public", str(i), v, "", "*")
                      for i, v in enumerate(public)}
        self.interfaces = {}
        self.notes: dict[str, Hypothesis] = {}
        self.lineage = {}
        self.denied = set()
        self.accepted = {}
        self.verified_refs: set[str] = set()
        self.rejected_refs: set[str] = set()
        self.failed_answers: set[tuple[str, str]] = set()

    def reject(self, node, port, ref):
        self.denied.add((node, port, self.facts[ref].value))
        # Dependencies always point to earlier records, so one forward pass suffices.
        for h in self.notes.values():
            if (h.node, h.port, self.facts[h.ref].value) in self.denied:
                h.state = "rejected"
            elif any(self.notes[k].state in {"rejected", "review"} for k in h.dependencies):
                h.state = "review"

    def withdrawn(self, ref):
        return any(self.notes[k].state in {"rejected", "review"} for k in self.lineage.get(ref, ()))

    def blocked(self, node, port, ref):
        return (node, port, self.facts[ref].value) in self.denied or self.withdrawn(ref)

    def expand(self, node, refs):
        if any(self.blocked(node, port, ref) for port, ref in refs.items()):
            raise ValueError("Reference has been withdrawn")
        return {port: self.facts[ref].value for port, ref in refs.items()}

    def record(self, role, node, op, refs, args, result):
        eid = f"E{len(self.events) + 1}"
        error, wrong, right = feedback(result)
        event = dict(id=eid, role=role, node=node, op=op, refs=refs, args=args,
                     result=result, error=error, published=[], changes={})
        self.events.append(event)
        if op == "investigate":
            self.interfaces[node] = result.get("details", result)
        if op == "submit_answer":
            if error and "answer" in args:
                self.failed_answers.add((node, str(args["answer"])))
            return event
        before = {k: h.state for k, h in self.notes.items()}
        parents = []
        if not self.simple:
            for port, ref in refs.items():
                key = f"{eid}.{port}"
                parents.append(key)
                confirmed = (port in right or result.get("parameter_feedback", {}).get("status") == "correct"
                             or (not error and (op == "use_item" or node.startswith("terminal_"))))
                note = Hypothesis(node, port, ref, "confirmed" if confirmed else "pending",
                                  self.lineage.get(ref, []))
                self.notes[key] = note
                if port in wrong:
                    self.reject(node, port, ref)
                elif confirmed:
                    self.accepted[node, port] = ref
                elif not error:
                    for other in self.notes.values():
                        if ((other.node, other.port) == (node, port)
                                and other.state in {"pending", "conflicted"}
                                and self.facts[other.ref].value != args[port]):
                            other.state = note.state = "conflicted"
        event["changes"] = {k: h.state for k, h in self.notes.items() if h.state != before.get(k)}
        types = {x["name"]: x["type"] for x in self.interfaces[node].get("outputs", [])}
        values = result.get("output_values", result.get("content")) or {}
        for port, value in values.items():
            if port == "error":
                continue
            ref = f"{eid}.{port}"
            self.facts[ref] = Fact(ref, node, port, value, types.get(port, ""), role)
            self.lineage[ref] = parents
            event["published"].append(ref)
        return event
