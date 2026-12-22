"""Replay the submitted traces without a model, checking permissions and observations."""
import argparse
import json
from pathlib import Path

from .environment import Room
from .memory import Notebook
from .setup_bench import ROOT
from .v3.episode import Episode
from .v4.episode import Episode as TaskEpisode


class ReplayPolicy:
    """Feed the recorded JSON back through V3/V4. Recompute parsing, routing and environment actions."""
    def __init__(self, calls, model, context, max_output=None):
        self.calls, self.model, self.context = calls, model, context
        self.max_output = max_output

    def generate(self, prompt, limit):
        call = next(self.calls)
        assert call["model"] == self.model and call["prompt"] == prompt
        assert call["input"] <= self.context and call["output"] <= (self.max_output or limit)
        return {k:v for k,v in call.items()
                if k not in ("action", "error", "retrieved", "role", "review", "candidates", "guidance", "bonus", "basis", "tasks", "inbox", "menu", "target_role", "pinned", "rejected", "captain_note")}


def verify(trace, zones):
    cfg = trace["config"]
    room = Room(trace["case"], zones, "replay")
    if cfg.get("profile") in ("v3", "v4"):
        calls = iter(trace["calls"])
        policies = {s: ReplayPolicy(calls, cfg[s], cfg["context"], cfg.get("remote_max_output") if s == "large" else None) for s in ("small", "large")}
        group, seed = trace["group"], trace["seed"]
        engine = TaskEpisode if cfg["profile"] == "v4" else Episode
        episode = engine(room, cfg, group, policies, seed)
        replay = episode.trace(trace["case"], group, seed)
        for key, value in replay.items():
            assert value == trace[key], (trace["case"], group, seed, key)
        return
    assert room.visible == trace["initial"] and room.public == trace["public"]
    book = Notebook(room.public, trace["group"] == "recent")
    reviews = 0
    for i, event in enumerate(trace["events"]):
        node, role, op = event["node"], event["role"], event["op"]
        if i:
            assert not trace["events"][i - 1]["result"].get("is_win")
        args = book.expand(node, event["refs"])
        assert args == event["args"]
        result = room.act(role, node, op, args)
        replay = book.record(role, node, op, event["refs"], args, result)
        assert replay == event, (node, event["id"])
    calls = trace["calls"]
    for d in trace["decisions"]:
        before = trace["events"][:d["after"]]
        allowed = {r for e in before for r in e["published"]} | {f"P{i}" for i in range(len(room.public))}
        assert set(d["retrieved"]) <= allowed
        assert any(e["node"] == d["node"] and e["role"] == d["role"] for e in before)
        reviews += d["review"]
        if d["review"]:
            review = calls[d["expert_call"] - 1]
            assert review["review"] and "recommends option" not in review["prompt"]
        if d["choice"] < len(d["options"]):
            action = trace["events"][d["after"]]
            assert (action["role"], action["node"], action["refs"]) == (
                d["role"], d["node"], d["options"][d["choice"]])
    assert len(calls) == len(trace["decisions"]) + reviews <= cfg["max_calls"]
    assert all(c["input"] <= cfg["context"] for c in calls)
    assert reviews <= cfg["max_reviews"] and len(book.events) <= cfg["max_steps"]
    assert (trace["stop"] == "win") == bool(book.events[-1]["result"].get("is_win"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "outputs/main")
    folder = parser.parse_args().folder
    zones = json.loads((ROOT / "cases/zones.json").read_text())
    if (ROOT / "cases/transfer.json").exists():
        zones.update(json.loads((ROOT / "cases/transfer.json").read_text()))
    zones.update(json.loads((ROOT / "cases/v4.json").read_text()))
    if (ROOT / "cases/v4b.json").exists():
        zones.update(json.loads((ROOT / "cases/v4b.json").read_text()))
    paths = sorted(folder.glob("*/*/*/trace.json"))
    assert paths
    for path in paths:
        row = json.loads(path.read_text())
        verify(row, zones[row["case"]])
    print("Replayed", len(paths), "episodes.")


if __name__ == "__main__":
    main()
