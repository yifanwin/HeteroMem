"""Replay the submitted traces without a model, checking permissions and observations."""
import argparse
import json
from pathlib import Path

from .environment import Room
from .memory import Notebook
from .setup_bench import ROOT


def verify(trace, zones):
    cfg = trace["config"]
    room = Room(trace["case"], zones, "replay")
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
    paths = sorted(folder.glob("*/*/*/trace.json"))
    assert paths
    for path in paths:
        row = json.loads(path.read_text())
        verify(row, zones[row["case"]])
    print("Replayed", len(paths), "episodes.")


if __name__ == "__main__":
    main()
