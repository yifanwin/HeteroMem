"""Offline preparation only. The policies never import this module."""
import argparse
import json
from collections import defaultdict
from graphlib import TopologicalSorter

from .environment import ROLES, Room, question
from .setup_bench import ROOT

DEV = "091c541b"
CANDIDATES = """229db497 25a3ba06 041d7853 2435d26f
2d1d9ac8 b6d0d3bd e2dd76e2 148a2d02
5eefda51 0998524b ad399fad f61a2be1""".split()
TRANSFER = ["0756c6fe", "9da0c9f5", "f064745e"]
V4_CASES = {
    "basic": ["d86442c8", "031b58b6", "f6f4950d", "121d3bf9"],
    "memory": ["cd867395", "e1cd57a7", "0284d300", "954a7e3c"],
    "complex": ["bce77c44", "cd4a6784", "420a410f", "a267e7bf"],
}
HIDDEN = {"Item", "Hidden_Item"}
V4B_REPLACEMENTS = {"cd867395": "bdececa9", "cd4a6784": "6c05dc66"}


def prepare(case):
    data = json.loads(question(case).read_text())
    nodes = {n["id"]: n for n in data["nodes"]}
    parents = {n: [] for n in nodes}
    sources, needed = defaultdict(dict), defaultdict(set)
    for edge in data["edges"]:
        src, dst = edge["source_id"], edge["target_id"]
        parents[dst].append(src)
        needed[src].add(edge["source_port"])
        if edge["connection_type"] not in HIDDEN:
            sources[dst][edge["target_port"]] = (src, edge["source_port"])
    order = list(TopologicalSorter(parents).static_order())
    # Single-input terminal probes can make entire incoming branches optional.
    active = {data["metadata"]["win_node_id"]}
    for node in reversed(order):
        if node not in active:
            continue
        for edge in data["edges"]:
            if edge["target_id"] != node:
                continue
            if (node.startswith("terminal_2") and needed[node] == {"text_result"}
                    and edge["target_port"] == "num2"):
                continue
            active.add(edge["source_id"])
    # Distribute stations cyclically, independently of the legal action order.
    zones = {n: ROLES[i % 3] for i, n in enumerate(sorted(nodes))}
    if case == DEV:
        zones.update(zlib_deflate="A", text_xor_hex="B", container_1="C")
    room = Room(case, zones, "reference")
    start = {r: list(v) for r, v in room.visible.items()}
    assert all(p.get("value") not in room.public for p in nodes[room.goal]["outputs"] if "value" in p)
    history, evidence, cross = [], {}, []
    for node in order:
        if node not in active:
            continue
        spec = nodes[node]
        role = zones[node]
        args = {}
        for p in spec["inputs"]:
            if p["type"] in HIDDEN:
                continue
            key = p["name"]
            if node.startswith("terminal_2") and needed[node] == {"text_result"} and key == "num2":
                continue
            if key in sources[node]:
                src, field = sources[node][key]
                value = evidence[src, field]
                if zones[src] != role and value not in room.public:
                    cross.append([src, field, node, key])
            else:
                value = p["value"]
                assert value in room.public, (node, key, value)
            assert value == p["value"], (node, key, value, p["value"])
            args[key] = value
        actions = [("investigate", {})]
        if spec["type"] == "Tool":
            # Native terminals release different outputs in single vs dual mode.
            for output, key in [("text_output", "slot_a"), ("hex_output", "slot_b"), ("text_result", "num1")]:
                if output in needed[node] and key in args:
                    actions.append(("tool_call", {key: args[key]}))
            if not actions[1:] or needed[node] - {"text_output", "hex_output", "text_result"}:
                actions.append(("tool_call", args))
        elif args:
            actions.append(("use_item", args))
        for op, values in actions:
            result = room.act(role, node, op, values)
            output = result.get("output_values", result.get("content")) or {}
            assert result["ok"] and "error" not in output, (node, result)
            history.append(dict(role=role, node=node, op=op, args=values, result=result))
            for key, val in output.items():
                evidence[node, key] = val
            if result.get("investigate_hints"):
                actions.append(("investigate", {}))
    key = next(p["name"] for p in nodes[room.goal]["outputs"] if "value" in p)
    answer = {"answer": evidence[room.goal, key]}
    result = room.act(zones[room.goal], room.goal, "submit_answer", answer)
    assert result.get("is_win"), result
    assert {zones[n] for a, _, b, _ in cross for n in (a, b)} == set(ROLES), cross
    if case != DEV:
        assert len(active) >= 15
    return zones, dict(initial=start, cross=cross, actions=history, submit=result)


def main():
    parser = argparse.ArgumentParser()
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--v4", action="store_true", help="Only prepare the V4 course set")
    suite.add_argument("--v4b", action="store_true", help="Prepare the paired evaluation suite")
    args = parser.parse_args()
    directory = ROOT / "outputs/reference"
    directory.mkdir(parents=True, exist_ok=True)
    batches = [("zones", [DEV, *CANDIDATES]), ("transfer", TRANSFER)]
    if args.v4 or args.v4b:
        replacements = V4B_REPLACEMENTS if args.v4b else {}
        tiers = {replacements.get(c,c):tier for tier, ids in V4_CASES.items() for c in ids}
        batches = [("v4b" if args.v4b else "v4", list(tiers))]
    for name, cases in batches:
        manifest = {}
        for case in cases:
            zones, replay = prepare(case)
            if args.v4 or args.v4b:
                replay["tier"] = tiers[case]
                used = {(a["node"], k) for a in replay["actions"] for k in a["args"]}
                assert all((n, k) in used for _, _, n, k in replay["cross"])
            manifest[case] = zones
            print(case, len(replay["actions"]), len(replay["cross"]), replay["submit"]["is_win"])
            path = directory / f"{case}.json"
            if args.v4b and path.exists():
                assert json.loads(path.read_text()) == replay, case
            else:
                path.write_text(json.dumps(replay, ensure_ascii=False, indent=2))
        (ROOT / f"cases/{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
