"""In-process adapter. Only this boundary uses the native environment."""
import logging
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from .setup_bench import BENCH

# The upstream module opens a debug log at import. Keep it outside the project.
sys.path.insert(0, str(BENCH))
with TemporaryDirectory() as tmp, chdir(tmp):
    import server
sys.path.pop(0)
server.logger.setLevel(logging.CRITICAL)

ROLES = "ABC"


def question(case: str) -> Path:
    return next(BENCH.glob(f"questions/*/narrative/skeleton_{case}_narrative.json"))


class Room:
    def __init__(self, case: str, zones: dict[str, str], session: str):
        self._zones = zones
        obs = server.reset_case(case_file_path=str(question(case)), session_id=session)
        self._id = obs["case_id"]
        self.goal = obs["win_node_id"]
        self.public = [entry["value"] for entry in obs["available_information"]]
        self.intro = obs["narrative"]
        self.visible = {role: {} for role in ROLES}
        self._reveal(obs["available_entities"])

    def _reveal(self, entities):
        for entity in entities:
            node = entity["id"]
            self.visible[self._zones[node]][node] = entity

    def act(self, role: str, node: str, op: str, args: dict):
        if node not in self.visible[role]:
            raise PermissionError(f"{role} cannot operate {node}")
        match op:
            case "investigate":
                result = server.investigate(self._id, server.InvestigateRequest(node_id=node))
                if "details" in result:
                    result["details"].pop("_template_id", None)
            case "tool_call":
                result = server.tool_call(self._id, server.ToolCallRequest(node_id=node, arguments=args))
            case "use_item":
                result = server.use_item(self._id, server.UseItemRequest(node_id=node, arguments=args))
            case "submit_answer" if node == self.goal:
                result = server.submit_answer(self._id, server.SubmitAnswerRequest(**args))
            case _:
                raise ValueError(op)
        self._reveal(result.pop("newly_revealed", []))
        return result
