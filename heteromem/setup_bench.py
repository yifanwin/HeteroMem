"""Install only the pinned environment and question files; upstream stays unmodified."""
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "third_party/AgentEscapeBench"
REV = "03742c79f48646e0130886e18e3e79798cf8edd7"


def install():
    url = f"https://codeload.github.com/AGI-Eval-Official/Repo-of-AgentEscapeBench/zip/{REV}"
    with urlopen(url, timeout=60) as response, ZipFile(io.BytesIO(response.read())) as archive:
        for name in archive.namelist():
            rel = name.split("/", 1)[1]
            if rel in ("models.py", "server.py", "simulator.py", "README.md") or (
                rel.startswith("questions/") and rel.endswith("_narrative.json")
            ):
                dest = BENCH / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(name))


if __name__ == "__main__":
    install()
