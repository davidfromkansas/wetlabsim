"""The makers' own documents for each robot, as the agent gets them.

The files are the makers', unchanged. Their sources and checksums are in
agent/datasheets/sources.json (Franka), agent/aloha/datasheets/sources.json (ALOHA) and
agent/fr3_duo/datasheets/sources.json (FR3 Duo) and agent/g1/datasheets/sources.json (Unitree G1) and agent/piper/datasheets/sources.json (AgileX PiPER) and agent/rby1/datasheets/sources.json (RB-Y1) and agent/lite3, agent/m20 (DEEP Robotics' dogs) and agent/<robot>/datasheets/sources.json (the Menagerie arms);
this fetches any that are missing and checks them:

    python -m wetlabsim.datasheets
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import urllib.request

AGENT = pathlib.Path(__file__).resolve().parent.parent / "agent"
DIRS = {"franka": AGENT / "datasheets", "aloha": AGENT / "aloha" / "datasheets",
        "fr3_duo": AGENT / "fr3_duo" / "datasheets", "g1": AGENT / "g1" / "datasheets",
        "piper": AGENT / "piper" / "datasheets", "n220": AGENT / "n220" / "datasheets",
        "crx30ia": AGENT / "crx30ia" / "datasheets",
        "rby1": AGENT / "rby1" / "datasheets", "g2": AGENT / "g2" / "datasheets",
        "lite3": AGENT / "lite3" / "datasheets", "m20": AGENT / "m20" / "datasheets"}
# The arms from MuJoCo Menagerie (wetlabsim/menagerie_arms.py): agent/<robot>/datasheets.
DIRS.update({r: AGENT / r / "datasheets" for r in (
    "arx_l5", "crx5ia", "crx10ial", "crx10ial_hande", "rizon4", "rizon4s", "fr3", "fr3_v2", "yam", "gen3", "iiwa14", "koch", "sawyer",
    "omy_3m", "so101", "devarm", "vx300s", "wx250s", "wxai", "so100", "lite6", "xarm7", "z1", "ur10e")})
DIR = DIRS["franka"]


def sources(robot: str = "franka") -> list[dict]:
    return json.loads((DIRS[robot] / "sources.json").read_text())


def fetch(strict: bool = True, robot: str = "franka") -> list[pathlib.Path]:
    """Make sure every document is present. A PDF whose checksum doesn't match is an error;
    web pages are live, so a changed checksum there is only reported."""
    out = []
    for s in sources(robot):
        path = DIRS[robot] / s["file"]
        if not path.exists():
            req = urllib.request.Request(s["url"], headers={"User-Agent": "wetlabsim"})
            with urllib.request.urlopen(req, timeout=60) as r:
                path.write_bytes(r.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != s["sha256"]:
            msg = f"{s['file']}: checksum {digest} differs from the recorded {s['sha256']}"
            if strict and path.suffix == ".pdf":
                raise RuntimeError(msg + f" (source: {s['url']})")
            print("note:", msg)
        out.append(path)
    return out


if __name__ == "__main__":
    for robot in DIRS:
        for p in fetch(robot=robot):
            print("ok", robot, p.name)
