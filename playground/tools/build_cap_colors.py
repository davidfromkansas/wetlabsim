"""The capped tubes in more cap colours (catalog.CAP_VARIANTS), as library items in
playground/assets/<id>/.

    python -m playground.tools.build_cap_colors [ids ...]

Each one is a copy of its tube's built files with only the cap's colour changed, so its shape,
collision, joints, mass and friction are the tube's own. Build the tubes first
(tools/build_autobio.py, build_autobio_mjcf.py, build_inhouse.py, or `library pull`).
"""
from __future__ import annotations

import argparse
import json
import shutil

from .. import catalog
from .build_autobio import render_thumb


def _thumb(out, meta, tube):
    """The library picture, made the way its tube's was (the glass test tube's by Blender)."""
    if catalog.item(tube)["hf"].startswith("inhouse:"):
        try:
            from .build_inhouse import thumb
            return thumb(out, meta)
        except ImportError:         # no Blender (bpy) here: MuJoCo's picture instead
            pass
    render_thumb(out, meta)


def build(id_: str) -> dict:
    tube, colour = catalog.CAP_VARIANTS[id_]
    src, out = catalog.ASSETS / tube, catalog.ASSETS / id_
    if not (src / "asset.json").exists():
        raise SystemExit(f"{tube} isn't built in {catalog.ASSETS}: build or pull it first")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src, out)
    meta = json.loads((out / "asset.json").read_text())
    caps = [b for b in meta["bodies"] if "cap" in b["name"]]
    assert len(caps) == 1, f"{tube}: expected one cap part, found {[b['name'] for b in meta['bodies']]}"
    for v in caps[0]["visuals"]:
        v["rgba"] = list(catalog.CAP_COLORS[colour])
        v.pop("texture", None)
    (out / "asset.json").write_text(json.dumps(meta, indent=1))
    _thumb(out, meta, tube)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args(argv)
    for id_ in a.ids or list(catalog.CAP_VARIANTS):
        m = build(id_)
        print(f"{id_:20s} mass={m['mass']} size={m['size']}")


if __name__ == "__main__":
    main()
