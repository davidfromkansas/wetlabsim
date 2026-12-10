"""RoboFarmSim's own models (github.com/davidfromkansas/robofarmsim), in the library's form.

    python -m playground.tools.build_farmsim own [ids ...]      # needs a clone: --src or $ROBOFARMSIM

RoboFarmSim draws them as plain visual meshes (exported from Blender) and gives the moving ones
simple MuJoCo shapes; here each becomes a library item with:
- its visual meshes as RoboFarmSim made them (one per material, its colours),
- collision shapes that follow the real object: a bench's top and legs, a crate's or a bin's floor
  and walls (so things go into them), a fruit's convex hull, a conveyor's belt and side rails,
- the weight of the real thing (stated per item below, with why),
- moving parts on MuJoCo joints: the clamshell's lid on its hinge; conveyors run on MuJoCo's
  moving-surface feature like the library's other conveyors (playground/conveyor.py).
Written by build_inhouse._write (the same as our in-house lab items), with a Cycles thumbnail.
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import trimesh

from .. import catalog
from .build_inhouse import Part, _write, box

SRC = pathlib.Path(os.environ.get("ROBOFARMSIM", "/home/user/davidfromkansas/robofarmsim"))
PACKS = lambda: SRC / "assets" / "packs"
BOT = lambda: SRC / "assets" / "botanical"
TEX = lambda: SRC / "assets" / "textures"

PLAIN = dict(roughness=0.5, metallic=0.0)


def _obj(path: pathlib.Path):
    """V, F, UV of an OBJ (UV None if it has none), in metres, Z up as RoboFarmSim exports them."""
    m = trimesh.load(path, force="mesh", process=False)
    uv = getattr(m.visual, "uv", None)
    return np.asarray(m.vertices, float), np.asarray(m.faces), (None if uv is None or len(uv) != len(m.vertices) else np.asarray(uv))


def _pack(pack: str, group: str):
    """[(arrays, look)] for one model of a RoboFarmSim pack: one visual per material."""
    man = json.loads((PACKS() / pack / "manifest.json").read_text())
    out = []
    for x in man["meshes"]:
        if x["group"] != group:
            continue
        mat = man["materials"][x["material"]]
        V, F, _ = _obj(PACKS() / pack / "meshes" / x["obj"])
        look = dict(rgba=list(mat["rgba"]), roughness=float(mat.get("roughness", 0.5)),
                    metallic=float(mat.get("metallic", 0.0)))
        out.append(((V, F, None), look))
    return out, man


def _texture(name: str):
    src = BOT() / "textures" / name if (BOT() / "textures" / name).exists() else TEX() / name

    def write(dst: pathlib.Path):
        from PIL import Image
        Image.open(src).convert("RGB").save(dst)
    return write


def _bounds(vis):
    V = np.vstack([a[0] for a, _ in vis])
    return V.min(0), V.max(0)


def _move(vis, d):
    return [((a[0] + np.asarray(d, float), a[1], a[2]), look) for a, look in vis]


def _boxes(lo_hi: list) -> list:
    """Collision boxes given as (lo, hi) corners."""
    return [box(np.asarray(hi) - np.asarray(lo), (np.asarray(lo) + np.asarray(hi)) / 2) for lo, hi in lo_hi]


def _legs(lo, hi, z_top, w=0.045):
    """Four corner legs, floor to under the top."""
    out = []
    for x in (lo[0], hi[0] - w):
        for y in (lo[1], hi[1] - w):
            out.append(((x, y, 0.0), (x + w, y + w, z_top)))
    return out


def _open_box(lo, hi, wall, floor=None):
    """A floor and four walls inside the bounds lo..hi (a crate, a bin, a tray)."""
    floor = floor or wall
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    return [((x0, y0, z0), (x1, y1, z0 + floor)),
            ((x0, y0, z0), (x0 + wall, y1, z1)), ((x1 - wall, y0, z0), (x1, y1, z1)),
            ((x0 + wall, y0, z0), (x1 - wall, y0 + wall, z1)), ((x0 + wall, y1 - wall, z0), (x1 - wall, y1, z1))]


def _box_vis(lo, hi, look):
    b = box(np.asarray(hi) - np.asarray(lo), (np.asarray(lo) + np.asarray(hi)) / 2)
    return ((np.asarray(b.vertices), np.asarray(b.faces), None), look)


# ---------------------------------------------------------------- the benches and stands

TOP = dict(rgba=[0.92, 0.94, 0.95, 1.0], roughness=0.35, metallic=0.0)     # RoboFarmSim's bench top colour

# id: (RoboFarmSim model, label, kg, why)
BENCHES = {
    "fs_care_bench": ("core_bench_care_bench", "Crop care bench", 32.0),
    "fs_cold_dock_table": ("core_bench_cold_dock_table", "Cold dock table", 38.0),
    "fs_crate_pickup_table": ("core_bench_crate_pickup_table", "Crate pickup table", 14.0),
    "fs_harvest_bench": ("core_bench_harvest_bench", "Harvest bench", 27.0),
    "fs_nft_spent_stand": ("core_bench_nft_spent_stand", "Small tray stand", 9.0),
    "fs_nft_table": ("core_bench_nft_table", "Hydroponic (NFT) table", 40.0),
    "fs_packing_bench": ("core_bench_packing_bench", "Long packing bench", 72.0),
    "fs_prop_bench": ("core_bench_prop_bench", "Propagation bench", 36.0),
    "fs_prop_return_stand": ("core_bench_prop_return_stand", "Tray return stand", 9.0),
    "fs_wash_infeed_bench": ("core_bench_wash_infeed_bench", "Wash infeed bench", 18.0),
    "fs_wash_outfeed_stand": ("core_bench_wash_outfeed_stand", "Wash outfeed stand", 12.0),
}
# Aluminium-profile frame benches with a 20 mm laminate top: about 25-30 kg per square metre of top
# for the long ones, plus the frame (catalogue benches of these sizes weigh 9-75 kg).


def bench(id_):
    group, _, kg = BENCHES[id_]
    vis, man = _pack("core", group)
    lo, hi = _bounds(vis)
    chk = man["props"][group]["instances"][0]["check"]
    hx, hy, hz = chk["size"]
    ztop = chk["pos"][2] + hz                                    # 0.78 m: the worktop RoboFarmSim's robots use
    top = ((-hx, -hy, ztop - 2 * hz), (hx, hy, ztop))
    p = Part("bench")
    for a, look in vis:
        p.visual(a, look)
    p.vis.append((_box_vis(*top, TOP)[0], TOP, None))
    p.collide(_boxes([top, *_legs((max(lo[0], -hx), max(lo[1], -hy)), (min(hi[0], hx), min(hi[1], hy)), ztop - 2 * hz)]))
    return _write(id_, [p], [kg], "; a top and four legs")


# ---------------------------------------------------------------- reject bins (frame + open box)

BINS = {"fs_reject_bin": ("core_bin_12x11", "Reject bin", 0.18),
        "fs_waste_chute_bin": ("core_bin_12x12", "Waste chute bin", 0.19),
        "fs_compost_bin": ("core_bin_16x14", "Compost bin, open", 0.26)}
BIN_RED = dict(rgba=[0.78, 0.22, 0.18, 1.0], roughness=0.55, metallic=0.0)


def reject_bin(id_):
    group, _, kg = BINS[id_]
    vis, _ = _pack("core", group)
    lo, hi = _bounds(vis)
    w = 0.008
    inner = (lo + np.array([0.006, 0.006, 0]), hi - np.array([0.006, 0.006, 0.002]))
    walls = _open_box(inner[0], inner[1], w)
    p = Part("bin")
    for a, look in vis:
        p.visual(a, look)
    for b in walls:
        a, look = _box_vis(*b, BIN_RED)
        p.vis.append((a, look, None))
    p.collide(_boxes(walls))
    return _write(id_, [p], [kg], "; open: a floor and four walls")


# ---------------------------------------------------------------- conveyors that run

CONVEYORS = {"fs_harvest_conveyor": ("core_conv_harvest_belt", "Harvest belt conveyor", 115.0),
             "fs_transfer_conveyor": ("core_conv_transfer_belt", "Transfer belt conveyor", 42.0),
             "fs_wash_conveyor": ("core_conv_wash_belt", "Wash belt conveyor", 40.0)}
# Light-duty belt conveyors, 30 cm belt: about 30 kg per metre with legs and drive.
BELT_TOP = 0.783          # RoboFarmSim's conveyors carry at this height (BENCH_Z + belt)


def conveyor(id_):
    group, _, kg = CONVEYORS[id_]
    vis, _ = _pack("core", group)
    lo, hi = _bounds(vis)
    hl = (hi[0] - lo[0]) / 2
    hy = 0.125                                                    # the belt's half width (rails at +-0.137)
    belt = ((-hl + 0.02, -hy, BELT_TOP - 0.02), (hl - 0.02, hy, BELT_TOP))
    rails = [((-hl, -0.14, BELT_TOP - 0.03), (hl, -hy - 0.002, BELT_TOP + 0.03)),
             ((-hl, hy + 0.002, BELT_TOP - 0.03), (hl, 0.14, BELT_TOP + 0.03))]
    legs = _legs((-hl + 0.05, lo[1]), (hl - 0.05, hi[1]), BELT_TOP - 0.03)
    p = Part("conveyor")
    for a, look in vis:
        p.visual(a, look)
    # RoboFarmSim drew its belt as separate motor-driven rollers; here the belt is one rubber surface
    rubber = dict(rgba=[0.12, 0.13, 0.14, 1.0], roughness=0.8, metallic=0.0)
    p.visual(_box_vis(*belt, rubber)[0], rubber)
    belt_mesh, rail_meshes, leg_meshes = _boxes([belt])[0], _boxes(rails), _boxes(legs)
    p.collide([belt_mesh, *rail_meshes, *leg_meshes])
    meta = _write(id_, [p], [kg], "; the belt runs (MuJoCo surface velocity)")
    # mark the belt (the first collision piece), as convert_simready marks a SimReady belt
    out = catalog.ASSETS / id_
    m = json.loads((out / "asset.json").read_text())
    m["bodies"][0]["collision_parts"][0]["belt"] = True
    (out / "asset.json").write_text(json.dumps(m, indent=1))
    return m


# ---------------------------------------------------------------- crates, trays, plugs, clamshells


def crate():
    vis, _ = _pack("fleet", "crate")
    lo, hi = _bounds(vis)
    p = Part("crate")
    for a, look in vis:
        p.visual(a, look)
    p.collide(_boxes(_open_box(lo, hi, 0.012)))
    # A vented HDPE harvest crate of 40 x 30 x 14 cm weighs about 1.4 kg.
    return _write("fs_harvest_crate", [p], [1.4], "; open: a floor and four walls")


def grow_tray():
    """RoboFarmSim's propagation tray (_add_hollow_tray): 21 x 15 x 2.8 cm, 8 mm walls."""
    lo, hi = (-0.105, -0.075, 0.0), (0.105, 0.075, 0.028)
    walls = _open_box(lo, hi, 0.008)
    look = dict(rgba=[0.20, 0.24, 0.28, 1.0], roughness=0.6, metallic=0.0)
    p = Part("tray")
    for b in walls:
        a, _ = _box_vis(*b, look)
        p.visual(a, look)
    p.collide(_boxes(walls))
    # A rigid polystyrene propagation tray of this size: about 60 g.
    return _write("fs_grow_tray", [p], [0.06], "; open: a floor and four walls")


def seed_plug():
    """A 30 mm rockwool cube with a seedling (RoboFarmSim's seed plug)."""
    cube = box((0.030, 0.030, 0.032), (0, 0, 0.016))
    uv = np.c_[(cube.vertices[:, 0] + cube.vertices[:, 2]) / 0.06 + 0.5, (cube.vertices[:, 1] + cube.vertices[:, 2]) / 0.06 + 0.5]
    p = Part("plug")
    p.visual((np.asarray(cube.vertices), np.asarray(cube.faces), uv), dict(rgba=[1, 1, 1, 1], roughness=0.95, metallic=0.0),
             _texture("rockwool_healthy_basecolor.png"))
    V, F, UV = _obj(BOT() / "meshes" / "seedling_sprout.obj")
    V = V * 1.1
    V = V - np.array([(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2, V[:, 2].min() - 0.03])
    p.visual((V, F, UV), dict(rgba=[0.3, 0.68, 0.25, 1], roughness=0.6, metallic=0.0), _texture("lettuce_green_basecolor.png"))
    p.collide([cube])
    # Rockwool is about 70 kg/m3; a wet 30 mm plug with a seedling weighs about 12 g.
    return _write("fs_seed_plug", [p], [0.012])


def clamshell():
    """RoboFarmSim's PET produce clamshell (_add_hinged_clamshell): 78 x 112 x 40 mm, its lid on a
    hinge along one long edge."""
    hx, hy, h, wt = 0.039, 0.056, 0.040, 0.005
    clear = dict(rgba=[0.82, 0.94, 0.98, 0.45], roughness=0.08, metallic=0.0)
    base = [((-hx, -hy, 0), (hx, hy, 0.006)),
            ((-hx, -hy, 0.006), (-hx + wt, hy, h)), ((hx - wt, -hy, 0.006), (hx, hy, h)),
            ((-hx + wt, -hy, 0.006), (hx - wt, -hy + wt, h)), ((-hx + wt, hy - wt, 0.006), (hx - wt, hy, h))]
    b = Part("clamshell")
    for bb in base:
        a, _ = _box_vis(*bb, clear)
        b.visual(a, clear)
    label = ((-0.040, -hy - 0.002, 0.012), (0.040, -hy, 0.032))
    a, _ = _box_vis(*label, dict(rgba=[0.88, 0.22, 0.16, 1], roughness=0.5, metallic=0.0))
    b.visual(a, dict(rgba=[0.88, 0.22, 0.16, 1], roughness=0.5, metallic=0.0))
    b.collide(_boxes(base))
    lid_boxes = [((-hx, -hy, h), (hx, hy, h + 0.006)), ((-0.026, hy, h), (0.026, hy + 0.012, h + 0.006))]
    lid = Part("lid")
    for bb in lid_boxes:
        a, _ = _box_vis(*bb, clear)
        lid.visual(a, clear)
    lid.collide(_boxes(lid_boxes))
    # a PET living hinge: stiff enough to stay where it is put, as a real clamshell's lid does
    lid.joint = {"name": "lid_hinge", "type": "hinge", "axis": [1.0, 0.0, 0.0], "range": [0.0, 2.4],
                 "damping": 0.002, "frictionloss": 0.004, "at": [0.0, -hy, h]}
    # A 1 lb PET clamshell of this size weighs about 22 g: 15 g tray, 7 g lid.
    return _write("fs_clamshell", [b, lid], [0.015, 0.007], "; the lid opens on its hinge")


# ---------------------------------------------------------------- produce

PRODUCE = {
    # id: (mesh, scale, texture, kg, why)
    "fs_tomato": ("tomato_body.obj", 1.0, "tomato_ripe_basecolor.png", 0.10, "a 57 mm round tomato: about 100 g"),
    "fs_strawberry": ("strawberry_body.obj", 1.05, "strawberry_ripe_basecolor.png", 0.022, "a 40 mm strawberry: about 22 g"),
    "fs_lettuce": ("lettuce_rosette.obj", 1.0, "lettuce_green_basecolor.png", 0.30, "a 15 cm butterhead lettuce: about 300 g"),
    "fs_lettuce_red": ("lettuce_rosette.obj", 1.0, "lettuce_red_basecolor.png", 0.30, "a 15 cm red leaf lettuce: about 300 g"),
}


def produce(id_):
    mesh, s, tex, kg, _ = PRODUCE[id_]
    V, F, UV = _obj(BOT() / "meshes" / mesh)
    V = V * s
    p = Part(id_[3:])
    p.visual((V, F, UV), dict(rgba=[1, 1, 1, 1], roughness=0.45, metallic=0.0), _texture(tex) if UV is not None else None)
    if mesh != "lettuce_rosette.obj":
        C, CF, _ = _obj(BOT() / "meshes" / "fruit_calyx_star.obj")
        C = C * (1.05 if "tomato" in mesh else 0.82)
        C = C - np.array([(C[:, 0].min() + C[:, 0].max()) / 2, (C[:, 1].min() + C[:, 1].max()) / 2, C[:, 2].min()]) \
            + np.array([(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2, V[:, 2].max() - 0.004])
        p.visual((C, CF, None), dict(rgba=[0.22, 0.48, 0.16, 1], roughness=0.6, metallic=0.0))
    p.collide([trimesh.Trimesh(V, F).convex_hull])
    return _write(id_, [p], [kg])


def avocado():
    """Microsoft's avocado scan (Khronos glTF Sample Assets, CC0), as RoboFarmSim uses it."""
    V, F, UV = _obj(PACKS() / "scan_avocado" / "meshes" / "avocado.obj")
    p = Part("avocado")
    p.visual((V, F, UV), dict(rgba=[1, 1, 1, 1], roughness=0.6, metallic=0.0), _texture("scan_avocado_albedo.png"))
    p.collide([trimesh.Trimesh(V, F).convex_hull])
    # The scan is half an avocado (cut, stone in); a whole Hass is about 200 g, so half ~100 g.
    return _write("fs_avocado", [p], [0.10])


# ---------------------------------------------------------------- vine trellis frames

TRELLIS = {"fs_trellis": ("core_trellis_care", "Vine trellis frame", 4.0),
           "fs_trellis_2": ("core_trellis_harvest", "Vine trellis frame, 2", 3.8)}


def trellis(id_):
    group, _, kg = TRELLIS[id_]
    vis, _ = _pack("core", group)
    lo, hi = _bounds(vis)
    vis = _move(vis, (0, 0, -lo[2]))                 # RoboFarmSim mounts it on a bench top
    lo, hi = _bounds(vis)
    p = Part("trellis")
    for a, look in vis:
        p.visual(a, look)
    w = 0.04
    posts = [((lo[0], lo[1], 0), (lo[0] + w, hi[1], hi[2])), ((hi[0] - w, lo[1], 0), (hi[0], hi[1], hi[2]))]
    bar = [((lo[0], -0.02, hi[2] - 0.04), (hi[0], 0.02, hi[2]))]
    feet = [((lo[0], lo[1], 0), (lo[0] + 0.1, hi[1], 0.02)), ((hi[0] - 0.1, lo[1], 0), (hi[0], hi[1], 0.02))]
    p.collide(_boxes(posts + bar + feet))
    # Two aluminium uprights, a cross bar and wires, about 1.1 m: about 4 kg.
    return _write(id_, [p], [kg], "; two posts and the top bar")


# ---------------------------------------------------------------- the list

BUILD = {**{k: (lambda k=k: bench(k)) for k in BENCHES},
         **{k: (lambda k=k: reject_bin(k)) for k in BINS},
         **{k: (lambda k=k: conveyor(k)) for k in CONVEYORS},
         **{k: (lambda k=k: produce(k)) for k in PRODUCE},
         **{k: (lambda k=k: trellis(k)) for k in TRELLIS},
         "fs_harvest_crate": crate, "fs_grow_tray": grow_tray, "fs_seed_plug": seed_plug,
         "fs_clamshell": clamshell, "fs_avocado": avocado}

# library rows: id -> (label, tab, hollow, fixed)
ROWS = {**{k: (v[1], "Furniture", False, True) for k, v in BENCHES.items()},
        **{k: (v[1], "Bins & Trays", True, False) for k, v in BINS.items()},
        **{k: (v[1], "Factory", False, True) for k, v in CONVEYORS.items()},
        "fs_tomato": ("Tomato (RoboFarmSim)", "Kitchen", False, False),
        "fs_strawberry": ("Strawberry (RoboFarmSim)", "Kitchen", False, False),
        "fs_lettuce": ("Butterhead lettuce", "Kitchen", False, False),
        "fs_lettuce_red": ("Red leaf lettuce", "Kitchen", False, False),
        "fs_avocado": ("Avocado half (scan)", "Kitchen", False, False),
        **{k: (v[1], "Outdoor", False, True) for k, v in TRELLIS.items()},
        "fs_harvest_crate": ("Vented harvest crate", "Bins & Trays", True, False),
        "fs_grow_tray": ("Propagation tray", "Bins & Trays", True, False),
        "fs_seed_plug": ("Rockwool seed plug", "Outdoor", False, False),
        "fs_clamshell": ("Produce clamshell (PET)", "Kitchen", True, False)}
FOLDER = {**{k: v[0] for k, v in BENCHES.items()}, **{k: v[0] for k, v in BINS.items()},
          **{k: v[0] for k, v in CONVEYORS.items()}, **{k: v[0] for k, v in TRELLIS.items()},
          "fs_tomato": "tomato_body", "fs_strawberry": "strawberry_body", "fs_lettuce": "lettuce_rosette",
          "fs_lettuce_red": "lettuce_rosette", "fs_avocado": "scan_avocado", "fs_harvest_crate": "fleet_crate",
          "fs_grow_tray": "hollow_tray", "fs_seed_plug": "seed_plug", "fs_clamshell": "hinged_clamshell"}


def main(ids=None):
    for id_ in ids or list(BUILD):
        m = BUILD[id_]()
        print(f"{id_:24s} mass={m['mass']} size={m['size']} bodies={len(m['bodies'])} "
              f"pieces={sum(len(b['collision_parts']) for b in m['bodies'])}", flush=True)
