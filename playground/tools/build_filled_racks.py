"""USDCraft's test-tube racks (already in the library) with glass test tubes standing in some of
their holes, as new library items in playground/assets/<id>/.

    python -m playground.tools.build_filled_racks [ids ...]

Made from the library's own items, nothing reshaped: the rack's files and asset.json (its mass,
convex pieces, surfaces, visuals and colour, a recoloured copy's included) and the tube's (its
glass wall's convex pieces, mass, and cap held on by a weld). Each tube is its own loose part of
the new item (like build_autobio._filled), so a robot can lift it out; the holes left empty are
there to put tubes back in.

Where the tubes go is found from the rack's collision pieces, as MuJoCo collides them: a hole is
an opening in its top seen from above (mj_ray on a 1 mm grid); the tube is lowered into it, from
above the rack, until it would come within GAP of the rack or the table (mj_geomDistance), and
starts there, upright. So nothing overlaps at the start, and the tube settles the last fraction
of a millimetre onto whatever the rack has under the hole (or onto the table, through a wire
rack's open cells).
"""
from __future__ import annotations

import argparse
import json
import shutil

import mujoco
import numpy as np
from scipy import ndimage

from .. import catalog
from .build_autobio import render_thumb

GAP = 0.0002            # m: what a tube starts clear of the rack and the table by

# new item: (the rack it is made from, the tube item, which holes get a tube). Holes are numbered
# in rows across the rack's width (y), each row along its length (x).
#  - the single-row rack's ten 14.5 mm holes take the 13 mm tube; every other one is filled
#  - the two-tier rack's 6 x 4 holes (20 mm) take the 16 mm tube; its 2nd and 4th rows are
#    filled, so the gripper's open fingers have empty rows beside the row they reach into
#  - the wire rack's cells: the two middle rows (22 x 27 mm) take the 16 mm tube (the outer rows
#    are 15 mm across, for 13 mm tubes); one middle row is filled
COMPACT = lambda rows: [(0, k) for k in (0, 2, 4, 6, 8)]
FILLED = {
    "rack_two_tier_tubes": ("rack_two_tier", "test_tube", lambda rows: [(r, k) for r in (1, 3) for k in range(len(rows[r]))]),
    "rack_compact_tubes": ("rack_compact", "test_tube_small", COMPACT),
    **{f"{r}_tubes": (r, "test_tube_small", COMPACT) for r in catalog.RECOLOR},
    "rack_wire_tubes": ("rack_wire", "test_tube", lambda rows: [(1, k) for k in range(len(rows[1]))]),
}


def _bodies(meta: dict) -> list[dict]:
    """An item's parts as asset.json bodies (a one-part item's shapes as its root body)."""
    if meta.get("bodies"):
        return [dict(b) for b in meta["bodies"]]
    return [{"name": "rack", "visuals": meta["visuals"], "collision_parts": meta["collision_parts"],
             "mass": meta["mass"], "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "frame": [0, 0, 0, 1, 0, 0, 0],
             "parent": None, "root": True}]


def _pose(f):
    T = np.eye(4)
    mujoco.mju_quat2Mat(T[:3, :3].reshape(9), np.asarray(f[3:], float))
    T[:3, 3] = f[:3]
    return T


class Fit:
    """The rack's collision pieces fixed in place, the table under them, and one tube (its body
    and cap, as its own item lays them out) that can be put anywhere."""

    def __init__(self, rack: str, tube: str):
        sp = mujoco.MjSpec()
        rd, td = catalog.ASSETS / rack, catalog.ASSETS / tube
        self.top = catalog.meta(rack)["size"][2]
        sp.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01])
        for i, b in enumerate(_bodies(catalog.meta(rack))):
            for k, c in enumerate(b["collision_parts"]):
                sp.add_mesh(name=f"r{i}_{k}", file=str(rd / c["mesh"]))
                sp.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"r{i}_{k}",
                                      pos=b["frame"][:3], quat=b["frame"][3:])
        mo = sp.worldbody.add_body(name="tube", mocap=True)
        for i, b in enumerate(_bodies(catalog.meta(tube))):
            for k, c in enumerate(b["collision_parts"]):
                sp.add_mesh(name=f"t{i}_{k}", file=str(td / c["mesh"]))
                mo.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"t{i}_{k}",
                            pos=b["frame"][:3], quat=b["frame"][3:], contype=0, conaffinity=0)
        self.m = sp.compile()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_kinematics(self.m, self.d)
        self.tube = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == 1]
        self.fixed = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == 0]

    def ray_down(self, x, y):
        """Where the rack's (or the table's) surface is under (x, y), seen from above."""
        g = np.zeros(1, np.int32)
        t = mujoco.mj_ray(self.m, self.d, np.array([x, y, self.top + 0.01]), np.array([0, 0, -1.0]),
                          np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, 1, g)
        return self.top + 0.01 - t

    def holes(self) -> list[list[tuple]]:
        """The openings in the rack's top, in rows: their middles (x, y) and how deep they go."""
        xs = np.arange(-0.15, 0.15, 0.001)
        ys = np.arange(-0.08, 0.08, 0.001)
        H = np.array([[self.ray_down(x, y) for x in xs] for y in ys])
        low = H < 0.6 * self.top
        lab, n = ndimage.label(low)
        out = []
        for k in range(1, n + 1):
            jj, ii = np.where(lab == k)
            # the open space around the rack is one region touching the grid's edge, as is the
            # floor between a rack's legs (it touches the rack's outline): only enclosed openings
            if jj.min() == 0 or ii.min() == 0 or jj.max() == len(ys) - 1 or ii.max() == len(xs) - 1:
                continue
            if len(jj) < 30:                    # a gap between convex pieces, not a hole
                continue
            out.append((float(xs[ii].mean()), float(ys[jj].mean())))
        rows: list = []
        for x, y in sorted(out, key=lambda h: h[1]):    # a new row where y jumps
            if not rows or y - rows[-1][-1][1] > 0.005:
                rows.append([])
            rows[-1].append((x, y))
        return [sorted(r) for r in rows]

    def near(self, x, y, reach=0.04) -> list[int]:
        """The rack's pieces near a hole (a rack has hundreds), and the table."""
        return [g for g in self.fixed if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
                or np.linalg.norm(self.d.geom_xpos[g][:2] - [x, y]) < self.m.geom_rbound[g] + reach]

    def clearance(self, x, y, z, near, table=True) -> float:
        """How near the tube, its bottom at (x, y, z), comes to the rack's pieces `near` (and the
        table); less than 0 where it overlaps them."""
        self.d.mocap_pos[0] = [x, y, z]
        mujoco.mj_kinematics(self.m, self.d)
        best = 0.01
        for b in near:
            if self.m.geom_type[b] == mujoco.mjtGeom.mjGEOM_PLANE and not table:
                continue
            for a in self.tube:
                best = min(best, mujoco.mj_geomDistance(self.m, self.d, a, b, best, None))
        return best

    def centre(self, x, y, near) -> tuple:
        """The hole's middle as the tube finds it: where, standing just above the hole's bottom,
        it keeps farthest from the walls (the opening seen from above is only a first guess)."""
        z = max(self.ray_down(x, y), 0.0) + 0.005
        best = self.clearance(x, y, z, near, table=False)
        step = 0.0004
        while step > 0.00002:
            moved = False
            for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
                c = self.clearance(x + dx, y + dy, z, near, table=False)
                if c > best:
                    x, y, best, moved = x + dx, y + dy, c, True
                    break
            if not moved:
                step /= 2
        return x, y

    def lower(self, x, y) -> tuple | None:
        """The tube in the hole near (x, y): centred in it, then lowered from above the rack until
        it would come within GAP of something. None if it can't get in (the hole is too small)."""
        near = self.near(x, y)
        x, y = self.centre(x, y, near)
        z = self.top + 0.005
        if self.clearance(x, y, z, near) < GAP:
            return None
        while True:            # nothing is nearer than the clearance, so it can go down that far
            c = self.clearance(x, y, z, near) - GAP
            if c < 0.00002:
                return x, y, z
            z -= c


def build(id_: str) -> dict:
    rack, tube, pick = FILLED[id_]
    fit = Fit(rack, tube)
    rows = fit.holes()
    spots = []
    for r, k in pick(rows):
        x, y = rows[r][k]
        at = fit.lower(x, y)
        floor = max(fit.ray_down(x, y), 0.0)
        if at is None or at[2] > floor + 0.004:      # held up on a rim, not standing in the hole
            raise SystemExit(f"{id_}: a {tube} doesn't go into the hole at ({x:.4f}, {y:.4f}): {at}, floor {floor}")
        spots.append(at)

    out = catalog.ASSETS / id_
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rmeta, tmeta = catalog.meta(rack), catalog.meta(tube)
    for f in (catalog.ASSETS / rack).iterdir():
        if f.suffix == ".obj" or f.suffix == ".png" and f.name != "thumb.png":
            shutil.copy(f, out / f.name)
    for f in (catalog.ASSETS / tube).iterdir():
        if f.suffix == ".obj" or f.suffix == ".png" and f.name != "thumb.png":
            shutil.copy(f, out / f"tube_{f.name}")

    bodies = _bodies(rmeta)
    tparts = _bodies(tmeta)
    for x, y, z in spots:
        first = len(bodies)
        for b in tparts:
            b = json.loads(json.dumps(b))
            for v in b["visuals"] + b["collision_parts"]:
                v["mesh"] = f"tube_{v['mesh']}"
                if v.get("texture"):
                    v["texture"] = f"tube_{v['texture']}"
            f = np.array(b["frame"][:3]) + [x, y, z]
            b["frame"] = [*np.round(f, 6).tolist(), *b["frame"][3:]]
            b["pos"] = b["frame"][:3]
            if b.get("root"):                   # the tube: a loose part of the rack item
                del b["root"]
                b.update(parent=None, free=True)
            else:                               # its cap, welded to it as on its own
                b["parent"] = first + b["parent"]
            bodies.append(b)

    V = []
    for b in bodies:
        for v in b["visuals"]:
            with open(out / v["mesh"]) as fh:
                pts = np.array([list(map(float, ln.split()[1:4])) for ln in fh if ln.startswith("v ")])
            V.append(pts + b["frame"][:3])
    V = np.vstack(V)
    mass = rmeta["mass"] + len(spots) * tmeta["mass"]
    meta = {"source": rmeta["source"], "usd": rmeta.get("usd"), "mass": round(mass, 5),
            # each part's surfaces as its own item states them (the rack's on its pieces)
            "friction": None, "com": None,
            "size": np.round([2 * np.abs(V[:, 0]).max(), 2 * np.abs(V[:, 1]).max(), V[:, 2].max()], 4).tolist(),
            "collision": f"{rmeta.get('collision', '')}; {len(spots)} {tube} tubes standing in it, each its own loose part",
            "visuals": [], "collision_parts": [], "bodies": bodies,
            "unstated_mass": [b["name"] for b in bodies if not b.get("mass")]}
    (out / "asset.json").write_text(json.dumps(meta, indent=1))
    render_thumb(out, meta)
    return {"id": id_, "rack": rack, "tube": tube, "tubes": len(spots),
            "holes": sum(len(r) for r in rows), "spots": spots, "mass": meta["mass"], "size": meta["size"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args(argv)
    for id_ in a.ids or list(FILLED):
        r = build(id_)
        zs = sorted({round(s[2] * 1000, 1) for s in r["spots"]})
        print(f"{id_:26s} {r['tubes']:2d} x {r['tube']} in {r['holes']} holes, bottoms at {zs} mm, "
              f"mass={r['mass']} size={r['size']}")


if __name__ == "__main__":
    main()
