"""Where each weighing scale's screen and weighing surface are (playground/scales.json).

    python -m playground.tools.calibrate_scales            # all of them
    python -m playground.tools.calibrate_scales --render   # the pictures the picks below were read from

Each scale is built alone at the origin. Its screen is found one of two ways:
  "mesh": the asset's own screen part (its flat face), or
  "px":   four corners picked by eye on a front picture (the "--render" pictures, 600 x 600, a
          free camera looking along +y from the front, 35 degrees down), each found on the
          scale's surface by MuJoCo's ray cast (mj_ray).
Its weighing surface is found by ray casting straight down onto its collision shapes: the
highest flat part (the pan, platform or lid). The touch sensor's site covers it, on the body that
owns those shapes. Everything is saved in that body's own frame, so it is placed the same however
the scale is placed or turned.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import mujoco
import numpy as np

from playground import catalog
from playground import world as W

OUT = pathlib.Path(__file__).resolve().parents[1] / "scales.json"
N = 600          # picture size (px)

# What each scale shows: digits, decimals, capacity, unit, screen style (readout.STYLES), and how
# it weighs: "limit" (its pan's slide-joint stop) or "touch" (a touch sensor over its top).
SCALES = {
    "balance": dict(digits=6, decimals=2, capacity=220, unit="g", style="vfd", sensor="limit", joint="pan",
                    screen={"mesh": "balance__b0_vis5", "up": [0, -1, 0], "out": [0, 0, 1], "inset": 0}),
    "electronic_scale": dict(digits=5, decimals=2, capacity=500, unit="g", style="blue",
                             screen={"px": [(93, 345), (308, 345), (93, 400), (308, 400)]}),
    "kitchen_scale": dict(digits=4, decimals=0, capacity=5000, unit="g", style="gray",
                          screen={"top": [(245, 400), (355, 400), (245, 435), (355, 435)]}),
    "ps_kitchen_scale": dict(digits=4, decimals=0, capacity=5000, unit="g", style="gray",
                             screen={"px": [(205, 277), (395, 277), (205, 316), (395, 316)]}),
    "uc_bathroom_scale": dict(digits=4, decimals=1, capacity=180, unit="kg", style="oled",
                              screen={"mesh": "uc_bathroom_scale__b0_vis2", "up": [0, 0, 1], "out": [0, -1, 0]}),
    "uc_platform_scale": dict(digits=6, decimals=2, capacity=1000, unit="kg", style="oled_green",
                              screen={"mesh": "uc_platform_scale__b6_vis4", "up": [0, 0, 1], "out": [0, -1, 0]}),
    "uc_luggage_scale": dict(digits=5, decimals=2, capacity=50, unit="kg", style="oled",
                             screen={"mesh": "uc_luggage_scale__b0_vis2", "up": [1, 0, 0], "out": [0, 0, 1]},
                             hook="uc_luggage_scale__b2_vis0"),
    "rc_lw_digitalscale001": dict(digits=5, decimals=2, capacity=1000, unit="g", style="oled",
                                  screen={"px": [(180, 288), (368, 288), (180, 345), (368, 345)]}),
    "rc_lw_digitalscale002": dict(digits=5, decimals=2, capacity=500, unit="g", style="lightblue",
                                  screen={"px": [(194, 313), (406, 313), (194, 353), (406, 353)]}),
    "rc_lw_digitalscale003": dict(digits=5, decimals=2, capacity=500, unit="g", style="gray",
                                  screen={"px": [(190, 306), (410, 306), (190, 344), (410, 344)]}),
    "rc_lw_digitalscale004": dict(digits=4, decimals=0, capacity=3000, unit="g", style="gray",
                                  screen={"px": [(300, 234), (488, 234), (300, 286), (488, 286)]}),
    "rc_lw_digitalscale005": dict(digits=5, decimals=1, capacity=3000, unit="g", style="oled",
                                  screen={"px": [(160, 295), (432, 295), (160, 333), (432, 333)]}),
    "rc_lw_digitalscale006": dict(digits=5, decimals=3, capacity=30, unit="kg", style="lightblue",
                                  screen={"px": [(180, 260), (330, 260), (180, 283), (330, 283)]}),
    "rc_lw_digitalscale007": dict(digits=5, decimals=2, capacity=500, unit="g", style="gray",
                                  screen={"px": [(112, 298), (492, 298), (112, 344), (492, 344)]}),
    "rc_lw_digitalscale008": dict(digits=5, decimals=1, capacity=3000, unit="g", style="gray",
                                  screen={"px": [(142, 330), (363, 330), (142, 398), (363, 398)]}),
    "rc_lw_digitalscale009": dict(digits=5, decimals=3, capacity=30, unit="kg", style="cyan",
                                  screen={"px": [(122, 320), (390, 320), (122, 386), (390, 386)]}),
    "rc_lw_digitalscale010": dict(digits=6, decimals=2, capacity=4200, unit="g", style="white",
                                  screen={"px": [(208, 303), (450, 303), (208, 372), (450, 372)]}),
    "rc_lw_digitalscale011": dict(digits=6, decimals=3, capacity=200, unit="g", style="blue",
                                  screen={"px": [(158, 254), (442, 254), (158, 346), (442, 346)]}),
    "rc_lw_digitalscale012": dict(digits=5, decimals=3, capacity=30, unit="kg", style="olive",
                                  screen={"px": [(167, 224), (386, 224), (167, 288), (386, 288)]}),
}


def _model(item):
    saved, catalog.READOUTS = catalog.READOUTS, {}       # the scale as its asset has it: no digits yet
    try:
        m = W.build([W.Placed("s", item, (0, 0, 0))], [])
    finally:
        catalog.READOUTS = saved
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hidden = m.geom_group == 3                # collision shapes: mj_ray skips clear geoms
    m.geom_rgba[hidden, 3] = 1.0
    return m, d


def _camera(item, view):
    sz = catalog.meta(item)["size"]
    if view == "top":
        return dict(lookat=[0, 0, sz[2] / 2], distance=max(sz[0], sz[1]) * 2.2, az=90, el=-89.9)
    return dict(lookat=[0, -sz[1] * 0.3, sz[2] * 0.6], distance=max(sz) * 1.1, az=90, el=-35)


def _ray_from(m, c, px, py):
    az, el = math.radians(c["az"]), math.radians(c["el"])
    f = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = np.array(c["lookat"], float) - c["distance"] * f
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    t = math.tan(math.radians(m.vis.global_.fovy) / 2)
    v = f + (2 * (px + 0.5) / N - 1) * t * r + (1 - 2 * (py + 0.5) / N) * t * u
    return pos, v / np.linalg.norm(v)


def _hit(m, d, pos, vec, group):
    gid = np.zeros(1, np.int32)
    grp = np.zeros(6, np.uint8)
    grp[group] = 1
    dist = mujoco.mj_ray(m, d, pos, vec, grp, 1, -1, gid)
    if dist < 0:
        raise ValueError("ray missed the scale")
    return pos + dist * vec, int(gid[0])


def _rect(corners):
    tl, tr, bl, br = (np.asarray(p) for p in corners)
    right = (tr - tl) + (br - bl)
    right /= np.linalg.norm(right)
    up = (tl - bl) + (tr - br)
    up -= right * (up @ right)
    up /= np.linalg.norm(up)
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 4
    h = (np.linalg.norm(tl - bl) + np.linalg.norm(tr - br)) / 4
    return (tl + tr + bl + br) / 4, right, up, w, h


def _mesh_rect(m, d, geom_mesh, up_hint, out_hint):
    g = next(k for k in range(m.ngeom) if m.geom_type[k] == mujoco.mjtGeom.mjGEOM_MESH
             and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[k]) == geom_mesh)
    i = m.geom_dataid[g]
    V = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
    V = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    c = V.mean(0)
    _, _, vt = np.linalg.svd(V - c)
    out = vt[2] if vt[2] @ out_hint >= 0 else -vt[2]
    up = np.asarray(up_hint, float) - out * (out @ up_hint)
    up /= np.linalg.norm(up)
    right = np.cross(up, out)
    P = V - c
    w, h = (P @ right).max() - (P @ right).min(), (P @ up).max() - (P @ up).min()
    c = c + right * ((P @ right).max() + (P @ right).min()) / 2 + up * ((P @ up).max() + (P @ up).min()) / 2
    return c + out * (P @ out).max(), right, up, w / 2, h / 2


def _local(m, d, body, p=None, axes=None):
    R, x = d.xmat[body].reshape(3, 3), d.xpos[body]
    if p is not None:
        return (R.T @ (np.asarray(p) - x)).tolist()
    return [(R.T @ a).tolist() for a in axes]


def _surface(m, d, item):
    """The top of the scale's highest flat part (its collision shapes), from straight above."""
    sz = catalog.meta(item)["size"]
    pts = []
    for x in np.linspace(-sz[0] / 2, sz[0] / 2, 41):
        for y in np.linspace(-sz[1] / 2, sz[1] / 2, 41):
            try:
                p, g = _hit(m, d, np.array([x, y, sz[2] + 0.5]), np.array([0, 0, -1.0]), 3)
            except ValueError:
                continue
            pts.append((p, g))
    zmax = max(p[2] for p, _ in pts)
    top = [(p, g) for p, g in pts if p[2] > zmax - 0.003]
    body = int(m.geom_bodyid[top[0][1]])
    P = np.array([p for p, g in top if m.geom_bodyid[g] == body])
    lo, hi = P.min(0), P.max(0)
    return body, (lo + hi) / 2, (hi - lo) / 2, zmax


def calibrate(item):
    sp = dict(SCALES[item])
    m, d = _model(item)
    root = m.body("obj_s").id
    sc = sp.pop("screen")
    if "mesh" in sc:
        c, right, up, w, h = _mesh_rect(m, d, sc["mesh"], np.array(sc["up"], float), np.array(sc["out"], float))
    else:
        cam = _camera(item, "top" if "top" in sc else "front")
        pts = [_hit(m, d, *_ray_from(m, cam, px, py), 1)[0] for px, py in sc.get("px") or sc["top"]]
        c, right, up, w, h = _rect(pts)
    out = np.cross(right, up)
    sp["screen"] = {"pos": _local(m, d, root, c), "axes": _local(m, d, root, axes=[right, up, out]),
                    "half": [float(w), float(h)], "backing": sc.get("inset", 1) != 0}
    hook = sp.pop("hook", None)
    if sp.get("sensor") != "limit":
        sp["sensor"] = "touch"
        if hook:          # a luggage scale weighs what hangs from its hook
            g = next(k for k in range(m.ngeom) if m.geom_type[k] == mujoco.mjtGeom.mjGEOM_MESH
                     and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[k]) == hook)
            i = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            V = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            body, mid, half = int(m.geom_bodyid[g]), (V.min(0) + V.max(0)) / 2, (V.max(0) - V.min(0)) / 2 + 0.003
        else:
            body, mid, half, zmax = _surface(m, d, item)
            # from a little under the top (a pan with a dish in it) to well above it, never down
            # to the table the scale stands on
            lo, hi = max(zmax - 0.02, 0.5 * zmax), zmax + 0.03
            mid = np.array([mid[0], mid[1], (lo + hi) / 2])
            half = np.array([half[0] + 0.002, half[1] + 0.002, (hi - lo) / 2])
        name = m.body(body).name
        sp["touch"] = {"body": name[len("obj_s"):], "pos": _local(m, d, body, mid),
                       "quat": _quat(d.xmat[body]), "size": [float(v) for v in half]}
    return sp


def _quat(xmat):
    """The site's turn in its body: the world's axes (so its box stays level, whatever the body)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, xmat.reshape(3, 3).T.flatten())
    return q.tolist()


def render(item, out_dir):
    from PIL import Image, ImageDraw
    m, d = _model(item)
    r = mujoco.Renderer(m, N, N)
    for view in ("front", "top"):
        c = _camera(item, view)
        mc = mujoco.MjvCamera()
        mc.lookat[:], mc.distance, mc.azimuth, mc.elevation = c["lookat"], c["distance"], c["az"], c["el"]
        r.update_scene(d, mc)
        im = Image.fromarray(r.render())
        dr = ImageDraw.Draw(im)
        for k in range(0, N, 50):
            col = (255, 0, 0) if k % 100 == 0 else (255, 180, 180)
            dr.line([(k, 0), (k, N)], fill=col)
            dr.line([(0, k), (N, k)], fill=col)
        im.save(f"{out_dir}/{item}_{view}.png")
    r.close()


if __name__ == "__main__":
    items = [a for a in sys.argv[1:] if not a.startswith("--")] or list(SCALES)
    if "--render" in sys.argv:
        for it in items:
            render(it, ".")
    else:
        data = json.loads(OUT.read_text()) if OUT.exists() else {}
        for it in items:
            data[it] = calibrate(it)
            print(it, "ok")
        OUT.write_text(json.dumps(data, indent=1) + "\n")
