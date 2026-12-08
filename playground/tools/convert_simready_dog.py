"""Build a DEEP Robotics robot dog from its SimReady package and its maker's MuJoCo model.

    python -m playground.tools.convert_simready_dog lite3 <Lite3 package>/simready_usd/Lite3.usd \
        <deep_robotics_model>/Lite3/mjcf wetlabsim/assets/deep_robotics_lite3
    python -m playground.tools.convert_simready_dog m20 <M20 package>/simready_usd/M20.usd \
        <deep_robotics_model>/M20/mjcf wetlabsim/assets/deep_robotics_m20

DEEP Robotics published each dog twice from one source: a SimReady package on NVIDIA SimReady
Central (Hugging Face deeproboticslab/simready-assets: high-resolution meshes in the robot's own
colours) and an MJCF model in its own repository (github.com/DeepRoboticsLab/deep_robotics_model,
plain grey meshes), the model its walking controller was trained and tested on. We keep:

- the maker's MJCF file unchanged (bodies, joints, limits, masses, inertia, collision shapes,
  motors), with the collision meshes it needs;
- the SimReady package's visual meshes, one OBJ per body and colour, simplified, in each body's
  own frame (simready/visuals.json says which body wears which mesh in which colour).

Before writing, every body's mass and every joint's limits in the package are checked against
the MJCF, and each body's SimReady mesh against the MJCF's own mesh of that body (same frame:
their bounding boxes agree), so the two halves describe the same robot. wetlabsim/scene.py puts
them together (MjSpec): the MJCF with its grey meshes swapped for the SimReady ones.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import mujoco
import numpy as np
import trimesh
from pxr import UsdGeom

from .convert_fr3_duo import _fmt
from .convert_simready import _rigid, material_info, open_stage, read, write_obj

DOGS = {
    # Lite3: the package's Physics/Sensor/Robot variants as published; bodies named as the MJCF's.
    "lite3": {"xml": "Lite3.xml", "variants": {"Physics": "PhysX", "Robot": "Robot", "Sensor": "Sensors"},
              "tris": 90000},
    # M20: the package's high-resolution CAD hip housings (hipx) are slimmer than the MJCF's
    # simple ones (2 cm less in y); every other body's mesh matches to 2.3 mm.
    "m20": {"xml": "M20.xml", "variants": {"Physics": "mujoco"}, "tris": 110000, "box_tol": 0.025},
}
MIN_TRIS = 300
BOX_TOL = 0.005      # m: a SimReady mesh's bounding box against the MJCF's mesh of the same body


def _mjcf_meshes(spec) -> dict:
    """Each body's own visual mesh in the MJCF (to check the frames against), as vertices."""
    m = spec.compile()
    out = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] or m.geom_conaffinity[g]:
            continue
        b = m.body(m.geom_bodyid[g]).name
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V = m.mesh_vert[a:a + n]
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, m.geom_quat[g])
        out.setdefault(b, []).append(V @ Rm.reshape(3, 3).T + m.geom_pos[g])
    return {b: np.concatenate(v) for b, v in out.items()}


def convert(dog: str, usd: pathlib.Path, mjcf_dir: pathlib.Path, out: pathlib.Path) -> dict:
    import fast_simplification
    cfg = DOGS[dog]
    stage = open_stage(usd)
    root = stage.GetDefaultPrim()
    for vs, sel in cfg["variants"].items():
        if vs in root.GetVariantSets().GetNames():
            root.GetVariantSet(vs).SetVariantSelection(sel)
    xc = UsdGeom.XformCache()
    spec = mujoco.MjSpec.from_file(str(mjcf_dir / cfg["xml"]))
    model = spec.compile()
    report: dict = {"bodies": {}, "joints": {}}

    # ---- the package and the MJCF describe the same robot
    from pxr import UsdPhysics
    rb = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    for name, p in rb.items():
        mass = p.GetAttribute("physics:mass").Get()
        b = model.body(name)
        report["bodies"][name] = {"mass_package": round(float(mass), 5), "mass_mjcf": round(float(model.body_mass[b.id]), 5)}
        if abs(mass - model.body_mass[b.id]) > 1e-3 * max(1.0, mass):
            raise SystemExit(f"{name}: the package's mass {mass} differs from the MJCF's {model.body_mass[b.id]}")
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.RevoluteJoint):
            continue
        j = UsdPhysics.RevoluteJoint(p)
        lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
        jm = model.joint(p.GetName())
        rec = {"range_deg_package": [round(lo, 3), round(hi, 3)]}
        if np.isfinite(lo) and np.isfinite(hi):
            rec["range_deg_mjcf"] = [round(float(v), 3) for v in np.degrees(model.jnt_range[jm.id])]
            if np.max(np.abs(np.radians([lo, hi]) - model.jnt_range[jm.id])) > 0.01:
                raise SystemExit(f"{p.GetName()}: the package's limits differ from the MJCF's")
        report["joints"][p.GetName()] = rec

    # ---- SimReady visuals, in each body's frame
    groups, _, _, _ = read(stage, by_body=True)
    Tw_inv = {n: np.linalg.inv(_rigid(np.array(xc.GetLocalToWorldTransform(p)).T, 1.0)) for n, p in rb.items()}
    path_name = {str(p.GetPath()): n for n, p in rb.items()}
    ref = _mjcf_meshes(spec)
    vis: dict = {}
    for (body, _), g in groups.items():
        n = path_name.get(body)
        if n is None:
            continue
        info = material_info(g["mat"])
        key = (tuple(round(float(v), 3) for v in info["rgba"]), round(info["rough"], 2), round(info["metal"], 2))
        V = np.concatenate(g["V"])
        vis.setdefault(n, {}).setdefault(key, []).append(V @ Tw_inv[n][:3, :3].T + Tw_inv[n][:3, 3])
    total = sum(len(v) for b in vis.values() for vs in b.values() for v in vs) / 3
    shutil.rmtree(out / "simready", ignore_errors=True)
    (out / "simready").mkdir(parents=True)
    listing = []
    for n, bycol in vis.items():
        allv = np.concatenate([v for vs in bycol.values() for v in vs])
        lo, hi = allv.min(0), allv.max(0)
        rec = report["bodies"][n]
        rec["simready_box"] = [lo.round(4).tolist(), hi.round(4).tolist()]
        if n in ref:
            rlo, rhi = ref[n].min(0), ref[n].max(0)
            rec["mjcf_box"] = [rlo.round(4).tolist(), rhi.round(4).tolist()]
            off = float(max(np.abs(lo - rlo).max(), np.abs(hi - rhi).max()))
            # The Lite3's MJCF gives all four hips one mesh (the front right one's); the package has
            # each hip's own: the others are it mirrored in y (left), x (hind) or both.
            for M in ([1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]):
                M = np.array(M)
                mlo, mhi = np.minimum(rlo * M, rhi * M), np.maximum(rlo * M, rhi * M)
                mirrored = float(max(np.abs(lo - mlo).max(), np.abs(hi - mhi).max()))
                if mirrored < off:
                    off, rec["mirrored_in_mjcf"] = mirrored, M.tolist()
            rec["box_offset_m"] = round(off, 4)
            if off > cfg.get("box_tol", BOX_TOL):
                raise SystemExit(f"{n}: the SimReady mesh doesn't sit where the MJCF's does ({off:.3f} m off)")
        for k, (key, vs) in enumerate(sorted(bycol.items(), key=lambda kv: -sum(len(v) for v in kv[1]))):
            V = np.concatenate(vs)
            tm = trimesh.Trimesh(V, np.arange(len(V)).reshape(-1, 3), process=True)
            tm.merge_vertices()
            nf = len(tm.faces)
            target = max(int(cfg["tris"] * nf / max(total, 1)), MIN_TRIS)
            if nf > target * 1.2:
                v2, f2 = fast_simplification.simplify(np.asarray(tm.vertices, np.float32),
                                                      np.asarray(tm.faces, np.int32), 1 - target / nf)
                tm = trimesh.Trimesh(v2, f2, process=True)
            if len(tm.faces) == 0:
                continue
            fn = f"{n}_{k}.obj"
            write_obj(out / "simready" / fn, np.asarray(tm.vertices), np.asarray(tm.faces))
            rgba, rough, metal = key
            listing.append({"body": n, "mesh": fn, "rgba": list(rgba), "roughness": rough, "metallic": metal,
                            "tris": int(len(tm.faces))})
            rec["visual_tris"] = rec.get("visual_tris", 0) + int(len(tm.faces))
    (out / "simready" / "visuals.json").write_text(json.dumps(listing, indent=1) + "\n")

    # ---- the maker's MJCF, unchanged, with all its meshes (so it loads on its own: the AI gets it)
    shutil.copy(mjcf_dir / cfg["xml"], out / cfg["xml"])
    meshdir = spec.meshdir or ""
    need = {model.mesh(model.geom_dataid[g]).name for g in range(model.ngeom)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (model.geom_contype[g] or model.geom_conaffinity[g])}
    report["collision_meshes"] = sorted(need)
    files = {m.file for m in spec.meshes}
    for f in files:
        (out / meshdir / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(mjcf_dir / meshdir / f, out / meshdir / f)
    report["mesh_files"] = sorted(files)
    report["visual_tris"] = sum(v["tris"] for v in listing)
    (out / "conversion.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dog", choices=list(DOGS))
    ap.add_argument("usd", type=pathlib.Path, help="the SimReady package's root USD file")
    ap.add_argument("mjcf", type=pathlib.Path, help="the dog's mjcf folder in deep_robotics_model")
    ap.add_argument("out", type=pathlib.Path)
    a = ap.parse_args(argv)
    r = convert(a.dog, a.usd, a.mjcf, a.out)
    print(json.dumps({k: v for k, v in r.items() if k != "joints"}, indent=1, default=float))


if __name__ == "__main__":
    main()
