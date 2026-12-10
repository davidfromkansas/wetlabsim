"""Convert a robot or gripper published as a SimReady USD package (SimReady Central on Hugging
Face) into a MuJoCo model, moving parts and all.

    python -m playground.tools.convert_simready_robot onrobot_rg2 <package's root usd> wetlabsim/assets/onrobot_rg2
    python -m playground.tools.convert_simready_robot robotiq_hand_e <package's root usd> wetlabsim/assets/robotiq_hand_e
    python -m playground.tools.convert_simready_robot agibot_g2 <package's root usd> wetlabsim/assets/agibot_g2

The packages (onrobot/simready-grippers onrobot_rg2: BSD-3-Clause; Robotiq-Official/simready-assets
Robotiq_Hand_E: CC BY 4.0; agibot-assets/simready-assets g2_omnipicker: Apache 2.0) are trees of
rigid bodies joined by USD Physics joints. Read from the package as published (the variants
below switched on):

- one MuJoCo body per rigid body, in the package's own tree, placed by its joint frames (so the
  model's zero pose is the package's zero pose); a part held by a fixed joint is a child body
  with no joint;
- each body's stated mass, centre of mass and inertia (USD Physics MassAPI);
- each joint's axis and limits, and where the package states them its MuJoCo properties
  (mjc:armature, mjc:damping, mjc:frictionloss);
- joints that follow another joint (the package's mimic joints: Newton's mimicJoint and
  mimicCoef, or PhysX's mimic gearing and offset) as MuJoCo joint equalities, so a gripper's
  linkage moves as the real one does from its one motor;
- a gripper's two fingers driven by its one motor through a tendon that splits the motor's force
  between them, the second finger kept in step by its mimic equality (as MuJoCo Menagerie drives
  the 2F-85); the joint equalities as stiff as Menagerie's (solref 0.005, solimp 0.95 0.99);
- each driven joint's position drive (stiffness and damping, per degree turned to per radian)
  and effort limit as a MuJoCo position actuator; velocity limits go to conversion.json;
- each body's collision shapes as the package asks (a convex hull, convex pieces for a convex
  decomposition, MuJoCo's own shape for a primitive; none for a collider the package switches
  off), with the package's collision filtering
  (filtered pairs, and no self-collision where the articulation switches it off) as contact
  excludes;
- the visual meshes in the package's own colours (one mesh per body and colour), simplified.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics

from .convert_fr3_duo import _body_mass, _fmt
from .convert_simready import (_hulls, _quat, _rigid, combine_inertia, material_info, open_stage, read,
                               write_obj)

# Per package: the variants to switch on and the visual triangle budget per body.
PACKAGES = {
    # OnRobot RG2: one motor (finger_joint) drives both fingers' parallel linkages (mimic joints).
    # Each finger is a parallelogram (outer and inner proximal links, the finger base); the package
    # holds it shut with mimic joints only, so here the inner link is pinned to the finger base
    # (a connect equality where the two meet, found from the package's own linkage motion), as
    # MuJoCo Menagerie closes the 2F-85's linkage.
    "onrobot_rg2": {"variants": {"Physics": "physx_parallel_grip", "Newton": "Disabled"}, "tris": 6000,
                    "loops": [("right_finger_base_link", "right_inner_proximal_finger_link",
                               ["right_finger_base_joint", "right_inner_proximal_finger_joint"]),
                              ("left_finger_base_link", "left_inner_proximal_finger_link",
                               ["left_finger_base_joint", "left_inner_proximal_finger_joint"])],
                    "split": ("finger_joint", "left_outer_proximal_finger_joint"),
                    # its colliders ask for a convex decomposition (PhysX's own, no settings stated):
                    # CoACD's, at most 6 pieces a link (24 a link made 330 contacts between the fingertips)
                    "pieces": (0.08, 6),
                    # The package states no rotor inertia for the finger motor, and without one its
                    # linkage (a few grams) can't follow the drive's gains at MuJoCo's time step:
                    # the 2F-85's driver joint armature from MuJoCo Menagerie, on both fingers' drivers.
                    "armature": {"finger_joint": 0.005, "left_outer_proximal_finger_joint": 0.005},
                    # start as the file is saved (60 degrees open): at the joints' zero the fingertip
                    # pads would start inside each other
                    "start_as_saved": True},
    # Robotiq Hand-E: two sliding fingers, the right one following the left (50 mm stroke, standard tips).
    "robotiq_hand_e": {"variants": {"Physics": "PhysX", "Stroke": "Stroke50", "FingertipMount": "Outside",
                                    "Fingertip": "Std"}, "tris": 6000,
                       "split": ("left_finger_joint", "right_finger_joint")},
    # AgiBot G2 with OmniPicker grippers: AgiBot's own MuJoCo physics layer.
    # Two of its links (body_link4, head_link1) state inertias no rigid body can have (A + B < C):
    # MuJoCo's compiler option balanceinertia makes them physical.
    "agibot_g2": {"variants": {"Physics": "physics"}, "tris": 5000, "balanceinertia": True},
}
AXES = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}


def _frame(pos, rot) -> np.ndarray:
    T = np.eye(4)
    if rot is not None:
        q = np.array([rot.GetReal(), *rot.GetImaginary()], float)
        import mujoco
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
        T[:3, :3] = R.reshape(3, 3)
    if pos is not None:
        T[:3, 3] = np.array(pos, float)
    return T


def _get(prim, a):
    at = prim.GetAttribute(a)
    return at.Get() if at else None


def _mimic(prim):
    """(reference joint path, c0, c1) for a joint that follows another: q = c0 + c1 * q_ref."""
    r = prim.GetRelationship("newton:mimicJoint")
    if r and r.GetTargets():
        return str(r.GetTargets()[0]), float(_get(prim, "newton:mimicCoef0") or 0.0), float(_get(prim, "newton:mimicCoef1") or 1.0)
    for ax in ("rotX", "rotY", "rotZ", "transX", "transY", "transZ"):
        r = prim.GetRelationship(f"physxMimicJoint:{ax}:referenceJoint")
        if r and r.GetTargets():
            # PhysX: q + gearing * q_ref + offset = 0
            g = float(_get(prim, f"physxMimicJoint:{ax}:gearing") or 0.0)
            o = float(_get(prim, f"physxMimicJoint:{ax}:offset") or 0.0)
            return str(r.GetTargets()[0]), -o, -g
    return None


def _loop_anchor(xml, out, name, b1, b2, eq):
    """Where body2 meets body1 (in body1's frame): the point of body1 that keeps still in body2's
    frame as the package's linkage moves (its mimic joints set the motion)."""
    import mujoco
    ET.indent(xml)
    tmp = out / f".{name}_loop.xml"
    tmp.write_text(ET.tostring(xml, encoding="unicode"))
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    d = mujoco.MjData(m)
    A, B = [], []
    for ref in {e[1] for e in eq}:
        j = m.joint(ref).id
        lo, hi = m.jnt_range[j]
        for q in np.linspace(lo, hi, 9):
            d.qpos[:] = 0
            d.qpos[m.jnt_qposadr[j]] = q
            for j1, j2, c0, c1 in eq:
                if j2 == ref:
                    d.qpos[m.joint(j1).qposadr[0]] = c0 + c1 * q
            mujoco.mj_kinematics(m, d)
            i1, i2 = m.body(b1).id, m.body(b2).id
            R1, R2 = d.xmat[i1].reshape(3, 3), d.xmat[i2].reshape(3, 3)
            # x1 + R1 p = x2 + R2 c  ->  R1 p - R2 c = x2 - x1
            A.append(np.hstack([R1, -R2]))
            B.append(d.xpos[i2] - d.xpos[i1])
    sol, res, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(B), rcond=None)
    err = np.abs(np.vstack(A) @ sol - np.concatenate(B)).max()
    assert err < 1e-4, f"{b1}/{b2}: no fixed meeting point (error {err:.2g} m)"
    return sol[:3]


def convert(name: str, usd: pathlib.Path, out: pathlib.Path) -> dict:
    import fast_simplification
    cfg = PACKAGES[name]
    stage = open_stage(usd)
    root = stage.GetDefaultPrim()
    for vs, sel in cfg["variants"].items():
        if vs in root.GetVariantSets().GetNames():
            root.GetVariantSet(vs).SetVariantSelection(sel)
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    xc = UsdGeom.XformCache()
    W = lambda path: np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
    rb = {str(p.GetPath()): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    bname = {p: rb[p].GetName() for p in rb}
    assert len(set(bname.values())) == len(bname), "rigid body names must be unique"

    # ---- the tree: each body's joint to its parent
    joints, parent_of, jointed = {}, {}, set()
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        if not b1 or b1[0] not in rb or not b0 or b0[0] not in rb:
            continue                     # the root's joint to the world
        kind = {"PhysicsRevoluteJoint": "hinge", "PhysicsPrismaticJoint": "slide",
                "PhysicsFixedJoint": None}.get(p.GetTypeName(), "skip")
        if kind == "skip":
            continue
        assert b1[0] not in parent_of, f"{b1[0]} has two parent joints"
        if b0[0] in rb and not _get(p, "physics:collisionEnabled"):
            jointed.add(frozenset((b0[0], b1[0])))
        parent_of[b1[0]] = b0[0]
        joints[b1[0]] = (p, kind)
    roots = [p for p in rb if p not in parent_of]
    assert len(roots) == 1, f"one root expected, got {roots}"
    order = []

    def walk(p):
        order.append(p)
        for c in [c for c, par in parent_of.items() if par == p]:
            walk(c)
    walk(roots[0])

    Tsaved = {p: _rigid(W(p), mpu) for p in rb}          # each body's frame as the file has it
    Tinv = {p: np.linalg.inv(t) for p, t in Tsaved.items()}
    # A collider the package switches off (physics:collisionEnabled = false) doesn't collide:
    # leave it out (set inactive on the stage in memory; its looks stay with the visual meshes).
    off = [p for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
           if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetAttribute("physics:collisionEnabled").HasAuthoredValue()
           and not p.GetAttribute("physics:collisionEnabled").Get()]
    off_paths = {str(p.GetPath()) for p in off}
    groups, colliders, _, _ = read(stage, by_body=True)
    if off_paths:
        colliders = [c for c in colliders if c.get("path") not in off_paths]


    (out / "assets").mkdir(parents=True, exist_ok=True)
    for f in (out / "assets").glob("*.obj"):
        f.unlink()
    xml = ET.Element("mujoco", model=name)
    comp = ET.SubElement(xml, "compiler", angle="radian", meshdir="assets", autolimits="true")
    if cfg.get("balanceinertia"):
        comp.set("balanceinertia", "true")
    top = ET.SubElement(xml, "default")
    ET.SubElement(top, "mesh", inertia="shell")       # every body states its own inertia
    default = ET.SubElement(top, "default", {"class": name})
    ET.SubElement(default, "general", dyntype="none", biastype="affine")
    ET.SubElement(ET.SubElement(default, "default", {"class": "visual"}), "geom",
                  type="mesh", contype="0", conaffinity="0", group="2")
    ET.SubElement(ET.SubElement(default, "default", {"class": "collision"}), "geom", group="3")
    asset = ET.SubElement(xml, "asset")
    report: dict = {"bodies": {}, "joints": {}, "mimic": {}}
    if off_paths:
        report["colliders_switched_off"] = sorted(off_paths)

    # ---- visual meshes: one per body and colour
    mats: dict = {}
    vis: dict = {p: {} for p in rb}
    for (body, _), g in groups.items():
        if body not in rb:
            continue
        info = material_info(g["mat"])
        key = (tuple(round(float(v), 3) for v in info["rgba"]), round(info["rough"], 2), round(info["metal"], 2))
        V = np.concatenate(g["V"])
        vis[body].setdefault(key, []).append((Tinv[body][:3, :3] @ V.T).T + Tinv[body][:3, 3])
    geoms: dict = {p: [] for p in rb}
    for p, bycol in vis.items():
        n = bname[p]
        total = sum(len(v) for vs in bycol.values() for v in vs) / 3
        for k, (key, vs) in enumerate(sorted(bycol.items(), key=lambda kv: -sum(len(v) for v in kv[1]))):
            V = np.concatenate(vs)
            tm = trimesh.Trimesh(V, np.arange(len(V)).reshape(-1, 3), process=True)
            tm.merge_vertices()
            nf = len(tm.faces)
            target = max(int(cfg["tris"] * nf / max(total, 1)), 60)
            if nf > target * 1.2 and nf > 400:
                v2, f2 = fast_simplification.simplify(np.asarray(tm.vertices, np.float32),
                                                      np.asarray(tm.faces, np.int32), 1 - target / nf)
                tm = trimesh.Trimesh(v2, f2, process=True)
            if len(tm.faces) == 0:
                continue
            rgba, rough, metal = key
            if key not in mats:
                mats[key] = f"c{len(mats)}"
                ET.SubElement(asset, "material", name=mats[key], rgba=_fmt(rgba, 3),
                              specular=f"{0.5 if metal < 0.5 else 0.8:.2g}", shininess=f"{max(0.0, 1 - rough):.2g}",
                              reflectance=f"{0.1 * metal:.2g}")
            fn = f"{n}_{k}.obj"
            write_obj(out / "assets" / fn, np.asarray(tm.vertices), np.asarray(tm.faces))
            ET.SubElement(asset, "mesh", name=fn[:-4], file=fn)
            geoms[p].append((fn[:-4], mats[key]))
            report["bodies"].setdefault(n, {"visual_tris": 0})["visual_tris"] += len(tm.faces)

    # ---- collision shapes, as the package asks for each collider
    col: dict = {p: [] for p in rb}
    for p in rb:
        mine = [c for c in colliders if c["body"] == p]
        if not mine:
            continue
        meshes, approx = [], []
        for c in mine:
            m = c["mesh"].copy()
            m.apply_transform(Tinv[p])
            meshes.append(m)
            if c.get("prim"):
                approx.append({**c["prim"], "T": Tinv[p] @ c["prim"]["T"]})
            else:
                approx.append(c["approx"])
        parts = _hulls(meshes, approx, out / "assets", f"{bname[p]}_", [{}] * len(meshes),
                       cfg.get("pieces", (0.04, 24)))
        for part in parts:
            if "mesh" in part:
                ET.SubElement(asset, "mesh", name=part["mesh"][:-4], file=part["mesh"])
            col[p].append(part)

    # ---- the bodies, placed by their joint frames (zero pose)
    world = ET.SubElement(xml, "worldbody")
    elems = {}
    eq = []
    for p in order:
        n = bname[p]
        par = parent_of.get(p)
        attrs = {"name": n}
        joint = None
        if par is None:
            attrs["childclass"] = name
            P = world
        else:
            P = elems[par]
            jp, kind = joints[p]
            F0 = _frame(_get(jp, "physics:localPos0"), _get(jp, "physics:localRot0"))
            F1 = _frame(_get(jp, "physics:localPos1"), _get(jp, "physics:localRot1"))
            F0[:3, 3] *= mpu
            F1[:3, 3] *= mpu
            rel = F0 @ np.linalg.inv(F1)            # the child in its parent, joint at zero
            state = None
            if kind:
                st_ = _get(jp, f"state:{'angular' if kind == 'hinge' else 'linear'}:physics:position")
                state = float(st_) * (math.pi / 180 if kind == "hinge" else mpu) if st_ else None
            if cfg.get("start_as_saved") and state is not None:
                # The package's saved joint state as the joint's reference (MuJoCo's qpos0): the
                # body where the file has it, which is where the joint frames put it at that state.
                ax = AXES[_get(jp, "physics:axis") or "X"]
                J = np.eye(4)
                if kind == "hinge":
                    import mujoco
                    qq = np.zeros(4)
                    mujoco.mju_axisAngle2Quat(qq, ax, state)
                    Rm = np.zeros(9)
                    mujoco.mju_quat2Mat(Rm, qq)
                    J[:3, :3] = Rm.reshape(3, 3)
                else:
                    J[:3, 3] = ax * state
                rel_s = F0 @ J @ np.linalg.inv(F1)
                saved = Tinv[par] @ Tsaved[p]
                assert np.abs(rel_s - saved).max() < 1e-4, f"{jp.GetName()}: saved pose isn't its joint state"
                rel = saved
            attrs["pos"], attrs["quat"] = _fmt(rel[:3, 3]), _fmt(_quat(rel[:3, :3]))
            if kind:
                axis = F1[:3, :3] @ AXES[_get(jp, "physics:axis") or "X"]
                jn = jp.GetName()
                joint = {"name": jn, "type": kind, "pos": _fmt(F1[:3, 3]), "axis": _fmt(axis.round(9))}
                if cfg.get("start_as_saved") and state:
                    joint["ref"] = f"{state:.6g}"
                lo, hi = _get(jp, "physics:lowerLimit"), _get(jp, "physics:upperLimit")
                unit = math.pi / 180 if kind == "hinge" else mpu
                rec = {"type": kind}
                if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and hi > lo:
                    joint["range"] = _fmt([lo * unit, hi * unit])
                    rec["range"] = [lo * unit, hi * unit]
                if jn in cfg.get("armature", {}):
                    joint["armature"] = f"{cfg['armature'][jn]:.6g}"
                    rec["armature"] = cfg["armature"][jn]
                for k in ("armature", "damping", "frictionloss"):
                    v = _get(jp, f"mjc:{k}")
                    if v is not None:
                        joint[k] = f"{float(v):.6g}"
                        rec[k] = float(v)
                vmax = _get(jp, "physxJoint:maxJointVelocity")
                if vmax is not None:
                    rec["velocity"] = float(vmax) * unit
                dk = "angular" if kind == "hinge" else "linear"
                if jp.HasAPI(UsdPhysics.DriveAPI, dk):
                    g = lambda a: _get(jp, f"drive:{dk}:physics:{a}")
                    rec["drive"] = {"kp": float(g("stiffness") or 0) / unit, "kv": float(g("damping") or 0) / unit,
                                    "effort": float(g("maxForce")) if g("maxForce") is not None and math.isfinite(g("maxForce")) else None}
                mm = _mimic(jp)
                if mm:
                    ref = stage.GetPrimAtPath(mm[0]).GetName()
                    eq.append((jn, ref, mm[1] * unit, mm[2]))
                    report["mimic"][jn] = {"follows": ref, "c0": mm[1] * unit, "c1": mm[2]}
                    rec.pop("drive", None)       # a follower is moved by its reference's motor
                report["joints"][jn] = rec
        e = ET.SubElement(P, "body", attrs)
        elems[p] = e
        props = _body_mass(rb[p], W(p))
        if props is not None:
            m, c, I = props
            props = (m, c * mpu if mpu != 1 else c, I * mpu ** 2 if mpu != 1 else I)
            inert = combine_inertia([props], Tinv[p])
            ET.SubElement(e, "inertial", pos=_fmt(inert["pos"]), quat=_fmt(inert["quat"]),
                          mass=f"{inert['mass']:.6g}", diaginertia=_fmt(np.maximum(inert["diaginertia"], 1e-9)))
            report["bodies"].setdefault(n, {})["mass"] = round(inert["mass"], 5)
        if joint:
            ET.SubElement(e, "joint", joint)
        for mesh, mat in geoms[p]:
            ET.SubElement(e, "geom", {"class": "visual", "mesh": mesh, "material": mat})
        for k, part in enumerate(col[p]):
            ga = {"class": "collision", "name": f"{n}_collision_{k}"}
            if "mesh" in part:
                ga.update(type="mesh", mesh=part["mesh"][:-4])
            else:
                ga.update(type=part["shape"], size=_fmt(part["size"]), pos=_fmt(part["pos"]), quat=_fmt(part["quat"]))
            ET.SubElement(e, "geom", ga)

    # ---- the package's collision filtering (filtered pairs), as contact excludes
    contact = ET.SubElement(xml, "contact")
    seen = set()
    # USD Physics: the two bodies of a joint don't collide unless the joint says so
    for pair in sorted(jointed, key=sorted):
        a_, b_ = sorted(pair)
        seen.add(pair)
        ET.SubElement(contact, "exclude", body1=bname[a_], body2=bname[b_])
    for p in order:
        r = rb[p].GetRelationship("physics:filteredPairs")
        for t in (r.GetTargets() if r else []):
            t = str(t)
            if t in rb and t != p and frozenset((p, t)) not in seen:
                seen.add(frozenset((p, t)))
                ET.SubElement(contact, "exclude", body1=bname[p], body2=bname[t])
    # The articulation's own self-collision switch (Newton's selfCollisionEnabled, PhysX's
    # enabledSelfCollisions): off means no two of the robot's bodies collide with each other.
    art = next((p for p in order if rb[p].HasAPI(UsdPhysics.ArticulationRootAPI)), None)
    selfcol = [_get(rb[art], a) for a in ("newton:selfCollisionEnabled", "physxArticulation:enabledSelfCollisions")
               if art and rb[art].GetAttribute(a) and rb[art].GetAttribute(a).HasAuthoredValue()]
    if selfcol and not any(selfcol):
        solid = [p for p in order if col[p]]
        for i, p in enumerate(solid):
            for t in solid[i + 1:]:
                if frozenset((p, t)) not in seen:
                    seen.add(frozenset((p, t)))
                    ET.SubElement(contact, "exclude", body1=bname[p], body2=bname[t])
        report["self_collision"] = False
    if not len(contact):
        xml.remove(contact)

    # ---- mimic joints: joint equalities (q = c0 + c1 * q_ref)
    loops = cfg.get("loops", [])
    dropped = {j for _, _, js in loops for j in js}
    stiff = {"solimp": "0.95 0.99 0.001", "solref": "0.005 1"}
    if eq or loops:
        e_ = ET.SubElement(xml, "equality")
        for j1, j2, c0, c1 in eq:
            if j1 in dropped:
                continue
            ET.SubElement(e_, "joint", joint1=j1, joint2=j2, polycoef=_fmt([c0, c1, 0, 0, 0]), **stiff)
        for b1, b2, _ in loops:
            anchor = _loop_anchor(xml, out, name, b1, b2, eq)
            ET.SubElement(e_, "connect", body1=b1, body2=b2, anchor=_fmt(anchor), **stiff)
            report.setdefault("loops", []).append({"body1": b1, "body2": b2, "anchor": [round(float(v), 6) for v in anchor]})
    split = cfg.get("split")
    if split:
        t = ET.SubElement(ET.SubElement(xml, "tendon"), "fixed", name="split")
        for jn in split:
            ET.SubElement(t, "joint", joint=jn, coef="0.5")

    # ---- position actuators with the package's drive gains and effort limits
    act = ET.SubElement(xml, "actuator")
    for jn, j in report["joints"].items():
        d = j.get("drive")
        if not d or not d["kp"]:
            continue
        a = {"class": name, "name": jn, "gainprm": f"{d['kp']:.6g}",
             "biasprm": f"0 {-d['kp']:.6g} {-d['kv']:.6g}"}
        if split and jn == split[0]:
            a["tendon"] = "split"       # the tendon's length is the fingers' mean: the same units
        else:
            a["joint"] = jn
        if "range" in j:
            a["ctrlrange"] = _fmt(j["range"])
        if d["effort"]:
            a["forcerange"] = _fmt([-d["effort"], d["effort"]])
        ET.SubElement(act, "general", a)
    if not len(act):
        xml.remove(act)
    ET.indent(xml)
    (out / f"{name}.xml").write_text(ET.tostring(xml, encoding="unicode") + "\n")
    (out / "conversion.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(PACKAGES))
    ap.add_argument("usd", type=pathlib.Path, help="the package's root USD file")
    ap.add_argument("out", type=pathlib.Path)
    a = ap.parse_args(argv)
    r = convert(a.name, a.usd, a.out)
    print(json.dumps({k: v for k, v in r.items() if k != "bodies"}, indent=1, default=float))


if __name__ == "__main__":
    main()
