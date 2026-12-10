"""The playground's world: the robot cell's simulator (wetlabsim.sim.Sim) with a scene the
user builds, a pause button, and a free camera for the main view.

Physics, the robot controller, its sensors and cameras are the robot cell's own, so an
agent drives the Franka here exactly as it does in the wet lab evals.
"""
from __future__ import annotations

import copy
import ctypes
import gc
import io
import math
import threading
import time

import mujoco
import numpy as np
from PIL import Image

from wetlabsim import scene as WS
from wetlabsim import tasks as WT
from wetlabsim.sim import Arm, Humanoid, Mobile, Quadruped, RobotError, Sim, TwoArm

from . import catalog, tron
from . import settings as ST
from . import libero as LB
from . import wetrobo as WR
from . import world as W
from . import conveyor as CV
from . import readout as RD

VIEW_W, VIEW_H = 1280, 800      # default size of the main view
MAX_W, MAX_H = 1920, 1200        # the scene's offscreen buffer (offwidth/offheight)
SOFT_MAX = 3       # soft objects a lab may hold: each is many bodies and contacts (see world._add_soft)
# How far from a robot's base centre nothing may be dropped: its base (a Franka's is 0.2 m across,
# a UR5e's 0.15 m) stands there. Objects nearer than that would sit inside it.
BASE_RADIUS = 0.11
LIFT_MAX = 1.0    # how high (m) an object can be lifted off what it stands on, with Move
OVERLAP_OK = 0.01  # how far (m) a moved thing may sink into another (resting contact, rounded shapes)
FOVY = 45.0        # the free camera's vertical field of view (MuJoCo's default)


def _ray_flex(m, d, f: int, p0, dn):
    """Where a ray (unit direction) first meets a flex: its triangles (2D), or within a few mm
    of its segments (1D). None if it misses."""
    a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
    dim, ea, en = int(m.flex_dim[f]), int(m.flex_elemdataadr[f]), int(m.flex_elemnum[f])
    V = d.flexvert_xpos[a:a + n]
    E = m.flex_elem[ea:ea + en * (dim + 1)].reshape(en, dim + 1)
    if dim == 3:   # a solid: the faces of its tetrahedra
        E = np.vstack([E[:, [0, 1, 2]], E[:, [0, 1, 3]], E[:, [0, 2, 3]], E[:, [1, 2, 3]]])
        dim = 2
    if dim == 2:   # Moller-Trumbore, all triangles at once
        A, B, C = V[E[:, 0]], V[E[:, 1]], V[E[:, 2]]
        e1, e2 = B - A, C - A
        h = np.cross(dn, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
        sv = p0 - A
        u = np.einsum("ij,ij->i", sv, h) * inv
        q = np.cross(sv, e1)
        v = (q @ dn) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        return float(t[hit].min()) if hit.any() else None
    A, B = V[E[:, 0]], V[E[:, -1]]
    ts = np.linspace(0, 1, 9)[:, None, None]
    P = A[None] + ts * (B - A)[None] - p0          # points along each segment
    t = P @ dn
    r = np.linalg.norm(P - t[..., None] * dn, axis=2)
    near = (t > 0) & (r < m.flex_radius[f] + 0.005)
    return float(t[near].min()) if near.any() else None


def _release_memory():
    """Hand the last model's memory back to the system. A big scene's model is hundreds of MB
    and every edit compiles a new one; the C library otherwise keeps each freed one's pages
    (glibc's malloc_trim returns them), and a scene built piece by piece grew past 12 GB."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):       # not glibc (macOS): nothing to do
        pass


class PlaygroundSim(Sim):
    def __init__(self, placed: list[W.Placed] | None = None, robot: str = "franka",
                 stations: list[W.Station] | None = None, settings: dict | None = None, **kw):
        self.settings = settings or {}           # the session's scene settings (playground/settings.py)
        self.placed = placed if placed is not None else W.default_scene()
        self.stations = stations if stations is not None else W.default_stations()
        self._uid = 0
        self.scene_mode = "free"                      # or "wetlab"
        self.wetlab_task: str | None = None     # Wet Lab: the bench task (wetlabsim.tasks) laid out
        self.checkers: dict[str, LB.Checker] = {}     # each LIBERO station's goal check
        self._burners: dict[str, dict] = {}           # each LIBERO station's stove burners (site ids)
        self._rooms: dict[str, tuple] = {}            # each LIBERO station's room frame as last built
        self.active_station = self.stations[0].uid if self.stations else None   # the station the page is looking at
        # Who last moved each object (owner key, see _owner_key): "user" or a run's token. Reset
        # only takes back what that robot's last run moved and nobody moved after it.
        self.touched: dict[str, str] = {}
        super().__init__(robot=robot, **kw)
        self.paused = False                     # the world plays unless someone pauses it
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.0, 0.85]
        cam.distance, cam.azimuth, cam.elevation = 2.8, 145.0, -28.0
        self.view = cam
        self._glide: dict | None = None         # where the camera is gliding to
        self.view_gen = 0                       # counts the server's own camera moves (presets, framing a station)
        self.view_size = (VIEW_W, VIEW_H)
        self.overlay: list[dict] = []           # ghost and highlight shapes for the main view
        self.zone: list[dict] = []              # where a described scene is being built (scenegen)
        self.selected: str | None = None        # uid of the selected object
        self._frame = (0, b"")                  # (sequence, jpeg) of the latest main view
        self._frame_cv = threading.Condition()
        self._viewers = 0
        self._last_view_req = 0.0

    # ------------------------------------------------------------- scene
    def _make_model(self) -> mujoco.MjModel:
        if self.scene_mode == "wetlab":
            m = WS.build_model(self.robot)          # the robot cell's own bench
            # Room for the main view's largest size (offscreen buffer only; physics unchanged).
            m.vis.global_.offwidth = max(m.vis.global_.offwidth, MAX_W)
            m.vis.global_.offheight = max(m.vis.global_.offheight, MAX_H)
            return m
        return W.build(self.placed, self.stations, self.settings)

    def _make_arms(self) -> dict[str, Arm]:
        if self.scene_mode == "free":
            return {st.uid: self._arm_class(st.robot)(self, st.robot, st.prefix, st.uid) for st in self.stations}
        return {"robot": Arm(self, self.robot)}

    @staticmethod
    def _arm_class(robot: str):
        P = WS.ROBOTS[robot]
        if P.get("legged"):
            return Quadruped
        return Humanoid if P.get("humanoid") else Mobile if P.get("mobile") else TwoArm if P.get("sides") else Arm

    def station(self, uid: str | None = None) -> W.Station | None:
        uid = uid or self.active_station
        return next((s for s in self.stations if s.uid == uid), None)

    def arm_of(self, uid: str | None) -> Arm:
        """A station's robot (free play), or the scene's one robot (Wet Lab)."""
        if self.scene_mode != "free":
            return self.arm
        a = self.arms.get(uid or self.active_station)
        if a is None:
            raise RobotError(f"no station {uid!r}")
        return a

    def _index(self):
        super()._index()
        m = self.m
        # A one-arm robot's front camera (world.front_pose) is the station's, like its overhead
        # one: the robot has it where its station built one (not in a LIBERO room).
        for a in self.arms.values():
            if type(a) is Arm and self.scene_mode == "free":
                for k in ("front", "right"):    # "right": world.TWO_SIDE_CAMS robots only
                    cam = a.prefix + k
                    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam) >= 0:
                        a.P["cameras"] = {**a.P["cameras"], k: cam}
                    else:
                        a.P["cameras"].pop(k, None)
        self.robot_bodies = set().union(*(a.bodies for a in self.arms.values()))
        self.body_station = {}
        for uid, a in self.arms.items():
            for b in a.bodies:
                self.body_station[b] = uid
        self.body_uid = {}
        self.stand_bodies = {}
        self.checkers, self._burners = {}, {}
        # Balances that weigh (readout.py): read every physics step, shown on their screens.
        self.readouts = RD.Readouts(m, self.placed) if self.scene_mode != "wetlab" else None
        self.after_step = self.readouts.step if self.readouts and self.readouts.items else None
        if self.scene_mode == "wetlab":
            return
        for st in self.stations:
            if st.libero:
                # the whole room is the station's (picking any of it picks the station)
                for b in range(1, m.nbody):
                    if m.body(b).name.startswith(st.prefix) and b not in self.robot_bodies:
                        self.body_station[b] = st.uid
                ck = self.checkers[st.uid] = LB.Checker(m, LB.task(st.task), st.prefix, *W.libero_origin(st))
                # A stove's burner glows only while the stove is on (LIBERO's visual cue).
                burners = self._burners[st.uid] = {}
                for n in ck.lit_burners(self.d):
                    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, st.prefix + n + "_burner")
                    if sid >= 0:
                        burners[n] = sid
                        m.site_rgba[sid, 3] = 0.0
                continue
            if not st.bare:
                self.body_station[m.body(f"obj_{W.table_uid(st)}").id] = st.uid
            for k in range(len(st.stands())):     # its stand picks as its robot
                b = m.body(f"{st.prefix}stand{k}").id
                self.stand_bodies.setdefault(st.uid, set()).add(b)
                self.body_station[b] = st.uid
        self.flex_uid = {}
        for p in self.placed:
            self.body_uid[m.body(f"obj_{p.uid}").id] = p.uid
            for b in W.part_bodies(m, p.uid):         # a jointed item's other parts
                self.body_uid[b] = p.uid
            f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, f"obj_{p.uid}")
            if f >= 0:
                self.flex_uid[f] = p.uid

    def _swap_model(self):
        """Build the scene for the current mode from scratch and start it over."""
        with self.lock:
            self.m = self._make_model()
            self.d = mujoco.MjData(self.m)
            self._cap_rgba0 = {}                # a fresh model has its own colours
            self._index()
            self.selected = None
            self._model_ver += 1
            self.reset()
            self.paused = True

    def merge_settings(self, more: dict):
        """A ready-made scene's own scene settings (scenegen.PRESETS), added to the session's:
        the person's own changes stay. They take effect at the next rebuild (the scene's first
        station), and show in Scene settings like any other change."""
        with self.lock:
            out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.settings.items()}
            for group, vals in more.items():
                out[group] = {**vals, **out.get(group, {})}
            self.settings = out

    def apply_settings(self, settings: dict):
        """New scene settings: the lab is compiled with them (first, so a combination MuJoCo
        refuses changes nothing) and starts over from where everything started."""
        if self.scene_mode != "free":
            raise RobotError("scene settings are for free play")
        m = W.build(self.placed, self.stations, settings)      # raises if MuJoCo refuses them
        with self.lock:
            was = self.paused
            self.settings = settings
            self.m = m
            self.d = mujoco.MjData(m)
            self._cap_rgba0 = {}
            self._index()
            self.selected = None
            self._model_ver += 1
            self.reset()
            self.paused = was

    # ------------------------------------------- one station, back to a moment
    def station_snapshot(self, uid: str) -> dict:
        """This station's robot and every loose object on its table, as they are now (for
        repeat runs: each run starts from here; the rest of the lab carries on)."""
        with self.lock:
            m, d = self.m, self.d
            st, arm = self.station(uid), self.arm_of(uid)
            roots = {int(m.body_rootid[b]) for b in arm.bodies}
            if st.libero:              # the room's loose objects and fixtures
                roots |= {int(m.body_rootid[b]) for b in range(1, m.nbody) if m.body(b).name.startswith(st.prefix)}
            for p in self.placed:
                b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{p.uid}")
                if b >= 0 and st.holds(float(d.xpos[b][0]), float(d.xpos[b][1]), 0.05):
                    pre = f"obj_{p.uid}"
                    roots |= {int(m.body_rootid[k]) for k in range(m.nbody)
                              if (m.body(k).name == pre or m.body(k).name.startswith(pre + "__"))}
            qpos, qvel = [], []
            for j in range(m.njnt):
                if int(m.body_rootid[m.jnt_bodyid[j]]) not in roots:
                    continue
                t = m.jnt_type[j]
                nq = 7 if t == mujoco.mjtJoint.mjJNT_FREE else 4 if t == mujoco.mjtJoint.mjJNT_BALL else 1
                nv = 6 if t == mujoco.mjtJoint.mjJNT_FREE else 3 if t == mujoco.mjtJoint.mjJNT_BALL else 1
                qpos += list(range(m.jnt_qposadr[j], m.jnt_qposadr[j] + nq))
                qvel += list(range(m.jnt_dofadr[j], m.jnt_dofadr[j] + nv))
            # Soft objects: their flex vertices' bodies (in the same trees) are covered above.
            # The same joints by name too, so Reset still works after the lab has been rebuilt.
            named = {}
            for j in range(m.njnt):
                if int(m.body_rootid[m.jnt_bodyid[j]]) in roots and m.joint(j).name:
                    t = m.jnt_type[j]
                    nq = 7 if t == mujoco.mjtJoint.mjJNT_FREE else 4 if t == mujoco.mjtJoint.mjJNT_BALL else 1
                    a = m.jnt_qposadr[j]
                    named[m.joint(j).name] = d.qpos[a:a + nq].copy()
            return {"ver": self._model_ver, "uid": uid, "qpos_i": qpos, "qpos": d.qpos[qpos].copy(),
                    "qvel_i": qvel, "qvel": d.qvel[qvel].copy(), "arm": arm.snapshot(),
                    "robot": st.robot, "named": named}

    def restore_station(self, snap: dict) -> bool:
        """Put a station back as station_snapshot saw it. False if the lab has been rebuilt
        since (its numbering may have changed)."""
        with self.lock:
            if snap["ver"] != self._model_ver or self.arms.get(snap["uid"]) is None:
                return False
            m, d = self.m, self.d
            d.qpos[snap["qpos_i"]] = snap["qpos"]
            d.qvel[snap["qvel_i"]] = 0.0
            arm = self.arms[snap["uid"]]
            arm.restore(snap["arm"])
            arm.reset_state()
            arm.motion = None
            mujoco.mj_forward(m, d)
            return True

    def reset_station(self, snap: dict) -> str | None:
        """Reset (the robot's menu): its robot and table back to the moment its last run
        started. Works by joint name if the lab has been rebuilt since; objects added after
        stay where they are. An error in plain words, or None."""
        uid = snap["uid"]
        st, arm = self.station(uid), self.arms.get(uid)
        if st is None or arm is None:
            return "This robot is no longer in the lab."
        if snap.get("robot") and st.robot != snap["robot"]:
            return "This robot was swapped since its last run, so there's nothing to go back to."
        if self.restore_station(snap):
            return None
        with self.lock:
            m, d = self.m, self.d
            for name, v in (snap.get("named") or {}).items():
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
                if j < 0:
                    continue
                t = m.jnt_type[j]
                nq = 7 if t == mujoco.mjtJoint.mjJNT_FREE else 4 if t == mujoco.mjtJoint.mjJNT_BALL else 1
                nv = 6 if t == mujoco.mjtJoint.mjJNT_FREE else 3 if t == mujoco.mjtJoint.mjJNT_BALL else 1
                if len(v) != nq:
                    continue
                d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + nq] = v
                d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + nv] = 0.0
            try:
                arm.restore(snap["arm"])
            except (ValueError, KeyError, IndexError):
                pass
            arm.reset_state()
            arm.motion = None
            mujoco.mj_forward(m, d)
        return None

    # ------------------------------------- the whole lab: what a robot's run changed
    @staticmethod
    def _jnt_size(t) -> tuple[int, int]:
        if t == mujoco.mjtJoint.mjJNT_FREE:
            return 7, 6
        if t == mujoco.mjtJoint.mjJNT_BALL:
            return 4, 3
        return 1, 1

    @staticmethod
    def _owner_key(m, root: int) -> str:
        """Which object a top-level body belongs to: a placed object's uid (its moving parts
        included), or the body's own name (a LIBERO room's objects)."""
        name = m.body(root).name or f"#{root}"
        return name[4:].split("__")[0] if name.startswith("obj_") else name

    def scene_snapshot(self) -> dict:
        """Every joint in the lab that isn't a robot's (loose objects, their lids, doors and
        drawers, LIBERO rooms' objects) as it is now, by name and by place, and which station's
        table each object stands on."""
        with self.lock:
            m, d = self.m, self.d
            bots = set()
            for a in self.arms.values():
                bots |= {int(m.body_rootid[b]) for b in a.bodies}
            joints, where = [], {}
            for j in range(m.njnt):
                r = int(m.body_rootid[m.jnt_bodyid[j]])
                if r == 0 or r in bots:
                    continue
                owner = self._owner_key(m, r)
                nq, nv = self._jnt_size(m.jnt_type[j])
                qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
                joints.append({"name": m.joint(j).name, "type": int(m.jnt_type[j]), "qa": qa, "va": va,
                               "q": d.qpos[qa:qa + nq].copy(), "owner": owner})
                if owner not in where:
                    x, y = float(d.xpos[r][0]), float(d.xpos[r][1])
                    where[owner] = next((st.uid for st in self.stations if not st.bare and st.holds(x, y, 0.05)), None)
            return {"ver": self._model_ver, "joints": joints, "where": where}

    def _joint_now(self, j: dict):
        """Where a snapshot's joint is in the lab now: (qpos address, dof address), or None if
        it is gone (its object was deleted) or no longer fits."""
        m = self.m
        if not j["name"]:
            return None
        k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j["name"])
        if k < 0 or int(m.jnt_type[k]) != j["type"]:
            return None
        return int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k])

    def scene_changes(self, before: dict) -> dict[str, str | None]:
        """The objects that moved since the snapshot `before` (more than settling: 5 mm, 2
        degrees), each with the station whose table it stood on then."""
        moved = {}
        with self.lock:
            d, same = self.d, before["ver"] == self._model_ver
            for j in before["joints"]:
                if j["owner"] in moved:
                    continue
                at = (j["qa"], j["va"]) if same else self._joint_now(j)
                if at is None:
                    continue
                t, q0 = j["type"], j["q"]
                q = d.qpos[at[0]:at[0] + len(q0)]
                if t == mujoco.mjtJoint.mjJNT_FREE:
                    turned = 2 * math.degrees(math.acos(min(1.0, abs(float(np.dot(q[3:], q0[3:]))))))
                    far = float(np.linalg.norm(q[:3] - q0[:3])) > 0.005 or turned > 2.0
                elif t == mujoco.mjtJoint.mjJNT_BALL:
                    far = 2 * math.degrees(math.acos(min(1.0, abs(float(np.dot(q, q0)))))) > 2.0
                elif t == mujoco.mjtJoint.mjJNT_HINGE:
                    far = abs(float(q[0] - q0[0])) > math.radians(2.0)
                else:
                    far = abs(float(q[0] - q0[0])) > 0.005
                if far:
                    moved[j["owner"]] = before["where"].get(j["owner"])
        return moved

    def mark_user_edits(self, pre: dict):
        """After one of the user's edits (pre: scene_state from just before it): every object
        it moved or turned is the user's now, so Reset leaves it where they put it."""
        with self.lock:
            self._sync_placed()
            old = {p.uid: p for p in pre.get("placed") or []}
            for p in self.placed:
                o = old.get(p.uid)
                if o is None:
                    continue
                moved = float(np.linalg.norm(np.subtract(p.pos, o.pos))) > 0.003 or abs(p.yaw - o.yaw) > 0.01
                if not moved and p.quat is not None and o.quat is not None:
                    moved = abs(float(np.dot(p.quat, o.quat))) < 0.99985     # about 2 degrees
                if moved:
                    self.touched[p.uid] = "user"

    def undo_run(self, uid: str, before: dict, start: dict, owners: set[str]) -> str | None:
        """Reset (the robot's menu): the objects in `owners` back to where they were in the lab
        snapshot `before`, and this robot back to its pose in its station snapshot `start`.
        Nothing else moves. An error in plain words, or None."""
        st, arm = self.station(uid), self.arms.get(uid)
        if st is None or arm is None:
            return "This robot is no longer in the lab."
        if start.get("robot") and st.robot != start["robot"]:
            return "This robot was swapped since its last run, so there's nothing to go back to."
        with self.lock:
            m, d, same = self.m, self.d, before["ver"] == self._model_ver
            for j in before["joints"]:
                if j["owner"] not in owners:
                    continue
                at = (j["qa"], j["va"]) if same else self._joint_now(j)
                if at is None:
                    continue
                nq, nv = self._jnt_size(j["type"])
                if len(j["q"]) != nq:
                    continue
                d.qpos[at[0]:at[0] + nq] = j["q"]
                d.qvel[at[1]:at[1] + nv] = 0.0
            try:
                arm.restore(start["arm"])
            except (ValueError, KeyError, IndexError):
                pass
            arm.reset_state()
            arm.motion = None
            mujoco.mj_forward(m, d)
            for o in owners:
                self.touched.pop(o, None)
        return None

    def set_free(self):
        with self.lock:
            if self.scene_mode != "free":
                self.scene_mode, self.wetlab_task = "free", None
                self._swap_model()

    def set_wetlab(self, task_id: str):
        if task_id not in WT.TASKS:
            raise RobotError(f"unknown wet lab task {task_id!r}")
        with self.lock:
            switching = self.scene_mode != "wetlab"
            self.scene_mode, self.wetlab_task = "wetlab", task_id
            if switching:
                self._swap_model()
            else:
                self.reset()
                self.paused = True

    # ------------------------------------------------------- LIBERO stations
    def wetrobo_run_start(self, uid: str) -> str | None:
        """A WetRobo run is about to start: its station goes back to how it was before its first
        run, never left where the last run ended (a lid still in the hand would pass at once).
        An error in plain words if the task is already done there, or None."""
        starts = self.__dict__.setdefault("_wr_start", {})
        start = starts.get(uid)
        if start is not None and self.reset_station(start):
            start = None                  # its robot was swapped: this run's start is the new one
        if all(self.wetrobo_goal(uid) or [False]):
            return ("This task is already done here, so a run would pass at once. "
                    "Add a fresh WetRobo station to run it again.")
        if start is None:
            starts[uid] = self.station_snapshot(uid)
        return None

    def wetrobo_goal(self, uid: str) -> list[bool] | None:
        """Each part of a WetRobo station's goal: whether it holds now (read from its own kit's
        joints and bodies: the incubator, bottle, dish and lid on its table). None for any other station."""
        st = self.station(uid)
        if st is None or not st.wetrobo or not st.task:
            return None
        with self.lock:
            kit = [(p.uid, p.item) for p in self._on_table(st) if p.item in WR.KIT]
            return WR.check(WR.task(st.task), WR.kit_joints(self.m, kit, st.top), self.d)

    def libero_goal(self, uid: str) -> list[bool] | None:
        """Each part of a LIBERO station's goal: whether it holds now (and its stove burners
        glow while the stove is on). None for any other station, and for a free LIBERO room
        (no goal; its burners still glow)."""
        ck = self.checkers.get(uid)
        if ck is None:
            return None
        st = self.station(uid)
        with self.lock:
            each = ck.each(self.d)
            lit = ck.lit_burners(self.d)
            for n, sid in self._burners.get(uid, {}).items():
                self.m.site_rgba[sid, 3] = 1.0 if lit.get(n) else 0.0
        return None if st is not None and st.free else each

    def _room_joints(self, st: W.Station) -> list[int]:
        """The joints of a LIBERO station's room (not its robot's)."""
        m = self.m
        arm = self.arms.get(st.uid)
        own = arm.bodies if arm is not None else set()
        return [j for j in range(m.njnt) if m.joint(j).name.startswith(st.prefix) and m.jnt_bodyid[j] not in own]

    def _save_rooms(self) -> dict:
        """Every LIBERO station's room as it is now, by joint name, with loose objects' places in
        the room's own frame (so a move or rebuild keeps them where they were in the room)."""
        m, d = self.m, self.d
        out = {}
        for st in self.stations:
            if not st.libero or st.uid not in self._rooms:
                continue
            org, yaw = self._rooms[st.uid]
            c, s_ = np.cos(-yaw), np.sin(-yaw)
            qinv = np.array([np.cos(-yaw / 2), 0, 0, np.sin(-yaw / 2)])
            room = {}
            for j in self._room_joints(st):
                a = m.jnt_qposadr[j]
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    v = d.qpos[a:a + 7].copy()
                    x, y = v[0] - org[0], v[1] - org[1]
                    v[0], v[1] = c * x - s_ * y, s_ * x + c * y
                    q = np.zeros(4)
                    mujoco.mju_mulQuat(q, qinv, v[3:])
                    v[3:] = q
                else:
                    n = 4 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1
                    v = d.qpos[a:a + n].copy()
                room[m.joint(j).name] = v
            out[st.uid] = room
        return out

    def _restore_rooms(self, saved: dict):
        """Put LIBERO rooms back as _save_rooms saw them, at each station's place now. A station
        not in it (new) starts from its task's starting layout."""
        m, d = self.m, self.d
        for st in self.stations:
            if not st.libero:
                continue
            org, yaw = W.libero_origin(st)
            room = saved.get(st.uid)
            if room is None:
                self._apply_layout(st, st.setup)
                continue
            c, s_ = np.cos(yaw), np.sin(yaw)
            qy = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            for name, v in room.items():
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
                if j < 0:
                    continue
                a = m.jnt_qposadr[j]
                v = np.array(v, float)
                if len(v) == 7:
                    x, y = v[0], v[1]
                    v[0], v[1] = org[0] + c * x - s_ * y, org[1] + s_ * x + c * y
                    q = np.zeros(4)
                    mujoco.mju_mulQuat(q, qy, v[3:])
                    v[3:] = q
                d.qpos[a:a + len(v)] = v
        self._rooms = {st.uid: W.libero_origin(st) for st in self.stations if st.libero}

    def _apply_layout(self, st: W.Station, k: int):
        """A LIBERO station's room and robot to one of its task's official starting layouts
        (call with the lock held)."""
        t = LB.task(st.task)
        k = int(k) % t.n_setups
        arm = self.arms[st.uid]
        org, yaw = W.libero_origin(st)
        q = LB.apply_setup(self.m, self.d, t, k, arm.arm_qadr, st.prefix, org, yaw)
        arm.reset_state()
        arm.motion = None
        self.d.ctrl[arm.arm_act] = q
        self.d.ctrl[arm.grip_act] = arm._grip_ctrl(0.0)
        self._rooms[st.uid] = (org, yaw)
        mujoco.mj_forward(self.m, self.d)

    def libero_layout(self, uid: str, k: int):
        """Start a LIBERO station over from its task's starting layout k (0-based)."""
        st = self.station(uid)
        if st is None or not st.libero:
            raise RobotError("not a LIBERO station")
        with self.lock:
            st.setup = int(k) % LB.task(st.task).n_setups
            self._apply_layout(st, st.setup)

    def libero_sheet(self, uid: str) -> str:
        """The site sheet for a LIBERO station's robot."""
        st = self.station(uid)
        org, yaw = W.libero_origin(st)
        c, s_ = np.cos(-yaw), np.sin(-yaw)

        def to_room(p):
            x, y = p[0] - org[0], p[1] - org[1]
            return (c * x - s_ * y, s_ * x + c * y, p[2])

        def from_room(p):
            return (c * p[0] + s_ * p[1] + org[0], -s_ * p[0] + c * p[1] + org[1], p[2])
        with self.lock:
            return LB.site_sheet(LB.task(st.task), self.m, self.d, to_room, from_room)

    def _lay_out(self, task):
        """Free play: every object starts where the user put it (the model's own pose), and each
        LIBERO station from its task's starting layout. Wet Lab: the bench laid out for its task."""
        if self.scene_mode == "wetlab":
            # The bench laid out for its task, as in the robot cell's evals. An eval reset names
            # the task itself; a plain reset keeps the chosen one.
            super()._lay_out(task or self.wetlab_task)
            return
        for st in self.stations:
            if st.libero and st.uid in self.arms:
                self._apply_layout(st, st.setup)
        if not self.m.opt.gravity.any():
            self._clear_start_overlaps()

    # How far above what it stands on a loose object starts (as when it is placed: probe()).
    START_GAP = 0.0005

    def _clear_start_overlaps(self, passes: int = 20):
        """With no gravity, a loose object that starts pressed into something is pushed out by
        the contact and, with nothing to stop it, drifts away for good. That happens when the lab
        is rebuilt from where its objects last were while they were resting (sunk a little into
        what they stood on, as contacts do under gravity) or touching something: switching Space
        on, Reset, any edit. So each such object starts just clear of what it touches, the way a
        placed object starts: moved out along MuJoCo's contact normal by its penetration plus
        START_GAP. Only the start pose changes; the physics is MuJoCo's own."""
        m, d = self.m, self.d
        free_root = {}                       # a placed object's root body -> its free joint's qpos
        for j in range(m.njnt):
            b = int(m.jnt_bodyid[j])
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.body_rootid[b] == b and b in self.body_uid:
                free_root[b] = int(m.jnt_qposadr[j])
        if not free_root:
            return
        for _ in range(passes):
            mujoco.mj_forward(m, d)
            push: dict[int, np.ndarray] = {}
            for c in d.contact[:d.ncon]:
                if c.dist >= 0 or c.geom1 < 0 or c.geom2 < 0:
                    continue
                r1 = int(m.body_rootid[m.geom_bodyid[c.geom1]])
                r2 = int(m.body_rootid[m.geom_bodyid[c.geom2]])
                if r1 == r2:
                    continue
                # the contact normal points from geom1 to geom2
                body, sign = (r2, 1.0) if r2 in free_root else (r1, -1.0) if r1 in free_root else (-1, 0.0)
                if body < 0:
                    continue
                step = sign * np.array(c.frame[:3]) * (-float(c.dist) + self.START_GAP)
                if body not in push or np.linalg.norm(step) > np.linalg.norm(push[body]):
                    push[body] = step
            if not push:
                break
            for body, step in push.items():
                a = free_root[body]
                d.qpos[a:a + 3] += step
        mujoco.mj_forward(m, d)

    def new_uid(self, item: str) -> str:
        self._uid += 1
        return f"{item}_{self._uid}"

    def find(self, uid) -> W.Placed | None:
        return next((p for p in self.placed if p.uid == uid), None)

    def _sync_placed(self):
        """Remember where every free object is now, so a rebuild keeps them there. A soft
        object is remembered by where its shape lies now (a rebuild lays it out flat again)."""
        m, d = self.m, self.d
        for p in self.placed:
            f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, f"obj_{p.uid}")
            if f >= 0:
                a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
                V = d.flexvert_xpos[a:a + n]
                # its body sits _soft_lift below its shape's lowest vertex (the vertex's own radius
                # is already in where it rests)
                p.pos = (float(V[:, 0].mean()), float(V[:, 1].mean()), float(V[:, 2].min()) - self._soft_lift(p))
                p.quat = None
                continue
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{p.uid}")
            if b >= 0 and m.body_jntnum[b]:
                p.pos = tuple(float(v) for v in d.xpos[b])
                p.quat = tuple(float(v) for v in d.xquat[b])
            if b >= 0:
                W.save_parts(m, d, p, b)

    def _soft_lift(self, p: W.Placed) -> float:
        """How far above a soft object's place its simulated shape starts (a sheet lies through
        the middle of the item), so remembering it by its lowest point doesn't lift it."""
        meta = catalog.meta(p.item)
        V, _, _ = W.read_obj(catalog.ASSETS / p.item / meta["soft"]["sim"])
        return float(V[:, 2].min())

    def rebuild(self, sync: bool = True):
        """Recompile the lab after an edit. Every robot keeps its pose and controller state;
        objects stay put (sync=False: where self.placed now says, for an edit that moved them)."""
        if self.scene_mode != "free":
            raise RobotError("this scene can't be edited")
        with self.lock:
            if sync:
                self._sync_placed()
            old_d = self.d
            snaps = {uid: a.snapshot() for uid, a in self.arms.items()}
            rooms = self._save_rooms()
            m = W.build(self.placed, self.stations, self.settings)
            d = mujoco.MjData(m)
            self.m, self.d = m, d
            self._index()
            for p in self.placed:
                W.restore_joints(m, d, p)
            for uid, a in self.arms.items():
                if uid in snaps:
                    a.restore(snaps[uid])
                else:                       # a new station: arm ready, gripper open
                    a.reset_pose()
                    a.reset_state()
                a.motion = None
            self._restore_rooms(rooms)      # LIBERO rooms as they were (a new one: its layout)
            d.time = old_d.time
            mujoco.mj_forward(m, d)
            if not m.opt.gravity.any():     # in zero g, nothing starts pressed into anything
                self._clear_start_overlaps()
            self._wall0, self._sim0 = time.perf_counter(), d.time
            self._model_ver += 1
            del old_d, snaps
            _release_memory()

    def scene_state(self) -> dict:
        """The scene as the user built it (stations, objects where they are now, the active
        station), for Undo / Redo: put back with restore_scene."""
        with self.lock:
            self._sync_placed()
            return {"stations": copy.deepcopy(self.stations), "placed": copy.deepcopy(self.placed),
                    "active": self.active_station}

    def restore_scene(self, state: dict):
        """Put the scene back as scene_state saw it. Robots still on the same station keep their
        pose; a robot that is gone or swapped starts at its ready pose."""
        if self.scene_mode != "free":
            raise RobotError("this scene can't be edited")
        with self.lock:
            self.stations = copy.deepcopy(state["stations"])
            self.placed = copy.deepcopy(state["placed"])
            for uid in list(self.arms):
                st = self.station(uid)
                if st is None or st.robot != self.arms[uid].robot:
                    self.arms.pop(uid, None)
            self.selected = None
            uids = {st.uid for st in self.stations}
            self.active_station = state.get("active") if state.get("active") in uids else \
                (self.active_station if self.active_station in uids else
                 (self.stations[0].uid if self.stations else None))
            self.rebuild(sync=False)

    def _place_free(self, p: W.Placed, pos, quat) -> bool:
        """Put a loose object at pos (its bottom centre) turned by quat by setting its free
        joint's position (MuJoCo's qpos), with no recompile. Only for an object that is one free
        body (and what hangs off it): not furniture, soft objects or ones made of several loose
        bodies. Must hold self.lock. False: it needs a rebuild."""
        if catalog.item(p.item)["soft"] or catalog.item(p.item)["fixed"]:
            return False
        m, d = self.m, self.d
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{p.uid}")
        if b < 0 or m.body_parentid[b] != 0 or not m.body_jntnum[b]:
            return False
        j = int(m.body_jntadr[b])
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            return False
        pre = f"obj_{p.uid}__"
        for k in range(m.nbody):          # another loose body of the same object (a jointed item)
            if k != b and m.body_parentid[k] == 0 and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, k) or "").startswith(pre):
                return False
        qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        d.qpos[qa:qa + 3] = pos
        d.qpos[qa + 3:qa + 7] = quat
        d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(m, d)
        p.pos, p.quat = tuple(float(v) for v in pos), tuple(float(v) for v in quat)
        return True

    def set_conveyor(self, uid: str, speed: float) -> float:
        """The user sets a conveyor's speed (m/s; negative: the other way). It takes at once, with
        no recompile: MuJoCo reads a geom's surface velocity every step (conveyor.py)."""
        with self.lock:
            p = next((q for q in self.placed if q.uid == uid), None)
            if p is None or not CV.is_conveyor(p.item):
                raise RobotError("that isn't a conveyor")
            p.speed = CV.clamp(speed)
            CV.apply(self.m, p.uid, p.item, p.speed)
            CV.wake(self.m, self.d)
            return p.speed

    def _add(self, item: str, pos, yaw: float = 0.0) -> str:
        if catalog.item(item)["soft"] and W.soft_count(self.placed) >= SOFT_MAX:
            raise RobotError(f"a lab holds at most {SOFT_MAX} soft objects (each takes a lot of the "
                             "physics' time); remove one first")
        with self.lock:
            uid = self.new_uid(item)
            self.placed.append(W.Placed(uid, item, tuple(pos), yaw))
            self.rebuild()
        return uid

    def _move(self, uid: str, pos, yaw: float | None = None):
        with self.lock:
            p = self.find(uid)
            if p is None:
                raise RobotError("no such object")
            self._sync_placed()
            p.pos = tuple(pos)
            if yaw is not None:          # turned about the vertical; any tilt it has stays
                if p.quat is not None:
                    p.quat = W.rot_quat(W.axis_rot("z", math.degrees(yaw - p.yaw)) @ W._rot(p.quat))
                p.yaw = yaw
            if self._place_free(p, p.pos, p.quat or W.yaw_quat(p.yaw)):
                return                   # a loose object: just set where it is, no rebuild
            self.rebuild(sync=False)     # synced above; its new place stands

    def can_lift(self, uid: str) -> str:
        """Why an object can't be lifted off what it stands on ("" if it can)."""
        it = catalog.item(self.find(uid).item)
        if it["fixed"]:
            return "furniture stays on the floor"
        if it["soft"]:
            return "soft objects lie flat"
        return ""

    def obj_at(self, uid: str) -> list:
        """Where an object is, for the Move rows: its middle's X and Y, and how high (m) its
        bottom is above the surface under it (0: resting on it)."""
        with self.lock:
            p = self.find(uid)
            R = self.obj_rot(uid)
            mid = self._obj_mid(p, R)
        spot = self.support(p.item, float(mid[0]), float(mid[1]), exclude_uid=uid, rot=R)
        lift = 0.0 if self.can_lift(uid) else float(p.pos[2]) - spot["pos"][2]
        return [round(float(mid[0]), 4), round(float(mid[1]), 4), round(lift if lift > 0.002 else 0.0, 4)]

    def _translate(self, uid: str, x: float | None = None, y: float | None = None, lift: float | None = None):
        """Move an object along the world's X, Y or Z: its middle to (x, y), its bottom lift (m)
        above whatever is under it there. It keeps how it's turned, can't go into the table, the
        floor or another object (it lands on top of what's under it), and stays where it's put
        until physics plays again."""
        with self.lock:
            p = self.find(uid)
            if p is None:
                raise RobotError("no such object")
            self._sync_placed()
        x0, y0, l0 = self.obj_at(uid)
        x, y = x0 if x is None else float(x), y0 if y is None else float(y)
        lift = l0 if lift is None else max(0.0, float(lift))
        if lift and self.can_lift(uid):
            raise RobotError(f"only X and Y: {self.can_lift(uid)}")
        if lift > LIFT_MAX:
            raise RobotError(f"at most {LIFT_MAX * 100:.0f} cm up")
        if abs(x) > self.floor_half + 1.0 or abs(y) > self.floor_half + 1.0:
            raise RobotError("off the floor")
        with self.lock:
            R = self.obj_rot(uid)
        spot = self.support(p.item, x, y, exclude_uid=uid, rot=R, lift=lift)
        if not spot["valid"]:
            raise RobotError(spot["reason"])
        with self.lock:
            p.pos = tuple(spot["pos"])
            if not catalog.item(p.item)["soft"]:
                p.quat = W.rot_quat(R)
                if self._place_free(p, p.pos, p.quat):
                    return
            self.rebuild(sync=False)

    def _obj_mid(self, p: W.Placed, R) -> np.ndarray:
        """The middle of an object's box, in the world (where its rotate rings sit)."""
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{p.uid}")
        o = self.d.xpos[b] if b >= 0 and not catalog.item(p.item)["soft"] else np.asarray(p.pos, float)
        return o + R @ np.array([0.0, 0.0, catalog.meta(p.item)["size"][2] / 2])

    def can_tilt(self, uid: str) -> str:
        """Why an object can only turn about the vertical ("" if it can rotate every way)."""
        it = catalog.item(self.find(uid).item)
        if it["fixed"]:
            return "furniture stays level"
        if it["soft"]:
            return "soft objects lie flat"
        return ""

    def _orient(self, uid: str, euler=None, axis: str | None = None, degrees: float = 0.0):
        """Rotate an object: to the angles euler (degrees about the world's X, Y, Z), or by
        degrees about one world axis. It turns about its middle, then comes to rest on whatever
        is under it (so it can't end up inside the table)."""
        with self.lock:
            p = self.find(uid)
            if p is None:
                raise RobotError("no such object")
            self._sync_placed()
            R0 = self.obj_rot(uid)
            R = W.euler_rot(euler) if euler is not None else W.axis_rot(axis, float(degrees)) @ R0
            why = self.can_tilt(uid)
            if why:
                if abs(R[2, 2] - 1) > 1e-6:
                    raise RobotError(f"only Z: {why}")
                yaw = math.atan2(R[1, 0], R[0, 0])
                if catalog.item(p.item)["fixed"]:
                    p.yaw, p.quat = yaw, None
                else:                    # a soft object turns about its middle, flat as it lies
                    p.yaw = yaw
                self.rebuild(sync=False)
                return
            meta = catalog.meta(p.item)
            mid = np.asarray(p.pos, float) + R0 @ np.array([0.0, 0.0, meta["size"][2] / 2])
        spot = self.support(p.item, float(mid[0]), float(mid[1]), exclude_uid=uid, rot=R)
        if not spot["valid"]:
            raise RobotError(spot["reason"])
        with self.lock:
            p.pos, p.quat = tuple(spot["pos"]), W.rot_quat(R)
            p.yaw = math.atan2(R[1, 0], R[0, 0])
            if self._place_free(p, p.pos, p.quat):
                return
            self.rebuild(sync=False)

    def remove(self, uid: str):
        with self.lock:
            if self.find(uid) is None:
                raise RobotError("no such object")
            self.placed = [p for p in self.placed if p.uid != uid]
            if self.selected == uid:
                self.selected = None
            self.rebuild()

    def remove_many(self, uids: list[str]) -> int:
        """Take several objects away at once (one rebuild). Returns how many went."""
        gone = {u for u in uids if self.find(u) is not None}
        if not gone:
            raise RobotError("none of those objects are here")
        with self.lock:
            self.placed = [p for p in self.placed if p.uid not in gone]
            if self.selected in gone:
                self.selected = None
            self.rebuild()
        return len(gone)

    def duplicate_many(self, uids: list[str]) -> list[str]:
        """Copy several objects at once, laid out as the originals are, beside them: the whole
        group shifts sideways (X or Y, by its own width plus a gap) to the first spot where every
        copy lands on a surface at its original's height and nothing is in the way. Each copy is
        turned as its original is, with its moving parts (lids, doors) as they are now."""
        ps = [p for p in (self.find(u) for u in dict.fromkeys(uids)) if p is not None]
        if not ps:
            raise RobotError("none of those objects are here")
        n_soft = sum(1 for p in ps if catalog.item(p.item)["soft"])
        if n_soft and W.soft_count(self.placed) + n_soft > SOFT_MAX:
            raise RobotError(f"a lab holds at most {SOFT_MAX} soft objects (each takes a lot of the "
                             "physics' time)")
        with self.lock:
            self._sync_placed()
            rots = {p.uid: self.obj_rot(p.uid) for p in ps}
            mids = {p.uid: self._obj_mid(p, rots[p.uid]) for p in ps}
        # the group's footprint on the floor plan
        xy = np.vstack([(W.box_points(catalog.meta(p.item)["size"], 2) @ rots[p.uid].T)[:, :2] + np.asarray(p.pos[:2])
                        for p in ps])
        w, h = float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1]))
        gap = 0.04
        tries = [(sx * k * (w + gap), sy * k * (h + gap)) for k in (1, 2, 3)
                 for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        best = None
        for dx, dy in tries:
            spots, level = [], True
            for p in ps:
                m = mids[p.uid]
                x, y = float(m[0]) + dx, float(m[1]) + dy
                if abs(x) > self.floor_half + 1.0 or abs(y) > self.floor_half + 1.0:
                    spots = None
                    break
                s = self.support(p.item, x, y, rot=rots[p.uid])
                rest, own = s["pos"][2], float(p.pos[2])
                if not s["valid"] or rest > own + 0.01:      # in the way, or inside something
                    spots = None
                    break
                level = level and rest > own - 0.01          # not left floating either
                spots.append((p, (float(p.pos[0]) + dx, float(p.pos[1]) + dy, own)))
            if spots is None:
                continue
            if level:
                best = spots
                break
            best = best or spots
        if best is None:
            raise RobotError("no free space beside them for the copies")

        def renamed(d, old, new):
            if not d:
                return None
            pre = f"obj_{old}__"
            return {f"obj_{new}__" + k[len(pre):]: v for k, v in d.items() if k.startswith(pre)} or None
        out = []
        with self.lock:
            for p, pos in best:
                uid = self.new_uid(p.item)
                self.placed.append(W.Placed(uid, p.item, pos, p.yaw, p.quat if p.quat is None else tuple(p.quat),
                                            renamed(p.joints, p.uid, uid), renamed(p.parts, p.uid, uid), p.speed))
                out.append(uid)
            self.rebuild(sync=False)       # synced above; the copies go where placed says
        return out

    def edit_selection(self, action: str, uids: list[str], stations: list[str]) -> dict:
        """Duplicate or delete what a box drawn over the scene took in: whole stations (robot,
        table and what is on it) and loose objects. An object on a chosen station's table goes
        with its station, not twice."""
        sts = [u for u in dict.fromkeys(stations) if self.station(u) is not None]
        with self.lock:
            self._sync_placed()
            riders = {p.uid for u in sts for p in self._on_table(self.station(u))}
        objs = [u for u in dict.fromkeys(uids) if u not in riders and self.find(u) is not None]
        if not sts and not objs:
            raise RobotError("nothing selected is here any more")
        if action == "delete":
            if sts:
                self.remove_stations(sts)
            if objs:
                self.remove_many(objs)
            return {"stations": sts, "objects": objs}
        if action != "duplicate":
            raise RobotError("unknown action")
        if not sts:                       # objects only: beside them, on the same surface
            return {"stations": [], "objects": self.duplicate_many(objs)}
        return self.duplicate_group(sts, objs)

    def duplicate_group(self, stations: list[str], uids: list[str]) -> dict:
        """One rigid copy of a group of stations (robot, table, what is on the table) and loose
        objects: everything moved by the same step, so robots, tables and objects keep their
        places and turns relative to each other. The step is the nearest one (a ring of spots
        around the group) where the copy is clear of everything else; the copy is then built and
        measured (_sunk), and a spot where it would go inside anything is given up for the next.
        A robot standing on its own (no table) on a selected table goes with that table."""
        with self.lock:
            self._sync_placed()
            sts = [self.station(u) for u in dict.fromkeys(stations) if self.station(u) is not None]
            for st in list(sts):          # robots with no table of their own standing on a chosen table
                if not st.bare:
                    sts += [o for o in self.stations if o.bare and o not in sts
                            and st.holds(*o.pos) and abs(o.ground - st.top) < 0.03]
            group = {id(st) for st in sts}
            riders = {p.uid for st in sts for p in self._on_table(st)}
            objs = [p for p in self.placed if p.uid in riders or p.uid in set(uids)]
            mine = {p.uid for p in objs}
            n_soft = sum(1 for p in objs if catalog.item(p.item)["soft"])
            if n_soft and W.soft_count(self.placed) + n_soft > SOFT_MAX:
                raise RobotError(f"the copy would bring the scene over {SOFT_MAX} soft objects; remove one first")
            rots = {p.uid: self.obj_rot(p.uid) for p in self.placed}

        def obj_rect(p, dx=0.0, dy=0.0):      # an object's box seen from above: (x0, y0, x1, y1)
            xy = (W.box_points(catalog.meta(p.item)["size"], 2) @ rots[p.uid].T)[:, :2] + np.asarray(p.pos[:2])
            return (xy[:, 0].min() + dx, xy[:, 1].min() + dy, xy[:, 0].max() + dx, xy[:, 1].max() + dy)

        def rect_pts(r, n=7):
            return [(a, b) for a in np.linspace(r[0], r[2], n) for b in np.linspace(r[1], r[3], n)]

        def in_rect(r, x, y, mg):
            return r[0] - mg <= x <= r[2] + mg and r[1] - mg <= y <= r[3] + mg

        def moved(st, dx, dy):
            c = copy.copy(st)
            c.pos = (st.pos[0] + dx, st.pos[1] + dy)
            return c

        others = [st for st in self.stations if id(st) not in group]
        loose = [p for p in self.placed if p.uid not in mine]
        loose_r = [(p, obj_rect(p)) for p in loose]
        own_r = [obj_rect(p) for p in objs]
        pts = [pt for st in sts for pt in st.area_points()] + [pt for r in own_r for pt in rect_pts(r)]
        xs, ys = [x for x, _ in pts], [y for _, y in pts]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        gap = 0.4
        steps = sorted({(i * (w + gap), j * (h + gap)) for i in range(-4, 5) for j in range(-4, 5) if (i, j) != (0, 0)},
                       key=lambda v: (v[0] ** 2 + v[1] ** 2, -v[0], v[1]))

        def clear(dx, dy) -> bool:
            if any(max(abs(x + dx), abs(y + dy)) > self.floor_half for x, y in pts):
                return False
            new_sts = [moved(st, dx, dy) for st in sts]
            new_r = [(r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy) for r in own_r]
            for n in new_sts:
                for o in others:          # stations keep their usual distance from each other
                    if (any(o.claims(x, y, 0.15) for x, y in n.area_points())
                            or any(n.claims(x, y, 0.15) for x, y in o.area_points())):
                        return False
                for p, r in loose_r:      # nothing lying (or standing) where a copied station goes
                    if any(n.claims(x, y, 0.02) for x, y in rect_pts(r, 5)) or \
                            any(in_rect(r, x, y, 0.02) for x, y in n.area_points()):
                        return False
            for r in new_r:
                for o in others:
                    if any(o.claims(x, y, 0.05) for x, y in rect_pts(r, 5)):
                        return False
                for p, q in loose_r:
                    if any(in_rect(q, x, y, 0.02) for x, y in rect_pts(r, 5)) or \
                            any(in_rect(r, x, y, 0.02) for x, y in rect_pts(q, 5)):
                        return False
            return True

        def renamed(d, old, new):
            if not d:
                return None
            pre = f"obj_{old}__"
            return {f"obj_{new}__" + k[len(pre):]: v for k, v in d.items() if k.startswith(pre)} or None

        builds = 0
        with self.lock:
            state = self.scene_state()
            for dx, dy in steps:
                if not clear(dx, dy):
                    continue
                if builds >= 4:
                    break
                builds += 1
                new_sts, new_objs = [], []
                for st in sts:
                    c = copy.deepcopy(st)
                    c.uid = self._new_station_uid()
                    c.pos = (st.pos[0] + dx, st.pos[1] + dy)
                    c.name = f"{(st.name or f'Robot {st.uid[2:]}').strip()} copy"[:40]
                    self.stations.append(c)
                    new_sts.append(c.uid)
                for p in objs:
                    uid = self.new_uid(p.item)
                    self.placed.append(W.Placed(uid, p.item, (p.pos[0] + dx, p.pos[1] + dy, p.pos[2]), p.yaw,
                                                None if p.quat is None else tuple(p.quat),
                                                renamed(p.joints, p.uid, uid), renamed(p.parts, p.uid, uid), p.speed))
                    new_objs.append(uid)
                self.rebuild(sync=False)
                for st, u in zip(sts, new_sts):       # each copy's robot posed as its original is now
                    self._copy_arm(st.uid, u)
                mujoco.mj_forward(self.m, self.d)
                keys = {("object", u) for u in new_objs} | {(k, u) for u in new_sts for k in ("robot", "table")}
                if self.scene_mode == "free" and any(v > OVERLAP_OK for v in self._sunk(keys).values()):
                    self.restore_scene(state)     # it would go inside something: the next spot
                    continue
                self.active_station = new_sts[0]
                return {"stations": new_sts, "objects": new_objs}
        raise RobotError("no free space for a copy of all of that")

    def clear(self):
        """Take every object away (the stations stay)."""
        with self.lock:
            self.placed = []
            self.selected = None
            self.rebuild()
            self.reset()

    # ---------------------------------------------------------- stations
    def _new_station_uid(self) -> str:
        n = 1
        while any(s.uid == f"st{n}" for s in self.stations):
            n += 1
        return f"st{n}"

    def _on_table(self, st: W.Station) -> list[W.Placed]:
        """Objects resting on a station's table (they move with it)."""
        top = st.top
        return [p for p in self.placed if not catalog.item(p.item)["fixed"]
                and st.holds(p.pos[0], p.pos[1]) and p.pos[2] > top - 0.05]

    def _add_station(self, robot: str, pos, yaw: float = 0.0, kind: str = "table", starter: bool = True,
                     task: str = "", free: bool = False, open_cell: bool = False, ground: float = 0.0) -> str:
        """A new station; starter=False leaves off what its kind starts with on the table (a
        described scene puts down its own objects). A LIBERO station takes its task (a
        playground.libero task id) and LIBERO's Franka. free: a benchmark's scene as a free
        station (a LIBERO task's room, or a WetRobo lab with its kit): any task, no goal check."""
        if robot not in WS.ROBOTS:
            raise RobotError(f"unknown robot {robot!r}")
        if kind not in W.KINDS:
            raise RobotError(f"unknown kind of station {kind!r}")
        if kind == "libero":
            try:
                t = LB.task(task)
            except KeyError:
                raise RobotError("pick one of LIBERO's tasks") from None
            robot = "franka"
        bench = WR.lab_of(kind)
        free = bool(free) and (kind == "libero" or bool(bench))
        if bench:                    # a WetRobo lab: its task, with the Franka or the paper's PiPER
            if free:
                task = ""
            else:
                try:
                    wt = WR.task(task)
                except KeyError:
                    raise RobotError("pick one of WetRobo's tasks") from None
            if robot not in WR.ROBOTS:
                robot = "franka"
        with self.lock:
            self._sync_placed()
            uid = self._new_station_uid()
            n = int(uid[2:])
            name = (f"LIBERO {LB.room_name(t)}" if free else f"LIBERO {LB.SUITE_NAMES[t.suite]} {t.index + 1}") \
                if kind == "libero" else \
                (f"WetRobo {WR.LABS[bench][1]}" if free else f"WetRobo {WR.LABS[bench][1]} · {wt.title}") \
                if bench else f"Robot {n}"
            st = W.Station(uid, robot, (float(pos[0]), float(pos[1])), float(yaw), name, kind,
                           task=task if kind == "libero" or bench else "", free=free, open_cell=open_cell,
                           ground=float(ground) if kind == "bare" else 0.0)
            self.stations.append(st)
            top = st.top
            for item, lx, ly, iyaw, *up in (st.spec.get("layout_by", {}).get(st.robot, st.spec["layout"]) if starter else []):     # what the station starts with
                x, y, _ = st.to_world(lx, ly)                                         # (up: its height above the table top)
                if st.near_base(x, y):        # where another robot's base stands (an ALOHA's two)
                    continue
                self.placed.append(W.Placed(self.new_uid(item), item, (x, y, top + (up[0] if up else 0.0)), st.yaw + iyaw))
            self.rebuild()
            self.active_station = uid
        return uid

    def _move_station(self, uid: str, pos, yaw: float | None = None):
        with self.lock:
            st = self.station(uid)
            if st is None:
                raise RobotError("no such station")
            self._sync_placed()
            riders = self._on_table(st)
            yaw = st.yaw if yaw is None else float(yaw)
            dyaw = yaw - st.yaw
            locs = [(p, st.to_local(p.pos[0], p.pos[1])) for p in riders]
            # robots with no table of their own standing on this one ride along too
            bots = [(o, st.to_local(*o.pos)) for o in self.stations
                    if o.bare and o.uid != st.uid and not st.bare and st.holds(*o.pos) and abs(o.ground - st.top) < 0.03]
            if st.bare:                  # on whatever is at its new spot
                spot = self.robot_spot(st.robot, float(pos[0]), float(pos[1]), yaw, exclude=st.uid)
                if not spot["valid"]:
                    raise RobotError(spot["reason"])
                st.ground = spot["ground"]
                if st.robot_z is not None:
                    st.robot_z = max(st.robot_z, st.ground)
            st.pos, st.yaw = (float(pos[0]), float(pos[1])), yaw
            for o, (lx, ly) in bots:
                o.pos = st.to_world(lx, ly)[:2]
                o.yaw += dyaw
            for p, (lx, ly) in locs:    # what was on the table rides along
                x, y, _ = st.to_world(lx, ly)
                p.pos = (x, y, p.pos[2])
                p.yaw = p.yaw + dyaw
                if p.quat is not None:
                    q = np.zeros(4)
                    mujoco.mju_mulQuat(q, np.array(W.yaw_quat(dyaw)), np.array(p.quat))
                    p.quat = tuple(q)
            self.rebuild(sync=False)     # synced above; the riders' new places stand

    def remove_station(self, uid: str, keep_table: bool = True):
        """Remove a robot. A station is only a starting template, so by default its table
        (and whatever is on it) stays in the lab as an ordinary object."""
        with self.lock:
            if self.station(uid) is None:
                raise RobotError("no such station")
            self._sync_placed()
            st = self.station(uid)
            if st.bare:              # no table of its own: only the robot goes
                pass
            elif keep_table and not st.libero:
                self.placed.append(W.Placed(self.new_uid(st.table_item), st.table_item,
                                            (st.pos[0], st.pos[1], 0.0), st.table_yaw))
            else:
                riders = {p.uid for p in self._on_table(st)}
                self.placed = [p for p in self.placed if p.uid not in riders]
            self.stations = [s for s in self.stations if s.uid != uid]
            self.arms.pop(uid, None)
            if self.active_station == uid:
                self.active_station = self.stations[0].uid if self.stations else None
            self.rebuild()

    def remove_stations(self, uids: list[str]):
        """Remove whole stations at once (robot, table and what is on it), one rebuild."""
        with self.lock:
            self._sync_placed()
            gone = [st for st in self.stations if st.uid in set(uids)]
            riders = {p.uid for st in gone for p in self._on_table(st)}
            self.placed = [p for p in self.placed if p.uid not in riders]
            self.stations = [st for st in self.stations if st.uid not in set(uids)]
            for u in uids:
                self.arms.pop(u, None)
            if self.active_station not in {st.uid for st in self.stations}:
                self.active_station = self.stations[0].uid if self.stations else None
            self.rebuild(sync=False)

    def duplicate_station(self, uid: str) -> str:
        """Copy a station (robot, table and what is on the table) into the nearest free spot
        beside it. The copy becomes the active station."""
        with self.lock:
            st = self.station(uid)
            if st is None:
                raise RobotError("no such station")
            self._sync_placed()
            ax, ay = st.area()
            sx, sy = 2 * ax, 2 * ay
            c, s = float(np.cos(st.yaw)), float(np.sin(st.yaw))
            spot = None
            for k in (1, 2, 3, 4):
                # beside it first (along the table's long side), then in front / behind
                for lx, ly in ((k * (sx + 0.4), 0), (-k * (sx + 0.4), 0),
                               (0, -k * (sy + 0.5)), (0, k * (sy + 0.5))):
                    dx, dy = c * lx - s * ly, s * lx + c * ly
                    out = self.station_spot(st.pos[0] + dx, st.pos[1] + dy, st.yaw, kind=st.kind,
                                            robot=None if st.open_cell else st.robot)
                    if out["valid"]:
                        spot = (dx, dy)
                        ground = out.get("ground", st.ground)
                        break
                if spot:
                    break
            if spot is None:
                raise RobotError("no free space next to this station")
            dx, dy = spot
            riders = self._on_table(st)
            soft = sum(1 for p in riders if catalog.item(p.item)["soft"])
            if soft and W.soft_count(self.placed) + soft > SOFT_MAX:
                raise RobotError(f"the copy would bring the lab over {SOFT_MAX} soft objects; remove one first")
            new = self._new_station_uid()
            base = (st.name or f"Robot {uid[2:]}").strip()
            self.stations.append(W.Station(new, st.robot, (st.pos[0] + dx, st.pos[1] + dy), st.yaw,
                                           f"{base} copy"[:40], st.kind, st.task, st.setup, st.free, st.open_cell,
                                           st.robot_at, st.robot_turn, st.robot_z, ground))
            if st.bare and self.stations[-1].robot_z is not None:    # a raised robot: still above what it stands on
                self.stations[-1].robot_z = max(self.stations[-1].robot_z, ground)
            for p in riders:
                self.placed.append(W.Placed(self.new_uid(p.item), p.item,
                                            (p.pos[0] + dx, p.pos[1] + dy, p.pos[2]), p.yaw, p.quat))
            self.rebuild()
            self.active_station = new
        return new

    def copy_station(self, uid: str, n: int) -> tuple[list[str], str]:
        """Up to n exact copies of a station (robot, table and everything on the table, as it
        is now: poses, joints and parts), each in free floor space: clear of every station,
        furniture and anything lying on the floor. The lab is rebuilt once. Returns the new
        stations' uids, and in plain words why there are fewer than asked (or "")."""
        import copy as _copy
        with self.lock:
            st = self.station(uid)
            if st is None:
                raise RobotError("no such station")
            self._sync_placed()
            riders = self._on_table(st)
            soft = sum(1 for p in riders if catalog.item(p.item)["soft"])
            why = ""
            if soft and (SOFT_MAX - W.soft_count(self.placed)) // soft < n:
                n = max(0, (SOFT_MAX - W.soft_count(self.placed)) // soft)
                why = f"a scene holds at most {SOFT_MAX} soft objects"
            ax, ay = st.area()
            sx, sy = 2 * ax, 2 * ay
            c, s = float(np.cos(st.yaw)), float(np.sin(st.yaw))
            ride = {p.uid for p in riders}
            loose = [p for p in self.placed if p.uid not in ride and not catalog.item(p.item)["fixed"]]
            # Candidate spots in the station's own frame: rings around it, nearest first.
            cands = sorted({(i * (sx + 0.4), j * (sy + 0.5)) for i in range(-6, 7) for j in range(-6, 7)
                            if (i, j) != (0, 0)}, key=lambda v: (v[0] ** 2 + v[1] ** 2, -v[0], v[1]))
            made = []
            base = (st.name or f"Robot {uid[2:]}").strip()
            for lx, ly in cands:
                if len(made) >= n:
                    break
                dx, dy = c * lx - s * ly, s * lx + c * ly
                x, y = st.pos[0] + dx, st.pos[1] + dy
                spot = self.station_spot(x, y, st.yaw, kind=st.kind, robot=None if st.open_cell else st.robot)
                if not spot["valid"]:
                    continue
                ground = spot.get("ground", st.ground)
                probe = W.Station("probe", st.robot, (x, y), st.yaw, kind=st.kind, task=st.task, open_cell=st.open_cell,
                                  robot_at=st.robot_at, robot_turn=st.robot_turn, robot_z=st.robot_z)
                if any(probe.holds(p.pos[0], p.pos[1], 0.15) for p in loose):
                    continue          # something lies on the floor there
                new = self._new_station_uid()
                self.stations.append(W.Station(new, st.robot, (x, y), st.yaw,
                                               f"{base} · copy {len(made) + 1}"[:40], st.kind, st.task, st.setup, st.free, st.open_cell,
                                               st.robot_at, st.robot_turn, st.robot_z, ground))
                if st.bare and st.robot_z is not None:
                    self.stations[-1].robot_z = max(st.robot_z, ground)
                for p in riders:
                    self.placed.append(W.Placed(self.new_uid(p.item), p.item,
                                                (p.pos[0] + dx, p.pos[1] + dy, p.pos[2]), p.yaw, p.quat,
                                                _copy.deepcopy(p.joints), _copy.deepcopy(p.parts), p.speed))
                made.append(new)
            if len(made) < n and not why:
                why = "there was no more free floor space next to this robot"
            if made:
                self.rebuild(sync=False)
                for u in made:                # each copy's arm exactly as the original's is now
                    self._copy_arm(uid, u)
                mujoco.mj_forward(self.m, self.d)
        return made, why

    def _copy_arm(self, src_uid: str, dst_uid: str):
        """One robot's joints and motor commands onto a copy of it (same model, so its joints
        line up one for one). Call with the lock held."""
        a, b = self.arm_of(src_uid), self.arm_of(dst_uid)
        m, d = self.m, self.d
        if isinstance(a, (Humanoid, Mobile, Quadruped)):      # it stands by itself: its pose relative to where it was put down
            b.restore(a.snapshot())
            return
        for ja, jb in zip(a.own_joints, b.own_joints):
            qa, qb = m.joint(ja).qposadr[0], m.joint(jb).qposadr[0]
            d.qpos[qb] = d.qpos[qa]
        d.ctrl[b.arm_act] = d.ctrl[a.arm_act]
        sa, sb = getattr(a, "sides", None), getattr(b, "sides", None)
        for x, y in (zip(sa.values(), sb.values()) if sa and sb else [(a, b)]):
            d.ctrl[y.grip_act] = d.ctrl[x.grip_act]

    def swap_robot(self, uid: str, robot: str):
        """Put a different robot arm on a station's table. The table and objects stay put."""
        if robot not in WS.ROBOTS:
            raise RobotError(f"unknown robot {robot!r}")
        with self.lock:
            st = self.station(uid)
            if st is None:
                raise RobotError("no such station")
            if st.robot == robot:
                return
            if st.libero:
                raise RobotError("a LIBERO station keeps LIBERO's own robot, the Franka Panda")
            if st.wetrobo:
                raise RobotError("a WetRobo lab is laid out for its own arm: add the lab again with the other arm"
                                 if st.free else "a WetRobo station keeps its robot, so every run is the same test")
            self._sync_placed()
            new = W.Station(st.uid, robot, st.pos, st.yaw, st.name, st.kind, open_cell=st.open_cell, ground=st.ground)
            if st.bare:            # on its own: the new robot must fit where this one stands
                spot = self.robot_spot(robot, st.pos[0], st.pos[1], st.yaw, exclude=st.uid)
                if not spot["valid"]:
                    raise RobotError(f"the {WS.ROBOTS[robot]['name']} can't stand here: {spot['reason']}")
                new.ground = spot["ground"]
            if st.moved and not new.standing and not st.standing:   # another table arm: where this one was
                new.robot_turn, new.robot_z = st.robot_turn, st.robot_z
                new.robot_at = new.snap_robot(*st.robot_xy)
            if not st.bare and any(new.holds(p.pos[0], p.pos[1]) and new.near_base(p.pos[0], p.pos[1]) for p in self.placed):
                raise RobotError(f"there are things where the {WS.ROBOTS[robot]['name']} would stand: "
                                 "move them away from where its base goes first")
            st.robot = robot
            st.robot_at, st.robot_turn, st.robot_z = new.robot_at, new.robot_turn, new.robot_z
            st.ground = new.ground
            self.arms.pop(uid, None)
            self.rebuild()

    def _place_robot(self, uid: str, x: float | None = None, y: float | None = None, z: float | None = None,
                     heading: float | None = None):
        """Move a station's robot on its own, apart from its table: its base to world (x, y), its
        mount z (m) above the floor, turned to heading (rad, world). It stands fully on its table
        or fully off it (snapped to the nearer); a table arm off its table, or raised above it,
        stands on a steel stand (Station.stands) that reaches down to the floor or the table."""
        with self.lock:
            st = self.station(uid)
            if st is None:
                raise RobotError("no such station")
            why = st.fixed_why()
            if why:
                raise RobotError(why)
            if st.bare:
                return self._place_bare(st, x, y, z, heading)
            old = (st.robot_at, st.robot_turn, st.robot_z)
            mz = st.mount_z
            was_off = st.robot_side() != "on"
            if heading is not None:
                t = float(heading) - st.yaw
                st.robot_turn = math.atan2(math.sin(t), math.cos(t))
            lx, ly = st.robot_xy
            if x is not None or y is not None:
                wx, wy, _ = st.to_world(lx, ly)
                lx, ly = st.to_local(wx if x is None else float(x), wy if y is None else float(y))
            st.robot_at = st.snap_robot(lx, ly)
            try:
                if st.robot_far():
                    raise RobotError(f"a robot stays within {W.ROBOT_REACH_OFF:.0f} m of its table")
                if st.liftable:
                    if z is not None:
                        mz = float(z)
                    lo = st.surface_z()
                    if was_off and lo > 0 and z is None:
                        mz = max(mz, lo)          # back onto the table: at least its top
                    if mz > W.ROBOT_Z_MAX:
                        raise RobotError(f"a robot's base goes at most {W.ROBOT_Z_MAX * 100:.0f} cm above the floor")
                    st.robot_z = max(mz, lo)
                self._robot_spot_ok(st)
            except RobotError:
                st.robot_at, st.robot_turn, st.robot_z = old
                raise
            # Back where its kind puts it: forget the move.
            hx, hy = st.home_xy
            if (math.hypot(st.robot_at[0] - hx, st.robot_at[1] - hy) < 5e-4 and abs(st.robot_turn) < 1e-4
                    and (st.robot_z is None or abs(st.robot_z - st.home_z) < 5e-4)):
                st.robot_at, st.robot_turn, st.robot_z = None, 0.0, None
            if (st.robot_at, st.robot_turn, st.robot_z) == old:
                return
            self.rebuild()

    def _place_bare(self, st: W.Station, x, y, z, heading):
        """Move a robot that has no table: the robot (its station) goes to world (x, y), stands on
        whatever is there (Station.ground), turned to heading; a table arm's mount at z above the
        floor (on a stand), or as its new spot puts it."""
        nx = st.pos[0] if x is None else float(x)
        ny = st.pos[1] if y is None else float(y)
        yaw = st.yaw if heading is None else math.atan2(math.sin(float(heading)), math.cos(float(heading)))
        moved = math.hypot(nx - st.pos[0], ny - st.pos[1]) > 5e-4 or abs(yaw - st.yaw) > 1e-4
        ground = st.ground
        if moved:
            spot = self.robot_spot(st.robot, nx, ny, yaw, exclude=st.uid)
            if not spot["valid"]:
                raise RobotError(spot["reason"])
            ground = spot["ground"]
        old = (st.pos, st.yaw, st.ground, st.robot_z)
        st.pos, st.yaw, st.ground = (nx, ny), yaw, ground
        st.robot_at, st.robot_turn = None, 0.0
        if st.liftable:
            if z is not None:
                if float(z) > W.ROBOT_Z_MAX:
                    st.pos, st.yaw, st.ground, st.robot_z = old
                    raise RobotError(f"a robot's base goes at most {W.ROBOT_Z_MAX * 100:.0f} cm above the floor")
                st.robot_z = max(float(z), ground)
            elif st.robot_z is not None:
                st.robot_z = max(st.robot_z, ground)
            if st.robot_z is not None and abs(st.robot_z - st.home_z) < 5e-4:
                st.robot_z = None
        if (st.pos, st.yaw, st.ground, st.robot_z) == old:
            return
        self.rebuild()

    # ------------------------------------------------ nothing moved into anything else
    # The user's moves and drops may not put one thing inside another (a robot's arm through a
    # table, an object into a shelf's side), whether physics plays or not. Checked on the
    # compiled scene with MuJoCo's own geometry distance (mj_geomDistance) between the moved
    # thing's collision shapes and everyone else's.

    def _things(self) -> dict:
        """Every collision geom (not the floor) and what it belongs to: {geom: ("robot" | "table" |
        "object", uid)}."""
        m = self.m
        out, seen = {}, {}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            if b not in seen:
                seen[b] = self._owner(b)
            if seen[b][0] != "floor":
                out[g] = seen[b]
        return out

    def _sunk(self, mine: set) -> dict:
        """How deep the things in mine (keys as _things gives them) go into anything else now:
        {other thing: deepest overlap (m)}. Only pairs whose boxes meet are measured."""
        m, d = self.m, self.d
        owner = self._things()
        gs = np.array(list(owner), int)
        if not len(gs) or not mine:
            return {}
        R = d.geom_xmat[gs].reshape(-1, 3, 3)
        box = m.geom_aabb[gs]
        mid = d.geom_xpos[gs] + np.einsum("nij,nj->ni", R, box[:, :3])
        half = np.einsum("nij,nj->ni", np.abs(R), box[:, 3:])
        is_mine = np.array([owner[g] in mine for g in gs])
        out, ft = {}, np.zeros(6)
        for i in np.nonzero(is_mine)[0]:
            near = np.nonzero(~is_mine & np.all(np.abs(mid - mid[i]) <= half + half[i], axis=1))[0]
            for j in near:
                dist = mujoco.mj_geomDistance(m, d, int(gs[i]), int(gs[j]), 0.001, ft)
                if dist < 0:
                    k = owner[int(gs[j])]
                    out[k] = max(out.get(k, 0.0), -float(dist))
        return out

    def _thing_name(self, k) -> str:
        kind, uid = k
        if kind == "object" and self.find(uid):
            return "the " + catalog.item(self.find(uid).item)["label"].lower()
        st = self.station(uid)
        name = (st.name or uid) if st else uid
        return f"the table of {name}" if kind == "table" else name

    def _no_overlap(self, mine, edit):
        """Make an edit (edit()), then undo it and raise if it put any of mine (a function giving
        the moved things' keys) into something else it wasn't already in."""
        with self.lock:
            if self.scene_mode != "free":
                return edit()
            state = self.scene_state()
            before = self._sunk(mine())
            out = edit()
            after = self._sunk(mine())
            bad = [k for k, v in after.items() if v > OVERLAP_OK and v > before.get(k, 0.0) + 0.002]
            if bad:
                self.restore_scene(state)
                k = max(bad, key=after.get)
                raise RobotError(f"it would go inside {self._thing_name(k)}")
            return out

    def _station_things(self, uid: str) -> set:
        """A station's robot (with its stand), its table and what stands on that table."""
        st = self.station(uid)
        if st is None:
            return set()
        out = {("robot", uid), ("table", uid)} | {("object", p.uid) for p in self._on_table(st)}
        if not st.bare:              # robots with no table of their own standing on it
            out |= {("robot", o.uid) for o in self.stations
                    if o.bare and o.uid != uid and st.holds(*o.pos) and abs(o.ground - st.top) < 0.03}
        return out

    def add(self, item: str, pos, yaw: float = 0.0, check: bool = False) -> str:
        """Put a new object down (check: refuse if it would be inside something)."""
        if not check:
            return self._add(item, pos, yaw)
        new = []
        return self._no_overlap(lambda: {("object", u) for u in new},
                                lambda: new.append(self._add(item, pos, yaw)) or new[0])

    def move(self, uid: str, pos, yaw: float | None = None):
        return self._no_overlap(lambda: {("object", uid)}, lambda: self._move(uid, pos, yaw))

    def translate(self, uid: str, x: float | None = None, y: float | None = None, lift: float | None = None):
        return self._no_overlap(lambda: {("object", uid)}, lambda: self._translate(uid, x, y, lift))

    def orient(self, uid: str, euler=None, axis: str | None = None, degrees: float = 0.0):
        return self._no_overlap(lambda: {("object", uid)}, lambda: self._orient(uid, euler, axis, degrees))

    def add_station(self, robot: str, pos, yaw: float = 0.0, kind: str = "table", starter: bool = True,
                    task: str = "", free: bool = False, open_cell: bool = False, ground: float = 0.0,
                    check: bool = False) -> str:
        """A new station (_add_station); check: refuse if its robot or table would be inside something."""
        go = lambda: self._add_station(robot, pos, yaw, kind, starter, task, free, open_cell, ground)
        if not check:
            return go()
        new = []
        return self._no_overlap(lambda: self._station_things(new[0]) if new else set(),
                                lambda: new.append(go()) or new[0])

    def move_station(self, uid: str, pos, yaw: float | None = None):
        mine = self._station_things(uid)      # what rides along is decided where it stands now
        return self._no_overlap(lambda: mine, lambda: self._move_station(uid, pos, yaw))

    def place_robot(self, uid: str, x: float | None = None, y: float | None = None, z: float | None = None,
                    heading: float | None = None):
        return self._no_overlap(lambda: {("robot", uid)}, lambda: self._place_robot(uid, x, y, z, heading))

    @property
    def space(self) -> bool:
        """Space mode (settings.SPACE): no gravity. Robots then go only on anchor points."""
        return ST.is_space(self.settings)

    @property
    def floor_half(self) -> float:
        """How far from the middle things may go (m): the floor's half width, or in space, where
        there is no floor, as far as a spacecraft as big as the Shuttle needs (world.SPACE_HALF)."""
        return W.SPACE_HALF if self.space else W.FLOOR_HALF

    ANCHOR_SNAP = 0.6       # m: a robot dropped this close to a free anchor point goes on it

    def anchors(self, exclude: str | None = None) -> list[dict]:
        """The anchor points of the spacecraft in the scene (catalog.ANCHORS), in the world: id,
        pos, heading (rad), host and its label, the fitting's name, and the robot on it (None:
        free; exclude: a robot being moved counts as gone). Only a spacecraft standing upright
        offers them: a robot is mounted upright."""
        out = []
        for p in self.placed:
            A = catalog.ANCHORS.get(p.item)
            if not A:
                continue
            R = W._rot(p.quat or W.yaw_quat(p.yaw))
            if R[2, 2] < 0.999:
                continue
            turn = math.atan2(R[1, 0], R[0, 0])
            host = catalog.item(p.item)["label"].split(",")[0]
            for k, (ax, ay, az, deg, name) in enumerate(A):
                w = np.asarray(p.pos, float) + R @ np.array([ax, ay, az], float)
                on = next((st.uid for st in self.stations if st.bare and st.uid != exclude
                           and math.hypot(st.pos[0] - w[0], st.pos[1] - w[1]) < 0.3 and abs(st.ground - w[2]) < 0.3), None)
                out.append({"id": f"{p.uid}:{k}", "pos": [round(float(v), 4) for v in w],
                            "heading": round(turn + math.radians(deg), 4), "host": host, "host_uid": p.uid,
                            "name": name, "robot": on})
        return out

    def anchor(self, aid: str, exclude: str | None = None) -> dict | None:
        return next((a for a in self.anchors(exclude) if a["id"] == aid), None)

    def anchor_at(self, x: float, y: float, exclude: str | None = None) -> dict | None:
        """The free anchor point nearest (x, y), if one is within ANCHOR_SNAP."""
        best, bd = None, self.ANCHOR_SNAP
        for a in self.anchors(exclude):
            dd = math.hypot(a["pos"][0] - x, a["pos"][1] - y)
            if a["robot"] is None and dd < bd:
                best, bd = a, dd
        return best

    def anchor_on_ray(self, p0, d, exclude: str | None = None, before: float | None = None) -> dict | None:
        """The free anchor point a pointer's ray passes closest to (within a hand's width, more
        when far off), if nothing solid is in front of it."""
        p0, d = np.asarray(p0, float), np.asarray(d, float) / np.linalg.norm(d)
        best, bd = None, None
        for a in self.anchors(exclude):
            if a["robot"] is not None:
                continue
            v = np.asarray(a["pos"]) - p0
            t = float(v @ d)
            if t <= 0 or (before is not None and t > before + 0.4):
                continue
            off = float(np.linalg.norm(v - t * d))
            if off < max(0.3, 0.035 * t) and (bd is None or off < bd):
                best, bd = a, off
        return best

    def no_anchor_reason(self) -> str:
        if not any(catalog.ANCHORS.get(p.item) for p in self.placed):
            return "in space a robot is fixed to a spacecraft: add one from Space in the library, then drop the robot on one of its anchor points"
        if not any(a["robot"] is None for a in self.anchors()):
            return "every anchor point is taken: add another spacecraft for more"
        return "in space a robot goes on an anchor point: drop it on one of the glowing rings"

    def robot_spot(self, robot: str, x: float, y: float, yaw: float = 0.0, exclude: str | None = None) -> dict:
        """Whether a robot on its own (no table) can stand with its base at world (x, y), turned
        yaw, on whatever is there: the floor, a table or a piece of furniture. Returns valid,
        reason, ground (the height of what it stands on, m) and surface (what that is, in words).
        A robot that stands on its own feet or wheels, or a big floor arm, needs the floor."""
        anchor = None
        if self.space:                 # in orbit: only on a spacecraft's anchor point
            if WS.ROBOTS[robot].get("humanoid") or WS.ROBOTS[robot].get("mobile") or WS.ROBOTS[robot].get("legged"):
                return {"pos": [round(float(x), 4), round(float(y), 4)], "yaw": yaw, "valid": False, "ground": 0.0,
                        "surface": "", "reason": f"the {WS.ROBOTS[robot]['name']} walks or rolls, which takes gravity: in space, pick an arm"}
            anchor = self.anchor_at(x, y, exclude)
            if anchor is None:
                return {"pos": [round(float(x), 4), round(float(y), 4)], "yaw": yaw, "valid": False, "ground": 0.0,
                        "surface": "", "reason": self.no_anchor_reason()}
            x, y = anchor["pos"][0], anchor["pos"][1]
        probe = W.Station("probe", robot, (float(x), float(y)), float(yaw), kind="bare")
        out = {"pos": [round(float(x), 4), round(float(y), 4)], "yaw": yaw, "valid": False, "reason": "",
               "ground": 0.0, "surface": "the floor"}
        if anchor is not None:
            out["anchor"] = anchor["id"]
        pts = []
        c, s_ = math.cos(yaw), math.sin(yaw)
        for (fx, fy), hx, hy in probe.foot():
            for a in (-1, -0.5, 0, 0.5, 1):
                for b in (-1, -0.5, 0, 0.5, 1):
                    pts.append(probe.to_world(fx + c * a * hx - s_ * b * hy, fy + s_ * a * hx + c * b * hy)[:2])
        if any(max(abs(px), abs(py)) > self.floor_half for px, py in pts):
            return {**out, "reason": "off the floor"}
        for o in self.stations:
            if o.uid == exclude:
                continue
            if o.libero and any(o.holds(px, py, 0.05) for px, py in pts):
                return {**out, "reason": "a LIBERO room keeps its own robot"}
            if any(o.near_base(px, py) for px, py in pts) or any(probe.near_base(*o.to_world(*b)[:2]) for b in o.bases()):
                return {**out, "reason": f"too close to {o.name or o.uid}"}
        skip = set(self.robot_bodies) | {b for v in self.stand_bodies.values() for b in v}
        top = 3.0 if anchor is None else anchor["pos"][2] + 1.0
        zs, owners = [], set()
        with self.lock:
            for px, py in pts:
                dist, excl, gone = None, -1, 0.0
                for _ in range(40):           # on through robots and their stands
                    d_, body = self._ray((px, py, top - gone), (0, 0, -1.0), excl, solid=anchor is not None)
                    if d_ is None:
                        dist = None
                        break
                    if body in skip:
                        gone += d_ + 1e-4
                        excl = body
                        continue
                    dist = gone + d_
                    break
                if dist is None:
                    zs.append(0.0)
                    owners.add(("floor", None))
                else:
                    zs.append(top - dist)
                    owners.add(self._owner(body))
        for k, u in owners:
            if k == "object" and self.find(u) and not catalog.item(self.find(u).item)["fixed"]:
                return {**out, "reason": f"the {catalog.item(self.find(u).item)['label'].lower()} is where the robot would stand: move it first"}
        ground = max(zs)
        if anchor is not None:       # on the spacecraft's fitting, however the ray fell on its hull
            ground = max(ground, anchor["pos"][2])
        on = sorted({catalog.item(self.find(u).item)["label"].lower() for k, u in owners if k == "object" and self.find(u)}
                    | {f"the table of {self.station(u).name}" for k, u in owners if k == "table" and self.station(u)})
        surface = "the floor" if ground < 0.01 else (("the " + on[0] if not on[0].startswith("the ") else on[0])
                                                     if len(on) == 1 else "furniture")
        if anchor is not None:
            surface = f"the {anchor['host'].lower()}'s {anchor['name']}"
        out.update(ground=round(float(ground), 4) if ground >= 0.01 else 0.0, surface=surface)
        if probe.standing and anchor is not None:
            return {**out, "reason": f"the {WS.ROBOTS[robot]['name']} stands on a factory floor: in space, pick an arm that mounts on a fitting"}
        if probe.standing and ground >= 0.02:
            return {**out, "reason": f"the {WS.ROBOTS[robot]['name']} stands on the floor"}
        for p in self.placed:          # loose things lying where the base would go
            if catalog.item(p.item)["fixed"] or not (ground - 0.05 < p.pos[2] < ground + 0.5):
                continue
            if any(math.hypot(p.pos[0] - px, p.pos[1] - py) < 0.04 for px, py in pts):
                return {**out, "reason": f"the {catalog.item(p.item)['label'].lower()} is where the robot would stand: move it first"}
        out["valid"] = True
        return out

    def _robot_spot_ok(self, st: W.Station):
        """Raise if a station's robot (as it is now set) stands where it can't: on another
        station, on furniture, on objects, or off the floor."""
        if self.space and st.bare:
            x, y, _ = st.to_world(*st.robot_xy)
            a = self.anchor_at(x, y, st.uid)
            if a is None or math.hypot(a["pos"][0] - x, a["pos"][1] - y) > 0.02:
                raise RobotError("in space a robot stays on its anchor point: drag it onto another one to move it")
        pts = []
        for (fx, fy), hx, hy in st.foot():
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    c, s_ = math.cos(st.robot_turn), math.sin(st.robot_turn)
                    pts.append(st.to_world(fx + c * a * hx - s_ * b * hy, fy + s_ * a * hx + c * b * hy)[:2])
        for o in self.stations:
            if o.uid != st.uid and any(o.claims(px, py, 0.1) for px, py in pts):
                raise RobotError(f"too close to {o.name or o.uid}")
        if any(max(abs(px), abs(py)) > self.floor_half + 0.4 for px, py in pts):
            raise RobotError("off the floor")
        on = st.robot_side() == "on"
        for p in self.placed:
            meta = catalog.meta(p.item)
            r = max(meta["size"][0], meta["size"][1]) / 2 if catalog.item(p.item)["fixed"] else 0.03
            if not catalog.item(p.item)["fixed"] and (st.holds(p.pos[0], p.pos[1]) and p.pos[2] > st.top - 0.05) != on:
                continue          # it lies on the table and the robot stands on the floor, or the other way round
            for (fx, fy), hx, hy in st.foot():
                lx, ly = st.to_local(p.pos[0], p.pos[1])
                dx, dy = lx - fx, ly - fy
                c, s_ = math.cos(st.robot_turn), math.sin(st.robot_turn)
                u, v = c * dx + s_ * dy, -s_ * dx + c * dy
                if abs(u) < hx + r and abs(v) < hy + r:
                    raise RobotError("furniture is in the way" if catalog.item(p.item)["fixed"]
                                     else f"the {catalog.item(p.item)['label'].lower()} is where the robot would stand: move it first")

    def robot_place(self, uid: str) -> dict:
        """Where a station's robot is, for its Move / Rotate panel."""
        st = self.station(uid)
        x, y, _ = st.to_world(*st.robot_xy)
        side = st.robot_side()
        stands = st.stands()
        return {"at": [round(x, 4), round(y, 4), round(st.mount_z, 4)],
                "heading": round(math.degrees(st.yaw + st.robot_turn), 2),
                "side": side, "stand": round(stands[0][4] - stands[0][3], 4) if stands else 0.0,
                "lift": st.liftable, "fixed_why": st.fixed_why(), "moved": st.moved,
                "surface": round(st.surface_z(), 4), **({"bare": True} if st.bare else {})}

    def rename_station(self, uid: str, name: str):
        st = self.station(uid)
        if st is None:
            raise RobotError("no such station")
        st.name = name.strip()[:40] or st.name

    def station_spot(self, x: float, y: float, yaw: float = 0.0, exclude: str | None = None,
                     kind: str | None = None, robot: str | None = None) -> dict:
        """Whether a station fits with its centre at (x, y): on the floor, clear of the other
        stations and of furniture. Its floor area is its table's, or a walking humanoid's room
        (Station.area). The kind and robot are the moved station's own (else a table arm's)."""
        own = self.station(exclude) if exclude else None
        if kind is None:
            kind = own.kind if own else "table"
        if robot is None:
            robot = own.robot if own else "franka"
        if kind == "bare":            # a robot on its own: on whatever is there
            return self.robot_spot(robot, x, y, yaw, exclude)
        if self.space and own is None:
            return {"pos": [round(x, 4), round(y, 4)], "yaw": yaw, "valid": False,
                    "reason": "no tables in space: use Add robot and fix it to a spacecraft's anchor point"}
        probe = W.Station("probe", robot, (x, y), yaw, kind=kind, open_cell=bool(own and own.open_cell))
        if own is not None and own.robot == robot:    # its robot where it has been put
            probe.robot_at, probe.robot_turn, probe.robot_z = own.robot_at, own.robot_turn, own.robot_z
        pts = probe.area_points()
        for st in self.stations:
            if st.uid == exclude:
                continue
            if (any(st.claims(px, py, 0.15) for px, py in pts)
                    or any(probe.claims(px, py, 0.15) for px, py in st.area_points())):
                return {"pos": [round(x, 4), round(y, 4)], "yaw": yaw, "valid": False,
                        "reason": f"too close to {st.name or st.uid}"}
        for p in self.placed:
            if catalog.item(p.item)["fixed"]:
                fx, fy, _ = catalog.meta(p.item)["size"]
                if probe.claims(p.pos[0], p.pos[1], max(fx, fy) / 2):
                    return {"pos": [round(x, 4), round(y, 4)], "yaw": yaw, "valid": False,
                            "reason": "furniture is in the way"}
        if max(abs(x), abs(y)) > self.floor_half:
            return {"pos": [round(x, 4), round(y, 4)], "yaw": yaw, "valid": False, "reason": "off the floor"}
        return {"pos": [round(x, 4), round(y, 4)], "yaw": yaw, "valid": True, "reason": ""}

    def probe_station(self, u: float, v: float, yaw: float = 0.0, exclude: str | None = None,
                      kind: str | None = None, robot: str | None = None) -> dict:
        """Where a station dragged over the view at (u, v) would stand (on the floor). A robot on
        its own ("bare") stands on whatever the pointer is over: the floor, a table, furniture."""
        p0, d = self.pixel_ray(u, v)
        own = self.station(exclude) if exclude else None
        if (kind or (own.kind if own else "")) == "bare":
            return self._probe_bare(p0, d, yaw, exclude, robot or (own.robot if own else "franka"))
        if d[2] >= -1e-6:
            self.overlay = []
            return {"valid": False, "reason": "off the floor"}
        if kind is None:
            kind = self.station(exclude).kind if exclude and self.station(exclude) else "table"
        hit = p0 + (-p0[2] / d[2]) * d
        out = self.station_spot(float(hit[0]), float(hit[1]), yaw, exclude, kind)
        ghost = W.Station("probe", "franka", tuple(out["pos"]), yaw, kind=kind)
        sx, sy = ghost.footprint()
        top = ghost.top
        col = [0.25, 0.55, 1.0] if out["valid"] else [1.0, 0.3, 0.25]
        rx, ry, _ = ghost.to_world(*ghost.robot_xy)
        self.overlay = [
            {"type": "box", "size": [sx / 2 + 0.03, sy / 2 + 0.03, 0.002], "pos": [hit[0], hit[1], 0.002],
             "yaw": yaw, "rgba": [*col, 0.45]},
            {"type": "box", "size": [sx / 2, sy / 2, top / 2], "pos": [hit[0], hit[1], top / 2], "yaw": yaw,
             "rgba": [*col, 0.16]},
            {"type": "cylinder", "size": [0.09, 0.35, 0], "pos": [rx, ry, top + 0.35], "yaw": 0.0,
             "rgba": [*col, 0.25]},
        ]
        return out

    def _probe_bare(self, p0, d, yaw, exclude, robot) -> dict:
        dist, _, _ = self._ray_past_robots(p0, d)
        if self.space:      # in orbit: onto the anchor point under the pointer, facing its way
            a = self.anchor_on_ray(p0, d, exclude, dist)
            if a is not None:
                # a new robot: the anchor's heading, turned by R as it is placed; one being moved: the anchor's
                out = self.robot_spot(robot, a["pos"][0], a["pos"][1], a["heading"] + (yaw if exclude is None else 0.0), exclude)
                g = out.get("ground", a["pos"][2])
                col = [0.25, 0.55, 1.0] if out["valid"] else [1.0, 0.3, 0.25]
                self.overlay = [{"type": "cylinder", "size": [0.14, 0.003, 0], "pos": [a["pos"][0], a["pos"][1], g + 0.004],
                                 "yaw": 0.0, "rgba": [*col, 0.55]},
                                {"type": "cylinder", "size": [0.09, 0.35, 0], "pos": [a["pos"][0], a["pos"][1], g + 0.35],
                                 "yaw": 0.0, "rgba": [*col, 0.25]}]
                return out
            self.overlay = []
            if WS.ROBOTS[robot].get("humanoid") or WS.ROBOTS[robot].get("mobile") or WS.ROBOTS[robot].get("legged"):
                return self.robot_spot(robot, 0.0, 0.0, yaw, exclude)
            return {"valid": False, "reason": self.no_anchor_reason()}
        if dist is None:
            if d[2] >= -1e-6:
                self.overlay = []
                return {"valid": False, "reason": "off the floor"}
            dist = -p0[2] / d[2]
        hit = p0 + dist * d
        out = self.robot_spot(robot, float(hit[0]), float(hit[1]), yaw, exclude)
        probe = W.Station("probe", robot, (float(hit[0]), float(hit[1])), yaw, kind="bare", ground=out["ground"])
        g, mz = out["ground"], probe.mount_z
        col = [0.25, 0.55, 1.0] if out["valid"] else [1.0, 0.3, 0.25]
        self.overlay = [{"type": "cylinder", "size": [0.12, 0.002, 0], "pos": [hit[0], hit[1], g + 0.003], "yaw": 0.0,
                         "rgba": [*col, 0.45]},
                        {"type": "cylinder", "size": [0.09, 0.35, 0], "pos": [hit[0], hit[1], mz + 0.35], "yaw": 0.0,
                         "rgba": [*col, 0.25]}]
        if mz - g > W.STAND_MIN:       # the stand it would get
            self.overlay.append({"type": "box", "size": [0.08, 0.08, (mz - g) / 2], "pos": [hit[0], hit[1], (g + mz) / 2],
                                 "yaw": yaw, "rgba": [*col, 0.16]})
        return out

    def frame_station(self, uid: str | None = None, glide: bool = True):
        """Point the main view at a station (its table, from the front corner)."""
        st = self.station(uid)
        if st is not None:
            self._set_view(self.station_view(st), glide)

    @staticmethod
    def station_view(st) -> dict:
        """Where the main view goes to frame a station. The page gets it with each robot, so it
        can start gliding there the moment a robot is clicked, without waiting for the server."""
        top = st.top
        if st.bare:          # the robot itself
            cx, cy, _ = st.to_world(0.3, 0.0)
            return {"lookat": [cx, cy, max(st.mount_z - 0.1, 0.4)], "distance": 2.6,
                    "azimuth": (145.0 + math.degrees(st.yaw)) % 360, "elevation": -26.0}
        if st.libero:        # the room's table (or floor area), in front of the robot
            rx, ry = st.robot_xy
            cx, cy, _ = st.to_world(rx + 0.6, ry)
            return {"lookat": [cx, cy, max(top - 0.15, 0.2)], "distance": 3.2,
                    "azimuth": (145.0 + math.degrees(st.yaw)) % 360, "elevation": -32.0}
        cx, cy, _ = st.to_world(0.0, 0.0)
        return {"lookat": [cx, cy, top - 0.15], "distance": 2.8,
                "azimuth": (145.0 + math.degrees(st.yaw)) % 360, "elevation": -28.0}

    def frame_lab(self, glide: bool = True):
        """Pull back to show every station."""
        xs = [st.pos[0] for st in self.stations] or [0.0]
        ys = [st.pos[1] for st in self.stations] or [0.0]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        span = max(max(xs) - min(xs), max(ys) - min(ys), 2.0)
        target = {"lookat": [cx, cy, 0.5], "distance": 2.2 + 1.3 * span, "azimuth": 145.0, "elevation": -35.0}
        self._set_view(target, glide)

    def _set_view(self, target: dict, glide: bool):
        self.view_gen += 1          # pages drawing their own view follow only these moves, not their own echoes
        if not glide:
            c = self.view
            c.lookat[:] = target["lookat"]
            c.distance, c.azimuth, c.elevation = target["distance"], target["azimuth"], target["elevation"]
            self._glide = None
            return
        self._glide = {**target, "t0": time.time()}

    def _glide_step(self):
        """Ease the main view towards where it is gliding (half a second or so). Called by
        both the video and the pose stream: at most one step per frame time."""
        g = self._glide
        if g is None:
            return
        now = time.time()
        if now - getattr(self, "_glide_t", 0.0) < 0.03:
            return
        self._glide_t = now
        c = self.view
        k = 0.22
        c.lookat[:] = np.array(c.lookat) + k * (np.array(g["lookat"]) - np.array(c.lookat))
        c.distance += k * (g["distance"] - c.distance)
        daz = (g["azimuth"] - c.azimuth + 540) % 360 - 180
        c.azimuth = (c.azimuth + k * daz) % 360
        c.elevation += k * (g["elevation"] - c.elevation)
        if (np.linalg.norm(np.array(g["lookat"]) - np.array(c.lookat)) < 0.002 and abs(daz) < 0.2
                and abs(g["distance"] - c.distance) < 0.005) or time.time() - g["t0"] > 2.0:
            self._set_view(g, False)

    def scene_info(self, sel: str | None = None) -> dict:
        if self.scene_mode == "wetlab":
            t = WT.TASKS[self.wetlab_task]
            return {"mode": "wetlab", "objects": [], "paused": self.paused, "selected": self.selected,
                    "time": round(self.d.time, 3), "realtime_factor": round(self.rt_factor, 3),
                    "task": t.id, "title": t.title, "language": t.prompt, "active": "robot",
                    "robots": [{"id": "robot", "robot": self.robot, "name": "Robot", "label": self.P["name"],
                                "gripper": self.P["gripper"]}]}
        with self.lock:
            self._sync_placed()
            items = []
            for p in self.placed:
                it = catalog.item(p.item)
                R = self.obj_rot(p.uid)
                items.append({**p.as_dict(), "label": it["label"], "fixed": it["fixed"], "removable": True,
                              "euler": W.rot_euler(R), "tilt": self.can_tilt(p.uid) == "",
                              "tilt_why": self.can_tilt(p.uid),
                              "mid": [round(float(v), 4) for v in self._obj_mid(p, R)],
                              "bodies": sorted(b for b, u in self.body_uid.items() if u == p.uid),
                              "lift": self.can_lift(p.uid) == "", "lift_why": self.can_lift(p.uid),
                              **({"at": self.obj_at(p.uid)} if p.uid == sel else {}),
                              # a conveyor that runs (conveyor.py): its speed, which only the user sets
                              **({"speed": CV.speed_of(p)} if CV.is_conveyor(p.item) else {}),
                              # an AI-made object (aimade.py) isn't in the page's library list: its own details
                              **({"ai": {"size": catalog.meta(p.item)["size"], "mass": catalog.meta(p.item)["mass"],
                                         "collision": "Simple shapes, made by AI", "thumb": f"/pg/thumb/{p.item}.png",
                                         "parts": catalog.meta(p.item)["parts"],
                                         "friction": catalog.meta(p.item)["friction"]}}
                                 if it.get("ai") else {})})
            return {"mode": "free", "objects": items, "paused": self.paused, "selected": self.selected,
                    "time": round(self.d.time, 3), "realtime_factor": round(self.rt_factor, 3),
                    "active": self.active_station,
                    "robots": [self._robot_info(st) for st in self.stations]}

    def _robot_info(self, st: W.Station) -> dict:
        out = st.as_dict()
        if st.uid in self.arms:
            out["base"] = [round(float(v), 3) for v in self._base_mid(self.arms[st.uid])]
            out["bodies"] = sorted(int(b) for b in self.arms[st.uid].bodies | self.stand_bodies.get(st.uid, set()))
            out["front_cam"] = "front" in self.arms[st.uid].P["cameras"]
            out["side_cams"] = [k for k in ("front", "right") if k in self.arms[st.uid].P["cameras"]]
        out["place"] = self.robot_place(st.uid)
        sx, sy = st.footprint()
        out["table"] = {"half": [round(sx / 2, 4), round(sy / 2, 4)], "top": round(float(st.top), 4)}
        out["view"] = {k: ([round(float(x), 4) for x in v] if k == "lookat" else round(float(v), 3))
                       for k, v in self.station_view(st).items()}
        if "libero" in out and st.uid in self.checkers:      # LIBERO's goal check, live
            out["libero"]["now"] = self.libero_goal(st.uid)
        if "wetrobo" in out:                                 # WetRobo's check, live
            out["wetrobo"]["now"] = self.wetrobo_goal(st.uid)
        return out

    @staticmethod
    def _base_mid(arm):
        """Where a robot's tag hangs: its base, or the middle of a two-arm robot's two bases."""
        sides = getattr(arm, "sides", None)
        if sides:
            return sum(a.base_tf()[0] for a in sides.values()) / len(sides)
        return arm.base_tf()[0]

    # ---------------------------------------------------- pause / play
    def play(self):
        with self.lock:
            self._wall0, self._sim0 = time.perf_counter(), self.d.time
            self.paused = False

    def pause(self):
        with self.lock:
            self.paused = True

    # ------------------------------------------------------ the camera
    # A request from a page that draws the view itself names its own camera (thread-local, for the
    # length of that request): picking and placing then follow what that page shows.
    _req = threading.local()

    def _cam_frame(self):
        c = getattr(self._req, "cam", None) or self.view
        az, el = math.radians(c.azimuth), math.radians(c.elevation)
        fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        pos = np.array(c.lookat) - c.distance * fwd
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        return pos, fwd, right, up

    def set_view_aspect(self, aspect: float):
        """Match the main view's shape to the page's box, so it fills it (about a megapixel)."""
        aspect = float(np.clip(aspect, 0.5, 4.0))
        h = math.sqrt(VIEW_W * VIEW_H / aspect)
        w = h * aspect
        k = min(1.0, MAX_W / w, MAX_H / h)
        self.view_size = (int(w * k) // 2 * 2, int(h * k) // 2 * 2)

    def pixel_ray(self, u: float, v: float, aspect: float | None = None):
        """World ray through a point of the main view (u, v in 0..1 from the top left)."""
        if aspect is None:
            aspect = getattr(self._req, "aspect", None) or self.view_size[0] / self.view_size[1]
        pos, fwd, right, up = self._cam_frame()
        t = math.tan(math.radians(FOVY) / 2)
        d = fwd + (2 * u - 1) * t * aspect * right + (1 - 2 * v) * t * up
        return pos, d / np.linalg.norm(d)

    def use_camera(self, cam: dict | None):
        """For this request: pick and place through the camera the page drew (or the shared one)."""
        if not cam:
            self._req.cam = self._req.aspect = None
            return
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = [float(v) for v in cam["lookat"]]
        c.distance, c.azimuth, c.elevation = float(cam["distance"]), float(cam["azimuth"]), float(cam["elevation"])
        self._req.cam, self._req.aspect = c, float(cam.get("aspect") or 0) or None

    def orbit(self, d_az=0.0, d_el=0.0, zoom=1.0, pan=(0.0, 0.0)):
        c = self.view
        c.azimuth = (c.azimuth + d_az) % 360
        c.elevation = float(np.clip(c.elevation + d_el, -89, -3))
        c.distance = float(np.clip(c.distance * zoom, 0.4, 48.0))
        if pan != (0.0, 0.0):
            _, fwd, right, _ = self._cam_frame()
            flat = np.array([fwd[0], fwd[1], 0.0])
            flat /= max(np.linalg.norm(flat), 1e-9)
            c.lookat[:] = np.array(c.lookat) + c.distance * (pan[0] * right + pan[1] * flat)

    def move_camera(self, right=0.0, forward=0.0, up=0.0):
        """Slide the main view's camera over the floor (right/forward, keeping its angle) or
        raise/lower it, in metres. Only the audience view moves; the robot's cameras don't."""
        c = self.view
        _, fwd, r, _ = self._cam_frame()
        flat = np.array([fwd[0], fwd[1], 0.0])
        flat /= max(np.linalg.norm(flat), 1e-9)
        p = np.array(c.lookat) + right * r + forward * flat
        p[2] = float(np.clip(p[2] + up, -0.5, 3.0))
        c.lookat[:] = p

    def focus(self, target):
        self.view.lookat[:] = target

    # ---------------------------------------------------- picking, placing
    def _ray(self, p0, d, exclude_body=-1, solid=False):
        """The first thing a ray meets: (distance or None, body). solid: what can be touched too
        (collision shapes, MuJoCo's group 3), for where something rests on a big hollow spacecraft."""
        gid = np.zeros(1, np.int32)
        groups = np.array([1, 1, 1, int(solid), 0, 0], np.uint8)
        with self.lock:
            dist = mujoco.mj_ray(self.m, self.d, np.asarray(p0, float), np.asarray(d, float),
                                 groups, 1, exclude_body, gid)
            body = int(self.m.geom_bodyid[gid[0]]) if dist >= 0 else -1
            # the excluded object's other parts (a lid, a door) don't count either
            own = getattr(self, "body_uid", {}).get(exclude_body)
            skipped = 0.0
            while own is not None and dist >= 0 and self.body_uid.get(body) == own:
                skipped += dist + 1e-4
                dist = mujoco.mj_ray(self.m, self.d, np.asarray(p0, float) + skipped * np.asarray(d, float),
                                     np.asarray(d, float), groups, 1, body, gid)
                body = int(self.m.geom_bodyid[gid[0]]) if dist >= 0 else -1
            if dist >= 0:
                dist += skipped
            # mj_ray sees geoms only; a soft object is hit where the ray passes close to its shape.
            dn = np.asarray(d, float) / np.linalg.norm(d)
            for f, uid in getattr(self, "flex_uid", {}).items():
                fb = self.m.body(f"obj_{uid}").id
                if fb == exclude_body:
                    continue
                tf = _ray_flex(self.m, self.d, f, np.asarray(p0, float), dn)
                if tf is not None:
                    tf /= float(np.linalg.norm(d))
                    if dist < 0 or tf < dist:
                        dist, body = tf, fb
        return (dist if dist >= 0 else None), body

    def _owner(self, body: int):
        """What a body is: ("robot", station), ("table", station), ("object", uid) or
        ("floor", None). In LIBERO and Wet Lab the station is "robot"."""
        if body in self.robot_bodies or any(body in v for v in self.stand_bodies.values()):
            return "robot", self.body_station.get(body, "robot")
        if body in self.body_station:
            return "table", self.body_station[body]
        while body > 0:
            if body in self.body_uid:
                return "object", self.body_uid[body]
            body = self.m.body_parentid[body]
        return "floor", None

    def pick(self, u, v) -> dict:
        p0, d = self.pixel_ray(u, v)
        dist, body = self._ray(p0, d)
        if self.space and self.scene_mode == "free":      # a free anchor point: add a robot there
            a = self.anchor_on_ray(p0, d, None, dist)
            if a is not None:
                return {"kind": "anchor", "anchor": a["id"], "point": a["pos"], "host": a["host"], "name": a["name"]}
        if dist is None:
            return {"kind": "none"}
        kind, uid = self._owner(body)
        hit = (p0 + dist * d).round(4).tolist()
        out = {"kind": kind, "uid": uid, "point": hit}
        if kind in ("robot", "table"):
            out["station"] = uid
        if kind == "object":
            p = self.find(uid)
            out["item"] = p.item
            out["label"] = catalog.item(p.item)["label"]
            out["removable"] = True
        return out

    def _ray_past_robots(self, p0, d, exclude_body=-1):
        """A ray that goes on through robots: (distance to the first thing that isn't a robot,
        body, distance to the first robot it passed or None)."""
        p0, d = np.asarray(p0, float), np.asarray(d, float)
        robot_at, skipped, excl = None, 0.0, exclude_body
        for _ in range(40):
            dist, body = self._ray(p0 + skipped * d, d, excl)
            if dist is None or body not in self.robot_bodies:
                return (None if dist is None else dist + skipped), body, robot_at
            if robot_at is None:
                robot_at = skipped + dist
            skipped += dist + 1e-4
            excl = body
        return None, -1, robot_at

    def obj_rot(self, uid: str) -> np.ndarray:
        """An object's orientation now (from the physics), as a rotation matrix."""
        p = self.find(uid)
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{uid}")
        if b >= 0 and self.m.body_jntnum[b] and not catalog.item(p.item)["soft"]:
            return W._rot(self.d.xquat[b])
        return W._rot(p.quat or W.yaw_quat(p.yaw))

    def support(self, item: str, x: float, y: float, yaw: float = 0.0, top: float = 3.0,
                exclude_uid: str | None = None, rot=None, lift: float = 0.0) -> dict:
        """Where an item dropped with its middle over (x, y) comes to rest: on the highest surface
        under it (it stacks on whatever is there), turned by yaw, or by the rotation rot (a 3x3
        matrix) when given; lift (m) holds it that far above that surface instead. A robot arm
        above that surface is fine as long as the item fits under it; a robot's base, or an arm
        lower than the item's top, is in the way."""
        meta = catalog.meta(item)
        R = W.euler_rot((0, 0, math.degrees(yaw))) if rot is None else np.asarray(rot, float)
        pts = W.box_points(meta["size"]) @ R.T
        mid = R @ np.array([0.0, 0.0, meta["size"][2] / 2])
        ox, oy = x - mid[0], y - mid[1]          # the item's own origin (its bottom centre)
        bottom, height = pts[:, 2].min(), pts[:, 2].max() - pts[:, 2].min()
        excl = -1
        if exclude_uid:
            with self.lock:
                excl = self.m.body(f"obj_{exclude_uid}").id
        zs, owners, robot_low = [], set(), None
        for px, py in {(round(float(a), 5), round(float(b), 5)) for a, b in pts[:, :2]}:
            dist, body, robot_at = self._ray_past_robots((ox + px, oy + py, top), (0, 0, -1.0), excl)
            if robot_at is not None:
                robot_low = top - robot_at if robot_low is None else min(robot_low, top - robot_at)
            if dist is None:
                zs.append(0.0)
                owners.add(("floor", None))
                continue
            zs.append(top - dist)
            owners.add(self._owner(body))
        z = max(zs)
        reason = ""
        feet = [(ox + px, oy + py) for px, py in pts[:, :2]]
        if any(st.libero and st.holds(fx, fy, 0.05) for st in self.stations for fx, fy in feet):
            reason = "a LIBERO room keeps LIBERO's own objects, so nothing can be added to it"
        elif any(st.near_base(fx, fy, BASE_RADIUS) for st in self.stations for fx, fy in feet):
            reason = "a robot's base is there"
        elif robot_low is not None and robot_low < z + lift + height + 0.005:
            reason = ("a robot is in the way" if robot_low < z + 0.03 else
                      f"the robot arm is in the way: it hangs {100 * (robot_low - z):.0f} cm above here "
                      f"and this is {100 * height:.0f} cm tall")
        on = sorted({catalog.item(self.find(u).item)["label"] for k, u in owners if k == "object" and self.find(u)}
                    | {f"the table of {self.station(u).name}" for k, u in owners if k == "table" and self.station(u)})
        level = max(zs) - min(zs) < 0.03
        surface = on[0] if len(on) == 1 else ("the floor" if not on else " / ".join(on))
        return {"pos": [round(ox, 4), round(oy, 4), round(z - bottom + 0.0005 + lift, 4)], "surface": surface,
                "valid": not reason, "level": level, "reason": reason,
                "box": self._ghost_box(meta["size"], R, (x, y, z + lift + height / 2 + 0.0005), pts)}

    @staticmethod
    def _ghost_box(size, R, mid, pts):
        """The space an item takes, as a box: its own box turned about the vertical if it stands
        upright, else the upright box around it."""
        upright = abs(R[2, 2] - 1) < 1e-6
        half = [s / 2 for s in size] if upright else list((pts.max(0) - pts.min(0)) / 2)
        return {"mid": [round(float(v), 4) for v in mid], "half": [round(float(v), 4) for v in half],
                "yaw": round(math.atan2(R[1, 0], R[0, 0]), 4) if upright else 0.0}

    def probe(self, item: str, u: float, v: float, yaw: float = 0.0, exclude_uid: str | None = None,
              preview: bool = False) -> dict:
        """Where an item being dragged over the view at (u, v) would land. preview: the page draws
        the item itself there (a drag from the library), so the ghost is only the glow under it."""
        p0, d = self.pixel_ray(u, v)
        excl = -1
        if exclude_uid:
            with self.lock:
                excl = self.m.body(f"obj_{exclude_uid}").id
        # through a robot arm, to the surface under it (what's under the arm can be reached)
        dist, body, _ = self._ray_past_robots(p0, d, excl)
        if dist is None:
            if d[2] >= -1e-6:
                return {"valid": False, "reason": "off the floor"}
            dist = -p0[2] / d[2]
        hit = p0 + dist * d
        # Over a container (bowl, crate, tray...) big enough to hold it: drop it in the middle.
        kind, uid = self._owner(body) if dist is not None else ("floor", None)
        if kind == "object" and uid != exclude_uid:
            it = catalog.item(self.find(uid).item)
            mine, theirs = catalog.meta(item)["size"], catalog.meta(it["id"])["size"]
            if it["hollow"] and not it["fixed"] and max(mine[:2]) < min(theirs[:2]):
                with self.lock:
                    c = self.d.xpos[self.m.body(f"obj_{uid}").id]
                hit = np.array([c[0], c[1], hit[2]])
        if abs(hit[0]) > self.floor_half + 1.0 or abs(hit[1]) > self.floor_half + 1.0:
            return {"valid": False, "reason": "off the floor"}
        rot = None
        if exclude_uid:                 # a moved object keeps how it's turned
            with self.lock:
                rot = self.obj_rot(exclude_uid)
            if yaw:
                rot = W.axis_rot("z", math.degrees(yaw)) @ rot
        out = self.support(item, float(hit[0]), float(hit[1]), yaw, exclude_uid=exclude_uid, rot=rot)
        self.set_ghost(item, out, yaw, preview)
        return out

    def set_ghost(self, item, spot, yaw=0.0, preview=False):
        ok = spot.get("valid", False)
        col = [0.25, 0.55, 1.0] if ok else [1.0, 0.3, 0.25]
        if "box" not in spot:
            self.overlay = []
            return
        (x, y, zm), (hx, hy, hz) = spot["box"]["mid"], spot["box"]["half"]
        self.overlay = [
            # the drop spot, glowing on the surface it lands on
            {"type": "box", "size": [hx + 0.02, hy + 0.02, 0.0015], "pos": [x, y, zm - hz + 0.001],
             "yaw": spot["box"]["yaw"], "rgba": [*col, 0.45]},
            # the space the item will take
            {"type": "box", "size": [hx, hy, hz], "pos": [x, y, zm], "yaw": spot["box"]["yaw"], "rgba": [*col, 0.18]},
        ][:1 if preview else 2]

    def clear_ghost(self):
        self.overlay = []

    def _selection_overlay(self):
        out = []
        with self.lock:
            if self.scene_mode == "free" and len(self.stations) > 1:
                a = self.arms.get(self.active_station)
                if a is not None:    # the station the page is looking at: a ring at its robot's foot
                    bp = self.d.xpos[a.base_body].copy()
                    if a.robot == "fr3_duo":   # its origin stands 20 cm above the table, on its riser
                        bp[2] -= WS.FR3_DUO_ORIGIN_HEIGHT
                    elif isinstance(a, (Humanoid, Mobile, Quadruped)):   # it stands on the floor: the ring at its feet
                        bp[2] = 0.0
                    out.append({"type": "cylinder", "size": [0.17, 0.002, 0], "pos": [bp[0], bp[1], bp[2] + 0.002],
                                "yaw": 0.0, "rgba": [0.15, 0.45, 0.95, 0.55]})
            sel = self.selected
            p = self.find(sel) if sel else None
            if p is None:
                return out
            b = self.m.body(f"obj_{sel}").id
            pos = self.d.xpos[b].copy()
            q = self.d.xquat[b]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        sx, sy, _ = catalog.meta(p.item)["size"]
        return out + [{"type": "box", "size": [sx / 2 + 0.015, sy / 2 + 0.015, 0.001], "pos": [pos[0], pos[1], pos[2] + 0.001],
                       "yaw": yaw, "rgba": [0.95, 0.55, 0.15, 0.55]}]

    # ---------------------------------------------------- main view
    def start(self):
        super().start()
        threading.Thread(target=self._view_loop, daemon=True, name="view").start()

    def want_frames(self):
        self._last_view_req = time.time()

    def latest_frame(self, after: int, timeout=1.0):
        self.want_frames()
        with self._frame_cv:
            self._frame_cv.wait_for(lambda: self._frame[0] > after, timeout)
            return self._frame

    def _view_loop(self):
        ver, r, rd, size = None, None, None, None
        types = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
        opt = mujoco.MjvOption()
        seq = 0
        while self._running:
            if time.time() - self._last_view_req > 3.0:   # nobody is watching
                time.sleep(0.05)
                continue
            t0 = time.perf_counter()
            self._glide_step()
            with self.lock:
                if ver != self._model_ver or size != self.view_size:
                    if ver != self._model_ver:
                        rd = mujoco.MjData(self.m)
                    ver, m, size = self._model_ver, self.m, self.view_size
                    if r is not None:
                        r.close()
                    r = mujoco.Renderer(m, size[1], size[0])
                rd.qpos[:] = self.d.qpos
                rd.time = self.d.time
            mujoco.mj_kinematics(m, rd)
            mujoco.mj_camlight(m, rd)
            r.update_scene(rd, camera=self.view, scene_option=opt)
            sc = r.scene
            if self.scene_mode == "free":
                tron.draw(sc, time.time())
            for g in self.overlay + self.zone + self._selection_overlay():
                if sc.ngeom >= sc.maxgeom:
                    break
                mat = np.zeros(9)
                mujoco.mju_quat2Mat(mat, np.array(W.yaw_quat(g["yaw"])))
                mujoco.mjv_initGeom(sc.geoms[sc.ngeom], types[g["type"]], np.array(g["size"], float),
                                    np.array(g["pos"], float), mat, np.array(g["rgba"], np.float32))
                sc.ngeom += 1
            img = r.render()
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=82)
            seq += 1
            with self._frame_cv:
                self._frame = (seq, buf.getvalue())
                self._frame_cv.notify_all()
            time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t0)))
