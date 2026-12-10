"""Real-time physics, the robot controller, sensors and cameras.

The world never pauses: physics runs against the wall clock in its own thread.
Agents only see what the real robot (a Franka Panda with its hand, or a UR5e with a
Robotiq 2F-85) and its cameras would report:
joint encoders, the controller's TCP pose, wrist force/torque, gripper status,
and camera images (colour + depth). Ground-truth object poses are only
available to the evaluator, never to the robot API.
"""
from __future__ import annotations

import bisect
import json
import pathlib
import queue
import threading
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import scene as S
from . import tasks as T
from . import sonic as SO
from . import dog as DG

CTRL_DT = 0.008                # trajectory sample period (s)
TRACKING_LIMIT = 0.25          # rad of joint tracking error before a protective stop
CAM_W, CAM_H = 640, 480
LOCK_SLICE = 0.008     # s: the longest the physics loop keeps the scene to itself at a time


# ---------------------------------------------------------------- pose helpers
def quat_from_rotvec(rv) -> np.ndarray:
    rv = np.asarray(rv, float)
    ang = np.linalg.norm(rv)
    q = np.zeros(4)
    if ang < 1e-12:
        q[0] = 1.0
        return q
    mujoco.mju_axisAngle2Quat(q, rv / ang, ang)
    return q


def rotvec_from_quat(q) -> np.ndarray:
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def quat_from_mat(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def mat_from_quat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


def quintic(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


class RobotError(Exception):
    """Raised for commands a real controller would reject."""


@dataclass
class Motion:
    t0: float
    times: np.ndarray
    qs: np.ndarray
    done: threading.Event = field(default_factory=threading.Event)
    result: str = "running"


# ------------------------------------------------------------------- one robot
WALL_GROUP = 5     # geom group of a LIBERO room's walls (playground/libero.py ROOM_WALL_GROUP)


def _robot_view(camera: str) -> mujoco.MjvOption:
    """What a robot's own camera draws: MuJoCo's default groups, plus a LIBERO room's walls
    (as in LIBERO). The "side" camera is the audience's view from outside the room: no walls."""
    opt = mujoco.MjvOption()
    if camera != "side":
        opt.geomgroup[WALL_GROUP] = 1
    return opt


class Arm:
    """One robot in the world: its controller, gripper, wrist sensor and cameras.

    A scene usually has one (the robot cell, LIBERO); the playground's lab can have several,
    each attached with its own name prefix. The world (physics, time, rendering) is the Sim's.
    """
    # Defaults for the robots built on Arm without its __init__ (a two-arm robot, the RB-Y1).
    busy = ""
    driven = False
    parent = None

    def __init__(self, sim: "Sim", robot: str, prefix: str = "", uid: str = "robot",
                 world_cameras: str | None = None):
        self.sim = sim
        self.uid = uid
        self.prefix = prefix
        # One arm of a two-arm robot ("aloha:left") reports to the pair (TwoArm), which logs for it.
        self.side = robot.split(":")[1] if ":" in robot else ""
        self.parent: "TwoArm | None" = None
        # Why the arm takes no motion commands of its own right now (a G1's arm while its
        # whole-body controller moves it as part of a movement such as crawling), or "".
        self.busy = ""
        # True while another controller sets the arm's joint targets (a G1's whole-body
        # controller after a movement that used the arms, until the next arm command).
        self.driven = False
        self.robot = robot if self.side else S.robot_name(robot)
        self.P = S.profile_for(self.robot, prefix, world_cameras)
        self.rng = np.random.default_rng()
        self.events: list[dict] = []
        self._log_f = None
        self.run_dir = None
        self.recording_from = 0.0
        self.motion: Motion | None = None
        self.mode = "running"
        self.stop_reason = ""
        self.state_log: list[dict] = []
        self.task = None

    # world shortcuts
    @property
    def m(self):
        return self.sim.m

    @property
    def d(self):
        return self.sim.d

    @property
    def lock(self):
        return self.sim.lock

    def _index(self):
        """Look up the robot's joints, actuators, sites and bodies in the current model."""
        P, m = self.P, self.sim.m
        self.n_arm = len(P["arm_joints"])
        self.arm_qadr = np.array([m.joint(j).qposadr[0] for j in P["arm_joints"]])
        self.arm_dadr = np.array([m.joint(j).dofadr[0] for j in P["arm_joints"]])
        self.arm_act = np.array([m.actuator(a).id for a in P["arm_actuators"]])
        self.grip_act = m.actuator(P["grip_actuator"]).id
        # Grippers with a motor per finger (the reBot DevArm): the others follow the first.
        self.grip_also = [m.actuator(a).id for a in P.get("grip_also", ())]
        # A vacuum tool (the big arms') has no fingers: its "gripper" is the vacuum itself.
        self.suction = bool(P.get("suction"))
        if not self.suction:
            self.grip_qadr = m.joint(P["grip_joint"]).qposadr[0]
            self.grip_dadr = m.joint(P["grip_joint"]).dofadr[0]
        self.tcp_site = m.site(P["tcp_site"]).id
        # A wrist force/torque sensor, where the robot has one (the ViperX has none).
        self.has_ft = bool(P.get("ft_site"))
        self.ft_site = m.site(P["ft_site"]).id if self.has_ft else -1
        self.ft_body = m.body(P["ft_body"]).id if self.has_ft else -1
        self.base_body = m.body(P["base_body"]).id
        # The frame poses are given in: the arm's base, or the robot's own reference frame where it
        # has one (an FR3 Duo's arms are mounted tilted; both report in the Duo's origin frame).
        self.frame_body = m.body(P.get("frame_body") or P["base_body"]).id
        self.ready_q = P["ready_q"]
        jid = [m.joint(j).id for j in P["arm_joints"]]
        # A joint that turns without end (the Kinova Gen3's 1, 3, 5, 7) is kept within one turn
        # either way of zero.
        lim = m.jnt_limited[jid].astype(bool)
        self.joint_lo = np.where(lim, m.jnt_range[jid, 0], -2 * np.pi)
        self.joint_hi = np.where(lim, m.jnt_range[jid, 1], 2 * np.pi)
        self.grip_force_base = m.actuator_forcerange[self.grip_act].copy()
        self.grip_force_full = float(m.actuator_gainprm[self.grip_act, 0])     # a vacuum tool's rated pull (N)
        # A servo-driven gripper (ALOHA) is limited at its joint (the servo's effort limit).
        if self.suction:
            tool = m.body(P["tool_body"]).id
            self.cup_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == tool and m.geom_margin[g] > 0}
        else:
            self.grip_jnt = m.joint(P["grip_joint"]).id
            self.grip_jnt_force_base = m.jnt_actfrcrange[self.grip_jnt].copy()
        self.sensors = P.get("sensors", ("ft_force", "ft_torque"))
        self._ik_data = mujoco.MjData(m)
        # this robot's own joints (arm, gripper, fingers): kept when the scene is rebuilt
        root = self.base_body
        self.bodies = {b for b in range(m.nbody) if self._in_subtree(b, root)}
        self.own_joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_bodyid[j] in self.bodies]
        self.own_limited = [j for j in range(m.njnt) if m.jnt_bodyid[j] in self.bodies and m.jnt_limited[j]
                            and m.jnt_type[j] in (int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE))]

    def _in_subtree(self, b, root):
        m = self.sim.m
        while b > 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return False

    def reset_pose(self):
        """Arm to its ready pose, gripper open (call with the lock held, before mj_forward)."""
        d = self.sim.d
        d.qpos[self.arm_qadr] = self.ready_q
        d.ctrl[self.arm_act] = self.ready_q
        d.ctrl[self.grip_act] = self._grip_ctrl(0.0)
        # Finger joints whose zero lies outside their travel (the WidowX 250 S's) start inside it,
        # not with the fingers through each other.
        m = self.sim.m
        for j in self.own_limited:
            a = m.jnt_qposadr[j]
            d.qpos[a] = np.clip(d.qpos[a], *m.jnt_range[j])

    def reset_state(self):
        """Controller state back to power-on (motion, protective stop, gripper, wrist sensor)."""
        self.motion = None
        self.mode = "running"           # or "protective_stop"
        self.stop_reason = ""
        self.grip_target = 0.0
        self.grip_cmd = 0.0
        self.grip_rate = 255.0
        self.ft_offset = np.zeros(6)
        # A real wrist force estimate is off by up to its rated accuracy until it is tared.
        fb, tb = self.P.get("ft_bias", (0.0, 0.0))
        self.ft_bias = np.concatenate([self.rng.uniform(-fb, fb, 3), self.rng.uniform(-tb, tb, 3)])
        self.events = []
        self.state_log = []
        self.recording_from = self.sim.d.time

    def snapshot(self) -> dict:
        """This robot's joint positions and commands by name, to carry over a scene rebuild."""
        m, d = self.sim.m, self.sim.d
        q = {n: d.qpos[m.joint(n).qposadr[0]] for n in self.own_joints}
        return {"q": q, "arm_ctrl": d.ctrl[self.arm_act].copy(), "grip_ctrl": d.ctrl[self.grip_act]}

    def restore(self, snap: dict):
        m, d = self.sim.m, self.sim.d
        for n, v in snap["q"].items():
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j >= 0:
                d.qpos[m.jnt_qposadr[j]] = v
        d.ctrl[self.arm_act] = snap["arm_ctrl"]
        d.ctrl[self.grip_act] = snap["grip_ctrl"]

    def log_event(self, event: str, **kw):
        if self.parent is not None:          # one arm of a pair: the pair's log, marked with the arm
            return self.parent.log_event(event, arm=self.side, **kw)
        ev = {"t": round(self.sim.d.time, 4), "event": event, **kw}
        if self.uid != "robot":
            ev["robot"] = self.uid
        self.events.append(ev)
        f = self._log_f or self.sim._log_f
        if f:
            f.write(json.dumps(ev) + "\n")
            f.flush()

    def open_log(self, run_dir):
        with self.lock:
            if self._log_f:
                self._log_f.close()
            self.run_dir = pathlib.Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._log_f = open(self.run_dir / "states.jsonl", "a")

    def close_log(self):
        with self.lock:
            if self._log_f:
                self._log_f.close()
            self._log_f = None

    # ---------------------------------------------------------- controller
    def _control(self):
        d = self.sim.d
        mo = self.motion
        if mo is not None:
            t = d.time - mo.t0
            if t >= mo.times[-1]:
                d.ctrl[self.arm_act] = mo.qs[-1]
                if np.max(np.abs(d.qvel[self.arm_dadr])) < 0.02 or t > mo.times[-1] + 1.0:
                    mo.result = "done"
                    mo.done.set()
                    self.motion = None
            else:
                i = np.searchsorted(mo.times, t)
                a = (t - mo.times[i - 1]) / (mo.times[i] - mo.times[i - 1])
                d.ctrl[self.arm_act] = mo.qs[i - 1] + a * (mo.qs[i] - mo.qs[i - 1])
        # Gripper: ramp the command at the requested speed (Robotiq-style).
        step = self.grip_rate * self.sim.m.opt.timestep
        self.grip_cmd += np.clip(self.grip_target - self.grip_cmd, -step, step)
        d.ctrl[self.grip_act] = self._grip_ctrl(self.grip_cmd)
        for a in self.grip_also:
            d.ctrl[a] = d.ctrl[self.grip_act]
        # Safety checks (every 10 steps).
        if self.mode == "running" and not self.driven and int(d.time / self.sim.m.opt.timestep) % 10 == 0:
            err = np.max(np.abs(d.ctrl[self.arm_act] - d.qpos[self.arm_qadr]))
            reflex = self._reflex(self._ft_external()) if self.has_ft else ""
            if reflex:
                self._protective_stop(reflex)
            elif err > TRACKING_LIMIT:
                self._protective_stop(f"joint tracking error {err:.2f} rad (arm blocked)")

    def _protective_stop(self, reason: str):
        self.mode = "protective_stop"
        self.stop_reason = reason
        self.sim.d.ctrl[self.arm_act] = self.sim.d.qpos[self.arm_qadr]
        if self.motion:
            self.motion.result = "protective_stop: " + reason
            self.motion.done.set()
            self.motion = None
        self.log_event("protective_stop", reason=reason)

    # ------------------------------------------------------------------ IK
    def _fk(self, q):
        dd = self._ik_data
        dd.qpos[self.arm_qadr] = q
        mujoco.mj_kinematics(self.sim.m, dd)
        mujoco.mj_comPos(self.sim.m, dd)
        return dd.site_xpos[self.tcp_site].copy(), dd.site_xmat[self.tcp_site].reshape(3, 3).copy()

    def ik(self, pos_w, quat_w, q0, iters=200, tol_p=2e-4, tol_r=2e-3):
        """Damped least squares IK for the TCP. Returns joint angles or None."""
        q = np.array(q0, float)
        m = self.sim.m
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        R_goal = mat_from_quat(quat_w)
        for _ in range(iters):
            p, R = self._fk(q)
            e_p = pos_w - p
            R_err = R_goal @ R.T
            e_r = np.zeros(3)
            mujoco.mju_quat2Vel(e_r, quat_from_mat(R_err), 1.0)
            if np.linalg.norm(e_p) < tol_p and np.linalg.norm(e_r) < tol_r:
                return q
            mujoco.mj_jacSite(m, self._ik_data, jacp, jacr, self.tcp_site)
            J = np.vstack([jacp[:, self.arm_dadr], jacr[:, self.arm_dadr]])
            e = np.concatenate([e_p, e_r])
            lam = 1e-3
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.joint_lo, self.joint_hi)
        return None

    # ------------------------------------------------------- base frame
    def base_tf(self):
        """Robot base frame (world) position and rotation."""
        d = self.sim.d
        return d.xpos[self.frame_body].copy(), d.xmat[self.frame_body].reshape(3, 3).copy()

    def to_world(self, p_b, R_b=None):
        bp, bR = self.base_tf()
        pw = bp + bR @ np.asarray(p_b)
        return (pw, bR @ R_b) if R_b is not None else pw

    def to_base(self, p_w, R_w=None):
        bp, bR = self.base_tf()
        pb = bR.T @ (np.asarray(p_w) - bp)
        return (pb, bR.T @ R_w) if R_w is not None else pb

    # ------------------------------------------------------------ commands
    def _check_running(self):
        if self.mode != "running":
            raise RobotError(f"robot is in protective stop ({self.stop_reason}); call unlock_protective_stop()")
        if self.busy:
            raise RobotError(self.busy)
        if self.parent is not None and hasattr(self.parent, "claim_arms"):
            self.parent.claim_arms()

    def move_l(self, pose, speed=0.25, accel=None) -> Motion:
        """Straight-line tool move to pose [x,y,z,rx,ry,rz] (base frame, rotation vector)."""
        pose = np.asarray(pose, float)
        if pose.shape != (6,):
            raise RobotError("pose must be [x, y, z, rx, ry, rz]")
        speed = float(np.clip(speed, 0.001, self.P["cart_vmax"]))
        with self.lock:
            self._check_running()
            q_start = self.sim.d.ctrl[self.arm_act].copy()
            # Solve on the robot as it stands now (a humanoid's arms ride on its moving body).
            self._ik_data.qpos[:] = self.sim.d.qpos
            p0, R0 = self._fk(q_start)
            p1, R1 = self.to_world(pose[:3], mat_from_quat(quat_from_rotvec(pose[3:])))
        q0, q1 = quat_from_mat(R0), quat_from_mat(R1)
        dist = np.linalg.norm(p1 - p0)
        ang = 2 * np.arccos(min(1.0, abs(float(np.dot(q0, q1)))))
        T = max(1.875 * dist / speed, 1.875 * ang / self.P["rot_vmax"], 0.2)
        times = np.arange(0.0, T + CTRL_DT, CTRL_DT)
        times[-1] = T
        qs = np.zeros((len(times), self.n_arm))
        q = q_start
        for k, t in enumerate(times):
            s = quintic(t / T)
            sol = self.ik(p0 + s * (p1 - p0), slerp(q0, q1, s), q, iters=60 if k else 200)
            if sol is None or (k and np.max(np.abs(sol - q)) > 0.3):
                raise RobotError("target pose is unreachable along a straight line"
                                 f" (failed at {100*s:.0f}% of the path)")
            qs[k] = q = sol
        return self._start_motion(self._within_joint_limits(times, qs), qs,
                                  kind="move_l", target=pose.round(5).tolist())

    def move_j(self, joints, speed=1.0) -> Motion:
        q1 = np.asarray(joints, float)
        if q1.shape != (self.n_arm,):
            raise RobotError(f"joints must have {self.n_arm} values (radians)")
        if np.any(q1 < self.joint_lo) or np.any(q1 > self.joint_hi):
            raise RobotError("joint target outside joint limits")
        speed = float(np.clip(speed, 0.01, float(np.max(self.P["joint_vmax"]))))
        with self.lock:
            self._check_running()
            q0 = self.sim.d.ctrl[self.arm_act].copy()
        T = max(1.875 * np.max(np.abs(q1 - q0)) / speed, 0.2)
        times = np.arange(0.0, T + CTRL_DT, CTRL_DT)
        times[-1] = T
        qs = q0 + quintic(times / T)[:, None] * (q1 - q0)
        return self._start_motion(self._within_joint_limits(times, qs), qs,
                                  kind="move_j", target=q1.round(5).tolist())

    def move_j_ik(self, pose, speed=1.0) -> Motion:
        """Joint-space move to a tool pose (path is not a straight line)."""
        pose = np.asarray(pose, float)
        with self.lock:
            q0 = self.sim.d.ctrl[self.arm_act].copy()
            self._ik_data.qpos[:] = self.sim.d.qpos
            pw, Rw = self.to_world(pose[:3], mat_from_quat(quat_from_rotvec(pose[3:])))
        sol = self.ik(pw, quat_from_mat(Rw), q0)
        if sol is None:
            # The solver can stall from the current arm angles (far moves, joint limits): retry
            # from the ready pose and a few fixed starting angles, keep the one nearest the arm.
            rng = np.random.default_rng(0)
            seeds = [self.ready_q, (self.joint_lo + self.joint_hi) / 2]
            seeds += [rng.uniform(self.joint_lo, self.joint_hi) for _ in range(6)]
            sols = [s for s in (self.ik(pw, quat_from_mat(Rw), q, iters=400) for q in seeds)
                    if s is not None]
            sol = min(sols, key=lambda s: np.max(np.abs(s - q0))) if sols else None
        if sol is None:
            raise RobotError("target pose is unreachable")
        return self.move_j(sol, speed)

    def _start_motion(self, times, qs, **info) -> Motion:
        with self.lock:
            self._check_running()
            if self.motion:
                self.motion.result = "replaced by a new command"
                self.motion.done.set()
            mo = Motion(self.sim.d.time, times, qs)
            self.motion = mo
            # How long the move will take (unless replaced or stopped first): the run's timeline
            # draws it as a bar.
            self.log_event("command", seconds=round(float(times[-1]), 3), **info)
            return mo

    def stop(self):
        with self.lock:
            if self.motion:
                self.motion.result = "stopped"
                self.motion.done.set()
                self.motion = None
            self.sim.d.ctrl[self.arm_act] = self.sim.d.qpos[self.arm_qadr]
            self.log_event("command", kind="stop")

    def unlock(self):
        with self.lock:
            self.sim.d.ctrl[self.arm_act] = self.sim.d.qpos[self.arm_qadr]
            self.mode = "running"
            self.stop_reason = ""
            self.log_event("command", kind="unlock_protective_stop")

    def _within_joint_limits(self, times, qs):
        """Stretch a trajectory in time until no joint exceeds its speed or acceleration limit
        (a real controller slows the motion down rather than tracking it badly)."""
        if len(times) < 3:
            return times
        dt = np.diff(times)
        v = np.diff(qs, axis=0) / dt[:, None]
        a = np.diff(v, axis=0) / dt[1:, None]
        k = max(1.0, np.max(np.abs(v) / self.P["joint_vmax"]),
                np.sqrt(np.max(np.abs(a) / self.P["joint_amax"])))
        return times * k

    def gripper_move(self, position, speed=255, force=150):
        position = float(np.clip(position, 0, 255))
        P = self.P
        m = self.sim.m
        with self.lock:
            self.grip_target = position
            sp = float(np.clip(speed, 0, 255)) / 255.0
            fo = float(np.clip(force, 0, 255)) / 255.0
            if self.suction:
                # The vacuum builds and vents in about a quarter of a second; `force` sets its level.
                self.grip_rate = 255.0 / 0.25
                m.actuator_gainprm[self.grip_act, 0] = self.grip_force_full * (0.2 + 0.8 * fo)
            elif "grip_speed_mm_s" in P:
                # Both fingers move at up to the rated speed; 0..255 spans the full stroke.
                full = 255.0 * 2 * P["grip_speed_mm_s"] / P["grip_stroke_mm"]
                self.grip_rate = max(0.1, sp) * full
                lo, hi = P["grip_force_n"]
                # The tendon force splits over both fingers, so it is twice the squeeze.
                f = 2 * (lo + (hi - lo) * fo)
                m.actuator_forcerange[self.grip_act] = [-f, f]
            elif "grip_ctrl_range" in P:
                self.grip_rate = 40.0 + 360.0 * sp
                if P.get("grip_force_at") == "actuator":     # limited at the gripper's motor (PiPER)
                    for a in [self.grip_act, *self.grip_also]:
                        m.actuator_forcerange[a] = self.grip_force_base * (0.2 + 0.8 * fo)
                else:
                    m.jnt_actfrcrange[self.grip_jnt] = self.grip_jnt_force_base * (0.2 + 0.8 * fo)
            else:
                self.grip_rate = 40.0 + 360.0 * sp
                m.actuator_forcerange[self.grip_act] = self.grip_force_base * (0.2 + 0.8 * fo)
            self.log_event("command", kind="gripper", position=position, speed=speed, force=force)

    def zero_ft(self):
        if not self.has_ft:
            raise RobotError("this robot has no wrist force/torque sensor")
        with self.lock:
            self.ft_offset = self._ft_compensated(offset=False)

    # ------------------------------------------------------------- sensors
    def _reflex(self, w) -> str:
        """Reason for a protective stop if the external wrench is outside the safe range."""
        P = self.P
        (flo, fhi), (tlo, thi) = P["reflex_force"], P["reflex_torque"]
        f, t = w[:3], w[3:]
        if "reflex_force_norm" in P and np.linalg.norm(f) > P["reflex_force_norm"]:
            return f"wrist force {np.linalg.norm(f):.0f} N exceeded {P['reflex_force_norm']:.0f} N"
        for i, ax in enumerate("xyz"):
            if not flo[i] <= f[i] <= fhi[i]:
                return f"external force F{ax} {f[i]:.0f} N outside {flo[i]:.0f}..{fhi[i]:.0f} N (cartesian reflex)"
            if not tlo[i] <= t[i] <= thi[i]:
                return f"external torque M{ax} {t[i]:.1f} Nm outside {tlo[i]:.0f}..{thi[i]:.0f} Nm (cartesian reflex)"
        return ""

    def _ft_external(self) -> np.ndarray:
        """True external wrench at the flange (no sensor bias, no tare)."""
        return self._ft_compensated(offset=False) - self.ft_bias

    def _ft_compensated(self, offset=True) -> np.ndarray:
        """Wrist force/torque in the tool flange frame, with the gripper's weight removed,
        as the sensor reports it (including its bias)."""
        d, m = self.sim.d, self.sim.m
        raw_f = d.sensor(self.sensors[0]).data.copy()
        raw_t = d.sensor(self.sensors[1]).data.copy()
        R = d.site_xmat[self.ft_site].reshape(3, 3)
        mass = m.body_subtreemass[self.ft_body]
        Fg = R.T @ (mass * m.opt.gravity)
        r = R.T @ (d.subtree_com[self.ft_body] - d.site_xpos[self.ft_site])
        f = raw_f + Fg
        t = raw_t + np.cross(r, Fg)
        out = np.concatenate([f, t]) + self.ft_bias
        return out - self.ft_offset if offset else out

    def _grip_ctrl(self, position):
        """Actuator command for a gripper position on the 0 (open) .. 255 (closed) scale."""
        if "grip_ctrl_range" in self.P:          # the actuator's own units (ALOHA: finger travel, m)
            a, b = self.P["grip_ctrl_range"]
            return a + (b - a) * position / 255.0
        o = self.P["grip_ctrl_open"]
        return o + (255.0 - 2 * o) * position / 255.0   # o=0: same scale; o=255: reversed

    def gripper_status(self):
        d, P = self.sim.d, self.P
        if self.suction:
            # Like a vacuum switch: with the vacuum on, "object detected" when a cup is on something.
            pos = float(np.clip(d.ctrl[self.grip_act], 0, 1) * 255.0)
            moving = bool(abs(self.grip_cmd - self.grip_target) > 0.5)
            m = self.sim.m
            held = pos > 0 and any(
                (c.geom1 in self.cup_geoms and m.geom_bodyid[c.geom2] not in self.bodies)
                or (c.geom2 in self.cup_geoms and m.geom_bodyid[c.geom1] not in self.bodies)
                for c in d.contact[:d.ncon])
            obj = 0 if moving else 2 if held else 3
            return {"position": round(pos, 1), "requested": round(self.grip_target, 1),
                    "object_detected": bool(held and not moving), "status_code": obj, "moving": moving}
        q_open, q_closed = P["grip_open"], P.get("grip_closed", 0.0)
        pos = float(np.clip((d.qpos[self.grip_qadr] - q_open) / (q_closed - q_open) * 255.0, 0, 255))
        vel = abs(float(d.qvel[self.grip_dadr]))
        moving = bool(abs(self.grip_cmd - self.grip_target) > 0.5 or vel > 0.05)   # plain bool for JSON
        meet = P.get("grip_meet")      # where the fingers touch each other, when short of fully closed
        meet = 255.0 * (meet - q_open) / (q_closed - q_open) if meet is not None else 255.0
        if moving:
            obj = 0
        elif self.grip_target - pos > 6 and pos < meet - 6:
            obj = 2   # stopped early while closing: something is between the fingers
        elif pos - self.grip_target > 6:
            obj = 1   # stopped early while opening
        else:
            obj = 3   # reached the requested position, no object
        return {"position": round(pos, 1), "requested": round(self.grip_target, 1),
                "object_detected": obj in (1, 2), "status_code": obj, "moving": moving}

    def state(self) -> dict:
        with self.lock:
            d = self.sim.d
            q = d.qpos[self.arm_qadr] + self.rng.normal(0, 2e-5, self.n_arm)
            qd = d.qvel[self.arm_dadr].copy()
            pw, Rw = d.site_xpos[self.tcp_site].copy(), d.site_xmat[self.tcp_site].reshape(3, 3).copy()
            pb, Rb = self.to_base(pw, Rw)
            out = {
                "time": round(d.time, 4),
                "mode": self.mode,
                "protective_stop_reason": self.stop_reason,
                "moving": self.motion is not None,
                "joint_positions": q.round(5).tolist(),
                "joint_velocities": qd.round(4).tolist(),
                "tcp_pose": np.concatenate([pb, rotvec_from_quat(quat_from_mat(Rb))]).round(5).tolist(),
            }
            if self.has_ft:
                fn, tn = self.P["ft_noise"]
                ft = self._ft_compensated() + np.concatenate([self.rng.normal(0, fn, 3), self.rng.normal(0, tn, 3)])
                out["tcp_force"] = ft.round(3).tolist()
            out["gripper"] = self.gripper_status()
            out["realtime_factor"] = round(self.sim.rt_factor, 3)
            return out

    def ground_truth(self) -> dict:
        """Object poses (in this robot's base frame) for scoring only. Never exposed through
        the robot API."""
        with self.lock:
            m, d = self.sim.m, self.sim.d
            out = {}
            for i in range(m.nbody):
                name = m.body(i).name
                j = m.body_jntadr[i]
                if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    p = self.to_base(d.xpos[i])
                    out[name] = {"pos": p.round(5).tolist(), "quat": d.xquat[i].round(5).tolist()}
            # Soft objects (the playground's flexes) have no single pose: their shape's centre,
            # lowest and highest point, and extent along the base frame's axes.
            for f in range(m.nflex):
                a, n = int(m.flex_vertadr[f]), int(m.flex_vertnum[f])
                V = np.array([self.to_base(v) for v in d.flexvert_xpos[a:a + n]])
                out[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f)] = {
                    "pos": V.mean(0).round(5).tolist(), "low": round(float(V[:, 2].min()), 5),
                    "high": round(float(V[:, 2].max()), 5), "extent": np.ptp(V, 0).round(5).tolist(), "soft": True}
            # Objects' moving parts (a lid's hinge, a drawer's slide): radians or metres.
            joints = {m.joint(j).name: round(float(d.qpos[m.jnt_qposadr[j]]), 5) for j in range(m.njnt)
                      if m.body(m.jnt_bodyid[j]).name.startswith("obj_")
                      and int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))}
            return {"time": round(d.time, 4), "task": self.task, "objects": out, "joints": joints}

    def calibration(self) -> dict:
        """Camera calibration as a lab would have it after a hand-eye calibration: intrinsics,
        the fixed camera's pose in the base frame, and the wrist camera's pose in the TCP frame.
        Poses use OpenCV camera axes (x right, y down, z forward)."""
        m = self.sim.m
        with self.lock:
            d = mujoco.MjData(m)
            d.qpos[:] = self.sim.d.qpos
        mujoco.mj_forward(m, d)
        bp, bR = d.xpos[self.frame_body], d.xmat[self.frame_body].reshape(3, 3)
        tp, tR = d.site_xpos[self.tcp_site], d.site_xmat[self.tcp_site].reshape(3, 3)
        out = {}
        for name, cam in self.P["cameras"].items():
            if name == "side":
                continue
            cid = m.camera(cam).id
            f = (CAM_H / 2) / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
            Rw = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            pw = d.cam_xpos[cid]
            if name == "wrist":
                frame, p, R = "tcp", tR.T @ (pw - tp), tR.T @ Rw
            else:
                frame, p, R = "base", bR.T @ (pw - bp), bR.T @ Rw
            out[name] = {"intrinsics": {"fx": f, "fy": f, "cx": CAM_W / 2, "cy": CAM_H / 2,
                                        "width": CAM_W, "height": CAM_H, "distortion": [0, 0, 0, 0, 0]},
                         "pose_frame": frame, "position": p.round(5).tolist(),
                         "rotation": R.round(6).tolist(), "depth_units": "metres along the camera z axis"}
        return out

    def state_at(self, t: float) -> dict | None:
        """The logged robot readings closest before sim time t (for rewinding the viewer)."""
        log = self.state_log
        i = bisect.bisect_right([s["time"] for s in log], t) - 1
        return log[max(i, 0)] if log else None

    def render(self, camera: str, **kw) -> dict:
        return self.sim.render(camera, arm=self, **kw)


class TwoArm(Arm):
    """A two-arm robot (ALOHA): one robot in the lab, one AI run, two arms. Each arm is an Arm
    of its own ("left", "right") with its own base frame, controller, gripper and wrist camera;
    its commands go to that arm (the robot API's /left/..., /right/...). The pair keeps the
    log, the run and the shared cameras, reads both arms, and stops both."""

    def __init__(self, sim: "Sim", robot: str, prefix: str = "", uid: str = "robot",
                 world_cameras: str | None = None):
        self.sim = sim
        self.uid = uid
        self.prefix = prefix
        self.side = ""
        self.parent = None
        self.robot = S.robot_name(robot)
        self.P = S.profile_for(self.robot, prefix, world_cameras)
        self.sides: dict[str, Arm] = {}
        for side in self.P["sides"]:
            a = Arm(sim, f"{self.robot}:{side}", prefix, uid)
            a.parent = self
            self.sides[side] = a
        self.rng = np.random.default_rng()
        self.events: list[dict] = []
        self._log_f = None
        self.run_dir = None
        self.recording_from = 0.0
        self.state_log: list[dict] = []
        self.task = None
        self.has_ft = False

    # The pair's status is its arms'.
    @property
    def mode(self):
        return "protective_stop" if any(a.mode != "running" for a in self.sides.values()) else "running"

    @property
    def stop_reason(self):
        return "; ".join(f"{s} arm: {a.stop_reason}" for s, a in self.sides.items() if a.stop_reason)

    @property
    def motion(self):
        """An arm's move still under way if there is one, else an arm's last move."""
        ms = [a.motion for a in self.sides.values() if a.motion is not None]
        return next((m for m in ms if not m.done.is_set()), ms[0] if ms else None)

    @motion.setter
    def motion(self, v):
        if v is None:              # a rebuild drops both arms' motions
            for a in self.sides.values():
                a.motion = None

    def _index(self):
        m = self.sim.m
        for a in self.sides.values():
            a._index()
        arms = list(self.sides.values())
        self.base_body = self.frame_body = m.body(self.prefix + "base").id
        self.bodies = set().union(*(a.bodies for a in arms))
        self.own_joints = [j for a in arms for j in a.own_joints]
        self.n_arm = sum(a.n_arm for a in arms)
        self.arm_qadr = np.concatenate([a.arm_qadr for a in arms])
        self.arm_dadr = np.concatenate([a.arm_dadr for a in arms])
        self.arm_act = np.concatenate([a.arm_act for a in arms])
        self.joint_lo = np.concatenate([a.joint_lo for a in arms])
        self.joint_hi = np.concatenate([a.joint_hi for a in arms])
        self.ready_q = np.concatenate([a.ready_q for a in arms])
        self.P["arm_joints"] = [j for a in arms for j in a.P["arm_joints"]]

    def reset_pose(self):
        for a in self.sides.values():
            a.reset_pose()

    def reset_state(self):
        for a in self.sides.values():
            a.reset_state()
        self.events = []
        self.state_log = []
        self.recording_from = self.sim.d.time

    def snapshot(self) -> dict:
        return {s: a.snapshot() for s, a in self.sides.items()}

    def restore(self, snap: dict):
        for s, a in self.sides.items():
            if s in snap:
                a.restore(snap[s])

    def _control(self):
        for a in self.sides.values():
            a._control()

    # ------------------------------------------------------------ commands
    def _which(self):
        raise RobotError(f"this robot has {len(self.sides)} arms: send each command to one of them "
                         f"({', '.join(self.sides)})")

    def move_l(self, *a, **k):
        self._which()

    move_j = move_j_ik = gripper_move = move_l

    def zero_ft(self):
        if any(a.has_ft for a in self.sides.values()):
            self._which()
        raise RobotError("this robot has no wrist force/torque sensors")

    def stop(self):
        for a in self.sides.values():
            a.stop()

    def unlock(self):
        for a in self.sides.values():
            a.unlock()

    # ------------------------------------------------------------- sensors
    def gripper_status(self):
        return {s: a.gripper_status() for s, a in self.sides.items()}

    def state(self) -> dict:
        with self.lock:
            out = {"time": round(self.sim.d.time, 4), "mode": self.mode,
                   "protective_stop_reason": self.stop_reason, "moving": self.motion is not None}
            for s, a in self.sides.items():
                st = a.state()
                for k in ("time", "realtime_factor"):
                    st.pop(k, None)
                out[s] = st
            out["realtime_factor"] = round(self.sim.rt_factor, 3)
            return out

    def base_tf(self):
        """The pair's readings and its cameras' poses are in the left arm's base frame."""
        return self.sides[next(iter(self.sides))].base_tf()

    def calibration(self) -> dict:
        """Each arm's calibration, in that arm's own frames: the fixed cameras in its base frame,
        its wrist camera in its TCP frame."""
        return {s: a.calibration() for s, a in self.sides.items()}


class HandArm(Arm):
    """One arm of a Unitree G1 with its Dex3-1 hand. The arm moves like any other (its joints
    follow the controller's trajectory, solved in the pelvis frame); the hand's seven joints close
    together on the 0..255 gripper scale (open flat to a fist), or are set one by one (hand_move).
    The arm's motors also get a feed-forward torque that holds the arm up against gravity."""

    gravity_comp = True

    def _index(self):
        super()._index()
        P, m = self.P, self.sim.m
        self.hand_act = np.array([m.actuator(a).id for a in P["hand_actuators"]])
        self.hand_jnt = np.array([m.joint(j).id for j in P["hand_joints"]])
        self.hand_qadr = m.jnt_qposadr[self.hand_jnt]
        self.hand_dadr = m.jnt_dofadr[self.hand_jnt]
        self.hand_lo, self.hand_hi = m.jnt_range[self.hand_jnt, 0].copy(), m.jnt_range[self.hand_jnt, 1].copy()
        self.hand_open = S.g1_hand_open(self.side)
        self.hand_closed = S.g1_hand_closed(self.side)
        self.hand_force_base = m.actuator_forcerange[self.hand_act].copy()
        self.tau_act = np.array([m.actuator(a + "_tau").id for a in P["arm_actuators"]])
        pre = P["tcp_site"][: -len(f"{self.side}_hand_tcp")]
        self.touch = {n: pre + f"touch_{self.side}_{n}" for n in
                      ("palm", "thumb_pad", "thumb_tip", "index_pad", "index_tip", "middle_pad", "middle_tip")}

    def reset_pose(self):
        d = self.sim.d
        d.qpos[self.arm_qadr] = self.ready_q
        d.ctrl[self.arm_act] = self.ready_q
        d.qpos[self.hand_qadr] = self.hand_open
        d.ctrl[self.hand_act] = self.hand_open

    def reset_state(self):
        super().reset_state()
        self.hand_target = self.hand_open.copy()
        self.hand_cmd = self.sim.d.ctrl[self.hand_act].copy()
        self.hand_rate = S.G1_HAND_VMAX.copy()
        self.sim.m.actuator_forcerange[self.hand_act] = self.hand_force_base * (0.2 + 0.8 * 150 / 255)

    def snapshot(self) -> dict:
        out = super().snapshot()
        out["hand_ctrl"] = self.sim.d.ctrl[self.hand_act].copy()
        return out

    def restore(self, snap: dict):
        super().restore(snap)
        if "hand_ctrl" in snap:
            self.sim.d.ctrl[self.hand_act] = snap["hand_ctrl"]

    def _control(self):
        super()._control()
        d, dt = self.sim.d, self.sim.m.opt.timestep
        # The hand's motors move toward their targets at up to their rated speed.
        step = self.hand_rate * dt
        self.hand_cmd += np.clip(self.hand_target - self.hand_cmd, -step, step)
        d.ctrl[self.hand_act] = self.hand_cmd
        # Gravity compensation through each arm motor's torque input (LeRobot's G1 gravity
        # compensation): the torque that holds the arm and hand where they are.
        d.ctrl[self.tau_act] = d.qfrc_bias[self.arm_dadr] if self.gravity_comp else 0.0

    def gripper_move(self, position, speed=255, force=150):
        position = float(np.clip(position, 0, 255))
        target = self.hand_open + (self.hand_closed - self.hand_open) * position / 255.0
        self._hand_to(target, speed, force)
        with self.lock:
            self.grip_target = position
            self.grip_cmd = position
            self.log_event("command", kind="gripper", position=position, speed=speed, force=force)

    def hand_move(self, joints, speed=255, force=150):
        """Set the hand's seven joints (rad), Unitree's order: thumb 0, 1, 2, middle 0, 1, index 0, 1."""
        q = np.asarray(joints, float)
        if q.shape != (7,):
            raise RobotError("a Dex3-1 hand has 7 joints: thumb 0, thumb 1, thumb 2, middle 0, middle 1, index 0, index 1")
        if np.any(q < self.hand_lo - 1e-6) or np.any(q > self.hand_hi + 1e-6):
            raise RobotError("hand joint target outside the joint limits "
                             f"({np.round(self.hand_lo, 3).tolist()} .. {np.round(self.hand_hi, 3).tolist()})")
        self._hand_to(q, speed, force)
        with self.lock:
            self.grip_target = self._closure(q)
            self.grip_cmd = self.grip_target
            self.log_event("command", kind="hand", joints=q.round(4).tolist(), speed=speed, force=force)

    def _hand_to(self, q, speed, force):
        sp = float(np.clip(speed, 0, 255)) / 255.0
        fo = float(np.clip(force, 0, 255)) / 255.0
        with self.lock:
            self.hand_target = np.clip(q, self.hand_lo, self.hand_hi)
            self.hand_rate = S.G1_HAND_VMAX * max(0.05, sp)
            self.sim.m.actuator_forcerange[self.hand_act] = self.hand_force_base * (0.2 + 0.8 * fo)

    def _closure(self, q) -> float:
        """How closed the hand is on the 0 (open) .. 255 (fist) scale: the mean over its joints."""
        span = self.hand_closed - self.hand_open
        moving = np.abs(span) > 1e-6
        return float(np.clip(np.mean((q[moving] - self.hand_open[moving]) / span[moving]) * 255, 0, 255))

    def gripper_status(self):
        d = self.sim.d
        q = d.qpos[self.hand_qadr]
        pos = self._closure(q)
        vel = float(np.max(np.abs(d.qvel[self.hand_dadr])))
        moving = bool(np.max(np.abs(self.hand_cmd - self.hand_target)) > 1e-3 or vel > 0.1)
        err = self.hand_target - q
        closing = (self.hand_closed - self.hand_open) * err > 0
        if moving:
            code = 0
        elif np.any(np.abs(err) > 0.1):     # a finger stopped short of its target: it's touching something
            code = 2 if np.any(closing & (np.abs(err) > 0.1)) else 1
        else:
            code = 3
        return {"position": round(pos, 1), "requested": round(self.grip_target, 1),
                "object_detected": code in (1, 2), "status_code": code, "moving": moving}

    def hand_state(self) -> dict:
        d, m = self.sim.d, self.sim.m
        lo, hi = S.G1_TOUCH_RANGE_N
        # A pressure array reads nothing below its threshold and saturates at its maximum.
        touch = {}
        for n, s in self.touch.items():
            f = float(d.sensor(s).data[0])
            touch[n] = round(min(f, hi), 3) if f >= lo else 0.0
        return {"joint_positions": d.qpos[self.hand_qadr].round(4).tolist(),
                "joint_velocities": d.qvel[self.hand_dadr].round(3).tolist(),
                "joint_torques": d.actuator_force[self.hand_act].round(3).tolist(),
                "pressure": touch}

    def state(self) -> dict:
        out = super().state()
        with self.lock:
            d = self.sim.d
            # Each motor's torque estimate: its position loop plus its torque input.
            out["joint_torques"] = (d.actuator_force[self.arm_act] + d.actuator_force[self.tau_act]).round(3).tolist()
            out["hand"] = self.hand_state()
        return out


# The movements SONIC's planner makes (NVIDIA's deploy, localmotion_kplanner.hpp: the motion sets
# its keyboard and gamepad offer; "lying face down" is left out there too). Moving ones go
# somewhere at a speed; still ones are poses. In some the arms are the AI's own (it moves them
# with arm commands and SONIC balances for them); in the others SONIC moves the arms as part
# of the movement (hands on the floor when crawling, swinging when running).
G1_MOVES = ("slow_walk", "walk", "run", "stealth_walk", "injured_walk", "forward_jump", "crawl",
            "walk_boxing", "left_punch", "right_punch", "random_punch", "left_hook", "right_hook",
            "ledge_walk", "carry_walk", "stealth_walk_2", "happy_walk", "zombie_walk", "gun_walk", "scared_walk")
G1_POSES = ("stand", "squat", "kneel", "kneel_two_legs", "boxing")
G1_ARMS_FREE = {"idle", "slow_walk", "walk", "squat", "kneel", "kneel_two_legs"}
G1_ON_FLOOR = {"crawl"}                           # on hands and knees
G1_FROM_FLOOR = {"crawl", "kneel", "kneel_two_legs", "squat"}


class Humanoid(TwoArm):
    """A Unitree G1: two arms with Dex3-1 hands (HandArm, "left" and "right", each driven by its
    own commands) on a body that NVIDIA's GEAR-SONIC whole-body controller (sonic.py) keeps
    balanced and moves: walking, running, crawling, kneeling and the other movements its planner
    makes, in a direction, at a speed, turning to face a way. In the movements that leave the
    arms free, the arms take their own commands and SONIC balances for where they are going."""

    def __init__(self, sim: "Sim", robot: str, prefix: str = "", uid: str = "robot",
                 world_cameras: str | None = None):
        super().__init__(sim, robot, prefix, uid, world_cameras)
        for side in list(self.sides):
            a = HandArm(sim, f"{self.robot}:{side}", prefix, uid)
            a.parent = self
            self.sides[side] = a
        self.loco = SO.Sonic()
        self.walk_motion: Motion | None = None
        self.pose_motion: Motion | None = None
        self.fallen = ""
        self.style = "idle"
        self.face = 0.0          # where it is to face (rad), in SONIC's planner frame
        self.height = None       # the body height asked for (m), squatting, kneeling and crawling
        self._arm_prev = None
        self._arms_sonic = False

    @property
    def mode(self):
        if self.fallen:
            return "protective_stop"
        return super().mode

    @property
    def stop_reason(self):
        return self.fallen or super().stop_reason

    @property
    def motion(self):
        for mo in (self.walk_motion, self.pose_motion):
            if mo is not None and not mo.done.is_set():
                return mo
        return TwoArm.motion.fget(self)

    @motion.setter
    def motion(self, v):
        if v is None:
            self.walk_motion = self.pose_motion = None
            for a in self.sides.values():
                a.motion = None

    def _index(self):
        m = self.sim.m
        for a in self.sides.values():
            a._index()
        arms = list(self.sides.values())
        pre = self.prefix
        self.base_body = self.frame_body = m.body(pre + "pelvis").id
        self.bodies = {b for b in range(m.nbody) if self._in_subtree(b, self.base_body)}
        self.own_joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_bodyid[j] in self.bodies]
        self.free_jnt = m.joint(pre + "floating_base_joint").id
        self.free_qadr = m.jnt_qposadr[self.free_jnt]
        self.free_dadr = m.jnt_dofadr[self.free_jnt]
        body = [pre + n for n in S.G1_BODY]
        self.body_qadr = np.array([m.joint(n).qposadr[0] for n in body])
        self.body_dadr = np.array([m.joint(n).dofadr[0] for n in body])
        self.body_act = np.array([m.actuator(n).id for n in body])
        self.leg_act = self.body_act[:15]
        self.n_arm = sum(a.n_arm for a in arms)
        arm_act = np.concatenate([a.arm_act for a in arms])
        self._arm_gains = (m.actuator_gainprm[arm_act, 0].copy(), -m.actuator_biasprm[arm_act, 2].copy())
        if getattr(self, "_arms_sonic", False):          # rebuilt while SONIC moves the arms
            self._set_arm_gains(True)
        self.arm_qadr = np.concatenate([a.arm_qadr for a in arms])
        self.arm_dadr = np.concatenate([a.arm_dadr for a in arms])
        self.arm_act = np.concatenate([a.arm_act for a in arms])
        self.joint_lo = np.concatenate([a.joint_lo for a in arms])
        self.joint_hi = np.concatenate([a.joint_hi for a in arms])
        self.ready_q = np.concatenate([a.ready_q for a in arms])
        self.P["arm_joints"] = [j for a in arms for j in a.P["arm_joints"]]
        self.leg_names = S.G1_BODY[:15]
        self.feet = [m.body(pre + f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.lidar_site = m.site(pre + "lidar").id
        self.torso = m.body(pre + "torso_link").id      # the lidar sits on it: its rays start inside
        self.imu = {k: pre + n for k, n in (("quat", "imu_quat"), ("gyro", "imu-pelvis-angular-velocity"),
                                             ("acc", "imu-pelvis-linear-acceleration"))}
        self._next_policy = None

    def reset_pose(self):
        d, m = self.sim.d, self.sim.m
        a = self.free_qadr
        d.qpos[a:a + 7] = m.qpos0[a:a + 7]
        d.qvel[self.free_dadr:self.free_dadr + 6] = 0
        stance = SO.DEFAULT_ANGLES[:15]
        d.qpos[self.body_qadr[:15]] = stance
        d.ctrl[self.leg_act] = stance
        for s in self.sides.values():
            s.reset_pose()

    def reset_state(self):
        super().reset_state()
        self.loco.reset()
        self.walk_motion = self.pose_motion = None
        self.fallen = ""
        self.style, self.face, self.height = "idle", 0.0, None
        self._set_arm_gains(False)
        for a in self.sides.values():
            a.busy = ""
        self._next_policy = None

    def _start_frame(self):
        """Where the robot was put down (its mount): the model's starting pose of its free joint."""
        a = self.free_qadr
        q0 = self.sim.m.qpos0[a:a + 7]
        return q0[:3].copy(), q0[3:].copy()

    def snapshot(self) -> dict:
        # The body's pose relative to where the robot was put down, so that it moves along when
        # its station is moved (an arm's base moves with its table; a humanoid stands by itself).
        d = self.sim.d
        a = self.free_qadr
        p0, q0 = self._start_frame()
        qi = np.zeros(4)
        mujoco.mju_negQuat(qi, q0)
        rel_q = np.zeros(4)
        mujoco.mju_mulQuat(rel_q, qi, d.qpos[a + 3:a + 7])
        rel_p = mat_from_quat(q0).T @ (d.qpos[a:a + 3] - p0)
        return {**super().snapshot(), "base": (rel_p, rel_q), "legs": d.qpos[self.body_qadr[:15]].copy(),
                "leg_ctrl": d.ctrl[self.leg_act].copy()}

    def restore(self, snap: dict):
        super().restore(snap)
        d = self.sim.d
        if "base" in snap:
            a = self.free_qadr
            p0, q0 = self._start_frame()
            rel_p, rel_q = snap["base"]
            d.qpos[a:a + 3] = p0 + mat_from_quat(q0) @ rel_p
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, q0, rel_q)
            d.qpos[a + 3:a + 7] = q
            d.qpos[self.body_qadr[:15]] = snap["legs"]
            d.ctrl[self.leg_act] = snap["leg_ctrl"]

    # ------------------------------------------------------------- control
    def _upright(self) -> str:
        """Why the robot has fallen, or "" while it holds the movement SONIC is making: its body
        tipped more than 60 degrees away from the movement's, or its pelvis 0.3 m below it."""
        d = self.sim.d
        q = d.sensor(self.imu["quat"]).data
        ref_z, ref_q = self.loco.reference_root()
        up, ref_up = SO.qrot(q, (0, 0, 1.0)), SO.qrot(ref_q, (0, 0, 1.0))
        if float(np.dot(up, ref_up)) < 0.5:
            return "the robot fell over (its body tipped past 60 degrees)"
        floor = self._start_frame()[0][2] - S.G1_PELVIS_HEIGHT
        if d.xpos[self.base_body][2] - floor < ref_z - 0.3:
            return "the robot fell over (its pelvis dropped to the floor)"
        return ""

    def _set_arm_gains(self, sonic: bool):
        """The G1's motors take their gains with every command: SONIC's own (and no gravity
        torque) while SONIC moves the arms, LeRobot's arm gains with gravity compensation while
        they follow arm commands."""
        m = self.sim.m
        kp, kd = (SO.KP[15:], SO.KD[15:]) if sonic else self._arm_gains
        m.actuator_gainprm[self.arm_act, 0] = kp
        m.actuator_biasprm[self.arm_act, 1] = -kp
        m.actuator_biasprm[self.arm_act, 2] = -kd
        for a in self.sides.values():
            a.gravity_comp = not sonic
            a.driven = sonic
        self._arms_sonic = sonic
        self._arm_prev = None

    def _arms_to_body(self, style: str):
        """A movement that uses the arms: SONIC moves them, and arm commands wait until the robot
        stands, walks, squats or kneels again. After it, SONIC keeps moving them (they hang as
        its movements put them) until the next arm command takes them back."""
        if style in G1_ARMS_FREE:
            for a in self.sides.values():
                a.busy = ""
            return
        for a in self.sides.values():
            if a.motion:
                a.motion.result = f"stopped: the arms are part of the {style} movement"
                a.motion.done.set()
                a.motion = None
            a.busy = (f"the arms are part of the robot's {style.replace('_', ' ')} movement; "
                      "they take arm commands again once it stands, walks, squats or kneels")
        if not self._arms_sonic:
            self._set_arm_gains(True)

    def claim_arms(self):
        """An arm command: the arms follow arm commands again, from where they are now."""
        if self._arms_sonic:
            d = self.sim.d
            d.ctrl[self.arm_act] = d.qpos[self.arm_qadr]
            self._set_arm_gains(False)

    def _finish(self, mo, result):
        if mo is not None and not mo.done.is_set():
            mo.result = result
            mo.done.set()

    def _control(self):
        for a in self.sides.values():
            a._control()
        d = self.sim.d
        if self.fallen:
            return
        if self._next_policy is None or d.time + 1e-9 >= self._next_policy:
            self._next_policy = (self._next_policy or d.time) + SO.CONTROL_DT
            reason = self._upright() if len(self.loco.clip) else ""
            if reason:
                # The G1 drops into its damping mode when it falls: the joints go limp.
                self.fallen = reason
                d.ctrl[self.leg_act] = d.qpos[self.body_qadr[:15]]
                for a in self.sides.values():
                    a.busy = ""
                    a._protective_stop(reason)
                for mo in (self.walk_motion, self.pose_motion):
                    self._finish(mo, "protective_stop: " + reason)
                self.walk_motion = self.pose_motion = None
                self.log_event("protective_stop", reason=reason)
                return
            wm = self.walk_motion
            if wm is not None and d.time - wm.t0 >= wm.times[-1]:
                self._halt()
                self._finish(wm, "done")
                self.walk_motion = None
            free = not self._arms_sonic
            if free:
                q = d.ctrl[self.arm_act].copy()
                dq = None if self._arm_prev is None else (q - self._arm_prev) / SO.CONTROL_DT
                self._arm_prev = q
                self.loco.set_arms(q, dq)
            else:
                self.loco.set_arms(None)
            target = self.loco.step(d.sensor(self.imu["quat"]).data, d.sensor(self.imu["gyro"]).data,
                                    d.qpos[self.body_qadr], d.qvel[self.body_dadr])
            d.ctrl[self.leg_act] = target[:15]
            if not free:
                d.ctrl[self.arm_act] = target[15:]
            pm = self.pose_motion
            if pm is not None and self.loco.plan_finished():
                self._finish(pm, "done")
                self.pose_motion = None

    # ------------------------------------------------------------ commands
    def _check_standing(self):
        if self.fallen:
            raise RobotError(f"{self.fallen}; it needs to be picked up (reset the robot)")

    def _command(self, style: str, direction=0.0, speed=None, height=None):
        """Ask SONIC for a movement: direction relative to where it is to face (rad, + left)."""
        k = SO.MODES[style]
        f = np.array([np.cos(self.face), np.sin(self.face), 0.0])
        mv = np.array([np.cos(self.face + direction), np.sin(self.face + direction), 0.0])
        self.loco.cmd = SO.Command.make(style, move=mv, face=f, speed=speed, height=height)
        self._arms_to_body(style)
        self.style = style
        return k

    def _halt(self):
        """The end of a timed movement: stop where it is (still on the floor when crawling)."""
        if self.style in G1_ON_FLOOR:
            c = self.loco.cmd
            self.loco.cmd = SO.Command(c.mode, (0, 0, 0), c.face, 0.0, c.height)
        else:
            self._command("idle")

    def _check_transition(self, style: str):
        if self.style in G1_ON_FLOOR and style not in G1_FROM_FLOOR:
            raise RobotError(f"the robot is down on the floor ({self.style.replace('_', ' ')}): "
                             "kneel or squat first, then stand")

    def move(self, style="walk", direction=0.0, speed=None, turn=0.0, seconds=1.0) -> Motion:
        """Move for some seconds, then stop: style (G1_MOVES), direction to go relative to the way
        it faces (rad, + to the left), speed (m/s, for the styles that take one), turn (rad, +
        to the left: turn to face that much further round first)."""
        if style not in G1_MOVES:
            raise RobotError(f"unknown movement {style!r}: one of {', '.join(G1_MOVES)}")
        seconds = float(seconds)
        if not 0 < seconds <= 60:
            raise RobotError("seconds must be between 0 and 60")
        k = SO.MODES[style]
        if speed is not None:
            if k not in SO.SPEED_RANGE:
                raise RobotError(f"{style} moves at its own speed: leave speed out")
            lo, hi = SO.SPEED_RANGE[k]
            if not lo <= float(speed) <= hi:
                raise RobotError(f"{style} speed must be within {lo} to {hi} m/s")
        with self.lock:
            self._check_standing()
            self._check_transition(style)
            self._finish(self.walk_motion, "replaced by a new command")
            self._finish(self.pose_motion, "replaced by a new command")
            self.pose_motion = None
            self.face += float(turn)
            height = self.height if style in G1_ON_FLOOR else None
            self._command(style, float(direction), speed, height)
            mo = Motion(self.sim.d.time, np.array([0.0, seconds]), np.zeros((2, 0)))
            self.walk_motion = mo
            self.log_event("command", kind="move", style=style, direction=round(float(direction), 4),
                           speed=speed, turn=round(float(turn), 4), seconds=round(seconds, 3))
            return mo

    def pose(self, pose="stand", height=None, turn=0.0) -> Motion:
        """Take a pose and hold it (G1_POSES), turning to face turn (rad, + left) further round:
        height (m, 0.2 to 0.8) for squatting and kneeling. Done once SONIC's motion into it has
        played out."""
        if pose not in G1_POSES:
            raise RobotError(f"unknown pose {pose!r}: one of {', '.join(G1_POSES)}")
        style = "idle" if pose == "stand" else pose
        if height is not None:
            if style in SO.STANDING:
                raise RobotError(f"{pose} has its own height: leave height out")
            if not SO.HEIGHT_RANGE[0] <= float(height) <= SO.HEIGHT_RANGE[1]:
                raise RobotError(f"height must be within {SO.HEIGHT_RANGE[0]} to {SO.HEIGHT_RANGE[1]} m")
        with self.lock:
            self._check_standing()
            self._check_transition(style)
            self._finish(self.walk_motion, "replaced by a new command")
            self._finish(self.pose_motion, "replaced by a new command")
            self.walk_motion = None
            self.face += float(turn)
            self.height = None if height is None else float(height)
            self._command(style, height=self.height)
            mo = Motion(self.sim.d.time, np.array([0.0, 60.0]), np.zeros((2, 0)))
            self.pose_motion = mo
            self.log_event("command", kind="pose", pose=pose, height=self.height, turn=round(float(turn), 4))
            return mo

    def stand(self):
        """Stop moving: stand where it is (or, down on the floor, stop crawling)."""
        with self.lock:
            if self.style in G1_ON_FLOOR:
                self._halt()
            elif self.style in SO.STANDING:
                self._command("idle")
            self._finish(self.walk_motion, "stopped")
            self.walk_motion = None
            self.log_event("command", kind="stand")

    def stop(self):
        self.stand()
        super().stop()

    def unlock(self):
        self._check_standing()
        super().unlock()

    # ------------------------------------------------------------- sensors
    def body_state(self) -> dict:
        d = self.sim.d
        q = d.qpos[self.body_qadr[:15]]
        c = self.loco.cmd
        return {
            "joint_names": self.leg_names,
            "joint_positions": q.round(4).tolist(),
            "joint_velocities": d.qvel[self.body_dadr[:15]].round(3).tolist(),
            "joint_torques": d.actuator_force[self.leg_act].round(2).tolist(),
            "imu": {"quaternion": d.sensor(self.imu["quat"]).data.round(5).tolist(),
                    "gyroscope": d.sensor(self.imu["gyro"]).data.round(4).tolist(),
                    "accelerometer": d.sensor(self.imu["acc"]).data.round(3).tolist()},
            "movement": "stand" if self.style == "idle" else self.style,
            "moving": self.walk_motion is not None,
            "speed_command": None if c.speed < 0 else round(c.speed, 3),
            "height_command": None if c.height < 0 else round(c.height, 3),
            "arms_free": not any(a.busy for a in self.sides.values()),
            "fallen": bool(self.fallen),
        }

    def state(self) -> dict:
        out = super().state()
        with self.lock:
            out["body"] = self.body_state()
        return out

    # The MID-360's field of view (Livox's specifications: 360 x 59 degrees, -7 to +52 degrees),
    # range 0.1 m to 40 m (10 % reflectivity); one scan here is a 1 degree x 2 degree grid.
    LIDAR_V = (-7.0, 52.0)
    LIDAR_RANGE = (0.1, 40.0)

    def lidar(self, h_step=1.0, v_step=2.0) -> dict:
        """One lidar scan: the points it hit, in the pelvis frame (m), with each ray's distance."""
        m = self.sim.m
        with self.lock:
            rd = mujoco.MjData(m)
            rd.qpos[:] = self.sim.d.qpos
            t = self.sim.d.time
        mujoco.mj_kinematics(m, rd)
        p0 = rd.site_xpos[self.lidar_site].copy()
        R = rd.site_xmat[self.lidar_site].reshape(3, 3)
        az = np.deg2rad(np.arange(0.0, 360.0, h_step))
        el = np.deg2rad(np.arange(self.LIDAR_V[0], self.LIDAR_V[1] + 1e-9, v_step))
        A, E = np.meshgrid(az, el)
        dirs = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3) @ R.T
        n = len(dirs)
        geomid = np.zeros(n, np.int32)
        dist = np.zeros(n)
        groups = np.array([1, 1, 1, 0, 0, 1], np.uint8)     # what the cameras see (visible shapes, LIBERO room walls)
        mujoco.mj_multiRay(m, rd, p0, dirs.reshape(-1).copy(), groups, 1, self.torso, geomid, dist, None, n,
                           self.LIDAR_RANGE[1])
        hit = (geomid >= 0) & (dist >= self.LIDAR_RANGE[0])
        bp, bR = rd.xpos[self.base_body], rd.xmat[self.base_body].reshape(3, 3)
        pts = p0 + dirs[hit] * dist[hit, None]
        return {"time": round(t, 4), "points": ((pts - bp) @ bR).astype(np.float32),
                "distance": dist[hit].astype(np.float32)}

    def base_tf(self):
        d = self.sim.d
        return d.xpos[self.base_body].copy(), d.xmat[self.base_body].reshape(3, 3).copy()


class JointGroup:
    """A group of position-controlled joints that move together on a timed trajectory (the
    RB-Y1's torso, its head): a joint-space move with a quintic profile, slowed down to stay
    within the joints' speed and acceleration limits, as an arm's move_j."""

    def __init__(self, owner: "Mobile", name: str, joints, actuators, vmax, amax, ready):
        self.owner, self.name = owner, name
        self.joints, self.actuators = list(joints), list(actuators)
        self.vmax, self.amax, self.ready = np.asarray(vmax, float), float(amax), np.asarray(ready, float)
        self.motion: Motion | None = None

    def index(self, m):
        self.qadr = np.array([m.joint(j).qposadr[0] for j in self.joints])
        self.dadr = np.array([m.joint(j).dofadr[0] for j in self.joints])
        self.act = np.array([m.actuator(a).id for a in self.actuators])
        jid = [m.joint(j).id for j in self.joints]
        # The joint's range, narrowed to its motor's command range where that is narrower.
        self.lo = np.maximum(m.jnt_range[jid, 0], m.actuator_ctrlrange[self.act, 0])
        self.hi = np.minimum(m.jnt_range[jid, 1], m.actuator_ctrlrange[self.act, 1])

    def move(self, joints, speed=None) -> Motion:
        q1 = np.asarray(joints, float)
        n = len(self.joints)
        if q1.shape != (n,):
            raise RobotError(f"the {self.name} has {n} joints: give {n} values (radians)")
        if np.any(q1 < self.lo - 1e-9) or np.any(q1 > self.hi + 1e-9):
            raise RobotError(f"{self.name} joint target outside its limits "
                             f"({np.round(self.lo, 3).tolist()} .. {np.round(self.hi, 3).tolist()})")
        o = self.owner
        with o.lock:
            o._check_running()
            q0 = o.sim.d.ctrl[self.act].copy()
            vmax = self.vmax if speed is None else np.minimum(self.vmax, float(speed))
            T = max(1.875 * np.max(np.abs(q1 - q0) / np.maximum(vmax, 1e-3)),
                    np.sqrt(5.77 * np.max(np.abs(q1 - q0)) / self.amax), 0.2)
            times = np.arange(0.0, T + CTRL_DT, CTRL_DT)
            times[-1] = T
            qs = q0 + quintic(times / T)[:, None] * (q1 - q0)
            if self.motion:
                self.motion.result = "replaced by a new command"
                self.motion.done.set()
            mo = Motion(o.sim.d.time, times, qs)
            self.motion = mo
            o.log_event("command", kind=self.name, seconds=round(float(T), 3), target=q1.round(5).tolist())
            return mo

    def control(self, d):
        mo = self.motion
        if mo is None:
            return
        t = d.time - mo.t0
        if t >= mo.times[-1]:
            d.ctrl[self.act] = mo.qs[-1]
            if np.max(np.abs(d.qvel[self.dadr])) < 0.02 or t > mo.times[-1] + 1.0:
                mo.result = "done"
                mo.done.set()
                self.motion = None
        else:
            i = np.searchsorted(mo.times, t)
            a = (t - mo.times[i - 1]) / (mo.times[i] - mo.times[i - 1])
            d.ctrl[self.act] = mo.qs[i - 1] + a * (mo.qs[i] - mo.qs[i - 1])

    def stop(self, d, why="stopped"):
        if self.motion:
            self.motion.result = why
            self.motion.done.set()
            self.motion = None
        d.ctrl[self.act] = d.qpos[self.qadr]

    def state(self, d) -> dict:
        return {"joint_positions": d.qpos[self.qadr].round(5).tolist(),
                "joint_velocities": d.qvel[self.dadr].round(4).tolist(),
                "joint_torques": d.actuator_force[self.act].round(3).tolist(),
                "moving": self.motion is not None}


class Mobile(TwoArm):
    """A wheeled humanoid (Rainbow Robotics' RB-Y1): two arms with grippers (Arm, "left" and
    "right") on a 6-joint torso with a pan-tilt head, on a two-wheeled base. Nothing balances it:
    every joint group takes its own commands, as in Rainbow's SDK: each arm, the torso and the
    head a joint position (or, for an arm, Cartesian) command; the base an SE(2) velocity
    command (forward speed and turn rate), turned into the two wheels' speeds."""

    def __init__(self, sim: "Sim", robot: str, prefix: str = "", uid: str = "robot",
                 world_cameras: str | None = None):
        super().__init__(sim, robot, prefix, uid, world_cameras)
        pre = prefix
        self.swerve = self.robot == "g2"   # AgiBot's G2: four steered wheels; the RB-Y1: two wheels
        if self.swerve:
            self.torso = JointGroup(self, "torso", [pre + j for j in S.G2_TORSO], [pre + j for j in S.G2_TORSO],
                                    S.G2_TORSO_VMAX, S.G2_AMAX, S.G2_TORSO_READY)
            self.head = JointGroup(self, "head", [pre + j for j in S.G2_HEAD], [pre + j for j in S.G2_HEAD],
                                   S.G2_HEAD_VMAX, S.G2_AMAX, S.G2_HEAD_READY)
            self.wheel_xy = np.array([xy for _, _, xy in S.G2_WHEELS])
        else:
            self.torso = JointGroup(self, "torso", [pre + j for j in S.RBY1_TORSO],
                                    [pre + f"link{i + 1}_act" for i in range(6)], S.RBY1_TORSO_VMAX, S.RBY1_AMAX,
                                    S.RBY1_TORSO_READY)
            self.head = JointGroup(self, "head", [pre + j for j in S.RBY1_HEAD],
                                   [pre + f"{j}_act" for j in S.RBY1_HEAD], S.RBY1_HEAD_VMAX, S.RBY1_AMAX,
                                   S.RBY1_HEAD_READY)
        nw = 4 if self.swerve else 2
        self.drive_motion: Motion | None = None
        self.drive_cmd = np.zeros(3)       # [vx m/s, vy m/s, yaw rate rad/s]
        self.wheel_cmd = np.zeros(nw)      # the wheels' speed commands, ramped (rad/s)
        self.steer_cmd = np.zeros(nw)      # the G2's steering angles, ramped (rad)
        self.odom = np.zeros(3)            # x, y, heading from the wheel encoders

    @property
    def motion(self):
        for mo in (self.drive_motion, self.torso.motion, self.head.motion):
            if mo is not None and not mo.done.is_set():
                return mo
        return TwoArm.motion.fget(self)

    @motion.setter
    def motion(self, v):
        if v is None:
            self.drive_motion = None
            self.torso.motion = self.head.motion = None
            for a in self.sides.values():
                a.motion = None

    def _index(self):
        m = self.sim.m
        super()._index()
        pre = self.prefix
        self.bodies = {b for b in range(m.nbody) if self._in_subtree(b, self.base_body)}
        self.free_jnt = m.joint(pre + "world_j").id
        self.free_qadr = m.jnt_qposadr[self.free_jnt]
        self.free_dadr = m.jnt_dofadr[self.free_jnt]
        self.own_joints = [m.joint(j).name for j in range(m.njnt)
                           if m.jnt_bodyid[j] in self.bodies and j != self.free_jnt]
        self.torso.index(m)
        self.head.index(m)
        if self.swerve:
            self.wheel_dadr = np.array([m.joint(pre + w).dofadr[0] for _, w, _ in S.G2_WHEELS])
            self.wheel_act = np.array([m.actuator(pre + w).id for _, w, _ in S.G2_WHEELS])
            self.steer_qadr = np.array([m.joint(pre + st).qposadr[0] for st, _, _ in S.G2_WHEELS])
            self.steer_act = np.array([m.actuator(pre + st).id for st, _, _ in S.G2_WHEELS])
            self.steer_lim = float(m.jnt_range[m.joint(pre + S.G2_WHEELS[0][0]).id, 1])
        else:
            self.wheel_dadr = np.array([m.joint(pre + j).dofadr[0] for j in S.RBY1_WHEELS])
            self.wheel_act = np.array([m.actuator(pre + f"{j}_act").id for j in S.RBY1_WHEELS])

    def reset_pose(self):
        d, m = self.sim.d, self.sim.m
        a = self.free_qadr
        d.qpos[a:a + 7] = m.qpos0[a:a + 7]
        d.qvel[self.free_dadr:self.free_dadr + 6] = 0
        for g in (self.torso, self.head):
            d.qpos[g.qadr] = g.ready
            d.ctrl[g.act] = g.ready
        d.ctrl[self.wheel_act] = 0
        if self.swerve:
            d.qpos[self.steer_qadr] = 0
            d.ctrl[self.steer_act] = 0
        for s in self.sides.values():
            s.reset_pose()

    def reset_state(self):
        super().reset_state()
        self.torso.motion = self.head.motion = None
        self.drive_motion = None
        self.drive_cmd[:] = 0
        self.wheel_cmd[:] = 0
        self.steer_cmd[:] = 0
        self.odom[:] = 0

    _start_frame = Humanoid._start_frame

    def snapshot(self) -> dict:
        # The base's pose relative to where the robot was put down, so it moves along when its
        # station is moved (as a humanoid's).
        d = self.sim.d
        a = self.free_qadr
        p0, q0 = self._start_frame()
        qi = np.zeros(4)
        mujoco.mju_negQuat(qi, q0)
        rel_q = np.zeros(4)
        mujoco.mju_mulQuat(rel_q, qi, d.qpos[a + 3:a + 7])
        rel_p = mat_from_quat(q0).T @ (d.qpos[a:a + 3] - p0)
        return {**super().snapshot(), "base": (rel_p, rel_q),
                "body_q": {n: d.qpos[self.sim.m.joint(n).qposadr[0]] for n in self.own_joints},
                "torso_ctrl": d.ctrl[self.torso.act].copy(), "head_ctrl": d.ctrl[self.head.act].copy()}

    def restore(self, snap: dict):
        super().restore(snap)
        d, m = self.sim.d, self.sim.m
        if "base" in snap:
            a = self.free_qadr
            p0, q0 = self._start_frame()
            rel_p, rel_q = snap["base"]
            d.qpos[a:a + 3] = p0 + mat_from_quat(q0) @ rel_p
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, q0, rel_q)
            d.qpos[a + 3:a + 7] = q
        for n, v in snap.get("body_q", {}).items():
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j >= 0:
                d.qpos[m.jnt_qposadr[j]] = v
        if "torso_ctrl" in snap:
            d.ctrl[self.torso.act] = snap["torso_ctrl"]
            d.ctrl[self.head.act] = snap["head_ctrl"]

    # ------------------------------------------------------------- control
    def _wheel_targets(self):
        """The wheel speeds (rad/s) for the base's velocity command. The RB-Y1: a differential
        drive (left, right). The G2: each steered wheel's angle and speed for the base's motion
        (swerve drive), the angle kept within the steering's range and nearest where the wheel
        points now (a wheel turned half round runs backwards)."""
        vx, vy, wz = self.drive_cmd
        if not self.swerve:
            half = S.RBY1_WHEEL_TRACK / 2
            return np.array([vx - wz * half, vx + wz * half]) / S.RBY1_WHEEL_RADIUS   # left, right
        x, y = self.wheel_xy[:, 0], self.wheel_xy[:, 1]
        vxs, vys = vx - wz * y, vy + wz * x
        speed = np.hypot(vxs, vys) / S.G2_WHEEL_RADIUS
        angle = np.where(speed > 1e-6, np.arctan2(vys, vxs), self.steer_cmd)
        for k in range(len(angle)):
            best = None
            for flip in (0.0, np.pi, -np.pi):
                a = angle[k] + flip
                if abs(a) <= self.steer_lim and (best is None or abs(a - self.steer_cmd[k]) < abs(best[0] - self.steer_cmd[k])):
                    best = (a, -1.0 if flip else 1.0)
            angle[k], sgn = best
            speed[k] *= sgn
        self._steer_target = angle
        return speed

    def _control(self):
        for a in self.sides.values():
            a._control()
        d, dt = self.sim.d, self.sim.m.opt.timestep
        self.torso.control(d)
        self.head.control(d)
        dm = self.drive_motion
        if dm is not None and d.time - dm.t0 >= dm.times[-1]:
            self.drive_cmd[:] = 0
            if np.max(np.abs(d.qvel[self.wheel_dadr])) < 0.05:
                dm.result = "done"
                dm.done.set()
                self.drive_motion = None
        target = self._wheel_targets()
        if self.swerve:
            # Each wheel turns to its angle at the steering joints' speed limit, and runs at its
            # speed only as far as it points the right way (cos of the angle still to turn).
            step = S.G2_STEER_VMAX * dt
            err = self._steer_target - self.steer_cmd
            self.steer_cmd += np.clip(err, -step, step)
            d.ctrl[self.steer_act] = self.steer_cmd
            off = self._steer_target - d.qpos[self.steer_qadr]
            target = target * np.clip(np.cos(off), 0.0, 1.0)
            amax, r = S.G2_WHEEL_AMAX, S.G2_WHEEL_RADIUS
        else:
            amax, r = S.RBY1_WHEEL_AMAX, S.RBY1_WHEEL_RADIUS
        # The wheels' speeds ramp to their targets at the wheels' acceleration limit.
        step = amax * dt
        self.wheel_cmd += np.clip(target - self.wheel_cmd, -step, step)
        d.ctrl[self.wheel_act] = self.wheel_cmd
        # Wheel odometry: the base's travel as its encoders measure it.
        w = d.qvel[self.wheel_dadr] * r
        if self.swerve:
            th_w = d.qpos[self.steer_qadr]
            x, y = self.wheel_xy[:, 0], self.wheel_xy[:, 1]
            # each wheel's velocity [vx - wz y, vy + wz x]: least squares for (vx, vy, wz)
            A = np.zeros((8, 3))
            A[0::2, 0], A[0::2, 2] = 1.0, -y
            A[1::2, 1], A[1::2, 2] = 1.0, x
            b = np.empty(8)
            b[0::2], b[1::2] = w * np.cos(th_w), w * np.sin(th_w)
            vx, vy, wz = np.linalg.lstsq(A, b, rcond=None)[0]
        else:
            vx, vy, wz = (w[0] + w[1]) / 2, 0.0, (w[1] - w[0]) / S.RBY1_WHEEL_TRACK
        th = self.odom[2]
        c, s_ = np.cos(th), np.sin(th)
        self.odom += np.array([vx * c - vy * s_, vx * s_ + vy * c, wz]) * dt

    # ------------------------------------------------------------ commands
    def drive(self, vx=0.0, yaw_rate=0.0, seconds=1.0, vy=0.0) -> Motion:
        """Drive the base at vx forward (m/s) turning at yaw_rate (rad/s, counter-clockwise) for
        some seconds, then stop: the RB-Y1's SE(2) velocity command for its two-wheeled base.
        The G2's four steered wheels also move it sideways: vy (m/s, to its left)."""
        cmd = np.array([vx, vy, yaw_rate], float)
        if self.swerve:
            x, y = self.wheel_xy[:, 0], self.wheel_xy[:, 1]
            sp = np.hypot(cmd[0] - cmd[2] * y, cmd[1] + cmd[2] * x)
            vmax = S.G2_WHEEL_VMAX * S.G2_WHEEL_RADIUS
            if np.max(sp) > vmax + 1e-6:
                raise RobotError(f"too fast for the wheels: the base's speed plus turning needs at most "
                                 f"{vmax:.2f} m/s at each wheel")
        else:
            if abs(cmd[1]) > 1e-9:
                raise RobotError("the RB-Y1's two-wheeled base can't move sideways (vy must be 0)")
            vmax = S.RBY1_WHEEL_VMAX * S.RBY1_WHEEL_RADIUS
            wheels = (np.array([cmd[0] - cmd[2] * S.RBY1_WHEEL_TRACK / 2, cmd[0] + cmd[2] * S.RBY1_WHEEL_TRACK / 2])
                      / S.RBY1_WHEEL_RADIUS)
            if np.max(np.abs(wheels)) > S.RBY1_WHEEL_VMAX + 1e-6:
                raise RobotError(f"too fast for the wheels: forward speed plus turning needs at most "
                                 f"{vmax:.2f} m/s on each wheel (vx ± yaw_rate × {S.RBY1_WHEEL_TRACK / 2:.3f})")
        seconds = float(seconds)
        if not 0 < seconds <= 60:
            raise RobotError("seconds must be between 0 and 60")
        with self.lock:
            self._check_running()
            if self.drive_motion:
                self.drive_motion.result = "replaced by a new command"
                self.drive_motion.done.set()
            self.drive_cmd[:] = cmd
            mo = Motion(self.sim.d.time, np.array([0.0, seconds]), np.zeros((2, 0)))
            self.drive_motion = mo
            self.log_event("command", kind="drive", seconds=round(seconds, 3),
                           target=(cmd if self.swerve else cmd[[0, 2]]).round(3).tolist())
            return mo

    def stop_base(self):
        with self.lock:
            self.drive_cmd[:] = 0
            if self.drive_motion:
                self.drive_motion.result = "stopped"
                self.drive_motion.done.set()
                self.drive_motion = None

    def torso_move(self, joints, speed=None) -> Motion:
        return self.torso.move(joints, speed)

    def head_move(self, joints, speed=None) -> Motion:
        return self.head.move(joints, speed)

    def stop(self):
        self.stop_base()
        with self.lock:
            self.torso.stop(self.sim.d)
            self.head.stop(self.sim.d)
        super().stop()

    # ------------------------------------------------------------- sensors
    def body_state(self) -> dict:
        d = self.sim.d
        return {"torso": self.torso.state(d), "head": self.head.state(d),
                "wheels": {"joint_velocities": d.qvel[self.wheel_dadr].round(4).tolist(),
                           "joint_torques": d.actuator_force[self.wheel_act].round(3).tolist(),
                           **({"steering_angles": d.qpos[self.steer_qadr].round(4).tolist()} if self.swerve else {})},
                "drive_command": (self.drive_cmd if self.swerve else self.drive_cmd[[0, 2]]).round(3).tolist(),
                "driving": self.drive_motion is not None,
                "odometry": self.odom.round(4).tolist()}

    def state(self) -> dict:
        out = super().state()
        with self.lock:
            out["body"] = self.body_state()
        return out


class Quadruped(Arm):
    """A DEEP Robotics robot dog (the Lite3, the wheeled Lynx M20): no arms, a body on four legs
    that its maker's walking controller (dog.py, DEEP Robotics' own policy) keeps standing and
    walks. It takes what the dog's remote and SDK take: a velocity (forward, sideways, turning)
    for some seconds, or stand still. It reports what the dog's SDK reports: its joints, its IMU
    and the command it is following. If it tips over, it drops into DEEP Robotics' joint damping
    mode (the legs go limp, slowly) and needs picking up (resetting)."""

    # DEEP Robotics' posture check (Lite3_rl_deploy rl_control_state_onnx.hpp): roll past 30
    # degrees or pitch past 45 degrees and the controller lets go. The M20's deploy code has the
    # check switched off; its body tipping past 60 degrees counts as a fall here.
    POSTURE = {"lite3": (30.0, 45.0), "m20": (60.0, 60.0)}
    # Joint damping mode's gain (its swing_leg_kd: Lite3 2.5, M20 4 on the legs and 1 on the wheels).
    DAMPING = {"lite3": np.full(12, 2.5), "m20": np.array([4.0, 4.0, 4.0, 1.0] * 4)}
    # Standing still, the wheeled M20 uses DEEP Robotics' standing control (M20_rl_deploy
    # standup_state.hpp, m20_control_parameters.cpp): the legs held where they are (kp 200, kd 4)
    # and the wheels held still by damping (kd 1). Its walking policy, given a zero command, lets
    # the wheels creep (a few cm/s, in DEEP Robotics' own simulator too).
    HOLD = {"m20": (np.array([200.0, 200.0, 200.0, 0.0] * 4), np.array([4.0, 4.0, 4.0, 1.0] * 4))}
    _hold = None

    def __init__(self, sim: "Sim", robot: str, prefix: str = "", uid: str = "robot",
                 world_cameras: str | None = None):
        super().__init__(sim, robot, prefix, uid, world_cameras)
        self.walker = DG.Walker(self.robot)
        self.dog = S.DOGS[self.robot]
        self.fallen = ""
        self.has_ft = False
        self.sensors = ()

    def _index(self):
        m, pre = self.sim.m, self.prefix
        sp = self.walker.s
        self.base_body = self.frame_body = m.body(pre + self.dog["body"]).id
        self.bodies = {b for b in range(m.nbody) if self._in_subtree(b, self.base_body)}
        self.free_jnt = m.body_jntadr[self.base_body]
        self.free_qadr = m.jnt_qposadr[self.free_jnt]
        self.free_dadr = m.jnt_dofadr[self.free_jnt]
        self.own_joints = [m.joint(j).name for j in range(m.njnt)
                           if m.jnt_bodyid[j] in self.bodies and j != self.free_jnt]
        self.leg_qadr = np.array([m.joint(pre + n).qposadr[0] for n in sp.joints])
        self.leg_dadr = np.array([m.joint(pre + n).dofadr[0] for n in sp.joints])
        self.leg_act = np.array([next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == m.joint(pre + n).id)
                                 for n in sp.joints])
        self.tau_lo, self.tau_hi = m.actuator_ctrlrange[self.leg_act].T.copy()
        q, g, a = self.dog["imu"]
        self.imu = {"quat": pre + q, "gyro": pre + g, "acc": pre + a}
        # No arm: the arm interface's arrays are empty.
        self.n_arm = 0
        self.arm_qadr = self.arm_dadr = self.arm_act = np.zeros(0, int)
        self.joint_lo = self.joint_hi = self.ready_q = np.zeros(0)
        self.P["arm_joints"] = []
        self._next_policy = None

    def reset_pose(self):
        d, m = self.sim.d, self.sim.m
        a = self.free_qadr
        d.qpos[a:a + 7] = m.qpos0[a:a + 7]
        d.qvel[self.free_dadr:self.free_dadr + 6] = 0
        d.qpos[self.leg_qadr] = self.walker.s.default
        d.qvel[self.leg_dadr] = 0
        d.ctrl[self.leg_act] = 0

    def reset_state(self):
        self.motion = None
        self.mode = "running"
        self.stop_reason = ""
        self.fallen = ""
        self.walker.reset()
        self._next_policy = None
        self._hold = None                 # the M20 standing still: the joint angles it holds
        self.events = []
        self.state_log = []
        self.recording_from = self.sim.d.time

    _start_frame = Humanoid._start_frame

    def snapshot(self) -> dict:
        # The body's pose relative to where the robot was put down (as a humanoid's), its joints.
        d = self.sim.d
        a = self.free_qadr
        p0, q0 = self._start_frame()
        qi = np.zeros(4)
        mujoco.mju_negQuat(qi, q0)
        rel_q = np.zeros(4)
        mujoco.mju_mulQuat(rel_q, qi, d.qpos[a + 3:a + 7])
        rel_p = mat_from_quat(q0).T @ (d.qpos[a:a + 3] - p0)
        return {"base": (rel_p, rel_q), "legs": d.qpos[self.leg_qadr].copy()}

    def restore(self, snap: dict):
        d = self.sim.d
        if "base" in snap:
            a = self.free_qadr
            p0, q0 = self._start_frame()
            rel_p, rel_q = snap["base"]
            d.qpos[a:a + 3] = p0 + mat_from_quat(q0) @ rel_p
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, q0, rel_q)
            d.qpos[a + 3:a + 7] = q
            d.qpos[self.leg_qadr] = snap["legs"]

    # ------------------------------------------------------------- control
    def _tipped(self) -> str:
        """Why the dog has fallen ("" while upright): DEEP Robotics' posture check."""
        w, x, y, z = self.sim.d.sensor(self.imu["quat"]).data
        roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
        rmax, pmax = self.POSTURE[self.robot]
        if abs(roll) > rmax or abs(pitch) > pmax:
            return f"the robot fell over (body tipped {abs(roll):.0f} degrees sideways, {abs(pitch):.0f} forward/back)"
        return ""

    def _control(self):
        d = self.sim.d
        q, dq = d.qpos[self.leg_qadr], d.qvel[self.leg_dadr]
        if self.fallen:
            tau = -self.DAMPING[self.robot] * dq          # joint damping mode
        elif self.robot in self.HOLD and self.motion is None and (self._hold is not None or self._settled()):
            if self._hold is None:                        # from walking to standing control
                self._hold = q.copy()
            reason = self._tipped()
            if reason:
                self._fall(reason)
                return
            kp, kd = self.HOLD[self.robot]
            tau = kp * (self._hold - q) - kd * dq
        else:
            if self._next_policy is None or d.time + 1e-9 >= self._next_policy:
                self._next_policy = (self._next_policy or d.time) + self.walker.s.period
                reason = self._tipped()
                if reason:
                    self._fall(reason)
                    return
                mo = self.motion
                if mo is not None and d.time - mo.t0 >= mo.times[-1]:
                    self.walker.cmd[:] = 0
                    mo.result = "done"
                    mo.done.set()
                    self.motion = None
                self.walker.step(d.sensor(self.imu["gyro"]).data, d.sensor(self.imu["quat"]).data, q, dq)
            tau = self.walker.torques(q, dq)
        d.ctrl[self.leg_act] = np.clip(tau, self.tau_lo, self.tau_hi)

    def _fall(self, reason: str):
        self.fallen = reason
        self.mode, self.stop_reason = "protective_stop", reason
        self.walker.cmd[:] = 0
        if self.motion is not None:
            self.motion.result = "protective_stop: " + reason
            self.motion.done.set()
            self.motion = None
        self.log_event("protective_stop", reason=reason)
        self.sim.d.ctrl[self.leg_act] = 0

    def _settled(self) -> bool:
        """Slow enough to switch from walking to standing control (the body nearly still)."""
        v = self.sim.d.qvel[self.free_dadr:self.free_dadr + 6]
        return bool(np.linalg.norm(v[:3]) < 0.1 and np.linalg.norm(v[3:]) < 0.3)

    # ------------------------------------------------------------ commands
    def walk(self, vx=0.0, vy=0.0, yaw_rate=0.0, seconds=1.0) -> Motion:
        """Walk at vx forward and vy to the left (m/s), turning at yaw_rate (rad/s,
        counter-clockwise) for some seconds, then stand still: the dog's velocity command."""
        cmd = np.array([vx, vy, yaw_rate], float)
        lim = self.walker.s.max_cmd
        if np.any(np.abs(cmd) > lim + 1e-9):
            raise RobotError(f"too fast: at most {lim[0]} m/s forward or back, {lim[1]} m/s sideways "
                             f"and {lim[2]} rad/s turning")
        seconds = float(seconds)
        if not 0 < seconds <= 60:
            raise RobotError("seconds must be between 0 and 60")
        with self.lock:
            self._check_standing()
            if self.motion is not None:
                self.motion.result = "replaced by a new command"
                self.motion.done.set()
            if self._hold is not None:                    # from standing control back to walking
                self._hold = None
                self.walker.reset()
                self._next_policy = None
            self.walker.cmd[:] = cmd
            mo = Motion(self.sim.d.time, np.array([0.0, seconds]), np.zeros((2, 0)))
            self.motion = mo
            self.log_event("command", kind="walk", seconds=round(seconds, 3), target=cmd.round(3).tolist())
            return mo

    def _check_standing(self):
        if self.fallen:
            raise RobotError(f"{self.fallen}; it needs to be picked up (reset the robot)")

    def stand(self):
        """Stop walking: stand still where it is."""
        with self.lock:
            self.walker.cmd[:] = 0
            if self.motion is not None:
                self.motion.result = "stopped"
                self.motion.done.set()
                self.motion = None
            self.log_event("command", kind="stand")

    def stop(self):
        self.stand()

    def unlock(self):
        self._check_standing()
        with self.lock:
            self.mode, self.stop_reason = "running", ""

    def _no_arm(self, *a, **k):
        raise RobotError("this robot is a dog with no arm or gripper: it walks (walk, stand) and looks "
                         "with its cameras")

    move_l = move_j = move_j_ik = gripper_move = zero_ft = _no_arm

    # ------------------------------------------------------------- sensors
    def gripper_status(self):
        return None

    def body_state(self) -> dict:
        d = self.sim.d
        w, x, y, z = d.sensor(self.imu["quat"]).data
        rpy = [np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
               np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
               np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))]
        return {
            "joint_names": self.walker.s.joints,
            "joint_positions": d.qpos[self.leg_qadr].round(4).tolist(),
            "joint_velocities": d.qvel[self.leg_dadr].round(3).tolist(),
            "joint_torques": d.ctrl[self.leg_act].round(2).tolist(),
            "imu": {"roll_pitch_yaw": np.round(rpy, 4).tolist(),
                    "gyroscope": d.sensor(self.imu["gyro"]).data.round(4).tolist(),
                    "accelerometer": d.sensor(self.imu["acc"]).data.round(3).tolist()},
            "velocity_command": self.walker.cmd.round(3).tolist(),
            "walking": self.motion is not None,
            "fallen": bool(self.fallen),
        }

    def state(self) -> dict:
        with self.lock:
            d = self.sim.d
            return {"time": round(d.time, 4), "mode": self.mode, "protective_stop_reason": self.stop_reason,
                    "moving": self.motion is not None, "body": self.body_state(),
                    "realtime_factor": round(self.sim.rt_factor, 3)}

    def calibration(self) -> dict:
        """The cameras' intrinsics and their poses in the body frame (OpenCV axes)."""
        m = self.sim.m
        with self.lock:
            d = mujoco.MjData(m)
            d.qpos[:] = self.sim.d.qpos
        mujoco.mj_forward(m, d)
        bp, bR = d.xpos[self.frame_body], d.xmat[self.frame_body].reshape(3, 3)
        out = {}
        for name, cam in self.P["cameras"].items():
            if name == "side":
                continue
            cid = m.camera(cam).id
            f = (CAM_H / 2) / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
            Rw = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            pw = d.cam_xpos[cid]
            out[name] = {"intrinsics": {"fx": f, "fy": f, "cx": CAM_W / 2, "cy": CAM_H / 2,
                                        "width": CAM_W, "height": CAM_H, "distortion": [0, 0, 0, 0, 0]},
                         "pose_frame": "body", "position": (bR.T @ (pw - bp)).round(5).tolist(),
                         "rotation": (bR.T @ Rw).round(6).tolist(), "depth_units": "metres along the camera z axis"}
        return out

    def base_tf(self):
        d = self.sim.d
        return d.xpos[self.base_body].copy(), d.xmat[self.base_body].reshape(3, 3).copy()


class RobotView:
    """What the robot API sees of one robot in a world with several (the playground's lab):
    the robot's own commands, sensors and cameras, with the world's time and recording.
    Used by the HTTP handler in place of the Sim for that robot's requests."""

    def __init__(self, sim: "Sim", arm: Arm):
        self.sim, self.arm = sim, arm

    def __getattr__(self, k):
        return getattr(self.arm, k)

    @property
    def events(self):
        return self.arm.events

    def qpos_at(self, t):
        return self.sim.qpos_at(t)

    def reset(self, task=None):
        """A run starting on this robot: only this robot starts over (the others keep going)."""
        with self.sim.lock:
            self.arm.reset_state()
            self.arm.task = task

    def open_log(self, run_dir):
        # A run's log goes to its own folder. When the run ends the robot cell opens a fresh
        # session log; here this robot just stops logging (the world's session log goes on).
        if pathlib.Path(run_dir).name.startswith("session-"):
            self.arm.close_log()
        else:
            self.arm.open_log(run_dir)

    def save_model(self, run_dir):
        self.sim.save_model(run_dir)

    def save_recording(self, path):
        return self.sim.save_recording(path, since=self.arm.recording_from)


# ------------------------------------------------------------------ simulator
class Sim:
    def __init__(self, run_dir: str | pathlib.Path | None = None, realtime: float = 1.0,
                 robot: str | None = None):
        self.robot = S.robot_name(robot)
        self.lock = threading.RLock()
        self.realtime = realtime
        self.paused = False             # the playground can pause the world; the robot cell never does
        self._model_ver = 0             # bumped when the scene is rebuilt (renderers follow)
        self.rt_factor = 1.0
        self.arms: dict[str, Arm] = {}
        self.m = self._make_model()
        self.d = mujoco.MjData(self.m)
        self._index()
        self.rng = np.random.default_rng()
        self.run_dir = pathlib.Path(run_dir) if run_dir else None
        self._log_f = None
        self._cap_rgba0 = {}
        self.task = None
        self.reset()
        self._running = False
        self._render_q: queue.PriorityQueue = queue.PriorityQueue()
        self._render_seq = 0

    def _make_model(self) -> mujoco.MjModel:
        return S.build_model(self.robot)

    def _make_arms(self) -> dict[str, Arm]:
        """The robots in the current model (one, unprefixed, in the robot cell)."""
        return {"robot": Arm(self, self.robot)}

    def _index(self):
        """Look up every robot's joints, actuators, sites and bodies in the current model.
        Robots that were there before keep their controller state."""
        old = self.arms
        new = self._make_arms()
        for uid, a in new.items():
            if uid in old and old[uid].robot == a.robot and old[uid].prefix == a.prefix:
                new[uid] = old[uid]
            new[uid]._index()
        self.arms = new

    # The first robot is the robot of a one-robot scene: the robot cell's API addresses it.
    @property
    def arm(self) -> Arm:
        if not self.arms:      # a playground lab with no robot yet
            raise RobotError("there's no robot in this lab")
        return next(iter(self.arms.values()))

    def __getattr__(self, k):
        # Robot-level readings and commands (P, ready_q, move_l, state, ...) of the scene's robot.
        if k in ("arms", "m", "d") or k.startswith("__"):
            raise AttributeError(k)
        arms = self.__dict__.get("arms")
        if not arms:
            raise AttributeError(k)
        return getattr(next(iter(arms.values())), k)

    @property
    def P(self):
        return self.arm.P

    @property
    def mode(self):
        return self.arm.mode

    @property
    def motion(self):
        return self.arm.motion

    # ---------------------------------------------------------------- setup
    def reset(self, task: str | None = None):
        """Start over, with the bench laid out for a task (tasks.py), or the default bench."""
        with self.lock:
            m, d = self.m, self.d
            mujoco.mj_resetData(m, d)
            for a in self.arms.values():
                a.reset_pose()
            self.task = task
            self._lay_out(task)
            mujoco.mj_forward(m, d)
            for _ in range(250):            # let things settle
                mujoco.mj_step(m, d)
            for a in self.arms.values():
                a.reset_state()
                a.task = task
            self.events: list[dict] = []
            self._wall0 = time.perf_counter()
            self._sim0 = self.d.time
            self.rt_factor = 1.0
            self.recording: list[tuple[float, np.ndarray]] = []   # (time, qpos) at 30 Hz for replay videos
            self._next_rec = self.d.time

    @property
    def state_log(self):
        return self.arm.state_log

    def _set_free(self, name: str, pos_b, quat):
        adr = self.m.jnt_qposadr[self.m.body_jntadr[self.m.body(name).id]]
        self.d.qpos[adr:adr + 3] = np.asarray(pos_b) + np.array(S.ROBOT_BASE)
        self.d.qpos[adr + 3:adr + 7] = quat

    def _lay_out(self, task):
        poses, colours = T.layout_for(task)
        m = self.m
        for name, rgba in self._cap_rgba0.items():     # undo the last task's recolouring
            m.geom_rgba[m.geom(name).id] = rgba
        for body, rgba in colours.items():
            g = m.geom(f"{body}_capvis").id
            self._cap_rgba0.setdefault(f"{body}_capvis", m.geom_rgba[g].copy())
            m.geom_rgba[g] = rgba
        for name, (pos, quat) in poses.items():
            self._set_free(name, pos, quat)

    def open_log(self, run_dir: str | pathlib.Path):
        with self.lock:
            if self._log_f:
                self._log_f.close()
            self.run_dir = pathlib.Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._log_f = open(self.run_dir / "states.jsonl", "a")

    def log_event(self, event: str, **kw):
        self.arm.log_event(event, **kw)

    @property
    def events(self):
        return self.arm.events

    @events.setter
    def events(self, v):
        pass   # each robot keeps its own (reset clears them)

    # ------------------------------------------------------------ threads
    def start(self):
        self._running = True
        threading.Thread(target=self._physics_loop, daemon=True, name="physics").start()
        threading.Thread(target=self._render_loop, daemon=True, name="render").start()
        threading.Thread(target=self._log_loop, daemon=True, name="logger").start()

    def stop_threads(self):
        self._running = False

    def _physics_loop(self):
        m, d = self.m, self.d
        last_check = time.perf_counter()
        sim_done = 0.0
        while self._running:
            wall = time.perf_counter()
            if self.paused:
                with self.lock:
                    self._wall0, self._sim0 = wall, self.d.time   # time stands still
                last_check, sim_done = wall, 0.0
                time.sleep(0.005)
                continue
            with self.lock:
                m, d = self.m, self.d          # the scene may have been rebuilt
                arms = list(self.arms.values())
                after = getattr(self, "after_step", None)   # a sensor read every step (the playground's balances)
                target = self._sim0 + (wall - self._wall0) * self.realtime
                n = 0
                # Hold the lock for a few milliseconds at a time, then let the page's requests
                # (clicks, drops, the scene) have it: a scene slower than real time would
                # otherwise keep it for 100 steps in a row and every click would wait.
                until = wall + LOCK_SLICE
                while d.time < target and n < 100 and (n == 0 or time.perf_counter() < until):
                    for a in arms:
                        a._control()
                    mujoco.mj_step(m, d)
                    if after is not None:
                        after(m, d)
                    n += 1
                    if d.time >= self._next_rec:
                        self.recording.append((d.time, d.qpos.copy()))
                        self._next_rec += 1 / 30
                sim_done += n * m.opt.timestep
                if target - d.time > 0.25:  # can't keep up: let time slip, like a dropped frame
                    self._wall0 += (target - d.time) / self.realtime
            if wall - last_check > 1.0:
                self.rt_factor = sim_done / (wall - last_check)
                sim_done, last_check = 0.0, wall
            time.sleep(0.0005)

    def ground_truth(self) -> dict:
        """Object poses for scoring only. Never exposed through the robot API."""
        out = self.arm.ground_truth()
        out["task"] = self.task
        return out

    def save_recording(self, path, since: float | None = None):
        with self.lock:
            rec = [r for r in self.recording if since is None or r[0] >= since - 1e-9]
        np.savez_compressed(path, time=np.array([t for t, _ in rec]), qpos=np.array([q for _, q in rec]))
        return len(rec)

    def _log_loop(self):
        while self._running:
            time.sleep(0.05)
            for a in list(self.arms.values()):
                f = a._log_f or (self._log_f if a is self.arm else None)
                if not f:
                    continue
                try:
                    s = a.state()
                except (KeyError, ValueError):
                    # The world was rebuilt under us (the playground switching scenes) and this
                    # arm's sensors are gone: skip it this tick rather than end the logger.
                    continue
                a.state_log.append(dict(s))
                # Keep memory bounded when the cell idles for hours between runs (a run resets both).
                if len(a.state_log) > 2 * 3600 * 20:
                    del a.state_log[:3600 * 20]
                s["ground_truth"] = a.ground_truth()["objects"]
                with self.lock:
                    f = a._log_f or (self._log_f if a is self.arm else None)
                    if f:
                        f.write(json.dumps(s) + "\n")
            if len(self.recording) > 2 * 3600 * 30:
                with self.lock:
                    del self.recording[:3600 * 30]

    # ------------------------------------------------------------- cameras
    def qpos_at(self, t: float):
        rec = self.recording
        if not rec:
            return None
        i = bisect.bisect_right([r[0] for r in rec], t) - 1
        return rec[max(i, 0)][1]

    def save_model(self, run_dir):
        """Keep the scene as it is now (task recolouring included) so this run can be replayed
        after the scene changes. Scenes are ~40 MB, so each distinct one is stored once in
        runs/_models/ and the run gets a pointer to it (model.ref)."""
        import hashlib
        run_dir = pathlib.Path(run_dir)
        with self.lock:
            buf = np.zeros(mujoco.mj_sizeModel(self.m), dtype=np.uint8)
            mujoco.mj_saveModel(self.m, None, buf)
        name = hashlib.sha256(buf.tobytes()).hexdigest()[:16] + ".mjb"
        store = run_dir.parent / "_models"
        store.mkdir(exist_ok=True)
        if not (store / name).exists():
            (store / name).write_bytes(buf.tobytes())
        (run_dir / "model.ref").write_text(name + "\n")

    def render(self, camera: str, depth: bool = False, priority: int = 0, timeout=30.0,
               qpos=None, at_time: float | None = None, model: mujoco.MjModel | None = None,
               arm: Arm | None = None) -> dict:
        """Render a robot's camera now, or (qpos given) the scene as it was at at_time. model:
        an older run's own scene, to replay it. arm: whose camera (default: the scene's robot)."""
        arm = arm or self.arm
        if camera not in arm.P["cameras"]:
            raise RobotError(f"unknown camera '{camera}', choose from {list(arm.P['cameras'])}")
        if priority == 0 and qpos is None:
            with self.lock:
                arm.log_event("camera", camera=camera)
        box: dict = {}
        ev = threading.Event()
        self._render_seq += 1
        self._render_q.put((priority, self._render_seq, camera, depth, box, ev, qpos, at_time, model, arm))
        if not ev.wait(timeout):
            raise RobotError("camera timed out")
        if "error" in box:
            raise RobotError(box["error"])
        return box

    def _render_loop(self):
        ver = None
        other: dict[int, tuple] = {}     # renderers for older runs' scenes
        while self._running:
            try:
                _, _, camera, depth, box, ev, qpos, at_time, model, arm = self._render_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if ver != self._model_ver:   # first frame, or the scene was rebuilt
                with self.lock:
                    ver, m = self._model_ver, self.m
                    rd = mujoco.MjData(m)
                if "rgb_r" in locals():
                    rgb_r.close()
                # One renderer for color and depth (MuJoCo's own enable/disable_depth_rendering).
                # Building a renderer holds Python's lock for ~0.6 s, so one per rebuild, not two.
                rgb_r = mujoco.Renderer(m, CAM_H, CAM_W)
            if model is not None:
                try:
                    if id(model) not in other:
                        if len(other) > 4:
                            other.clear()
                        other[id(model)] = (model, mujoco.MjData(model), mujoco.Renderer(model, CAM_H, CAM_W))
                    om, od, orr = other[id(model)]
                    od.qpos[:] = qpos
                    mujoco.mj_forward(om, od)
                    orr.update_scene(od, camera=arm.P["cameras"][camera], scene_option=_robot_view(camera))
                    box["rgb"] = orr.render().copy()
                    box["time"] = round(at_time or 0.0, 4)
                except Exception as e:  # noqa: BLE001
                    box["error"] = f"render failed: {e}"
                ev.set()
                continue
            try:
                with self.lock:
                    if self._model_ver != ver:   # rebuilt since this frame was asked for
                        self._render_q.put((0, -1, camera, depth, box, ev, qpos, at_time, model, arm))
                        continue
                    if qpos is None:
                        rd.qpos[:] = self.d.qpos
                        rd.qvel[:] = self.d.qvel
                        rd.time = self.d.time
                    else:
                        rd.qpos[:] = qpos
                        rd.qvel[:] = 0
                        rd.time = at_time or 0.0
                    bp, bR = arm.base_tf()
                    cam_name = arm.P["cameras"][camera]
                mujoco.mj_forward(m, rd)
                cid = m.camera(cam_name).id
                rgb_r.update_scene(rd, camera=cam_name, scene_option=_robot_view(camera))
                box["rgb"] = rgb_r.render().copy()
                if depth:
                    rgb_r.enable_depth_rendering()
                    try:
                        box["depth"] = rgb_r.render().astype(np.float32)
                    finally:
                        rgb_r.disable_depth_rendering()
                fovy = np.deg2rad(m.cam_fovy[cid])
                f = (CAM_H / 2) / np.tan(fovy / 2)
                box["intrinsics"] = {"fx": f, "fy": f, "cx": CAM_W / 2, "cy": CAM_H / 2,
                                     "width": CAM_W, "height": CAM_H}
                # Camera pose in the robot base frame, OpenCV convention (x right, y down, z forward).
                Rw = rd.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
                pw = rd.cam_xpos[cid]
                box["pose"] = {"position": (bR.T @ (pw - bp)).round(5).tolist(),
                               "rotation": (bR.T @ Rw).round(6).tolist()}
                box["time"] = round(rd.time, 4)
            except Exception as e:  # noqa: BLE001
                box["error"] = f"render failed: {e}"
            ev.set()
