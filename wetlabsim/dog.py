"""The walking controllers of DEEP Robotics' robot dogs: their own reinforcement-learning
policies, run as DEEP Robotics' deploy code runs them.

Ported from DEEP Robotics' open-source deploy code (BSD 3-Clause):
- Lite3: github.com/DeepRoboticsLab/Lite3_rl_deploy, run_policy/lite3_test_policy_runner_onnx.hpp
  (commit 1c4a8f14): 45 observations, 12 joint position targets every 12 ms (decimation 12 on its
  1 kHz loop), joint gains kp 30, kd 1; the command (a stick's fraction of 0.8 m/s forward,
  0.8 m/s sideways, 0.8 rad/s turning) goes to the policy as that velocity.
- M20: github.com/DeepRoboticsLab/M20_rl_deploy, src/M20_sdk_deploy/run_policy/m20_policy_runner.hpp
  (commit aebe93a7): 57 observations, 12 leg position targets and 4 wheel speed targets every
  20 ms (decimation 4 on its 5 ms loop), legs kp 80 kd 2, wheels kd 0.6; the command is a
  velocity, up to the deploy code's keyboard limits (0.7 m/s forward, 0.5 m/s sideways,
  0.7 rad/s turning: interface/user_command/keyboard_interface_sim.hpp).

Each motor runs its own PD loop on the targets, every physics step, as the robot's joint drivers
and DEEP Robotics' own MuJoCo simulation (interface/robot/simulation) do:
tau = kp (q_target - q) + kd (dq_target - dq), within the motor's torque limit.

The policies are the dogs' own files (wetlabsim/assets/deep_robotics_*/policy.onnx).
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np

ASSETS = pathlib.Path(__file__).resolve().parent / "assets"
GRAVITY = np.array([0.0, 0.0, -1.0])


@dataclass
class DogSpec:
    name: str
    policy: pathlib.Path
    joints: list            # the robot's joint order (the MJCF's actuator order)
    policy_order: list      # the policy's
    default: np.ndarray     # the stance the actions are offsets from, robot order (rad)
    action_scale: np.ndarray    # robot order
    kp: np.ndarray
    kd: np.ndarray
    period: float           # s between policy steps
    max_cmd: np.ndarray     # forward m/s, sideways m/s, turning rad/s
    wheels: list = field(default_factory=list)      # joints driven by speed (M20), robot order indices
    zero_wheel_pos: bool = False    # M20: the wheels' angles go to the policy as 0


def _lite3() -> DogSpec:
    legs = ["FL", "FR", "HL", "HR"]
    j = [f"{l}_{n}_joint" for l in legs for n in ("HipX", "HipY", "Knee")]
    return DogSpec(
        name="lite3", policy=ASSETS / "deep_robotics_lite3" / "policy.onnx", joints=j, policy_order=j,
        default=np.array([0.0, -0.65, 1.3] * 4), action_scale=np.array([0.125, 0.25, 0.25] * 4),
        kp=np.full(12, 30.0), kd=np.full(12, 1.0), period=0.012,
        max_cmd=np.array([0.8, 0.8, 0.8]))


def _m20() -> DogSpec:
    legs = ["fl", "fr", "hl", "hr"]
    j = [f"{l}_{n}_joint" for l in legs for n in ("hipx", "hipy", "knee", "wheel")]
    order = [f"{l}_{n}_joint" for l in legs for n in ("hipx", "hipy", "knee")] + [f"{l}_wheel_joint" for l in legs]
    return DogSpec(
        name="m20", policy=ASSETS / "deep_robotics_m20" / "policy.onnx", joints=j, policy_order=order,
        default=np.array([0.0, -0.3, 0.6, 0.0, 0.0, -0.3, 0.6, 0.0, 0.0, 0.3, -0.6, 0.0, 0.0, 0.3, -0.6, 0.0]),
        action_scale=np.array([0.125, 0.25, 0.25, 5.0] * 4),
        kp=np.array([80.0, 80.0, 80.0, 0.0] * 4), kd=np.array([2.0, 2.0, 2.0, 0.6] * 4), period=0.02,
        max_cmd=np.array([0.7, 0.5, 0.7]), wheels=[3, 7, 11, 15], zero_wheel_pos=True)


SPECS = {"lite3": _lite3, "m20": _m20}
_SESSIONS: dict = {}


def spec(dog: str) -> DogSpec:
    return SPECS[dog]()


class Walker:
    """One dog's walking controller: its policy, the last action, and the joint targets."""

    def __init__(self, dog: str):
        import onnxruntime as ort
        self.s = spec(dog)
        if dog not in _SESSIONS:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            _SESSIONS[dog] = ort.InferenceSession(str(self.s.policy), so, providers=["CPUExecutionProvider"])
        self.sess = _SESSIONS[dog]
        s = self.s
        self.r2p = np.array([s.joints.index(n) for n in s.policy_order])     # policy i <- robot r2p[i]
        self.p2r = np.array([s.policy_order.index(n) for n in s.joints])     # robot i <- policy p2r[i]
        self.n = len(s.joints)
        self.wheel = np.zeros(self.n, bool)
        self.wheel[s.wheels] = True
        self.reset()

    def reset(self):
        self.last = np.zeros(self.n, np.float32)
        self.q_target = self.s.default.copy()
        self.dq_target = np.zeros(self.n)
        self.cmd = np.zeros(3)          # forward m/s, sideways m/s, turning rad/s

    def observe(self, gyro, quat, q, dq) -> np.ndarray:
        """The policy's observation: body rates, gravity in the body frame, the command, the
        joints (from the stance) and their speeds, and the last action, in the policy's order."""
        w, x, y, z = quat
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        s = self.s
        qp = (np.asarray(q) - s.default)[self.r2p]
        if s.zero_wheel_pos:
            qp[self.wheel[self.r2p]] = 0.0
        return np.concatenate([np.asarray(gyro) * 0.25, R.T @ GRAVITY, self.cmd, qp,
                               np.asarray(dq)[self.r2p] * 0.05, self.last]).astype(np.float32)[None]

    def step(self, gyro, quat, q, dq):
        """One policy step: new joint targets (robot order)."""
        a = self.sess.run(None, {"obs": self.observe(gyro, quat, q, dq)})[0][0]
        self.last = a.astype(np.float32)
        t = a[self.p2r] * self.s.action_scale + self.s.default
        self.q_target = np.where(self.wheel, 0.0, t)
        self.dq_target = np.where(self.wheel, t, 0.0)

    def torques(self, q, dq) -> np.ndarray:
        """The motors' PD loops on the targets."""
        s = self.s
        return s.kp * (self.q_target - q) + s.kd * (self.dq_target - dq)
