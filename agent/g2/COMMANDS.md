# Command reference

The robot is controlled from Python through `wetlabsim.robot`, a client for the robot's
controller. It is the only Python package you can import for the robot.

The G2 has two arms, each with a gripper, on a 5-joint body with a 3-joint head, on a base
with four steered wheels. Each arm has its own client; the whole robot has one more. All of them
report in the same frame, the base frame (see `SITE.md`):

```python
from wetlabsim.robot import Robot, RobotError
left = Robot(arm="left")
right = Robot(arm="right")
body = Robot()          # the whole robot: wheels, body, head, all three cameras,
                        # reads both arms, stops everything; no arm motion commands
```

The controller runs in real time and never pauses. Every joint holds its last commanded
position until it gets a new command, and the wheels stop when a drive command ends. Nothing
balances or moves the robot for you. Commands that fail raise `RobotError`. Parts move at the
same time when you start a move on one with `wait=False` and then command another.

Units: metres, radians, seconds. Poses are `[x, y, z, rx, ry, rz]` in the base frame: the TCP
position plus its orientation as a rotation vector (axis × angle, radians). The base frame
moves with the robot when it drives or turns.

## Arm motion (per arm)

| Call | Description |
| --- | --- |
| `a.move_l(pose, speed=0.25, wait=True)` | Move the TCP along a straight line to `pose`. `speed` in m/s. Raises `RobotError` if the line is unreachable or the motion is stopped. |
| `a.move_j_pose(pose, speed=1.0, wait=True)` | Move to `pose` by interpolating joint angles. The TCP path is not straight. `speed` in rad/s. |
| `a.move_j(joints, speed=1.0, wait=True)` | Move to 7 joint angles (rad), joints 1 to 7 from the shoulder to the wrist (AgiBot's order). Raises `RobotError` for targets outside the joint limits. |
| `a.stop()` | Stop this arm's current motion. |
| `a.is_moving()` | True while a motion is running. |

With `wait=True` a move returns when the motion has finished; with `wait=False` it returns
at once. A new move replaces one that is still running on the same arm. Motions are slowed
down where needed to stay within the joint speed and acceleration limits. Arm moves are
solved for where the body is when the move starts: move the body first, then the arms.

## Grippers (per arm)

| Call | Description |
| --- | --- |
| `a.gripper_move(position, speed=255, force=150, wait=True)` | Move the fingers from open (0: 85 mm apart) to closed (255: touching). Returns the gripper's status. |
| `a.gripper_open(wait=True)` | Same as `gripper_move(0)`. |
| `a.gripper_close(force=150, wait=True)` | Same as `gripper_move(255, force=force)`. |
| `a.get_gripper_status()` | `position`, `requested`, `object_detected`, `status_code`, `moving`. |

`speed` and `force` are on a 0 to 255 scale (255 is the fastest and strongest). `position`
in the status is how far the fingers have closed on the same 0 to 255 scale.
`object_detected` is True when the fingers stopped on something before reaching their target
(`status_code` 2 while closing, 1 while opening; 3 means they reached it; 0 means still
moving).

## Base, body and head (whole robot, `body = Robot()`)

| Call | Description |
| --- | --- |
| `body.drive(vx=0, yaw_rate=0, seconds=1.0, wait=True, vy=0)` | Drive at `vx` forward and `vy` to the left (m/s, negative: back, right), turning counter-clockwise at `yaw_rate` (rad/s), for `seconds`, then stop. Each wheel first turns to point the way it has to roll, then rolls; each wheel rolls at most 1.46 m/s (the base's speed plus `yaw_rate` × its distance from the middle, 0.32 m); the wheels speed up and slow down gradually. |
| `body.move_torso(joints, speed=None, wait=True)` | Move the 5 body joints (rad), AgiBot's order: ankle, knee, waist pitch, waist roll, waist yaw. Bending the ankle and waist one way and the knee the other lowers the chest; `[-a, 2a, -a, 0, 0]` keeps it upright. `speed` in rad/s (at most each joint's limit, 1.21 rad/s). |
| `body.move_head(joints, speed=None, wait=True)` | Move the 3 head joints (rad): yaw (positive turns it left), roll, pitch (positive looks down). |
| `body.stop()` | Stop the wheels, the body, the head and both arms. |

The body and head joint limits (rad):

| Joint | Range |
| --- | --- |
| body 1 (ankle) | -1.082 to 0 |
| body 2 (knee) | 0 to 2.653 |
| body 3 (waist pitch) | -1.907 to 1.039 |
| body 4 (waist roll) | -0.436 to 0.436 |
| body 5 (waist yaw) | -3.046 to 3.046 |
| head 1 (yaw) | -0.781 to 0.781 |
| head 2 (roll) | -0.151 to 0.151 |
| head 3 (pitch) | -0.018 to 0.523 |

A move outside them raises `RobotError` with the limits.

## Protective stops

An arm stops and refuses motion commands when it cannot follow its commanded path (for
example because it is blocked).

| Call | Description |
| --- | --- |
| `a.is_protective_stopped()` | True while stopped. |
| `a.unlock_protective_stop()` | Clear the stop so the arm accepts commands again. |

`get_state()["protective_stop_reason"]` says why it stopped.

## Readings

| Call | Returns |
| --- | --- |
| `a.get_state()` | One arm: `time` (controller clock, s), `mode` (`"running"` or `"protective_stop"`), `moving`, `joint_positions`, `joint_velocities`, `tcp_pose`, `tcp_force` (the wrist force/torque sensor: `[Fx, Fy, Fz, Mx, My, Mz]` in N and Nm, in the TCP frame, the gripper's weight removed) and `gripper` (status as above). |
| `body.get_state()` | `time`, `mode`, `moving`, `"left"` and `"right"` (each arm's readings as above), and `"body"`: `torso` (the body joints) and `head` (each `joint_positions`, `joint_velocities`, `joint_torques`, `moving`), `wheels` (`joint_velocities` rad/s, `joint_torques`, `steering_angles` rad; front left, front right, rear left, rear right), the current `drive_command` `[vx, vy, yaw_rate]`, `driving`, and `odometry` `[x, y, heading]` (m, m, rad): how far the base has travelled since the start, from its wheel encoders (wheels can slip a little, so it drifts). |
| `a.get_joint_positions()` | 7 arm joint angles (rad). |
| `a.get_tcp_pose()` | Current TCP pose `[x, y, z, rx, ry, rz]`. |
| `a.zero_ft_sensor()` | Tare the arm's wrist force/torque sensor. |
| `a.get_time()` | Controller clock (s). |

## Cameras

Three cameras: `"head"` (in the head) and one on each gripper. An arm's client calls
its own wrist camera `"wrist"`; the `body` client calls them `"left_wrist"` and `"right_wrist"`.

| Call | Returns |
| --- | --- |
| `a.cameras()` | Camera names. |
| `a.get_camera_frame(name, depth=False)` | A `Frame` (below). |
| `a.get_camera_image(name)` | The colour image as a numpy array (H × W × 3, uint8). |
| `a.save_camera_image(name, path)` | Saves the colour image as a PNG. |

A `Frame` has:

- `rgb`: H × W × 3 uint8 image (640 × 480).
- `depth`: H × W float32, metres along the camera's z axis, or None if `depth=False`.
- `time`: controller clock when the image was taken.
- `intrinsics`: `fx`, `fy`, `cx`, `cy`, `width`, `height` (pixels).
- `camera_position`, `camera_rotation`: the camera's pose in the base frame, at the moment
  the image was taken (OpenCV axes: x right, y down, z forward; the rotation maps camera
  coordinates into that frame).
- `save(path)`: write the colour image as a PNG.

## Agent tools

Besides Python, these tools are available directly:

| Tool | Description |
| --- | --- |
| `look(camera)` | Shows you a camera image (`head`, `left_wrist`, `right_wrist`), with its calibration in the base frame. |
| `robot_state()` | The same as `body.get_state()`. |
| `emergency_stop()` | Stops the wheels, body, head and both arms at once. |

## Rules

- Use only this command interface, the agent tools and what the robot senses.
- The robot cell's own software and files are not available to you; don't look for them.
