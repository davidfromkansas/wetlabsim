# Command reference

The robot is controlled from Python through `wetlabsim.robot`, a client for the robot's
controller. It is the only Python package you can import for the robot.

The DEEP Robotics Lynx M20 has no arm or gripper. It runs DEEP Robotics' own walking controller, which
keeps it standing and balanced and moves the 12 leg joints and 4 wheels to follow a velocity command, as
the dog's remote control does. The walking controller uses both legs and wheels: on flat ground it mostly rolls.

```python
from wetlabsim.robot import Robot, RobotError
dog = Robot()
```

The controller runs in real time and never pauses. When a walk command ends, the dog stands
still where it is. Commands that fail raise `RobotError`.

Units: metres, radians, seconds. Positions are in the body frame (see `SITE.md`): it moves
with the robot.

## Walking

| Call | Description |
| --- | --- |
| `dog.walk(vx=0, vy=0, yaw_rate=0, seconds=1.0, wait=True)` | Walk forward at `vx` (m/s, negative walks backwards), to the left at `vy` (m/s, negative to the right), turning counter-clockwise at `yaw_rate` (rad/s), for `seconds` (at most 60), then stand still. At most 0.7 m/s forward or back, 0.5 m/s sideways and 0.7 rad/s turning (the walking controller's command range). A new command replaces one still running. |
| `dog.stand()` | Stop walking and stand still where it is. |
| `dog.stop()` | Same as `stand()`. |
| `dog.is_moving()` | True while a walk command is running. |

The dog follows the command only approximately: it speeds up and slows down over a moment,
and can drift a little to one side. Check where it got to with the cameras. Once it has
stopped, it stands still: DEEP Robotics' standing control holds its legs and wheels.

## Falling over

If its body tips more than 60 degrees, the controller lets go: it goes into DEEP Robotics' joint damping mode (the
legs go limp slowly), the robot reports a protective stop, and it refuses walk commands. It
can't get up by itself; someone has to pick it up (reset the robot).

| Call | Description |
| --- | --- |
| `dog.is_protective_stopped()` | True after a fall. |

`get_state()["protective_stop_reason"]` says why it stopped.

## Readings

| Call | Returns |
| --- | --- |
| `dog.get_state()` | `time` (controller clock, s), `mode` (`"running"` or `"protective_stop"`), `moving`, and `"body"`: `joint_names`, `joint_positions` (rad), `joint_velocities` (rad/s), `joint_torques` (Nm) for its 16 joints, `imu` (`roll_pitch_yaw` in rad, `gyroscope` in rad/s, `accelerometer` in m/s²), the current `velocity_command` `[vx, vy, yaw_rate]`, `walking` and `fallen`. |
| `dog.get_time()` | Controller clock (s). |

Joint order: front left (fl), front right (fr), hind left (hl), hind right (hr); each leg hip sideways (hipx), hip forward/back (hipy), knee, wheel.

The IMU's yaw is measured from a fixed direction in the room (whichever way that is): use it
to tell how far the robot has turned, not which way it faces.

## Cameras

Two cameras, `"front"` and `"rear"`, wide-angle cameras in the front and back of the body looking straight out.

| Call | Returns |
| --- | --- |
| `dog.cameras()` | Camera names. |
| `dog.get_camera_frame(name, depth=False)` | A `Frame` (below). |
| `dog.get_camera_image(name)` | The colour image as a numpy array (H × W × 3, uint8). |
| `dog.save_camera_image(name, path)` | Saves the colour image as a PNG. |

A `Frame` has:

- `rgb`: H × W × 3 uint8 image (640 × 480).
- `depth`: H × W float32, metres along the camera's z axis, or None if `depth=False`.
- `time`: controller clock when the image was taken.
- `intrinsics`: `fx`, `fy`, `cx`, `cy`, `width`, `height` (pixels).
- `camera_position`, `camera_rotation`: the camera's pose in the body frame (OpenCV axes:
  x right, y down, z forward; the rotation maps camera coordinates into the body frame).
- `save(path)`: write the colour image as a PNG.

## Agent tools

Besides Python, these tools are available directly:

| Tool | Description |
| --- | --- |
| `look(camera)` | Shows you a camera image (`front`, `rear`), with its calibration in the body frame. |
| `robot_state()` | The same as `dog.get_state()`. |
| `emergency_stop()` | Stops walking at once: the dog stands still. |

## Rules

- Use only this command interface, the agent tools and what the robot senses.
- The robot cell's own software and files are not available to you; don't look for them.
