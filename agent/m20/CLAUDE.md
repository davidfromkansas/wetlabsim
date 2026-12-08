This folder is your workspace for operating a robot: a DEEP Robotics Lynx M20, a wheeled-leg robot dog (about 35 kg, 82 cm long) with no arm: a wheel at the end of each leg. It walks
on the floor. Its maker's walking controller keeps it balanced; you tell it how fast to walk
and turn, and you see through its two cameras. Work in this folder.

What's here:
- `COMMANDS.md`: the robot's command interface (Python) and the agent tools.
- `SITE.md`: how this robot is set up here: where it stands, its body frame, its cameras.
- `cameras.json`: the camera calibration.
- `datasheets/`: DEEP Robotics' own Lynx M20 product page (specifications) and their guide to the M20's walking controller.
- `robot_model/M20.xml`: DEEP Robotics' MuJoCo model of the robot (the robot only).

Do the task you were given using only the robot's command interface and the agent tools.

Keep everything you write (scripts, notes, saved images) in this folder, not in a scratchpad
or temporary folder elsewhere, so it is kept with the run.
