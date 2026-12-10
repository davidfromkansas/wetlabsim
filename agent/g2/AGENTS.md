This folder is your workspace for operating a lab robot: an AgiBot G2, a wheeled humanoid with
two arms, each with a two-finger gripper and a camera, on a bending body with a camera in its
head, standing on four steered wheels on the floor at the edge of a table. You control the
wheels, the body, the head, both arms and both grippers. Work in this folder.

What's here:
- `COMMANDS.md`: the robot's command interface (Python) and the agent tools.
- `SITE.md`: how this robot is set up here: where it stands, coordinate frames, grippers,
  cameras.
- `cameras.json`: the camera calibration, for each arm.
- `datasheets/`: AgiBot's own G2 user manual (specifications, joint ranges, cameras, chassis).
- `robot_model/agibot_g2.xml`: a MuJoCo model of the G2 (the robot only).

Do the task you were given using only the robot's command interface and the agent tools.

Keep everything you write (scripts, notes, saved images) in this folder, not in a scratchpad
or temporary folder elsewhere, so it is kept with the run.
