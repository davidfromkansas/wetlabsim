# OnRobot RG2

Converted by `playground/tools/convert_simready_robot.py` from OnRobot's SimReady package on
NVIDIA SimReady Central: [onrobot/simready-grippers](https://huggingface.co/datasets/onrobot/simready-grippers)
`onrobot_rg2/`, revision 507c28d73ba3082a221e906e9800e22d1d00de3d. BSD 3-Clause License,
Copyright (c) 2026, OnRobot A/S (`LICENSE`).

Read as published (variant `physx_parallel_grip`): each link's mass and inertia, each joint's
axis and limits, the finger motor's drive (stiffness, damping, 4.5 Nm effort limit), the mimic
joints that move both fingers' linkages from the one motor, the collision filtering, and the
visual meshes in OnRobot's colours (simplified). The file's saved pose (60 degrees open) is the
model's starting pose.

What MuJoCo needs written differently (each said in the converter):
- the package's colliders ask for a convex decomposition with no settings: CoACD's, at most 6
  pieces a link;
- each finger's parallelogram is closed with a `connect` equality where the inner link meets
  the finger base (found from the package's own mimic motion), the motor drives both fingers
  through a tendon that splits its force, and the joint equalities are as stiff as MuJoCo
  Menagerie's 2F-85's;
- the finger motor has the 2F-85 driver's rotor inertia (armature 0.005, from Menagerie): the
  package states none, and without one the few-gram linkage can't follow the drive at MuJoCo's
  time step.
