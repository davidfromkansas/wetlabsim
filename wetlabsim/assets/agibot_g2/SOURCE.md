# AgiBot G2 (OmniPicker grippers)

Converted by `playground/tools/convert_simready_robot.py` from AgiBot's SimReady package on
NVIDIA SimReady Central: [agibot-assets/simready-assets](https://huggingface.co/datasets/agibot-assets/simready-assets)
`g2_omnipicker/`, revision b0628c2800bb1d64559489d6b2b8643b0d502fcc. Apache License 2.0
(`LICENSE`; the dataset card states the license), by AGIBOT.

Read as published (Physics variant `physics`): each link's mass and inertia, each joint's axis
and limits, the joint drives (stiffness, damping, effort limit) as position actuators, the mimic
joints that move each OmniPicker's linkage from its one motor, the package's switched-off
colliders left out, no self-collision (the articulation's `newton:selfCollisionEnabled = 0`),
and the visual meshes in AgiBot's colours (simplified).

What MuJoCo needs written differently (each said in the converter): `balanceinertia` for two
links whose stated inertia breaks the triangle inequality (body_link4, head_link1).

Set when the robot is put in a scene (`wetlabsim/scene.py`, `_g2`): a free joint (it stands on
its wheels), the steering and wheel motors' gains (the package leaves them at zero), a
collision shape for the chassis shell (the package gives it none: its own visual meshes'
convex hulls), gravity compensation above the chassis, cameras and the grip points.
