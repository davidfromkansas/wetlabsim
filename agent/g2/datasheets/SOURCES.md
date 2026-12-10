# AgiBot G2 documents given to agents

This is the maker's own document, unchanged: AgiBot's G2 user manual page
(<https://www.agibot.com/DOCS/OS/g2-user-manual>). Agents get a copy in their workspace
(`datasheets/`), because they have no web access during a run.

| File | Source | Downloaded | What's in it |
| --- | --- | --- | --- |
| `AgiBot G2 User Manual (AgiBot docs).html` | <https://www.agibot.com/DOCS/OS/g2-user-manual> | 2026-12-10 | Size, weight, degrees of freedom, joint ranges, payload, accuracy, cameras, chassis (four steering wheels, 1.5 m/s), battery. |

It is a live web page: its checksum (in `sources.json`) changes when AgiBot edits it.
`python -m wetlabsim.datasheets` checks it and downloads it if it is missing. (AgiBot's PDF
spec sheet is also hosted by RobotShop, behind a bot check; the user manual has the same
numbers and more.)

## Where the simulator's numbers come from

| Simulator setting | Value | Source |
| --- | --- | --- |
| Robot model (links, masses and inertias, joint axes and ranges, collision shapes, colours, OmniPicker linkage) | AgiBot's SimReady package `g2_omnipicker` (Physics variant "physics"), converted by `playground/tools/convert_simready_robot.py` | AgiBot, on NVIDIA SimReady Central (`agibot-assets/simready-assets`, Apache 2.0) |
| Joint position gains and effort limits (body, head, arms, gripper) | body 100000 / 1000, 50 Nm; head 1000 / 20; arms 40000 / 600 (108 Nm), 15000 / 220 (35 Nm), 8000 / 100 (18 Nm); gripper 1000 / 10, 10 Nm | The package's joint drives |
| Joint speed limits | body 1.21, head 2.5, arms 3.05 to 3.76, steering 4.08, wheels 20.9 rad/s | The package's URDF limits |
| Wheels | 4 steered wheels, 0.07 m radius, 0.46 m x 0.436 m apart; 20.9 rad/s = 1.46 m/s | The package; user manual (1.5 m/s) |
| Self-collision | off (the robot's parts don't collide with each other) | The package's articulation (`newton:selfCollisionEnabled = 0`) |
| Cameras | head RGB-D (65 deg vertical view), one RGB-D on each wrist (85 deg vertical view), 640 x 480 | User manual (head depth 90 x 65 deg, wrist RGB 105 x 85 deg); the wrist camera's place: the package's camera bracket |

Our own choices (no published number): the steering motors' position loop and the wheel
motors' speed loop (the package leaves their gains at zero), joint accelerations (10 rad/s²)
and the wheels' (1 m/s²), the start pose (body upright, grippers pointing down over the
table), the chassis shell's collision shape (the package gives it none; we use its own
visual meshes' convex hulls), gravity compensation above the chassis (the G2's controller
holds its own weight), and the force reading at each wrist (no noise: AgiBot publishes no
figure).
