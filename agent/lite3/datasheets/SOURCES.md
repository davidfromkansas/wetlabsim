# DEEP Robotics Lite3 documents given to agents

These are the maker's own documents, unchanged: DEEP Robotics' product page for the Lite3 and the
guide to its walking controller from DEEP Robotics' GitHub (Lite3_rl_deploy). Agents get a copy in
their workspace (`datasheets/`), because they have no web access during a run. DEEP Robotics
publishes the full datasheet only in Chinese, on request; the product page has its main figures.

| File | Source | Downloaded | What's in it |
| --- | --- | --- | --- |
| `Lite3 Quadruped Robot (DEEP Robotics product page).html` | <https://www.deeprobotics.cn/en/products/detail/7.html> | 2026-12-08 | Lite3 specifications by edition: standing size (about 610 x 370 x 406 mm), weight (about 12 kg), payload 5 kg, max operating speed 2.5 m/s, stairs 15 cm, slope 40 degrees, sensors (wide-angle camera, depth camera, ultrasonic sensors). A live web page. |
| `Lite3 RL deploy guide (DEEP Robotics GitHub).md` | <https://raw.githubusercontent.com/DeepRoboticsLab/Lite3_rl_deploy/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/README_EN.md> | 2026-12-08 | DEEP Robotics' guide to their Lite3 walking controller (a learned policy): its states (stand up, walk, joint damping), the remote's velocity commands, and running it in simulation and on the robot. |

The product page is live: its checksum (in `sources.json`) changes when DEEP Robotics edits it.
`python -m wetlabsim.datasheets` checks the files and downloads any that is missing.

## Where the simulator's numbers come from

| Simulator setting | Value | Source |
| --- | --- | --- |
| Walking controller | DEEP Robotics' policy `policy/ppo/policy.onnx`, run every 12 ms, PD gains kp 30 / kd 1, default stance [0, -0.65, 1.3] per leg | Lite3_rl_deploy (BSD 3-Clause), commit 1c4a8f14 |
| Command range | 0.8 m/s forward/back, 0.8 m/s sideways, 0.8 rad/s turning | Lite3_rl_deploy's remote-control mapping |
| Fall check | roll past 30° or pitch past 45° → joint damping (kd 2.5) | Lite3_rl_deploy rl_control_state_onnx.hpp |
| Mass, inertia, joint limits, motor torque limits | unchanged | DEEP Robotics' MJCF (deep_robotics_model, commit d87167d0); NVIDIA SimReady's Lite3 package has the same values |
| Looks | meshes and materials | NVIDIA SimReady Central, deeproboticslab/simready-assets (CC BY 4.0) |
| Front camera | the model's depth_camera_site, 58° vertical field of view | DEEP Robotics' MJCF site; field of view is ours |
