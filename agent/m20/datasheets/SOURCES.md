# DEEP Robotics Lynx M20 documents given to agents

These are the maker's own documents, unchanged: DEEP Robotics' product page for the M20 and the
guide to its walking controller from DEEP Robotics' GitHub (M20_rl_deploy). Agents get a copy in
their workspace (`datasheets/`), because they have no web access during a run. DEEP Robotics
publishes the full datasheet only in Chinese, on request; the product page has its main figures.

| File | Source | Downloaded | What's in it |
| --- | --- | --- | --- |
| `Lynx M20 Robot Dog (DEEP Robotics product page).html` | <https://www.deeprobotics.cn/en/products/detail/1.html> | 2026-12-08 | Lynx M20 specifications by edition: standing size (about 820 x 430 x 570 mm), weight (about 35 kg), payload 15 kg, max operating speed 2 m/s, stairs 25 cm, slope 45 degrees, sensors (two wide-angle cameras, two LiDARs). A live web page. |
| `M20 SDK deploy guide (DEEP Robotics GitHub).md` | <https://raw.githubusercontent.com/DeepRoboticsLab/M20_rl_deploy/aebe93a7db39ecfec01af40ba269b8456b733d94/src/M20_sdk_deploy/README.md> | 2026-12-08 | DEEP Robotics' guide to their M20 walking controller (a learned policy for legs and wheels): its states, the velocity commands, and running it in simulation and on the robot. |

The product page is live: its checksum (in `sources.json`) changes when DEEP Robotics edits it.
`python -m wetlabsim.datasheets` checks the files and downloads any that is missing.

## Where the simulator's numbers come from

| Simulator setting | Value | Source |
| --- | --- | --- |
| Walking controller | DEEP Robotics' policy `src/M20_sdk_deploy/policy/policy.onnx`, run every 20 ms; legs kp 80 / kd 2, wheels velocity control kd 0.6 | M20_rl_deploy (BSD 3-Clause), commit aebe93a7 |
| Command range | 0.7 m/s forward/back, 0.5 m/s sideways, 0.7 rad/s turning | M20_rl_deploy's keyboard simulation mapping |
| Fall check | body tipped past 60° → joint damping (legs kd 4, wheels kd 1) | M20_rl_deploy has its check off; 60° is ours |
| Mass, inertia, joint limits, motor torque limits | unchanged | DEEP Robotics' MJCF (deep_robotics_model, commit d87167d0); NVIDIA SimReady's M20 package has the same values |
| Looks | meshes and materials | NVIDIA SimReady Central, deeproboticslab/simready-assets (CC BY 4.0) |
| Front and rear cameras | the model's front_camera and rear_camera sites, 90° vertical field of view | DEEP Robotics' MJCF sites; field of view is ours |
| Standing still | legs held where they stopped (kp 200, kd 4), wheels damped (kd 1) | M20_rl_deploy standup_state.hpp and m20_control_parameters.cpp (DEEP Robotics' standing control); the walking policy alone creeps ~3 cm/s at a zero command |
