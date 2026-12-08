# DEEP Robotics Lite3

Three files from DEEP Robotics, put together by `playground/tools/convert_simready_dog.py`:

| What | From | License |
| --- | --- | --- |
| `Lite3.xml` (unchanged) and the collision meshes it uses | [DeepRoboticsLab/deep_robotics_model](https://github.com/DeepRoboticsLab/deep_robotics_model) `Lite3/mjcf`, commit d87167d022441480821c5b952781b51ff7521b4c | BSD 3-Clause (`LICENSE`) |
| `simready/`: visual meshes and colours | DEEP Robotics' SimReady package on NVIDIA SimReady Central, [deeproboticslab/simready-assets](https://huggingface.co/datasets/deeproboticslab/simready-assets) `Lite3/`, revision f2eb1409e132797a927726a9ab614eff9b9a9830 | CC BY 4.0 (package), BSD 3-Clause (source, `LICENSE`) |
| `policy.onnx`: the walking controller | [DeepRoboticsLab/Lite3_rl_deploy](https://github.com/DeepRoboticsLab/Lite3_rl_deploy) `policy/ppo/policy.onnx`, commit 1c4a8f14c9c531903fa5a26783e3f9b99d1039d9 | BSD 3-Clause, Copyright (c) 2025 DeepRoboticsLab |

The SimReady package and the MJCF come from the same source model. Before the meshes are
written, the converter checks the package's masses and joint limits against the MJCF and each
SimReady mesh's place against the MJCF's own mesh of that body (`conversion.json`). The
MJCF's plain grey meshes are swapped for the SimReady ones when the robot is built
(`wetlabsim/scene.py`); everything else (bodies, joints, limits, masses, inertia, collision
shapes, motors) is the MJCF's.
