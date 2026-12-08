# DEEP Robotics M20

Three files from DEEP Robotics, put together by `playground/tools/convert_simready_dog.py`:

| What | From | License |
| --- | --- | --- |
| `M20.xml` (unchanged) and its meshes (`meshes/`) | [DeepRoboticsLab/deep_robotics_model](https://github.com/DeepRoboticsLab/deep_robotics_model) `M20/mjcf`, commit d87167d022441480821c5b952781b51ff7521b4c | BSD 3-Clause (`LICENSE`) |
| `simready/`: visual meshes and colours | DEEP Robotics' SimReady package on NVIDIA SimReady Central, [deeproboticslab/simready-assets](https://huggingface.co/datasets/deeproboticslab/simready-assets) `M20/`, revision 27b4c1211a073eaf0afa9bea4c5e2041a53ff72a | CC BY 4.0 (package), BSD 3-Clause (source, `LICENSE`) |
| `policy.onnx`: the walking controller | [DeepRoboticsLab/M20_rl_deploy](https://github.com/DeepRoboticsLab/M20_rl_deploy) `src/M20_sdk_deploy/policy/policy.onnx`, commit aebe93a7db39ecfec01af40ba269b8456b733d94 | BSD 3-Clause, Copyright (c) 2025 DeepRoboticsLab |

The SimReady package and the MJCF come from the same source model. Before the meshes are
written, the converter checks the package's masses and joint limits against the MJCF and each
SimReady mesh's place against the MJCF's own mesh of that body (`conversion.json`). The
MJCF's plain grey meshes are swapped for the SimReady ones when the robot is built
(`wetlabsim/scene.py`); everything else (bodies, joints, limits, masses, inertia, collision
shapes, motors) is the MJCF's.
