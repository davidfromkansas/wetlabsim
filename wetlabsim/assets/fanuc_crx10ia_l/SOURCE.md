# FANUC CRX-10iA/L

Converted by `playground/tools/convert_simready_arm.py` from FANUC's own SimReady package on
NVIDIA SimReady Central: [FANUC-CORPORATION/SimReady-Assets](https://huggingface.co/datasets/FANUC-CORPORATION/SimReady-Assets)
`crx10ia_l/`, revision 328736bb4533f04d0e58d9f7dc290ec0576e347c. Apache License 2.0 (`LICENSE`;
`THIRD_PARTY_NOTICES.txt` as shipped).

Read as published: each link's mass, centre of mass and inertia, each joint's axis, limits,
position-drive gains, effort and speed limits, each link's convex-hull collision shape, the
visual meshes in FANUC's colours (simplified), and the tool flange (site `flange`).
`conversion.json` lists what was read. Changes: meshes simplified and written as OBJ, joints
written as MuJoCo joints and position actuators.
