# FANUC CRX-10iA/L + OnRobot RG2 documents given to agents

The makers' own documents, unchanged. Agents get a copy in their workspace (`datasheets/`), because
they have no web access during a run.

| File | Source | Downloaded | What's in it |
| --- | --- | --- | --- |
| `FANUC CRX-10iA-L (product page).html` | <https://www.fanucamerica.com/products/robot/crx-10ia-l> | 2026-12-10 | CRX-10iA/L: payload 10 kg, reach 1418 mm, 6 axes, weight 39 kg, repeatability, each axis's motion range and speed, collaborative and high-speed mode TCP speeds. FANUC's data sheet PDF needs a sign-up form, so this is the product page. A live web page. |
| `OnRobot RG2 datasheet v1.8.pdf` | <https://onrobot.com/storage/datasheets/rg2/datasheet_rg2_v1.8_en.pdf> | 2026-12-10 | RG2 gripper: 0-110 mm stroke, 3-40 N gripping force, 38-127 mm/s gripping speed, weight, payload, fingertip dimensions. |

The SHA-256 checksums are in `sources.json`; `python -m wetlabsim.datasheets` checks them and
downloads any file that is missing.

## Where the simulator's numbers come from

| Simulator setting | Value | Source |
| --- | --- | --- |
| Arm model (links, masses, joint ranges, servo gains, effort limits) | FANUC's own SimReady package `crx10ia_l` (FANUC-CORPORATION/SimReady-Assets, revision `328736bb4533`), converted by `playground/tools/convert_simready_arm.py` (`wetlabsim/assets/fanuc_crx10ia_l/SOURCE.md`) | FANUC |
| Gripper | OnRobot RG2 from OnRobot's SimReady package (`wetlabsim/assets/onrobot_rg2`, its `SOURCE.md`), on the flange | OnRobot |
| Gripper opening | 110 mm | the gripper document above |
| Grip force | 3 to 40 N (data sheet); the package's motor limit, 4.5 Nm, squeezes about 45 N | the gripper document; the package |
| Max joint speed | 120, 120, 180, 180, 180, 180 deg/s (J1 to J6) | FANUC's package (the same as FANUC's published speeds) |
| Reach, payload (picker card) | 1418 mm, 10 kg | FANUC's product page |
| Wrist force/torque | none | not modelled |

Our own choices (no published number):

| Setting | Value | Why |
| --- | --- | --- |
| Tool centre point | between the finger pads, 15 mm back from the fingertips | As on every arm here. |
| Linkage settings MuJoCo needs | joint equalities as stiff as MuJoCo Menagerie's 2F-85's; a tendon splitting the motor's force over both fingers; the 2F-85 driver's rotor inertia (Menagerie) on the finger motor; the parallelogram closed with a connect equality | The package moves the fingers with mimic joints; see the gripper's `SOURCE.md`. |
| Max joint acceleration | 10 rad/s^2 | Not published. |
| Max Cartesian speed | 1 m/s, 2 rad/s | FANUC's collaborative-mode TCP speed is 1000 mm/s. |
| Cameras | plain cameras, one overhead and one on the gripper, 640 x 480 | The playground's usual pair. |
| Mounting | on the table top | |

Model licences: `wetlabsim/assets/fanuc_crx10ia_l/LICENSE` (Apache 2.0), `wetlabsim/assets/onrobot_rg2/LICENSE`.
