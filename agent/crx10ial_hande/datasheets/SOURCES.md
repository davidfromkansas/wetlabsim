# FANUC CRX-10iA/L + Robotiq Hand-E documents given to agents

The makers' own documents, unchanged. Agents get a copy in their workspace (`datasheets/`), because
they have no web access during a run.

| File | Source | Downloaded | What's in it |
| --- | --- | --- | --- |
| `FANUC CRX-10iA-L (product page).html` | <https://www.fanucamerica.com/products/robot/crx-10ia-l> | 2026-12-10 | CRX-10iA/L: payload 10 kg, reach 1418 mm, 6 axes, weight 39 kg, repeatability, each axis's motion range and speed, collaborative and high-speed mode TCP speeds. FANUC's data sheet PDF needs a sign-up form, so this is the product page. A live web page. |
| `Robotiq Hand-E Instruction Manual (Generic).pdf` | <https://blog.robotiq.com/hubfs/support-files/Hand-E_Manual_Generic_PDF_20240402.pdf> | 2026-12-10 | Hand-E Adaptive Gripper: 50 mm stroke, 20-185 N grip force, 20-150 mm/s closing speed, the 0-255 position/speed/force registers and object detection. Release 2024-04-02. |

The SHA-256 checksums are in `sources.json`; `python -m wetlabsim.datasheets` checks them and
downloads any file that is missing.

## Where the simulator's numbers come from

| Simulator setting | Value | Source |
| --- | --- | --- |
| Arm model (links, masses, joint ranges, servo gains, effort limits) | FANUC's own SimReady package `crx10ia_l` (FANUC-CORPORATION/SimReady-Assets, revision `328736bb4533`), converted by `playground/tools/convert_simready_arm.py` (`wetlabsim/assets/fanuc_crx10ia_l/SOURCE.md`) | FANUC |
| Gripper | Robotiq Hand-E from Robotiq's SimReady package (`wetlabsim/assets/robotiq_hand_e`, its `SOURCE.md`), on the flange | Robotiq |
| Gripper opening | 50 mm | the gripper document above |
| Grip force | 20 to 185 N (manual); the package's motor limit, 260 N split over both fingers, squeezes about 130 N | the gripper document; the package |
| Max joint speed | 120, 120, 180, 180, 180, 180 deg/s (J1 to J6) | FANUC's package (the same as FANUC's published speeds) |
| Reach, payload (picker card) | 1418 mm, 10 kg | FANUC's product page |
| Wrist force/torque | none | not modelled |

Our own choices (no published number):

| Setting | Value | Why |
| --- | --- | --- |
| Tool centre point | between the finger pads, 15 mm back from the fingertips | As on every arm here. |
| Linkage settings MuJoCo needs | joint equalities as stiff as MuJoCo Menagerie's 2F-85's; a tendon splitting the motor's force over both fingers | The package moves the fingers with mimic joints; see the gripper's `SOURCE.md`. |
| Max joint acceleration | 10 rad/s^2 | Not published. |
| Max Cartesian speed | 1 m/s, 2 rad/s | FANUC's collaborative-mode TCP speed is 1000 mm/s. |
| Cameras | plain cameras, one overhead and one on the gripper, 640 x 480 | The playground's usual pair. |
| Mounting | on the table top | |

Model licences: `wetlabsim/assets/fanuc_crx10ia_l/LICENSE` (Apache 2.0), `wetlabsim/assets/robotiq_hand_e/LICENSE`.
