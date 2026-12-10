# Robotiq Hand-E

Converted by `playground/tools/convert_simready_robot.py` from Robotiq's SimReady package on
NVIDIA SimReady Central: [Robotiq-Official/simready-assets](https://huggingface.co/datasets/Robotiq-Official/simready-assets)
`Robotiq_Hand_E/`, revision 9254b29d4e99bac89de2004a4922f8facf0179b1. Creative Commons
Attribution 4.0 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/): "Robotiq Hand-E" by
Robotiq. Changes: meshes simplified and written as OBJ, joints and drive written for MuJoCo.

Read as published (variants Physics=PhysX, Stroke50, FingertipMount=Outside, Fingertip=Std):
each part's mass and inertia, the two sliding fingers (25 mm each), the left finger's drive
(stiffness, damping, 260 N effort limit) with the right finger following it (mimic joint), the
convex-hull colliders and the visual meshes in Robotiq's colours (simplified). The motor drives
both fingers through a tendon that splits its force, the right finger kept in step by a joint
equality as stiff as MuJoCo Menagerie's 2F-85's.
