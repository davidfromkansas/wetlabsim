"""Builds the bench scene: a robot arm with a parallel gripper, tube racks and tubes.

Two robots are available: a Franka Emika Panda with the Franka Hand (the default) and a
UR5e with a Robotiq 2F-85. Pick one with WETLAB_ROBOT=franka|ur5e. The robot models come
from MuJoCo Menagerie (see wetlabsim/assets/*/LICENSE). The tubes, racks and other
lab items use AutoBio's meshes (wetlabsim/assets/autobio/NOTICE.md). Everything is laid
out here.
"""
from __future__ import annotations

import contextvars
import math
import os
import pathlib
import warnings

import mujoco
import numpy as np

ASSETS = pathlib.Path(__file__).parent / "assets"

BENCH_HEIGHT = 0.90          # bench top, world z (m)
ROBOT_BASE = (0.0, 0.0, BENCH_HEIGHT)

# Tubes, racks and the other lab items use meshes from AutoBio (see
# wetlabsim/assets/autobio/NOTICE.md). Collision shapes are simple: a tube is the convex
# hull of its body mesh (so the conical tip is real and a dropped tube falls over). Racks
# use AutoBio's box proxies. Masses are mesh plastic volume x density: polypropylene
# 0.90 g/cm3 for tube bodies, HDPE 0.95 for caps, polystyrene 1.05 for the dishes.
AUTOBIO = ASSETS / "autobio"

# 15 ml conical tube with screw cap: 16.8 mm wide, 122.6 mm tall with the cap.
TUBE_RADIUS = 0.0084
TUBE_HALF_LEN = 0.0613       # body frame is at the tube's middle
CAP_RADIUS = 0.0113
CAP_HEIGHT = 0.0102
TUBE_MASS, CAP_MASS = 0.0045, 0.0019

# Tube rack (AutoBio's 205 x 96 x 60 mm centrifuge-tube rack), long side along the base
# y axis: 15 ml holes in 3 rows x 6 columns on a 36 mm grid, with 2 x 5 bigger 50 ml
# holes between them. Row 0 is nearest the robot, column 0 is on the robot's right.
RACK_ROWS, RACK_COLS = 3, 6
PITCH = 0.036
RACK_HALF_H = 0.030          # rack body frame is at mid height
RACK_FLOOR = 0.006           # top of the bottom plate, above the bench
RACK_TOP = 0.060

# Where things sit, in the robot base frame (x forward, y left, z up). The base frame
# has the same x and y as the world frame; z is BENCH_HEIGHT lower.
RACKS = {
    "rack_a": (0.45, -0.19),
    "rack_b": (0.45, 0.19),
}
# The 15 ml tubes: (cap colour name, rgba). Where they start is set per task (tasks.py);
# by default they stand in rack A at (row, col) (0, 0), (0, 2) and (1, 1).
TUBE_COLOURS = [
    ("red", (0.85, 0.15, 0.15, 1)),
    ("blue", (0.15, 0.35, 0.85, 1)),
    ("green", (0.15, 0.7, 0.25, 1)),
]
TUBES = [
    ("rack_a", 0, 0, "red", TUBE_COLOURS[0][1]),
    ("rack_a", 0, 2, "blue", TUBE_COLOURS[1][1]),
    ("rack_a", 1, 1, "green", TUBE_COLOURS[2][1]),
]

# 60-well rack for 1.5 ml tubes (197 x 72 x 21 mm), long side along y. Wells are named
# like the labels printed on a real one: rows A-E from the far side to the near side,
# columns 1-12 from the robot's left to its right.
PLATE_60 = ("rack_60well", 0.63, -0.24)
FALCON_50 = "tube50"
DISHES = ["petri_dish_1", "petri_dish_2"]
PIPETTE_STAND = (0.62, 0.47)  # fixed to the bench, beam along x
GROUND_FREE = ("tube50", "microtube", "rack_60well", "petri_dish_1", "petri_dish_2", "pipette")


def slot_center(rack: str, row: int, col: int) -> np.ndarray:
    """15 ml slot centre in robot base frame (x, y), top-of-floor z."""
    rx, ry = RACKS[rack]
    x = rx + (row - (RACK_ROWS - 1) / 2) * PITCH
    y = ry + (col - (RACK_COLS - 1) / 2) * PITCH
    return np.array([x, y, RACK_FLOOR])


def hole50_center(rack: str, row: int, col: int) -> np.ndarray:
    """50 ml hole centre (row 0-1 from the robot, col 0-4 from its right)."""
    rx, ry = RACKS[rack]
    return np.array([rx + (row - 0.5) * PITCH, ry + (col - 2) * PITCH, RACK_FLOOR])


def well_center(name: str) -> np.ndarray:
    """Centre of a 60-well rack well, e.g. "B3", for the rack at its starting place."""
    row = "ABCDE".index(name[0].upper())
    col = int(name[1:]) - 1
    _, x, y = PLATE_60
    lx = -0.0873 + 0.0162 * (11 - col)      # column 1 at the robot's left (+y)
    ly = 0.0244 - 0.0132 * (4 - row)        # row A at the far side (+x)
    return np.array([x - ly, y + lx, 0.0])


def _mesh(name: str, file: str, scale=0.001) -> str:
    return f'<mesh name="{name}" file="{AUTOBIO / file}" scale="{scale} {scale} {scale}"/>'


_PIPETTE_VIS = ["body_visual", "tube_visual", "connector_visual", "knob_visual", "pusher_mid_visual",
                "pusher_right1_visual", "pusher_right2_visual", "pusher_right3_visual"]
_PIPETTE_COL = ["body_collision_0", "body_collision_1", "body_collision_2", "body_collision_3",
                "tube_collision_0", "tube_collision_1", "pusher_right1_collision_0",
                "pusher_right2_collision_0", "pusher_right3_collision_0", "pusher_right3_collision_1"]
MESHES = "".join([
    _mesh("tube15_body", "centrifuge_tube_15ml_body.STL"),
    _mesh("tube15_cap", "centrifuge_tube_15ml_cap.STL"),
    _mesh("tube50_body", "centrifuge_tube_50ml_body.STL"),
    _mesh("tube50_cap", "centrifuge_tube_50ml_cap.STL"),
    _mesh("micro_body", "centrifuge_1-5ml_screw_body.STL"),
    _mesh("micro_cap", "centrifuge_1-5ml_screw_cap.STL"),
    _mesh("rack_upper", "rack_upper_plane_visual.obj"),
    _mesh("rack_lower", "rack_lower_plane_visual.obj"),
    _mesh("rack_pillars", "rack_pillars_visual.obj"),
    _mesh("plate60", "rack_plate_60well.obj"),
    _mesh("dish", "cell_dish_100.obj"),
    *[_mesh(f"pip_{n}", f"pipette/{n}.obj", 0.1) for n in _PIPETTE_VIS + _PIPETTE_COL],
    *[_mesh(f"stand_{n}", f"pipette_stand/{n}.obj") for n in
      ("beam_visual", "legs_visual", "beam_collision_0", "leg1_collision_0", "leg2_collision_0")],
])

# Solver options (MuJoCo <option>), chosen on the physics panel.
OPTION = dict(timestep=0.001, integrator="implicitfast", cone="elliptic", impratio=10,
              tolerance=1e-10, noslip_iterations=2)
FLAGS = dict(speculative="enable")

# Contact properties by material, as MuJoCo default classes: every collision shape names
# its material instead of carrying its own numbers, so the same material always behaves the
# same. Unlisted attributes keep MuJoCo's defaults (solimp 0.9 0.95 0.001 0.5 2, solmix 1,
# priority 0, margin 0, gap 0). solref 0.005 s is hard, as MuJoCo's tuning guide advises
# for rigid objects; the rubber fingertip pads keep the softer default and, by priority,
# decide every contact they're in, as a soft pad does against hard plastic.
MATERIALS = {
    "polypropylene": dict(condim=6, friction=(1, 0.005, 0.0001), solref=(0.005, 1)),  # tubes, caps, pipette, racks, stand
    "polystyrene": dict(condim=3, friction=(1, 0.005, 0.0001), solref=(0.005, 1)),    # petri dishes
    "rubber_pad": dict(condim=4, friction=(1, 0.05, 0.001), solref=(0.02, 1), priority=1),  # fingertip pads
    "robot": dict(condim=3, friction=(1, 0.005, 0.0001), solref=(0.005, 1)),          # arm links, hand, finger shells
    "bench": dict(condim=3, friction=(1, 0.005, 0.0001), solref=(0.005, 1)),          # bench top, legs, floor
}
_SOLIMP_DEFAULT = (0.9, 0.95, 0.001, 0.5, 2)
GRIP = 'class="polypropylene"'


def _xml_attrs(d):
    return " ".join(f'{k}="{" ".join(str(x) for x in v) if isinstance(v, tuple) else v}"' for k, v in d.items())


def _defaults_xml():
    return ("<default>" + "".join(f'<default class="{n}"><geom {_xml_attrs(p)}/></default>'
                                  for n, p in MATERIALS.items()) + "</default>")


# A playground session's changes to the materials (playground/settings.py), while its lab is
# built: {material: {condim, friction, solref}}. Empty for the robot cell.
MATERIAL_CHANGES: contextvars.ContextVar[dict] = contextvars.ContextVar("material_changes", default={})


def _set_material(geom, name):
    """Give a geom of an attached robot model the contact properties of a material."""
    p = {**MATERIALS[name], **MATERIAL_CHANGES.get().get(name, {})}
    geom.condim = p["condim"]
    geom.friction = list(p["friction"])
    geom.solref = list(p["solref"])
    geom.solimp = list(p.get("solimp", _SOLIMP_DEFAULT))
    geom.solmix = p.get("solmix", 1.0)
    geom.priority = p.get("priority", 0)


def _box(size, pos, extra=""):
    return (f'<geom type="box" size="{size[0]:.5f} {size[1]:.5f} {size[2]:.5f}" '
            f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" {extra}/>')


# Hole sizes: AutoBio's rack has 17.0 mm holes for 15 ml tubes, 0.1 mm wider than the tube
# on each side, tighter than real racks. The collision boxes are set to a catalogue rack
# instead: Bel-Art (SP Scienceware) Poxygrid 15 mL conical tube rack F18722-0000, "18mm
# square holes", and its 50 mL racks (F18794), "holes 30mm square" (Bel-Art racks catalogue).
# Boekel's PN 120056 rack lists 17 and 28 mm wells. Our 15 ml holes are 18 mm across, 50 ml
# holes 30 mm (as in AutoBio). The meshes still show AutoBio's 17 mm holes.
HOLE15 = 0.018
HOLE50 = 0.030


def _rack_xml(name: str, x: float, y: float) -> str:
    """AutoBio's rack: meshes to look at, boxes to collide with (its proxy layout: floor
    plate, outer walls and short walls between the holes, sized for HOLE15 and HOLE50).
    Turned 90 degrees so the long side runs along y."""
    hide = 'rgba="0 0 0 0" group="3" class="polypropylene"'
    r15 = HOLE15 / 2
    stub = PITCH / 2 - r15                      # half length of a wall between two 15 ml holes
    t50 = PITCH / 2 - HOLE50 / 2                # half thickness of the walls around a 50 ml hole
    parts = [
        _box((0.1025, 0.048, 0.003), (0, 0, -0.027), hide),
        _box((0.1025, (0.048 - PITCH - r15) / 2, 0.03), (0, (0.048 + PITCH + r15) / 2, 0), hide),
        _box((0.1025, (0.048 - PITCH - r15) / 2, 0.03), (0, -(0.048 + PITCH + r15) / 2, 0), hide),
        _box(((0.1025 - 2.5 * PITCH - r15) / 2, 0.048, 0.03), ((0.1025 + 2.5 * PITCH + r15) / 2, 0, 0), hide),
        _box(((0.1025 - 2.5 * PITCH - r15) / 2, 0.048, 0.03), (-(0.1025 + 2.5 * PITCH + r15) / 2, 0, 0), hide),
    ]
    for i in range(2):
        for j in range(6):
            parts.append(_box((t50, stub, 0.03), (-0.09 + PITCH * j, -0.018 + PITCH * i, 0), hide))
    for i in range(3):
        for j in range(5):
            parts.append(_box((stub, t50, 0.03), (-0.072 + PITCH * j, -0.036 + PITCH * i, 0), hide))
    for m in ("rack_upper", "rack_lower", "rack_pillars"):
        parts.append(f'<geom type="mesh" mesh="{m}" material="rack" contype="0" conaffinity="0" group="1"/>')
    return (f'<body name="{name}" pos="{x} {y} {BENCH_HEIGHT + RACK_HALF_H}" quat="0.7071068 0 0 0.7071068">'
            + "".join(parts) + "</body>")


def _tube15_xml(colour: str, rgba) -> str:
    """A 15 ml tube with its screw cap on (the cap doesn't come off)."""
    return _fixed_cap_tube(f"tube_{colour}", rgba, "tube15_body", "tube15_cap", 0.1226, CAP_RADIUS,
                           CAP_HEIGHT, TUBE_MASS, CAP_MASS, TUBE_HALF_LEN)


def _fixed_cap_tube(name, rgba, body_mesh, cap_mesh, top, cap_r, cap_t, body_mass, cap_mass, half,
                    capsule=None):
    """A capped tube whose cap doesn't come off. Body frame at mid height.
    capsule=(radius, length): collide as a capsule instead of the mesh's hull."""
    z0 = -half
    r = " ".join(str(v) for v in rgba)
    if capsule:
        cr, cl = capsule
        body = (f'<geom name="{name}_body" type="capsule" fromto="0 0 {z0 + cr} 0 0 {z0 + cl - cr}" size="{cr}" '
                f'rgba="0 0 0 0" group="3" mass="{body_mass}" {GRIP}/>'
                f'<geom type="mesh" mesh="{body_mesh}" pos="0 0 {z0}" material="tube" contype="0" conaffinity="0" '
                f'mass="0" group="1"/>')
    else:
        body = (f'<geom name="{name}_body" type="mesh" mesh="{body_mesh}" pos="0 0 {z0}" material="tube" '
                f'mass="{body_mass}" {GRIP}/>')
    return (
        f'<body name="{name}"><freejoint name="{name}_joint"/>'
        + body +
        f'<geom name="{name}_capvis" type="mesh" mesh="{cap_mesh}" pos="0 0 {z0 + top}" euler="3.14159265 0 0" '
        f'rgba="{r}" contype="0" conaffinity="0" mass="0" group="1"/>'
        f'<geom name="{name}_cap" type="cylinder" size="{cap_r} {cap_t / 2}" pos="0 0 {z0 + top - cap_t / 2}" '
        f'rgba="0 0 0 0" group="3" mass="{cap_mass}" {GRIP}/>'
        f"</body>"
    )


def _extras_xml() -> str:
    """Every other item on the bench. Starting poses are set per task (tasks.py)."""
    # 60-well rack: estimated 45 g (its mesh is a solid block, so the volume method would
    # overstate it).
    name = PLATE_60[0]
    walls = [((0.0985, 0.001, 0.0105), (0, -0.035, 0)), ((0.0985, 0.003, 0.0105), (0, 0.033, 0)),
             ((0.0028, 0.036, 0.0105), (-0.0957, 0, 0)), ((0.001, 0.036, 0.0105), (0.0975, 0, 0))]
    walls += [((0.0025, 0.032, 0.0105), (-0.0792 + 0.0162 * k, -0.002, 0)) for k in range(11)]
    walls += [((0.0947, 0.001, 0.0105), (0.0018, -0.0218 + 0.0132 * k, 0)) for k in range(4)]
    m = 0.045 / len(walls)
    plate = (f'<body name="{name}"><freejoint name="{name}_joint"/>'
             + "".join(_box(s, p, f'mass="{m:.5f}" rgba="0 0 0 0" group="3" {GRIP}') for s, p in walls)
             + '<geom type="mesh" mesh="plate60" rgba="0.2 0.35 0.75 1" contype="0" conaffinity="0" mass="0" group="1"/>'
             + "</body>")
    # The 1.5 ml tube's mesh hull is 11.4 mm wide (it includes the lip under the thread),
    # wider than the 11.2 mm wells; it collides as a 10.5 mm capsule instead (AutoBio's own
    # body radius; real racks for these tubes have ~10.8 mm holes, per Bel-Art's catalogue).
    micro = _fixed_cap_tube("microtube", (0.95, 0.75, 0.1, 1), "micro_body", "micro_cap",
                            0.04455, 0.0062, 0.0086, 0.00097, 0.00028, 0.0224, capsule=(0.00525, 0.0426))
    falcon = _fixed_cap_tube(FALCON_50, (0.95, 0.45, 0.1, 1), "tube50_body", "tube50_cap",
                             0.11965, 0.0175, 0.0123, 0.0086, 0.0041, 0.0598)
    # 100 mm petri dishes, polystyrene (23 g each with lid). AutoBio's proxy: base disc + 16 wall boxes.
    dishes = ""
    for dname in DISHES:
        ring = "".join(
            _box((0.00868, 0.00098, 0.009),
                 (0.04266 * np.sin(k * np.pi / 8), 0.04266 * np.cos(k * np.pi / 8), 0.011),
                 f'euler="0 0 {-k * np.pi / 8:.5f}" mass="0.0009" rgba="0 0 0 0" group="3" class="polystyrene"')
            for k in range(16))
        dishes += (f'<body name="{dname}"><freejoint name="{dname}_joint"/>'
                   f'<geom type="cylinder" size="0.0445 0.001" pos="0 0 0.001" mass="0.0086" rgba="0 0 0 0" group="3" class="polystyrene"/>'
                   + ring
                   + '<geom type="mesh" mesh="dish" rgba="0.92 0.95 0.97 0.45" contype="0" conaffinity="0" mass="0" group="1"/>'
                   + "</body>")
    # Single-channel pipette (AutoBio's), rigid: its plunger and ejector don't move here.
    # Estimated 100 g. Body frame at the tip end, z along the pipette.
    pm = 0.100 / len(_PIPETTE_COL)
    pipette = (f'<body name="pipette"><freejoint name="pipette_joint"/>'
               + "".join(f'<geom type="mesh" mesh="pip_{n}" rgba="0 0 0 0" group="3" mass="{pm:.4f}" {GRIP}/>'
                         for n in _PIPETTE_COL)
               + "".join(f'<geom type="mesh" mesh="pip_{n}" material="{"pip_button" if "pusher" in n or "knob" in n else "pip_plastic"}" '
                         f'contype="0" conaffinity="0" mass="0" group="1"/>' for n in _PIPETTE_VIS)
               + "</body>")
    # Pipette stand (AutoBio's), fixed to the bench, beam along x.
    sx, sy = PIPETTE_STAND
    stand = (f'<body name="pipette_stand" pos="{sx} {sy} {BENCH_HEIGHT}">'
             + "".join(f'<geom type="mesh" mesh="stand_{n}" rgba="0 0 0 0" group="3" {GRIP}/>'
                       for n in ("beam_collision_0", "leg1_collision_0", "leg2_collision_0"))
             + "".join(f'<geom type="mesh" mesh="stand_{n}" material="rack" contype="0" conaffinity="0" group="1"/>'
                       for n in ("beam_visual", "legs_visual"))
             + "</body>")
    return plate + micro + falcon + dishes + pipette + stand


def _look_at_axes(pos, target, up=(0, 0, 1)):
    """xyaxes for a MuJoCo camera at pos looking at target."""
    pos, target, up = map(np.asarray, (pos, target, up))
    f = target - pos
    f = f / np.linalg.norm(f)
    x = np.cross(f, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0]) if abs(f[0]) < 0.9 else np.array([0, 1.0, 0])
        x = np.cross(f, np.cross(x, f))
    x = x / np.linalg.norm(x)
    y = np.cross(x, f)
    return " ".join(f"{v:.5f}" for v in (*x, *y))


def _world_xml(mount_quat: str) -> str:
    bh = BENCH_HEIGHT
    racks = "".join(_rack_xml(n, *p) for n, p in RACKS.items())
    tubes = "".join(_tube15_xml(c, rgba) for c, rgba in TUBE_COLOURS) + _extras_xml()
    over_pos = (0.75, 0.0, bh + 1.0)
    side_pos = (1.35, -0.95, bh + 0.75)
    return f"""
<mujoco model="wetlab_bench">
  <compiler angle="radian" autolimits="true"/>
  <option {_xml_attrs(OPTION)}><flag {_xml_attrs(FLAGS)}/></option>
  {_defaults_xml()}
  <visual>
    <global offwidth="1280" offheight="960"/>
    <headlight ambient="0.2 0.2 0.2" diffuse="0.25 0.25 0.25" specular="0.05 0.05 0.05"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.55 0.57 0.6" rgb2="0.5 0.52 0.55" width="300" height="300"/>
    <material name="floor" texture="floor" texrepeat="8 8" reflectance="0.05"/>
    <material name="benchtop" rgba="0.72 0.74 0.73 1"/>
    <material name="steel" rgba="0.6 0.62 0.65 1" specular="0.6"/>
    <material name="rack" rgba="0.95 0.95 0.97 1"/>
    <material name="tube" rgba="0.88 0.92 0.95 0.55" specular="0.8"/>
    <material name="pip_plastic" rgba="0.85 0.85 0.85 1"/>
    <material name="pip_button" rgba="0.5 0.7 0.9 1"/>
    {MESHES}
  </asset>
  <worldbody>
    <light pos="0.4 0.3 3" dir="0 -0.1 -1" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1" castshadow="true"/>
    <light pos="-1 -1 2.5" dir="0.4 0.4 -1" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" class="bench"/>
    <body name="bench" pos="0.35 0 0" childclass="bench">
      <geom name="benchtop" type="box" size="0.55 0.6 0.02" pos="0 0 {bh-0.02}" material="benchtop"/>
      <geom type="box" size="0.03 0.03 {(bh-0.04)/2}" pos="0.5 0.55 {(bh-0.04)/2}" material="steel"/>
      <geom type="box" size="0.03 0.03 {(bh-0.04)/2}" pos="0.5 -0.55 {(bh-0.04)/2}" material="steel"/>
      <geom type="box" size="0.03 0.03 {(bh-0.04)/2}" pos="-0.5 0.55 {(bh-0.04)/2}" material="steel"/>
      <geom type="box" size="0.03 0.03 {(bh-0.04)/2}" pos="-0.5 -0.55 {(bh-0.04)/2}" material="steel"/>
    </body>
    <site name="robot_mount" pos="{ROBOT_BASE[0]} {ROBOT_BASE[1]} {ROBOT_BASE[2]}" quat="{mount_quat}"/>
    <camera name="overhead" pos="{over_pos[0]} {over_pos[1]} {over_pos[2]}"
            xyaxes="{_look_at_axes(over_pos, (0.42, 0.0, bh), up=(-1, 0, 0))}" fovy="50"/>
    <camera name="side" pos="{side_pos[0]} {side_pos[1]} {side_pos[2]}"
            xyaxes="{_look_at_axes(side_pos, (0.3, 0.0, bh + 0.15))}" fovy="45"/>
    {racks}
    {tubes}
  </worldbody>
</mujoco>
"""


# Everything that differs between the two robots. Joint, actuator, site and camera names
# are as they appear in the compiled model.
# The PiPER's starting pose: gripper pointing straight down 25 cm ahead of the base, 10 cm above
# the table, fingers closing along y (solved once on the model). Its wrist bends 70 degrees
# at most, so straight down it reaches no higher than about 12 cm above its base.
PIPER_READY = np.array([0.0, 1.5313, -0.963, 0.0, 1.0898, 0.0])
# The big arms' starting poses: the vacuum tool pointing straight down in front of the base
# (solved once on each model; tests/test_strong_arms.py checks them).
N220_READY = np.array([0.0, 0.0, -1.5708, 0.0, 1.5708, 0.0])
CRX30_READY = np.array([0.207, 0.2644, 0.8316, 0.0, -2.138, -0.207])


ROBOTS = {
    "franka": {
        "name": "Franka Emika Panda", "gripper": "Franka Hand",
        "arm_joints": [f"joint{i}" for i in range(1, 8)],
        "arm_actuators": [f"actuator{i}" for i in range(1, 8)],
        "home_q": np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, 0.7854]),
        # gripper pointing down over the bench, fingers closing along y
        "ready_q": np.array([0.0, -0.5, 0.0, -2.3, 0.0, 1.8, 0.7854]),
        "tcp_site": "tcp", "ft_site": "ft_site", "ft_body": "hand", "base_body": "link0",
        "grip_actuator": "actuator8", "grip_joint": "finger_joint1",
        "grip_open": 0.04,           # finger joint travel (m) when fully open
        "grip_ctrl_open": 255.0,     # actuator command for fully open (0 is closed)
        "max_opening_mm": 80,
        "cameras": {"overhead": "overhead", "wrist": "wrist", "side": "side"},
        "mount_quat": "1 0 0 0",
        # Limits from Franka's own documents (agent/datasheets/SOURCES.md):
        # joint and Cartesian limits from the FCI "Limits for Franka Emika Robot (FER)" table,
        # sensing and force ranges from the datasheet (product manual p. 34), gripper from the
        # Franka Hand manual (section 5.1).
        "joint_vmax": np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]),   # rad/s
        "joint_amax": np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0]),        # rad/s^2
        "cart_vmax": 1.7, "rot_vmax": 2.5,          # m/s, rad/s
        "ft_noise": (0.035, 0.005),                 # force (N), torque (Nm) noise RMS
        "ft_bias": (0.8, 0.15),                     # relative force (N) / torque (Nm) accuracy
        # Stop when the external wrench leaves the datasheet's nominal force/torque range.
        "reflex_force": (np.array([-125.0, -100.0, -50.0]), np.array([95.0, 100.0, 150.0])),   # N
        "reflex_torque": (np.full(3, -10.0), np.full(3, 10.0)),                                # Nm
        "grip_speed_mm_s": 50.0,                    # per finger
        "grip_force_n": (30.0, 70.0),               # continuous grasping force range
        "grip_stroke_mm": 80.0,
    },
    "ur5e": {
        "name": "Universal Robots UR5e", "gripper": "Robotiq 2F-85",
        "arm_joints": ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                       "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
        "arm_actuators": ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"],
        "home_q": np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]),
        "ready_q": np.array([0.0, -1.2, 1.6, -1.97, -1.5708, 0.0]),
        "tcp_site": "gripper/pinch", "ft_site": "gripper/ft_site", "ft_body": "gripper/base_mount",
        "base_body": "base",
        "grip_actuator": "gripper/fingers_actuator", "grip_joint": "gripper/right_driver_joint",
        "grip_open": 0.0, "grip_closed": 0.8,   # driver joint (rad)
        "grip_ctrl_open": 0.0,
        "max_opening_mm": 85,
        "cameras": {"overhead": "overhead", "wrist": "gripper/wrist", "side": "side"},
        "mount_quat": "0 0 0 1",
        "joint_vmax": np.full(6, 3.14), "joint_amax": np.full(6, 40.0),
        "cart_vmax": 1.0, "rot_vmax": 1.0,
        "ft_noise": (0.3, 0.02), "ft_bias": (0.0, 0.0),
        "reflex_force": (np.full(3, -1e9), np.full(3, 1e9)), "reflex_force_norm": 140.0,
        "reflex_torque": (np.full(3, -1e9), np.full(3, 1e9)),
    },
    # ALOHA 2: two Trossen ViperX 300 S arms facing each other across a table, one AI driving
    # both. DeepMind's Menagerie model (assets/aloha), unchanged. Each arm is a robot of its own
    # ("left", "right": ALOHA_SIDE below) with its own base frame; this entry is the pair.
    "aloha": {
        "name": "ALOHA 2 (two ViperX 300 S arms)", "gripper": "ALOHA 2 parallel gripper (x2)",
        "sides": ("left", "right"),
        # Menagerie's frame has the arms along x, the operator at -y; the station's robot faces +x.
        "mount_quat": "0.70710678 0 0 -0.70710678",
        # The four RealSense D405s of the real rig (ALOHA 2 packing list).
        "cameras": {"overhead": "overhead", "low": "low",
                    "left_wrist": "wrist_cam_left", "right_wrist": "wrist_cam_right",
                    "side": "side"},      # the station's audience camera (people only)
    },
    # Franka Robotics' FR3 Duo with its vision & manipulation kit: two FR3 arms on the Duo mount,
    # a Robotiq 2F-85 and a RealSense D405 on each wrist, a ZED Mini on the head. Converted from
    # Franka's SimReady USD (playground/tools/convert_fr3_duo.py; assets/franka_fr3_duo). Each arm
    # is a robot of its own (fr3_duo_side below); this entry is the pair.
    "fr3_duo": {
        "name": "Franka FR3 Duo (two FR3 arms)", "gripper": "Robotiq 2F-85 (x2)",
        "sides": ("left", "right"),
        "mount_quat": "1 0 0 0",       # the kit's +x is forward, as the station's robot faces
        # The kit's three cameras: the ZED Mini on the head (its left eye) and the two wrist D405s.
        "cameras": {"head": "head", "left_wrist": "wrist_cam_left", "right_wrist": "wrist_cam_right",
                    "side": "side"},      # the station's audience camera (people only)
    },
    # Unitree's G1 humanoid (29 joints: legs, waist, two 7-joint arms) with two Dex3-1 three-finger
    # hands, DeepMind's Menagerie model (assets/unitree_g1), unchanged. It stands on its own feet:
    # NVIDIA's GEAR-SONIC whole-body controller (wetlabsim/sonic.py) drives the legs and waist,
    # and the arms too in the movements that use them. Each arm with its hand is a robot of its own
    # (g1_side below); this entry is the whole robot.
    "g1": {
        "name": "Unitree G1 humanoid", "gripper": "Dex3-1 three-finger hand (x2)",
        "sides": ("left", "right"), "humanoid": True,
        "mount_quat": "1 0 0 0",       # the model's +x is forward, as the station's robot faces
        # The head's RealSense D435i and a camera on each wrist (LeRobot's G1 simulation).
        "cameras": {"head": "head", "left_wrist": "wrist_cam_left", "right_wrist": "wrist_cam_right",
                    "side": "side"},      # the station's audience camera (people only)
    },
    # AgileX Robotics' PiPER: a light 6-joint arm (626 mm reach, 1.5 kg payload) with AgileX's
    # two-finger gripper, the arm the WetRobo paper's lab kit uses. DeepMind's Menagerie model
    # (assets/agilex_piper), unchanged. Limits from AgileX's PiPER user manual, section 1.2
    # (agent/piper/datasheets/SOURCES.md).
    "piper": {
        "name": "AgileX PiPER", "gripper": "AgileX two-finger gripper",
        "arm_joints": [f"joint{i}" for i in range(1, 7)],
        "arm_actuators": [f"joint{i}" for i in range(1, 7)],
        "home_q": np.array([0.0, 1.57, -1.3485, 0.0, 0.0, 0.0]),       # Menagerie's home keyframe
        "ready_q": PIPER_READY,
        "tcp_site": "tcp", "base_body": "base_link",
        "ft_site": None,      # the PiPER has no wrist force/torque sensor
        "grip_actuator": "gripper", "grip_joint": "joint7",
        # Finger travel from the middle (m): Menagerie's range, 0 closed to 35 mm open.
        "grip_open": 0.035, "grip_closed": 0.0, "grip_ctrl_range": (0.035, 0.0),
        "grip_force_at": "actuator",       # the force setting scales the gripper motor's limit
        "grip_ctrl_open": 0.0,
        "max_opening_mm": 70,
        "cameras": {"overhead": "overhead", "wrist": "wrist", "side": "side"},
        "mount_quat": "1 0 0 0",
        "joint_vmax": np.radians([180.0, 195.0, 180.0, 225.0, 225.0, 225.0]),   # manual: max joint speed
        "joint_amax": np.full(6, 10.0),            # not published; ours
        "cart_vmax": 0.5, "rot_vmax": 3.0,         # not published; ours
    },
    # Comau's N-220-2.7: a 220 kg, 2.7 m floor-standing industrial arm. Comau's own SimReady
    # package (Hugging Face Comau/N220-27), converted by playground/tools/convert_simready_arm.py.
    # Strokes and speeds are the package's, the same as Comau's data sheet
    # (agent/n220/datasheets/SOURCES.md). It carries a vacuum lifting frame (ours).
    "n220": {
        "name": "Comau N-220-2.7", "gripper": "Vacuum lifting frame, 6 cups",
        "arm_joints": [f"joint{i}" for i in range(1, 7)],
        "arm_actuators": [f"joint{i}" for i in range(1, 7)],
        "home_q": np.array([0.0, 0.0, -1.5708, 0.0, 0.0, 0.0]),      # the package's own start pose
        "ready_q": N220_READY,
        "tcp_site": "tcp", "base_body": "base",
        "ft_site": None,                   # no wrist force/torque sensor
        "suction": True, "grip_actuator": "vacuum", "tool_body": "tool",
        "grip_ctrl_range": (0.0, 1.0),     # the vacuum actuator's own units: off .. full vacuum
        "max_opening_mm": 0,
        "cameras": {"overhead": "overhead", "wrist": "wrist", "side": "side"},
        "mount_quat": "1 0 0 0", "floor": True,
        "joint_vmax": np.radians([120.0, 100.0, 110.0, 140.0, 140.0, 210.0]),    # data sheet
        "joint_amax": np.full(6, 6.0),             # not published; ours
        "cart_vmax": 2.0, "rot_vmax": 2.0,         # not published; ours
    },
    # FANUC's CRX-30iA: a 30 kg, 1756 mm collaborative arm, standing on the floor. FANUC's own
    # SimReady package (Hugging Face FANUC-CORPORATION/SimReady-Assets), converted the same way.
    # Joint speeds are the package's; the 1000 mm/s is the data sheet's collaborative mode
    # (agent/crx30ia/datasheets/SOURCES.md). It carries a four-cup vacuum gripper (ours).
    "crx30ia": {
        "name": "FANUC CRX-30iA", "gripper": "Vacuum gripper, 4 cups",
        "arm_joints": [f"joint{i}" for i in range(1, 7)],
        "arm_actuators": [f"joint{i}" for i in range(1, 7)],
        "home_q": np.zeros(6),
        "ready_q": CRX30_READY,
        "tcp_site": "tcp", "base_body": "base",
        "ft_site": None,
        "suction": True, "grip_actuator": "vacuum", "tool_body": "tool",
        "grip_ctrl_range": (0.0, 1.0),
        "max_opening_mm": 0,
        "cameras": {"overhead": "overhead", "wrist": "wrist", "side": "side"},
        "mount_quat": "1 0 0 0", "floor": True,
        "joint_vmax": np.radians([80.0, 80.0, 120.0, 180.0, 180.0, 180.0]),      # the package's
        "joint_amax": np.full(6, 8.0),             # not published; ours
        "cart_vmax": 1.0, "rot_vmax": 2.0,         # data sheet: collaborative mode 1000 mm/s
    },
    # Rainbow Robotics' RB-Y1 (model A): a wheeled humanoid. Two 7-joint arms with the standard
    # two-finger gripper on a 6-joint torso, a 2-joint pan-tilt head, on a two-wheeled base.
    # DeepMind's Menagerie model (assets/rainbow_robotics_rby1), unchanged file. Nothing balances
    # it: the AI drives every joint group itself (wheels, torso, head, each arm), as Rainbow's SDK
    # does. Each arm is a robot of its own (rby1_side below); this entry is the whole robot.
    "rby1": {
        "name": "Rainbow Robotics RB-Y1", "gripper": "RB-Y1 standard gripper (x2)",
        "sides": ("left", "right"), "mobile": True,
        "mount_quat": "1 0 0 0",       # the model's +x is forward, as the station's robot faces
        # A camera on the head's pan-tilt mount and one on each wrist (the three cameras of
        # Rainbow's own RB-Y1 datasets: cam_high, cam_left_wrist, cam_right_wrist).
        "cameras": {"head": "head", "left_wrist": "wrist_cam_left", "right_wrist": "wrist_cam_right",
                    "side": "side"},      # the station's audience camera (people only)
    },
    # AgiBot's G2: a wheeled humanoid. Two 7-joint arms with AgiBot's OmniPicker gripper on a
    # 5-joint body (ankle, knee, waist) with a 3-joint neck, on a chassis of four steered wheels
    # (it drives in any direction and turns on the spot). From AgiBot's SimReady package
    # (assets/agibot_g2). As the RB-Y1: the AI drives every joint group itself.
    "g2": {
        "name": "AgiBot G2", "gripper": "AgiBot OmniPicker (x2)",
        "sides": ("left", "right"), "mobile": True,
        "stand_gap": 0.42,             # the chassis reaches 0.38 m forward of the base's origin
        "mount_quat": "1 0 0 0",       # the package's +x is forward
        # AgiBot's head RGB-D camera and the RGB-D camera on each wrist.
        "cameras": {"head": "head", "left_wrist": "wrist_cam_left", "right_wrist": "wrist_cam_right",
                    "side": "side"},
    },
    # DEEP Robotics' robot dogs, from their SimReady packages on NVIDIA SimReady Central with
    # their maker's MJCF (playground/tools/convert_simready_dog.py; assets/deep_robotics_*).
    # No arms: the AI walks them with DEEP Robotics' own walking controller (wetlabsim/dog.py),
    # giving a velocity (forward, sideways, turning) as the dogs' remote and SDK do, and sees
    # with the dog's own cameras. Lite3: a 12 kg four-legged dog with a depth camera in its nose.
    "lite3": {
        "name": "DEEP Robotics Lite3", "gripper": "none (a walking robot)", "legged": True,
        "mount_quat": "1 0 0 0",       # the model's +x is forward, as the station's robot faces
        "cameras": {"front": "front", "side": "side"},   # side: the station's audience camera
    },
    # Lynx M20: a 35 kg dog with a wheel on each foot (it drives on them and walks with them),
    # a wide-angle camera at each end.
    "m20": {
        "name": "DEEP Robotics Lynx M20", "gripper": "none (a walking robot)", "legged": True,
        "mount_quat": "1 0 0 0",
        "cameras": {"front": "front", "rear": "rear", "side": "side"},
    },
}
# The single arms from MuJoCo Menagerie (wetlabsim/menagerie_arms.py), each on its table.
from . import menagerie_arms as _MA  # noqa: E402
ROBOTS.update({r: _MA.profile(r) for r in _MA.ARMS})
DEFAULT_ROBOT = "franka"
# The robots the robot cell (and LIBERO, Wet Lab) can stand at its bench; the ALOHA is for the
# playground's stations.
CELL_ROBOTS = ("franka", "ur5e")

# The DYNAMIXEL servos' no-load speeds at 12 V (ROBOTIS e-manual): XM540-W270 30 rpm for the
# waist, shoulder, elbow, forearm roll and wrist angle; XM430-W350 46 rpm for the wrist rotate
# (Trossen's ViperX 300 6DOF page lists which servo drives which joint).
_VX300S_VMAX = np.array([30, 30, 30, 30, 30, 46]) * 2 * np.pi / 60


def aloha_side(side: str) -> dict:
    """One arm of an ALOHA: a ViperX 300 S with the ALOHA 2 gripper, as a robot of its own."""
    n = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
    return {
        "name": f"ALOHA 2 {side} arm (ViperX 300 S)", "gripper": "ALOHA 2 parallel gripper", "side": side,
        "arm_joints": [f"{side}/{j}" for j in n], "arm_actuators": [f"{side}/{j}" for j in n],
        "home_q": np.zeros(6),
        "ready_q": np.array([0.0, -0.96, 1.16, 0.0, -0.3, 0.0]),     # Menagerie's neutral pose
        "tcp_site": f"{side}/gripper", "base_body": f"{side}/base_link",
        "ft_site": None,      # the ViperX has no wrist force/torque sensor
        "grip_actuator": f"{side}/gripper", "grip_joint": f"{side}/left_finger",
        # Finger travel on the rail (m from centre): Menagerie's control range, measured on the
        # real gripper fully open and fully closed.
        "grip_open": 0.037, "grip_closed": 0.002, "grip_ctrl_range": (0.037, 0.002),
        # The fingers meet at 7.8 mm from centre (the model's finger shapes), short of the control
        # range's end: a close with nothing between them stops there.
        "grip_meet": 0.0078,
        "grip_ctrl_open": 0.0,
        "max_opening_mm": 74,
        "cameras": {"overhead": "overhead", "low": "low", "wrist": f"wrist_cam_{side}"},
        "joint_vmax": _VX300S_VMAX, "joint_amax": np.full(6, 10.0),
        "cart_vmax": 0.5, "rot_vmax": 3.0,
    }


# FR3 limits from Franka's FCI documentation, "Limits for Franka Research 3 (FR3)" (agent/fr3_duo/
# datasheets): joint velocity and acceleration, Cartesian translation and rotation speed.
_FR3_VMAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
_FR3_AMAX = np.full(7, 10.0)
# The kit's own starting pose (its USD joint states: Franka's usual "ready" pose) and ours: both
# grippers pointing down, 45 cm in front of the mount and 20 cm either side of the middle, 25 cm
# above the table (solved once on the model; the arms are mounted tilted, so the two aren't mirror
# images joint by joint).
FR3_DUO_HOME = np.array([0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854])
FR3_DUO_READY = {"left": np.array([1.289, -0.025, -1.136, -0.519, 0.317, 0.934, -1.3]),
                 "right": np.array([-1.289, -0.026, 1.136, -0.52, -0.315, 0.935, -0.272])}
# Franka's FR3 Duo installation guide: the kit's origin 200 mm above the work surface (its reference
# kinematics are laid out for that). The mount's underside is 31 mm below the origin.
FR3_DUO_ORIGIN_HEIGHT = 0.20
FR3_DUO_MOUNT_BOTTOM = 0.031


def fr3_duo_side(side: str) -> dict:
    """One arm of an FR3 Duo: an FR3 with a Robotiq 2F-85, as a robot of its own."""
    return {
        "name": f"FR3 Duo {side} arm (Franka FR3)", "gripper": "Robotiq 2F-85", "side": side,
        "arm_joints": [f"{side}/joint{i}" for i in range(1, 8)],
        "arm_actuators": [f"{side}/joint{i}" for i in range(1, 8)],
        "home_q": FR3_DUO_HOME.copy(), "ready_q": FR3_DUO_READY[side].copy(),
        "tcp_site": f"{side}/gripper/pinch",
        # The FR3 estimates the external wrench at its flange from its seven link-side torque
        # sensors; the load bolted on (adapter, wrist camera, gripper) is the hand's subtree.
        "ft_site": f"{side}/flange", "ft_body": f"{side}/hand", "base_body": f"{side}/link0",
        # Poses in the Duo's origin frame (Franka's reference for the kit), not the tilted arm's.
        "frame_body": "base",
        "sensors": (f"{side}/ft_force", f"{side}/ft_torque"),
        "grip_actuator": f"{side}/gripper/fingers_actuator", "grip_joint": f"{side}/gripper/right_driver_joint",
        "grip_open": 0.0, "grip_closed": 0.8,   # driver joint (rad), as on the UR5e's 2F-85
        "grip_ctrl_open": 0.0,
        "max_opening_mm": 85,
        "cameras": {"head": "head", "wrist": f"wrist_cam_{side}"},
        "joint_vmax": _FR3_VMAX, "joint_amax": _FR3_AMAX,
        "cart_vmax": 3.0, "rot_vmax": 2.5,
        # Franka publishes no noise or accuracy figure for the FR3's wrench estimate, and its
        # collision thresholds are the user's to set: none are invented here (zero noise and bias,
        # no Cartesian reflex). A blocked arm still stops on its joint tracking error.
        "ft_noise": (0.0, 0.0), "ft_bias": (0.0, 0.0),
        "reflex_force": (np.full(3, -1e9), np.full(3, 1e9)),
        "reflex_torque": (np.full(3, -1e9), np.full(3, 1e9)),
    }


# ---------------------------------------------------------------- Unitree G1
# Joint order of the G1's 29 body motors (Unitree's own order, the order of its low-level
# commands): left leg, right leg, waist, left arm, right arm.
G1_LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
G1_ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
G1_BODY = ([f"left_{j}_joint" for j in G1_LEG] + [f"right_{j}_joint" for j in G1_LEG]
           + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
           + [f"left_{j}_joint" for j in G1_ARM] + [f"right_{j}_joint" for j in G1_ARM])
# Dex3-1 hand joints, in Unitree's order: thumb 0-2, middle 0-1, index 0-1.
G1_HAND = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
# Position gains (kp in Nm/rad, kd in Nm s/rad). Legs and waist: SONIC's own motor gains
# (NVIDIA's deploy, policy_parameters.hpp: each motor's armature at 10 Hz, damping ratio 2; see
# wetlabsim/sonic.py). Arms: LeRobot's G1 arm gains (lerobot/robots/unitree_g1/g1_embodiments.py),
# with gravity compensation through each arm motor's torque input, as LeRobot runs the arms.
G1_GAINS = {"shoulder_pitch": (50, 3), "shoulder_roll": (50, 3), "shoulder_yaw": (80, 3), "elbow": (80, 3),
            "wrist_roll": (40, 1.5), "wrist_pitch": (40, 1.5), "wrist_yaw": (40, 1.5)}
# Joint speed limits from Unitree's G1 URDF (g1_29dof_with_hand: <limit velocity>, rad/s).
G1_ARM_VMAX = np.array([37, 37, 37, 37, 37, 22, 22], float)
G1_HAND_VMAX = np.array([6.857, 12, 12, 12, 12, 12, 12], float)
# The arms' ready pose: upper arms a little back and forearms raised in front of the chest, the
# hands above either station table's top, palms facing in. (The legs start in SONIC's own
# standing pose, sonic.DEFAULT_ANGLES.)
G1_READY = {"left": np.array([0.2, 0.3, 0.0, -1.0, 0.0, 0.0, 0.0]),
            "right": np.array([0.2, -0.3, 0.0, -1.0, 0.0, 0.0, 0.0])}
G1_STANDING_HEIGHT = 0.787   # the pelvis height once it stands balancing (measured, m)
G1_PELVIS_HEIGHT = 0.79      # where the pelvis starts, standing (m): the feet just above the floor
G1_SETTLE = 0.037            # how far forward it steps as SONIC starts balancing it (measured, m)
# Unitree's G1 URDF: the head's RealSense D435i (d435_link) and Livox MID-360 lidar (mid360_link),
# on the torso. Camera vertical field of view: the D435i's depth stream, 58 degrees (Intel's
# datasheet: 87 x 58), as for the D405s.
G1_D435 = ([0.0576235, 0.01753, 0.42987], 0.8307767239493009)
# The Mid-360 lidar: Unitree's mid360_link (position, pitch), mounted inverted (Unitree's G1 lidar
# service docs), so its -7..52 degree field of view looks 7 degrees up to 52 degrees down.
G1_MID360 = ([0.0002835, 0.00003, 0.41618], 0.04014257279586953)
# LeRobot's G1 simulation (lerobot/unitree-g1-mujoco, g1_29dof_with_hand_cameras.xml): a camera on
# each wrist (wrist_yaw_link), 95 degrees vertical field of view.
G1_WRIST_CAM = ([0.0915, 0, 0.075], [0, -1, 0, 0.660627894892, 0, 0.750713516923], 95.0)
# Dex3-1 pressure sensors (Unitree's Dex3-1 page): 9 arrays per hand, 33 sensors: 3 on the palm
# (2 x 2 each), one on each finger pad (2 x 2), one on each fingertip (3 x 1); 10 g to 2500 g.
G1_TOUCH_RANGE_N = (0.098, 24.5)
# Each finger link's collision mesh, measured on Menagerie's left hand: centre and half-size of its
# box in the link frame, 4 mm bigger all round (contacts sit on the surface). The right hand mirrors it.
G1_TOUCH_BOXES = {
    "hand_thumb_2_link": ((-0.0001, -0.0225, -0.0001), (0.0128, 0.0335, 0.017)),
    "hand_index_0_link": ((0.0239, -0.001, 0.0001), (0.0349, 0.0176, 0.0169)),
    "hand_index_1_link": ((0.0225, 0.0001, 0.0001), (0.0335, 0.0128, 0.017)),
    "hand_middle_0_link": ((0.0239, -0.001, 0.0001), (0.0349, 0.0176, 0.0169)),
    "hand_middle_1_link": ((0.0225, 0.0001, 0.0001), (0.0335, 0.0128, 0.017)),
}


def g1_hand_open(side: str) -> np.ndarray:
    """The Dex3-1 opened flat: every joint at zero (thumb 1 a little back for clearance)."""
    return np.zeros(7)


def g1_hand_closed(side: str) -> np.ndarray:
    """The Dex3-1 closed into a fist: the two fingers at the end of their travel (Menagerie's
    joint ranges, as on Unitree's Dex3-1 page), the thumb folded over them as far as it goes
    without pressing into them (measured on the model: thumb 1 at 0.6 rad, thumb 2 at 1.0 rad).
    The right hand is the left one mirrored."""
    s = 1.0 if side == "left" else -1.0
    # thumb 0 (rotation), thumb 1, thumb 2, middle 0, middle 1, index 0, index 1
    return np.array([0.0, s * 0.6, s * 1.0, -s * 1.5708, -s * 1.74533, -s * 1.5708, -s * 1.74533])


def g1_side(side: str) -> dict:
    """One arm of a G1 with its Dex3-1 hand, as a robot of its own."""
    return {
        "name": f"Unitree G1 {side} arm", "gripper": "Dex3-1 three-finger hand", "side": side,
        "arm_joints": [f"{side}_{j}_joint" for j in G1_ARM],
        "arm_actuators": [f"{side}_{j}_joint" for j in G1_ARM],
        "hand_joints": [f"{side}_hand_{j}_joint" for j in G1_HAND],
        "hand_actuators": [f"{side}_hand_{j}_joint" for j in G1_HAND],
        "home_q": np.zeros(7), "ready_q": G1_READY[side].copy(),
        "tcp_site": f"{side}_hand_tcp", "base_body": f"{side}_shoulder_pitch_link",
        "frame_body": "pelvis",       # poses in the pelvis frame, as LeRobot's G1 arm kinematics
        "ft_site": None,              # no wrist force/torque sensor
        "grip_actuator": f"{side}_hand_index_0_joint", "grip_joint": f"{side}_hand_index_0_joint",
        "grip_open": 0.0, "grip_closed": -1.5708 if side == "left" else 1.5708,
        "grip_ctrl_open": 0.0,
        "max_opening_mm": 120,
        "cameras": {"head": "head", "wrist": f"wrist_cam_{side}"},
        "joint_vmax": G1_ARM_VMAX, "joint_amax": np.full(7, 20.0),
        "cart_vmax": 1.0, "rot_vmax": 3.0,
    }


def _g1(world, mount_site="robot_mount", prefix=""):
    """DeepMind Menagerie's Unitree G1 with Dex3-1 hands (assets/unitree_g1, unchanged file),
    standing on the floor at the mount. Set here, with MuJoCo's own features: LeRobot's position
    gains on the 29 body joints, a feed-forward torque input on each arm joint (the G1's motors
    take position, gains and a torque; it carries the arm's gravity compensation), the head's
    camera and lidar position and the wrist cameras, the pelvis IMU, and the hands' pressure pads."""
    g1 = mujoco.MjSpec.from_file(str(ASSETS / "unitree_g1" / "g1_with_hands.xml"))
    for k in list(g1.keys):          # Menagerie's keyframe: our controller sets the start pose
        g1.delete(k)
    from . import sonic as SO
    for a in g1.actuators:
        key = a.target.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
        if a.target in G1_BODY[:15]:
            i = G1_BODY.index(a.target)
            kp, kd = SO.KP[i], SO.KD[i]
        elif key in G1_GAINS:
            kp, kd = G1_GAINS[key]
        else:
            continue
        a.gainprm[0] = kp
        a.biasprm[0], a.biasprm[1], a.biasprm[2] = 0.0, -kp, -kd
    for side in ("left", "right"):
        for j in G1_ARM:
            jn = f"{side}_{j}_joint"
            act = g1.actuator(jn)
            # The motor's torque limit applies to everything it puts out, position loop and torque
            # input together (the joint's actuatorfrcrange, MuJoCo's per-joint actuator force limit).
            jnt = g1.joint(jn)
            jnt.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
            jnt.actfrcrange = list(act.forcerange)
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE
            g1.add_actuator(name=f"{jn}_tau", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                            gainprm=[1] + [0] * 9, ctrllimited=mujoco.mjtLimited.mjLIMITED_FALSE)
    for g in g1.geoms:
        if g.contype or g.conaffinity:
            hand = "_hand_" in (g.parent.name or "")
            _set_material(g, "rubber_pad" if hand else "robot")
    torso = g1.body("torso_link")
    pos, pitch = G1_D435
    sp, cp = np.sin(pitch), np.cos(pitch)
    cam = torso.add_camera(name="head", pos=pos, fovy=D405_FOVY)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, -1, 0, sp, 0, cp]          # looking along the d435_link's x, pitched down
    pos, pitch = G1_MID360
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.array([0, 1.0, 0]), pitch)
    flip = np.zeros(4)                                 # mounted upside down in the head (Unitree's
    mujoco.mju_axisAngle2Quat(flip, np.array([1.0, 0, 0]), np.pi)   # G1 lidar docs): it looks down
    mujoco.mju_mulQuat(q, q.copy(), flip)
    torso.add_site(name="lidar", pos=pos, quat=q.tolist(), size=[0.01] * 3, group=5)
    pelvis = g1.body("pelvis")
    imu = g1.site("imu_in_pelvis")
    g1.add_sensor(name="imu_quat", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT,
                  objtype=mujoco.mjtObj.mjOBJ_SITE, objname=imu.name)
    for side in ("left", "right"):
        wrist = g1.body(f"{side}_wrist_yaw_link")
        cpos, xy, fovy = G1_WRIST_CAM
        cam = wrist.add_camera(name=f"wrist_cam_{side}", pos=cpos, fovy=fovy)
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = xy
        # Grasp point: inside the hand, between the thumb and the two fingers.
        # The palm faces the robot's middle (-y on the left hand, +y on the right).
        y = -1.0 if side == "left" else 1.0
        wrist.add_site(name=f"{side}_hand_tcp", pos=[0.125, 0.045 * y, 0.0], size=[0.006] * 3, group=5)
        # The pressure arrays: the palm, and each finger's pad (inner link) and tip (outer link).
        _g1_touch_site(g1, wrist, f"{side}_palm", [0.085, 0.019 * y, 0.0], [0.043, 0.006, 0.044])
        for f, (pad, tip) in {"thumb": ("1", "2"), "index": ("0", "1"), "middle": ("0", "1")}.items():
            for part, n in (("pad", pad), ("tip", tip)):
                b = g1.body(f"{side}_hand_{f}_{n}_link")
                _g1_touch_site(g1, b, f"{side}_{f}_{part}", None, None)
    pelvis.pos = [0, 0, G1_PELVIS_HEIGHT]
    _match_options(g1, world=world)
    site = world.site(mount_site)
    frame = world.worldbody.add_frame(pos=list(site.pos), quat=list(site.quat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.attach(g1, frame=frame, prefix=prefix)


def _g1_touch_site(spec, body, name, pos, size):
    """A pressure array: a touch sensor over a hand link (MuJoCo's touch sensor sums the normal
    force of the contacts inside its site). By default the site is the link's own collision box."""
    if pos is None:
        g = next(g for g in body.geoms if g.contype or g.conaffinity)
        if g.type == mujoco.mjtGeom.mjGEOM_BOX:
            pos, size = list(g.pos), [s + 0.004 for s in g.size]
        else:   # a mesh: its centre and half-size, measured on the compiled mesh (g1_touch_boxes)
            side, part = body.name.split("_", 1)
            (x, y, z), size = G1_TOUCH_BOXES[part]
            pos = [x, y if side == "left" else -y, z if side == "left" else -z]
    body.add_site(name=f"touch_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(size),
                  group=5, rgba=[1, 0.4, 0, 0.3])
    spec.add_sensor(name=f"touch_{name}", type=mujoco.mjtSensor.mjSENS_TOUCH,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"touch_{name}")


# ---------------------------------------------------------------- Rainbow Robotics RB-Y1
# Joint groups, as Rainbow's SDK names them (and Menagerie's model): torso 0-5 (ankle roll,
# ankle pitch, knee, hip pitch, hip roll, hip yaw), each arm 0-6 (shoulder pitch, roll, yaw,
# elbow, wrist yaw 1, wrist pitch, wrist yaw 2), head 0-1 (pan, tilt), and the two wheels.
RBY1_TORSO = [f"torso_{i}" for i in range(6)]
RBY1_HEAD = ["head_0", "head_1"]
RBY1_WHEELS = ["left_wheel", "right_wheel"]
# Rainbow's "Joint Maximum Speed and Angle Range" table (agent/rby1/datasheets): torso 120 deg/s
# (ankle, knee) and 180 deg/s (hip), arms 180 deg/s, wrists 360 deg/s (motor table), head 180 deg/s.
RBY1_TORSO_VMAX = np.deg2rad([120, 120, 120, 180, 180, 180])
RBY1_ARM_VMAX = np.deg2rad([180, 180, 180, 180, 360, 360, 360])
RBY1_HEAD_VMAX = np.deg2rad([180, 180])
# Rainbow publishes no joint acceleration limits; the SDK's examples move with minimum times of
# a few seconds. 10 rad/s^2, as for the FR3.
RBY1_AMAX = 10.0
# The arms' ready pose: Rainbow's SDK examples' (examples/python/31_multi_controls.py,
# [0, -/+5, 0, -120, 0, 70, 0] deg: elbows bent, grippers pointing forward and down) with the
# shoulders raised 10 deg. Those examples also crouch the torso ([0, 45, -90, 45, 0, 0] deg),
# which puts the fingers on a lab bench's top; ours starts upright (the torso's zero pose), the
# grip points 12 cm above the packing table and 27 cm above a lab bench, 15 cm past the edge.
RBY1_TORSO_READY = np.zeros(6)
RBY1_READY = {"right": np.deg2rad([-10.0, -5.0, 0.0, -120.0, 0.0, 70.0, 0.0]),
              "left": np.deg2rad([-10.0, 5.0, 0.0, -120.0, 0.0, 70.0, 0.0])}
RBY1_HEAD_READY = np.zeros(2)
# The base (Rainbow's URDF, models/rby1a): wheels 0.53 m apart, 0.1 m radius (the wheel axles
# 0.1 m above the floor), at most 15.708 rad/s and 3.14 rad/s^2 (the wheel joints' <limit>):
# 1.57 m/s, the datasheet's 1.5 m/s mobile base speed.
RBY1_WHEEL_TRACK = 0.53
RBY1_WHEEL_RADIUS = 0.10
RBY1_WHEEL_VMAX = 15.707963268
RBY1_WHEEL_AMAX = 3.141592
# The wheel motors' velocity loop gain (Nm per rad/s). Menagerie's model leaves MuJoCo's default
# (1), which can't turn the wheels of a 129 kg robot against their own joint damping (5); this one
# holds the commanded speed within a few percent.
RBY1_WHEEL_KV = 200.0
# The passive casters are part of the base's shape in the model (Menagerie's and Rainbow's own):
# they touch the floor with the low friction Rainbow's MuJoCo scene gives the floor
# (rby1-sdk models/rby1a/mujoco/rby1.xml: friction 0.05 0.001 0.05), so they slide as casters roll.
RBY1_CASTER_FRICTION = (0.05, 0.001, 0.05)
# A RealSense D435 on the head's pan-tilt mount (Rainbow's head design used its field of view; the
# docs leave the camera to the user), and a RealSense D405 on each gripper.
RBY1_HEAD_CAM = [0.035, 0.0, 0.02]
# The grippers: two fingers sliding on the wrist's end, 6 mm apart closed and 106 mm open
# (Menagerie's finger joints, 0 to -0.05 m each; Dynamixel XM430-W210 driven, Rainbow's gripper page).
RBY1_TCP_Z = -0.245        # between the fingertips, along the last link's -z (m)
RBY1_FLANGE_Z = -0.1261    # where the gripper bolts on (the wrist force/torque sensor)
RBY1_WRIST_CAM_Y, RBY1_WRIST_CAM_Z = 0.08, -0.13    # the wrist camera, on a bracket off the gripper housing


def rby1_side(side: str) -> dict:
    """One arm of an RB-Y1 with its gripper, as a robot of its own."""
    s = side[0]
    return {
        "name": f"RB-Y1 {side} arm", "gripper": "RB-Y1 standard gripper", "side": side,
        "arm_joints": [f"{side}_arm_{i}" for i in range(7)],
        "arm_actuators": [f"{side}_arm_{i + 1}_act" for i in range(7)],
        "home_q": np.zeros(7), "ready_q": RBY1_READY[side].copy(),
        "tcp_site": f"{side}_tcp", "base_body": f"link_{side}_arm_0",
        # Poses in the mobile base's frame, as Rainbow's SDK gives Cartesian commands ("base").
        "frame_body": "base",
        # The RB-Y1's wrist force/torque sensor (FT_sensor_R/L in Rainbow's URDF), between the
        # wrist and the gripper: the load on it is the last link's subtree.
        "ft_site": f"{side}_ft", "ft_body": f"link_{side}_arm_6",
        "sensors": (f"{side}_ft_force", f"{side}_ft_torque"),
        "grip_actuator": f"{side}_finger_act", "grip_joint": f"gripper_finger_{s}1",
        "grip_open": -0.05, "grip_closed": 0.0, "grip_ctrl_range": (-0.05, 0.0),
        "grip_ctrl_open": 0.0,
        "max_opening_mm": 100,
        "cameras": {"head": "head", "wrist": f"wrist_cam_{side}"},
        "joint_vmax": RBY1_ARM_VMAX, "joint_amax": np.full(7, RBY1_AMAX),
        "cart_vmax": 1.0, "rot_vmax": 2.0,
        # Rainbow publishes no noise or accuracy figure for the sensor and no collision
        # thresholds: none are invented (zero noise and bias, no Cartesian reflex).
        "ft_noise": (0.0, 0.0), "ft_bias": (0.0, 0.0),
        "reflex_force": (np.full(3, -1e9), np.full(3, 1e9)),
        "reflex_torque": (np.full(3, -1e9), np.full(3, 1e9)),
    }


def _look_xyaxes(f, x):
    """MuJoCo camera axes for a camera looking along f with its image x axis along x."""
    f = np.asarray(f, float) / np.linalg.norm(f)
    x = np.asarray(x, float) / np.linalg.norm(x)
    y = np.cross(-f, x)          # MuJoCo cameras look along their -z axis
    return [*x, *y]


def _rby1(world, mount_site="robot_mount", prefix=""):
    """MuJoCo Menagerie's RB-Y1-A (assets/rainbow_robotics_rby1, unchanged file), on the floor at
    the mount. Set here with MuJoCo's own settings: gravity compensation on the upper body (the
    RB-Y1's controller holds its own weight), the wheel motors' velocity gain and limits, the
    casters' floor friction, the gripper's force limit at its joint, the head and wrist cameras,
    the wrist force/torque sensors and the grip point."""
    rb = mujoco.MjSpec.from_file(str(ASSETS / "rainbow_robotics_rby1" / "rby1a_1.2.xml"))
    for k in list(rb.keys):
        rb.delete(k)
    for g in rb.geoms:
        if not (g.contype or g.conaffinity):
            continue
        body = g.parent.name or ""
        if body.startswith("ee_finger"):
            _set_material(g, "rubber_pad")
        elif body.startswith("wheel"):
            _set_material(g, "rubber_pad")          # rubber tyres
        else:
            _set_material(g, "robot")
            if body == "base":                      # the casters (see RBY1_CASTER_FRICTION)
                g.friction = list(RBY1_CASTER_FRICTION)
                g.priority = 2
    for body in rb.bodies:
        if body.name not in ("base", "wheel_l", "wheel_r", "world"):
            body.gravcomp = 1.0
    for a in rb.actuators:
        if a.target in RBY1_WHEELS:
            a.gainprm[0] = RBY1_WHEEL_KV
            a.biasprm[2] = -RBY1_WHEEL_KV
            a.ctrlrange = [-RBY1_WHEEL_VMAX, RBY1_WHEEL_VMAX]
        elif a.target.startswith("gripper_finger"):
            # The gripper's force limit at its joint, so a grip's force can be set (as the ALOHA's).
            j = rb.joint(a.target)
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
            j.actfrcrange = list(a.forcerange)
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE
    head = rb.body("link_head_2")
    cam = head.add_camera(name="head", pos=RBY1_HEAD_CAM, fovy=D405_FOVY)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, -1, 0, 0, 0, 1]            # looking forward (+x), level at head tilt 0
    for side in ("left", "right"):
        link = rb.body(f"link_{side}_arm_6")
        link.add_site(name=f"{side}_tcp", pos=[0, 0, RBY1_TCP_Z], size=[0.006] * 3, group=5)
        link.add_site(name=f"{side}_ft", pos=[0, 0, RBY1_FLANGE_Z], size=[0.006] * 3, group=5)
        # A D405 on the gripper housing's outer face, looking along the fingers past the grip point.
        cpos = np.array([0.0, RBY1_WRIST_CAM_Y if side == "left" else -RBY1_WRIST_CAM_Y, RBY1_WRIST_CAM_Z])
        cam = link.add_camera(name=f"wrist_cam_{side}", pos=cpos.tolist(), fovy=D405_FOVY)
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        # Image x along the fingers' travel, turned so the housing is at the image's bottom.
        cam.alt.xyaxes = _look_xyaxes(np.array([0, 0, RBY1_TCP_Z - 0.10]) - cpos,
                                      [1.0 if side == "left" else -1.0, 0, 0])
    _match_options(rb, world=world)
    site = world.site(mount_site)
    frame = world.worldbody.add_frame(pos=list(site.pos), quat=list(site.quat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.attach(rb, frame=frame, prefix=prefix)
    for side in ("left", "right"):
        world.add_sensor(name=f"{prefix}{side}_ft_force", type=mujoco.mjtSensor.mjSENS_FORCE,
                         objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{prefix}{side}_ft")
        world.add_sensor(name=f"{prefix}{side}_ft_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                         objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{prefix}{side}_ft")


# ---------------------------------------------------------------- AgiBot G2
# AgiBot's SimReady package (agibot-assets/simready-assets g2_omnipicker, Apache 2.0), converted
# by playground/tools/convert_simready_robot.py (assets/agibot_g2): a wheeled humanoid with two
# 7-joint arms, each with AgiBot's OmniPicker two-finger gripper, a 5-joint body (ankle, knee,
# waist pitch, waist roll, waist yaw: AgiBot's "waist & leg" joints), a 3-joint neck, and a
# chassis on four steered wheels. Joint names are the package's.
G2_TORSO = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]
G2_HEAD = [f"idx1{i}_head_joint{i}" for i in range(1, 4)]
G2_ARM = {"left": [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)],
          "right": [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]}
G2_GRIP = {"left": "idx31_gripper_l_inner_joint1", "right": "idx71_gripper_r_inner_joint1"}
# The four steered wheels, in the order front left, front right, rear left, rear right: each a
# steering joint (joint1) and a drive joint (joint2), and where it stands from the base's origin
# (the package's chassis frames: 0.46 m wheelbase, 0.436 m track). Wheels 0.07 m radius.
G2_WHEELS = [("idx111_chassis_lwheel_front_joint1", "idx112_chassis_lwheel_front_joint2", (0.23, 0.218)),
             ("idx131_chassis_rwheel_front_joint1", "idx132_chassis_rwheel_front_joint2", (0.23, -0.218)),
             ("idx121_chassis_lwheel_rear_joint1", "idx122_chassis_lwheel_rear_joint2", (-0.23, 0.218)),
             ("idx141_chassis_rwheel_rear_joint1", "idx142_chassis_rwheel_rear_joint2", (-0.23, -0.218))]
G2_WHEEL_RADIUS = 0.07
# The package's joint speed limits (its URDF limits, rad/s): body 1.21, neck 2.5, arms 3.05 to
# 3.76, steering 4.08, wheels 20.9 (x 0.07 m = 1.46 m/s, AgiBot's 1.5 m/s chassis speed).
G2_TORSO_VMAX = np.full(5, 1.21)
G2_HEAD_VMAX = np.full(3, 2.5)
G2_ARM_VMAX = np.array([3.05, 3.05, 3.76, 3.76, 3.35, 3.35, 3.35])
G2_STEER_VMAX = 4.08
G2_WHEEL_VMAX = 20.9
# AgiBot publishes no acceleration limits: 10 rad/s^2 for the joints (as the RB-Y1's), and the
# wheels speed up at 1 m/s^2 (14 rad/s^2), ours.
G2_AMAX = 10.0
G2_WHEEL_AMAX = 14.0
# The steering and wheel motors: the package gives their effort limits (15 Nm steering, 8 Nm
# wheel) but no gains (its drives are left at zero for a controller to set). Ours: a position
# loop on each steering joint and a speed loop on each wheel.
G2_STEER_KP, G2_STEER_KV = 300.0, 10.0
G2_WHEEL_KV = 30.0
# The OmniPicker: AgiBot's two-finger gripper, one motor (inner_joint1) driving both fingers
# through their linkage (the package's mimic joints). -0.785 rad: open, 85 mm between the
# fingertips; 0: closed, the fingertips touching. TCP: between the fingertips, 15 mm back from
# their tips, 0.143 m along the arm's end frame (arm_*_end_link: z out of the flange, x the
# fingers' closing direction).
G2_GRIP_OPEN, G2_GRIP_CLOSED = -0.785398, 0.0
G2_TCP = [0.0, 0.0, 0.143]
# The wrist RGB-D camera, in the box on the bracket above each gripper (the package's
# gripper_*_camera_link), looking past the fingertips; AgiBot's user manual: RGB view 105 x 85 deg.
G2_WRIST_CAM = [-0.0135, -0.087, 0.055]
G2_WRIST_FOVY = 85.0
# The head's RGB-D camera, at the front of the head (head_link3), looking forward; AgiBot's user
# manual: depth view 90 x 65 deg.
G2_HEAD_CAM = [0.115, 0.0, 0.02]
G2_HEAD_FOVY = 65.0
# Ready pose (ours; AgiBot publishes none): the body upright at full height, the forearms
# forward and the grippers pointing straight down, 0.55 m in front of the base's origin, 0.22 m
# to each side, 1.06 m up (a hand's width above a packing table set 0.42 m in front, see
# "stand_gap"). Solved by inverse kinematics, the right arm the left's mirror image.
G2_TORSO_READY = np.zeros(5)
G2_READY = {"left": np.array([-0.1525, -0.9746, 0.4141, -1.5542, -0.3771, 0.6144, -1.1717]),
            "right": np.array([0.1525, -0.9746, -0.4141, -1.5542, 0.3771, 0.6144, 1.1717])}
G2_HEAD_READY = np.array([0.0, 0.0, 0.5])   # tilted down 29 deg (of its 30) onto the table


def g2_side(side: str) -> dict:
    """One arm of an AgiBot G2 with its OmniPicker, as a robot of its own."""
    s = side[0]
    return {
        "name": f"G2 {side} arm", "gripper": "AgiBot OmniPicker", "side": side,
        "arm_joints": list(G2_ARM[side]), "arm_actuators": list(G2_ARM[side]),
        "home_q": np.zeros(7), "ready_q": G2_READY[side].copy(),
        "tcp_site": f"{side}_tcp", "base_body": f"arm_{s}_link1",
        "frame_body": "base",
        # The G2's arms have joint torque sensors (AgiBot); the force at the wrist is read where
        # the gripper bolts on.
        "ft_site": f"{side}_ft", "ft_body": f"arm_{s}_end_link",
        "sensors": (f"{side}_ft_force", f"{side}_ft_torque"),
        "grip_actuator": G2_GRIP[side], "grip_joint": G2_GRIP[side],
        "grip_open": G2_GRIP_OPEN, "grip_closed": G2_GRIP_CLOSED,
        "grip_ctrl_range": (G2_GRIP_OPEN, G2_GRIP_CLOSED),
        "grip_meet": G2_GRIP_CLOSED,
        "grip_force_at": "actuator",     # the force setting scales the motor's effort limit (10 Nm)
        "max_opening_mm": 85,
        "cameras": {"head": "head", "wrist": f"wrist_cam_{side}"},
        "joint_vmax": G2_ARM_VMAX, "joint_amax": np.full(7, G2_AMAX),
        "cart_vmax": 1.0, "rot_vmax": 2.0,
        # AgiBot publishes no noise figure or collision thresholds: none are invented.
        "ft_noise": (0.0, 0.0), "ft_bias": (0.0, 0.0),
        "reflex_force": (np.full(3, -1e9), np.full(3, 1e9)),
        "reflex_torque": (np.full(3, -1e9), np.full(3, 1e9)),
    }


def _g2(world, mount_site="robot_mount", prefix=""):
    """AgiBot's G2 from its SimReady package (assets/agibot_g2), on the floor at the mount. Set
    here with MuJoCo's own settings: a free joint (it stands on its wheels), gravity compensation
    on everything above the chassis (the G2's controller holds its own weight), the steering and
    wheel motors (see G2_STEER_KP), the materials (rubber tyres and fingertips), the head and
    wrist cameras, the wrist force/torque sensors and the grip points."""
    g2 = mujoco.MjSpec.from_file(str(ASSETS / "agibot_g2" / "agibot_g2.xml"))
    root = g2.body("base_link")
    root.name = "base"
    # The wheels' bottoms are 4 cm below the package's base frame: stand it on the floor.
    root.pos = [0.0, 0.0, G2_WHEEL_RADIUS - 0.03]
    root.add_freejoint(name="world_j")
    for g in g2.geoms:
        if not (g.contype or g.conaffinity):
            continue
        body = g.parent.name or ""
        if "wheel" in body and body.endswith("link2"):
            _set_material(g, "rubber_pad")          # rubber tyres
        elif body.startswith("gripper_") and body.endswith("link4"):
            _set_material(g, "rubber_pad")          # the fingertips' pads
        else:
            _set_material(g, "robot")
    # The package gives the chassis shell (base_link) no collision shape, so it would drive
    # through tables and boxes: it collides as its own visual meshes' convex hulls (MuJoCo's
    # collision shape for a mesh), as the robot's other parts.
    for g in list(g2.geoms):
        if g.parent.name == "base" and g.type == mujoco.mjtGeom.mjGEOM_MESH and g.group == 2:
            c = root.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=g.meshname, pos=list(g.pos),
                              quat=list(g.quat), group=3, mass=0)
            _set_material(c, "robot")
    for body in g2.bodies:                          # (the package: no self-collision)
        if body.name not in ("base", "world", ""):
            g2.add_exclude(bodyname1="base", bodyname2=body.name)
    for body in g2.bodies:
        n = body.name or ""
        if n not in ("base", "world", "chassis_link") and "wheel" not in n:
            body.gravcomp = 1.0
    for s, w, _ in G2_WHEELS:
        a = g2.add_actuator(name=s, target=s, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = G2_STEER_KP
        a.biasprm[:3] = [0.0, -G2_STEER_KP, -G2_STEER_KV]
        a.ctrlrange = list(g2.joint(s).range)
        a.forcerange = [-15.0, 15.0]
        a = g2.add_actuator(name=w, target=w, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = G2_WHEEL_KV
        a.biasprm[:3] = [0.0, 0.0, -G2_WHEEL_KV]
        a.ctrlrange = [-G2_WHEEL_VMAX, G2_WHEEL_VMAX]
        a.forcerange = [-8.0, 8.0]
    head = g2.body("head_link3")
    cam = head.add_camera(name="head", pos=G2_HEAD_CAM, fovy=G2_HEAD_FOVY)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, -1, 0, 0, 0, 1]            # looking forward (+x), level at head pitch 0
    for side in ("left", "right"):
        end = g2.body(f"arm_{side[0]}_end_link")
        # The TCP frame turned half round about x, so that (as the RB-Y1's) a pose with no
        # rotation points the fingers straight down, closing along x.
        end.add_site(name=f"{side}_tcp", pos=G2_TCP, quat=[0, 1, 0, 0], size=[0.006] * 3, group=5)
        end.add_site(name=f"{side}_ft", pos=[0, 0, 0], size=[0.006] * 3, group=5)
        cpos = np.array(G2_WRIST_CAM)
        cam = end.add_camera(name=f"wrist_cam_{side}", pos=cpos.tolist(), fovy=G2_WRIST_FOVY)
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        # Looking past the fingertips, the image's x along the fingers' closing direction.
        cam.alt.xyaxes = _look_xyaxes(np.array(G2_TCP) + [0, 0, WRIST_AIM] - cpos, [1.0, 0, 0])
    _match_options(g2, world=world)
    site = world.site(mount_site)
    frame = world.worldbody.add_frame(pos=list(site.pos), quat=list(site.quat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.attach(g2, frame=frame, prefix=prefix)
    for side in ("left", "right"):
        world.add_sensor(name=f"{prefix}{side}_ft_force", type=mujoco.mjtSensor.mjSENS_FORCE,
                         objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{prefix}{side}_ft")
        world.add_sensor(name=f"{prefix}{side}_ft_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                         objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{prefix}{side}_ft")


# DEEP Robotics' dogs (see ROBOTS): each one's model file, its body (the free-floating root),
# where it starts (m, the body's height standing in its walking stance), and its cameras: name,
# the body's site (or a position on the body), where it looks, its vertical field of view (deg).
DOGS = {
    "lite3": {"dir": "deep_robotics_lite3", "xml": "Lite3.xml", "body": "TORSO", "height": 0.34,
              "imu": ("TORSO_site_quat", "imu_gyro", "imu_acc"),
              # The Intel RealSense D435i in the nose, where DEEP Robotics' MJCF puts it (its site
              # "depth_camera_site": 20 degrees down), at the MJCF's own field of view.
              "cameras": [("front", "depth_camera_site", None, 58.0)]},
    # The M20's two wide-angle cameras, at the MJCF's "front_camera" and "rear_camera" mounts
    # (DEEP Robotics' frames; they give no direction or field of view): level, looking ahead and
    # behind; 90 degrees is ours.
    "m20": {"dir": "deep_robotics_m20", "xml": "M20.xml", "body": "base_link", "height": 0.57,
            "imu": ("base_quat", "imu_gyro", "imu_acc"),
            "cameras": [("front", "front_camera", (1.0, 0.0, 0.0), 90.0),
                        ("rear", "rear_camera", (-1.0, 0.0, 0.0), 90.0)]},
}


def _dog(world, robot: str, mount_site="robot_mount", prefix=""):
    """A DEEP Robotics dog: its maker's MJCF (unchanged file) standing on the floor at the mount,
    in the colours of its SimReady package. Set here with MjSpec: the MJCF's grey meshes swapped
    for the SimReady ones (simready/visuals.json), its own scene (floor, light, viewing cameras)
    left out, its cameras, an IMU set (orientation, gyro, accelerometer at its IMU site), and the
    robot material's contact properties on its shapes."""
    import json as _json
    cfg = DOGS[robot]
    d = ASSETS / cfg["dir"]
    spec = mujoco.MjSpec.from_file(str(d / cfg["xml"]))
    for k in list(spec.keys):
        spec.delete(k)
    for c in list(spec.cameras):
        spec.delete(c)
    for g in list(spec.geoms):
        if g.parent.name == "world" or not g.parent.name:
            spec.delete(g)              # the MJCF's own floor
        elif not (g.contype or g.conaffinity):
            spec.delete(g)              # its plain visual meshes (the SimReady ones go in below)
        else:
            _set_material(g, "robot")
            g.group = 3                 # collision shapes out of view, as in MuJoCo Menagerie's models
    for li in list(spec.lights):
        spec.delete(li)
    used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
    for m in list(spec.meshes):
        if m.name not in used:
            spec.delete(m)
    for t in list(spec.textures):
        spec.delete(t)
    for mt in list(spec.materials):
        if mt.name not in ("collision_material",):
            spec.delete(mt)
    for s in list(spec.sensors):
        spec.delete(s)
    spec.meshdir = ""
    for m in spec.meshes:
        m.file = str(d / m.file)
    mats = {}
    for v in _json.loads((d / "simready" / "visuals.json").read_text()):
        key = tuple(v["rgba"]) + (v["roughness"], v["metallic"])
        if key not in mats:
            mats[key] = f"dog_c{len(mats)}"
            spec.add_material(name=mats[key], rgba=v["rgba"], specular=0.5 if v["metallic"] < 0.5 else 0.8,
                              shininess=max(0.0, 1 - v["roughness"]), reflectance=0.1 * v["metallic"])
        name = "simready_" + v["mesh"][:-4]
        # (a body's mass is its <inertial>: a visual mesh's own volume doesn't count)
        spec.add_mesh(name=name, file=str(d / "simready" / v["mesh"]), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.body(v["body"]).add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=mats[key],
                                      contype=0, conaffinity=0, group=2)
    body = spec.body(cfg["body"])
    body.pos = [0, 0, cfg["height"]]
    sites = {s.name: s for s in spec.sites}
    for st in spec.sites:       # the maker's marker sites stay out of view, like our own
        st.group = 5
    for name, site, look, fovy in cfg["cameras"]:
        st = sites[site]
        cam = body.add_camera(name=name, pos=list(st.pos), fovy=fovy)
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        if look is None:     # the site is the camera's optical frame (MuJoCo's: looking along -z)
            cam.alt.xyaxes = list(st.alt.xyaxes)
        else:
            cam.alt.xyaxes = _look_xyaxes(look, np.cross([0, 0, 1.0], look) * -1)
    quat, gyro, acc = cfg["imu"]
    imu = next(s for s in spec.sites if s.name == "imu_site")
    spec.add_sensor(name=quat, type=mujoco.mjtSensor.mjSENS_FRAMEQUAT, objtype=mujoco.mjtObj.mjOBJ_BODY,
                    objname=cfg["body"])
    spec.add_sensor(name=gyro, type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=imu.name)
    spec.add_sensor(name=acc, type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE,
                    objname=imu.name)
    _match_options(spec, world=world)
    site = world.site(mount_site)
    frame = world.worldbody.add_frame(pos=list(site.pos), quat=list(site.quat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.attach(spec, frame=frame, prefix=prefix)


SIDE_PROFILES = {"aloha": lambda side: aloha_side(side), "fr3_duo": lambda side: fr3_duo_side(side),
                 "g1": lambda side: g1_side(side), "rby1": lambda side: rby1_side(side),
                 "g2": lambda side: g2_side(side)}


def side_profile(robot: str) -> dict:
    """One arm of a two-arm robot, by its "robot:side" name ("aloha:left", "fr3_duo:right")."""
    pair, side = robot.split(":")
    return SIDE_PROFILES[pair](side)


def robot_name(robot: str | None = None) -> str:
    robot = robot or os.environ.get("WETLAB_ROBOT", DEFAULT_ROBOT)
    if robot not in ROBOTS:
        raise ValueError(f"unknown robot {robot!r}; choose from {list(ROBOTS)}")
    return robot


def profile(robot: str | None = None) -> dict:
    return ROBOTS[robot_name(robot)]


# The wrist cameras on our grippers aim at the fingertips: 15 mm past the TCP, so whatever the
# hand is closing on sits in the middle of the picture with both fingers in view.
WRIST_AIM = 0.015


def _add_wrist_camera(body, cam_pos, target, fovy=None):
    """A RealSense D405 on the gripper (58 degree vertical view at 640 x 480), aimed at target."""
    cam_pos, target = np.asarray(cam_pos, float), np.asarray(target, float)
    f = target - cam_pos
    f /= np.linalg.norm(f)
    x = np.array([0.0, -1.0, 0])
    y = np.cross(-f, x)   # MuJoCo cameras look along their -z axis
    cam = body.add_camera(name="wrist", pos=cam_pos.tolist(), fovy=fovy or D405_FOVY)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [*x, *y]


def _match_options(*specs, world=None):
    """Match the world's solver options so attaching is silent: the world's own, when it
    has others than the robot cell's (the playground's lab)."""
    if world is not None:
        for spec in specs:
            for k in ("timestep", "impratio", "tolerance", "noslip_iterations", "cone", "integrator", "enableflags"):
                setattr(spec.option, k, getattr(world.option, k))
        return
    for spec in specs:
        spec.option.timestep = OPTION["timestep"]
        spec.option.impratio = OPTION["impratio"]
        spec.option.tolerance = OPTION["tolerance"]
        spec.option.noslip_iterations = OPTION["noslip_iterations"]
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + OPTION["integrator"].upper())
        if FLAGS.get("speculative") == "enable":
            spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_SPECULATIVE


def _franka(world, mount="robot_mount", prefix=""):
    arm = mujoco.MjSpec.from_file(str(ASSETS / "franka_emika_panda" / "panda.xml"))
    # Fingertip pads are rubber; every other colliding shape is the robot's hard shell.
    for g in arm.geoms:
        if g.classname.name.startswith("fingertip_pad_collision"):
            _set_material(g, "rubber_pad")
        elif g.contype or g.conaffinity:
            _set_material(g, "robot")
    # Menagerie's hand servo is soft (100 N/m: about 1 N of squeeze on a tube), too weak to
    # hold or let go of things reliably. Stiffen it so the force limit decides the grip:
    # up to 70 N continuous, as on the real hand (the tendon force splits over both fingers).
    act = arm.actuator("actuator8")
    kp, kv = 3000.0, 150.0
    act.gainprm[0] = 0.04 * kp / 255      # command 0..255 maps to 0..40 mm per finger
    act.biasprm[1], act.biasprm[2] = -kp, -kv
    act.forcerange = [-140, 140]
    hand = arm.body("hand")
    # Tool centre point between the fingertips (Franka's default TCP is 103.4 mm past the flange).
    hand.add_site(name="tcp", pos=[0, 0, 0.1034], size=[0.004] * 3, group=5)
    # The Panda estimates the external wrench at the flange from its joint torque sensors;
    # measure it where the hand bolts on.
    hand.add_site(name="ft_site", pos=[0, 0, 0], size=[0.004] * 3, group=5)
    _add_wrist_camera(hand, [-0.075, 0.0, 0.04], [0.0, 0.0, 0.1034 + WRIST_AIM])
    for body in arm.bodies:   # Franka's controller compensates for gravity
        body.gravcomp = 1.0
    _match_options(arm, world=world)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.site(mount).attach_body(arm.body("link0"), prefix, "")
    return prefix + "ft_site"


def _ur5e(world, mount_site="robot_mount", prefix=""):
    arm = mujoco.MjSpec.from_file(str(ASSETS / "universal_robots_ur5e" / "ur5e.xml"))
    grip = mujoco.MjSpec.from_file(str(ASSETS / "robotiq_2f85" / "2f85.xml"))

    # Silicone finger pads are rubber; every other colliding shape is the robot's hard shell.
    for spec in (arm, grip):
        for g in spec.geoms:
            if g.classname.name in ("pad_box1", "pad_box2"):
                _set_material(g, "rubber_pad")
            elif g.contype or g.conaffinity:
                _set_material(g, "robot")

    # Force/torque sensing site where the gripper bolts onto the wrist flange.
    mount = grip.body("base_mount")
    mount.add_site(name="ft_site", pos=[0, 0, 0], size=[0.004] * 3, group=5)
    _add_wrist_camera(grip.body("base"), [-0.085, 0.0, 0.07], [0.0, 0.0, ROBOTIQ_PINCH + WRIST_AIM])

    # Real UR arms compensate for gravity in their controller; do the same here.
    for spec in (arm, grip):
        for body in spec.bodies:
            body.gravcomp = 1.0
    _match_options(arm, grip, world=world)

    arm.site("attachment_site").attach_body(mount, "gripper/", "")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.site(mount_site).attach_body(arm.body("base"), prefix, "")
    return prefix + "gripper/ft_site"


# The PiPER's tool centre point: between the finger pads, 15 mm back from the fingertips (the
# pads end 135 mm past the gripper's mounting face, link6's origin in Menagerie's model).
PIPER_TCP = 0.12
# The PiPER's wrist camera, out to the side of the finger housings so they don't fill the view.
PIPER_WRIST_CAM = [-0.095, 0.0, 0.03]
# The Robotiq 2F-85's pinch point (its TCP) in the frame of its body "base" (Menagerie's 2f85.xml).
ROBOTIQ_PINCH = 0.145


def _piper(world, mount_site="robot_mount", prefix=""):
    arm = mujoco.MjSpec.from_file(str(ASSETS / "agilex_piper" / "piper.xml"))
    # The gripper's contact surface is rubber (AgileX's manual); every other colliding shape is
    # the robot's hard shell.
    for g in arm.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_BOX:
            _set_material(g, "rubber_pad")
        elif g.contype or g.conaffinity:
            _set_material(g, "robot")
    # Menagerie's gripper servo is soft (40 N/m: about 1 N of squeeze on a 60 mm dish). Stiffen it
    # so the motor's force limit decides the grip, as for the Franka Hand: Menagerie's 10 N.
    act = arm.actuator("gripper")
    kp, kv = 1000.0, 20.0
    act.gainprm[0] = kp
    act.biasprm[1], act.biasprm[2] = -kp, -kv
    hand = arm.body("link6")
    # Tool centre point between the finger pads; z out of the gripper, the fingers close along y.
    hand.add_site(name="tcp", pos=[0, 0, PIPER_TCP], size=[0.004] * 3, group=5)
    _add_wrist_camera(hand, PIPER_WRIST_CAM, [0.0, 0.0, PIPER_TCP + WRIST_AIM])
    _match_options(arm, world=world)       # every body has gravity compensation already
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.site(mount_site).attach_body(arm.body("base_link"), prefix, "")


# The big arms' vacuum tools (ours: neither package comes with a tool). A steel frame bolted to
# the flange with round rubber suction cups under it, all facing along the flange's z. The
# vacuum is MuJoCo's adhesion actuator on the tool's body: it pulls whatever touches the cups
# toward them with up to its rated force, shared over the cups in contact. Each cup's rated
# force is its area times a 60 kPa vacuum, a usual working level for ejector-driven cups.
#   cups: (x, y) of each cup in the tool frame; cup: its radius (m); drop: flange to cup faces (m);
#   camera: where along the frame's spine the tool's camera sits (m)
VACUUM_PRESSURE = 60e3      # Pa below ambient
VACUUM_REACH = 0.01         # a cup starts to pull this far from a surface (m): its lip's give
VACUUM_TOOLS = {
    "n220": {"cups": [(x, y) for x in (-0.36, 0.0, 0.36) for y in (-0.28, 0.28)], "cup": 0.075,
             "drop": 0.30, "beam": 0.04, "flange": 0.08, "mass": 32.0,
             "camera": 0.18},
    "crx30ia": {"cups": [(x, y) for x in (-0.20, 0.20) for y in (-0.13, 0.13)], "cup": 0.04,
                "drop": 0.16, "beam": 0.02, "flange": 0.04, "mass": 2.8,
                "camera": 0.0},
}
STEEL_RGBA = [0.62, 0.64, 0.67, 1.0]
CUP_RGBA = [0.09, 0.09, 0.1, 1.0]


def vacuum_force(robot: str) -> float:
    """A vacuum tool's rated holding force (N): every cup at VACUUM_PRESSURE."""
    t = VACUUM_TOOLS[robot]
    return len(t["cups"]) * math.pi * t["cup"] ** 2 * VACUUM_PRESSURE


def _vacuum_tool(arm, robot: str):
    """Build a big arm's vacuum tool on its flange: body "tool", site "tcp" at the middle of the
    cup faces (z out of the cups), camera "wrist", actuator "vacuum" (0 off .. 1 full)."""
    t = VACUUM_TOOLS[robot]
    fl = arm.site("flange")
    tool = fl.parent.add_body(name="tool", pos=list(fl.pos), quat=list(fl.quat))
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    b, drop, cup = t["beam"], t["drop"], t["cup"]
    xs = sorted({c[0] for c in t["cups"]})
    ys = sorted({c[1] for c in t["cups"]})
    stem = 0.35 * drop                        # the cups hang this far under the frame
    lip = 0.03 if cup > 0.05 else 0.02        # a cup's rubber height
    zf = drop - lip - stem - b                # the frame's centre plane
    parts = [(cyl, [t["flange"], (zf - b) / 2], [0, 0, (zf - b) / 2], STEEL_RGBA, "robot")]     # flange adapter
    parts.append((box, [(xs[-1] - xs[0]) / 2 + b, b, b], [0, 0, zf], STEEL_RGBA, "robot"))      # spine
    for x in xs:                                                                                 # cross beams
        parts.append((box, [b, (ys[-1] - ys[0]) / 2 + b, b], [x, 0, zf], STEEL_RGBA, "robot"))
    for x, y in t["cups"]:
        parts.append((cyl, [0.3 * cup, stem / 2], [x, y, zf + b + stem / 2], STEEL_RGBA, "robot"))
        parts.append((cyl, [cup, lip / 2], [x, y, drop - lip / 2], CUP_RGBA, "rubber_pad"))
    vol = [(2 * p[1][0]) * (2 * p[1][1]) * (2 * p[1][2]) if p[0] == box else math.pi * p[1][0] ** 2 * 2 * p[1][1]
           for p in parts]
    for k, ((typ, size, pos, rgba, mat), v) in enumerate(zip(parts, vol)):
        g = tool.add_geom(name=f"tool_{k}", type=typ, size=size + [0] * (3 - len(size)), pos=pos, rgba=rgba,
                          mass=t["mass"] * v / sum(vol), group=2)
        _set_material(g, mat)
        if mat == "rubber_pad":       # a cup: it senses (and pulls) a surface a little before touching
            g.margin = VACUUM_REACH
            g.gap = VACUUM_REACH
    tool.add_site(name="tcp", pos=[0, 0, drop], size=[0.006] * 3, group=5)
    # the tool's camera: under the frame between the cups, looking the way the cups face
    _add_wrist_camera(tool, [t["camera"], 0.0, zf + b + 0.01], [t["camera"], 0.0, zf + b + 1.0], fovy=70)
    act = arm.add_actuator(name="vacuum", trntype=mujoco.mjtTrn.mjTRN_BODY, target="tool")
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_NONE
    act.gainprm[0] = vacuum_force(robot)
    act.ctrlrange = [0, 1]
    act.ctrllimited = True
    return tool


# Comau's data sheet: the wrist axes' rated torques (N m). The package gives its drives no limit.
N220_WRIST_TORQUE = {"joint4": 1270.0, "joint5": 1270.0, "joint6": 780.0}


def _big_arm(world, robot: str, mount_site="robot_mount", prefix=""):
    """The Comau N-220 or the FANUC CRX-30iA, with its vacuum tool, standing at the mount."""
    folder = {"n220": "comau_n220", "crx30ia": "fanuc_crx30ia"}[robot]
    arm = mujoco.MjSpec.from_file(str(ASSETS / folder / f"{folder}.xml"))
    for g in arm.geoms:
        if g.contype or g.conaffinity:
            _set_material(g, "robot")
    if robot == "n220":
        for name, tq in N220_WRIST_TORQUE.items():
            a = arm.actuator(name)
            a.forcerange = [-tq, tq]
            a.forcelimited = True
        # The package's axis 6 drive is tuned for its bare flange (a 0.1 kg disc): 1000 N m/rad,
        # which lets a loaded tool swing. With a tool on, it gets axis 4's gains.
        a4, a6 = arm.actuator("joint4"), arm.actuator("joint6")
        a6.gainprm[0] = a4.gainprm[0]
        a6.biasprm[1], a6.biasprm[2] = a4.biasprm[1], a4.biasprm[2]
    _vacuum_tool(arm, robot)
    for body in arm.bodies:       # an industrial controller's model-based gravity feed-forward
        body.gravcomp = 1.0
    _match_options(arm, world=world)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.site(mount_site).attach_body(arm.body("base"), prefix, "")


# The ALOHA 2 rig's fixed cameras, from Menagerie's aloha/scene.xml (in its frame, table top at
# z = 0): the overhead camera on the top bar, and the low "worm's-eye" camera at the front edge.
ALOHA_CAMERAS = {"overhead": ([0, -0.303794, 1.02524], [0.976332, 0.216277, 0, 0]),
                 "low": ([0, -0.377167, 0.0316055], [0.672659, 0.739953, 0, 0])}
# RealSense D405 vertical field of view (Intel's datasheet: 87 x 58 degrees). Menagerie gives
# the D405's focal length and sensor size for 1280 x 720; our cameras are 640 x 480, set by fovy.
D405_FOVY = 58.0


def _aloha(world, mount_site="robot_mount", prefix=""):
    """DeepMind Menagerie's ALOHA 2 (two ViperX 300 S arms, each with its gripper and wrist
    camera), as published, plus the rig's overhead and low cameras."""
    arm = mujoco.MjSpec.from_file(str(ASSETS / "aloha" / "aloha.xml"))
    for k in list(arm.keys):          # Menagerie's keyframe: our controller sets the start pose
        arm.delete(k)
    for c in list(arm.cameras):
        if c.name in ("teleoperator_pov", "collaborator_pov"):
            arm.delete(c)
        else:   # the wrist D405s at 640 x 480
            c.sensor_size = [0, 0]
            c.focal_length = [0, 0]
            c.focal_pixel = [0, 0]
            c.resolution = [0, 0]
            c.fovy = D405_FOVY
    for g in arm.geoms:
        if g.contype or g.conaffinity:
            fingers = "finger_link" in (g.parent.name or "")
            _set_material(g, "rubber_pad" if fingers else "robot")
    base = arm.worldbody.add_body(name="base")       # the pair's frame: centre of the table top
    for name, (pos, quat) in ALOHA_CAMERAS.items():
        base.add_camera(name=name, pos=pos, quat=quat, fovy=D405_FOVY)
    _match_options(arm, world=world)
    site = world.site(mount_site)
    frame = world.worldbody.add_frame(pos=list(site.pos), quat=list(site.quat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.attach(arm, frame=frame, prefix=prefix)


def _fr3_duo(world, mount_site="robot_mount", prefix=""):
    """Franka's FR3 Duo with its vision & manipulation kit (assets/franka_fr3_duo: the kit's own
    model, with Menagerie's 2F-85 on each wrist), standing with its origin 200 mm above the table
    on a riser block, as Franka's installation guide lays it out."""
    duo = mujoco.MjSpec.from_file(str(ASSETS / "franka_fr3_duo" / "fr3_duo.xml"))
    for g in duo.geoms:
        if g.classname.name in ("pad_box1", "pad_box2"):      # the 2F-85's silicone pads
            _set_material(g, "rubber_pad")
        elif g.contype or g.conaffinity:
            _set_material(g, "robot")
    for body in duo.bodies:     # Franka's controller compensates for gravity
        body.gravcomp = 1.0
    # The riser under the mount: from the table up to the mount's underside.
    h = FR3_DUO_ORIGIN_HEIGHT - FR3_DUO_MOUNT_BOTTOM
    base = duo.body("base")
    base.add_geom(name="riser", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.12, 0.145, h / 2],
                  pos=[0, 0, -FR3_DUO_MOUNT_BOTTOM - h / 2], rgba=[0.32, 0.33, 0.35, 1], group=2)
    _set_material(base.geoms[-1], "robot")
    _match_options(duo, world=world)
    site = world.site(mount_site)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(site.quat, float))
    pos = np.asarray(site.pos, float) + R.reshape(3, 3)[:, 2] * FR3_DUO_ORIGIN_HEIGHT
    frame = world.worldbody.add_frame(pos=pos.tolist(), quat=list(site.quat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world.attach(duo, frame=frame, prefix=prefix)
    for side in ("left", "right"):
        world.add_sensor(name=f"{prefix}{side}/ft_force", type=mujoco.mjtSensor.mjSENS_FORCE,
                         objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{prefix}{side}/flange")
        world.add_sensor(name=f"{prefix}{side}/ft_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                         objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{prefix}{side}/flange")


def add_robot(world, robot: str, mount: str = "robot_mount", prefix: str = ""):
    """Attach a robot (with its wrist camera and wrist force/torque sensor) at a mount site.
    prefix: put in front of every name the robot brings, so several robots fit in one scene."""
    if robot == "aloha":
        return _aloha(world, mount, prefix)      # no wrist force/torque sensors on a ViperX
    if robot == "fr3_duo":
        return _fr3_duo(world, mount, prefix)
    if robot == "g1":
        return _g1(world, mount, prefix)
    if robot == "piper":
        return _piper(world, mount, prefix)      # no wrist force/torque sensor on a PiPER
    if robot in VACUUM_TOOLS:
        return _big_arm(world, robot, mount, prefix)
    if robot == "rby1":
        return _rby1(world, mount, prefix)
    if robot == "g2":
        return _g2(world, mount, prefix)
    if robot in DOGS:
        return _dog(world, robot, mount, prefix)
    if robot in _MA.ARMS:
        return _MA.build(world, robot, mount, prefix)
    ft_site = _franka(world, mount, prefix) if robot == "franka" else _ur5e(world, mount, prefix)
    # Wrist force/torque sensor (UR5e: built in at the flange; Panda: estimated from joint torques).
    world.add_sensor(name=prefix + "ft_force", type=mujoco.mjtSensor.mjSENS_FORCE,
                     objtype=mujoco.mjtObj.mjOBJ_SITE, objname=ft_site)
    world.add_sensor(name=prefix + "ft_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                     objtype=mujoco.mjtObj.mjOBJ_SITE, objname=ft_site)


def profile_for(robot: str, prefix: str = "", world_cameras: str | None = None) -> dict:
    """A robot's profile with its model names as they are when it was attached with prefix.
    world_cameras: prefix of the fixed (overhead, side) cameras that belong to this robot
    (default: the same prefix)."""
    side = None
    if ":" in robot:                    # one arm of a two-arm robot ("aloha:left")
        P = dict(side_profile(robot))
        robot, side = robot.split(":")
    else:
        P = dict(ROBOTS[robot_name(robot)])
    if not prefix and world_cameras is None:
        return P
    wc = prefix if world_cameras is None else world_cameras
    if "sides" in ROBOTS[robot] or ROBOTS[robot].get("legged"):   # its cameras come with it (under its prefix)
        wc = prefix
    for k in ("arm_joints", "arm_actuators"):
        if k in P:
            P[k] = [prefix + n for n in P[k]]
    for k in ("hand_joints", "hand_actuators", "grip_also"):
        if k in P:
            P[k] = [prefix + n for n in P[k]]
    for k in ("tcp_site", "ft_site", "ft_body", "base_body", "frame_body", "grip_actuator", "grip_joint", "tool_body"):
        if P.get(k):
            P[k] = prefix + P[k]
    P["cameras"] = {k: (prefix + v if "wrist" in k else wc + v) for k, v in P["cameras"].items()}
    if "sensors" in P:
        P["sensors"] = tuple(prefix + n for n in P["sensors"])
    elif P.get("ft_site", "x"):
        P["sensors"] = (prefix + "ft_force", prefix + "ft_torque")
    return P


def build_model(robot: str | None = None) -> mujoco.MjModel:
    robot = robot_name(robot)
    if robot not in CELL_ROBOTS:
        raise ValueError(f"the robot cell has a bench for {', '.join(CELL_ROBOTS)} only, not {robot!r}")
    world = mujoco.MjSpec.from_string(_world_xml(ROBOTS[robot]["mount_quat"]))
    add_robot(world, robot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return world.compile()
