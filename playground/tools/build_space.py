"""Space objects for the library's Space tab, from NASA's 3D Resources (github.com/nasa/NASA-3D-Resources:
"free and without copyright", NASA's media usage guidelines):

    python -m playground.tools.build_space [ids ...]     # all of space_library.json by default

Each object in playground/space_library.json names its NASA model folder and file, its real size
(longest side, m) and real mass (kg, with where that figure comes from). The model (glTF, y up) is
turned z up, scaled to the real size, its bottom centre put at the origin, and written in the
library's form (playground/assets/<id>/asset.json): visual meshes by material (textures kept),
collision as convex pieces (CoACD, as MuJoCo's documentation advises for shapes that aren't
convex) or one hull for a compact one, and the stated mass. The library picture is rendered by
MuJoCo. Upload with `python -m playground.tools.library push <id>`.
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import urllib.parse
import urllib.request

import mujoco
import numpy as np
import trimesh
from PIL import Image

from .. import catalog

# (convert_simready's helpers, here so this needs no USD library)


def write_obj(path: pathlib.Path, V, F, UV=None):
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in V]
    if UV is not None:
        lines += [f"vt {u:.5f} {v:.5f}" for u, v in UV]
        lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in F]
    else:
        lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in F]
    path.write_text("\n".join(lines) + "\n")


def _decimate_textured(V, F, UV, target: int):
    """Quadric decimation that keeps texture coordinates (MeshLab's filter)."""
    try:
        import pymeshlab
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(V, float), face_matrix=np.asarray(F, np.int32),
                                   v_tex_coords_matrix=np.asarray(UV, float)))
        ms.compute_texcoord_transfer_vertex_to_wedge()
        ms.meshing_decimation_quadric_edge_collapse_with_texture(targetfacenum=int(target), preserveboundary=True)
        m = ms.current_mesh()
        Fo = m.face_matrix()
        corners = m.vertex_matrix()[Fo.reshape(-1)]
        uvc = m.wedge_tex_coord_matrix()
        if len(uvc) != len(corners):
            return None
        key = np.round(np.c_[corners, uvc], 6)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        return corners[first], uvc[first], inv.reshape(-1, 3)
    except Exception:  # noqa: BLE001
        return None

RAW = "https://raw.githubusercontent.com/nasa/NASA-3D-Resources/master/3D%20Models/"
CACHE = pathlib.Path("/tmp/nasa3d/glb")
MAX_TRIS = 25000        # the whole object, drawn live in the browser
TEX = 1024              # px, largest texture side
Y_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # glTF y up -> MuJoCo z up


def fetch(folder: str, file: str) -> pathlib.Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{folder}_{file}".replace("/", "_")
    if not p.exists() or p.stat().st_size == 0:
        url = RAW + urllib.parse.quote(f"{folder}/{file}")
        p.write_bytes(urllib.request.urlopen(url, timeout=300).read())
    return p


def _rot(spec: dict) -> np.ndarray:
    """glTF to z up, then the object's own extra turn (degrees about x, y, z) if its model was
    authored lying down."""
    R = Y_UP
    for ax, deg in zip("xyz", spec.get("turn", [0, 0, 0])):
        if deg:
            R = trimesh.transformations.rotation_matrix(np.radians(deg), np.eye(3)["xyz".index(ax)])[:3, :3] @ R
    return R


def _look(g) -> dict:
    """A mesh's look: base colour, roughness, metal, and its colour texture if it has one."""
    v = g.visual
    rgba, rough, metal, tex = [0.75, 0.75, 0.78, 1.0], 0.6, 0.0, None
    mat = getattr(v, "material", None)
    if mat is not None:
        bc = getattr(mat, "baseColorFactor", None)
        if bc is not None:
            rgba = [float(c) / (255 if np.max(bc) > 1 else 1) for c in bc]
        elif getattr(mat, "main_color", None) is not None:
            rgba = [float(c) / 255 for c in mat.main_color]
        rough = float(getattr(mat, "roughnessFactor", None) or rough)
        metal = float(getattr(mat, "metallicFactor", None) or 0.0)
        tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    elif getattr(v, "kind", None) == "vertex" and len(getattr(v, "vertex_colors", [])):
        rgba = list(np.asarray(v.vertex_colors, float).mean(0) / 255)
    uv = getattr(v, "uv", None)
    if tex is not None and (uv is None or len(uv) != len(g.vertices)):
        # a texture with no coordinates: use its mean colour
        small = np.asarray(tex.convert("RGB").resize((8, 8)), float).reshape(-1, 3).mean(0) / 255
        rgba[:3] = (np.asarray(rgba[:3]) * small).tolist()
        tex = None
    rgba[3] = max(rgba[3], 0.15)
    return {"rgba": [round(x, 4) for x in rgba], "rough": round(rough, 3), "metal": round(metal, 3),
            "tex": tex, "uv": uv if tex is not None else None}


def load(path: pathlib.Path, spec: dict):
    """The model's meshes in the item's frame (z up, real size, bottom centre at the origin)."""
    sc = trimesh.load(path, force="scene")
    geos = [g for g in sc.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    R = _rot(spec)
    # More model files that belong to it, each turned about its hinge (a line along x through
    # (y, z), in the model's own units once turned z up): the Shuttle's payload bay doors, open.
    for part in spec.get("parts", []):
        y0, z0 = part["hinge"]
        a = np.radians(part["deg"])
        H = np.eye(4)
        H[:3, :3] = R.T @ trimesh.transformations.rotation_matrix(a, [1, 0, 0])[:3, :3] @ R
        piv = R.T @ np.array([0.0, y0, z0])
        H[:3, 3] = piv - H[:3, :3] @ piv
        ps = trimesh.load(fetch(spec["folder"], part["file"]), force="scene")
        for g in ps.dump(concatenate=False):
            if isinstance(g, trimesh.Trimesh) and len(g.faces):
                g = g.copy()
                g.apply_transform(H)
                geos.append(g)
    V = np.vstack([g.vertices for g in geos]) @ R.T
    lo, hi = V.min(0), V.max(0)
    ext = hi - lo
    # the real size is the longest side, or (fit) the side along that axis: a CubeSat's height,
    # not its antennas' reach
    scale = spec["size"] / float(ext["xyz".index(spec["fit"])] if spec.get("fit") else np.max(ext))
    shift = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * scale
    parts = []
    for g in geos:
        Vg = (g.vertices @ R.T) * scale + shift
        parts.append((Vg, np.asarray(g.faces), _look(g)))
    return parts, (hi - lo) * scale


def _group(parts):
    """Meshes that look alike (same texture, or same colour) as one visual mesh each."""
    groups = {}
    for V, F, lk in parts:
        key = ("tex", id(lk["tex"])) if lk["tex"] is not None else ("rgba", tuple(np.round(lk["rgba"], 2)))
        g = groups.setdefault(key, {"V": [], "F": [], "UV": [], "look": lk, "n": 0})
        g["V"].append(V)
        g["F"].append(F + g["n"])
        if lk["tex"] is not None:
            g["UV"].append(np.asarray(lk["uv"], float))
        g["n"] += len(V)
    return list(groups.values())


def _decimate(V, F, target):
    try:
        import pymeshlab
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(V, float), face_matrix=np.asarray(F, np.int32)))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target), preservenormal=True)
        m = ms.current_mesh()
        return m.vertex_matrix(), m.face_matrix()
    except Exception:  # noqa: BLE001
        return V, F


def _surface_cells(mesh: trimesh.Trimesh, cell, depth: float = 0.03) -> list:
    """A surface as small convex pieces: the mesh's surface sampled densely, cut into columns
    cell[0] x cell[1] m (on a grid offset half a cell, so a fitting on a whole metre sits in a
    column's middle), each column's points and the same 3 cm lower as one hull. A floor or a
    curved trough comes out true to within a centimetre, where CoACD's pieces of a whole big
    spacecraft would round it off by 10-20 cm."""
    pts, _ = trimesh.sample.sample_surface(mesh, max(20000, int(mesh.area * 6000)), seed=1)
    cx, cy = cell
    ix, iy = np.floor(pts[:, 0] / cx - 0.5), np.floor(pts[:, 1] / cy - 0.5)
    out = []
    for i in np.unique(ix):
        si = ix == i
        for j in np.unique(iy[si]):
            P = pts[si][iy[si] == j]
            if len(P) < 8:
                continue
            try:
                h = trimesh.convex.convex_hull(np.vstack([P, P - [0.0, 0.0, depth]]))
            except Exception:  # noqa: BLE001      flat in a way qhull can't take
                continue
            if h.volume > 1e-9:
                out.append(h)
    return out


def pieces(mesh: trimesh.Trimesh, spec: dict) -> list:
    """Collision: one hull for a compact object, else CoACD's convex pieces (kept inside the
    object's own box). A spacecraft robots are fixed to (spec "fine"): the part of it where
    they and their tools sit (a box, in m) as small columns that follow its surface exactly
    (_surface_cells), and CoACD's pieces for the rest."""
    if spec.get("collision") == "hull":
        return [mesh.convex_hull]
    fine = []
    if spec.get("fine"):
        lo, hi = np.array(spec["fine"]["lo"]), np.array(spec["fine"]["hi"])
        c = mesh.triangles_center
        inside = np.all((c > lo) & (c < hi), axis=1)
        fine = _surface_cells(mesh.submesh([np.where(inside)[0]], append=True), spec["fine"]["cell"])
        mesh = mesh.submesh([np.where(~inside)[0]], append=True)
    import coacd
    coacd.set_log_level("error")
    # (threshold, most pieces, and for a big hollow one like the Shuttle's payload bay, a finer
    # remeshing grid than CoACD's 50, so the bay's walls stay as thin as they are)
    th, mx, *res = spec.get("coacd", [0.06, 32])
    lo, hi = mesh.bounds
    out = []
    kw = {"preprocess_mode": "on", "preprocess_resolution": res[0]} if res else {"preprocess_mode": "auto"}
    for v, f in coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=th, max_convex_hull=mx,
                                seed=1, **kw):
        h = trimesh.Trimesh(np.clip(v, lo, hi), f).convex_hull
        if len(h.faces) >= 4 and h.volume > 1e-12:
            out.append(h)
    return fine + (out or [mesh.convex_hull])


def build(spec: dict) -> dict:
    out = catalog.ASSETS / spec["id"]
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        f.unlink()
    parts, size = load(fetch(spec["folder"], spec["file"]), spec)
    groups = _group(parts)
    total = sum(sum(len(f) for f in g["F"]) for g in groups)
    visuals, allV, allF, n = [], [], [], 0
    for k, g in enumerate(groups):
        V, F = np.vstack(g["V"]), np.vstack(g["F"])
        lk = g["look"]
        UV = np.vstack(g["UV"]) if lk["tex"] is not None else None
        allV.append(V)
        allF.append(F + n)
        n += len(V)
        if total > MAX_TRIS and len(F) > 500:
            target = max(200, int(len(F) * MAX_TRIS / total))
            if UV is not None:
                d = _decimate_textured(V, F, UV, target)
                if d:
                    V, UV, F = d
            else:
                V, F = _decimate(V, F, target)
        vis = {"mesh": f"vis_{k}.obj", "rgba": lk["rgba"], "roughness": lk["rough"], "metallic": lk["metal"]}
        if UV is not None:
            img = lk["tex"].convert("RGB")
            img.thumbnail((TEX, TEX))
            img.save(out / f"tex_{k}.png", optimize=True)
            vis["texture"] = f"tex_{k}.png"
            vis["rgba"] = [1, 1, 1, lk["rgba"][3]]
        write_obj(out / vis["mesh"], V, F, UV)
        visuals.append(vis)
    whole = trimesh.Trimesh(np.vstack(allV), np.vstack(allF), process=True)
    cols = []
    for k, h in enumerate(pieces(whole, spec)):
        write_obj(out / f"col_{k}.obj", h.vertices, h.faces)
        cols.append({"mesh": f"col_{k}.obj", "volume": float(h.volume)})
    meta = {"source": f"NASA 3D Resources: {spec['folder']}", "usd": None,
            "mass": spec["mass"], "mass_source": spec["mass_source"], "friction": None, "com": None,
            "size": np.round(size, 4).tolist(),
            "collision": "one convex hull" if spec.get("collision") == "hull" else "convex pieces (CoACD)",
            "visuals": visuals, "collision_parts": cols}
    (out / "asset.json").write_text(json.dumps(meta, indent=1))
    thumb(out, meta)
    return meta


def thumb(out: pathlib.Path, meta: dict):
    """The library picture: the object lit like the Playground, rendered by MuJoCo."""
    sp = mujoco.MjSpec()
    sp.visual.global_.offwidth = sp.visual.global_.offheight = 512
    body = sp.worldbody.add_body()
    for k, v in enumerate(meta["visuals"]):
        sp.add_mesh(name=f"v{k}", file=str(out / v["mesh"]), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        mat = sp.add_material(name=f"m{k}", rgba=v["rgba"])
        if v.get("texture"):
            sp.add_texture(name=f"t{k}", file=str(out / v["texture"]), type=mujoco.mjtTexture.mjTEXTURE_2D)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"t{k}"
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"v{k}", material=f"m{k}",
                      contype=0, conaffinity=0, mass=0)
    sp.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6])
    sp.worldbody.add_light(pos=[2, -2, 2], dir=[-1, 1, -1], diffuse=[0.4, 0.4, 0.4])
    sp.visual.headlight.ambient = [0.45, 0.45, 0.45]
    m = sp.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 512, 512)
    cam = mujoco.MjvCamera()
    sz = meta["size"]
    cam.lookat[:] = [0, 0, sz[2] / 2]
    cam.distance, cam.azimuth, cam.elevation = max(sz) * 1.7, 135, -25
    m.vis.map.znear = 0.001
    m.vis.map.zfar = 50
    r.update_scene(d, cam)
    img = r.render()
    bg = (img == img[0, 0]).all(-1)
    img[bg] = [242, 243, 245]
    Image.fromarray(img).resize((256, 256), Image.LANCZOS).save(out / "thumb.png")
    r.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    a = ap.parse_args(argv)
    specs = [s for s in catalog.SPACE if not a.ids or s["id"] in a.ids]
    for s in specs:
        try:
            m = build(s)
            print(f"{s['id']:28s} ok  size {m['size']}  {sum(len(open(catalog.ASSETS / s['id'] / v['mesh']).read().split(chr(10)) ) for v in m['visuals'])//2:7d} lines  {len(m['collision_parts'])} pieces")
        except Exception as e:  # noqa: BLE001
            print(f"{s['id']:28s} FAILED {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
