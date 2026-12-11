"""The main view, drawn in the browser: what it needs from the server.

scene(m)        every visible geom (MuJoCo's groups 0-2): its body, shape, size, local pose,
                colour and material, and which mesh and texture it uses. Sent once per model.
mesh_bin(m, i)  one mesh as indexed triangles (positions, texture coordinates, faces).
skin_bin(m, i)  one skin (a soft object's mesh): its rest vertices, texture coordinates and
                faces, and the bodies that move each vertex with their weights.
tex_img(m, i)   one 2D texture as a picture file (JPEG; PNG for a tiny one).
poses(d, ...)   one frame of the stream: every body's position and orientation, plus the
                view's overlay shapes (ghost, selection) and the server's camera, so glides
                and presets reach the browser.

The browser renders with three.js and moves its camera locally, so orbiting is instant; the
server keeps rendering the AI's own cameras as before.
"""
from __future__ import annotations

import base64
import collections
import concurrent.futures
import gzip
import hashlib
import io
import json
import struct
import threading
import weakref
import zlib

import mujoco
import numpy as np
from PIL import Image

VISIBLE_GROUPS = (0, 1, 2)       # MuJoCo's default visible geom groups
TEX_JPEG_FROM = 128 * 128        # textures this many pixels or more go to the page as JPEGs
TYPES = {mujoco.mjtGeom.mjGEOM_PLANE: "plane", mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
         mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule", mujoco.mjtGeom.mjGEOM_ELLIPSOID: "ellipsoid",
         mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder", mujoco.mjtGeom.mjGEOM_BOX: "box",
         mujoco.mjtGeom.mjGEOM_MESH: "mesh"}
_DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0], np.float32)


def _r(v, n=5):
    return [round(float(x), n) for x in v]


def _geom(m: mujoco.MjModel, g: int) -> dict | None:
    """One geom as the page draws it (None for one MuJoCo doesn't show: a hidden group, clear)."""
    t = TYPES.get(int(m.geom_type[g]))
    if t is None or int(m.geom_group[g]) not in VISIBLE_GROUPS:
        return None
    mat = int(m.geom_matid[g])
    rgba = np.array(m.geom_rgba[g], np.float32)
    # MuJoCo draws a material's colour unless the geom sets its own.
    if mat >= 0 and np.allclose(rgba, _DEFAULT_RGBA):
        rgba = np.array(m.mat_rgba[mat], np.float32)
    if rgba[3] <= 0:
        return None
    tex = int(m.mat_texid[mat, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]) if mat >= 0 else -1
    if tex >= 0 and int(m.tex_type[tex]) != int(mujoco.mjtTexture.mjTEXTURE_2D) and not (
            t == "mesh" and _cube_mapped(m, int(m.geom_dataid[g]))):
        tex = -1
    return {
        "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g),
        "body": int(m.geom_bodyid[g]), "type": t, "size": _r(m.geom_size[g]),
        "pos": _r(m.geom_pos[g]), "quat": _r(m.geom_quat[g]), "rgba": _r(rgba, 3),
        "mesh": int(m.geom_dataid[g]) if t == "mesh" else -1, "tex": tex,
        "texrepeat": _r(m.mat_texrepeat[mat], 3) if mat >= 0 else [1, 1],
        "texuniform": bool(m.mat_texuniform[mat]) if mat >= 0 else False,
        "emission": round(float(m.mat_emission[mat]), 3) if mat >= 0 else 0.0,
        "specular": round(float(m.mat_specular[mat]), 3) if mat >= 0 else 0.5,
        "shininess": round(float(m.mat_shininess[mat]), 3) if mat >= 0 else 0.5,
        "reflectance": round(float(m.mat_reflectance[mat]), 3) if mat >= 0 else 0.0,
        "shadow": True,
    }


def _skin(m: mujoco.MjModel, i: int) -> dict | None:
    if int(m.skin_group[i]) not in VISIBLE_GROUPS:
        return None
    mat = int(m.skin_matid[i])
    rgba = np.array(m.mat_rgba[mat] if mat >= 0 else m.skin_rgba[i], np.float32)
    tex = int(m.mat_texid[mat, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]) if mat >= 0 else -1
    return {"id": i, "rgba": _r(rgba, 3), "tex": tex,
            "specular": round(float(m.mat_specular[mat]), 3) if mat >= 0 else 0.5,
            "shininess": round(float(m.mat_shininess[mat]), 3) if mat >= 0 else 0.5}


def scene(m: mujoco.MjModel, version) -> dict:
    geoms = [x for x in (_geom(m, g) for g in range(m.ngeom)) if x]
    skins = [x for x in (_skin(m, i) for i in range(m.nskin)) if x]
    lights = [{"pos": _r(m.light_pos[i]), "dir": _r(m.light_dir[i]), "diffuse": _r(m.light_diffuse[i], 3),
               "ambient": _r(m.light_ambient[i], 3), "directional": int(m.light_type[i]) == 1,
               "castshadow": bool(m.light_castshadow[i])} for i in range(m.nlight)]
    hl = m.vis.headlight
    return {"version": str(version), "nbody": int(m.nbody), "geoms": geoms, "skins": skins, "lights": lights,
            "headlight": {"ambient": _r(hl.ambient, 3), "diffuse": _r(hl.diffuse, 3)},
            "meshhash": {str(i): _info(m)["mesh"][i] for i in {gg["mesh"] for gg in geoms if gg["mesh"] >= 0}},
            "texhash": {str(i): _info(m)["tex"][i] for i in {gg["tex"] for gg in geoms if gg["tex"] >= 0}
                        | {sk["tex"] for sk in skins if sk["tex"] >= 0}}}


def _cube_mapped(m, i: int) -> bool:
    """A mesh with no texture coordinates of its own whose geoms wear a cube texture (the puzzle
    cube's cubelets): MuJoCo paints each side with the cube texture's face for that direction, so
    mesh_bin gives it coordinates into the texture's six stacked faces to draw the same."""
    if i < 0 or int(m.mesh_texcoordnum[i]) > 0:
        return False
    rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
    for g in np.nonzero((m.geom_dataid == i) & (m.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH)))[0]:
        mat = int(m.geom_matid[g])
        tex = int(m.mat_texid[mat, rgb]) if mat >= 0 else -1
        if tex < 0 or int(m.tex_type[tex]) != int(mujoco.mjtTexture.mjTEXTURE_CUBE):
            return False
    return bool(np.any(m.geom_dataid == i))


def _cube_uv(vert: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Coordinates into a cube texture as MuJoCo stores it (six square faces stacked top to
    bottom: +x, -x, +y, -y, +z, -z): each vertex on the face its normal points most along."""
    k = np.abs(normal).argmax(1)
    f = 2 * k + (normal[np.arange(len(k)), k] < 0)
    lo, hi = vert.min(0), vert.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    q = (vert - lo) / span
    other = np.array([[1, 2], [0, 2], [0, 1]])[k]
    u = q[np.arange(len(k)), other[:, 0]]
    v = q[np.arange(len(k)), other[:, 1]]
    u = 0.04 + 0.92 * u                     # stay inside the face (its edges are the black border)
    v = 0.04 + 0.92 * v
    return np.stack([u, (f + v) / 6.0], 1)


def mesh_hash(m, i: int) -> str:
    a, b = int(m.mesh_vertadr[i]), int(m.mesh_vertnum[i])
    fa, fn = int(m.mesh_faceadr[i]), int(m.mesh_facenum[i])
    h = hashlib.sha1(m.mesh_vert[a:a + b].tobytes())
    h.update(m.mesh_face[fa:fa + fn].tobytes())
    if _cube_mapped(m, i):
        h.update(b"cube-uv")
    h.update(b"v-from-bottom")      # mesh_bin's texture coordinates as three.js reads them (a new key for pages' old copies)
    return h.hexdigest()[:16]


def mesh_bin(m, i: int) -> bytes:
    """[nv, nf, has_uv] (uint32 x3), positions (nv x 3 float32), normals (nv x 3 float32), uvs
    (nv x 2 float32, if any), faces (nf x 3 uint32). A vertex is a (position, normal, texcoord)
    triple, as MuJoCo indexes them per face corner, so the shading matches MuJoCo's."""
    a, nv = int(m.mesh_vertadr[i]), int(m.mesh_vertnum[i])
    fa, nf = int(m.mesh_faceadr[i]), int(m.mesh_facenum[i])
    na, nn = int(m.mesh_normaladr[i]), int(m.mesh_normalnum[i])
    vert = m.mesh_vert[a:a + nv]
    face = m.mesh_face[fa:fa + nf].astype(np.int64).ravel()
    norm = m.mesh_normal[na:na + nn]
    fnorm = m.mesh_facenormal[fa:fa + nf].astype(np.int64).ravel()
    ta, tn = int(m.mesh_texcoordadr[i]), int(m.mesh_texcoordnum[i])
    has_uv = ta >= 0 and tn > 0
    cube = not has_uv and _cube_mapped(m, i)
    cols = [face, fnorm]
    if has_uv:
        tc = m.mesh_texcoord[ta:ta + tn]
        cols.append(m.mesh_facetexcoord[fa:fa + nf].astype(np.int64).ravel())
    # The distinct (position, normal, texcoord) triples, in order: found as one number per corner
    # (several times quicker than comparing rows).
    spans = [nv + 1, nn + 1, tn + 1][:len(cols)]
    if float(np.prod(spans, dtype=np.float64)) < 2 ** 62:
        key = cols[0].copy()
        for c, n in zip(cols[1:], spans[1:]):
            key = key * n + c
        key, inv = np.unique(key, return_inverse=True)
        uniq = np.empty((len(key), len(cols)), np.int64)
        for j in range(len(cols) - 1, 0, -1):
            key, uniq[:, j] = np.divmod(key, spans[j])
        uniq[:, 0] = key
    else:
        uniq, inv = np.unique(np.stack(cols, 1), axis=0, return_inverse=True)
    out = io.BytesIO()
    out.write(struct.pack("<III", len(uniq), nf, 1 if has_uv or cube else 0))
    out.write(np.asarray(vert[uniq[:, 0]], "<f4").tobytes())
    out.write(np.asarray(norm[uniq[:, 1]], "<f4").tobytes())
    if has_uv:          # MuJoCo counts v from the image's top row, three.js from its bottom
        uv = np.array(tc[uniq[:, 2]], np.float32)
        uv[:, 1] = 1.0 - uv[:, 1]
        out.write(uv.astype("<f4").tobytes())
    elif cube:          # three.js reads v from the image's bottom: face 0 is at the top
        uv = _cube_uv(vert[uniq[:, 0]], norm[uniq[:, 1]])
        uv[:, 1] = 1.0 - uv[:, 1]
        out.write(np.asarray(uv, "<f4").tobytes())
    out.write(np.asarray(inv.reshape(-1, 3), "<u4").tobytes())
    return out.getvalue()


def skin_bin(m, i: int) -> bytes:
    """[nv, nf, has_uv, k] (uint32 x4), rest positions (nv x 3 float32), uvs (nv x 2, if any),
    faces (nf x 3 uint32), then for each vertex k influences: body ids (nv x k int32, -1 for
    none), weights (nv x k float32) and the bodies' bind positions (nv x k x 3 float32).
    A vertex is drawn at rest + sum(w * (body position now - bind position)): the soft objects'
    bones only slide (world._add_soft), so that is MuJoCo's own skinning."""
    va, nv = int(m.skin_vertadr[i]), int(m.skin_vertnum[i])
    fa, nf = int(m.skin_faceadr[i]), int(m.skin_facenum[i])
    ta = int(m.skin_texcoordadr[i])
    infl = [[] for _ in range(nv)]
    for b in range(int(m.skin_boneadr[i]), int(m.skin_boneadr[i]) + int(m.skin_bonenum[i])):
        a, n = int(m.skin_bonevertadr[b]), int(m.skin_bonevertnum[b])
        for v, w in zip(m.skin_bonevertid[a:a + n], m.skin_bonevertweight[a:a + n]):
            infl[int(v)].append((int(m.skin_bonebodyid[b]), float(w), m.skin_bonebindpos[b]))
    k = max(1, max(len(x) for x in infl))
    body = np.full((nv, k), -1, np.int32)
    wt = np.zeros((nv, k), np.float32)
    bind = np.zeros((nv, k, 3), np.float32)
    for v, x in enumerate(infl):
        for j, (bb, w, bp) in enumerate(x):
            body[v, j], wt[v, j], bind[v, j] = bb, w, bp
    out = io.BytesIO()
    out.write(struct.pack("<IIII", nv, nf, 1 if ta >= 0 else 0, k))
    out.write(np.asarray(m.skin_vert[va:va + nv], "<f4").tobytes())
    if ta >= 0:         # v from the bottom, as in mesh_bin
        uv = np.array(m.skin_texcoord[ta:ta + nv], np.float32)
        uv[:, 1] = 1.0 - uv[:, 1]
        out.write(uv.astype("<f4").tobytes())
    out.write(np.asarray(m.skin_face[fa:fa + nf], "<u4").tobytes())
    out.write(body.astype("<i4").tobytes())
    out.write(wt.astype("<f4").tobytes())
    out.write(bind.astype("<f4").tobytes())
    return out.getvalue()


def tex_img(m, i: int) -> bytes:
    """One texture as a picture file for the page's own 3D view: a JPEG (a tenth of a PNG's
    size, so a world's textures arrive in a second instead of ten), or a PNG for a tiny one (a
    few flat colours, where exact values matter and the file is small anyway). The robots'
    cameras don't use these: MuJoCo renders them from the model's own texture data."""
    w, h, c = int(m.tex_width[i]), int(m.tex_height[i]), int(m.tex_nchannel[i])
    a = int(m.tex_adr[i])
    img = np.asarray(m.tex_data[a:a + w * h * c], np.uint8).reshape(h, w, c)
    im = Image.fromarray(img[:, :, :3] if c >= 3 else img[:, :, 0])
    buf = io.BytesIO()
    if w * h >= TEX_JPEG_FROM:
        im.save(buf, format="JPEG", quality=90, subsampling=0)
    else:
        im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def img_type(data: bytes) -> str:
    return "image/jpeg" if data[:2] == b"\xff\xd8" else "image/png"


def tex_hash(m, i: int) -> str:
    w, h, c = int(m.tex_width[i]), int(m.tex_height[i]), int(m.tex_nchannel[i])
    a = int(m.tex_adr[i])
    hh = hashlib.sha1(struct.pack("<III", w, h, c))
    hh.update(m.tex_data[a:a + w * h * c].tobytes())
    return hh.hexdigest()[:16]


# Meshes and textures by content: every session's world shares the robots', tables' and
# objects' meshes, so each is built once for the whole lab and the page keeps it across sessions.
class _Cache:
    def __init__(self, limit: int):
        self.d: collections.OrderedDict[str, bytes] = collections.OrderedDict()
        self.size, self.limit, self.lock = 0, limit, threading.Lock()

    def get(self, key: str, make) -> bytes:
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                return self.d[key]
        data = make()
        with self.lock:
            if key not in self.d:
                self.d[key] = data
                self.size += len(data)
                while self.size > self.limit and len(self.d) > 1:
                    self.size -= len(self.d.popitem(last=False)[1])
        return data


_MESHES, _TEXTURES = _Cache(150 << 20), _Cache(200 << 20)
# Each mesh gzipped on its own, ready to send: the page asks for a world's meshes in a few
# requests, and gzipping those (tens of MB for a kitchen) while it waited took a second or more
# of every request. Made once per lab, ahead of time (warm), on all the lab's CPUs.
_MESHES_GZ = _Cache(400 << 20)
_WARM_THREADS = 4


# Each model's content hashes, worked out once (hashing every mesh and texture of a lab full of
# objects takes seconds): the last few models of every session. Each is held by a weak reference,
# so a model no session uses any more (a scene build makes one per piece it puts down, a few
# hundred MB each in a big kitchen) is freed, not kept here.
_MODELS: collections.OrderedDict = collections.OrderedDict()
_MODELS_LOCK = threading.Lock()


# A rebuild (an object dropped, an undo) makes a new model whose meshes and textures are almost all
# the ones the last model had. Their content hashes are kept by name, size and a small sample of
# the data, so each is worked out once per lab instead of once per rebuild (hashing a big
# kitchen's textures took most of a second). An unnamed one is always hashed in full.
_HASHES: dict[tuple, str] = {}
_HASHES_LOCK = threading.Lock()


def _sample(a: np.ndarray) -> int:
    """A quick checksum of a few spots of a large array (its start, middle and end)."""
    b = a.reshape(-1).view(np.uint8)
    n, k = b.size, 1 << 14
    if n <= 3 * k:
        return zlib.crc32(b.tobytes())
    c = zlib.crc32(b[:k].tobytes())
    c = zlib.crc32(b[n // 2:n // 2 + k].tobytes(), c)
    return zlib.crc32(b[n - k:].tobytes(), c)


def _known(key: tuple, make) -> str:
    if not key[1]:                       # no name: nothing to know it by
        return make()
    with _HASHES_LOCK:
        h = _HASHES.get(key)
    if h is None:
        h = make()
        with _HASHES_LOCK:
            if len(_HASHES) > 20000:
                _HASHES.clear()
            _HASHES[key] = h
    return h


def _mesh_key(m, i: int) -> tuple:
    a, b = int(m.mesh_vertadr[i]), int(m.mesh_vertnum[i])
    fa, fn = int(m.mesh_faceadr[i]), int(m.mesh_facenum[i])
    return ("mesh", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, i) or "", b, fn,
            _sample(m.mesh_vert[a:a + b]), _sample(m.mesh_face[fa:fa + fn]), _cube_mapped(m, i))


def _tex_key(m, i: int) -> tuple:
    w, h, c = int(m.tex_width[i]), int(m.tex_height[i]), int(m.tex_nchannel[i])
    a = int(m.tex_adr[i])
    return ("tex", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXTURE, i) or "", w, h, c,
            _sample(m.tex_data[a:a + w * h * c]))


def _info(m) -> dict:
    with _MODELS_LOCK:
        hit = _MODELS.get(id(m))
        if hit is not None and hit[0]() is m:
            _MODELS.move_to_end(id(m))
            return hit[1]
    mesh = [_known(_mesh_key(m, i), lambda i=i: mesh_hash(m, i)) for i in range(int(m.nmesh))]
    info = {"mesh": mesh, "tex": [_known(_tex_key(m, i), lambda i=i: tex_hash(m, i)) for i in range(int(m.ntex))],
            "index": {h: i for i, h in reversed(list(enumerate(mesh)))}}
    with _MODELS_LOCK:
        for k in [k for k, (ref, _) in _MODELS.items() if ref() is None]:
            del _MODELS[k]
        _MODELS[id(m)] = (weakref.ref(m), info)
        while len(_MODELS) > 48:
            _MODELS.popitem(last=False)
    return info


def mesh_by_hash(m, hashes: list[str]) -> list[bytes | None]:
    """Each named mesh of this model (None for a hash it doesn't have), from the lab's cache."""
    index = _info(m)["index"]
    return [_MESHES.get(h, lambda i=index[h]: mesh_bin(m, i)) if h in index else None for h in hashes]


def mesh_gz_by_hash(m, hashes: list[str]) -> list[bytes | None]:
    """Each named mesh of this model gzipped on its own (None for a hash it doesn't have)."""
    index = _info(m)["index"]

    def one(h):
        return _MESHES_GZ.get(h, lambda: gzip.compress(mesh_bin(m, index[h]), 4)) if h in index else None
    return [one(h) for h in hashes]


def tex_cached(m, i: int) -> bytes:
    return _TEXTURES.get(_info(m)["tex"][i], lambda: tex_img(m, i))


def tex_by_hash(m, wanted: list[tuple[int, str]]) -> list[bytes | None]:
    """Each named texture of this model ((its index in the world that named it, content hash);
    None for one this model doesn't have), from the lab's cache."""
    out = []
    for i, h in wanted:
        j = tex_index(m, h, i)
        out.append(tex_cached(m, j) if j >= 0 else None)
    return out


def tex_index(m, h: str, i: int) -> int:
    """This model's texture with content hash h (i if that is it), else -1."""
    tex = _info(m)["tex"]
    if 0 <= i < len(tex) and tex[i] == h:
        return i
    return tex.index(h) if h in tex else -1


def skin_cached(m, i: int) -> bytes:
    info = _info(m)
    skins = info.setdefault("skins", {})
    if i not in skins:
        skins[i] = skin_bin(m, i)
    return skins[i]


def warm(m):
    """Get everything the page will ask for about this model ready ahead of time: its hashes,
    and its meshes and textures (only the ones not already built for another session). The work
    is numpy's and zlib's, which run side by side on the lab's CPUs."""
    sc = scene(m, 0)
    todo = [lambda h=h: mesh_gz_by_hash(m, [h]) for h in dict.fromkeys(sc["meshhash"].values())]
    todo += [lambda t=t: tex_cached(m, int(t)) for t in sc["texhash"]]
    with concurrent.futures.ThreadPoolExecutor(_WARM_THREADS, thread_name_prefix="warm-3d") as ex:
        for f in [ex.submit(fn) for fn in todo]:
            f.result()
    for sk in sc["skins"]:
        skin_cached(m, sk["id"])


def poses(xpos: np.ndarray, xquat: np.ndarray, extra: dict) -> str:
    """One frame for the stream, as a JSON line (positions and orientations as base64 float32)."""
    return json.dumps({"p": base64.b64encode(np.asarray(xpos, "<f4").tobytes()).decode(),
                       "q": base64.b64encode(np.asarray(xquat, "<f4").tobytes()).decode(), **extra})


# ---------------------------------------------------------------- one library object on its own
# While an object is dragged in from the library the page draws the object itself, at its true
# size and in its own colours, where it would land. Its shapes come from a model of that object
# alone (compiled by world.build, as a drop would add it), kept for the last few objects dragged.
# Its meshes and textures have the same content hashes as in any world, so what the page fetches
# for the preview is already at hand when the object is dropped.
_ITEM_MODELS: collections.OrderedDict = collections.OrderedDict()
_ITEM_LOCKS: dict[str, threading.Lock] = {}
_ITEM_LOCK = threading.Lock()
ITEM_UID = "dragpreview"


def item_model(item: str):
    """(model, scene) for one library object at the origin, turned by 0: its bottom centre at
    (0, 0, 0), as world.Placed puts it. Raises KeyError for an object the library doesn't have."""
    with _ITEM_LOCK:
        hit = _ITEM_MODELS.get(item)
        if hit is not None:
            _ITEM_MODELS.move_to_end(item)
            return hit
        lock = _ITEM_LOCKS.setdefault(item, threading.Lock())
    with lock:                            # two requests for one object build it once
        with _ITEM_LOCK:
            hit = _ITEM_MODELS.get(item)
        if hit is not None:
            return hit
        from . import catalog, world as W
        catalog.item(item)                # KeyError for an unknown object
        m = W.build([W.Placed(ITEM_UID, item, (0.0, 0.0, 0.0))], [])
        hit = (m, item_scene(m))
        with _ITEM_LOCK:
            _ITEM_MODELS[item] = hit
            while len(_ITEM_MODELS) > 24:
                _ITEM_MODELS.popitem(last=False)
            _ITEM_LOCKS.pop(item, None)
        return hit


def item_scene(m: mujoco.MjModel) -> dict:
    """The object's shapes in its own frame (bottom centre at the origin): "geoms" as scene()
    gives them, each with its pose in that frame; "hulls", its collision shapes (simple and
    small, so the page can show the object's outline while the full meshes are on their way);
    and "skins" (a soft object's mesh, at rest)."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    mine = {b for b in range(m.nbody)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(f"obj_{ITEM_UID}")}

    def pose(g, out):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        out["pos"], out["quat"] = _r(d.geom_xpos[g]), _r(q)
        return out

    geoms, hulls = [], []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in mine:
            continue
        x = _geom(m, g)
        if x:
            geoms.append(pose(g, x))
        t = TYPES.get(int(m.geom_type[g]))
        if t and t != "plane" and (m.geom_contype[g] or m.geom_conaffinity[g]):
            hulls.append(pose(g, {"type": t, "size": _r(m.geom_size[g]),
                                  "mesh": int(m.geom_dataid[g]) if t == "mesh" else -1}))
    skins = [x for x in (_skin(m, i) for i in range(m.nskin)) if x]
    meshes = {gg["mesh"] for gg in geoms + hulls if gg["mesh"] >= 0}
    return {"geoms": geoms, "hulls": hulls, "skins": skins,
            "meshhash": {str(i): _info(m)["mesh"][i] for i in meshes},
            "texhash": {str(i): _info(m)["tex"][i] for i in {gg["tex"] for gg in geoms if gg["tex"] >= 0}
                        | {sk["tex"] for sk in skins if sk["tex"] >= 0}}}
