"""Draws the Space mode sky: the view from low Earth orbit (400 km up, like the International
Space Station), Earth below with its thin blue air at the horizon, the Sun, and stars.

    python -m playground.tools.make_space_sky [blue_marble.jpg]

Writes
  playground/textures/space_sky/{right,left,up,down,front,back}.png   MuJoCo's skybox, one file a
      side (the <texture type="skybox" fileright=...> form in MuJoCo's XML reference), seen by the
      robots' cameras and the run videos;
  playground/static/space_sky.jpg   the same sky as one panorama for the browser's 3D view
      (mapped onto a sphere around the camera, view3d.js);
  playground/textures/space_deck.png   the deck plating robots and stations stand on in Space.

Earth's surface is NASA's Blue Marble (public domain, NASA Earth Observatory; Wikimedia Commons
"Whole world - land and oceans 12000.jpg"); the clouds, air glow and stars are drawn here from a
fixed seed, so running it again gives the same files.
"""
from __future__ import annotations

import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SKY_DIR = ROOT / "textures" / "space_sky"
PANO = ROOT / "static" / "space_sky.jpg"
DECK = ROOT / "textures" / "space_deck.png"
BLUE_MARBLE = "https://commons.wikimedia.org/wiki/Special:FilePath/Whole_world_-_land_and_oceans_12000.jpg?width=4096"

R_EARTH = 6371.0        # km
ALT = 420.0             # km, the ISS's height
# Where the Sun is (world frame, z up): high on one side, so Earth below is in daylight with
# the night side's edge toward the far horizon. world.py lights the scene from the same way.
SUN = np.array([0.55, -0.45, 0.70])
SUN /= np.linalg.norm(SUN)
NADIR_LAT, NADIR_LON = 27.0, 22.0      # straight below: the Sahara, the Mediterranean and the Nile
HEADING = math.radians(35)             # how Earth is turned about the vertical

# MuJoCo's skybox sides, as found by rendering a marked cube with MuJoCo 4: the side's centre
# direction, and the world directions its image's columns (u) and rows (v) run along.
FACES = {
    "right": ((1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "left": ((-1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "back": ((0, 1, 0), (-1, 0, 0), (0, 0, -1)),
    "front": ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
    "up": ((0, 0, 1), (1, 0, 0), (0, -1, 0)),
    "down": ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
}


# ---------------------------------------------------------------- noise


def _hash(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFFFF).astype(np.float64) / 0xFFFFFF


def _vnoise(p, seed):
    """3D value noise in [0, 1], smooth (trilinear between lattice values, smoothstep)."""
    f = np.floor(p)
    t = p - f
    t = t * t * (3 - 2 * t)
    i = f.astype(np.int64)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((t[..., 0] if dx else 1 - t[..., 0]) * (t[..., 1] if dy else 1 - t[..., 1])
                     * (t[..., 2] if dz else 1 - t[..., 2]))
                out = out + w * _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out


def _fbm(p, octaves, seed):
    a, s, tot = 0.5, 1.0, 0.0
    out = 0.0
    for o in range(octaves):
        out = out + a * _vnoise(p * s, seed + o)
        tot += a
        a *= 0.5
        s *= 2.03
    return out / tot


# ---------------------------------------------------------------- the sky


def _earth_frame():
    """The rotation from world directions to Earth's (x to lat 0 lon 0, z to the north pole),
    with the nadir (world -z) at NADIR_LAT, NADIR_LON."""
    la, lo = math.radians(NADIR_LAT), math.radians(NADIR_LON)
    up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])  # Earth's up there
    north = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
    east = np.cross(north, up)
    # world x, y, z (z up) to Earth: z -> up, x/y -> east/north turned by HEADING
    c, s = math.cos(HEADING), math.sin(HEADING)
    ex = c * east + s * north
    ey = -s * east + c * north
    return np.stack([ex, ey, up], axis=1)      # columns: where world x, y, z point in Earth's frame


def shade(d: np.ndarray, earth_img: np.ndarray) -> np.ndarray:
    """The colour (linear 0-1 RGB) seen along each unit direction d (..., 3), world frame z up."""
    shape = d.shape[:-1]
    d = d.reshape(-1, 3)
    col = np.zeros_like(d)
    # stars: one may sit in each cell of a fine grid over directions; brightness falls off
    # around its spot, so each is a point a pixel or two across
    K = 260.0
    g = d * K
    cell = np.floor(g)
    ci = cell.astype(np.int64)
    has = _hash(ci[:, 0], ci[:, 1], ci[:, 2], 11) < 0.028
    off = np.stack([_hash(ci[:, 0], ci[:, 1], ci[:, 2], 12 + k) for k in range(3)], 1) * 0.6 + 0.2
    dist = np.linalg.norm(g - (cell + off), axis=1)
    mag = _hash(ci[:, 0], ci[:, 1], ci[:, 2], 20) ** 6
    tint = np.stack([np.ones(len(d)), 0.92 + 0.08 * _hash(ci[:, 0], ci[:, 1], ci[:, 2], 21),
                     0.85 + 0.25 * _hash(ci[:, 0], ci[:, 1], ci[:, 2], 22)], 1)
    star = has * (0.15 + 1.6 * mag) * np.exp(-(dist / 0.11) ** 2)
    col += star[:, None] * tint
    # the Milky Way: a faint band of haze across the sky
    band = np.array([0.35, 0.8, 0.48])
    band /= np.linalg.norm(band)
    mw = np.exp(-(d @ band / 0.14) ** 2) * np.clip(_fbm(d * 9, 5, 40) * 1.6 - 0.45, 0, 1) ** 1.5
    col += mw[:, None] * np.array([0.010, 0.0095, 0.013])
    # the Sun and its glare
    cs = d @ SUN
    ang = np.arccos(np.clip(cs, -1, 1))
    col += (np.exp(-(ang / 0.0085) ** 4) * 6.0 + np.exp(-ang / 0.06) * 0.45 + np.exp(-ang / 0.25) * 0.08)[:, None] \
        * np.array([1.0, 0.96, 0.88])
    # Earth: a sphere R_EARTH across, its centre R_EARTH + ALT straight below the viewer
    o = np.array([0, 0, R_EARTH + ALT])                   # viewer, from Earth's centre
    b = d @ o
    c = o @ o - R_EARTH ** 2
    disc = b * b - c
    hit = (disc > 0) & (b < 0)
    t = -b - np.sqrt(np.maximum(disc, 0))
    p = o + d * t[:, None]
    n = p / R_EARTH
    E = _earth_frame()
    ne = n @ E.T                                           # the surface point in Earth's frame
    lat = np.arcsin(np.clip(ne[:, 2], -1, 1))
    lon = np.arctan2(ne[:, 1], ne[:, 0])
    H, W = earth_img.shape[:2]
    fx = (lon / (2 * math.pi) + 0.5) * W - 0.5             # bilinear, so it doesn't look blocky
    fy = np.clip((0.5 - lat / math.pi) * H - 0.5, 0, H - 1.001)
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ax, ay = (fx - x0)[:, None], (fy - y0)[:, None]
    x0 %= W
    x1, y1 = (x0 + 1) % W, y0 + 1
    surf = ((earth_img[y0, x0] * (1 - ax) + earth_img[y0, x1] * ax) * (1 - ay)
            + (earth_img[y1, x0] * (1 - ax) + earth_img[y1, x1] * ax) * ay)
    # clouds: soft noise over the globe, streaked east-west
    q = ne * np.array([7.0, 7.0, 11.0])
    cl = _fbm(q + 3.0 * _fbm(q * 0.5, 3, 7)[:, None], 6, 3)
    cl = np.clip((cl - 0.47) * 3.2, 0, 1) ** 1.3 * 0.9
    surf = surf * (1 - cl[:, None]) + cl[:, None] * np.array([0.95, 0.96, 0.98])
    sun = np.clip(n @ SUN, 0, 1)
    light = 0.03 + 0.97 * np.clip(sun * 1.25, 0, 1) ** 0.8
    view = np.clip(-(d * n).sum(1), 0, 1)                 # 1 straight down, 0 at the horizon
    air = (1 - view) ** 4                                  # more air toward the horizon
    earth = (surf * 0.8 * light[:, None] * (1 - 0.5 * air[:, None])
             + (0.06 + 0.5 * air[:, None]) * np.array([0.30, 0.52, 1.0]) * light[:, None])
    col = np.where(hit[:, None], earth, col)
    # the air's thin blue line along the horizon, above Earth's edge
    closest = np.sqrt(np.maximum(o @ o - np.minimum(b, 0) ** 2, 0)) - R_EARTH   # km above the surface
    lit = np.clip((d + SUN) @ SUN * 0.8 + 0.3, 0.15, 1)
    glow = np.where(~hit, np.exp(-np.maximum(closest, 0) / 9.0) * 1.1, 0) * lit
    col += glow[:, None] * np.array([0.25, 0.5, 1.0])
    return np.clip(col, 0, None).reshape(*shape, 3)


def _to_img(rgb: np.ndarray) -> Image.Image:
    """Linear colour to an sRGB picture, with a soft roll-off for the bright Sun."""
    x = rgb / (1 + 0.25 * rgb)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 1e-9, None), 1 / 2.4) - 0.055)
    return Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))


def _rows(fn, h, w, step=128):
    out = np.zeros((h, w, 3))
    for r in range(0, h, step):
        out[r:r + step] = fn(r, min(h, r + step))
    return out


def faces(earth_img, size=1024):
    SKY_DIR.mkdir(parents=True, exist_ok=True)
    for name, (c, u, v) in FACES.items():
        c, u, v = map(np.array, (c, u, v))

        def fn(r0, r1):
            s = (np.arange(size) + 0.5) / size * 2 - 1
            t = (np.arange(r0, r1) + 0.5) / size * 2 - 1
            d = c + s[None, :, None] * u + t[:, None, None] * v
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            return shade(d, earth_img)
        _to_img(_rows(fn, size, size)).save(SKY_DIR / f"{name}.png", optimize=True)
        print("wrote", SKY_DIR / f"{name}.png")


def panorama(earth_img, w=4096):
    """The sky as one picture for a three.js SphereGeometry turned +90 degrees about x (z up):
    column u, row v look along (-cos 2pi u sin pi v, -sin 2pi u sin pi v, cos pi v)."""
    h = w // 2

    def fn(r0, r1):
        u = (np.arange(w) + 0.5) / w
        v = (np.arange(r0, r1) + 0.5) / h
        U, Vv = np.meshgrid(u, v)
        d = np.stack([-np.cos(2 * np.pi * U) * np.sin(np.pi * Vv), -np.sin(2 * np.pi * U) * np.sin(np.pi * Vv),
                      np.cos(np.pi * Vv)], -1)
        return shade(d, earth_img)
    _to_img(_rows(fn, h, w)).save(PANO, quality=88, optimize=True, progressive=True)
    print("wrote", PANO)


def deck(seed=5):
    """Deck plating: 1 m square grey aluminium panels with seams, rivets and handrail sockets,
    a 2 x 2 m patch that repeats."""
    rng = np.random.default_rng(seed)
    N = 1024
    base = 0.47 + 0.035 * rng.standard_normal((N, N))
    img = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    img = Image.merge("RGB", [img.point(lambda x: int(x * 0.96)), img.point(lambda x: int(x * 0.98)), img])
    dr = ImageDraw.Draw(img)
    P = N // 2                                   # px a panel
    for i in range(3):
        for y in (i * P - 2, i * P - 1, i * P, i * P + 1):
            dr.line([(0, y), (N, y)], fill=(58, 60, 64))
            dr.line([(y, 0), (y, N)], fill=(58, 60, 64))
    for px0 in (0, P):
        for py0 in (0, P):
            for k in range(1, 8):
                for (x, y) in ((px0 + k * P // 8, py0 + 14), (px0 + k * P // 8, py0 + P - 14),
                               (px0 + 14, py0 + k * P // 8), (px0 + P - 14, py0 + k * P // 8)):
                    dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(150, 152, 156), outline=(80, 82, 86))
            cx, cy = px0 + P // 2, py0 + P // 2           # a handrail socket in each panel's middle
            dr.rectangle([cx - 26, cy - 26, cx + 26, cy + 26], outline=(200, 170, 40), width=5)
            dr.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(40, 42, 46))
    DECK.parent.mkdir(parents=True, exist_ok=True)
    img.save(DECK, optimize=True)
    print("wrote", DECK)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    src = Path(argv[0]) if argv else Path("/tmp/blue_marble.jpg")
    if not src.exists():
        req = urllib.request.Request(BLUE_MARBLE, headers={"User-Agent": "playground-build"})
        src.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    im = np.asarray(Image.open(src).convert("RGB")).astype(np.float64) / 255.0
    earth = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)    # to linear
    deck()
    faces(earth)
    panorama(earth)


if __name__ == "__main__":
    main()
