"""Build the objects from David's RoboFarmSim project (farmsim_library.json) for the library.

    python -m playground.tools.build_farmsim simready --workers 4   # the NVIDIA SimReady items
    python -m playground.tools.build_farmsim own [ids ...]          # RoboFarmSim's own models

The SimReady items are fetched from NVIDIA's own packages and converted like every other SimReady
item (tools/build_assets), so they keep NVIDIA's joints, drives, weights and friction. One process
per item; results in build/farmsim_build.jsonl. RoboFarmSim's own models are in tools/farmsim_own.py.
    python -m playground.tools.build_farmsim reweigh                # real weights (farmsim_masses.json)

Then test them all: python -m playground.tools.check_farmsim, and
    python -m playground.tools.build_farmsim finish                 # leave out failures, fix big items
"""
from __future__ import annotations

import argparse
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

from .. import catalog
from .build_extra import build_one

LOG = pathlib.Path("build/farmsim_build.jsonl")
# Real-world weights for items whose stated weight is far from the real thing (a 246 g lime, a 2 g
# bok choy): id -> [kg, why]. The item's own mass distribution is kept, scaled to that weight.
MASSES = pathlib.Path(catalog.__file__).parent / "farmsim_masses.json"


def reweigh(ids: list[str] | None = None):
    """Scale each listed item's masses and inertias (every part alike) to its real weight."""
    table = json.loads(MASSES.read_text())
    for id_, (kg, _why) in table.items():
        if ids and id_ not in ids:
            continue
        f = catalog.ASSETS / id_ / "asset.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        k = kg / m["mass"]
        if abs(k - 1) < 1e-6:
            continue

        def scale(rec):
            if rec.get("mass") is not None:
                rec["mass"] = round(rec["mass"] * k, 6)
            inr = rec.get("inertial")
            if inr:
                inr["mass"] = round(inr["mass"] * k, 6)
                if inr.get("diaginertia"):
                    inr["diaginertia"] = [v * k for v in inr["diaginertia"]]
                if inr.get("fullinertia"):
                    inr["fullinertia"] = [v * k for v in inr["fullinertia"]]
        scale(m)
        for b in m.get("bodies") or []:
            scale(b)
        m["mass"] = round(kg, 6)
        m["weight_note"] = _why
        f.write_text(json.dumps(m, indent=1))
        print(f"{id_}: {kg} kg (x{k:.3g})")


def simready(workers: int, timeout: int, ids: list[str]):
    done = set()
    if LOG.exists():
        done = {json.loads(line)["id"] for line in LOG.read_text().splitlines() if line.strip()}
    todo = [u["id"] for u in catalog.FARMSIM if u["source"] in ("nvidia", "isaac")
            and (not ids or u["id"] in ids) and (ids or u["id"] not in done)
            and not (catalog.ASSETS / u["id"] / "asset.json").exists()]
    print(len(todo), "to build", flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers) as ex, LOG.open("a") as log:
        for n, r in enumerate(ex.map(lambda i: build_one(i, timeout), todo), 1):
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"{n}/{len(todo)} {r['id']} {'ok' if r['ok'] else 'FAILED ' + r['error']} {r['s']}s", flush=True)


BIG, HEAVY = 0.9, 30.0      # m, kg: as tools/finish_extra, anything bigger or heavier stays where it is put


def finish():
    """After the build and the tests (build/farmsim_check.json): leave out what failed (`skip`,
    with why) and fix big or heavy SimReady items in place. RoboFarmSim's own rows keep theirs."""
    f = pathlib.Path("build/farmsim_check.json")
    check = json.loads(f.read_text()) if f.exists() else None      # None: before the tests, only fix big items
    rows = json.loads(catalog.FARMSIM_FILE.read_text())
    for r in rows:
        r.pop("skip", None)
        meta = catalog.ASSETS / r["id"] / "asset.json"
        if not meta.exists():
            r["skip"] = "didn't convert"
        elif check is not None and r["id"] not in check:
            r["skip"] = "not tested"
        elif check is not None and not check[r["id"]]["ok"]:
            r["skip"] = check[r["id"]]["why"][:160]
        if "skip" in r or r["source"] == "farmsim":
            continue
        a = json.loads(meta.read_text())
        r["fixed"] = max(a.get("size") or [0]) > BIG or (a.get("mass") or 0) > HEAVY
    catalog.FARMSIM_FILE.write_text(json.dumps(rows, indent=1) + "\n")
    print(len(rows), "items;", sum("skip" in r for r in rows), "left out;", sum(r["fixed"] for r in rows if "skip" not in r), "fixed")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["simready", "own", "reweigh", "finish"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args(argv)
    if a.what == "simready":
        simready(a.workers, a.timeout, a.ids)
    elif a.what == "reweigh":
        reweigh(a.ids)
    elif a.what == "finish":
        finish()
    else:
        from . import farmsim_own
        farmsim_own.main(a.ids)


if __name__ == "__main__":
    main()
