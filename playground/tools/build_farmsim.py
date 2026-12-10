"""Build the objects from David's RoboFarmSim project (farmsim_library.json) for the library.

    python -m playground.tools.build_farmsim simready --workers 4   # the NVIDIA SimReady items
    python -m playground.tools.build_farmsim own [ids ...]          # RoboFarmSim's own models

The SimReady items are fetched from NVIDIA's own packages and converted like every other SimReady
item (tools/build_assets), so they keep NVIDIA's joints, drives, weights and friction. One process
per item; results in build/farmsim_build.jsonl. RoboFarmSim's own models are in tools/farmsim_own.py.
Then test them all: python -m playground.tools.check_farmsim
"""
from __future__ import annotations

import argparse
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

from .. import catalog
from .build_extra import build_one

LOG = pathlib.Path("build/farmsim_build.jsonl")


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["simready", "own"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args(argv)
    if a.what == "simready":
        simready(a.workers, a.timeout, a.ids)
    else:
        from . import farmsim_own
        farmsim_own.main(a.ids)


if __name__ == "__main__":
    main()
