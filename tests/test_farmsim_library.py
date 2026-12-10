"""RoboFarmSim's models in the library (playground/farmsim_library.json): every row sits in a tab
with a unique label, the built ones carry their source chip, the conveyors run, the clamshell lid
opens and closes, and containers hold what is dropped in. Built items are checked with the same
tests the import used (playground/tools/check_farmsim.py)."""
import pytest

from playground import catalog
from playground.tools.check_farmsim import check

ROWS = [u for u in catalog.FARMSIM if not u.get("skip")]
IDS = [u["id"] for u in ROWS]
BUILT = {it["id"]: it for it in catalog.available()}


def test_rows_are_in_tabs_with_unique_labels():
    assert len(IDS) > 150
    ours = set(IDS)
    mine = [i[2] for i in catalog.ITEMS if i[0] in ours]
    others = {i[2] for i in catalog.ITEMS if i[0] not in ours}
    assert len(set(mine)) == len(mine)
    assert not set(mine) & others, set(mine) & others
    assert len({i[0] for i in catalog.ITEMS}) == len(catalog.ITEMS)
    for u in ROWS:
        assert u["tab"] in catalog.TABS, u["id"]


def test_conveyors_are_registered():
    for c in ("fs_harvest_conveyor", "fs_transfer_conveyor", "fs_wash_conveyor", "nv_conveyor_belt_a08"):
        assert c in catalog.CONVEYORS


def _need(item):
    if item not in BUILT:
        pytest.skip(f"{item} not built here (python -m playground.tools.library pull)")


@pytest.mark.parametrize("item", ["fs_clamshell", "fs_harvest_crate", "fs_harvest_conveyor", "fs_tomato",
                                  "fs_packing_bench", "nv_conveyor_belt_a08"] + IDS[::25])
def test_item_works(item):
    if item not in IDS:
        pytest.skip(f"{item} not in this library")
    _need(item)
    r = check(item)
    assert r["ok"], r.get("why")
