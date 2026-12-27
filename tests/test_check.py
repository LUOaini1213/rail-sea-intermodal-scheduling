"""The checker must notice every kind of broken plan, and price plans the way the design says."""
import copy
from dataclasses import replace

import pytest
from helpers import as_dict, tiny, with_block_lifts

from railsea.check import check
from railsea.core import kpis

LONG = tiny(trains=(tiny().trains[0], replace(tiny().trains[1], wagons=6, payload_t=200.0)))
GOOD = {0: {"bay": 0, "option": "train:0", "moves": {"3": 2}},
        1: {"bay": 0, "option": "train:1", "moves": {"8": 3}},
        2: {"bay": 1, "option": "train:0", "moves": {"4": 2}},
        3: {"bay": 1, "option": "train:1", "moves": {"9": 2}}}


def errors(plan, inst=None, **kw):
    return check(as_dict(inst or tiny()), plan, **kw)["errors"]


def changed(g, **kw):
    p = copy.deepcopy(GOOD)
    p[g].update(kw)
    return p


def test_good_plan_passes():
    assert errors(GOOD) == []


def test_cost_by_hand():
    """Lateness: shipment 0 arrives at hour 20 (on time), 1 at hour 30 (on time), 2 at hour 20,
    3 at hour 30. Nothing late, no road, nothing buried, so only yard km and energy cost money."""
    km = 5 * 2 * (0.3 + 1.5) + 4 * 2 * (0.35 + 1.55)
    kwh = km * 1.52 + 9 * 3 * 2.75
    r = check(as_dict(tiny()), GOOD)
    assert r["cost"] == pytest.approx(10 * km + 0.8 * kwh)
    assert r["kwh"] == pytest.approx(kwh)
    assert kpis(tiny(), GOOD)["cost"] == pytest.approx(r["cost"], abs=1e-3)


def test_road_and_late_cost_by_hand():
    """Shipment 0 (2 boxes of 40 ft) by road in period 2: leaves hour 6, there at hour 12, not late.
    Road 300 + 7*300, rail 680 + 2.7*300: premium 910 per box. Shipment 2 on train 1 arrives at
    hour 30, wanted at 24: 2 boxes x 6 h."""
    p = changed(0, option="road:2", moves={"2": 2})
    p[2] = {"bay": 1, "option": "train:1", "moves": {"9": 2}}
    p[3]["moves"] = {"8": 1, "9": 1}
    r = check(as_dict(LONG), p)
    assert r["errors"] == []
    assert r["road_premium"] == pytest.approx(2 * 910)
    assert r["late_box_h"] == pytest.approx(12)


def test_buried_shipment_is_charged():
    """Shipment 2 arrives on top of shipment 0 in bay 0 and leaves later: 0.8 x 2 boxes are moved."""
    p = changed(2, bay=0, option="train:1", moves={"9": 2})
    p[3]["moves"] = {"8": 1, "9": 1}
    p[1]["bay"] = 1
    p[1]["moves"] = {"8": 3}
    p[3]["bay"] = 2
    r = check(as_dict(LONG), p)
    assert r["errors"] == []
    assert r["rehandles"] == pytest.approx(1.6)
    assert kpis(LONG, p)["rehandles"] == pytest.approx(1.6)


@pytest.mark.parametrize("plan, words", [
    (changed(0, moves={"3": 1}), "of 2 boxes leave"),
    (changed(0, moves={"5": 2}), "outside the window"),
    (changed(2, moves={"3": 1, "4": 1}, option="train:1"), "outside the window"),
    (changed(0, option="train:9"), "unknown train"),
    (changed(0, bay=77), "unknown bay"),
    (changed(0, option="boat:1"), "unknown option"),
    (changed(0, option="road:3"), None),
    (changed(0, option="road:2"), "another period"),
    (changed(0, option="hold"), "held shipment has moves"),
    (changed(0, moves={"3": 1.5, "4": 0.5}), "whole boxes"),
])
def test_single_plan_errors(plan, words):
    e = errors(plan)
    assert (e == []) if words is None else any(words in x for x in e), e


def test_missing_shipment():
    p = copy.deepcopy(GOOD)
    del p[3]
    assert errors(p)


def test_leaving_before_arrival():
    assert any("before it is available" in x for x in errors(changed(2, option="road:2", moves={"2": 2})))


def test_train_length_and_weight():
    p = changed(1, option="train:0", moves={"4": 3})     # 4 + 6 + 2 = 12 TEU on 4 wagons
    e = errors(p)
    assert any("12 TEU on 4 wagons" in x for x in e)
    assert any("limit 130.0 t" in x for x in e)


def test_bay_space():
    p = changed(1, bay=1)                                # 6 + 2 + 4 TEU in a bay for 8
    assert any("bay 1, period 2: 12 TEU, room for 8" in x for x in errors(p))


def test_lift_track_and_truck_limits():
    assert any("block 0, period 3" in x for x in errors(GOOD, with_block_lifts(tiny(), (6, 6, 6, 1) + (6,) * 8)))
    assert any("track side, period 8" in x for x in errors(GOOD, tiny(rail_lifts=(2,) * 12)))
    assert any("yard trucks, period 8" in x for x in errors(GOOD, tiny(truck_min=(40.0,) * 12)))


def test_wrong_destination():
    d = as_dict(tiny())
    d["dests"].append({"id": 1, "name": "乙站", "km": 500, "road_h": 10})
    d["trains"][0]["dest"] = 1
    assert any("goes elsewhere" in x for x in check(d, GOOD)["errors"])


def test_replan_rules():
    """At period 4 shipment 0 has left, 2 is in the yard, and 1 is in the yard."""
    assert errors(GOOD, now=4, before=GOOD) == []
    assert any("already happened" in x for x in errors(changed(0, moves={"4": 2}), now=4, before=GOOD))
    assert any("changes bay" in x for x in errors(changed(1, bay=2), now=4, before=GOOD))
    half = changed(0, moves={"3": 1, "4": 1})
    moved = copy.deepcopy(half)
    moved[0].update(option="train:1", moves={"3": 1, "8": 1})
    assert any("partly loaded" in x for x in errors(moved, now=4, before=half))
