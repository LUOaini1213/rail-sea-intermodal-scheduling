"""Events, the push-back repair and the re-optimisation."""
from dataclasses import replace

import pytest
from helpers import as_dict, tiny

from railsea.alns import search
from railsea.check import check
from railsea.core import kpis
from railsea.generator import generate
from railsea.replan import (Event, apply_event, changes, frozen, priced, random_event, reoptimise,
                            reoptimise_exact, repair_state)

PLAN = {0: {"bay": 0, "option": "train:0", "moves": {"3": 2}},
        1: {"bay": 0, "option": "train:1", "moves": {"8": 3}},
        2: {"bay": 1, "option": "train:0", "moves": {"4": 2}},
        3: {"bay": 1, "option": "train:1", "moves": {"9": 2}}}


def test_events_change_only_what_they_should():
    inst = tiny()
    a = apply_event(inst, PLAN, Event("ship", 1, 0, 3))
    assert [g.release for g in a.shipments] == [0, 0, 5, 5]
    assert a.trains == inst.trains and a.periods == inst.periods + 8 == len(a.rail_lifts)
    b = apply_event(inst, PLAN, Event("train", 0, 3, 2))
    assert [(k.open, k.close) for k in b.trains] == [(5, 7), (8, 10)]
    c = apply_event(inst, PLAN, Event("block", 0, 5, 3))
    assert c.blocks[0].lifts[4:9] == (6, 0, 0, 0, 6)


def test_block_event_lets_started_shipments_finish():
    plan = {**PLAN, 0: {"bay": 0, "option": "train:0", "moves": {"3": 1, "4": 1}}}
    c = apply_event(tiny(), plan, Event("block", 0, 4, 2))
    assert c.blocks[0].lifts[4] == 1 and c.blocks[0].lifts[5] == 0


def test_frozen():
    f = frozen(tiny(), PLAN, 4)
    assert f["fixed_bay"] == {0: 0, 1: 0, 2: 1, 3: 1}
    assert f["fixed_opt"] == {0: "train:0"} and f["done"] == {0: {3: 2}}


def test_repair_keeps_everything_when_nothing_is_in_the_way():
    ev = Event("train", 1, 8, 2)                    # nothing else is affected, everyone can wait
    new = apply_event(tiny(), PLAN, ev)
    after = repair_state(new, PLAN, ev).plan()
    assert changes(new, PLAN, after, ev.now) == {"boxes_changed_way": 0, "boxes_changed_bay": 0}
    assert check(as_dict(new), after, ev.now, PLAN)["errors"] == []
    # still 3 boxes in the first hour of loading and 2 in the next, two periods later than planned;
    # shipment 3 lies on top, so it goes first
    assert after[3]["moves"] == {"10": 2} and after[1]["moves"] == {"10": 1, "11": 2}


def test_repair_takes_next_train_when_the_first_is_missed():
    ev = Event("ship", 1, 0, 3)                     # boxes now come in period 5, train 0 leaves then
    new = apply_event(tiny(trains=(tiny().trains[0], replace(tiny().trains[1], wagons=6))), PLAN, ev)
    after = repair_state(new, PLAN, ev).plan()
    assert after[2]["option"] == "train:1"
    assert after[0] == PLAN[0]
    assert changes(new, PLAN, after, ev.now)["boxes_changed_way"] == 2


def test_repair_falls_back_to_road():
    ev = Event("ship", 1, 0, 3)
    new = apply_event(tiny(), PLAN, ev)             # train 1 has 5 wagons: 6 + 4 TEU, full
    after = repair_state(new, PLAN, ev).plan()
    assert after[2]["option"].startswith("road")


@pytest.mark.parametrize("kind", ["ship", "train", "block"])
@pytest.mark.parametrize("size, seed", [("small", 2), ("small", 5), ("medium", 3)])
def test_replans_obey_every_limit(kind, size, seed):
    inst = generate(size, seed)
    base = search(inst, 0, 60)["state"].plan()
    for q in (1, 2):
        ev = random_event(inst, base, kind, q)
        new = apply_event(inst, base, ev)
        d = as_dict(new)
        fix = repair_state(new, base, ev).plan()
        assert check(d, fix, ev.now, base)["errors"] == []
        for f in (0, 1):
            p = reoptimise(new, base, ev, f, 0, 40)
            r = check(d, p, ev.now, base)
            assert r["errors"] == []
            assert r["cost"] == pytest.approx(kpis(new, p)["cost"], abs=1e-2)
            assert priced(new, base, p, ev.now, f) <= priced(new, base, fix, ev.now, f) + 1e-6


@pytest.mark.parametrize("kind", ["ship", "train", "block"])
def test_exact_replan_is_a_lower_limit_for_the_search(kind):
    inst = generate("small", 2)
    base = search(inst, 0, 200)["state"].plan()
    ev = random_event(inst, base, kind, 1)
    new = apply_event(inst, base, ev)
    x = reoptimise_exact(new, base, ev, 1)
    assert x["status"] == "optimal"
    assert check(as_dict(new), x["plan"], ev.now, base)["errors"] == []
    assert x["objective"] == pytest.approx(priced(new, base, x["plan"], ev.now, 1), abs=1e-2)
    got = priced(new, base, reoptimise(new, base, ev, 1, 0, 300), ev.now, 1)
    assert x["objective"] - 1e-2 <= got <= 1.05 * x["objective"]


def test_a_price_on_changes_reduces_changes():
    """On this case changing plans pays, and a very high price stops it."""
    inst = generate("small", 2)
    base = search(inst, 0, 300)["state"].plan()
    ev = Event("ship", 1, 6, 4)
    new = apply_event(inst, base, ev)
    free = reoptimise(new, base, ev, 0, 0, 300)
    dear = reoptimise(new, base, ev, 1000, 0, 300)
    n = lambda p: sum(changes(new, base, p, ev.now).values())
    assert n(dear) < n(free)
    assert kpis(new, free)["cost"] < kpis(new, dear)["cost"]


def test_random_events_are_in_range_and_repeatable():
    inst = generate("medium", 1)
    base = search(inst, 0, 20)["state"].plan()
    for kind in ("ship", "train", "block"):
        for q in range(1, 20):
            ev = random_event(inst, base, kind, q)
            assert ev == random_event(inst, base, kind, q)
            assert (3 if kind == "block" else 2) <= ev.length <= 6
            assert ev.now >= 0
            if kind == "ship":
                assert ev.now == max(0, inst.ships[ev.target]["eta"] - 2) and ev.target >= 1
            if kind == "train":
                assert ev.now == inst.trains[ev.target].open


@pytest.mark.parametrize("size, seed", [("small", 1), ("small", 4), ("medium", 1), ("medium", 5), ("large", 2)])
def test_no_event_no_change(size, seed):
    """The push-back repair must return the published plan untouched when nothing happened."""
    inst = generate(size, seed)
    base = search(inst, 0, 30)["state"].plan()
    ev = Event("none", -1, 0, 0)
    new = apply_event(inst, base, ev)
    assert (new.shipments, new.trains, new.truck_min[:inst.periods]) == (inst.shipments, inst.trains, inst.truck_min)
    assert repair_state(new, base, ev).plan() == base
    assert kpis(new, base)["cost"] == kpis(inst, base)["cost"]


def test_repair_leaves_unaffected_shipments_alone():
    """Only shipments of the late ship, or those pushed aside by them, may change."""
    inst = generate("medium", 1)
    base = search(inst, 0, 60)["state"].plan()
    last = len(inst.ships) - 1
    ev = Event("ship", last, inst.ships[last]["eta"] - 2, 1)
    new = apply_event(inst, base, ev)
    after = repair_state(new, base, ev).plan()
    for g in inst.shipments:
        if g.ship != last:
            assert (after[g.id]["bay"], after[g.id]["option"]) == (base[g.id]["bay"], base[g.id]["option"])


def test_published_road_pickup_stays_on_offer():
    inst = tiny()
    plan = {**PLAN, 3: {"bay": 1, "option": "road:7", "moves": {"7": 2}}}
    ev = Event("train", 1, 6, 2)
    new = apply_event(inst, plan, ev)
    after = repair_state(new, plan, ev).plan()
    assert after[3] == plan[3]
    assert check(as_dict(new), after, ev.now, plan)["errors"] == []
