"""Box-by-box replay on cases that can be counted by hand; step 1 of the two-step start; the generator."""
import pytest
from helpers import as_dict, tiny

from railsea.check import check
from railsea.core import buried, kpis, top_first
from railsea.decompose import choose_trains, two_step_start
from railsea.generator import MAX_WAGONS, SIZES, generate
from railsea.mip import build, solve_highs
from railsea.replay import BayStacks, replay, replay_bay


def test_one_box_on_top_must_be_moved():
    b = BayStacks("level", rows=2, tiers=2)
    b.put(5, 2, 1)
    b.put(5, 2, 1)
    b.put(9, 2, 2)                              # lands on top of shipment 1
    assert b.take({1: 2}) == 1
    assert sum(len(s) for s in b.stacks) == 1


def test_level_and_careful_rules():
    """6 slots leaving early cover the 6 stacks, 6 leaving late go on top. Taking the first one
    out puts its cover on a neighbouring stack, where it is in the way again: 6 + 1 moves. Under the careful rule the first 6 use two stacks, the next 6 take empty ones, nothing moves."""
    ev = [(0, 1, 1, 6, 2, 5), (1, 1, 2, 6, 2, 9), (4, 0, 1, 6, 2, 5), (8, 0, 2, 6, 2, 9)]
    assert replay_bay(ev, "level")[0] == 7
    assert replay_bay(ev, "careful")[0] == 0


def test_nothing_moves_when_the_top_leaves_first():
    ev = [(0, 1, 1, 6, 2, 9), (1, 1, 2, 6, 2, 5), (4, 0, 2, 6, 2, 5), (8, 0, 1, 6, 2, 9)]
    assert replay_bay(ev, "level") == (0, 0)


def test_replay_of_a_plan():
    plan = {0: {"bay": 0, "option": "train:0", "moves": {"3": 2}}, 1: {"bay": 0, "option": "train:1", "moves": {"8": 3}},
            2: {"bay": 1, "option": "train:0", "moves": {"4": 2}}, 3: {"bay": 1, "option": "train:1", "moves": {"9": 2}}}
    assert replay(tiny(), plan)["rehandled_slots"] == 0


def test_boxes_leaving_in_the_same_period_do_not_block_each_other():
    ev = [(0, 1, 1, 6, 2, 9), (1, 1, 2, 6, 2, 9), (5, 0, 1, 6, 2, 9), (5, 0, 2, 6, 2, 9)]
    assert replay_bay(ev, "level") == (0, 0)


def test_top_first():
    """Shipments 1 (in from period 0) and 3 (from period 2) share a train and a block: 3 lies on top."""
    plan = {0: {"bay": 0, "option": "train:0", "moves": {"3": 2}}, 1: {"bay": 0, "option": "train:1", "moves": {"8": 3}},
            2: {"bay": 1, "option": "train:0", "moves": {"4": 2}}, 3: {"bay": 0, "option": "train:1", "moves": {"9": 2}}}
    new = top_first(tiny(), plan)
    assert new[3]["moves"] == {"8": 2} and new[1]["moves"] == {"8": 1, "9": 2}
    assert new[2]["moves"] == {"3": 2} and new[0]["moves"] == {"4": 2}
    assert top_first(tiny(), plan, now=9)[1]["moves"] == {"8": 3}         # the past stays as it was
    waits = {**plan, 3: {"bay": 0, "option": "train:1", "moves": {"8": 2}}, 1: {"bay": 0, "option": "train:1", "moves": {"9": 3}}}
    assert top_first(tiny(), waits) == {**waits, 0: new[0], 2: new[2]}    # already in that order


def test_buried_by_hand():
    inst = tiny()
    assert buried(inst, {0: (0, 5), 1: (0, 10), 2: (0, 10), 3: (1, 10)}) == [2]      # 0 leaves before 2
    assert buried(inst, {0: (0, 10), 1: (0, 10), 2: (0, 10), 3: (0, 5)}) == []       # same train; top first
    assert buried(inst, {0: (0, 2), 1: (1, 2), 2: (0, 10), 3: (1, 10)}) == []        # gone before 2 and 3 arrive


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_step_one_is_a_lower_bound(seed):
    inst = generate("small", seed)
    first = choose_trains(inst)
    opt = solve_highs(build(inst), gap=1e-6)["objective"]
    assert first["status"] == "optimal"
    assert 0.5 * opt < first["bound"] <= opt + 1e-3
    plan = two_step_start(inst, first["option"]).plan()
    r = check(as_dict(inst), plan)
    assert r["errors"] == [] and r["cost"] >= opt - 1e-2


def test_leaving_the_rehandling_rows_out_only_lowers_the_optimum():
    for seed in (1, 5):
        inst = generate("small", seed)
        a = solve_highs(build(inst), gap=1e-6)["objective"]
        b = solve_highs(build(inst, rehandle_rows=False), gap=1e-6)["objective"]
        assert b <= a + 1e-3


@pytest.mark.parametrize("size", SIZES)
def test_generated_instances_are_sensible(size):
    for seed in range(1, 6):
        inst = generate(size, seed)
        assert len(inst.shipments) == SIZES[size]["shipments"]
        assert all(4 <= g.n <= 12 and g.size in (1, 2) and g.release < inst.periods for g in inst.shipments)
        assert all(6 <= k.wagons <= MAX_WAGONS and 0 <= k.open < k.close <= inst.periods for k in inst.trains)
        for a in inst.trains:
            for b in inst.trains:
                if a.id < b.id and a.track == b.track:
                    assert a.close <= b.open or b.close <= a.open


def test_kpis_add_up():
    inst = generate("medium", 1)
    k = kpis(inst, two_step_start(inst, choose_trains(inst)["option"]).plan())
    p = inst.params
    assert k["cost"] == pytest.approx(
        p["late_per_box_h"] * k["late_box_h"] + k["road_premium"] + p["truck_per_km"] * k["yard_km"]
        + p["rehandle_each"] * k["rehandles"] + p["kwh_price"] * k["kwh"] + p["hold_per_box"] * k["hold_boxes"], abs=0.1)
