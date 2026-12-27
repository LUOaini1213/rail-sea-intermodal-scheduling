"""Exact model against enumeration, against a second model and against COPT; heuristics stay legal."""
import json
from dataclasses import replace
from functools import lru_cache

import pytest
from helpers import as_dict, tiny, with_block_lifts

from railsea.alns import search
from railsea.check import check
from railsea.core import Shipment, kpis
from railsea.cpsat import solve_cpsat
from railsea.enumerate import best_by_enumeration
from railsea.generator import generate
from railsea.mip import build, solve_copt, solve_highs, to_plan
from railsea.rules import RULES, order_of_arrival, place_first_train, run_rule
from railsea.state import State


def exact(inst):
    b = build(inst)
    r = solve_highs(b, gap=1e-7)
    assert r["status"] == "optimal"
    return r["objective"], to_plan(b, r["x"])


def three(inst):
    """First three shipments only, to keep the enumeration short."""
    return replace(inst, shipments=inst.shipments[:3])


CASES = {
    "plain": lambda: three(tiny()),
    "first train too short": lambda: three(tiny(trains=(replace(tiny().trains[0], wagons=2), tiny().trains[1]))),
    "first train too light": lambda: three(tiny(trains=(replace(tiny().trains[0], payload_t=45.0), tiny().trains[1]))),
    "slow yard machine": lambda: three(with_block_lifts(tiny(), (5, 5, 5, 2, 1, 5, 5, 5, 2, 2, 5, 5))),
    "slow track side": lambda: three(tiny(rail_lifts=(1, 1, 1, 1, 0) + (1,) * 7)),
    "few trucks": lambda: three(tiny(truck_min=(30.0,) * 3 + (16.0,) * 9)),
    "tight bays": lambda: three(tiny(bays=(replace(tiny().bays[0], teu=8), replace(tiny().bays[1], teu=6), tiny().bays[2]))),
    "one bay, burying pays": lambda: three(tiny(
        bays=(tiny().bays[0], replace(tiny().bays[1], teu=2), tiny().bays[2]),
        shipments=(replace(tiny().shipments[0], due_h=20.0), Shipment(1, 1, 0, 2, 3, 20.0, 2, 90.0),
                   Shipment(2, 1, 0, 2, 1, 20.0, 2, 90.0)),
        trains=(replace(tiny().trains[0], wagons=2), tiny().trains[1]))),
    "road is worth it": lambda: three(tiny(
        shipments=tuple(replace(g, due_h=g.release * 2 + 9.0) for g in tiny().shipments),
        params={**tiny().params, "late_per_box_h": 200.0})),
}


@lru_cache(maxsize=None)
def reference(name):
    inst = CASES[name]()
    cost, _, tried = best_by_enumeration(inst, as_dict(inst))
    return cost, tried


@pytest.mark.parametrize("name", CASES)
def test_exact_matches_enumeration(name):
    inst = CASES[name]()
    want, tried = reference(name)
    got, plan = exact(inst)
    assert tried > 500
    assert got == pytest.approx(want, abs=1e-3)
    r = check(as_dict(inst), plan)
    assert r["errors"] == [] and r["cost"] == pytest.approx(want, abs=1e-3)


def test_the_enumerated_cases_really_differ():
    """Each limit must matter somewhere, otherwise the comparison above proves little."""
    best = {k: round(reference(k)[0], 2) for k in CASES}
    assert len(set(best.values())) >= 7, best
    _, plan = exact(CASES["one bay, burying pays"]())
    assert kpis(CASES["one bay, burying pays"](), plan)["rehandles"] > 0
    _, plan = exact(CASES["road is worth it"]())
    assert kpis(CASES["road is worth it"](), plan)["road_boxes"] > 0


@pytest.mark.parametrize("seed", [2, 4, 5])
def test_exact_matches_second_model(seed):
    inst = generate("small", seed)
    a, _ = exact(inst)
    c = solve_cpsat(inst, 60)
    assert c["status"] == "OPTIMAL"
    assert c["objective"] == pytest.approx(a, abs=0.2)
    assert check(as_dict(inst), c["plan"])["errors"] == []


def test_second_model_on_tight_cases():
    for name in ("slow yard machine", "few trucks", "one bay, burying pays", "road is worth it"):
        inst = CASES[name]()
        assert solve_cpsat(inst, 60)["objective"] == pytest.approx(exact(inst)[0], abs=0.1), name


def test_same_model_in_copt():
    pytest.importorskip("coptpy")
    b = build(tiny())
    r = solve_copt(b)
    assert r["status"] == "optimal"
    assert r["objective"] == pytest.approx(solve_highs(b, gap=1e-7)["objective"], abs=1e-2)


@pytest.mark.parametrize("size, seed", [("small", 1), ("small", 5), ("medium", 1), ("medium", 4), ("large", 3)])
def test_rules_and_search_obey_every_limit(size, seed):
    inst = generate(size, seed)
    d = as_dict(inst)
    costs = []
    for plan in (*(run_rule(inst, m) for m in RULES), search(inst, 1, 40 if size != "small" else 300)["state"].plan()):
        r = check(d, plan)
        assert r["errors"] == []
        assert r["cost"] == pytest.approx(kpis(inst, plan)["cost"], abs=1e-2)
        costs.append(r["cost"])
    assert costs[-1] <= costs[list(RULES).index("greedy")] + 1e-6      # that is where this search starts


def test_search_total_equals_checker():
    inst = generate("medium", 2)
    r = search(inst, 3, 60)
    assert r["cost"] == pytest.approx(check(as_dict(inst), r["state"].plan())["cost"], abs=1e-2)


def test_search_reaches_the_optimum_on_small():
    for seed in (1, 2, 5):
        inst = generate("small", seed)
        best = min(search(inst, s, 400)["cost"] for s in range(3))
        opt, _ = exact(inst)
        assert opt - 1e-3 <= best <= 1.01 * opt


def test_search_is_repeatable():
    inst = generate("small", 3)
    assert search(inst, 7, 150)["state"].plan() == search(inst, 7, 150)["state"].plan()


def test_first_come_takes_first_train_and_nearest_bay():
    plan = run_rule(tiny(), "first_come")
    assert plan[0]["option"] == "train:0" and plan[0]["bay"] == 0
    assert plan[1]["option"] == "train:1"          # 4 TEU already on, 6 more do not fit on 4 wagons
    assert plan[2]["option"] == "train:0"


def test_hold_only_when_nothing_else():
    """Without trains and with road pickup after the horizon everything is held, at a high price."""
    inst = tiny(trains=(), params={**tiny().params, "road_offsets": [50]})
    obj, plan = exact(inst)
    assert {r["option"] for r in plan.values()} == {"hold"}
    assert obj > 9 * 8000


def test_json_round_trip():
    from railsea.core import from_dict
    inst = generate("small", 1)
    assert from_dict(json.loads(inst.to_json())) == inst


def test_a_train_that_leaves_too_soon_is_not_offered():
    """Boxes that arrive in period 4 can be moved from period 5 on; train 0 leaves at the start of 5."""
    g = replace(tiny().shipments[0], release=4)
    assert [o.key for o in tiny().options(g) if o.kind == "train"] == ["train:1"]
    assert [o.key for o in tiny().options(replace(g, release=3)) if o.kind == "train"] == ["train:0", "train:1"]


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_running_total_counts_rehandling(seed):
    """The rule's plans do bury boxes; the running total must agree with the checker after every step."""
    inst = generate("medium", seed)
    st = State(inst)
    for g in order_of_arrival(inst):
        place_first_train(st, g, cheap_bay=False)
    plan = st.plan()
    assert kpis(inst, plan)["rehandles"] > 0
    assert st.total() == pytest.approx(check(as_dict(inst), plan)["cost"], abs=1e-2)
    for g in (3, 17, 30, 9):                    # take out and put back somewhere else
        st.remove(g)
        best = st.cheapest(g, st.delta(g))
        before = st.total()
        st.place(g, best[1], best[2])
        assert st.total() - before == pytest.approx(best[0], abs=1e-6)
    assert st.total() == pytest.approx(check(as_dict(inst), st.plan())["cost"], abs=1e-2)
