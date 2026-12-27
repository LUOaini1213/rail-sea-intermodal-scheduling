"""The simple rules on cases that can be followed by hand, and the scripts that report them."""
import os
import statistics as stat
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import run_experiments
from helpers import as_dict, tiny

from railsea.check import check
from railsea.core import Bay
from railsea.generator import generate
from railsea.replan import Event, apply_event, changes, repair_state
from railsea.rules import CHOICES, ORDERS, RULES, in_order, rule_state, run_rule

ROOT = Path(__file__).resolve().parents[1]


def test_orders_by_hand():
    """Wanted at hours 20, 40, 24, 60; shipments 0 and 1 come with ship 0, 2 and 3 with ship 1."""
    inst = tiny()
    assert in_order(inst, "arrival") == [0, 1, 2, 3]
    assert in_order(inst, "due") == [0, 2, 1, 3]
    g = inst.shipments
    late_first = replace(inst, shipments=(replace(g[0], due_h=90.0), g[1], g[2], replace(g[3], due_h=10.0)))
    assert in_order(late_first, "due") == [3, 2, 1, 0]
    assert in_order(late_first, "due_in_ship") == [1, 0, 3, 2]


def patient_first():
    """Shipment 0 comes off the ship first but can wait; shipment 1 is wanted at hour 20. Only one of
    them fits on train 0 (6 TEU). Bay 1 is a little farther from the quay but much closer to the track."""
    t = tiny()
    return tiny(shipments=(replace(t.shipments[0], due_h=90.0), replace(t.shipments[1], due_h=20.0)),
                trains=(replace(t.trains[0], wagons=3), t.trains[1]),
                bays=(Bay(0, 0, 12, 0.3, 1.5), Bay(1, 0, 12, 0.4, 0.5), t.bays[2]))


def test_urgent_first_gives_the_early_train_to_the_urgent_shipment():
    inst = patient_first()
    a, b = run_rule(inst, "first_come"), run_rule(inst, "urgent_near")
    assert (a[0]["option"], a[1]["option"]) == ("train:0", "train:1")
    assert (b[0]["option"], b[1]["option"]) == ("train:1", "train:0")
    d = as_dict(inst)
    assert check(d, a)["late_box_h"] == 3 * 10          # 3 boxes there at hour 30 instead of 20
    assert check(d, b)["late_box_h"] == 0


def test_near_and_cheap_bay():
    inst = patient_first()
    near, cheap = run_rule(inst, "urgent_near"), run_rule(inst, "urgent_cheap")
    assert {r["bay"] for r in near.values()} == {0}
    assert {r["bay"] for r in cheap.values()} == {1}
    assert [r["option"] for r in near.values()] == [r["option"] for r in cheap.values()]


@pytest.mark.parametrize("size, seed", [("small", 1), ("small", 5), ("medium", 1), ("medium", 4), ("large", 4)])
def test_every_rule_obeys_every_limit(size, seed):
    inst = generate(size, seed)
    d = as_dict(inst)
    for order in ORDERS:
        for choice in CHOICES:
            assert check(d, rule_state(inst, order, choice).plan())["errors"] == [], (order, choice)


def test_named_rules():
    assert RULES["first_come"] == ("arrival", "first_near") and RULES["urgent_cheap"] == ("due", "first_cheap")


def test_smarter_push_back_lets_the_urgent_choose_first():
    """Ship 1 misses train 0. Train 1 has 4 TEU left: enough for shipment 3 or for shipment 2, not both.
    The plain version serves 2 first, the smarter one serves 3, which is wanted earlier."""
    t = tiny()
    inst = tiny(shipments=(*t.shipments[:2], replace(t.shipments[2], due_h=70.0), replace(t.shipments[3], due_h=32.0)))
    plan = {0: {"bay": 0, "option": "train:0", "moves": {"3": 2}}, 1: {"bay": 0, "option": "train:1", "moves": {"8": 3}},
            2: {"bay": 1, "option": "train:0", "moves": {"4": 2}}, 3: {"bay": 1, "option": "train:0", "moves": {"4": 2}}}
    ev = Event("ship", 1, 0, 3)
    new = apply_event(inst, plan, ev)
    plain, smart = repair_state(new, plan, ev).plan(), repair_state(new, plan, ev, urgent=True).plan()
    assert plain[2]["option"] == "train:1" and plain[3]["option"].startswith("road")
    assert smart[3]["option"] == "train:1" and smart[2]["option"].startswith("road")
    for p in (plain, smart):
        assert check(as_dict(new), p, ev.now, plan)["errors"] == []
    assert changes(new, plan, smart, ev.now)["boxes_changed_way"] == 4


# ---- scripts --------------------------------------------------------------------------

def test_indicators_are_averaged_over_the_seeds():
    runs = [{"cost": 10.0, "late_box_h": 1, "violations": 0}, {"cost": 16.0, "late_box_h": 4, "violations": 2}]
    assert run_experiments.averaged(runs) == {"cost": 13.0, "late_box_h": 2.5, "violations": 2}


def test_reported_numbers_follow_from_the_rows():
    import json
    d = json.loads((ROOT / "results" / "static.json").read_text(encoding="utf-8"))
    for size in ("small", "medium", "large"):
        rows, s = [r for r in d["rows"] if r["size"] == size], d["summary"][size]
        mean = sum(stat.mean(r["search_costs"]) for r in rows)
        assert sum(r["methods"]["search"]["cost"] for r in rows) == pytest.approx(mean, abs=0.1)
        for rule in RULES:
            total = sum(r["methods"][rule]["cost"] for r in rows)
            assert s[f"saving_vs_{rule}_pct"]["search"] == pytest.approx(100 * (1 - mean / total), abs=0.051)
            assert total >= sum(r["methods"]["urgent_cheap"]["cost"] for r in rows) - 1e-6
        assert s["strongest_rule"] == "urgent_cheap"


def test_partial_runs_may_not_overwrite_the_results():
    before = (ROOT / "results" / "static.json").read_bytes()
    with pytest.raises(SystemExit, match="--out"):
        run_experiments.main(["--only", "small", "no_such_part"])
    run_experiments.ONLY = []
    assert (ROOT / "results" / "static.json").read_bytes() == before


def test_scripts_run_without_pythonpath():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiments.py"), "--only", "small"],
                       capture_output=True, text=True, env=env, cwd=ROOT.parent)
    assert r.returncode != 0 and "--out" in r.stderr and "ModuleNotFoundError" not in r.stderr
