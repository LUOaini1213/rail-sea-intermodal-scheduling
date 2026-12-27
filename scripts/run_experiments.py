"""Recompute every result: python scripts/run_experiments.py [--fresh] [static] [tradeoff] [replan] [page]

  --only small,medium,large_s1   some sizes or instances; needs --out
  --out FOLDER                   write there instead of results/

Each finished task is stored in results/_cache, so an interrupted run carries on where it stopped;
--fresh empties the cache first. Solvers stop after a fixed number of nodes or iterations, not after a
fixed time, so another run should give the same numbers. A wide time limit is there as a safety net;
if it is hit, the row says so. Run times go to results/timing.json, away from the other results.
"""
from __future__ import annotations

import json
import platform
import shutil
import statistics as stat
import sys
import time
from pathlib import Path

import _path  # noqa: F401  (must come before railsea)

from railsea.alns import search
from railsea.check import check
from railsea.core import kpis, load, rehandles_by_loading_time
from railsea.cpsat import solve_cpsat
from railsea.decompose import choose_trains, two_step_start
from railsea.generator import SIZES, generate, sha256_text
from railsea.mip import build, solve_copt, solve_highs, to_plan
from railsea.replan import (Event, apply_event, changes, priced, random_event, reoptimise, reoptimise_exact,
                            repair_state)
from railsea.replay import replay
from railsea.rules import CHOICES, ORDERS, RULES, rule_state, run_rule

ROOT = Path(__file__).resolve().parents[1]
RES, INST = ROOT / "results", ROOT / "data" / "instances"
CACHE = RES / "_cache"

CONFIG = {
    "instances_per_size": 5,
    "search_seeds": [0, 1, 2, 3, 4],
    "search_iterations": {"small": 500, "medium": 1500, "large": 1500},
    "highs_threads": 2,
    "rehandle_rows": {"small": True, "medium": True, "large": False},
    "highs_gap": {"small": 1e-6, "medium": 1e-3, "large": 1e-3},
    "highs_node_limit": {"small": 0, "medium": 3000, "large": 200},
    "highs_time_limit_s": {"small": 600, "medium": 1800, "large": 1800},
    "late_weights": [0, 10, 20, 40, 80, 160, 320],
    "energy_multipliers": [1, 5, 20, 50],
    "replan_factors": [0, 1, 4],
    "replan_events_per_kind": {"small": 2, "medium": 2, "large": 1},
    "replan_iterations": {"small": 500, "medium": 1500, "large": 1500},
}
TIMES = {}
ONLY = []          # sizes or instance names; empty means all


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def task(name: str, fn):
    """Run fn once and remember the answer."""
    f = CACHE / f"{name}.json"
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
    else:
        t = time.time()
        d = {"result": fn(), "seconds": round(time.time() - t, 2)}
        dump(f, d)
        print(f"{name}  {d['seconds']} s", flush=True)
    TIMES[name] = d["seconds"]
    return d["result"]


def names(size: str) -> list:
    return [n for n in (f"{size}_s{i}" for i in range(1, CONFIG["instances_per_size"] + 1))
            if not ONLY or size in ONLY or n in ONLY]


def write_instances() -> None:
    sums = {}
    for size in SIZES:
        for i in range(1, CONFIG["instances_per_size"] + 1):
            text = generate(size, i).to_json()
            (INST / f"{size}_s{i}.json").parent.mkdir(parents=True, exist_ok=True)
            (INST / f"{size}_s{i}.json").write_text(text, encoding="utf-8", newline="\n")
            sums[f"{size}_s{i}.json"] = sha256_text(text)
    dump(INST / "SHA256SUMS.json", sums)


def judged(inst, plan, now: int = 0, before=None) -> dict:
    """Indicators of a plan, plus the verdict of the independent checker and the box-by-box replay."""
    r = check(json.loads(inst.to_json()), plan, now, before)
    k = kpis(inst, plan)
    if abs(r["cost"] - k["cost"]) > 1e-2:
        r["errors"].append("checker and planner disagree on the cost")
    k["violations"] = len(r["errors"])
    k["rehandles_by_loading_time"] = round(rehandles_by_loading_time(inst, plan), 3)
    k["replay_level"] = replay(inst, plan, "level")["rehandled_slots"]
    k["replay_careful"] = replay(inst, plan, "careful")["rehandled_slots"]
    return k


# ---- plans for the undisturbed case ---------------------------------------------------

def first_step(name: str, **params) -> dict:
    r = choose_trains(load(INST / f"{name}.json").with_params(**params))
    return {"option": [r["option"][g] for g in sorted(r["option"])], "bound": r["bound"], "status": r["status"]}


def run_search(name: str, size: str, seed: int, start: str = "two_step", **params) -> dict:
    """The heuristic: trains first, then bays, then search. start="greedy" leaves the first step out."""
    inst = load(INST / f"{name}.json").with_params(**params)
    st = two_step_start(inst, first_step(name, **params)["option"]) if start == "two_step" else None
    return search(inst, seed, CONFIG["search_iterations"][size], start=st)["state"].plan()


def run_highs(name: str, size: str, **params) -> dict:
    inst = load(INST / f"{name}.json").with_params(**params)
    b = build(inst, rehandle_rows=CONFIG["rehandle_rows"][size])
    r = solve_highs(b, CONFIG["highs_node_limit"][size], CONFIG["highs_time_limit_s"][size],
                    CONFIG["highs_threads"], CONFIG["highs_gap"][size])
    plan = to_plan(b, r["x"]) if r["x"] is not None else None
    return {"status": r["status"], "objective": r["objective"], "bound": r["bound"], "nodes": r["nodes"],
            "columns": r["cols"], "rows": r["rows"], "plan": plan}


def static() -> None:
    rows = []
    for size in SIZES:
        for name in names(size):
            inst = load(INST / f"{name}.json")
            row = {"instance": name, "size": size, "boxes": sum(g.n for g in inst.shipments),
                   "teu": sum(g.teu for g in inst.shipments), "methods": {}}
            for m in RULES:
                row["methods"][m] = judged(inst, run_rule(inst, m))
            row["rule_grid"] = {f"{o}/{c}": round(kpis(inst, rule_state(inst, o, c).plan())["cost"], 2)
                                for o in ORDERS for c in CHOICES}
            runs = []
            for seed in CONFIG["search_seeds"]:
                plan = task(f"search_{name}_{seed}", lambda: run_search(name, size, seed))
                plan = {int(k): v for k, v in plan.items()}
                runs.append(judged(inst, plan))
            row["search_costs"] = [r["cost"] for r in runs]
            one = task(f"step1_{name}", lambda: first_step(name))
            row["methods"]["two_step"] = judged(inst, two_step_start(inst, one["option"]).plan())
            row["two_step_bound"] = round(one["bound"], 4)
            plan = task(f"search_greedy_{name}", lambda: run_search(name, size, 0, "greedy"))
            row["search_from_greedy_cost"] = judged(inst, {int(k): v for k, v in plan.items()})["cost"]
            # every indicator is the mean over the seeds; those of the first seed are kept apart
            row["methods"]["search"] = averaged(runs)
            row["search_first_seed"] = runs[0]
            ex = task(f"highs_{name}", lambda: run_highs(name, size))
            row["exact"] = {k: ex[k] for k in ("status", "nodes", "columns", "rows")}
            row["exact"]["own_bound"] = round(ex["bound"], 4)
            row["exact"]["bound"] = round(max(ex["bound"], one["bound"]), 4)
            row["methods"]["exact"] = judged(inst, {int(k): v for k, v in ex["plan"].items()})
            if row["exact"]["status"] == "optimal" and row["methods"]["exact"]["cost"] > ex["objective"] + 1e-2:
                row["exact"]["status"] = "optimal_without_rehandling"      # cheaper model, not a proof
            if size == "small":
                cs = task(f"cpsat_{name}", lambda: {k: v for k, v in solve_cpsat(inst, 60).items() if k != "bound"})
                row["cpsat"] = {"status": cs["status"], "objective": round(cs["objective"], 2),
                                "violations": judged(inst, {int(k): v for k, v in cs["plan"].items()})["violations"]}
                co = task(f"copt_{name}", lambda: copt_value(name))
                row["copt"] = co
            rows.append(row)
    dump(RES / "static.json", {"config": CONFIG, "rows": rows, "summary": {} if ONLY else summarise(rows)})


def averaged(runs: list) -> dict:
    """Mean of every indicator over the runs; broken limits are added up, not averaged."""
    return {**{k: round(stat.mean(r[k] for r in runs), 4) for k in runs[0]}, "violations": sum(r["violations"] for r in runs)}


def copt_value(name: str) -> dict:
    try:
        r = solve_copt(build(load(INST / f"{name}.json")))
    except ImportError:
        return {"status": "not installed"}
    return {"status": r["status"], "objective": None if r.get("objective") is None else round(r["objective"], 4)}


def pct(a: float, b: float) -> float:
    return round(100.0 * (a - b) / b, 3)


def summarise(rows: list) -> dict:
    out = {}
    for size in SIZES:
        rs = [r for r in rows if r["size"] == size]
        total = {m: sum(r["methods"][m]["cost"] for r in rs) for m in (*RULES, "two_step", "exact")}
        mean_search = [stat.mean(r["search_costs"]) for r in rs]
        total["search"] = sum(mean_search)
        proven = [r for r in rs if r["exact"]["status"] == "optimal"]
        s = {
            "instances": len(rs), "boxes": sum(r["boxes"] for r in rs),
            "proven_optimal": len(proven),
            "total_cost": {m: round(v) for m, v in total.items()},
            "total_bound": round(sum(r["exact"]["bound"] for r in rs)),
            **{f"saving_vs_{base}_pct": {m: round(100 * (1 - total[m] / total[base]), 1)
                                         for m in ("two_step", "search", "exact", *(x for x in RULES if x != base))}
               for base in RULES},
            "strongest_rule": min(RULES, key=lambda m: total[m]),
            "search_saving_range_pct": {base: [round(f(
                100 * (1 - stat.mean(r["search_costs"]) / r["methods"][base]["cost"]) for r in rs), 1) for f in (min, max)]
                for base in RULES},
            "search_from_greedy_total": round(sum(r["search_from_greedy_cost"] for r in rs)),
            "two_step_start_better": sum(r["search_costs"][0] < r["search_from_greedy_cost"] - 1 for r in rs),
            "two_step_start_worse": sum(r["search_costs"][0] > r["search_from_greedy_cost"] + 1 for r in rs),
            "search_seed0_total": round(sum(r["search_costs"][0] for r in rs)),
            "search_gap_to_proven_pct": round(stat.mean(
                pct(stat.mean(r["search_costs"]), r["methods"]["exact"]["cost"]) for r in proven), 2) if proven else None,
            "search_gap_to_proven_worst_run_pct": round(max(
                pct(max(r["search_costs"]), r["methods"]["exact"]["cost"]) for r in proven), 2) if proven else None,
            "search_gap_to_bound_pct": round(stat.mean(
                pct(stat.mean(r["search_costs"]), r["exact"]["bound"]) for r in rs), 2),
            "search_gap_to_bound_worst_pct": round(max(
                pct(stat.mean(r["search_costs"]), r["exact"]["bound"]) for r in rs), 2),
            "exact_gap_to_bound_worst_pct": round(max(
                pct(r["methods"]["exact"]["cost"], r["exact"]["bound"]) for r in rs), 2),
            "search_beats_exact_plan": sum(stat.mean(r["search_costs"]) < r["methods"]["exact"]["cost"] - 1e-6 for r in rs),
            "violations": sum(sum(r["methods"][m]["violations"] for m in r["methods"]) for r in rs),
        }
        grid = {k: sum(r["rule_grid"][k] for r in rs) for k in rs[0]["rule_grid"]}
        best = min(grid, key=grid.get)
        s["rule_grid"] = {"rules": len(grid), "best": best, "total_cost": round(grid[best]),
                          "search_saving_pct": round(100 * (1 - total["search"] / grid[best]), 1)}
        far = max(rs, key=lambda r: stat.mean(r["search_costs"]) / r["exact"]["bound"])
        s["worst_instance"] = {"instance": far["instance"],
                               "seeds_above_bound_pct": sorted(round(pct(c, far["exact"]["bound"]), 1) for c in far["search_costs"])}
        for m in (*RULES, "search", "exact"):
            s[m] = {k: round(sum(r["methods"][m][k] for r in rs), 1) for k in
                    ("late_box_h", "late_boxes", "road_boxes", "hold_boxes", "road_premium", "yard_km", "rehandles",
                     "kwh", "replay_level", "replay_careful")}
        out[size] = s
    # The 60 plans this check was set up for: two rules, the first seed of the search, the exact model.
    def plans(rs: list) -> list:
        return [k for r in rs for k in (r["methods"]["first_come"], r["methods"]["greedy"], r["search_first_seed"],
                                        r["methods"]["exact"])]

    def agree(ks: list, field: str = "rehandles") -> float:
        return round(spearman([k[field] for k in ks], [k["replay_level"] for k in ks]), 2)

    ks, ks2 = plans(rows), plans([r for r in rows if r["size"] != "large"])
    out["rehandle_rank_correlation"] = {
        "plans": len(ks), "model_vs_level_replay": agree(ks),
        "plans_with_estimate_zero": sum(k["rehandles"] == 0 for k in ks),
        "small_and_medium_plans": len(ks2), "small_and_medium_only": agree(ks2),
        "with_loading_times": agree(ks, "rehandles_by_loading_time"),
        # Written down by hand: measured with the code of commit 814c09d, before replay.py and the
        # loading order were changed. It cannot be recomputed with the present code.
        "small_and_medium_before_the_changes": 0.15}
    small = [r for r in rows if r["size"] == "small"]
    out["cross_check"] = {
        "cpsat_equal": sum(abs(r["cpsat"]["objective"] - r["methods"]["exact"]["cost"]) < 0.2 for r in small),
        "copt_equal": sum(r["copt"]["status"] == "optimal"
                          and abs(r["copt"]["objective"] - r["methods"]["exact"]["cost"]) < 0.02 for r in small),
        "instances": len(small)}
    return out


def ranks(v: list) -> list:
    order = sorted(range(len(v)), key=lambda i: v[i])
    res, i = [0.0] * len(v), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            res[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return res


def spearman(a: list, b: list) -> float:
    ra, rb = ranks(a), ranks(b)
    ma, mb = stat.mean(ra), stat.mean(rb)
    va, vb = sum((x - ma) ** 2 for x in ra), sum((x - mb) ** 2 for x in rb)
    if va == 0 or vb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (va * vb) ** 0.5


# ---- weights --------------------------------------------------------------------------

def tradeoff() -> None:
    out = {"late": [], "energy": []}
    for key, param, base, values in (("late", "late_per_box_h", None, CONFIG["late_weights"]),
                                     ("energy", "kwh_price", 0.8, CONFIG["energy_multipliers"])):
        for size in ("small", "medium"):
            for v in values:
                w = float(v) if base is None else round(base * v, 4)
                tot = {"late_box_h": 0.0, "operating_cost": 0.0, "kwh": 0.0, "road_boxes": 0, "yard_km": 0.0,
                       "rehandles": 0.0, "cost_at_base_weights": 0.0}
                proven = bad = 0
                for name in names(size):
                    if size == "small":
                        ex = task(f"w_{key}_{v}_{name}", lambda: run_highs(name, size, **{param: w}))
                        plan, ok = ex["plan"], ex["status"] == "optimal"
                    else:
                        plan, ok = task(f"w_{key}_{v}_{name}", lambda: run_search(name, size, 0, **{param: w})), False
                    k = judged(load(INST / f"{name}.json"), {int(a): b for a, b in plan.items()})
                    proven += ok
                    bad += k["violations"]
                    for f in tot:
                        tot[f] += k["cost" if f == "cost_at_base_weights" else f]
                out[key].append({"size": size, "value": v, "weight": w, "proven_optimal": proven, "violations": bad,
                                 **{f: round(x, 1) for f, x in tot.items()}})
    for size in ("small", "medium"):        # what one late box-hour less costs, from one weight to the next
        line = [x for x in out["late"] if x["size"] == size]
        for a, b in zip(line, line[1:]):
            hours = a["late_box_h"] - b["late_box_h"]
            b["paid_per_late_hour_saved"] = round((b["operating_cost"] - a["operating_cost"]) / hours, 1) if hours > 0 else None
    dump(RES / "tradeoff.json", out)


# ---- disruptions ----------------------------------------------------------------------

def replan() -> None:
    rows, controls = [], []
    for size in SIZES:
        it = CONFIG["replan_iterations"][size]
        for name in names(size):
            inst = load(INST / f"{name}.json")
            base = {int(k): v for k, v in task(f"search_{name}_0", lambda: run_search(name, size, 0)).items()}
            c0 = kpis(inst, base)
            # Control: search once more although nothing happened. What this saves is not thanks to
            # re-planning, it only shows that the published plan was not yet optimal.
            ev = Event("none", -1, 0, 0)
            new = apply_event(inst, base, ev)
            p = {int(k): v for k, v in task(f"re_{name}_none", lambda: reoptimise(new, base, ev, 1, 0, it)).items()}
            k = judged(new, p, 0, base)
            controls.append({"instance": name, "size": size, "extra_cost": round(k["cost"] - c0["cost"], 2),
                             "violations": k["violations"]})
            for kind in ("ship", "train", "block"):
                for q in range(1, CONFIG["replan_events_per_kind"][size] + 1):
                    ev = random_event(inst, base, kind, q)
                    new = apply_event(inst, base, ev)
                    row = {"instance": name, "size": size, "kind": kind, "number": q, "target": ev.target,
                           "known_at": ev.now, "periods": ev.length, "base_cost": c0["cost"], "answers": {}}
                    plans = {"repair": repair_state(new, base, ev).plan()}
                    try:
                        plans["repair_urgent"] = repair_state(new, base, ev, urgent=True).plan()
                    except RuntimeError:        # it can paint itself into a corner; then the plain one counts
                        plans["repair_urgent"], row["urgent_failed"] = plans["repair"], True
                    for f in CONFIG["replan_factors"]:
                        p = task(f"re_{name}_{kind}{q}_{f}", lambda: reoptimise(new, base, ev, f, 0, it))
                        plans[f"search_{f}"] = {int(k): v for k, v in p.items()}
                    for key, plan in plans.items():
                        k = judged(new, plan, ev.now, base)
                        row["answers"][key] = {
                            "extra_cost": round(k["cost"] - c0["cost"], 2), "late_box_h": k["late_box_h"],
                            "extra_late_box_h": round(k["late_box_h"] - c0["late_box_h"], 2),
                            "road_boxes": k["road_boxes"], "hold_boxes": k["hold_boxes"],
                            "violations": k["violations"], **changes(new, base, plan, ev.now)}
                    if size == "small":
                        x = task(f"rex_{name}_{kind}{q}", lambda: exact_replan(new, base, ev))
                        row["exact_at_1"] = x
                        row["search_at_1_minus_exact"] = round(
                            priced(new, base, plans["search_1"], ev.now, 1) - x["objective"], 2)
                    rows.append(row)
    dump(RES / "replan.json", {"rows": rows, "controls": controls,
                                "summary": {} if ONLY else summarise_replan(rows, controls)})


PAGE_INSTANCE = "medium_s1"


def page() -> None:
    """Plans for the web page: one instance, ship 2 or 3 late by 0 to 12 hours."""
    inst = load(INST / f"{PAGE_INSTANCE}.json")
    base = {int(k): v for k, v in task(f"search_{PAGE_INSTANCE}_0", lambda: run_search(PAGE_INSTANCE, "medium", 0)).items()}
    c0 = kpis(inst, base)

    def pack(new, plan, now) -> dict:
        k = judged(new, plan, now, base) if now is not None else judged(new, plan)
        ch = changes(new, base, plan, now) if now is not None else {"boxes_changed_way": 0, "boxes_changed_bay": 0}
        return {"plan": [[plan[g.id]["bay"], plan[g.id]["option"], plan[g.id]["moves"]] for g in new.shipments],
                "extra_cost": round(k["cost"] - c0["cost"]), "late_box_h": k["late_box_h"],
                "road_boxes": k["road_boxes"], "violations": k["violations"], **ch}

    cases = []
    for v in range(1, len(inst.ships)):
        for d in range(1, 7):
            ev = Event("ship", v, max(0, inst.ships[v]["eta"] - 2), d)
            new = apply_event(inst, base, ev)
            p = task(f"page_{v}_{d}", lambda: reoptimise(new, base, ev, 1, 0, CONFIG["replan_iterations"]["medium"]))
            cases.append({"ship": v, "late_h": d * inst.period_h, "known_at": ev.now,
                          "release": [g.release for g in new.shipments],
                          "repair": pack(new, repair_state(new, base, ev).plan(), ev.now),
                          "search": pack(new, {int(a): b for a, b in p.items()}, ev.now)})
    dump(RES / "page.json", {
        "instance": PAGE_INSTANCE, "periods": inst.periods + 8, "period_h": inst.period_h,
        "ships": [s["name"] for s in inst.ships], "dests": [[d.name, d.km] for d in inst.dests],
        "shipments": [[g.ship, g.dest, g.size, g.n, g.release, g.due_h] for g in inst.shipments],
        "trains": [[k.dest, k.open, k.close, k.wagons, k.travel_h] for k in inst.trains],
        "bays": [[inst.blocks[b.block].name, b.teu] for b in inst.bays],
        "base": {**pack(inst, base, None), "cost": round(c0["cost"])}, "cases": cases})


def exact_replan(new, base, ev) -> dict:
    r = reoptimise_exact(new, base, ev, 1, CONFIG["highs_time_limit_s"]["small"], CONFIG["highs_threads"])
    return {"status": r["status"], "objective": round(r["objective"], 4),
            "violations": len(check(json.loads(new.to_json()), r["plan"], ev.now, base)["errors"])}


def summarise_replan(rows: list, controls: list) -> dict:
    out = {}
    for size in SIZES:
        for kind in ("ship", "train", "block", "all"):
            rs = [r for r in rows if r["size"] == size and (kind == "all" or r["kind"] == kind)]
            s = {"events": len(rs)}
            for a in rs[0]["answers"]:
                v = [r["answers"][a] for r in rs]
                s[a] = {k: round(stat.mean(x[k] for x in v), 1) for k in
                        ("extra_cost", "extra_late_box_h", "boxes_changed_way", "boxes_changed_bay", "hold_boxes")}
                s[a]["violations"] = sum(x["violations"] for x in v)
                if not a.startswith("repair"):
                    d = [x["extra_cost"] - r["answers"]["repair"]["extra_cost"] for x, r in zip(v, rs)]
                    s[a]["cheaper"] = sum(x < -1 for x in d)
                    s[a]["equal"] = sum(abs(x) <= 1 for x in d)
                    s[a]["dearer"] = sum(x > 1 for x in d)
                    s[a]["median_saving"] = round(-stat.median(d), 1)
            s["urgent_failed"] = sum(r.get("urgent_failed", False) for r in rs)
            if size == "small":
                g = [r["search_at_1_minus_exact"] for r in rs]
                s["search_equals_exact"] = sum(x < 1 for x in g)
                s["exact_proven"] = sum(r["exact_at_1"]["status"] == "optimal" for r in rs)
                s["search_minus_exact_worst"] = round(max(g), 1)
            out[f"{size}_{kind}"] = s
        out[f"{size}_nothing_happened"] = round(stat.mean(c["extra_cost"] for c in controls if c["size"] == size), 1)
    return out


def main(argv: list) -> int:
    global RES, CACHE, ONLY
    if "--out" in argv:                 # used by rerun_check.py: same work, other folder
        i = argv.index("--out")
        RES = Path(argv[i + 1]).resolve()
        CACHE = RES / "_cache"
        argv = argv[:i] + argv[i + 2:]
    if "--only" in argv:                # e.g. --only small,medium,large_s1
        i = argv.index("--only")
        ONLY = argv[i + 1].split(",")
        argv = argv[:i] + argv[i + 2:]
    if ONLY and RES == ROOT / "results":
        raise SystemExit("--only gives partial results and would overwrite results/; add --out FOLDER")
    if "--fresh" in argv and CACHE.exists():
        shutil.rmtree(CACHE)
    parts = [a for a in argv if not a.startswith("-")] or ["static", "tradeoff", "replan", "page"]
    write_instances()
    for p in parts:
        {"static": static, "tradeoff": tradeoff, "replan": replan, "page": page}[p]()
    old = json.loads((RES / "timing.json").read_text(encoding="utf-8"))["seconds"] if (RES / "timing.json").exists() else {}
    import highspy
    dump(RES / "timing.json", {"note": "depends on the machine and on what else was running",
                               "machine": f"{platform.system()} {platform.machine()}, {platform.processor()}",
                               "python": platform.python_version(), "highs": highspy.Highs().version(),
                               "seconds": {k: v for k, v in sorted({**old, **TIMES}.items()) if not k.startswith("copt")}})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
