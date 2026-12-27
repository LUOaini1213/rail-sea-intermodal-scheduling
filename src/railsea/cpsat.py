"""A second, separately written model (OR-Tools CP-SAT), only used to cross-check the first one.

It differs on purpose: each shipment has its own choice of option and of bay, loading is decided
per shipment and period (not per block), time in a bay is a real interval, and bay space is a
cumulative constraint. Costs are whole hundredths of a yuan. If both models give the same best
cost, a mistake would have to be in both.
"""
from __future__ import annotations


def solve_cpsat(inst, time_limit: float = 60.0, workers: int = 2) -> dict:
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    P, T = inst.params, inst.periods
    cost = []
    pick, inbay, load = {}, {}, {}
    outs = {}
    lift_use = {(b.id, t): [] for b in inst.blocks for t in range(T)}
    rail_use = {t: [] for t in range(T)}
    min_use = {t: [] for t in range(T)}

    def cents(v):
        return int(round(100 * v))

    for g in inst.shipments:
        opts = inst.options(g)
        for o in opts:
            pick[g.id, o.key] = m.NewBoolVar(f"pick{g.id}_{o.key}")
        for p in inst.bays:
            inbay[g.id, p.id] = m.NewBoolVar(f"bay{g.id}_{p.id}")
        m.AddExactlyOne(pick[g.id, o.key] for o in opts)
        m.AddExactlyOne(inbay[g.id, p.id] for p in inst.bays)
        outs[g.id] = m.NewIntVar(0, T, f"out{g.id}")
        m.Add(outs[g.id] == sum(o.out * pick[g.id, o.key] for o in opts))
        for o in opts:      # cost that depends on the way of leaving only
            per_box = P["late_per_box_h"] * inst.late_h(g, o) + P["kwh_price"] * P["kwh_per_lift"] * inst.lifts_per_box(o)
            per_box += inst.road_premium(g) if o.kind == "road" else P["hold_per_box"] if o.kind == "hold" else 0
            cost.append(cents(g.n * per_box) * pick[g.id, o.key])
        rate = P["truck_per_km"] + P["kwh_price"] * P["kwh_per_km"]
        train = m.NewBoolVar(f"bytrain{g.id}")
        m.Add(train == sum(pick[g.id, o.key] for o in opts if o.kind == "train"))
        for p in inst.bays:
            cost.append(cents(g.n * rate * 2 * p.d_quay) * inbay[g.id, p.id])
            both = m.NewBoolVar("")
            m.AddBoolOr([both, inbay[g.id, p.id].Not(), train.Not()])
            cost.append(cents(g.n * rate * 2 * p.d_rail) * both)
        # inbound work
        for b in inst.blocks:
            here = sum(inbay[g.id, p.id] for p in inst.bays if p.block == b.id)
            lift_use[b.id, g.release].append(g.n * here)
            min_use[g.release].append(cents(g.n * inst.minutes_in(b)) * here)
        # outbound work, per block so that lifts and minutes land in the right place
        for b in inst.blocks:
            here = sum(inbay[g.id, p.id] for p in inst.bays if p.block == b.id)
            for t in range(g.release + 1, T):
                q = m.NewIntVar(0, g.n, f"q{g.id}_{b.id}_{t}")
                load[g.id, b.id, t] = q
                m.Add(q <= g.n * here)
                ok = [pick[g.id, o.key] for o in opts
                      if (o.kind == "road" and o.pickup == t)
                      or (o.kind == "train" and inst.trains[o.train].open <= t < inst.trains[o.train].close)]
                m.Add(q <= g.n * sum(ok))
                lift_use[b.id, t].append(q)
                r = m.NewIntVar(0, g.n, "")        # the part of q that goes to the track
                m.Add(r <= q)
                m.Add(r >= q - g.n * (1 - train))
                m.Add(r <= g.n * train)
                rail_use[t].append(r)
                min_use[t].append(cents(inst.minutes_out(b)) * r)
        m.Add(sum(load[g.id, b.id, t] for b in inst.blocks for t in range(g.release + 1, T))
              == g.n * (1 - pick[g.id, "hold"]))
    for k in inst.trains:
        on = [(g, pick[g.id, f"train:{k.id}"]) for g in inst.shipments if (g.id, f"train:{k.id}") in pick]
        m.Add(sum(g.teu * v for g, v in on) <= 2 * k.wagons)
        m.Add(sum(int(round(10 * g.gross_t * g.n)) * v for g, v in on) <= int(round(10 * k.payload_t)))
    for p in inst.bays:
        iv, dem = [], []
        for g in inst.shipments:
            size = m.NewIntVar(0, T, "")
            m.Add(size == outs[g.id] - g.release)
            iv.append(m.NewOptionalIntervalVar(g.release, size, outs[g.id], inbay[g.id, p.id], ""))
            dem.append(g.teu)
        m.AddCumulative(iv, dem, p.teu)
    for t in range(T):
        m.Add(sum(rail_use[t]) <= inst.rail_lifts[t])
        m.Add(sum(min_use[t]) <= int(100 * inst.truck_min[t] + 50))
        for b in inst.blocks:
            m.Add(sum(lift_use[b.id, t]) <= b.lifts[t])
    for h in inst.shipments:
        buried = m.NewBoolVar(f"buried{h.id}")
        cost.append(cents(inst.rehandle_cost(h)) * buried)
        for g in inst.shipments:
            if g.release < h.release:
                early, there = m.NewBoolVar(""), m.NewBoolVar("")
                m.Add(outs[g.id] < outs[h.id]).OnlyEnforceIf(early)
                m.Add(outs[g.id] >= outs[h.id]).OnlyEnforceIf(early.Not())
                m.Add(outs[g.id] > h.release).OnlyEnforceIf(there)
                m.Add(outs[g.id] <= h.release).OnlyEnforceIf(there.Not())
                for p in inst.bays:
                    m.AddBoolOr([buried, early.Not(), there.Not(), inbay[g.id, p.id].Not(), inbay[h.id, p.id].Not()])
    m.Minimize(sum(cost))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    s.parameters.random_seed = 0
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": s.StatusName(st), "objective": None}
    plan = {}
    for g in inst.shipments:
        key = next(o.key for o in inst.options(g) if s.Value(pick[g.id, o.key]))
        bay = next(p.id for p in inst.bays if s.Value(inbay[g.id, p.id]))
        mv = {}
        for (gg, b, t), q in load.items():
            if gg == g.id and s.Value(q):
                mv[str(t)] = mv.get(str(t), 0) + s.Value(q)
        plan[g.id] = {"bay": bay, "option": key, "moves": mv}
    return {"status": s.StatusName(st), "objective": s.ObjectiveValue() / 100.0,
            "bound": s.BestObjectiveBound() / 100.0, "plan": plan}
