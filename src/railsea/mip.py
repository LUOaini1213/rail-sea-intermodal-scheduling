"""Exact model (integer program), written once and handed to HiGHS or COPT.

Variables
  x[g,o,p]  1 if shipment g uses option o (train, road pickup, hold) and bay p
  y[k,b,t]  boxes loaded from block b onto train k in period t (whole number)
  z[h]      1 if part of shipment h has to be moved because boxes below it leave earlier
Rows are listed in `build`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .core import option_by_key, top_first


@dataclass
class Model:
    cost: list = field(default_factory=list)
    lb: list = field(default_factory=list)
    ub: list = field(default_factory=list)
    is_int: list = field(default_factory=list)
    rows: list = field(default_factory=list)      # (indices, values, low, high)
    offset: float = 0.0

    def var(self, cost=0.0, lb=0.0, ub=1.0, integer=True) -> int:
        self.cost.append(float(cost))
        self.lb.append(float(lb))
        self.ub.append(float(ub))
        self.is_int.append(bool(integer))
        return len(self.cost) - 1

    def row(self, idx, val, lo=-np.inf, hi=np.inf) -> None:
        self.rows.append((list(idx), [float(v) for v in val], lo, hi))


@dataclass
class Built:
    inst: object
    model: Model
    x: dict         # (g, option index, bay) -> column
    y: dict         # (train, block, period) -> column
    z: dict         # shipment -> column
    opts: list
    now: int
    done: dict      # shipment -> {period: boxes} already moved


def build(inst, now: int = 0, extra=None, fixed_bay=None, fixed_opt=None, done=None,
          rehandle_rows: bool = True) -> Built:
    """now, extra, fixed_*, done are only used for re-planning (see replan.py).

    rehandle_rows=False leaves the rehandling rule out. The optimum can then only get lower, so the
    bound stays valid; plans must be priced again with the full cost. Used for the large instances,
    where these rows make the model too heavy.
    """
    fixed_bay, fixed_opt, done = fixed_bay or {}, fixed_opt or {}, done or {}
    m = Model()
    G, B, T = inst.shipments, inst.blocks, inst.periods
    opts = [[option_by_key(inst, g, fixed_opt[g.id])] if g.id in fixed_opt else inst.options(g, now) for g in G]
    x, y, z = {}, {}, {}
    for g in G:
        for i, o in enumerate(opts[g.id]):
            for p in inst.bays:
                if g.id in fixed_bay and p.id != fixed_bay[g.id]:
                    continue
                if g.teu > p.teu:
                    continue
                c = inst.static_cost(g, o, p) + (extra(g, o, p) if extra else 0.0)
                x[g.id, i, p.id] = m.var(c)
        z[g.id] = m.var(inst.rehandle_cost(g))
    by_g, by_gb, by_gk, by_gp = {}, {}, {}, {}
    for (g, i, p), c in x.items():
        o, b = opts[g][i], inst.bays[p].block
        by_g.setdefault(g, []).append(c)
        by_gb.setdefault((g, b), []).append((c, o))
        by_gp.setdefault((g, p), []).append((c, o))
        if o.kind == "train":
            by_gk.setdefault((g, o.train), []).append((c, b))

    def left(g):
        return g.n - sum(done.get(g.id, {}).values())

    # 1. every shipment gets one option and one bay
    for g in G:
        m.row(by_g[g.id], [1.0] * len(by_g[g.id]), 1.0, 1.0)
    # 2. train length and weight
    for k in inst.trains:
        idx, teu, ton = [], [], []
        for g in G:
            for c, _ in by_gk.get((g.id, k.id), []):
                idx.append(c)
                teu.append(g.teu)
                ton.append(g.gross_t * g.n)
        if idx:
            m.row(idx, teu, hi=2.0 * k.wagons)
            m.row(idx, ton, hi=k.payload_t)
    # 3. bay space, checked whenever something arrives
    releases = sorted({g.release for g in G})
    for p in inst.bays:
        if B[p.block].remote:
            continue
        for t in releases:
            idx, val = [], []
            for g in G:
                if g.release <= t:
                    for c, o in by_gp.get((g.id, p.id), []):
                        if t < o.out:
                            idx.append(c)
                            val.append(g.teu)
            if sum(val) > p.teu:
                m.row(idx, val, hi=float(p.teu))
    # 4. loading quantities match the assignment, and boxes must be in the yard first
    for k in inst.trains:
        first = max(k.open, now)
        for b in B:
            grp = [(g, c) for g in G for c, bb in by_gk.get((g.id, k.id), []) if bb == b.id and left(g) > 0]
            if not grp:
                continue
            total = sum({g.id: left(g) for g, _ in grp}.values())
            cols = []
            for t in range(first, k.close):
                y[k.id, b.id, t] = m.var(0.0, 0.0, float(min(total, b.lifts[t], inst.rail_lifts[t])))
                cols.append(y[k.id, b.id, t])
            m.row(cols + [c for _, c in grp], [1.0] * len(cols) + [-float(left(g)) for g, _ in grp], 0.0, 0.0)
            for j, t in enumerate(range(first, k.close - 1)):
                if any(g.release >= t for g, _ in grp):
                    ready = [(g, c) for g, c in grp if g.release < t]
                    m.row(cols[:j + 1] + [c for _, c in ready],
                          [1.0] * (j + 1) + [-float(left(g)) for g, _ in ready], hi=0.0)
    # 5. lifts and truck minutes per period
    mi = [inst.minutes_in(b) for b in B]
    mo = [inst.minutes_out(b) for b in B]
    for t in range(now, T):
        load = [(kk, bb, c) for (kk, bb, tt), c in y.items() if tt == t]
        inbound = [g for g in G if g.release == t]
        if load:
            m.row([c for _, _, c in load], [1.0] * len(load), hi=float(inst.rail_lifts[t]))
        tr_i, tr_v = [c for _, _, c in load], [mo[bb] for _, bb, _ in load]
        for b in B:
            idx = [c for _, bb, c in load if bb == b.id]
            val = [1.0] * len(idx)
            for g in inbound:
                for c, _ in by_gb.get((g.id, b.id), []):
                    idx.append(c)
                    val.append(g.n)
                    tr_i.append(c)
                    tr_v.append(g.n * mi[b.id])
            for g in G:
                for c, o in by_gb.get((g.id, b.id), []):
                    if o.kind == "road" and o.pickup == t and left(g) > 0:
                        idx.append(c)
                        val.append(left(g))
            if idx:
                m.row(idx, val, hi=float(b.lifts[t]))
        if tr_i:
            m.row(tr_i, tr_v, hi=float(inst.truck_min[t]))
    built = Built(inst, m, x, y, z, opts, now, done)
    # 6. rehandling
    for h in G if rehandle_rows else ():
        for p in inst.bays:
            add_rehandle_rows(built, h, p)
    return built


def add_rehandle_rows(b: Built, h, p) -> None:
    """If h is in bay p and leaves after period s, then no box that was there before h and leaves by
    s may be in p, unless z[h] = 1:

        TEU below h that leaves by s  +  room * [h in p, leaves after s]  -  (room - teu_h) * z[h]  <=  room

    One row covers all shipments below h at once. It is never too strict: whatever is below h when h
    arrives shares the bay with h, so it takes at most room - teu_h.
    """
    later = {}
    for i, o in enumerate(b.opts[h.id]):
        c = b.x.get((h.id, i, p.id))
        if c is not None:
            later.setdefault(o.out, []).append(c)
    early = {}
    for g in b.inst.shipments:
        if g.release < h.release:
            for i, o in enumerate(b.opts[g.id]):
                c = b.x.get((g.id, i, p.id))
                if c is not None and o.out > h.release:
                    early.setdefault(o.out, []).append((c, g.teu))
    room = float(min(p.teu, sum(g.teu for g in b.inst.shipments)))
    cuts = sorted(early)
    for j, s in enumerate(cuts):
        top = [c for out, cs in later.items() if out > s for c in cs]
        if not top:
            break
        if j + 1 < len(cuts) and all(out > cuts[j + 1] for out in later if out > s):
            continue                    # the next cut has the same top and more below: stronger
        low = [(c, teu) for out in cuts[:j + 1] for c, teu in early[out]]
        b.model.row([c for c, _ in low] + top + [b.z[h.id]],
                    [float(teu) for _, teu in low] + [room] * len(top) + [-(room - h.teu)], hi=room)


# ---- solving -------------------------------------------------------------------------

def solve_highs(b: Built, node_limit: int = 0, time_limit: float = 600.0, threads: int = 1,
                gap: float = 1e-4, seed: int = 0, log: str = "") -> dict:
    import highspy
    m = b.model
    n, r = len(m.cost), len(m.rows)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, r
    lp.col_cost_ = np.array(m.cost)
    lp.col_lower_, lp.col_upper_ = np.array(m.lb), np.array(m.ub)
    inf = highspy.kHighsInf
    lp.row_lower_ = np.array([-inf if lo == -np.inf else lo for _, _, lo, _ in m.rows])
    lp.row_upper_ = np.array([inf if hi == np.inf else hi for _, _, _, hi in m.rows])
    start = np.zeros(r + 1, dtype=np.int32)
    start[1:] = np.cumsum([len(i) for i, _, _, _ in m.rows])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = start
    lp.a_matrix_.index_ = np.fromiter((j for i, _, _, _ in m.rows for j in i), dtype=np.int32)
    lp.a_matrix_.value_ = np.fromiter((v for _, vs, _, _ in m.rows for v in vs), dtype=float)
    lp.integrality_ = [highspy.HighsVarType.kInteger if f else highspy.HighsVarType.kContinuous for f in m.is_int]
    highspy.Highs.resetGlobalScheduler(True)       # otherwise a change of `threads` is refused
    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(log))
    if log:
        h.setOptionValue("log_to_console", False)
        h.setOptionValue("log_file", log)
    h.setOptionValue("threads", threads)
    h.setOptionValue("random_seed", seed)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", gap)
    h.setOptionValue("mip_abs_gap", 1e-2)
    if node_limit:
        h.setOptionValue("mip_max_nodes", int(node_limit))
    h.passModel(lp)
    h.run()
    status, info = h.getModelStatus(), h.getInfo()
    name = {highspy.HighsModelStatus.kOptimal: "optimal", highspy.HighsModelStatus.kTimeLimit: "time_limit",
            highspy.HighsModelStatus.kSolutionLimit: "node_limit",
            highspy.HighsModelStatus.kInfeasible: "infeasible"}.get(status)
    if name is None:
        raise RuntimeError(f"HiGHS stopped with {status}")
    has = info.primal_solution_status == 2
    return {"status": name, "objective": float(info.objective_function_value) if has else None,
            "bound": float(info.mip_dual_bound), "nodes": int(info.mip_node_count),
            "x": np.array(h.getSolution().col_value) if has else None,
            "cols": n, "rows": r, "seconds": float(h.getRunTime())}


COPT_LIMIT = 2000


def solve_copt(b: Built, time_limit: float = 60.0, threads: int = 1) -> dict:
    """Same rows and columns in COPT. Without a licence COPT takes up to 2000 columns and 2000 rows."""
    m = b.model
    if len(m.cost) > COPT_LIMIT or len(m.rows) > COPT_LIMIT:
        return {"status": "too_large", "cols": len(m.cost), "rows": len(m.rows)}
    import coptpy as cp
    env = cp.Envr()
    try:
        mod = env.createModel("railsea")
        mod.setParam("Logging", 0)
        mod.setParam("TimeLimit", time_limit)
        mod.setParam("Threads", threads)
        mod.setParam("RelGap", 1e-6)
        kind = {True: cp.COPT.INTEGER, False: cp.COPT.CONTINUOUS}
        v = [mod.addVar(lb=m.lb[j], ub=m.ub[j], obj=m.cost[j], vtype=kind[m.is_int[j]]) for j in range(len(m.cost))]
        for idx, val, lo, hi in m.rows:
            e = cp.LinExpr()
            for j, a in zip(idx, val):
                e.addTerm(v[j], a)
            if lo == hi:
                mod.addConstr(e == lo)
            elif hi < np.inf:
                mod.addConstr(e <= hi)
            else:
                mod.addConstr(e >= lo)
        mod.solve()
        ok = mod.status == cp.COPT.OPTIMAL
        return {"status": "optimal" if ok else str(mod.status), "objective": float(mod.objval) if ok else None,
                "cols": len(m.cost), "rows": len(m.rows)}
    finally:
        env.close()


# ---- reading a solution --------------------------------------------------------------

def to_plan(b: Built, sol: np.ndarray) -> dict:
    """Assignment plus a split of the loading quantities over the shipments."""
    inst, plan, groups = b.inst, {}, {}
    for (g, i, p), c in b.x.items():
        if sol[c] > 0.5:
            o = b.opts[g][i]
            plan[g] = {"bay": p, "option": o.key, "moves": dict(b.done.get(g, {}))}
            left = inst.shipments[g].n - sum(plan[g]["moves"].values())
            if o.kind == "road" and left:
                plan[g]["moves"][o.pickup] = left
            elif o.kind == "train" and left:
                groups.setdefault((o.train, inst.bays[p].block), []).append((inst.shipments[g].release, g, left))
    for (k, blk), items in groups.items():
        items.sort()
        need = {g: left for _, g, left in items}
        for t in range(max(inst.trains[k].open, b.now), inst.trains[k].close):
            q = int(round(sol[b.y[k, blk, t]]))
            for rel, g, _ in items:
                if q == 0:
                    break
                take = min(q, need[g]) if rel < t else 0
                if take:
                    plan[g]["moves"][t] = plan[g]["moves"].get(t, 0) + take
                    need[g] -= take
                    q -= take
    return top_first(inst, {g: {**plan[g], "moves": {str(t): q for t, q in sorted(plan[g]["moves"].items())}}
                            for g in sorted(plan)}, b.now)
