"""Two steps instead of one big model.

Step 1  A small integer program decides only how each shipment leaves (which train, or road). It knows
        train length and weight and the lifts at the track, but not the yard: every shipment is
        priced as if its best bay were free.
Step 2  Shipments are put into bays one by one with the way of leaving from step 1, and the search in
        alns.py then improves everything together.

Because step 1 leaves limits out and prices every shipment at its best bay, its optimum can never
be above the true optimum, so it is also a quick lower bound.
"""
from __future__ import annotations

from .mip import Model, solve_highs
from .rules import order_of_arrival
from .state import State


def choose_trains(inst, node_limit: int = 2000, threads: int = 1) -> dict:
    """{'option': {shipment: option index}, 'bound': ..., 'status': ...}"""
    m = Model()
    x, opts = {}, [inst.options(g) for g in inst.shipments]
    for g in inst.shipments:
        for i, o in enumerate(opts[g.id]):
            x[g.id, i] = m.var(min(inst.static_cost(g, o, p) for p in inst.bays))
        m.row([x[g.id, i] for i in range(len(opts[g.id]))], [1.0] * len(opts[g.id]), 1.0, 1.0)
    y = {}
    for k in inst.trains:
        on = [(g, x[g.id, i]) for g in inst.shipments for i, o in enumerate(opts[g.id]) if o.train == k.id]
        if not on:
            continue
        m.row([c for _, c in on], [g.teu for g, _ in on], hi=2.0 * k.wagons)
        m.row([c for _, c in on], [g.gross_t * g.n for g, _ in on], hi=k.payload_t)
        cols = []
        for t in range(k.open, k.close):
            y[k.id, t] = m.var(0.0, 0.0, float(inst.rail_lifts[t]))
            cols.append(y[k.id, t])
        m.row(cols + [c for _, c in on], [1.0] * len(cols) + [-float(g.n) for g, _ in on], 0.0, 0.0)
        for j, t in enumerate(range(k.open, k.close - 1)):
            ready = [(g, c) for g, c in on if g.release < t]
            if len(ready) < len(on):
                m.row(cols[:j + 1] + [c for _, c in ready], [1.0] * (j + 1) + [-float(g.n) for g, _ in ready], hi=0.0)
    for t in range(inst.periods):
        cols = [c for (_, tt), c in y.items() if tt == t]
        if len(cols) > 1:
            m.row(cols, [1.0] * len(cols), hi=float(inst.rail_lifts[t]))
    b = type("Small", (), {"model": m})()
    r = solve_highs(b, node_limit=node_limit, time_limit=120.0, threads=threads, gap=1e-6)
    pick = {g: i for (g, i), c in x.items() if r["x"][c] > 0.5}
    return {"option": pick, "bound": r["bound"], "status": r["status"], "nodes": r["nodes"]}


def two_step_start(inst, option: dict) -> State:
    """Shipments in order of arrival, each in the cheapest bay that allows the chosen way of leaving."""
    st = State(inst)
    for g in order_of_arrival(inst):
        c = st.delta(g)
        only = c.copy()
        only[[i != option[g] for i in range(len(st.opts[g]))]] = float("inf")
        best = st.cheapest(g, only) or st.cheapest(g, c)
        if best is None:
            raise RuntimeError(f"{inst.name}: shipment {g} cannot be placed")
        st.place(g, best[1], best[2])
    return st
