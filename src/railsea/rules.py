"""Two simple rules to compare with.

field_rule   what is commonly done by hand: boxes in the order they come off the ship, first train to
             the destination that still has room, dropped in the free bay closest to the quay.
greedy_rule  same order, but each shipment takes the cheapest option and bay left at that moment.
"""
from __future__ import annotations

import numpy as np

from .state import State


def order_of_arrival(inst) -> list:
    return sorted(range(len(inst.shipments)), key=lambda i: (inst.shipments[i].release, i))


def place_field(st: State, g: int) -> None:
    """First train with room; no train: road; bay closest to the quay."""
    inst = st.inst
    c = st.delta(g)
    dq = np.array([p.d_quay for p in inst.bays])
    rank = {"train": 0, "road": 1, "hold": 2}
    opts = st.opts[g]
    for i in sorted(range(len(opts)), key=lambda i: (rank[opts[i].kind], opts[i].out, i)):
        for p in np.argsort(dq, kind="stable"):
            if np.isfinite(c[i, p]) and st.place(g, i, int(p)):
                return
    raise RuntimeError(f"{inst.name}: shipment {g} cannot be placed")


def field_rule(inst) -> dict:
    st = State(inst)
    for g in order_of_arrival(inst):
        place_field(st, g)
    return st.plan()


def greedy_state(inst) -> State:
    st = State(inst)
    for g in order_of_arrival(inst):
        best = st.cheapest(g, st.delta(g))
        if best is None:
            raise RuntimeError(f"{inst.name}: shipment {g} cannot be placed")
        st.place(g, best[1], best[2])
    return st


def greedy_rule(inst) -> dict:
    return greedy_state(inst).plan()
