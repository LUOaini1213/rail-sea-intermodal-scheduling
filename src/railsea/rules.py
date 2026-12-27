"""Simple rules to compare with. Each takes the shipments one after another and never looks back.

A rule is an order and a way of choosing:

  order   arrival       as the boxes come off the ship
          due           earliest wanted time first, over all ships (every arrival is known in advance)
          due_in_ship   ship after ship, within a ship the earliest wanted time first
  choice  first_near    first train to the destination with room, else road; bay closest to the quay
          first_cheap   same train, but the bay that costs least for it
          cheapest      the cheapest pair of way out and bay left at that moment

RULES holds the four that are reported by name. They are written for comparison; none of them claims
to be what a particular port does.
"""
from __future__ import annotations

import numpy as np

from .state import State

ORDERS = {
    "arrival": lambda g: (g.release, g.id),
    "due": lambda g: (g.due_h, g.release, g.id),
    "due_in_ship": lambda g: (g.ship, g.due_h, g.id),
}
CHOICES = ("first_near", "first_cheap", "cheapest")
RULES = {
    "first_come": ("arrival", "first_near"),
    "greedy": ("arrival", "cheapest"),
    "urgent_near": ("due", "first_near"),
    "urgent_cheap": ("due", "first_cheap"),
}


def in_order(inst, order: str) -> list:
    return [g.id for g in sorted(inst.shipments, key=ORDERS[order])]


def order_of_arrival(inst) -> list:
    return in_order(inst, "arrival")


def place_first_train(st: State, g: int, cheap_bay: bool) -> None:
    """First train with room; no train: road. Bay closest to the quay, or the one that costs least."""
    c = st.delta(g)
    near = np.argsort(np.array([p.d_quay for p in st.inst.bays]), kind="stable")
    rank = {"train": 0, "road": 1, "hold": 2}
    opts = st.opts[g]
    for i in sorted(range(len(opts)), key=lambda i: (rank[opts[i].kind], opts[i].out, i)):
        for p in np.argsort(c[i], kind="stable") if cheap_bay else near:
            if np.isfinite(c[i, p]) and st.place(g, i, int(p)):
                return
    raise RuntimeError(f"{st.inst.name}: shipment {g} cannot be placed")


def place_cheapest(st: State, g: int) -> None:
    best = st.cheapest(g, st.delta(g))
    if best is None:
        raise RuntimeError(f"{st.inst.name}: shipment {g} cannot be placed")
    st.place(g, best[1], best[2])


def rule_state(inst, order: str, choice: str) -> State:
    st = State(inst)
    for g in in_order(inst, order):
        if choice == "cheapest":
            place_cheapest(st, g)
        else:
            place_first_train(st, g, cheap_bay=choice == "first_cheap")
    return st


def run_rule(inst, name: str) -> dict:
    """The plan of one of the named rules."""
    return rule_state(inst, *RULES[name]).plan()


def greedy_state(inst) -> State:
    return rule_state(inst, *RULES["greedy"])
