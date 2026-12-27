"""Something goes wrong after the plan was published: change it as little and as cheaply as possible.

Three events: a ship is late, a train is late, a yard block is out of service for some hours.
Two answers:
  repair    "just push back": whoever can keep train and bay keeps them; the others take the next
            train with room, or the road if there is none
  reoptimise  search (or solve) again with a price on every change to the published plan
What has already happened is frozen: boxes in the yard stay in their bay, a shipment that is partly
loaded stays with its train.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

import numpy as np

from .alns import search
from .core import kpis
from .mip import build, solve_highs, to_plan
from .state import State

EXTRA_PERIODS = 8           # room at the end of the horizon for things that slip
CHANGE_WAY_PER_BOX, CHANGE_BAY_PER_BOX = 60.0, 10.0


@dataclass(frozen=True)
class Event:
    kind: str       # "ship", "train", "block", or "none" (nothing happens; used as a control)
    target: int
    now: int        # period in which it becomes known
    length: int     # periods


def label(key: str) -> str:
    """Two road pickups at different hours count as the same way of leaving."""
    return "road" if key.startswith("road") else key


def unloaded(inst, t: int) -> int:
    return sum(g.n for g in inst.shipments if g.release == t)


def apply_event(inst, plan: dict, ev: Event):
    """The instance as it looks after the event."""
    T = inst.periods + EXTRA_PERIODS
    longer = lambda a: tuple(a) + (a[-1],) * EXTRA_PERIODS
    blocks = [replace(b, lifts=longer(b.lifts)) for b in inst.blocks]
    new = replace(inst, name=f"{inst.name}_{ev.kind}{ev.target}_{ev.now}_{ev.length}", periods=T,
                  rail_lifts=longer(inst.rail_lifts), truck_min=longer(inst.truck_min))
    if ev.kind == "ship":
        new = replace(new, shipments=tuple(replace(g, release=g.release + ev.length) if g.ship == ev.target else g
                                           for g in inst.shipments),
                      ships=tuple({**s, "eta": s["eta"] + ev.length} if s["id"] == ev.target else s
                                  for s in inst.ships))
        # If the late ship now unloads together with another one, trucks are hired for those hours:
        # enough to take every box to the farthest yard. Unloading never waits in this model.
        far = max(inst.minutes_in(b) for b in inst.blocks)
        usual = max(unloaded(inst, t) for t in range(inst.periods))
        new = replace(new, truck_min=tuple(max(m, far * unloaded(new, t)) if unloaded(new, t) > usual else m
                                           for t, m in enumerate(new.truck_min)))
    elif ev.kind == "train":
        new = replace(new, trains=tuple(replace(k, open=k.open + ev.length, close=k.close + ev.length)
                                        if k.id == ev.target else k for k in inst.trains))
    elif ev.kind == "block":
        lifts = list(blocks[ev.target].lifts)
        partly = [g.id for g in inst.shipments if inst.bays[plan[g.id]["bay"]].block == ev.target
                  and any(int(t) < ev.now for t in plan[g.id]["moves"])]
        for t in range(ev.now, ev.now + ev.length):     # shipments being loaded are finished first
            lifts[t] = sum(plan[i]["moves"].get(str(t), 0) for i in partly)
        blocks[ev.target] = replace(blocks[ev.target], lifts=tuple(lifts))
    return replace(new, blocks=tuple(blocks))


def frozen(inst, plan: dict, now: int) -> dict:
    """What can no longer be changed at `now`."""
    bay, opt, done = {}, {}, {}
    for g in inst.shipments:
        rec = plan[g.id]
        if g.release < now:
            bay[g.id] = rec["bay"]
            past = {int(t): q for t, q in rec["moves"].items() if int(t) < now}
            if past:
                done[g.id], opt[g.id] = past, rec["option"]
    return {"fixed_bay": bay, "fixed_opt": opt, "done": done}


def change_price(plan: dict, now: int, factor: float):
    def extra(g, o, p):
        c = 0.0
        if label(o.key) != label(plan[g.id]["option"]):
            c += CHANGE_WAY_PER_BOX * g.n
        if g.release >= now and p.id != plan[g.id]["bay"]:
            c += CHANGE_BAY_PER_BOX * g.n
        return factor * c
    return extra


def repair_state(new, plan: dict, ev: Event, factor: float = 0.0) -> State:
    """Push back only what has to move."""
    fz = frozen(new, plan, ev.now)
    st = State(new, ev.now, change_price(plan, ev.now, factor), **fz)
    for g in fz["fixed_opt"]:                       # partly loaded: carry on exactly as planned
        rest = {int(t): q for t, q in plan[g]["moves"].items() if int(t) >= ev.now}
        if not st.place(g, 0, plan[g]["bay"], rest):
            raise RuntimeError(f"{new.name}: shipment {g} cannot be finished")
        st.locked[g] = True
    todo = [g.id for g in new.shipments if g.id not in fz["fixed_opt"]]
    here = [g for g in todo if g in fz["fixed_bay"]]
    coming = [g for g in todo if g not in fz["fixed_bay"]]
    # Boxes in the yard are settled first (their bay is fixed). Room on trains that is booked for
    # boxes still to come is kept for them meanwhile.
    booked = [(int(plan[g]["option"].split(":")[1]), g) for g in coming if plan[g]["option"].startswith("train")]
    for sign, group in ((-1, here), (1, coming)):
        for k, g in booked:
            st.wag[k] += sign * st.teu[g]
            st.pay[k] += sign * new.shipments[g].gross_t * st.n[g]
        for g in keep_what_works(st, plan, group):
            next_best(st, plan, g)
    return st


def keep_what_works(st: State, plan: dict, group: list) -> list:
    """Same way of leaving, same bay, where that is still possible. Returns the others."""
    first_move = {g: min([int(t) for t in plan[g]["moves"]], default=st.T) for g in group}
    waiting = []
    for g in sorted(group, key=lambda g: (first_move[g], g)):
        want, p = label(plan[g]["option"]), plan[g]["bay"]
        c = st.delta(g)
        if not any(label(o.key) == want and np.isfinite(c[i, p]) and st.place(g, i, p)
                   for i, o in enumerate(st.opts[g])):
            waiting.append(g)
    return sorted(waiting, key=lambda g: (st.rel[g], g))


def next_best(st: State, plan: dict, g: int) -> None:
    """First train with room, then road; the published bay if possible, else the one nearest the quay."""
    c = st.delta(g)
    rank = {"train": 0, "road": 1, "hold": 2}
    opts = st.opts[g]
    near = np.argsort(np.array([b.d_quay for b in st.inst.bays]), kind="stable")
    bays = [plan[g]["bay"]] + [int(p) for p in near if p != plan[g]["bay"]]
    for i in sorted(range(len(opts)), key=lambda i: (rank[opts[i].kind], opts[i].out, i)):
        for p in bays:
            if np.isfinite(c[i, p]) and st.place(g, i, p):
                return
    raise RuntimeError(f"{st.inst.name}: shipment {g} cannot be placed")


def reoptimise(new, plan: dict, ev: Event, factor: float, seed: int = 0, iters: int = 1500) -> dict:
    st = repair_state(new, plan, ev, factor)
    return search(new, seed, iters, start=st)["state"].plan()


def reoptimise_exact(new, plan: dict, ev: Event, factor: float, time_limit: float = 60.0, threads: int = 1) -> dict:
    b = build(new, ev.now, change_price(plan, ev.now, factor), **frozen(new, plan, ev.now))
    r = solve_highs(b, time_limit=time_limit, threads=threads, gap=1e-6)
    r["plan"] = to_plan(b, r["x"]) if r["x"] is not None else None
    return r


def changes(new, plan: dict, after: dict, now: int) -> dict:
    way = sum(g.n for g in new.shipments if label(plan[g.id]["option"]) != label(after[g.id]["option"]))
    bay = sum(g.n for g in new.shipments if plan[g.id]["bay"] != after[g.id]["bay"])
    return {"boxes_changed_way": way, "boxes_changed_bay": bay}


def priced(new, plan: dict, after: dict, now: int, factor: float) -> float:
    """Cost plus the price of the changes: what the re-optimisation minimises."""
    c = changes(new, plan, after, now)
    return (kpis(new, after)["cost"] + factor * (CHANGE_WAY_PER_BOX * c["boxes_changed_way"]
                                                 + CHANGE_BAY_PER_BOX * c["boxes_changed_bay"]))


def random_event(inst, plan: dict, kind: str, seed: int) -> Event:
    rng = random.Random(f"{inst.name}-{kind}-{seed}")
    if kind == "ship":
        v = 1 + int(rng.random() * (len(inst.ships) - 1))
        return Event("ship", v, max(0, inst.ships[v]["eta"] - 2), 2 + int(rng.random() * 5))
    if kind == "train":
        used = sorted({int(r["option"].split(":")[1]) for r in plan.values() if r["option"].startswith("train")})
        k = inst.trains[used[int(rng.random() * len(used))]]
        return Event("train", k.id, k.open, 2 + int(rng.random() * 5))
    b = int(rng.random() * sum(not x.remote for x in inst.blocks))
    here = [inst.shipments[i].release for i, r in plan.items() if inst.bays[r["bay"]].block == b]
    last = max(g.release for g in inst.shipments)
    now = 2 + int(rng.random() * max(1, last - 1)) if here else 2
    return Event("block", b, now, 3 + int(rng.random() * 4))
