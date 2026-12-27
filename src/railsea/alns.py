"""Adaptive large neighbourhood search, written from scratch.

One step: take a handful of shipments out of the plan, put them back one by one where they are
cheapest at that moment, and decide whether to keep the new plan. Slightly worse plans are kept
now and then (less and less often), so the search does not get stuck in the first good plan.
The ways of taking out and putting back that have worked well are used more often.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .rules import greedy_state

INF = float("inf")


# ---- which shipments to take out -----------------------------------------------------

def out_random(st, rng, q, free):
    return rng.sample(free, q)


def out_costly(st, rng, q, free):
    """Those that cost most per box above their own cheapest possible option."""
    gap = [(-(st.cost[g][st.oi[g], st.bay[g]] - st.base[g] + (st.reh[g] if st.under[g] else 0.0)) / st.n[g]
            * (0.5 + rng.random()), g) for g in free]
    return [g for _, g in sorted(gap)[:q]]


def out_related(st, rng, q, free):
    """Same destination and similar unloading time as one randomly chosen shipment."""
    a = rng.choice(free)
    ga = st.inst.shipments[a]
    d = [(abs(st.rel[g] - st.rel[a]) + (0 if st.inst.shipments[g].dest == ga.dest else 6)
          + 4 * rng.random(), g) for g in free]
    return [g for _, g in sorted(d)[:q]]


def out_train(st, rng, q, free):
    """Shipments of one destination: some from one train, the rest from its other options."""
    dest = rng.choice(st.inst.trains).dest
    pool = [g for g in free if st.inst.shipments[g].dest == dest]
    if not pool:
        return rng.sample(free, q)
    return rng.sample(pool, min(q, len(pool)))


def out_bay(st, rng, q, free):
    """Everything in a few bays."""
    res, bays = [], list(range(st.P))
    rng.shuffle(bays)
    fs = set(free)
    for p in bays:
        res += [int(g) for g in np.nonzero(st.bay == p)[0] if int(g) in fs]
        if len(res) >= q:
            break
    return res[:q]


# ---- how to put them back ------------------------------------------------------------

def back_greedy(st, rng, pool, noise=0.0):
    """In random order, each where it is cheapest."""
    order = pool[:]
    rng.shuffle(order)
    for g in order:
        c = st.delta(g)
        if noise:
            c = c * (1.0 + noise * np.array([[rng.random()] for _ in range(c.shape[0])]))
        best = st.cheapest(g, c)
        if best is None or not st.place(g, best[1], best[2]):
            return False
    return True


def back_noisy(st, rng, pool):
    return back_greedy(st, rng, pool, noise=0.3)


def back_urgent(st, rng, pool):
    """Regret order: first the shipment that would lose most if its best way out were taken."""
    left = pool[:]
    while left:
        pick = None
        for g in left:
            c = st.delta(g)
            per = np.sort(c.min(axis=1))          # best bay for each way of leaving
            regret = (per[1] - per[0]) if len(per) > 1 and np.isfinite(per[1]) else INF
            if pick is None or regret > pick[0]:
                pick = (regret, g, c)
        _, g, c = pick
        best = st.cheapest(g, c)
        if best is None or not st.place(g, best[1], best[2]):
            return False
        left.remove(g)
    return True


OUT = (out_random, out_costly, out_related, out_train, out_bay)
BACK = (back_greedy, back_noisy, back_urgent)


def polish(st, rng, free) -> None:
    """Take one shipment at a time and move it if that saves money, until nothing improves."""
    improved = True
    while improved:
        improved = False
        order = free[:]
        rng.shuffle(order)
        for g in order:
            old = (int(st.oi[g]), int(st.bay[g]), st.moves[g])
            before = st.total()
            st.remove(g)
            for st.fill in (0, 1, 2):
                best = st.cheapest(g, st.delta(g))
                if best is not None and st.place(g, best[1], best[2]):
                    if st.total() < before - 1e-6:
                        improved = True
                        break
                    st.remove(g)
            if st.bay[g] < 0:
                st.place(g, *old)


def search(inst, seed: int = 0, iters: int = 2000, start=None, log=None) -> dict:
    """start: a State to begin with (used by re-planning); default is the greedy rule."""
    rng = random.Random(seed)
    st = start if start is not None else greedy_state(inst)
    free = [g for g in range(st.G) if not st.locked[g]]
    st.base = np.array([st.cost[g].min() for g in range(st.G)])
    cur = st.total()
    best, best_snap = cur, st.snapshot()
    first = cur
    if len(free) < 2:
        return {"cost": cur, "state": st, "start_cost": first, "iterations": 0}
    w_out, w_back = [1.0] * len(OUT), [1.0] * len(BACK)
    temp0 = 0.5 * cur / st.G + 1e-9
    cool = (1e-3) ** (1.0 / max(1, iters))
    temp = temp0
    qmax = max(2, min(30, int(0.35 * len(free))))
    for it in range(iters):
        q = rng.randint(2, qmax) if rng.random() < 0.5 else rng.randint(2, max(2, min(qmax, 8)))
        i = rng.choices(range(len(OUT)), w_out)[0]
        j = rng.choices(range(len(BACK)), w_back)[0]
        snap = st.snapshot()
        st.fill = rng.randrange(3)
        pool = OUT[i](st, rng, min(q, len(free)), free)
        for g in pool:
            st.remove(g)
        ok = BACK[j](st, rng, pool)
        new = st.total() if ok else INF
        score = 0.0
        if new < best - 1e-6:
            best, best_snap, score = new, st.snapshot(), 9.0
        elif new < cur - 1e-6:
            score = 4.0
        if new < cur + 1e-9 or (ok and rng.random() < math.exp(-(new - cur) / temp)):
            score = max(score, 1.0 if abs(new - cur) > 1e-6 else 0.2)
            cur = new
        else:
            back_to(st, snap, pool)
        w_out[i] = 0.95 * w_out[i] + 0.05 * max(score, 0.1)
        w_back[j] = 0.95 * w_back[j] + 0.05 * max(score, 0.1)
        temp *= cool
        if log and (it + 1) % log == 0:
            print(it + 1, round(cur), round(best), [round(x, 2) for x in w_out], [round(x, 2) for x in w_back])
    back_to(st, best_snap, free)
    polish(st, rng, free)
    return {"cost": st.total(), "state": st, "start_cost": first, "iterations": iters}


def back_to(st, snap, touched) -> None:
    for g in touched:
        if st.bay[g] >= 0:
            st.remove(g)
    for g in touched:
        i, p, moves = snap[g]
        st.place(g, i, p, moves)


def alns(inst, seed: int = 0, iters: int = 2000) -> dict:
    return search(inst, seed, iters)["state"].plan()
