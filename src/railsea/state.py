"""Working state of a partial plan: what space, wagons, lifts and truck minutes are still free.

Used by the two rules, the local search and the repair. It places or removes one shipment at a time
and keeps all capacities up to date, so a plan built through it respects every limit.
"""
from __future__ import annotations

import numpy as np

from .core import option_by_key, top_first

EPS = 1e-9


def offered(inst, g, now: int, fixed_opt: dict, also: dict) -> list:
    """The ways of leaving a shipment may choose from at period `now`."""
    if g.id in fixed_opt:
        return [option_by_key(inst, g, fixed_opt[g.id])]
    opts = inst.options(g, now)
    if g.id in also and also[g.id] not in [o.key for o in opts]:
        opts.append(option_by_key(inst, g, also[g.id]))
    return opts


class State:
    def __init__(self, inst, now: int = 0, extra=None, fixed_bay=None, fixed_opt=None, done=None, also=None):
        """The last arguments are for re-planning. now: nothing can be moved before this period.
        extra(g, option, bay): price of changing the published plan. fixed_bay / fixed_opt: shipments
        that are already in the yard / partly loaded. done: boxes already moved, {g: {period: boxes}}.
        also: one more option to offer to a shipment, {g: option key} (the published road pickup)."""
        fixed_bay, fixed_opt, done = fixed_bay or {}, fixed_opt or {}, done or {}
        self.inst, self.now = inst, now
        G, P, B, T = len(inst.shipments), len(inst.bays), len(inst.blocks), inst.periods
        self.G, self.P, self.B, self.T = G, P, B, T
        self.block = np.array([p.block for p in inst.bays])
        self.cap = np.array([p.teu for p in inst.bays])
        self.min_in = np.array([inst.minutes_in(b) for b in inst.blocks])
        self.min_out = np.array([inst.minutes_out(b) for b in inst.blocks])
        self.teu = np.array([g.teu for g in inst.shipments])
        self.n = np.array([g.n for g in inst.shipments])
        self.rel = np.array([g.release for g in inst.shipments])
        self.reh = np.array([inst.rehandle_cost(g) for g in inst.shipments])
        self.opts = [offered(inst, g, now, fixed_opt, also or {}) for g in inst.shipments]
        self.cost = []
        for g in inst.shipments:
            c = np.array([[inst.static_cost(g, o, p) for p in inst.bays] for o in self.opts[g.id]])
            if extra is not None:
                c = c + np.array([[extra(g, o, p) for p in inst.bays] for o in self.opts[g.id]])
            if g.id in fixed_bay:
                c[:, [p.id != fixed_bay[g.id] for p in inst.bays]] = np.inf
            self.cost.append(c)
        self.outs = [np.array([o.out for o in os]) for os in self.opts]
        self.train = [np.array([o.train for o in os]) for os in self.opts]
        self.occ = np.zeros((P, T + 1), dtype=np.int64)
        self.wag = np.array([2 * k.wagons for k in inst.trains], dtype=np.int64)
        self.pay = np.array([k.payload_t for k in inst.trains], dtype=float)
        self.lifts = np.array([b.lifts for b in inst.blocks], dtype=np.int64)
        self.rail = np.array(inst.rail_lifts, dtype=np.int64)
        self.truck = np.array(inst.truck_min, dtype=float)
        # Unloading cannot wait, so truck minutes for boxes still to be placed are set aside, priced
        # at the farthest regular block. The reserve is released when a shipment is placed.
        far = max(self.min_in[b.id] for b in inst.blocks if not b.remote)
        self.keep = np.where(self.rel >= now, self.n * far, 0.0)
        np.subtract.at(self.truck, self.rel, self.keep)
        self.bay = np.full(G, -1)
        self.oi = np.full(G, -1)
        self.out = np.zeros(G, dtype=np.int64)
        self.under = np.zeros(G, dtype=np.int64)      # how many shipments below g leave before g
        self.moves = [None] * G
        self.done = [dict(done.get(g, {})) for g in range(G)]      # boxes already moved before `now`
        self.locked = np.zeros(G, dtype=bool)
        self.fill = 0

    # ---- helpers -----------------------------------------------------------------
    def _inbound(self, g: int, b: int, sign: int) -> None:
        """Book (+1) or release (-1) the work of bringing shipment g from the quay into block b."""
        r = int(self.rel[g])
        if r >= self.now:
            self.lifts[b, r] -= sign * self.n[g]
            self.truck[r] -= sign * (self.n[g] * self.min_in[b] - self.keep[g])

    def plan_moves(self, g: int, o, b: int):
        """Loading of what is left of shipment g, period by period; None if it does not fit.
        self.fill picks the order of the periods: 0 earliest first, 1 latest first, 2 quietest first."""
        left = int(self.n[g]) - sum(self.done[g].values())
        if o.kind == "hold" or left == 0:
            return {}
        if o.kind == "road":
            return {o.pickup: left} if self.lifts[b, o.pickup] >= left else None
        k = self.inst.trains[o.train]
        res = {}
        span = range(max(k.open, int(self.rel[g]) + 1, self.now), k.close)
        if self.fill:
            span = reversed(span) if self.fill == 1 else sorted(span, key=lambda t: (-self.lifts[b, t], t))
        for t in span:
            q = min(left, int(self.lifts[b, t]), int(self.rail[t]), int((self.truck[t] + EPS) // self.min_out[b]))
            if q > 0:
                res[t] = q
                left -= q
                if not left:
                    return res
        return None

    def delta(self, g: int) -> np.ndarray:
        """Cost of adding shipment g for every (option, bay); inf where it cannot go.
        One row per option, one column per bay, all computed at once."""
        r, n, teu = int(self.rel[g]), int(self.n[g]), int(self.teu[g])
        outs, train = self.outs[g], self.train[g]
        c = self.cost[g].copy()
        peak = np.maximum.accumulate(self.occ[:, r:], axis=1)
        ok = peak[:, outs - r - 1].T + teu <= self.cap
        ok[(train >= 0) & ((self.wag[train] < teu)
                           | (self.pay[train] + EPS < self.inst.shipments[g].gross_t * n))] = False
        if r >= self.now:
            blk = (self.lifts[:, r] >= n) & (self.truck[r] + self.keep[g] + EPS >= n * self.min_in)
            ok &= blk[self.block]
        placed = self.bay >= 0
        below = np.nonzero(placed & (self.rel < r) & (self.out > r))[0]
        if below.size:                                  # g would be on top of these
            i, j = np.nonzero(self.out[below] < outs[:, None])
            hit = np.zeros(c.shape, dtype=bool)
            hit[i, self.bay[below[j]]] = True
            c += self.reh[g] * hit
        above = np.nonzero(placed & (self.rel > r) & (self.under == 0))[0]
        if above.size:                                  # these would be on top of g
            i, j = np.nonzero((self.rel[above] < outs[:, None]) & (self.out[above] > outs[:, None]))
            if i.size:
                h = above[j]
                c += np.bincount(i * self.P + self.bay[h], weights=self.reh[h], minlength=c.size).reshape(c.shape)
        c[~ok] = np.inf
        return c

    # ---- moves -------------------------------------------------------------------
    def place(self, g: int, i: int, p: int, moves=None) -> bool:
        o, b = self.opts[g][i], int(self.block[p])
        r, n = int(self.rel[g]), int(self.n[g])
        self._inbound(g, b, 1)                  # inbound work first, it shares the machines
        if moves is None:
            moves = self.plan_moves(g, o, b)
        if moves is None:
            self._inbound(g, b, -1)
            return False
        for t, q in moves.items():
            self.lifts[b, t] -= q
            if o.kind == "train":
                self.rail[t] -= q
                self.truck[t] -= q * self.min_out[b]
        self.occ[p, r:o.out] += self.teu[g]
        if o.kind == "train":
            self.wag[o.train] -= self.teu[g]
            self.pay[o.train] -= self.inst.shipments[g].gross_t * n
        same = self.bay == p
        self.under[g] = int((same & (self.rel < r) & (self.out > r) & (self.out < o.out)).sum())
        self.under[same & (self.rel > r) & (self.rel < o.out) & (self.out > o.out)] += 1
        self.bay[g], self.oi[g], self.out[g], self.moves[g] = p, i, o.out, moves
        return True

    def remove(self, g: int) -> None:
        o, p = self.opts[g][self.oi[g]], int(self.bay[g])
        b, r, n = int(self.block[p]), int(self.rel[g]), int(self.n[g])
        self._inbound(g, b, -1)
        for t, q in self.moves[g].items():
            self.lifts[b, t] += q
            if o.kind == "train":
                self.rail[t] += q
                self.truck[t] += q * self.min_out[b]
        self.occ[p, r:o.out] -= self.teu[g]
        if o.kind == "train":
            self.wag[o.train] += self.teu[g]
            self.pay[o.train] += self.inst.shipments[g].gross_t * n
        self.bay[g] = -1
        same = self.bay == p
        self.under[same & (self.rel > r) & (self.rel < o.out) & (self.out > o.out)] -= 1
        self.under[g] = 0
        self.oi[g], self.out[g], self.moves[g] = -1, 0, None

    def cheapest(self, g: int, c: np.ndarray):
        """(cost, option, bay) of the cheapest entry of c that can really be loaded, or None."""
        flat = c.ravel()
        bad = set()
        order = np.argsort(flat, kind="stable")
        for idx in order:
            v = flat[idx]
            if not np.isfinite(v):
                return None
            i, p = divmod(int(idx), self.P)
            b = int(self.block[p])
            if (i, b) in bad:
                continue
            if self.fits(g, i, b):
                return float(v), i, p
            bad.add((i, b))
        return None

    def can_do(self, g: int, i: int, b: int, moves: dict) -> bool:
        """Can shipment g be moved out of block b exactly in these periods?"""
        o = self.opts[g][i]
        self._inbound(g, b, 1)
        ok = all(t >= max(self.now, self.rel[g] + 1) and self.lifts[b, t] >= q for t, q in moves.items())
        if ok and o.kind == "train":
            k = self.inst.trains[o.train]
            ok = all(k.open <= t < k.close and self.rail[t] >= q and self.truck[t] + EPS >= q * self.min_out[b]
                     for t, q in moves.items())
        elif ok and o.kind == "road":
            ok = set(moves) == {o.pickup}
        self._inbound(g, b, -1)
        return ok

    def fits(self, g: int, i: int, b: int) -> bool:
        self._inbound(g, b, 1)
        ok = self.plan_moves(g, self.opts[g][i], b) is not None
        self._inbound(g, b, -1)
        return ok

    # ---- read out ----------------------------------------------------------------
    def total(self) -> float:
        idx = np.nonzero(self.bay >= 0)[0]
        return float(sum(self.cost[g][self.oi[g], self.bay[g]] for g in idx)
                     + self.reh[idx][self.under[idx] > 0].sum())

    def plan(self) -> dict:
        res = {}
        for g in range(self.G):
            moves = dict(self.done[g])
            for t, q in self.moves[g].items():
                moves[t] = moves.get(t, 0) + q
            res[g] = {"bay": int(self.bay[g]), "option": self.opts[g][self.oi[g]].key,
                      "moves": {str(t): int(q) for t, q in sorted(moves.items())}}
        return top_first(self.inst, res, self.now)

    def snapshot(self):
        return [(int(self.oi[g]), int(self.bay[g]), self.moves[g]) for g in range(self.G)]
