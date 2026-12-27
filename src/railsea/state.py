"""Working state of a partial plan: what space, wagons, lifts and truck minutes are still free.

Used by the two rules, the local search and the repair. It places or removes one shipment at a time
and keeps all capacities up to date, so a plan built through it respects every limit.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


class State:
    def __init__(self, inst, now: int = 0, extra=None):
        """now: nothing can be moved before this period. extra: optional {(g, option key, bay): cost}
        style callable used by re-planning to price changes to the published plan."""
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
        self.opts = [inst.options(g, now) for g in inst.shipments]
        self.cost = []
        for g in inst.shipments:
            c = np.array([[inst.static_cost(g, o, p) for p in inst.bays] for o in self.opts[g.id]])
            if extra is not None:
                c = c + np.array([[extra(g, o, p) for p in inst.bays] for o in self.opts[g.id]])
            self.cost.append(c)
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
        self.done = [dict() for _ in range(G)]        # boxes already moved before `now`
        self.locked = np.zeros(G, dtype=bool)

    # ---- helpers -----------------------------------------------------------------
    def _inbound(self, g: int, b: int, sign: int) -> None:
        """Book (+1) or release (-1) the work of bringing shipment g from the quay into block b."""
        r = int(self.rel[g])
        if r >= self.now:
            self.lifts[b, r] -= sign * self.n[g]
            self.truck[r] -= sign * (self.n[g] * self.min_in[b] - self.keep[g])

    def plan_moves(self, g: int, o, b: int):
        """Earliest-first loading of what is left of shipment g; None if it does not fit."""
        left = int(self.n[g]) - sum(self.done[g].values())
        if o.kind == "hold" or left == 0:
            return {}
        if o.kind == "road":
            return {o.pickup: left} if self.lifts[b, o.pickup] >= left else None
        k = self.inst.trains[o.train]
        res = {}
        for t in range(max(k.open, int(self.rel[g]) + 1, self.now), k.close):
            q = min(left, int(self.lifts[b, t]), int(self.rail[t]), int((self.truck[t] + EPS) // self.min_out[b]))
            if q > 0:
                res[t] = q
                left -= q
                if not left:
                    return res
        return None

    def delta(self, g: int) -> np.ndarray:
        """Cost of adding shipment g for every (option, bay); inf where it cannot go."""
        r, n, teu = int(self.rel[g]), int(self.n[g]), int(self.teu[g])
        opts = self.opts[g]
        c = self.cost[g].copy()
        inbound_ok = np.ones(self.P, dtype=bool)
        if r >= self.now:
            blk = (self.lifts[:, r] >= n) & (self.truck[r] + self.keep[g] + EPS >= n * self.min_in)
            inbound_ok = blk[self.block]
        placed = self.bay >= 0
        below = placed & (self.rel < r) & (self.out > r)
        above = placed & (self.rel > r) & (self.under == 0)
        peak = np.maximum.accumulate(self.occ[:, r:], axis=1)
        for i, o in enumerate(opts):
            if o.kind == "train" and (self.wag[o.train] < teu
                                      or self.pay[o.train] + EPS < self.inst.shipments[g].gross_t * n):
                c[i] = np.inf
                continue
            ok = inbound_ok & (peak[:, o.out - r - 1] + teu <= self.cap)
            m1 = below & (self.out < o.out)
            if m1.any():
                hit = np.zeros(self.P, dtype=bool)
                hit[self.bay[m1]] = True
                c[i] += self.reh[g] * hit
            m2 = above & (self.rel < o.out) & (self.out > o.out)
            if m2.any():
                c[i] += np.bincount(self.bay[m2], weights=self.reh[m2], minlength=self.P)
            c[i][~ok] = np.inf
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
        return res

    def snapshot(self):
        return [(int(self.oi[g]), int(self.bay[g]), self.moves[g]) for g in range(self.G)]
