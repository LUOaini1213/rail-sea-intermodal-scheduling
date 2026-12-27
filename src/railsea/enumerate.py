"""Try every combination on a tiny instance. Slow and simple on purpose: it is the reference answer."""
from __future__ import annotations

from itertools import product

from .check import check


def loadings(n: int, periods: list):
    """All ways to spread n boxes over the periods."""
    if len(periods) == 1:
        yield {periods[0]: n}
        return
    for q in range(n + 1):
        for rest in loadings(n - q, periods[1:]):
            yield {periods[0]: q, **rest}


def best_by_enumeration(inst, inst_dict: dict) -> tuple:
    """Cheapest feasible plan according to the independent checker. Returns (cost, plan, tried)."""
    choices = []
    for g in inst.shipments:
        rows = []
        for o in inst.options(g):
            if o.kind == "train":
                k = inst.trains[o.train]
                ways = list(loadings(g.n, list(range(max(k.open, g.release + 1), k.close))))
            else:
                ways = [{o.pickup: g.n} if o.kind == "road" else {}]
            for p in inst.bays:
                for w in ways:
                    rows.append({"bay": p.id, "option": o.key, "moves": {str(t): q for t, q in w.items() if q}})
        choices.append(rows)
    best, plan, tried = float("inf"), None, 0
    for combo in product(*choices):
        tried += 1
        cand = dict(enumerate(combo))
        r = check(inst_dict, cand)
        if not r["errors"] and r["cost"] < best - 1e-9:
            best, plan = r["cost"], cand
    return best, plan, tried
