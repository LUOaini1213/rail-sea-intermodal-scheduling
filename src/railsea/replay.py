"""Replay a plan box by box, with real stacks, and count the rehandles that actually happen.

The models use a rough count (a fixed share of every shipment that sits on boxes leaving earlier).
This file does not know that rule. It builds each bay as `rows` stacks of `tiers` levels, puts boxes
in one at a time and takes them out in the planned periods, and counts every box that has to be
moved out of the way.

Two stacking rules, because what the operator does inside the bay matters as much as the plan:
  "level"    keep stacks even: always the lowest stack. Departure times are not looked at.
  "careful"  look at departure times: (1) a stack whose top box leaves at the same time or later,
             the one leaving soonest; (2) an empty stack; (3) the stack whose earliest box leaves
             latest, knowing that the new box will have to be moved later.
One slot is one 40 ft box or two 20 ft boxes. The two sizes share a stack only if nothing else fits.
"""
from __future__ import annotations

ROWS, TIERS = 6, 4


class BayStacks:
    def __init__(self, rule: str = "level", rows: int = ROWS, tiers: int = TIERS):
        self.rule, self.rows, self.tiers = rule, rows, tiers
        self.stacks = [[] for _ in range(rows)]   # each entry: [out, size, shipment ids...]
        self.moves = 0
        self.overflow = 0

    def _choose(self, out: int, size: int, avoid: int = -1) -> int:
        """Stack index for a slot leaving at `out`, or -1 if nothing fits."""
        if self.rule == "level":
            fits = [(len(s), i) for i, s in enumerate(self.stacks)
                    if i != avoid and len(s) < self.tiers and (not s or s[-1][1] == size)]
            fits = fits or [(len(s), i) for i, s in enumerate(self.stacks)
                            if i != avoid and len(s) < self.tiers]
            return min(fits)[1] if fits else -1
        good, empty, bad = [], [], []
        for i, s in enumerate(self.stacks):
            if i == avoid or len(s) >= self.tiers:
                continue
            if not s:
                empty.append((0, i))
            elif s[-1][1] != size:
                continue
            elif s[-1][0] >= out:
                good.append((s[-1][0], i))
            else:
                bad.append((-min(e[0] for e in s), i))
        for group in (good, empty, bad):
            if group:
                return min(group)[1]
        mixed = [(-min(e[0] for e in s), i) for i, s in enumerate(self.stacks)
                 if i != avoid and s and len(s) < self.tiers]
        return min(mixed)[1] if mixed else -1

    def put(self, out: int, size: int, sid: int) -> None:
        i = self._choose(out, size)
        if i < 0:
            self.overflow += 1
            return
        self.stacks[i].append([out, size, sid])

    def take(self, wanted: dict) -> int:
        """Remove slots, wanted = {shipment id: slots}, all within one period. The operator always
        takes the wanted slot with the fewest boxes on top. Returns the number of rehandled slots."""
        before, wanted = self.moves, dict(wanted)
        while any(wanted.values()):
            best = None
            for i, s in enumerate(self.stacks):
                for depth, e in enumerate(reversed(s)):
                    if wanted.get(e[2]):
                        if best is None or depth < best[0]:
                            best = (depth, i, e[2])
                        break
            if best is None:
                break
            depth, i, sid = best
            blockers = [self.stacks[i].pop() for _ in range(depth)]
            self.stacks[i].pop()
            wanted[sid] -= 1
            for e in blockers:
                j = self._choose(e[0], e[1], avoid=i)
                self.stacks[i if j < 0 else j].append(e)
                self.moves += 1
        return self.moves - before


def replay_bay(events: list, rule: str = "level") -> tuple:
    """events: (period, 0=out/1=in, sid, slots, size, out). Returns (rehandled slots, overflow)."""
    bay = BayStacks(rule)
    for t in sorted({e[0] for e in events}):
        # within a period: boxes leave first, then boxes arrive, latest departure first (underneath)
        wanted = {}
        for e in events:
            if e[0] == t and e[1] == 0:
                wanted[e[2]] = wanted.get(e[2], 0) + e[3]
        bay.take(wanted)
        for _, _, sid, slots, size, out in sorted((e for e in events if e[0] == t and e[1] == 1),
                                                  key=lambda e: (-e[5], e[2])):
            for _ in range(slots):
                bay.put(out, size, sid)
    return bay.moves, bay.overflow


def replay(inst, plan: dict, rule: str = "level") -> dict:
    """Total rehandled slots over all bays except the open remote yard."""
    from .core import option_by_key
    events = {}
    for g in inst.shipments:
        rec = plan[g.id]
        bay = inst.bays[rec["bay"]]
        if inst.blocks[bay.block].remote:
            continue
        opt = option_by_key(inst, g, rec["option"])
        slots = g.n if g.size == 2 else (g.n + 1) // 2
        ev = events.setdefault(bay.id, [])
        ev.append((g.release, 1, g.id, slots, g.size, opt.out))
        left = slots
        moves = sorted((int(t), q) for t, q in rec["moves"].items())
        done = 0
        for t, q in moves:
            done += q
            want = done if g.size == 2 else (done + 1) // 2
            take = want - (slots - left)
            if take > 0:
                ev.append((t, 0, g.id, take, g.size, opt.out))
                left -= take
    total = over = 0
    for ev in events.values():
        m, o = replay_bay(ev, rule)
        total += m
        over += o
    return {"rehandled_slots": total, "overflow_slots": over}
