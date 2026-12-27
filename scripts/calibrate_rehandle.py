"""Where `rehandle_share` comes from.

Random bays (not the evaluation instances) are filled and emptied box by box with the stacking rule
in replay.py. The share is the number of rehandled slots divided by the slots of shipments that sit
on boxes leaving earlier. One seed is used to choose the share, another to see how well it carries over.
The models use 0.8. That was chosen from the first version of replay.py (0.84), before any planning
result was looked at; see the change list in docs/design.md for what was corrected later.
Writes results/rehandle_calibration.json.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import _path  # noqa: F401  (must come before railsea)

from railsea.core import PARAMS
from railsea.replay import ROWS, TIERS, replay_bay

ROOT = Path(__file__).resolve().parents[1]


def random_bay(rng: random.Random) -> list:
    """3 to 7 shipments of 4 to 12 boxes; never more than 90% of the slots in use."""
    ships, used = [], [0] * 80
    cap = int(0.9 * ROWS * TIERS)
    for sid in range(rng.randint(3, 7)):
        n, size = rng.randint(4, 12), 2 if rng.random() < 0.6 else 1
        slots = n if size == 2 else (n + 1) // 2
        rel = 2 * rng.randint(0, 10)
        out = rel + 2 * rng.randint(1, 10)
        if max(used[rel:out]) + slots > cap:
            continue
        for t in range(rel, out):
            used[t] += slots
        ships.append((sid, slots, size, rel, out))
    return ships


def measure(seed: int, bays: int, rule: str) -> dict:
    rng = random.Random(seed)
    pairs, lost = [], 0
    for _ in range(bays):
        ships = random_bay(rng)
        ev = []
        for sid, slots, size, rel, out in ships:
            ev += [(rel, 1, sid, slots, size, out), (out - 1, 0, sid, slots, size, out)]
        moved, over = replay_bay(ev, rule)
        lost += over
        buried = sum(h[1] for h in ships if any(g[3] < h[3] < g[4] < h[4] for g in ships))
        pairs.append((buried, moved))
    tb, tm = sum(b for b, _ in pairs), sum(m for _, m in pairs)
    n = len(pairs)
    mb, mm = tb / n, tm / n
    cov = sum((b - mb) * (m - mm) for b, m in pairs)
    var = (sum((b - mb) ** 2 for b, _ in pairs) * sum((m - mm) ** 2 for _, m in pairs)) ** 0.5
    return {"rule": rule, "seed": seed, "bays": n, "buried_slots": tb, "rehandled_slots": tm, "slots_without_room": lost,
            "share": round(tm / tb, 4), "correlation": round(cov / var, 4)}


if __name__ == "__main__":
    fit, check = measure(1, 4000, "level"), measure(2, 4000, "level")
    out = {"fit": fit, "check": check, "careful_stacking": measure(2, 4000, "careful"),
           "used_share": PARAMS["rehandle_share"]}
    (ROOT / "results" / "rehandle_calibration.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))
