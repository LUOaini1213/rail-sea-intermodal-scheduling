"""Documented random instance generator. Everything here is synthetic; no port's real data.

Public figures used: at most 55 wagons and 3000 t per train (docs/sources.md). The rest are
assumptions written down in docs/design.md. Only random.Random.random() is used, so instances are
the same on every machine.
"""
from __future__ import annotations

import hashlib
import math
import random

from .core import PARAMS, Bay, Block, Dest, Instance, Shipment, Train

MAX_WAGONS, MAX_TRAIN_T, WAGON_TARE_T = 55, 3000.0, 22.0
PAYLOAD_PER_WAGON = MAX_TRAIN_T / MAX_WAGONS - WAGON_TARE_T
MACHINE_LIFTS = 20          # one machine in a 2 h period: 12 lifts/h x 2 h x 0.85, rounded down
BAY_TEU = 48                # 6 stacks x 4 tiers x 2 TEU
P40 = 0.6

SIZES = {
    # ships, shipments, dests, trains per dest, blocks, bays per block, machines per block,
    # track-side machines, boxes off the ship per period, gap between ships (periods), window, yard length km
    "small":  dict(ships=2, shipments=12, dests=2, trains=2, blocks=2, bays=3, machines=2,
                   rail_machines=2, rate=40, gap=(4, 8), window=3, length=1.6),
    "medium": dict(ships=3, shipments=40, dests=3, trains=3, blocks=3, bays=5, machines=2,
                   rail_machines=3, rate=80, gap=(3, 6), window=3, length=2.0),
    "large":  dict(ships=4, shipments=120, dests=4, trains=4, blocks=5, bays=8, machines=2,
                   rail_machines=5, rate=120, gap=(5, 9), window=4, length=2.4),
}
STATIONS = ("甲站", "乙站", "丙站", "丁站")


def generate(size: str, seed: int) -> Instance:
    s = SIZES[size]
    rng = random.Random(f"{size}-{seed}")

    def ri(lo, hi):
        return lo + int(rng.random() * (hi - lo + 1))

    def ru(lo, hi):
        return lo + rng.random() * (hi - lo)

    H = 2
    dests = []
    for d in range(s["dests"]):
        km = 50 * ri(6, 18)
        dests.append(Dest(d, STATIONS[d], km, int(math.ceil(km / 50))))
    travel = [int(math.ceil(d.km / 50)) + 4 for d in dests]

    ships, t = [], 0
    for v in range(s["ships"]):
        if v:
            t += ri(*s["gap"])
        ships.append({"id": v, "name": f"船{v + 1}", "eta": t})

    shipments = []
    per_ship = [s["shipments"] // s["ships"]] * s["ships"]
    for i in range(s["shipments"] - sum(per_ship)):
        per_ship[i] += 1
    for v, cnt in enumerate(per_ship):
        done = 0
        for _ in range(cnt):
            size_teu = 2 if rng.random() < P40 else 1
            n = ri(4, 12)
            gross = round(ru(12, 29) if size_teu == 2 else ru(14, 28), 1)
            dest = int(rng.random() * len(dests))
            release = ships[v]["eta"] + done // s["rate"]
            done += n
            due = release * H + travel[dest] + ri(0, 36)
            shipments.append(Shipment(len(shipments), v, dest, size_teu, n, gross, release, float(due)))
    last = max(g.release for g in shipments)

    trains = []
    for d in dests:
        teu = sum(g.teu for g in shipments if g.dest == d.id)
        first, final = ri(4, 7), last + ri(4, 7)
        for j in range(s["trains"]):
            close = first + (final - first) * j / (s["trains"] - 1)
            close = int(round(close)) + (ri(-1, 1) if 0 < j < s["trains"] - 1 else 0)
            wagons = int(math.ceil(max(teu, 24) / 2 / s["trains"] * ru(0.95, 1.35)))
            wagons = min(MAX_WAGONS, max(6, wagons))
            trains.append([d.id, close - s["window"], close, wagons, travel[d.id]])
    trains.sort(key=lambda k: (k[2], k[0]))
    ends, out = [], []
    for i, (d, op, cl, w, tr) in enumerate(trains):
        track = next((j for j, e in enumerate(ends) if e <= op), len(ends))
        if track == len(ends):
            ends.append(0)
        ends[track] = cl
        out.append(Train(i, d, op, cl, w, round(w * PAYLOAD_PER_WAGON, 1), tr, track))
    trains = tuple(out)
    periods = max(max(k.close for k in trains) + 2, last + 8)

    blocks, bays = [], []
    L, B = s["length"], s["blocks"]
    for b in range(B):
        along = L * (b + 0.5) / B
        side = ru(0.0, 0.8)
        dq, dr = round(along + side, 2), round(L - along + side, 2)
        blocks.append(Block(b, f"{chr(65 + b)}区", dq, dr, (MACHINE_LIFTS * s["machines"],) * periods))
        for i in range(s["bays"]):
            off = 0.03 * i
            bays.append(Bay(len(bays), b, 2 * ri(BAY_TEU // 6, BAY_TEU * 5 // 12),
                            round(dq + off, 2), round(dr + off, 2)))
    blocks.append(Block(B, "备用场", 3.0, 3.5, (200,) * periods, True))
    bays.append(Bay(len(bays), B, 100000, 3.0, 3.5))

    params = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
              for k, v in PARAMS.items()}
    rail = MACHINE_LIFTS * s["rail_machines"]
    mean_d = sum(x.d_quay + x.d_rail for x in blocks[:-1]) / (2 * B)
    need = (s["rate"] + rail) * (120.0 * mean_d / params["truck_kmh"] + params["truck_handover_min"])
    worst_in = s["rate"] * (120.0 * max(x.d_quay for x in blocks[:-1]) / params["truck_kmh"]
                            + params["truck_handover_min"])
    # 102 usable minutes per truck and period; always enough to clear the quay
    trucks = int(math.ceil(max(0.9 * need, 1.15 * worst_in) / 102.0))
    return Instance(f"{size}_s{seed}", periods, H, tuple(ships), tuple(dests), tuple(shipments), trains,
                    tuple(blocks), tuple(bays), (rail,) * periods, (102 * trucks,) * periods, params)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
