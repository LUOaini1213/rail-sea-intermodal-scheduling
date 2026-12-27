"""Independent checker. Imports nothing from the package: it reads the plain JSON of an instance and
a plan, recomputes every limit and every cost with straightforward loops, and lists what is wrong.

check(instance_dict, plan) returns {"errors": [...], "cost": ..., "late_box_h": ..., ...}.
"""
from __future__ import annotations

import math


def check(inst: dict, plan: dict, now: int = 0, before: dict | None = None) -> dict:
    """now / before: for re-planning. Boxes that moved before `now` must match the plan `before`,
    and shipments already in the yard must stay in the bay they are in."""
    err = []
    T, H, pa = inst["periods"], inst["period_h"], inst["params"]
    bays = {b["id"]: b for b in inst["bays"]}
    blocks = {b["id"]: b for b in inst["blocks"]}
    trains = {k["id"]: k for k in inst["trains"]}
    dests = {d["id"]: d for d in inst["dests"]}
    plan = {int(k): v for k, v in plan.items()}
    ids = [g["id"] for g in inst["shipments"]]
    if sorted(plan) != sorted(ids):
        return {"errors": ["plan does not cover exactly the shipments of the instance"], "cost": math.inf}

    lifts = {}      # (block, period) -> lifts
    track = {}      # period -> lifts
    minutes = {}    # period -> truck minutes
    wag, pay = {}, {}
    stay = []       # (bay, release, out, teu, id)
    late = premium = km = box_lifts = hold = 0.0

    for g in inst["shipments"]:
        i, rec = g["id"], plan[g["id"]]
        tag = f"shipment {i}"
        if rec["bay"] not in bays:
            err.append(f"{tag}: unknown bay {rec['bay']}")
            continue
        bay = bays[rec["bay"]]
        blk = blocks[bay["block"]]
        moves = {int(t): q for t, q in rec["moves"].items()}
        if any(q <= 0 or q != int(q) for q in moves.values()):
            err.append(f"{tag}: moves must be positive whole boxes")
        kind = rec["option"].split(":")[0]
        d = dests[g["dest"]]
        dist = 2 * bay["d_quay"]
        if kind == "train":
            k = trains.get(int(rec["option"].split(":")[1]))
            if k is None:
                err.append(f"{tag}: unknown train")
                continue
            if k["dest"] != g["dest"]:
                err.append(f"{tag}: train {k['id']} goes elsewhere")
            for t in moves:
                if not k["open"] <= t < k["close"]:
                    err.append(f"{tag}: loaded in period {t}, outside the window of train {k['id']}")
            wag[k["id"]] = wag.get(k["id"], 0) + g["size"] * g["n"]
            pay[k["id"]] = pay.get(k["id"], 0.0) + g["gross_t"] * g["n"]
            out, arrive = k["close"], k["close"] * H + k["travel_h"]
            dist += 2 * bay["d_rail"]
            n_lifts = 3
        elif kind == "road":
            t = int(rec["option"].split(":")[1])
            if set(moves) - {t}:
                err.append(f"{tag}: road pickup in another period than announced")
            out, arrive = t + 1, (t + 1) * H + d["road_h"]
            if t >= T:
                err.append(f"{tag}: road pickup after the horizon")
            a, b = pa["road_tariff"][str(g["size"])]
            c, e = pa["rail_tariff"][str(g["size"])]
            premium += g["n"] * max(0.0, (a + b * d["km"]) - (c + e * d["km"]))
            n_lifts = 2
        elif kind == "hold":
            if moves:
                err.append(f"{tag}: held shipment has moves")
            out, arrive, n_lifts = T, T * H, 1
            hold += g["n"]
        else:
            err.append(f"{tag}: unknown option {rec['option']}")
            continue
        if kind != "hold" and sum(moves.values()) != g["n"]:
            err.append(f"{tag}: {sum(moves.values())} of {g['n']} boxes leave the yard")
        if any(t <= g["release"] for t in moves):
            err.append(f"{tag}: leaves the yard before it is available")
        late += g["n"] * max(0.0, arrive - g["due_h"])
        km += g["n"] * dist
        box_lifts += g["n"] * n_lifts
        stay.append((bay["id"], g["release"], out, g["size"] * g["n"], i, g["n"]))
        # work of machines and trucks
        r = g["release"]
        lifts[blk["id"], r] = lifts.get((blk["id"], r), 0) + g["n"]
        minutes[r] = minutes.get(r, 0.0) + g["n"] * (2 * blk["d_quay"] / pa["truck_kmh"] * 60 + pa["truck_handover_min"])
        for t, q in moves.items():
            lifts[blk["id"], t] = lifts.get((blk["id"], t), 0) + q
            if kind == "train":
                track[t] = track.get(t, 0) + q
                minutes[t] = minutes.get(t, 0.0) + q * (2 * blk["d_rail"] / pa["truck_kmh"] * 60 + pa["truck_handover_min"])
        if before is not None:
            old = before[i] if i in before else before[str(i)]
            past = {t: q for t, q in moves.items() if t < now}
            was = {int(t): q for t, q in old["moves"].items() if int(t) < now}
            if past != was:
                err.append(f"{tag}: changes moves that already happened")
            if r < now and rec["bay"] != old["bay"]:
                err.append(f"{tag}: already in the yard but changes bay")
            if was and rec["option"] != old["option"]:
                err.append(f"{tag}: partly loaded but changes train")

    for (b, t), q in sorted(lifts.items()):
        if t >= now and t < T and q > blocks[b]["lifts"][t]:
            err.append(f"block {b}, period {t}: {q} lifts, only {blocks[b]['lifts'][t]} possible")
    for t, q in sorted(track.items()):
        if t >= now and q > inst["rail_lifts"][t]:
            err.append(f"track side, period {t}: {q} lifts, only {inst['rail_lifts'][t]} possible")
    for t, m in sorted(minutes.items()):
        if t >= now and t < T and m > inst["truck_min"][t] + 1e-6:
            err.append(f"yard trucks, period {t}: {m:.1f} minutes, only {inst['truck_min'][t]} available")
    for k, teu in wag.items():
        if teu > 2 * trains[k]["wagons"]:
            err.append(f"train {k}: {teu} TEU on {trains[k]['wagons']} wagons")
        if pay[k] > trains[k]["payload_t"] + 1e-6:
            err.append(f"train {k}: {pay[k]:.1f} t, limit {trains[k]['payload_t']} t")
    for b in bays.values():
        here = [s for s in stay if s[0] == b["id"]]
        for t in sorted({s[1] for s in here}):
            used = sum(s[3] for s in here if s[1] <= t < s[2])
            if used > b["teu"]:
                err.append(f"bay {b['id']}, period {t}: {used} TEU, room for {b['teu']}")

    moved = 0.0
    for b, r, out, _, i, n in stay:
        under = [s for s in stay if s[0] == b and s[1] < r and r < s[2] < out]
        if under:
            moved += pa["rehandle_share"] * n
    kwh = km * pa["kwh_per_km"] + (box_lifts + moved) * pa["kwh_per_lift"]
    cost = (late * pa["late_per_box_h"] + premium + hold * pa["hold_per_box"] + km * pa["truck_per_km"]
            + moved * pa["rehandle_each"] + kwh * pa["kwh_price"])
    return {"errors": err, "cost": cost, "late_box_h": late, "road_premium": premium, "yard_km": km,
            "rehandles": moved, "kwh": kwh, "hold_boxes": hold}
