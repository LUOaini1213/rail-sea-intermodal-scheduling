"""Data classes, options and costs shared by the solvers.

Time is cut into periods of `period_h` hours. A period index t covers [t*period_h, (t+1)*period_h).
Money is in yuan. The checker in `check.py` recomputes everything on its own and imports nothing
from this file.

Words used in the code
  shipment  one customer's boxes from one ship; same destination and size; never split
  bay       a slice of a yard block that holds a limited number of TEU
  option    how a shipment leaves: on a train, by road in a given period, or not planned ("hold")
  out       first period in which the shipment no longer occupies its bay
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace

PARAMS = {
    # objective weights (all assumptions unless docs/sources.md says otherwise)
    "late_per_box_h": 40.0,
    "truck_per_km": 10.0,
    "rehandle_each": 40.0,
    "hold_per_box": 8000.0,
    "kwh_price": 0.8,
    # freight tariffs per box: (fixed, per km) by TEU size
    "rail_tariff": {"1": [500.0, 2.0], "2": [680.0, 2.7]},
    "road_tariff": {"1": [300.0, 5.0], "2": [300.0, 7.0]},
    # share of a buried shipment's boxes that must be moved once (calibrated, docs/design.md)
    "rehandle_share": 0.8,
    # energy per unit of yard work
    "kwh_per_lift": 2.75,
    "kwh_per_km": 1.52,
    # yard truck cycle
    "truck_kmh": 15.0,
    "truck_handover_min": 3.0,
    # road pickup is offered this many periods after the boxes are available
    "road_offsets": [2, 6],
}


@dataclass(frozen=True)
class Dest:
    id: int
    name: str
    km: int
    road_h: int


@dataclass(frozen=True)
class Shipment:
    id: int
    ship: int
    dest: int
    size: int       # TEU per box: 1 (20 ft) or 2 (40 ft)
    n: int          # boxes
    gross_t: float  # gross tonnes per box
    release: int    # period in which the boxes come off the ship and enter the yard
    due_h: float    # hour at which the customer wants them at the destination

    @property
    def teu(self) -> int:
        return self.size * self.n


@dataclass(frozen=True)
class Train:
    id: int
    dest: int
    open: int       # first loading period
    close: int      # the train leaves at the start of this period
    wagons: int     # each carries one 40 ft or two 20 ft boxes
    payload_t: float
    travel_h: int
    track: int


@dataclass(frozen=True)
class Block:
    id: int
    name: str
    d_quay: float
    d_rail: float
    lifts: tuple    # yard machine lifts available per period
    remote: bool = False


@dataclass(frozen=True)
class Bay:
    id: int
    block: int
    teu: int
    d_quay: float
    d_rail: float


@dataclass(frozen=True)
class Option:
    kind: str       # "train", "road" or "hold"
    train: int      # train id or -1
    pickup: int     # road pickup period or -1
    out: int
    arrive_h: float

    @property
    def key(self) -> str:
        if self.kind == "train":
            return f"train:{self.train}"
        return f"road:{self.pickup}" if self.kind == "road" else "hold"


@dataclass(frozen=True)
class Instance:
    name: str
    periods: int
    period_h: int
    ships: tuple        # dicts with id, name, eta
    dests: tuple
    shipments: tuple
    trains: tuple
    blocks: tuple
    bays: tuple
    rail_lifts: tuple   # track-side lifts per period, shared by all trains
    truck_min: tuple    # yard truck minutes per period
    params: dict

    # ---- options -----------------------------------------------------------------
    def options(self, g: Shipment, now: int = 0) -> list:
        """Every way shipment g can leave, given that nothing can be moved before `now`."""
        first = max(g.release + 1, now)
        out = []
        for k in self.trains:
            if k.dest == g.dest and k.close - 1 >= first:
                out.append(Option("train", k.id, -1, k.close,
                                  k.close * self.period_h + k.travel_h))
        road_h = self.dests[g.dest].road_h
        seen = set()
        for off in self.params["road_offsets"]:
            t = max(g.release, now) + off
            if t < self.periods and t not in seen:
                seen.add(t)
                out.append(Option("road", -1, t, t + 1, (t + 1) * self.period_h + road_h))
        out.append(Option("hold", -1, -1, self.periods, float(self.periods * self.period_h)))
        return out

    # ---- costs -------------------------------------------------------------------
    def late_h(self, g: Shipment, opt: Option) -> float:
        """Late hours per box."""
        return max(0.0, opt.arrive_h - g.due_h)

    def road_premium(self, g: Shipment) -> float:
        """What one box costs by road on top of what it would cost by rail."""
        km = self.dests[g.dest].km
        rf, rk = self.params["road_tariff"][str(g.size)]
        tf, tk = self.params["rail_tariff"][str(g.size)]
        return max(0.0, rf + rk * km - tf - tk * km)

    def box_km(self, bay: Bay, opt: Option) -> float:
        """Yard truck km per box: quay to bay and back, and bay to track and back for trains."""
        return 2.0 * (bay.d_quay + (bay.d_rail if opt.kind == "train" else 0.0))

    def lifts_per_box(self, opt: Option) -> int:
        """Into the yard; out of the yard; onto the wagon."""
        return {"train": 3, "road": 2, "hold": 1}[opt.kind]

    def static_cost(self, g: Shipment, opt: Option, bay: Bay) -> float:
        """Everything except rehandling."""
        p = self.params
        km = self.box_km(bay, opt)
        kwh = km * p["kwh_per_km"] + self.lifts_per_box(opt) * p["kwh_per_lift"]
        per_box = p["late_per_box_h"] * self.late_h(g, opt) + p["truck_per_km"] * km + p["kwh_price"] * kwh
        if opt.kind == "road":
            per_box += self.road_premium(g)
        elif opt.kind == "hold":
            per_box += p["hold_per_box"]
        return g.n * per_box

    def rehandle_moves(self, g: Shipment) -> float:
        """Expected extra lifts if shipment g sits on boxes that must leave before it."""
        return self.params["rehandle_share"] * g.n

    def rehandle_cost(self, g: Shipment) -> float:
        p = self.params
        return self.rehandle_moves(g) * (p["rehandle_each"] + p["kwh_price"] * p["kwh_per_lift"])

    def minutes_in(self, b: Block) -> float:
        p = self.params
        return 120.0 * b.d_quay / p["truck_kmh"] + p["truck_handover_min"]

    def minutes_out(self, b: Block) -> float:
        p = self.params
        return 120.0 * b.d_rail / p["truck_kmh"] + p["truck_handover_min"]

    # ---- io ----------------------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1) + "\n"

    def with_params(self, **kw) -> "Instance":
        return replace(self, params={**self.params, **kw})


def from_dict(d: dict) -> Instance:
    return Instance(
        d["name"], d["periods"], d["period_h"], tuple(d["ships"]),
        tuple(Dest(**x) for x in d["dests"]),
        tuple(Shipment(**x) for x in d["shipments"]),
        tuple(Train(**x) for x in d["trains"]),
        tuple(Block(**{**x, "lifts": tuple(x["lifts"])}) for x in d["blocks"]),
        tuple(Bay(**x) for x in d["bays"]),
        tuple(d["rail_lifts"]), tuple(d["truck_min"]), d["params"],
    )


def load(path) -> Instance:
    with open(path, encoding="utf-8") as f:
        return from_dict(json.load(f))


# ---- plans ---------------------------------------------------------------------------
# A plan is {shipment id: {"bay": bay id, "option": key, "moves": {period: boxes}}}.
# "moves" are the boxes lifted out of the yard per period (loading, or road pickup).

def option_by_key(inst: Instance, g: Shipment, key: str, now: int = 0) -> Option:
    """Decode an option key without needing to know which options were offered."""
    if key == "hold":
        return Option("hold", -1, -1, inst.periods, float(inst.periods * inst.period_h))
    kind, val = key.split(":")
    if kind == "train":
        k = next(k for k in inst.trains if k.id == int(val))
        return Option("train", k.id, -1, k.close, k.close * inst.period_h + k.travel_h)
    t = int(val)
    return Option("road", -1, t, t + 1, (t + 1) * inst.period_h + inst.dests[g.dest].road_h)


def top_first(inst: Instance, plan: dict, now: int = 0) -> dict:
    """Say which shipment's boxes are loaded when, without changing how many boxes a train gets from
    a block in each period: whatever came into the yard last (and lies on top) goes first.

    Costs and limits stay exactly the same; only avoidable digging disappears. Moves before `now`
    are left alone.
    """
    new, groups = {}, {}
    for g in inst.shipments:
        rec = plan[g.id]
        new[g.id] = {**rec, "moves": dict(rec["moves"])}
        if rec["option"].startswith("train"):
            groups.setdefault((rec["option"], inst.bays[rec["bay"]].block), []).append(g)
    for items in groups.values():
        load, need = {}, {}
        for g in items:
            moves = {int(t): q for t, q in plan[g.id]["moves"].items()}
            new[g.id]["moves"] = {str(t): q for t, q in sorted(moves.items()) if t < now}
            need[g.id] = g.n - sum(q for t, q in moves.items() if t < now)
            for t, q in moves.items():
                if t >= now:
                    load[t] = load.get(t, 0) + q
        for t in sorted(load):
            for g in sorted(items, key=lambda g: (-g.release, -g.id)):
                k = min(load[t], need[g.id]) if g.release < t else 0
                if k:
                    new[g.id]["moves"][str(t)] = k
                    need[g.id] -= k
                    load[t] -= k
    return new


def buried(inst: Instance, placed: dict) -> list:
    """Ids of shipments that sit on top of boxes that must leave earlier.

    placed: {shipment id: (bay id, out)}. Shipment h is buried-over (must be moved once) if some
    g in the same bay came in earlier (is underneath), is still there when h arrives, and
    leaves before h does.
    """
    rel = {g.id: g.release for g in inst.shipments}
    by_bay = {}
    for i, (p, out) in placed.items():
        by_bay.setdefault(p, []).append((rel[i], out, i))
    res = []
    for items in by_bay.values():
        for rh, oh, h in items:
            if any(rg < rh < og < oh for rg, og, _ in items):
                res.append(h)
    return sorted(res)


def rehandles_by_loading_time(inst: Instance, plan: dict) -> float:
    """The same rough count, but a shipment is gone once its last box is loaded, not when the train
    leaves. Not used by the models; it shows how much that simplification matters."""
    gone = {i: (r["bay"], 1 + max((int(t) for t in r["moves"]), default=inst.periods - 1)) for i, r in plan.items()}
    under = set(buried(inst, gone))
    return sum(inst.rehandle_moves(g) for g in inst.shipments if g.id in under)


def kpis(inst: Instance, plan: dict) -> dict:
    """Cost and indicators of a plan (same definitions as the models use)."""
    p = inst.params
    late = late_boxes = road = hold = 0
    km = lifts = premium = 0.0
    placed = {}
    for g in inst.shipments:
        rec = plan[g.id]
        opt = option_by_key(inst, g, rec["option"])
        bay = inst.bays[rec["bay"]]
        placed[g.id] = (bay.id, opt.out)
        lh = inst.late_h(g, opt)
        late += g.n * lh
        late_boxes += g.n if lh > 0 else 0
        km += g.n * inst.box_km(bay, opt)
        lifts += g.n * inst.lifts_per_box(opt)
        if opt.kind == "road":
            road += g.n
            premium += g.n * inst.road_premium(g)
        elif opt.kind == "hold":
            hold += g.n
    byid = {g.id: g for g in inst.shipments}
    rehandles = sum(inst.rehandle_moves(byid[i]) for i in buried(inst, placed))
    kwh = km * p["kwh_per_km"] + (lifts + rehandles) * p["kwh_per_lift"]
    cost = (p["late_per_box_h"] * late + premium + p["hold_per_box"] * hold + p["truck_per_km"] * km
            + p["rehandle_each"] * rehandles + p["kwh_price"] * kwh)
    return {
        "cost": round(cost, 4),
        "late_box_h": round(float(late), 4),
        "late_boxes": late_boxes,
        "road_boxes": road,
        "hold_boxes": hold,
        "road_premium": round(premium, 2),
        "yard_km": round(km, 3),
        "rehandles": round(rehandles, 3),
        "kwh": round(kwh, 3),
        "operating_cost": round(cost - p["late_per_box_h"] * late, 4),
        "boxes": sum(g.n for g in inst.shipments),
    }


def fmt_hour(period: float, period_h: int) -> str:
    h = int(round(period * period_h))
    return f"D{h // 24 + 1} {h % 24:02d}:00"


def ceil_div(a: float, b: float) -> int:
    return int(math.ceil(a / b - 1e-9))
