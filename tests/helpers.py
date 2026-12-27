"""Small hand-made instance used by several tests."""
from __future__ import annotations

import json
from dataclasses import replace

from railsea.core import PARAMS, Bay, Block, Dest, Instance, Shipment, Train


def tiny(**over) -> Instance:
    """One ship in period 0, one in period 2, two trains to the same place, two bays and a remote yard."""
    T = 12
    params = json.loads(json.dumps(PARAMS))
    params["road_offsets"] = [2]
    d = dict(
        name="tiny", periods=T, period_h=2,
        ships=({"id": 0, "name": "船1", "eta": 0}, {"id": 1, "name": "船2", "eta": 2}),
        dests=(Dest(0, "甲站", 300, 6),),
        shipments=(Shipment(0, 0, 0, 2, 2, 20.0, 0, 20.0), Shipment(1, 0, 0, 2, 3, 20.0, 0, 40.0),
                   Shipment(2, 1, 0, 1, 2, 20.0, 2, 24.0), Shipment(3, 1, 0, 2, 2, 20.0, 2, 60.0)),
        trains=(Train(0, 0, 3, 5, 4, 130.0, 10, 0), Train(1, 0, 8, 10, 5, 160.0, 10, 0)),
        blocks=(Block(0, "A区", 0.3, 1.5, (6,) * T), Block(1, "备用场", 3.0, 3.5, (50,) * T, True)),
        bays=(Bay(0, 0, 12, 0.3, 1.5), Bay(1, 0, 8, 0.35, 1.55), Bay(2, 1, 1000, 3.0, 3.5)),
        rail_lifts=(4,) * T, truck_min=(240.0,) * T, params=params)
    d.update(over)
    return Instance(**d)


def as_dict(inst) -> dict:
    return json.loads(inst.to_json())


def with_block_lifts(inst, lifts) -> Instance:
    return replace(inst, blocks=(replace(inst.blocks[0], lifts=tuple(lifts)),) + inst.blocks[1:])
