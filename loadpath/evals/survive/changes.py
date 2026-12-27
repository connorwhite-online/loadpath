"""The parts and the changes, fixed before the first run (2026-12-25).

Each part is a brief in loadpath/evals/briefs. A change is a plain-language
request (what a person would type next) and a function that moves the brief's
gold study to match, so the scorer judges the new part against the new problem.
Nothing here is tuned after a run: a wrong change definition is fixed by adding
a dated note to README.md and re-scoring, never by editing to make a part pass.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable


@dataclass
class Change:
    id: str
    text: str                       # what the agent is told
    gold: Callable[[dict], dict]    # gold study -> changed gold study (works on a copy)
    passing: dict | None = None     # overrides of the brief's pass block


def _by_id(items, id_):
    return next(i for i in items if i.get("id") == id_)


def _cyl(shape, **kw):
    shape.update(kw)


def _walk_shapes(shape):
    yield shape
    for s in shape.get("shapes", []):
        yield from _walk_shapes(s)


# ---------------------------------------------------------------- shelf bracket
def shelf_load(g):
    g["loadCases"][0]["loads"][0]["force"] = [0, -156.96, 0]
    return g


def shelf_move_screw(g):
    for sec in ("preserve", "keepOut"):
        for item in g[sec]:
            for s in _walk_shapes(item["shape"]):
                if s.get("type") == "cylinder" and s["center"][1] == 100.0:
                    s["center"][1] = 85.0
    return g


ALU6061 = {"name": "6061-t6", "E": 68900, "nu": 0.33, "strength": 276, "density": 2.7}


def shelf_milled(g):
    g["material"] = dict(ALU6061)
    g.pop("process", None)
    g["milling"] = {"axes": 3, "directions": ["+z"], "toolDiameter": 6}
    return g


def shelf_m6(g):
    for item in g["preserve"]:
        if item["id"] == "bosses":
            for s in _walk_shapes(item["shape"]):
                if s.get("type") == "cylinder":
                    s["r"] = 8.0
    for item in g["keepOut"]:
        for s in _walk_shapes(item["shape"]):
            if s.get("type") == "cylinder":
                s["r"] = 3.25
    g["supports"][1]["shape"]["min"][1] = 0.0
    return g


def shelf_deeper(g):
    g["designSpace"][0]["max"][0] = 220.0
    _by_id(g["preserve"], "shelf")["shape"]["max"][0] = 220.0
    return g


SHELF = [
    Change("load-x2", "The shelf will now carry 32 kg, not 16 kg (still shared by two brackets, evenly along the "
           "flat). Safety factor 2 still applies; allow up to 80 g.", shelf_load, {"safetyFactor": 2, "maxMass": 80}),
    Change("move-screw", "Move the upper wall screw from y = 100 to y = 85 (boss, hole and everything about it moves "
           "with it). Nothing else changes.", shelf_move_screw),
    Change("milled-6061", "Make it from 6061-T6 aluminium plate on a 3-axis mill instead of printing it: cut from the "
           "+Z face only, one setup, 6 mm smallest end mill, so no corner or slot tighter than that. Same loads and "
           "limits.", shelf_milled, {"safetyFactor": 2, "maxMass": 60, "maxToolUnreachableVolume": 100,
                                   "maxUndercutVolume": 150}),
    Change("m6-screws", "Use M6 screws: 6.5 mm holes, each in a 16 mm diameter, 5 mm thick boss against the wall, at "
           "the same two positions. Nothing else changes.", shelf_m6),
    Change("deeper-shelf", "The shelf is deeper: the flat is now 220 mm long (x = 0 to 220), and the envelope grows to "
           "x = 0 to 220. Same total load (half of 16 kg per bracket, evenly along the flat). Allow up to 90 g.",
           shelf_deeper, {"safetyFactor": 2, "maxMass": 90}),
]


# ------------------------------------------------------------------ camera mount
def cam_heavier(g):
    g["loadCases"][0]["loads"][0]["force"][2] = -35.3
    return g


def cam_m4(g):
    g["designSpace"][0]["min"][:2] = [-24.0, -24.0]
    g["designSpace"][0]["max"][:2] = [24.0, 24.0]
    for item in g["preserve"]:
        if item["id"] == "base-bosses":
            for s, x in zip(item["shape"]["shapes"], (-15.0, 15.0)):
                s["center"][0] = x
                s["r"] = 6.2
    for item in g["keepOut"]:
        if item["id"] == "m3":
            item["id"] = "m4"
            for s, x in zip(item["shape"]["shapes"], (-15.0, 15.0)):
                s["center"][0] = x
                s["r"] = 2.2
    g["supports"][0]["region"] = "m4"
    g["supports"][1]["shape"]["min"] = [-21.0, -7.0, -0.5]
    g["supports"][1]["shape"]["max"] = [21.0, 7.0, 0.3]
    return g


def cam_material(g):
    g["material"] = "petg"
    g["process"] = {"type": "fdm", "buildDirection": "+x"}
    return g


def cam_platform(g):
    p = _by_id(g["preserve"], "platform")["shape"]["shapes"]
    p[0].update(min=[-20.0, -20.0, 55.0], max=[20.0, -6.67, 60.0])
    p[1].update(min=[-20.0, 6.67, 55.0], max=[20.0, 20.0, 60.0])
    p[2].update(min=[-6.67, -6.67, 55.0], max=[6.67, 6.67, 60.0])
    return g


def cam_taller(g):
    g["designSpace"][0]["max"][2] = 100.0
    for s in _by_id(g["preserve"], "platform")["shape"]["shapes"]:
        s["min"][2], s["max"][2] = 95.0, 100.0
    _by_id(g["keepOut"], "camera-screw")["shape"]["center"][2] = 97.5
    return g


CAMERA = [
    Change("camera-1200g", "The camera is now 1.2 kg (still 3 g in any direction). Nothing else changes.", cam_heavier),
    Change("m4-wider", "Bolt it with two M4 screws instead, at x = -15 and x = +15 (y = 0): 4.4 mm holes, each in a "
           "12.4 mm diameter, 6 mm thick boss, still at least 3 mm of wall. The envelope grows to x and y of "
           "+/-24 mm. Nothing else changes.", cam_m4),
    Change("petg-lying", "Print it in PETG, lying on its side so the layers stack along X. Same loads, same limits.",
           cam_material),
    Change("platform-40", "The camera plate is bigger: the platform is now 40 x 40 mm, 5 mm thick (z = 55 to 60, "
           "centred on the same hole), still with its 6.5 mm hole. Nothing else changes.", cam_platform),
    Change("taller-100", "Make it 100 mm tall: the platform is now at z = 95 to 100 with its hole axis through "
           "z = 97.5, and the envelope is z = 0 to 100. Nothing else changes.", cam_taller),
]


# ------------------------------------------------------------- belt tensioner
def belt_load(g):
    g["loadCases"][0]["loads"][0]["force"] = [106, 106, 0]
    return g


def belt_idler(g):
    g["designSpace"][0]["max"][0] = 80.0
    for sec in ("preserve", "keepOut"):
        for item in g[sec]:
            if item["id"] == "idler" or item["id"] == "idler-boss":
                item["shape"]["center"][0] = 70.0
    return g


def belt_thin_pla(g):
    g["material"] = "pla"
    g["designSpace"][0]["min"][2], g["designSpace"][0]["max"][2] = -3.0, 3.0
    for item in g["preserve"]:
        item["shape"]["length"] = 6.0
    return g


def belt_reverse(g):
    g["loadCases"].append({"name": "belt-reverse", "loads": [{"region": "idler", "force": [53, -53, 0]}]})
    return g


def belt_spring(g):
    g["designSpace"][0]["min"][1] = -26.0
    for sec in ("preserve", "keepOut"):
        for item in g[sec]:
            if item["id"] in ("spring", "spring-boss"):
                item["shape"]["center"][:2] = [30.0, -18.0]
    return g


BELT = [
    Change("pull-x2", "The belt pull doubles: the resultant is now about 150 N, same direction (45 degrees toward "
           "+X+Y). Nothing else changes.", belt_load),
    Change("idler-70", "The idler axle moves out to (70, 0), and the envelope grows to x = -10 to 80. Belt pull and "
           "direction stay the same. Nothing else changes.", belt_idler),
    Change("pla-6mm", "Print it in PLA instead of PETG, and make it 6 mm thick (z = -3 to 3) with 6 mm tall bosses. "
           "Same loads.", belt_thin_pla),
    Change("both-directions", "The belt can also be fitted the other way round: besides the 75 N toward +X+Y, it "
           "must survive the same 75 N toward +X-Y (separately, not together). Nothing else changes.", belt_reverse),
    Change("spring-moves", "The spring hook moves to (30, -18) (same 4 mm hole, 3 mm of wall), and the envelope "
           "grows to y = -26 to 10. Nothing else changes.", belt_spring),
]

# ------------------------------------------------------------ milled sensor plate
def plate_load(g):
    g["loadCases"][0]["loads"][0]["force"] = [0, 0, 12000]
    g["loadCases"][1]["loads"][0]["force"] = [6000, 0, 0]
    g["goal"]["maxDeflection"] = 0.15
    return g


def plate_move(g):
    for sec in ("preserve", "keepOut"):
        for item in g[sec]:
            if item["id"] in ("sensor-boss", "m8"):
                item["shape"]["center"][0] = 40
    return g


def plate_lpbf(g):
    g["material"] = "alsi10mg"
    g.pop("milling", None)
    g["process"] = {"type": "lpbf", "buildDirection": "+z"}
    return g


def plate_tool(g):
    g["milling"]["toolDiameter"] = 10
    return g


def plate_thick(g):
    g["designSpace"][0]["max"][2] = 20
    for sec in ("preserve", "keepOut"):
        for item in g[sec]:
            for s in _walk_shapes(item["shape"]):
                if s.get("type") == "cylinder":
                    s["center"][2] = 10
                    s["length"] = 20 if sec == "preserve" else 25
    return g


PLATE = [
    Change("load-1.5x", "The sensor head got heavier and the loads grow: 12 kN pulling straight up, or 6 kN sideways "
           "along X. Safety factor 2 still, but it may flex up to 0.15 mm.", plate_load,
           {"safetyFactor": 2, "maxDeflection": 0.15, "maxToolUnreachableVolume": 100, "maxUndercutVolume": 150,
            "maxSolidFraction": 0.6}),
    Change("sensor-off-centre", "The sensor's 24 mm boss and its M8 hole move to (40, 30). Nothing else changes.",
           plate_move),
    Change("print-lpbf", "Don't machine it: make it in AlSi10Mg on a laser powder-bed printer, building along +Z. "
           "Same loads and limits, and still as light as you can.", plate_lpbf,
           {"safetyFactor": 2, "maxDeflection": 0.1, "maxSolidFraction": 0.6,
            "maxToolUnreachableVolume": None, "maxUndercutVolume": None}),
    Change("bigger-cutter", "The shop's smallest end mill is now 10 mm (not 6 mm), so no pocket corner or slot can "
           "be tighter than that. Everything else is the same.", plate_tool),
    Change("thicker-20", "Make the plate 20 mm thick (z = 0 to 20), bosses the full thickness. Nothing else "
           "changes.", plate_thick),
]

EXTRA = {"belt-tensioner-fdm": BELT}   # defined, not part of the first sweep
PARTS = {"shelf-bracket-pla": SHELF, "camera-mount-pla": CAMERA, "milled-sensor-plate-6061": PLATE}


ALL = {**PARTS, **EXTRA}


def changed_brief(brief: dict, change: Change) -> dict:
    """The brief dict the scorer reads, with the gold study moved by the change."""
    b = copy.deepcopy(brief)
    b["gold"] = change.gold(copy.deepcopy(brief["gold"]))
    if change.passing:
        b["pass"] = {**b["pass"], **change.passing}
    b["id"] = f"{brief['id']}--{change.id}"
    return b
