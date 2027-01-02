"""Good assemblies with one known fault put in: how many does the fit score miss? `python -m loadpath.evals.fits`.

The standard is docs/FIT.md. Each fault is wrong by construction (every gap below is drawn, so the size of the fault is
exact) and names the part and the question whose answer has to be `fail`. `undecided` and `marginal` are counted apart,
and anything else is a miss, whatever other rows say. The assemblies themselves have to come out without a `fail`: one there is a false alarm.
Makers' products are read for false alarms with `--products` (evals/interiors writes them).

`FAULTS[name]` is a `Fault`; to add one, add a line in the group of its question. A piece with its own assembly (a mechanism)
puts it in a module beside this one that defines `GOOD` and `FAULTS`, and names it in `MORE`.

Checked in tests/test_fitfaults.py: solids of the good assemblies share no volume, and those of a fault that says `clash` do.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

RESULTS = ("caught", "marginal", "undecided", "missed")
MORE = ("plugs", "made", "leads")                                # modules beside this one with their own GOOD and FAULTS

BOARD = np.array([10.0, 11.0, 6.0])                 # low corner of the 30 x 20 x 1.6 board
SEAT = 0.5                                          # play across each pair of stops
POSTS = ((5.0, 5.0), (55.0, 5.0), (5.0, 37.0), (55.0, 37.0))


@dataclass(frozen=True)
class Fault:
    question: str                                   # in, seats, held, linesUp, room, closes
    part: str                                       # whose answer has to be `fail`
    size: float | None                              # mm short, over or off
    make: Callable[[], dict]
    clash: bool = False                             # two solids share volume because of it
    issue: int | None = None                        # the piece of #239 that answers for it


def box(size, lo):
    import manifold3d
    return manifold3d.Manifold.cube(tuple(map(float, size))).translate(tuple(map(float, lo)))


def rod(d, h, at, d2=None):
    import manifold3d
    return manifold3d.Manifold.cylinder(h, d / 2, (d2 or d) / 2, circular_segments=48).translate(tuple(map(float, at)))


def mesh(man):
    import trimesh
    m = man.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)


def _product(name, parts, comps, **more) -> dict:
    return {"name": name, "parts": [{**p, "shape": mesh(p["shape"])} for p in parts],
            "components": [{**c, "shape": mesh(c["shape"])} for c in comps],
            **{k: mesh(v) if k == "exterior" else v for k, v in more.items()}}


def tray(play=SEAT, grown=(0, 0, 0), port=(0, 0, 0), opening=True, shell=None, lid=None, lip=0.4, holes=(0, 0), hole=2.9, length=8.0,
         mates=None) -> dict:
    """A 60 x 42 x 20 mm box of PA12 by SLS, 1.5 mm walls, a board in four ribs on a pad, its port in an opening on -x, a lid
    with a post onto the board, a lip `lip` mm clear of the walls and four M2.5 screws into bosses.

    `grown`: mm added to the board's size; `port`: moved by; `shell`, `lid`: a solid to add (or (sign, solid)); `holes`: the
    lid's screw holes moved by; `hole`: their diameter, 0 for none; `length` of each screw."""
    x, y, z = BOARD
    h = play / 2
    s = box((60, 42, 20), (0, 0, 0)) - box((57, 39, 20), (1.5, 1.5, 1.5))
    s += box((30 + 2 * h, 20 + 2 * h, 4.5), (x - h, y - h, 1.5))
    s -= box((26, 16, 4), (x + 2, y + 2, 0))                              # hollow from below
    s += box((1.5, 20, 8.5), (x + 30 + h, y, 1.5)) + box((x - h - 1.5, 20, 8.5), (1.5, y, 1.5))
    s += box((30, 1.5, 8.5), (x, y - h - 1.5, 1.5)) + box((30, 1.5, 8.5), (x, y + 20 + h, 1.5))
    for u, v in POSTS:
        s += rod(6, 18.5, (u, v, 1.5)) - rod(2.05, 10, (u, v, 11))
    if opening:
        s -= box((x + 2, 11, 5), (-1, y + 4.5, z + 0.6))
    t = box((60, 42, 1.5), (0, 0, 20)) + box((28, 20, 20.5 - z - 1.6 - play), (x + 1, y, z + 1.6 + play))
    t += box((57 - 2 * lip, 39 - 2 * lip, 2), (1.5 + lip, 1.5 + lip, 18.5)) - box((53.2, 35.2, 1.5), (3.4, 3.4, 18.5))
    t -= box((24, 16, 30), (x + 3, y + 2, z + 3.6 + play))               # the post is hollow, open at the top
    for u, v in POSTS:
        t -= rod(6.8, 1.5, (u, v, 18.5))                                  # the lip leaves the bosses alone
        if hole:
            t -= rod(hole, 5, (u + holes[0], v + holes[1], 18))
    s = _edit(s, shell)
    t = _edit(t, lid)
    g = np.asarray(grown, float)
    dx, dy, dz = port
    usb = box((8.0, 9, 3), (x - 8.0 + dx, y + 5.5 + dy, z + 1.6 + dz))
    return _product("tray", [
        {"id": "shell", "shape": s, "process": "sls", "material": "pa12"},
        {"id": "lid", "shape": t, "process": "sls", "material": "pa12", "held": {"by": "screw", "screws": [
            {"size": "M2.5", "head": [u + holes[0], v + holes[1], 21.5], "toward": "-z", "length": length} for u, v in POSTS]}}],
        [{"id": "board", "shape": box(np.array([30, 20, 1.6]) + g, BOARD - g / 2), "mass": 0.005},
         {"id": "port", "shape": usb, "installedOn": "board", "mass": 0.001, "alignTo": {"opening": "usb"},
          **({"mates": mates} if mates else {})}],
        openings=[{"id": "usb", "inward": "+x"}])


def _edit(solid, change):
    for sign, by in change or ():
        solid = solid + by if sign > 0 else solid - by
    return solid


def cap(bead=0.6, up=0.0, skirt=0.3, round_=False) -> dict:
    """A cap of PETG by FDM over a box, held by a bead `bead` mm high and 10 mm long in the middle of each long side, in a groove
    round the box; a cell of 6 mm in a pocket with a post above it. `up`: the bead moved up from its groove; `skirt`: the cap's room
    round the box; `round_`: the bead unbroken all round.

    A side of the cap is a strip 42.6 mm long and 1.0 thick held at its corners: pushed out 0.6 in the middle it strains
    12 y t / L^2 = 0.4%, where PETG is allowed 3.1 (snapfit.py). Unbroken, the bead would have to push the corners out too, which do not bend."""
    s, z = 1.0, 4.2                                                                    # the groove's depth; the skirt's low end
    plug = box((40, 30, 20), (0, 0, 0)) - box((37.6, 27.6, 20), (1.2, 1.2, 1.2)) + box((13.4, 13.4, 9), (13.3, 8.3, 0)) - \
        rod(10.4, 10, (20, 15, 1.2))
    plug += box((40, 30, 4), (0, 0, z)) - box((36, 26, 4), (2, 2, z))
    plug -= box((42, 32, 2), (-1, -1, z + 1)) - box((40 - 2 * s, 30 - 2 * s, 2), (s, s, z + 1))        # a thicker band to groove
    o = skirt + 1.0
    top = box((40 + 2 * o, 30 + 2 * o, 22 - z), (-o, -o, z)) - box((40 + 2 * skirt, 30 + 2 * skirt, 17), (-skirt, -skirt, 3.2))
    top += box((6, 6, 20.6 - 7.6), (17, 12, 7.6))
    r = 0.25                                                                           # its skirt meets its roof round, as a part that bends there should
    for y0, c in ((-skirt, r - skirt), (30 + skirt - r, 30 + skirt - r)):
        top += box((40 + 2 * skirt, r, r), (-skirt, y0, 20.2 - r)) - rod(2 * r, 60, (0, 0, 0)).rotate((0, 90, 0)).translate((-10, c, 20.2 - r))
    if bead and round_:
        top += box((41, 31, 1.2), (-.5, -.5, z + 1.4 + up)) - box((40 - 2 * bead, 30 - 2 * bead, 2), (bead, bead, z + 1 + up))
    elif bead:
        for y0 in (-skirt - 0.1, 30 - bead):
            top += box((10, bead + skirt + 0.1, 1.2), (15, y0, z + 1.4 + up))
    return _product("cap", [{"id": "box", "shape": plug, "process": "fdm", "material": "petg"},
                            {"id": "cap", "shape": top, "process": "fdm", "material": "petg", "held": "snap"}],
                    [{"id": "coin", "shape": rod(10, 6, (20, 15, 1.2)), "mass": 0.001}])


def ledge(short, rise=0.2):
    """A frame over the seat whose opening is `short` mm smaller than the board both ways, notched to let the port by."""
    x, y, z = BOARD
    return (1, box((34, 24, 1.5), (x - 2, y - 2, z + 1.6 + rise)) - box((30 - short, 20 - short, 9), (x + short / 2, y + short / 2, z))
            - box((3, 11, 9), (x - 2.5, y + 4.5, z)))


x, y, z = BOARD
NO_POST = [(-1, box((40, 30, 17.9), (x - 2, y - 2, 0)))]
PLUG = {"toward": "+x", "size": [9, 9.5, 3.8], "cable": 4}          # goes through the opening with 0.6 mm all round
GOOD = {"tray": tray, "tray with its plug": lambda: tray(mates=PLUG), "cap": cap}
FAULTS = {
    "a plate over the board": Fault("in", "board", None, lambda: tray(lid=NO_POST, shell=[
        (1, box((57, 39, 1.5), (1.5, 1.5, 12)) - box((10, 10, 3), (20, 16, 11)))]), issue=240),
    **{f"a ledge all round, {d:g} short": Fault("in", "board", d, lambda d=d: tray(lid=NO_POST, shell=[ledge(d)]), issue=240) for d in (0.1, 0.3, 1.0)},
    # as drawn it goes: not at the worst sizes, and with 0.5 not all of them
    "a ledge all round, 0.3 over": Fault("in", "board", 0.3, lambda: tray(lid=NO_POST, shell=[ledge(-0.3)]), issue=240),
    "a ledge all round, 0.5 over": Fault("in", "board", 0.5, lambda: tray(play=1.0, lid=NO_POST, shell=[ledge(-0.5)]), issue=240),
    **{f"board {d:g} over its gap": Fault("seats", "board", d, lambda d=d: tray(grown=(SEAT + d, 0, 0)), clash=True, issue=243) for d in (0.1, 0.3)},
    "board 0.3 under its gap": Fault("seats", "board", 0.26, lambda: tray(play=0.1), issue=243),
    "a chip of 0.5 under one corner": Fault("seats", "board", 0.5, lambda: tray(shell=[(1, box((2, 2, 1), (x + 2, y + 2, z - .5)))]), clash=True, issue=243),
    "the lid's post 0.3 into the board": Fault("seats", "board", 0.3, lambda: tray(lid=[(1, box((20, 10, 3), (x + 4, y + 5, z + 1.3)))]), clash=True, issue=243),
    "no rib on +y": Fault("held", "board", None, lambda: tray(shell=[(-1, box((34, 6, 12), (x - 2, y + 20.05, 1.5)))])),
    "nothing above the board": Fault("held", "board", None, lambda: tray(lid=NO_POST)),
    **{f"port {d:g} aside": Fault("linesUp", "port", d - 1.0, lambda d=d: tray(port=(0, d, 0)), clash=d > 1, issue=243) for d in (0.8, 1.5)},
    "port 1.3 high": Fault("linesUp", "port", 0.3, lambda: tray(port=(0, 0, 1.3)), issue=243),
    "no opening cut": Fault("linesUp", "port", None, lambda: tray(opening=False), clash=True),
    "a rib 1 mm before the port": Fault("room", "port", 1.0, lambda: tray(
        shell=[(1, box((1.5, 13, 9), (-3, y + 3.5, z)) + box((3, 13, 1.5), (-3, y + 3.5, z - 1.5)))],
        mates=PLUG), issue=244),
    **{f"lip {d:g} into the wall": Fault("closes", "lid", d, lambda d=d: tray(lip=-d), clash=True, issue=242) for d in (0.05, 0.3)},
    "lip with 0.1 of room": Fault("closes", "lid", 0.1, lambda: tray(lip=0.1), issue=242),
    "a snap with no bead": Fault("closes", "cap", None, lambda: cap(bead=0), issue=242),
    "a snap's bead 0.1 high": Fault("closes", "cap", 0.1, lambda: cap(bead=0.1), issue=242),
    "a snap's bead 1.2 above its groove": Fault("closes", "cap", 1.2, lambda: cap(up=1.2), clash=True, issue=242),
    "a bead all round square corners": Fault("closes", "cap", None, lambda: cap(round_=True), issue=242),
    "screws with no hole in the lid": Fault("closes", "lid", None, lambda: tray(hole=0), issue=241),
    "screw holes 1 mm off their bosses": Fault("closes", "lid", 1.0, lambda: tray(holes=(1.0, 0)), issue=241),
    "screw holes 0.3 off their bosses": Fault("closes", "lid", 0.1, lambda: tray(holes=(0.3, 0)), issue=241),
    "screws 0.5 past the bottom of their holes": Fault("closes", "lid", 0.5, lambda: tray(length=11.0), issue=241),
    "a bridge over a screw's head": Fault("room", "lid", None, lambda: tray(lid=[
        (1, box((10, 8, 2), (1, 1, 26)) + box((2, 8, 6), (9.5, 1, 21)))]), issue=241),
    "screws 2 mm long": Fault("closes", "lid", 2.0, lambda: tray(length=2.0), issue=241),
}
for _m in MORE:
    _m = importlib.import_module(f"{__name__}.{_m}")
    GOOD.update(_m.GOOD)
    FAULTS.update(_m.FAULTS)


MECHANISMS = ("openbvm", "so101")                   # published machines, in GOOD and FAULTS after `mechanisms()`: minutes, and a download


def mechanisms() -> None:
    for n in MECHANISMS:
        m = importlib.import_module(f"{__name__}.{n}")
        GOOD.update(m.GOOD)
        FAULTS.update(m.FAULTS)


def answer(report: dict, part: str, question: str) -> str:
    """What the report says of one part and question."""
    return report["fit"]["parts"].get(part, {}).get(question, "n/a")


def run(names=None, on_row=None) -> dict:
    """{"good": [...], "faults": [...], "table": {question: [caught, marginal, undecided, missed]}}"""
    from ...interior import grade
    out = {"good": [], "faults": [], "table": {}}
    for n, make in GOOD.items():
        if names and n not in names:
            continue
        rep = grade(make(), fit_only=True)
        row = {"name": n, "falseAlarms": [f"{p}: {q}" for p, a in rep["fit"]["parts"].items() for q, v in a.items() if v == "fail"],
               "undecided": [f"{p}: {q}" for p, a in rep["fit"]["parts"].items() for q, v in a.items() if v == "undecided"]}
        out["good"].append(row)
        on_row and on_row(row)
    for n, f in FAULTS.items():
        if names and n not in names:
            continue
        rep = grade(f.make(), fit_only=True)
        got = answer(rep, f.part, f.question)
        row = {"name": n, "question": f.question, "part": f.part, "size": f.size, "issue": f.issue, "answer": got,
               "result": {"fail": "caught"}.get(got, got if got in RESULTS else "missed")}
        out["faults"].append(row)
        out["table"].setdefault(f.question, [0] * 4)[RESULTS.index(row["result"])] += 1
        on_row and on_row(row)
    return out


def alarms(path: str) -> dict:
    """The failing answers on a maker's product (a product.json that evals/interiors wrote)."""
    from ...interior import grade, load_product
    product, base = load_product(path)
    rep = grade(product, base, fit_only=True)
    whys = [{"part": q["part"], "question": q["fit"], "why": q["why"]} for m in rep["measures"] for q in m["rows"]
            if q["verdict"] == "fail" and q.get("fit")]
    answers = [v for a in rep["fit"]["parts"].values() for v in a.values() if v != "n/a"]
    return {"name": rep["name"], "answers": len(answers), "undecided": answers.count("undecided"), "alarms": whys}
