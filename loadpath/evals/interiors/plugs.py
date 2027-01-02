"""
Plugs on makers' products (docs/FIT.md, `room`): the sockets of two products people can buy, each a body of its own at the
place its maker drew it, in its maker's housing, so that plugroom.py reads what a hand, a tool and a cable have there.

    python -m loadpath.evals.interiors.plugs [postcard|ubo ...] [--faults] [--json FILE]

**postcard**: SparkFun RTK Postcard with the Portability Shield in their own housing (CC-BY-SA-4.0). Two Qwiic sockets (SM04B-SRSS) that a
user plugs from outside through the housing's sides, and a U.FL (Hirose U.FL-R-SMT-1) on the board: "only the SMA connector is connected
by default. If users wish, they can rework the 0402 resistor on the antenna trace to utilize the u.fl connector instead"
(docs/hardware_overview.md in the maker's repository, read 2027-01-01). So the U.FL is the maker's option, not what is sold fitted; which way
its cable leaves is not said, and all four ways are read.

**ubo**: Ubo Pod (CERN-OHL-S-2.0, ubo.py). On the side board "2 STEMMA Qt connectors (one internal and one external)" and a
"MicroSD card reader extender" (boards/ubo-sideboard/v1.5.2-kicad/README.md, read 2027-01-01): the 0.5 mm flat cable of that
reader goes into a Hirose FH19C-8S-0.5SH. The front board has a U.FL on the Pi's GPIO4, for an aerial nobody ships.

Not proved here: a product sold with a U.FL plugged in.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from . import _manifold, board_body, box, named, sound, source, union


def _apart(path, which, tol=0.1):
    """(the named parts asked for {id: mesh}, every other mesh [(name, mesh)])"""
    got, rest, seen = {}, [], {}
    for n, m in named(path, tol):
        k = next((k for k, q in which.items() if q in n and seen.get(k, 0) == 0 and k not in got), None)
        if k is None:
            rest.append((n, m))
        else:
            got[k] = m
    return got, rest


def postcard():
    """x across, y toward the aerial's SMA, z out of the face with the navigation keys' board behind; the housing is open at -z."""
    which = {"housing": "Portability Interface", "ufl": "U.FL_Hirose"}
    got, rest = _apart(source("rtk-postcard-housing-step"), which)
    qw = [m for n, m in rest if "Qwiic-Horizontal" in n]
    got["qwiic-left"], got["qwiic-right"] = sorted(qw, key=lambda m: m.bounds[0, 0])
    solid = [(n, m) for n, m in rest if "Qwiic-Horizontal" not in n and not any(x in n for x in ("silkscreen", "soldermask", "_copper", "_pad"))]
    screws = [m for n, m in solid if "ANSI" in n or "Socket Head" in n]         # left out: they go in last, through the corners
    low = [m for n, m in solid if "cad_model (1)" in n or "microSD" in n]
    high = [m for n, m in solid if not any(m is q for q in screws + low)]
    big = lambda ms: [m for m in ms if m.convex_hull.volume > 0.3]              # noqa: E731
    board = board_body(big(high), [0, 0, 1], 0.5, 0.1)
    shield = board_body(big(low), [0, 0, 1], 0.5, 0.1)
    comps = [{"id": "board", "shape": board, "mass": 0.012},
             {"id": "qwiic-left", "shape": got["qwiic-left"], "installedOn": "board", "external": True,
              "mates": {"family": "qwiic", "toward": "+x"}},
             {"id": "qwiic-right", "shape": got["qwiic-right"], "installedOn": "board", "external": True,
              "mates": {"family": "qwiic", "toward": "-x"}},
             {"id": "ufl", "shape": got["ufl"], "installedOn": "board", "mates": {"family": "u.fl", "toward": "-z", "leaves": "-x", "minBendRadius": 4.5}},
             {"id": "shield", "shape": shield, "mass": 0.012}]
    return {"name": "rtk-postcard", "parts": [{"id": "housing", "shape": got["housing"], "process": "fdm", "material": "pla"}],
            "components": comps, "wires": []}


def ubo():
    """ubo.py's frame and poses, with the side board's three sockets and its flat cable on their own."""
    from . import solids
    from .ubo import _pose, raspberry_pi_4
    flip = np.diag([-1.0, 1.0, -1.0])
    at = {"cover": _pose(np.eye(3), [3.3, 25, 18]), "ring": _pose(flip, [3.3, 25, -22.2]), "side": _pose(flip, [44.7, 26, -2.3]),
          "face": _pose(flip, [45.6, -36, -20.4]), "pi": _pose([[1, 0, 0], [0, 0, 1], [0, -1, 0]], [1.1, 0, -0.8])}

    def whole(i, k, tol=0.08):
        m = union(solids(source(f"ubo-{i}-step"), tol))
        return m.apply_transform(at[k]) if k in at else m
    side, face = [], [m for m in solids(source("ubo-top-pcb-step"), 0.3) if m.convex_hull.volume > 30.0]
    sock = {"qwiic-out": [], "qwiic-in": [], "flat": []}
    for n, m in named(source("ubo-side-pcb-step"), 0.1):
        if "JST_SH4" in n:
            sock["qwiic-out" if m.bounds[0, 0] < 0 else "qwiic-in"].append(m)
        elif "FH19C" in n:
            sock["flat"].append(m)
        elif m.convex_hull.volume > 30.0 and "copper" not in n and "soldermask" not in n:
            side.append(m)
    sock = {k: union(v).apply_transform(at["side"]) for k, v in sock.items()}
    side = board_body(side, [0, 0, 1], 0.5, 0.1).apply_transform(at["side"])
    face = board_body(face, [0, 0, 1], 0.5, 0.1).apply_transform(at["face"])
    comps = [{"id": "pi", "shape": raspberry_pi_4().apply_transform(at["pi"]), "mass": 0.046},
             {"id": "side", "shape": side, "installedOn": "pi", "mass": 0.035, "joint": "plug"},
             {"id": "face", "shape": face, "installedOn": "pi", "mass": 0.045, "joint": "plug"},
             {"id": "qwiic-out", "shape": sock["qwiic-out"], "installedOn": "side", "external": True, "mates": {"family": "qwiic", "toward": "-x"}},
             {"id": "qwiic-in", "shape": sock["qwiic-in"], "installedOn": "side", "mates": {"family": "qwiic", "toward": "+x"}},
             {"id": "flat", "shape": sock["flat"], "installedOn": "side", "mates": {"family": "ffc", "toward": "-y"}}]
    case, cover, ring = whole("case", "case"), whole("cover", "cover"), whole("ring", "ring")
    return {"name": "ubo", "components": comps, "wires": [],
            "parts": [{"id": "case", "shape": case, "process": "milling", "material": "6061-t6", "accuracy": 0.1},
                      {"id": "cover", "shape": cover, "process": "fdm", "material": "abs", "held": "screw"},
                      {"id": "ring", "shape": ring, "process": "fdm", "material": "petg"}]}


PRODUCTS = {"postcard": postcard, "ubo": ubo}
PLAIN = {"size": [2.0, 5.0, 2.8], "travel": 3.0, "cable": {"type": "bundle", "wires": 4, "awg": 28, "od": 1.84}}     # SHR-04V-S, no flange


def _mates(p, **to):
    """A copy of the product with other plugs on its sockets."""
    return {**p, "components": [{**c, "mates": {**c["mates"], **to[c["id"]]}} if c["id"] in to else c for c in p["components"]]}


def _more(p, part, lo, hi, post=None):
    """A copy of the product with a block added to one of its bodies, on a post where it needs one."""
    more = [box(lo, hi)] + ([box(post[:3], post[3:])] if post else [])
    return {**p, **{k: [{**c, "shape": union([c["shape"], *more])} if c["id"] == part else c for c in p[k]] for k in ("parts", "components")}}


def variants(name, p):
    """{what: product}: other plugs its makers' sockets take."""
    return {"Qwiic plugs without a flange (SHR-04V-S)": _mates(p, **{"qwiic-left": PLAIN, "qwiic-right": PLAIN})} if name == "postcard" else {}


def faults(name, p):
    """{fault: (product, the row that has to fail, in words it starts with)}: one put in by hand for each family. Blocks start at a wall or the board: a
    loose block is no part of a body, and is not read."""
    if name == "postcard":
        return {"the housing presses on the U.FL plug": (_more(p, "housing", [31.0, 33.0, 2.8], [39.5, 38.0, 7.0]), "ufl: its plug in place")}
    return {"a rib 1 mm in front of the Qwiic socket inside": (_more(p, "case", [30.0, 57.0, -2.0], [31.4, 89.0, 4.0]), "qwiic-in: its plug in place"),
            "a part on its own board over the lever of the flat cable's socket":
                (_more(p, "side", [19.0, 66.0, -7.0], [29.0, 69.5, -5.0], post=[19.0, 69.0, -7.0, 20.0, 69.5, -2.5]), "flat: a finger on its lever"),
            "a wall the flat cable has to bend too tightly for": (_more(p, "case", [17.0, 69.8, -8.0], [31.0, 89.0, -3.3]), "flat: its cable bends away")}


def closed(product):
    """Every body of it a closed mesh, to 0.01 mm: a STEP file's own faces meet to a few thousandths."""
    for c in product["parts"] + product["components"]:
        if not c["shape"].is_watertight or len(c["shape"].faces) > 20_000:
            c["shape"] = sound(_manifold(c["shape"]).simplify(0.01))
    return product


def read(product, order=None):
    """(the rows, the order it goes together in). `order`: as read before; finding it is most of the time, and a rib changes none of it."""
    from ...interior import _Reading
    from ...interiorstandard import _wires
    from ...plugroom import order_of, rows
    r = _Reading(product, None)
    r.order = order
    return rows(r, _wires(r)), (r.order if order is not None else order_of(r)[1:])


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    out, missed = {}, 0
    for n in [x for x in a if x in PRODUCTS] or list(PRODUCTS):
        p = closed(PRODUCTS[n]())
        runs = [(n, p, None)] + [(f"{n}: {k}", q, None) for k, q in variants(n, p).items()]
        if "--faults" in a:
            runs += [(f"{n}, a fault: {k}", closed(q), row) for k, (q, row) in faults(n, p).items()]
        order = None
        for k, q, row in runs:
            print("==", k)
            got, order = read(q, order)
            out[k] = got
            for x in got if row is None else [x for x in got if x["subject"].startswith(row)]:
                print(f"  {x['verdict']:10} {x['subject']} | {x['value']} | {x['why']}", flush=True)
            if row is not None and not any(x["verdict"] == "fail" and x["subject"].startswith(row) for x in got):
                missed += 1
                print("  MISSED")
    for k in [a[a.index("--json") + 1]] if "--json" in a else []:
        with open(k, "w") as fh:
            json.dump(out, fh, indent=1)
    return missed


if __name__ == "__main__":
    sys.exit(main())
