"""The planetary gear module of the Open BVM ventilator (whpthomas/open_bvm_ventilator, GPL-3.0), for the fits of shafts, bearings
and screws: 27 solids of the maker's own STEP file, each at its place. Fetched by url and sha256, never committed.

A NEMA 17 motor drives two printed stages. In each, four 608 bearings sit in the gear module's plate and an M8 x 20 cap
screw goes through each into the planet carrier. A loose hex bar joins the stages (docs/TOLERANCES.md reads its end play).

`plain` redraws the tapped holes: the file's helical thread faces do not close (OpenCascade calls the four solids
invalid), so every face of a thread is dropped and the hole bored again at its tap drill. Nothing else is changed.
Left out of the file by the maker, and so not asked here: the six M4 screws that clamp the stack, the four that hold the
motor, the gears' own teeth (each module is one closed solid) and so any turning.
Assumed: printed in PLA by FDM (the repository prints its parts and does not say in what, as docs/TOLERANCES.md);
the motor shaft 5 h6 (0/-0.012 mm, as NEMA 17 drawings give it).
"""
from __future__ import annotations

import functools
import math

PLANETS = ((22.89, 0.0), (0.0, 22.89), (-22.89, 0.0), (0.0, -22.89))
CORNERS = tuple((44.0 * math.sin(math.radians(60 * k)), 44.0 * math.cos(math.radians(60 * k))) for k in range(6))


ORDER = ["mount", *(f"{w}-1{k}" for w in ("screw", "bearing") for k in "abcd"), "module-1", "carrier-1",
         *(f"{w}-2{k}" for w in ("screw", "bearing") for k in "abcd"), "hex", "spacer", "module-2", "carrier-2", "motor"]


def plain(shape, holes, drill: float, keep: float, tol: float = 0.01):
    """The shape as a closed mesh, with a plain bore of `drill` mm for the thread at each (x, y) of `holes`."""
    import collections

    import manifold3d as m3
    import numpy as np
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    P = np.array(holes, float)
    BRepMesh_IncrementalMesh(shape, tol, False, 0.3, True)
    V, F, gone, ex = [], [], [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f, loc = TopoDS.Face(ex.Current()), TopLoc_Location()
        ex.Next()
        t = BRep_Tool.Triangulation_s(f, loc)
        if t is None:
            continue
        tr = loc.Transformation()
        v = [(q.X(), q.Y(), q.Z()) for q in (t.Node(k).Transformed(tr) for k in range(1, t.NbNodes() + 1))]
        if (np.linalg.norm(np.array(v)[:, None, :2] - P, axis=2).max(0) < keep).any():      # all of it round one hole
            gone += v
            continue
        turn = -1 if f.Orientation() == TopAbs_REVERSED else 1
        F += [[len(V) + k - 1 for k in t.Triangle(j).Get()][::turn] for j in range(1, t.NbTriangles() + 1)]
        V += v
    m = trimesh.Trimesh(V, F)
    m.merge_vertices()
    # what is open now are the threads' mouths, flat and nearly round: close each from its middle
    edges = collections.Counter(map(tuple, np.asarray(m.edges)))
    after = {b: a for a, b in edges if (b, a) not in edges}
    V, F = [tuple(q) for q in m.vertices], m.faces.tolist()
    while after:
        a, loop = next(iter(after)), []
        while a in after:
            loop.append(a)
            a = after.pop(a)
        V.append(tuple(np.mean([V[q] for q in loop], axis=0)))
        F += [[loop[q - 1], loop[q], len(V) - 1] for q in range(len(loop))]
    m = trimesh.Trimesh(V, F, process=False)
    k = m3.Manifold(m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
    if k.status() != m3.Error.NoError:
        raise ValueError(f"still open once its threads are out: {k.status()}")
    z = np.array(gone)
    for x, y in P:
        q = z[np.hypot(z[:, 0] - x, z[:, 1] - y) < keep][:, 2]
        if len(q):
            lo, hi = q.min(), q.max()
            k = k - m3.Manifold.cylinder(hi - lo, drill / 2, -1, 96).translate([x, y, lo])
    return k


@functools.lru_cache(1)
def solids() -> dict:
    """{id: manifold3d solid} of the module as published, but for its threads."""
    from ..interiors import _manifold, solids as every, source, union
    from ...stepparts import parts_in
    path = source("openbvm-planetary-gear")
    out = {}
    names = {"Ring Mount": ("mount", CORNERS, 3.3, 2.6), "Ring Spacer": ("spacer", CORNERS, 3.3, 2.6),
             "Planet Sun Link": ("carrier-1", PLANETS, 6.75, 4.6), "Planet Output": ("carrier-2", PLANETS, 6.75, 4.6)}
    for p in parts_in(path):
        if p.name in names:
            out[names[p.name][0]] = plain(p.shape, *names[p.name][1:])
    whole = [m for m in every(path, 0.01) if m.is_watertight]

    def like(volume, tol=0.02):
        return [m for m in whole if abs(m.volume / volume - 1) < tol]
    for n, m in enumerate(sorted(like(51941), key=lambda m: -m.bounds[0][2])):
        out[f"module-{n + 1}"] = _manifold(m)
    out["hex"] = _manifold(like(1819)[0])
    for what, volume in (("bearing", 2143), ("screw", 1731)):
        for m in like(volume):
            c = m.bounds.mean(0)
            k = min(range(4), key=lambda q: math.dist(PLANETS[q], c[:2]))
            out[f"{what}-{1 if c[2] > -9 else 2}{'abcd'[k]}"] = _manifold(m)
    motor = [m for m in whole if m.bounds[1][2] > 26.9 and m.bounds[0][2] >= -0.01 and abs(m.volume - 51941) > 2000 and m.volume < 5e5]
    out["motor"] = _manifold(union([m for m in motor if m.bounds[1][0] < 22]))
    return out


def hexagon(across, lo, hi):
    """The hex bar, `across` its flats."""
    import manifold3d as m3
    return m3.Manifold.cylinder(hi - lo, across / math.sqrt(3), -1, 6).rotate([0, 0, 30]).translate([0, 0, lo])


def product(change=None, published=False, assembly=None) -> dict:
    """The mechanism; `change`: {id: solid -> solid}, or None in place of a solid to leave the part out.

    `published`: exactly as the file has it. There the hex bar stands in the second module, whose middle is a copy of the first
    one's D-shaped bore, and the round motor shaft in the first one's: a hex bore 0.2 mm wide of the bar and a flat on the
    shaft put that right, and the motor's pilot gets 0.4 mm round it. And the printer is measured: its bearing seats come out 0.13 +-0.03 mm small, the press the plate needs
    (assumed; without it every press is `undecided`, as it should be)."""
    from . import mesh, rod
    s = dict(solids())
    if not published:
        s["module-2"] = s["module-2"] - hexagon(8.66 + 0.4, -31, -1)
        s["motor"] = s["motor"] - s["module-1"]
        s["mount"] = s["mount"] - rod(22.4, 8, (0, 0, 21))
    for i, f in (change or {}).items():
        if f is None:
            del s[i]
        else:
            s[i] = f(s[i])
    parts, fits = [], []
    for i, k in s.items():
        what = i.split("-")[0]
        q = {"id": i, "shape": mesh(k)}
        if what in ("bearing", "screw"):
            q["kind"] = what
        elif what == "motor":
            q.update(tolerance=[-0.012, 0.0], accuracy=0.1, held="screw")
        else:
            q.update(process="fdm" if published else {"type": "fdm", "holeBias": -0.13, "holeTolerance": 0.03}, material="pla")
            if what in ("module", "spacer"):
                q["held"] = "screw"                             # the M4 screws the file leaves out
        if i == "mount":
            q["ground"] = True
        parts.append(q)
    for i in s:
        what, _, at = i.partition("-")
        if what == "bearing":
            fits.append({"inner": i, "outer": f"module-{at[0]}", "class": "press"})
        elif what == "screw":
            fits.append({"inner": i, "outer": f"carrier-{at[0]}", "class": "thread"})
            if f"bearing-{at}" in s:
                fits.append({"inner": i, "outer": f"bearing-{at}"})
    fits.append({"inner": "motor", "outer": "mount", "d": 22.0})
    return {"name": "openbvm", "parts": parts, "components": [], "fits": fits, **({"assembly": assembly} if assembly else {})}


def _faults() -> dict:
    from . import Fault, rod
    x, y = PLANETS[0]
    late = [q for q in ORDER if q != "bearing-1a"]
    late.insert(late.index("carrier-1") + 1, "bearing-1a")

    def fatter(k):                                              # the shank, where it stands in the bearing
        return k + rod(8.05, 7, (x, y, 3))
    return {
        "shaft 0.05 mm over its bearing's bore": Fault("linesUp", "screw-1a", 0.05, lambda: product({"screw-1a": fatter})),
        "bearing loose in its seat, nothing under it": Fault("held", "bearing-2a", None, lambda: product(
            {"screw-2a": None, "module-2": lambda k: k - rod(22.4, 7, (x, y, -27)), "carrier-2": lambda k: k - rod(23, 14, (x, y, -41))})),
        "bolt 4 mm too long, 3.2 mm behind it": Fault("seats", "screw-1a", 4.0, lambda: product({"screw-1a": lambda k: k + rod(6.7, 4.0, (x, y, -14))}), clash=True),
        "bearing left till its carrier is on": Fault("in", "bearing-1a", None, lambda: product(assembly=late)),
        "hex bar with nothing to stop it": Fault("held", "hex", None, lambda: product({"carrier-2": lambda k: k - hexagon(9.5, -60, 60)})),
    }


GOOD = {"openbvm": product}
FAULTS = {f"openbvm: {k}": f for k, f in _faults().items()}
