"""
The Near-DAP enclosure's lid hooks, measured as drawn and rebuilt by strain.

The enclosure (shared set, `neardap-snapfit-enclosure`, MIT) closes with four
cantilever hooks printed standing, so they bend across their layers. This
reads one hook off the STEP with snapfit.solve_hook, sizes another for the
same grip in PETG with snapfit.design, redraws the lid's four hooks and the
base's windows round it, and solves the new hook on the new lid.

    python examples/snapfit/neardap.py [out]        # about 3 minutes; needs build123d

The dimensions named below are read off the STEP; the rest of the part is
left as it is.
"""
import json
import math
import os
import sys

import build123d as bd
import trimesh

from loadpath.evals.truth.fetch import fetch, load_manifest
from loadpath.materials import material_from_spec
from loadpath.snapfit import design, ride, solve_hook

MAT = material_from_spec("petg")
SITES = [(7.70, 12.80), (31.20, 36.30)]    # the hooks' extent along y, on both sides
CEILING = 9.60                             # the lid's underside: the hooks' root
OUTER, WALL, SKIN = 14.35, 14.55, 15.60    # the hook's outer face, the base wall it passes, the base's outside
BARB = 15.05                               # the crest
FLOOR = 1.60
PLAY = 0.16                                # between the catch and the closed barb, as drawn


def mesh(shape):
    v, f = shape.tessellate(0.01)
    m = trimesh.Trimesh([tuple(p) for p in v], f)
    m.merge_vertices()
    return m


def box(x, y, z):
    return bd.Solid.make_box(x[1] - x[0], y[1] - y[0], z[1] - z[0]).moved(bd.Location((x[0], y[0], z[0])))


def both(solids):
    """The solids and their mirror images across the enclosure's middle."""
    return [t for s in solids for t in (s, s.mirror(bd.Plane.YZ))]


def one(shape):
    s = shape.solids()
    if len(s) != 1 or not s[0].is_valid:
        raise RuntimeError(f"{len(s)} solids after the rebuild")
    return s[0]


def solve(lid, t, reach, width, lead, ret, cells=4):
    y = sum(SITES[0]) / 2
    return solve_hook(mesh(lid), (OUTER - t / 2, y, CEILING), (0, 0, -1), (1, 0, 0), reach, width, BARB - WALL, MAT.E,
                      MAT.nu, lead, ret, cells=cells, back=2.4, side=2.0, depth=2.0)


def main(out="out/neardap-snaps"):
    os.makedirs(out, exist_ok=True)
    src = next(s for s in load_manifest()["sources"] if s["id"] == "neardap-snapfit-enclosure")
    base, lid = bd.import_step(str(fetch(src)[0])).solids()
    rise, undercut = BARB - OUTER, BARB - WALL
    lead0, ret0 = math.degrees(math.atan2(0.70, 0.60)), math.degrees(math.atan2(0.70, 0.55))
    drawn = solve(lid, 0.85, 6.35, 5.1, lead0, ret0)
    formula = ride(5.40, 0.85, 5.1, undercut, MAT.E, MAT.nu, 1.0, lead0, ret0, barb=rise)

    d = design("cantilever", "petg", "fdm", build=(0, 0, 1), undercut=undercut, gap=WALL - OUTER, hold=4.0, maxT=1.0,
               maxL=6.5, lead=30.0, ret=50.0)
    t, b, L = d["t"], d["b"], d["L"]
    crest, land = CEILING - L, 0.2
    run_in, run_out = rise / math.tan(math.radians(d["lead"])), rise / math.tan(math.radians(d["return"]))
    tip = crest - land - run_in
    if tip < FLOOR + 0.3:
        raise RuntimeError(f"the hook's tip at z {tip:.2f} meets the floor")
    top = crest + land + run_out * (BARB - WALL) / rise + PLAY       # where the closed barb crosses the wall, plus play

    old, hooks, fill, cut = [], [], [], []
    for y0, y1 in SITES:
        m, w = 0.5 * (y0 + y1), 0.5 * b
        old.append(box((13.2, 15.3), (y0 - 0.05, y1 + 0.05), (3.0, CEILING)))
        prof = [(OUTER - t, CEILING + 0.2), (OUTER - t, tip), (OUTER, tip), (BARB, crest - land), (BARB, crest + land),
                (OUTER, crest + land + run_out), (OUTER, CEILING + 0.2)]
        face = bd.Face(bd.Wire.make_polygon([(x, m - w, z) for x, z in prof], close=True))
        hooks.append(bd.Solid.extrude(face, bd.Vector(0, b, 0)))
        fill.append(box((WALL, SKIN), (y0 - 0.2, y1 + 0.2), (3.25, 4.95)))
        cut.append(box((OUTER - t - undercut - 0.15, WALL), (m - w - 0.3, m + w + 0.3), (tip - 0.3, CEILING)))     # its channel
        cut.append(box((WALL - 0.1, SKIN + 0.1), (m - w - 0.2, m + w + 0.2), (tip - 0.2, top)))
    lid2 = one(lid.cut(*both(old)).fuse(*both(hooks)))
    base2 = one(base.fuse(*both(fill)).cut(*both(cut)))
    clash = sum(s.volume for s in (lid2.intersect(base2) or []))
    held = sum(s.volume for s in (lid2.moved(bd.Location((0, 0, PLAY + 0.1))).intersect(base2) or []))
    rebuilt = solve(lid2, t, CEILING - tip + 0.05, b, d["lead"], d["return"], cells=5)

    rep = {"material": "petg", "allowableAcrossLayers": d["allowable"], "drawn": {"solver": drawn, "ride": formula},
           "design": d, "rebuilt": rebuilt, "closedOverlap_mm3": clash, "caughtOverlap_mm3": held,
           "pass": bool(d["pass"] and rebuilt["strain"] <= d["allowable"] and clash < 1e-3 and held > 0.05)}
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1, default=float)
    for n, s in (("lid", lid2), ("base", base2)):
        bd.export_step(s, os.path.join(out, f"{n}.step"))
        bd.export_stl(s, os.path.join(out, f"{n}.stl"), tolerance=0.01, angular_tolerance=0.1)
    print(json.dumps({k: v for k, v in rep.items() if k != "design"}, indent=1, default=float))
    print(f"hook {t} x {b} x {L} mm, crest z {crest:.2f}, tip z {tip:.2f}, window top z {top:.2f}")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
