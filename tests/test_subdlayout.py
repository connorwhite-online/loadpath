"""
subdlayout: a coarse layout's rectangles laid on a fine fitted surface,
one B-spline each (few faces, the fine surface's accuracy).

A cube cage is the layout (8 star points, 6 rectangles); the fine surface
is the cube subdivided twice and bulged by a smooth bump, so its limit
surface is not the cube's own. The faces must sew into one valid solid,
stay within the tolerance of the fine limit surface at its samples, and
meet G1 along the lines (the ribbon rows: the same direction on both
sides of every pole).

Run: `python3 tests/test_subdlayout.py` (seconds).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from loadpath import subd, subdlayout as sl


def _cube():
    V = np.array([[x, y, z] for x in (-10.0, 10.0) for y in (-10.0, 10.0) for z in (-10.0, 10.0)])
    i = {tuple(int(c > 0) for c in v): k for k, v in enumerate(V)}
    Q = [[i[0, 0, 0], i[0, 1, 0], i[1, 1, 0], i[1, 0, 0]], [i[0, 0, 1], i[1, 0, 1], i[1, 1, 1], i[0, 1, 1]],
         [i[0, 0, 0], i[1, 0, 0], i[1, 0, 1], i[0, 0, 1]], [i[0, 1, 0], i[0, 1, 1], i[1, 1, 1], i[1, 1, 0]],
         [i[0, 0, 0], i[0, 0, 1], i[0, 1, 1], i[0, 1, 0]], [i[1, 0, 0], i[1, 1, 0], i[1, 1, 1], i[1, 0, 1]]]
    return subd.Cage(V, Q)


def _fine(cage, levels=2):
    c = cage
    for _ in range(levels):
        S, Q2, _ = subd.subdivision_matrix(c)
        c = subd.Cage(S @ c.V, Q2)
    V = c.V.copy()
    # a smooth bump on the +z face: the fine surface is no longer the layout's own limit
    r2 = V[:, 0] ** 2 + V[:, 1] ** 2
    V[:, 2] += np.where(V[:, 2] > 0, 3.0 * np.exp(-r2 / 40.0), 0.0)
    return subd.Cage(V, c.Q)


def _normal(s, u, v):
    _, C, bu, bv = s
    du = sl._rowkron(sl._ddesign(bu, u), sl._design(bv, v)) @ C.reshape(-1, 3)
    dv = sl._rowkron(sl._design(bu, u), sl._ddesign(bv, v)) @ C.reshape(-1, 3)
    n = np.cross(du, dv)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def test_cube_layout_on_a_bulged_surface():
    from OCP.BRepCheck import BRepCheck_Analyzer

    layout = _cube()
    fine = _fine(layout)
    tol = 0.02
    surfaces, rep = sl.lay_on(fine, layout, tol, level=4)
    assert rep["faces"] == 6 and rep["layoutStars"] == 8, rep
    assert rep["folded"] == 0, rep
    # every sample of the fine surface the fits read is within the tolerance (sides included)
    assert rep["toFine"]["max"] <= tol, rep["toFine"]
    shape, free = subd.to_brep(surfaces)
    assert free == 0 and BRepCheck_Analyzer(shape).IsValid()
    # G1 along every line: both faces' normals at the same points of a shared side
    grids, _ = sl.rectangles(layout)
    x = np.linspace(0.0, 1.0, 51)
    seen = {}
    for r, Vg in enumerate(grids):
        nu, nv = Vg.shape[0] - 1, Vg.shape[1] - 1
        z = np.zeros_like(x)
        for run, (u, v) in (([Vg[i, 0] for i in range(nu + 1)], (x * nu, z)),
                            ([Vg[nu, j] for j in range(nv + 1)], (z + nu, x * nv)),
                            ([Vg[i, nv] for i in range(nu + 1)], (x * nu, z + nv)),
                            ([Vg[0, j] for j in range(nv + 1)], (z, x * nv))):
            a, b = int(run[0]), int(run[-1])
            n = _normal(surfaces[r], u, v)
            seen.setdefault((min(a, b), max(a, b)), []).append(n if a < b else n[::-1])
    worst = 0.0
    for e, ns in seen.items():
        assert len(ns) == 2, e
        worst = max(worst, float(np.degrees(np.arccos(np.clip((ns[0] * ns[1]).sum(1), -1, 1))).max()))
    assert worst < 1.0, worst


if __name__ == "__main__":
    import time

    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"{name} ok {time.time() - t0:.1f}s")
