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


def test_a_layout_split_along_its_own_lines():
    # the cube cage subdivided once: 6 rectangles of 2 x 2 layout edges, split at every layout edge into
    # 24 faces laid inside their parents' regions; they sew and stay within the tolerance at p99
    from OCP.BRepCheck import BRepCheck_Analyzer

    cube = _cube()
    S, Q2, _ = subd.subdivision_matrix(cube)
    layout = subd.Cage(S @ cube.V, Q2)
    fine = _fine(layout, 1)
    tol = 0.02
    surfaces, rep = sl.lay_on(fine, layout, tol, level=4, piece=1)
    assert rep["faces"] == 24 and rep["layoutStars"] == 8 and rep["folded"] == 0, rep
    assert rep["toFine"]["p99"] <= tol, rep["toFine"]
    shape, free = subd.to_brep(surfaces)
    assert free == 0 and BRepCheck_Analyzer(shape).IsValid()


def test_paths_that_want_one_lane_are_laid_apart():
    # a grid whose middle row is ten times cheaper to walk: the shortest paths of two layout edges, from one
    # side to the other in the rows either side of it, both take the lane and share its vertices; laid
    # again they share none, and each still joins its own ends
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra

    n = 12
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, w = [], [], []
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < n and j + dj < n:
                    rows.append(idx[i, j])
                    cols.append(idx[i + di, j + dj])
                    w.append(0.1 if (di == 0 and i == n // 2) else 1.0)
    A = sp.coo_matrix((w + w, (rows + cols, cols + rows)), shape=(n * n, n * n)).tocsr()
    node = {0: int(idx[n // 2 - 1, 0]), 1: int(idx[n // 2 - 1, n - 1]), 2: int(idx[n // 2 + 1, 0]),
            3: int(idx[n // 2 + 1, n - 1])}
    edges = [(0, 1), (2, 3)]
    _, pr = dijkstra(A, indices=[node[0], node[2]], return_predecessors=True)
    first = []
    for k, (a, b) in enumerate(edges):
        p = [node[b]]
        while p[-1] != node[a]:
            p.append(int(pr[k, p[-1]]))
        first.append(set(p[1:-1]))
    assert first[0] & first[1]                      # the shortest paths meet in the lane
    paths = {e: np.array([node[e[0]], node[e[1]]]) for e in edges}
    out = sl._disjoint(A, paths, edges, node, np.array(sorted(node.values())))
    p0, p1 = out[(0, 1)], out[(2, 3)]
    assert p0[0] == node[0] and p0[-1] == node[1] and p1[0] == node[2] and p1[-1] == node[3]
    assert not set(p0.tolist()) & set(p1.tolist())


def test_resurface_keeps_the_coarse_layout_only_when_it_holds_the_shape():
    # resurface._layout_brep: the cube layout on the bulged surface keeps the source's shape as well as the
    # fine limit surface does (6 faces, valid); against a baseline the faces cannot reach it falls back,
    # and a layout that does not lay is refused with its reason
    import trimesh

    from loadpath import fairfit, resurface as R

    layout = _cube()
    fine = _fine(layout)
    tol = 0.02
    surf = fairfit.limit_mesh(subd.Hierarchy(subd.Cage(fine.V, fine.Q), 4), fine.V)
    X = trimesh.sample.sample_surface(surf, 4000, seed=0)[0]
    samples = dict(X=X, buried=0.0)
    base = R.shape_gate(surf, X, tol, tol, 0.0)
    shape, faces, free, valid, q, (surfs, n) = R._layout_brep(fine, layout, tol, samples, tol, base)
    assert len(surfs) == 6 and n > 16
    assert faces == 6 and not free and valid and q["layout"] == "coarse", q
    assert q["sourceP99"] <= base["lostP99"] + tol, (q, base)
    strict = dict(base, lostP99=base["lostP99"] - 10 * tol)
    assert R._layout_brep(fine, layout, tol, samples, tol, strict)[0] is None
    shrunk = subd.Cage(layout.V * 1e-3, layout.Q)              # every layout vertex onto one surface vertex
    out = R._layout_brep(fine, shrunk, tol, samples, tol, base)
    assert out[0] is None and isinstance(out[-2], str), out
    # what is delivered is the file: a layout valid in memory whose STEP reads back invalid is refused
    from loadpath import step
    real = step.write_step
    step.write_step = lambda shape, path, **kw: dict(real(shape, path, **kw), readBackValid=False)
    try:
        out = R._layout_brep(fine, layout, tol, samples, tol, base)
    finally:
        step.write_step = real
    assert out[0] is None and "reads back invalid" in out[-2], out


def test_faces_fitted_to_the_source_follow_it_closer_than_the_fine_surface():
    # the source is a sharper bump than the fine cage's limit surface carries; fitted to the source's own
    # points the faces come closer to it than S is
    import trimesh

    from loadpath import fairfit

    layout = _cube()
    fine = _fine(layout)
    H = subd.Hierarchy(subd.Cage(fine.V, fine.Q), 5)
    truth = fairfit.limit_mesh(H, fine.V)
    V = truth.vertices.copy()
    r2 = V[:, 0] ** 2 + V[:, 1] ** 2
    V[:, 2] += np.where(V[:, 2] > 5, 0.6 * np.exp(-r2 / 8.0), 0.0)
    src = trimesh.Trimesh(V, truth.faces, process=False)
    pts = trimesh.sample.sample_surface(src, 60000, seed=1)[0]
    check = trimesh.sample.sample_surface(src, 20000, seed=2)[0]
    S = fairfit.limit_mesh(subd.Hierarchy(subd.Cage(fine.V, fine.Q), 4), fine.V)
    on_s = trimesh.proximity.closest_point(S, check)[1]
    surfaces, rep = sl.lay_on(fine, layout, 0.02, level=4, source=pts)
    shape, free = subd.to_brep(surfaces)
    assert free == 0 and rep["folded"] == 0
    on_faces = trimesh.proximity.closest_point(sl.tessellate(surfaces, 120), check)[1]
    assert np.percentile(on_faces, 99) < 0.5 * np.percentile(on_s, 99), (np.percentile(on_faces, 99),
                                                                          np.percentile(on_s, 99))


def _cube_network(fine):
    """The cube's twelve edges as polylines on the fine limit surface, the
    top face cut in two by a line from the middle of one top edge to the
    middle of the opposite one: seven regions, two of them (a side face
    each) with a T-point on their top side, so their opposite sides hold
    one and two segments."""
    H = subd.Hierarchy(fine, 4)
    P = H.M @ fine.V
    Qf = H.fine.Q
    surf = sl._Surface(P, np.concatenate([Qf[:, [0, 1, 2]], Qf[:, [0, 2, 3]]]), np.zeros_like(P))
    pt = {(x, y, z): np.array([10.0 * x, 10.0 * y, 10.0 * z]) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)}
    pt["m1"], pt["m2"] = np.array([0.0, -10.0, 10.0]), np.array([0.0, 10.0, 10.0])
    segs = []
    for a in pt:
        for b in pt:
            if isinstance(a, tuple) and isinstance(b, tuple) and a < b and sum(i != j for i, j in zip(a, b)) == 1:
                if a[2] == b[2] == 1 and a[1] == b[1]:
                    m = "m1" if a[1] == -1 else "m2"
                    segs += [(a, m), (m, b)]
                else:
                    segs.append((a, b))
    segs.append(("m1", "m2"))
    lines = []
    for a, b in segs:
        t = np.linspace(0.0, 1.0, 21)[:, None]
        lines.append(dict(points=surf.project(pt[a] * (1 - t) + pt[b] * t)[0].tolist()))
    # a polyline's ends are shared exactly: the projected corner
    ends = {}
    for (a, b), ln in zip(segs, lines):
        ends.setdefault(a, ln["points"][0])
        ends.setdefault(b, ln["points"][-1])
        ln["points"][0], ln["points"][-1] = ends[a], ends[b]

    def side(*nodes):
        out = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            k = segs.index((a, b)) if (a, b) in segs else segs.index((b, a))
            out.append([k, (a, b) not in segs])
        return out

    def region(c, mids=None):
        mids = mids or {}
        return dict(sides=[side(c[k], *mids.get(k, ()), c[(k + 1) % 4]) for k in range(4)])
    regions = [region([(-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1)]),
               region([(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)], {2: ("m1",)}),
               region([(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)], {1: ("m2",)}),
               region([(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)]),
               region([(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
               region([(-1, -1, 1), "m1", "m2", (-1, 1, 1)]),
               region(["m1", (1, -1, 1), (1, 1, 1), "m2"])]
    return dict(lines=lines, regions=regions)


def test_a_line_network_with_t_points_lays_as_faces():
    from OCP.BRepCheck import BRepCheck_Analyzer

    fine = _fine(_cube())
    tol = 0.02
    surfaces, rep = sl.lay_network(fine, _cube_network(fine), tol, level=4)
    assert rep["faces"] == 7 and not rep["leftOut"] and rep["folded"] == 0, rep
    # the two top edges cut by the middle line are one line each (the T-point's side is one curve)
    assert rep["lines"] < rep["segments"], rep
    assert rep["toFine"]["p99"] <= tol, rep["toFine"]
    shape, free = subd.to_brep(surfaces)
    assert free == 0 and BRepCheck_Analyzer(shape).IsValid()


def test_mean_value_map_reproduces_a_plane_with_an_obtuse_fan():
    # The interior vertex lies close to an edge. Mean value weights
    # reproduce linear functions even when a cotangent would be negative.
    p = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [.4, .02, 0.]])
    t = np.array([[i, (i+1) % 4, 4] for i in range(4)])
    ids, uv, folds, *_ = sl._harmonic(p, t, np.arange(4), p[:4, :2],
                                      np.tile([0., 0., 1.], (5, 1)), mean_value=True)
    assert not folds
    np.testing.assert_allclose(uv, p[ids, :2])


def test_fewer_extrema_on_a_t_junction_without_losing_fit():
    from OCP.BRepCheck import BRepCheck_Analyzer
    from loadpath import classa

    fine = _fine(_cube())
    net = _cube_network(fine)
    def read(grid):
        surfaces, report = sl.lay_network(fine, net, 0.02, extrema_grid=grid)
        shape, free = subd.to_brep(surfaces)
        assert not free and BRepCheck_Analyzer(shape).IsValid()
        assert not report["folded"] and report["faces"] == 7
        return sum(row["extrema"] for row in classa.face_metrics(shape, grid=36)), report

    before, old = read(None)
    after, new = read(36)
    assert after < before
    for a, b in zip(old["rectangles"], new["rectangles"]):
        assert b["p99"] <= a["p99"] and b["max"] <= a["max"]


if __name__ == "__main__":
    import time

    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"{name} ok {time.time() - t0:.1f}s")
