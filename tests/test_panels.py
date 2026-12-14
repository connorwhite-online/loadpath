"""Panel mode of `loadpath resurface` (panels.py) on the code-generated panel car (benchmarks/panelcar.py):
the panels sit on the known theme a gap apart; the pieces are told apart by measurement (the rims by turning
onto themselves, the calipers by lying inside a tyre's cylinder, the badge and trim bits by lying on the skin,
though each is a seen sheet a chart lays flat); every shut line is found at its width; the CLI writes one open shell per panel with the highlights continuous across every gap,
the parts beside it, and a fused closed body is refused. A piece that is not one sheet (the hood vent's
louvres on their plate: what crashed LSCM on a real car) or that no chart lays flat is passed through as a
part with the reason, and the run goes on. The coarse car (40 mm marching pitch) is read at a
quarter of its size (`--size`), where its flat facets leave the theme by as little as the 20 mm car's do at
full size (the eval in .github/workflows/surfacing.yml runs that one)."""
import json
import os
import subprocess
import sys
import tempfile

from loadpath.benchmarks import panelcar as pc

PITCH = 40.0


def _car(tmp):
    path = os.path.join(tmp, "car.glb")
    pc.write_glb(path, pitch=PITCH)
    return path


def test_panels_lie_on_the_theme():
    for name, (V, F, kind) in pc.pieces(PITCH).items():
        if kind in ("panel", "glass"):
            assert pc.theme_distance(V).max() < 1e-6, name


def test_pieces_are_told_apart_and_the_shut_lines_found():
    from loadpath import panels as pn
    with tempfile.TemporaryDirectory() as tmp:
        pieces, _ = pn.read_pieces(_car(tmp))
    pn.classify(pieces)
    kind = {p.name: p.kind for p in pieces}
    # the roof's node is two pieces that meet at a seam sharing no edge; the wing stands 100 mm over the trunk lid;
    # the vent's fin stands 3-15 mm off the hood, most of it further than the car's gaps (a limit: docs, Not there)
    want = [n for n in pc.PANELS if n != "roof"] + ["roof.0", "roof.1", "wing", "hood_vent.1"]
    assert sorted(n for n, k in kind.items() if k == "panel") == sorted(want)
    assert sorted(n for n, k in kind.items() if k == "glass") == sorted(pc.GLASS)
    assert sorted(n for n, k in kind.items() if k == "closed") == sorted(
        [f"tyre_{a}" for a in ("front_right", "rear_left", "rear_right")] + ["mirror_left", "mirror_right"])
    # the vent's node is three sheets joined at edges only: the plate with its louvres, the corner fin, the cover
    vent = next(p for p in pieces if p.name == "hood_vent.0")
    assert vent.kind == "nonmanifold" and "28 edges on three or more faces" in vent.extra["why"], vent.extra
    # each of these is seen from outside and one sheet a chart lays flat: what made a real car's rims, calipers,
    # badge and trim bits panels. What tells them from skin is measured against the rest.
    by = {p.name: p for p in pieces}
    rims = [n for n in kind if n.startswith("rim_")]
    calipers = [n for n in kind if n.startswith("caliper_")]
    on_skin = ["badge", "hood_vent.2"] + [n for n in kind if n.startswith("trim.")]
    assert len(rims) == len(calipers) == 4 and len(on_skin) == 2 + pc.TRIM_BITS
    for n in rims + calipers + on_skin:
        assert by[n].exposure >= 0.5 and not any(pn.sheet_defects(by[n].F).values()), n
    assert all(kind[n] == "turned" and by[n].extra["turn"]["order"] == pc.SPOKES for n in rims), [by[n].extra for n in rims]
    assert all(kind[n] == "wheel" and "tyre_" in by[n].extra["why"] for n in calipers), [by[n].extra for n in calipers]
    # an open tyre whose tread (pitch sequenced) and lettering lay it on itself at no turn: it goes round its rim's
    # axis, and its cylinder holds the caliper as a closed tyre's does
    tyre = by["tyre_front_left"]
    assert tyre.exposure >= 0.5 and not any(pn.sheet_defects(tyre.F).values())
    assert pn.turned(tyre.V, tyre.F, 0.1) is None
    assert kind["tyre_front_left"] == "wheel" and "round the axis rim_front_left" in tyre.extra["why"], tyre.extra
    assert all(kind[n] == "attached" for n in on_skin), {n: kind[n] for n in on_skin if kind[n] != "attached"}
    assert "on trunk" in by["badge"].extra["why"] and "on hood" in by["hood_vent.2"].extra["why"]
    panels = [p for p in pieces if p.kind == "panel"]
    # what took a real car's body for parts: the wing lies over the larger lid, inside its outline, nearer than its
    # own chord (the old bound); the car's shut-line gap is the bound now
    gap = pn.gap_width(panels, seam=0.1)
    assert abs(gap - pc.GAP) < 0.05 * pc.GAP, gap
    over, _ = pn._over(pieces, [by["wing"]], pc.WING_CHORD)
    assert over["wing"].mean() > 0.5
    # and the hood's tessellation folds at two points: LSCM turns a few triangles over, which are laid flat
    assert 3 <= by["hood"].extra.get("relaxed", 0) <= 5, by["hood"].extra.get("relaxed")
    sk = pn.skin(pieces)
    assert sk["pass"] and sk["share"] > 0.9, sk
    assert not any(x["name"].startswith(("rim_", "tyre_", "caliper_")) for x in sk["lost"]), sk["lost"]
    # a rim that is not one sheet (a real car's) is still a wheel's part, out of the skin's share
    pn.demote(by["rim_rear_left"], "nonmanifold", "not one sheet: 1 edge on three or more faces")
    pn.mounted(pieces, 0.1)
    assert by["rim_rear_left"].kind == "turned" and "not one sheet" in by["rim_rear_left"].extra["why"]
    _, widths = pn.shut_lines(panels, seam=0.1)
    # hood | fender x2 | bumper; trunk | quarter x2 | bumper; fender | bumper, fender | front door,
    # front | rear door, rear door | quarter, quarter | rear bumper, each side: each a gap wide (point to
    # edge), however obliquely its cut met the theme; and the roof's seam, no gap
    names = [p.name for p in panels]
    seams = {tuple(sorted((names[i], names[j]))) for (i, j), w in widths.items() if w <= 0.1}
    assert seams == {("roof.0", "roof.1")}, seams
    gaps = [w for w in widths.values() if w > 0.1]
    assert len(gaps) == 16
    assert all(abs(w - pc.GAP) < 0.05 * pc.GAP for w in gaps), sorted(gaps)


def test_cli_writes_open_shells_continuous_across_the_gaps():
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    with tempfile.TemporaryDirectory() as tmp:
        src = _car(tmp)
        out = os.path.join(tmp, "out", "car.step")
        size = 0.25 * pc.LENGTH                                      # a quarter of the car
        run = subprocess.run([sys.executable, "-m", "loadpath", "resurface", src, "--panels", "--size", str(size),
                              "--out", out], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr[-2000:] + run.stdout[-2000:]
        rep = json.loads(run.stdout)
        assert rep["ok"] and rep["mode"] == "panels" and rep["valid"]
        assert len(rep["panels"]) == 16 and all(p["valid"] and p["shapeGate"]["pass"] for p in rep["panels"])
        assert rep["skin"]["pass"]
        assert rep["shapeGate"]["pass"]
        assert len(rep["shutLines"]) == 17 and all(x["continuous"] for x in rep["shutLines"])
        seam = [x for x in rep["shutLines"] if x["seam"]]          # the roof's two pieces: one surface across the seam
        assert len(seam) == 1 and seam[0]["sameSurface"], seam
        kinds = [p["kind"] for p in rep["parts"]]
        assert {k: kinds.count(k) for k in set(kinds)} == dict(closed=5, glass=4, nonmanifold=1, turned=4, wheel=5,
                                                              attached=2 + pc.TRIM_BITS), kinds
        assert "why" in next(p for p in rep["parts"] if p["kind"] == "nonmanifold")
        for k in ("step", "zebra", "partsFile"):
            assert os.path.getsize(rep[k]) > 0, k
        with open(os.path.splitext(out)[0] + ".json") as fh:
            assert json.load(fh)["mode"] == "panels"
        r = STEPControl_Reader()
        assert r.ReadFile(out) == 1
        r.TransferRoots()
        shape = r.OneShape()

        def count(kind):
            ex, n = TopExp_Explorer(shape, kind), 0
            while ex.More():
                n += 1
                ex.Next()
            return n
        assert count(TopAbs_SHELL) == 16 and count(TopAbs_FACE) == 16 and count(TopAbs_SOLID) == 0
        assert BRepCheck_Analyzer(shape).IsValid()


def test_a_ground_and_a_backdrop_are_the_scene_not_the_car():
    """A real car's export carried its ground as one sheet: seen from above all over, it was the largest panel (11 m2;
    skin share 0.90 on another car). A sheet with the rest on one side of its plane that reaches past their bounds is
    the scene, a ground sunk 2 mm into the tyres included; none of the car's own pieces is."""
    import numpy as np

    from loadpath import panels as pn
    car = [pn.Piece(n, np.asarray(V, float), np.asarray(F, np.int64)) for n, (V, F, _) in pc.pieces(PITCH).items()]
    for p in car:
        p.closed = bool(p.mesh().is_watertight)
    lo, hi = np.vstack([p.V for p in car]).min(0), np.vstack([p.V for p in car]).max(0)
    quad = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    ground = pn.Piece("ground", np.array([[lo[0] - 900, lo[1] - 900, lo[2] + 2], [hi[0] + 900, lo[1] - 900, lo[2] + 2],
                                          [hi[0] + 900, hi[1] + 900, lo[2] + 2], [lo[0] - 900, hi[1] + 900, lo[2] + 2]]), quad)
    back = pn.Piece("backdrop", np.array([[lo[0] - 500, hi[1] + 300, lo[2]], [hi[0] + 500, hi[1] + 300, lo[2]],
                                          [hi[0] + 500, hi[1] + 300, hi[2] + 500], [lo[0] - 500, hi[1] + 300, hi[2] + 500]]), quad)
    assert pn.scenery(car) == {}
    found = pn.scenery(car + [ground, back])
    assert sorted((car + [ground, back])[i].name for i in found) == ["backdrop", "ground"], found


def test_the_old_split_joined_the_vent_into_one_piece_lscm_cannot_chart():
    """The crash on a real car, reproduced: joined through shared vertices the vent is one piece with edges on
    three faces, and LSCM fails on it; joined through edges it is three sheets, one of them not a sheet."""
    from loadpath import panels as pn
    V, F = pc.vent()
    try:
        pn._chart(V, F)
        raise AssertionError("LSCM charted the joined vent")
    except RuntimeError:
        pass
    parts = pn._components(V, F)
    assert len(parts) == 3
    defects = [any(pn.sheet_defects(f).values()) for _, f in parts]
    assert sorted(defects) == [False, False, True]


def test_a_sheet_no_chart_lays_flat_is_passed_through():
    import numpy as np

    from loadpath import panels as pn
    i, j = np.meshgrid(np.arange(5), np.arange(3), indexing="ij")      # 40 x 20 mm: not square, so not turned
    V = np.column_stack([i.ravel() * 10.0, j.ravel() * 10.0, np.zeros(15)])
    F = np.array([q for a in range(4) for b in range(2)
                  for q in ([3 * a + b, 3 * a + b + 3, 3 * a + b + 4], [3 * a + b, 3 * a + b + 4, 3 * a + b + 1])])
    flat = V.copy()
    flat[flat[:, 0] == 20.0, 0] = 10.0             # a row of vertices on the next: its triangles have no area
    good = pn.Piece("good", V + [100.0, 0.0, 0.0], F)
    bad = pn.Piece("bad", flat, F)
    for p in (good, bad):
        p.area = float(p.mesh().area)
    pn.classify([good, bad])
    assert good.kind == "panel" and "uv" in good.extra
    assert bad.kind == "unchartable" and bad.extra["why"].startswith("no chart"), bad.extra


def _pleat(n=9):
    """An n x (n - 2) grid sheet, 10 mm cells, with one inner vertex pushed past its diagonal neighbour: (V, F)."""
    import numpy as np
    m = n - 2
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    V = np.column_stack([i.ravel() * 10.0, j.ravel() * 10.0, 0.002 * (i.ravel() * 10.0) ** 2])
    F = np.array([q for a in range(n - 1) for b in range(m - 1)
                  for q in ([m * a + b, m * a + b + m, m * a + b + m + 1], [m * a + b, m * a + b + m + 1, m * a + b + 1])])
    v, w = m * 3 + 3, m * 4 + 4
    V[v, :2] += 2.0 * (V[w, :2] - V[v, :2])
    return V, F


def test_a_few_folded_triangles_are_laid_flat_not_the_panel_dropped():
    """A real car's two largest body panels were dropped for 4 and 7 folded triangles of 4000+: the chart is
    relaxed where it folds instead. A panel is passed through only when relaxing does not lay it flat, and
    triangles with no area in 3D (slivers) are not folds."""
    import numpy as np

    from loadpath import panels as pn
    V, F = _pleat()
    assert pn._turned(pn._chart(V, F, relax=False), F, V) >= 1
    p = pn.Piece("pleated", V, F)
    uv, why = pn.chart_or_why(p)
    assert why is None and pn._turned(uv, F, V) == 0 and p.extra["relaxed"] >= 1
    p.extra["uv"] = uv                                  # a placed vertex's chart point is its neighbours' mean, not
    left_out = pn._alone_span(p, 0.1)[0]                # where it lies: fitted, it asks for a finer span (the eval
    assert p.extra.pop("made").any()                    # car's hood: 243 -> 32 mm, its fit 10 -> 317 s)
    assert left_out > pn._alone_span(p, 0.1)[0]
    sliver = np.vstack([V, V[[0]]])                     # a triangle on two coincident vertices and a third: no area
    Fs = np.vstack([F, [[0, 1, len(V)]]])
    assert not pn._folded(np.vstack([uv, uv[[0]]]), Fs, sliver)[-1]



def _hem(hole=True):
    """A 9 x 7 grid sheet, curved, its edge folded back over it at four vertices (a hem, as a body piece's
    return can be): LSCM turns triangles over that charting again around them does not lay flat. With a
    hole: a disk with a hole, as the real piece had two."""
    import numpy as np
    n, m = 9, 7
    a, b = np.meshgrid(np.arange(n) * 10.0, np.arange(m) * 10.0, indexing="ij")
    V = np.column_stack([a.ravel(), b.ravel(), np.zeros(n * m)])
    cells = [(i, j) for i in range(n - 1) for j in range(m - 1) if not (hole and (i, j) == (4, 4))]
    F = np.array([q for i, j in cells for q in ([m * i + j, m * i + j + m, m * i + j + m + 1],
                                                [m * i + j, m * i + j + m + 1, m * i + j + 1])])
    for i in (2, 3, 4, 5):
        V[i * m, :2] += 1.5 * (V[i * m + 2, :2] - V[i * m, :2])
    V[:, 2] = 0.002 * V[:, 0] ** 2
    return V, F


def test_a_sheet_relaxing_cannot_lay_flat_gets_a_chart_that_cannot_fold():
    """A real car's largest body piece (3.55 m2, a disk with two holes) was dropped for 7 triangles its LSCM chart
    turned over that relaxing could not lay flat: it is charted by an embedding that cannot fold (Tutte on a
    convex boundary, holes filled) and SLIM, and the folded triangles' vertices are left out of the fits. Only
    when that too fails is the sheet passed through."""
    import igl

    from loadpath import panels as pn
    V, F = _hem()
    assert len(igl.boundary_loop_all(F)) == 2
    uv0 = pn._chart(V, F, relax=False)
    assert pn._turned(uv0, F, V) >= 1 and pn._unfold(V, F, uv0) is None
    p = pn.Piece("hem", V, F)
    uv, why = pn.chart_or_why(p)
    assert why is None and pn._turned(uv, F, V) == 0 and p.extra["embedded"], why
    assert p.extra["made"].sum() == len(set(F[pn._folded(uv0, F, V)].ravel()))
    assert pn._dirichlet(V, F, uv) < pn._dirichlet(V, F, pn._embed(V, F, rounds=0))   # SLIM lowers Tutte's distortion
    real = pn._embed
    pn._embed = lambda *a, **k: None
    try:
        uv, why = pn.chart_or_why(pn.Piece("hem", V, F))
    finally:
        pn._embed = real
    assert uv is None and "neither relaxing them nor a chart that cannot fold" in why, why


def test_the_gap_is_the_car_s_not_its_widest_pairing():
    """A real car's attach bound read 323.6 mm: the top of the narrow class of its gap widths, which ran on through
    pairings that are not shut lines. The bound is their median, which such pairings, and a few near-seam ones,
    move only while they are under half of them."""
    import numpy as np

    from loadpath import panels as pn
    real = pn._gap_candidates
    w = np.r_[np.random.default_rng(0).normal(4.0, 0.3, 1000), np.geomspace(5.0, 323.6, 300), [0.15, 0.2]]
    pn._gap_candidates = lambda panels, seam=0.0: ([], w)
    try:
        assert abs(pn.gap_width([]) - 4.0) < 0.3
        assert pn._natural_break(w) > 4.0                     # the near-seam pairs do not cut the gaps off
    finally:
        pn._gap_candidates = real


def _cowl():
    """A car's front built like a real one: the panel car's hood and fenders (40 mm tessellation) and a cowl trim
    cut off the hood's back edge across a shut line, in two pieces a gap apart, tessellated at 10 mm and rippled
    0.3 mm over 40 mm across the car: small pieces sharing the body's shut lines whose own knot span is six times
    finer than the fenders'. Returns the panels, each charted."""
    import numpy as np
    import trimesh

    from loadpath import panels as pn
    X, Y = np.eye(3)[0], np.eye(3)[1]
    cowl = 60.0
    P = pc.pieces(PITCH)
    out = []
    for name in ("hood", "fender_left", "fender_right"):
        V, F, _ = P[name]
        out.append((name, *(pc.clip(V, F, pc._cut(X, pc.X_COWL + cowl, 0.5 * pc.GAP)) if name == "hood" else (V, F))))
    V, F, _ = P["hood"]
    V, F = pc.clip(V, F, pc._cut(-X, -(pc.X_COWL + cowl), 0.5 * pc.GAP))
    V, F = trimesh.remesh.subdivide_to_size(V, F, max_edge=10.0)[:2]
    V = pc.project(V)
    N = pc._grad(V)
    V = V + (0.3 * np.sin(2.0 * np.pi * V[:, 1] / 40.0))[:, None] * N / np.linalg.norm(N, axis=1, keepdims=True)
    for side, n in (("left", Y), ("right", -Y)):
        out.append((f"cowl_{side}", *pc.clip(V, F, pc._cut(n, 0.0, 0.5 * pc.GAP))))
    panels = []
    for name, V, F in out:
        p = pn.Piece(name, np.asarray(V, float), np.asarray(F, np.int64), kind="panel")
        p.area = float(p.mesh().area)
        p.extra["uv"], why = pn.chart_or_why(p)
        assert why is None, (name, why)
        panels.append(p)
    return panels


def test_a_trim_bit_s_fine_span_does_not_set_the_body_s_knots():
    """A real car's 51-panel body took the 9.9 mm knot span of a 0.011 m2 trim bit sharing its shut lines (87k
    poles) and ran out its 1500 s deadline in the theme surfaces; here the hood and fenders took the cowl's 12.6
    mm (23k poles, 17 s). The cowl pieces now leave the body's set (they would cost it most of its poles), the
    body keeps a span its own panels set, and the theme surfaces end within their share of a deadline."""
    import time

    from loadpath import panels as pn
    panels = _cowl()
    name = [p.name for p in panels]
    tol, rate = 0.1, pn._Rate()
    alone = [pn._alone_span(p, tol, rate) for p in panels]
    B, widths = pn.shut_lines(panels, seam=tol)
    assert {(name[i], name[j]) for i, j in widths} >= {("hood", "cowl_left"), ("hood", "cowl_right")}, widths
    deadline, t = 10.0, time.time()
    groups, of = pn.theme(panels, B, widths, tol, spans=alone, clock=pn._Clock(deadline), rate=rate)
    took = time.time() - t
    body = groups[of[name.index("hood")]]
    assert sorted(name[m] for m in body["members"]) == ["fender_left", "fender_right", "hood"], \
        [[name[m] for m in g["members"]] for g in groups]
    assert body["info"]["span"] >= min(alone[m][0] for m in body["members"]) / pn.REFINE, body["info"]
    assert all(alone[name.index(c)][0] < min(alone[m][0] for m in body["members"]) / 4 for c in ("cowl_left", "cowl_right"))
    assert took <= deadline / (1.0 + pn.AFTER_FIT), took


def test_a_surface_the_deadline_cannot_afford_is_split_before_it_is_solved():
    """Every theme surface's fit is priced before it is solved, from the run's own timed solves: on a machine
    where a 100-pole solve takes a second, none of these fits in a 10 s deadline's share, so each panel keeps
    its own fit and not one solve is started (the old merge solved, then split)."""
    import loadpath.surfacing as sf
    from loadpath import panels as pn
    panels = _cowl()
    name = [p.name for p in panels]
    tol = 0.1
    alone = [pn._alone_span(p, tol) for p in panels]
    B, widths = pn.shut_lines(panels, seam=tol)
    rate = pn._Rate()
    rate.record(100, 1.0)
    solves, real = [], sf._solve_sparse
    sf._solve_sparse = lambda *a, **k: solves.append(1) or real(*a, **k)
    try:
        groups, of = pn.theme(panels, B, widths, tol, spans=alone, clock=pn._Clock(10.0), rate=rate)
    finally:
        sf._solve_sparse = real
    assert not solves
    assert all(len(g["members"]) == 1 for g in groups)
    assert all(groups[of[name.index(n)]]["info"]["alone"] == "time" for n in ("hood", "fender_left", "fender_right"))
    assert all(groups[of[i]]["fit"] is alone[i][2] for i in range(len(panels)))


def test_a_run_that_takes_the_body_for_parts_fails():
    """However a rule goes wrong, a run whose largest seen sheets are not panels stops and says which and why."""
    from loadpath import panels as pn
    real = pn.mounted

    def everything(pieces, tolerance=None):
        big = max(p.area for p in pieces if p.kind == "panel")
        for p in pieces:
            if p.kind == "panel" and p.area > 0.5 * big:     # the body's largest panels, as the real car lost them
                pn.demote(p, "attached", "forced")
        return pieces
    pn.mounted = everything
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pn.resurface_panels(_car(tmp), size=0.25 * pc.LENGTH, zebra=False)
        raise AssertionError("the run went on without the body")
    except ValueError as e:
        assert "the body came out as parts" in str(e) and "forced" in str(e), e
    finally:
        pn.mounted = real


def _flat_face(centre=(0.5, 0.5), radius=0.3, shift=0.0):
    """A 100 mm square B-spline sheet trimmed by a circle in its parameters: (face, loops) as the run builds them."""
    import numpy as np

    from loadpath import panels as pn
    g = np.linspace(0.0, 100.0, 5)
    poles = np.stack([*np.meshgrid(g, g, indexing="ij"), np.zeros((5, 5))], -1)
    fit = pn._Fit(poles, (0.0, 0.0), (1.0, 1.0))
    a = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    t = np.column_stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)])
    loops = [(fit.eval(t) + [shift, 0.0, 0.0], t, np.zeros(len(t), bool))]
    face, _ = pn.trim_face(fit, loops)
    return face, loops


def test_a_trim_edge_that_runs_off_is_caught_before_meshing():
    from loadpath import panels as pn
    face, loops = _flat_face()
    assert pn.trim_problem(face, loops, 0.1) is None
    face, loops = _flat_face(shift=50.0)                           # the edge 50 mm from the loop it should follow
    assert "off its loop" in pn.trim_problem(face, loops, 0.1)
    face, loops = _flat_face(centre=(0.9, 0.5))                    # the circle leaves the surface's domain
    assert "domain" in pn.trim_problem(face, loops, 0.1)


def test_a_wrapped_piece_with_holes_comes_out_as_one_valid_trimmed_face():
    """A coarse body skin wrapped over roof and sides (27% of its area facing away from its mean normal) with the side
    windows cut: its boundary steps 94-116 mm. A pcurve through those vertices alone made an invalid face."""
    from loadpath import panels as pn
    p, uv, fit, B, tol = _wrapped_skin()
    m = p.mesh()
    n = (m.face_normals * m.area_faces[:, None]).sum(0)
    assert m.area_faces[m.face_normals @ n < 0].sum() > 0.25 * m.area
    assert len(B) == 3                                              # the outline and the two windows
    loops = pn.trim_loops(p, B, fit, uv, 4.0)
    face, valid = pn.trim_face(fit, loops)
    assert valid and pn.trim_problem(face, loops, tol) is None


def test_a_surface_that_misses_its_trim_loops_is_refitted_to_hold_them():
    import numpy as np

    from loadpath import panels as pn
    V, F, _ = pc.pieces(PITCH)["fender_left"]
    p = pn.Piece("fender_left", np.asarray(V, float), np.asarray(F, np.int64), kind="panel")
    p.area = float(p.mesh().area)
    p.extra["uv"], _ = pn.chart_or_why(p)
    tol = 0.1
    span, edge, fit, _ = pn._alone_span(p, tol)
    B, _ = pn.shut_lines([p], seam=tol)
    off = pn._Fit(fit.S.poles + [0.0, 0.0, 10.0], fit.lo, fit.size)  # the surface 10 mm off its rim
    loops = pn.trim_loops(p, B[0], off, p.extra["uv"], 4.0)
    assert "off its loop at the loop's own parameters" in pn.trim_problem(pn.trim_face(off, loops)[0], loops, tol)
    held, chart, info = pn._held(p, B[0], tol, span, edge, 4.0)
    loops = pn.trim_loops(p, B[0], held, chart, 4.0)
    face, valid = pn.trim_face(held, loops)
    assert valid and pn.trim_problem(face, loops, tol) is None and info["rms"] <= tol, info


def test_a_trim_loop_past_its_surface_s_domain_is_held_inside_it_not_clamped():
    """A surface over half a fender: the other half of its trim loop projects onto the domain's edge. It is caught
    before a face is built from it, and the panel's own surface fitted to hold the loop takes it inside."""
    import numpy as np

    from loadpath import panels as pn
    V, F, _ = pc.pieces(PITCH)["fender_left"]
    p = pn.Piece("fender_left", np.asarray(V, float), np.asarray(F, np.int64), kind="panel")
    p.area = float(p.mesh().area)
    uv, _ = pn.chart_or_why(p)
    p.extra["uv"] = uv
    tol = 0.1
    span, edge, _, _ = pn._alone_span(p, tol)
    k = uv[:, 0] < np.median(uv[:, 0])
    half, _ = pn._fit(uv[k], p.V[k], np.ones(int(k.sum()), bool), tol, (uv[k].min(0) - span, uv[k].max(0) + span), span,
                      edge)
    B, _ = pn.shut_lines([p], seam=tol)
    loops = pn.trim_loops(p, B[0], half, uv, 4.0)
    face, valid, why = pn._trimmed(half, loops, tol)
    assert face is None and "domain edge" in why, why
    held, chart, _ = pn._held(p, B[0], tol, span, edge, 4.0)
    face, valid, why = pn._trimmed(held, pn.trim_loops(p, B[0], held, chart, 4.0), tol)
    assert valid and why is None, why


def _fender(tol=0.1):
    """The eval car's fender (its 20 mm pitch: at 40 its facets lie 1.6 mm off a smooth surface, past the shape gate
    at 0.1 mm both ways), held to its outline: (piece, surface, loops)."""
    import numpy as np

    from loadpath import panels as pn
    V, F, _ = pc.pieces(20.0)["fender_left"]
    p = pn.Piece("fender_left", np.asarray(V, float), np.asarray(F, np.int64), kind="panel")
    p.area = float(p.mesh().area)
    p.extra["uv"], _ = pn.chart_or_why(p)
    span, edge, _, _ = pn._alone_span(p, tol)
    B, _ = pn.shut_lines([p], seam=tol)
    fit, _, _ = pn._held(p, B[0], tol, span, edge, 4.0)
    return p, fit, B[0]


def test_a_face_carrying_more_surface_than_its_panel_is_not_passed():
    """The shape gate measures the source to the result, so a face with surface its panel does not have passed it (a
    real car's trim pieces came out 100-200 times their area). Half a fender given the whole one's surface and loop,
    and a fender face that is its surface's whole domain but the panel, are caught; the fender's own face is not."""
    import numpy as np
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire

    from loadpath import panels as pn
    from loadpath.surfacing import _edge_on
    tol = 0.1
    p, fit, B = _fender(tol)
    loops = pn.trim_loops(p, B, fit, p.extra["uv"], 4.0)
    face, valid, why = pn._trimmed(fit, loops, tol, p)
    assert valid and why is None, why
    keep = (p.V[p.F, 0] < np.median(p.V[:, 0])).all(1)
    used = np.unique(p.F[keep])
    at = np.full(len(p.V), -1)
    at[used] = np.arange(len(used))
    half = pn.Piece("half", p.V[used], at[p.F[keep]], kind="panel")
    half.area = float(half.mesh().area)
    _, valid, why = pn._trimmed(fit, loops, tol, half)
    assert valid and "area is 1.9" in why, why                     # the half by x is 51% of it
    mf = BRepBuilderAPI_MakeFace(fit.S.geom, 1e-7)                 # the natural bounds, the loop a hole in them
    mf.Add(BRepBuilderAPI_MakeWire(_edge_on(fit.S.geom, loops[0][1][::-1], True)).Wire())
    why = pn._extra_surface(mf.Face(), fit, p, loops, tol)
    assert why and "2 wire(s) for 1 loop(s)" in why, why


def test_a_gap_wider_than_the_knot_span_is_held_at_its_centreline_s_own_place():
    """A panel held to its loops put each centreline point at its edge vertex's place in the chart: the vertex and
    the centreline half a gap off asked for two places at one parameter, and where the half gap (6 mm here) was over
    the knot span (3 mm), the centreline lay past the surface's domain and its trim ran 23 mm off its loop."""
    import numpy as np

    from loadpath import panels as pn

    def strip(a0, a1, r=200.0, n=16):
        a, z = np.meshgrid(np.linspace(a0, a1, n), np.linspace(0.0, 30.0, n), indexing="ij")
        i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
        return (np.column_stack([r * np.sin(a).ravel(), z.ravel(), r * np.cos(a).ravel()]),
                np.vstack([np.column_stack([i, i + n, i + 1]), np.column_stack([i + 1, i + n, i + n + 1])]))
    ps = []
    for name, (a0, a1) in (("a", (-0.18, -0.03)), ("b", (0.03, 0.18))):     # 30 mm strips, 12 mm apart
        V, F = strip(a0, a1)
        p = pn.Piece(name, V, F.astype(np.int64), kind="panel")
        p.area = float(p.mesh().area)
        p.extra["uv"], _ = pn.chart_or_why(p)
        ps.append(p)
    tol, span = 0.1, 3.0
    B, _ = pn.shut_lines(ps, seam=tol)
    held, chart, info = pn._held(ps[0], B[0], tol, span, span / 4, 1.0)
    _, valid, why = pn._trimmed(held, pn.trim_loops(ps[0], B[0], held, chart, 1.0), tol, ps[0])
    assert valid and why is None and info["span"] == span and info["rms"] <= tol, (why, info)


def test_a_chart_that_lays_a_panel_over_itself_is_not_used():
    """A ramp turning 1.2 times: LSCM lays it flat as a ring sector of 430 degrees, its ends on each other, no
    triangle turned. Alone, the panel gets a chart that cannot fold; as a group of two, the group is not carried."""
    import numpy as np

    from loadpath import panels as pn

    def ramp(a0, a1, nr=6):
        na = round((a1 - a0) * 20) + 1
        a, r = np.meshgrid(np.linspace(a0, a1, na), np.linspace(200.0, 260.0, nr), indexing="ij")
        V = np.column_stack([(r * np.cos(a)).ravel(), (r * np.sin(a)).ravel(), (50.0 * a / (2 * np.pi)).ravel()])
        i = (np.arange(na - 1)[:, None] * nr + np.arange(nr - 1)[None, :]).ravel()
        return V, np.vstack([np.column_stack([i, i + nr, i + 1]), np.column_stack([i + 1, i + nr, i + nr + 1])])
    V, F = ramp(0.0, 2.4 * np.pi)
    assert pn._overlapped(pn._chart(V, F), F).sum() > 0.2 * len(F)
    p = pn.Piece("ramp", V, F, kind="panel")
    p.area = float(p.mesh().area)
    uv, why = pn.chart_or_why(p)
    assert why is None and p.extra["embedded"] and not pn._overlapped(uv, F).any()
    ps = []
    for k, (a0, a1) in enumerate(((0.0, 1.2 * np.pi), (1.2 * np.pi, 2.4 * np.pi))):
        V, F = ramp(a0, a1)
        q = pn.Piece(f"ramp{k}", V, F, kind="panel")
        q.area = float(q.mesh().area)
        q.extra["uv"], why = pn.chart_or_why(q)
        assert why is None and not q.extra.get("embedded")
        ps.append(q)
    B, _ = pn.shut_lines(ps, seam=0.5)
    assert pn._carry(ps, B, [0, 1], 0.5, 40.0, 10.0) == (None, ("chart", [0, 1]))


def test_a_trim_loop_its_projection_crosses_is_drawn_at_its_chart_places():
    """Two parts of a loop nearer than the gap can each be pulled across the other by projecting them onto the
    surface; the loop is then drawn at its own places in the chart, which do not cross, and its face is built."""
    from loadpath import panels as pn
    tol = 0.1
    p, fit, B = _fender(tol)

    class Pulled(pn._Fit):
        def project(self, X, t0, **kw):
            t = super().project(X, t0, **kw)
            t[10:20] = t[10:20][::-1]
            return t
    pulled = Pulled(fit.S.poles, fit.lo, fit.size)
    loops = pn.trim_loops(p, B, pulled, p.extra["uv"], 4.0)
    assert pn._loop_problem(loops) is None
    _, valid, why = pn._trimmed(pulled, loops, tol, p)
    assert valid and why is None, why


def test_a_trim_loop_that_crosses_itself_is_caught_before_a_face_is_built():
    import numpy as np

    from loadpath import panels as pn
    face, loops = _flat_face()
    x, t, slack = loops[0]
    t = t.copy()
    t[10:20] = t[10:20][::-1]                                       # ten points projected back along the loop
    assert pn._loop_problem([(x, t, slack)]) == "a trim loop crosses itself in its surface's parameters"
    assert pn._loop_problem(loops) is None


def test_opencascade_failing_to_trim_a_panel_does_not_end_the_run():
    """A real car's carbon piece raised Geom_TrimmedCurve's "parameters out of range" out of ShapeFix_Face and ended
    the run. Here one panel's first trim raises it (its surface held to its loops then trims) and another's raises
    it twice (it becomes a part): the run finishes."""
    from OCP.Standard import Standard_Failure

    from loadpath import panels as pn
    real, seen = pn.trim_face, []

    def flaky(fit, loops):
        seen.append(1)
        if len(seen) in (5, 9, 10):
            raise Standard_Failure("Geom_TrimmedCurve::parameters out of range")
        return real(fit, loops)
    pn.trim_face = flaky
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = pn.resurface_panels(_car(tmp), size=0.25 * pc.LENGTH, zebra=False)
    finally:
        pn.trim_face = real
    held = [p for p in r["panels"] if p.get("held")]
    dropped = [p for p in r["parts"] if p["kind"] == "unmeshable"]
    assert len(held) == 1 and "Standard_Failure: Geom_TrimmedCurve" in held[0]["held"], held
    assert len(dropped) == 1 and dropped[0]["why"].count("Standard_Failure") == 2, dropped
    assert len(r["panels"]) == 15 and r["valid"]


def test_a_face_that_does_not_mesh_is_given_up_and_the_rest_are_meshed():
    import time

    import numpy as np

    from loadpath import panels as pn
    faces = [_flat_face()[0] for _ in range(3)]
    t = time.time()
    m, ids, failed = pn._tessellate(faces, 0.1, face_seconds=2.0, _stall=1, workers=2)
    assert set(failed) == {1} and "over 2 s" in failed[1], failed
    assert sorted(set(np.asarray(ids).tolist())) == [0, 2] and len(m.faces)
    assert time.time() - t < 30.0


def test_a_face_given_up_by_the_mesher_says_what_surface_it_was_given():
    """A real car's panel was given up as "meshing it took over 60 s" and nothing more; the mesher's time follows the
    surface's knots and the chord, so the reason says them."""
    import numpy as np

    from loadpath import panels as pn
    p = _lip(np.random.default_rng(0).normal(0.0, 1.0, (27 * 17, 3)))
    _, _, _, info = pn._alone_span(p, 0.01)
    why = pn._mesh_why("meshing it took over 60 s", info, 0.01)
    assert why.startswith("meshing it took over 60 s (its surface: ") and "chord 0.01 mm" in why, why
    assert f"{info['poles'][0]} by {info['poles'][1]} poles" in why and f"finest interval {info['finest']} mm" in why
    assert pn._mesh_why("x", {}, 0.2) == "x (chord 0.2 mm, the gate's tolerance)"


def test_a_loop_that_folds_back_on_itself_says_how_narrow():
    """The mesher must fill a neck where a loop comes back near itself: a 600 x 400 mm sheet with a 20 mm slot cut
    300 mm in from one edge, and an 80 mm hole, its loops as `trim_face` is given them."""
    import numpy as np

    from loadpath import panels as pn
    x, y = np.meshgrid(np.arange(0.0, 601.0, 20.0), np.arange(0.0, 401.0, 20.0), indexing="ij")
    n, m = x.shape
    V = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    a = (i * m + j).ravel()
    F = np.vstack([np.column_stack([a, a + m, a + 1]), np.column_stack([a + 1, a + m, a + m + 1])])
    c = V[F].mean(1)
    F = F[~(((np.abs(c[:, 0] - 290.0) < 10.0) & (c[:, 1] > 100.0))
            | ((np.abs(c[:, 0] - 120.0) < 40.0) & (np.abs(c[:, 1] - 200.0) < 40.0)))]
    loops = [(V[L],) for L in pn._boundary_loops(F)]
    why = pn._loop_shape(loops)
    assert why.startswith("its loops ") and " and " in why and "one cubic each" in why, why
    assert "one folds back on itself to 20.00 mm" in why and "two come within 80.00 mm" in why, why
    assert "none folds back" in pn._loop_shape(loops[1:2] if len(loops[1][0]) < len(loops[0][0]) else loops[:1]), why


def test_a_panel_whose_face_does_not_mesh_becomes_a_part_and_the_rest_come_out():
    import numpy as np

    from loadpath import panels as pn
    real, seen = pn.trim_problem, []

    def flag(face, loops, tol):         # the fifth panel's face fails, and again once held to its loops
        seen.append(1)
        return "forced" if len(seen) in (5, 6) else real(face, loops, tol)
    pn.trim_problem = flag
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = pn.resurface_panels(_car(tmp), size=0.25 * pc.LENGTH, zebra=False)
    finally:
        pn.trim_problem = real
    dropped = [p for p in r["parts"] if p["kind"] == "unmeshable"]
    assert len(dropped) == 1 and dropped[0]["why"] == "forced; held to its loops: forced", dropped
    name = dropped[0]["name"]
    assert len(r["panels"]) == 15 and r["valid"] and r["shapeGate"]["dropped"] == 1
    assert not r["shapeGate"]["pass"]                               # the dropped panel's area is lost, not left out
    assert all(name not in x["panels"] for x in r["shutLines"]) and all(x["continuous"] for x in r["shutLines"])
    assert all(name not in s["panels"] for s in r["surfaces"])
    assert sorted(set(np.asarray(r["surfacePanel"]).tolist())) == list(range(15))


def test_a_car_whose_faces_hold_little_of_its_skin_fails():
    """The skin was checked once, at classify: a real car whose faces held 6% of its skin after its trims were given
    up passed, with a gate over what was left. Fourteen of sixteen panels' faces given up here fails the run."""
    from loadpath import panels as pn
    real, seen = pn.trim_problem, []

    def some(face, loops, tol):     # every face fails until fourteen panels (each tried twice) are given up
        seen.append(1)
        return "forced" if len(seen) <= 28 else real(face, loops, tol)
    pn.trim_problem = some
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pn.resurface_panels(_car(tmp), size=0.25 * pc.LENGTH, zebra=False)
        raise AssertionError("passed")
    except ValueError as e:
        assert "the body came out as parts" in str(e) and "unmeshable" in str(e) and "forced" in str(e), e
    finally:
        pn.trim_problem = real


def test_a_fit_s_capped_rows_are_held_where_its_rms_lets_them_drift():
    """An RMS budget over a sheet lets its rim drift: a rim row half a mm up is faired 0.45 mm off at RMS 0.07. Capped
    (surfacing.fit_panel's max_deviation), the fairing backs off until the rim is within its cap."""
    import numpy as np

    from loadpath import panels as pn
    g = np.linspace(0.0, 100.0, 41)
    U = np.column_stack([a.ravel() for a in np.meshgrid(g, g, indexing="ij")])
    rim = U[:, 1] >= 100.0
    X = np.column_stack([U, np.where(rim, 0.5, 0.0)])
    box = (U.min(0) - 10.0, U.max(0) + 10.0)
    for cap, worst in ((None, 0.4), (np.where(rim, 0.1, np.inf), None)):
        f, info = pn._fit(U, X, np.ones(len(U), bool), 0.1, box, 20.0, 2.5, cap=cap)
        d = np.linalg.norm(f.eval(f.t(U)) - X, axis=1)
        assert info["rms"] <= 0.1
        assert d[rim].max() > worst if worst else d[rim].max() <= 0.1 + 1e-9 and info["capMiss"] == 0.0, (d[rim].max(), info)


def _oval(group=False, sigma=0.3, gap=4.0):
    """A sheet like a real car's body panel that missed its own edge (3_T_EXT_BODY_0.6: 0.79 m2, 1054 faces, its chart
    44% of its box, its normals 95% within 71 deg): a 3:1 oval turned 45 deg in the flat, on a sheet wrapped 150 deg
    round 420 mm, a jittered 30 mm grid inside and its outline every 60 mm, with `sigma` mm of noise on each axis; with
    `group`, a 150 mm ring round it across a `gap` mm gap. Pieces with charts."""
    import numpy as np
    from scipy.spatial import Delaunay, cKDTree

    from loadpath import panels as pn
    R, La, W, a, b = 420.0, 420.0 * np.radians(150.0), 1300.0, 560.0, 187.0
    c0, rot = np.array([La / 2, W / 2]), np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
    s = np.linspace(0.0, 2.0 * np.pi, 40000, endpoint=False)
    E = np.column_stack([a * np.cos(s), b * np.sin(s)]) @ rot.T + c0
    N = np.column_stack([b * np.cos(s), a * np.sin(s)]) @ rot.T
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    tree = cKDTree(E)

    def off(P):                                          # signed distance to the oval in the flat
        Q = (P - c0) @ rot
        return np.where((Q[:, 0] / a) ** 2 + (Q[:, 1] / b) ** 2 < 1.0, -1.0, 1.0) * tree.query(P)[0]

    def outline(d):
        O = E + d * N
        L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.vstack([O, O[:1]]), axis=0), axis=1))]
        q = np.linspace(0.0, L[-1], int(round(L[-1] / 60.0)), endpoint=False)
        return np.column_stack([np.interp(q, L, np.r_[O[:, k], O[0, k]]) for k in range(2)])
    rng = np.random.default_rng(0)

    def piece(name, inside, lines):
        g = np.arange(-W, 2.0 * W, 30.0)
        P = np.column_stack([x.ravel() for x in np.meshgrid(g, g, indexing="ij")]) + rng.uniform(-6.0, 6.0, (len(g) ** 2, 2))
        B = np.vstack(lines)
        P = P[inside(P)]
        P = np.vstack([P[cKDTree(B).query(P)[0] > 36.0], B])
        T = Delaunay(P).simplices
        T = T[inside(P[T].mean(1))]
        used = np.unique(T)
        at = np.full(len(P), -1)
        at[used] = np.arange(len(used))
        u = P[used]
        V = np.column_stack([R * np.sin(u[:, 0] / R), u[:, 1], R * (np.cos(u[:, 0] / R) - 1.0)]) + rng.normal(0.0, sigma, (len(u), 3))
        p = pn.Piece(name, V, at[T].astype(np.int64), kind="panel")
        p.area = float(p.mesh().area)
        p.extra["uv"], _ = pn.chart_or_why(p)
        return p
    ps = [piece("oval", lambda P: off(P) < -gap / 2, [outline(-gap / 2)])]
    if group:
        ps.append(piece("ring", lambda P: (off(P) > gap / 2) & (off(P) < 150.0), [outline(gap / 2), outline(150.0)]))
    return ps


def _edge_miss(p, fit, chart, loops):
    """How far the panel's own edge lies off its surface at the edge's own parameters (trim_loops' L[4], L[5])."""
    import numpy as np

    from loadpath import panels as pn
    out = pn.trim_loops(p, loops, fit, chart, 4.0)
    return np.concatenate([np.linalg.norm(fit.eval(L[4]) - L[5], axis=1) for L in out])


def test_a_panel_s_own_edge_is_held_between_its_vertices():
    """Fitted to its vertices alone where their RMS was out of reach, a surface's span went finer than their spacing
    and its fairness to its floor, and between them it swung: a real car's body panels lay 455 mm off their own edges,
    this oval 148 mm (its vertices within 0.33). With the mesh between them as rows, the edge comes within half the
    gap alone and with its ring in one surface, each fit judged in the chart and box it was made in."""
    import numpy as np

    from loadpath import panels as pn
    from loadpath.resurface import shape_limit
    for group, sigma, tol in ((False, 0.3, 0.05), (True, 0.1, 0.05)):
        ps = _oval(group, sigma)
        run_tol = 2.0 * tol
        spans = [pn._alone_span(p, tol, reach=shape_limit() * run_tol) for p in ps]
        B, widths = pn.shut_lines(ps, seam=run_tol)
        if not group:
            _, _, fit, info = spans[0]
            d = _edge_miss(ps[0], fit, ps[0].extra["uv"], B[0])
            assert np.percentile(d, 99) <= 2.0, (np.percentile(d, 99), d.max(), info)
            continue
        assert abs(widths[(0, 1)] - 4.0) < 0.5, widths
        groups, of = pn.theme(ps, B, widths, run_tol, spans=spans, rms=tol)
        assert of[0] == of[1], [g["info"] for g in groups]
        g = groups[of[0]]
        for i, p in enumerate(ps):
            t = g["fit"].t(g["chart"][i])
            assert ((t >= 0.0) & (t <= 1.0)).all(), p.name
            v = np.linalg.norm(g["fit"].eval(t) - p.V, axis=1)
            assert np.percentile(v, 99) <= shape_limit() * run_tol, (p.name, np.percentile(v, 99))
            d = _edge_miss(p, g["fit"], g["chart"][i], B[i])
            assert np.percentile(d, 99) <= 0.5 * widths[(0, 1)], (p.name, np.percentile(d, 99), d.max(), g["info"])


def test_a_fit_that_cannot_hold_its_caps_says_so():
    """A rim with a 5 mm step in it, capped at 0.1 mm at a span that cannot turn that fast: the fit is kept, and says
    how many of its capped points miss and by how far."""
    import numpy as np

    from loadpath import panels as pn
    g = np.linspace(0.0, 100.0, 41)
    U = np.column_stack([a.ravel() for a in np.meshgrid(g, g, indexing="ij")])
    rim = U[:, 1] >= 100.0
    X = np.column_stack([U, np.where(rim & (U[:, 0] > 50.0), 5.0, 0.0)])
    _, info = pn._fit(U, X, np.ones(len(U), bool), 0.1, (U.min(0) - 10.0, U.max(0) + 10.0), 20.0, 20.0,
                      cap=np.where(rim, 0.1, np.inf))
    assert info["capMiss"] > 0.1 and "past their cap" in info["why"] and "finest span, 20.000" in info["why"], info


def _lip(noise=None):
    """An 800 x 600 mm sheet, crowned (R 2000), whose last 25 mm across one long edge turns under through 90 deg; its
    vertices 30 mm along and 60 mm across (5 across the lip), `noise` added (27 * 17, 3): the piece, charted."""
    import numpy as np

    from loadpath import panels as pn
    Rl = 25.0 / (np.pi / 2)
    S, T = np.arange(0.0, 801.0, 30.0), np.r_[np.arange(0.0, 541.0, 60.0), 560.0, np.arange(575.0, 601.0, 5.0)]
    s, t = np.meshgrid(S, T, indexing="ij")
    phi = np.clip(t - 575.0, 0, None) / Rl
    V = np.column_stack([s.ravel(), np.where(t > 575.0, 575.0 + Rl * np.sin(phi), t).ravel(),
                         (-(s - 400.0) ** 2 / 4000.0 - np.where(t > 575.0, Rl * (1 - np.cos(phi)), 0.0)).ravel()])
    if noise is not None:
        V = V + noise
    m = len(T)
    a = (np.arange(len(S) - 1)[:, None] * m + np.arange(m - 1)[None, :]).ravel()
    F = np.vstack([np.column_stack([a, a + m, a + 1]), np.column_stack([a + 1, a + m, a + m + 1])])
    p = pn.Piece("lip", V, F, kind="panel")
    p.area = float(p.mesh().area)
    p.extra["uv"], _ = pn.chart_or_why(p)
    return p


def test_a_lip_turned_under_is_held_by_knots_where_it_bends():
    """The lip (`_lip`): its uniform span stops at the floor its vertices set, 58 mm, where the lip's edge misses its
    cap; knots halved where it misses, on the axis it bends along there, hold it."""
    import numpy as np

    from loadpath import panels as pn
    from loadpath.resurface import shape_limit
    tol = 0.05
    p = _lip()
    _, _, fit, info = pn._alone_span(p, tol)
    miss = _edge_miss(p, fit, p.extra["uv"], pn.shut_lines([p], seam=tol)[0][0])
    assert sum(info.get("knots", [0])) > 0 and info.get("finest", info["span"]) < info["span"] / 2 and info["capMiss"] == 0 and "why" not in info, info
    assert np.percentile(miss, 99) <= shape_limit() * tol, np.percentile(miss, 99)


def test_knots_added_where_caps_miss_leave_the_fairness_where_it_was():
    """The lip turned under (above) with 1 mm of noise against a 0.01 mm tolerance: its caps are out of reach, knots
    are added to the floor its vertices set and the fairness stays at its floor. Read again over the refined knots,
    the energy's scale fell with its trace and the surface ran 450-520 mm off a sheet 56 mm deep (a real car's
    panel, 20 m); kept, it lies within the sheet's depth over its chart."""
    import numpy as np

    from loadpath import panels as pn
    p = _lip(np.random.default_rng(0).normal(0.0, 1.0, (27 * 17, 3)))
    _, _, fit, info = pn._alone_span(p, 0.01)
    uv = p.extra["uv"]
    lo, hi = uv.min(0), uv.max(0)
    G = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 120), np.linspace(lo[1], hi[1], 120), indexing="ij"), -1)
    z = fit.eval(fit.t(G.reshape(-1, 2)))[:, 2]
    depth = float(np.ptp(p.V[:, 2]))
    assert sum(info.get("knots", [0])) > 0 and "why" in info, info
    assert z.max() - p.V[:, 2].max() < depth and p.V[:, 2].min() - z.min() < depth, (z.min(), z.max(), depth)


def test_a_hole_whose_edge_touches_itself_is_one_loop_round_it():
    """A 250 x 300 mm opening cut from a 30 x 60 mm grid by its triangles' centres leaves two triangles' corners on
    its edge (four boundary edges at a vertex): each loop steps along the mesh's own boundary edges, every one of them
    once, where igl's walk closed the opening's loop 361 mm across it."""
    import numpy as np

    from loadpath import panels as pn
    S, T = np.arange(0.0, 801.0, 30.0), np.arange(0.0, 601.0, 60.0)
    m = len(T)
    a = (np.arange(len(S) - 1)[:, None] * m + np.arange(m - 1)[None, :]).ravel()
    F = np.vstack([np.column_stack([a, a + m, a + 1]), np.column_stack([a + 1, a + m, a + m + 1])])
    P = np.stack(np.meshgrid(S, T, indexing="ij"), -1).reshape(-1, 2)
    c = P[F].mean(1)
    F = F[~((c[:, 0] > 100.0) & (c[:, 0] < 350.0) & (c[:, 1] > 150.0) & (c[:, 1] < 450.0))]
    E, n = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
    rim = {tuple(e) for e in E[n == 1].tolist()}
    assert (np.bincount(E[n == 1].ravel()) == 4).sum() == 2
    steps = [tuple(sorted((int(u), int(w)))) for L in pn._boundary_loops(F) for u, w in zip(L, np.roll(L, -1))]
    assert len(steps) == len(rim) and set(steps) == rim


def test_a_refined_fit_holds_its_edge_where_its_knots_are_finer_than_its_rows():
    """A 2.4 x 1.4 m sheet with an L outline and an opening, 90 mm along and 120 across inside, whose last 12 mm turn
    under at 2 mm rows, with 0.3 mm of noise against 0.03: knots halved for the turn run across the whole sheet, and its side edge, 40 mm between
    vertices there, held no row in its 7-15 mm intervals (13.9 mm off). With rows in each refined cell, the edge
    lies within its vertices' own noise and its cap."""
    import numpy as np

    from loadpath import panels as pn
    from loadpath.resurface import shape_limit
    tol, Rl = 0.03, 12.0 / (np.pi / 2)
    S, T = np.arange(0.0, 2401.0, 90.0), np.r_[np.arange(0.0, 1321.0, 120.0), 1360.0, 1388.0, np.arange(1390.0, 1401.0, 2.0)]
    s, t = np.meshgrid(S, T, indexing="ij")
    phi = np.clip(t - 1388.0, 0, None) / Rl
    noise = np.random.default_rng(0).normal(0.0, 0.3, (s.size, 3))
    V = np.column_stack([s.ravel(), np.where(t > 1388.0, 1388.0 + Rl * np.sin(phi), t).ravel(),
                         (-(s - 1200.0) ** 2 / 16000.0 - (t - 700.0) ** 2 / 5000.0
                          - np.where(t > 1388.0, Rl * (1 - np.cos(phi)), 0.0)).ravel()]) + noise
    m = len(T)
    a = (np.arange(len(S) - 1)[:, None] * m + np.arange(m - 1)[None, :]).ravel()
    F = np.vstack([np.column_stack([a, a + m, a + 1]), np.column_stack([a + 1, a + m, a + m + 1])])
    c = np.column_stack([s.ravel(), t.ravel()])[F].mean(1)            # an L outline and an opening
    F = F[~(((c[:, 0] > 1700.0) & (c[:, 1] < 500.0)) | ((c[:, 0] > 300.0) & (c[:, 0] < 1200.0) & (c[:, 1] > 250.0)
                                                        & (c[:, 1] < 900.0)))]
    used = np.unique(F)
    V, noise, F = V[used], noise[used], np.searchsorted(used, F)
    p = pn.Piece("side", V, F, kind="panel")
    p.area = float(p.mesh().area)
    p.extra["uv"], _ = pn.chart_or_why(p)
    _, _, fit, info = pn._alone_span(p, tol)
    miss = _edge_miss(p, fit, p.extra["uv"], pn.shut_lines([p], seam=tol)[0][0])
    assert sum(info.get("knots", [0])) > 0, info
    assert miss.max() <= np.linalg.norm(noise, axis=1).max() + shape_limit() * tol, (miss.max(), info)


def test_a_lifted_point_lies_on_its_circle_to_its_own_estimate():
    """A point between two on a circle, lifted off their chord by the corners' normals (`_phong`), lies on the circle
    to second order (within the half angle squared of the chord's sag), and its own error estimate is within a sixth
    of the truth to a 51 deg chord."""
    import numpy as np

    from loadpath.panels import _phong
    R = 700.0
    for half in (0.05, 0.2, 0.443):
        P = np.array([[[-R * np.sin(half), 0.0, R * np.cos(half)], [R * np.sin(half), 0.0, R * np.cos(half)]]])
        x, err = _phong(P, P / R, np.array([[0.5, 0.5]]))
        off = R - np.linalg.norm(x[0])
        assert off <= half * half * R * (1.0 - np.cos(half)) and abs(err[0] - off) <= off / 6.0, (half, off, err)


def _wrapped_skin():
    """A coarse body skin wrapped over roof and sides with the side windows cut (boundary steps 94-116 mm), its
    chart and its own surface: (piece, chart, surface, loops, tol)."""
    import numpy as np

    from loadpath import panels as pn
    m = pc.theme_mesh(80.0)
    V, F = pc.clip(np.asarray(m.vertices), np.asarray(m.faces), lambda P: P[:, 2] - (pc.Z_SILL - 50.0))
    V, F = pc.clip(V, F, pc._arches)
    for sy in (1, -1):
        V, F = pc.clip(V, F, lambda P, sy=sy: np.maximum.reduce([np.abs(P[:, 0]) - 400.0, np.abs(P[:, 2] - 1100.0) - 120.0,
                                                                -sy * P[:, 1]]))
    p = pn.Piece("skin", pc.project(V), np.asarray(F, np.int64), kind="panel")
    p.area = float(p.mesh().area)
    uv, _ = pn.chart_or_why(p)
    p.extra["uv"] = uv
    tol = 2.0
    _, _, fit, _ = pn._alone_span(p, tol)
    B, _ = pn.shut_lines([p], seam=tol)
    return p, uv, fit, B[0], tol


def test_a_wild_chart_place_does_not_pull_a_trim_loop_off():
    """A loop point's own place in the chart comes from the chart's local map. Where that is wrong on a piece that
    wraps (a real car's loops ran 1150 mm off after it), a projection from it settles on the far side of the wrap; the
    one from the edge's own place does not, and the nearer is kept."""
    import numpy as np
    from scipy.spatial import cKDTree

    from loadpath import panels as pn
    p, uv, fit, B, tol = _wrapped_skin()
    tree, real = cKDTree(p.V), pn._loop_points

    def across(L, chart, step, M=None):            # each point's own place: its mirror's, across the car
        x, _, slack, edge, ex = real(L, chart, step, M)
        return x, chart[tree.query(x * [1.0, -1.0, 1.0])[1]], slack, edge, ex
    pn._loop_points = across
    try:
        loops = pn.trim_loops(p, B, fit, uv, 4.0)
    finally:
        pn._loop_points = real
    face, valid = pn.trim_face(fit, loops)
    assert valid and pn.trim_problem(face, loops, tol) is None


def test_the_deadline_stops_the_run():
    with tempfile.TemporaryDirectory() as tmp:
        src = _car(tmp)
        run = subprocess.run([sys.executable, "-m", "loadpath", "resurface", src, "--panels", "--deadline", "0.001",
                              "--out", os.path.join(tmp, "car.step")], capture_output=True, text=True, check=False)
        assert run.returncode == 2, run.stdout[-2000:]
        assert "deadline" in json.loads(run.stdout)["error"]
        run = subprocess.run([sys.executable, "-m", "loadpath", "resurface", src, "--deadline", "10"],
                             capture_output=True, text=True, check=False)
        assert run.returncode == 2 and "--panels only" in json.loads(run.stdout)["error"]


def test_a_fused_closed_body_is_refused():
    import trimesh
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "box.stl")
        trimesh.creation.box((400.0, 200.0, 150.0)).export(src)
        run = subprocess.run([sys.executable, "-m", "loadpath", "resurface", src, "--panels"],
                             capture_output=True, text=True, check=False)
    assert run.returncode == 2
    assert "no open panel" in json.loads(run.stdout)["error"]


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, round(time.time() - t, 1), "s")
