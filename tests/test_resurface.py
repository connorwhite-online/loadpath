"""Generated mesh in, faired patches out: the whole run against the truth."""
import numpy as np

from loadpath.benchmarks import generated as g
from loadpath import resurface as R

_RUN = {}


def _mouse():
    if not _RUN:
        m, info = g.generate("mouse", "typical", 0, 1.0)
        _RUN.update(mesh=m, r=R.resurface(m))
    return _RUN["mesh"], _RUN["r"]


def test_closer_to_the_form_than_the_mesh_that_came_in():
    m, r = _mouse()
    off_in = g.to_truth(m, "mouse", 0.5, n=10000)["rms"]
    off = g.to_truth(r["surface"], "mouse", 0.5, n=10000)["rms"]
    # the lumps are 0.4 mm; a surface that fitted them would sit at off_in
    why = dict(quads=r["quads"], lines=r["lines"], regions=[x["kind"] for x in r["regions"]], sigma=r["sigma"],
               tolerance=r["tolerance"], cage={k: r["cage"].get(k) for k in ("route", "knots", "converged", "formError",
                                                                             "facesOver", "fallback")},
               fit={k: r["fit"].get(k) for k in ("weight", "residual", "symmetric", "note", "planePoints")})
    assert off < 0.6 * off_in, (off, off_in, why)
    # and it stands off the input by about the lumps it did not follow
    assert 0.5 * r["sigma"] < r["deviation"]["rms"] < 1.5 * r["sigma"], r["deviation"]


def test_the_shape_gate_passes_a_result_that_carries_the_form():
    m, r = _mouse()
    gate = r["shapeGate"]
    assert gate["pass"] and gate["buried"] == 0.0 and gate["ratio"] < gate["limit"], gate
    assert r["quality"]["shapeGate"] is True


def test_a_closed_valid_solid_of_few_faces_exactly_symmetric():
    m, r = _mouse()
    assert r["valid"] and r["freeEdges"] == 0
    assert r["faces"] < 60 and r["stars"] == 8, (r["faces"], r["stars"])
    assert [s["kind"] for s in r["symmetry"]] == ["mirror"]
    s = r["symmetry"][0]
    n, p = np.asarray(s["normal"]), np.asarray(s["point"])
    V = r["surface"].vertices
    img = V - 2 * ((V - p) @ n)[:, None] * n
    from scipy.spatial import cKDTree
    d = cKDTree(V).query(img)[0].max()
    assert d < 1e-6, d


def test_patch_edges_are_smooth_and_found_lines_are_not_made_sharp():
    m, r = _mouse()
    c = r["quality"]["counts"]
    assert c["openEdges"] == 0 and c["fail"]["G0"] == 0 and c["fail"]["G1"] == 0 and c["fail"]["kink"] == 0, c
    assert all(ln["kind"] == "ridge" for ln in r["lines"] if not ln["marked"])


def _lumpy_sphere(r=20.0, lumps=0.4, sub=5, seed=0):
    """A sphere with smooth radial lumps of `lumps` mm RMS (a sum of low-order waves), and the clean one."""
    import trimesh
    clean = trimesh.creation.icosphere(subdivisions=sub, radius=r)
    U = clean.vertices / r
    rng = np.random.default_rng(seed)
    h = sum(np.cos(U @ rng.normal(size=3) * 3.0 + rng.uniform(0, 2 * np.pi)) for _ in range(24))
    h *= lumps / h.std()
    return trimesh.Trimesh(clean.vertices * (1.0 + h / r)[:, None], clean.faces, process=False), clean


def test_shape_gate_passes_lumps_and_fails_lost_form():
    import trimesh
    assert abs(R.shape_limit(0.01) - 20.0 / 3.0) < 1e-12           # Gauss's inequality at 1%
    src, clean = _lumpy_sphere()
    X, buried = R.source_samples(src, n=20000)
    assert buried == 0.0 and len(X) == 20000
    good = R.shape_gate(clean, X, sigma=0.4, tolerance=0.1)
    assert good["pass"] and good["ratio"] < 3.5 and good["lostShare"] <= 0.01, good
    # the same source with a "greenhouse" on top (a box standing 6 mm proud) against the plain sphere
    cap = trimesh.creation.box((20.0, 20.0, 8.0))
    cap.apply_translation((0, 0, 22.0))
    lost = R.shape_gate(clean, R.source_samples(trimesh.util.concatenate([src, cap]), n=20000)[0], 0.4, 0.1)
    assert not lost["pass"] and lost["ratio"] > lost["limit"] and lost["lostShare"] > 0.01, lost


def test_shape_gate_leaves_out_what_the_seal_buried_and_counts_what_it_bridged():
    import trimesh
    skin = trimesh.creation.icosphere(subdivisions=5, radius=20.0)
    cabin = trimesh.creation.icosphere(subdivisions=3, radius=8.0)          # inside, 12 mm under the skin
    src = trimesh.util.concatenate([skin, cabin])
    X, buried = R.source_samples(src, skin, probe=2.0, n=20000)
    share = cabin.area / src.area
    assert abs(buried - share) < 0.02, (buried, share)
    assert R.shape_gate(skin, X, 0.05, 0.1, buried)["pass"]
    # unsealed, the cabin is the source's surface: the skin does not carry it
    assert not R.shape_gate(skin, R.source_samples(src, n=20000)[0], 0.05, 0.1)["pass"]
    # a part under the skin within the probe's reach (a limb whose gap to the body the ball bridged) is not
    # buried: the skin passes over it, and the gate sees that it lost it
    limb = trimesh.creation.icosphere(subdivisions=3, radius=4.0)
    limb.apply_translation((15.5, 0, 0))                                    # 0.5 to 8.5 mm under the skin
    src2 = trimesh.util.concatenate([skin, limb])
    X2, b2 = R.source_samples(src2, skin, probe=10.0, n=20000)
    assert b2 == 0.0 and not R.shape_gate(skin, X2, 0.05, 0.1, b2)["pass"]


def test_a_lost_shape_fails_the_quality_pass():
    q = {"pass": True, "failures": [], "counts": {"fail": {"G0": 0, "wiggle": 0}}}
    R._with_shape(q, {"pass": False, "ratio": 14.2, "limit": 6.67, "lostP99": 6.45, "lostShare": 0.11})
    assert q["pass"] is False and q["shapeGate"] is False and q["counts"]["fail"]["shape"] == 1
    assert q["failures"][0]["metric"] == "shape"
    ok = {"pass": True, "counts": {"fail": {}}}
    R._with_shape(ok, {"pass": True})
    assert ok["pass"] is True and ok["shapeGate"] is True and ok["counts"]["fail"]["shape"] == 0
    ungraded = {"pass": None, "error": "x"}
    R._with_shape(ungraded, {"pass": False})
    assert ungraded == {"pass": None, "error": "x"}


def test_the_quad_route_is_tried_only_where_the_box_missed_the_form_and_the_result_the_shape():
    box = dict(route="box", converged=False, formError=1.92)
    lost, kept = {"pass": False, "lostP99": 6.4}, {"pass": True, "lostP99": 1.0}
    assert R._quad_route_due(box, lost, 0.26)
    assert not R._quad_route_due(box, kept, 0.26)                                 # faces over, the shape carried
    assert not R._quad_route_due(dict(box, formError=0.13), lost, 0.14)           # the skin met: the seal lost it
    assert not R._quad_route_due(dict(box, converged=True), lost, 0.26)
    assert not R._quad_route_due(dict(box, route="quad_cage"), lost, 0.26)
    # the result that passes, else the one the source lies nearer; the box's where both pass
    assert R._closer(kept, lost) and not R._closer(lost, kept)
    assert R._closer({"pass": False, "lostP99": 3.0}, lost) and not R._closer({"pass": False, "lostP99": 9.0}, lost)
    assert not R._closer(dict(kept, lostP99=0.5), kept)


def _cube_cage(s):
    """A Catmull-Clark cage of six quads, corners at +-s, faces outward."""
    import itertools
    from loadpath import subd
    V = np.array(list(itertools.product((-s, s), repeat=3)), float)
    Q = []
    for f in ([0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]):
        P = V[f]
        Q.append(f if np.cross(P[1] - P[0], P[2] - P[0]) @ P.mean(0) > 0 else f[::-1])
    return subd.Cage(V, np.array(Q))


def test_resurface_keeps_the_route_whose_result_carries_the_source():
    """The routing in resurface itself, the cage search and the fit stubbed: the source is the limit surface of a
    cube cage; the "box" route returns that cage shrunk (a result that lost the shape, its search short of the
    form), the "quad_cage" route the cage itself."""
    from loadpath import fairfit, sparsecage, subd
    source = fairfit.limit_mesh(subd.Hierarchy(_cube_cage(10.0), 3))
    asked = []

    def cages(converged):
        def stub(mesh, tol, route="auto", fallback=None, **kw):
            asked.append(route)
            c = _cube_cage(10.0 if route == "quad_cage" else 8.0)
            c.report = (dict(route="quad_cage", fallback=fallback, converged=True, formError=0.0) if route == "quad_cage"
                        else dict(route="box", converged=converged, formError=2.0, stopped="no failing span has room"))
            return c
        return stub

    keep = sparsecage.sparse_cage, fairfit.fair_fit
    fairfit.fair_fit = lambda c, mesh, sigma, **kw: (c, None, {"sigma": 0.05})
    try:
        sparsecage.sparse_cage = cages(converged=False)
        r = R.resurface(source, symmetry=[], find_lines=False, families=False, check=False, tolerance=0.1, seal=False)
        assert asked == ["auto", "quad_cage"], asked
        assert r["cage"]["route"] == "quad_cage" and "lost the source's shape" in r["cage"]["fallback"], r["cage"]
        assert [(x["route"], x["kept"], x["shapeGate"]["pass"]) for x in r["cage"]["routes"]] == \
            [("box", False, False), ("quad_cage", True, True)], r["cage"]["routes"]
        assert r["shapeGate"]["pass"] and r["quads"] == 6
        # a box search that met the form is not second-guessed: its result's verdict is reported as it is
        asked.clear()
        sparsecage.sparse_cage = cages(converged=True)
        r = R.resurface(source, symmetry=[], find_lines=False, families=False, check=False, tolerance=0.1, seal=False)
        assert asked == ["auto"] and r["cage"]["route"] == "box" and "routes" not in r["cage"]
        assert not r["shapeGate"]["pass"]
    finally:
        sparsecage.sparse_cage, fairfit.fair_fit = keep


def test_a_marked_line_is_taken_as_given():
    ln = R.marked_lines([{"points": [[0, 0, 0], [1, 0, 0], [2, 0, 0]], "kind": "crease"}])[0]
    assert ln.kind == "crease" and not ln.closed and ln.confidence == 1.0


def test_class_a_gate_no_gap_no_tangent_break_no_stripe_kink():
    m, r = _mouse()
    q = r["quality"]
    fail = q["counts"]["fail"]
    # every edge is G0, G1 and free of a stripe kink: what is left is the per-face comb
    assert fail["G0"] == 0 and fail["G1"] == 0 and fail["kink"] == 0, fail
    # NOT Class-A yet: the gate's count of faces with three curvature extrema on an iso-curve, as
    # measured (2026-12-12, pitch 1.0). What they are is in resurface.feature_cuts and fairfit's
    # docstrings: the sparse cage's own spline ripple on the freeform top and back (the same on a fit
    # to the clean form), and the gate sampling a rectangle's corner that the star point's cap covers
    # no count of those faces is held here: it moves with the cage (3 of 30 at one cage tolerance, 4 of 38
    # at the next) and the gate asks for none. The gate's own verdict is what the run reports.
    assert q["pass"] == (fail["wiggle"] == 0 and r["shapeGate"]["pass"])
    # the base is held in its plane and the patches end where the form changes character
    assert r["fit"]["planePoints"] > 0, r["fit"]
    if "cutEdges" in r["patches"]:
        assert r["patches"]["cutEdges"] > 0 and r["faces"] < 60, (r["patches"], r["faces"])


def test_vertex_and_face_order_do_not_reach_the_pipeline():
    """Two files of one mesh in different vertex and face order are one
    mesh after `canonical`, array for array, and seal to the same skin."""
    import numpy as np
    import trimesh
    from loadpath.envelope import envelope_mesh
    from loadpath.resurface import canonical

    a = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    a = trimesh.Trimesh(a.vertices * [1.0, 0.7, 0.5], a.faces[:-9], process=False)      # open: nine faces off
    rng = np.random.default_rng(3)
    pv, pf = rng.permutation(len(a.vertices)), rng.permutation(len(a.faces))
    inv = np.empty(len(pv), int)
    inv[pv] = np.arange(len(pv))
    b = trimesh.Trimesh(a.vertices[pv], np.roll(inv[a.faces[pf]], 1, axis=1), process=False)
    ca, cb = canonical(a), canonical(b)
    assert np.array_equal(ca.vertices, cb.vertices) and np.array_equal(ca.faces, cb.faces)
    assert abs(ca.area - a.area) < 1e-9 * a.area and np.allclose(ca.face_normals.sum(0), a.face_normals.sum(0))
    ma, ra = envelope_mesh(ca.vertices, ca.faces, pitch=1.0)
    mb, rb = envelope_mesh(cb.vertices, cb.faces, pitch=1.0)
    assert ra["probe"] == rb["probe"] and np.array_equal(ma.vertices, mb.vertices)


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, f"({time.time() - t:.1f}s)")
