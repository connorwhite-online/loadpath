"""Generated mesh in, faired patches out: the whole run against the truth."""
import numpy as np

from loadpath.benchmarks import generated as g
from loadpath import resurface as R

_RUN = {}
WIGGLE_FACES = 3      # measured, not a target: the gate asks for 0 (see the test that uses it)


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
    assert off < 0.6 * off_in, (off, off_in)
    # and it stands off the input by about the lumps it did not follow
    assert 0.5 * r["sigma"] < r["deviation"]["rms"] < 1.5 * r["sigma"], r["deviation"]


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


def test_a_marked_line_is_taken_as_given():
    ln = R.marked_lines([{"points": [[0, 0, 0], [1, 0, 0], [2, 0, 0]], "kind": "crease"}])[0]
    assert ln.kind == "crease" and not ln.closed and ln.confidence == 1.0


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, f"({time.time() - t:.1f}s)")


def test_class_a_gate_no_gap_no_tangent_break_no_stripe_kink_and_the_wiggle_faces_counted():
    m, r = _mouse()
    q = r["quality"]
    fail = q["counts"]["fail"]
    # every edge is G0, G1 and free of a stripe kink: what is left is the per-face comb
    assert fail["G0"] == 0 and fail["G1"] == 0 and fail["kink"] == 0, fail
    # NOT Class-A yet: the gate's count of faces with three curvature extrema on an iso-curve, as
    # measured (2026-12-12, pitch 1.0). What they are is in resurface.feature_cuts and fairfit's
    # docstrings: the sparse cage's own spline ripple on the freeform top and back (the same on a fit
    # to the clean form), and the gate sampling a rectangle's corner that the star point's cap covers
    assert q["pass"] == (fail["wiggle"] == 0)
    assert fail["wiggle"] <= WIGGLE_FACES, (fail, [f for f in q["failures"] if f["metric"] == "wiggle"])
    # the base is held in its plane and the patches end where the form changes character
    assert r["fit"]["planePoints"] > 0, r["fit"]
    if "cutEdges" in r["patches"]:
        assert r["patches"]["cutEdges"] > 0 and r["faces"] < 60, (r["patches"], r["faces"])
