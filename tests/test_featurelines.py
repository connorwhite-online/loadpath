"""Feature lines of lumpy, melted meshes (loadpath/featurelines.py): the melt
theory against a numerically blurred wedge, and the lines found on the
generated bench (pitch 1.0, typical level) against its truth."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loadpath import featurelines as fl  # noqa: E402


def _blurred_wedge(theta, s, pitch=0.05):
    """Zero set of the Gaussian-blurred max(d1, d2) of two planes turning by
    theta, profile p(t) in the bisector frame (corner at the origin)."""
    from scipy import ndimage
    half = theta / 2.0
    ax = np.arange(-12, 12, pitch)
    P, T = np.meshgrid(ax, ax, indexing="ij")             # p along the bisector, t across
    n1 = np.array([np.cos(half), np.sin(half)])
    n2 = np.array([np.cos(half), -np.sin(half)])
    F = np.maximum(P * n1[0] + T * n1[1], P * n2[0] + T * n2[1])
    F = ndimage.gaussian_filter(F, s / pitch)
    tt = ax[(np.abs(ax) < 6)]
    j = np.searchsorted(ax, tt)
    p = np.array([np.interp(0.0, F[:, jj], ax) for jj in j])   # F rises with p
    return tt, p


def test_melt_theory_matches_a_blurred_wedge():
    for theta_deg, s in ((90, 1.0), (60, 0.8), (120, 1.2)):
        th = np.radians(theta_deg)
        t, p = _blurred_wedge(th, s)
        gap = -np.tan(th / 2) * np.abs(t) - p                 # sharp V minus profile
        area = float(np.sum(gap) * (t[1] - t[0]))
        assert abs(area / (np.tan(th / 2) * s * s) - 1) < 0.03, (theta_deg, area)
        bias = -p[np.argmin(np.abs(t))]
        assert abs(bias / fl.melt_apex_bias(th, s) - 1) < 0.03, (theta_deg, bias)
    # a blurred 90 deg edge reads as a fillet of 2.16 s
    assert abs(fl.melt_radius_factor(np.pi / 2) - 2.16) < 0.01


def test_flat_candidate_does_not_discard_the_other_edges():
    from unittest.mock import patch

    points = np.c_[np.arange(8), np.zeros((8, 2))]
    flat = dict(points=points, area=np.zeros(8), theta=np.zeros(8), n=2, closed=False, S=6, z=3)
    corner = dict(flat, theta=np.full(8, np.pi / 2), area=np.ones(8))
    with patch.object(fl, "_analyse", return_value=([flat, corner], 1.0, {})):
        lines = fl.feature_lines(None)
    assert len(lines) == 1 and lines[0].angle == 90
    assert np.isfinite(lines[0].melt_ratio)


def test_join_keeps_exhaustive_tie_order_after_reversal():
    # The second chain joins the fourth at distance 1, reversing itself.
    # Its new start and the third chain now both lie exactly 1.25 from
    # the first chain. The earlier slot wins, as in the exhaustive scan.
    P = np.zeros((30, 3))
    P[:, 0] = np.r_[0:6, 11:5:-1, 6:12, 12:18, 18:24]
    P[6:12, 1] = P[18:, 1] = 0.75
    P[12:18, 1] = -0.75
    E1 = np.zeros_like(P)
    E1[:, 2] = 1
    chains = [(np.arange(i, i + 6), i == 24) for i in range(0, 30, 6)]
    result = fl._join(chains, P, E1, d=1, reach=1.25)
    assert [closed for _, closed in result] == [False, False, True]
    np.testing.assert_array_equal(result[0][0], np.r_[0:6, 11:5:-1, 18:24])
    np.testing.assert_array_equal(result[1][0], np.arange(12, 18))
    np.testing.assert_array_equal(result[2][0], np.arange(24, 30))


def _remote_top_truth():
    pts = []
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        a = np.radians(np.linspace(a0, a0 + 90, 200))
        pts.append(np.stack([sx * 62 + 8 * np.cos(a), sy * 14 + 8 * np.sin(a), np.full(200, 16.0)], 1))
    xs = np.linspace(-62, 62, 300)
    ys = np.linspace(-14, 14, 120)
    pts += [np.stack([xs, np.full(300, s * 22.0), np.full(300, 16.0)], 1) for s in (1, -1)]
    pts += [np.stack([np.full(120, s * 70.0), ys, np.full(120, 16.0)], 1) for s in (1, -1)]
    return np.vstack(pts)


def test_remote_top_crease_and_fillet():
    from scipy.spatial import cKDTree
    from loadpath.benchmarks.generated import generate
    m, info = generate("remote", "typical", 0, 1.0)
    L = fl.feature_lines(m)
    s = fl.melt_scale(m)
    top = cKDTree(_remote_top_truth())
    ring = [l for l in L if abs(np.median(l.points[:, 2]) - 16) < 1.5]
    assert ring, [(l.kind, l.points[:, 2].mean()) for l in L]
    P = np.vstack([l.points for l in ring])
    e = top.query(P)[0]
    assert np.sqrt((e ** 2).mean()) < 1.5, np.sqrt((e ** 2).mean())
    T = _remote_top_truth()
    cover = (cKDTree(P).query(T)[0] < 2.5).mean()
    assert cover > 0.85, cover                          # the truth ring is traced
    assert all(l.kind == "crease" and 70 < l.angle < 110 for l in ring), [(l.kind, l.angle) for l in ring]
    assert 0.5 * info["melt"] < s < 2.0 * info["melt"], s
    fil = [l for l in L if np.median(l.points[:, 2]) < 4]
    assert fil and fil[0].kind == "ridge" and 2.0 < fil[0].radius < 5.0, [(l.kind, l.radius) for l in fil]


def test_mouse_top_has_no_lines():
    from loadpath.benchmarks.generated import generate
    m, _ = generate("mouse", "typical", 0, 1.0)
    for l in fl.feature_lines(m):
        assert np.median(l.points[:, 2]) < 6, "a line on the freeform top: lumps made it"


def test_mirror_symmetric_set():
    from types import SimpleNamespace as NS
    P = np.stack([np.linspace(-20, 20, 40), np.full(40, 5.0), np.zeros(40)], 1)
    one = fl.FeatureLine(P, False, "crease", 1.0, 90.0, 0.9)
    out = fl._symmetrise([one], [NS(kind="mirror", point=(0, 0, 0), normal=(0, 1, 0))], 2.0)
    assert len(out) == 2 and np.allclose(sorted(out[0].points[:, 1] + out[1].points[:, 1]), 0.0)


def test_edge_or_blend_by_what_the_shortest_span_carries():
    # a smooth cubic spline across a sharp 90 degree edge: 0.080 span off it, whatever the span; a crease: nothing
    for w in (1.0, 6.6):
        assert abs(fl.span_miss(0.0, np.pi / 2, w) / w - 0.0798) < 2e-3, fl.span_miss(0.0, np.pi / 2, w) / w
        assert fl.span_miss(0.0, np.pi / 2, w, crease=True) < 1e-9 * w
    # a fillet as wide as the spans is carried smooth, and the miss falls with the radius
    m = [fl.span_miss(R, np.pi / 2, 1.0) for R in (0.0, 0.25, 0.5, 4.0)]
    assert m[0] > m[1] > m[2] > m[3] and m[3] < 2e-3, m
    # the bench's melted edge (a sharp edge blurred by 0.8 mm reads 2.16 x 0.8, 0.5 mm mesh edges, laid to 0.13)
    # stays a blend, as does the edge of a rough remote that reads sharp (0.9 mm lumps, laid to 0.27)
    span = 2.0 * max(0.13, 2 * 0.52)
    assert fl.edge_kind(fl.melt_radius_factor(np.pi / 2) * 0.8, 90.0, 0.13, span) == "ridge"
    assert fl.edge_kind(0.0, 90.0, 0.265, 2.11) == "ridge"
    # a crisp mesh's edge (the radius its 1.65 mm sampling leaves, laid to 0.1) is an edge; its 4 mm fillet is not
    assert fl.edge_kind(0.85, 91.0, 0.1, 6.6) == "crease" and fl.edge_kind(0.0, 33.0, 0.1, 6.6) == "crease"
    assert fl.edge_kind(4.0, 91.5, 0.1, 6.6) == "ridge"
    # a turn too slight for the spans to miss is no edge
    assert fl.edge_kind(0.0, 8.0, 0.1, 6.6) == "ridge"


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
