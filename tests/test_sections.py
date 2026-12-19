"""section builder and creased skins.

Run: python3 tests/test_sections.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from loadpath import sections as K
from loadpath import surfacing as S


def body(n_stations=7):
    """A box-like body: sharp top edges, rounded bottom, tapering along x."""
    grid, creases = [], None
    for k, x in enumerate(np.linspace(0, 200, n_stations)):
        w = 40 - 6 * (x / 200) ** 2 * 5
        pts, creases = K.section([(-w, 0), (w, 0), (0.8 * w, 25), (-0.8 * w, 25)], [8, 8, 0, 0])
        grid.append(K.place(pts, x))
    return np.array(grid), creases


def test_section_counts_and_creases():
    a, ca = K.section([(-40, 0), (40, 0), (30, 25), (-30, 25)], [8, 8, 0, 0])
    b, cb = K.section([(-20, 0), (20, 0), (15, 12), (-15, 12)], [4, 4, 0, 0])
    assert a.shape == b.shape and ca == cb and len(ca) == 2          # points correspond, two sharp corners
    assert np.allclose(a[ca[0]], (30, 25)) or np.allclose(a[ca[0]], (-30, 25))


def test_radius_is_limited_by_the_sides():
    pts, _ = K.section([(0, 0), (10, 0), (10, 10), (0, 10)], 100.0)   # far too big: clamps to a circle-ish
    assert np.isfinite(pts).all() and pts.max() <= 10 + 1e-9 and pts.min() >= -1e-9


def test_creased_skin_shares_its_crease_lines():
    grid, creases = body()
    panels = K.fit_skin(grid, poles=(8, 30), creases_v=creases)
    assert len(panels) == 2
    # crease lines stay sharp: the two panels agree along their common edge to rounding
    gaps = []
    for a in panels:
        for b in panels:
            if a is b:
                continue
            t = np.linspace(0, 1, 40)
            for ea in (a(t, 0.0), a(t, 1.0)):
                for eb in (b(t, 0.0), b(t, 1.0)):
                    gaps.append(np.linalg.norm(ea - eb, axis=1).max())
    assert min(gaps) < 1e-9
    assert max(p.fit["maxDeviation"] for p in panels) < 1.0           # within a mm of the sections
    shell = S.sew(panels, 1e-6)
    assert shell is not None and not shell.IsNull()


def test_no_creases_is_one_surface():
    grid, _ = body()
    assert len(K.fit_skin(grid, poles=(8, 30))) == 1


def test_held_points_are_met_exactly():
    grid, _ = body()
    mu, mv, _ = grid.shape
    pts = [(2, 5), (4, 17)]
    s0 = K.fit_skin(grid, poles=(8, 30), vperiodic=True, fair=1e-9)[0]
    s1 = K.fit_skin(grid, poles=(8, 30), vperiodic=True, fair=1e-9, hold=pts)[0]
    u = np.linspace(0, 1, mu)
    v = np.linspace(0, 1, mv, endpoint=False)
    err0 = max(np.linalg.norm(s0(u[[i]], v[[j]])[0, 0] - grid[i, j]) for i, j in pts)
    err1 = max(np.linalg.norm(s1(u[[i]], v[[j]])[0, 0] - grid[i, j]) for i, j in pts)
    assert err0 > 1e-3 and err1 < 1e-6                  # the plain fit misses them, the held one does not
    assert s1.fit["maxDeviation"] < 3 * s0.fit["maxDeviation"] + 0.05      # and the rest of the fit stays close


def test_held_crease_point_is_met_by_the_shared_line():
    grid, creases = body()
    mu = grid.shape[0]
    c = sorted(creases)[0]
    panels = K.fit_skin(grid, poles=(8, 30), creases_v=creases, hold=[(3, c), (2, 12)])
    u = np.linspace(0, 1, mu)
    a = panels[0](u[[3]], np.array([0.0]))[0, 0]       # first crease is column 0 of the first panel
    b = panels[-1](u[[3]], np.array([1.0]))[0, 0]       # and the end of the last (loop closed)
    assert np.linalg.norm(a - grid[3, c]) < 1e-6 and np.linalg.norm(b - grid[3, c]) < 1e-6
    mv = grid.shape[1]                                  # the interior point (2, 12) lies in the second panel (columns 42..84 after the roll)
    v = (12 + mv - 42) / (84 - 42)
    assert np.linalg.norm(panels[1](u[[2]], np.array([v]))[0, 0] - grid[2, 12]) < 1e-6


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
