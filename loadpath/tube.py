"""
Closing a lofted tube at its tip, and placing its seam: `dome`, `fit_tube`, `roll_seam`.

A tube lofted through sections (rows along the axis, columns round) ends
open. Cutting it flat leaves a hard rim; letting the last section shrink to
a point by scaling leaves a pinched, badly fitted tip. `dome` adds rows that
close the tube the way a rounded end does: each new section is the last one
scaled about its centre by cos(phi) while it advances `height` * sin(phi) mm along
the axis (phi from 0 to 90 degrees), a half ellipsoid that ends in one point with the
surface perpendicular to the axis there, so the tip is tangent-continuous
with the tube if `height` is about the section's own radius.

`fit_tube(grid, tip=True)` fits the closed tube as one periodic surface and
collapses its last pole row to the tip point exactly, so the tip is a single
point (a degenerate edge in STEP, which OpenCascade accepts), not a ring of
near-points, and puts the next-to-last pole row in the tip's tangent plane
so the surface meets the tip square.

`roll_seam(grid, direction)` turns the columns so the periodic seam (column
0) sits on the side facing `direction`: put it where no boolean, hole or
lamp will cross it (a seam crossing a boolean tool is what breaks the cut).
`seam_clear(grid, points, radius)` tells which seam positions keep `radius`
mm from the given points.

`poles` defaults to two more than the rows (the dome's rows are packed closer
than the tube's) and `fair` (second difference of the pole rows, relative) keeps the
surface from oscillating between the data rows.
Checked in tests/test_tube.py: a tapered oval tube closed with a dome fits
the grid within 0.01 mm and keeps its parametric speed under 3 x the mean between the rows, the tip is one point and the surface meets it square (1 % of the length back
the axial rise is under 0.4 of the radial run; 0.06 / 0.39 measured).
"""
from __future__ import annotations

import numpy as np

from . import surfacing as S


def _axis_and_centres(grid):
    c = grid.mean(axis=1)
    a = c[-1] - c[-2]
    return c, a / np.linalg.norm(a)


def dome(grid, height=None, rows=6):
    """The (rows, cols, 3) `grid` plus `rows` closing sections ending in one
    point. `height` defaults to the last section's mean radius."""
    X = np.asarray(grid, float)
    c, a = _axis_and_centres(X)
    last, c0 = X[-1], c[-1]
    if height is None:
        height = float(np.linalg.norm(last - c0, axis=1).mean())
    out = [X]
    for k in range(1, rows + 1):
        phi = 0.5 * np.pi * k / rows                           # evenly in angle: the rows crowd toward the tip, square to it
        sec = c0 + (last - c0) * np.cos(phi) + a * (height * np.sin(phi))
        out.append(sec[None])
    G = np.concatenate(out, axis=0)
    G[-1] = c0 + a * height                                  # the tip is one point exactly
    return G


def _tip_axis(X, tipp):
    """The tip's normal: the plane through the rings nearest the tip (the two
    rows before it, pooled), pointing out of the tube. The line between the last
    two rows' centroids tilts on a flat crown, where the rings are off-centre."""
    ring = np.concatenate([X[-2], X[-3]]) if len(X) > 3 else X[-2]
    c = ring.mean(axis=0)
    a = np.linalg.svd(ring - c)[2][-1]
    if np.linalg.norm(ring - c) < 1e-9 * max(1.0, np.linalg.norm(tipp)):       # no ring to fit a plane to
        a = tipp - X[-2].mean(axis=0)
    if a @ (tipp - X[len(X) // 2].mean(axis=0)) < 0:
        a = -a
    return a / np.linalg.norm(a)


def _outward(t, X):
    """True when the surface normal points away from the tube's axis on average."""
    u = np.linspace(0.1, 0.8, 6)
    v = np.linspace(0, 1, 12, endpoint=False)
    n = np.cross(t.derivative(u, v, 1, 0), t.derivative(u, v, 0, 1))
    P = t(u, v)
    cs = np.stack([X[int(k * (len(X) - 1))].mean(axis=0) for k in u])[:, None, :]
    return float(np.einsum("ijk,ijk->", n, P - cs)) >= 0


def fit_tube(grid, poles=None, tip=True, fair=1e-4, outward=True):
    """Fit `grid` as a periodic tube; with `tip` its last row is a single
    point and the last pole row is that point. `outward`: the surface normal
    points out of the tube (the columns are reversed when the grid ran the
    other way round); None keeps the grid's own direction."""
    t = _fit_tube(grid, poles, tip, fair)
    if outward is not None and _outward(t, np.asarray(grid, float)) != bool(outward):
        f = t.fit
        t = S.Surface(t.poles[:, ::-1], 3, 3, False, True)
        t.fit = f
    return t


def _fit_tube(grid, poles, tip, fair):
    X = np.asarray(grid, float)
    poles = poles or (X.shape[0] + 2, min(X.shape[1], 24))   # rows + 2 reproduces the grid to 3e-6 mm
    if not tip:
        return S.fit_surface(X, poles=poles, vperiodic=True, fair=fair)
    mu, mv, _ = X.shape
    nu, nv = poles
    tipp = X[-1].mean(axis=0)
    a = _tip_axis(X, tipp)
    E = np.linalg.svd(np.eye(3) - np.outer(a, a))[0][:, :2]
    F = np.c_[a, E]                                          # columns: the axis, two across it
    Y = (X - tipp) @ F                                       # data in the tip frame, tip at the origin
    Bu = S.basis(nu, 3, False, np.linspace(0, 1, mu))
    Bv = S.basis(nv, 3, True, np.linspace(0, 1, mv, endpoint=False))
    # last pole row = the tip (all zero), next-to-last row has axis coordinate 0; the rest minimizes the data
    # misfit plus `fair` x the second difference of the pole rows (an exact interpolation of 17 rows with 19
    # poles oscillates between the rows: poles 60, -13, 32 mm in x, speed 2900 mm per unit u)
    D = np.zeros((nu - 2, nu))
    for k in range(nu - 2):
        D[k, k:k + 3] = (1, -2, 1)
    lam = float(fair) * np.trace(Bu.T @ Bu) / nu
    Pinv = np.linalg.pinv(Bv)
    P = np.zeros((nu, nv, 3))

    def solve(free, y):
        A = Bu[:, free].T @ Bu[:, free] + lam * D[:, free].T @ D[:, free]
        return np.linalg.solve(A, Bu[:, free].T @ y @ Pinv.T)

    P[:nu - 2, :, 0] = solve(np.arange(nu - 2), Y[:, :, 0])                 # axis: last two rows are 0
    for k in (1, 2):
        P[:nu - 1, :, k] = solve(np.arange(nu - 1), Y[:, :, k])             # across: only the tip row is 0
    P = P @ F.T + tipp
    t = S.Surface(P, 3, 3, False, True)
    u = np.linspace(0, 1, mu)
    v = np.linspace(0, 1, mv, endpoint=False)
    d = np.linalg.norm(t(u, v) - X, axis=-1)
    t.fit = {"maxDeviation": float(d.max()), "rmsDeviation": float(np.sqrt((d ** 2).mean())), "poles": [nu, nv]}
    return t


def _seam_position(grid, direction):
    c = grid.mean(axis=1, keepdims=True)
    side = (grid - c).mean(axis=0)                           # each column's offset from the axis, averaged over stations
    return int(np.argmax(side @ (np.asarray(direction, float) / np.linalg.norm(direction))))


def roll_seam(grid, direction):
    """The grid with its columns rolled so column 0 faces `direction`."""
    X = np.asarray(grid, float)
    return np.roll(X, -_seam_position(X, direction), axis=1)


def seam_clear(grid, points, radius):
    """Per column: True when a seam there stays `radius` mm from every point."""
    X = np.asarray(grid, float)
    P = np.asarray(points, float)
    d = np.linalg.norm(X[:, :, None, :] - P[None, None], axis=-1).min(axis=(0, 2))
    return d >= radius
