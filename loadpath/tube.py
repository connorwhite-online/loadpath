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

`poles` defaults to two more than the rows: the dome's rows are packed closer
than the tube's, and uniform knots with fewer poles missed by 0.07-2 mm.
Checked in tests/test_tube.py: a tapered oval tube closed with a dome fits
the grid to 3e-6 mm, the tip is one point and the surface meets it square (1 % of the length back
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


def fit_tube(grid, poles=None, tip=True, fair=1e-9):
    """Fit `grid` as a periodic tube; with `tip` its last row is a single
    point and the last pole row is that point."""
    X = np.asarray(grid, float)
    poles = poles or (X.shape[0] + 2, min(X.shape[1], 24))   # rows + 2 reproduces the grid to 3e-6 mm
    if not tip:
        return S.fit_surface(X, poles=poles, vperiodic=True, fair=fair)
    mu, mv, _ = X.shape
    nu, nv = poles
    tipp = X[-1].mean(axis=0)
    a = tipp - X[-2].mean(axis=0)
    a /= np.linalg.norm(a)
    E = np.linalg.svd(np.eye(3) - np.outer(a, a))[0][:, :2]
    F = np.c_[a, E]                                          # columns: the axis, two across it
    Y = (X - tipp) @ F                                       # data in the tip frame, tip at the origin
    Bu = S.basis(nu, 3, False, np.linspace(0, 1, mu))
    Bv = S.basis(nv, 3, True, np.linspace(0, 1, mv, endpoint=False))
    # last pole row = the tip (all zero), next-to-last row has axis coordinate 0: solve the rest, per coordinate
    rest = Y.copy()                                          # nothing to subtract: the fixed values are zero
    P = np.zeros((nu, nv, 3))
    free_all = Bu[:, :nu - 1]
    free_ax = Bu[:, :nu - 2]
    Pinv = np.linalg.pinv(Bv)
    P[:nu - 1, :, 0] = 0.0
    P[:nu - 2, :, 0] = np.linalg.pinv(free_ax) @ rest[:, :, 0] @ Pinv.T      # axis: last two rows are 0
    for k in (1, 2):
        P[:nu - 1, :, k] = np.linalg.pinv(free_all) @ rest[:, :, k] @ Pinv.T  # across: only the tip row is 0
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
