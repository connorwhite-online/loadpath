"""
Sections and creased skins for `surfacing.fit_surface`.

`section` makes a closed polygon with corner radii whose points correspond
across sections: every side gets `side_pts` points and every rounded corner
`arc_pts`, so point k of one section is the same feature as point k of the
next (a sharp corner, radius 0, is one point and is reported as a crease).
`place` puts a 2D section at a station along an axis, and `fit_skin` fits the
stack of sections as a skin, one B-spline panel per span between creases, so
a sharp line stays sharp instead of smearing:

    pts, creases = section([(-40, 0), (40, 0), (30, 25), (-30, 25)], [8, 8, 0, 0])
    grid = np.array([place(section(c, r)[0], x) for x, c, r in stations])
    panels = fit_skin(grid, poles=(10, 28), creases_v=creases)   # panels share their crease lines exactly
    shell = surfacing.sew(panels)

How the panels meet: each crease line (a grid column, or a row for
`creases_u`) is fitted once and both neighbours take those poles as their
edge, with the end poles pinned to the grid's own points, so adjacent panels
agree to rounding. The cost is a fit slightly looser at the crease column
itself; `panel.fit["maxDeviation"]` reports it.

On `fair`: `fit_surface` weighs bending energy by `fair * rows * columns`, so
the same `fair` bends a bigger grid proportionally harder in total. The
bake-off needed 1e-10 to 1e-9 for a 200 x 80 grid; 1e-7 ruined a fit.
`fit_skin` defaults to 1e-9.

`fit_skin(..., hold=[(row, col), ...])` makes the skin pass through chosen
grid points exactly (corners that must sit on a mounting face, a lamp's
centre): the fewest poles move to do it, and a point on a crease line is met
by the shared line so both neighbours still agree. Measured in
tests/test_sections.py.

Assumption: the creases are straight-through grid lines (a crease crossing
the section where it is sharp in every section); a crease that starts or
ends partway needs its own panels. Checked in tests/test_sections.py on a
box-like body with two sharp top edges.
"""
from __future__ import annotations

import numpy as np

from . import surfacing as S


def section(corners, radius=0.0, *, side_pts=10, arc_pts=7):
    """A closed polygon with corner radii, as (N, 2) points and the indices
    of its sharp corners (radius 0). `radius` is one value or one per corner;
    radii are limited to what the shorter adjacent side allows."""
    P = np.asarray(corners, float)
    n = len(P)
    r = np.broadcast_to(np.asarray(radius, float), (n,)).copy()
    out, creases = [], []
    prev, nxt = np.roll(P, 1, 0), np.roll(P, -1, 0)
    # each corner's start/end tangent points
    ends = []
    for i in range(n):
        a, b = prev[i] - P[i], nxt[i] - P[i]
        ua, ub = a / np.linalg.norm(a), b / np.linalg.norm(b)
        if r[i] > 0:
            theta = np.arccos(np.clip(ua @ ub, -1, 1))          # interior angle
            t = min(r[i] / np.tan(theta / 2), 0.5 * np.linalg.norm(a), 0.5 * np.linalg.norm(b))
            ends.append((P[i] + ua * t, P[i] + ub * t, P[i], t * np.tan(theta / 2), theta))
        else:
            ends.append((P[i], P[i], P[i], 0.0, 0.0))
    for i in range(n):
        s0, s1 = ends[i][1], ends[(i + 1) % n][0]           # leave corner i, reach corner i+1
        if ends[i][3] > 0:
            p0, p1, c, rad, theta = ends[i]
            bis = (p0 - c) / np.linalg.norm(p0 - c) + (p1 - c) / np.linalg.norm(p1 - c)
            bis /= np.linalg.norm(bis)
            ctr = c + bis * rad / np.sin(theta / 2)
            a0 = np.arctan2(*(p0 - ctr)[::-1])
            d = np.arctan2(*(p1 - ctr)[::-1]) - a0
            d = (d + np.pi) % (2 * np.pi) - np.pi
            ang = a0 + d * np.linspace(0, 1, arc_pts)
            out.extend(ctr + rad * np.c_[np.cos(ang), np.sin(ang)])
        else:
            creases.append(len(out))
            out.append(P[i])
        out.extend(s0 + (s1 - s0) * np.linspace(0, 1, side_pts + 1)[1:-1, None])
    return np.array(out), creases


def place(points2d, at, axis=0, origin=(0.0, 0.0)):
    """2D section points as 3D at station `at` along `axis` (0, 1 or 2); the
    two remaining axes, in order, take the section's x and y."""
    a, b = [i for i in range(3) if i != axis]
    p = np.asarray(points2d, float) + np.asarray(origin, float)
    out = np.zeros((len(p), 3))
    out[:, a], out[:, b], out[:, axis] = p[:, 0], p[:, 1], at
    return out


def _edge_poles(X, line, basis_matrix, hold=()):
    """Poles of one boundary curve through grid line `line` (n, 3), ends pinned
    and the points at indices `hold` met exactly (smallest pole change)."""
    p = np.linalg.lstsq(basis_matrix, line, rcond=None)[0]
    p[0], p[-1] = line[0], line[-1]
    idx = sorted(set([0, len(line) - 1] + [int(i) for i in hold]))
    if len(idx) > 2:
        A = basis_matrix[idx]
        p = p + A.T @ np.linalg.solve(A @ A.T, line[idx] - A @ p)
    return p


def _panel(X, poles, degree, fair, u_edges, v_edges, hold=()):
    """One open panel fitted to X, edges replaced by `u_edges` (rows 0/-1,
    each (nv, 3) poles or None) and `v_edges` (columns 0/-1). `hold` lists
    grid points (i, j) of X the panel must pass through exactly: the free
    poles move the least that does it (edge poles stay as given)."""
    s = S.fit_surface(X, poles=poles, fair=fair, degree=degree)
    P = s.poles.copy()
    free = np.ones(P.shape[:2], bool)
    for k, e in zip((0, -1), v_edges):
        if e is not None:
            P[:, k] = e
            free[:, k] = False
    for k, e in zip((0, -1), u_edges):
        if e is not None:
            P[k] = e
            free[k] = False
    out = S.Surface(P, degree, degree, False, False)
    if hold:
        nu, nv = P.shape[:2]
        Bu = S.basis(nu, degree, False, np.linspace(0, 1, X.shape[0]))
        Bv = S.basis(nv, degree, False, np.linspace(0, 1, X.shape[1]))
        rows, want = [], []
        for i, j in hold:
            rows.append((Bu[i][:, None] * Bv[j][None, :])[free].ravel())
            want.append(X[i, j] - out(np.array([np.linspace(0, 1, X.shape[0])[i]]), np.array([np.linspace(0, 1, X.shape[1])[j]]))[0, 0])
        A = np.array(rows)
        P[free] += A.T @ np.linalg.solve(A @ A.T + 1e-14 * np.eye(len(A)), np.array(want))
        out = S.Surface(P, degree, degree, False, False)
    return out, P


def _held(surf, X, hold, vperiodic):
    """A fit_surface result with its poles moved the least that makes it pass
    through the held grid points (row, column)."""
    if not hold:
        return surf
    mu, mv, _ = X.shape
    u = np.linspace(0, 1, mu)
    v = np.linspace(0, 1, mv, endpoint=not vperiodic)
    nu, nv = surf.poles.shape[:2]
    Bu = S.basis(nu, surf.udeg, False, u)
    Bv = S.basis(nv, surf.vdeg, vperiodic, v)
    A = np.array([np.outer(Bu[i], Bv[j]).ravel() for i, j in hold])
    P = surf.poles.copy()
    e = np.array([X[i, j] for i, j in hold]) - A @ P.reshape(-1, 3)
    P = P + (A.T @ np.linalg.solve(A @ A.T + 1e-14 * np.eye(len(A)), e)).reshape(P.shape)
    out = S.Surface(P, surf.udeg, surf.vdeg, False, vperiodic)
    out.fit = dict(surf.fit)
    return out


def fit_skin(grid, poles=(10, 24), creases_v=(), creases_u=(), *, vperiodic=True, fair=1e-9, degree=3, hold=()):
    """Panels (list of surfacing.Surface) fitted to `grid` (rows, columns, 3),
    split at the column indices `creases_v` (and row indices `creases_u`) so
    those lines stay sharp. With no creases it is one `fit_surface`.
    `poles` is for the whole grid; each panel gets its share. `hold` is a list
    of grid points (row, column) the skin must pass through exactly (chosen
    corners, mounting points); the fit moves the fewest poles that does it,
    and a held point on a crease line is met by that shared line, so the
    neighbours still agree."""
    X = np.asarray(grid, float)
    mu, mv, _ = X.shape
    cv = sorted(set(int(c) % mv for c in creases_v))
    cu = sorted(set(int(c) for c in creases_u))
    if not cv and not cu:
        one = S.fit_surface(X, poles=poles, vperiodic=vperiodic, fair=fair, degree=degree)
        return [_held(one, X, hold, vperiodic)]
    if vperiodic:
        if not cv:
            raise ValueError("a periodic skin with only row creases: pass vperiodic=False or add a column crease")
        X = np.roll(X, -cv[0], axis=1)                          # first crease at column 0 ...
        hold = [(r, (c - cv[0]) % mv) for r, c in hold]
        cv = [(c - cv[0]) % mv for c in cv]
        X = np.concatenate([X, X[:, :1]], axis=1)               # ... and the loop closed on it
        pts = cv + [mv]
    else:
        pts = ([0] + [c for c in cv if c not in (0, mv - 1)] + [mv - 1]) if cv else [0, mv - 1]
    spans = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    cols = lambda a, b: X[:, a:b + 1]
    ru = ([0] + cu + [mu - 1]) if cu else [0, mu - 1]
    rspans = [(ru[i], ru[i + 1]) for i in range(len(ru) - 1)]
    nu_total, nv_total = int(poles[0]), int(poles[1])
    panels = []
    for (r0, r1) in rspans:
        for (a, b) in spans:
            sub = cols(a, b)[r0:r1 + 1]
            nu = max(degree + 1, round(nu_total * (r1 - r0) / (mu - 1)))
            nv = max(degree + 1, round(nv_total * (sub.shape[1] - 1) / max(mv, 1)))
            u = np.linspace(0, 1, sub.shape[0])
            v = np.linspace(0, 1, sub.shape[1])
            Bu, Bv = S.basis(nu, degree, False, u), S.basis(nv, degree, False, v)
            # shared edge poles, fitted from the grid line itself (same for both neighbours)
            loc = [(r - r0, c - a) for r, c in hold if r0 <= r <= r1 and a <= c <= b]
            if vperiodic:
                loc += [(r - r0, mv - a) for r, c in hold if c == 0 and r0 <= r <= r1 and b == mv]
            last_i, last_j = sub.shape[0] - 1, sub.shape[1] - 1
            hu0 = [j for i, j in loc if i == 0 and r0 in cu]
            hu1 = [j for i, j in loc if i == last_i and r1 in cu]
            hv0 = [i for i, j in loc if j == 0 and cv]
            hv1 = [i for i, j in loc if j == last_j and cv]
            u_edges = [_edge_poles(sub, sub[0], Bv, hu0), _edge_poles(sub, sub[-1], Bv, hu1)]
            v_edges = [_edge_poles(sub, sub[:, 0], Bu, hv0), _edge_poles(sub, sub[:, -1], Bu, hv1)]
            on_edge = lambda i, j: (cv and j in (0, last_j)) or (i == 0 and r0 in cu) or (i == last_i and r1 in cu)
            inner = [(i, j) for i, j in loc if not on_edge(i, j)]
            # a free (non-crease) panel side stays a fit; only crease sides are pinned
            ue = [u_edges[0] if r0 in cu else None, u_edges[1] if r1 in cu else None]
            ve = [v_edges[0], v_edges[1]] if cv else [None, None]
            s, P = _panel(sub, (nu, nv), degree, fair, ue, ve, inner)
            d = np.linalg.norm(s(u, v) - sub, axis=-1)
            s.fit = {"maxDeviation": float(d.max()), "meanDeviation": float(d.mean()),
                     "rmsDeviation": float(np.sqrt(np.mean(d ** 2))), "poles": [nu, nv]}
            panels.append(s)
    return panels
