# ci-group: study
"""Folded-sheet shell elements (shell.py) against closed forms."""
import math

import numpy as np
import pytest

from loadpath.shell import Rigid, Shell, von_mises

E, NU = 70000.0, 0.33


def grid(a, b, n, m, wobble=0.0):
    x, y = np.meshgrid(np.linspace(0, a, n + 1), np.linspace(0, b, m + 1), indexing="ij")
    X = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    inside = (X[:, 0] > 0) & (X[:, 0] < a) & (X[:, 1] > 0) & (X[:, 1] < b)
    X[inside, :2] += wobble * np.random.default_rng(1).uniform(-1, 1, (inside.sum(), 2)) * [a / n, b / m]
    i = np.arange((n + 1) * (m + 1)).reshape(n + 1, m + 1)
    p, q, r, s = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    odd = (np.add.outer(np.arange(n), np.arange(m)) % 2).ravel().astype(bool)
    F = np.concatenate([np.where(odd[:, None], np.column_stack([p, q, r]), np.column_stack([p, q, s])),
                        np.where(odd[:, None], np.column_stack([p, r, s]), np.column_stack([q, r, s]))])
    return X, F


def spun(X, seed=3):
    from scipy.spatial.transform import Rotation
    return X @ Rotation.random(random_state=seed).as_matrix().T


def test_constant_strain_and_constant_curvature_are_exact():
    from scipy.spatial.transform import Rotation
    X, F = grid(10, 7, 4, 3, 0.25)
    R = Rotation.random(random_state=3).as_matrix()
    s = Shell(X @ R.T, F, 0.5, E, NU, pinned=range(6))
    x, y = X[:, 0], X[:, 1]
    e, k = np.array([1e-3, -4e-4, 6e-4]), np.array([2e-3, 1e-3, -3e-3])
    u = np.zeros((len(X), 6))
    u[:, 0], u[:, 1] = e[0] * x + 0.5 * e[2] * y, e[1] * y + 0.5 * e[2] * x
    u[:, 2] = -0.5 * (k[0] * x * x + k[1] * y * y + k[2] * x * y)
    u[:, 3], u[:, 4] = -(k[1] * y + 0.5 * k[2] * x), k[0] * x + 0.5 * k[2] * y
    u = np.hstack([u[:, :3] @ R.T, u[:, 3:] @ R.T])
    m, b = s.resultants(u)
    assert np.allclose(von_mises(m), von_mises(s.D @ e), rtol=1e-9)
    assert np.allclose(von_mises(b), von_mises(0.25 * s.D @ k), rtol=1e-9)
    # and no force is needed inside the sheet to hold it there
    f = (s._assemble(s._stiffness(), full=True) @ u.ravel()).reshape(-1, 6)
    inside = (x > 0) & (x < 10) & (y > 0) & (y < 7)
    assert np.abs(f[inside]).max() < 1e-9 * np.abs(f).max()


def test_a_deep_flange_in_its_own_plane():
    L, h, t, P = 48.0, 12.0, 1.0, 100.0
    X, F = grid(L, h, 16, 4)
    ends = [Rigid(np.flatnonzero(X[:, 0] == 0), (0, h / 2, 0), True), Rigid(np.flatnonzero(X[:, 0] == L), (L, h / 2, 0))]
    s = Shell(X, F, t, E, 0.25, ends)
    b, f = s.load([(1, (0, P, 0), (0, 0, 0))])
    u = s.solve(b)
    G, I = E / 2.5, t * h ** 3 / 12
    want = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * t * h)
    # held rigid ends stop the section straining sideways: a little stiffer than the beam
    assert u[X[:, 0] == L, 1].mean() == pytest.approx(want, rel=0.015)
    force, moment = s.reactions(u, f)[0]
    assert np.allclose(force, (0, -P, 0), atol=1e-6) and np.allclose(moment, (0, 0, -P * L), atol=1e-5)


def test_a_cantilever_strip_bends_like_a_plate():
    L, w, t, P = 60.0, 200.0, 1.0, 10.0
    X, F = grid(L, w, 12, 24)
    X = spun(X)
    left = np.flatnonzero(np.isclose(grid(L, w, 12, 24)[0][:, 0], 0))
    right = np.flatnonzero(np.isclose(grid(L, w, 12, 24)[0][:, 0], L))
    n = np.cross(X[F[0, 1]] - X[F[0, 0]], X[F[0, 2]] - X[F[0, 0]])
    n /= np.linalg.norm(n)
    s = Shell(X, F, t, E, NU, [Rigid(left, X[left].mean(0), True), Rigid(right, X[right].mean(0))])
    b, _ = s.load([(1, P * n, (0, 0, 0))])
    u = s.solve(b)
    # the end is free to turn; its strain across the width is free or not, so between a beam and a wide plate
    D = E * t ** 3 / (12 * (1 - NU ** 2))
    plate = P * L ** 3 / (3 * D * w)
    assert plate * 0.995 < (u[right, :3] @ n).mean() < plate / (1 - NU ** 2)


def test_a_simply_supported_plate_buckles_at_four():
    a, t = 100.0, 1.0
    X, F = grid(a, a, 16, 16)
    x, y = X[:, 0], X[:, 1]
    edge = (x == 0) | (x == a) | (y == 0) | (y == a)
    pinned = {6 * i + 2 for i in np.flatnonzero(edge)} | {0, 1, 6 * int(np.flatnonzero((x == a) & (y == 0))[0]) + 1}
    s = Shell(X, F, t, E, NU, pinned=pinned)
    N = 1.0                                                        # N/mm pushed on both ends
    f = np.zeros((len(X), 6))
    w = np.where((y == 0) | (y == a), 0.5, 1.0) * a / 16
    f[x == 0, 0], f[x == a, 0] = N * w[x == 0], -N * w[x == a]
    b, _ = s.load(node_loads=f)
    factor, shape = s.buckling(s.solve(b))
    D = E * t ** 3 / (12 * (1 - NU ** 2))
    assert factor == pytest.approx(4 * math.pi ** 2 * D / a ** 2, rel=0.01)
    assert shape is not None
    pulled, _ = s.buckling(s.solve(-b))
    assert pulled > 10 * factor                                    # pulling does not buckle it


def test_a_folded_channel_is_as_stiff_as_its_section():
    w, h, L, t, P = 40.0, 12.0, 300.0, 1.0, 20.0
    X, F = grid(L, w + 2 * h, 60, 16)
    c = X[:, 1].copy()
    X[:, 1] = np.clip(c - h, 0, w)
    X[:, 2] = np.maximum(h - c, 0) + np.maximum(c - h - w, 0)
    A, zc = t * (w + 2 * h), t * h * h / (t * (w + 2 * h))
    I = 2 * (t * h ** 3 / 12 + t * h * (h / 2 - zc) ** 2) + w * t ** 3 / 12 + w * t * zc ** 2
    ends = [Rigid(np.flatnonzero(X[:, 0] == q), (q, w / 2, zc), q == 0) for q in (0.0, L)]
    s = Shell(X, F, t, E, NU, ends)
    b, _ = s.load([(1, (0, 0, P), (0, 0, 0))])
    u = s.solve(b)
    G, web = E / (2 * (1 + NU)), 2 * h * t
    want = P * L ** 3 / (3 * E * I) + P * L / (G * web)
    assert (u[ends[1].nodes, 2]).mean() == pytest.approx(want, rel=0.02)
    assert A > 0


def test_a_clamped_round_plate():
    R, t, q = 50.0, 1.0, 0.01
    from scipy.spatial import Delaunay
    pts = [np.zeros((1, 2))]
    for i in range(1, 15):
        a = np.arange(6 * i) * 2 * math.pi / (6 * i)
        pts.append(R * i / 14 * np.column_stack([np.cos(a), np.sin(a)]))
    p = np.vstack(pts)
    F = Delaunay(p).simplices
    X = np.column_stack([p, np.zeros(len(p))])
    s = Shell(X, F, t, E, NU, [Rigid(np.flatnonzero(np.hypot(*p.T) > R - 1e-6), (0, 0, 0), True)])
    b, _ = s.load(acceleration=(0, 0, q / (t * 1.0)), density=1.0)
    u = s.solve(b)
    D = E * t ** 3 / (12 * (1 - NU ** 2))
    assert u[0, 2] == pytest.approx(q * R ** 4 / (64 * D), rel=0.02)
    _, sb = s.resultants(u)
    rim = von_mises(sb)[np.hypot(*X[s.F, :2].transpose(2, 0, 1)) > R - 1e-6].max()
    radial = 6 * q * R * R / 8 / t ** 2
    assert rim == pytest.approx(radial * math.sqrt(1 - NU + NU ** 2), rel=0.05)


def test_a_strip_pressed_on_a_face_peels_off_it():
    """A strip clamped at its left end, a hard face below it as far as x = a, pushed down at its free end: it rests
    on the face's edge alone, as a propped cantilever with an overhang. Pulled up, the face does nothing."""
    L, w, a, P = 80.0, 10.0, 40.0, 0.5
    X, F = grid(L, w, 32, 4)
    x = X[:, 0]
    s = Shell(X, F, 1.0, E, 0.0, [Rigid(np.flatnonzero(x == 0), (0, 0, 0), True), Rigid(np.flatnonzero(x == L), (L, w / 2, 0))])
    face = np.flatnonzero((x > 0) & (x <= a))
    down = np.array([0, 0, -1.0])
    b, f = s.load([(1, P * down, (0, 0, 0))])
    u, g = s.lean(b, f, face, down)
    push = (g - f).reshape(-1, 6)[:, 2]
    # propped cantilever, load P on an overhang c: the prop carries P (1 + 3c / 2a), the clamp's moment is P c / 2
    c, I = L - a, w / 12
    assert push.sum() == pytest.approx(P * (1 + 1.5 * c / a), rel=0.01)
    assert push[x == a].sum() == pytest.approx(push.sum(), rel=0.01)
    assert -u[x == L, 2].mean() == pytest.approx(P * c ** 2 * (4 * c + 3 * a) / (12 * E * I), rel=0.01)
    assert u[face, 2].min() > -1e-6
    b, f = s.load([(1, -P * down, (0, 0, 0))])
    u, g = s.lean(b, f, face, down)
    assert np.allclose(g, f) and np.allclose(u, s.solve(b))
