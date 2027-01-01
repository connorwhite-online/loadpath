# ci-group: analysis
"""The wall model against plate theory: thin walls that lie anywhere in cells larger than they are."""
import numpy as np
import pytest

pytest.importorskip("numba")
from loadpath.wallfem import WallModel  # noqa: E402

E = 1900.0


def _slab(L, W, t, off, h, sub=5, nu=0.0):
    n = (int(round(L / h)), int(round(W / h)), int(np.ceil((t + off) / h + 0.5)))
    act = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    m = WallModel((0, 0, 0), h, act, E, nu, sub)
    P, w = m.points(), h / sub
    z = P[..., 2] - off - t / 2
    phi = np.clip(0.5 - (np.abs(z) - t / 2) / w, 0, 1)
    offset = np.zeros(P.shape)
    offset[..., 2] = -np.sign(z) * (1 - phi) * w / 2 * (phi > 0)
    return m, P, phi, offset, w


@pytest.mark.parametrize("t,off", [(1.2, 0.3), (1.2, 1.1), (1.2, 1.45), (0.8, 0.7)])
def test_cantilever_strip_bends_as_a_beam(t, off):
    L, W, h = 32.0, 8.0, 1.6
    m, P, phi, offset, w = _slab(L, W, t, off, h)
    hold = m.hold(phi * (P[..., 0] < w), 1e7)
    F = m.load(phi * (P[..., 0] > L - w), (0, 0, -1.0))
    u, _ = m.solve(phi, F[:, None], hold, offset)
    end = (np.abs(m.nodes[:, 0] - L) < 1e-6) & (np.abs(m.nodes[:, 2] - off - t / 2) <= h / 2 + 1e-9)
    tip = -u.reshape(-1, 3)[end, 2].mean()
    # `hold` ties whole cells: the strip is clamped over the first one, and loaded half a sub-cell short of its end
    free, a = L - h, L - h - w / 2
    assert tip == pytest.approx(a ** 2 * (3 * free - a) / (6 * E * W * t ** 3 / 12), rel=0.1)


def test_clamped_square_plate_under_pressure():
    """Centre deflection 0.00126 p a^4 / D (Timoshenko & Woinowsky-Krieger, table 35)."""
    a, t, h, nu = 40.0, 1.2, 2.0, 0.3
    m, P, phi, offset, w = _slab(a, a, t, 0.5, h, nu=nu)
    edge = (P[..., 0] < w) | (P[..., 0] > a - w) | (P[..., 1] < w) | (P[..., 1] > a - w)
    hold = m.hold(phi * edge, 1e7)
    F = m.load(phi, (0, 0, -1.0))
    u, _ = m.solve(phi, F[:, None], hold, offset)
    mid = np.all(np.abs(m.nodes[:, :2] - a / 2) < 1e-6, 1)
    D = E * t ** 3 / (12 * (1 - nu ** 2))
    b = a - 2 * h                                                  # clamped over the edge cells
    assert -u.reshape(-1, 3)[mid, 2].mean() == pytest.approx(0.00126 * (1 / a ** 2) * b ** 4 / D, rel=0.1)


def test_energy_adds_up_to_the_work_done():
    """On a wall that fills its sub-cells; cut ones are read whole, which is what a gradient by their share wants."""
    m, P, phi, offset, w = _slab(16.0, 6.4, 1.28, 0.32, 1.6)
    hold = m.hold(phi * (P[..., 0] < w), 1e7)
    F = m.load(phi * (P[..., 0] > 16.0 - w), (0, 0, -1.0))
    u, _ = m.solve(phi, F[:, None], hold, offset)
    e = m.energy(u[:, 0], u[:, :1])[0]
    spring = float((hold * u[:, 0] ** 2).sum())
    assert float((e * phi).sum()) + spring == pytest.approx(float(F @ u[:, 0]), rel=0.03)


def test_superlu_keeps_to_the_diagonal_on_a_wall():
    """Springs of 1e7 in a wall of cut cells made SuperLU swap rows, and the swaps undid its ordering."""
    import scipy.sparse as sp
    from loadpath.wallfem import _LU

    h = 1.6
    m, P, phi, offset, w = _slab(24.0, 24.0, 1.2, 0.3, h)
    k = m.matrix(phi, offset) + sp.diags(m.hold(phi * (P[..., 0] < w), 1e7), format="csr")
    F = m.load(phi * (P[..., 0] > 24.0 - w), (0, 0, -1.0))[:, None]
    fac = _LU(k)
    assert np.abs((k + sp.triu(k, 1).T) @ fac.solve(F) - F).max() < 1e-7
    assert np.array_equal(fac._lu.perm_r, fac._lu.perm_c)
