# ci-group: solvers
"""cutops' compiled kernels against the numpy paths they stand in for."""
import numpy as np
import pytest
import trimesh

from loadpath import cutcell, cutops, nonlinear
from loadpath.fem import Layered

if not cutops.available():
    pytest.skip("numba off", allow_module_level=True)


def _part():
    """A ball and a bar turned off the grid's axes, sharing no face; faces square to z and to nothing."""
    bar = trimesh.creation.box(extents=(14.0, 1.3, 2.1))
    bar.apply_transform(trimesh.transformations.rotation_matrix(0.4, (0.3, 1.0, 0.7)))
    ball = trimesh.creation.icosphere(subdivisions=3, radius=2.5)
    ball.apply_translation((0.0, 6.0, 0.0))
    return trimesh.util.concatenate([bar, ball, trimesh.creation.box(extents=(4, 4, 4), transform=np.eye(4) + np.array(
        [[0, 0, 0, 0], [0, 0, 0, -6], [0, 0, 0, 0], [0, 0, 0, 0]]))])


def test_columns_and_shares_are_the_numpy_paths_to_the_bit(monkeypatch):
    m = _part()
    lo = m.bounds[0] - 0.2
    dims = np.ceil((m.bounds[1] + 0.2 - lo) / 0.25).astype(int)
    # (a column grid through the box's corners as well: shared edges, counted twice and merged)
    for ox, oy in ((lo[0], lo[1]), (-2.0, -8.0)):
        got = cutcell._spans(m, 0.25, ox, oy, dims)
        share = cutcell.subcell_shares(m, 0.25, (ox, oy, lo[2]), dims)
        monkeypatch.setenv("LOADPATH_CUTOPS", "numpy")
        want = cutcell._spans(m, 0.25, ox, oy, dims)
        share_np = cutcell.subcell_shares(m, 0.25, (ox, oy, lo[2]), dims)
        monkeypatch.delenv("LOADPATH_CUTOPS")
        assert len(want[0]) > 100
        assert all(np.array_equal(a, b) for a, b in zip(got, want))
        assert np.array_equal(share, share_np)


@pytest.mark.parametrize("nu", [0.35, Layered(0.35, 0.6, 0.7)])
def test_geometric_stiffness_is_the_numpy_paths(monkeypatch, nu):
    from loadpath.fem import Stiffness

    g = cutcell.ShareGrid(_part(), 1.1, nu)
    assert g.cut.sum() > 50
    stiff = Stiffness(g.mesh, nu, np.zeros(g.mesh.n_dof, bool), element="im")
    rng = np.random.default_rng(0)
    u, mod = rng.standard_normal(g.mesh.n_dof), rng.uniform(1.0, 3.0, g.mesh.n_elem)
    a = nonlinear._geometric(stiff, u, mod, nu, g)
    monkeypatch.setenv("LOADPATH_CUTOPS", "numpy")
    b = nonlinear._geometric(stiff, u, mod, nu, g)
    assert abs(a - b).max() < 1e-12 * abs(b).max()


def test_cells_cut_alike_are_done_once_and_read_the_same():
    rule = cutcell.SubcellRule(0.35)
    rng = np.random.default_rng(1)
    ind = rng.random((40, len(rule.vol))) < rng.uniform(0.2, 0.9, 40)[:, None]
    ind = np.concatenate([ind, ind[::-1], ind[:7]])
    for got, want in zip(rule.matrices(ind), zip(*(rule._matrices(i[None]) for i in ind))):
        want = np.concatenate(want)
        assert np.abs(got - want).max() <= 1e-13 * np.abs(want).max()


def test_section_points_are_the_numpy_paths(monkeypatch):
    from loadpath.handcalc import MeshSection, _basis

    a, u, v = _basis((0.2, 1.0, 0.1))
    test = MeshSection(_part()).plane((0.0, 0.3, 0.0), a, u, v)
    g = np.linspace(-9.0, 9.0, 90)
    pts = np.array([0.0, 0.3, 0.0]) + np.repeat(g, 90)[:, None] * u + np.tile(g, 90)[:, None] * v
    got = test(pts)
    monkeypatch.setenv("LOADPATH_CUTOPS", "numpy")
    assert 50 < got.sum() < 8000 and np.array_equal(got, test(pts))
