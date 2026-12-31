"""verify's buckling check (verify._buckling) and the pass rule built on it
(study._margin): a slender column's load factor against Euler, and a part
strong enough but not stable enough fails its safety factor."""
import numpy as np
import pytest

from loadpath.shapes import Box, trimesh_from_manifold
from loadpath.spec import study_from_dict
from loadpath.study import _margin
from loadpath.verify import verify_part

E, A, L = 2000.0, 4.0, 80.0


def _column_model(force, sf=2.0, buckling=True):
    goal = {"safetyFactor": sf, "volumeFraction": 0.5}
    if not buckling:
        goal["buckling"] = False
    s = study_from_dict({
        "designSpace": {"type": "box", "min": [0, 0, 0], "max": [A, A, L]},
        "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [A + 1, A + 1, 0.01]}}],
        "loadCases": [{"name": "press", "loads": [
            {"shape": {"type": "box", "min": [-1, -1, L - 0.01], "max": [A + 1, A + 1, L + 1]},
             "force": [0, 0, -force]}]}],
        "material": {"E": E, "nu": 0.3, "strength": 50, "density": 1.2},
        "goal": goal,
    })
    mesh = trimesh_from_manifold(Box([0, 0, 0], [A, A, L]).to_manifold())
    return s, mesh


def _column(force, sf=2.0, buckling=True):
    s, mesh = _column_model(force, sf, buckling)
    return s, verify_part(s, mesh, max_cells=int(A * A * L / 0.5 ** 3), refine=0)  # 0.5 mm cells: 8 across


def test_column_buckles_at_euler_load():
    # cantilever (fixed base, free top): P = pi^2 E I / (4 L^2) = 16.4 N
    p_euler = np.pi ** 2 * E * (A ** 4 / 12) / (4 * L ** 2)
    s, rep = _column(1.0)
    assert rep["safetyFactor"] > 10            # nowhere near yield: 0.06 MPa
    assert 0.9 < rep["bucklingFactor"] / p_euler < 1.1, rep["buckling"]
    # loaded to 0.8 of its buckling load: strong enough, not stable enough
    s, rep = _column(0.8 * p_euler)
    assert rep["safetyFactor"] > 2.0
    assert _margin(s, rep) < 0.7
    assert any("buckles" in w for w in rep.get("warnings", []))


def test_buckling_false_reports_without_failing():
    p_euler = np.pi ** 2 * E * (A ** 4 / 12) / (4 * L ** 2)
    s, rep = _column(0.8 * p_euler, buckling=False)
    assert rep["bucklingFactor"] < 2.0
    assert _margin(s, rep) >= 1.0


def test_tension_does_not_buckle():
    s, rep = _column(-50.0)
    assert rep.get("bucklingFactor") is None or rep["bucklingFactor"] > 100


def test_only_uniform_axial_pull_skips_the_modes():
    from loadpath.fem import HexMesh
    from loadpath.verify import _uniform_pull

    cells = np.argwhere(np.ones((8, 3, 2), bool))
    for indices in (cells, np.delete(cells, 18, axis=0)):  # intact, then a notch
        mesh = HexMesh(indices, 1., np.zeros(3))
        x = mesh.node_ijk[:, 0]
        held = np.repeat(x >= 7, 3)
        f = np.zeros((mesh.n_nodes, 3))
        f[x <= 1, 0] = -np.bincount(mesh.enode.ravel())[x <= 1]
        assert _uniform_pull(mesh, held, f.ravel()) == (len(indices) == len(cells))
        assert not _uniform_pull(mesh, held, -f.ravel())
        f[0, 1] = 1
        assert not _uniform_pull(mesh, held, f.ravel())
        f[0, 1] = 0
        f[0, 0] *= 2
        assert not _uniform_pull(mesh, held, f.ravel())


def test_tensile_column_skips_eigensolve(monkeypatch):
    from loadpath import nonlinear
    from loadpath.verify import _buckling

    def unexpected(*args, **kwargs):
        raise AssertionError("uniform pull went to the eigensolver")

    monkeypatch.setattr(nonlinear, "linear_buckling", unexpected)

    s, mesh = _column_model(-50.0)
    report = _buckling(s, mesh, mesh.volume, 0.5, None, [None])
    assert report["cases"] == [{"name": "press", "factor": None}]


def _strip(t, turn, length=16.0, b=6.0):
    """A clamped-free strip on 1 mm cells, turned about y: the grid's own load over Euler's, and over what
    _grid_excess takes off."""
    import trimesh

    from loadpath.cutcell import ShareGrid
    from loadpath.nonlinear import linear_buckling
    from loadpath.verify import _grid_excess, _wall_samples

    m = trimesh.creation.box(extents=[t, b, length])
    m.apply_translation([0, 0, length / 2])
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), [0, 1, 0]))
    m.apply_translation([0.13, 0.29, 0.41])
    g = ShareGrid(m, 1.0, 0.3)
    d = np.array([np.sin(np.radians(turn)), 0, np.cos(np.radians(turn))])
    s = (g.mesh.node_xyz - [0.13, 0.29, 0.41]) @ d
    top = np.flatnonzero(s > length - 0.8)
    w = np.zeros(g.mesh.n_nodes)
    np.add.at(w, g.mesh.enode.ravel(), np.repeat(g.fill, 8))
    f = np.zeros((g.mesh.n_nodes, 3))
    f[top] = -w[top, None] / w[top].sum() * d
    r = linear_buckling(g.mesh, 0.3, E, np.repeat(s < 0.3, 3), f.ravel(), n_modes=1, direct_max_dof=10 ** 6,
                        tol=1e-5, cut=g)
    euler = np.pi ** 2 * E * (b * t ** 3 / 12) / (4 * length ** 2)
    grid = r.factors[0] / euler
    return grid, grid / _grid_excess(_wall_samples(m), g.mesh, g, 0.3, r.modes[0])


@pytest.mark.parametrize("t", [0.7, 1.24])
def test_a_wall_square_to_the_grid_keeps_its_thickness(t):
    # whole cells round it to one cell or two: 2.9x and 0.5-4x of Euler's load
    grid, least = _strip(t, 0.0)
    assert 0.9 < least <= grid < 1.12


@pytest.mark.parametrize("t, turn", [(1.0, 20.0), (1.0, 45.0), (2.0, 45.0)])
def test_a_wall_across_the_grid_is_never_read_over_its_load(t, turn):
    grid, least = _strip(t, turn)
    assert grid > 1.1                       # the cells lock: what the correction is for
    assert 0.6 < least < 1.05


def test_whole_cells_take_off_what_they_rounded_a_wall_up_by():
    from loadpath.fem import HexMesh
    from loadpath.verify import _grid_excess, _wall_samples

    m = trimesh_from_manifold(Box([0, 0, 0], [0.8, 10, 10]).to_manifold())
    sub = HexMesh(np.argwhere(np.ones((1, 10, 10), bool)), 1.0, np.zeros(3))
    mode = np.random.default_rng(0).standard_normal(sub.n_dof)
    assert abs(_grid_excess(_wall_samples(m), sub, None, 0.3, mode) - 1.25 ** 3) < 0.02
