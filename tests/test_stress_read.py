"""The tet cross-check's stress reading is the part's, not the mesh's:
stress averaged over the material's length (failure.MATERIAL_LENGTH,
crosscheck._averaged_stress), regions captured to the surface's fidelity,
grids sized from the machine's memory (study._plan_bytes)."""
import dataclasses

import numpy as np
import pytest
import trimesh

from loadpath import crosscheck as cc
from loadpath import study as st
from loadpath.failure import material_length
from loadpath.materials import MATERIALS
from loadpath.spec import study_from_dict


def _block(n=(12, 6, 6), h=1.0):
    """A box of n cubes of edge h, six tetrahedra each: (pts, tets)."""
    ax = [np.arange(k + 1) * h for k in n]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
    idx = np.arange(len(g)).reshape([k + 1 for k in n])
    c = [idx[i:i + n[0], j:j + n[1], k:k + n[2]].ravel() for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    # corners c[4i + 2j + k]; six tets round the 0-7 diagonal
    paths = [(0, 4, 6, 7), (0, 6, 2, 7), (0, 2, 3, 7), (0, 3, 1, 7), (0, 1, 5, 7), (0, 5, 4, 7)]
    tets = np.concatenate([np.stack([c[a] for a in p], axis=1) for p in paths])
    x = g[tets]
    neg = np.linalg.det(x[:, 1:] - x[:, :1]) < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    return g, tets


_BEAM = {"designSpace": [{"type": "box", "min": [0, 0, 0], "max": [120, 40, 40]}],
         "material": "pa12", "maxElements": 40_000,
         "supports": [{"shape": {"type": "box", "min": [0, 0, 0], "max": [2, 40, 40]}}],
         "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [118, 0, 0], "max": [120, 40, 40]},
                                                 "force": [0, 0, -100]}]}],
         "goal": {"safetyFactor": 2, "method": "constrained"}}


def test_material_lengths_are_sourced():
    r, source, quality = material_length(MATERIALS["pa12"])
    assert r == 0.86 and "Avanzini" in source and quality.startswith("measured")
    # the glass-filled grade is its family's; metals and brittle resins read at the mesh's resolution
    assert material_length(MATERIALS["pa12-gf"])[0] == 0.86
    assert material_length(MATERIALS["ti64"])[0] == 0.0
    assert material_length(MATERIALS["resin"])[0] == 0.0
    study = study_from_dict({**_BEAM, "minMember": 3})
    assert cc.stress_radius(study, 1.5)[0] == 0.86
    # a coarse mesh cannot resolve less than half an element
    r, why = cc.stress_radius(study, 3.0)
    assert r == 1.5 and why["of"] == "mesh" and why["materialLength"] == 0.86


def test_radius_is_capped_by_the_thinnest_member():
    """Averaging over more than 4/9 of a bending member's thickness would
    credit it more than a rectangular section's plastic reserve (1.5)."""
    pa12 = MATERIALS["pa12"]
    r, why = cc.reading_radius(pa12, 0.5, thinnest=1.0)
    assert r == pytest.approx(4.0 / 9.0) and why["of"] == "section" and why["thinnestMember"] == 1.0
    assert 1.0 / (1.0 - 0.75 * r / 1.0) == pytest.approx(1.5)
    # thick members read at the material's length; the mesh's floor still holds
    assert cc.reading_radius(pa12, 0.5, thinnest=3.0)[0] == 0.86
    r, why = cc.reading_radius(pa12, 1.5, thinnest=1.0)
    assert r == 0.75 and why["of"] == "mesh"
    # a study's thinnest member is its minMember
    assert cc.stress_radius(study_from_dict({**_BEAM, "minMember": 1.8}), 0.5)[0] == pytest.approx(0.8)

def test_average_of_uniform_and_bending_fields():
    E, nu, k = 2000.0, 0.3, 2.0
    pts, tets = _block()
    nodes, conn, _edges = cc._p2_mesh(pts, tets)
    x, y, z = (nodes - nodes.mean(axis=0)).T
    # uniform pull along x, and pure bending (sigma_xx = k z): both exact on quadratic elements
    pull = np.stack([x / E, -nu * y / E, -nu * z / E], axis=1) * 10.0
    bend = np.stack([k * x * z / E, -nu * k * y * z / E, -k * (x * x + nu * (z * z - y * y)) / (2 * E)], axis=1)
    r = 1.2
    s_pull, s_bend = cc._averaged_stress(nodes, conn, [pull, bend], E, nu, len(pts), r)
    assert np.allclose(s_pull[:, 0], 10.0, rtol=1e-9) and np.abs(s_pull[:, 1:]).max() < 1e-8
    zc = pts[:, 2] - nodes[:, 2].mean()
    mid = (np.abs(pts[:, 0] - 6) < 3) & (np.abs(pts[:, 1] - 3) < 1.5)
    deep = mid & (np.abs(zc) < 1.5)
    # inside, the ball is whole and a linear field averages to its centre's value
    assert np.allclose(s_bend[deep, 0], k * zc[deep], atol=0.05 * k)
    # at the surface the ball is a hemisphere, whose centroid is 3/8 r deep:
    # the support a bending member has over a pulled one
    top = mid & (zc > 2.99)
    want = k * (3.0 - 3.0 / 8.0 * r)
    assert np.allclose(s_bend[top, 0], want, rtol=0.04), (s_bend[top, 0], want)


def test_region_capture_follows_the_surface_not_the_mesh():
    from loadpath.shapes import Box

    pts = np.array([[0.0, 0, 0], [0.25, 0, 0], [0.8, 0, 0], [3.0, 0, 0]])
    among = np.arange(4)
    shape = Box((-1, -1, -1), (0, 1, 1))
    assert list(cc._region_nodes(None, shape, pts, 0.3, among)) == [0, 1]
    # a region drawn a little off the surface still finds it (as it did at 0.6 elements)
    assert list(cc._region_nodes(None, shape, pts[2:], 0.3, np.arange(2))) == [0]
    assert len(cc._region_nodes(None, shape, pts[3:], 0.3, np.arange(1))) == 0


def test_a_hole_holds_where_a_boss_is_drawn_on_both_checks():
    """A screw hole whose head clearance runs on past the drawn boss: the
    tet check holds the boss alone, as the grid does. It clamped the
    clearance too, and read a robot forearm twice as strong."""
    from loadpath.verify import verify_part

    d = {"name": "arm", "material": "petg", "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [50, 14, 14]}],
         "preserve": [{"id": "boss", "shape": {"type": "cylinder", "p0": [7, 7, 0], "p1": [7, 7, 4], "r": 5}},
                      {"id": "tip", "shape": {"type": "box", "min": [46, 0, 0], "max": [50, 14, 14]}}],
         "keepOut": [{"id": "hole", "shape": {"type": "cylinder", "p0": [7, 7, -1], "p1": [7, 7, 15], "r": 2.5}}],
         "supports": [{"region": "hole"}], "loadCases": [{"name": "up", "loads": [{"region": "tip", "force": [0, 0, 20]}]}],
         "goal": {"safetyFactor": 2}}
    s = study_from_dict(d)
    part = trimesh.creation.box(bounds=[[0, 0, 0], [50, 14, 14]]).difference(
        trimesh.creation.cylinder(radius=2.5, segment=[[7, 7, -1], [7, 7, 15]], sections=48))
    pts, tets = cc._tet_mesh(part, 2.0)
    tol, surf = cc._capture_tolerance(part, 2.0), cc._boundary_nodes(tets)
    hole = s.keep_out[0].shape
    held = pts[cc._region_nodes(s, hole, pts, tol, surf)]
    assert len(held) and held[:, 2].max() <= 4 + tol
    # a body seated in the hole presses all of it (supports[].push "normal")
    assert pts[cc._region_nodes(s, hole, pts, tol, surf, drawn_bears=False)][:, 2].max() > 12
    tet, vox = cc.crosscheck(s, part, size=2.0), verify_part(s, part, max_cells=20_000, refine=0)
    # 12.5 and 13.3 (converged 11.9 and 11.4); clamped through, the tets read 25. Not the deflection: the grid
    # holds nodes up to a cell off the hole, 0.25-0.27 mm here against the tets' 0.34.
    assert abs(tet["cases"][0]["safetyFactor"] / vox["cases"][0]["safetyFactor"] - 1) < 0.15


def test_the_scorer_still_reads_a_failure_right_beside_a_bolt(monkeypatch):
    """The benchmark scorer leaves out stress within contact_band of a held bolt. A strip necked to 4 x 4 mm 0.5 mm
    from its bolt hole, all of the neck inside that band, still reads its net section: 18.75 MPa by hand."""
    from loadpath.evals import briefs
    from loadpath.materials import MATERIALS
    from loadpath.study import contact_band
    from loadpath.verify import STRESS_ALLOWANCE

    s = study_from_dict({
        "name": "neck", "material": "pa12", "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [40, 14, 4]}],
        "preserve": [{"id": "tip", "shape": {"type": "box", "min": [36, 0, 0], "max": [40, 14, 4]}}],
        "keepOut": [{"id": "hole", "shape": {"type": "cylinder", "p0": [7, 7, -1], "p1": [7, 7, 5], "r": 2.5}}],
        "supports": [{"region": "hole"}], "loadCases": [{"name": "pull", "loads": [{"region": "tip", "force": [300, 0, 0]}]}],
        "goal": {"safetyFactor": 2}})
    assert contact_band(s, 0.0) >= 1.5          # the neck ends 1.5 mm from the hole
    part = trimesh.creation.box(bounds=[[0, 0, 0], [40, 14, 4]]).difference(
        trimesh.creation.cylinder(radius=2.5, segment=[[7, 7, -1], [7, 7, 5]], sections=48))
    for y0, y1 in ((-1, 5), (9, 15)):
        part = part.difference(trimesh.creation.box(bounds=[[10, y0, -1], [11, y1, 5]]))
    monkeypatch.setattr(briefs, "gold_study", lambda brief: s)
    monkeypatch.setattr(trimesh, "load", lambda *a, **k: part)
    row = briefs.score({"id": "neck", "pass": {"safetyFactor": 2.0}}, __file__, max_cells=30_000)
    by_hand = MATERIALS["pa12"].strength / (300 / 16 * STRESS_ALLOWANCE)
    assert 0.8 * by_hand < row["safetyFactor"] < 1.05 * by_hand, (row, by_hand)


def test_grids_are_sized_from_the_machine_not_from_free_memory(monkeypatch):
    monkeypatch.setattr(st, "_machine_bytes", lambda: 16e9)
    monkeypatch.setattr(st, "_own_bytes", lambda: 0.0)
    monkeypatch.delenv("LOADPATH_TET_MEMORY", raising=False)
    seen = []
    for free in (15e9, 13e9, 11e9):
        monkeypatch.setattr(st, "_available_bytes", lambda free=free: free)
        # a solve that needs 5 GB fits in all three: the plan does not move
        seen.append((st._plan_bytes(lambda b: 5e9), cc.fit_size(180_000.0, 1.5), cc.fit_size(2_000_000.0, 1.5),
                     st._confirm_cells()))
    assert seen[0] == seen[1] == seen[2], seen
    assert seen[0][0] == st._PLAN_SHARE * 16e9
    assert seen[0][3] == st._CONFIRM_CELLS
    # only when the memory really there cannot hold the plan's grid does it shrink
    monkeypatch.setattr(st, "_available_bytes", lambda: 3e9)
    assert st._plan_bytes(lambda b: 5e9) == st._PLAN_SHARE * 3e9


def test_constrained_grid_is_the_same_whatever_is_free(monkeypatch):
    study = study_from_dict(_BEAM)
    monkeypatch.setattr(st, "_machine_bytes", lambda: 20e9)
    monkeypatch.setattr(st, "_own_bytes", lambda: 0.0)
    fits = []
    for free in (19.5e9, 18e9, 17e9):
        monkeypatch.setattr(st, "_available_bytes", lambda free=free: free)
        fits.append(st._constrained_fit(study))
    assert fits[0] is not None and "pitch" in fits[0], fits
    assert fits[0] == fits[1] == fits[2], fits
    # and a study that names its pitch is left alone
    assert st._constrained_fit(dataclasses.replace(study, pitch=2.0)) is None


def test_peak_at_a_sharp_corner_does_not_move_with_the_mesh():
    """An L bracket with a sharp inside corner, meshed at two sizes that
    both resolve the averaging radius: the nodal peak there grows as the
    mesh is refined (the stress is unbounded at the corner); the stress
    averaged over the material's length is the same on both, to the scatter
    the mesher itself brings. fTetWild returns a different mesh of the same
    surface on every call (crosscheck._tetwild), so each reading is one
    draw: over ten uncached meshes each, 16.4 to 17.2 MPa at 1.2 mm and
    15.4 to 16.9 MPa at 0.9 mm, the widest pair 12% apart. (A 10% bound
    failed about one run in eight.) Elements twice the radius under-read a
    corner this sharp: 14.7 to 15.0 MPa at 1.7 mm.)"""
    m3d = pytest.importorskip("manifold3d")
    from loadpath.shapes import trimesh_from_manifold

    if cc.mesher_missing():
        pytest.skip("no tetrahedral mesher")
    body = m3d.Manifold.cube((40, 10, 10)) + m3d.Manifold.cube((10, 10, 40))
    mesh = trimesh_from_manifold(body)
    study = study_from_dict({
        "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [40, 10, 40]}], "material": "pa12", "minMember": 4,
        "supports": [{"shape": {"type": "box", "min": [0, 0, 39], "max": [10, 10, 40]}}],
        "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [39, 0, 0], "max": [40, 10, 10]},
                                                "force": [0, 0, -60]}]}]})
    peaks, sizes = [], (1.2, 0.9)
    for size in sizes:
        r = cc.crosscheck(study, mesh, size=size, contact_band=6.0)
        assert r["stressRadius"] == 0.86
        c = r["cases"][0]
        # the corner governs
        assert np.linalg.norm(np.asarray(c["peakAt"])[[0, 2]] - [10, 10]) < 2.0, c["peakAt"]
        peaks.append(c["peakStress"])
    assert abs(peaks[0] - peaks[1]) < 0.15 * peaks[1], peaks


def _grid(n=(10, 6, 6), h=1.0):
    """A block of n voxels of edge h: (node_xyz, enode) in fem's corner order."""
    from loadpath.fem import CORNERS

    dims = np.array(n) + 1
    ijk = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), axis=-1).reshape(-1, 3)
    node = lambda p: (p[:, 0] * dims[1] + p[:, 1]) * dims[2] + p[:, 2]
    enode = np.stack([node(ijk + c.astype(int)) for c in CORNERS], axis=1)
    xyz = np.stack(np.meshgrid(*[np.arange(k) * h for k in dims], indexing="ij"), axis=-1).reshape(-1, 3)
    return xyz, enode


def test_voxel_reading_is_the_same_average():
    # The search's voxel check reads stress averaged over the material's
    # length, as the tetrahedra do: a uniform field is unchanged, a linear
    # one is unchanged away from the surface, and a spike at one node (what
    # a stair-stepped corner gives) is spread over the ball.
    from loadpath.verify import _MaterialAverage

    xyz, enode = _grid()
    avg = _MaterialAverage(xyz, enode, None, 1.0, 1.6)
    sig = np.tile([3.0, 0, 0, 0, 0, 0], (len(xyz), 1))
    assert np.allclose(avg(sig), sig)
    lin = np.zeros((len(xyz), 6)); lin[:, 0] = xyz[:, 0]
    inner = np.all((xyz > 1.9) & (xyz < np.array([10, 6, 6]) - 1.9), axis=1)
    assert inner.any() and np.allclose(avg(lin)[inner, 0], xyz[inner, 0], atol=1e-9)
    spike = np.zeros((len(xyz), 6)); k = int(np.nonzero(inner)[0][0]); spike[k, 0] = 1.0
    out = avg(spike)[:, 0]
    assert 0 < out.max() < 0.2 and out[k] == out.max()
    # material the ball does not hold is not averaged in: an empty cell's
    # stress does not reach its neighbours
    fill = np.ones(len(enode)); fill[0] = 0.0
    hot = np.zeros((len(xyz), 6)); hot[enode[0], 0] = 100.0
    cut = _MaterialAverage(xyz, enode, fill, 1.0, 1.6)(hot)
    assert cut[:, 0].sum() < avg(hot)[:, 0].sum()
    # a grid much finer than the ball samples it by blocks of cells: the
    # same average, and an operator that still fits (0.9 thousand entries a
    # node otherwise)
    xyz, enode = _grid((40, 20, 20), 0.15)
    fine = _MaterialAverage(xyz, enode, None, 0.15, 0.86)
    assert (fine.ball.nnz + fine.interp.nnz) / len(xyz) < 150
    quad = np.zeros((len(xyz), 6)); quad[:, 0] = (xyz[:, 1] - 1.5) ** 2
    inner = np.all((xyz > 1.0) & (xyz < np.array([6, 3, 3]) - 1.0), axis=1)
    # a ball of radius r reads a quadratic r^2 / 5 above its centre value
    assert np.allclose(fine(quad)[inner, 0], quad[inner, 0] + 0.86 ** 2 / 5, atol=0.03)


def test_one_contact_band_for_every_check():
    # voxel and tetrahedral checks leave out the same material round a
    # support, or their peaks are not peaks of the same part
    from loadpath.domain import build_domain

    s = study_from_dict(_BEAM)
    d = build_domain(s)
    band = st.contact_band(s, d)
    assert band == max(2.0 * cc.element_size(s), 1.5 * d.pitch)
    assert band >= d.pitch


def test_the_band_stays_when_the_elements_shrink():
    # (it was two elements: a turret's safety factor read 2.66 at 1.5 mm and 2.18 at 1.2 on the band's move alone)
    s = study_from_dict(_BEAM)
    m = trimesh.creation.box(bounds=[[0, 0, 0], [120, 20, 12]])
    assert len({cc.crosscheck(s, m, size=h)["contactBand"] for h in (4.0, 3.0)}) == 1


# ---- the constrained method holds the checks' reading (constrained._Averaged)

_LUG = {"name": "lug", "designSpace": {"type": "box", "min": [0, -15, -4], "max": [60, 15, 4]},
        "preserve": [{"id": "eye", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z",
                                             "length": 8, "r": 9}}],
        "keepOut": [{"id": "pin", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z",
                                            "length": 12, "r": 4}}],
        "supports": [{"shape": {"type": "box", "min": [-1, -16, -5], "max": [0.01, 16, 5]}}],
        "loadCases": [{"name": "pull", "loads": [{"region": "pin", "force": [0, -80, 0]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.35}, "resolution": {"pitch": 2.0}}


def _first_step(monkeypatch, x0, limits):
    """The stress constraint and its gradient (free variables) on design x0,
    with the normalization held at 1 so the aggregate is smooth in x."""
    from loadpath import constrained as co
    from loadpath.domain import build_domain
    from loadpath.simp import SimpOptions, filter_radius

    got = {}

    class Capture:
        def __init__(self, n, m, **kw):
            self.move = 0.1

        def tighten(self, f):
            pass

        def update(self, x, f0, df0, cons, grads):
            got["c"], got["g"] = cons, grads
            return x

    monkeypatch.setattr(co, "MMA", Capture)
    monkeypatch.setattr(co, "_normalize", lambda prev, smax, pm, it: 1.0)
    # (symmetry off: the gradient handed to the optimizer is otherwise the mirrored average)
    s = study_from_dict(dict(_LUG, symmetry=False))
    d = build_domain(s)
    o = SimpOptions(volume_fraction=0.4, filter_radius=filter_radius(d, None), max_iterations=1, x0=x0, beta_start=2.0)
    co.optimize_constrained(d, s.material.nu, o, limits)
    return d, got["c"][0], got["g"][0]


@pytest.mark.parametrize("radius", [1.0, 4.0])
def test_averaged_stress_limit_gradient_matches_finite_differences(monkeypatch, radius):
    # von Mises and the layer bond, both read from the averaged tensor, with
    # the averaging weights and the node's density depending on the design
    from loadpath.constrained import Limits
    from loadpath.domain import build_domain

    n = build_domain(study_from_dict(_LUG)).mesh.n_elem
    rng = np.random.default_rng(0)
    x0 = np.clip(0.5 + 0.3 * rng.standard_normal(n), 0.05, 0.95)
    bond = (0.5, np.array([1.0, 0.3, 0.0]) / np.linalg.norm([1.0, 0.3, 0.0]), 1.7)
    lim = Limits(20.0, None, 1700.0, bond=bond, contact_band=3.0, radius=radius)
    d, c0, g0 = _first_step(monkeypatch, x0, lim)
    free = np.flatnonzero(~d.preserve)
    for j in np.argsort(-np.abs(g0))[:3]:
        i, h = free[j], 1e-5
        xp, xm = x0.copy(), x0.copy()
        xp[i] += h
        xm[i] -= h
        fd = (_first_step(monkeypatch, xp, lim)[1] - _first_step(monkeypatch, xm, lim)[1]) / (2 * h)
        assert abs(fd - g0[j]) <= 1e-4 * abs(g0[j]) + 1e-9, (i, fd, g0[j])


def test_averaged_reading_is_the_bars_stress():
    # A bar pulled along its length reads P/A away from its ends: the
    # averaged reading is the stress itself, not a scaled stand-in for it.
    from loadpath.constrained import Limits, optimize_constrained
    from loadpath.domain import build_domain
    from loadpath.simp import SimpOptions, filter_radius

    spec = {"designSpace": {"type": "box", "min": [0, 0, 0], "max": [60, 10, 10]},
            "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.01, 11, 11]}}],
            "loadCases": [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [59.9, -1, -1],
                                                               "max": [61, 11, 11]}, "force": [500, 0, 0]}]}],
            "material": "pa12", "goal": {"volumeFraction": 0.9}, "resolution": {"pitch": 1.0}}
    s = study_from_dict(spec)
    d = build_domain(s)
    o = SimpOptions(volume_fraction=1.0, filter_radius=filter_radius(d, None), max_iterations=1,
                    x0=np.ones(d.mesh.n_elem), beta_start=64.0)
    rec = optimize_constrained(d, 0.0, o, Limits(1.0, None, s.material.E, contact_band=15.0,
                                                 radius=0.86)).history[-1]
    assert abs(rec["stress.pull"] - 5.0) < 0.05 * 5.0, rec["stress.pull"]


def test_ball_pairs_are_cKDTrees_pairs():
    """stressops.ball_pairs finds the pairs cKDTree.sparse_distance_matrix
    finds, ties at exactly the radius included (lattices at radii their
    spacing divides), so the material-length average is the same to the bit."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree

    from loadpath.stressops import available, ball_pairs

    if not available():
        pytest.skip("numba kernels off")
    rng = np.random.default_rng(3)
    sets = [(np.argwhere(np.ones((9, 9, 9))) * s + 0.1, np.argwhere(np.ones((11, 11, 11))) * 0.5 * s - 0.2, r)
            for s in (0.1, 0.3, 1.0) for r in (1.0, 2.0, np.sqrt(2.0), 0.9, 0.7)]
    sets.append((rng.random((500, 3)) * 5, rng.random((3000, 3)) * 5, 0.86))
    for p, x, r in sets:
        pr = cKDTree(p).sparse_distance_matrix(cKDTree(x), r, output_type="coo_matrix")
        want = sp.csr_matrix((np.ones(pr.nnz), (pr.row, pr.col)), shape=(len(p), len(x)))
        ptr, col = ball_pairs(p, x, r)
        assert np.array_equal(ptr, want.indptr) and np.array_equal(col, want.indices)


def test_material_average_same_bits_either_path(monkeypatch):
    """_MaterialAverage built through the compiled pair search and the
    direct CSR is the operator the cKDTree / coo path built."""
    from loadpath.fem import HexMesh
    from loadpath.stressops import available
    from loadpath.verify import _MaterialAverage

    if not available():
        pytest.skip("numba kernels off")
    rng = np.random.default_rng(5)
    solid = rng.random((14, 10, 8)) < 0.7
    hm = HexMesh(np.argwhere(solid), 0.8, np.zeros(3))
    fill = np.where(rng.random(hm.n_elem) < 0.3, rng.random(hm.n_elem), 1.0)
    sig = rng.standard_normal((hm.n_nodes, 6))
    for radius in (0.86, 2.0, 4.0):          # the 8-sample, centre and block samplings
        a = _MaterialAverage(hm.node_xyz, hm.enode, fill, 0.8, radius)
        monkeypatch.setenv("LOADPATH_STRESSOPS", "numpy")
        b = _MaterialAverage(hm.node_xyz, hm.enode, fill, 0.8, radius)
        monkeypatch.delenv("LOADPATH_STRESSOPS")
        assert np.array_equal(a(sig), b(sig))
        assert np.array_equal(a.lone, b.lone)


@pytest.mark.parametrize("share", [0.15, 0.5, 0.9, 1.0])
def test_a_grid_point_outside_the_part_is_read_at_its_surface(share):
    """Bending stress read at the top of a slab whose face falls `share` of the way through a cell: the average over
    half a ball at the face, 3/8 of its radius under the extreme fibre, wherever the grid falls. Read at the node
    above the face it read up to 7% more here, and followed the grid."""
    from loadpath.fem import HexMesh
    from loadpath.verify import _MaterialAverage

    h, r, n = 0.4, 0.86, (16, 16, 8)
    top = (n[2] - 1 + share) * h
    hm = HexMesh(np.argwhere(np.ones(n, bool)), h, np.zeros(3))
    fill = np.where(hm.elem_ijk[:, 2] == n[2] - 1, share, 1.0)
    slab = trimesh.creation.box(bounds=[[0, 0, 0], [n[0] * h, n[1] * h, top]])
    sig = np.zeros((hm.n_nodes, 6))
    sig[:, 0] = hm.node_xyz[:, 2]                               # MPa = mm of height
    got = _MaterialAverage(hm.node_xyz, hm.enode, fill, h, r, mesh=slab)(sig)[:, 0]
    mid = np.all(np.abs(hm.node_xyz[:, :2] - 8 * h) < h, axis=1)
    assert got[mid].max() == pytest.approx(top - 3 / 8 * r, abs=0.1)
