"""
Tests for the matrix-free multigrid solver (loadpath/mg.py) and the large-grid
SIMP path it backs: it must give the assembled solver's answer, on grids
small enough to assemble.

Run: `python3 tests/test_mg.py`.
"""
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy.sparse as sp
from scipy import ndimage

from loadpath.fem import HexMesh, Layered, Solver, Stiffness
from loadpath.mg import GridElasticity, prolong, restrict

try:
    import torch  # noqa: F401
    DEVICES = ("cpu", "torch")
except ImportError:
    DEVICES = ("cpu",)


def _bar(nx, ny, nz, pitch=0.7, hole=True, seed=0, void=True):
    ijk = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3)
    if hole:
        c = np.array([nx / 2, ny / 2])
        ijk = ijk[np.linalg.norm(ijk[:, :2] + 0.5 - c, axis=1) > ny / 4]
    mesh = HexMesh(ijk, pitch, np.zeros(3))
    fixed = np.zeros(mesh.n_dof, bool)
    root = np.nonzero(mesh.node_ijk[:, 0] == 0)[0]
    for i in range(3):
        fixed[3 * root + i] = True
    f = np.zeros(mesh.n_dof)
    tip = np.nonzero(mesh.node_ijk[:, 0] == nx)[0]
    f[3 * tip + 2] = -1.0 / len(tip)
    rng = np.random.default_rng(seed)
    g = ndimage.gaussian_filter(rng.random((nx, ny, nz)), 1.5)[tuple(ijk.T)]
    x = np.where(g > np.quantile(g, 0.4), 1.0, 1e-3) if void else np.ones(len(ijk))
    return mesh, fixed, f, 1e-6 + x ** 3


def _reference(mesh, nu, fixed, e, f, springs=None):
    k = Stiffness(mesh, nu, fixed).assemble(e)
    if springs is not None:
        k = (k + springs).tocsr()
    return Solver(mesh, rtol=1e-11, maxiter=5000).solve(k, f)


def test_padded_blocks_fill_every_node_block_and_change_no_entry():
    from loadpath.mgops import _padded_blocks

    nn = 12
    a = sp.random(3 * nn, 3 * nn, 0.06, "csr", random_state=0)
    a[4] = 0                                           # an empty row; its node's others keep the block
    a.eliminate_zeros()
    b = _padded_blocks(a)
    c = a.tocoo()
    block = np.zeros((nn, nn), bool)
    block[c.row % nn, c.col % nn] = True
    full = np.tile(block, (3, 3))
    assert np.array_equal(b.toarray(), a.toarray())
    assert np.array_equal(b.indptr, np.r_[0, np.cumsum(full.sum(1))]) and np.array_equal(b.indices, np.nonzero(full)[1])


def test_transfers_are_adjoint():
    rng = np.random.default_rng(1)
    c = rng.random((3, 4, 5, 6))
    f = rng.random((3, 7, 9, 11))
    assert abs(np.vdot(prolong(c), f) - np.vdot(c, restrict(f))) < 1e-10
    # trilinear: a linear field prolongs exactly
    x = np.arange(4.0)[None, :, None, None] * np.ones((3, 4, 5, 6))
    assert np.allclose(prolong(x)[0, :, 0, 0], np.arange(7) / 2.0)


def test_matches_assembled_solver():
    for dims, cc in [((16, 9, 9), 200), ((24, 12, 12), 50), ((21, 11, 13), 300)]:
        mesh, fixed, f, e = _bar(*dims)
        ref = _reference(mesh, 0.3, fixed, e, f)
        g = GridElasticity(mesh, 0.3, fixed, rtol=1e-9, coarse_cells=cc, maxiter=3000, device="cpu")
        g.set_moduli(e)
        assert len(g.levels) >= 2, len(g.levels)
        u = g.solve_many([f])[0]
        err = np.linalg.norm(u - ref) / np.linalg.norm(ref)
        assert err < 1e-6, (dims, err)
        se = g.strain_energy(ref)
        se_ref = Stiffness(mesh, 0.3, fixed).strain_energy(ref)
        assert np.abs(se - se_ref).max() < 1e-9 * se_ref.max()


def test_layered_springs_and_removed_cells():
    mesh, fixed, f, e = _bar(18, 10, 10, seed=3)
    nu = Layered(0.35, ez=0.6, gz=0.5, normal=(0, 1, 1))
    # springs on a few tip nodes, and a third of the cells removed outright
    tip = np.nonzero(mesh.node_ijk[:, 0] == 18)[0][:5]
    dofs = (3 * tip[:, None] + np.arange(3)).ravel()
    springs = sp.csr_matrix((np.full(len(dofs), 0.05), (dofs, dofs)), shape=(mesh.n_dof, mesh.n_dof))
    e = e.copy()
    e[mesh.elem_ijk[:, 2] >= 7] = 0.0
    keep = e > 0
    sub = HexMesh(mesh.elem_ijk[keep], mesh.pitch, mesh.origin)
    fn = mesh.node_id(sub.node_ijk)
    fd = (3 * fn[:, None] + np.arange(3)).ravel()
    ref_sub = _reference(sub, nu, fixed[fd], e[keep], f[fd], springs[fd][:, fd])
    ref = np.zeros(mesh.n_dof)
    ref[fd] = ref_sub
    for dev in DEVICES:
        g = GridElasticity(mesh, nu, fixed, springs=springs, rtol=1e-9, coarse_cells=100, maxiter=3000, device=dev)
        g.set_moduli(e)
        u = g.solve_many([f * g.live_dofs()])[0]
        err = np.linalg.norm(u - ref) / np.linalg.norm(ref)
        assert err < 1e-6, (dev, err)


def test_torch_backend_matches_numpy():
    """gpu.py runs the same algorithm in the same precisions: same answer,
    same CG count; warm starts give the same answer. (Warm-start CG counts
    are left out: from a start already within ~1e-8, the count depends on
    the last digits of the previous solve, 2 against 22 on the 21x11x13
    bar with either backend.)"""
    if "torch" not in DEVICES:
        print("  (torch not installed: skipped)")
        return
    for dims, cc in [((16, 9, 9), 200), ((21, 11, 13), 300)]:
        mesh, fixed, f, e = _bar(*dims)
        res = {}
        for dev in ("cpu", "torch"):
            g = GridElasticity(mesh, 0.3, fixed, rtol=1e-8, coarse_cells=cc, maxiter=3000, device=dev)
            g.set_moduli(e)
            u = g.solve_many([f])[0]
            it = g.last_iters
            g.set_moduli(e * 1.1)
            w = g.solve_many([f], [u])[0]
            res[dev] = (u, it, w, g.last_iters)
        (u0, i0, w0, j0), (u1, i1, w1, j1) = res["cpu"], res["torch"]
        assert abs(i0 - i1) <= 2, (dims, i0, i1)
        assert np.linalg.norm(u1 - u0) < 1e-6 * np.linalg.norm(u0)
        assert np.linalg.norm(w1 - w0) < 1e-6 * np.linalg.norm(w0)


def test_fp32_only_solve():
    """The float32-only solve (gpu.solve_fp32, for Apple GPUs) on a slender
    bar (L/h 40, the case where plain float32 CG fails): the answer within
    1e-5 of float64, from a cold and a warm start, with no float64 on the
    device."""
    if "torch" not in DEVICES:
        print("  (torch not installed: skipped)")
        return
    nx, ny, nz = 160, 4, 4
    ijk = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3)
    mesh = HexMesh(ijk, 0.5, np.zeros(3))
    fixed = np.zeros(mesh.n_dof, bool)
    root = np.nonzero(mesh.node_ijk[:, 0] == 0)[0]
    for i in range(3):
        fixed[3 * root + i] = True
    f = np.zeros(mesh.n_dof)
    tip = np.nonzero(mesh.node_ijk[:, 0] == nx)[0]
    f[3 * tip + 2] = -1.0 / len(tip)
    f[3 * tip + 1] = 0.3 / len(tip)
    e = np.full(mesh.n_elem, 1700.0)
    ref = GridElasticity(mesh, 0.35, fixed, rtol=1e-10, coarse_cells=100, maxiter=3000, device="cpu")
    ref.set_moduli(e)
    u0 = ref.solve_many([f])[0]
    old = os.environ.get("LOADPATH_FP32")
    os.environ["LOADPATH_FP32"] = "1"
    try:
        g = GridElasticity(mesh, 0.35, fixed, rtol=1e-6, coarse_cells=100, maxiter=3000, device="torch")
        assert g._dev.fp32 and g._dev.a64 is None
        g.set_moduli(e)
        u = g.solve_many([f])[0]
        assert abs(f @ u - f @ u0) < 1e-5 * (f @ u0), (f @ u, f @ u0)
        assert np.abs(u - u0).max() < 1e-5 * np.abs(u0).max()
        g.set_moduli(e * 1.1)
        w = g.solve_many([f], [u])[0]
        assert np.abs(w - u0 / 1.1).max() < 1e-5 * np.abs(u0).max()
    finally:
        if old is None:
            os.environ.pop("LOADPATH_FP32", None)
        else:
            os.environ["LOADPATH_FP32"] = old


def test_simp_mg_matches_assembled():
    import json

    from loadpath.domain import build_domain
    from loadpath.simp import SimpOptions, filter_radius, optimize
    from loadpath.spec import study_from_dict

    here = Path(__file__).resolve().parents[1] / "loadpath" / "evals" / "cases"
    d = json.loads((here / "mbb-beam.json").read_text())
    d["resolution"] = {"maxElements": 6000}
    st = study_from_dict(d)
    dom = build_domain(st)
    opts = SimpOptions(volume_fraction=0.3, filter_radius=filter_radius(dom, st.min_member), max_iterations=25)
    out = {}
    old = os.environ.get("LOADPATH_SOLVER")
    try:
        for mode in ("assembled", "mg"):
            os.environ["LOADPATH_SOLVER"] = mode
            out[mode] = optimize(dom, st.elastic(design=True), opts)
    finally:
        if old is None:
            os.environ.pop("LOADPATH_SOLVER", None)
        else:
            os.environ["LOADPATH_SOLVER"] = old
    a, b = out["assembled"], out["mg"]
    assert abs(a.compliance - b.compliance) < 1e-3 * a.compliance, (a.compliance, b.compliance)
    assert ((a.xphys > 0.5) != (b.xphys > 0.5)).mean() < 0.005


def _bracket(pitch):
    """The preview calibration's L-bracket (bench/preview_calibration.py):
    a 10 mm wall held by its top 8 mm, an arm loaded at its tip, the corner
    blended 3 mm, on fractional cells at `pitch`."""
    from loadpath.directions import expand
    from loadpath.domain import boundary_conditions
    from loadpath.fields import FieldGraph
    from loadpath.preview import _fill, _grid
    from loadpath.spec import study_from_dict

    doc = {"name": "bracket", "nodes": {
        "wall": {"op": "shape", "shape": {"type": "box", "min": [0, -10, 0], "max": [10, 10, 60]}},
        "arm": {"op": "shape", "shape": {"type": "box", "min": [0, -10, 0], "max": [60, 10, 10]}},
        "part": {"op": "union", "inputs": ["wall", "arm"], "blend": 3.0}}, "output": "part", "material": "petg"}
    study = study_from_dict({
        "name": "bracket", "designSpace": [{"type": "box", "min": [0, -10, 0], "max": [60, 10, 60]}],
        "preserve": [{"id": "top", "shape": {"type": "box", "min": [0, -10, 52], "max": [10, 10, 60]}},
                     {"id": "tip", "shape": {"type": "box", "min": [52, -10, 0], "max": [60, 10, 10]}}],
        "supports": [{"region": "top"}],
        "loadCases": [{"name": "down", "loads": [{"region": "tip", "force": [0, 0, -40]}]}],
        "material": "petg", "goal": {"safetyFactor": 2}})
    g = FieldGraph(doc)
    lo, hi = g.bounds()
    o, dims = _grid(lo, hi, pitch)
    fill = _fill(g, None, o, dims, pitch)
    ijk = np.argwhere(fill >= 0.05)
    mesh = HexMesh(ijk, pitch, o)
    bc = boundary_conditions(study, mesh, check_loads=False, tol_floor=0.5 * pitch)
    rhs, _ = expand(bc.loads, [None], None)
    return mesh, study, bc.fixed, rhs[0], study.material.E * fill[tuple(ijk.T)]


def test_thin_support_coarse_levels():
    """A support band a cell or two from the part's edge left coarse dofs
    interpolating onto the same few free fine dofs: the coarse factor was
    exactly singular at pitch 0.9 and 1.12 and CG never converged at 1.127,
    while 1.14 took 9 iterations. The strict hierarchy must take over there
    and give the assembled answer, and leave 1.14 alone."""
    for pitch, strict in ((1.14, False), (1.12, True), (1.1272652898754647, True), (0.9, True)):
        mesh, study, fixed, f, e = _bracket(pitch)
        # the band short of the edge: a support holds the grid's end planes too, where they stand past the part
        band = study.supports[0].shape or study.region_shape(study.supports[0].region)[0]
        fixed = fixed & np.repeat(band.sdf(mesh.node_xyz) <= 1e-9, 3)
        nu = study.elastic(study.material)
        for dev in DEVICES:
            g = GridElasticity(mesh, nu, fixed, rtol=1e-8, maxiter=2000, device=dev)
            g.set_moduli(e)
            u = g.solve_many([f])[0]
            assert g.strict == strict, (pitch, dev, g.strict)
            assert g.last_iters < 200, (pitch, dev, g.last_iters)
            ref = _reference(mesh, nu, fixed, e, f)
            err = np.abs(u - ref).max() / np.abs(ref).max()
            assert err < 1e-5, (pitch, dev, err)


TESTS = [test_transfers_are_adjoint, test_matches_assembled_solver, test_layered_springs_and_removed_cells,
         test_torch_backend_matches_numpy, test_fp32_only_solve, test_simp_mg_matches_assembled,
         test_thin_support_coarse_levels]


def main():
    failures = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    if failures:
        print(f"\n{failures}/{len(TESTS)} FAILED")
        sys.exit(1)
    print(f"\nall {len(TESTS)} passed")


if __name__ == "__main__":
    main()


def test_extra_terms_add_as_scipy_does():
    """A level's extra sparse terms (springs, cut cells) are added on numba's
    threads, rows with entries only: the numbers scipy's product gives."""
    import pytest
    import scipy.sparse as sp

    from loadpath import mgops

    if not mgops.available():
        return
    rng = np.random.default_rng(0)
    n = 6000
    rows = rng.choice(n, 700, replace=False)
    a = sp.csr_matrix((rng.standard_normal(40000), (rng.choice(rows, 40000), rng.choice(n, 40000))), shape=(n, n))
    pre = mgops.csr_rows(a)
    for dt in (np.float32, np.float64):
        u = rng.standard_normal((3, n // 3)).astype(dt)
        out = rng.standard_normal((3, n // 3)).astype(dt)
        want = out + (a @ u.reshape(-1).astype(np.float64)).astype(dt).reshape(out.shape)
        assert mgops.add_csr(pre, u, out)
        assert np.array_equal(out, want)


def test_node_block_extra_is_the_csr_bit_for_bit():
    """mgops.csr_rows lays a level's extra operator out by node blocks (zeros
    filling a block out where its pattern is partial); add_csr then gives
    the plain CSR pass's numbers to the bit, in float64 and float32."""
    import pytest
    import scipy.sparse as sp

    from loadpath import mgops

    if not mgops.available():
        pytest.skip("numba kernels off")
    rng = np.random.default_rng(2)
    nn = 400
    pairs = rng.integers(0, nn, (1500, 2))
    pairs = np.vstack([pairs, pairs[:, ::-1], np.column_stack([np.arange(nn)] * 2)])
    rows, cols, vals = [], [], []
    for ci in range(3):
        for cj in range(3):
            keep = rng.random(len(pairs)) < (1.0 if ci == cj else 0.7)     # partial blocks too
            rows.append(pairs[keep, 0] + ci * nn)
            cols.append(pairs[keep, 1] + cj * nn)
            vals.append(rng.standard_normal(keep.sum()))
    a = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nn, 3 * nn))
    a.sum_duplicates()
    blk = mgops.csr_rows(a)
    assert len(blk) == 5
    plain = (np.nonzero(np.diff(a.indptr))[0].astype(np.int64), np.asarray(a.indptr, np.int64),
             np.asarray(a.indices, np.int64), a.data)
    for dt in (np.float64, np.float32):
        u = rng.standard_normal(3 * nn).astype(dt)
        o1, o2 = np.zeros_like(u), np.zeros_like(u)
        mgops.add_csr(plain, u, o1)
        mgops.add_csr(blk, u, o2)
        assert np.array_equal(o1, o2)


def test_fused_vcycle_steps_are_the_passes_bit_for_bit():
    """The fused V-cycle steps (masked operator in one product and one
    scatter, residual-pad-restrict, prolong-add, smoother start, casts) give
    the separate passes' numbers to the bit, on a level with springs and a
    held-dof patch."""
    import pytest

    from loadpath import mgops

    if not mgops.available():
        pytest.skip("numba kernels off")
    mesh, fixed, _f, e = _bar(12, 6, 6)
    rng = np.random.default_rng(4)
    d = rng.choice(mesh.n_dof, 40, replace=False)
    springs = sp.csr_matrix((rng.random(40), (d, d)), shape=(mesh.n_dof, mesh.n_dof))
    g = GridElasticity(mesh, 0.3, fixed, springs=springs, coarse_cells=50, device="cpu")
    g.set_moduli(e)
    assert len(g.levels) >= 3
    for i in range(len(g.levels)):
        lv = g._op(i)
        for dt in {lv.mask.dtype, np.dtype(np.float64)} if i == 0 else {lv.mask.dtype}:
            lvv = g.levels[0] if (i == 0 and dt == np.float64) else lv
            u = rng.standard_normal(lvv.node_shape).astype(dt)
            m = lvv.mask.astype(dt)
            want = lvv.apply_k(u * m)
            want = want * m + (1 - m) * u
            assert np.array_equal(lvv.apply(u), want), (i, dt)
    # transfers between level 0 and 1
    lv, nxt = g._op(0), g._op(1)
    b = rng.standard_normal(lv.node_shape).astype(np.float32)
    ax = rng.standard_normal(lv.node_shape).astype(np.float32)
    cs = nxt.node_shape
    rf = np.zeros((3,) + tuple(2 * n - 1 for n in cs[1:]), np.float32)
    sx, sy, sz = lv.node_shape[1:]
    rf[:, :sx, :sy, :sz] = (b - ax) * lv.mask
    assert np.array_equal(mgops.coarse_residual(b, ax, lv.mask, nxt.mask, cs), restrict(rf) * nxt.mask)
    xc = rng.standard_normal(cs).astype(np.float32)
    x = rng.standard_normal(lv.node_shape).astype(np.float32)
    want = x + prolong(xc * nxt.mask)[:, :sx, :sy, :sz] * lv.mask
    assert mgops.add_correction(xc, nxt.mask, lv.mask, x)
    assert np.array_equal(x, want)
    s = np.float32(1.0 / 3.7)
    xs, r, dd = (np.empty_like(b) for _ in range(3))
    mgops._cheb_start(b.reshape(-1), lv.dinv.reshape(-1), s, xs.reshape(-1), r.reshape(-1), dd.reshape(-1))
    want = lv.dinv * b
    want *= s
    assert np.array_equal(dd, want) and np.array_equal(r, b) and not xs.any()
    assert np.array_equal(mgops.cast(b, np.float64), b.astype(np.float64))
    assert np.array_equal(mgops.cast(b.astype(np.float64), np.float32), b)


def test_springs_renumbered_to_the_grid_as_a_coo_would():
    """_to_grid_sparse goes row by row to save memory: entry for entry the matrix a coo gives."""
    rng, f = np.random.default_rng(0), type("Grid", (), {"nn": 90})()
    f.node_flat = rng.choice(90, 40, replace=False)
    s = sp.random(120, 120, 0.1, format="csr", random_state=1)
    g = (np.arange(3) * f.nn + f.node_flat[:, None]).ravel()
    c = s.tocoo()
    want = sp.csr_matrix((c.data, (g[c.row], g[c.col])), shape=(270, 270))
    got = GridElasticity._to_grid_sparse(f, s)
    assert all(np.array_equal(getattr(want, k), getattr(got, k)) for k in ("data", "indices", "indptr"))
