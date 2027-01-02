"""The tet confirm's quadratic solve (crosscheck._solve, tetsolve): node
colours that share no element, a parallel assembly with the serial one's
bits, every load case in one CG loop with the answers of a direct solve,
the factored coarse level and the V-cycle one agreeing, a solve that
repeats to the bit, and the compiled stress sampling against numpy's.

Run: `python -m pytest tests/test_tetsolve.py -q` (about half a minute).
"""
import numpy as np
import pytest
import scipy.sparse.linalg as spla

from loadpath import crosscheck as cc
from loadpath import meshops, tetsolve


def _block(n=(10, 4, 4), h=1.0):
    """A box of n cubes of edge h, six tetrahedra each: (pts, tets)."""
    ax = [np.arange(k + 1) * h for k in n]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
    idx = np.arange(len(g)).reshape([k + 1 for k in n])
    c = [idx[i:i + n[0], j:j + n[1], k:k + n[2]].ravel() for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    paths = [(0, 4, 6, 7), (0, 6, 2, 7), (0, 2, 3, 7), (0, 3, 1, 7), (0, 1, 5, 7), (0, 5, 4, 7)]
    tets = np.concatenate([np.stack([c[a] for a in p], axis=1) for p in paths])
    x = g[tets]
    neg = np.linalg.det(x[:, 1:] - x[:, :1]) < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    return g, tets


def _cantilever(n=(10, 4, 4)):
    """P2 cantilever held at x = 0: (nodes, conn, edges, nv, fixed dofs,
    loads: a tip shear and a tip twist)."""
    pts, tets = _block(n)
    nodes, conn, edges = cc._p2_mesh(pts, tets)
    held = np.isclose(nodes[:, 0], 0.0)
    fixed = np.repeat(held, 3)
    tip = np.nonzero(np.isclose(nodes[:, 0], n[0]))[0]
    f1 = np.zeros((len(nodes), 3))
    f1[tip, 2] = -1.0 / len(tip)
    f2 = np.zeros((len(nodes), 3))
    r = nodes[tip, 1:] - nodes[tip, 1:].mean(axis=0)
    f2[tip, 1], f2[tip, 2] = -r[:, 1], r[:, 0]
    loads = [("shear", f1, tip), ("twist", f2, tip)]
    return nodes, conn, edges, len(pts), fixed, loads


def test_colours_share_no_element():
    nodes, conn, *_ = _cantilever()
    nptr, nind = cc._node_pattern(conn, len(nodes))
    q, bounds = tetsolve.color_order(nptr, nind)
    assert sorted(q.tolist()) == list(range(len(nodes)))
    colour = np.empty(len(nodes), np.int64)
    colour[q] = np.searchsorted(bounds, np.arange(len(nodes)), side="right") - 1
    per = colour[conn]
    assert all(len(set(row)) == conn.shape[1] for row in per.tolist())
    assert 10 <= len(bounds) - 1 <= 40


def test_parallel_scatter_has_the_serial_bits():
    nodes, conn, *_ = _cantilever()
    nptr, nind = cc._node_pattern(conn, len(nodes))
    ke = cc._element_matrices(nodes, conn, cc._elastic(2000.0, 0.35))
    a = np.zeros(9 * len(nind))
    b = np.zeros(9 * len(nind))
    cc._scatter(np.ascontiguousarray(conn, np.int64), ke, nptr, nind, a)
    tetsolve.scatter(conn, ke, nptr, nind, b)
    assert np.array_equal(a, b)


def _direct(nodes, conn, fixed, loads):
    k = cc._assemble(nodes, conn, 2000.0, 0.35)
    free = np.nonzero(~fixed)[0]
    kff = k[free][:, free].tocsc()
    out = []
    for _n, f, _ in loads:
        u = np.zeros(3 * len(nodes))
        u[free] = spla.spsolve(kff, f.ravel()[free])
        out.append(u.reshape(-1, 3))
    return out


@pytest.mark.parametrize("coarse", ["factor", "single", "amg"])
def test_every_case_in_one_loop_matches_a_direct_solve(monkeypatch, coarse):
    if coarse == "amg":
        monkeypatch.setenv("LOADPATH_TET_COARSE", "amg")
    if coarse == "single":
        # the coarse factor in single precision (where double does not fit):
        # a preconditioner's, so the same answer to CG's tolerance
        from loadpath import nonlinear

        if not nonlinear._have_pardiso():
            pytest.skip("no PARDISO")

        class Single(nonlinear._Pardiso):
            def __init__(self, k, **kw):
                super().__init__(k, **{**kw, "single": True})
        monkeypatch.setattr(nonlinear, "_Pardiso", Single)
    nodes, conn, edges, nv, fixed, loads = _cantilever()
    us = cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads, nv, edges)
    ref = _direct(nodes, conn, fixed, loads)
    for u, r in zip(us, ref):
        assert np.linalg.norm(u - r) <= 1e-6 * np.linalg.norm(r)
        assert np.all(u[fixed.reshape(-1, 3)] == 0.0)
    # each case's answer is its own CG's, whatever runs beside it
    alone = cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads[1:], nv, edges)[0]
    assert np.linalg.norm(alone - us[1]) <= 1e-12 * np.linalg.norm(us[1])


def test_node_graph_operators_have_the_csr_bits():
    # Blocked on (numbers, node graph) — the CSR's indices dropped — gives
    # the products and sweeps of the CSR itself, bit for bit
    nodes, conn, *_ = _cantilever()
    nptr, nind = cc._node_pattern(conn, len(nodes))
    q, bounds = tetsolve.color_order(nptr, nind)
    inv = np.empty_like(q)
    inv[q] = np.arange(len(q))
    k = cc._assemble(nodes[q], inv[conn], 2000.0, 0.35)
    a = tetsolve.Blocked(k, bounds)
    b = tetsolve.Blocked((k.data, *k.node_graph), bounds)
    rng = np.random.default_rng(1)
    x, rhs = rng.standard_normal((k.shape[0], 3)), rng.standard_normal((k.shape[0], 3))
    assert np.array_equal(a.mv(x), b.mv(x))
    xa, xb = x.copy(), x.copy()
    a.sgs(xa, rhs)
    b.sgs(xb, rhs)
    assert np.array_equal(xa, xb)
    # from zero, the entries skipped are the ones that add nothing
    xa, xb = np.zeros_like(x), np.zeros_like(x)
    a.sgs(xa, rhs)
    b.sgs(xb, rhs, zero=True)
    assert np.array_equal(xa, xb)
    # the preconditioner's single precision is the same operators to its digits
    one = b.single()
    y = one.mv(x.astype(np.float32))
    assert y.dtype == np.float32 and np.linalg.norm(y - a.mv(x)) <= 1e-6 * np.linalg.norm(y)


def test_a_slender_part_takes_no_more_iterations(monkeypatch):
    # a 100:3:1.5 bar: the smoother's single precision, and nothing else's,
    # costs no iteration (17 all in double; 41 with the coarse solve single)
    nodes, conn, edges, nv, fixed, loads = _cantilever((200, 6, 3))
    its, cg = [], tetsolve.cg

    def counted(*a, **kw):
        x, n = cg(*a, **kw)
        its.append(int(n.max()))
        return x, n
    monkeypatch.setattr(tetsolve, "cg", counted)
    cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads, nv, edges)
    assert max(its) <= 20


def test_little_free_memory_takes_fewer_cases_at_once(monkeypatch):
    """Seventeen cases at once took 4 GB on a puck half of 0.8 mm walls, and the machine stopped it."""
    from loadpath import study, tetsolve

    nodes, conn, edges, nv, fixed, loads = _cantilever()
    loads = [loads[i % len(loads)] for i in range(5)]
    us = cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads, nv, edges)
    wide, cg = [], tetsolve.cg
    monkeypatch.setattr(tetsolve, "cg", lambda B, *a, **k: wide.append(B.shape[1]) or cg(B, *a, **k))
    # room for two columns, half of what is free
    monkeypatch.setattr(study, "_available_bytes", lambda: 2.5 * 2 * cc._VECTORS * 8 * int((~fixed).sum()))
    got = cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads, nv, edges)
    assert wide == [2, 2, 1]
    assert all(np.linalg.norm(a - b) <= 1e-6 * np.linalg.norm(b) for a, b in zip(got, us))


def test_the_checks_own_budget_bounds_the_cases_at_once(monkeypatch):
    """Free memory is every search's: a check beside others stays in its own share, with the same answers."""
    nodes, conn, edges, nv, fixed, loads = _cantilever()
    loads = [loads[i % len(loads)] for i in range(5)]
    us = cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads, nv, edges)
    wide, cg = [], tetsolve.cg
    monkeypatch.setattr(tetsolve, "cg", lambda B, *a, **k: wide.append(B.shape[1]) or cg(B, *a, **k))
    monkeypatch.setenv("LOADPATH_TET_MEMORY", "0.0001")
    got = cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads, nv, edges)
    assert wide == [cc._CG_COLUMNS, 2]
    assert all(np.linalg.norm(a - b) <= 1e-6 * np.linalg.norm(b) for a, b in zip(got, us))


def test_a_factor_that_does_not_fit_leaves_nothing_behind():
    """The exception, the future that carried it and the frame that read it held each other, and the matrix."""
    import gc
    import weakref

    import scipy.sparse as sp

    from loadpath.nonlinear import _have_pardiso, _Pardiso

    if not _have_pardiso():
        pytest.skip("no PARDISO")

    def refused():
        k = sp.eye(3000, format="csr")
        with pytest.raises(MemoryError):
            _Pardiso(k, budget=10.0)
        return weakref.ref(k.data)

    gc.disable()
    try:
        assert refused()() is None
    finally:
        gc.enable()


def test_large_checks_of_one_run_take_turns(monkeypatch, tmp_path):
    lock = tmp_path / "turn.lock"
    lock.touch()
    monkeypatch.setenv("LOADPATH_TET_TURN", str(lock))
    fcntl = pytest.importorskip("fcntl")
    large = int(2 * cc.SMALL_BYTES / cc._BYTES_PER_TET)

    def free():
        with open(lock) as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False
            return True

    with cc._turn(large):
        assert not free()
        with cc._turn(1000):            # a small one goes beside it
            pass
    assert free()
    with cc._turn(50_000):
        assert free()
    monkeypatch.setenv("LOADPATH_THREADS", "1")
    monkeypatch.setenv("LOADPATH_TURN_THREADS", "2")
    with cc._turn(50_000, seated=True):     # (its factor: 1.5 GB)
        assert not free() and cc._threads() == 2
    assert cc._threads() == 1
    monkeypatch.setenv("LOADPATH_THREADS", "64")
    meshops._cap_threads()              # (numba's own number again, for the tests after)


def test_a_solve_repeats_to_the_bit():
    nodes, conn, edges, nv, fixed, loads = _cantilever()
    a = cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads, nv, edges)
    b = cc._solve(nodes, conn, 2000.0, 0.35, fixed, None, loads, nv, edges)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_pins_and_zero_loads():
    # a pin's springs land on the renumbered nodes; a case with no load is zero
    nodes, conn, edges, nv, fixed, loads = _cantilever()
    tip = loads[0][2]
    springs = [(tip, np.repeat(np.eye(3)[None] * 50.0, len(tip), axis=0))]
    zero = ("none", np.zeros_like(loads[0][1]), tip)
    us = cc._solve(nodes, conn, 2000.0, 0.35, fixed, springs, [loads[0], zero], nv, edges)
    k = cc._assemble(nodes, conn, 2000.0, 0.35, extra=springs)
    free = np.nonzero(~fixed)[0]
    ref = np.zeros(3 * len(nodes))
    ref[free] = spla.spsolve(k[free][:, free].tocsc(), loads[0][1].ravel()[free])
    assert np.linalg.norm(us[0].ravel() - ref) <= 1e-6 * np.linalg.norm(ref)
    assert not np.any(us[1])



def test_stress_samples_match_the_numpy_loop():
    nodes, conn, *_ = _cantilever()
    rng = np.random.default_rng(3)
    us = [rng.standard_normal((len(nodes), 3)) for _ in range(2)]
    c = cc._elastic(2000.0, 0.35)
    w, sigs = tetsolve.stress_samples(nodes, conn, us, c, cc._SAMPLES, cc._EDGES)
    ns = len(cc._SAMPLES)
    vol, g = cc._grads(nodes, conn)
    assert np.allclose(w, np.repeat(np.abs(vol) / ns, ns), rtol=1e-12, atol=0)
    for u, sig in zip(us, sigs):
        ue = u[conn].reshape(len(conn), 30)
        for k, lam in enumerate(cc._SAMPLES):
            ref = np.einsum("kl,eli,ei->ek", c, cc._b_matrices(cc._shape_grads(g, lam)), ue)
            assert np.allclose(sig[k::ns], ref, rtol=1e-10, atol=1e-10 * np.abs(ref).max())

if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))


def test_a_crumb_hanging_by_a_corner_is_left_out():
    """A block with one small tet on its corner: the tet would turn freely and the solve never settle. A block as big as the first stays."""
    import trimesh

    from loadpath.crosscheck import _drop_crumbs, _tet_mesh
    P, T = _tet_mesh(trimesh.creation.box((6, 6, 6)), 1.5)
    at = int(np.argmax(P.sum(1)))
    Q = np.vstack([P, P[at] + 0.5 * np.eye(3)])
    crumb = np.vstack([T, [[at, len(P), len(P) + 1, len(P) + 2]]])
    P1, T1 = _drop_crumbs(Q, crumb, 1.5)
    assert len(P1) == len(P) and np.array_equal(T1, T)
    twin = np.vstack([P, np.delete(2 * P[at] - P, at, 0)])
    new = np.insert(np.arange(len(P), 2 * len(P) - 1), at, at)
    P2, T2 = _drop_crumbs(twin, np.vstack([T, new[T]]), 1.5)
    assert len(T2) == 2 * len(T)


def test_a_loaded_piece_nothing_holds_is_named():
    """A web on a 0.2 mm hood came off in the mesh, and the solve ran 20 minutes on its singular stiffness."""
    a, ta = _block((3, 3, 3))
    pts, tets = np.vstack([a, a + [10.0, 0, 0]]), np.vstack([ta, ta + len(a)])
    held, f = np.flatnonzero(pts[:, 0] == 0.0), np.zeros_like(pts)
    f[1] = 1.0
    cc._all_held(pts, tets, held, [("pull", f, None)], 1.0)
    f[-1] = 1.0
    with pytest.raises(ValueError, match="nothing holds it under pull"):
        cc._all_held(pts, tets, held, [("pull", f, None)], 1.0)
