"""sparse_cage: a valid, exactly symmetric, sparse all-quad cage whose
fitted limit surface is nearer the clean form than the lumpy mesh it was
laid on (benchmarks.generated, pitch 1.0)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import trimesh

from loadpath import sparsecage as sc
from loadpath import subd
from loadpath.benchmarks import generated as g


def _syms(info):
    s = [dict(kind="mirror", point=p, normal=n) for p, n in info["mirrors"]]
    if info["axis"]:
        s.append(dict(kind="axis", point=info["axis"][0], normal=info["axis"][1]))
    return s


def _limit(cage):
    H = subd.Hierarchy(cage)
    Q = H.fine.Q
    return trimesh.Trimesh(H.M @ cage.V, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), process=False)


def _mirror_error(cage):
    worst = 0.0
    for p in cage.mirrors:
        n, V = np.asarray(p["normal"]), cage.V
        R = V - 2 * ((V - p["point"]) @ n)[:, None] * n
        worst = max(worst, float(np.abs(R - V[p["index"]]).max()))
        assert (p["index"][p["index"]] == np.arange(len(V))).all()      # an involution
    return worst


def test_group_and_lattice():
    flip = lambda a: ((0, 1, 2), tuple(-1 if k == a else 1 for k in range(3)))      # noqa: E731
    assert len(sc._closure([])) == 1
    assert len(sc._closure([flip(1)])) == 2
    assert len(sc._closure([flip(0), flip(1)])) == 4
    G = sc._closure([flip(0), flip(1), ((1, 0, 2), (1, 1, 1))])
    assert len(G) == 8
    knots = sc._sym_knots([[0, 0.2, 0.5, 1], [0, 1], [0, 0.3, 1]], G)
    assert np.allclose(knots[0], [0, 0.2, 0.5, 0.8, 1]) and np.allclose(knots[0], knots[1])
    box = sc._Box(knots)
    # a closed, oriented all-quad cage with the cube's eight star points
    rng = np.random.default_rng(0)
    t = [k - 0.5 for k in box.t]
    V = np.stack([t[a][box.ijk[:, a]] for a in range(3)], 1)
    cage = subd.Cage(V, box.Q)
    assert int((cage.valence != 4).sum()) == 8 and (cage.valence[cage.valence != 4] == 3).all()
    tri = np.concatenate([box.Q[:, [0, 1, 2]], box.Q[:, [0, 2, 3]]])
    assert trimesh.Trimesh(V, tri, process=False).volume > 0            # outward
    # the group's average is exactly symmetric, and leaves a symmetric cage alone
    S = sc._symmetrize(V + 0.01 * rng.standard_normal(V.shape), box, G)
    for gg in G:
        assert np.abs(S[box.image(gg)] - S @ sc._matrix(gg).T).max() < 1e-14
    assert np.abs(sc._symmetrize(V, box, G) - V).max() < 1e-14


def test_form_error_takes_the_lumps_out():
    # mean^2 - scatter^2 / g: zero for pure noise, the offset^2 for an offset
    rng = np.random.default_rng(1)
    R = 0.3 * rng.standard_normal((2, 200000))
    est = (R.mean(0) ** 2 - R.var(0, ddof=1) / 2).mean()
    assert abs(est) < 3 * 0.3 ** 2 / np.sqrt(200000)
    R += 0.2
    est = (R.mean(0) ** 2 - R.var(0, ddof=1) / 2).mean()
    assert abs(est - 0.04) < 0.004


def test_mouse_sparse_symmetric_nearer_truth():
    mesh, info = g.generate("mouse", "typical", 0, 1.0)
    cage = sc.sparse_cage(mesh, info["lumps"], symmetry=_syms(info))
    r = cage.report
    assert r["route"] == "box" and r["converged"], r
    assert r["stars"] == 8
    # today's pipeline lays 2317 quads on this mesh (subd.surface_mesh, measured 2026-12-12)
    assert r["quads"] * 10 <= 2317, r["quads"]
    assert _mirror_error(cage) < 1e-9
    assert (cage.mirror == cage.mirrors[0]["index"]).all()
    assert abs(abs(cage.mirrors[0]["normal"] @ np.array([0, 1.0, 0])) - 1) < 1e-9
    on = cage.mirror == np.arange(cage.n)
    assert on.any() and np.abs(cage.V[on, 1]).max() < 1e-9             # an edge loop on the plane
    # the lumps measured from the two sides' scatter, within a fifth of what was put in
    assert abs(r["sigma"] - info["lumps"]) < 0.2 * info["lumps"], r["sigma"]
    # nearer the clean form than the mesh it was laid on
    got = g.to_truth(_limit(cage), "mouse", n=15000)
    raw = g.to_truth(mesh, "mouse", n=15000)
    assert got["rms"] < 0.75 * raw["rms"], (got, raw)


def test_bottle_parallels_and_crease():
    mesh, info = g.generate("bottle", "mild", 0, 1.0)
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    lip = dict(points=np.stack([12 * np.cos(t), 12 * np.sin(t), 150 + 0 * t], 1), closed=True, kind="crease")
    cage = sc.sparse_cage(mesh, info["lumps"], symmetry=_syms(info), lines=[lip])
    r = cage.report
    assert r["route"] == "box" and r["stars"] == 8 and not r["unaligned"], r
    assert len(cage.mirrors) == 4 and _mirror_error(cage) < 1e-9
    # the lip is a crease loop, a parallel: on the lip's circle
    sh = cage.V[np.unique(cage.sharp)]
    assert len(sh) >= 8
    assert np.abs(sh[:, 2] - 150).max() < 1.5 and np.abs(np.hypot(sh[:, 0], sh[:, 1]) - 12).max() < 1.5
    # every loop round the axis is a parallel: the vertices off the two end
    # faces come in rings of one height and one radius
    z, rad = cage.V[:, 2], np.hypot(cage.V[:, 0], cage.V[:, 1])
    rings = np.unique(np.round(z, 6))
    side = [(k, rad[np.abs(z - k) < 1e-6]) for k in rings]
    round_rings = [k for k, rr in side if len(rr) >= 8 and np.ptp(rr) < 0.02 * rr.mean()]
    assert len(round_rings) >= 0.6 * len(rings), (len(round_rings), len(rings))
    got = g.to_truth(_limit(cage), "bottle", n=15000)
    raw = g.to_truth(mesh, "bottle", n=15000)
    assert got["rms"] < raw["rms"], (got, raw)


def test_falls_back_and_says_so():
    torus = trimesh.creation.torus(20.0, 6.0, major_sections=48, minor_sections=24)
    cage = sc.sparse_cage(torus, 0.5)
    r = cage.report
    assert r["route"] == "quad_cage" and "genus" in r["fallback"], r
    assert cage.mirror is None and cage.mirrors == []
    assert cage.Q.shape[1] == 4 and len(cage.Q) == r["quads"]


if __name__ == "__main__":
    import time

    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"{name} ok {time.time() - t0:.1f}s")
