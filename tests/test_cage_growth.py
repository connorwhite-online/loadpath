"""The quad_cage route's cage grown where its result misses the skin (resurface._grown), and the skin's
sharp edges laid on its edges as creases (sparsecage._crease_lines): a flat-topped box with a 60 mm leg,
as a generator hands it over, laid coarse first loses the leg and rounds the box's edges."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from loadpath import fairfit, sparsecage, subd, subdsize
from loadpath import resurface as R
from loadpath.benchmarks.generated import degrade
from loadpath.featurelines import edge_kind, feature_lines

BOX = np.array([300.0, 200.0, 100.0])          # standing on z = 0
LEG = dict(x=-80.0, r=20.0, h=60.0)              # under the box, on its mid-plane
TOL = 2.0


def _sdf(P):
    q = np.abs(P - [0.0, 0.0, BOX[2] / 2]) - BOX / 2
    box = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    d = np.hypot(P[:, 0] - LEG["x"], P[:, 1]) - LEG["r"]
    h = np.abs(P[:, 2] + LEG["h"] / 2 - 1.0) - (LEG["h"] / 2 + 1.0)
    leg = np.linalg.norm(np.maximum(np.c_[d, h], 0), axis=1) + np.minimum(np.maximum(d, h), 0)
    return np.minimum(box, leg)


def pod(pitch=4.0):
    """The box and leg as a generator hands them over (benchmarks.generated, typical): lumps, melted
    edges. Returns the mesh."""
    lo = np.array([-160.0, -110.0, -70.0]) - 0.37 * pitch
    n = np.ceil((np.array([160.0, 110.0, 110.0]) - lo) / pitch).astype(int) + 1
    ax = [lo[i] + np.arange(n[i]) * pitch for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    return degrade(_sdf(P).reshape(n), lo, pitch, "typical", 0)[0]


def recorded(which):
    """subdsize.lay giving back the lays Instant Meshes drew of `pod`, one a growth round ("coarse": 64, 88 and
    132 quads, of the densities tried the one that laid the most crease; "inset": 88). Its lay turns on the
    processor's rounding, and with it whether the box's edges can be laid: live, the first test below passes on
    one of eight copies of the pod moved by 1e-6 mm (2026-12-22; docs/NEXT.md, crisp edges). Tested here is what
    is made of a given lay."""
    lays = json.loads((Path(__file__).parent / "data" / "pod-lays.json").read_text())[which]
    sizes = []

    def lay(mesh, size, faces, crease=None, seed=0):
        if not any(size is s for s in sizes):
            sizes.append(size)
        k = lays[len(sizes) - 1]
        return subd.Cage(np.array(k["V"], float), np.array(k["Q"]))
    return patch.object(subdsize, "lay", lay)


def test_a_coarse_quad_cage_grows_until_it_carries_the_leg_and_creases_the_box():
    mesh = pod()
    X = R.source_samples(mesh)[0]
    sigma = 0.9
    # the lines as resurface hands them on: edge or blend at the shortest span the box search lays
    lines = feature_lines(mesh, noise=sigma)
    span = sparsecage.shortest_span(float(np.median(mesh.edges_unique_length)), TOL)
    for f in lines:
        f.kind = edge_kind(f.radius, f.angle, TOL, span)

    def laid(route="quad_cage", why=None, size=None):
        c = sparsecage.sparse_cage(mesh, TOL, sigma=sigma, route=route, fallback=why, size=size, lines=lines)
        surf = fairfit.limit_mesh(subd.Hierarchy(subd.Cage(c.V, c.Q, sharp=c.sharp), 3), c.V)
        return c, dict(c.report), {}, surf, R.shape_gate(surf, X, sigma, TOL)

    with recorded("coarse"):
        first = laid(size=subdsize.for_field(mesh, np.full(len(mesh.vertices), np.sqrt(mesh.area / 60))))
        assert not first[4]["pass"], first[4]
        assert first[3].vertices[:, 2].min() > -LEG["h"] + 10.0          # the leg is lost
        got = list(R._grown(first, laid, lambda s, g: R.shape_gate(s, X, g["sigma"], g["tolerance"]), mesh, "test",
                            None))
    assert got, "no round grown"
    cage, rep, _, surf, gate = got[-1]
    assert gate["pass"], (gate, [len(g[0].Q) for g in got])
    assert len(cage.Q) < sparsecage.QUADS_DENSE
    assert surf.vertices[:, 2].min() < -LEG["h"] + 5.0              # the leg's foot carried
    # the box's top edges are creases of the surface: its crease curves run along most of each
    cr = rep["creases"]
    assert cr and cr["laid"] >= subd.CREASES_LAID * cr["length"], cr
    H = subd.Hierarchy(subd.Cage(cage.V, cage.Q, sharp=cage.sharp), 3)
    E = (H.M @ cage.V)[H.fine.sharp]
    F = np.concatenate([np.stack([f.points[:-1], f.points[1:]], 1) for f in lines if not f.closed])

    def run(S, axis, s):
        """How far segments S run along the top edge on `axis` at s times the half width across it."""
        o = 1 - axis
        near = (np.abs(S[:, :, 2] - BOX[2]).max(1) < 2 * TOL) & (np.abs(S[:, :, o] - s * BOX[o] / 2).max(1) < 2 * TOL)
        return float(np.abs(S[near][:, 0, axis] - S[near][:, 1, axis]).sum())

    for axis in (0, 1):
        for s in (-1, 1):
            found = run(F, axis, s)
            assert found > 0.4 * BOX[axis], (axis, s, found)          # the fixture's edge is a line found
            assert run(E, axis, s) > 0.8 * found, (axis, s, run(E, axis, s), found)


def test_the_cage_grows_in_place_where_it_misses_and_keeps_its_other_faces():
    """resurface's growth by inset (resurface._inset_cage): the box's cage that misses round the leg (82
    quads; at 50 the misses' outline is not clean, and the round lays afresh) gets a ring of quads there,
    no fresh lay, and passes; the faces away from the edit are the first cage's own."""
    mesh = pod()
    X = R.source_samples(mesh)[0]
    sigma, lays = 0.9, []

    def done(c, rep):
        surf = fairfit.limit_mesh(subd.Hierarchy(subd.Cage(c.V, c.Q, sharp=c.sharp), 3), c.V)
        return c, rep, {}, surf, R.shape_gate(surf, X, sigma, TOL)

    def laid(route="quad_cage", why=None, size=None):
        lays.append(size["faces"])
        return done(sparsecage.sparse_cage(mesh, TOL, sigma=sigma, route=route, fallback=why, size=size), {})

    data = subd._samples(mesh, 100_000)

    def inset(prev, H, d1, d2, Xc, aim):
        got = R._inset_cage(prev[0], H, d1, d2, Xc, aim, mesh, data, TOL)
        return None if got is None else done(got[0], dict(prev[1], inset=got[1]))

    with recorded("inset"):
        first = laid(size=subdsize.for_field(mesh, np.full(len(mesh.vertices), np.sqrt(mesh.area / 88))))
        assert not first[4]["pass"]
        got = list(R._grown(first, laid, lambda s, g: R.shape_gate(s, X, g["sigma"], g["tolerance"]), mesh, "test",
                            None, inset=inset))
    assert len(lays) == 1, lays                                  # no fresh lay after the first
    c0, c = first[0], got[-1][0]
    assert got[-1][4]["pass"] and surf_low(got[-1][3]), got[-1][4]
    assert c.n - len(c.E) + len(c.Q) == 2                         # still a sphere
    # the faces away from the misses are the first cage's own: same corners, same order
    assert len(c.Q) > len(c0.Q)
    same = np.isin(c0.Q @ [1, 1 << 16, 1 << 32, 1 << 48], c.Q @ [1, 1 << 16, 1 << 32, 1 << 48])
    assert same.mean() > 0.6, same.mean()


def surf_low(surf):
    """The surface reaches the leg's foot."""
    return surf.vertices[:, 2].min() < -LEG["h"] + 5.0


def test_a_grown_cage_that_loses_a_handle_is_drawn_again_and_its_pass_does_not_end_the_growth():
    """The layout and gates stubbed over a sphere: the first draw of round one passes the gate but loses a
    handle, so it is drawn again with the next seed; round two's cage passes whole and ends it, and the
    stop says why."""
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=3, radius=50.0)
    said, drawn = [], []
    script = {(1, 0): (False, True), (1, 1): (True, False), (2, 0): (True, True)}   # (handles kept, pass)

    def gate(ok):
        return {"pass": ok, "limit": 1.0, "noise": 0.1, "sigma": 0.1, "tolerance": 0.1}

    def laid(route, why, size):
        rnd = len({f for f, _ in drawn} | {size["faces"]})
        drawn.append((size["faces"], size["seed"]))
        whole, ok = script[(rnd, size["seed"])]
        c = subd.quad_cage(mesh, size["faces"], seed=size["seed"])
        return c, {"handles": None if whole else False}, {}, None, gate(ok)

    first = (subd.quad_cage(mesh, 24), {"handles": None}, {}, None, gate(False))
    p99 = iter(np.linspace(5.0, 1.0, 9))
    got = list(R._grown(first, laid, lambda s, g: {"lostP99": float(next(p99))}, mesh, "test", said.append))
    assert [s for _, s in drawn] == [0, 1, 0], drawn
    assert len(got) == 3 and drawn[0][0] == drawn[1][0] < drawn[2][0], drawn
    assert any("lost one of the mesh's handles" in m for m in said), said
    assert said[-1].startswith("growth stopped: the shape gate passes"), said


if __name__ == "__main__":
    import time

    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            fn()
            print(f"{name}: ok ({time.time() - t:.1f} s)")
