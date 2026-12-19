"""cagecreases: the cage edges along a box mesh's hard edges are found, and nothing else."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
from test_cagestep import cube_cage

from loadpath import cagecreases as K


def box_and_cage():
    c = cube_cage(True, 2)                                   # vertices on the box's edges...
    from loadpath.subd import Cage
    c = Cage(c.V + np.array([0.6, -0.5, 0.4]) * (np.abs(c.V - 20) > 19.9), c.Q)     # ...nudged off them, and not creased
    m = trimesh.creation.box((40, 40, 40))
    m.apply_translation((20, 20, 20))
    return c, m


def test_the_twelve_box_edges_are_found_and_only_them():
    c, m = box_and_cage()
    pairs, rep = K.sharp_pairs(c, m)
    assert len(pairs) == 12 * 4, rep                         # four cage edges along each of the 12 edges
    mid = (c.V[pairs[:, 0]] + c.V[pairs[:, 1]]) / 2
    on = (np.isclose(mid, 0, atol=6) | np.isclose(mid, 40, atol=6)).sum(1)
    assert (on >= 2).all()                                   # each lies on an edge of the box (two coordinates at an extreme)


def test_snapping_puts_the_crease_on_the_box_edge():
    from loadpath.subd import Cage
    c, m = box_and_cage()
    pairs, rep, snapped = K.sharp_pairs(c, m, snap=True)
    vs = np.unique(pairs)
    x = snapped.V[vs]
    assert (np.isclose(x, 0, atol=1e-6) | np.isclose(x, 40, atol=1e-6)).sum(1).min() >= 2
    assert len(snapped.sharp) == len(pairs)


def test_a_smooth_mesh_has_no_hard_edges():
    c, _ = box_and_cage()
    pairs, rep = K.sharp_pairs(c, trimesh.creation.icosphere(3, 20.0))
    assert len(pairs) == 0


def test_min_chain_drops_fragments():
    c, m = box_and_cage()
    assert len(K.sharp_pairs(c, m, min_chain=48)[0]) == 48         # the twelve edges meet at corners: one chain of 48
    assert len(K.sharp_pairs(c, m, min_chain=49)[0]) == 0


def test_taper_fades_an_open_chain_and_leaves_a_closed_loop_alone():
    from loadpath.subd import Cage
    chain = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
    lv = K.taper(chain, 10, steps=3).levels
    assert lv.tolist() == [1, 2, 3, np.inf, 3, 2, 1]
    loop = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    assert np.isinf(K.taper(loop, 10, steps=3).levels).all()
    assert (K.taper(chain, 10, steps=0).levels == np.inf).all()


def test_a_fading_crease_leaves_a_smoother_surface_than_a_dart():
    import collections
    from loadpath.subd import Cage, Hierarchy
    c = cube_cage(False, 2)
    cand = [i for i, (a, b) in enumerate(c.E) if abs(c.V[a, 0] - c.V[:, 0].max()) < 4 and abs(c.V[b, 0] - c.V[:, 0].max()) < 4]
    adj = collections.defaultdict(list)
    for a, b in c.E[cand]:
        adj[a].append(b); adj[b].append(a)
    path = [[v for v in adj if len(adj[v]) >= 2][0]]
    for _ in range(4):
        path.append([v for v in adj[path[-1]] if v not in path][0])
    pairs = np.array(list(zip(path[:-1], path[1:])))

    def worst_angle(cc):
        H = Hierarchy(cc, 4)
        L, Q = H.limit(), H.fine.Q
        n = np.cross(L[Q[:, 2]] - L[Q[:, 0]], L[Q[:, 3]] - L[Q[:, 1]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        seen, worst = {}, 0.0
        for f, q in enumerate(Q):
            for k in range(4):
                key = tuple(sorted((q[k], q[(k + 1) % 4])))
                if key in seen:
                    worst = max(worst, float(np.degrees(np.arccos(np.clip(n[f] @ n[seen[key]], -1, 1)))))
                seen[key] = f
        return worst
    dart = worst_angle(Cage(c.V, c.Q, sharp=K.taper(pairs, c.n, 0)))
    fade = worst_angle(Cage(c.V, c.Q, sharp=K.taper(pairs, c.n, 3)))
    assert fade < 0.5 * dart, (fade, dart)


def test_a_fading_crease_exports_as_exact_patches_with_a_clean_grade():
    """The cage is subdivided until the fading levels have run out, so every face is an exact bicubic."""
    import collections
    import tempfile
    from loadpath import cagestep as G
    from loadpath.subd import Cage
    c = cube_cage(False, 2)
    cand = [i for i, (a, b) in enumerate(c.E) if abs(c.V[a, 0] - c.V[:, 0].max()) < 4 and abs(c.V[b, 0] - c.V[:, 0].max()) < 4]
    adj = collections.defaultdict(list)
    for a, b in c.E[cand]:
        adj[a].append(b); adj[b].append(a)
    path = [[v for v in adj if len(adj[v]) >= 2][0]]
    for _ in range(4):
        path.append([v for v in adj[path[-1]] if v not in path][0])
    pairs = np.array(list(zip(path[:-1], path[1:])))
    cc = Cage(c.V, c.Q, sharp=K.taper(pairs, c.n, 3))
    r = G.cage_to_step(cc, Path(tempfile.mkdtemp()) / "f.step", layout="cage", grade=True)
    assert r["valid"] and r["subdividedForFadingCreases"] == 2
    assert r["deviation"]["regularMax"] < 1e-9
    assert r["classA"]["worst"]["kink"] < 1.0 and r["classA"]["worst"]["G1"] < 0.1
