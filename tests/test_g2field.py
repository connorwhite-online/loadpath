# ci-group: resurface
"""The generated surface on one spline field: curvature continuous, size kept, no facets to see."""
import numpy as np
import trimesh

from loadpath import g2field


def _rod(r=3.0, length=30.0, sides=24):
    """A rod of few sides with round ends."""
    return trimesh.creation.capsule(length, r, count=[sides, sides]).subdivide_to_size(1.5)


def test_the_field_keeps_a_rod_its_size_and_has_no_jump_in_curvature():
    m = _rod(sides=64)
    f = g2field.fit(m, 0.8, 0.8)
    P = f.project(m.vertices)
    mid = np.abs(P[:, 2] - m.bounds.mean(axis=0)[2]) < 12.0
    r = np.linalg.norm(P[mid, :2], axis=1)
    assert abs(r.mean() - 3.0) < 0.02 and np.ptp(r) < 0.03, (r.min(), r.max())
    got = g2field.read(f, P[mid], 0.1)
    assert got["jump"] < 0.005, got


def test_the_reading_finds_a_surface_that_is_only_tangent():
    """Flat into round of radius 2: tangent, with half a unit of curvature gained in no length at all."""
    class Stadium:
        def __call__(self, P, order=0):
            x, y = P[:, 0], P[:, 1]
            d = np.maximum(x, 0.0)
            r = np.hypot(d, y)
            n = np.stack([d / r, y / r, 0 * r], 1)
            H = np.zeros((len(P), 3, 3))
            t = np.stack([-n[:, 1], n[:, 0], 0 * r], 1)
            H += (np.where(x > 0, 1.0 / r, 0.0))[:, None, None] * t[:, :, None] * t[:, None, :]
            return (r - 2.0, n, H)[: order + 1]
        project = g2field.Field.project

    rng = np.random.default_rng(1)
    a = rng.uniform(-0.05, 0.05, 20000)                       # round the line where the two meet
    P = np.stack([a, np.full_like(a, 2.0), rng.uniform(-5, 5, len(a))], 1)
    assert g2field.read(Stadium(), P, 0.1)["jump"] > 0.3


def test_edges_are_cut_closed_and_only_where_marked():
    m = trimesh.creation.icosphere(1)
    for share in (0.0, 0.3, 1.0):
        E = m.edges_unique[np.random.default_rng(0).random(len(m.edges_unique)) < share] if share < 1 else m.edges_unique
        V, F = g2field.split(np.asarray(m.vertices), np.asarray(m.faces), E)
        out = trimesh.Trimesh(V, F, process=False)
        assert len(V) == len(m.vertices) + len(E) and len(F) == len(m.faces) + 2 * len(E)
        assert out.is_watertight and abs(out.volume - m.volume) < 1e-12 and (out.area_faces > 1e-6).all()


def test_settled_surface_shows_no_facets():
    m = _rod()
    was = np.percentile(np.degrees(m.face_adjacency_angles), 99)
    rep = g2field.settle(m, 1.0)
    now = np.percentile(np.degrees(m.face_adjacency_angles), 99)          # (the rest: needles at the rod's two poles)
    assert m.is_watertight and now < 0.5 * was, (was, now)
    n = trimesh.Trimesh(m.vertices, m.faces, process=False).vertex_normals
    a, b = m.edges_unique.T
    assert np.degrees(np.arccos(np.clip((n[a] * n[b]).sum(1), -1, 1))).max() < 1.5 * g2field.TURN
    assert rep["curvature"]["jump"] < 0.02, rep
    # cut off where it will be cut anyway, it is left alone
    from loadpath.shapes import Box

    h = _rod()
    few = len(h.faces)
    g2field.settle(h, 1.0, within=[Box([-9, -9, -99], [9, 9, h.bounds.mean(axis=0)[2]])])
    assert few < len(h.faces) < few + 0.6 * (len(m.faces) - few)


def test_no_face_passes_through_another():
    # a thin plate, one place of its top moved through its underside: the places round it go back to where they were, no others
    from loadpath.selfx import crossing_faces

    m = trimesh.creation.box([12, 12, 0.5]).subdivide_to_size(0.7)
    Q, F = np.asarray(m.vertices), np.asarray(m.faces)
    every = np.arange(len(F))
    moved = Q + [0, 0, 0.05]
    i = np.linalg.norm(Q - [0, 0, 0.25], axis=1).argmin()
    moved[i, 2] = -0.6
    assert len(crossing_faces(moved, F, every))
    X, back = g2field._unfold(moved, Q, F)
    assert not len(crossing_faces(X, F, every)) and np.allclose(X[i], Q[i])
    assert 0 < back < 0.3 * len(Q) and np.allclose(X[np.linalg.norm(Q - Q[i], axis=1) > 5], moved[np.linalg.norm(Q - Q[i], axis=1) > 5])


def test_a_part_that_is_the_drawn_shapes_throughout_has_no_curvature_to_read():
    from loadpath.shapes import Box

    # nothing of the rod lies inside the design space: every face is a drawn one, cut exact later
    assert g2field.settle(_rod(), 1.0, within=[Box([50, 50, 50], [60, 60, 60])])["curvature"] is None


def test_a_wall_that_leaned_enough_for_its_mould_still_does():
    # a wall leaning 2 degrees, one place near its top pushed out: the faces over and under it stay leaned, the rest moves
    m = trimesh.creation.box([12, 12, 12]).subdivide_to_size(1.0)
    Q, F = np.array(m.vertices), np.asarray(m.faces)
    Q[:, :2] *= 1.0 - np.tan(np.radians(2.0)) * (Q[:, 2:] + 6.0) / 6.0

    def wrong(X):
        n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        return (n[:, 2] < np.sin(np.radians(1.5)) * np.linalg.norm(n, axis=1)) & (Q[F][:, :, 2].max(axis=1) > -5.9)

    moved = Q + [0.05, 0, 0]
    i = np.linalg.norm(Q - [5.7, 0, 3.0], axis=1).argmin()
    moved[i, 0] += 0.1
    assert not wrong(Q).any() and wrong(moved).any()
    X, back = g2field._unfold(moved, Q, F, wrong=wrong)
    far = np.linalg.norm(Q - Q[i], axis=1) > 9
    assert not wrong(X).any() and 0 < back < 0.5 * len(Q) and np.allclose(X[far], moved[far])
