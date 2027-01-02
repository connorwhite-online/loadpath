"""
Where generated members meet drawn (preserved) shapes (2026-11-21, after
the held-out parts came out with "weird transitions galore" at their bosses,
pads and keep-outs):

- the mesh never stands proud of a drawn shape: the field holds each at its
  own surface, so the exact union shows the drawn face itself, not a
  patchwork of it and a cell-sized copy (reconstruct._drawn_level);
- a member meets a drawn shape in a fillet sized to the member, crossing the
  drawn face cleanly (reconstruct._stress_sized_k, DRAWN_INSET);
- a drawn face no member stands on (a boss's end face: a seat) stays clear
  of fillets (reconstruct._clear_free_faces);
- a pin bears on the drawn boss it passes through, not on the clearance
  past it, so no collar grows over the boss's end face (domain).
"""
import numpy as np
import trimesh

import loadpath.reconstruct as rc
from loadpath.domain import boundary_conditions, build_domain
from loadpath.reconstruct import reconstruct
from loadpath.shapes import Cylinder
from loadpath.spec import study_from_dict

LUG = {
    "name": "lug",
    "material": "petg",
    "process": {"type": "fdm"},
    "minMember": 2.4,
    "designSpace": [{"type": "box", "min": [-10, -10, 0], "max": [50, 10, 14]}],
    "preserve": [
        {"id": "boss-a", "shape": {"type": "cylinder", "center": [0, 0, 7], "axis": "z", "length": 14, "r": 7}},
        {"id": "boss-b", "shape": {"type": "cylinder", "center": [40, 0, 5], "axis": "z", "length": 10, "r": 6}},
    ],
    "keepOut": [
        {"id": "bore-a", "shape": {"type": "cylinder", "center": [0, 0, 7], "axis": "z", "length": 20, "r": 3.5}},
        # runs 3 mm past boss-b's top: clearance for the bolt
        {"id": "bore-b", "shape": {"type": "cylinder", "center": [40, 0, 5], "axis": "z", "length": 16, "r": 3}},
    ],
    "supports": [{"region": "bore-a"}],
    "loadCases": [{"name": "pull", "loads": [{"region": "bore-b", "force": [200, 0, 0]}]}],
    "goal": {"volumeFraction": 0.3},
    "resolution": {"pitch": 1.2},
}


def _capsule(p, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1) - r


def _lug():
    """The lug's domain and a design: one rod, 6 mm across, boss to boss."""
    st = study_from_dict(LUG)
    d = build_domain(st)
    c = d.mesh.elem_centers()
    x = np.clip(0.5 - _capsule(c, (0, 0, 5), (40, 0, 5), 3.0) / d.pitch, 0.0, 1.0)
    return st, d, np.where(d.preserve, 1.0, x)


def test_a_pin_bears_on_its_boss_not_the_clearance_past_it():
    st, d, _ = _lug()
    bc = boundary_conditions(st, d.mesh)
    z = d.mesh.node_xyz[bc.regions[1]][:, 2]
    assert z.max() < 10.0 + 0.5 * d.pitch + 1e-9
    # and nothing is pinned over the boss's end face
    c = d.mesh.elem_centers()
    over = (np.hypot(c[:, 0] - 40, c[:, 1]) < 7.0) & (c[:, 2] > 10.0)
    assert not np.asarray(d.preserve, bool)[over].any()


def test_drawn_faces_come_out_exact_and_clear():
    st, d, x = _lug()
    mesh, info = reconstruct(st, d, x)
    assert info["watertight"] and info["bodies"] == 1
    v = np.asarray(mesh.vertices)
    # boss-b's end face (z = 10) is a seat: nothing stands over it
    r = np.hypot(v[:, 0] - 40, v[:, 1])
    assert not ((r < 5.9) & (v[:, 2] > 10.0 + 1e-6)).any()
    # away from the rod, each boss's side is the drawn cylinder itself: no
    # cell-sized copy of it standing proud
    for cx, rad, top in ((0.0, 7.0, 14.0), (40.0, 6.0, 10.0)):
        side = (np.abs(v[:, 1]) > 4.5) & (np.abs(v[:, 0] - cx) < rad) & (v[:, 2] > 0.5) & (v[:, 2] < top - 0.5)
        rr = np.hypot(v[side, 0] - cx, v[side, 1])
        far = np.abs(v[side, 0] - cx) < 0.5 * rad    # the side facing away from the rod's axis
        assert np.all(rr[far] < rad + 0.05), (cx, rr[far].max())   # a cell is ~1 mm


def test_the_fillet_grows_with_the_member():
    """A fillet into a boss sized to the rod: a thicker rod gets a bigger
    one (tightest radius about a quarter of its thickness)."""
    from loadpath.reconstruct import _stress_sized_k

    step = 0.4
    n = 80
    ax = (np.arange(n) - n / 2) * step
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    for t in (3.0, 8.0):
        dm = np.hypot(X, Y) - 0.5 * t
        k = _stress_sized_k(dm, step, 1.0)
        assert abs(0.2526 * k[n // 2, n // 2, n // 2] - 0.25 * t) < 0.1 * t
    # into a boss 14 mm across the 3 mm rod keeps its own fillet: the boss's
    # thickness is not the member's, and away from the rod there is none
    rod, boss = np.hypot(Y, Z) - 1.5, np.hypot(X, Y) - 7.0
    k = _stress_sized_k(np.minimum(rod, boss), step, 1.0, boss)
    i, j = int(n / 2 + 7.4 / step), n // 2
    assert 0.2526 * k[i, j, j:j + 8].max() < 0.3 * 3.0
    assert k[int(n / 2 - 14.0 / step):n // 2, j, :].size and k[j, int(n / 2 + 7.0 / step), 4:20].max() < 0.1


def test_a_turned_pad_has_flat_faces():
    """A pad a hair off the axes (what a scan drafts) is read like a square one."""
    from loadpath.reconstruct import _flat_faces
    from loadpath.shapes import OrientedBox

    th = 1e-5
    R = np.array([[np.cos(th), np.sin(th), 0], [-np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    faces = _flat_faces(OrientedBox(np.zeros(3), np.array([10.0, 20.0, 2.0]), R[:2]))
    assert len(faces) == 6
    at, n, lateral = next(f for f in faces if f[1][2] > 0.99)
    assert abs(at[2] - 1.0) < 1e-9
    assert np.allclose(lateral(np.array([[0, 0, 5.0], [8.0, 0, 1.0]])), [0.0, 3.0], atol=1e-3)



PLATE = {"name": "plate", "material": "petg", "process": {"type": "fdm"}, "minMember": 2.4,
         "designSpace": [{"type": "box", "min": [-30, -15, 0], "max": [30, 15, 6]}],
         "keepOut": [
             {"id": "bore", "shape": {"type": "cylinder", "center": [-18, 0, 3], "axis": "z", "length": 12, "r": 2.2}},
             {"id": "slot", "shape": {"type": "box", "min": [5, -6, -2], "max": [15, 6, 8]}}],
         "supports": [{"region": "bore"}],
         "loadCases": [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [26, -15, 0], "max": [30, 15, 6]},
                                                  "force": [0, 0, -100]}]}],
         "goal": {"volumeFraction": 0.5}, "resolution": {"pitch": 1.0}}


def _sharp_rim(mesh, at, r, angle=50.0):
    """mm of mesh edge within r of `at` that turns more than `angle` degrees."""
    ang = mesh.face_adjacency_angles
    e = mesh.vertices[mesh.face_adjacency_edges]
    mid = e.mean(axis=1)
    near = np.linalg.norm(mid - np.asarray(at, float), axis=1) < r
    sharp = near & (np.degrees(ang) > angle)
    return float(np.linalg.norm(e[sharp, 0] - e[sharp, 1], axis=1).sum())


def test_keep_out_rims_are_rounded_to_the_member_and_bearing_rims_only_broken():
    """A keep-out cut exactly after meshing leaves a knife edge round its
    rim (2026-11-24, after the bike mount's phone side). Now it is cut in the
    field first (reconstruct._soft_cut): a free opening's rim is a round of
    about a quarter of the plate (Peterson's shoulder rule), a rim something
    bears on (the supported bore) only an edge break, so the bore keeps its
    bearing length."""
    import loadpath.reconstruct as rc

    st = study_from_dict(PLATE)
    d = build_domain(st)
    x = np.ones(d.mesh.n_elem)
    soft = rc.SOFT_CUT
    try:
        rc.SOFT_CUT = False
        hard, _ = reconstruct(st, d, x)
    finally:
        rc.SOFT_CUT = soft
    mesh, _ = reconstruct(st, d, x)
    def top(m, x):
        loc, _, _ = m.ray.intersects_location([[x, 0.0, 20.0]], [[0.0, 0.0, -1.0]])
        return float(loc[:, 2].max()) if len(loc) else 0.0

    def bore(m, z):
        loc, _, _ = m.ray.intersects_location([[-18.0, 0.0, z]], [[1.0, 0.0, 0.0]])
        return float(loc[:, 0].min() + 18.0)

    # The slot's rim (its face at x = 15, the plate's top at 5.8): exact, the
    # top ran on flat to within 0.6 mm of the face and dropped (5.25 mm at
    # 0.5 mm off it); now a round of about 1.5 mm, a quarter of the plate
    assert top(hard, 15.7) > 5.1, top(hard, 15.7)
    assert top(mesh, 15.7) < 5.0, top(mesh, 15.7)
    assert top(mesh, 16.5) < top(hard, 16.5) - 0.1
    assert abs(top(mesh, 20.0) - top(hard, 20.0)) < 0.05      # and nothing past it
    # the supported bore keeps its bearing: the same wall over its depth
    for z in (1.0, 2.0, 3.0, 4.0, 5.0):
        assert abs(bore(mesh, z) - bore(hard, z)) < 0.1, (z, bore(mesh, z), bore(hard, z))
    assert 0.0 < hard.volume - mesh.volume < 0.02 * hard.volume


def test_a_buried_boss_does_not_dent_the_leg_round_it():
    """A boss with a wall thinner than a cell, inside a leg one cell wider than it: its edge cells stay full, where
    their own level cut a notch between the wall and the leg's skin. Bare on one side, it stands at its own face."""
    from types import SimpleNamespace

    from loadpath.reconstruct import _drawn_level

    n, p = 15, 2.0
    d = SimpleNamespace(origin=np.zeros(3), pitch=p)
    c = 0.5 * n * p
    boss = Cylinder([c, c, -1.0], [c, c, 9.0], 6.05)
    xy = (np.arange(n) + 0.5) * p - c
    r = np.hypot(xy[:, None], xy[None, :])
    full = np.repeat((r < 9.0)[:, :, None], 4, 2).astype(float)
    assert np.allclose(_drawn_level(full, d, [boss])[full > 0], 1.0, atol=1e-6)
    bare = full * (np.abs(xy) < 2.0)[None, :, None] * (xy > 0)[:, None, None]
    bare = np.maximum(bare, np.repeat((r < 6.05)[:, :, None], 4, 2))
    got = _drawn_level(bare, d, [boss])
    rim = (r > 5.0) & (r < 6.5) & (xy < -2.0)[:, None]
    assert rim.any() and (got[rim] < 0.98).all()


def test_a_fillet_leaves_the_boss_with_no_slope():
    """The body stands a little inside a drawn boss, so a fillet's foot came through its side at an angle: a line to be
    seen all round. Mapped, it leaves the exact cylinder flat, and is untouched where it stands well off it."""
    from loadpath.reconstruct import _run_out, _run_out_on_cylinders

    # no slope where it starts, and no change of slope or curvature where it joins
    d = np.linspace(-1.0, 5.0, 6001)
    for d0, w in ((-0.35, 5.0), (0.5, 3.0)):
        p = _run_out(d, d0, w)
        g = np.gradient(p, d)
        assert (np.diff(p) > -1e-12).all() and np.interp(d0 + 0.002, d, g) < 0.03
        assert abs(np.diff(g)).max() < 0.01 and abs(np.interp(d0 + w - 0.002, d, np.gradient(g, d))) < 0.03
    step, r = 0.5, 10.0
    boss = Cylinder([0, 0, 0], [0, 0, 40.0], r)
    th, z = np.meshgrid(np.linspace(0, np.pi, 160), np.linspace(8, 32, 60), indexing="ij")
    rise = np.maximum(r * th - 8.0, 0.0)                       # flat inside the boss, then a member's fillet
    rho = r - 0.75 * step + 0.006 * rise**3
    n = z.shape[1]
    a = (np.arange(z.shape[0] - 1)[:, None] * n + np.arange(n - 1)).ravel()
    m = trimesh.Trimesh(np.c_[(rho * np.cos(th)).ravel(), (rho * np.sin(th)).ravel(), z.ravel()],
                        np.r_[np.c_[a, a + n, a + 1], np.c_[a + 1, a + n, a + n + 1]], process=False)

    def foot(mesh):
        h = np.linalg.norm(mesh.vertices[:, :2], axis=1).reshape(z.shape)[:, 30] - r
        k = int(np.argmax(h > 0))
        return h, float(np.degrees(np.arctan2(h[k] - h[k - 1], r * (th[k, 0] - th[k - 1, 0]))))

    h0, before = foot(m)
    h1, after = foot(_run_out_on_cylinders(m, [boss], step))
    assert before > 8.0 and after < 2.5, (before, after)
    assert np.allclose(h1[h0 > 4.6 * step], h0[h0 > 4.6 * step])
    assert (h1[r * th[:, 0] < 7.0] < 0).all()                  # and no film over the bare side


def test_a_fillets_foot_gets_the_triangles_it_turns_over():
    """Bent onto its boss with the triangles it had, a fillet's foot was a row of flakes (the arm link's small boss): the facets
    meet closer to flat with the edges it turns along cut, and no more are added than are allowed."""
    from loadpath.reconstruct import _run_out_on_cylinders

    step, r = 0.5, 10.0
    boss = Cylinder([0, 0, 0], [0, 0, 20.0], r)
    th, z = np.meshgrid(np.linspace(0, np.pi, 60), np.linspace(4, 16, 24), indexing="ij")
    rho = r - 0.75 * step + 0.03 * np.maximum(r * th - 8.0 - 0.1 * z, 0.0) ** 3
    n = z.shape[1]
    a = (np.arange(z.shape[0] - 1)[:, None] * n + np.arange(n - 1)).ravel()
    at, faces = np.c_[(rho * np.cos(th)).ravel(), (rho * np.sin(th)).ravel(), z.ravel()], np.r_[np.c_[a, a + n, a + 1], np.c_[a + 1, a + n, a + n + 1]]

    def turn(most):
        m = _run_out_on_cylinders(trimesh.Trimesh(at, faces, process=False), [boss], step, most)
        h = np.linalg.norm(m.triangles_center[:, :2], axis=1)[m.face_adjacency].max(axis=1) - r
        return len(m.faces), float(np.degrees(m.face_adjacency_angles[(h > 0) & (h < 4 * step)]).max())
    (k0, before), (k1, after) = turn(len(faces)), turn(np.inf)
    assert k0 == len(faces) < k1 and after < 0.7 * before, (k0, before, k1, after)


def test_density_shed_by_a_boss_is_not_meshed_as_grown_material():
    """A boss that touches the design box, a leg grown off its other side: the filter leaves the cells beside the boss part full, over
    half at the box, and its side was carried on through the box: both came out as a raised pad cut flat (arm link's shoulder boss, 1 mm
    proud)."""
    boss = {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 24, "r": 16}
    st = study_from_dict({
        "name": "shed", "material": "pa12", "minMember": 3.0, "designSpace": [{"type": "box", "min": [-16, -18, -12], "max": [60, 18, 12]}],
        "preserve": [{"id": "boss", "shape": boss}], "supports": [{"shape": {**boss, "r": 8}}],
        "loadCases": [{"name": "p", "loads": [{"shape": {"type": "box", "min": [56, -18, -12], "max": [60, 18, 12]}, "force": [0, 0, -50]}]}],
        "resolution": {"pitch": 1.95}})
    d = build_domain(st)
    c = d.mesh.elem_centers()
    leg = (c[:, 0] > 0) & (np.abs(c[:, 1]) < 8)
    shed = rc._filter_shed(d, 3.0, [r.shape for r in st.preserve])[tuple(d.mesh.elem_ijk.T)]
    assert shed[~d.preserve].max() > 0.5
    mesh, _ = rc.reconstruct(st, d, np.where(d.preserve | leg, 1.0, shed))
    t = np.radians(np.arange(120.0, 241.0, 2.0))
    out = np.column_stack([np.cos(t), np.sin(t), np.zeros(len(t))])
    for z in (-10.0, 0.0, 10.0):
        hit, _, _ = mesh.ray.intersects_location(30 * out + [0, 0, z], -out, multiple_hits=False)
        assert len(hit) == len(t) and np.abs(np.hypot(hit[:, 0], hit[:, 1]) - 16.0).max() < 0.05


def test_a_loaded_face_nobody_drew_stays_flat():
    """A shelf on a drawn boss, its top pinned because a load presses it, on the grid's planes: that skin is the part, not what the
    filter sheds round the boss. Taken for it, the wall bracket's shelf came out dished 0.6 mm, 1.6 at worst."""
    st = study_from_dict({
        "name": "shelf", "material": "pla", "minMember": 4.0, "designSpace": [{"type": "box", "min": [0, -15, -40], "max": [60, 15, 0]}],
        "preserve": [{"id": "boss", "shape": {"type": "cylinder", "center": [3, 0, -20], "axis": "x", "length": 6, "r": 6}}],
        "supports": [{"region": "boss"}],
        "loadCases": [{"name": "s", "loads": [{"shape": {"type": "box", "min": [10, -16, -1.5], "max": [61, 16, 1]}, "force": [0, 0, -50]}]}],
        "resolution": {"pitch": 1.6}})
    d = build_domain(st)
    c = d.mesh.elem_centers()
    post = (np.abs(c[:, 1]) < 5) & (c[:, 0] < 14)
    mesh, _ = rc.reconstruct(st, d, np.where(d.preserve | post, 1.0, 0.0))
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(16, 56, 9), np.linspace(-12, 12, 7)))
    hit, _, _ = mesh.ray.intersects_location(np.column_stack([x, y, 0 * x + 5]), np.tile([0.0, 0, -1], (len(x), 1)), multiple_hits=False)
    assert len(hit) == len(x) and np.abs(hit[:, 2]).max() < 0.05
