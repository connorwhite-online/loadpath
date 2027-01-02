"""A split shell's lip as it is left: its pieces, their ends, and what it carries in a drop on its edge (loadpath/lipruns.py)."""
# ci-group: products
import numpy as np
import pytest

from loadpath import lipruns, shells
from loadpath.shapes import manifold_from_trimesh, shape_from_spec

T, C, W, H = 1.6, 0.3, 1.2, 1.5
BOX = shape_from_spec({"type": "box", "min": [-30, -20, -10], "max": [30, 20, 10]})        # the lip's middle at x = +-27.5, y = +-17.5


def made(gaps, cut=None, body=BOX, mouths=()):
    """(what finish leaves, its line, what stands of it), for a lip with `gaps` cut out of it."""
    cut = cut or shells._Cut([0, 0, 1], 0.0)
    (u0, u1), (v0, v1), _ = cut.footprint(body, pad=0.3)
    U, V = np.arange(u0, u1 + 0.15, 0.15), np.arange(v0, v1 + 0.15, 0.15)
    rows = lipruns.lines(shells._across(body, cut, T, C, H, U, V), U, V, W)
    lip, room = (manifold_from_trimesh(shells._lip_mesh(body, cut, T, C, W, H, 1.5, gaps, r)) for r in (False, True))
    lip, (room,), stands = lipruns.finish(lip, [room], rows, cut, W, H, T + C, mouths=mouths)
    return lip, room, rows, stands, cut


@pytest.mark.parametrize("cut", [None, shells._Cut.plane_axis(2, 1, 0.0), shells._Cut.plane_axis(2, 1, 0.0).flipped()])
def test_every_piece_ends_square_and_no_stub_is_left(cut):
    """A watch's lip stood in eight pieces, one between two breaks 2 mm apart; a puck's ended in three different chamfers."""
    gaps = [{"type": "box", "min": [-3, 15, -9], "max": [3, 21, 9]}, {"type": "box", "min": [5, 15, -9], "max": [9, 21, 9]},
            {"type": "cylinder", "p0": [-27, -17, -9], "p1": [-27, -17, 9], "r": 4.0}]
    lip, room, rows, stands, cut = made(gaps, cut)
    got = lipruns.read(rows, stands, cut, W, H)
    assert got["pieces"] == 2 == len(lip.decompose()) and got["shortest"] > 50 and 0.85 < got["cover"] < 0.9
    up = lip if cut.n[2] > 0 else lip.mirror((0, 0, 1))
    for z in (0.3, 1.2):
        pts = np.vstack(up.slice(z).to_polygons())
        for end, along in ((pts[(pts[:, 1] > 15) & (pts[:, 0] < 0) & (pts[:, 0] > -4)], 0), (pts[(pts[:, 0] < -25) & (pts[:, 1] < 0)], 1)):
            tip = end[end[:, along].max() - end[:, along] < 0.02] if along == 0 else end[end[:, along] - end[:, along].min() < 0.02]
            assert np.ptp(tip[:, 1 - along]) == pytest.approx(W, abs=0.06)                   # one flat across the whole thickness
    assert (lip ^ room).volume() > 0.4 * lip.volume()                                        # its room goes with it
    assert made([{"type": "box", "min": [-40, -40, -9], "max": [40, 16, 9]}])[1] is not None
    # nothing under a hundredth is left where two cuts nearly meet (a strip 0.01 mm wide stood up a desk hub's lip's corner)
    assert lip.simplify(5e-3).num_tri() > 0.97 * lip.num_tri()


def test_it_says_where_each_end_is_and_a_bite_there_is_seen():
    """`rimcheck.lip_ends` guessed the ends from the snaps; a break is now ended square wherever it falls, and each end is read."""
    import manifold3d as m3d

    from loadpath.rimcheck import lip_ends
    from loadpath.shapes import trimesh_from_manifold
    lip, _room, rows, stands, cut = made([{"type": "box", "min": [-3, 15, -9], "max": [3, 21, 9]},
                                          {"type": "cylinder", "p0": [-27, -17, -9], "p1": [-27, -17, 9], "r": 4.0}])
    wall = m3d.Manifold.cube([60, 40, 10]).translate([-30, -20, -10]) - m3d.Manifold.cube([60 - 2 * T, 40 - 2 * T, 10]).translate([-30 + T, -20 + T, -10 + T])
    at = [{"id": str(i), **e} for i, e in enumerate(lipruns.ends(rows, stands, cut, W, C))]
    whole = lip_ends(trimesh_from_manifold(wall + lip), at)
    assert len(at) == 4 == len(whole) and all(r["ok"] for r in whole), whole
    p = np.add(at[0]["at"], np.multiply(at[0]["inward"], 0.3))
    bitten = lip_ends(trimesh_from_manifold(wall + lip - m3d.Manifold.sphere(0.5, 24).translate(p.tolist())), at)
    assert [r["ok"] for r in bitten].count(False) == 1


def test_a_lip_does_not_turn_in_beside_an_opening():
    """Beside a watch's button the lip followed the hole's own sides 3 mm into the watch, a hook at each end."""
    hole = {"type": "box", "min": [25, -6, -9], "max": [35, 6, 9]}
    body = shape_from_spec({"type": "subtract", "shapes": [{"type": "box", "min": [-30, -20, -10], "max": [30, 20, 10]}, hole]})
    def inmost(mouths):
        lip, *_ = made([], body=body, mouths=mouths)
        v = np.array(lip.to_mesh().vert_properties)[:, :3]
        mid = np.vstack(lip.slice(0.7).to_polygons())
        mid = mid[(mid[:, 0] > 20) & (mid[:, 1] > 0) & (mid[:, 1] < 15)]
        tip = mid[mid[:, 1] < mid[:, 1].min() + 0.08, 0]                         # (the end, square to 3 degrees: it came to a point there)
        return float(v[(v[:, 0] > 10) & (np.abs(v[:, 1]) < 15), 0].min()), float(np.abs(v[v[:, 0] > 20, 1]).min()), float(np.ptp(tip))
    hooked, clean = inmost(()), inmost([shape_from_spec(hole)])
    assert hooked[0] < 24.0                                                     # the lip's own inner face is at 26.9
    assert clean[0] > 26.8 and 6.0 <= clean[1] < 9.0 and clean[2] == pytest.approx(W, abs=0.06)


def test_a_whole_lip_bends_by_the_formula_it_is_sized_with():
    _lip, _room, rows, stands, cut = made([])
    got = lipruns.read(rows, stands, cut, W, H, 100.0, [0, 0, 0], 30.0)
    assert got["pieces"] == 1 and got["cover"] == 1.0 and "open" not in got
    assert got["safetyFactor"] == pytest.approx(30.0 * W ** 2 * 35.0 / (6 * 100.0 * H), rel=0.04)      # the short side alone, 35 mm


def test_a_lip_at_one_end_of_a_side_takes_the_push_as_statics_says():
    """Two stretches of a side, 2 mm and 6 mm, the push in line with the middle of the first: it takes all of it. And a push
    with nothing of the lip in its way has nothing to lean on."""
    y = np.arange(-10, 10, 0.1)
    P = np.column_stack([np.full(len(y), 20.0), y])
    N = np.tile([1.0, 0.0], (len(y), 1))
    on = (y < -8) | (y > 4)
    p = lipruns._leans(P[on] - [0, -9.05], N[on], np.full(on.sum(), 0.1), np.array([-1.0, 0.0]))
    first = y[on] < -8
    assert p[first].sum() * 0.1 == pytest.approx(1.0, abs=0.02) and p[~first].max() < 0.02
    assert lipruns._leans(P[on], N[on], np.full(on.sum(), 0.1), np.array([1.0, 0.0])) is None
    assert lipruns._leans(P[on] - [0, 30.0], N[on], np.full(on.sum(), 0.1), np.array([-1.0, 0.0])) is None


def test_the_shortest_piece_is_where_a_push_at_one_place_stops_spreading():
    """Solid cells, a lip four times as tall as thick: the root's bending under 1 N on a long one is the plate's 0.509 less
    what its thickness spreads it, and a piece as long as its height takes twice that."""
    from loadpath.fem import HexMesh
    from loadpath.snapfit import _grid, _solve

    def root(L, h=4.0, w=1.0, c=3):
        s = w / c
        n = (round(h / s), round(L / s), c)
        ijk = _grid(*n)
        m = HexMesh(ijk, s, np.zeros(3))
        X = m.node_xyz
        fixed = np.zeros((m.n_nodes, 3), bool)
        fixed[X[:, 0] < 0.5 * s] = True
        edge = np.flatnonzero((X[:, 0] > h - 0.5 * s) & (np.abs(X[:, 1] - L / 2) < 0.6 * w) & (np.abs(X[:, 2] - s) < 0.1 * s))
        r = _solve(m, 0.35, 2000.0, fixed.ravel(), {2: (edge, -0.001)}, steps=1)
        row = (ijk[:, 2] == c - 1) & (ijk[:, 0] == 1)
        strain = float(np.asarray(r.strain)[row].max()) * c / (c - 1)
        return strain * 2000.0 * w * w / 6 / (1 - 1.5 * s / h) / abs(r.history[-1]["reaction"][2])
    long, short = root(24.0), root(4.0)
    assert 0.8 * lipruns.HELD < long < 1.05 * lipruns.HELD and short == pytest.approx(1.0, rel=0.12)
    assert lipruns.shortest(1.65, 1.2) == pytest.approx(3.24, abs=0.01) and lipruns.shortest(0.5, 1.2) == 1.2


def test_a_sharp_corner_drawn_round_is_no_break():
    """A development board's lip, 0.8 mm thick beside its parts, came apart at the corner of its case."""
    w, h = 0.8, 1.3
    part = shape_from_spec({"type": "box", "min": [-25, -17, -9], "max": [25, 15, 9]})
    cut = shells._Cut([0, 0, 1], 0.0)
    grid = shells._lip_grid(BOX, cut, T, C, h)
    m = shells._lip_mesh(BOX, cut, T, C, w, h, 1.5, [], False, bodies=[(part, True)], grid=grid)
    rows = lipruns.lines(grid[2], *grid[:2], w)
    _lip, _others, stands = lipruns.finish(manifold_from_trimesh(m), [], rows, cut, w, h, T + C)
    assert lipruns.read(rows, stands, cut, w, h)["cover"] == 1.0


def test_a_lip_is_two_outlines_carried_straight():
    """Off its grid a desk hub's lip came with faces 0.02 mm out of plane, slivers up its ends and nicks 0.14 deep under one: 20 creases in
    the STEP of its base."""
    import manifold3d as m3d
    lip, _room, _rows, _stands, cut = made([{"type": "box", "min": [-3, 15, -9], "max": [3, 21, 9]},
                                            {"type": "cylinder", "p0": [-27, -17, -9], "p1": [-27, -17, 9], "r": 4.0}])
    from loadpath.shapes import trimesh_from_manifold
    m = trimesh_from_manifold(lip)
    assert (np.abs(m.face_normals).max(axis=1)[m.area_faces > 1e-4] > 1 - 1e-6).all()      # a box's lip: every face square
    block = m3d.Manifold.cube([8, 1.2, 1.66]) + m3d.Manifold.cube([8, 1.9, 1.5]).translate([0, 0, -1.5])
    nick = sum((m3d.Manifold.cylinder(1.5, 0.2, circular_segments=12).translate([-0.08, y, -1.5]) for y in (1.5, 1.75)), m3d.Manifold())
    flat = shells._Cut([0, 0, 1], 0.0)
    (got,), drawn = lipruns.straight([block - nick], flat)
    assert drawn and got.num_tri() < 40 and abs(got.volume() - block.volume()) < 1e-3
    ball = m3d.Manifold.sphere(3.0, 32)                                                        # nothing carried straight: as it was
    assert lipruns.straight([ball], flat) == ([ball], False)
    disc = m3d.Manifold.cylinder(3, 20, circular_segments=400) - m3d.Manifold.cylinder(3, 18.8, circular_segments=400)
    (ring,), drawn = lipruns.straight([disc.translate([0, 0, -1])], flat)
    assert drawn and abs(ring.volume() - disc.volume()) < 0.01 * disc.volume() and ring.num_tri() < disc.num_tri()


def test_the_lips_room_runs_on_past_its_ends():
    """Cut where the lip is, the room left the other half's wall standing against the lip's ends: a room sensor's halves jammed."""
    import trimesh

    from loadpath.shells import _past_ends
    w, c = 1.0, 0.45
    room = trimesh.creation.box(bounds=[[0, 0, -0.05], [w + 2 * c, 20, 1.95]])
    ends = [{"at": [0, y, 0], "along": [0, d, 0], "inward": [1, 0, 0], "into": [0, 0, -1]} for y, d in ((0, 1), (20, -1))]
    got = _past_ends(room, ends, w, c)
    assert got.is_watertight and got.bounds == pytest.approx(np.array([[0, -c, -0.05], [w + 2 * c, 20 + c, 1.95]]))
    assert got.volume == pytest.approx((w + 2 * c) * (20 * 2 + 2 * c * 1.95))


def test_what_hangs_from_the_other_half_inside_this_ones_wall_stops_a_slide_too():
    """A pocket case's lid hangs four stiff straps inside its base's walls. Its lip, cut back beside them so the walls can open, was read
    as if nothing else stopped the lid sliding across."""
    _lip, _room, rows, stands, cut = made([{"type": "box", "min": [-40, -40, -9], "max": [-20, 40, 9]}])      # none along the wall at -x
    load = dict(load=20.0, at=[0.0, 0.0, 0.0], strength=40.0)
    bare = lipruns.read(rows, stands, cut, W, H, **load)
    assert [1.0, 0.0, 0.0] in bare["open"]
    there = lipruns.read(rows, stands, cut, W, H, **load, straps=[([[28.4, y, 0.0], [28.4, y + 9.0, 0.0]], [-1.0, 0.0, 0.0]) for y in (-14.0, 5.0)])
    assert "open" not in there and there["safetyFactor"] > 0 and there["runs"] == bare["runs"]
    # on the side where the lip already leans on the other wall it adds nothing the first way
    same = lipruns.read(rows, stands, cut, W, H, **load, straps=[([[-28.4, -4.0, 0.0], [-28.4, 4.0, 0.0]], [1.0, 0.0, 0.0])])
    assert [1.0, 0.0, 0.0] in same["open"]
