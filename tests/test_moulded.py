# ci-group: step
"""Moulded parts drawn exactly and sized from their loads (loadpath/moulded.py)."""
import math

import numpy as np
import pytest

pytest.importorskip("shapely")
from loadpath import moulded as M  # noqa: E402

PIN = {"type": "cylinder", "axis": "z", "length": 14, "r": 4}
LINK = {
    "name": "link", "designSpace": [{"type": "box", "min": [-10, -10, -5], "max": [50, 10, 5]}],
    "keepOut": [{"id": "root", "shape": {**PIN, "center": [0, 0, 0]}}, {"id": "tip", "shape": {**PIN, "center": [40, 0, 0]}}],
    "supports": [{"region": "root"}], "loadCases": [{"name": "down", "loads": [{"region": "tip", "force": [0, -60, 0]}]}],
    "material": {"name": "pa66-gf30", "E": 7200, "nu": 0.35, "strength": 130, "density": 1.36},
    "goal": {"safetyFactor": 3.0, "maxDeflection": 0.25}, "minMember": 2.0}


def _check(solid, tmp_path, resin):
    import build123d as b
    from loadpath.dfm_process import check

    f = str(tmp_path / "part.step")
    b.export_step(solid, f)
    return check(f, "moulding", material=resin, pull=(0, 0, 1))


def test_hull_touches_every_circle_and_bends_inward():
    rings = [(0, 0, 6), (60, 0, 8), (0, 45, 6)]
    for offsets in ((), (-3, 2, -4)):
        _, room = M._outline(*M.hull(rings, offsets))
        for x, y, r in rings:
            from shapely.geometry import Point

            assert room.exterior.distance(Point(x, y)) == pytest.approx(r, abs=1e-3)
    assert room.area < M._outline(*M.hull(rings))[1].area


def test_an_inside_corner_is_the_tools_radius():
    """A square cell comes back as four lines and four exact quarter circles."""
    t = M.Tray([(0, 0), (30, 0), (30, 30), (0, 30)], 2.0, 10, corner=2.5)
    (cell,), _ = M._cells(t, 1.2, 2.0, 1.0)
    kinds = [e[0] for e in cell[0]]
    assert kinds.count("line") == 4 and kinds.count("arc") == 4
    for e in cell[0]:
        if e[0] == "arc":
            chord = np.linalg.norm(np.subtract(e[3], e[1]))
            assert chord == pytest.approx(math.sqrt(2.0), abs=1e-9)


def test_a_ribbed_cover_is_mouldable(tmp_path):
    pytest.importorskip("build123d")
    t = M.Tray([(0, 0), (70, 0), (70, 50), (0, 50)], 3.0, 12, corner=6, ribs=[((1.5, 25), (68.5, 25)), ((35, 1.5), (35, 48.5))],
               bosses=[M.Boss(17, 12, 4, 4 + 3.6)])
    s = M.build(t)
    assert s.is_valid and len(s.solids()) == 1
    r = _check(s, tmp_path, "abs")
    assert r["makeable"] and not r["counts"].get("rib") and not r["counts"].get("undercut"), r["findings"]


def test_walls_both_sides_of_the_wall_part_at_its_middle(tmp_path):
    pytest.importorskip("build123d")
    b = M.brief(LINK)
    t = M.lever(b, 2.0, two=True)
    s = M.build(t)
    assert s.is_valid and len(s.solids()) == 1
    assert s.bounding_box().max.Z - s.bounding_box().min.Z == pytest.approx(10.0, abs=1e-6)
    r = _check(s, tmp_path, "nylon")
    assert r["makeable"], r["findings"]
    # the wall model holds the same material
    q = M.Quick(b)
    vol = q.share(q.depth(t)).sum() * q.w ** 3
    assert vol == pytest.approx(s.volume, rel=0.04)


def test_ribs_that_pile_up_are_cored():
    """Eight ribs to one point make a lump thicker than the wall under it; the ring that replaces it is no thicker than
    a plain square crossing, which is left alone."""
    pytest.importorskip("build123d")
    shapely = pytest.importorskip("shapely")
    w, middle = 2.8, shapely.Point(30, 30)
    star = [((30.0, 30.0), (30.0 + 28.5 * x, 30.0 + 28.5 * y)) for x, y in
            ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))]

    def thickest(ribs, rings):
        t = M.Tray([(0, 0), (60, 0), (60, 60), (0, 60)], w, 8.0, ribs=ribs, bosses=rings)
        assert M.build(t).is_valid
        held = middle.buffer(8).difference(M._cells(t, 0.6 * w, w, 0.26 * w)[1])
        for r in rings:
            held = held.difference(middle.buffer(r.bore / 2))
        return 2 * shapely.maximum_inscribed_circle(held, 0.01).length

    cross = [star[i] for i in (0, 2, 4, 6)]
    assert not M.cores(cross, 0.6 * w)
    ring = M.cores(star, 0.6 * w, gap=0.55 * w)
    assert len(ring) == 1 and ring[0].blind
    plain = thickest(cross, [])
    assert thickest(star, []) > 1.3 * plain and thickest(star, ring) < 1.02 * plain


@pytest.mark.parametrize("seed", [2, 18, 57])
def test_awkward_ribs_still_draw(seed):
    """Ribs into corners, along a skirt and past a boss: three layouts that once broke the corner finder."""
    pytest.importorskip("build123d")
    g = np.random.default_rng(seed)
    ends = lambda: (g.uniform(0, 80), 0.0) if g.uniform() < 0.5 else (g.uniform(0, 80), 60.0)
    ribs = [((0.0, g.uniform(0, 60)), ends()) for _ in range(3)] + [(ends(), (80.0, g.uniform(0, 60))) for _ in range(2)]
    s = M.build(M.Tray([(0, 0), (80, 0), (80, 60), (0, 60)], 2.5, 12, ribs=ribs, bosses=[M.Boss(30, 28, 5, 8)]))
    assert s.is_valid and len(s.solids()) == 1


def test_least_wall_leaves_a_rib_that_fills():
    w = M.least_wall("abs", 10.0)
    assert 0.6 * w - 2 * 10 * math.tan(math.radians(1.0)) == pytest.approx(1.143)


def test_a_bore_across_the_pull_is_refused():
    bad = {**LINK, "keepOut": LINK["keepOut"] + [{"id": "cable", "shape": {**PIN, "axis": "x", "center": [20, 0, 0]}}]}
    with pytest.raises(ValueError, match="cable"):
        M.brief(bad)
    assert len(M.brief({**LINK, "designSpace": [{"type": "box", "min": [-10, -10, -5], "max": [50, 10, 5]}]}).bores) == 2


def test_the_search_ends_on_its_goals_and_matches_tetrahedra():
    pytest.importorskip("build123d")
    b = M.brief(LINK)
    make = lambda x: M.lever(b, x[0], two=True)
    x = M.search(make, [2.6], [1.0], [2.9], b)
    q = M.Quick(b)
    d = q.depth(make(x))
    q.grid([d])
    use = q.read(d)[1]
    assert max(use.values()) <= 1.02 and (max(use.values()) > 0.9 or x[0] == pytest.approx(1.0))
    _, exact, _ = M.measure(make(x), b, 1.0)
    assert use["deflection down"] == pytest.approx(exact["deflection down"], rel=0.2)


def test_the_adjoint_agrees_with_a_step():
    b = M.brief(LINK)
    make = lambda w: M.lever(b, w, two=True)
    q = M.Quick(b)
    d, e = q.depth(make(2.0)), q.depth(make(2.05))
    q.grid([d, e])
    v, use, dv, du = q.read(d, [(e, 0.05)])
    v2, use2 = q.read(e)
    assert dv[0] == pytest.approx((v2 - v) / 0.05, rel=1e-6)
    assert du["deflection down"][0] == pytest.approx((use2["deflection down"] - use["deflection down"]) / 0.05, rel=0.25)
