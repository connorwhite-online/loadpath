# ci-group: seats
"""What no cutter can make inside a milled part (interiormill): pockets, slots, bores and undercuts of known size, and a block a plain
cutter makes as drawn, which has nothing to say about it."""
import json

import numpy as np
import pytest

m3 = pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")
pytest.importorskip("shapely")

from loadpath.interiormill import read  # noqa: E402

BLOCK = m3.Manifold.cube((40, 30, 14))


def tm(m):
    q = m.to_mesh64()
    return trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts)


def box(size, at):
    return m3.Manifold.cube(size).translate(at)


def pocket(w, d, r, at, deep=50):
    """A pocket w by d with corners of radius r, its floor at `at`, open upward."""
    return m3.CrossSection.square((w - 2 * r, d - 2 * r)).offset(r, m3.JoinType.Round, circular_segments=96).extrude(deep).translate(
        (at[0] + r, at[1] + r, at[2]))


def bore(d, at, deep=50):
    return m3.Manifold.cylinder(deep, d / 2, d / 2, 96).translate(at)


def ball_slot(d, x, y0, y1, z):
    """A slot cut by a ball of diameter d, its middle at height z where the floor is round."""
    along = m3.Manifold.cylinder(y1 - y0, d / 2, d / 2, 96).rotate((-90, 0, 0)).translate((x, y0, z))
    ends = [m3.Manifold.sphere(d / 2, 96).translate((x, y, z)) + bore(d, (x, y, z)) for y in (y0, y1)]
    return along + ends[0] + ends[1] + box((d, y1 - y0, 20), (x - d / 2, y0, z))


def features(part, **kw):
    return read(tm(part), "6061-t6", walls=False, **kw)["features"]


def test_what_a_plain_cutter_makes_as_drawn_has_no_features():
    part = BLOCK - pocket(20, 24, 3, (3, 3, 2.5)) - ball_slot(4, 29, 8, 22, 6) - bore(2.5, (36, 15, 6))
    port = pocket(9, 3.2, 1.5, (0, 0, 0), 10).rotate((90, 0, 90)).translate((-5, 10, 6))            # through the wall, from -x
    assert features(part - port) == []


def test_narrow_corners_slots_and_bores_are_named_where_they_are_and_measured():
    part = (BLOCK - pocket(14, 24, 1, (3, 3, 4)) - box((1.2, 10, 20), (22, 10, 6)) - box((0.25, 10, 20), (27, 10, 6)) - bore(1.5, (32, 15, 4))
            - bore(0.8, (36, 15, 11)))
    got = features(part)
    corner = next(q for q in got if q["kind"] == "corner")
    assert corner["count"] == 4 and corner["verdict"] == "warn" and corner["from"] == "+z"
    assert corner["radius"] == pytest.approx(1.0, abs=0.05) and corner["depth"] == pytest.approx(10, abs=0.05)
    assert corner["left"] == pytest.approx(0.25 * (np.sqrt(2) - 1), abs=0.01)                     # of the 2.5 mm cutter's radius over the drawn one
    slots = sorted((q["width"], q["verdict"], q["at"][0]) for q in got if q["kind"] == "slot")
    assert [v for _, v, _ in slots] == ["fail", "warn"]                                           # 8 mm deep: 32 and 6.7 widths
    assert [w for w, _, _ in slots] == pytest.approx([0.25, 1.2], abs=0.02) and [x for *_, x in slots] == pytest.approx([27.1, 22.6], abs=0.1)
    holes = sorted((q["width"], q["verdict"], round(q["depth"])) for q in got if q["kind"] == "hole")
    assert holes[0] == (pytest.approx(0.8, abs=0.02), "fail", 3) and holes[1] == (pytest.approx(1.5, abs=0.02), "warn", 10)
    assert len(got) == 5


@pytest.mark.parametrize("cut, verdict, depth", [
    (pocket(31, 21, 4, (4.5, 4.5, 9), 1) + pocket(30, 20, 4, (5, 5, 4)), "warn", 0.5),          # a snap groove round a cup: a T-slot cutter's
    (pocket(8, 20, 3, (10, 5, 4)) + box((13, 14, 4), (10, 8, 5)), "fail", 5.0),                  # 5 mm under a lip with 8 mm of room
    (m3.Manifold.cylinder(60, 2, 2, 64, True).rotate((35, 0, 0)).translate((20, 15, 7)), "warn", None),       # a tilted bore: turn the part
])
def test_undercuts_by_the_room_beside_them(cut, verdict, depth):
    got = features(BLOCK - cut)
    assert [(q["kind"], q["verdict"]) for q in got] == [("undercut", verdict)], got
    if depth:
        assert depth - 0.05 <= got[0]["depth"] <= 1.45 * depth                                    # a groove round a corner is deeper across it
    else:
        assert np.abs(got[0]["tilt"]) == pytest.approx([0, np.sin(np.radians(35)), np.cos(np.radians(35))], abs=0.01)


def test_a_fin_under_the_metals_least_wall_fails():
    got = read(tm(BLOCK - (pocket(30, 20, 3, (5, 5, 4)) - box((0.3, 10, 20), (20, 10, 0)))), "6061-t6")
    assert [(q["kind"], q["verdict"]) for q in got["features"]] == [("wall", "fail")] and not got["ok"]
    assert got["features"][0]["width"] == pytest.approx(0.3, abs=0.05)


def test_a_milled_enclosure_half_is_read_by_default_and_a_printed_one_is_not(tmp_path):
    from loadpath.interior import _making, _Reading, product_from_enclosure
    half = tm(BLOCK - pocket(30, 20, 1, (5, 5, 4)))
    half.export(tmp_path / "half.stl")
    got = {}
    for name, how in (("milled", {"milling": {"axes": 3}}), ("printed", {"process": "sls"})):
        d = tmp_path / name
        d.mkdir()
        (d / "box.study.json").write_text(json.dumps({"name": "box", "material": "6061-t6" if name == "milled" else "pa12", **how}))
        p = product_from_enclosure(str(d), {"shell": str(tmp_path / "half.stl")})
        p["components"] = [{"id": "c", "shape": tm(box((4, 4, 4), (18, 13, 4)))}]
        got[name] = _making(_Reading(p, None))["rows"][0]
    assert got["milled"]["verdict"] == "warn" and got["milled"]["findings"][0]["kind"] == "corner" and got["milled"]["fix"]
    assert "findings" not in got["printed"]
