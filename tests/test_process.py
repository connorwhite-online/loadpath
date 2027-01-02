"""
Tests for the powder-bed polymer and resin process checks (processcheck.py),
the material cards and the process field. Small fixtures, under a minute.
Run: `python3 tests/test_process.py`.
"""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from loadpath.materials import MATERIALS, material_from_spec  # noqa: E402
from loadpath.processcheck import RULES, check_process, rules_for  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402


def _box(lo, hi):
    b = trimesh.creation.box(extents=np.subtract(hi, lo))
    b.apply_translation(np.add(lo, hi) / 2)
    return b


def _hollow(size=30.0, wall=3.0, hole=None, open_top=False):
    outer = _box((0, 0, 0), (size, size, size))
    top = size + 1 if open_top else size - wall
    part = outer.difference(_box((wall, wall, wall), (size - wall, size - wall, top)))
    if hole:
        c = trimesh.creation.cylinder(radius=hole / 2, height=4 * wall)
        c.apply_translation((size / 2, size / 2, size - wall / 2))
        part = part.difference(c)
    return part


def test_powder_trapped_and_narrow_exits():
    """A closed hollow keeps its powder; a 2 mm hole into it is a narrow
    exit (under SLS's 4 mm escape hole); an 8 mm hole clears it."""
    r = check_process(_hollow(), "sls", material="pa12")
    assert r["escape"]["enclosedCount"] == 1 and r["trappedVolumeMm3"] > 10_000, r["escape"]
    assert not r["ok"] and any("enclosed" in w for w in r["warnings"])
    r = check_process(_hollow(hole=2.0), "sls")
    assert r["escape"]["enclosedCount"] == 0 and r["escape"]["narrowExitCount"] == 1, r["escape"]
    r = check_process(_hollow(hole=8.0), "sls")
    assert r["trappedVolumeMm3"] == 0.0 and r["ok"], r
    # MJF asks for 5 mm: a 4.5 mm hole passes SLS and fails MJF
    assert check_process(_hollow(hole=4.6), "sls")["escape"]["narrowExitCount"] == 0
    assert check_process(_hollow(hole=4.6), "mjf")["escape"]["narrowExitCount"] == 1


def test_powder_warp_panels():
    """A long thin plate warps in SLS; the same plate 4 mm thick, a short
    one, or a solid block do not."""
    r = check_process(_box((0, 0, 0), (140, 40, 1.5)), "mjf", material="pa12")
    assert r["warp"]["maxSpan"] > 130 and r["warp"]["ok"] is False, r["warp"]
    assert any("warp" in w for w in r["warnings"])
    assert check_process(_box((0, 0, 0), (140, 40, 4)), "mjf")["warp"]["maxSpan"] == 0.0
    assert check_process(_box((0, 0, 0), (60, 40, 1.5)), "mjf")["warp"]["ok"] is True
    assert check_process(_box((0, 0, 0), (40, 40, 40)), "sls")["warp"]["panels"] == []
    # a case's ring, 130 x 100 and 12 tall, was read as a 132 mm plate: there is nothing in its middle
    ring = _box((0, 0, 0), (130, 100, 12)).difference(_box((1.6, 1.6, -1), (128.4, 98.4, 13)))
    assert check_process(ring, "mjf")["warp"]["panels"] == []


def test_thin_walls():
    """A 0.5 mm fin is under SLS's 0.8 mm minimum; at 1.2 mm it holds."""
    base = _box((0, 0, 0), (30, 20, 4))
    thin = trimesh.boolean.union([base, _box((10, 0, 4), (10.5, 20, 14))])
    ok = trimesh.boolean.union([base, _box((10, 0, 4), (11.2, 20, 14))])
    r = check_process(thin, "sls")
    assert r["walls"]["ok"] is False and r["walls"]["judgedWallMm"] < 0.8, r["walls"]
    assert r["walls"]["unformed"] and r["walls"]["unformed"][0]["reachMm"] > 5.0, r["walls"]
    assert check_process(ok, "sls")["walls"]["ok"] is True
    # the same fin on a part with far more material elsewhere fails the same
    # way (a percentile of wall thickness let it pass: the wrist link's bore
    # lips read p1 1.31 mm on a 30.7 g part, 0.57 on a 20.7 g one)
    big = trimesh.boolean.union([_box((0, 0, -30), (60, 50, 4)), _box((10, 0, 4), (10.5, 20, 14))])
    rb = check_process(big, "sls")
    assert rb["walls"]["ok"] is False and rb["walls"]["judgedWallMm"] < 0.8, rb["walls"]


def test_a_rib_drawn_at_the_minimum_itself_forms():
    """A 0.8 mm rib under a 0.8 mm dome reads 0.48 on 0.32 mm cells: a pendant's halves were failed for 96 mm^3 of
    sound wall (#168). The part's own surface settles it; the same rib at 0.5 mm still fails."""
    s = lambda r: trimesh.creation.icosphere(4, r)
    dome = trimesh.boolean.difference([s(12.0), s(11.2)]).slice_plane([0, 0, 7.2], [0, 0, 1], cap=True)
    for right, ok in ((-2.2, True), (-2.5, False)):
        part = trimesh.boolean.union([dome, _box((-3.0, -3.0, 7.0), (right, 3.03, 10.8))])
        w = check_process(part, "mjf", slicer=False)["walls"]
        assert w["ok"] is ok, (right, w)


def test_a_free_bar_drawn_at_the_minimum_forms_to_its_corner():
    """A 1.0 mm snap bar's free end filled a grid cell whose middle lay 0.25 mm outside the bar's corner, further than a ball inside
    comes near, and a sound Raspberry Pi case was failed for 19 mm^3 of wall at 0.6 mm (#168). 0.8 mm thick, it still fails."""
    from loadpath.processcheck import _really_formed
    from loadpath.shapes import shape_from_spec
    cells = np.stack(np.meshgrid([29.8, 30.2], np.arange(20.05, 28.2, 0.4), [11.02, 11.42, 11.82, 12.22], indexing="ij"), -1).reshape(-1, 3)
    for top, ok in ((12.03, True), (11.83, False)):
        bar = shape_from_spec({"type": "box", "min": [29.21, 15.0, 11.03], "max": [30.25, 27.87, top]})
        assert _really_formed(bar.sdf, cells, 1.0, 0.4, sample=len(cells)) is ok, top


def test_a_rib_at_the_minimum_forms_to_the_foot_of_its_sloped_end():
    """A room sensor's 1.01 mm rib read 0.6 thick for the corner where its 45 degree end runs out."""
    from loadpath.processcheck import _really_formed

    def wedge(t):
        def sdf(p):
            x, y, z = np.asarray(p, float).T
            # a rib t wide on the plane z = 0, 3 mm high, its end falling to the floor at 45 degrees
            return np.max([np.abs(x) - t / 2, -z, z - 3, (y + z - 3) / np.sqrt(2), -y - 20], axis=0)
        return sdf
    foot = np.array([[0.3, 2.3, 0.3]])
    assert _really_formed(wedge(1.0), foot, 1.0, 0.4)
    assert not _really_formed(wedge(0.9), foot, 1.0, 0.4)


def test_a_wall_running_through_the_search_box_is_not_thin():
    """The thin-wall reading works in a box round each cluster of thin
    cells. A 2 mm ring running out through that box's face read as a wall
    ending there, and a column of cells along the face came out unformed
    (the Touch-Mic body's rim, 2026-11-24: 3 of its 4 failing places).
    Only the 0.5 mm fin is missing."""
    from loadpath.processcheck import _choose_pitch, _grid, _walls

    base = _box((0, 0, 0), (40, 40, 3))
    fin = _box((10, 5, 3), (10.5, 25, 9))
    ring = trimesh.creation.annulus(r_min=14, r_max=16, height=6)
    ring.apply_translation((20, 20, 6))
    part = trimesh.boolean.union([base, fin, ring])
    p = _choose_pitch(np.asarray(part.extents, float), 0.8)
    solid, origin = _grid(part, np.eye(3), None, p, pad=3)
    w = _walls(solid, p, origin, 0.8, keep_points=True)
    assert w["ok"] is False and w["unformed"], w
    vol = 0.0
    for u in w["unformed"]:
        P, reach = u["_points"], u["_reach"]
        far = P[reach >= 0.8]
        on_fin = (far[:, 0] > 9.3) & (far[:, 0] < 11.2) & (far[:, 1] > 4.3) & (far[:, 1] < 25.7)
        assert on_fin.all(), np.round(far[~on_fin][:5], 2)
        vol += u["volumeMm3"]
    assert vol < 70.0, vol        # the fin is 60 mm^3; the ring added 30 more before


def test_a_slanted_edge_is_rounded_not_missing():
    """A wedge's edge tapers through every thickness to nothing; the print
    rounds it a little, as it does every edge, and that is not a thin wall.
    At 60 degrees the material a 0.8 mm ball cannot reach stays within the
    minimum wall of the printed part."""
    h, w = 10.0, 10.0 * np.tan(np.radians(30.0))
    prism = trimesh.convex.convex_hull(np.array([[x, y, z] for x, y in ((0, 0), (2 * w, 0), (w, h))
                                                 for z in (0.0, 20.0)]))
    r = check_process(prism, "sls")["walls"]
    assert r["ok"] is True and not r["unformed"], r
    assert r["minWallMm"] < 0.8   # the ridge does read thin at the edge itself


def test_resin_cups_supports_and_peel():
    """A cup sealed on the plate side and open to the vat is a suction cup;
    turned over it is not (and its floor now needs supports). A big flat
    layer is flagged for peel."""
    cup = _hollow(size=30, wall=2.5, open_top=True)
    r = check_process(cup, "sla", build="+z", material="resin")
    assert r["cups"]["maxArea"] > 500 and not r["ok"], r["cups"]
    flipped = check_process(cup, "sla", build="-z", material="resin")
    assert flipped["cups"]["maxArea"] == 0.0 and flipped["ok"], flipped["cups"]
    assert flipped["supports"]["supportArea"] > 300
    big = check_process(_box((0, 0, 0), (70, 50, 3)), "dlp")
    assert big["peel"]["maxLayerArea"] > RULES["dlp"]["peelArea"] and not big["ok"]


def test_material_cards_and_mismatch():
    for name in ("pa12", "pa11", "pa12-gb", "tpu88a", "resin", "resin-tough", "resin-rigid"):
        m = MATERIALS[name]
        assert m.processes and m.E > 0 and m.density > 0
    assert material_from_spec("TPU 88A").name == "tpu88a"
    assert material_from_spec("glass nylon").name == "pa12-gb"
    # TPU's thin walls tear out in depowdering and it does not warp like nylon
    assert rules_for("mjf", "tpu88a")["minWall"] == 1.0 and rules_for("mjf", "tpu88a")["warpSpan"] is None
    r = check_process(_box((0, 0, 0), (20, 20, 20)), "sls", material=MATERIALS["pla"])
    assert any("not a sls material" in w for w in r["warnings"])


def test_process_field_and_spec():
    """dlp is a process; escapeHole overrides the card; minFeature raises
    the wall minimum; a field part works with bounds."""
    base = {"designSpace": {"type": "box", "min": [0, 0, 0], "max": [40, 10, 10]},
            "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.5, 11, 11]}}],
            "loads": [{"shape": {"type": "box", "min": [39, -1, -1], "max": [41, 11, 11]}, "force": [0, 0, -10]}],
            "goal": {"volumeFraction": 0.3}}
    s = study_from_dict({**base, "process": {"type": "dlp", "escapeHole": 6}, "material": "resin"})
    assert s.process.kind == "dlp" and s.process.escape_hole == 6.0
    assert rules_for(s.process)["escapeHole"] == 6.0
    assert rules_for(study_from_dict({**base, "process": {"type": "sls", "minFeature": 1.2}}).process)["minWall"] == 1.2

    def field(p):
        p = np.asarray(p, float)
        return np.max(np.abs(p - 15.0), axis=-1) - 10.0     # a 20 mm solid cube
    r = check_process(field, "sls", bounds=((0, 0, 0), (30, 30, 30)))
    assert r["ok"] and abs(r["volumeMm3"] - 8000) < 400, r["volumeMm3"]


def test_drawn_alone_decides_who_owns_an_unformed_piece():
    # reconstruct._drawn_unformed: a 2.4 mm drawn ring forms on its own, so a
    # piece at its rim is the designed material's to cut; a 0.4 mm drawn
    # plate does not, and stays for the check to report as the designer's
    from loadpath.reconstruct import _drawn_unformed

    def study(shape):
        return study_from_dict({
            "designSpace": {"type": "box", "min": [-20, -20, -5], "max": [20, 20, 5]},
            "preserve": [{"id": "drawn", "shape": shape}],
            "supports": [{"region": "drawn"}],
            "loadCases": [{"name": "a", "loads": [{"region": "drawn", "force": [0, 0, -1]}]}],
            "material": "pa12", "process": {"type": "mjf"}})

    ring = study({"type": "cylinder", "p0": [0, 0, -2], "p1": [0, 0, 2], "r": 3.5, "rInner": 1.1})
    rim = np.array([[3.3, 0.0, 1.8], [3.3, 0.2, 1.9], [3.2, 0.5, 1.9]])
    assert _drawn_unformed(ring, [], rim, 0.2, 0.8) is False
    plate = study({"type": "box", "min": [-5, -5, 0], "max": [5, 5, 0.4]})
    mid = np.array([[0.0, 0.0, 0.2], [1.0, 0.0, 0.2], [2.0, 1.0, 0.2]])
    assert _drawn_unformed(plate, [], mid, 0.1, 0.8) is True


TESTS = [v for k, v in dict(globals()).items() if k.startswith("test_")]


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
