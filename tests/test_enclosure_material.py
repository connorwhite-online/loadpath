"""enclosure on a designer's fixed part: supports and mounts must land on
material that part has, or verify stops with "touches no material"."""
import numpy as np

from loadpath.enclosure import _mounts_on_material, _support_points
from loadpath.shapes import shape_from_spec

EXT = shape_from_spec({"type": "cylinder", "center": [0, 0, 4], "axis": "z", "length": 8, "r": 29}, None)
FLOOR = {"type": "cylinder", "center": [0, 0, 0.425], "axis": "z", "length": 0.85, "r": 29}
HOLE = {"type": "box", "min": [-15, -15, -1], "max": [15, 15, 2]}


def _housing(window=True):
    spec = {"type": "subtract", "shapes": [FLOOR, HOLE]} if window else FLOOR
    return shape_from_spec(spec, None)


def test_support_stays_in_the_middle_on_a_solid_floor():
    pts, moved = _support_points(EXT, np.array([0, 0, 4.0]), np.array([0, 0, -1.0]), 3.0, [_housing(False)],
                                 np.array([-29, -29, 0.0]), np.array([29, 29, 8.0]))
    assert not moved and len(pts) == 1
    assert np.allclose(pts[0][:2], 0, atol=0.1)


def test_supports_move_off_a_floor_window_onto_material():
    h = _housing(True)
    pts, moved = _support_points(EXT, np.array([0, 0, 4.0]), np.array([0, 0, -1.0]), 3.0, [h],
                                 np.array([-29, -29, 0.0]), np.array([29, 29, 8.0]))
    assert moved and len(pts) == 3
    for q in pts:
        assert h.sdf(np.atleast_2d(q) + [0, 0, 0.3])[0] <= 0.05, q      # just inside the floor
        assert np.max(np.abs(q[:2])) > 15                                 # outside the window
    a = sorted(np.degrees(np.arctan2(q[1], q[0])) % 360 for q in pts)
    assert min(np.diff(a + [a[0] + 360])) >= 100                           # spread round the window


def test_supports_without_fixed_parts_are_unchanged():
    pts, moved = _support_points(EXT, np.array([0, 0, 4.0]), np.array([0, 0, -1.0]), 3.0, [],
                                 np.array([-29, -29, 0.0]), np.array([29, 29, 8.0]))
    assert not moved and len(pts) == 1


def test_a_mount_over_the_window_hands_its_mass_to_one_on_material():
    over = {"type": "box", "min": [-8, -8, 0.05], "max": [8, 8, 0.85]}
    ring = {"type": "box", "min": [18, -4, 0.0], "max": [26, 4, 0.85]}
    mounts = {"engine": {"shape": over, "mass": 0.004}, "magnets": {"shape": ring, "mass": 0.0065}}
    lay = {"components": {"engine": {"centre": [0, 0, 4]}, "magnets": {"centre": [22, 0, 1.4]}}}
    warn = []
    out = _mounts_on_material(mounts, [_housing(True)], lay, None, warn)
    assert set(out) == {"magnets"}
    assert abs(out["magnets"]["mass"] - 0.0105) < 1e-9
    assert any("mount-engine" in w for w in warn)
    # on a solid floor nothing moves
    warn = []
    out = _mounts_on_material(mounts, [_housing(False)], lay, None, warn)
    assert set(out) == {"engine", "magnets"} and not warn


def test_landing_slab_leaves_an_opening_for_the_skin_around_it():
    """A back plate cut through the whole rest face leaves no skin in the
    exterior's outermost layer: the landing slab moves in to the skin."""
    from loadpath.enclosure import _landing_patch, _slab_on_material
    slab = {"type": "box", "min": [-30, -30, -0.5], "max": [30, 30, 1.0]}
    # skin: the 0.85 mm floor with a window cut through its middle, plus a rim 2 mm up
    skin = shape_from_spec({"type": "union", "shapes": [
        {"type": "subtract", "shapes": [FLOOR, HOLE]},
        {"type": "subtract", "shapes": [
            {"type": "cylinder", "center": [0, 0, 3], "axis": "z", "length": 2, "r": 29},
            {"type": "cylinder", "center": [0, 0, 3], "axis": "z", "length": 2, "r": 27}]}]}, None)
    # the floor is in the slab, so it stays put
    assert _slab_on_material(slab, skin, np.array([0, 0, -1.0]), 1.5) == slab
    # a slab laid wholly over the window (no floor in it) moves up to the rim
    over = {"type": "box", "min": [-30, -30, -0.5], "max": [30, 30, 0.2]}
    skin_rim = shape_from_spec({"type": "subtract", "shapes": [
        {"type": "cylinder", "center": [0, 0, 3], "axis": "z", "length": 2, "r": 29},
        {"type": "cylinder", "center": [0, 0, 3], "axis": "z", "length": 2, "r": 27}]}, None)
    moved = _slab_on_material(over, skin_rim, np.array([0, 0, -1.0]), 1.5)
    assert moved["min"][2] >= 1.4 and moved["max"][2] > 2.0, moved
    # and the patch is only ever cut from skin
    pts = [("m", 1.0, np.array([0.0, 0.0, 4.0]), {"region": "x"})]
    patch = _landing_patch(EXT, slab, pts, np.array([0, 0, -1.0]), skin)
    g = np.stack(np.meshgrid(*[np.linspace(patch["min"][i], patch["max"][i], 25) for i in range(3)],
                             indexing="ij"), -1).reshape(-1, 3)
    assert (skin.sdf(g) <= 0).any(), "the landing patch must hold skin"

def test_a_cavity_the_skin_closes_all_round_fails_fast():
    import pytest
    from loadpath.enclosure import _check_cavity_reachable
    lo, hi = np.array([-29, -29, 0.0]), np.array([29, 29, 8.0])
    shell = {"type": "subtract", "shapes": [
        {"type": "cylinder", "center": [0, 0, 4], "axis": "z", "length": 8, "r": 29},
        {"type": "cylinder", "center": [0, 0, 4], "axis": "z", "length": 5.6, "r": 26.6}]}
    closed = shape_from_spec(shell, None)
    with pytest.raises(ValueError, match="closes the cavity"):
        _check_cavity_reachable(EXT, closed, lo, hi, ["board"], None)
    # a split, a part that is external, or nothing to assemble: no check
    _check_cavity_reachable(EXT, closed, lo, hi, ["board"], {"normal": "z"})
    _check_cavity_reachable(EXT, closed, lo, hi, [], None)
    # a 10 mm window through the floor opens it
    door = shape_from_spec({"type": "subtract", "shapes": [shell, {
        "type": "box", "min": [-5, -5, -1], "max": [5, 5, 2]}]}, None)
    _check_cavity_reachable(EXT, door, lo, hi, ["board"], None)
    # a 3 mm one lets a wire in, however a 4.4 mm cell is turned it does not pass
    slit = shape_from_spec({"type": "subtract", "shapes": [shell, {
        "type": "box", "min": [-9, -1.5, -1], "max": [9, 1.5, 2]}]}, None)
    _check_cavity_reachable(EXT, slit, lo, hi, {"wire": 0.5}, None)
    with pytest.raises(ValueError, match="no opening is wide enough for cell"):
        _check_cavity_reachable(EXT, slit, lo, hi, {"wire": 0.5, "cell": 2.2}, None)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    import sys
    import traceback
    bad = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception:
            bad += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    sys.exit(1 if bad else 0)
