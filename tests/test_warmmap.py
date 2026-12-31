"""
Tests for the warm tier's map (warmmap.py, rebuild.Seed, rebuild.warm_applies): a moved boss keeps the layout
away from it, resets the design within one feature size of what changed, pins the new boss solid, and refuses a
start whose supports stand on separate pieces. Real domains on a 3 mm grid of the bell crank (a few thousand
cells, no optimizer). Run: `python3 tests/test_warmmap.py`.
"""
import copy
import dataclasses
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import rebuild as rb  # noqa: E402
from loadpath import warmmap  # noqa: E402
from loadpath.domain import build_domain  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402

CASES = ROOT / "loadpath" / "evals" / "cases"
CASE = json.loads((CASES / "bell-crank.json").read_text())


def _domain(raw):
    st = dataclasses.replace(study_from_dict(raw, base_dir=str(CASES)), pitch=3.0)
    return build_domain(st, cut_walls=True)


def _moved(dx):
    """The a-pin and its boss moved by dx along x (the load and support region follow the pin)."""
    new = copy.deepcopy(CASE)
    for k in ("preserve", "keepOut"):
        for r in new[k]:
            if r["id"] in ("a-boss", "a-pin"):
                r["shape"]["center"][0] += dx
    return new


def _design(d):
    """A layout with members: solid along the two arms (the pins sit on them), 0.05 elsewhere."""
    c = d.mesh.elem_centers()
    arm = ((np.abs(c[:, 1]) < 8) & (c[:, 0] > -12)) | ((np.abs(c[:, 0]) < 8) & (c[:, 1] > -12))
    return np.where(arm, 1.0, 0.05)


def test_same_grid_maps_to_itself():
    d = _domain(CASE)
    x = _design(d)
    m = warmmap.Mapped(warmmap.grid_of(d), x, d)
    assert m.changed.sum() == 0 and not m.reset.any()
    s = m.start(0.25)
    assert s is not None
    f = ~d.preserve
    assert np.allclose(s[f] / x[f], (s[f] / x[f])[0], atol=1e-6)      # the same layout, one factor for the volume


def test_a_moved_boss_resets_near_the_change_only():
    d0, d1 = _domain(CASE), _domain(_moved(8.0))
    x = _design(d0)
    m = warmmap.Mapped(warmmap.grid_of(d0), x, d1)
    assert m.changed.sum() > 0 and len(m.patches) >= 1
    vf = 0.25
    s = m.start(vf)
    assert s is not None
    assert (s[d1.preserve] == 1.0).all()                      # the new boss is pinned solid
    assert abs(s[~d1.preserve].mean() - vf) < 1e-3            # scaled to the fraction asked
    c = d1.mesh.elem_centers()
    near_pivot = (np.linalg.norm(c[:, :2], axis=1) < 20) & ~d1.preserve
    assert not m.reset[near_pivot].any()                      # the pivot end is not near the change
    # there the old layout stands, up to the one factor that fixes the volume
    ratio = s[near_pivot] / x_at(d0, x, c[near_pivot])
    assert ratio.std() < 0.05 * ratio.mean()
    assert 0 < m.summary()["resetShare"] < 0.5


def x_at(d0, x, pts):
    from scipy import ndimage
    f = (pts - d0.origin) / d0.pitch - 0.5
    g = np.zeros(d0.dims)
    g[tuple(d0.mesh.elem_ijk.T)] = x
    return ndimage.map_coordinates(g, f.T, order=1, mode="nearest")


def test_reset_extent_is_the_patchs_own_size():
    ch = np.zeros((60, 40, 1), bool)
    ch[10:14, 10:14, 0] = True          # a 4-cell square patch
    ch[30:50, 25:27, 0] = True          # a long sliver, 2 cells thick
    zone, patches = warmmap.reset_zone(ch)
    ext = sorted(p["extent"] for p in patches)
    assert sorted(ext) == [1.0, 3.0]                           # 2 cells thick -> 1 cell; the 4-cell square -> 3
    assert zone[10, 16, 0] and not zone[10, 22, 0]            # a few cells out from the square, not 20
    assert zone[40, 27, 0] and not zone[40, 28, 0] and not zone[40, 36, 0]            # the sliver resets across its thickness, not its length
    assert not zone[0, 39, 0]


def test_a_start_with_a_load_on_a_piece_no_support_holds_is_refused():
    d = _domain(CASE)
    x = _design(d)
    c = d.mesh.elem_centers()
    x[(np.abs(c[:, 0] - 30) < 4) & ~d.preserve] = 0.0
    x[(np.abs(c[:, 1] - 22) < 4) & ~d.preserve] = 0.0         # a gap right across the part
    m = warmmap.Mapped(warmmap.grid_of(d), x, d)
    assert m.start(0.25) is None and "no support holds" in m.why


def test_a_thin_layout_scaled_down_is_still_the_layout():
    """At a lower fraction the members' values fall under 0.5; the layout is where it was and still carries the load."""
    d = _domain(CASE)
    x = np.where(_design(d) > 0.5, 0.6, 0.0)
    m = warmmap.Mapped(warmmap.grid_of(d), x, d)
    s = m.start(0.02)
    assert s is not None and s[~d.preserve].max() < 0.5


def test_seed_file_round_trip_maps_on_open():
    d0, d1 = _domain(CASE), _domain(_moved(8.0))
    x = _design(d0)
    g = warmmap.grid_of(d0)
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "s.npz")
        np.savez_compressed(p, x=x.astype(np.float32), vf=0.25, margin=1.0, slope=0.0, pitch=3.0, carry="{}",
                            grid_origin=g["origin"], grid_dims=g["dims"], grid_ijk=g["ijk"], grid_pres=g["pres"],
                            grid_touch=g["touch"])
        os.environ[rb.SEED_ENV] = p
        try:
            seed = rb.Seed.open(d1)
        finally:
            del os.environ[rb.SEED_ENV]
    assert seed.ok and len(seed.x) == d1.n_elem and seed.mapped is not None
    # the previous fraction, as the same volume of the cells free on the new grid (the boss takes other cells now)
    same = 0.25 * (~d0.preserve).sum() / (~d1.preserve).sum()
    assert abs(seed.first_fraction(0.01, 0.7) - same) < 1e-9 and seed.bracket() == (None, None)
    w, why = seed.warm_start(0.25)
    assert len(w) == d1.n_elem and "mapped" in why
    seed.started(why)
    assert seed.summary()["map"]["changedCells"] > 0


def test_warm_applies_only_to_a_moved_grid_on_the_same_code():
    from loadpath.recall import _code_key
    prev = {"domain": {"designCode": _code_key()}}
    new = _moved(8.0)
    assert rb.warm_applies(CASE, new, ["domain", "optimize"], None, prev) is None
    assert "step tier" in rb.warm_applies(CASE, new, ["optimize"], None, prev)
    assert "design code" in rb.warm_applies(CASE, new, ["domain"], None, {"domain": {"designCode": "old"}})
    assert "design code" in rb.warm_applies(CASE, new, ["domain"], None, {"domain": {}})
    other = copy.deepcopy(new)
    other["symmetry"] = []
    assert "symmetry" in rb.warm_applies(CASE, other, ["domain"], None, prev)
    other = copy.deepcopy(new)
    other["process"] = {"type": "fdm"}
    assert "process" in rb.warm_applies(CASE, other, ["domain"], None, prev)


def _seed(t, d0, d1, x, vf=0.25, margin=1.0, slope=0.0, carry=None):
    g = warmmap.grid_of(d0)
    p = os.path.join(t, "s.npz")
    np.savez_compressed(p, x=x.astype(np.float32), vf=vf, margin=margin, slope=slope, pitch=3.0,
                        carry=json.dumps(carry or {}), grid_origin=g["origin"], grid_dims=g["dims"],
                        grid_ijk=g["ijk"], grid_pres=g["pres"], grid_touch=g["touch"])
    os.environ[rb.SEED_ENV] = p
    try:
        return rb.Seed.open(d1)
    finally:
        del os.environ[rb.SEED_ENV]


def test_a_larger_design_space_starts_at_the_same_volume():
    bigger = copy.deepcopy(CASE)
    ds = bigger["designSpace"]
    for s in ds if isinstance(ds, list) else [ds]:
        s = s.get("shape", s)
        if s.get("type") == "box":
            s["max"][0] += 30.0
    d0, d1 = _domain(CASE), _domain(bigger)
    assert d1.n_elem > d0.n_elem
    with tempfile.TemporaryDirectory() as t:
        seed = _seed(t, d0, d1, _design(d0))
    assert seed.ok
    free0, free1 = int((~d0.preserve).sum()), int((~d1.preserve).sum())
    assert abs(seed.vf * free1 - 0.25 * free0) < 1e-6 * free0
    assert abs(seed.x[~d1.preserve].mean() - seed.vf) < 1e-3
    # the added room starts at the uniform fraction and leaves the old layout beside it alone
    added = d1.n_elem - d0.n_elem
    assert abs(int(seed.mapped.reset.sum()) - added) <= 0.1 * added


def test_first_fraction_steps_down_only_when_the_last_run_left_room():
    d = _domain(_moved(8.0))
    d0 = _domain(CASE)
    x = _design(d0)
    with tempfile.TemporaryDirectory() as t:
        same = _seed(t, d0, d, x, margin=3.0, carry={"lighterOpen": False})
        room = _seed(t, d0, d, x, margin=1.4, slope=1.0, carry={"lighterOpen": True})
        far = _seed(t, d0, d, x, margin=30.0, carry={"lighterOpen": True})
    assert same.first_fraction(0.02, 0.7) == same.vf              # a lighter part failed there: that amount again
    assert abs(room.first_fraction(0.02, 0.7) - room.vf * rb.AIM / 1.4) < 1e-9
    assert far.first_fraction(0.02, 0.7) == 0.5 * far.vf          # never more than halved in one step


def test_the_carried_part_is_the_old_one_with_the_edit_drawn_in():
    """What the search reads first: the old layout where nothing moved, solid where the edit preserves, no reset."""
    d0, d1 = _domain(CASE), _domain(_moved(8.0))
    x = np.where(_design(d0) > 0.5, 1.0, 0.0)
    m = warmmap.Mapped(warmmap.grid_of(d0), x, d1)
    got, level = m.carried(x, None)
    assert level is None and (got[d1.preserve] == 1.0).all()
    kept = ~m.reset & ~d1.preserve
    assert np.array_equal(got[kept] > 0.5, m.x[kept] > 0.5)
    # the hole that moved away is plugged: no cell of the old bore stays void beside solid old walls
    old_void = ~np.isfinite(m.x) & ~d1.preserve
    assert old_void.any() and got[old_void].mean() > 0.5
    assert m.carried(np.zeros_like(x), None) is None        # nothing left to stand on


def test_a_part_known_to_fail_is_not_carried():
    d = _domain(CASE)
    x = np.where(_design(d) > 0.5, 1.0, 0.0)
    with tempfile.TemporaryDirectory() as t:
        weak, fine = (_seed(t, d, d, x, margin=m, carry={"read": True}) for m in (0.8, 1.5))
    weak.made = fine.made = (x, None)
    assert weak.carried() is None and len(fine.carried()) == 4 and abs(fine.carried()[0] - fine.vf) < 1e-6


def test_a_margin_read_under_the_edit_sets_the_first_fraction():
    """A weaker material moves no geometry: the kept part's own margin says how much more it needs."""
    d = _domain(CASE)
    with tempfile.TemporaryDirectory() as t:
        seed = _seed(t, d, d, _design(d), margin=0.8, carry={"read": True, "lighterOpen": False})
    assert seed.points == [(seed.vf, 0.8)]
    assert abs(seed.first_fraction(0.01, 0.9) - rb.step_fraction(seed.vf, 0.8, None)) < 1e-9
    assert seed.first_fraction(0.01, 0.9) > seed.vf


def test_a_saved_field_carries_its_grid():
    from loadpath.study import save_field
    d = _domain(CASE)
    x = _design(d)
    with tempfile.TemporaryDirectory() as t:
        p = save_field(os.path.join(t, "a.field.npz"), x, 3.0, d.n_elem, design=x, grid=warmmap.grid_of(d))
        with np.load(p) as z:
            assert (z["grid_ijk"] == d.mesh.elem_ijk).all() and (z["grid_pres"] == d.preserve).all()


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:
                bad += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if bad else 0)
