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


def test_a_start_with_the_supports_on_separate_pieces_is_refused():
    d = _domain(CASE)
    x = _design(d)
    c = d.mesh.elem_centers()
    x[(np.abs(c[:, 0] - 30) < 4) & ~d.preserve] = 0.0
    x[(np.abs(c[:, 1] - 22) < 4) & ~d.preserve] = 0.0         # a gap right across the part
    m = warmmap.Mapped(warmmap.grid_of(d), x, d)
    assert m.start(0.25) is None and "separate pieces" in m.why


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
    assert seed.first_fraction(0.01, 0.7) == 0.25 and seed.bracket() == (None, None)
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
