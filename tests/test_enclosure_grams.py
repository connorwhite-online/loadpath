# ci-group: analysis
"""What an enclosure's shell is counted at before it is drawn, and where a finished half's plastic goes (#234)."""
import importlib.util
import os
import types

import numpy as np
import pytest

pytest.importorskip("manifold3d")
from loadpath import shells
from loadpath.enclosure import _shell_slices
from loadpath.shapes import shape_from_spec

BOX = {"type": "box", "min": [0, 0, 0], "max": [48, 31, 12]}


def _skin(lo, hi, t):
    """The volume of a box's skin, t thick, between the heights lo and hi."""
    a, b, c = 48.0, 31.0, 12.0
    inner = (a - 2 * t) * (b - 2 * t) * max(min(hi, c - t) - max(lo, t), 0.0)
    return a * b * (hi - lo) - inner


def test_a_thin_skin_on_a_coarse_grid_weighs_what_it_does():
    """Counted in or out by a cell's middle, a 1.2 mm skin on a 2 mm grid came to 1.7 of itself on this box, and every
    drop carried it."""
    ext = shape_from_spec(BOX)
    for t in (0.8, 1.2, 1.5):
        got = _shell_slices(ext, t, "petg")
        assert sum(q[0] for q in got) == pytest.approx(1.27e-6 * _skin(0.0, 12.0, t), rel=0.05)
    com = sum(q[0] * q[1] for q in got) / sum(q[0] for q in got)
    assert np.allclose(com, [24, 15.5, 6], atol=0.05)


def test_the_seam_does_not_carry_its_own_parting_face():
    """The cover's skin and not its whole surface: the flat it is parted on is no wall (#207)."""
    ext, C = shape_from_spec(BOX), shells._cut_plane("z", 6.0)
    study = {"material": "petg", "goal": {"safetyFactor": 1.5}, "loadCases": [
        {"name": "drop-z", "loads": [{"region": "mount-board", "mass": 0.008, "gravity": "-z", "dynamic": 348.0}]}]}
    items = {"items": [{"id": "board", "mass": 0.008, "com": [24, 15.5, 5]}]}
    got = shells._seam_load(items, {"board": "base"}, ext, 1.2, study, C)
    assert got["half"] == "cover"
    assert got["kg"] == pytest.approx(1.27e-6 * _skin(6.0, 12.0, 1.2), rel=0.05)
    assert got["at"][2] > 8.0                                   # at the cover's own middle, not the product's


def test_the_audit_gives_a_drawn_half_back_by_function():
    """A tray with a rib, a boss and a lip drawn at known sizes: the cells come out within 1% of each."""
    trimesh = pytest.importorskip("trimesh")
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("enclosure_grams", os.path.join(here, "bench", "enclosure_grams.py"))
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    from loadpath.shapes import trimesh_from_manifold

    def box(lo, hi):
        return shape_from_spec({"type": "box", "min": lo, "max": hi})
    ext = box([0, 0, 0], [40, 30, 12])
    boss, lip = box([8, 8, 1.2], [12, 12, 7.2]), box([1.2, 1.2, 9], [2.4, 28.8, 12])
    rib = box([19.4, 1.2, 1.2], [20.6, 28.8, 4.2])
    man = ext.to_manifold() - box([1.2, 1.2, 1.2], [38.8, 28.8, 13]).to_manifold()
    for q in (boss, lip, rib):
        man = man + q.to_manifold()
    study = types.SimpleNamespace(raw={"skin": {"thickness": 1.2}}, base_dir=None, design_space=[ext], preserve=[
        types.SimpleNamespace(id="mount-board", shape=boss), types.SimpleNamespace(id="lip", shape=lip)])
    report = {"wall": 1.2, "ribWidth": 1.2, "planes": [{"axis": 0, "at": 20.0, "height": 3.0, "holds": []}]}
    # (the audit's wall follows the closed outside, so an open top's rim counts as wall as well)
    lo, full = audit.cells(trimesh_from_manifold(man), 0.2)
    assert full.sum() * 0.008 == pytest.approx(man.volume(), rel=0.01)
    P = lo + (np.argwhere(full) + 0.5) * 0.2
    of, _ = audit.classify(study, report, P)
    n = {f: int((of == i).sum()) * 0.008 for i, f in enumerate(audit.FUNCTIONS)}
    assert n["mounts"] == pytest.approx(96.0, rel=0.01)
    assert n["ribs"] == pytest.approx(1.2 * 3.0 * 27.6, rel=0.01)
    assert n["lip"] == pytest.approx(1.2 * 1.8 * 27.6, rel=0.01)      # its top 1.2 mm lies in the outside's own skin
    assert n["filler"] < 0.01 * man.volume()


def test_the_joints_are_read_again_on_the_half_that_came_out():
    from loadpath.enclosure import _seam_as_built
    seam = {"half": "cover", "force": 25.9, "g": 348.0, "parts": 0.002, "joints": 4, "target": 1.5, "safetyFactor": 1.8}
    light, heavy = ({"cover": {"massKg": kg}} for kg in (0.0055, 0.0100))
    assert _seam_as_built(seam, light) == {"force": 25.9, "sizedFor": 25.9, "safetyFactor": 1.8, "target": 1.5, "ok": True}
    got = _seam_as_built(seam, heavy)
    assert got["force"] == pytest.approx(41.0, abs=0.1) and got["safetyFactor"] == pytest.approx(1.14, abs=0.01) and not got["ok"]
    # a plug's pull is no drop's: the shell's weight does not change it
    assert _seam_as_built({**seam, "g": 0}, heavy)["force"] == 25.9
    assert _seam_as_built({k: v for k, v in seam.items() if k != "parts"}, heavy) is None
