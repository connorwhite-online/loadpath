"""
Handles narrower than a quad cage carries (loadpath/handles.py): found with their width, filled for
the cage, cut back out of the solid. Needs the `surface` and `exterior` extras. Seconds.

Run: `python3 tests/test_handles.py`.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import trimesh  # noqa: E402

from loadpath import handles  # noqa: E402


def _slotted(slot):
    """A 40 x 30 x 8 plate with a slot `slot` mm wide and 16 mm long through it (genus 1)."""
    import manifold3d as mf

    b = mf.Manifold.cube([40.0, 30.0, 8.0], True) - mf.Manifold.cube([16.0, slot, 20.0], True)
    o = b.to_mesh()
    return trimesh.Trimesh(o.vert_properties[:, :3], o.tri_verts, process=False)


def test_a_slot_narrower_than_carried_is_found_filled_and_cut_back():
    m = _slotted(1.6)
    hs, F, lo, pitch = handles.find(m.vertices, m.faces, 5.0)
    assert len(hs) == 1, hs
    # the ladder brackets the width to its sqrt 2 steps
    assert 1.6 / np.sqrt(2) - pitch <= hs[0]["width"] <= 1.6 * np.sqrt(2) + pitch, hs[0]["width"]
    assert np.abs(hs[0]["centre"]).max() < 1.0, hs[0]["centre"]
    filled, _ = handles.fill(F, lo, pitch, hs)
    assert filled.is_watertight and filled.euler_number == 2
    # the plate with the gap cut back: the slot's volume comes out again, to the grid's pitch
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.GProp import GProp_GProps
    from OCP.gp import gp_Pnt

    box = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -15.0, -4.0), 40.0, 30.0, 8.0).Shape()
    shape, n = handles.cut(box, handles.tools(F, lo, pitch, hs, 1.0))
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    assert n == 1
    slot = 16.0 * 1.6 * 8.0
    assert abs((40 * 30 * 8 - p.Mass()) - slot) < 0.35 * slot, p.Mass()


def test_a_handle_the_cage_carries_is_left_alone():
    m = _slotted(8.0)
    hs, *_ = handles.find(m.vertices, m.faces, 5.0)
    assert hs == []


def test_carried_width_follows_the_cage_edge():
    assert abs(handles.carried_width(2000.0 * 4.0, 2000) - 2.0 / handles.RULE) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
