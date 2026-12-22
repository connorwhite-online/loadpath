"""bores.py: the holes of a plate read off its mesh, closed, and cut back out of a solid."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _plate():
    """60 x 40 x 10 mm: a counterbored hole (2 and 4 mm radii, 3 mm deep), a 6 mm square one, a blind one
    (3 mm radius, 6 mm deep)."""
    import manifold3d as mf
    import trimesh

    def cyl(r, h, x, y, z):
        return mf.Manifold.cylinder(h, r, r, 96).translate((x, y, z))
    m = mf.Manifold.cube((60, 40, 10), True)
    m = m - cyl(2, 20, -18, 5, -10) - cyl(4, 5, -18, 5, 2)
    m = m - mf.Manifold.cube((6, 6, 20), True).translate((3, -6, 0)) - cyl(3, 10, 18, 6, -1)
    o = m.refine_to_length(1.5).to_mesh()
    return trimesh.Trimesh(o.vert_properties[:, :3], o.tri_verts, process=False)


def test_holes_read_filled_and_cut_back():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    from loadpath import bores, booleans

    mesh = _plate()
    assert mesh.is_watertight and mesh.euler_number == -2
    filled, holes, gaps = bores.close(mesh, 0.0, 0.01)
    assert filled.euler_number == 2 and filled.is_watertight and not gaps
    assert abs(filled.volume - 60 * 40 * 10) < 30, "each mouth is closed flush"
    got = {tuple(np.round(b.centre[:2]).astype(int)): b for b in holes}
    assert set(got) == {(-18, 5), (3, -6), (18, 6)}, "three holes, none made up"
    step, square, blind = got[-18, 5], got[3, -6], got[18, 6]
    assert np.allclose(sorted(s[2][0] for s in step.spans), [2, 4], atol=0.02), "the drill and its counterbore"
    assert np.allclose(square.spans[0][2][:2], 3, atol=0.02) and square.spans[0][2][2] < 0.3, "square, not round"
    assert sum(e is None for e in blind.ends) == 1 and np.isclose(blind.spans[0][2][0], 3, atol=0.02)

    box = BRepPrimAPI_MakeBox(gp_Pnt(-30, -20, -5), gp_Pnt(30, 20, 5)).Shape()
    part, cut = bores.cut(box, holes, 0.2)
    assert len(cut) == 3
    assert abs(booleans.volume(part) - mesh.volume) < 0.002 * mesh.volume


def test_a_smooth_form_has_no_holes():
    import trimesh

    from loadpath import bores

    m = trimesh.creation.icosphere(4, 20)
    m.apply_scale((1.6, 1.0, 0.7))
    assert not bores.find(m, 0.0, floor=0.05)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
