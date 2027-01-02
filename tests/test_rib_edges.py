# ci-group: analysis
"""Ribs run true (#223): the reading that says so (interiorstandard.trued), and the solids skinribs draws."""
import manifold3d as m3d
import numpy as np
import pytest
import trimesh

pytest.importorskip("numba")
from loadpath.interiorstandard import TRUE, trued
from loadpath.shapes import trimesh_from_manifold
from loadpath.skinribs import Interior, Ribs, solid
from loadpath.spec import study_from_dict


def _rib(top=None, side=None):
    """A 30 x 20 mm floor with a rib 1.2 wide and 6 high along it; `top` and `side`: what its edge and its face add at
    y, mm."""
    y = np.linspace(0, 20, 401)
    up = np.zeros_like(y) if top is None else top(y)
    out = np.zeros_like(y) if side is None else side(y)
    floor = m3d.Manifold.cube((30, 20, 1.2))
    # drawn across its plane (y, z), then across its height (x, y)
    a = m3d.CrossSection([np.r_[[[0, 0.5]], [[20, 0.5]], np.c_[y, 6 + up][::-1]]]).extrude(4).transform(np.array([[0, 0, 1, 13], [1, 0, 0, 0], [0, 1, 0, 0]], float))
    b = m3d.CrossSection([np.r_[[[14, 0]], np.c_[15.2 + out, y], [[14, 20]]]]).extrude(8)
    return trimesh_from_manifold(floor + (a ^ b))


def test_a_boss_is_read_against_a_circle():
    a = np.linspace(0, 2 * np.pi, 121)[:-1]
    for lump, bad in ((0.0, False), (0.12, True)):
        r = 3 + lump * np.exp(-((a - 3) / 0.2) ** 2)
        man = m3d.Manifold.cube((20, 20, 1.2)) + m3d.CrossSection([np.c_[10 + r * np.cos(a), 10 + r * np.sin(a)]]).extrude(7)
        for turn in ([0, 0, 0], [90, 0, 0], [0, 90, 0]):
            got = [q for q in trued(trimesh_from_manifold(man.rotate(turn))) if q["kind"] == "round"]
            assert len(got) == 1 and got[0]["wide"] == pytest.approx(6.0, abs=0.1) and (got[0]["face"] > TRUE) == bad


def _worst(rows, key):
    return max(q[key] for q in rows)


def test_a_drawn_rib_reads_true():
    r = trued(_rib())
    assert r[0]["wide"] == pytest.approx(1.2)
    assert _worst(r, "line") < 1e-3 and _worst(r, "face") < 1e-3
    # so does one whose top is a gentle curve
    assert _worst(trued(_rib(top=lambda y: 1.5 * np.sin(np.pi * y / 20))), "line") < 0.01


def test_teeth_along_a_rib_and_ripples_on_its_side_are_read():
    r = trued(_rib(top=lambda y: 0.2 * np.abs((y / 0.7) % 1.0 * 2 - 1)))
    assert _worst(r, "line") > TRUE > _worst(r, "face")
    rippled = _rib(side=lambda y: 0.1 * np.sin(2 * np.pi * y) * np.exp(-((y - 10) / 2) ** 2))
    for axis in np.eye(3):                         # whichever way the part lies
        m = rippled.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, axis))
        r = trued(m)
        assert _worst(r, "face") > TRUE
        at = np.linalg.inv(trimesh.transformations.rotation_matrix(np.pi / 2, axis))[:3, :3] @ max(r, key=lambda q: q["face"])["at"]
        assert abs(at[1] - 10) < 2.0


def _tray(*holes):
    d = {"name": "tray", "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5},
         "designSpace": {"type": "box", "min": [-16, -12, 0], "max": [16, 12, 11]},
         "skin": {"thickness": 1.2, "openings": [{"shape": {"type": "box", "min": [-14.8, -10.8, 9.8], "max": [14.8, 10.8, 11.5]},
                                                  "inward": "-z", "depth": 0.1}, *holes]},
         "preserve": [{"id": "pad", "shape": {"type": "box", "min": [-4, -4, 4.2], "max": [4, 4, 5.4]}}],
         "supports": [{"shape": {"type": "box", "min": [-17, -13, 8], "max": [-14.7, 13, 11]}}],
         "loadCases": [{"name": "push", "loads": [{"region": "pad", "force": [0, 0, -20]}]}], "resolution": {"pitch": 0.6}}
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4, apart=2.4)
    it.prepare(it.crossed(it.layout(pitch=9.0)))
    return it


def test_ribs_come_out_true():
    """A shell whose ribs of several heights cross, run out and hold a pad."""
    it = _tray()
    mesh, _ = solid(it, Ribs(1.2, 1.2, it.planes, [1.5 + 1.1 * (i % 4) for i in range(len(it.planes))]), pitch=0.36)
    assert mesh.is_watertight
    # (the tray's own walls are not ribs: where the chamfer in their corner ends at the opening's rim is a step of 0.06 mm)
    r = [q for q in trued(mesh) if abs(q["at"][0]) < 14 and abs(q["at"][1]) < 10]
    assert len(r) > 5 and _worst(r, "line") < TRUE and _worst(r, "face") < TRUE


def _trough(*drawn):
    """A half pipe along x, 15 mm in radius, with a seat on its bottom and `drawn`."""
    half = {"type": "intersect", "shapes": [{"type": "cylinder", "center": [0, 0, 15], "axis": "x", "length": 30, "r": 15},
                                            {"type": "box", "min": [-20, -20, -1], "max": [20, 20, 15]}]}
    d = {"name": "trough", "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5}, "designSpace": half,
         "skin": {"thickness": 1.2, "openings": [{"shape": {"type": "box", "min": [-13.8, -13.8, 13.8], "max": [13.8, 13.8, 16]},
                                                  "inward": "-z", "depth": 0.1}]},
         "preserve": [{"id": "seat", "shape": {"type": "box", "min": [-4, -4, 0.2], "max": [4, 4, 4]}}, *drawn], "supports": [{"region": "seat"}],
         "loadCases": [{"name": "push", "loads": [{"region": "seat", "force": [0, 0, -10]}]}], "resolution": {"pitch": 0.6}}
    return Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)


def test_a_post_with_a_rib_flush_in_it_keeps_an_even_foot():
    """The fillet at its foot goes by the wall and the rib as they are joined: by the nearer of the two it jumped in the middle of
    theirs, and the foot came out scalloped by 0.06 mm."""
    it = _trough({"id": "post", "shape": {"type": "box", "min": [-0.6, 7, 3], "max": [0.6, 14, 12]}})
    it.prepare([(0, 0.0)])
    mesh, _ = solid(it, Ribs(1.2, 1.2, it.planes, [1.5]), pitch=0.36)
    r = [q for q in trued(mesh) if abs(q["at"][0]) < 1.2 and q["wide"] == pytest.approx(1.2, abs=0.02) and q["long"] > 10]
    assert len(r) == 2 and _worst(r, "line") < 0.8 * TRUE
