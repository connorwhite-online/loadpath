"""The snap where the outer wall gives (wallsnap.py)."""
import tempfile

import numpy as np
import pytest

from loadpath import wallsnap


def _ring(R=12.0, t=0.8, h=4.0):
    from manifold3d import Manifold
    return Manifold.cylinder(h, R + t / 2, R + t / 2, 96) - Manifold.cylinder(h, R - t / 2, R - t / 2, 96)


def test_a_ring_opens_as_roark_says_and_the_strain_is_its_bending():
    """Two opposite pushes W on a thin ring open each side by 0.0744 W R^3 / EI, with W R / pi at the loads (Roark)."""
    R, t, h, E = 12.0, 0.8, 4.0, 1900.0
    give = wallsnap.Give(_ring(R, t, h), [0, 0, 1], t, E, 0.39)
    teeth = [(np.array([s * (R - t / 2), 0.0, h / 2]), np.array([-s, 0.0, 0.0]), 1.0, h) for s in (1.0, -1.0)]
    got = give.ride(teeth, 0.5)
    slope = give.let_go(teeth, 0.5, 1.0)
    give.close()
    EI = E * h * t ** 3 / 12.0
    W = 0.5 * EI / (0.0744 * R ** 3)
    assert np.allclose(got["push"], W, rtol=0.12), (got["push"], W)
    strain = W * R / np.pi * (t / 2) / EI
    assert 0.6 * strain < got["strain"] < 1.15 * strain, (got["strain"], strain)
    assert np.all(slope > 0), "a pull inside the wall's middle turns it outward, off the lip"


def test_teeth_that_only_push_the_half_aside_are_not_taken():
    ways = [(1, 0), (1, 0), (-1, 0)]
    A = 10.0 * np.array(ways) @ np.array(ways).T + np.eye(3)      # soft sideways, stiff to open
    assert all(2 in s for s in wallsnap.easiest(A, ways, 2))


def test_a_wall_over_its_strain_or_off_its_catch_says_so():
    spec = {"allowable": 0.03, "allowableAcross": 0.018, "least": 0.35, "pull": 20.0}
    ride = {"strain": 0.01, "strainAcross": 0.01, "push": np.array([20.0])}
    assert wallsnap.judged(ride, np.array([0.002]), spec)["ok"]
    assert "across the layers" in wallsnap.judged({**ride, "strainAcross": 0.02}, np.array([0.002]), spec)["why"]
    assert "off the" in wallsnap.judged(ride, np.array([0.02]), spec)["why"]


def test_the_lip_stays_stiff_and_the_teeth_catch_it():
    import test_shells

    from loadpath import shells
    from loadpath.shapes import shape_from_spec
    out, split = tempfile.mkdtemp(), {"normal": "+z", "at": 12.0, "snaps": {"form": "wall", "count": 2}}
    st = test_shells.product()
    drop, shells._seam_load = shells._seam_load, lambda *a: {"force": 20.0, "at": [0.0, 0.0, 16.0], "basis": "given"}
    try:
        r = shells.apply_split(st, split, out_dir=out, base_dir=test_shells._DIR)
    finally:
        shells._seam_load = drop
    sn = r["report"]["snaps"]
    assert sn["gives"]["ok"] and sn["strain"] <= sn["allowable"] and r["report"]["seam"]["ok"], sn
    assert r["report"]["lint"] == {"base": [], "cover": []}
    half = {q: {p["id"]: p["shape"] for p in r["studies"][q]["preserve"]} for q in ("base", "cover")}
    other = sn["gives"]["half"]
    up = 1.0 if other == "cover" else -1.0
    for i in range(1, sn["count"] + 1):
        strap, tooth = (shape_from_spec(half[q][f"snap-{i}-{k}"], out).to_manifold() for q, k in ((sn["hookOn"], "hook"), (other, "ledge")))
        assert (strap ^ tooth).volume() < 1e-3
        assert (strap ^ tooth.translate((0, 0, up * 0.6))).volume() > 0.05, "the tooth lifts out past the strap"
        # along the seam it meets the window's side after the halves' own clearance, not after the corner's radius besides
        w = np.cross([0.0, 0.0, 1.0], sn["gives"]["teeth"][i - 1]["inward"])
        room = r["report"]["clearance"]
        for way in (1.0, -1.0):
            assert (strap ^ tooth.translate(tuple(way * (room - 0.1) * w))).volume() < 1e-3
            assert (strap ^ tooth.translate(tuple(way * (room + 0.15) * w))).volume() > 1e-2


def test_the_lip_is_kept_off_the_wall_its_own_halfs_teeth_bend(monkeypatch):
    """A pocket case's base read 1.6% strain bare and 4.1 of 3.1 allowed with its own lip and its board's stops on it: the
    breaks beside the teeth grow until the half, read as it is drawn, opens within what it may."""
    import test_shells

    from loadpath import shells
    from loadpath.shapes import shape_from_spec
    strains, read = [], []

    class Read:
        """The base's bare skin, then the base as drawn."""

        def __init__(self, solid, *a, **k):
            read.append(solid.volume())

        def close(self):
            pass

        def spread(self, teeth):
            return 0.05 * np.eye(len(teeth))

        def ride(self, teeth, by):
            return {"push": np.full(len(teeth), 20.0), "strain": 0.01 if len(read) < 2 else strains[len(read) - 2],
                    "strainAcross": 0.01}

        def let_go(self, teeth, arm, way):
            return np.zeros(len(teeth))
    monkeypatch.setattr(wallsnap, "Give", Read)
    monkeypatch.setattr(shells, "_seam_load", lambda *a: {"force": 20.0, "at": [0.0, 0.0, 16.0], "basis": "given"})

    def split(*s):
        strains[:] = s
        read.clear()
        out = tempfile.mkdtemp()
        r = shells.apply_split(test_shells.product(), {"normal": "+z", "at": 15.0, "snaps": {"form": "wall", "count": 2}}, out_dir=out,
                               base_dir=test_shells._DIR)["report"]
        assert r["snaps"]["gives"]["half"] == "base"
        lip = shape_from_spec({"type": "mesh", "path": "cad/lip.stl"}, out).to_manifold()
        assert abs(lip.volume() - r["lip"]["volume"]) < 0.2
        return r["snaps"]["gives"]["withLip"], lip.volume(), r["warnings"]
    free, whole, _ = split(0.03)
    assert free["ok"] and free["lipOff"] == 0.0 and len(read) == 2
    got, less, warned = split(0.08, 0.06, 0.04)                     # 0.05 is allowed
    assert got["ok"] and got["lipOff"] == 6.0 and less < whole - 20.0 and not any("does not open" in w for w in warned)
    assert read[1] > read[2] > read[3], "the lip comes off what is read"
    # what no break mends keeps the lip that read best, and says so
    got, kept, warned = split(0.08, 0.0799)
    assert not got["ok"] and got["lipOff"] == 0.0 and abs(kept - whole) < 0.2 and any("does not open freely" in w for w in warned)


def test_a_half_too_thin_to_solve_is_passed_over(monkeypatch):
    """A room sensor's back of thin slats could not be meshed, and the whole plan ended there instead of trying what is left."""
    import test_shells

    from loadpath import shells

    def thin(*a, **k):
        raise ValueError("the half's wall is too thin in places to be solved")
    monkeypatch.setattr(wallsnap, "Give", thin)
    monkeypatch.setattr(shells, "_seam_load", lambda *a: {"force": 20.0, "at": [0.0, 0.0, 16.0], "basis": "given"})
    split = {"normal": "+z", "at": 12.0, "snaps": {"form": "wall", "count": 2}}
    r = shells.apply_split(test_shells.product(), split, out_dir=tempfile.mkdtemp(), base_dir=test_shells._DIR)
    assert not (r["report"].get("snaps") or {}).get("gives") and "too thin in places" in str(r["report"])


def test_a_load_between_the_vertices_of_a_long_triangle_is_still_carried():
    """A strap's 1.6 mm under the tooth held no vertex of the mesh, and a board box's half was not designed for it at all."""
    from loadpath.crosscheck import _face_shares
    from loadpath.shapes import Box
    pts = np.array([[0, 0, 0], [30, 0, 0], [30, 2, 0], [0, 2, 0]], float)
    nodes, share = _face_shares(pts, np.array([[0, 1, 2], [0, 2, 3]]), Box([11, 0, -1], [13, 2, 1]), 0.1)
    assert share.sum() == pytest.approx(1.0) and share @ pts[nodes] == pytest.approx([12.0, 1.0, 0.0], abs=0.1)
    assert not len(_face_shares(pts, np.array([[0, 1, 2]]), Box([11, 5, -1], [13, 6, 1]), 0.1)[0])
