# ci-group: resurface
"""The grown body meets a drawn boss's end face with a clean edge (#218, #215): reconstruct._cover.

The field is made by hand, so nothing but the delivery step is read: an elbow, one boss in the corner of two round members that both stop
just under its end faces, as the bell crank's pivot has. Before, the cover's edge crossed the corner boss's rim back and forth."""
import numpy as np
import pytest

pytest.importorskip("embreex")
pytest.importorskip("manifold3d")

import loadpath.reconstruct as rc  # noqa: E402
from loadpath.domain import build_domain  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402
from loadpath.transitions import RAGGED, transitions  # noqa: E402


def _boss(name, x, y, r):
    return {"id": name, "shape": {"type": "cylinder", "center": [x, y, 0], "axis": "z", "length": 10, "r": r}}


ELBOW = {
    "name": "elbow", "material": "alsi10mg", "process": {"type": "lpbf"}, "minMember": 2.5,
    "designSpace": [{"type": "box", "min": [-12, -12, -5], "max": [34, 34, 5]}],
    "preserve": [_boss("corner", 0, 0, 9), _boss("a", 24, 0, 6), _boss("b", 0, 24, 6)],
    "keepOut": [{"id": n, "shape": {"type": "cylinder", "center": [x, y, 0], "axis": "z", "length": 14, "r": 3}}
                for n, x, y in (("pin", 0, 0), ("pin-a", 24, 0), ("pin-b", 0, 24))],
    "supports": [{"region": "pin"}],
    "loadCases": [{"name": "push", "loads": [{"region": "pin-a", "force": [0, 300, 0]}, {"region": "pin-b", "force": [300, 0, 0]}]}],
    "goal": {"volumeFraction": 0.3}, "resolution": {"pitch": 1.2},
}


def _elbow(**changes):
    st = study_from_dict({**ELBOW, **changes})
    d = build_domain(st)
    c = d.mesh.elem_centers()

    def arm(a):                                     # 7 mm wide, 8.4 mm high: 0.8 mm under the end faces
        t = np.clip(c[:, a] / 24.0, 0.0, 1.0)
        return np.hypot(np.hypot(c[:, a] - 24.0 * t, c[:, 1 - a]) / 3.5, c[:, 2] / 4.2) - 1.0

    x = np.clip(0.5 - 3.0 * np.minimum(arm(0), arm(1)) / d.pitch, 0.0, 1.0)
    return st, d, np.where(d.preserve, 1.0, x)


@pytest.fixture(scope="module")
def elbow():
    st, d, x = _elbow()
    return st, rc.reconstruct(st, d, x)


def test_the_cover_meets_every_rim_cleanly(elbow):
    st, (mesh, info) = elbow
    assert info["watertight"] and info["bodies"] == 1
    rep = {r["region"]: r for r in transitions(st, mesh)["regions"]}
    assert max(r["raggedShare"] for r in rep.values()) < 0.5 * RAGGED, rep
    assert max(r["tornPatch"] for r in rep.values()) < 3


def test_without_it_the_corner_boss_is_torn(monkeypatch):
    """The field does show the defect: the drawn faces standing `inset` inside everywhere, as they did."""
    monkeypatch.setattr(rc, "_cover", lambda du, sd, *a: sd + a[-2])
    st, d, x = _elbow()
    mesh, _ = rc.reconstruct(st, d, x)
    corner = transitions(st, mesh)["regions"][0]
    assert corner["raggedShare"] > RAGGED


def test_a_side_no_member_reaches_is_the_drawn_cylinder(elbow):
    """No collar: away from both members the boss's side is the drawn one, its whole height."""
    _, (mesh, _) = elbow
    t = np.radians(np.arange(160.0, 291.0, 5.0))        # the members leave along +x and +y
    for z in (-4.8, -2.0, 0.0, 2.0, 4.8):
        o = np.column_stack([20 * np.cos(t), 20 * np.sin(t), np.full(len(t), z)])
        hit, _, _ = mesh.ray.intersects_location(o, np.column_stack([-np.cos(t), -np.sin(t), np.zeros(len(t))]), multiple_hits=False)
        r = np.hypot(hit[:, 0], hit[:, 1])
        assert len(hit) == len(t) and np.abs(r - 9.0).max() < 0.02


def test_a_seat_under_a_screw_head_keeps_a_whole_wall_round_it():
    """The boss's end face is a seat inside the design space and the head's clearance starts on it: the wall round the clearance came
    out in parts, with a chip at the seat's rim wherever it ended (wall bracket)."""
    raw = {**ELBOW, "minMember": 3.0, "designSpace": [{"type": "box", "min": [-12, -12, 0], "max": [34, 12, 14]}],
           "preserve": [{"id": "seat", "shape": {"type": "cylinder", "center": [0, 0, 3], "axis": "z", "length": 6, "r": 6}}],
           "keepOut": [{"id": "screw", "shape": {"type": "cylinder", "center": [0, 0, 3], "axis": "z", "length": 20, "r": 2.75}},
                       {"id": "head", "shape": {"type": "cylinder", "p0": [0, 0, 6], "p1": [0, 0, 15], "r": 5.5}}],
           "supports": [{"region": "screw"}],
           "loadCases": [{"name": "push", "loads": [{"shape": {"type": "box", "min": [30, -12, 0], "max": [34, 12, 14]}, "force": [0, 0, -100]}]}],
           "resolution": {"pitch": 1.8}}
    st = study_from_dict(raw)
    d = build_domain(st)
    c = d.mesh.elem_centers()
    beam = np.maximum(np.abs(c[:, 1]) - 7.0, np.abs(c[:, 2] - 6.0) - 4.0)       # runs over the boss from x = -3 on: open at the back
    x = np.clip(0.5 - np.maximum(beam, -3.0 - c[:, 0]) / d.pitch, 0.0, 1.0)
    mesh, info = rc.reconstruct(st, d, np.where(d.preserve, 1.0, x))
    seat = transitions(st, mesh)["regions"][0]
    assert info["watertight"] and seat["raggedShare"] < RAGGED and seat["tornPatch"] < 3, seat


@pytest.mark.parametrize("gap", [5.0, 7.0])
def test_a_gap_between_two_members_over_a_seat_stays_open(gap):
    """Two legs leave a seat's boss side by side, a screw's head between them: the gap over the head is the body's own. The cover closed it
    with a strap the body never had (23 to 25 of these 27 points were solid; 3% of a wall bracket, `_cover`)."""
    raw = {**ELBOW, "minMember": 3.0, "designSpace": [{"type": "box", "min": [-15, -15, 0], "max": [34, 15, 20]}],
           "preserve": [{"id": "seat", "shape": {"type": "cylinder", "center": [0, 0, 3], "axis": "z", "length": 6, "r": 6}}],
           "keepOut": [{"id": "screw", "shape": {"type": "cylinder", "center": [0, 0, 3], "axis": "z", "length": 20, "r": 2.75}},
                       {"id": "head", "shape": {"type": "cylinder", "p0": [0, 0, 6], "p1": [0, 0, 25], "r": 5.5}}],
           "supports": [{"region": "screw"}],
           "loadCases": [{"name": "push", "loads": [{"shape": {"type": "box", "min": [30, -15, 0], "max": [34, 15, 20]}, "force": [0, 0, -100]}]}],
           "resolution": {"pitch": 1.8}}
    st = study_from_dict(raw)
    d = build_domain(st)
    c = d.mesh.elem_centers()
    high = np.abs(c[:, 2] - 7.0) - 6.0
    legs = np.maximum(np.maximum(np.abs(np.abs(c[:, 1]) - gap / 2 - 3.0) - 3.0, high), -5.0 - c[:, 0])      # 6 mm wide each
    x = np.clip(0.5 - np.minimum(legs, np.maximum(28.0 - c[:, 0], high)) / d.pitch, 0.0, 1.0)
    mesh, info = rc.reconstruct(st, d, np.where(d.preserve, 1.0, x))
    in_gap = [[a, b, h] for a in (6.0, 6.5, 7.0) for b in (-1.0, 0.0, 1.0) for h in (7.5, 8.5, 9.5)]
    assert info["watertight"] and mesh.contains(in_gap).sum() <= 3
    seat = transitions(st, mesh)["regions"][0]
    assert seat["raggedShare"] < 0.5 * RAGGED and seat["tornPatch"] < 3, seat


def _back_and_forth(mesh, z, side):
    """Degrees the outline of the flat face on z = `z` turns beyond one full turn, the worst of its rims, read every 0.25 mm: teeth too
    fine for `transitions` (an elbow's cast boss reads 4% ragged with and without them)."""
    import trimesh

    on = (np.abs(mesh.triangles[:, :, 2] - z).max(axis=1) < 1e-6) & (mesh.face_normals[:, 2] * side > 0.99)
    edge, n = np.unique(np.sort(trimesh.Trimesh(mesh.vertices, mesh.faces[on], process=False).edges, axis=1), axis=0, return_counts=True)
    to = {}
    for a, b in edge[n == 1]:
        to.setdefault(a, []).append(b)
        to.setdefault(b, []).append(a)
    worst, left = 0.0, set(to)
    while left:
        loop, at = [], min(left)
        while at in left:
            left.remove(at)
            loop.append(at)
            at = next((q for q in to[at] if q in left), at)
        p = mesh.vertices[loop + loop[:1]][:, :2]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if s[-1] < 1.0:
            continue
        q = np.column_stack([np.interp(np.arange(0.0, s[-1], 0.25), s, p[:, k]) for k in (0, 1)])
        d = np.roll(q, -1, axis=0) - q
        way = np.arctan2(d[:, 1], d[:, 0])
        turn = np.diff(np.r_[way, way[0]])
        worst = max(worst, np.degrees(np.abs((turn + np.pi) % (2 * np.pi) - np.pi).sum()) - 360.0)
    return worst


def test_a_cast_boss_has_no_saw_teeth_round_its_end_face(monkeypatch):
    """The drafted design space ended on the end face's own plane, so the mesh wandered over it there; now the body runs on past the
    plane and the exact trim ends it."""
    st, d, x = _elbow(process=None, casting={"draw": "+z", "sides": 2, "draft": 1.5})

    def worst():
        mesh = rc.reconstruct(st, d, x)[0]
        return max(r["raggedShare"] for r in transitions(st, mesh)["regions"]), max(_back_and_forth(mesh, 5.0 * k, k) for k in (1, -1))

    now, rims = worst(), rc._past_rims
    monkeypatch.setattr(rc, "_past_rims", lambda *a, back=0.5, **k: rims(*a, back=back, **k) if back != 2.0 else [])      # as it was: only the cover runs on
    was = worst()
    assert now[0] < 0.5 * RAGGED and now[1] < 360.0 and was[1] > 2.0 * now[1], (now, was)
