# ci-group: resurface
"""A seat a screw head or a horn stands on, and bosses drawn as one region (#219): reconstruct._seat_clearances, reconstruct._pieces."""
import numpy as np
import pytest

pytest.importorskip("embreex")
pytest.importorskip("manifold3d")

import loadpath.reconstruct as rc  # noqa: E402
from loadpath.domain import build_domain  # noqa: E402
from loadpath.shapes import Cylinder, Union  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402
from loadpath.transitions import transitions  # noqa: E402


def _z(x, z0, z1, r):
    return {"type": "cylinder", "p0": [x, 0, z0], "p1": [x, 0, z1], "r": r}


RAW = {
    "name": "two seats", "material": "alsi10mg", "process": {"type": "lpbf"}, "minMember": 3.0,
    "designSpace": [{"type": "box", "min": [-12, -12, 0], "max": [40, 12, 14]}],
    "preserve": [{"id": "seats", "shape": {"type": "union", "shapes": [_z(0, 0, 6, 6), _z(28, 0, 6, 6)]}}],
    "keepOut": [{"id": "screw-0", "shape": _z(0, -7, 13, 2)}, {"id": "screw-1", "shape": _z(28, -7, 13, 2)},
                {"id": "head-0", "shape": _z(0, 6, 15, 4.6)}, {"id": "head-1", "shape": _z(28, 6, 15, 4.6)}],
    "supports": [{"region": "screw-0"}], "loadCases": [{"name": "push", "loads": [{"region": "screw-1", "force": [0, 0, -100]}]}],
    "goal": {"volumeFraction": 0.3}, "resolution": {"pitch": 1.5},
}


def _bridge():
    """A bar from seat to seat, a little higher than they are, ending over the middle of each."""
    st = study_from_dict(RAW)
    d = build_domain(st)
    c = d.mesh.elem_centers()
    bar = np.maximum.reduce([np.abs(c[:, 1]) - 7.0, np.abs(c[:, 2] - 5.0) - 3.5, np.abs(c[:, 0] - 14.0) - 15.0])
    return st, d, np.where(d.preserve, 1.0, np.clip(0.5 - bar / d.pitch, 0.0, 1.0))


def _film(mesh):
    """Square mm of material above the seats' ring between the head's clearance and the boss's rim."""
    a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    p = np.concatenate([np.column_stack([x + r * np.cos(a), r * np.sin(a), np.full(len(a), 6.3)]) for x in (0, 28) for r in (4.8, 5.3, 5.8)])
    return float(mesh.contains(p).mean())


def test_what_grows_onto_a_ring_too_narrow_for_a_member_is_cleared_to_the_boss_s_rim(monkeypatch):
    st, d, x = _bridge()
    assert [c.id for c in rc._seat_clearances(st, d, x)] == ["head-0-seat", "head-1-seat"]
    mesh, info = rc.reconstruct(st, d, x)
    after = max(transitions(st, mesh)["regions"], key=lambda r: r["raggedShare"])
    assert info["watertight"] and info["bodies"] == 1
    assert [k.id for k in st.keep_out] == [k["id"] for k in RAW["keepOut"]]      # the study itself is left alone
    monkeypatch.setattr(rc, "_seat_clearances", lambda *a: [])
    monkeypatch.setattr(rc, "_pieces", list)
    film, _ = rc.reconstruct(st, d, x)
    before = max(transitions(st, film)["regions"], key=lambda r: r["raggedShare"])
    print(_film(film), _film(mesh), before["raggedShare"], after["raggedShare"])
    assert _film(mesh) == 0.0 < _film(film)
    assert after["raggedShare"] < before["raggedShare"]


def test_a_seat_the_body_stands_all_round_or_a_wide_ring_is_left_alone():
    st, d, x = _bridge()
    assert not rc._seat_clearances(st, d, np.ones_like(x))                       # a counterbore already
    wide = study_from_dict({**RAW, "keepOut": RAW["keepOut"][:2] + [{"id": "head-0", "shape": _z(0, 6, 15, 2.5)}]})
    assert not rc._seat_clearances(wide, d, x)


def test_only_a_union_of_separate_pieces_is_read_piece_by_piece():
    a, b, c = (Cylinder(np.array([x, 0, 0.0]), np.array([x, 0, 5.0]), 3.0) for x in (0.0, 10.0, 4.0))
    assert rc._pieces([Union([a, b])]) == [a, b]
    joined = Union([a, c])
    assert rc._pieces([joined, b]) == [joined, b]


def test_a_hub_face_bare_in_the_field_is_cleared_too():
    """Nothing grown past the seat's plane: the mesh still dipped a quarter of a millimetre under it, in a wandering film (yoke, 17% of the rim)."""
    st, d, x = _bridge()
    c = d.mesh.elem_centers()
    assert [k.id for k in rc._seat_clearances(st, d, np.where(c[:, 2] > 6.0, 0.0, x))] == ["head-0-seat", "head-1-seat"]


def test_a_wall_left_thinner_than_a_member_past_a_cleared_seat_goes_whole():
    """The body laps the boss 1.2 mm deep and runs 4 mm past its seat: cleared to the boss's rim that lap is a wall with nothing behind it."""
    st, d, _ = _bridge()
    c = d.mesh.elem_centers()
    lap = np.maximum(np.hypot(c[:, 0], c[:, 1]) - 7.2, np.maximum(c[:, 2] - 10.0, -c[:, 0]))
    bar = np.maximum.reduce([np.abs(c[:, 1]) - 4.0, np.abs(c[:, 2] - 3.0) - 2.5, np.abs(c[:, 0] - 14.0) - 14.0])
    mesh, info = rc.reconstruct(st, d, np.where(d.preserve, 1.0, np.clip(0.5 - np.minimum(lap, bar) / d.pitch, 0.0, 1.0)))
    a = np.radians(np.arange(-60.0, 61.0, 5.0))
    wall = np.concatenate([np.column_stack([r * np.cos(a), r * np.sin(a), np.full(len(a), 8.5)]) for r in (6.2, 6.6, 7.0)])
    assert info["watertight"] and not mesh.contains(wall).any()
