# ci-group: analysis
"""What an enclosure's shell is counted at before it is drawn, and what lands once it is (#234)."""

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


def test_the_joints_are_read_again_on_the_half_that_came_out():
    from loadpath.enclosure import _seam_as_built
    seam = {"half": "cover", "force": 25.9, "g": 348.0, "parts": 0.002, "joints": 4, "target": 1.5, "safetyFactor": 1.8}
    light, heavy = ({"cover": {"massKg": kg}} for kg in (0.0055, 0.0100))
    assert _seam_as_built(seam, light) == {"force": 25.9, "sizedFor": 25.9, "safetyFactor": 1.8, "target": 1.5, "ok": True}
    got = _seam_as_built(seam, heavy)
    assert got["force"] == pytest.approx(41.0, abs=0.1) and got["safetyFactor"] == pytest.approx(1.14, abs=0.01) and not got["ok"]
    # sized for a plug's pull instead, the joints still hold the half in a drop, and the lip it leans on with them
    assert _seam_as_built({**seam, "force": 50.0}, heavy)["force"] == 50.0
    assert _seam_as_built({**seam, "force": 30.0}, heavy, {"ok": True, "safetyFactor": 1.6})["safetyFactor"] == pytest.approx(1.6 * 30 / 40.97, abs=0.01)
    assert _seam_as_built(seam, light, {"ok": False, "safetyFactor": 0.4})["safetyFactor"] == 1.8       # short as planned: said there
    assert _seam_as_built({k: v for k, v in seam.items() if k != "parts"}, heavy) is None


def _tub(**case):
    """An open tub of a 1.2 mm skin, its floor pushed; `case` goes on the drop."""
    ends = lambda z, f: {"shape": {"type": "box", "min": [18, 12, z - 0.7], "max": [30, 19, z + 0.7]}, "force": f}          # noqa: E731
    ext = {"type": "box", "min": [0, 0, 0], "max": [48, 31, 24]}
    half = {"type": "intersect", "shapes": [ext, {"type": "box", "min": [-9, -9, -9], "max": [99, 99, 12]}]}
    rim = {"shape": {"type": "box", "min": [-1, -1, 9], "max": [49, 32, 13]}}
    return {"name": "tub", "material": "pa12", "process": "sls", "minMember": 1.2, "designSpace": half, "skin": {"thickness": 1.2, "of": ext},
            "resolution": {"pitch": 1.2}, "goal": {"safetyFactor": 1.5}, "supports": [rim],
            "loadCases": [{"name": "drop-z", "loads": [ends(0.6, [0, 0, -40])], **case}, {"name": "push", "loads": [ends(0.6, [0, 0, -40])]}]}


def _tub_mesh(floor=1.2):
    from loadpath.shapes import trimesh_from_manifold
    box = lambda lo, hi: shape_from_spec({"type": "box", "min": lo, "max": hi}).to_manifold()                                # noqa: E731
    return trimesh_from_manifold(box([0, 0, 0], [48, 31, 12]) - box([1.2, 1.2, floor], [46.8, 29.8, 13]))


def test_every_reader_of_a_finished_half_drops_the_shell_that_came_out(monkeypatch):
    """The loads count the shell at its bare skin. A half that came out heavier puts that much more into the case that drops
    it, by the shell's share of what lands, and nothing into the others; verify, the tetrahedra and what another solver is
    handed (fe_export) all read it so."""
    from loadpath import verify
    from loadpath.crosscheck import crosscheck
    from loadpath.fe_export import fe_model
    from loadpath.spec import study_from_dict
    falls = {"falls": {"parts": 0.006, "shell": 0.006}}
    plain, falling = study_from_dict(_tub()), study_from_dict(_tub(**falls))
    skin, thick = _tub_mesh(), _tub_mesh(2.4)
    g = plain.material.density * 1e-3
    assert shells.landed_share(falling, skin.volume * g)["drop-z"] == pytest.approx(1.0, abs=0.02)
    more = shells.landed_share(falling, thick.volume * g)
    assert list(more) == ["drop-z"] and more["drop-z"] == pytest.approx(0.5 + 0.5 * thick.volume / skin.volume, rel=0.02)
    a, b = ({c["name"]: c["safetyFactor"] for c in crosscheck(st, thick, size=1.5)["cases"]} for st in (plain, falling))
    assert b["drop-z"] == pytest.approx(a["drop-z"] / more["drop-z"], rel=0.01) and b["push"] == pytest.approx(a["push"], rel=0.01)
    handed = {n: np.abs(f).sum() for n, f, _on in fe_model(falling, thick, size=1.5)["loads"]}
    assert handed["drop-z"] == pytest.approx(40.0 * more["drop-z"], rel=0.01) and handed["push"] == pytest.approx(40.0, rel=0.01)
    monkeypatch.setattr(verify, "_verify_part", lambda st, mesh, *a, **k: st)
    got = {c.name: c for c in verify.verify_part(falling, thick).load_cases}
    assert got["drop-z"].loads[0].force[2] == pytest.approx(-40.0 * more["drop-z"]) and got["push"].loads[0].force[2] == -40.0
    # landed once: what is handed on does not land again
    assert shells.as_landed(verify.verify_part(falling, thick), thick).load_cases[0].loads[0].force[2] == got["drop-z"].loads[0].force[2]


def test_a_half_lands_with_what_the_other_one_came_out_at(tmp_path):
    """A bare cover was read with a bare base under it; the base came out with ribs, and the cover's drop says so."""
    import json

    from loadpath.enclosure import _drops_as_built
    raw = _tub(falls={"parts": 0.004, "shell": 0.008})
    (tmp_path / "cover.json").write_text(json.dumps(raw))
    (tmp_path / "base.json").write_text(json.dumps(dict(raw, loadCases=raw["loadCases"][1:])))
    halves = {h: str(tmp_path / f"{h}.json") for h in ("base", "cover")}
    kg = 1e-6 * _tub_mesh().volume * 1.01

    def read(base, sf, **drop):
        parts = {"base": {"ok": True, "massKg": base, "verify": {"safetyFactor": 9.0}},
                 "cover": {"ok": True, "massKg": kg, "verify": {"safetyFactor": 1.6, "reading": "tetrahedra", "cases": [
                     {"name": "push", "safetyFactor": 1.6}, {"name": "drop-z", "safetyFactor": sf, **drop}]}}}
        _drops_as_built(halves, parts)
        assert parts["base"]["verify"]["safetyFactor"] == 9.0
        return parts["cover"]["ok"], parts["cover"]["verify"]["safetyFactor"]
    assert read(kg, 1.7) == (True, 1.6)                          # as light as it was taken to be, or the push still decides
    ok, sf = read(0.008, 1.7)
    assert not ok and sf == pytest.approx(1.7 * (0.004 + 0.008 * 1.0) / (0.004 + 0.008 + kg), rel=0.05)
    # between the layers, and how far it moves, as well as the stress
    assert read(0.008, 9.0, interlayerSafetyFactor=1.7) == (ok, sf)
    assert read(0.008, 9.0) == (True, 1.6)
    assert read(0.008, 9.0, clearances=[{"name": "port", "travel": 0.28, "maxTravel": 0.3}]) == (False, 1.6)


def test_the_second_half_is_designed_for_the_first_as_it_came_out_and_the_first_again_if_it_must(tmp_path):
    """Sized alone, a near-DAP cover of 2.98 g held its drop at 1.55 of 1.5, and at 1.39 with the base it closes on."""
    import json

    from loadpath.enclosure import _in_turn
    from loadpath.spec import study_from_dict
    raw = _tub(falls={"parts": 0.004, "shell": 0.008})
    halves = {h: str(tmp_path / f"{h}.json") for h in ("base", "cover")}
    for p in halves.values():
        open(p, "w").write(json.dumps(raw))
    bare = 1e-6 * _tub_mesh().volume * 1.01

    def design(base, cover):
        """What each half was told of the other, in turn; a half told holds whatever it is told."""
        parts, told = {}, []
        for half, path in _in_turn(halves, parts):
            st = study_from_dict(json.load(open(path)))
            kg, other = {"base": base, "cover": cover}[half], st.load_cases[0].falls[2]
            lands = shells.landed_share(st, 1e3 * kg)["drop-z"] * 0.012
            assert other is None or lands == pytest.approx(max(0.004 + kg + other, 0.012))
            told.append((half, other))
            parts[half] = {"ok": True, "massKg": kg, "verify": {"safetyFactor": 1.52, "reading": "tetrahedra",
                                                                "cases": [{"name": "drop-z", "safetyFactor": 1.52}]}}
        assert all(q["ok"] and q["verify"]["safetyFactor"] == 1.52 for q in parts.values())
        return told
    assert design(0.008, bare) == [("base", None), ("cover", 0.008)]
    assert design(bare, 0.008) == [("base", None), ("cover", round(bare, 6)), ("base", 0.008)]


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
    report = {"wall": 1.2, "ribWidth": 1.2, "ribHeight": 3.0, "ribPlanes": [[0, 20.0, 3.0]]}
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
    # a cell is in the solid by its middle: on a grid that does not fall on the faces the wall's last layer is still the wall
    lo, full = audit.cells(trimesh_from_manifold(man), 0.17)
    P = lo + (np.argwhere(full) + 0.5) * 0.17
    at = audit.classify(study, report, P, 0.17)[0]
    assert (at == audit.FUNCTIONS.index("filler")).mean() < 0.01


def test_the_summary_says_what_a_wall_no_load_needs_costs():
    from loadpath.enclosure import _headline

    out = {"parts": {"cover": {"ok": True, "designReport": {"thinner": {"says": "no load needs the 1.2 mm wall"}}}, "base": {"ok": True}},
           "retention": {"ok": True}, "interior": {"ok": True, "summary": "9 of 9"}}
    ok, said = _headline(out)
    assert ok and said.endswith("; cover: no load needs the 1.2 mm wall")


def test_an_exterior_written_as_solids_has_the_lining_round_its_port_told_too():
    """A dev board's case is a box less its openings: with no faces to ask, its port kept a lining that stood 0.85 mm into the board,
    and the plan left out the peg that holds the board down, as that "wall" stopped it first."""
    from loadpath.enclosure import _as_surface
    from loadpath.placement import _Rim
    port = {"type": "box", "min": [-6.2, -2.75, 3.8], "max": [6.2, -0.35, 10.5]}
    solid = shape_from_spec({"type": "subtract", "shapes": [{"type": "box", "min": [-15.6, -1.75, 0], "max": [15.6, 46.2, 12]}, port]})
    sh = shape_from_spec(port)
    ops = {"port": {"shape": sh, "region": sh}}
    board = np.array([[6.7, 0.0, 5.0], [-6.7, 0.3, 5.0]])
    told = _Rim(_as_surface(solid), 1.0, ops)
    assert told.room(board, solid.sdf(board)) == pytest.approx([0.75, 1.05], abs=0.01)
    assert not _Rim(solid, 1.0, ops).near
    kept = shape_from_spec(port)
    assert _as_surface(kept) is kept
