# ci-group: resurface
"""A run reads the surface of the part it writes: each bad spot named with where it is, in the report and through MCP, and a
part with one is not called finished. Unread (embreex missing) is said, and is never clean."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

pytest.importorskip("embreex")
pytest.importorskip("manifold3d")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from loadpath import mcp_server, unevenness  # noqa: E402
from loadpath.delivery import NOT_FINISHED, delivery  # noqa: E402
from loadpath.shapes import MeshShape  # noqa: E402
from loadpath.surfaceread import finished, product, read, sentences  # noqa: E402
from test_transitions import _box, _part, _study  # noqa: E402


def _torn():
    teeth = [_box([x, d, 1], [x + 1, 15, 6]) for x, d in zip(range(30), [0.5, 1.5, 2.5, 1.0] * 8)]
    more = [_box([x, 15, 1], [x + 1, 30 - d, 6]) for x, d in zip(range(30), [0.5, 1.5, 2.5, 1.0] * 8)]
    return _part(_box([0, 14, 1], [30, 16, 6]), *teeth, *more)


def _delivered(surface, passes=True):
    o = {"mass": 10.0, "volumeFraction": 0.2, "safetyFactor": 2.4, "passes": passes, "cases": [], "surface": surface, "stl": "p.stl"}
    return delivery({"outcomes": [o], "best": 0}, {"goal": {"safetyFactor": 2.0}})


def test_a_torn_joint_is_named_with_its_place_and_the_part_is_not_finished():
    s = read(_study(), _torn())
    f = s["findings"][0]
    assert s["ok"] is False and s["checks"] == {"joints": "1 found", "facets": "clean", "flats": "clean"}, s
    assert f["what"] == "ragged edge" and f["where"] == "pad" and 0 <= f["at"][0] <= 30 and f["at"][2] == pytest.approx(2, abs=0.1), f
    d = _delivered(s)
    assert d["passes"] is True and d["finished"] is False and d["surface"] == s        # strong, and said not to be done
    assert any(w.startswith("surface: ragged edge at 'pad' near [") for w in d["warnings"]), d["warnings"]
    assert d["makeIt"].startswith(NOT_FINISHED)


def test_many_faults_of_one_place_are_one_warning():
    f = {"part": "cover", "check": "joints", "what": "bare plate", "where": "mount-battery", "at": [1.0, 2.0, 3.0], "why": "thin"}
    b = {"ok": False, "checks": {}, "findings": [f] * 8 + [{**f, "where": f"mount-{i}"} for i in range(9)]}
    said = sentences(b)
    assert said[0] == "surface: bare plate at cover 'mount-battery' near [1.0, 2.0, 3.0]: thin, and 7 more like it there", said
    assert len(said) == 7 and said[-1].startswith("surface: 4 more places"), said


def test_a_drawn_joint_is_finished():
    s = read(_study(), _part(_box([0, 0, 1], [30, 30, 20])))
    d = _delivered(s)
    assert s["ok"] is True and s["checks"] == {"joints": "clean", "facets": "clean", "flats": "clean"} and d["finished"] is True and s["notRead"]
    assert not [w for w in d["warnings"] if w.startswith("surface")] and not d["makeIt"].startswith(NOT_FINISHED)
    assert _delivered(s, passes=False)["finished"] is False


def test_a_missing_package_is_not_read_and_not_clean(monkeypatch):
    for name in [m for m in sys.modules if m.split(".")[0] == "embreex"]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "embreex", None)
    s = read(_study(), _torn())
    assert s["ok"] is None and "embreex is not installed" in s["checks"]["joints"], s
    d = _delivered(s)
    assert d["finished"] is None and any("not known to be clean" in w for w in d["warnings"]), d
    assert finished(True, None) is None


def test_a_face_in_two_planes_is_a_patchwork():
    lid = trimesh.boolean.union([_box([0, 0, 0], [30, 30, 2.0]), _box([0, 0, 0], [15, 30, 2.1])], engine="manifold")
    V = lid.vertices.copy()
    V[(np.abs(V[:, 0] - 15) < 0.01) & (V[:, 2] > 2.05), 0] -= 1.0              # a shallow ramp between them, as ours come out
    s = read(_study(preserve=False), trimesh.Trimesh(V, lid.faces))
    assert s["checks"]["flats"] == "1 found" and s["ok"] is False, s
    assert s["findings"][0]["what"] == "patchwork" and 13 < s["findings"][0]["at"][0] < 16, s


def test_a_step_is_graded_as_surface_check_grades_it(tmp_path, monkeypatch):
    pytest.importorskip("OCP")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    from loadpath import classa, step

    f = str(tmp_path / "box.step")
    step.write_step(BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape(), f)
    st, part = _study(), _part(_box([0, 0, 1], [30, 30, 20]))
    s = read(st, part, step=f)
    assert s["ok"] is True and s["checks"]["step"] == "nothing to read", s      # facets: read on the mesh
    monkeypatch.setattr(step, "_faces_report", lambda *a: {"smoothArea": 1.0})
    monkeypatch.setattr(classa, "check_file", lambda p, **k: {
        "failures": [{"metric": "G1", "value": 0.4, "unit": "deg", "limit": 0.1, "edge": 7, "faces": [1, 2], "point": [1, 2, 3]},
                     {"metric": "wiggle", "value": 5, "unit": "extrema", "limit": 3, "face": 4, "point": [4, 5, 6]},
                     {"metric": "flat", "value": 0.1, "unit": "mm", "limit": 0.01, "point": [7, 8, 9], "pieces": 3, "flatness": 0.1, "area": 90.0}],
        "faceWiggle": {"failures": [{"face": 4, "from": [4, 5, 6], "heightUm": 12.0, "turnDeg": 2.0}]}})
    s = read(st, part, step=f)
    assert [(x["what"], x["where"], x["at"][0]) for x in s["findings"]] == [
        ("G1", "STEP edge 7 (faces 1-2)", 1), ("wiggle", "STEP face 4", 4), ("patchwork", "flat face of 90 mm2", 7), ("ripple", "STEP face 4", 4)], s


def _half(lo, hi, back):
    """Half (x from lo to hi) of a wall with its outside at y = 0, `back(x)` thick, and a 12 x 6 hole across x = 0."""
    from shapely.geometry import Polygon

    x = np.linspace(lo, hi, 81)
    wall = trimesh.creation.extrude_polygon(Polygon([(lo, 0), (hi, 0)] + [(q, back(q)) for q in x[::-1]]), 20)
    return wall.apply_translation([0, 0, -10]).difference(trimesh.creation.box((12, 30, 6)), engine="manifold")


@pytest.mark.parametrize("back, ok", [(lambda x: 1.6, True), (lambda x: 1.8 + 0.6 * np.sin(1.3 * x), False)])
def test_a_port_across_the_split_is_read_on_both_halves(back, ok):
    st, whole = _study(preserve=False), _box([-20, 0, -10], [20, 25, 10])
    halves = {"base": (st, _half(-20, 0, back)), "cover": (st, _half(0, 20, back))}
    port = {"id": "usb", "tool": trimesh.creation.box((12, 30, 6)), "inward": "+y"}
    s = product(halves, whole, [port])
    assert s["checks"]["opening 'usb'"] == ("clean" if ok else "1 found") and set(s["parts"]) == {"base", "cover"}, s
    assert s["ok"] is ok and (ok or (s["findings"][0]["where"] == "usb" and s["findings"][0]["at"] == [0.0, 0.0, 0.0])), s
    slant = product(halves, whole, [{**port, "inward": [0, 1, 1]}])
    assert slant["ok"] is None and slant["checks"]["opening 'usb'"].startswith("not read"), slant
    alone = product({**halves, "cover": None}, whole)
    assert alone["ok"] is None and "not delivered" in alone["checks"]["joints (cover)"], alone


@pytest.mark.parametrize("lump", [False, True])
def test_a_torn_snap_pocket_names_its_half(lump, tmp_path):
    wall = _box([-10, -6, -16], [10, 6, 0]).difference(_box([-4, -2, -10], [4, 2, 0.01]), engine="manifold")
    if lump:
        wall = wall.union(_box([3.1, -2.05, -9], [4.1, 2.05, -4]), engine="manifold")
    _box([-4, -2, -10], [4, 2, 0]).export(tmp_path / "room.stl")          # (relative to the run's folder, as its report has it)
    room = {"type": "mesh", "path": "room.stl"}
    split = {"cut": {"normal": "+z"}, "snaps": {"sites": [{"id": "snap-0", "hookOn": "cover", "at": [0, 0, 0]}]},
             "snapsGeometry": [{"id": "snap-0", "room": room}]}
    st = _study(preserve=False)
    s = product({"base": (st, wall), "cover": (st, _box([-10, -6, 0], [10, 6, 4]))}, report={"split": split}, base_dir=str(tmp_path))
    assert s["ok"] is not lump and s["checks"]["snap pockets"] == ("1 found" if lump else "clean"), s
    assert not lump or (s["findings"][0]["part"], s["findings"][0]["where"]) == ("base", "snap-0")


def test_a_run_reads_the_part_it_wrote_and_mcp_says_so(tmp_path):
    from test_interface import TINY

    d = tmp_path / "job"
    (d / "out").mkdir(parents=True)
    (d / "study.json").write_text(json.dumps(TINY))
    p = subprocess.run([sys.executable, "-m", "loadpath", "run", str(d / "study.json"), "--out", str(d / "out"), "--viewer", "none",
                        "--no-render", "--no-bundle"], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads((d / "out" / "report.json").read_text())
    s = r["deliver"]["surface"]
    assert "joints" in s["checks"] and not s["checks"]["joints"].startswith("not read") and s["seconds"] < 0.2 * r["seconds"] + 2, s
    assert r["deliver"]["finished"] is (None if s["ok"] else False)       # (its goal is a volume fraction: nothing to pass)
    # read back by MCP, with a fault put in: named, and said before anything is offered
    bad = read(_study(), _torn())
    r["outcomes"][r["best"]]["surface"] = bad
    r["deliver"].update(surface=bad, finished=False)
    info, _ = mcp_server._study_status(str(d), r)
    assert info["deliver"]["surface"]["findings"][0]["where"] == "pad" and info["next"].startswith(NOT_FINISHED)
    assert any("'pad'" in a for a in info["outcomes"][r["best"]]["attention"]), info["outcomes"]


def test_verify_reads_an_edited_part(tmp_path):
    from loadpath.tasks import verify_mesh

    trimesh.boolean.union([_torn(), _box([12, 14, 1], [18, 16, 30])], engine="manifold").export(tmp_path / "torn.stl")
    r = verify_mesh(_study().raw, str(tmp_path / "torn.stl"), max_cells=4000)
    assert r["surface"]["findings"][0]["where"] == "pad" and r["finished"] is False, r
    assert any(a.startswith("surface: ragged") for a in r["attention"]), r["attention"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_raw_facets_are_named_and_what_is_drawn_so_is_not():
    """A stub's end of bare triangles, away from every kept region, had no reading (issue #224: a motor mount's side posts)."""
    stub = trimesh.creation.icosphere(subdivisions=1, radius=2.5)
    stub.vertices *= 1 + 0.25 * np.random.default_rng(1).uniform(-1, 1, len(stub.vertices))[:, None]
    stub.apply_translation([15, 15, 20])
    rough = _part(_box([0, 0, 1], [30, 30, 20])).union(stub, engine="manifold")
    st = _study()
    s = read(st, rough)
    f = [x for x in s["findings"] if x["check"] == "facets"]
    assert s["ok"] is False and len(f) == 1 and np.linalg.norm(np.subtract(f[0]["at"], [15, 15, 22])) < 3, s
    assert unevenness.facets(rough) and not unevenness.facets(rough, [MeshShape(stub)])          # a knurl somebody drew
    # chamfered sockets and tessellated rounds are edges between drawn faces
    plate = _box([0, 0, 0], [30, 30, 4])
    for x in range(4, 28, 4):
        pin = trimesh.convex.convex_hull(np.array([[x + a * r, 10 + b * r, z] for r, z in ((0.6, -1), (0.6, 3.5), (1.2, 4.1)) for a in (-1, 1) for b in (-1, 1)]))
        plate = plate.difference([pin, trimesh.creation.cylinder(0.8, 12, sections=24).apply_translation([x, 20, 2])], engine="manifold")
    assert unevenness.facets(plate) == []


def test_a_products_own_lumps_count_and_its_makers_outside_does_not():
    lump = trimesh.creation.icosphere(subdivisions=1, radius=2.5)
    lump.vertices *= 1 + 0.25 * np.random.default_rng(1).uniform(-1, 1, len(lump.vertices))[:, None]
    wall, kept = _box([-10, -6, -16], [10, 6, 0]), lump.copy().apply_translation([0, -6, -8])
    half = wall.union(kept, engine="manifold")
    st = _study(preserve=False)
    st.preserve = [SimpleNamespace(id="mount", shape=MeshShape(kept))]                 # (a mount we grew is a kept region of the half)
    n = [len([f for f in product({"base": (st, half)}, outside)["findings"] if f["check"] == "facets"]) for outside in (wall, half)]
    assert n[0] and not n[1], n
