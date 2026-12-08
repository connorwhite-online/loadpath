"""
contacts.py: the assembly contact graph and lint on boxes whose gaps, seats and overlaps are known
by construction (no CAD kernel needed). Run: `python3 tests/test_contacts.py` (seconds).
"""
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import contacts, docpack  # noqa: E402


def _box(tmp, name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    b = trimesh.creation.box(hi - lo)
    b.apply_translation((lo + hi) / 2)
    b.export(os.path.join(tmp, name + ".stl"))


def _manifest(tmp, **extra):
    _box(tmp, "base", (0, 0, 0), (60, 40, 10))
    _box(tmp, "servo", (10, 10, 10), (30, 30, 35))              # sits on the base: 20 x 20 = 400 mm2
    _box(tmp, "arm", (10, 10, 35.3), (30, 30, 45))              # 0.3 mm above the servo
    parts = [{"id": k, "name": k, "kind": "printed", "mesh": k + ".stl", "material": "pla"} for k in ("base", "servo", "arm")]
    doc = {"name": "t", "parts": parts, "steps": [{"title": "base", "parts": ["base"]}, {"title": "servo", "parts": ["servo"]},
                                                  {"title": "arm", "parts": ["arm"]}]}
    doc.update(extra)
    return docpack.load(doc, tmp)


def test_graph_reads_gap_contact_and_area():
    with tempfile.TemporaryDirectory() as tmp:
        rep = contacts.lint(_manifest(tmp))
        rows = {(r["a"], r["b"]): r for r in rep["pairs"]}
        assert rows[("base", "servo")]["relation"] == "contact" and abs(rows[("base", "servo")]["area"] - 400) < 40
        assert rows[("arm", "servo")]["relation"] == "near" and abs(rows[("arm", "servo")]["gap"] - 0.3) < 1e-6
        assert ("arm", "base") not in rows
        # the arm touches nothing: the guide adds it to nothing built, and it floats
        assert any("floating: arm" in e for e in rep["errors"]) and any("step 3: arm" in w for w in rep["warnings"])
        assert len(rep["errors"]) == 1          # the servo rests on the base: held against its weight, loose sideways
        assert rep["held"]["servo"]["held"] and rep["held"]["servo"]["free"]
        assert any(w.startswith("loose: servo") for w in rep["warnings"])


def test_mates_are_judged_by_number():
    with tempfile.TemporaryDirectory() as tmp:
        m = _manifest(tmp, mates=[{"a": "base", "b": "servo", "kind": "seat", "minArea": 300},
                                  {"a": "arm", "b": "servo", "kind": "contact"},
                                  {"a": "arm", "b": "servo", "kind": "clear", "min": 0.15},
                                  {"a": "base", "b": "servo", "kind": "seat", "minArea": 900}])
        rep = contacts.lint(m)
        ok = [x["ok"] for x in rep["mates"]]
        assert ok == [True, False, True, False], rep["mates"]
        e = "\n".join(rep["errors"])
        assert "0.300 mm off servo" in e and "needs 900 mm2" in e


def test_interference_unless_a_press_mate_allows_it():
    with tempfile.TemporaryDirectory() as tmp:
        _box(tmp, "housing", (0, 0, 0), (20, 20, 20))
        _box(tmp, "pin", (5, 5, 19.9), (15, 15, 30))             # 0.1 mm into the housing
        doc = {"name": "p", "parts": [{"id": k, "name": k, "kind": "printed", "mesh": k + ".stl", "material": "pla"}
                                      for k in ("housing", "pin")],
               "steps": [{"title": "h", "parts": ["housing"]}, {"title": "p", "parts": ["pin"]}]}
        rep = contacts.lint(docpack.load(doc, tmp))
        assert any("interference: housing and pin" in e and "0.098 mm thick" in e for e in rep["errors"]), rep["errors"]   # mean thickness 2V/S of the shared solid
        doc["mates"] = [{"a": "housing", "b": "pin", "kind": "press", "min": 0.05, "max": 0.2}]
        rep = contacts.lint(docpack.load(doc, tmp))
        assert rep["errors"] == [] and rep["mates"][0]["ok"], rep
        doc["mates"][0].update(min=0.15, max=0.3)               # the fit wants more interference than there is
        assert contacts.lint(docpack.load(doc, tmp))["mates"][0]["ok"] is False


def _doc(tmp, ids, steps, **extra):
    doc = {"name": "t", "parts": [{"id": k, "name": k, "kind": "printed", "mesh": k + ".stl", "material": "pla"} for k in ids],
           "steps": steps}
    doc.update(extra)
    return docpack.load(doc, tmp)


def test_a_part_touching_only_along_an_edge_is_not_held():
    """Proximity is not a load path: a ring that meets its neighbour along a line passes a
    touch tolerance but cannot resist its own weight."""
    with tempfile.TemporaryDirectory() as tmp:
        _box(tmp, "base", (0, 0, 0), (40, 40, 10))
        ring = trimesh.creation.box((10, 10, 10))
        ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 4, [0, 1, 0]))   # diamond: an edge down
        ring.apply_translation((20, 20, 10 + 10 * np.sqrt(2) / 2))
        ring.export(os.path.join(tmp, "ring.stl"))
        rep = contacts.lint(_doc(tmp, ["base", "ring"], [{"title": "b", "parts": ["base"]}, {"title": "r", "parts": ["ring"]}]))
        assert any(r["relation"] == "contact" for r in rep["pairs"])        # within the tolerance...
        assert any("unsupported: ring" in e for e in rep["errors"]), rep   # ...yet no load path


def test_a_chain_of_loose_parts_fails_at_its_first_link():
    with tempfile.TemporaryDirectory() as tmp:
        _box(tmp, "base", (0, 0, 0), (60, 40, 10))
        _box(tmp, "gap", (10, 10, 10.5), (30, 30, 20))                   # 0.5 mm off the base
        _box(tmp, "top", (10, 10, 20), (30, 30, 30))                     # sits on `gap`
        rep = contacts.lint(_doc(tmp, ["base", "gap", "top"],
                                 [{"title": "b", "parts": ["base"]}, {"title": "g", "parts": ["gap"]}, {"title": "t", "parts": ["top"]}]))
        errs = "\n".join(rep["errors"])
        assert "floating: gap" in errs and "floating: top" in errs


def test_a_part_resting_on_a_later_part_is_judged_again_once_that_part_is_held():
    with tempfile.TemporaryDirectory() as tmp:
        _box(tmp, "base", (0, 0, 0), (60, 40, 10))
        _box(tmp, "a_top", (10, 10, 20), (30, 30, 30))          # judged before b_mid, which it rests on
        _box(tmp, "b_mid", (10, 10, 10), (30, 30, 20))
        rep = contacts.lint(_doc(tmp, ["base", "a_top", "b_mid"],
                                 [{"title": "b", "parts": ["base"]}, {"title": "m", "parts": ["b_mid"]}, {"title": "t", "parts": ["a_top"]}]))
        assert rep["errors"] == [], rep["errors"]
        assert rep["held"]["a_top"]["held"] and rep["held"]["b_mid"]["held"]


def test_walls_hold_what_a_floor_cannot_and_a_fastener_ties_the_rest():
    with tempfile.TemporaryDirectory() as tmp:
        _box(tmp, "base", (0, 0, 0), (40, 40, 10))
        _box(tmp, "lid", (0, 0, 20), (40, 40, 25))                       # a lid, 10 mm up, tied by a screw
        _box(tmp, "post", (0, 0, 10), (5, 5, 20))                        # post under the lid, on the base
        _box(tmp, "pcb", (5, 5, 10), (35, 35, 12))                       # on the base, pinned between post and lid? no: just rests
        steps = [{"title": "b", "parts": ["base"]}, {"title": "p", "parts": ["post", "pcb"]},
                 {"title": "l", "parts": ["lid"], "fasteners": [{"into": "post"}]}]
        rep = contacts.lint(_doc(tmp, ["base", "post", "pcb", "lid"], steps))
        assert rep["errors"] == [], rep["errors"]
        assert rep["held"]["lid"]["held"] and rep["held"]["lid"]["free"] == []      # screw: bilateral
        assert any(w.startswith("loose: pcb") for w in rep["warnings"])             # rests: free to lift


def test_fit_sets_the_radial_gap_from_the_same_table_as_the_hole():
    from loadpath.fits import fit_window

    lo, hi = fit_window("slip", 8.0, "plastic")["clearance"]
    with tempfile.TemporaryDirectory() as tmp:
        m = _manifest(tmp, mates=[{"a": "arm", "b": "servo", "kind": "clear", "fit": "slip", "diameter": 8.0}])
        want = lo / 2
        assert contacts.lint(m)["mates"][0]["ok"] is (0.3 >= want)


def test_travel_blocked_by_what_is_built():
    with tempfile.TemporaryDirectory() as tmp:
        _box(tmp, "wall", (0, 0, 0), (10, 40, 40))
        _box(tmp, "lid", (10, 0, 0), (12, 40, 40))               # seats against the wall's face
        _box(tmp, "rib", (14, 15, 0), (16, 25, 40))              # a rib in the lid's way, built first
        parts = [{"id": k, "name": k, "kind": "printed", "mesh": k + ".stl", "material": "pla"} for k in ("wall", "rib", "lid")]
        doc = {"name": "t", "parts": parts, "steps": [{"title": "a", "parts": ["wall", "rib"]},
                                                      {"title": "lid", "parts": ["lid"], "axis": [-1, 0, 0], "distance": 20}]}
        e = contacts.lint(docpack.load(doc, tmp))["errors"]
        assert any("step 2: lid is blocked" in x for x in e), e
        doc["steps"][1]["axis"] = [0, 0, -1]                     # slid in from above instead: free
        doc["steps"][1]["distance"] = 60
        assert not any("blocked" in x for x in contacts.lint(docpack.load(doc, tmp))["errors"])


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try:
            fn()
            print("ok  ", name)
        except Exception:
            fails += 1
            print("FAIL", name)
            traceback.print_exc()
    sys.exit(1 if fails else 0)
