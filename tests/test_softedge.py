"""Guarded soft edges: blend what can be blended, report the rest, survive a crash.

Run: python3 tests/test_softedge.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest

pytest.importorskip("OCP")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

from loadpath import booleans as B
from loadpath import softedge as S


def box(dx=20, dy=20, dz=20):
    return BRepPrimAPI_MakeBox(dx, dy, dz).Shape()


def test_all_box_edges():
    s, rep = S.soften(box(), "all", 2.0)
    assert rep["ok"] and rep["softened"] == 12 and not rep["skipped"]
    assert B.is_valid(s) and len(B.solids(s)) == 1
    assert 8000 - B.volume(s) == pytest.approx(12 * 20 * 4 * (1 - 3.14159265 / 4) , rel=0.15)


def test_variable_radius_and_selection():
    top = lambda e: abs(S._mid(e)[2] - 20) < 1e-6          # the four top edges
    s, rep = S.soften(box(), top, (1.0, 3.0))
    assert rep["softened"] == 4 and B.is_valid(s)


def test_too_big_radius_is_skipped_not_raised():
    s, rep = S.soften(box(20, 20, 2), "all", 5.0)           # radius larger than the wall
    assert not rep["ok"] and rep["skipped"] and rep["softened"] < 12
    assert B.is_valid(s)


def test_crash_is_survived():
    s, rep = S.soften(box(), "all", 2.0, _crash_on=3)
    assert rep["crashes"] >= 1
    assert [k["edge"] for k in rep["skipped"]] == [3] and rep["softened"] == 11
    assert B.is_valid(s)


def test_script_without_main_guard():
    """A caller's top-level script must not be re-run by the worker."""
    import subprocess
    code = ("import sys; sys.path.insert(0, %r)\nfrom OCP.BRepPrimAPI import BRepPrimAPI_MakeBox\n"
            "from loadpath import softedge as S\nprint('RUN')\n"
            "s, r = S.soften(BRepPrimAPI_MakeBox(10, 10, 10).Shape(), 'all', 1.0)\nprint('DONE', r['softened'])\n"
            % str(Path(__file__).resolve().parents[1]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300).stdout
    assert out.split() == ["RUN", "DONE", "12"], out


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
