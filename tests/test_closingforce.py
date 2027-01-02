"""The push a snap takes to close and a hook left bent (loadpath/closing.py), against Bayer's "Snap-Fit Joints for Plastics",
its worked examples, and boxes known by hand."""
# ci-group: seats
import math

import numpy as np
import pytest

pytest.importorskip("manifold3d")

from loadpath.closing import RISE, closing_rows, held_limit, push, ramp, rubbing, secant, _solid, catches
from loadpath.evals.fits import box, mesh
from loadpath.interior import _Reading

TAN30 = math.tan(math.radians(30))


def up(y, slope, land=1.0):
    """(s, h) of a hook that rides up `slope` to y and stays there for `land`."""
    s = np.arange(0.0, land + y / slope + 2 * RISE, RISE)
    return s, np.clip((land + y / slope - s) * slope, 0.0, y)


@pytest.mark.parametrize("P, W", [(32.5, 58.5), (748.0, 1346.0)])
def test_bayers_worked_examples(P, W):
    """Example I, a PC hook of 2.4 mm: 32.5 N across, 58.5 along. Example III, a lamp cover's 2 mm bead: 748 and 1346 N.
    Both on a 30 degree slope with friction 0.6."""
    y = 2.4 if P < 100 else 2.0
    assert push(P / y, *up(y, TAN30), 0.6) == pytest.approx(W, rel=0.01)


def test_friction_is_the_materials_own():
    pc = {"material": {"name": "pc", "E": 2400, "strength": 65, "density": 1.2}}
    lo, hi, known = rubbing(pc, pc)
    assert known and 0.5 * (lo + hi) == pytest.approx(0.6)                                  # what Bayer's examples take
    assert rubbing({"material": "pa12"}, {"material": "abs"}) == (0.30, 0.65, True)         # two plastics: no more than the table
    assert not rubbing({"material": "petg"}, {"material": "petg"})[2]                       # no figure: a span, and it says so
    assert rubbing({"material": {"base": "petg", "friction": 0.31}}, {"material": "petg"}) == (0.31, 0.31, True)
    assert rubbing({"material": "tpu"}, {"material": "petg"}) is None


def test_a_square_edge_locks():
    s = np.arange(0.0, 3.0, RISE)
    assert push(10.0, s, np.where(s < 1.5, 0.6, 0.0), 0.3) == math.inf


def test_a_plastic_softens_as_it_is_strained():
    """A 2400 MPa polycarbonate that yields at 66 MPa and 6.1%: Bayer's example takes 1815 MPa at 2%, off its own curve."""
    assert secant(2400.0, 66.0, 0.061, 0.0) == 2400.0
    assert secant(2400.0, 66.0, 0.061, 0.061) == pytest.approx(66.0 / 0.061)
    assert secant(2400.0, 66.0, 0.061, 0.02) == pytest.approx(1815.0, rel=0.10)


def prism(points, wide, y0):
    """An outline in x, z drawn `wide` along y."""
    import manifold3d
    turn = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, y0 + wide], [0, 1.0, 0, 0]])
    return manifold3d.Manifold.extrude(manifold3d.CrossSection([np.array(points, float)], manifold3d.FillRule.NonZero), wide).transform(turn)


def hooked(undercut=0.6, long=12.0, thick=1.5, wide=6.0, tip=None, gap=0.4, made=("sls", "pa12"), press=0.0, accuracy=0.1, lean=TAN30):
    """A lid with one arm hanging `long` to its tooth's ledge, riding up a slope of `lean` and under a ledge of the base. The arm stands `gap`
    off the wall; `press`: its window is that much too shallow to let it all the way back."""
    x, tip, y0, mid = 10.0, tip or thick, 20.0 - wide / 2, -long
    rise = (undercut + gap) / lean
    arm = prism([(x - thick, 1.0), (x, 1.0), (x, mid), (x + undercut + gap, mid), (x + undercut + gap, mid - 0.6), (x, mid - 0.6 - rise), (x - tip, mid - 0.6 - rise)],
                wide, y0)
    deep = long + 0.6 + rise + 2.0
    lid = box((40, 40, 6), (-10, 0, 0)) + arm + box((6, 6, 3), (22, 2, -3))
    base = box((50, 50, deep + 2), (-15, -5, -deep - 2)) - box((thick + gap + 9.0, wide + 4, deep), (x - thick - 9.0, y0 - 2, -deep + 1e-3))
    deep = undercut - press if press else undercut + gap + 2
    base -= box((deep, wide + 4, rise + 2.0), (x + gap - 1e-3, y0 - 2, mid - rise - 2.0))                        # the window; its top edge is the ledge
    base -= box((6.8, 6.8, 4), (21.6, 1.6, -4)) + box((3.4, 3.4, 4), (21.8, 33.8, -2.2))
    parts = [{"id": i, "shape": mesh(m), "process": made[0], "material": made[1], "accuracy": accuracy} for i, m in (("base", base), ("lid", lid))]
    parts[1]["held"] = "snap"
    return {"name": "hook", "parts": parts, "components": [{"id": "c", "shape": mesh(box((3, 3, 3), (22, 34, -2))), "mass": 0.001}]}


def read(product):
    return {q["subject"]: q for q in closing_rows(_Reading(product, None))}


def test_the_slope_is_read_off_the_solids():
    r = _Reading(hooked(), None)
    lid, base = (_solid(next(b for b in r.parts if b.id == i).mesh) for i in ("lid", "base"))
    c, = catches(lid, base, "+z")
    s, h = ramp(lid, base, c)
    assert h.max() == pytest.approx(0.6, abs=0.02)
    rising = -np.diff(h)[(h[1:] > 0.1) & (h[:-1] < 0.55) & (h[:-1] > 0)] / RISE
    assert rising == pytest.approx(TAN30, abs=0.03)
    assert push(10.0, s, h, 0.45) == pytest.approx(10 * 0.6 * (0.45 + TAN30) / (1 - 0.45 * TAN30), rel=0.06)


def test_bayers_hook_read_as_a_part():
    """Example I drawn whole: 19 mm long, 9.5 wide, 3.28 thick at the root and half that at the tip, 2.4 mm undercut, PC with a
    secant modulus of 1815 MPa: 58.5 N by the guide, which holds its root still."""
    pc = {"name": "pc", "E": 1815.0, "nu": 0.38, "strength": 72.6, "density": 1.2}
    q = read(hooked(undercut=2.4, long=19.0, thick=3.28, tip=1.64, wide=9.5, gap=0.2, accuracy=0.0, made=("milling", pc)))["lid: push"]
    assert q["least"] < 1.15 * 58.5 and q["value"] > 0.85 * 58.5, q


def test_a_sound_hook_closes_by_hand_and_stands_free():
    q = read(hooked())
    assert q["lid: push"]["verdict"] == q["lid: left bent"]["verdict"] == "pass", q
    assert q["lid: left bent"]["value"] == 0


@pytest.mark.parametrize("times, fails", [(1.0, False), (1.1, False), (2.0, True)])
def test_twice_the_undercut_cannot_be_pushed_shut(times, fails):
    """A short wide hook that bends well inside its strain, so that only the push tells."""
    q = read(hooked(undercut=0.35 * times, long=9.0, thick=3.0, wide=20.0, gap=0.2, accuracy=0.05))
    assert q["lid: bends"]["verdict"] == "pass", q
    assert (q["lid: push"]["verdict"] == "fail") == fails, q["lid: push"]


@pytest.mark.parametrize("times, says", [(1.0, "pass"), (1.1, "pass"), (2.0, "fail")])
def test_twice_the_bend_cannot_be_held_for_good(times, says):
    """A 12 x 1.5 mm hook held 0.25 mm out: 1.5 t y / L^2 is 0.39% strain, and sintered PA12 may be held at 0.53%."""
    q = read(hooked(undercut=1.0, press=0.25 * times, accuracy=0.0))["lid: left bent"]
    assert q["value"] == pytest.approx(150 * 1.5 * 0.25 * times / 12 ** 2, rel=0.25)        # the plate behind its root gives a little
    assert q["verdict"] == says, q


def test_no_creep_data_is_no_pass():
    q = read(hooked(press=0.14, accuracy=0.0, made=("sla", "resin-tough")))["lid: left bent"]
    assert q["verdict"] == "unmeasured" and "creep" in q["why"], q


def test_what_may_be_held_is_a_fifth_of_yield():
    assert held_limit({"material": "petg"}, 1.0) == pytest.approx(0.2 * 0.051)
    assert held_limit({"material": "pa12"}, 1.0) < 0.2 * 0.17                               # its card has only where it breaks
