# ci-group: study
"""The parts in the eval products (loadpath/evals/products.py) are their makers': each one's solid against the figures of its sheet, and every
component either has a maker or is marked as drawn (#275)."""
import json

import numpy as np
import pytest

from loadpath.evals import products as P

trimesh = pytest.importorskip("trimesh")


def _through(mesh, at, axis):
    """Whether a straight line at `at` along `axis` passes the part without meeting it."""
    return not mesh.ray.intersects_any([np.asarray(at, float) - 100 * np.eye(3)["xyz".index(axis)]], [np.eye(3)["xyz".index(axis)]])[0]


def _measures(solid, want):
    np.testing.assert_allclose(np.ptp(P._tm(solid).bounds, axis=0), want, atol=0.02)


@pytest.mark.parametrize("name", list(P.MAKERS))
def test_every_component_has_a_maker_or_says_it_is_drawn(name, tmp_path):
    brief = json.load(open(P.write(name, str(tmp_path))))
    inside = {c["id"]: c for c in brief["components"] if not c.get("external")}
    assert set(inside) == set(P.MAKERS[name])
    for k, c in inside.items():
        m = trimesh.load(tmp_path / c["shape"])               # a file each: no part is a size or a plain cylinder
        assert m.is_watertight and len(m.split()) == 1, k
        if c.get("mass"):                                     # between foam and lead: no mass left over from another part
            assert 0.15 < c["mass"] * 1e6 / m.convex_hull.volume < 11, (k, c["mass"], m.convex_hull.volume)


@pytest.mark.parametrize("name", list(P.MAKERS))
def test_every_lead_leaves_its_part_and_runs_free_of_it(name, tmp_path):
    """A wire's end stands at the part it is soldered or plugged to, and the first 3 mm of it do not go back into that part."""
    brief = json.load(open(P.write(name, str(tmp_path))))
    parts = {c["id"]: c for c in brief["components"]}
    for w in brief.get("wires", []):
        for end in (w["from"], w["to"]):
            i, k = end.split(".")
            port = next(p for p in parts[i]["ports"] if p["id"] == k)
            m, at = trimesh.load(tmp_path / parts[i]["shape"]), np.asarray(port["at"], float)
            way = np.eye(3)["xyz".index(port["direction"][1])] * (-1 if port["direction"][0] == "-" else 1)
            assert trimesh.proximity.closest_point(m, [at])[1][0] < 1.5, end
            assert not m.contains([at + way * t for t in (0.5, 1.5, 3.0)]).any(), end

def test_remote_parts_measure_what_their_sheets_say():
    _measures(P._ir_led(), [8.7, 5.8, 5.8])
    _measures(P._aaa_holder()[0], [51.8, 25.0, 13.0])


def test_band_pod_parts_measure_what_their_sheets_say():
    _measures(P._pouch_cell(), [26.0, 18.5, 3.7])
    _measures(P._coin_motor(), [4.0 + 12.2, 8.0, 2.9])


def test_tool_grip_parts_measure_what_their_sheets_say_and_can_be_screwed_down():
    """The switch's holes go through; the motor's threads are open from its face and 4 mm deep."""
    _measures(P._motor(), [16.4 + 37.8 + 6.9, 27.7, 27.7])
    _measures(P._trigger_switch(), [3.5 + 6.5 + 1.0, 5.8, 12.8])
    _measures(P._motor_board(), [25.4, 6.37, 17.78])
    s = P._tm(P._trigger_switch())
    assert _through(s, [0, 0, 3.25], "y") and _through(s, [0, 0, -3.25], "y")
    m = P._tm(P._motor())
    at = 8 * np.array([np.sin(np.radians(12)), np.cos(np.radians(12))])
    for q in (at, -at):
        hit = m.ray.intersects_location([[30.0, *q]], [[-1.0, 0, 0]], multiple_hits=False)[0]
        assert abs(hit[0][0] + 4.0) < 0.01


def test_smart_button_parts_measure_what_their_sheets_say():
    _measures(P._coin_holder()[0], [23.2, 20.0, 4.1])
