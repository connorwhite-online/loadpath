"""
Grid router (loadpath/gridroute.py) on a small synthetic board: a net is routed around another net's pad
with the clearance held, a net limited to one layer stays on it without a via, a net that has no way
through is reported open, and a crossing is resolved by rip-up.

Run: `python3 tests/test_gridroute.py`
"""
import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import gridroute as gr  # noqa: E402


def _board(w=20.0, h=10.0, layers=2, pitch=0.1):
    return gr.Grid(0.0, 0.0, pitch, int(w / pitch) + 1, int(h / pitch) + 1, layers)


def _pad(grid, nid, x, y, s=0.4, layer=0):
    grid.fill_rect(layer, x - s / 2, y - s / 2, x + s / 2, y + s / 2, nid, 0, grow=0.5 * grid.pitch)
    return (x, y, layer, (x - s / 2, y - s / 2, x + s / 2, y + s / 2))


def _min_gap(segs, other_pts):
    """Smallest distance (mm) from any routed segment to the points, minus half its width."""
    best = 1e9
    for r in segs:
        if r[0] != "seg":
            continue
        (ax, ay), (bx, by), w = r[2], r[3], r[4]
        for (px, py) in other_pts:
            dx, dy = bx - ax, by - ay
            t = max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy or 1)))
            best = min(best, math.hypot(px - ax - t * dx, py - ay - t * dy) - w / 2)
    return best


def test_routes_around_a_foreign_pad_with_clearance():
    g = _board()
    a = gr.Net(1, "A", [_pad(g, 1, 2, 5), _pad(g, 1, 18, 5)], 0.2, 0.15, 0.4, 0.2)
    other = _pad(g, 2, 10, 5, s=0.6)
    g.fill_rect(0, 10 - 0.3, 0, 10 + 0.3, 10, 2, 0)     # a wall of net 2 across the whole top layer
    r = gr.Router(g, [a], layer_dirs=[2, 2], log=lambda *_: None)
    assert r.run([a], rounds=1) == {}
    segs = r.routes[1]
    assert any(s[0] == "via" for s in segs), "the wall on the top layer forces a layer change"
    assert _min_gap([s for s in segs if s[0] == "seg" and s[1] == 0], [(10, 5), (10, 4), (10, 6)]) >= 0.15 - 1e-6


def test_single_layer_net_has_no_via_and_open_net_is_reported():
    g = _board()
    n = gr.Net(1, "RF", [_pad(g, 1, 2, 5), _pad(g, 1, 18, 5)], 0.2, 0.15, 0.4, 0.2, layers=[0])
    r = gr.Router(g, [n], log=lambda *_: None)
    assert r.run([n], rounds=1) == {}
    assert all(s[0] == "seg" and s[1] == 0 for s in r.routes[1])
    g2 = _board()
    n2 = gr.Net(1, "RF", [_pad(g2, 1, 2, 5), _pad(g2, 1, 18, 5)], 0.2, 0.15, 0.4, 0.2, layers=[0])
    g2.fill_rect(0, 9.7, 0, 10.3, 10, 2, 0)              # a wall across the whole layer
    r2 = gr.Router(g2, [n2], log=lambda *_: None)
    assert r2.run([n2], rounds=2) == {1: "RF"}


def test_rip_up_resolves_a_crossing():
    g = _board(layers=1)
    # net 1 goes left to right in the middle; net 2 has to get from the top to the bottom of the board
    a = gr.Net(1, "A", [_pad(g, 1, 2, 5), _pad(g, 1, 18, 5)], 0.2, 0.15, 0.4, 0.2, layers=[0])
    b = gr.Net(2, "B", [_pad(g, 2, 10, 0.1, s=0.2), _pad(g, 2, 10, 9.9, s=0.2)], 0.2, 0.15, 0.4, 0.2, layers=[0])
    r = gr.Router(g, [a, b], log=lambda *_: None)
    failed = r.run([a, b], rounds=3)
    assert 1 <= len(failed) <= 2, "one layer, two crossing nets: at least one stays open and is said so"
    done = [n for n in (1, 2) if n not in failed]
    assert all(r.routes[n] for n in done)


def test_negotiation_leaves_a_legal_board_and_reports_the_open_net():
    g = _board(layers=1)
    a = gr.Net(1, "A", [_pad(g, 1, 2, 5), _pad(g, 1, 18, 5)], 0.2, 0.15, 0.4, 0.2, layers=[0])
    b = gr.Net(2, "B", [_pad(g, 2, 10, 0.1, s=0.2), _pad(g, 2, 10, 9.9, s=0.2)], 0.2, 0.15, 0.4, 0.2, layers=[0])
    r = gr.Router(g, [a, b], log=lambda *_: None)
    failed = r.run([a, b], rounds=1, negotiate=3)
    assert len(failed) == 1, "one layer, two crossing nets: exactly one is dropped, the other is complete and legal"
    kept = 1 if 1 not in failed else 2
    assert r.routes[kept] and not r.routes[3 - kept]


def test_a_track_ends_on_a_round_pad_and_not_in_the_corner_of_its_box():
    from shapely.geometry import Point
    g = _board()
    a, b = _pad(g, 1, 2, 2, s=1.0), _pad(g, 1, 18, 8, s=1.0)
    n = gr.Net(1, "A", [(*a, Point(2, 2).buffer(0.5)), (*b, Point(18, 8).buffer(0.5))], 0.2, 0.15, 0.4, 0.2)
    r = gr.Router(g, [n], log=lambda *_: None)
    assert r.run([n], rounds=1) == {}
    ends = [p for s in r.routes[1] if s[0] == "seg" for p in (s[2], s[3])]
    for c in ((2, 2), (18, 8)):
        assert min(math.dist(p, c) for p in ends) <= 0.5, "stops short of the copper"


def test_one_pin_with_no_way_leaves_the_others_joined_and_is_counted():
    g = _board(layers=1)
    pins = [_pad(g, 1, x, 5) for x in (2, 5, 8, 18)]
    g.fill_rect(0, 12, 0, 12.5, 10, 2, 0)                   # a wall: the last pin is alone behind it
    n = gr.Net(1, "A", pins, 0.2, 0.15, 0.4, 0.2)
    r = gr.Router(g, [n], log=lambda *_: None)
    assert r.run([n], rounds=2) == {1: "A"} and r.open_pins == {1: 1}
    assert {round(p[0]) for s in r.routes[1] for p in (s[2], s[3])} >= {2, 5, 8}


def test_a_slanted_run_keeps_its_clearance():
    import numpy as np
    from shapely.geometry import LineString, box
    g = _board(w=6, h=6, layers=1, pitch=0.05)
    g.fill_rect(0, 2.82, 2.78, 3.22, 3.18, 2)               # off the grid, as real pads are
    offs, core, post = gr.disc_offsets((0.1 + 0.15 + 0.025) / 0.05), gr.disc_offsets(1.0), box(2.82, 2.78, 3.22, 3.18)
    rng, said = np.random.default_rng(0), 0
    for x0, y0, x1, y1 in rng.integers(10, 110, (4000, 4)):
        if gr._line_free(g.owner, g.ripable, 0, int(x0), int(y0), int(x1), int(y1), 1, offs, False, core):
            said += 1
            gap = LineString([g.xy(x0, y0), g.xy(x1, y1)]).distance(post) - 0.1 if (x0, y0) != (x1, y1) else 1
            assert gap >= 0.15 - 1e-6, (x0, y0, x1, y1, gap)
    assert said > 1000


def test_ground_goes_down_where_the_plane_is():
    import numpy as np
    g = _board()
    pad = _pad(g, 1, 5, 5)
    under = np.zeros((g.H, g.W), bool)
    under[:, g.cx(12):] = True                              # the plane starts 7 mm away
    n = gr.Net(1, "GND", [], 0.2, 0.15, 0.4, 0.2)
    r = gr.Router(g, [n], log=lambda *_: None)
    assert r.to_plane(n, pad, [], under)
    vias = [s for s in r.routes[1] if s[0] == "via"]
    assert len(vias) == 1 and vias[0][1][0] >= 12 - 1e-6
    assert not r.to_plane(gr.Net(1, "GND", [], 0.2, 0.15, 0.4, 0.2), pad, [], under & False)


TESTS = [test_a_track_ends_on_a_round_pad_and_not_in_the_corner_of_its_box, test_one_pin_with_no_way_leaves_the_others_joined_and_is_counted,
         test_a_slanted_run_keeps_its_clearance, test_ground_goes_down_where_the_plane_is,
         test_routes_around_a_foreign_pad_with_clearance, test_single_layer_net_has_no_via_and_open_net_is_reported,
         test_rip_up_resolves_a_crossing, test_negotiation_leaves_a_legal_board_and_reports_the_open_net]

if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception:
            bad += 1
            print("FAIL", t.__name__)
            traceback.print_exc()
    sys.exit(1 if bad else 0)
