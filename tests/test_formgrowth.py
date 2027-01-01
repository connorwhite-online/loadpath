"""
How much larger a form has to be for its parts list (formgrowth.py): cut
down by a known length, the answer is that length less the play its layout
had, on exact distances.

Run: `python3 tests/test_formgrowth.py` (half a minute).
"""
# ci-group: enclosure
import numpy as np

from loadpath.evals.packing import MARGIN, SKIN, _box, _cut, _round_box, _solid, _tm, least_room
from loadpath.formgrowth import Grown, best_cut, least_growth, stretch
from loadpath.shapes import Box

R = 4.0
SIZE = np.array([46.0, 32.0, 16.0])
PLAY = 0.15                     # mm beyond the clearance in each gap of the drawn layout


def _parts(n):
    wall = SKIN + MARGIN + PLAY
    h = 0.5 * SIZE - wall - (R - wall) * (1 - 1 / np.sqrt(3))
    return [_tm(_box(a, b)) for a, b in _cut(np.random.default_rng(1), -h, h, n, MARGIN + PLAY)]


def _comps(n):
    # handed over on another side than they lie in the layout, and in no place
    turn = np.eye(4)[[1, 2, 0, 3]]
    out = []
    for i, m in enumerate(_parts(n)):
        m.apply_transform(turn)
        m.apply_translation(-m.bounds.mean(axis=0))
        out.append({"id": f"part-{i}", "shape": _solid(m), "rotate": "any", "place": "auto"})
    return out


def _put(comps, layout):
    out = {}
    for c in comps:
        m, M = c["shape"].mesh.copy(), np.eye(4)
        M[:3, :3], M[:3, 3] = layout[c["id"]]["rotation"], layout[c["id"]]["translation"]
        m.apply_transform(M)
        out[c["id"]] = m
    return out


def test_a_length_let_in_leaves_both_ends_as_drawn():
    m = _tm(_round_box(SIZE, R))
    cut = best_cut(m, 0)
    g = stretch(m, 0, cut["at"], 3.0)
    assert g.is_watertight and g.is_winding_consistent
    # the drawn box 3 mm longer, corners and all
    assert abs(g.volume - _tm(_round_box(SIZE + [3, 0, 0], R)).volume) < 1e-3
    far = m.vertices[:, 0] > cut["at"]
    np.testing.assert_array_equal(g.vertices[:len(m.vertices)], m.vertices + far[:, None] * [3.0, 0, 0])
    assert cut["crease"] == 0


def test_the_length_goes_beside_a_port_and_where_the_form_is_widest():
    import trimesh
    m = _tm(_round_box(SIZE, R))
    c = best_cut(m, 0, [("port", -5.0, 6.0)])
    assert not c["through"] and not -5.0 < c["at"] < 6.0 and c["crease"] == 0, c
    # an egg, widest off its middle
    egg = trimesh.creation.icosphere(4, 10.0)
    egg.vertices[:, 0] *= np.where(egg.vertices[:, 0] > 0, 2.0, 1.0)
    c = best_cut(egg, 0)
    assert abs(c["at"]) < 1.0 and c["crease"] < 3.0, c
    port = Box((8.0, -2.0, -2.0), (30.0, 2.0, 2.0))
    lo, hi = Grown({0: c["at"]}, 2.0).shape(port).bounds()
    assert np.allclose(lo, [10, -2, -2]) and np.allclose(hi, [32, 2, 2])


def test_a_form_cut_down_gets_back_what_was_cut_less_the_play():
    comps = _comps(3)
    small = _tm(_round_box(SIZE - [0, 0, 2.0], R))
    drawn = small.vertices.copy()
    r = least_growth(_solid(small), comps, blocked={"part-2": {}}, skin=SKIN, margin=MARGIN, ways=("z",))
    v = r["ways"]["z"]
    # what was cut, less the play of the gaps across z: two at the skin and up to one between parts
    assert 2.0 - 3 * PLAY - 0.03 <= v["growth"] <= 2.0, r
    assert v["atLeast"] <= v["growth"] + 1e-6, r
    assert "mm more along z would fit every part" in r["say"], r["say"]
    big = Grown({2: v["cut"]["z"]["at"]}, v["growth"]).shape(_solid(small)).mesh
    room = least_room(big, _put(comps, v["layout"]))
    assert min(room.values()) >= MARGIN - 1e-3, room
    np.testing.assert_array_equal(small.vertices, drawn)


def test_parts_that_do_fit_are_said_to():
    r = least_growth(_solid(_tm(_round_box(SIZE, R))), _comps(3), blocked={"part-2": {}}, skin=SKIN, margin=MARGIN)
    assert r["ways"]["x"]["growth"] < 1e-3 and "in the form as drawn" in r["say"], r


def test_a_refused_brief_says_what_would_do(tmp_path):
    """Two 6 mm blocks on each other with 0.3 mm round each and a 1.2 mm skin need 2 * 6 + 3 * 0.3 + 2 * 1.2 = 15.3 mm;
    the form is 14 tall."""
    from loadpath.enclosure import enclosure
    block = {"size": [20, 16, 6], "mass": 0.01, "rotate": "none"}
    r = enclosure({"exterior": {"type": "box", "min": [-15, -12, -7], "max": [15, 12, 7]}, "skin": 1.2,
                   "components": [{"id": "cell", **block}, {"id": "board", **block}], "split": {"normal": "z"},
                   "placement": {"margin": 0.3, "pitch": 1.0}, "loads": {"use": {"place": "table"}}, "material": "pa12",
                   "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5}}, str(tmp_path), str(tmp_path))
    z = r["report"]["placement"]["growth"]["ways"]["z"]
    assert abs(z["atLeast"] - 1.3) < 1e-3 and 1.3 - 1e-3 <= z["growth"] < 1.35 and z["rounded"] == 1.4, z
    assert any(w.startswith("1.4 mm more along z would fit every part") for w in r["report"]["warnings"]), r["report"]["warnings"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            if "tmp_path" in f.__code__.co_varnames[:f.__code__.co_argcount]:
                import tempfile
                f(tempfile.mkdtemp())
            else:
                f()
            print("ok", k)
