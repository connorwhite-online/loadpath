# ci-group: resurface
"""The one-render benchmark's own geometry: what a brief is told of a product must be what the picture shows."""
import numpy as np
import pytest

pytest.importorskip("embreex")

from loadpath import fastrender, oneshot  # noqa: E402
from loadpath.evals import oneshot as bench  # noqa: E402


def test_marks_land_on_the_opening_in_the_render(tmp_path):
    """A dark plate in a pale box: the pixels inside its projected corners are dark, those just outside pale."""
    import trimesh
    from PIL import Image, ImageDraw
    body, port = trimesh.creation.box((60, 40, 20)), trimesh.creation.box((12, 2, 6))
    port.apply_translation([5, -20, 1])
    lo, hi = body.bounds
    camera, d, px = bench._camera(lo, hi, (30, -58))
    fastrender.render([(body, (.8, .8, .8)), (port, (.02, .02, .02))], str(tmp_path / "r.png"), size=bench.SIZE, fov=bench.FOV, camera=camera, threads=2)
    X, r = bench._mouth(port, "-y", body.bounds)
    assert r < 0.05 and (d @ [0, -1, 0]) > 0.2
    im = Image.open(tmp_path / "r.png").convert("L")
    m = Image.new("L", im.size)
    c = px(X)
    ImageDraw.Draw(m).polygon([tuple(p) for p in c.mean(0) + 0.85 * (c - c.mean(0))], fill=255)
    ring = Image.new("L", im.size)
    ImageDraw.Draw(ring).polygon([tuple(p) for p in c.mean(0) + 1.6 * (c - c.mean(0))], fill=255)
    g, m, ring = np.asarray(im, float), np.asarray(m) > 0, np.asarray(ring) > 0
    assert np.median(g[m]) < 0.6 * np.percentile(g[ring & ~m], 80)


def test_a_round_mouth_and_the_quarter_turn():
    import trimesh
    hole = trimesh.creation.cylinder(4, 6, sections=64)
    X, r = bench._mouth(hole, "+z", np.array([[-20, -20, -2], [20, 20, 2]]))
    assert r > 0.95 and np.allclose(np.ptp(X, 0), [8, 8, 0], atol=0.1)
    e = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1]}
    for k, v in e.items():
        assert np.allclose(bench.TURN[:3, :3] @ v, e[bench._turned(k)])


def test_a_plug_turns_with_the_part_it_is_on():
    """The room sensor's air sensor kept its socket 18 mm outside itself after the quarter turn, and no cable could be laid."""
    a, b = {"at": [-12.8, 31.0, 34.0], "direction": "-x"}, {"at": [1.0, 2.0, 3.0], "direction": [0.0, 1.0, 0.0]}
    for end in (a, b):
        bench._plug(end, bench.TURN)
    assert a == {"at": [-31.0, -12.8, 34.0], "direction": "-y"}
    assert b == {"at": [-2.0, 1.0, 3.0], "direction": [-1.0, 0.0, 0.0]}


def test_glued_parts_go_with_what_they_stand_round_and_a_hole_with_what_fills_it(tmp_path):
    """The pendant as its brief has it since its light is glued in: the magnets round the contacts came loose, and the board over the light was centred
    on the light's hole, so the board found no place."""
    import json

    import trimesh
    at = lambda size, x, y, z: trimesh.creation.box(size).apply_translation([x, y, z])
    parts = {"contact": at((8, 8, 1), 0, 0, 11.4), "magnet": at((2, 2, 2), 7, 0, 9), "light": at((3, 3, 1.5), 0, 0, 0.8), "board": at((20, 20, 1), 0, 0, 2.2)}
    holes = {"pad": at((9, 9, 2), 0, 0, 11.5), "eye": at((3.2, 3.2, 3), 0, 0, 0.5)}
    glued = lambda k: {"id": k, "shape": k + ".stl", "mass": 0.001, "place": "given", "held": "glue"}
    brief = {"name": "p", "exterior": "exterior.stl", "skin": 0.8, "loads": {"use": {"place": "worn"}}, "material": "pa12", "process": "mjf",
             "openings": [{"id": "pad", "shape": "pad.stl", "inward": "-z"}, {"id": "eye", "shape": "eye.stl", "inward": "+z"}],
             "components": [glued("contact"), glued("magnet"), {"id": "board", "shape": "board.stl", "mass": 0.001, "place": "given"}, glued("light")]}
    product = {"name": "p-drawn", "exterior": "../exterior.stl", "parts": [{"id": "body", "shape": "body.stl"}], "components": []}
    body = at((30, 30, 12), 0, 0, 6)
    path = bench.write("p", str(tmp_path), lambda: (brief, {"exterior": body, **parts, **holes}, {"body": body}, product))
    with open(path) as fh:
        got = {c["id"]: c for c in json.load(fh)["components"]}
    assert got["magnet"]["installedOn"] == "contact" and "place" not in got["magnet"]
    assert got["light"]["alignTo"]["opening"] == "eye" and got["contact"]["alignTo"]["opening"] == "pad"
    assert got["board"]["through"] == ["eye"] and "alignTo" not in got["board"]


def test_a_port_the_picture_does_not_show_counts_against_the_result(tmp_path):
    """Nothing is delivered: every row but the outside is missing, and the unseen port is named."""
    import json

    import trimesh
    b = trimesh.creation.box((60, 40, 20))
    b.apply_translation([0, 0, 10])
    camera, _, _ = bench._camera(*b.bounds, (30, -58))
    fastrender.render([(b, (.8, .8, .8))], str(tmp_path / "r.png"), size=(400, 300), camera=camera, threads=2)
    brief = {"name": "b", "picture": "r.png", "scale": {"size": 60, "height": 20}, "view": [30, -58], "marks": [], "unseen": ["port"], "components": [{"id": "a"}],
             "material": "pa12", "process": "sls"}
    (tmp_path / "b.json").write_text(json.dumps(brief))
    rep = oneshot.oneshot(tmp_path / "b.json", tmp_path / "out", run=False, log=lambda *_: None)
    assert abs(rep["inferred"]["sizeMm"][2] - 20) < 0.3                # a height that is given is kept
    assert not rep["finished"] and not rep["rows"]["openings"]["ok"] and "port" in rep["rows"]["openings"]["value"]
    assert rep["rows"]["held"]["missing"]


def test_openings_go_where_the_part_that_stands_out_of_them_puts_them(tmp_path):
    """A board shows in a port and stands out of two holes: each hole moves onto its own post, not onto the middle of both, and one with nothing in it stays where the picture has it."""
    import trimesh
    post = lambda x: trimesh.creation.box((4, 4, 10)).apply_translation([x, 0, 5])
    trimesh.util.concatenate([trimesh.creation.box((40, 20, 1)), post(-10), post(12)]).export(tmp_path / "b.stl")
    brief = {"components": [{"id": "b", "shape": "b.stl", "alignTo": {"opening": "port", "face": "+x", "recess": 0.5}, "through": ["l", "r", "far"]}]}
    at = lambda i, face, c, sigma=0.4: {"id": i, "face": face, "centre": list(c), "size": [5.0, 5.0], "sigma": sigma}
    marks = [at("port", "+x", [20.5, 0, 4.75]), at("l", "+z", [-9.2, 0.3, 9.5]), at("r", "+z", [12.5, 0, 9.5]), at("far", "+z", [2, 0, 9.5])]
    oneshot._follow(brief, str(tmp_path), marks)
    assert np.allclose(marks[1]["centre"][:2], [-10, 0], atol=1e-6) and np.allclose(marks[2]["centre"][:2], [12, 0], atol=1e-6)
    assert marks[3]["centre"][0] == 2 and "moved" not in marks[3]
    # a told one has no reading error: where the part is, give or take rounding, it is right, and a tenth off it is wrong
    marks = [at("port", "+x", [20.5, 0, 4.75]), {**at("l", "+z", [-10 + 1e-7, 0, 9.5], 0.0), "told": True}, {**at("r", "+z", [12.1, 0, 9.5], 0.0), "told": True}]
    oneshot._follow(brief, str(tmp_path), marks)
    assert marks[1]["moved"]["ok"] and not marks[2]["moved"]["ok"] and marks[2]["centre"][0] == 12.1


def test_a_hole_no_picture_shows_opens_to_the_fit_the_process_can_hold(tmp_path):
    """A pendant's light pipe, 0.05 mm a side in its maker's milled hole, jammed in a third of the pairs printed in nylon."""
    import trimesh
    trimesh.creation.cylinder(0.75, 2.0, sections=64).export(tmp_path / "pipe.stl")
    brief = {"components": [{"id": "pipe", "shape": "pipe.stl", "alignTo": {"opening": "eye", "face": "-z", "recess": 0.0}}],
             "skin": 0.8, "material": "pa12", "process": "mjf"}
    eye = lambda d: {"id": "eye", "face": "-z", "centre": [0, 0, 0], "size": [d, d], "sigma": 0.0, "told": True}
    tight, wide = eye(1.6), eye(3.0)
    oneshot._shown(brief, str(tmp_path), [tight])
    oneshot._shown(brief, str(tmp_path), [wide])
    from loadpath.interiorfits import seat_play
    assert tight["size"][0] - 1.5 >= seat_play(brief["components"][0], [1.5, 1.5, 2.0], "pa12", "mjf")[0]["least"] - 0.01
    assert tight["opened"]["told"] == [1.6, 1.6] and wide["size"] == [3.0, 3.0] and "opened" not in wide


def test_a_port_gives_way_to_the_part_behind_it_within_the_pictures_error():
    brief = {"components": [{"id": "b", "place": "auto"}, {"id": "usb", "installedOn": "b", "alignTo": {"opening": "port"}}]}
    port = {"id": "port", "face": "+x", "centre": [30.0, 0.0, 26.0], "size": [9.0, 3.5], "sigma": 0.3, "centredOn": ["y"]}
    said = '{"message": "NOT PLACED b: b does not fit: where it comes closest, b is 0.42 mm short of its 0.1 mm clearance to the skin at [14.7, -10.9, 38.6]"}'
    assert oneshot._give(brief, [port], said, [0, 0, 20]) == {"port": [0.0, 0.0, -0.47]} and np.isclose(port["centre"][2], 25.53)
    assert oneshot._give(brief, [port], said, [0, 0, 20]) is None                    # 0.94 mm is more than three sigmas


def test_the_bodys_corners_give_way_to_a_board_within_the_pictures_error():
    from types import SimpleNamespace

    from loadpath.oneview import FORM, Slab
    slab = Slab({**dict.fromkeys(FORM, 0.0), "b": 0.9, "h": 1.3, "corner": 0.3, "top": 0.3, "bottom": 0.3}, half=31.0)
    fit, ext = SimpleNamespace(slab=slab, sigma={"corner": 0.02}), {"form": {"corner": [0.3, 0.02]}}
    said = lambda d, at: f'{{"message": "NOT PLACED b: b does not fit: where it comes closest, b is {d} mm short of its 0.1 mm clearance to the skin at {at}"}}'
    far = lambda: float((slab.grid(24, 24)[0][:, :2] @ [2 ** -0.5, 2 ** -0.5]).max())
    was = far()
    assert not oneshot._give_corner(fit, ext, said(0.02, [30.1, 0.0, 27.4]))         # a flat side is no corner
    assert oneshot._give_corner(fit, ext, said(0.02, [29.6, 24.4, 27.4])) and np.isclose(far() - was, 0.07, atol=0.01)
    assert not oneshot._give_corner(fit, ext, said(2.0, [29.6, 24.4, 27.4])) and np.isclose(far() - was, 0.07, atol=0.01)


def test_the_hidden_edge_leaves_a_rim_round_an_opening_that_is_told():
    """An Ubo's front opening ran out through the round edge it was only assumed to have: no rim at the corners, and the outside torn."""
    from types import SimpleNamespace

    from loadpath.oneview import FORM, Slab
    slab = Slab({**dict.fromkeys(FORM, 0.0), "b": 0.76, "h": 0.8, "corner": 0.35, "top": 0.5, "bottom": 0.5, "planease": 0.3, "rimease": 0.3}, half=65.0)
    fit, body = SimpleNamespace(slab=slab, sigma={"bottom": 0.15}), slab.faired().mesh(16)
    low = float(body.bounds[0][2])
    told = {"id": "front", "face": "-z", "centre": [0.0, 0.0, low], "size": [2 * 65 - 8.0, 2 * 65 * 0.76 - 8.0], "told": True}
    brief = {"skin": 1.6, "minMember": 1.0, "unseen": [{"id": "front", "round": 0.33}]}
    size = lambda b: b.section([0, 0, 1], [0, 0, low + 1.0]).extents[0]
    after = oneshot._leave_rim(fit, body, brief, [told])
    assert size(body) < 122.0 + 2.0 <= size(after) + 0.02 and slab.q["bottom"] >= 0.05 - 1e-9
    assert oneshot._leave_rim(fit, after, brief, [told]) is after


def test_two_parts_in_one_place_say_which_opening_was_misread(tmp_path):
    """A watch's side button, its hole read 0.6 mm high, stood in the way of the display in the window above it."""
    import trimesh
    trimesh.creation.box((30, 30, 2)).export(tmp_path / "display.stl")
    trimesh.creation.box((5, 5, 5)).export(tmp_path / "button.stl")
    brief = {"components": [{"id": "display", "shape": "display.stl", "margin": 0.1, "alignTo": {"opening": "window", "face": "+z", "recess": 0.0}},
                            {"id": "button", "shape": "button.stl", "margin": 0.1, "alignTo": {"opening": "hole", "face": "+y", "recess": -2.0}}]}
    marks = lambda z, **k: [{"id": "window", "face": "+z", "centre": [0.0, 0.0, 12.0], "sigma": 0.2, "centredOn": []},
                            {"id": "hole", "face": "+y", "centre": [0.0, 16.0, z], "sigma": 0.3, "centredOn": [], **k}]
    for m in (marks(7.9), marks(7.9, moved={"by": [0.0, 0.0], "onto": "button", "ok": True})):      # (laid at its own hole, it "confirms" it)
        oneshot._apart(brief, str(tmp_path), m)                                      # top at 10.4, the display from 10.0: 0.4 in, and 0.1 to clear
        assert np.allclose(m[1]["centre"], [0, 16, 7.4], atol=0.02) and "apart" not in m[0]
    for m in (marks(7.3), marks(9.0), marks(7.9, told=True), marks(7.9, moved={"onto": "board"})):                        # clear; past three sigmas; told, or set by another part, and the window cannot move that far
        was = [list(k["centre"]) for k in m]
        oneshot._apart(brief, str(tmp_path), m)
        assert [k["centre"] for k in m] == was


def test_a_groove_gets_shallower_for_the_part_behind_it():
    ext = {"seam": {"axis": "z", "groove": {"from": 5.2, "to": 6.5, "depth": 1.3}}}
    said = lambda d, z: f'{{"message": "NOT PLACED m: m does not fit: where it comes closest, m is {d} mm short of its 0.1 mm clearance to the skin at [7.9, 8.0, {z}]"}}'
    assert not oneshot._give_groove(ext, said(0.5, 9.0), 0.8, 0.25)                  # away from the groove
    assert not oneshot._give_groove(ext, said(1.1, 6.9), 0.8, 0.25)                  # what is left would be no groove
    assert oneshot._give_groove(ext, said(0.5, 6.9), 0.8, 0.25) and ext["seam"]["groove"]["depth"] == 0.78


def test_halves_nothing_holds_get_screws_where_the_picture_cannot_see(tmp_path):
    """The run is stopped once its layout is written without a joint, and left alone when it has one or the brief decided."""
    import json
    import subprocess
    import sys
    import time
    layout = tmp_path / "enclosure.json"

    def run(split, count, blocked=None, gives=True):
        t0 = time.time() - 1
        layout.write_text(json.dumps({"placement": {"blocked": blocked or {}}, "split": {"screws": [], "snaps": {"count": count}}}))
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"], start_new_session=True)
        return oneshot._wait(proc, str(layout), {"split": split}, t0, gives), proc.returncode

    got, code = run({"normal": "auto"}, 0)
    assert got["from"] == "-z" and code != 0
    assert run({"normal": "auto"}, 6) == (None, 0)
    assert run({"normal": "auto", "screws": False}, 0) == (None, 0)
    assert run({"normal": "auto"}, 0, {"board": {}})[0] == "blocked"                 # the outside may give first
    assert run({"normal": "auto"}, 6, {"board": {}}, gives=False) == (None, 0)
    log = tmp_path / "enclosure.log"                                                # the log says so before the layout is written
    log.write_text('{"stage": "growth", "message": "How much larger the form would have to be"}\n')
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"], start_new_session=True)
    assert oneshot._wait(proc, str(tmp_path / "none.json"), {}, time.time(), True, str(log)) == "blocked" and proc.returncode != 0


def test_a_filament_half_is_judged_by_the_support_a_tool_can_reach():
    import trimesh
    box = lambda size, z=0.0: trimesh.creation.box(size, trimesh.transformations.translation_matrix([0, 0, z]))
    cup = trimesh.boolean.difference([box([30, 30, 12]), box([26, 26, 12], 2.0)], engine="manifold")
    sealed = trimesh.boolean.difference([box([40, 40, 40]), box([34, 34, 34])], engine="manifold")
    assert oneshot._layers(cup, "fdm", "petg")["ok"]
    assert not oneshot._layers(sealed, "fdm", "petg")["ok"]


def test_a_grooved_body_is_cut_at_the_grooves_edge():
    seam = {"axis": "z", "groove": {"from": 5.23, "to": 6.55, "depth": 0.6}, "points": [[12.0, 0.0, 5.9], [0.0, 12.0, 5.88]]}
    oneshot._cut_at(seam, "to")
    assert [p[2] for p in seam["points"]] == [6.552, 6.552] and seam["cutAt"] == "to"
    oneshot._cut_at(seam, "from")
    assert np.allclose([p[2] for p in seam["points"]], 5.228)
