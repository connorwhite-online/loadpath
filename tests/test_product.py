# ci-group: study
"""A form and a parts list to an enclosure brief (product.py): every line answered for, nothing assumed unsaid, a stop where placing needs
an answer, and the ports deciding which way a board goes in. The list's reader and the parts come from small stand-ins here, so this
holds whatever bom.py, partlib.py and portopenings.py do inside; loadpath/evals/bom runs the real ones."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath import product  # noqa: E402
from loadpath.evals import bom as evalbom  # noqa: E402
from loadpath.partrecord import Figure, Mouth, Part  # noqa: E402
from loadpath.schema import lint  # noqa: E402

SLOT = [[-4.5, -1.6], [4.5, -1.6], [4.5, 1.6], [-4.5, 1.6]]
CAD, SAID = Figure(None, "cad"), "given"


def _line(n, name, role="place", quantity=1, **k):
    return SimpleNamespace(n=n, name=name, text=name, role=role, why="", quantity=quantity, refs=[], mpn=None, maker=None, size=None, mass=None, file=None, raw={}, **k)


def _box(lo, hi):
    return trimesh.creation.box(bounds=[lo, hi])


def _board(mass=0.006):
    """A 30 x 20 board whose USB-C looks out of its own -x end, with a light 10 mm along it and 6 across on top."""
    return Part("board", "Main board", "dev-board", solid=_box([-15, -10, 0], [15, 10, 5]), figures={"size": CAD, **({"mass": Figure(mass, "datasheet", "its page")} if mass else {})},
                mouths=[Mouth("usb", "-x", [-15, 0, 3], SLOT, "usb-c", source=CAD), Mouth("light", "+z", [-5, 6, 5], [[-1, -1], [1, -1], [1, 1], [-1, 1]], use="look", source=CAD)])


# the port on the form's +y end, the light over the board as it lies there
PORT = {"id": "+y1", "face": "+y", "centre": [0, 30, 0], "outline": [[1.1 * a, 1.2 * b] for a, b in SLOT]}
EYE = {"id": "+z1", "face": "+z", "centre": [6, 19.5, 10], "outline": [[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]]}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """make_brief on a 40 x 60 x 20 mm form with a stand-in list, stand-in parts and stand-in openings."""
    _box([-20, -30, -10], [20, 30, 10]).export(tmp_path / "form.stl")

    def go(parts=(), lines=(), matched=(), proposed=(), idle=(), missing=(), lib=None, **k):
        reader = SimpleNamespace(read_bom=lambda src, base_dir=None: list(lines),
                                 resolve=lambda ls, base_dir=None, providers=None: {"parts": list(parts), "lines": ls, "assumed": [], "missing": list(missing)})
        ports = SimpleNamespace(match=lambda ps, form, openings=None: {"matched": [dict(m) for m in matched], "proposed": [dict(m) for m in proposed], "idle": list(idle)}, **(lib or {}))
        monkeypatch.setattr(product, "_piece", {"bom": reader, "portopenings": ports, "devboards": getattr(go, "lib", None)}.get)
        k = {"use": "worn", "material": "pa12", "process": "sls", **k}
        return product.make_brief(str(tmp_path / "form.stl"), [], str(tmp_path / "out"), **k)
    go.out = tmp_path / "out"
    return go


BOARD = dict(lines=[_line(1, "Main board"), _line(2, "M2 screw", "fastener", 4), _line(3, "Case", "printed")],
             matched=[{"part": "board", "mouth": "usb", "opening": PORT}, {"part": "board", "mouth": "light", "opening": EYE}])


def test_a_board_becomes_a_sound_brief_with_its_port_its_loads_and_a_source_for_every_figure(world):
    brief, rep = world([_board()], **BOARD)
    assert rep["ready"] and not [x for x in lint(brief, "enclosure") if x["level"] == "error"]
    by = {c["id"]: c for c in brief["components"]}
    assert by["board"]["mass"] == 0.006 and by["board"]["through"] == ["zmax1"]
    usb = next(c for c in by.values() if c.get("alignTo"))
    # its light, 10 mm along it, stands in the middle of a hole 10.5 mm from the form's end: the port is 0.5 mm in, not the layout's own 0.3
    assert usb["installedOn"] == "board" and usb["alignTo"] == {"opening": "ymax1", "face": "-x", "recess": 0.5}
    # the plug pushes on the port, not on the middle of the board
    assert np.allclose(trimesh.load(world.out / usb["shape"], force="mesh").bounds[:, 1:], [[-4.5, 1.4], [4.5, 4.6]], atol=1e-4)
    assert brief["loads"] == {"use": {"place": "worn"}, "connector": {"component": usb["id"], "type": "usb-c"}}
    assert evalbom.unsaid(brief, rep) == []
    assert [r["became"] for r in rep["lines"]] == [["board"], [], []]
    assert json.loads((world.out / "product.json").read_text())["ready"] is True


def test_the_opening_is_the_forms_own_hole_through_the_wall(world):
    brief, _ = world([_board()], **BOARD)
    o = {o["id"]: o for o in brief["openings"]}["ymax1"]
    b = trimesh.load(world.out / o["shape"], force="mesh").bounds
    assert o["inward"] == "-y" and b[1][1] == pytest.approx(31) and b[0][1] < 30 - brief["skin"] and np.allclose(np.ptp(b, 0)[[0, 2]], [9.9, 3.84], atol=1e-4)


def test_two_ports_at_known_places_leave_one_way_up_and_one_port_leaves_two():
    usb, light = _board().mouths
    both = product.turns([(usb, PORT), (light, EYE)])
    assert len(both) == 1
    R = both[0]
    assert np.allclose(R @ [-1, 0, 0], [0, 1, 0]) and np.allclose(R @ [0, 0, 1], [0, 0, 1])
    assert len(product.turns([(usb, PORT)])) == 2                     # the slot's long side lies along x; which way up is not told
    far = {**EYE, "centre": [-6, 19.5, 10]}                           # the light on the other side: this board does not go in this form
    assert product.turns([(usb, PORT), (light, far)]) == []


def test_a_side_somebody_named_leaves_the_place_on_it_to_the_ports(world):
    usb = BOARD["matched"][:1]
    part = _board()
    part.mouths = part.mouths[:1]
    brief, rep = world([part], lines=BOARD["lines"], matched=usb, idle=[EYE], answers={"zmax1.shows": "board:+z"})
    by = {c["id"]: c for c in brief["components"]}
    assert rep["ready"] and by["board"]["through"] == ["zmax1"] and by["board-usb"]["alignTo"]["opening"] == "ymax1"
    assert np.allclose(np.array(by["board"]["rotate"]) @ [0, 0, 1], [[0, 0, 1]])
    brief, rep = world([part], lines=BOARD["lines"], idle=[PORT], answers={"ymax1.shows": "board:-x"})
    assert brief["components"][0]["alignTo"] == {"opening": "ymax1", "face": "-x"} and any(a["id"] == "components.board.alignTo" for a in rep["assumed"])


def test_ports_that_cannot_all_reach_their_openings_stop_the_run(world):
    m = [BOARD["matched"][0], {"part": "board", "mouth": "light", "opening": {**EYE, "centre": [-6, 19.5, 10]}}]
    _, rep = world([_board()], lines=BOARD["lines"], matched=m)
    assert not rep["ready"] and any(q["id"] == "board.ports" for q in rep["missing"])


def test_a_line_nobody_knows_stops_with_its_question_and_an_answer_or_a_named_accept_goes_on(world):
    lines = [*BOARD["lines"], _line(4, "Buzzer thing"), _line(5, "Gizmo", "unknown")]
    kw = {**BOARD, "lines": lines}
    brief, rep = world([_board()], **kw)
    ask = {m["id"]: m for m in rep["missing"]}
    assert not rep["ready"] and ask["buzzer-thing.size"]["blocks"] and ask["gizmo.size"]["ask"]
    assert {c["id"] for c in brief["components"]} == {"board", "board-usb"}          # no stand-in part is made up meanwhile
    brief, rep = world([_board()], **kw, answers={"buzzer-thing.size": "12x12x3", "buzzer-thing.mass": "1.5"}, accept=["gizmo.size"])
    got = {c["id"]: c for c in brief["components"]}
    assert rep["ready"] and got["buzzer-thing"]["size"] == [12, 12, 3] and got["buzzer-thing"]["mass"] == 0.0015 and "gizmo" not in got
    assert any(a["id"] == "gizmo.size" and a["accepted"] for a in rep["assumed"])
    assert not any(a["id"].startswith("components.buzzer") for a in rep["assumed"])
    assert evalbom.unsaid(brief, rep) == []


def test_a_mass_is_offered_never_used_unasked(world):
    brief, rep = world([_board(None)], **BOARD)
    q = next(m for m in rep["missing"] if m["id"] == "board.mass")
    assert q["blocks"] and q["offer"] == pytest.approx(6.0) and not rep["ready"] and "mass" not in brief["components"][0]
    brief, rep = world([_board(None)], **BOARD, accept=["board.mass"])
    assert rep["ready"] and brief["components"][0]["mass"] == pytest.approx(0.006)
    assert any(a["id"] == "components.board.mass" for a in rep["assumed"]) and evalbom.unsaid(brief, rep) == []


def test_what_was_not_said_about_the_product_is_asked_or_listed(world):
    brief, rep = world([_board()], **BOARD, use=None, material=None, process=None)
    assert not rep["ready"] and [m["id"] for m in rep["missing"] if m["blocks"]] == ["use"] and "loads" not in brief
    assert {"material", "process", "rest"} <= {a["id"] for a in rep["assumed"]}
    brief, rep = world([_board()], **BOARD, use=None, material=None, process=None, accept=["use"])
    assert rep["ready"] and brief["loads"]["use"] == {"place": "hand"} and any(a["id"] == "loads.use.place" for a in rep["assumed"])


def test_the_wall_is_the_processs_own_and_no_load_is_invented(world):
    from loadpath.dfm_reference import limits
    brief, rep = world([_board()], **BOARD, material="petg", process="fdm")
    assert brief["skin"] == limits("fdm", "petg")["minWall"] and rep["sources"]["skin"]["kind"] == "datasheet"
    assert set(brief["loads"]) == {"use", "connector"}


def test_a_port_with_no_opening_is_proposed_not_cut(world):
    kw = dict(lines=BOARD["lines"], proposed=[{"part": "board", "mouth": "usb", "outline": SLOT}])
    brief, rep = world([_board()], **kw)
    assert not rep["ready"] and brief["openings"] == [] and rep["openings"]["proposed"][0]["size"] == [9.0, 3.2]
    brief, rep = world([_board()], **kw, accept=["board.usb.opening"])
    assert rep["ready"] and brief["openings"] == [] and "connector" not in brief["loads"]
    brief, rep = world([_board()], **kw, answers={"board.usb.opening": "-y@0,2"})
    assert rep["ready"] and brief["openings"][0]["inward"] == "+y" and brief["loads"]["connector"]["type"] == "usb-c"
    b = trimesh.load(world.out / brief["openings"][0]["shape"], force="mesh").bounds
    assert np.allclose(b.mean(0)[[0, 2]], [0, 2], atol=1e-4) and b[0][1] == pytest.approx(-31)


def test_an_opening_nothing_shows_in_is_asked_about_once_per_grille(world):
    slots = [{"id": f"-x{i}", "face": "-x", "centre": [-20, 3.0 * i, 0], "outline": [[-1, -4], [1, -4], [1, 4], [-1, 4]], "group": "-x grille 1"} for i in range(5)]
    part = Part("cam", "Camera", "module", solid=_box([-5, -5, -5], [5, 5, 5]), figures={"size": CAD, "mass": Figure(0.003, SAID)})
    kw = dict(lines=[_line(1, "Camera")], idle=[*slots, EYE])
    _, rep = world([part], **kw)
    assert sorted(m["id"] for m in rep["missing"]) == ["xmin0.shows", "zmax1.shows"]
    brief, rep = world([part], **kw, accept=["xmin0.shows"], answers={"zmax1.shows": "cam:+z"})
    assert rep["ready"] and brief["components"][0]["alignTo"] == {"opening": "zmax1", "face": "+z"} and len(brief["openings"]) == 6


def test_a_quantity_is_that_many_parts_and_a_part_too_big_is_said_before_the_run(world):
    mag = Part("magnet", "Magnet", "magnet", figures={"size": Figure([3, 3, 3], SAID), "mass": Figure(0.0002, SAID)}, component={"held": "glue"})
    brief, rep = world([mag], lines=[_line(1, "Magnet", quantity=4)])
    assert [c["id"] for c in brief["components"]] == ["magnet-1", "magnet-2", "magnet-3", "magnet-4"] == rep["lines"][0]["became"]
    long = Part("cell", "Cell", "pouch-cell", figures={"size": Figure([80, 10, 5], SAID), "mass": Figure(0.02, SAID)})
    _, rep = world([long], lines=[_line(1, "Cell")])
    assert not rep["ready"] and any(m["id"] == "cell.fit" for m in rep["missing"])


def test_a_figure_can_be_told_unasked(world):
    brief, rep = world([_board()], **BOARD, answers={"board.margin": "0.1", "board.mass": "9"})
    assert brief["components"][0]["margin"] == 0.1 and brief["components"][0]["mass"] == 0.009
    assert rep["sources"]["components.board.margin"]["kind"] == "given" and evalbom.unsaid(brief, rep) == []


def test_a_cells_assumed_growth_is_left_to_enclosure_and_its_makers_is_written(world):
    """placement.py gives up a growth nobody published before it refuses the cell; one in the brief it never does."""
    cell = lambda kind: Part("cell", "Cell", "pouch-cell", figures={"size": Figure([30, 20, 5], SAID), "mass": Figure(0.006, SAID), "growth": Figure(0.5, kind, "its page")})  # noqa: E731
    kw = dict(lines=[_line(1, "Cell")])
    brief, rep = world([cell("assumed")], **kw)
    assert "growth" not in brief["components"][0] and any(a["id"] == "cell.growth" and a["value"] == 0.5 for a in rep["assumed"])
    assert world([cell("datasheet")], **kw)[0]["components"][0]["growth"] == 0.5
    assert world([cell("assumed")], **kw, answers={"cell.growth": "0.3"})[0]["components"][0]["growth"] == 0.3


def test_a_cell_the_list_calls_round_is_a_disc_not_a_block(world):
    cell = Part("cell", "Cell D16 x H6.1", "pouch-cell", solid=_box([-8, -8, -3], [8, 8, 3]), figures={"size": CAD, "mass": Figure(0.003, "assumed", "2 g/cm3")})
    line = _line(1, cell.name)
    line.round = True
    brief, rep = world([cell], lines=[line])
    m = trimesh.load(world.out / brief["components"][0]["shape"], force="mesh")
    assert m.volume == pytest.approx(np.pi * 64 * 6, rel=0.01) and np.allclose(m.extents, [16, 16, 6], atol=0.01)
    assert brief["components"][0]["mass"] == pytest.approx(0.003 * np.pi / 4) and evalbom.unsaid(brief, rep) == []


def test_what_the_list_says_fastens_a_part_or_closes_the_case_is_in_the_brief(world):
    said = lambda n, name, text, role="place", thread=None: SimpleNamespace(**{**vars(_line(n, name, role)), "text": text}, thread=thread)  # noqa: E731
    shown = Part("glass", "Display", "display", figures={"size": Figure([20, 20, 2], SAID), "mass": Figure(0.004, SAID)})
    lines = [said(1, "Display", "Display | 1 | taped into the front"), said(2, "M2 screw", "M2 screw | 2 | through the back into the nuts", "fastener", (2.0, None))]
    brief, rep = world([shown], lines=lines)
    assert brief["components"][0]["held"] == "tape" and brief["split"]["screws"] == {"from": "-z", "size": "M2"}
    assert any(a["id"] == "split.screws" for a in rep["assumed"]) and evalbom.unsaid(brief, rep) == [] and not [x for x in lint(brief, "enclosure") if x["level"] == "error"]
    assert "M2, from the bottom (-z)" in product.describe(rep)           # a person reads it (#284)
    for text in ("Speaker screws | M2 button head", "M3 wood screw", "M3 machine screw, through the bracket"):
        brief, _ = world([shown], lines=[said(1, "Display", "Display"), said(2, "Screw", text, "fastener", (3.0, None))])
        assert "screws" not in brief["split"] and "held" not in brief["components"][0]


def test_a_hole_drawn_deeper_than_the_wall_ends_at_the_wall_and_the_outside_stays(world, tmp_path):
    """A solid form's hole has a floor; left as deep as it was drawn, the wall would follow it in as a sleeve round the port, in the board's way."""
    form = trimesh.load(tmp_path / "form.stl", force="mesh")
    world([_board()], **BOARD)                                                 # writes nothing over the form
    hole = {"id": "+y1", "face": "+y", "centre": [0, 30, 0], "outline": [[1.1 * a, 1.2 * b] for a, b in SLOT]}
    deep = trimesh.boolean.difference([form, _box([-4.95, 26, -1.92], [4.95, 31, 1.92])], engine="manifold")
    whole, ids, most = product._wall_deep(deep, [hole], 1.2)
    assert ids == ["+y1"] and most == pytest.approx(4.0, abs=0.01) and whole.is_watertight
    assert form.volume - whole.volume == pytest.approx(9.9 * 3.84 * 1.2, rel=0.01)           # the pocket is the wall deep, and no other surface moved
    assert np.allclose(whole.bounds, form.bounds)
    just = trimesh.boolean.difference([form, _box([-4.95, 28.8, -1.92], [4.95, 31, 1.92])], engine="manifold")
    assert product._wall_deep(just, [hole], 1.2)[1] == []                     # as deep as the wall already
    deep.export(tmp_path / "form.stl")
    brief, rep = world([_board()], **BOARD)
    assert brief["exterior"] == "exterior.stl" and (world.out / "exterior.stl").exists()
    assert any(a["id"] == "exterior" for a in rep["assumed"]) and evalbom.unsaid(brief, rep) == []


def test_a_display_the_window_is_drawn_round_is_level_with_it_and_has_its_corners(world):
    from shapely.geometry import box as rect
    loop = np.asarray(rect(-10.2, -12.2, 10.2, 12.2).buffer(-4).buffer(4).exterior.coords)[:-1].tolist()
    window = {"id": "+z1", "face": "+z", "centre": [1, 2, 10], "outline": loop}
    glass = lambda size: Part("glass", "Display", "display", figures={"size": Figure(size, SAID), "mass": Figure(0.004, SAID)})  # noqa: E731
    kw = dict(lines=[_line(1, "Display")], idle=[window], answers={"zmax1.shows": "glass:+z"})
    brief, rep = world([glass([20, 24, 2])], **kw)
    c = brief["components"][0]
    m = trimesh.load(world.out / c["shape"], force="mesh")
    assert c["alignTo"] == {"opening": "zmax1", "face": "+z", "recess": 0.0} and np.allclose(np.ptp(m.bounds, axis=0), [20, 24, 2], atol=1e-3)
    assert m.volume < 20 * 24 * 2 - 10 and any(a["id"] == "glass.corners" for a in rep["assumed"]) and evalbom.unsaid(brief, rep) == []
    brief, _ = world([glass([15, 15, 2])], **kw)                              # smaller than the window: not drawn round it, nothing is made of it
    assert brief["components"][0]["size"] == [15, 15, 2] and "recess" not in brief["components"][0]["alignTo"]


def test_a_board_is_screwed_down_only_with_screws_somebody_has(world, monkeypatch):
    from loadpath import devboards
    holes = [{"at": [x, y], "screw": "M2.5", "pad": 4.0, "drill": 2.7, "ref": f"H{i}"} for i, (x, y) in enumerate([(-12, -7), (12, 7)])]

    def go(text=None, name="M2.5x6", **k):
        b = _board()
        b.component = {"mount": {"type": "holes", "thickness": 1.6, "holes": holes}}
        lines = [_line(1, "Main board"), *([_line(2, name, "fastener", 2, thread=[2.5, 6.0])] if text is not None else [])]
        for li in lines[1:]:
            li.text = f"{name} {text}"
        monkeypatch.setattr(world, "lib", devboards, raising=False)
        brief, rep = world([b], lines=lines, matched=BOARD["matched"], **k)
        assert not [x for x in lint(brief, "enclosure") if x["level"] == "error"] and evalbom.unsaid(brief, rep) == []
        return next(c for c in brief["components"] if c["id"] == "board").get("mount"), rep

    none, rep = go()
    row = next(m for m in rep["missing"] if m["id"] == "board.screws")
    assert none is None and not row["blocks"] and rep["ready"] and "2 x M2.5" in row["ask"] and row["offer"] == "yes"
    for k in ({"answers": {"board.screws": "yes"}}, {"accept": ["board.screws"]}):
        got, rep = go(**k)
        assert got["holes"] == holes and "the list does not have" in rep["sources"]["components.board.mount"]["ref"]
    got, rep = go("screws for the board")
    assert got["threadLength"] == 4.4 and rep["sources"]["components.board.mount"]["kind"] == "given" and not [a for a in rep["assumed"] if a["id"] == "board.screws"]
    assert not [n for n in rep["notes"] if "nothing is drawn for it" in n]
    assert go("screws for the board", answers={"board.screws": "no"})[0] is None
    got, rep = go("screws")
    assert got and next(a for a in rep["assumed"] if a["id"] == "board.screws")["from"].startswith("row 2")
    assert go("screws", answers={"board.screws": "no"})[0] is None


def test_a_misspelt_answer_is_refused(world):
    with pytest.raises(ValueError, match="bord.mass"):
        world([_board(None)], **BOARD, answers={"bord.mass": "6"})


def test_the_command_says_all_of_it_first_and_stops_with_2(world, monkeypatch, capsys, tmp_path):
    from loadpath import __main__ as cli
    ran = []
    monkeypatch.setattr(cli, "_enclosure", lambda a: ran.append(a.brief) or 0)
    world([_board(None)], **BOARD)
    argv = ["product", str(tmp_path / "form.stl"), "list.csv", "--use", "hand", "--out", str(tmp_path / "o"), "--run"]
    assert cli.main(argv) == 2 and not ran
    said = capsys.readouterr().out
    assert "board.mass" in said and "M2 screw" in said and "Assumed" in said
    assert cli.main([*argv, "--accept", "board.mass"]) == 0 and ran == [str(tmp_path / "o" / "product.brief.json")]


def test_over_mcp_the_questions_come_back_and_no_job_starts(world, monkeypatch, tmp_path):
    from loadpath import mcp_server
    monkeypatch.setenv("LOADPATH_HOME", str(tmp_path / "home"))
    started = []
    monkeypatch.setattr(mcp_server, "enclosure", lambda brief, base, run: started.append((brief["name"], run)) or {"ok": True, "jobId": "x"})
    world([_board(None)], **BOARD)
    (tmp_path / "list.csv").write_text("Main board")
    r = mcp_server.product("form.stl", "list.csv", "worn", run=True, base_dir=str(tmp_path))
    assert r["ok"] is False and [m["id"] for m in r["missing"]] == ["board.mass"] and not started
    r = mcp_server.product("form.stl", "list.csv", "worn", answers={"board.mass": 6}, run=True, base_dir=str(tmp_path))
    assert r["ok"] and r["job"]["jobId"] == "x" and started == [("form", True)]


def test_four_of_a_thing_are_asked_about_once(world):
    four = [Part(f"magnet-{k}", "Magnet", "magnet") for k in range(1, 5)]
    kw = dict(lines=[_line(1, "Magnet", quantity=4)])
    _, rep = world(four, **kw)
    assert [m["id"] for m in rep["missing"]] == ["magnet-1.size"] and not rep["ready"]
    brief, rep = world(four, **kw, answers={"magnet-1.size": "3x3x3, 0.2 g"})
    assert rep["ready"] and [c["mass"] for c in brief["components"]] == [0.0002] * 4


def _hole(id, x, y, d=None, w=None, **k):
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    loop = np.c_[np.cos(a), np.sin(a)] * d / 2 if d else np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array(w) / 2
    return {"id": id, "face": id[:2], "centre": [x, y, 10 if id[0] == "+" else -10], "outline": loop.tolist(), **k}


def test_a_side_is_asked_about_once_and_one_opening_can_be_told_apart(world):
    kw = dict(lines=[_line(1, "Main board")], idle=[_hole("+z1", 0, 0, 10), _hole("+z2", 8, 9, 4), _hole("+z3", -8, 9, w=(3, 5)), _hole("-z1", 0, 0, 6)])
    _, rep = world([_board()], **kw)
    ms = {m["id"]: m for m in rep["missing"]}
    assert set(ms) == {"zmax1.shows", "zmin1.shows"} and all(m["blocks"] for m in ms.values())
    assert all(i in ms["zmax1.shows"]["ask"] for i in ("zmax1", "zmax2", "zmax3"))
    brief, rep = world([_board()], **kw, answers={"zmax1.shows": "board:top", "zmax3.shows": "air"}, accept=["zmin1.shows"])
    seen = {o for o in [brief["components"][0].get("alignTo", {}).get("opening"), *brief["components"][0].get("through", [])] if o}
    assert rep["ready"] and seen == {"zmax1", "zmax2"} and {r["openings"][0]: r["shows"] for r in rep["openings"]["idle"]}["zmax3"] == "air"
    _, rep = world([_board()], **kw, answers={"zmax2.shows": "board:top"})                       # telling one leaves the others asked about
    assert {m["id"] for m in rep["missing"]} == {"zmin1.shows", "zmax1.shows"} and not any("zmax2" in m["ask"] for m in rep["missing"])


def test_openings_as_many_as_the_screws_are_theirs_unless_somebody_says_otherwise(world):
    screws = lambda n, d: _line(2, "Screw", "fastener", n, kind="screw", thread=[d, 6.0])
    two = [_hole("-z1", -10, 0, 4.6), _hole("-z2", 10, 0, 4.6)]
    _, rep = world([_board()], lines=[_line(1, "Main board"), screws(2, 2.0)], idle=two)
    assert rep["ready"] and any(a["id"] == "zmin1.shows" and "screws" in a["value"] for a in rep["assumed"])
    brief, rep = world([_board()], lines=[_line(1, "Main board"), screws(2, 2.0)], idle=two, answers={"zmin1.shows": "board:-z"})
    assert brief["components"][0].get("alignTo", {}).get("opening") == "zmin1" and not any(a["id"] == "zmin1.shows" for a in rep["assumed"])
    for lines, holes in ((screws(3, 2.0), two), (screws(2, 5.0), two), (screws(2, 2.0), [_hole("-z1", -10, 0, w=(4.6, 4.6)), _hole("-z2", 10, 0, w=(4.6, 4.6))]), (screws(1, 2.0), two[:1])):
        _, rep = world([_board()], lines=[_line(1, "Main board"), lines], idle=holes)          # another count, too thick a screw, square holes, one alone
        assert [m["id"] for m in rep["missing"]] == ["zmin1.shows"] and not rep["ready"]


def test_slots_are_for_air_unless_a_part_works_through_them_and_nothing_waits_for_it(world):
    slots = [_hole(f"{f}{i}", 3 * i, 0, w=(1, 8), group=f"{f} grille 1", kind="grille") for f in ("+z", "-z") for i in range(1, 5)]
    _, rep = world([_board()], lines=[_line(1, "Main board")], idle=slots)
    assert rep["ready"] and not rep["missing"] and {a["id"] for a in rep["assumed"]} >= {"zmax1.shows", "zmin1.shows"}
    horn = Part("speaker", "Speaker", "speaker", solid=_box([-5, -5, -2], [5, 5, 2]), figures={"size": CAD, "mass": Figure(0.003, SAID)})
    _, rep = world([horn], lines=[_line(1, "Speaker")], idle=slots)
    assert rep["ready"] and [(m["id"], m["blocks"]) for m in rep["missing"]] == [("zmax1.shows", False)]
    brief, rep = world([horn], lines=[_line(1, "Speaker")], idle=slots, answers={"zmin1.shows": "speaker:bottom"})
    assert brief["components"][0]["alignTo"] == {"opening": "zmin1", "face": "-z"}


def test_a_mass_is_taken_only_where_neither_its_holder_nor_the_total_can_tell(world):
    lens = lambda d: Part("lens", "Lens", "optic", figures={"size": Figure([d, d, 2.0], SAID)})
    kw = dict(lines=[_line(1, "Main board"), _line(2, "Lens")])
    light = 4.0 * 4.0 * 2.0 * product.FILL * 1e-6
    brief, rep = world([_board(0.02), lens(4.0)], **kw)
    row = next(a for a in rep["assumed"] if a["id"] == "components.lens.mass")
    assert rep["ready"] and row["value"] == pytest.approx(light) and "%" in row["from"] and " N" in row["from"] and evalbom.unsaid(brief, rep) == []
    _, rep = world([_board(0.02), lens(12.0)], **kw)                                             # as steel, a fall throws it harder than its holder must stand
    assert [m["id"] for m in rep["missing"]] == ["lens.mass"]
    _, rep = world([_board(0.001), lens(4.0)], lines=[kw["lines"][0], _line(2, "Lens", quantity=8)])        # eight of them are not lost in so light a product
    assert [m["id"] for m in rep["missing"]] == ["lens.mass"]
    brief, rep = world([_board(0.02), lens(4.0)], **kw, answers={"lens.mass": "0.5"})
    assert next(c for c in brief["components"] if c["id"] == "lens")["mass"] == 0.0005


def test_a_sheet_thinner_than_the_room_round_a_part_is_said_and_not_placed(world):
    sheet = lambda t: Part("filter", "Dust filter", "filter", figures={"size": Figure([6, 4, t], SAID), "mass": Figure(1e-5, SAID)})
    kw = dict(lines=[_line(1, "Main board"), _line(2, "Dust filter")])
    brief, rep = world([_board(), sheet(0.1)], **kw)
    assert rep["ready"] and "filter" not in {c["id"] for c in brief["components"]} and any(a["id"] == "filter.size" and a["value"] == "not placed" for a in rep["assumed"])
    brief, _ = world([_board(), sheet(0.1)], **kw, answers={"filter.size": "6x4x0.1"})
    assert "filter" in {c["id"] for c in brief["components"]}
    brief, _ = world([_board(), sheet(0.6)], **kw)
    assert "filter" in {c["id"] for c in brief["components"]}


def test_what_the_list_shows_to_need_no_place_is_listed_and_can_still_be_placed(world):
    lines = [_line(1, "Main board"), _line(2, "Strap", "unknown", apart="it goes on the outside")]
    _, rep = world([_board()], lines=lines)
    row = next(a for a in rep["assumed"] if a["id"] == "strap.size")
    assert rep["ready"] and row["from"] == "it goes on the outside" and "strap.size" in product.describe(rep)
    brief, rep = world([_board()], lines=lines, answers={"strap.size": "10x5x2, 1"})
    assert {c["id"] for c in brief["components"]} == {"board", "strap"} and not any(a["id"] == "strap.size" for a in rep["assumed"])


def _soldered():
    return [_line(1, "Main board"), _line(2, "Resistor 10k", "on-board", kind="passive"), _line(3, "Header, 8 pin", "on-board", kind="connector"),
            _line(4, "Rocker Switch", "on-board", kind="switch", inferred="the list also buys the board's chips"), _line(5, "Whip Antenna", "on-board", kind="antenna", inferred="the same"),
            _line(6, "SMD Button", "on-board", kind="button"), SimpleNamespace(**{**vars(_line(7, "Reset", "on-board", kind="switch")), "refs": ["SW1"]})]


def test_what_only_its_name_puts_on_a_board_is_one_row_with_every_name_and_no_question(world):
    brief, rep = world([_board()], **{**BOARD, "lines": _soldered()})
    row, = [a for a in rep["assumed"] if a["id"] == "list.soldered"]
    assert rep["ready"] and not rep["missing"] and {c["id"] for c in brief["components"]} == {"board", "board-usb"}
    assert [q["n"] for q in row["rows"]] == [4, 5, 3]                       # a part with a body of its own first; not the resistor, the one that says SMD or the one with a reference
    said, = [x for x in product.describe(rep).splitlines() if "[list.soldered]" in x]
    assert all(n in said for n in ("Rocker Switch", "Whip Antenna", "Header"))


def test_a_part_taken_as_soldered_is_named_and_becomes_a_part_of_its_own(world):
    for told in ("whip antenna", "row 5", ["5"]):
        _, rep = world([_board()], **{**BOARD, "lines": _soldered()}, answers={"list.soldered": told})
        assert [m["id"] for m in rep["missing"] if m["blocks"]] == ["whip-antenna.size"] and not any(a["id"] == "list.soldered" for a in rep["assumed"])
    brief, rep = world([_board()], **{**BOARD, "lines": _soldered()}, answers={"list.soldered": "Rocker Switch; Reset", "rocker-switch.size": "21x15x12, 6", "reset.size": "6x6x5, 1"})
    assert rep["ready"] and {c["id"] for c in brief["components"]} == {"board", "board-usb", "rocker-switch", "reset"}
    _, rep = world([_board()], **{**BOARD, "lines": _soldered()}, answers={"list.soldered": "none"})
    assert rep["ready"] and not any(a["id"] == "list.soldered" for a in rep["assumed"])
    for wrong in ("Main board", "Speaker"):
        with pytest.raises(ValueError, match="read as soldered"):
            world([_board()], **{**BOARD, "lines": _soldered()}, answers={"list.soldered": wrong})


def test_two_sockets_of_one_kind_with_no_hole_are_one_question_with_both_places(world):
    part = _board()
    part.mouths = [Mouth(f"hdmi-{k}", "-x", [-15, 5.0 * k, 3], SLOT, "hdmi-d", source=CAD) for k in (0, 1)]
    at = lambda x: [{"face": "-y", "centre": [x, -30, 0]}]
    kw = dict(lines=[_line(1, "Main board")], proposed=[{"part": "board", "mouth": "hdmi-0", "outline": SLOT, "faces": at(-2.5)}, {"part": "board", "mouth": "hdmi-1", "outline": SLOT, "faces": at(2.5)}])
    _, rep = world([part], **kw)
    assert [m["id"] for m in rep["missing"]] == ["board.hdmi-0.opening"] and "-y@2.5,0" in product.describe(rep) and "-y@-2.5,0" in product.describe(rep)
    brief, rep = world([part], **kw, answers={"board.hdmi-0.opening": "none"})
    assert rep["ready"] and brief["openings"] == []
    brief, rep = world([part], **kw, accept=["board.hdmi-0.opening"])
    assert rep["ready"] and np.allclose(sorted(trimesh.load(world.out / o["shape"], force="mesh").bounds.mean(0)[0] for o in brief["openings"]), [-2.5, 2.5], atol=1e-3)


def test_a_socket_the_list_names_is_the_one_in_the_opening_of_its_size(world):
    """A board known only by its size: its USB-C is on the side the person named, on top of the board, and the plug pushes there."""
    from loadpath import portopenings
    words = "Main board | PCB 30 x 20 mm; USB-C, two buttons"
    board = lambda t=1.6: Part("board", "Main board", "board", figures={"size": Figure([30, 20, t], SAID), "mass": Figure(0.004, SAID)})           # noqa: E731
    line = _line(1, "Main board")
    line.text = words
    hole = lambda i, x, w, h: {"id": i, "face": "+y", "centre": [x, 30, 0], "outline": [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]}       # noqa: E731
    one, two = hole("+y1", 0, 12.4, 6.7), hole("+y2", 3, 12.0, 6.5)
    kw = dict(lines=[line], lib={"outline": portopenings.outline, "connectors": portopenings.connectors, "FREE": portopenings.FREE}, answers={"ymax1.shows": "board:+x"})
    brief, rep = world([board()], idle=[one], **kw)
    usb = next(c for c in brief["components"] if c.get("alignTo"))
    assert brief["loads"]["connector"] == {"component": usb["id"], "type": "usb-c"} and usb["installedOn"] == "board" and usb["alignTo"]["opening"] == "ymax1"
    b = trimesh.load(world.out / "parts" / "board.stl", force="mesh")
    w, h = np.ptp(np.asarray(portopenings.outline("usb-c")[0]), axis=0)
    assert np.allclose(b.extents, [30, 20, 1.6 + h], atol=0.01) and b.volume == pytest.approx(30 * 20 * 1.6 + 7.3 * w * h, rel=0.001)
    assert any(a["id"] == "board.usb-c" for a in rep["assumed"]) and evalbom.unsaid(brief, rep) == [] and rep["parts"][0]["mouths"][0]["connector"] == "usb-c"
    # too small for the shell, so wide that nothing says it is the port's, and a list that names none: nothing is invented
    for o, text in ((hole("+y1", 0, 8.0, 3.0), words), (hole("+y1", 0, 25.0, 8.0), words), (one, "Main board | PCB 30 x 20 mm; USB-C charger sold apart")):
        line.text = text
        brief, rep = world([board()], idle=[o], **kw)
        assert "connector" not in brief["loads"] and not rep["parts"][0]["mouths"]
    line.text = words
    # two openings of its size: asked
    both = {**kw, "answers": {"ymax1.shows": "board:+x", "ymax2.shows": "board:+x"}}
    brief, rep = world([board()], idle=[one, two], **both)
    assert [m["id"] for m in rep["missing"]] == ["board.usb-c.at"] and "ymax1" in rep["missing"][0]["ask"] and "ymax2" in rep["missing"][0]["ask"]
    both["answers"]["board.usb-c.at"] = "ymax2"
    brief, _ = world([board()], idle=[one, two], **both)
    assert next(c for c in brief["components"] if c.get("alignTo"))["alignTo"]["opening"] == "ymax2"


def test_a_hole_cut_for_a_port_leaves_it_what_the_worst_sizes_take(world):
    """docs/FIT.md, `linesUp`: the board moved as far as its seat lets it, the hole's edge and the port on its board out by their tolerances, and the port still clears."""
    from loadpath.interiorfits import TOLERANCES, side_gap, wall_accuracy
    kw = dict(lines=BOARD["lines"], proposed=[{"part": "board", "mouth": "usb", "outline": SLOT}], answers={"board.usb.opening": "-y@0,2"})
    gaps = []
    for material, process in (("petg", "fdm"), ("pa12", "sls")):
        brief, rep = world([_board()], **kw, material=material, process=process)
        size = trimesh.load(world.out / brief["openings"][0]["shape"], force="mesh").extents
        gaps.append(0.5 * (size[[0, 2]] - [9.0, 3.2]))
        play = max(side_gap({"id": "board", "kind": "dev-board"}, [30, 20, 5], material, process)[0])
        assert gaps[-1].min() >= play + np.hypot(wall_accuracy(material, process)[0], TOLERANCES["board"]["across"]) - 0.01
        assert "root sum square" in rep["sources"]["openings.board-usb"]["ref"]
    assert gaps[0].max() < 1.0 and np.ptp(gaps[0]) < 1e-3


def _lined_up(brief):
    return next((c["alignTo"]["opening"], brief["components"][0].get("through", [])) for c in brief["components"] if "alignTo" in c)


def test_a_board_is_lined_up_by_the_mouth_that_leaves_the_others_in_their_holes(world):
    """A socket 0.6 mm off the middle of a wide hole, as makers draw them, beside a light in a hole 0.2 mm larger all round: put on the middle of the socket's hole,
    the light would stand in the wall. Where the two agree it is the socket, which is what a person pushes on."""
    light = {**EYE, "outline": [[-1.2, -1.2], [1.2, -1.2], [1.2, 1.2], [-1.2, 1.2]]}
    wide = {**PORT, "outline": [[1.3 * a, 1.2 * b] for a, b in SLOT]}
    two = lambda off: [{"part": "board", "mouth": "usb", "opening": {**wide, "centre": [off, 30, 0]}}, {"part": "board", "mouth": "light", "opening": light}]
    assert _lined_up(world([_board()], lines=BOARD["lines"], matched=two(0.0))[0]) == ("ymax1", ["zmax1"])
    assert _lined_up(world([_board()], lines=BOARD["lines"], matched=two(0.6))[0]) == ("zmax1", ["ymax1"])


def test_how_deep_a_part_stands_is_said_by_its_other_mouths_or_by_the_person(world):
    """The room sensor's USB-C is 1.3 mm in, as its motion sensor's hole in the front says and as its maker drew it; its air sensor stands 0.7 mm out of the back."""
    deep = lambda at: next(c["alignTo"] for c in world([_board()], lines=BOARD["lines"], matched=[BOARD["matched"][0], {"part": "board", "mouth": "light", "opening": {**EYE, "centre": [6, at, 10]}}])[0]["components"] if "alignTo" in c)      # noqa: E731
    assert deep(18.7)["recess"] == 1.3 and deep(20.5)["recess"] == -0.5                                  # negative: it stands out of the form
    # one port alone, or one on the opposite side, says nothing of it
    assert "recess" not in next(c for c in world([_board()], lines=BOARD["lines"], matched=BOARD["matched"][:1])[0]["components"] if "alignTo" in c)["alignTo"]
    part = Part("disp", "Display", "display", figures={"size": Figure([20, 24, 2], "given"), "mass": Figure(0.004, "given")})
    hole = {"id": "+z1", "face": "+z", "centre": [0, 0, 10], "outline": [[-5, -5], [5, -5], [5, 5], [-5, 5]]}
    brief, _ = world([part], lines=[_line(1, "Display")], idle=[hole], answers={"zmax1.shows": "disp:top@-0.7"})
    assert brief["components"][0]["alignTo"] == {"opening": "zmax1", "face": "+z", "recess": -0.7}


def test_a_board_is_not_lined_up_by_a_hole_that_was_cut_for_it(world):
    part = _board()
    part.mouths.append(Mouth("hdmi", "-x", [-15, 6.0, 3], [[-2, -1], [2, -1], [2, 1], [-2, 1]], "hdmi-d", source=CAD))
    kw = dict(lines=BOARD["lines"], matched=[{"part": "board", "mouth": "usb", "opening": {**PORT, "outline": [[1.5 * a, 2 * b] for a, b in SLOT]}}],
              proposed=[{"part": "board", "mouth": "hdmi", "outline": part.mouths[-1].outline, "faces": [{"face": "+y", "centre": [6.0, 30, 0]}]}])
    brief, rep = world([part], **kw, accept=["board.hdmi.opening"])
    assert rep["ready"] and _lined_up(brief) == ("ymax1", ["board-hdmi"])


def test_a_part_whose_size_was_told_is_not_asked_about_again(world):
    part = Part("board-1", "Xiao", "dev-board", missing=[{"what": "which board", "why": "several", "ask": "Which one is it?"}])
    _, rep = world([part], lines=[_line(1, "Xiao")], use=None, answers={"board-1.size": "21x17x3, 2"}, accept=["use"])
    assert rep["ready"] and not rep["missing"]
    said = product.describe(rep)
    assert said.count("held and dropped") == 1, "what was accepted is said once"


def test_a_size_that_is_no_size_is_refused_with_the_way_to_say_it(world):
    with pytest.raises(ValueError, match="on the part's own line"):
        world([], lines=[_line(1, "Display")], answers={"display.size": "ST7789"})


def test_the_report_has_every_question_last_one_line_each_and_no_address(world):
    part = _board()
    part.figures["mass"] = Figure(0.006, "assumed", "what its sheet says; " + "and so on " * 30 + "https://example.com/a (read 2026-12-31)")
    _, rep = world([part], lines=[*BOARD["lines"], _line(4, "Buzzer thing"), _line(5, "Gizmo", "unknown")], matched=BOARD["matched"])
    said = product.describe(rep).splitlines()
    at = [next(i for i, s in enumerate(said) if s.strip().startswith(m["id"] + ":")) for m in rep["missing"] if m["blocks"]]
    assert max(at) - min(at) == len(at) - 1 and not any(s.startswith(("Assumed", "What shows")) for s in said[min(at):])
    assert "http" not in "\n".join(said) and any("http" in a["from"] for a in rep["assumed"])


def test_the_evals_lists_and_answers_fit_each_other():
    a = evalbom.answers()
    for name in evalbom.PRODUCTS:
        rows = evalbom._rows(str(Path(evalbom.__file__).parent / "lists" / a[name]["list"]))
        for w in [*a[name]["lines"], *({"has": h} for hs in a[name]["openings"].values() for h in hs)]:
            assert sum(evalbom._is(w, r) for r in rows) == 1, (name, w["has"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
