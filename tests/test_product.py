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

    def go(parts=(), lines=(), matched=(), proposed=(), idle=(), missing=(), **k):
        reader = SimpleNamespace(read_bom=lambda src, base_dir=None: list(lines),
                                 resolve=lambda ls, base_dir=None, providers=None: {"parts": list(parts), "lines": ls, "assumed": [], "missing": list(missing)})
        ports = SimpleNamespace(match=lambda ps, form, openings=None: {"matched": [dict(m) for m in matched], "proposed": [dict(m) for m in proposed], "idle": list(idle)})
        monkeypatch.setattr(product, "_piece", {"bom": reader, "portopenings": ports}.get)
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
    assert usb["installedOn"] == "board" and usb["alignTo"] == {"opening": "ymax1", "face": "-x"}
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


def test_the_evals_lists_and_answers_fit_each_other():
    a = evalbom.answers()
    for name in evalbom.PRODUCTS:
        rows = evalbom._rows(str(Path(evalbom.__file__).parent / "lists" / a[name]["list"]))
        for w in [*a[name]["lines"], *({"has": h} for hs in a[name]["openings"].values() for h in hs)]:
            assert sum(evalbom._is(w, r) for r in rows) == 1, (name, w["has"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
