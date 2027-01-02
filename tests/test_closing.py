"""Halves that close and hooks that catch, on boxes whose gaps, undercuts and strains are known by hand (loadpath/closing.py)."""
# ci-group: seats
import pytest

pytest.importorskip("manifold3d")

from loadpath.closing import _off, _Side, _solid, catches, closing_rows
from loadpath.evals.fits import box, cap, mesh, tray
from loadpath.interior import _Reading, grade


def hooked(undercut=0.6, thick=1.5, off=0.0, behind=8.0, hook=True, root=0.9, made=("sls", "pa12"), **held):
    """A 30 x 20 x 12 block with an arm `thick` x 6 hanging from it to z = -15, its tooth under a ledge of a base round it. The arm
    stands 0.4 off the ledge, so the tooth is `undercut` + 0.4 long; `off`: how far below the ledge it is; `behind`: free space at its back;
    `root`: the radius where it meets the block."""
    x = 10.0
    lid = box((30, 20, 12), (0, 0, 0)) + box((thick, 6, 15), (x - thick, 7, -15))
    if hook:
        lid += box((undercut + 0.4, 6, 1.5), (x, 7, -15))
        nose = undercut + 0.4                                                     # it rides up a 30 degree slope
        lid += (box((nose, 6, 0.01), (x, 7, -15)) + box((0.01, 6, 0.01), (x, 7, -15 - 1.73 * nose))).hull()
        lid += box((thick, 6, 1.73 * nose + 0.01), (x - thick, 7, -15 - 1.73 * nose))
    base = box((40, 30, 24), (-5, -5, -24)) - box((behind + thick + 0.4, 12, 22), (x - thick - behind, 4, -21.9))
    base -= box((3, 12, 7.5 + off), (x + 0.4, 4, -21))                             # the window; its top edge is the ledge
    if root:
        import manifold3d as m3
        lid += box((root, 6, root), (x, 7, -root)) - m3.Manifold.cylinder(8, root, root, 48, True).rotate((90, 0, 0)).translate((x + root, 10, -root))
        base -= box((root, 8, root + 0.1), (x + 0.4, 6, -root - 0.1))
    lid += box((6, 6, 3), (21, 2, -3))                                             # a peg in a socket, so it cannot slide off
    base -= box((6.8, 6.8, 4), (20.6, 1.6, -4))
    c = {"id": "c", "shape": mesh(box((3, 3, 3), (30, 22, -2))), "mass": 0.001}
    base -= box((3.4, 3.4, 4), (29.8, 21.8, -2.2))
    return {"name": "hook", "parts": [{"id": "base", "shape": mesh(base), "process": made[0], "material": made[1], "accuracy": 0.1},
                                      {"id": "lid", "shape": mesh(lid), "process": made[0], "material": made[1], "accuracy": 0.1,
                                       "held": {"by": "snap", **held} if held else "snap"}], "components": [c]}


def read(product):
    return {q["subject"]: q for q in closing_rows(_Reading(product, None))}


@pytest.mark.parametrize("lip, room, says", [(0.25, 0.5, "warn"), (0.1, 0.2, "fail"), (0.0, 0.0, "fail")])
def test_a_lips_room_is_the_two_gaps_beside_it(lip, room, says):
    q = read(tray(lip=lip))
    for a in "xy":
        assert q[f"lid in shell along {a}"]["value"] == pytest.approx(room, abs=0.02)
        assert q[f"lid in shell along {a}"]["verdict"] == says
    assert q["lid in shell"]["verdict"] == "pass"


@pytest.mark.parametrize("deep", [0.05, 0.3])
def test_a_lip_drawn_into_its_wall_is_as_deep_as_it_is_drawn(deep):
    q = read(tray(lip=-deep))["lid in shell"]
    assert q["verdict"] == "fail" and q["value"] == pytest.approx(deep, rel=0.2)


def test_a_flat_lid_has_nothing_to_jam():
    p = tray()
    p["parts"][1]["shape"] = mesh(box((60, 42, 2), (0, 0, 20)))
    q = read(p)
    assert q["lid in shell"]["verdict"] == q["lid in shell, entry"]["verdict"] == "pass"


def test_a_good_hook_is_found_and_bends():
    q = read(hooked())
    assert q["lid: catch"]["value"] == pytest.approx(0.6, abs=0.02)
    assert {v["verdict"] for k, v in q.items() if k.startswith("lid: ")} == {"pass"}, q


@pytest.mark.parametrize("root, says", [(0.9, "pass"), (0.4, "pass"), (0.0, "fail")])
def test_a_hook_that_bends_about_a_square_corner_fails(root, says):
    """A puck's cover hung its four hooks from square corners, where printed hooks break, and passed every check."""
    q = read(hooked(root=root))["lid: hook roots"]
    assert q["verdict"] == says and q["value"] == pytest.approx(root, abs=0.03), q


@pytest.mark.parametrize("bad, row", [
    ({"hook": False}, "lid: snap"), ({"undercut": 0.04}, "lid: catch"), ({"off": 1.0}, "lid: play"), ({"off": 4.0}, "lid: play"),
    ({"behind": 0.3}, "lid: bends"), ({"thick": 4.0, "undercut": 2.3, "made": ("fdm", "petg")}, "lid: bends")])
def test_a_hook_that_cannot_hold_fails(bad, row):
    q = read(hooked(**bad))
    assert q[row]["verdict"] == "fail", q


def test_a_hook_is_looked_for_where_it_is_said_to_be():
    q = read(hooked(hooks=[{"at": [10.7, 10, -14], "undercut": 0.6}, {"at": [0, 0, -5]}]))
    assert (q["lid: hook 1"]["verdict"], q["lid: hook 2"]["verdict"]) == ("pass", "fail")


def test_the_strain_is_a_cantilevers():
    """Against snapfit's own solve of the same arm, clamped 8 mm up from the tooth, where the piece solved is cut off and held."""
    from loadpath.snapfit import solve_cantilever
    r = _Reading(hooked(), None)
    lid, base = (_solid(next(b for b in r.parts if b.id == i).mesh) for i in ("lid", "base"))
    c, = catches(lid, base, "+z")
    got = _Side(r, "lid", lid, base, c, 1.0).strain(1.5, c["undercut"], 8.0)[0]
    want = solve_cantilever(8.0, 1.5, 6.0, c["undercut"], 1700.0, 0.38)["strain"]
    assert want < got < 1.2 * want                                  # the corner at the cut adds some; never less


def test_what_cannot_be_read_is_not_passed():
    p = hooked()
    m = p["parts"][0]["shape"].copy()
    m.update_faces([i > 3 for i in range(len(m.faces))])            # a hole in its skin
    p["parts"][0]["shape"] = m
    q = closing_rows(_Reading(p, None))
    assert [v["verdict"] for v in q] == ["unmeasured"]


def test_the_report_answers_for_both_halves():
    got = grade(cap())
    fit = got["fit"]["parts"]
    assert {fit[i]["closes"] for i in ("box", "cap")} <= {"pass", "marginal"}
    out = next(q for m in got["measures"] if m["id"] == "assembly" for q in m["rows"] if q["subject"] == "cap")
    assert out["verdict"] != "fail" and "past its snaps" in out["why"] and "as declared" not in out["why"]      # its own hooks, as read here


def test_a_lid_that_catches_alike_two_ways_comes_off_the_one_it_meets_first():
    """A box's cover caught 0.64 mm after 0.03 of lift, and 0.63 mm after 0.63 of sliding: it was read as sliding off, with a snap that
    lets it rattle. A tooth on a stem in a channel along y, under a roof and beside a stop."""
    lid = box((4, 4, 1), (-2, -2, 0)) + box((2, 2, 4), (-1, -1, 0)) + box((20, 20, 1), (-10, -10, 4))
    base = box((20, 20, 4), (-10, -10, 0)) - box((4.4, 30, 1.05), (-2.2, -2.7, -0.01)) - box((2.74, 30, 5), (-1.37, -2.7, -0.01))
    base += box((0.82, 2, 1), (1.38, 2.6, 0))
    off = _off(lid, base)
    assert off["way"] == "+z" and off["first"] <= 0.1, off


def test_a_part_with_no_room_to_give_is_not_asked_its_strain(monkeypatch):
    """A dev board case's base had nowhere to go behind one of four catches: it was held still in the whole solve, and the reading of
    the finished case ended in KeyError: 'shell-base'."""
    from loadpath import closing
    monkeypatch.setattr(closing._Side, "room", lambda self, p, own, most: 0.0 if getattr(self, "id", "lid") == "base" else 9.0)
    monkeypatch.setattr(closing._Side, "bent", lambda self, *a: None)                 # so the whole parts are asked
    monkeypatch.setattr(closing, "_whole", lambda sides, *a: {s.id: (0.001, 0.0) for s, _ in sides})
    q = read(hooked())["lid: bends"]
    assert q["verdict"] == "pass" and q["value"] == pytest.approx(0.1)


@pytest.mark.parametrize("lid, base, fails", [(0.001, 0.01, False), (0.01, 0.001, True)])
def test_the_corner_asked_about_is_the_one_of_the_part_that_bends(monkeypatch, lid, base, fails):
    """A room sensor's front wall, at 4% of what it may strain, failed on a corner far up it while the back's bars did the bending."""
    from loadpath import closing
    monkeypatch.setattr(closing._Side, "room", lambda self, p, own, most: 9.0)
    monkeypatch.setattr(closing._Side, "bent", lambda self, *a: None)
    monkeypatch.setattr(closing, "_whole", lambda *a: {"lid": (lid, 0.0), "base": (base, 0.0)})
    q = read(hooked(root=0.0)).get("lid: hook roots")
    assert (q is not None and q["verdict"] == "fail" and q["why"].startswith("lid's")) == fails, q


def test_one_body_is_solved_at_a_time(monkeypatch):
    """Both halves' stiffnesses and factors stood side by side: a dev board case's closing took 3.5 GB where one takes 1.9."""
    from loadpath import closing, wallsnap
    real, made = wallsnap.Give, []

    def give(*a, **k):
        assert all(g._solver is None and g.rigid is None for g in made)
        made.append(real(*a, **k))
        return made[-1]
    monkeypatch.setattr(wallsnap, "Give", give)
    monkeypatch.setattr(closing._Side, "room", lambda self, p, own, most: 9.0)
    monkeypatch.setattr(closing._Side, "bent", lambda self, *a: None)                 # so the whole parts are asked
    q = read(hooked())["lid: bends"]
    assert len(made) >= 2 and q["value"] is not None, q
