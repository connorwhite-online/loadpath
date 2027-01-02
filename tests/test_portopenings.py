# ci-group: fitting
"""Port openings: the connectors' own shells, the holes read off a form, and which part shows in which."""
import numpy as np
import pytest
import trimesh
from shapely.geometry import Point, Polygon
from shapely.geometry import box as rect

from loadpath import portopenings as po
from loadpath.partrecord import Figure, Mouth, Part


def away(a, b, n=600):
    """The worst distance between two loops, mm."""
    a, b = Polygon(a).exterior, Polygon(b).exterior
    on = lambda r: [r.interpolate(t) for t in np.linspace(0, r.length, n, endpoint=False)]
    return max(max(b.distance(p) for p in on(a)), max(a.distance(p) for p in on(b)))


def prism(poly, z0, z1):
    from loadpath.shapes import manifold_from_trimesh
    return manifold_from_trimesh(trimesh.creation.extrude_polygon(poly, z1 - z0)).translate((0, 0, z0))


def front(poly, deep, y=-25.0):
    """A cutter through the -y wall: `poly` in x and z."""
    m = trimesh.creation.extrude_polygon(poly, deep + 2)
    m.apply_transform([[1, 0, 0, 0], [0, 0, -1, y + deep], [0, 1, 0, 0], [0, 0, 0, 1]])
    from loadpath.shapes import manifold_from_trimesh
    return manifold_from_trimesh(m)


BODY = prism(rect(-30, -20, 30, 20).buffer(5), 0, 16)
SHELL = BODY - prism(rect(-28.4, -18.4, 28.4, 18.4).buffer(5), 1.6, 14.4)
USB = Polygon(np.array(po.outline("usb-c", 0.4)[0]) + [6, 8])


# ---- the table
def test_every_shell_is_a_smooth_closed_loop_with_its_source():
    for k in po.connectors():
        q, f = po.outline(k)
        q = np.array(q)
        assert Polygon(q).is_valid and po._area(q) > 0 and np.allclose(q.min(0) + q.max(0), 0, atol=1e-9)
        assert f.kind in ("standard", "datasheet") and "https://" in f.ref and "read 20" in f.ref
        assert np.allclose(np.ptp(q, axis=0), f.value["size"], atol=1e-3)


def test_arcs_keep_to_a_hundredth():
    """Against the same shells drawn from arcs of a thousand points."""
    for r, half in ((1.23, 0.35), (1.58, 0.0)):
        fine = rect(-4.47 + r, -half if half else -1e-9, 4.47 - r, half if half else 1e-9).buffer(r, quad_segs=1000).exterior.coords
        assert away(po.outline("usb-c", nominal=half == 0)[0], fine, 3000) < 0.01
    ring = np.linalg.norm(np.array(po.outline("audio-3.5")[0]), axis=1)
    assert np.allclose(ring, 2.5) and 2.5 * (1 - np.cos(np.pi / len(ring))) < 0.01


def test_usb_c_has_round_ends_and_micro_b_is_a_trapezoid():
    c = np.array(po.outline("USB_C")[0])
    assert np.allclose(np.ptp(c, axis=0), [8.94, 3.16], atol=0.01)
    assert Polygon(c).area < 0.96 * 8.94 * 3.16
    assert Polygon(po.outline("usb-c")[0]).buffer(1e-3).contains(Polygon(po.outline("usb-c", nominal=True)[0]))
    b = np.array(po.outline("micro usb")[0])
    wide = lambda v: np.ptp([p[0] for p in Polygon(b).intersection(rect(-9, v - 1e-3, 9, v + 1e-3)).exterior.coords])
    assert wide(b[:, 1].max() - 0.5) > wide(b[:, 1].min() + 0.1) + 1.0


def test_a_connector_nobody_sourced_is_refused_with_why():
    with pytest.raises(KeyError, match="drawing"):
        po.outline("micro HDMI")
    with pytest.raises(KeyError):
        po.outline("lightning")
    assert po.plug_room("usb-a") is None and np.allclose(np.ptp(np.array(po.plug_room("usb-c")[0]), axis=0), [12.35, 6.5])


# ---- the reader
@pytest.mark.parametrize("form", [SHELL - front(USB, 6), BODY - front(USB, 1.0),
                                  [(SHELL - front(USB, 6)) ^ prism(rect(-99, -99, 99, 99), *z) for z in ((-1, 8), (8, 99))]],
                         ids=["through a shell", "a pocket 1 mm deep", "across the seam of two halves"])
def test_a_port_is_read_as_drawn(form):
    got = po.read_openings(form)
    assert [(o.face, o.kind, o.sure) for o in got] == [("-y", "opening", True)]
    o = got[0]
    assert np.allclose(o.centre, [6, -25, 8], atol=0.02)
    assert away(np.array(o.outline) + [6, 8], USB.exterior.coords) < 0.01


def test_a_step_file_reads_like_a_mesh(tmp_path):
    pytest.importorskip("OCP")
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), gp_Pnt(30, 20, 10)).Shape()
    w = STEPControl_Writer()
    w.Transfer(BRepAlgoAPI_Cut(box, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(12, 9, 7), gp_Dir(0, 0, 1)), 2.5, 5).Shape()).Shape(),
               STEPControl_StepModelType.STEPControl_AsIs)
    w.Write(str(tmp_path / "f.step"))
    o, = po.read_openings(str(tmp_path / "f.step"))
    assert o.face == "+z" and o.sure and np.allclose(o.centre, [12, 9, 10], atol=0.02) and o.depth == pytest.approx(3, abs=0.02)
    assert np.allclose(np.linalg.norm(np.array(o.outline), axis=1), 2.5, atol=0.02)


def test_a_chamfered_port_gives_its_throat_and_a_stepped_one_both():
    lead = [np.column_stack([np.array(q)[:, 0], np.full(len(q), y), np.array(q)[:, 1]])
            for q, y in ((USB.buffer(0.8).exterior.coords, -25.01), (USB.exterior.coords, -24.2))]
    from loadpath.shapes import manifold_from_trimesh
    o, = po.read_openings(SHELL - front(USB, 6) - manifold_from_trimesh(trimesh.convex.convex_hull(np.vstack(lead))))
    assert away(np.array(o.outline) + [6, 8], USB.exterior.coords) < 0.01 and np.ptp(np.array(o.rim), axis=0)[1] > np.ptp(np.array(o.outline), axis=0)[1] + 1
    room = rect(6 - 6.4, 8 - 3.5, 6 + 6.4, 8 + 3.5)
    got = {o.kind: o for o in po.read_openings(BODY - front(room, 2.0) - front(USB, 4.0))}
    assert set(got) == {"opening", "recess"} and got["opening"].within == got["recess"].id
    assert np.allclose(got["recess"].size, [12.8, 7.0], atol=0.01) and got["recess"].depth == pytest.approx(2.0, abs=0.05)
    assert away(np.array(got["opening"].outline) + [6, 8], USB.exterior.coords) < 0.01


def star():
    a = np.arange(10) * np.pi / 5
    r = np.where(np.arange(10) % 2, 9.0, 3.2)
    return Polygon(np.column_stack([r * np.cos(a), r * np.sin(a)]))


@pytest.mark.parametrize("form", [BODY, SHELL, trimesh.creation.icosphere(4, 20),
                                  BODY - (prism(rect(-40, -40, 40, 40), 8, 9) - prism(rect(-29, -19, 29, 19).buffer(5), 8, 9))],
                         ids=["box", "closed shell", "ball", "a parting groove"])
def test_a_form_with_no_port_has_none(form):
    assert po.read_openings(form) == []


@pytest.mark.parametrize("form", [
    SHELL ^ prism(rect(-99, -99, 99, 99), -1, 10), BODY - prism(star(), 14.8, 20), BODY - prism(Point(0, 0).buffer(8), 15.4, 20),
    BODY - (prism(Point(0, 0).buffer(12), 14.6, 20) - prism(Point(0, 0).buffer(11), 14.6, 20)),
    BODY - prism(rect(-10, -0.3, 10, 0.3), 14, 20), trimesh.creation.torus(20, 5)],
    ids=["a half's open side", "a logo", "a label's recess", "a ring groove", "a slit", "a ring's eye"])
def test_what_may_be_no_port_is_not_sure_and_says_why(form):
    got = po.read_openings(form)
    assert got and all(not o.sure and o.why for o in got)


@pytest.mark.parametrize("box,deep,slot", [((-33.8, -23.8, 33.8, 15), 1.2, None), ((-20, -12, 20, 12), 2.0, (-1.5, 0, 1.5, 40))],
                         ids=["corners that cut the rounded edge", "a ribbon's slot to the edge"])
def test_a_wide_shallow_window_with_a_gap_in_its_rim_is_read(box, deep, slot):
    body = BODY - prism(rect(*box), 16 - deep, 20)
    o, = po.read_openings(body - prism(rect(*slot), 16 - deep, 20) if slot else body)
    assert (o.face, o.kind, o.sure) == ("+z", "opening", True) and "gap" in o.why
    assert np.allclose([o.centre[0] - o.size[0] / 2, o.centre[1] - o.size[1] / 2, o.centre[0] + o.size[0] / 2, o.centre[1] + o.size[1] / 2], box, atol=0.05)
    assert o.depth == pytest.approx(deep, abs=0.05)


@pytest.mark.parametrize("cut", [prism(rect(-8, -40, 8, 40), 14, 20), prism(rect(-40, -40, 0, 40), 14, 20), prism(rect(-20, -12, 20, 40), 14, 20)],
                         ids=["a channel open at both ends", "a step", "a bay open at one side"])
def test_a_cut_with_a_wide_way_out_is_no_window(cut):
    assert po.read_openings(BODY - cut) == []


def test_letters_are_one_entry_and_a_grille_is_a_group():
    dots = [prism(rect(x, y, x + 1.5, y + 9), 12, 20) for x in range(-20, -4, 3) for y in (0,)]
    marks = [prism(rect(x, -8, x + 1.0 + 0.25 * i, -4), 15.2, 20) for i, x in enumerate(range(0, 21, 3))]
    form = BODY
    for c in dots + marks:
        form = form - c
    got = po.read_openings(form)
    assert [o.kind for o in got].count("grille") == 6 and len({o.group for o in got if o.group}) == 1
    assert [(o.kind, o.sure) for o in got if o.group is None] == [("lettering", False)]


def test_a_port_in_a_slanted_wall_is_found_but_unsure():
    o, = po.read_openings((SHELL - front(USB, 6)).rotate((20, 0, 0)))
    assert o.face == "-y" and not o.sure and o.lean == pytest.approx(20, abs=1)


# ---- the match
def board(turn=np.eye(3), move=(0, 0, 0), lamp=True):
    """A board lying in SHELL with a USB-C 0.4 mm behind the front and a lamp under the top, turned and moved as a part's own frame may be."""
    solid = trimesh.creation.box(bounds=[[-15, -22, 5], [20, 10, 6.4]])
    ms = [("usb", "-y", [6, -24.6, 8], po.outline("usb-c")[0], "usb-c", "plug")] + \
        [("lamp", "+z", [-10, 5, 12], np.array(Point(0, 0).buffer(1.5).exterior.coords)[:-1].tolist(), None, "look")] * lamp
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = turn, move
    out = []
    for i, face, c, q, kind, use in ms:
        f, c, q = po._turned(Mouth(i, face, c, q), np.asarray(turn, float))
        out.append(Mouth(i, f, (c + move).tolist(), q.tolist(), kind, use, Figure("section", "cad")))
    return Part("board", "board", "dev-board", solid=solid.apply_transform(T), mouths=out)


HOLED = SHELL - front(USB, 6) - prism(Point(-10, 5).buffer(2), 12, 20)


@pytest.mark.parametrize("n", [0, 5, 17])
def test_a_boards_mouths_find_their_holes_however_it_is_drawn(n):
    r = po.match([board(po._turns()[n], (3, -40, 7))], HOLED)
    assert {m["mouth"]: (m["opening"].face, m["sure"]) for m in r["matched"]} == {"usb": ("-y", True), "lamp": ("+z", True)}
    assert not r["proposed"] and not r["idle"]
    at = np.array(r["places"]["board"]["turn"]) @ board(po._turns()[n], (3, -40, 7)).mouths[0].centre + r["places"]["board"]["move"]
    assert np.allclose(at[[0, 2]], [6, 8], atol=0.6)


def test_a_mouth_with_no_hole_is_proposed_where_its_board_puts_it():
    r = po.match([board()], SHELL - front(USB, 6))
    assert [m["mouth"] for m in r["matched"]] == ["usb"]
    p, = r["proposed"]
    assert p["mouth"] == "lamp" and len(p["faces"]) == 1 and p["faces"][0]["face"] == "+z"
    assert np.allclose(p["faces"][0]["centre"], [-10, 5, 16], atol=1.0)


def test_on_a_form_with_no_holes_everything_is_proposed_and_nothing_placed():
    r = po.match([board()], SHELL)
    assert not r["matched"] and not r["places"] and {p["mouth"] for p in r["proposed"]} == {"usb", "lamp"}
    usb = next(p for p in r["proposed"] if p["mouth"] == "usb")
    assert {f["face"] for f in usb["faces"]} == set(po.FACES) and usb["plugRoom"]


def test_a_hole_nothing_shows_in_is_idle_and_the_wrong_hole_is_not_taken():
    r = po.match([board(lamp=False)], SHELL - prism(Point(0, 0).buffer(2), 12, 20))
    assert not r["matched"] and [o.face for o in r["idle"]] == ["+z"]


def test_two_holes_that_fit_as_well_are_not_a_choice():
    far = Polygon(np.array(USB.exterior.coords) - [18, 0])
    r = po.match([board(lamp=False)], SHELL - front(USB, 6) - front(far, 6))
    assert [m["sure"] for m in r["matched"]] == [False] and "as well" in r["matched"][0]["why"] and "board" not in r["places"]
    r = po.match([board()], HOLED - front(far, 6))                            # its lamp settles it
    usb = next(m for m in r["matched"] if m["mouth"] == "usb")
    assert usb["sure"] and usb["opening"].centre[0] == pytest.approx(6, abs=0.05) and len(r["idle"]) == 1


def test_a_mouth_is_taken_off_a_parts_own_shape():
    shell = trimesh.creation.extrude_polygon(Polygon(po.outline("usb-c")[0]).difference(Polygon(po.outline("usb-c", -0.3)[0])), 7.0)
    m = po.mouth_from(shell, "+z", connector="usb-c", at=(0, 0, 7.0))
    assert m.centre[2] == pytest.approx(7.0) and away(m.outline, po.outline("usb-c")[0]) < 0.01


def test_two_loose_fits_do_not_place_a_board_whose_sockets_have_no_hole():
    b = board()
    b.mouths += [Mouth(f"usb {i}", "-y", [x, -24.6, 8], po.outline("usb-c")[0], "usb-c") for i, x in enumerate((-10, 20))]
    r = po.match([b], SHELL - prism(Point(0, 0).buffer(2), 12, 20))
    assert not any(m["sure"] for m in r["matched"]) and not r["places"]


def named(*at, kind="light", size=(1.6, 0.8), use="look"):
    """Lights told by their names in a board's file alone, lying on the board's top face."""
    u, v = size[0] / 2, size[1] / 2
    return [Mouth(f"{kind} {i}", "+z", [x, y, 7.0], [[-u, -v], [u, -v], [u, v], [-u, v]], use=use, source=Figure(kind, "code", "its name in a file")) for i, (x, y) in enumerate(at)]


def test_a_light_known_by_its_name_is_taken_for_the_hole_over_it_and_the_rest_are_not_asked_about():
    b = board(lamp=False)
    b.mouths += named((-10, 5), (0, 0), (12, -4), (3, 5))
    r = po.match([b], HOLED)
    assert {m["mouth"]: m["sure"] for m in r["matched"]} == {"usb": True, "light 0": True}
    assert not r["proposed"] and not r["idle"] and {m["mouth"] for m in r["inside"]} == {"light 1", "light 2", "light 3"}


def test_lights_known_by_their_names_place_no_board():
    b = board(lamp=False)
    b.mouths += named((-10, 5), (0, 0), (12, -4), (3, 5))
    r = po.match([b], HOLED - front(Polygon(np.array(USB.exterior.coords) - [18, 0]), 6))      # two holes the socket fits as well in: a light does not choose
    assert not any(m["sure"] for m in r["matched"]) and not r["places"]
    for lit in (named((-10, 5), (0, 0)), named((-10, 5))):                                   # a light over a hole somewhere, and no socket to say where the board is
        b.mouths = lit
        r = po.match([b], SHELL - prism(Point(-10, 5).buffer(2), 12, 20) - prism(Point(0, 0).buffer(2), 12, 20))
        assert not r["matched"] and not r["proposed"] and not r["places"] and len(r["idle"]) == 2 and len(r["inside"]) == len(lit)


def test_an_eyes_hole_is_told_by_its_middle_not_its_size():
    b = board(lamp=False)
    b.mouths += named((-10, 5), kind="eye")
    form = SHELL - front(USB, 6) - prism(Point(-10, 5).buffer(5.5), 12, 20)
    assert {m["mouth"]: m["sure"] for m in po.match([b], form)["matched"]} == {"usb": True, "eye 0": True}
    b.mouths[1:] = named((-7, 5), kind="eye")
    r = po.match([b], form)
    assert [m["mouth"] for m in r["matched"]] == ["usb"] and len(r["idle"]) == 1


def disc(d):
    return np.array(Point(0, 0).buffer(d / 2).exterior.coords)[:-1].tolist()


def grille(x, y, across, pitch=3.0, d=2.0):
    """Cutters for a round field of holes through the top."""
    n = int(across / pitch) + 1
    at = [(i * pitch, j * pitch) for i in range(-n, n + 1) for j in range(-n, n + 1) if np.hypot(i, j) * pitch <= (across - d) / 2]
    return [prism(Point(x + u, y + v).buffer(d / 2), 12, 20) for u, v in at]


def test_a_fan_blows_through_its_grille_and_a_speaker_keeps_its_own():
    fan = Part("fan", "fan", "fan", solid=trimesh.creation.box((30, 30, 10)).apply_translation((0, 0, 5)), mouths=[Mouth("air", "+z", [0, 0, 10], disc(28), use="air")])
    cone = Part("speaker", "speaker", "speaker", solid=trimesh.creation.cylinder(radius=7, height=4).apply_translation((0, 0, 2)), mouths=[Mouth("cone", "+z", [0, 0, 4], disc(14), use="sound")])
    form = SHELL
    for c in grille(-14, 0, 29) + grille(18, 0, 14, 2.4, 1.6):
        form = form - c
    r = po.match([fan, cone], form)
    assert {m["part"]: round(m["opening"].centre[0]) for m in r["matched"]} == {"fan": -14, "speaker": 18} and not r["idle"] and not r["proposed"]
    small = SHELL                                                                      # a few air holes are not where a fan that size blows
    for c in grille(18, 0, 14, 2.4, 1.6):
        small = small - c
    r = po.match([fan], small)
    assert not r["matched"] and [o.kind for o in r["idle"]] == ["grille"]
    plug = Part("usb", "usb", "connector", mouths=[Mouth("usb", "+z", [0, 0, 0], po.outline("usb-c")[0], "usb-c")])
    assert not po.match([plug], small)["matched"]
