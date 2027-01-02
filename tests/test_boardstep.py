# ci-group: step
"""A made-up assembled board as a STEP file: one closed body comes out, its named USB-C and side button become mouths where they stand, a
plug into another board and a socket in the middle do not, and a chip drawn above the copper is not left floating."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("OCP")
from loadpath import boardstep  # noqa: E402


def _solid(x0, y0, z0, x1, y1, z1, label, r=0.0):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    s = BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Solid()
    if r:                                                    # its edges along x
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        f, ex = BRepFilletAPI_MakeFillet(s), TopExp_Explorer(s, TopAbs_EDGE)
        done = set()
        while ex.More():
            e = TopoDS.Edge(ex.Current())
            d = BRepAdaptor_Curve(e).Line().Direction()
            if abs(d.X()) > 0.9 and hash(e) not in done:
                done.add(hash(e))
                f.Add(r, e)
            ex.Next()
        s = f.Shape()
    return label, s


def _write(parts, path):
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    doc = TDocStd_Document(TCollection_ExtendedString("board"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    for label, s in parts:
        TDataStd_Name.Set_s(tool.AddShape(s, False), TCollection_ExtendedString(label))
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    assert w.Transfer(doc) and int(w.Write(str(path))) == 1


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    parts = [_solid(0, 0, 0, 40, 25, 1.6, "PCB"),
             _solid(33.2, 8, 1.6, 40.5, 17, 4.8, "HRO USB-C v9", 1.2),           # over the +x edge
             _solid(12, -0.6, 1.6, 16, 2, 3.0, "EVQP7C01K"),                     # at the -y edge
             _solid(18, 11, 1.6, 23, 15, 3.0, "SW_PUSH"),                        # in the middle: pressed from above
             _solid(18, 4, 1.6, 23, 9, 4.0, "USB_C_receptacle_inner"),           # nothing outside reaches it
             _solid(0, 18, 1.6, 5, 24, 5.0, "USB_TYPE_MALE_31C"),
             _solid(5, 5, 1.8, 12, 12, 3.0, "QFN"),                              # drawn 0.2 mm above the board
             _solid(30, 3, 1.6, 31, 3.5, 2.1, "R_0402")]
    path = tmp_path_factory.mktemp("board") / "board.step"
    _write(parts, path)
    return path


def test_the_board_is_one_closed_body_of_its_true_size_and_says_what_it_left_out(step):
    p = boardstep.read_board_step(step)
    assert p.solid.body_count == 1 and p.solid.is_watertight
    assert np.allclose(p.value("size"), [40.5, 25.6, 5.0], atol=0.02) and p.figures["left out"].kind == "assumed"
    assert [round(v, 1) for v in p.solid.bounds[0]] == [0, -0.6, 0]


def test_named_ports_and_buttons_become_mouths_with_their_own_section(step):
    ms = {m.id: m for m in boardstep.read_board_step(step).mouths}
    assert set(ms) == {"usb-c", "switch", "switch-2"} and all(m.source.kind == "code" and m.source.ref for m in ms.values())
    usb = ms["usb-c"]
    assert usb.face == "+x" and usb.connector == "usb-c" and np.allclose(usb.centre, [40.5, 12.5, 3.2], atol=0.02)
    q = np.array(usb.outline)
    assert np.allclose(np.ptp(q, 0), [9, 3.2], atol=0.02) and len(q) > 12                                      # its rounded section, not its box
    side, top = sorted((ms["switch"], ms["switch-2"]), key=lambda m: m.face, reverse=True)
    assert {side.face, top.face} == {"-y", "+z"} and all(m.use == "press" for m in (side, top))


def test_a_line_with_another_kind_of_file_is_for_someone_else(step):
    assert boardstep.find(SimpleNamespace(name="x", file="x.stl")) is None and boardstep.find(SimpleNamespace(name="x", file=None)) is None
    p = boardstep.find(SimpleNamespace(name="Main board", file=step.name), base_dir=str(step.parent))
    assert p.name == "Main board" and p.placeable
    _write([_solid(0, 0, 0, 30, 20, 2, "GLASS")], step.parent / "glass.step")                                    # one body: the part itself
    p = boardstep.find(SimpleNamespace(name="Display", kind="display", file="glass.step"), base_dir=str(step.parent))
    assert p.kind == "display" and p.value("size") == [30, 20, 2] and p.mouths == []


@pytest.mark.parametrize("name, kind", [("USB_TYPE_MALE_31C_J10A", "usb-c"), ("USB-C plug", "usb-c"), ("AUDIO_3.5MM_JACK_MALE", "audio-3.5"), ("HRO USB-C v9", None),
                                        ("USB_C_FEMALE_16P", None), ("wall plug", None)])
def test_a_plug_is_told_by_its_name(name, kind):
    got = boardstep._plug_kind(name)
    assert (got and got[0]) == kind


def test_a_header_socket_is_told_by_its_holes():
    trimesh = pytest.importorskip("trimesh")
    m3 = pytest.importorskip("manifold3d")

    def block(pitch, n=(20, 2)):
        k = m3.Manifold.cube((pitch * n[0], pitch * n[1], 8.5)).translate((0, 0, -8.5))
        for i in range(n[0]):
            for j in range(n[1]):
                k = k - m3.Manifold.cube((0.7, 0.7, 6.0), True).translate((pitch * (i + 0.5), pitch * (j + 0.5), -6.5))
        q = k.to_mesh()
        return trimesh.Trimesh(q.vert_properties[:, :3], q.tri_verts)
    lo, hi = np.array([-10, -10, 0]), np.array([70, 40, 1.6])
    face, at, pins = boardstep._socket(block(2.54), 2, lo, hi)
    assert face == "-z" and at == pytest.approx([25.4, 2.54, -8.5]) and len(pins) == 40
    assert boardstep._socket(block(2.0), 2, lo, hi) is None                            # another pitch is another header
    assert boardstep._socket(trimesh.creation.box((50.8, 5.08, 8.5)), 2, lo, hi) is None


def _drilled(s, *holes):
    """A solid with round holes along z: (x, y, radius)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    for x, y, r in holes:
        s = BRepAlgoAPI_Cut(s, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, -50), gp_Dir(0, 0, 1)), r, 100).Shape()).Shape()
    return s


@pytest.mark.parametrize("z", [0.0, 7.5])
def test_empty_screw_holes_and_soldered_nuts_are_read_off_the_file(tmp_path, z):
    pcb = _drilled(_solid(0, 0, z, 40, 25, z + 1.6, "")[1], (4, 4, 1.35), (36, 21, 1.35), (20, 12, 1.6), (30, 6, 0.5))
    nut = _drilled(_solid(2, 17, z + 1.6, 6, 21, z + 4.1, "")[1], (4, 19, 1.05))
    _write([("PCB", pcb), ("SMD_Nut_M2 v2", nut), _solid(18, 10, z - 1.0, 22, 14, z + 5.0, "ENCODER_PEG"), _solid(10, 18, z + 1.6, 16, 23, z + 3, "QFN")], tmp_path / "b.step")
    p = boardstep.read_board_step(tmp_path / "b.step")
    free, taken = ([h for h in p.value("holes") if ("why" in h) == w] for w in (False, True))
    assert [(h["at"], h["drill"]) for h in free] == [([4.0, 4.0], 2.7), ([36.0, 21.0], 2.7)]           # a via is no screw's
    assert [h["at"] for h in taken] == [[20.0, 12.0]] and "ENCODER_PEG" in taken[0]["why"]
    assert [(n["at"], n["screw"], n["face"]) for n in p.value("nuts")] == [([4.0, 19.0], "M2", "+z")]
    assert p.value("thickness") == 1.6 and "mount" not in p.component                                     # what an empty hole is for a STEP does not say
    assert abs(p.solid.bounds[0][2] + 1.0) < 0.02                                                        # the underside at z = 0, where a brief's holes are
    from loadpath import devboards
    line = lambda n, text, role, **k: SimpleNamespace(n=n, name=text, text=text, role=role, quantity=2, **{"thread": None, **k})
    own, k = line(1, "Main PCB", "place"), line(2, "M2.5x6 screws for the board", "fastener", thread=[2.5, 6.0])
    got = devboards.screws_for(p, [own, k], own)
    assert got["how"] == "given" and [h["at"] for h in got["mount"]["holes"]] == [[4.0, 4.0], [36.0, 21.0]] and got["mount"]["threadLength"] == 4.4
    assert devboards.screws_for(p, [own], own)["mount"] is None
