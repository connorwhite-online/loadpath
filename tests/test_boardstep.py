# ci-group: study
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
