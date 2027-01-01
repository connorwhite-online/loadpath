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


@pytest.mark.parametrize("name, kind", [("MS-12D16G5", "slide"), ("MSK12C02", "slide"), ("SW_SPDT_PCM12SMTR", "slide"), ("FH12 slider", None), ("LED_0603_1608Metric", "light"), ("SK6812MINI-E", "light"),
                                        ("LED_Driver_TPS61169", None), ("LED_CONN", None), ("controlled impedance", None), ("RotaryEncoder_Alps_EC11E-Switch_Vertical_H20mm", "knob"), ("AS5600_encoder", None),
                                        ("SW_DIP_SPSTx04", None), ("SolderJumper-2_Switch", None), ("USB switching regulator", None), ("SKRPACE010", "switch"), ("SW4-SMD-2.8-2.6X1.6", "switch"),
                                        ("DM3AT-SF-PEJM5", "microsd"), ("TF_PUSH", "microsd"), ("TFT_1.54_240x240", "screen"), ("FPC_TFT_12P", None), ("EKMC1603111", "eye"), ("chips", None)])
def test_what_a_name_says_a_thing_is(name, kind):
    got = boardstep._kind(name)
    assert (got and got[0]) == kind


def test_lights_screens_slides_and_card_slots_of_a_step_board(tmp_path):
    """Two lights 0.4 mm apart stay two; the slide at the edge works along the board; the screen's ribbon connector and the slot in the middle of the board show nowhere."""
    parts = [_solid(0, 0, 0, 60, 40, 1.6, "PCB"), _solid(10, 10, 1.6, 12, 12, 2.6, "WS2812B-2020"), _solid(12.4, 10, 1.6, 14.4, 12, 2.6, "WS2812B-2020"),
             _solid(20, -0.5, 1.6, 27, 3, 3.1, "MS-12D16G5"), _solid(22, -2, 2, 24, -0.5, 2.8, "MS-12D16G5"),
             _solid(28, 12, 1.6, 56, 38, 4.0, "TFT_1.3in"), _solid(30, 5, 1.6, 42, 9, 2.8, "TFT_1.3in"),
             _solid(-0.5, 20, 1.6, 14, 34, 3.4, "DM3AT-SF-PEJM5"), _solid(40, 18, -2.0, 52, 30, 0, "TF_PUSH")]
    _write(parts, tmp_path / "b.step")
    ms = {m.id: m for m in boardstep.read_board_step(tmp_path / "b.step").mouths}
    assert {k: (m.face, m.use, m.source.kind) for k, m in ms.items()} == {
        "light": ("+z", "look", "code"), "light-2": ("+z", "look", "code"), "slide": ("-y", "press", "code"), "screen": ("+z", "look", "cad"), "microsd": ("-x", "plug", "code")}
    assert np.allclose(ms["slide"].centre, [23, -2, 2.4], atol=0.02) and np.allclose(np.ptp(ms["slide"].outline, 0), [2, 0.8], atol=0.02)          # its lever, not its body
    assert np.allclose(np.ptp(ms["screen"].outline, 0), [28, 26], atol=0.02) and np.allclose(ms["screen"].centre, [42, 25, 4.0], atol=0.02)


def test_what_a_kicad_board_has_to_press_and_to_see(tmp_path):
    """Each thing by its footprint's name: where it stands, how high, and whether it works off the board's face or along it. y points down in the file."""
    def fp(name, ref, at, box, value="", back=False, pads="", extra=""):
        side = "B" if back else "F"
        return (f'(footprint "{name}" (layer "{side}.Cu") (at {at}) (property "Reference" "{ref}") (property "Value" "{value}") {extra} '
                f'(fp_rect (start {box[0]} {box[1]}) (end {box[2]} {box[3]}) (layer "{side}.Fab")) {pads})')
    slot = " ".join(f'(pad "{i + 1}" smd rect (at {i - 3.5:g} -6) (size 0.6 1.2) (layers "F.Cu"))' for i in range(8)) + ' (pad "S" smd rect (at -6 5) (size 1 1) (layers "F.Cu"))'
    rows = [fp("LED_SMD:LED_0603_1608Metric", "D1", "-10 0", (-0.8, -0.4, 0.8, 0.4), "RED"), fp("x:SK6812MINI", "D2", "-10 5", (-1.75, -1.75, 1.75, 1.75), back=True),
            fp("Diode_SMD:D_SOD-123", "D3", "-5 0", (-1.4, -0.9, 1.4, 0.9)), fp("Package_TO_SOT_SMD:SOT-23-6", "U1", "-5 5", (-0.8, -1.5, 0.8, 1.5), "LED_Driver"),
            fp("Button_Switch_SMD:SW_SPST_PTS810", "SW1", "0 0", (-2, -1.6, 2, 1.6)), fp("x:MSK-12C02", "SW2", "0 9.5", (-3.3, -1.4, 3.3, 1.4)),
            fp("Button_Switch_SMD:SW_DIP_SPSTx02", "SW3", "6 0", (-2, -2, 2, 2)), fp("x:DM3AT-SF", "U2", "-14.5 -2", (-7, -7.5, 7, 7.5), pads=slot, extra='(property "Height" "1.8")'),
            fp("x:DM3AT-SF", "J9", "27 2 90", (-7, -7.5, 7, 7.5), pads=slot), fp("Display:TFT_1.3in", "DS1", "12 -2", (-3, -3, 3, 3)), fp("Display:TFT_1.3in", "DS2", "10 0", (-6, -5, 6, 5))]
    (tmp_path / "b.kicad_pcb").write_text('(kicad_pcb (general (thickness 1.6)) (gr_rect (start -20 -10) (end 35 10) (layer "Edge.Cuts"))\n' + "\n".join(rows) + ")")
    from loadpath.kicad import read_board
    b = read_board(tmp_path / "b.kicad_pcb")
    ms = {m.id: m for m in boardstep.kicad_mouths(b)}
    assert {k: (m.face, m.source.value) for k, m in ms.items()} == {
        "D1": ("+z", "light"), "D2": ("-z", "light"), "SW1": ("+z", "switch"), "SW2": ("-y", "slide"), "U2": ("-x", "microsd"), "J9": ("+x", "microsd"), "DS2": ("+z", "screen")}
    parts = {p["ref"]: p for p in b["parts"]}
    for r, m in ms.items():
        k, far = "xyz".index(m.face[1]), m.face[0] == "+"
        lo, hi = (np.array([*f(parts[r]["plan"], axis=0), z]) for f, z in zip((np.min, np.max), parts[r]["z"]))
        assert np.allclose(np.delete(m.centre, k), np.delete((lo + hi) / 2, k), atol=1e-3) and m.centre[k] == pytest.approx((hi if far else lo)[k])          # the part's own front, in the board's frame
        assert np.allclose(np.ptp(m.outline, axis=0), np.delete(hi - lo, k), atol=1e-3)
        assert ("taken to stand" in m.source.ref) == (parts[r]["heightFrom"] == "assumed")
    assert ms["U2"].connector == "microsd" and ms["U2"].use == "reach" and ms["SW1"].use == "press" and ms["D1"].use == "look"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
