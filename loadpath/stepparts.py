"""
The parts a STEP file holds.

A STEP file says itself which bodies belong together: every body sits in a
product, and an assembly places products. The rule here follows it. Bodies of
one product are one part (a stand drawn as plates, spacer and pads is one
piece to its designer), different products are different parts (a case, its
back plate, the screw between them), and a product placed many times is one
part with a count. Nothing is inferred from which bodies happen to touch:
a screw touches the plate it holds.

A file whose products do not hold that intent (a print exported as three
products) is read by naming the parts to take together, and one that puts
several made pieces in a single product (a mouse's shells and buttons) by
naming the body: "product/2" is the product's second solid.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["StepPart", "parts_in", "solids_of", "choose", "AssemblyError"]


class AssemblyError(ValueError):
    """The file holds several parts and none was chosen (`parts` lists them)."""

    def __init__(self, message, parts):
        super().__init__(message)
        self.parts = parts


@dataclass
class StepPart:
    name: str
    shape: object            # where the file first places it
    count: int = 1           # how many times the file places it
    others: tuple = ()       # the further placements

    def size(self):
        """Bounding box sides, mm."""
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        b = Bnd_Box()
        BRepBndLib.AddOptimal_s(self.shape, b, False, False)
        if b.IsVoid():
            return [0.0, 0.0, 0.0]
        lo, hi = b.CornerMin(), b.CornerMax()
        return [round(hi.X() - lo.X(), 1), round(hi.Y() - lo.Y(), 1), round(hi.Z() - lo.Z(), 1)]


def _labels():
    try:
        from OCP.TDF import TDF_LabelSequence as Seq
    except ImportError:                  # cadquery-ocp 8 moved the collections
        from OCP.OCP.collections import Sequence_TDF_Label as Seq
    return Seq()


def _has(shape, kind):
    from OCP.TopExp import TopExp_Explorer
    return TopExp_Explorer(shape, kind).More()


def solids_of(shape):
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    ex, out = TopExp_Explorer(shape, TopAbs_SOLID), []
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def parts_in(path) -> list[StepPart]:
    """Every part of a STEP file, in file order, each where the file puts it
    (mm). Products with no surface (sketches, axes) are left out, and so are
    loose surfaces beside solids: they hold no material."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label, TDF_Tool
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

    doc = TDocStd_Document(TCollection_ExtendedString("step"))
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    for skip in ("SetColorMode", "SetLayerMode", "SetPropsMode"):
        getattr(r, skip)(False)
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"could not read STEP file {path}")
    if not r.Transfer(doc):
        raise ValueError(f"{path}: the STEP file holds no shapes")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name_of(label):
        n = TDataStd_Name()
        return n.Get().ToExtString().strip() if label.FindAttribute(TDataStd_Name.GetID_s(), n) else ""

    found, order = {}, []

    def walk(label, loc, name):
        ref = TDF_Label()
        if XCAFDoc_ShapeTool.IsReference_s(label) and XCAFDoc_ShapeTool.GetReferredShape_s(label, ref):
            walk(ref, loc.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(label)), name_of(label))
            return
        name = name_of(label) or name
        if XCAFDoc_ShapeTool.IsAssembly_s(label):
            kids = _labels()
            XCAFDoc_ShapeTool.GetComponents_s(label, kids, False)
            for i in range(1, kids.Length() + 1):
                walk(kids.Value(i), loc, name)
            return
        shape = XCAFDoc_ShapeTool.GetShape_s(label)
        if shape is None or shape.IsNull() or not _has(shape, TopAbs_FACE):
            return
        entry = TCollection_AsciiString()
        TDF_Tool.Entry_s(label, entry)
        key = entry.ToCString()
        if key not in found:
            found[key] = [name or f"part-{len(order) + 1}", []]
            order.append(key)
        found[key][1].append(shape.Moved(loc))

    free = _labels()
    tool.GetFreeShapes(free)
    for i in range(1, free.Length() + 1):
        walk(free.Value(i), TopLoc_Location(), "")
    solid = [k for k in order if _has(found[k][1][0], TopAbs_SOLID)]
    out, seen = [], {}
    for k in solid or order:
        name, placed = found[k]
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:                      # two products may share a name
            name = f"{name}#{seen[name]}"
        out.append(StepPart(name, placed[0], len(placed), tuple(placed[1:])))
    if not out:
        raise ValueError(f"{path}: the STEP file has no surfaces to mesh")
    return out


def choose(parts, part=None, where="the file"):
    """The parts to read as one piece: all of them for "all", the named ones
    for a name or a list of names, the only one when there is one. Several
    with none named is an AssemblyError that lists them."""
    if part == "all" or (part is None and len(parts) == 1):
        return list(parts)
    if part is None:
        rows = sorted(((p, p.size()) for p in parts), key=lambda q: -q[1][0] * q[1][1] * q[1][2])
        shown = "; ".join(f"{p.name!r}{f' x{p.count}' if p.count > 1 else ''} {'x'.join(f'{s:g}' for s in d)} mm"
                          for p, d in rows[:12])
        more = f"; and {len(rows) - 12} smaller" if len(rows) > 12 else ""
        raise AssemblyError(
            f"{where} is an assembly of {len(parts)} parts and a study is about one: name it "
            f"(--part NAME, MCP product; several names are parts made as one piece, 'all' is every one). Largest first: {shown}{more}",
            [{"name": p.name, "count": p.count, "size": d} for p, d in rows])
    names = [part] if isinstance(part, str) else list(part)
    by = {p.name: p for p in parts}
    for n in names:
        whole, _, k = n.rpartition("/")
        if n not in by and whole in by and k.isdigit():
            bodies = solids_of(by[whole].shape)
            if not 1 <= int(k) <= len(bodies):
                raise ValueError(f"{whole!r} in {where} has {len(bodies)} bodies: there is no {n!r}")
            by[n] = StepPart(n, bodies[int(k) - 1])
    missing = [n for n in names if n not in by]
    if missing:
        raise ValueError(f"no part {', '.join(map(repr, missing))} in {where}; it has "
                         f"{', '.join(repr(p.name) for p in parts[:30])}")
    return [by[n] for n in names]
