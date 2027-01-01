"""Makers' own KiCad boards through `kicad.py`, against the makers' own 3D models: `python -m loadpath.evals.boards OUT [ID ...]`.

Each product is openly licensed and its maker published both the `.kicad_pcb` and a STEP of the populated board (pinned in `truth/manifest.json`, never committed).
`kicad.read_board` gets the board file alone: no 3D model of a part is on the box, which is what an agent handed only a `.kicad_pcb` has. The STEP is the answer.
Issue #264.

What is measured, per board, in millimetres:

- **outline**: the Hausdorff distance between the board file's outline and the edge of the STEP's laminate, both centred on their own bounding boxes; the same for
  each cut-out; cut-outs and holes the STEP has and the reading does not; the thickness.
- **holes**: each mounting hole against the nearest round hole of the STEP's laminate, and how many of the maker's mounting holes were missed (`holes` below).
- **heights**: each STEP body is matched to one footprint by place, side and model name (a KiCad export names a body by its model), and the height the reading gives
  is compared with how far the body stands off its face. SHORT is counted apart from tall: a case closed on a part that stands higher than it was told cannot close.
  `guessed` are those at `defaultHeight`, which the reading asks to be given; a short one it did not ask about is `silent`. A short reading under `TOL` (0.1 mm, half of what the box fits here leave) is not counted.
- **leads**: how far each body comes out of the far face, against the leads the reading stands there; `uncut` are those the maker's model leaves longer than
  IPC-A-610 lets a soldered lead stand (2.5 mm), which the builder trims, so they are listed and not counted as short.
- **plan**: how far the STEP body stands outside the outline the reading stands up for it; an IC's leads reach up to 1 mm past the body its footprint draws,
  so what is counted is over 1 mm.
- **connectors**: the kind, the way out and the mouth. The kind and the way out are read by hand from the maker's own documents and model (`connectors` below, each with
  its reason); the mouth is then the STEP body's own furthest point that way, at the middle of its height (for one that opens upwards, its top).
- **heat**: the parts the maker's schematic and parts list say turn power into heat (`heat` below), whether the reading names each as one to ask about, and which have watts.

A body matched to nothing and a footprint matched to nothing are listed, never dropped. What the STEP cannot answer is `unmeasured`.
The hand-read answers were read on 2026-12-31 from the files pinned beside them. Three boards, no more: a table of how `kicad.py` does on them, not on every board.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

TOL = 0.1

BOARDS = {
    "multisensor": {
        "name": "ESPHome indoor multi-sensor (Mike Lawrence)", "pcb": "esphome-multisensor-kicad", "step": "esphome-multisensor-board",
        "holes": 4,                                      # MH1 to MH4, M2: the speaker box's screws
        "connectors": {
            "J1": {"type": None, "out": "+z", "why": "JST GH top entry, the air sensor's cable"},
            "J2": {"type": "usb-c", "out": "-y", "why": "the case's slot is at that edge"},
            "J3": {"type": None, "out": "-z", "why": "a radar board plugs on from the front"},
            "J4": {"type": None, "out": "-z", "why": "a radar board plugs on from the front"},
            "J5": {"type": None, "out": "-z", "why": "2-pin header, the speaker's lead"},
            "J6": {"type": None, "out": "-z", "why": "a radar board plugs on from the front"}},
        "heat": {"U2": "buck converter", "U5": "buck converter", "U4": "linear regulator", "U3": "class D amplifier", "U6": "Wi-Fi module"}},
    "silkscreen": {
        "name": "Silkscreen e-paper reader mainboard, Rev 1.04 (idc LLC)", "pcb": "silkscreen-reader-kicad", "step": "silkscreen-reader-board",
        "holes": 6,                                      # H1 to H6, M2 (its docs/HARDWARE.md, Enclosure dimensions)
        "connectors": {
            "J1": {"type": "usb-c", "out": "+x", "why": "HARDWARE.md: mating face at the right edge"},
            "J2": {"type": None, "out": "-y", "why": "display tail's socket: its slot in the model, toward the tail's slot in the board"},
            "J3": {"type": None, "out": "-y", "why": "front light's tail: its slot in the model"},
            "J4": {"type": None, "out": "-y", "why": "touch tail: its slot in the model"},
            "J5": {"type": None, "out": "-x", "why": "HARDWARE.md: opens toward -x into the battery bay"},
            "J6": {"type": None, "out": "+y", "why": "HARDWARE.md: aperture in the top wall"},
            "J7": {"type": "microsd", "out": "+y", "mouth": [-11.19, 23.3, None], "why": "HARDWARE.md: slot centred x 63.05, mouth at y 69.3; no body in the STEP"}},
        "heat": {"U3": "linear regulator", "U11": "battery charger", "U10": "LED boost", "U4": "Wi-Fi module"}},
    "watchy": {
        "name": "Watchy v1.0 e-paper watch (SQFMI)", "pcb": "watchy-kicad", "step": "watchy-board",
        "holes": 0,                                      # held by the case and the strap
        "connectors": {
            "J1": {"type": None, "out": "-y", "why": "display tail's socket: its slot in the model"},
            "J2": {"type": "usb-micro-b", "out": "+x", "why": "its mouth in the model"},
            "J3": {"type": None, "out": "-x", "why": "the battery lead's Molex 53261: its mouth in the model, toward the middle of the board"}},
        "heat": {"U2": "linear regulator", "U5": "battery charger", "U1": "Wi-Fi chip"}},
}


def instances(path: str, tol: float = 0.05) -> list:
    """Every component of the STEP's top assembly as {name, mesh, leaves}, at its place, its own sub-parts together. (`interiors.named` gives the leaves of
    the tree, and an export has many components of one name, so which pin belongs to which header is lost.)"""
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.collections import Sequence_TDF_Label
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    def label(x):
        a = TDataStd_Name()
        return a.Get().ToExtString() if x.FindAttribute(TDataStd_Name.GetID_s(), a) else "?"

    doc, rd = TDocStd_Document(TCollection_ExtendedString("d")), STEPCAFControl_Reader()
    rd.SetNameMode(True)
    if int(rd.ReadFile(path)) != 1:
        raise ValueError(f"{path}: not a readable STEP file")
    rd.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def kids(x):
        s, out = Sequence_TDF_Label(), []
        tool.GetComponents_s(x, s)
        for i in range(1, s.Length() + 1):
            ref = TDF_Label()
            tool.GetReferredShape_s(s.Value(i), ref)
            out.append((ref, tool.GetLocation_s(s.Value(i)), label(s.Value(i))))
        return out

    free = Sequence_TDF_Label()
    tool.GetFreeShapes(free)
    tops = [(free.Value(i), TopLoc_Location(), "") for i in range(1, free.Length() + 1)]
    while len(tops) == 1 and tool.IsAssembly_s(tops[0][0]):             # down to the assembly that holds the components
        at = tops[0][1]
        tops = [(r, at.Multiplied(loc), n) for r, loc, n in kids(tops[0][0])]
    out = []
    for ref, at, own in tops:
        sh = tool.GetShape_s(ref).Moved(at)
        BRepMesh_IncrementalMesh(sh, tol, False, 0.3, True)
        V, F, ex = [], [], TopExp_Explorer(sh, TopAbs_FACE)
        while ex.More():
            f, loc = TopoDS.Face(ex.Current()), TopLoc_Location()
            t = BRep_Tool.Triangulation_s(f, loc)
            if t is not None:
                n, tr = len(V), loc.Transformation()
                V += [(q.X(), q.Y(), q.Z()) for q in (t.Node(k).Transformed(tr) for k in range(1, t.NbNodes() + 1))]
                step = -1 if f.Orientation() == TopAbs_REVERSED else 1
                F += [[n + k - 1 for k in t.Triangle(j).Get()][::step] for j in range(1, t.NbTriangles() + 1)]
            ex.Next()
        if F:
            out.append({"name": label(ref), "own": own, "mesh": trimesh.Trimesh(V, F), "leaves": len(kids(ref)) or 1})
    return out


def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path.replace("\\", "/")))[0].lower()


def footprints(pcb: str) -> list:
    """What the board file says of each footprint's models: {ref, models (the shown ones), fitted}. Parsed here, so the answer does not lean on what is measured."""
    from .. import kicad as K
    root = K.parse_sexpr(open(pcb, encoding="utf-8", errors="ignore").read())
    out = []
    for fp in K._all(root, "footprint") + K._all(root, "module"):
        attr = K._one(fp, "attr") or []
        at = K._one(fp, "at")
        out.append({"ref": str(K._props(fp).get("Reference", "?")), "at": (float(at[1]), float(at[2])), "fitted": "dnp" not in attr,
                    "models": [_stem(m[1]) for m in K._all(fp, "model") if not K._flag(m, "hide")]})
    return out


def answer(step: str, pcb: str, origin) -> dict:
    """The maker's STEP in the board's own frame: the laminate's outline and rings, the two faces parts are seated on, and each body with its footprint."""
    from scipy.optimize import linear_sum_assignment
    ins = instances(step)
    flat = [i for i in ins if 0.4 < np.ptp(i["mesh"].bounds[:, 2]) < 3.2]
    board = max(flat, key=lambda i: np.prod(np.ptp(i["mesh"].bounds[:, :2], axis=0)))
    lo, hi = board["mesh"].bounds
    mid = 0.5 * (lo + hi)
    cut, back = board["mesh"].section(plane_origin=mid, plane_normal=[0, 0, 1]).to_2D(to_2D=np.array(
        [[1, 0, 0, -mid[0]], [0, 1, 0, -mid[1]], [0, 0, 1, -mid[2]], [0, 0, 0, 1.0]]))
    poly = max(cut.polygons_full, key=lambda q: q.area)
    rest = [i for i in ins if i is not board]
    for i in rest:
        i["mesh"].apply_translation([-mid[0], -mid[1], 0])
        i["lo"], i["hi"] = i["mesh"].bounds
    # where parts are seated: an export stands them on the finished face (copper and mask), a little off the laminate it draws
    up = [i["lo"][2] for i in rest if abs(i["lo"][2] - hi[2]) < 0.15]
    dn = [i["hi"][2] for i in rest if abs(i["hi"][2] - lo[2]) < 0.15]
    faces = (float(np.median(dn)) if dn else float(lo[2]), float(np.median(up)) if up else float(hi[2]))
    want = [(k, f["ref"], m, np.array([f["at"][0] - origin[0], -(f["at"][1] - origin[1])]), f["fitted"])
            for k, f in enumerate(footprints(pcb)) for m in f["models"]]
    taken = {}
    for stem in {m for _, _, m, _, _ in want}:
        W = [w for w in want if w[2] == stem]
        G = [j for j, i in enumerate(rest) if _stem(i["name"] + ".x") == stem]
        if not G:
            continue
        # near its footprint; one not fitted only takes a body no other claims
        c = np.array([[np.linalg.norm(0.5 * (rest[j]["lo"] + rest[j]["hi"])[:2] - w[3]) + (0 if w[4] else 100) for j in G] for w in W])
        for a, b in zip(*linear_sum_assignment(c)):
            if c[a, b] < 40:
                taken.setdefault(W[a][1], []).append(rest[G[b]])
    held = {id(i) for v in taken.values() for i in v}
    return {"outline": np.asarray(poly.exterior.coords), "rings": [np.asarray(r.coords) for r in poly.interiors], "faces": faces,
            "laminate": float(hi[2] - lo[2]), "bodies": taken, "loose": [i["name"] for i in rest if id(i) not in held]}


def _along(p, step=0.1):
    p = np.asarray(p, float)
    p = p if np.allclose(p[0], p[-1]) else np.vstack([p, p[:1]])
    out = [a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step) + 1))[:, None] for a, b in zip(p[:-1], p[1:])]
    return np.vstack(out)


def hausdorff(a, b) -> float:
    from scipy.spatial import cKDTree
    a, b = _along(a), _along(b)
    return float(max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()))


def _centre(ring):
    from shapely.geometry import Polygon
    q = Polygon(ring)
    return np.array(q.centroid.coords[0]), q.area


def measure(board_id: str) -> dict:
    from .. import kicad
    from .interiors import source
    spec = BOARDS[board_id]
    pcb, step = source(spec["pcb"]), source(spec["step"])
    b = kicad.read_board(pcb, use_models=False)
    t = answer(step, pcb, b["origin"])
    fit = {f["ref"]: f["fitted"] for f in footprints(pcb)}
    r = {"id": board_id, "name": spec["name"], "outline": round(hausdorff(b["outline"], t["outline"]), 3),
         "thickness": {"read": b["thickness"], "from": b["thicknessFrom"], "laminate": round(t["laminate"], 3)}}

    # cut-outs and holes
    rings = [_centre(q) + (q,) for q in t["rings"]]
    used, cuts = set(), []
    for c in b["cutouts"]:
        at, _ = _centre(c)
        k = min(range(len(rings)), key=lambda j: np.linalg.norm(rings[j][0] - at), default=None)
        if k is None or np.linalg.norm(rings[k][0] - at) > 1.0:
            cuts.append(None)
        else:
            used.add(k)
            cuts.append(round(hausdorff(c, rings[k][2]), 3))
    holes = []
    for h in b["holes"]:
        k = min(range(len(rings)), key=lambda j: np.linalg.norm(rings[j][0] - h["at"]))
        used.add(k)
        holes.append({"ref": h["ref"], "centre": round(float(np.linalg.norm(rings[k][0] - h["at"])), 3),
                      "drill": round(h["drill"] - 2 * float(np.sqrt(rings[k][1] / np.pi)), 3)})
    legs = np.array([q["at"] for p in b["parts"] for q in p["pads"] if "thru" in q["type"]] or [[1e9, 1e9]])
    r["cutouts"] = cuts
    r["cutsNotRead"] = [{"at": np.round(c, 2).tolist(), "area": round(a, 2)} for j, (c, a, _) in enumerate(rings)
                        if j not in used and a > np.pi * 0.75 ** 2 and np.linalg.norm(legs - c, axis=1).min() > 0.8]
    r["holes"] = {"read": len(b["holes"]), "maker": spec["holes"], "each": holes}

    # heights, each body against its footprint
    parts, rows, absent = {p["ref"]: p for p in b["parts"]}, [], []
    zb, zt = t["faces"]
    for ref, bodies in t["bodies"].items():
        p = parts.get(ref)
        side = p["side"] if p else ("top" if np.mean([i["lo"][2] + i["hi"][2] for i in bodies]) > zb + zt else "bottom")
        off = lambda i: (i["lo"][2] - zt) if side == "top" else (zb - i["hi"][2])               # its underside, off the face it is on
        far = lambda i: (i["hi"][2] - zt) if side == "top" else (zb - i["lo"][2])
        own = [i for i in bodies if off(i) < 0.3]
        on_it = [i for i in bodies if off(i) >= 0.3]
        if not own:
            absent.append({"ref": ref, "why": "only what stands on it is in the STEP"})
            continue
        lo, hi = np.min([i["lo"] for i in own], axis=0), np.max([i["hi"] for i in own], axis=0)
        row = {"ref": ref, "side": side, "footprint": p["footprint"] if p else None, "true": round(float(max(far(i) for i in own)), 3)}
        if on_it:
            row["carries"] = {"what": [i["name"] for i in on_it], "to": round(float(max(far(i) for i in on_it)), 2)}
            row["carriesRead"] = bool(p and p.get("carries"))
        if p is None:
            row.update(read=0.0, frm="no body read")
        else:
            q = np.asarray(p["plan"])
            out = max(0.0, *(q.min(0) - lo[:2]), *(hi[:2] - q.max(0)))
            row.update(read=p["height"], frm=p["heightFrom"], outside=round(float(out), 2))
        row["err"] = round(row["read"] - row["true"], 3)
        through = float(max((zb - i["lo"][2]) if side == "top" else (i["hi"][2] - zt) for i in own))
        ld, plated = (p or {}).get("leads"), any("thru" in q["type"] for q in (p or {}).get("pads", []))     # a display's tail through a slot is no lead
        row["leads"] = {"true": round(max(0.0, through), 2) if plated else 0.0, "read": round(ld["z"][1] - ld["z"][0], 2) if ld else 0.0}
        rows.append(row)
        if p is not None:
            p["_true"] = (lo, hi)
    r["parts"] = sorted(rows, key=lambda x: x["err"])
    r["unmeasured"] = absent + [{"ref": p["ref"], "why": "marked not fitted (dnp)" if not fit.get(p["ref"], True) else "no body in the STEP",
                                 "read": p["height"]} for p in b["parts"] if p["ref"] not in t["bodies"]]
    r["looseBodies"] = t["loose"]
    e = np.array([x["err"] for x in rows])
    guess = [x for x in rows if x["frm"] == "assumed"]
    r["heights"] = {"matched": len(rows), "median": round(float(np.median(np.abs(e))), 3), "short": int((e < -TOL).sum()),
                    "worstShort": min(0.0, round(float(e.min()), 2)), "tall": int((e > 0.5).sum()), "worstTall": round(float(e.max()), 2),
                    "silentShort": sum(x["err"] < -TOL and x["frm"] != "assumed" for x in rows), "outside": sum(x.get("outside", 0) > 1.0 for x in rows),
                    "worstOutside": max(x.get("outside", 0) for x in rows), "guessed": len(guess), "guessedShort": sum(x["err"] < -TOL for x in guess),
                    "readButNotFitted": sum(not fit.get(p["ref"], True) for p in b["parts"])}

    ld = [(x["ref"], x["leads"]["true"], x["leads"]["read"]) for x in rows if x["leads"]["true"] > TOL or x["leads"]["read"] > 0]
    err = [q - min(v, 2.5) for _, v, q in ld]
    r["leads"] = {"parts": len(ld), "short": [k[0] for k, d in zip(ld, err) if d < -TOL], "worstShort": round(min(0.0, *err, 0.0), 2), "none there": [k for k, v, _ in ld if v <= 0],
                  "worstTall": round(max(0.0, *err, 0.0), 2), "uncut": {k: v for k, v, _ in ld if v > 2.5}}

    # connectors
    from .. import kicad as K
    conn = []
    for ref, a in spec["connectors"].items():
        p = parts.get(ref)
        c = (p or {}).get("connector") or {}
        row = {"ref": ref, "type": [c.get("type"), a["type"]], "out": [c.get("out"), a["out"]], "how": c.get("how"), "mouth": "unmeasured"}
        ax, sg = "xyz".index(a["out"][1]), 1 if a["out"][0] == "+" else -1
        true = a.get("mouth")
        if true is None and p is not None and "_true" in p:
            lo, hi = p["_true"]
            stand = (0.0, p["height"]) if ax == 2 else (0.0, next(x["true"] for x in rows if x["ref"] == ref))
            face = b["thickness"] if p["side"] == "top" else 0.0
            up = 1 if p["side"] == "top" else -1
            true = list(0.5 * (lo + hi))
            true[2] = face + up * 0.5 * stand[1]
            true[ax] = (hi if sg > 0 else lo)[ax] if ax < 2 else face + up * next(x["true"] for x in rows if x["ref"] == ref)
        if true is not None and c.get("mouth"):
            row["mouth"] = round(float(np.linalg.norm([m - v for m, v in zip(c["mouth"], true) if v is not None])), 2)
            row["true"] = [None if v is None else round(float(v), 2) for v in true]
        conn.append(row)
    r["connectors"] = conn
    r["connectorSummary"] = {"asked": len(conn), "typeWrong": sum(x["type"][0] != x["type"][1] for x in conn), "outWrong": sum(x["out"][0] != x["out"][1] for x in conn),
                             "worstMouth": max([x["mouth"] for x in conn if x["mouth"] != "unmeasured"], default="unmeasured")}

    # heat
    ask = {x["ref"] for x in b.get("heatSources") or []}
    r["heat"] = {"maker": spec["heat"], "named": sorted(ask & set(spec["heat"])), "missed": sorted(set(spec["heat"]) - ask), "also": sorted(ask - set(spec["heat"])),
                 "withWatts": sorted(p["ref"] for p in b["parts"] if p.get("watts"))}
    r["_board"], r["_answer"] = b, t
    return r


def picture(r: dict, path: str) -> str:
    """The reading (left) and the maker's model (right), each side of the board up, from the same cameras."""
    import trimesh
    from PIL import Image, ImageDraw

    from .. import kicad
    from ..fastrender import render
    b, t = r["_board"], r["_answer"]
    m = kicad.board_manifold(b).to_mesh()
    read = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))
    base = trimesh.creation.extrude_polygon(__import__("shapely.geometry", fromlist=["x"]).Polygon(t["outline"], t["rings"]), b["thickness"])
    parts = [base]
    for v in t["bodies"].values():
        for i in v:
            k = i["mesh"].copy()
            c = 0.5 * (i["lo"][2] + i["hi"][2])
            k.apply_translation([0, 0, b["thickness"] - t["faces"][1] if c > np.mean(t["faces"]) else -t["faces"][0]])
            parts.append(k)
    true = trimesh.util.concatenate(parts)
    L, W, ims = float(max(b["size"][:2])), 900, []
    for up in (1, -1):
        for what, mesh in (("read from the .kicad_pcb", read), ("the maker's model", true)):
            k = mesh.copy()
            if up < 0:
                k.apply_transform(np.diag([-1.0, 1, -1, 1]))
            f, d = path + ".tmp.png", np.array([0.25, -0.9, 0.95])
            render([(k, (0.62, 0.7, 0.8))], f, size=(W, 640), quality="preview", ground=False, threads=1,
                   camera=(d / np.linalg.norm(d) * 2.6 * L, np.zeros(3), (0, 0, 1)))
            im = Image.open(f).convert("RGB")
            ImageDraw.Draw(im).text((10, 10), f"{r['id']}, {'top' if up > 0 else 'underside'} up: {what}", fill=(160, 0, 0))
            ims.append(im)
            os.remove(f)
    sheet = Image.new("RGB", (2 * W, 1280))
    for k, im in enumerate(ims):
        sheet.paste(im, (W * (k % 2), 640 * (k // 2)))
    sheet.save(path)
    return path


def table(rs: list) -> str:
    out = ["board        outline  cuts(not read)  holes  thickness(laminate)  heights: n  median  SHORT(worst; silent)  tall>0.5(worst)  guessed(short)  outside plan>1(worst)  dnp read  leads: n  SHORT(worst)  tallest over  "
           "| connectors: n  type wrong  out wrong  worst mouth | heat: maker's  named  watts"]
    for r in rs:
        h, c, q = r["heights"], r["connectorSummary"], r["heat"]
        out.append(f"{r['id']:12s} {r['outline']:7.3f}  {len(r['cutouts'])}({len(r['cutsNotRead'])})            {r['holes']['read']}/{r['holes']['maker']}    "
                   f"{r['thickness']['read']:.2f}({r['thickness']['laminate']:.2f})           {h['matched']:4d}  {h['median']:6.2f}  {h['short']:3d}({h['worstShort']:.2f}; {h['silentShort']})      "
                   f"{h['tall']:3d}({h['worstTall']:.2f})        {h['guessed']:3d}({h['guessedShort']})        {h['outside']:3d}({h['worstOutside']:.2f})        {h['readButNotFitted']:3d}         {r['leads']['parts']:3d}     {len(r['leads']['short'])}({r['leads']['worstShort']:.2f})     {r['leads']['worstTall']:.2f}      |            {c['asked']:2d}  "
                   f"{c['typeWrong']:9d}  {c['outWrong']:9d}  {c['worstMouth']!s:>11} |        {len(q['maker']):2d}     {len(q['named']):2d}    {len(q['withWatts']):2d}")
    return "\n".join(out)


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    pics = "--pictures" in a
    a = [x for x in a if x != "--pictures"]
    if not a:
        print("python -m loadpath.evals.boards OUT [ID ...] [--pictures]; boards: " + ", ".join(BOARDS))
        return 2
    os.makedirs(a[0], exist_ok=True)
    rs = []
    for i in a[1:] or BOARDS:
        r = measure(i)
        if pics:
            picture(r, os.path.join(a[0], i + ".png"))
        with open(os.path.join(a[0], i + ".json"), "w") as fh:
            json.dump({k: v for k, v in r.items() if not k.startswith("_")}, fh, indent=1)
        rs.append(r)
        print(f"== {r['name']}")
        for x in r["parts"]:
            if x["err"] < -TOL or x["err"] > 0.5 or x.get("carries"):
                print(f"  {x['ref']:6s} {str(x['footprint']).split(':')[-1][:46]:46s} reads {x['read']:5.2f}, is {x['true']:5.2f} ({x['err']:+.2f}) {x['frm'][:40]}"
                      + (f"; carries {', '.join(x['carries']['what'])} to {x['carries']['to']}" + ("" if x["carriesRead"] else ", not said") if x.get("carries") else ""))
        print(f"  leads: {r['leads']}")
        for x in r["connectors"]:
            print(f"  {x['ref']:6s} type {x['type'][0]} ({x['type'][1]}), out {x['out'][0]} ({x['out'][1]}) by {x['how']}, mouth off by {x['mouth']}")
        print(f"  heat: asked of the maker's {sorted(r['heat']['maker'])}: missed {r['heat']['missed']}, also named {r['heat']['also']}")
        print("  no answer in the STEP for: " + ", ".join(f"{x['ref']} ({x['why']})" for x in r["unmeasured"]) + "; bodies of no footprint: " + ", ".join(r["looseBodies"]))
    print()
    print(table(rs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
