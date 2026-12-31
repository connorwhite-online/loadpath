"""The five products: each builds the form, the maker's openings and the maker's parts, and puts the parts list together from the maker's own files.

`build()` returns ({name: mesh}, [{id, inward}], list text). Frames are the maker's, turned so the side that is looked at is +z. An opening is found by looking
square at a side through the maker's wall alone (`through`): what light comes through is the opening. What the form leaves closed is said in each docstring.
Nothing of a maker's is kept in this repo, lists included: everything is fetched by address and sha256 (`sources.json`).
"""
from __future__ import annotations

import csv
import io
import json
import os
import re

import numpy as np

from ...interiors import _manifold, box, minus, named, union
from ...truth import fetch

HERE = os.path.dirname(os.path.abspath(__file__))


def source(sid: str) -> dict:
    with open(os.path.join(HERE, "sources.json"), encoding="utf-8") as fh:
        return next(s for s in json.load(fh)["files"] if s["id"] == sid)


def path(sid: str) -> str:
    return fetch.fetch(source(sid))[0]


def text(sid: str) -> str:
    with open(path(sid), encoding="utf-8-sig") as fh:
        return fh.read()


def mesh(sid: str):
    import trimesh
    return trimesh.load(path(sid), force="mesh")


def turned(m, R):
    T = np.eye(4)
    T[:3, :3] = R
    return m.copy().apply_transform(T)


UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # a y-up maker's frame to z-up

_LOOK = {"+z": np.eye(3), "-z": np.diag([1.0, -1, -1]), "+x": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float), "-x": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
         "+y": np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float), "-y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)}


def through(shell, side: str, inner: float, outside: float, smallest: float = 0.8, proud: float = 1.0) -> list:
    """Every hole through the wall on `side` between `inner` and `outside` (mm from the origin along that side), as solids `proud` mm proud of the wall, biggest first."""
    import manifold3d as m3
    import trimesh
    R = _LOOK[side]
    k = shell.transform(np.hstack([R, np.zeros((3, 1))])).trim_by_plane([0, 0, 1], inner).trim_by_plane([0, 0, -1], -outside)
    out = []
    for p in k.project().to_polygons():
        c = m3.CrossSection([np.asarray(p)[::-1]], m3.FillRule.Positive)
        if c.area() > smallest:
            s = c.extrude(outside + proud - inner).translate([0, 0, inner]).transform(np.hstack([R.T, np.zeros((3, 1))])).to_mesh()
            out.append((c.area(), trimesh.Trimesh(s.vert_properties[:, :3], s.tri_verts)))
    return [m for _, m in sorted(out, key=lambda q: -q[0])]


def filled(shell: list, plugs: list, shut: list, openings: list, pitch: float = 0.3, depth: float = 0.75):
    """The maker's outside to the last facet: their printed parts, solid from `depth` mm under the skin. `interiors.outer` was tried first and looked at: at
    0.3 mm it left the watch's bezel and every rim ragged, which no person's form is. So its seal only says what is inside, and the surface stays the maker's.
    `plugs` close the openings for the seal; `shut` are the holes a form would not have, filled flush."""
    import trimesh
    from scipy.ndimage import distance_transform_edt

    from .... import envelope
    from ....benchmarks.generated import _march
    u = union([*shell, *plugs, *shut])
    F, lo, h, _ = envelope.seal(u.vertices, u.faces, pitch=pitch)
    hull, deep = union(shell).convex_hull, h * distance_transform_edt(np.pad(np.asarray(F) < 0, 1))[1:-1, 1:-1, 1:-1]
    for d in (depth, depth - 0.05, depth + 0.05, depth - 0.1):                      # where core and wall cross in slivers, a file's welding tears the mesh: another depth crosses elsewhere
        core = _march(np.maximum(d - deep, -1.0), lo, h)
        if core.volume < 0.4 * hull.volume:
            raise ValueError(f"the seal ran inside ({core.volume:.0f} of {hull.volume:.0f} mm^3): plug every opening")
        try:
            m = minus(union([*shell, core, *shut]), *openings)
            break
        except ValueError as exc:
            torn = exc
    else:
        raise torn
    return max((q for q in m.split(only_watertight=False)), key=lambda q: abs(q.volume)) if m.body_count > 1 else m


def _over(a, b):
    """What two solids share, or None."""
    import trimesh
    r = (_manifold(a) ^ _manifold(b)).to_mesh()
    return trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts) if len(r.tri_verts) else None


def at(solids: list, x=None, y=None, z=None):
    """The solids whose middle is inside the ranges."""
    ok = lambda m: all(r is None or r[0] <= c <= r[1] for r, c in zip((x, y, z), m.bounds.mean(axis=0)))
    return [m for m in solids if ok(m)]


def one(solids: list, **k):
    q = at(solids, **k)
    if len(q) != 1:
        raise ValueError(f"{len(q)} holes at {k}, not one")
    return q[0]


def solid(*ms):
    import manifold3d as m3
    return m3.Manifold.batch_boolean([_manifold(m) for m in ms], m3.OpType.Add)


def rows(head: list, body: list) -> str:
    f = io.StringIO()
    csv.writer(f, lineterminator="\n").writerows([head, *body])
    return f.getvalue()


def watch():
    """ZSWatch (Jakob Krantz and contributors, GPL-3.0): a round smartwatch, 55 x 41 x 13.6 mm with its lugs, printed.

    From the maker: the assembled STEP (housing, back, board, display, battery, motor), the board's KiCad file and the table "What You Need" of the assembly guide,
    word for word, with a File column of ours. Closed in the form: the two holes for the back's screws, the slot its tab goes in and the pin holes of the strap. Without the band."""
    import manifold3d as m3
    import trimesh
    parts = [(n, turned(m, UP)) for n, m in named(path("zswatch-assembled"))]
    of = lambda *keys: trimesh.util.concatenate([m for n, m in parts if any(k in n for k in keys)])
    shell = [union([of("/Clock housing")]), union([of("/Bottom Plate")])]
    k = solid(*shell)
    window = through(k, "+z", 2.8, 4.1)[0]
    port = one(through(k, "+y", 18.0, 20.6), x=(-6, 6))
    b = {**{f"button-{i}": one(through(k, "+y", 14.0, 19.0), x=r) for i, r in enumerate(((-13, -10), (9, 14)))},
         **{f"button-{i + 2}": one(through(k, "-y", 14.0, 19.0), x=r) for i, r in enumerate(((-14, -10), (9, 13)))}}
    back = _manifold(shell[1])
    seam = back.slice(-9.5).offset(0.25, m3.JoinType.Round).extrude(0.9).translate([0, 0, back.bounding_box()[2]]).to_mesh()      # the gap round the back plate
    shut = [*through(k, "+x", 21.0, 22.11, proud=0.0), *through(k, "-x", 22.3, 23.39, proud=0.0), trimesh.Trimesh(seam.vert_properties[:, :3], seam.tri_verts)]
    cut = [window, port, *b.values()]
    ext = filled(shell, cut, shut, cut)
    meshes = {"exterior": ext, "window": window, "port": port, **b, "board": of("ZSWatch-Watch_1"), "battery": of("Battery_Battery"), "display": of("Display_2"), "motor": of("vibration_motor")}
    ops = [{"id": "window", "inward": "-z"}, {"id": "port", "inward": "-y"}, *({"id": i, "inward": "-y" if i[-1] in "01" else "+y"} for i in b)]
    t = re.search(r"\| Item \| Notes \|\n.*?(?=\n\n)", text("zswatch-guide"), re.S).group(0).splitlines()
    files = {0: "File", 1: "------", 2: "ZSWatch-Watch.kicad_pcb"}
    return meshes, ops, "\n".join(f"{ln} {files.get(i, '')} |" for i, ln in enumerate(t)) + "\n"


def keys():
    """KB1 (PocketMidi, CERN-OHL-S-2.0): a 19-key pocket keyboard with two speakers and four plugs that stand out of its back, 130 x 44 x 21 mm, printed.

    From the maker: the product's STEP with every part at its place, the board's KiCad file, the board house's BOM word for word, and below it, in our words, what the
    assembly guide and the STEP name beside the board. Closed in the form: two screw holes from below. A speaker's grille is one opening here, 30 holes in the form."""
    import trimesh
    parts = [(n, turned(m, UP)) for n, m in named(path("kb1-step"))]
    of = lambda *ks: trimesh.util.concatenate([m for n, m in parts if any(k in n for k in ks)])
    shell = [union([of("case upper")]), union([of("case lower")])]
    k = solid(*shell)
    top, back = through(k, "+z", 8.4, 13.0, 0.5), through(k, "+y", 18.2, 21.0)
    grilles = {s: at(top, x=r, y=(9, 17)) for s, r in (("left", (-62, -46)), ("right", (46, 62)))}
    o = {f"key-{i}": m for i, m in enumerate(sorted(at(top, y=(-13, -11)), key=lambda m: m.bounds[0, 0]) + sorted(at(top, y=(0, 2)), key=lambda m: m.bounds[0, 0]))}
    o.update({f"lever-{i}": one(top, x=r, y=(11, 13)) for i, r in enumerate(((-33, -30), (-16, -14)))}, **{f"arrow-{i}": one(top, x=r, y=(11, 13)) for i, r in enumerate(((14, 16), (30, 33)))},
             **{f"slot-{i}": one(top, x=(-1, 1), y=r) for i, r in enumerate(((10, 11), (13, 14)))})
    left, right = through(k, "-x", 62.5, 65.0), through(k, "+x", 62.5, 65.0)
    front = through(k, "-y", 17.5, 23.0)
    o.update({"jack-0": one(left, y=(12, 15)), "jack-1": one(left, y=(-3, 0)), "jack-2": one(right, y=(12, 15)), "port": one(right, y=(-1, 1)), "touch": one(right, y=(-16, -14)),
              "switch": one(front, x=(-58, -52)), "led": one(front, x=(-44, -42)), **{f"plug-{i}": m for i, m in enumerate(sorted(at(back, z=(-1, 1)), key=lambda m: m.bounds[0, 0]))}})
    pins = {f"pin-{i}": m for i, m in enumerate(at(through(k, "-z", 6.5, 8.5), x=(59, 62)))}
    glow = {f"glow-{i}": m for i, m in enumerate(at(right, y=(5, 8)) + at(right, y=(-8, -5)))}
    holes = [m for g in grilles.values() for m in g]
    cut = [*o.values(), *pins.values(), *glow.values(), *holes]
    shut = [trimesh.creation.cylinder(2.3, segment=[[a, 11.5, -7.8], [a, 11.5, -5.0]], sections=64) for a in (-43.0, 42.0)]
    gap = (_manifold(shell[1]).translate([0, 0, 0.5]) ^ _manifold(shell[0]).translate([0, 0, -0.5])).to_mesh()              # the parting line, 0.25 to 0.45 mm open
    shut.append(trimesh.Trimesh(gap.vert_properties[:, :3], gap.tri_verts))
    flush = [box([-70, -30, -20], [70, 6.5, 9.45]), box([-70, 6.5, -20], [70, 30, 10.7])]                                   # a plug that stands proud would seal its neighbours' air in
    ext = filled(shell, [_over(o["touch"], box([60, -20, -5], [63.4, -10, 5])), *(q for m in cut if m is not o["touch"] for f in flush for q in [_over(m, f)] if q is not None)], shut, cut)
    for s, g in grilles.items():
        b = np.array([m.bounds for m in g])
        o[f"grille-{s}"] = box(b[:, 0].min(axis=0), b[:, 1].max(axis=0))
    side = {"key": "-z", "lever": "-z", "arrow": "-z", "slot": "-z", "grille": "-z", "plug": "-y", "switch": "+y", "led": "+y", "jack-0": "+x", "jack-1": "+x", "jack-2": "-x", "port": "-x", "touch": "-x"}
    meshes = {"exterior": ext, **o, "board": of("_PCB_v8_base"), "battery": of("PKCELL"), "antenna": of("Xiao_Antenna"), "touch-pin": of("Milmax"),
              **{f"speaker-{i}": m for i, m in enumerate(m for n, m in parts if "OWS-111535TA" in n)}}
    t = list(csv.reader(io.StringIO(text("kb1-bom"))))
    more = [("1", "KB1 board v8.1, assembled", "", "", "", "KB1v8.1.kicad_pcb"), ("1", "420mAh LiPo battery", "", "4236", "", ""), ("2", "Speaker, 8 ohm", "", "OWS-111535W50A-8", "", ""),
            ("1", "Touch sensor", "", "9801-0-15-15-23-27-10-0", "", ""), ("1", "Antenna of the XIAO", "", "", "", ""), ("1", "Speaker wire, 30AWG", "", "", "", ""), ("2", "Screw M2x12", "", "", "", ""),
            ("2", "Threaded insert M2, D3.5 L4.5mm", "", "", "", ""), ("1", "KB case upper", "", "", "3D printed", ""), ("1", "KB case lower", "", "", "3D printed", ""), ("12", "Natural key", "", "", "3D printed", ""),
            ("7", "Sharp and flat key", "", "", "3D printed", ""), ("2", "Lever", "", "", "3D printed", ""), ("2", "LED arrow button", "", "", "3D printed", ""), ("1", "LED indicator", "", "", "3D printed", "")]
    return meshes, [{"id": i, "inward": side.get(i) or side[i.split("-")[0]]} for i in o], rows([*t[0], "File"], [*([*r, ""] for r in t[1:]), *(["", *m] for m in more)])


def token():
    """Trezor One (SatoshiLabs, CERN-OHL-S-2.0 or AGPL-3.0): a hardware wallet the size of a key fob, 31 x 59 x 8 mm, the printed case v3.

    From the maker: both covers and the button strip (STL), the board's KiCad file (no 3D models in it) and the board's BOM word for word, with rows of ours for the
    assembled board and the printed parts. The covers' frames differ: the back is set on the front's shoulder, 5.36 mm up. Closed in the form: the strap hole."""
    import trimesh
    turn = np.diag([1.0, -1, -1])
    back = mesh("trezor-cover-down")
    back.apply_translation([0, 0, 5.36 - 0.02])
    front, back = (turned(m, turn) for m in (mesh("trezor-cover-up"), back))
    k = solid(front)
    face = through(k, "+z", -1.6, -0.09)
    o = {"window": face[0], **{f"button-{i}": m for i, m in enumerate(sorted(face[1:3], key=lambda m: m.bounds[0, 0]))}}
    v = _manifold(front).trim_by_plane([0, -1, 0], 58.0).to_mesh().vert_properties[:, :3]
    low = v[np.abs(v[:, 2] + 1.88) < 0.02]                       # the notch in the end wall: its floor
    o["port"] = box([low[:, 0].min(), -60.0, -5.36], [low[:, 0].max(), -56.9, -1.88])
    ext = minus(trimesh.util.concatenate([front, back]).convex_hull, *o.values())
    t = list(csv.reader(io.StringIO(text("trezor-bom"))))
    n = len(t[0])
    more = [("1", "Trezor One board v1.1, assembled", "", "trezor_v1.1.kicad_pcb"), ("1", "cover-up", "3D printed", ""), ("1", "cover-down", "3D printed", ""), ("1", "buttons", "3D printed", "")]
    table = [[*(r + [""] * n)[:n], ""] for r in t[1:] if any(r)]
    return {"exterior": ext, **o}, [{"id": i, "inward": "+y" if i == "port" else "-z"} for i in o], rows([*t[0], "File"], table + [[a, b, *[""] * (n - 3), c, f] for a, b, c, f in more])


def puck():
    """AirPuck (LoganJarrin and contributors, hardware CERN-OHL-S-2.0): an air-quality monitor for a desk, 76 mm round, 30 mm high, printed.

    From the maker: base and lid (STL), the board's KiCad file, the table "Parts to buy separately" of the assembly guide word for word with a File column and four rows
    of ours, and each part's box from their own fit check (`mech/enclosure.py`, `hw/gen/geometry.py` at the pinned commit). Every hole is as deep as the maker's wall.
    The guide speaks of two windows for the dust sensor's air;
    in the published STL they run into one opening, 35 mm wide, and that is what counts here. Closed in the form: the slit round the button that is cut out of the lid. The twelve air slots are in the form and in no count: nothing has to line up with them."""
    import trimesh
    base, lid = mesh("airpuck-base"), mesh("airpuck-lid")
    k = solid(base, lid)
    fill = trimesh.creation.cylinder(35.9, segment=[[0, 0, 1.5], [0, 0, 28.6]], sections=256)
    fill = minus(fill, box([-21, 30.7, 0], [21, 40, 18.5]))
    ext = _manifold(union([base, lid, fill, box([-6, -34.4, 28.0], [6, -24, 30.0])]))
    r = ext.to_mesh()
    big = max(trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False).split(only_watertight=False), key=lambda m: m.volume)
    back = through(k, "+y", 36.0, 38.0)
    o = {"window": through(k, "+z", 28.65, 30.0)[0], "port": one(back, x=(-1, 1), z=(22, 26)), "light": one(back, x=(9, 11), z=(24, 26)),
         "air": through(k, "+y", 31.0, 38.0)[0]}
    under = [(17.4, -6.6, 34.0, 6.6, 2.4), (-28.55, -13.25, -18.45, -3.15, 6.5), (-4.5, 27.7, 4.5, 35.1, 3.3), (-28.6, 4.0, -20.4, 12.0, 7.0), (-5.3, -31.4, 5.3, -26.4, 5.2), (-9.1, -13.1, 9.1, -5.4, 2.1)]
    over = [(-3.3, -31.6, 3.3, -26.4, 1.5), (-29.1, -1.3, -23.9, 5.3, 1.5), (-29.1, 6.7, -23.9, 13.3, 1.5)]
    board = trimesh.util.concatenate([trimesh.creation.cylinder(35.0, segment=[[0, 0, 25.4], [0, 0, 27.0]]), *(box([a, b, 25.4 - h], [c, d, 25.4]) for a, b, c, d, h in under),
                                      *(box([a, b, 27.0], [c, d, 27.0 + h]) for a, b, c, d, h in over)])
    meshes = {"exterior": big, **o, "board": board, "dust": box([-20.3, -10.1, 2.0], [20.3, 30.5, 14.2]), "display": box([-15.9, -18.92, 27.0], [15.9, 18.4, 28.0]),
              "cell": box([-17.0, -24.25, 15.8], [17.0, 25.75, 21.8])}
    t = re.search(r"\| Qty \| Part \| Notes \|\n.*?(?=\n\n)", text("airpuck-guide"), re.S).group(0).splitlines()
    t = [f"{ln} {('File', '---', '')[min(i, 2)]} |" for i, ln in enumerate(t)]
    t += ["| 1 | AirPuck board, assembled | from JLCPCB | airpuck.kicad_pcb |", *(f"| 1 | airpuck_{p} | 3D printed | |" for p in ("base", "tray", "lid"))]
    return meshes, [{"id": i, "inward": "-z" if i == "window" else "-y"} for i in o], "\n".join(t) + "\n"


def pad():
    """Haptic Pad (CNCDan, CERN-OHL-S-2.0): a macro pad with six keys, a display and a motor-driven wheel, 150 x 85 x 21 mm, the printed version.

    From the maker: housing (STL), both boards' KiCad files and the README's bill of materials word for word, made a table, with rows of ours for the boards and the
    printed parts. The maker gives no assembly, so no part's place is known. Closed in the form: the ring of 20 light holes, which the diffuser covers; its recess is there."""
    import trimesh
    body = turned(mesh("hapticpad-body"), UP)
    k = solid(body)
    top, back = through(k, "+z", 18.9, 21.0), through(k, "+y", -2.1, 0.0)
    o = {f"key-{i}": m for i, m in enumerate(sorted([m for m in at(top, x=(80, 137)) if np.ptp(m.bounds[:, 0]) < 19], key=lambda m: (m.bounds[0, 1] < -40, m.bounds[0, 0])))}
    o.update({"window": one(top, x=(105, 112), y=(-45, -40)), "bore": one(top, x=(34, 36), y=(-51, -49)), "menu-0": one(top, x=(9, 11), y=(-11, -9)), "menu-1": one(top, x=(59, 61), y=(-11, -9)),
              "port": one(back, x=(88, 92)), "card": one(back, x=(60, 64))})
    ring = trimesh.creation.cylinder(29.92, segment=[[35.0, -50.0, 20.0], [35.0, -50.0, 22.0]], sections=128)
    ext = minus(body.convex_hull, ring, *o.values())
    bom = text("hapticpad-readme").split("#### Bill of Materials")[1].split("### Printing Instructions")[0]
    t = []
    for ln in bom.splitlines():
        m = re.match(r"(\d+)x (.+?)(?: - (https\S+)(.*))?$", ln.strip())
        if m:
            t.append([m[1], m[2], m[3] or "", (m[4] or "").strip(), ""])
    t += [["1", "MacroPad board", "", "main board, assembled", "MacroPad.kicad_pcb"], ["1", "MacroPad Controller Board", "", "assembled", "MacroPad Controller Board.kicad_pcb"]]
    t += [[n, p, "", "3D printed", ""] for n, p in (("1", "Macro Pad housing"), ("1", "Macropad Bottom Cover"), ("1", "Macro Pad Magnetic Jog Wheel"), ("1", "Magnet Wheel Mount"), ("1", "Magnet Holder"),
                                                   ("1", "Encoder Mount"), ("1", "LED Diffuser Ring"), ("6", "Custom Keycap"), ("2", "Menu Button"), ("2", "PCB Spacer"))]
    return {"exterior": ext, **o}, [{"id": i, "inward": "-y" if i in ("port", "card") else "-z"} for i in o], rows(["Qty", "Part", "Link", "Note", "File"], t)


BUILD = {"watch": watch, "keys": keys, "token": token, "puck": puck, "pad": pad}
