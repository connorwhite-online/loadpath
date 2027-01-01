"""An assembled board's STEP file as one part: its body with everything on it, and the ports, buttons, lights and screens its maker named.

    find(line)               # a Part for a line whose file is a STEP, else None
    kicad_mouths(board)      # the switches, lights, screens and card slots of a board as kicad.read_board gives it

A maker's export of a board is a thousand small solids in one file, some of them not closed, chips drawn a solder joint above the copper, and
no word on which of them a person has to reach. What a housing needs from it is one closed body and the mouth of each port:

- **body**: the board is the widest flat solid; every other solid is joined to it, one that floats up to `SOLDER` mm above it moved down
  onto it as well, one that is not closed as its convex hull (which can only take more room). Solids whose hull is under `SPECK` mm^3
  (an 0603 resistor is 1 mm^3 and under 1 mm tall) are left out, and the part says how many.
- **ports**: a solid's own name in the file says what it is (`NAMES`): "HRO USB-C", "EVQP7C01K", "MICRO_HDMI". It is a reading, so each one is
  given with the name it was read from. A port faces the nearest edge of the board it stands at; a button does when it stands within
  `EDGE` mm of one, else it is pressed from above. The mouth is the solid's own section just behind its front, not its bounding box.
- **lights and sensors of light or warmth** shine off the board's face, or out over its edge where the name says so. Most boards have some that
  nobody is meant to see, so `portopenings.match` takes one only for a hole it stands in the middle of, and says nothing of the rest.

- **mates**: what goes into or onto another board (boardstack.py): a plug by its name ("USB_TYPE_MALE_31C"), and a pin header's socket by its
  shape, a block with a 2.54 mm grid of holes in its open end. Which of its holes is pin 1 a STEP file does not say.

A port whose solid has no telling name is not found, and an opening of the form then has nothing to show in it, which product.py asks about.
Checked on the TinyWATCH S3 and the Ubo Pod's two boards against where their makers' cases have their openings: loadpath/evals/bom.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .partrecord import Figure, Mate, Mouth, Part

__all__ = ["find", "read_board_step", "kicad_mouths", "NAMES"]

SOLDER = 0.5        # mm
SPECK = 2.0         # mm^3
EDGE = 2.0          # mm, kicad.py's edgeReach
TOL = 0.05          # mm the mesh may stand off the drawn surface
PLUGS_BOARD = re.compile(r"male|plug", re.I)                # a plug that goes into another board is no port of the outside
NAMES = [(k, use, re.compile(p, re.I)) for k, use, p in (
    ("usb-c", "plug", r"usb[-_ ]?(20|3\d?)?[-_ ]?c(?![a-z])|type[-_ ]?c(?![a-z])|usb4\d{3}"),
    ("usb-a", "plug", r"usb[-_ ]?a(?![a-z])|type[-_ ]?a(?![a-z])"),
    ("usb-micro-b", "plug", r"micro[-_ ]?usb|usb[-_ ]?micro|micro[-_ ]?b(?![a-z])"),
    ("hdmi-d", "plug", r"micro[-_ ]?hdmi"), ("hdmi-c", "plug", r"mini[-_ ]?hdmi"), ("hdmi-a", "plug", r"hdmi|kdmix"),          # Kycon's KDMIX: the Ubo's side board has two, which its README calls HDMI, with 14 mm mouths
    ("microsd", "plug", r"micro[-_ ]?sd|(?<![a-z])tf[-_ ]?(card|push|0\d)|(?<![a-z])dm3(at|bt|cs|d)(?![a-z])|(?<!\d)(104031|503398)"),          # Hirose DM3, Molex 104031 and 503398
    ("audio-3.5", "plug", r"audio|headphone|pj-3\d\d"),
    ("rj45", "plug", r"rj[-_ ]?45|ethernet"),
    ("slide", "press", r"(?<![a-z])(ms-?12d|msk-?1[12]|ss-?12[df]|sk-?12d|pcm12s|js10\d\d|slide(?!r))"),
    ("knob", "press", r"rotary[-_ ]?encoder|(?<![a-z])p?ec1[12][a-z\d]"),
    ("light", "look", r"(?<![a-z])(r?gb)?leds?(?![a-z])|ws28\d\d|sk6[58]\d\d|sk9822|apa10\d|neo[-_ ]?pixel|dotstar"),
    ("eye", "look", r"(?<![a-z])(ekm[bc]\d|am312|pir(?![a-z])|veml\d|tsl2\d|bh1750|apds-?99|opt300\d)"),                    # sensors of light and of people's warmth
    ("screen", "look", r"(?<![a-z])(tft|lcd|oled|ips(?![a-z])|st77\d\d|ili9\d{3}|ssd13\d\d|sh110\d|gc9a01)"),
    ("switch", "press", r"evq|b3u|tl3315|(?<![a-z])sw[-_ ]|switch(?!ing|er|mode)|push[-_ ]?button|ts-\d{4}|(?<![a-z])tact|(?<![a-z])(sw\d[-_ ]|pts\d{3}|kmr\d|sk(hh|qg|rk|rp|ta)[a-z])"),
)]
SIDEWAYS = re.compile(r"horizontal|right[-_ ]?angle|angled|side(?!d)|(?<![a-z])ra(?![a-z])|evq-?p7|b3u-3|pcm12s|msk-?12c|ms-?12d|js10\d\d\d[sa]aq", re.I)          # works along the board, not off its face
INSIDE = re.compile(r"(?<![a-z])dip|jumper|driver|controller|regulator|(?<!rotary)(?<!rotary[-_ ])encoder|load[-_ ]?switch|(?<![a-z])(j?fpc|ffc)[-_ ]|(?<![a-z])(conn(?![a-z])|jst)|connector", re.I)                                     # has the word and is not the thing
SCREEN = 8.0        # mm: what is named after a screen and is smaller across is its plug or its chip


PITCH = 2.54        # mm, a pin header's


def _solids(path):
    """([(name, mesh)] of every solid of the file, where the file puts it, and how many specks were passed over: boxes under SPECK, unread)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    from .cadimport import _tessellate
    from .stepparts import parts_in, solids_of
    out, specks = [], 0
    for p in parts_in(path):
        for shape in (p.shape, *p.others):
            for s in solids_of(shape):
                q = Bnd_Box()
                BRepBndLib.Add_s(s, q, False)
                a, c = q.CornerMin(), q.CornerMax()
                if (c.X() - a.X()) * (c.Y() - a.Y()) * (c.Z() - a.Z()) < SPECK and _kind(p.name) is None:
                    specks += 1
                    continue
                m = _tessellate(s, TOL)[0]
                if len(m.faces):
                    out.append((p.name, m))
    return out, specks


def _closed(m):
    """A solid as a manifold, its convex hull where it is not closed, or None."""
    import manifold3d as m3
    for q in (m, m.convex_hull):
        if q.volume < 0:
            q = q.copy()
            q.invert()
        k = m3.Manifold(m3.Mesh(np.asarray(q.vertices, np.float32), np.asarray(q.faces, np.uint32)))
        if k.status() == m3.Error.NoError and k.volume() > 0:
            return k
    return None


def _kind(name):
    return next(((k, use) for k, use, p in NAMES if p.search(name) and not (use != "plug" and INSIDE.search(name))), None) if not PLUGS_BOARD.search(name) else None


def _plug_kind(name):
    """The connector a plug's name says it is ("USB_TYPE_MALE_31C_J10A" is usb-c), or None for what is no plug."""
    return _kind(re.sub(r"([-_ ]*(male|plug|type)(?![a-z])[-_ ]*)+", " ", name, flags=re.I)) if PLUGS_BOARD.search(name) and not re.search(r"female", name, re.I) else None


def _socket(m, n, lo, hi):
    """(face, middle of the open end, [hole centres]) of a solid that takes a 2.54 mm pin header, or None. n: the board's normal axis."""
    b = m.bounds
    flat = [k for k in range(3) if k != n]
    w, l = sorted(np.ptp(b, axis=0)[flat])
    if not (2.0 < w < 6.5 and l > 3 * PITCH and np.ptp(b, axis=0)[n] > 3.0):
        return None
    up = b[1][n] - hi[n] > lo[n] - b[0][n]                                    # its open end is the one away from the board
    end = b[1][n] if up else b[0][n]
    s = m.section(np.eye(3)[n], np.eye(3)[n] * (end + (-0.2 if up else 0.2)))
    if s is None:
        return None
    loops = [np.asarray(d)[:, flat] for d in s.discrete]
    size = np.array([np.ptp(q, axis=0).max() for q in loops])
    holes = [0.5 * (q.min(axis=0) + q.max(axis=0)) for q, e in zip(loops, size) if e < PITCH]
    if len(holes) < 4:
        return None
    h = np.array(holes)
    g = (h - h.min(axis=0)) / PITCH
    if np.abs(g - g.round()).max() > 0.1 or len(np.unique(g.round(), axis=0)) != len(h):
        return None
    P = np.full((len(h), 3), end)
    P[:, flat] = h
    return ("+" if up else "-") + "xyz"[n], 0.5 * (P.min(axis=0) + P.max(axis=0)), P


NUT = re.compile(r"(?<![a-z])nut(?![a-z])|stand[-_ ]?off|threaded[-_ ]?insert|smtso", re.I)        # a solid that takes a screw, by its maker's name for it


def _screw_places(rows, b, n, file) -> dict:
    """{"holes": Figure, "nuts": Figure} of an assembled board, whichever it has. rows: [(name, mesh)], b: the laminate's row, n: its normal's axis.

    A hole is round, right through the laminate and passes the smallest ISO screw; `why` says what is in it or over it where something is (a peg, a lead, a module): that
    one is a part's own. A STEP does not say what an empty hole is for, a tooling hole's included, so no screw's size is claimed for it here. A nut is a solid its
    maker calls one, with a round bore along the board's normal: `screw` is the size its name gives, else the one its bore is drawn at."""
    from .boardscrews import round_holes
    from .fasteners import METRIC
    lam, axis, out = rows[b][1], np.eye(3)[n], {}
    lo, hi = lam.bounds[:, n]
    flat = [k for k in range(3) if k != n]
    at = lambda q: [round(float(q[k]), 2) for k in flat]                     # noqa: E731
    boxes = np.array([m.bounds for _, m in rows])
    nuts, rings = [], set()
    for i, (nm, m) in enumerate(rows):
        if i == b or not NUT.search(nm):
            continue
        mid = boxes[i].mean(axis=0)
        bore = next((h for h in round_holes(m, axis, step=max(0.1, np.ptp(m.bounds[:, n]) / 8)) if np.linalg.norm((h["at"] - mid)[flat]) < 0.2), None)
        if bore is None:
            continue
        said = re.search(r"M(\d+(?:[.,]\d+)?)", nm)
        d = 2 * bore["r"]
        size = f"M{said[1].replace(',', '.')}" if said else next((k for k in METRIC if 0.8 * float(k[1:]) <= d <= 1.05 * float(k[1:])), None)
        rings.add(i)
        nuts.append({"at": at(mid), "screw": size if size in METRIC else None, "bore": round(d, 2), "deep": round(bore["hi"] - bore["lo"], 2),
                     "face": ("+" if mid[n] > 0.5 * (lo + hi) else "-") + "xyz"[n], "name": nm})
    holes = []
    for h in round_holes(lam, axis, step=(hi - lo) / 4):
        d = 2 * h["r"]
        if d < min(float(k[1:]) for k in METRIC) + 0.05 or not (h["openLow"] and h["openHigh"]):
            continue
        over = [i for i in range(len(rows)) if i != b and i not in rings and (boxes[i][0][flat] < h["at"][flat] + 0.3).all() and (boxes[i][1][flat] > h["at"][flat] - 0.3).all()
                and _meets(rows[i][1], h["at"], axis, flat)]
        holes.append({"at": at(h["at"]), "drill": round(d, 2), **({"why": f"a part of the file stands in it or over it ({rows[over[0]][0]})"} if over else {})})
    for k, v in (("holes", holes), ("nuts", nuts)):
        if v:
            out[k] = Figure(sorted(v, key=lambda q: q["at"]), "cad", file)
    return out


def _stood(rows, b, n) -> tuple:
    """(rows, 2) of a board lying flat with its underside at z = 0, which is the frame a brief's `mount.holes` are in; its normal goes to +z, x and y follow."""
    T = np.eye(4)
    T[:3, :3] = np.roll(np.eye(3), 2 - n, axis=0)                            # x, y, z carried round, so nothing is mirrored
    T[2, 3] = -rows[b][1].bounds[0][n]
    if np.allclose(T, np.eye(4), atol=1e-3):
        return rows, n
    return [(nm, m.copy().apply_transform(T)) for nm, m in rows], 2


def _meets(m, at, axis, flat) -> bool:
    """Whether a line along `axis` through `at`, or four 0.3 mm beside it, goes through a body."""
    p = np.repeat(np.asarray(at, float)[None], 5, axis=0)
    p[1:3, flat[0]] += (0.3, -0.3)
    p[3:5, flat[1]] += (0.3, -0.3)
    p += axis * (m.bounds[0] @ axis - 1.0 - p @ axis)[:, None]
    return bool(m.ray.intersects_any(p, np.tile(axis, (5, 1))).any())


def read_board_step(path, id="board", name=None) -> Part | None:
    """The board in a STEP file as a Part in the file's own frame, or None for a file with one body. A big export takes a minute or two, once."""
    p = _read(os.path.abspath(path), os.path.getmtime(path))
    return None if p is None else replace(p, id=id, name=name or p.name, figures=dict(p.figures), mouths=list(p.mouths), component=dict(p.component), missing=list(p.missing), mates=list(p.mates))


@lru_cache(maxsize=8)
def _read(path, _when) -> Part | None:
    import manifold3d as m3
    import trimesh
    rows, specks = _solids(path)
    if len(rows) + specks < 2:
        return None
    ext = np.array([np.ptp(m.bounds, axis=0) for _, m in rows])
    flat = np.sort(ext, axis=1)
    b = int(np.argmax(np.where((flat[:, 0] > 0.3) & (flat[:, 0] < 4.0), flat[:, 1] * flat[:, 2], 0.0)))         # a board: wide and thin
    n = int(np.argmin(ext[b]))
    places = _screw_places(rows, b, n, os.path.basename(path))
    if any("why" not in h for h in (places["holes"].value if "holes" in places else ())) and (n != 2 or abs(rows[b][1].bounds[0][2]) > 1e-3):
        rows, n = _stood(rows, b, n)
        places = _screw_places(rows, b, n, os.path.basename(path))
    lo, hi = rows[b][1].bounds
    ks, ports, plugs, mates, total = [_closed(rows[b][1])], [], [], [], len(rows) + specks
    for i, (nm, m) in enumerate(rows):
        if i == b:
            continue
        kind = _kind(nm)
        if m.convex_hull.volume < SPECK and kind is None:
            specks += 1
            continue
        k = _closed(m)
        if k is None:
            continue
        ks.append(k)
        for gap, d in ((m.bounds[0][n] - hi[n], -1), (lo[n] - m.bounds[1][n], 1)):
            if 0 <= gap <= SOLDER:
                ks.append(k.translate((np.eye(3)[n] * d * (gap + 0.02)).tolist()))
        if kind is not None and not (kind[0] == "screen" and np.sort(np.ptp(m.bounds, axis=0))[1] < SCREEN):
            ports.append([kind, nm, m.bounds.copy(), [m]])
        elif _plug_kind(nm) is not None:
            plugs.append([_plug_kind(nm), nm, m.bounds.copy(), [m]])
        else:
            got = _socket(m, n, lo, hi)
            if got:
                mates.append(Mate(f"socket-{len(mates) + 1}", "header", got[0], np.round(got[1], 3).tolist(), False, np.round(got[2], 3).tolist(),
                                  source=Figure(len(got[2]), "cad", f"{os.path.basename(path)}: {nm}, {len(got[2])} holes")))
    whole = m3.Manifold.batch_boolean([k for k in ks if k is not None], m3.OpType.Add)
    bodies = sorted(whole.decompose(), key=lambda k: -k.volume())
    loose = [k for k in bodies[1:] if k.volume() <= 0.02 * bodies[0].volume()]
    kept, posts = [k for k in bodies if not any(k is q for q in loose)], []
    for k in kept[1:]:                                       # a socket whose legs were specks: a 1 mm post to the board, in room nothing else can use
        q = np.array(k.bounding_box()).reshape(2, 3)
        a, c = np.maximum(q[0], lo), np.minimum(q[1], hi)
        if all(c[x] - a[x] > 1.0 for x in range(3) if x != n):
            at = 0.5 * (a + c)
            u, v = at - 0.5, at + 0.5
            u[n], v[n] = min(q.mean(axis=0)[n], 0.5 * (lo[n] + hi[n])), max(q.mean(axis=0)[n], 0.5 * (lo[n] + hi[n]))
            posts.append(m3.Manifold.cube((v - u).tolist()).translate(u.tolist()))
    whole = m3.Manifold.batch_boolean(kept + posts, m3.OpType.Add).simplify(0.02)
    r = whole.to_mesh()
    shells = trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False).split(only_watertight=False)
    solid = trimesh.util.concatenate([q for q in shells if q.volume > 0])                       # voids shut inside a chip are filled
    part = Part("board", os.path.basename(path), "board", solid=solid)
    part.figures["size"] = Figure(np.round(np.ptp(solid.bounds, axis=0), 3).tolist(), "cad", f"{os.path.basename(path)}, {total} bodies")
    if specks + len(loose):
        part.figures["left out"] = Figure(f"{specks + len(loose)} small bodies", "assumed", f"solids under {SPECK:g} mm^3 or standing free in {os.path.basename(path)}: chip resistors and the like")
    part.figures.update({**places, "thickness": Figure(round(float(hi[n] - lo[n]), 3), "cad", os.path.basename(path))})
    part.mouths = _mouths(ports, lo, hi, n, os.path.basename(path))
    ports = [{"id": m.id, "at": list(m.centre), "direction": m.face} for m in part.mouths if m.connector]
    part.component = {"ports": ports} if ports else {}                       # where a lead ends; the mouth is where its plug comes in
    part.missing = [{"what": "watts", "why": "a STEP file says nothing of power, so no heat is checked", "ask": "How many watts does the whole board give off in use?"}]
    part.mates = mates + [Mate(f"{m.id}-plug", m.connector, m.face, m.centre, True, source=m.source) for m in _mouths(plugs, lo, hi, n, os.path.basename(path))]
    return part


def _mouths(ports, lo, hi, n, file):
    """A mouth for each port or button."""
    import trimesh
    from scipy.sparse.csgraph import connected_components
    from shapely.geometry import MultiPoint
    done = [list(p) for p in ports]
    while len(done) > 1:                                     # a switch's cap and legs are solids of their own, a millimetre apart
        box, kinds = np.array([p[2] for p in done]), [p[0] for p in done]
        near = np.array([0.05 if use == "look" else 1.0 for _, use in kinds])[:, None]
        meet = (box[:, None, 0] <= box[None, :, 1] + near[:, None]).all(-1)
        _, one = connected_components(meet & meet.T & [[p == q for q in kinds] for p in kinds])
        if len(groups := dict.fromkeys(one)) == len(done):
            break
        rows = [[p for p, q in zip(done, one) if q == g] for g in groups]
        done = [[*g[0][:2], np.array([np.min([p[2][0] for p in g], axis=0), np.max([p[2][1] for p in g], axis=0)]), [m for p in g for m in p[3]]] for g in rows]
    out, count = [], {}
    for (kind, use), nm, b, ms in done:
        inplane = [k for k in range(3) if k != n]
        gaps = [(b[0][k] - lo[k], k, 0) for k in inplane] + [(hi[k] - b[1][k], k, 1) for k in inplane]       # how far its outer face stands in from each edge
        gap, k, side = min(gaps)
        if use == "look" and not SIDEWAYS.search(nm) or use != "plug" and gap > EDGE:
            k, side = n, int(b.mean(axis=0)[n] > 0.5 * (lo[n] + hi[n]))
        elif gap > EDGE:
            continue                                         # a socket in the middle of the board is for a cable inside
        m = trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0]
        across = [q for q in range(3) if q != k]
        sign = 1 if side else -1
        V = np.asarray(m.vertices)
        cut = None
        for d in (0.4, 0.2, 0.8):
            s = m.section(np.eye(3)[k], np.eye(3)[k] * (b[side][k] - sign * d))
            if s is not None and len(s.vertices) > 2:
                cut = np.asarray(s.vertices)[:, across]
                break
        cut = V[np.abs(V[:, k] - b[side][k]) < 0.5][:, across] if cut is None else cut
        hull = MultiPoint(cut).convex_hull
        if hull.geom_type != "Polygon":
            continue
        q = np.asarray(hull.exterior.coords)[:-1]
        mid = 0.5 * (q.min(axis=0) + q.max(axis=0))
        c = np.zeros(3)
        c[across], c[k] = mid, b[side][k]
        count[kind] = count.get(kind, 0) + 1
        out.append(Mouth(f"{kind}-{count[kind]}" if count[kind] > 1 else kind, ("+" if side else "-") + "xyz"[k], np.round(c, 4).tolist(), np.round(q - mid, 4).tolist(),
                         connector=kind if use == "plug" else None, use=use,
                         source=Figure(kind, "cad" if kind == "screen" else "code", f"its name in {file}: {nm}")))
    return out


def kicad_mouths(board, file=None) -> list:
    """The mouths of what a person presses or sees on a KiCad board, from `kicad.read_board`'s own parts, in its frame: switches, lights, screens, eyes, and
    card slots it has no type for. What each is comes from its footprint's library and name, else its value. Each has its 3D model's section just behind its
    front where the board has the model, else its drawn outline; how high it stands is as sure as the part's `heightFrom`. The sockets are kicad.py's own."""
    import trimesh
    from shapely.geometry import MultiPoint, Polygon

    from .kicad import part_manifold
    from .portopenings import mouth_from
    file, out = file or os.path.basename(board["file"]), []
    edge = np.asarray(board["outline"], float)
    for p in board["parts"]:
        if (p.get("connector") or {}).get("type") or p["family"] in ("ic", "mlcc", "resistor", "inductor", "electrolytic", "crystal", "module"):
            continue
        lib, _, name = p["footprint"].rpartition(":")
        said = next((w for w in (name, p["value"]) if _kind(w)), None)
        kind, use = _kind(said) if said else (None, None)
        if kind is None and re.match(r"Button_Switch_|LED_|Display", lib) and not INSIDE.search(name):
            said, kind, use = p["footprint"], *(("switch", "press") if lib.startswith("B") else ("light", "look") if lib.startswith("L") else ("screen", "look"))
        plan = np.asarray(p["plan"], float)
        size = np.ptp(plan, axis=0)
        if kind is None or use == "plug" and kind != "microsd" or kind == "screen" and size.min() < SCREEN or p["family"] == "connector" and kind != "microsd":
            continue
        up, lo, hi = p["side"] == "top", plan.min(0), plan.max(0)
        gaps = [(lo[k] - edge[:, k].min(), k, 0) for k in (0, 1)] + [(edge[:, k].max() - hi[k], k, 1) for k in (0, 1)]
        gap, k, far = min(gaps)
        way = p.get("connector") or {}
        if use == "plug" and way.get("how") in ("contacts", "board edge", "brief") and way["out"][1] != "z":                  # a slot opens by its contacts, not to the nearest edge
            gap, k, far = next(g for g in gaps if g[1:] == ("xyz".index(way["out"][1]), int(way["out"][0] == "+")))
        if gap <= EDGE and (use == "plug" or SIDEWAYS.search(name) or gap < -0.2 and use == "press"):
            face = ("+" if far else "-") + "xy"[k]
        elif use == "plug":
            continue                                             # a card slot in the middle of the board is worked with the case open
        else:
            face = "+z" if up else "-z"
        source = Figure(kind, "cad" if kind == "screen" else "code", f"its name in {file}: {said}" + ("" if p["heightFrom"] != "assumed" else f"; it is taken to stand {p['height']:g} mm high"))
        m = None
        if p.get("_body") is not None:
            r = part_manifold(p, leads=False).to_mesh()
            try:
                m = mouth_from(trimesh.Trimesh(np.asarray(r.vert_properties)[:, :3], np.asarray(r.tri_verts), process=False), face, p["ref"], use=use)
            except ValueError:                                   # nothing of it just behind its front
                pass
        if m is None:
            if face[1] == "z":
                q = np.asarray((Polygon(plan).buffer(0) if len(plan) > 2 else MultiPoint(plan)).convex_hull.exterior.coords)[:-1]
                mid = (q.min(0) + q.max(0)) / 2
                c, q = [*mid, p["z"][1] if up else p["z"][0]], q - mid
            else:
                a, z = size[1 - k] / 2, (p["z"][1] - p["z"][0]) / 2
                c = [0.0, 0.0, sum(p["z"]) / 2]
                c[k], c[1 - k] = (hi if far else lo)[k], (lo[1 - k] + hi[1 - k]) / 2
                q = np.array([[-a, -z], [a, -z], [a, z], [-a, z]])
            m = Mouth(p["ref"], face, np.round(c, 4).tolist(), np.round(q, 4).tolist())
        out.append(replace(m, connector="microsd" if kind == "microsd" else None, use="reach" if kind == "microsd" else use, source=source))
    many = Counter(m.id for m in out)
    return [m if many[m.id] == 1 else replace(m, id=f"{m.id}-{i + 1}") for i, m in enumerate(out)]


def find(line, base_dir=None) -> Part | None:
    """The part of a line whose file is a STEP: a board with its parts on, or a single body as it is. None for a line with no such file."""
    f = getattr(line, "file", None)
    if not f or not str(f).lower().endswith((".step", ".stp")):
        return None
    path = f if os.path.isabs(f) else os.path.join(base_dir or "", f)
    if not os.path.isfile(path):
        return None
    kind = getattr(line, "kind", None) or "board"
    p = read_board_step(path, id=kind, name=line.name)
    if p is None:
        from .cadimport import load_part
        m = load_part(path, TOL).mesh
        p = Part(kind, line.name, kind, solid=m, figures={"size": Figure(np.round(np.ptp(m.bounds, axis=0), 3).tolist(), "cad", os.path.basename(path))})
    p.kind = kind
    return p
