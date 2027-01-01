"""Foundation Passport hardware wallet (CERN-OHL-S-2.0): 36 x 102 x 22 mm, a keypad, a display, two AAA cells behind a cover.

From the maker: housings, cover, spacer and battery holders at the frame their files share (the cover, the rear housing and
the front meet with no overlap); boards from their ODB++ fabrication data, outline and every part's place, size and height.
Fitted: the spacer 1.1 mm up, the first height at which it clears the rear housing (the 1 mm steel brackets sit in that gap);
each battery holder where it overlaps nothing; the cells between them.

As built: the rear housing is the frame. Two arches carry the cells from outside, four posts take the screws, and a moulded
spacer with a pocket per chip presses the board flat against the front. The cover only covers.

Assumed: board 0.8 mm thick (the front's pins end 0.9 mm above its seat), connectors without a height 1.5 mm, main board and display 25 g, camera 2 g with a module 8.5 mm square
(from the lens hole), holders 3 g, cells 11.5 g (AAA, IEC 60086: 10.5 x 44.5 at most, drawn 10.3 x 44.3); 300 g drops. The rear
housing is cast metal: read here as milled 6061. Left out: brackets, retainer, magnets, rubber keypad, clear window; 26 bad edges in
the rear housing's file are closed over holes of 0.2 mm or less.
"""
from __future__ import annotations

import math
import re

import numpy as np

from ...interiors import _manifold, box, minus, mouth, outer, solids, sound, union

_ASM = ("https://raw.githubusercontent.com/Foundation-Devices/passport-assembly/21c8763968f106c6c611c1c20d8914c71051750f/"
        "Mechanical%20Design%20Files/")
_PCB = ("https://raw.githubusercontent.com/Foundation-Devices/passport-electronics/f69d7ca24daf2933261ce89f13f7f60a2c596083/"
        "{}%20Board/Fabrication/ODB/odb/steps/pcb/")
FILES = {                                                        # id: (url, sha256, bytes)
    "front": (_ASM + "STEP%20Files/FD_1842300-H_Front-Housing.STEP",
        "64d285bd199d6b56e6a23ffdc1f8bb0638163030d233fe10617c1f2ac14a5cc7", 6098260),
    "spacer": (_ASM + "STEP%20Files/FD_1842312-A_Spacer.STEP",
        "05d118c7d93b9898003453ac6b0e86a2c2797c02a35cf68c05345925ae77a1bc", 1363166),
    "holder": (_ASM + "STEP%20Files/FD_1842308-D_Battery-PCB-Chassis.STEP",
        "bdad3e4b3ee102cb43073b1601a4b8e9c4b0086357f862cbc4dd5cac444cc4d3", 887126),
    "rear": (_ASM + "STL%20Files/FD_1842301-C_Rear-Housing.STL",
        "56cfebda3c9c77c24d5b29bded3a63fe8e754913df405d7cc8fbf151d07f2827", 47436084),
    "cover": (_ASM + "STL%20Files/FD_1842302-C_Rear-Cover.STL",
        "7b5d97658ba7ce9a2f9209e938232c30dd3eea854d73d9af882ef943747749cb", 7337684),
    "main-eda": (_PCB.format("Main") + "eda/data",
        "7e3dd9ac3281c965e06a80978bec9728f727c15fa51f9c7daf452995cfae8ae2", 592135),
    "main-bot": (_PCB.format("Main") + "layers/comp_%2B_bot/components",
        "d59a4b9550f5144920d3331ccd7dd613a2230194489bbf7ff86662101916726f", 172139),
    "main-profile": (_PCB.format("Main") + "profile",
        "1e7b86a83afe48d3f96477d6f6a7cd5d5d18c777392f450771285e5da2073b45", 1332),
    "battery-profile": (_PCB.format("Battery") + "profile",
        "d35919cd2fcb6e31aca4d0dbc74aea64164dd9292c5e1049ee355686c1d5b732", 2147),
}


def _file(key):
    from ...truth import fetch
    url, sha, n = FILES[key]
    return fetch.fetch({"id": "passport-" + key, "url": url, "sha256": sha, "bytes": n})[0]


def _outline(path):
    """The board's outline in mm: ODB++ `profile`, straight and arc segments."""
    from shapely import affinity
    from shapely.geometry import Polygon
    p, out = [], []
    for t in (line.split() for line in open(path, errors="replace")):
        if not t:
            continue
        if t[0] == "OB":
            p, kind = [tuple(map(float, t[1:3]))], t[3]
        elif t[0] == "OS":
            p.append(tuple(map(float, t[1:3])))
        elif t[0] == "OC":
            e, c, s = np.array(t[1:3], float), np.array(t[3:5], float), np.array(p[-1])
            a, b = math.atan2(*(s - c)[::-1]), math.atan2(*(e - c)[::-1])
            b += -2 * math.pi if t[5] == "Y" and b >= a - 1e-9 else 2 * math.pi if t[5] != "Y" and b <= a + 1e-9 else 0
            p += [tuple(c + np.linalg.norm(s - c) * np.array([math.cos(q), math.sin(q)])) for q in np.linspace(a, b, 16)[1:]]
        elif t[0] == "OE":
            out.append((kind, Polygon(p)))
    r = next(q for k, q in out if k == "I")
    for k, q in out:
        r = r.difference(q) if k == "H" else r
    return affinity.scale(r, 25.4, 25.4, origin=(0, 0))


def _boxes(eda, comps, default):
    """(x0, y0, x1, y1, height) in mm of every part of one side: package outline at the part's place, height from its data."""
    from shapely import affinity
    from shapely.geometry import box as rect
    pk, out = [], []
    for t in (line.split() for line in open(eda, errors="replace")):
        if t and t[0] == "PKG":
            pk.append(list(map(float, t[3:7])))
    for line in open(comps, errors="replace"):
        t = line.split()
        if t and t[0] == "CMP":
            h = re.search(r"1=([\d.]+)", line.split(";")[-1])
            h = float(h[1]) * 25.4 if h else 0.0
            q = affinity.translate(affinity.rotate(rect(*pk[int(t[1])]), -float(t[4]), origin=(0, 0)), float(t[2]), float(t[3]))
            out.append([*(25.4 * v for v in q.bounds), h if 0 < h < 1.59 or t[6][0] == "U" else default, t[6]])
        elif t and t[0] == "PRP" and t[1] == "Height" and (m := re.match(r"([\d.]+)(mm|inch)", line.split("'")[1])):
            out[-1][4] = float(m[1]) * (25.4 if m[2] == "inch" else 1.0)
    return [b for b in out if not b[5].startswith(("FID", "SW", "TP"))]


def _closed(m, reach=0.15):
    """The faces round each bad edge cut out, and the hole left closed by a fan."""
    import trimesh
    from scipy.spatial import cKDTree
    from ....cadimport import heal_mesh
    m.merge_vertices(digits_vertex=5)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m = max(m.split(only_watertight=False), key=lambda q: len(q.faces))
    u, c = np.unique(np.sort(m.edges, 1), axis=0, return_counts=True)
    if (c != 2).any():
        v = np.unique(u[c != 2])
        near = cKDTree(m.vertices[v]).query(m.triangles_center, distance_upper_bound=reach)[0] < reach
        m.update_faces(~(near | np.isin(m.faces, v).any(1)))
        m = max(m.split(only_watertight=False), key=lambda q: len(q.faces))
        m = heal_mesh(m)[0]
    k = _manifold(trimesh.Trimesh(m.vertices, m.faces)).simplify(0.01)
    if k.is_empty():
        raise ValueError(f"the housing does not close: {k.status()}")
    return k


def _clear(a, others, gap=0.25):
    """`a` less every place it runs into `others`, each opened by `gap`: where a part is drawn as its outline box or a
    pin's hole is not in the board's outline, the wall that is really there decides."""
    k = _manifold(a)
    for o in others:
        for q in (k ^ _manifold(o)).decompose():
            b = np.array(q.bounding_box())
            k -= _manifold(box(b[:3] - gap, b[3:] + gap))
    return sound(max(k.decompose(), key=lambda q: q.volume()))


def _stl(key, lo):
    import trimesh
    m = trimesh.load(_file(key), file_type="stl")
    m.apply_scale(25.4)
    k = _closed(m)
    return sound(k.translate([float(a - b) for a, b in zip(lo, k.bounding_box()[:3])]))


def build():
    import shapely
    import trimesh
    up = lambda m, z: m.apply_translation([0, 0, z])
    front, spacer, holder = (union(solids(_file(k))) for k in ("front", "spacer", "holder"))
    rear, cover = _stl("rear", (-16.76, -49.53, -16.38)), _stl("cover", (-17.98, -50.88, -15.37))
    up(spacer, 1.1)

    xy = np.array([-4.95, -38.1])                                                  # the board's frame to the housing's
    slab = lambda p, z0, z1: up(trimesh.creation.extrude_polygon(p, z1 - z0), z0)
    from shapely import affinity
    parts = _boxes(_file("main-eda"), _file("main-bot"), 1.5)
    main = [slab(affinity.translate(_outline(_file("main-profile")), *xy), 1.1, 1.9)]
    main += [box([x0 + xy[0], y0 + xy[1], 1.1 - h], [x1 + xy[0], y1 + xy[1], 1.15]) for x0, y0, x1, y1, h, _ in parts]
    main = union(main + [box([-13.6, 7.6, 1.8], [13.6, 43.4, 5.3])])                # the display on its foam, as large as its window
    main = _clear(main, [spacer, front])
    camera = union([box([-5.7, 33.2, -3.5], [5.7, 42.1, -1.9]), box([-4.25, 32.65, -12.6], [4.25, 41.15, -3.4]),
                    box([-5.5, 32.0, -2.0], [5.5, 38.3, -0.45])])
    cells = {f"cell-{k}": trimesh.creation.cylinder(5.15, segment=[[x, -22.15, -7.9], [x, 22.15, -7.9]], sections=64)
             for k, x in (("left", -9.0), ("right", 9.0))}
    cover = minus(cover, rear, *cells.values())      # drawn 0.04 mm into the housing, its two ribs 0.3 mm into the cells
    back = slab(_outline(_file("battery-profile")), 0.0, 1.0)
    back.apply_translation([0, 2.0, 0])                              # its contact pads over the holder's cups
    north = union([holder, back])
    north.apply_transform([[1, 0, 0, 0], [0, 0, 1, 31.0], [0, -1, 0, -8.0], [0, 0, 0, 1]])
    south = north.copy()
    south.apply_transform(np.diag([-1.0, -1, 1, 1]))

    plugs, polys = {}, []                                                          # the front's own holes, as it draws them
    for ring in _manifold(front).slice(5.8).to_polygons():
        p = shapely.Polygon(ring)
        polys += [p.buffer(0)] if 8 < p.area < 2000 else []
    plugs = {("window" if p.area > 900 else f"key-{i}"): slab(p, 3.9, 8.0)
             for i, p in enumerate(sorted(polys, key=lambda p: -p.area)) if p.bounds[1] > -48 and p.bounds[3] < 45}
    plugs["lens"] = trimesh.creation.cylinder(2.35, segment=[[0, 36.86, -17.5], [0, 36.86, -13.0]], sections=48)
    plugs["card"] = mouth(union([front, rear, cover]), "y", 50.0, (-9.0, -3.0), (9.0, 3.0), 47.5, 53.0)
    ext = minus(outer([front, rear, cover], list(plugs.values())), *plugs.values())
    comps = {"main": main, "camera": camera, **cells, "holder-north": north, "holder-south": south}
    mass = {"main": 0.025, "camera": 0.002, "cell-left": 0.0115, "cell-right": 0.0115, "holder-north": 0.003, "holder-south": 0.003}
    side = lambda k: "-z" if k == "window" or k.startswith("key") else "+z" if k == "lens" else "-y"
    brief = {
        "name": "passport",
        "description": "A pocket device to mould in two halves: keep the outside, hold the board and its display behind the window, "
                       "two AAA cells between their holders, and the camera at its hole. The cells must come out for a change.",
        "exterior": "exterior.stl", "skin": 1.0,
        "openings": [{"id": k, "shape": k + ".stl", "inward": side(k)} for k in plugs],
        "components": [{"id": k, "shape": k + ".stl", "mass": mass[k], "rotate": "none", "margin": 0.2,
                        **({"place": "given"} if k in ("main", "camera") else {}),
                        **({"through": {"main": ["window", "card"], "camera": ["lens"]}[k]} if k in ("main", "camera") else {})} for k in comps],     # the window and the lens set these
        "split": {"normal": "z", "search": "flat", "screws": {"from": "-z", "size": "M2"}}, "rest": "-z",      # the maker's go in from the back
        "loads": {"drop": {"g": 300, "faces": ["-z", "+z", "-x", "+x", "-y", "+y"]}},
        "material": "pa12", "process": "mjf", "minMember": 0.8, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 0.5}}
    metal = {"process": "milling", "material": "6061-t6", "accuracy": 0.05}
    product = {
        "name": "passport-original", "exterior": "../exterior.stl",
        "parts": [{"id": "front", "shape": "front.stl", **metal}, {"id": "rear", "shape": "rear.stl", **metal, "held": "screw"},
                  {"id": "spacer", "shape": "spacer.stl", **metal}, {"id": "cover", "shape": "cover.stl", **metal, "held": "magnet"}],
        "components": [{"id": k, "shape": f"../{k}.stl", "mass": mass[k],
                        **({"held": "plug"} if k == "camera" else {}),
                        **({"held": "screw"} if k.startswith("holder") else {})} for k in comps],
        "openings": []}
    return brief, {"exterior": ext, **plugs, **comps}, {"front": front, "rear": rear, "spacer": spacer, "cover": cover}, product
