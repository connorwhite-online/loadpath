"""Pictures of a one-render result. `look`: the render, the result through the same camera, taken apart, and each half looked into.
`edges`: every opening from outside and from inside, and every snap pocket, a few centimetres away. Whole-part pictures hid torn ones."""
import glob
import json
import os
import tempfile

import numpy as np

SHELL = {"base": (.42, .50, .56), "cover": (.75, .45, .28)}
PARTS = [(.10, .35, .20), (.75, .72, .62), (.25, .25, .28), (.55, .55, .6), (.2, .3, .55), (.6, .5, .2)]
SIZE = (1100, 825)


def _covers(normal) -> np.ndarray:
    """The unit vector out of the base, from a cut's `normal`: an axis ('-z'), or a tilted cut's three numbers."""
    if isinstance(normal, str):
        return np.eye(3)["xyz".index(normal[-1])] * (-1 if normal[0] == "-" else 1)
    return np.asarray(normal, float) / np.linalg.norm(normal)


def look(brief_path, result, out):
    """Write the sheet `out`; returns its path, or None when no half was delivered."""
    import trimesh
    from PIL import Image, ImageDraw, ImageFont

    from ...fastrender import render

    prod, load = os.path.join(result, "product"), lambda f: trimesh.load(f, force="mesh")          # noqa: E731
    with open(brief_path) as fh:
        brief = json.load(fh)
    with open(os.path.join(result, "exterior.json")) as fh:
        cam = json.load(fh)["camera"]
    halves = {}
    for h in SHELL:
        found = glob.glob(os.path.join(prod, f"design-{h}", f"*-{h}*.stl"))
        if found:
            halves[h] = load(max(found, key=os.path.getmtime))
    if not halves:
        return None
    with open(os.path.join(prod, "enclosure.json")) as fh:
        cut = json.load(fh)["split"]["cut"]
    home, side = cut["componentsIn"], _covers(cut["normal"])
    files = {c["id"]: os.path.join(prod, "cad", c["id"] + ".stl") for c in brief["components"]}
    parts = [(c, load(f), PARTS[i % len(PARTS)]) for i, (c, f) in enumerate(files.items()) if os.path.exists(f)]
    moved = lambda m, v: m.copy().apply_translation(v)          # noqa: E731

    def shot(items, **how):
        with tempfile.TemporaryDirectory() as tmp:
            f = os.path.join(tmp, "s.png")
            render(items, f, size=SIZE, background=(.93, .93, .92), **how)
            return Image.open(f).convert("RGB")

    def inside(h, full):
        """The half turned so that its open side faces up."""
        T = trimesh.geometry.align_vectors(side if h == "base" else -side, [0, 0, 1])
        items = [(halves[h], SHELL[h])] + [(m, q) for c, m, q in parts if full and home.get(c, "base") == h]
        return shot([(m.copy().apply_transform(T), q) for m, q in items], view=(50, -60))

    # the picture's field of view is across its long side, the renderer's up its height
    fov = np.degrees(2 * np.arctan(np.tan(np.radians(cam["fov"] / 2)) * min(1.0, cam["height"] / cam["width"])))
    step = side * 1.6 * max(np.ptp(m.vertices @ side) for m in halves.values())
    apart = [(moved(m, step * (0 if h == "base" else 1.35)), SHELL[h]) for h, m in halves.items()]
    apart += [(moved(m, step * (.55 if home.get(c, "base") == "base" else .8)), q) for c, m, q in parts]
    picture = Image.open(os.path.join(os.path.dirname(brief_path), brief["picture"])).convert("RGB")
    picture.thumbnail(SIZE)
    tiles = [("The render given", picture),
             ("The result, same camera", shot([(m, SHELL[h]) for h, m in halves.items()] + [(m, q) for _, m, q in parts], fov=float(fov),
                                              camera=tuple(np.array(cam[q]) for q in ("position", "look_at", "up")))),
             ("Taken apart", shot(apart, view=(12, -60)))]
    tiles += [(f"{h}, looking in", inside(h, False)) for h in halves] + [(f"{h} with its parts", inside(h, True)) for h in list(halves)[:1]]
    sheet, font = Image.new("RGB", (3 * SIZE[0], 2 * SIZE[1]), "white"), ImageFont.load_default(34)
    for i, (name, im) in enumerate(tiles):
        ImageDraw.Draw(im).text((24, 18), name, (30, 30, 30), font=font)
        sheet.paste(im, (i % 3 * SIZE[0], i // 3 * SIZE[1]))
    sheet.save(out)
    return out


def edges(result, out):
    """Write the close-ups; returns the path, or None when there is nothing to show."""
    import trimesh
    from PIL import Image, ImageDraw, ImageFont

    from ...fastrender import render

    prod, load = os.path.join(result, "product"), lambda f: trimesh.load(f, force="mesh")          # noqa: E731
    halves = {}
    for h in SHELL:
        found = glob.glob(os.path.join(prod, f"design-{h}", f"*-{h}*.stl"))
        if found:
            halves[h] = load(max(found, key=os.path.getmtime))
    if not halves:
        return None
    with open(os.path.join(prod, "enclosure.json")) as fh:
        split = json.load(fh)["split"]
    with open(os.path.join(result, "exterior.json")) as fh:
        openings = json.load(fh)["openings"]
    with open(os.path.join(result, "score.json")) as fh:
        read = {r["id"]: r for r in json.load(fh)["rows"].get("edges", {}).get("rims", [])}
    up = _covers(split["cut"]["normal"])                                                               # out of the base
    tiles, size = [], (700, 525)

    def near(items, at, toward, wide, name):
        toward = np.asarray(toward, float) / np.linalg.norm(toward)
        if toward[2] < 0:                                        # the renderer draws a ground: seen from below, the part is turned over
            over = np.diag([1.0, -1, -1])
            items = [(m.copy().apply_transform(np.block([[over, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])), q) for m, q in items]
            at, toward = over @ np.asarray(at), over @ toward
        lift = np.array([0, 0, 1.0]) if abs(toward[2]) < 0.9 else np.array([0, 1.0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            f = os.path.join(tmp, "s.png")
            render(items, f, size=size, fov=30, camera=(np.asarray(at) + toward * 2.4 * wide, np.asarray(at), lift), background=(.93, .93, .92))
            tiles.append((name, Image.open(f).convert("RGB")))

    said = lambda k: f" ({100 * read[k]['ragged']:.0f}% ragged)" if k in read else ""                   # noqa: E731
    for o in openings:
        if "lost" in o:
            continue
        ax = "xyz".index(o["face"][1])
        face = np.eye(3)[ax] * (1 if o["face"][0] == "+" else -1)
        wide, side = max(12.0, 1.3 * max(o["size"])), np.array([0, 0, 0.35]) if ax != 2 else np.array([0.2, -0.3, 0])
        near([(m, SHELL[h]) for h, m in halves.items()], o["centre"], face + side, wide, f"{o['id']}, outside{said(o['id'])}")
        for h, m in halves.items():                              # from inside, with the other half off
            c = np.array(o["centre"])
            if (np.abs(m.triangles_center - c) < np.r_[o["size"], 4].max() / 2 + 2).all(1).any():
                near([(m, SHELL[h])], c, -face + 0.9 * up * (1 if h == "base" else -1), wide, f"{o['id']}, inside, {h}")
    for s in (split.get("snaps") or {}).get("sites", []):
        h = "base" if s["hookOn"] == "cover" else "cover"
        for k, half in ((h, "pocket"), ("cover" if h == "base" else "base", "hook")):
            if k in halves:
                near([(halves[k], SHELL[k])], s["at"], up * (1 if k == "base" else -1) + 0.7 * np.asarray(s["inward"]), 13.0,
                     f"{s['id']}, {half}{said(s['id']) if half == 'pocket' else ''}")
    across = 4
    sheet, font = Image.new("RGB", (across * size[0], -(-len(tiles) // across) * size[1]), "white"), ImageFont.load_default(26)
    for i, (name, im) in enumerate(tiles):
        ImageDraw.Draw(im).text((16, 12), name, (30, 30, 30), font=font)
        sheet.paste(im, (i % across * size[0], i // across * size[1]))
    sheet.save(out)
    return out
