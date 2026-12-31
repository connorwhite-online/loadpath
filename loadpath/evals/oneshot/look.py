"""Pictures of a one-render result: the render, the result through the same camera, taken apart, and each half looked into."""
import glob
import json
import os
import tempfile

import numpy as np

SHELL = {"base": (.42, .50, .56), "cover": (.75, .45, .28)}
PARTS = [(.10, .35, .20), (.75, .72, .62), (.25, .25, .28), (.55, .55, .6), (.2, .3, .55), (.6, .5, .2)]
SIZE = (1100, 825)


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
    home, k, side = cut["componentsIn"], "xyz".index(cut["normal"][-1]), -1 if cut["normal"][0] == "-" else 1          # the cover's side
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
        v = np.zeros(3)
        v[k] = side if h == "base" else -side
        T = trimesh.geometry.align_vectors(v, [0, 0, 1])
        items = [(halves[h], SHELL[h])] + [(m, q) for c, m, q in parts if full and home.get(c, "base") == h]
        return shot([(m.copy().apply_transform(T), q) for m, q in items], view=(50, -60))

    # the picture's field of view is across its long side, the renderer's up its height
    fov = np.degrees(2 * np.arctan(np.tan(np.radians(cam["fov"] / 2)) * min(1.0, cam["height"] / cam["width"])))
    step = np.zeros(3)
    step[k] = side * 1.6 * max(m.extents[k] for m in halves.values())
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
