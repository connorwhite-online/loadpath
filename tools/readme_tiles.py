"""
Remake the README's generated-part pictures that have no script of their own.

    python tools/readme_tiles.py duct [--out DIR]
    python tools/readme_tiles.py heat-exchanger [--out DIR]
    python tools/readme_tiles.py energy-absorber [--out DIR]     # about 7 minutes

Each writes its picture into docs/images/readme/ (or --out) from a fresh run of
the library, cropped and sized as README.md uses it. Called by
tools/refresh_pictures.py; look at every result close up before it replaces the
old one. Needs Node with Playwright's Chromium (docs/render3d.py).

Assumed, as when the tiles were first made (2026-12-31): the duct is a round 45 mm
to rectangular 70 x 30 mm air duct at 600 L/min for FDM; the heat exchanger is the
gallery's cylinder counterflow core (30 mm wide, 50 mm long, 9 mm gyroid cells, 1 mm
walls) built for SLS at a 0.22 mm grid; the absorber is examples/impact/end_stop.py's
corner bumper, graded along z.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "docs")]

DUCT = {"ports": [{"center": [0, 0, 0], "direction": [0, 0, -1], "diameter": 45},
                  {"center": [150, 0, 110], "direction": [1, 0, 0], "size": [70, 30], "across": [0, 1, 0]}],
        "flow": 600, "medium": "air", "process": "fdm"}


def _crop(src, dst, width, pad=20):
    from PIL import Image, ImageChops

    im = Image.open(src).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).point(lambda v: 255 if v > 8 else 0).getbbox()
    l, t, r, b = box
    im = im.crop((max(l - pad, 0), max(t - pad, 0), r + pad, b + pad))
    if im.width > width:
        im = im.resize((width, round(width * im.height / im.width)), Image.LANCZOS)
    im.save(dst, optimize=True)
    return dst


def duct(out):
    import trimesh
    from render3d import Scene

    with tempfile.TemporaryDirectory() as tmp:
        spec = os.path.join(tmp, "duct.json")
        with open(spec, "w") as fh:
            json.dump(DUCT, fh)
        stl = os.path.join(tmp, "duct.stl")
        subprocess.run([sys.executable, "-m", "loadpath", "duct", spec, "--out", stl], check=True, stdout=subprocess.DEVNULL)
        m = trimesh.load(stl)
        assert m.is_watertight, "the duct mesh is not watertight"
        s = Scene("", panel_size=(1100, 800))
        s.panel("", view=(24, -38)).mesh(m)
        raw = s.render(os.path.join(tmp, "duct.png"))
        return _crop(raw, os.path.join(out, "duct.png"), 1100)


def heat_exchanger(out, step=0.22):
    import gallery

    name, _cap, spec, _st, normal = [h for h in gallery.HEATX if h[0] == "cylinder-counterflow"][0]
    spec = {**spec, "process": "sls"}
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "heatx"))
        gallery.IMAGES = tmp
        raw = gallery.render_heatx(name, spec, step, normal)
        from PIL import Image

        im = Image.open(raw).convert("RGB")
        w, h = im.size
        # panels 2 and 3 of 4: the part cut open, then both fluids cut at the same plane
        mid = os.path.join(tmp, "mid.png")
        im.crop((int(w * 0.29), int(h * 0.115), int(w * 0.74), h)).save(mid)
        return _crop(mid, os.path.join(out, "heat-exchanger.png"), 1600)


def energy_absorber(out):
    import trimesh
    from render3d import Scene

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, os.path.join(ROOT, "examples", "impact", "end_stop.py"), "--out", tmp, "--no-to"],
                       check=True)
        m = trimesh.load(os.path.join(tmp, "end-stop-graded.stl"))
        assert m.is_watertight, "the bumper mesh is not watertight"
        s = Scene("", panel_size=(1000, 760))
        s.panel("", view=(28, -42)).mesh(m)
        raw = s.render(os.path.join(tmp, "absorber.png"))
        with open(os.path.join(tmp, "summary.json")) as fh:
            rows = json.load(fh)["rows"]
        print("numbers beside the picture:", {k: (v["mass_g"], v["peakForce"]) for k, v in rows.items() if "peakForce" in v})
        return _crop(raw, os.path.join(out, "energy-absorber.png"), 1100)


TILES = {"duct": duct, "heat-exchanger": heat_exchanger, "energy-absorber": energy_absorber}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tile", choices=sorted(TILES))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "images", "readme"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    print(TILES[a.tile](a.out))


if __name__ == "__main__":
    main()
