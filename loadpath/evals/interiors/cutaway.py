"""Builds of one product cut open on the same plane, drawn from the same camera, one under the other.

    python -m loadpath.evals.interiors.cutaway OUT.png y=8 + "The maker's|front.stl,back.stl|board.stl,cell.stl" "loadpath|..."

`y=8 +`: cut at y = 8 mm and keep the side above it. Each build is `title|printed parts|components`; cut plastic is drawn
orange, so its thickness reads at a glance. Needs `pip install loadpath[raytrace]`.
"""
from __future__ import annotations

import os
import sys

import numpy as np

PLASTIC, CUT = (0.80, 0.80, 0.82), (0.93, 0.45, 0.20)
PARTS = [(0.10, 0.42, 0.25), (0.25, 0.45, 0.75), (0.15, 0.15, 0.17), (0.85, 0.7, 0.2), (0.55, 0.3, 0.6), (0.4, 0.6, 0.6)]


def half(mesh, axis: int, at: float, sign: float):
    """The kept side as (cut face, the rest)."""
    import trimesh

    from . import _manifold
    n = [0.0, 0.0, 0.0]
    n[axis] = sign
    k = _manifold(mesh)
    if k.is_empty():
        raise ValueError(f"the mesh is not closed: {k.status()}")
    r = k.trim_by_plane(n, sign * at).to_mesh()
    m = trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False)
    on = (np.abs(m.triangles[:, :, axis] - at) < 1e-4).all(1)
    face, rest = m.copy(), m
    face.update_faces(on)
    rest.update_faces(~on)
    return face, rest


def cutaway(out: str, builds: list, axis: int, at: float, sign: float, size=(1500, 900)) -> str:
    """`builds`: (title, printed part paths, component paths)."""
    import tempfile

    import trimesh
    from PIL import Image, ImageDraw, ImageFont

    from ...fastrender import render
    view = [(18, 208 if sign > 0 else -28), (22, -68 if sign > 0 else 68), (55, -65)][axis]
    sheet = Image.new("RGB", (size[0], size[1] * len(builds)), "white")
    for i, (title, printed, parts) in enumerate(builds):
        bodies = []
        for paths, colours in ((parts, None), (printed, (CUT, PLASTIC))):
            for j, p in enumerate(paths):
                cut = half(trimesh.load(p, force="mesh"), axis, at, sign)
                bodies += [(m, c) for m, c in zip(cut, colours or [PARTS[j % len(PARTS)]] * 2) if len(m.faces)]
        with tempfile.TemporaryDirectory() as d:
            render(bodies, os.path.join(d, "v.png"), size=size, view=view)
            im = Image.open(os.path.join(d, "v.png")).convert("RGB")
        ImageDraw.Draw(im).text((30, 22), title, fill=(30, 30, 30), font=ImageFont.load_default(30))
        sheet.paste(im, (0, size[1] * i))
    sheet.save(out)
    return out


if __name__ == "__main__":
    rows = [(r.split("|") + [""])[:3] for r in sys.argv[4:]]
    where, side = sys.argv[2], sys.argv[3]
    print(cutaway(sys.argv[1], [(t, p.split(","), [c for c in k.split(",") if c]) for t, p, k in rows],
                  "xyz".index(where[0]), float(where[2:]), 1.0 if side == "+" else -1.0))
