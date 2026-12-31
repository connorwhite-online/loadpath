"""
Render the sensor puck (after `sensor_puck.py --run`): the designer's
exterior with the parts as loadpath placed them, and the two halves it delivered.

    python examples/enclosure/render.py out/enclosure docs/images/enclosure/sensor-puck.png
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "docs"))

COLORS = {"board": (0.20, 0.55, 0.35), "usbc": (0.75, 0.75, 0.80), "battery": (0.20, 0.45, 0.85),
          "motor": (0.95, 0.55, 0.15), "door": (0.55, 0.35, 0.75)}


def main(argv=None):
    import trimesh
    from render3d import Scene

    argv = argv or sys.argv[1:]
    d, out = argv[0], argv[1]
    checks = json.load(open(os.path.join(d, "checks.json")))["parts"]
    half = {k: trimesh.load(os.path.join(d, f"design-{k}", os.path.basename(v["part"])), force="mesh") for k, v in checks.items()}
    ext = trimesh.load(os.path.join(d, "cad", "exterior.stl"), force="mesh")
    parts = {k: trimesh.load(os.path.join(d, "cad", f"{k}.stl"), force="mesh") for k in COLORS
             if os.path.exists(os.path.join(d, "cad", f"{k}.stl"))}
    from loadpath.spec import study_from_dict
    study = study_from_dict(json.load(open(os.path.join(d, "sensor-puck-base.study.json"))), base_dir=os.path.abspath(d))
    mass = sum(abs(m.volume) for m in half.values()) * study.material.density / 1000.0
    sf = min(v["verify"]["safetyFactor"] for v in checks.values())
    s = Scene(f"sensor puck: {mass:.1f} g {study.material.name.upper()}, exterior untouched, safety factor {sf:.1f}")
    view = (38, -58)
    p = s.panel("the designer's exterior, parts placed by loadpath", view=view)
    p.mesh(ext, opacity=0.15)
    for k, m in parts.items():
        p.mesh(m, color=COLORS[k])
    s.panel("the delivered base", view=(50, -58)).mesh(half["base"])
    over = half["cover"].copy()
    over.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    s.panel("the delivered cover, turned over", view=(50, -58)).mesh(over)
    s.render(out)
    print(out)
    return np.round(mass, 1)


if __name__ == "__main__":
    main()
