"""Modem Dream Recorder as an enclosure case: `python -m loadpath.evals.truth.dream_recorder OUT_DIR`.

Builds, from the two pinned shells (`dream-recorder-front`, `dream-recorder-back`), the exterior (the back shell's outer skin,
sealed with `envelope.seal_mesh` at 0.6 mm), the mouth where the front shell mates, the front as the given door, and
the briefs (`brief-pi-cradle.json` is the one that designs). Then: `loadpath enclosure OUT_DIR/brief-pi-cradle.json
--quick --run`. Run it from a normal working directory, not a network mount (numba caches next to the cwd).

Sources of every number: display 208 x 69.8 mm from Waveshare's 3D drawing STEP, 9.8 mm with PCB from its wiki FAQ;
Pi 5 85 x 56 mm, holes 58 x 49 mm at 3.5 mm from the edges (Raspberry Pi's mechanical drawing), 17.7 mm tall measured off
that drawing's side view at 1:1; stand-offs 15 mm and the Pi on the display's back from the assembly guide (steps 13-15).
ASSUMED: masses (Pi 5 + cooler 0.05 kg, display 0.19 kg, front 0.09 kg), a 200 g drop on every face, the Pi centred.
"""
import json
import os
import sys

import numpy as np


def build(out):
    import manifold3d as mf
    import trimesh

    from ... import envelope
    from . import fetch

    man = fetch.load_manifest()
    get = lambda i: trimesh.load(fetch.fetch(next(s for s in man["sources"] if s["id"] == i))[0])
    front, back = get("dream-recorder-front"), get("dream-recorder-back")
    front.apply_transform(np.diag([1, 1, -1, 1]))          # the front's rim mates on the back's z = 0 plane, screen face at z = -14.5
    if front.volume < 0:
        front.invert()
    union = trimesh.boolean.union([front, back], engine="manifold")
    sealed, rep = envelope.seal_mesh(union.vertices, union.faces, pitch=0.6)
    M = lambda t: mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
    box = lambda lo, hi: trimesh.creation.box(bounds=[lo, hi])
    mouth = box([33.1, 75.8, -1.0], [198.9, 148.8, 2.6])   # the back's own cavity mouth at z = 0 (section of the back shell)
    r = (M(sealed) - M(box([-20, 40, -20], [240, 180, 0.0])) - M(mouth)).to_mesh()
    os.makedirs(out, exist_ok=True)
    trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts).export(os.path.join(out, "exterior-with-mouth.stl"))
    mouth.export(os.path.join(out, "mouth.stl"))
    front.export(os.path.join(out, "front-door.stl"))
    cx, cy = 110.0, 111.75                                   # the front cavity's centre (section of the front shell)
    box([cx - 104, cy - 34.9, -12.7], [cx + 104, cy + 34.9, -2.9]).export(os.path.join(out, "display.stl"))
    z0 = -2.9 + 15.0
    box([cx - 42.5, cy - 28, z0], [cx + 42.5, cy + 28, z0 + 17.7]).export(os.path.join(out, "pi5-with-cooler.stl"))
    brief = {"name": "dream-recorder", "description": __doc__.split("\n\n")[0], "exterior": "exterior-with-mouth.stl", "skin": 2.0,
             "openings": [{"id": "front", "shape": "mouth.stl", "inward": "+z"}],
             "components": [
                 {"id": "display", "shape": "display.stl", "place": "given", "external": True, "mount": False, "mass": 0.19},
                 {"id": "pi", "shape": "pi5-with-cooler.stl", "place": "given", "mass": 0.05, "watts": 8.0,
                  "mount": {"type": "cradle", "side": "+z"}},
                 {"id": "front", "shape": "front-door.stl", "place": "given", "external": True, "mount": False, "mass": 0.09}],
             "assembly": ["pi", "display", "front"], "rest": "-z",
             "loads": {"drop": {"g": 200, "faces": ["-z", "+z", "-x", "+x", "-y", "+y"]}},
             "material": "pla", "process": "fdm", "minMember": 1.2, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 1.2}}
    with open(os.path.join(out, "brief-pi-cradle.json"), "w") as fh:
        json.dump(brief, fh, indent=1)
    return rep


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "dream-recorder-case"))
