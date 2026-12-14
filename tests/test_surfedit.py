"""surfedit.py: editing a resurfaced part by its handles, on a 3 x 3 patch
of faces cut exactly (Geom segments) from one smooth bicubic bump, so the
seams start G2-exact and any residual after an edit is the edit's own."""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace   # noqa: E402

from loadpath import step as st                          # noqa: E402
from loadpath import surfacing as S                      # noqa: E402
from loadpath import surfedit as SE                      # noqa: E402


def _fixture(folder, n=3, poles=14):
    g = np.linspace(0, 1, poles)
    X, Y = np.meshgrid(g * 120, g * 120, indexing="ij")
    Z = 14 * np.exp(-(((X - 60) / 45) ** 2 + ((Y - 60) / 35) ** 2)) + 0.02 * X
    s = S.Surface(np.stack([X, Y, Z], -1), 3, 3)
    cuts = np.linspace(0, 1, n + 1)
    faces = []
    for i in range(n):
        for j in range(n):
            geom = s._build()
            geom.Segment(cuts[i], cuts[i + 1], cuts[j], cuts[j + 1])
            faces.append(BRepBuilderAPI_MakeFace(geom, 1e-6).Face())
    path = os.path.join(folder, "part.step")
    st.write_step(S.sew(faces, 1e-6), path, decimals=None)
    SE.write_handles(path)
    return path


def _hashes(model):
    return {i: hashlib.sha1(np.round(model.surface(i).poles, 9).tobytes()).hexdigest()
            for i in range(model.n)}


def test_handles_sidecar():
    with tempfile.TemporaryDirectory() as d:
        h = json.load(open(SE.handles_path(_fixture(d))))
        assert len(h["faces"]) == 9 and h["lines"]
        assert all(len(f["net"]) == 3 for f in h["faces"])


def test_crown_offset_refits_one_face():
    with tempfile.TemporaryDirectory() as d:
        path = _fixture(d)
        r = SE.edit_surface(d, [{"handle": "C:F004", "offset": 0.5}], os.path.join(d, "out"))
        assert r["ok"] and r["g2Held"] and not r["fullRefit"]
        assert r["facesRefit"] == ["F004"] and r["facesIdentical"] == 8
        before, after = SE._Model(st.read_step(path)), SE._Model(st.read_step(r["step"]))
        hb, ha = _hashes(before), _hashes(after)
        assert sum(hb[i] == ha[i] for i in range(9)) == 8
        assert r["g2"]["seam"]["after"]["G0"] < r["g2"]["limits"]["G0"]
        assert r["g2"]["seam"]["after"]["G1"] < r["g2"]["limits"]["G1"]


def test_section_radius_is_met():
    with tempfile.TemporaryDirectory() as d:
        _fixture(d)
        r = SE.edit_surface(d, [{"handle": "S:F004:u:0.5", "radius": 120.0}], os.path.join(d, "out"))
        assert r["ok"]
        rad = r["handlesChanged"][0]["radius"]
        assert abs(rad["got"] - 120.0) < 0.05 and rad["was"] < 100


def test_line_move_holds_g2_or_says_full_refit():
    with tempfile.TemporaryDirectory() as d:
        _fixture(d)
        r = SE.edit_surface(d, [{"handle": "L000", "move": [0, 0, 0.3]}], os.path.join(d, "out"))
        assert r["ok"] and r["g2Held"]
        assert r["fullRefit"] or r["facesIdentical"] > 0
        assert r["classa"]["after"]["fail"]["G0"] == 0 and r["classa"]["after"]["fail"]["kink"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("all surfedit tests passed")
