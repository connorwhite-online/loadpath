"""
The exterior intake (loadpath/exterior.py): a broken, generated-style mesh,
an SDF function and a build123d-free B-rep all come out one clean closed
skin; SDF grids go out and back in as a study shape; handoff takes a
generated GLB as its exterior. About a minute.

Run: `python3 tests/test_exterior.py`
"""
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "tutorials" / "generated-exterior"))

from loadpath.exterior import _Dist, load_exterior, save_sdf  # noqa: E402
from loadpath.schema import lint  # noqa: E402
from loadpath.shapes import shape_from_spec  # noqa: E402

_DIR = tempfile.mkdtemp()


def test_defects_ignore_payload():
    import trimesh
    from loadpath.exterior import _defects

    class Payload:
        def __deepcopy__(self, memo):
            raise AssertionError("copied source payload into component")

    a = trimesh.creation.box()
    b = a.copy().apply_translation([2, 0, 0])
    b.invert()
    mesh = trimesh.util.concatenate([a, b])
    mesh.metadata["raw"] = Payload()
    defects = _defects(mesh)
    assert defects["bodies"] == 2 and defects["invertedBodies"] == 1
    assert "raw" in mesh.metadata


def _standin():
    """The broken stand-in (docs/tutorials/generated-exterior/generated_standin.py) at a
    coarse pitch, and the true shape in the frame the intake puts it in."""
    import generated_standin as gs
    clean = gs.clean_mesh(pitch=0.6)
    broken = gs.break_it(clean)
    path = os.path.join(_DIR, "generated.glb")
    broken.export(path)
    lo, hi = clean.bounds
    clean.vertices -= np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
    return path, clean


def _check_wrap(method, p95_max):
    path, truth = _standin()
    size = float(truth.extents.max())
    e = load_exterior(path, size=size, skin=1.2, pitch=0.5, method=method)
    r = e.report
    assert r["defects"]["watertight"] is False and r["defects"]["bodies"] > 3, r["defects"]
    assert e.mesh.is_watertight and len(e.mesh.split(only_watertight=False)) == 1
    assert r["wrap"]["method"] == method
    # unit scale and Y-up in, mm and Z-up out, on z = 0
    assert np.allclose(e.mesh.extents, truth.extents, atol=1.5 * 0.5), (e.mesh.extents, truth.extents)
    assert abs(e.mesh.bounds[0][2]) < 1e-6
    d = _Dist(truth, 0.1)(e.mesh.vertices)
    assert np.percentile(d, 95) < p95_max, np.percentile(d, [50, 95, 99])
    # the holes were found, the debris dropped
    assert r["defects"]["boundaryEdges"] > 0
    if method == "winding":     # (the flood erodes debris a couple of cells across away)
        assert len(r["droppedBodies"]) >= 4
    # the thin button rim and lanyard loop are found
    cap = r["capacity"]
    assert cap["cavityShare"] > 0.5 and cap["thinRegions"], cap
    centres = np.array([t["center"] for t in cap["thinRegions"][:3]])
    assert (centres[:, 0] < -30).any(), centres          # the lanyard loop, off the back
    return e


def test_wrap_flood():
    _check_wrap("flood", 1.25 * 0.5)    # the flood: within about a pitch; the winding number: a fraction of one


def test_wrap_winding():
    try:
        import igl  # noqa: F401
    except ImportError:
        print("  (libigl not installed: skipped)")
        return
    _check_wrap("winding", 0.25)


def test_sdf_function_and_roundtrip():
    def ellipsoid(P):
        return (np.linalg.norm(np.asarray(P) / np.array([30.0, 20.0, 10.0]), axis=1) - 1.0) * 10.0
    e = load_exterior(ellipsoid, pitch=0.5)
    assert e.report["kind"] == "sdf-function" and e.mesh.is_watertight
    v = 4 / 3 * np.pi * 30 * 20 * 10
    assert abs(e.mesh.volume - v) / v < 0.01, e.mesh.volume
    assert np.allclose(e.mesh.extents, [60, 40, 20], atol=0.3)
    # out as a grid, back in as a study shape
    npz = os.path.join(_DIR, "ellipsoid.sdf.npz")
    save_sdf(e.mesh, npz, pitch=0.5)
    spec = {"type": "sdf", "path": "ellipsoid.sdf.npz"}
    g = shape_from_spec(spec, _DIR)
    d = g.sdf(np.array([[0, 0, 0], [29.0, 0, 0], [31.0, 0, 0], [0, 0, 11.0]]))
    assert d[0] < -9 and -1.5 < d[1] < -0.5 and 0.5 < d[2] < 1.5 and 0.5 < d[3] < 1.5, d
    assert abs(g.mesh().volume - v) / v < 0.02
    st = {"designSpace": spec, "supports": [{"shape": {"type": "box", "min": [-31, -21, -11], "max": [-29, 21, 11]}}],
          "loadCases": [{"loads": [{"shape": {"type": "sphere", "center": [29, 0, 0], "r": 2}, "force": [0, 0, -10]}]}],
          "material": "pla"}
    assert not [x for x in lint(st, "study") if x["level"] == "error"], lint(st, "study")


def test_clean_mesh_is_untouched():
    import trimesh
    m = trimesh.creation.box((40, 30, 12))
    path = os.path.join(_DIR, "box.stl")
    m.export(path)
    e = load_exterior(path)
    assert "wrap" not in e.report and e.report["result"]["place"] == "keep"
    assert np.allclose(e.mesh.bounds, m.bounds)
    assert not e.report["warnings"]
    # metres flagged
    m2 = trimesh.creation.box((0.04, 0.03, 0.012))
    p2 = os.path.join(_DIR, "box_m.stl")
    m2.export(p2)
    assert any("unit scale or metres" in w for w in load_exterior(p2).report["warnings"])
    e3 = load_exterior(p2, scale=1000)
    assert np.allclose(e3.mesh.extents, [40, 30, 12])


def test_draco_glb_instances():
    """Decode each primitive before placing its instances, even without textures."""
    import trimesh
    from unittest.mock import patch
    from loadpath.exterior import load_mesh
    try:
        import DracoPy  # noqa: F401
    except ImportError:
        print("  (DracoPy not installed: skipped)")
        return
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box(), geom_name="panel")
    scene.graph.update(frame_to="other", geometry="panel", translation=[3, 0, 0])
    path = Path(_DIR) / "instances.glb"
    path.write_bytes(trimesh.exchange.gltf.export_glb(scene, extension_draco=True))
    m = load_mesh(path)
    assert len(m.faces) == 24 and m.is_watertight and m.body_count == 2
    assert np.allclose(m.bounds, [[-0.5, -0.5, -0.5], [3.5, 0.5, 0.5]])
    with patch.dict(sys.modules, {"DracoPy": None}):
        with np.testing.assert_raises_regex(ValueError, "DracoPy"):
            load_mesh(path)


def test_seam_split_glb_is_one_body():
    """A GLB splits a vertex at every texture seam: a sphere at a
    generator's scale with its UVs cut at every face is 320 bodies to
    trimesh's own weld, and one closed body of genus 0 (what resurface's
    seal tests) welded by position. What the file stores apart stays apart."""
    import trimesh
    from loadpath.exterior import _weld
    from loadpath.resurface import _raw_mesh
    s = trimesh.creation.icosphere(subdivisions=2, radius=0.15)      # unit scale, as generators export
    s.unmerge_vertices()
    s.visual = trimesh.visual.TextureVisuals(uv=np.random.default_rng(0).random((len(s.vertices), 2)))
    path = os.path.join(_DIR, "seams.glb")
    s.export(path)
    raw = trimesh.load(path, force="mesh", process=False)
    raw.merge_vertices()
    assert raw.body_count == len(s.faces), raw.body_count
    m = _raw_mesh(path, 100, None, None)
    assert m.is_watertight and m.body_count == 1 and m.euler_number == 2, (m.body_count, m.euler_number)
    # every mesh read in the package goes through the same weld (study mesh shapes, MCP, the CLI loads)
    from loadpath.exterior import load_mesh
    from loadpath.shapes import shape_from_spec
    lm = load_mesh(path)
    assert lm.is_watertight and lm.body_count == 1 and lm.euler_number == 2, (lm.body_count, lm.euler_number)
    assert shape_from_spec({"type": "mesh", "path": path}).mesh.body_count == 1
    e = load_exterior(path, size=100, wrap="never")                  # clean: neither refused nor wrapped
    assert "wrap" not in e.report and e.report["defects"]["bodies"] == 1, e.report["defects"]
    # one float32 step apart is two vertices; -0 and +0 are one
    x = float(np.nextafter(np.float32(0.15), np.float32(1.0)))
    t = trimesh.Trimesh([[0.15, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [x, 0, 0], [-0.0, 0.1, 0], [0, 0, -0.1]],
                        [[0, 1, 2], [3, 4, 5]], process=False)
    assert len(_weld(t).vertices) == 5


def test_mesh_file_loaders_weld_by_position():
    """A box GLB with its own UVs at every triangle's corners is 12 bodies
    to trimesh's own load; the loaders that make a topology decision (the
    study mesh shape, load_brep, the MCP tools, the CLI's part loads) read
    one closed body. Two boxes written touching along an edge still read as
    written (two closed bodies), and an STL reads bit for bit as trimesh's
    processed load. A second."""
    import contextlib
    import io

    import trimesh
    from loadpath.__main__ import main as cli
    from loadpath.brepio import load_brep
    from loadpath.exterior import load_mesh
    from loadpath.mcp_server import _load_mesh

    box = trimesh.creation.box((20, 20, 20))
    box.unmerge_vertices()
    box.visual = trimesh.visual.TextureVisuals(uv=np.random.default_rng(1).random((len(box.vertices), 2)))
    path = os.path.join(_DIR, "uvbox.glb")
    box.export(path)
    assert trimesh.load(path, force="mesh").body_count == 12
    for name, m in [("load_mesh", load_mesh(path)), ("shape", shape_from_spec({"type": "mesh", "path": path}).mesh),
                    ("load_brep", load_brep(path).mesh), ("mcp", _load_mesh(path))]:
        assert m.is_watertight and m.body_count == 1 and m.euler_number == 2, (name, m.body_count)
        assert abs(m.volume - 8000.0) < 1e-6, (name, m.volume)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli(["slices", path, "--layer", "2", "--hatch", "0", "--out", os.path.join(_DIR, "uvbox.cli")])
    assert code == 0 and "not closed" not in buf.getvalue(), buf.getvalue()

    a = trimesh.creation.box((10, 10, 10))
    a.apply_translation((5, 5, 5))
    b = a.copy()
    b.apply_translation((10, 10, 0))               # meets a along the edge x = y = 10
    two = trimesh.Trimesh(np.vstack([a.vertices, b.vertices]), np.vstack([a.faces, b.faces + len(a.vertices)]),
                          process=False)
    path = os.path.join(_DIR, "edge-boxes.ply")
    two.export(path)
    m = shape_from_spec({"type": "mesh", "path": path}).mesh
    assert m.is_watertight and m.body_count == 2 and abs(m.volume - 2000.0) < 1e-6, (m.body_count, m.volume)
    assert len(m.vertices) == 16

    s = trimesh.creation.icosphere(subdivisions=3, radius=25.0)
    s.apply_translation((3.0, -7.5, 40.0))
    path = os.path.join(_DIR, "sphere.stl")
    s.export(path)
    ours, theirs = load_mesh(path), trimesh.load(path, force="mesh")
    assert ours.vertices.dtype == theirs.vertices.dtype and np.array_equal(ours.vertices, theirs.vertices)
    assert np.array_equal(ours.faces, theirs.faces)
    # what the file stores apart stays apart at a generator's unit scale:
    # trimesh's processed load (its merge rounds to 1e-8) fuses one float32
    # step at 0.01
    x = float(np.nextafter(np.float32(0.01), np.float32(1.0)))
    t = trimesh.Trimesh([[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01], [x, 0, 0], [0, -0.01, 0], [0, 0, -0.01]],
                        [[0, 1, 2], [3, 4, 5]], process=False)
    path = os.path.join(_DIR, "step-apart.ply")
    t.export(path)
    assert len(trimesh.load(path, force="mesh").vertices) == 5
    assert len(load_mesh(path).vertices) == 6


def test_handoff_takes_a_generated_exterior():
    """A generated pad exterior (a GLB at unit scale, Y-up, with a hole
    torn in it) through handoff: the wrap is in the report, the study's
    exterior is the clean skin."""
    import manifold3d as m3d
    import trimesh
    from loadpath.handoff import handoff

    def stl(name, man):
        mm = man.to_mesh()
        tm = trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts))
        p = os.path.join(_DIR, name)
        tm.export(p)
        return p, tm
    box = m3d.Manifold.cube((30, 30, 10)).translate((-15, -15, 0))
    hole = m3d.Manifold.cube((16, 16, 3)).translate((-8, -8, -1))
    _, ext = stl("pad.stl", box - hole)
    ext = ext.subdivide().subdivide().subdivide()
    keep = np.linalg.norm(ext.triangles_center - np.array([10.0, 3.0, 10.0]), axis=1) > 2.5   # a hole in the top
    g = trimesh.Trimesh(ext.vertices, ext.faces[keep])
    g.vertices = g.vertices / 30.0
    g.vertices = g.vertices @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float).T     # z up -> y up
    glb = os.path.join(_DIR, "pad.glb")
    g.export(glb)
    mouth, _ = stl("mouth.stl", hole)
    flap, _ = stl("flap.stl", m3d.Manifold.cube((15.6, 15.6, 2.0)).translate((-7.8, -7.8, 0)))
    sw, _ = stl("switch.stl", m3d.Manifold.cube((4, 4, 2)).translate((-2, -2, 2)) +
                m3d.Manifold.cylinder(1.0, 1.0, 1.0, 32).translate((0, 0, 4)))
    b = {"name": "generated-pad", "exterior": {"path": glb, "size": 30, "place": "center", "pitch": 0.25},
         "skin": 1.0, "openings": [mouth], "material": "tpu88a",
         "components": [{"id": "flap", "shape": flap, "role": "seat"},
                        {"id": "switch", "shape": sw, "role": "switch", "installedOn": "flap"}],
         "switch": {"unit": "gf", "trigger": 65, "travel": 0.25, "gap": 0.4,
                    "presses": [{"at": [0, 0], "max": 300, "min": 100}]}}
    assert not [x for x in lint(b, "handoff") if x["level"] == "error"], lint(b, "handoff")
    r = handoff(b)
    rep = r["report"]
    assert not rep["lint"], rep["lint"]
    ix = rep["intake"]["exterior"]
    assert ix["wrap"]["patched"]["area"] > 0 and ix["result"]["watertight"], ix
    assert "capacity" in ix
    assert r["study"]["designSpace"]["path"].endswith(".handoff.stl")
    out = trimesh.load(r["study"]["designSpace"]["path"])
    assert out.is_watertight and np.allclose(out.bounds, [[-15, -15, 0], [15, 15, 10]], atol=0.3), out.bounds
    assert rep["plunger"]["tip"][2] > 5.0


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(json.dumps({"failed": failed, "of": len(tests)}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
