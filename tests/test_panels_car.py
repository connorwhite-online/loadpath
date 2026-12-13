"""benchmarks/panels_car.py: the panel-mode eval's table and gates, on a
report written here and a STEP of two flat faces (100 x 50 and 40 x 20 mm)
read back. Faces trimmed to their panels pass; a face over twice its
panel's area fails, naming it; a skin share below the bound fails; the
demotion whys' worst "own edge off" and "surface off its loop" are read; a
face longer than the box round the parts is listed. The real-car run is
.github/workflows/panels-car.yml (docs/RESURFACE.md, Panels)."""
import json
import os
import tempfile

from loadpath.benchmarks import panels_car as pc


def _step(path, sizes):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pln

    from loadpath.panels import _write_step
    _write_step([BRepBuilderAPI_MakeFace(gp_Pln(), 0.0, a, 0.0, b).Face() for a, b in sizes], ["a", "b"], path)


def _report(areas, share=0.9):
    whys = ["the surface runs 71.2 mm off its loop at the loop's own parameters; the panel's own edge lies 108.3 mm "
            "off it at the edge's own parameters (max 109.4)",
            "the surface runs 234.1 mm off its loop at the loop's own parameters; the panel's own edge lies 2.6 mm off it"]
    return {"panels": [{"name": n, "area": a} for n, a in zip("ab", areas)],
            "parts": [{"name": f"p{k}", "kind": "unmeshable", "area": 10.0, "lo": [0, 0, 0], "hi": [60, 30, 10],
                       "why": w} for k, w in enumerate(whys)],
            "skin": {"share": share, "pass": share > 0.5, "largest": "a", "largestKind": "panel"},
            "shapeGate": {"lostP99": 0.4, "ratio": 2.0, "limit": 6.67, "pass": True},
            "quality": {"shutLines": 1, "joins": 0, "continuous": 1, "panelsClassA": 1},
            "stages": {"read": 1.0, "fit": 2.5}, "seconds": 3.5}


def _run(areas, share=0.9):
    with tempfile.TemporaryDirectory() as d:
        step, js = os.path.join(d, "car.step"), os.path.join(d, "car.json")
        _step(step, [(100.0, 50.0), (40.0, 20.0)])
        rep = dict(_report(areas, share), step=step)
        with open(js, "w") as f:
            json.dump(rep, f)
        return pc.measure(rep, pc.step_faces(step)), pc.main([js])


def test_faces_trimmed_to_their_panels_pass():
    m, code = _run([5000.0, 800.0])
    assert code == 0 and pc.failures(m) == []
    assert abs(m["stepArea"] - 5800.0) < 1e-6 and abs(m["worstRatio"][0] - 1.0) < 1e-9
    assert "| faces / panels | 2 / 2 |" in pc.table(m)


def test_a_face_over_twice_its_panel_fails_naming_it():
    m, code = _run([5000.0, 300.0])
    assert code == 1 and any("face b" in f for f in pc.failures(m))


def test_a_skin_share_below_the_bound_fails():
    m, code = _run([5000.0, 800.0], share=pc.SKIN_SHARE - 0.01)
    assert code == 1 and any("skin share" in f for f in pc.failures(m))


def test_the_worst_whys_are_read():
    m, _ = _run([5000.0, 800.0])
    assert m["ownEdge"] == (108.3, "p0") and m["offLoop"] == (234.1, "p1")


def test_a_face_longer_than_the_parts_box_is_listed():
    m, _ = _run([5000.0, 800.0])
    assert m["carLength"] == 60.0 and m["overLength"] == ["a"]


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, round(time.time() - t, 1), "s")
