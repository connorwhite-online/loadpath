"""Panel mode of `loadpath resurface` (panels.py) on the code-generated panel car (benchmarks/panelcar.py):
the panels sit on the known theme a gap apart; the pieces are told apart by measurement; every shut line is
found at its width; the CLI writes one open shell per panel with the highlights continuous across every gap,
the parts beside it, and a fused closed body is refused. The coarse car (40 mm marching pitch) is read at a
quarter of its size (`--size`), where its flat facets leave the theme by as little as the 20 mm car's do at
full size (the eval in .github/workflows/surfacing.yml runs that one)."""
import json
import os
import subprocess
import sys
import tempfile

from loadpath.benchmarks import panelcar as pc

PITCH = 40.0


def _car(tmp):
    path = os.path.join(tmp, "car.glb")
    pc.write_glb(path, pitch=PITCH)
    return path


def test_panels_lie_on_the_theme():
    for name, (V, F, kind) in pc.pieces(PITCH).items():
        if kind != "part":
            assert pc.theme_distance(V).max() < 1e-6, name


def test_pieces_are_told_apart_and_the_shut_lines_found():
    from loadpath import panels as pn
    with tempfile.TemporaryDirectory() as tmp:
        pieces, _ = pn.read_pieces(_car(tmp))
    pn.classify(pieces)
    kind = {p.name: p.kind for p in pieces}
    assert sorted(n for n, k in kind.items() if k == "panel") == sorted(pc.PANELS)
    assert sorted(n for n, k in kind.items() if k == "glass") == sorted(pc.GLASS)
    assert sum(k == "closed" for k in kind.values()) == 6           # four wheels, two mirrors
    panels = [p for p in pieces if p.kind == "panel"]
    _, widths = pn.shut_lines(panels)
    # hood | fender x2 | bumper; trunk | quarter x2 | bumper; fender | bumper, fender | front door,
    # front | rear door, rear door | quarter, quarter | rear bumper, each side: each a gap wide (point to
    # edge), however obliquely its cut met the theme
    assert len(widths) == 16
    assert all(abs(w - pc.GAP) < 0.05 * pc.GAP for w in widths.values()), sorted(widths.values())


def test_cli_writes_open_shells_continuous_across_the_gaps():
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    with tempfile.TemporaryDirectory() as tmp:
        src = _car(tmp)
        out = os.path.join(tmp, "out", "car.step")
        size = 0.25 * pc.LENGTH                                      # a quarter of the car
        run = subprocess.run([sys.executable, "-m", "loadpath", "resurface", src, "--panels", "--size", str(size),
                              "--out", out], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr[-2000:] + run.stdout[-2000:]
        rep = json.loads(run.stdout)
        assert rep["ok"] and rep["mode"] == "panels" and rep["valid"]
        assert len(rep["panels"]) == 13 and all(p["valid"] and p["shapeGate"]["pass"] for p in rep["panels"])
        assert rep["shapeGate"]["pass"]
        assert len(rep["shutLines"]) == 16 and all(x["continuous"] for x in rep["shutLines"])
        assert sorted(p["kind"] for p in rep["parts"]) == ["closed"] * 6 + ["glass"] * 4
        for k in ("step", "zebra", "partsFile"):
            assert os.path.getsize(rep[k]) > 0, k
        with open(os.path.splitext(out)[0] + ".json") as fh:
            assert json.load(fh)["mode"] == "panels"
        r = STEPControl_Reader()
        assert r.ReadFile(out) == 1
        r.TransferRoots()
        shape = r.OneShape()

        def count(kind):
            ex, n = TopExp_Explorer(shape, kind), 0
            while ex.More():
                n += 1
                ex.Next()
            return n
        assert count(TopAbs_SHELL) == 13 and count(TopAbs_FACE) == 13 and count(TopAbs_SOLID) == 0
        assert BRepCheck_Analyzer(shape).IsValid()


def test_a_fused_closed_body_is_refused():
    import trimesh
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "box.stl")
        trimesh.creation.box((400.0, 200.0, 150.0)).export(src)
        run = subprocess.run([sys.executable, "-m", "loadpath", "resurface", src, "--panels"],
                             capture_output=True, text=True, check=False)
    assert run.returncode == 2
    assert "no open panel" in json.loads(run.stdout)["error"]


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, round(time.time() - t, 1), "s")
