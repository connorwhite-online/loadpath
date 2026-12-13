"""Panel mode of `loadpath resurface` (panels.py) on the code-generated panel car (benchmarks/panelcar.py):
the panels sit on the known theme a gap apart; the pieces are told apart by measurement; every shut line is
found at its width; the CLI writes one open shell per panel with the highlights continuous across every gap,
the parts beside it, and a fused closed body is refused. A piece that is not one sheet (the hood vent's
louvres on their plate: what crashed LSCM on a real car) or that no chart lays flat is passed through as a
part with the reason, and the run goes on. The coarse car (40 mm marching pitch) is read at a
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
        if kind in ("panel", "glass"):
            assert pc.theme_distance(V).max() < 1e-6, name


def test_pieces_are_told_apart_and_the_shut_lines_found():
    from loadpath import panels as pn
    with tempfile.TemporaryDirectory() as tmp:
        pieces, _ = pn.read_pieces(_car(tmp))
    pn.classify(pieces)
    kind = {p.name: p.kind for p in pieces}
    # the vent's node is three sheets joined at edges only: the plate with its louvres, the corner fin, the cover
    assert sorted(n for n, k in kind.items() if k == "panel") == sorted(pc.PANELS + ["hood_vent.1", "hood_vent.2"])
    assert sorted(n for n, k in kind.items() if k == "glass") == sorted(pc.GLASS)
    assert sum(k == "closed" for k in kind.values()) == 6           # four wheels, two mirrors
    vent = next(p for p in pieces if p.name == "hood_vent.0")
    assert vent.kind == "nonmanifold" and "28 edges on three or more faces" in vent.extra["why"], vent.extra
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
        assert len(rep["panels"]) == 15 and all(p["valid"] and p["shapeGate"]["pass"] for p in rep["panels"])
        assert rep["shapeGate"]["pass"]
        assert len(rep["shutLines"]) == 16 and all(x["continuous"] for x in rep["shutLines"])
        assert sorted(p["kind"] for p in rep["parts"]) == ["closed"] * 6 + ["glass"] * 4 + ["nonmanifold"]
        assert "why" in next(p for p in rep["parts"] if p["kind"] == "nonmanifold")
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
        assert count(TopAbs_SHELL) == 15 and count(TopAbs_FACE) == 15 and count(TopAbs_SOLID) == 0
        assert BRepCheck_Analyzer(shape).IsValid()


def test_the_old_split_joined_the_vent_into_one_piece_lscm_cannot_chart():
    """The crash on a real car, reproduced: joined through shared vertices the vent is one piece with edges on
    three faces, and LSCM fails on it; joined through edges it is three sheets, one of them not a sheet."""
    from loadpath import panels as pn
    V, F = pc.vent()
    try:
        pn._chart(V, F)
        raise AssertionError("LSCM charted the joined vent")
    except RuntimeError:
        pass
    parts = pn._components(V, F)
    assert len(parts) == 3
    defects = [any(pn.sheet_defects(f).values()) for _, f in parts]
    assert sorted(defects) == [False, False, True]


def test_a_sheet_no_chart_lays_flat_is_passed_through():
    import numpy as np

    from loadpath import panels as pn
    i, j = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    V = np.column_stack([i.ravel() * 10.0, j.ravel() * 10.0, np.zeros(25)])
    F = np.array([q for a in range(4) for b in range(4)
                  for q in ([5 * a + b, 5 * a + b + 5, 5 * a + b + 6], [5 * a + b, 5 * a + b + 6, 5 * a + b + 1])])
    flat = V.copy()
    flat[flat[:, 0] == 20.0, 0] = 10.0             # a row of vertices on the next: its triangles have no area
    good = pn.Piece("good", V + [100.0, 0.0, 0.0], F)
    bad = pn.Piece("bad", flat, F)
    for p in (good, bad):
        p.area = float(p.mesh().area)
    pn.classify([good, bad])
    assert good.kind == "panel" and "uv" in good.extra
    assert bad.kind == "unchartable" and bad.extra["why"].startswith("no chart"), bad.extra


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
