"""Panel mode of `loadpath resurface` (panels.py) on the code-generated panel car (benchmarks/panelcar.py):
the panels sit on the known theme a gap apart; the pieces are told apart by measurement (the rims by turning
onto themselves, the calipers by lying inside a tyre's cylinder, the badge and trim bits by lying on the skin,
though each is a seen sheet a chart lays flat); every shut line is found at its width; the CLI writes one open shell per panel with the highlights continuous across every gap,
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
    # the roof's node is two pieces that meet at a seam sharing no edge
    want = [n for n in pc.PANELS if n != "roof"] + ["roof.0", "roof.1"]
    assert sorted(n for n, k in kind.items() if k == "panel") == sorted(want)
    assert sorted(n for n, k in kind.items() if k == "glass") == sorted(pc.GLASS)
    assert sorted(n for n, k in kind.items() if k == "closed") == sorted(
        [f"tyre_{a}" for a in ("front_left", "front_right", "rear_left", "rear_right")] + ["mirror_left", "mirror_right"])
    # the vent's node is three sheets joined at edges only: the plate with its louvres, the corner fin, the cover
    vent = next(p for p in pieces if p.name == "hood_vent.0")
    assert vent.kind == "nonmanifold" and "28 edges on three or more faces" in vent.extra["why"], vent.extra
    # each of these is seen from outside and one sheet a chart lays flat: what made a real car's rims, calipers,
    # badge and trim bits panels. What tells them from skin is measured against the rest.
    by = {p.name: p for p in pieces}
    rims = [n for n in kind if n.startswith("rim_")]
    calipers = [n for n in kind if n.startswith("caliper_")]
    on_skin = ["badge", "hood_vent.1", "hood_vent.2"] + [n for n in kind if n.startswith("trim.")]
    assert len(rims) == len(calipers) == 4 and len(on_skin) == 3 + pc.TRIM_BITS
    for n in rims + calipers + on_skin:
        assert by[n].exposure >= 0.5 and not any(pn.sheet_defects(by[n].F).values()), n
    assert all(kind[n] == "turned" and by[n].extra["turn"]["order"] == pc.SPOKES for n in rims), [by[n].extra for n in rims]
    assert all(kind[n] == "wheel" and "tyre_" in by[n].extra["why"] for n in calipers), [by[n].extra for n in calipers]
    assert all(kind[n] == "attached" for n in on_skin), {n: kind[n] for n in on_skin if kind[n] != "attached"}
    assert "over trunk" in by["badge"].extra["why"] and "over hood" in by["hood_vent.2"].extra["why"]
    panels = [p for p in pieces if p.kind == "panel"]
    _, widths = pn.shut_lines(panels, seam=0.1)
    # hood | fender x2 | bumper; trunk | quarter x2 | bumper; fender | bumper, fender | front door,
    # front | rear door, rear door | quarter, quarter | rear bumper, each side: each a gap wide (point to
    # edge), however obliquely its cut met the theme; and the roof's seam, no gap
    names = [p.name for p in panels]
    seams = {tuple(sorted((names[i], names[j]))) for (i, j), w in widths.items() if w <= 0.1}
    assert seams == {("roof.0", "roof.1")}, seams
    gaps = [w for w in widths.values() if w > 0.1]
    assert len(gaps) == 16
    assert all(abs(w - pc.GAP) < 0.05 * pc.GAP for w in gaps), sorted(gaps)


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
        assert len(rep["panels"]) == 14 and all(p["valid"] and p["shapeGate"]["pass"] for p in rep["panels"])
        assert rep["shapeGate"]["pass"]
        assert len(rep["shutLines"]) == 17 and all(x["continuous"] for x in rep["shutLines"])
        seam = [x for x in rep["shutLines"] if x["seam"]]          # the roof's two pieces: one surface across the seam
        assert len(seam) == 1 and seam[0]["sameSurface"], seam
        kinds = [p["kind"] for p in rep["parts"]]
        assert {k: kinds.count(k) for k in set(kinds)} == dict(closed=6, glass=4, nonmanifold=1, turned=4, wheel=4,
                                                              attached=3 + pc.TRIM_BITS), kinds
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
        assert count(TopAbs_SHELL) == 14 and count(TopAbs_FACE) == 14 and count(TopAbs_SOLID) == 0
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
    i, j = np.meshgrid(np.arange(5), np.arange(3), indexing="ij")      # 40 x 20 mm: not square, so not turned
    V = np.column_stack([i.ravel() * 10.0, j.ravel() * 10.0, np.zeros(15)])
    F = np.array([q for a in range(4) for b in range(2)
                  for q in ([3 * a + b, 3 * a + b + 3, 3 * a + b + 4], [3 * a + b, 3 * a + b + 4, 3 * a + b + 1])])
    flat = V.copy()
    flat[flat[:, 0] == 20.0, 0] = 10.0             # a row of vertices on the next: its triangles have no area
    good = pn.Piece("good", V + [100.0, 0.0, 0.0], F)
    bad = pn.Piece("bad", flat, F)
    for p in (good, bad):
        p.area = float(p.mesh().area)
    pn.classify([good, bad])
    assert good.kind == "panel" and "uv" in good.extra
    assert bad.kind == "unchartable" and bad.extra["why"].startswith("no chart"), bad.extra


def _flat_face(centre=(0.5, 0.5), radius=0.3, shift=0.0):
    """A 100 mm square B-spline sheet trimmed by a circle in its parameters: (face, loops) as the run builds them."""
    import numpy as np

    from loadpath import panels as pn
    g = np.linspace(0.0, 100.0, 5)
    poles = np.stack([*np.meshgrid(g, g, indexing="ij"), np.zeros((5, 5))], -1)
    fit = pn._Fit(poles, (0.0, 0.0), (1.0, 1.0))
    a = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    t = np.column_stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)])
    loops = [(fit.eval(t) + [shift, 0.0, 0.0], t, np.zeros(len(t), bool))]
    face, _ = pn.trim_face(fit, loops)
    return face, loops


def test_a_trim_edge_that_runs_off_is_caught_before_meshing():
    from loadpath import panels as pn
    face, loops = _flat_face()
    assert pn.trim_problem(face, loops, 0.1) is None
    face, loops = _flat_face(shift=50.0)                           # the edge 50 mm from the loop it should follow
    assert "off its loop" in pn.trim_problem(face, loops, 0.1)
    face, loops = _flat_face(centre=(0.9, 0.5))                    # the circle leaves the surface's domain
    assert "domain" in pn.trim_problem(face, loops, 0.1)


def test_a_face_that_does_not_mesh_is_given_up_and_the_rest_are_meshed():
    import time

    import numpy as np

    from loadpath import panels as pn
    faces = [_flat_face()[0] for _ in range(3)]
    t = time.time()
    m, ids, failed = pn._tessellate(faces, 0.1, face_seconds=2.0, _stall=1, workers=2)
    assert set(failed) == {1} and "over 2 s" in failed[1], failed
    assert sorted(set(np.asarray(ids).tolist())) == [0, 2] and len(m.faces)
    assert time.time() - t < 30.0


def test_a_panel_whose_face_does_not_mesh_becomes_a_part_and_the_rest_come_out():
    import numpy as np

    from loadpath import panels as pn
    real, seen = pn.trim_problem, []

    def flag(face, loops, tol):
        seen.append(1)
        return "forced" if len(seen) == 5 else real(face, loops, tol)
    pn.trim_problem = flag
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = pn.resurface_panels(_car(tmp), size=0.25 * pc.LENGTH, zebra=False)
    finally:
        pn.trim_problem = real
    dropped = [p for p in r["parts"] if p["kind"] == "unmeshable"]
    assert len(dropped) == 1 and dropped[0]["why"] == "forced", dropped
    name = dropped[0]["name"]
    assert len(r["panels"]) == 13 and r["valid"] and r["shapeGate"]["pass"]
    assert all(name not in x["panels"] for x in r["shutLines"]) and all(x["continuous"] for x in r["shutLines"])
    assert all(name not in s["panels"] for s in r["surfaces"])
    assert sorted(set(np.asarray(r["surfacePanel"]).tolist())) == list(range(13))


def test_the_deadline_stops_the_run():
    with tempfile.TemporaryDirectory() as tmp:
        src = _car(tmp)
        run = subprocess.run([sys.executable, "-m", "loadpath", "resurface", src, "--panels", "--deadline", "0.001",
                              "--out", os.path.join(tmp, "car.step")], capture_output=True, text=True, check=False)
        assert run.returncode == 2, run.stdout[-2000:]
        assert "deadline" in json.loads(run.stdout)["error"]
        run = subprocess.run([sys.executable, "-m", "loadpath", "resurface", src, "--deadline", "10"],
                             capture_output=True, text=True, check=False)
        assert run.returncode == 2 and "--panels only" in json.loads(run.stdout)["error"]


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
