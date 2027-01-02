# ci-group: step
"""A half of ribs on an even wall as a STEP solid, from the surfaces it was made of (halfstep.py)."""
import numpy as np
import pytest

pytest.importorskip("OCP")
pytest.importorskip("numba")
from loadpath import halfstep
from loadpath.skinribs import Interior, Ribs, solid
from loadpath.spec import study_from_dict

WHOLE = {"type": "box", "min": [-20, -15, 0], "max": [20, 15, 20]}
HEIGHT, AT = 3.0, 4.0


def _half():
    """The lower half of a closed box: a lip past the cut, a screw boss with its bore, one rib across."""
    ring = {"type": "subtract", "shapes": [{"type": "box", "min": [-18.8, -13.8, 7], "max": [18.8, 13.8, 12]},
                                             {"type": "box", "min": [-17.6, -12.6, 6], "max": [17.6, 12.6, 13]}]}
    raw = {
        "name": "half", "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5},
        "designSpace": {"type": "intersect", "shapes": [WHOLE, {"type": "box", "min": [-25, -20, -5], "max": [25, 20, 10]}]},
        "skin": {"thickness": 1.2, "of": WHOLE},
        "preserve": [{"id": "lip", "shape": ring},
                     {"id": "boss", "shape": {"type": "cylinder", "p0": [-10, 0, 0.5], "p1": [-10, 0, 9], "r": 3, "rInner": 1.25}}],
        "keepOut": [{"id": "screw", "bore": True, "shape": {"type": "cylinder", "p0": [-10, 0, 1.2], "p1": [-10, 0, 9.5], "r": 1.25}}],
        "supports": [{"shape": {"type": "box", "min": [-20, -15, -1], "max": [20, 15, 0.3]}}],
        "loadCases": [{"name": "press", "loads": [{"region": "lip", "force": [0, 0, -20]}]}], "resolution": {"pitch": 0.6}}
    study = study_from_dict(raw)
    it = Interior(study, 1.2, 1.2, cell=2.4)
    it.prepare([(0, AT)])
    mesh, _ = solid(it, Ribs(1.2, 1.2, [(0, AT)], [HEIGHT]), pitch=0.36)
    return raw, study, mesh, {"format": "loadpath.structure/1", "wall": 1.2, "ribWidth": 1.2, "ribPlanes": [[0, AT, HEIGHT]]}


@pytest.fixture(scope="module")
def half():
    return _half()


def _faces(path):
    """(planes as unit normal and offset, radii of the cylinders) of a STEP file."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from loadpath.step import read_step

    planes, round_ = [], []
    ex = TopExp_Explorer(read_step(path), TopAbs_FACE)
    while ex.More():
        s = BRepAdaptor_Surface(TopoDS.Face(ex.Current()))
        if s.GetType() == GeomAbs_Plane:
            d, o = s.Plane().Axis().Direction(), s.Plane().Location()
            d = np.array([d.X(), d.Y(), d.Z()])
            planes.append((d, d @ [o.X(), o.Y(), o.Z()]))
        elif s.GetType() == GeomAbs_Cylinder:
            round_.append(s.Cylinder().Radius())
        ex.Next()
    return planes, round_


def test_walls_ribs_and_bores_are_planes_and_cylinders_in_the_file(half, tmp_path):
    _, study, mesh, report = half
    path = str(tmp_path / "half.step")
    r = halfstep.write(study, mesh, report, path)
    assert r["ok"], r
    assert r["volume"] == pytest.approx(mesh.volume, rel=1e-3) and r["farthest"] <= 2 * halfstep.TOL
    planes, radii = _faces(path)
    at = lambda a, x: sum(abs(abs(d[a]) - 1) < 1e-9 and abs(c * d[a] - x) < 1e-6 for d, c in planes)     # noqa: E731
    for a, x in ((0, 20.0), (0, 18.8), (1, 13.8), (2, 0.0), (2, 1.2),             # the outside, and the wall's own inside
                 (0, AT - 0.6), (0, AT + 0.6), (2, 12.0)):                           # the rib's two sides, the lip's end
        assert 1 <= at(a, x) <= 4, (a, x, at(a, x))
    bore = study.keep_out[0].shape.r                                                # (opened by what the process leaves small)
    assert {round(q, 3) for q in radii} == {round(bore, 3), 3.0}                   # the bore and the boss
    assert r["area"]["facet"] < 0.2 * sum(r["area"].values())                       # the fillets


def test_a_solid_that_is_not_the_half_is_not_written(half, tmp_path, monkeypatch):
    _, study, mesh, report = half
    real = halfstep.solid
    monkeypatch.setattr(halfstep, "solid", lambda m, s, n: real(m.copy().apply_translation([0, 0, 1.0]), [], n))
    r = halfstep.write(study, mesh, report, str(tmp_path / "off.step"))
    assert not r["ok"] and "from the STL" in r["why"] and not (tmp_path / "off.step").exists()


def test_the_run_writes_it_beside_the_stl_and_says_what_is_facets(half, tmp_path):
    import json

    from loadpath.enclosure import _fresh
    from loadpath.surfaceread import facets

    raw, _, mesh, report = half
    design = tmp_path / "design-base"
    design.mkdir()
    mesh.export(str(design / "half.stl"))
    for path, what in ((tmp_path / "half.study.json", raw), (design / "report.json", report)):
        path.write_text(json.dumps(what))
    r = _fresh("step", str(tmp_path / "half.study.json"), str(design))
    assert r["ok"] and (design / "half.step").exists(), r
    said = facets(r)
    assert f"{r['faces']['plane']} planes and 2 cylinders" in said and f"{r['faces']['facet']} facets" in said
    # a half the optimizer grew has no rib to name: its outside, its wall and what is drawn still have their faces
    (design / "half.step").unlink()
    (design / "report.json").write_text(json.dumps({"passes": True}))
    r = _fresh("step", str(tmp_path / "half.study.json"), str(design))
    assert r["ok"] and r["faces"]["cylinder"] == 2, r
    (design / "half.stl").unlink()
    assert "no delivered part" in facets(_fresh("step", str(tmp_path / "half.study.json"), str(design)))
