"""Exteriors that are smooth bodies (fairbody.py, shroud.form "fair"): what
they must hold, that they stay Class A, the exact STEP, and the refusal."""
import copy
import json

import numpy as np
import pytest
from test_shroud import LINK, ROOT

from loadpath.fairbody import Body, Holder, Mover, harmonics
from loadpath.shroud import _options, expand_shroud, write_shroud
from loadpath.spec import study_from_dict


def _link(**shroud):
    d = copy.deepcopy(LINK)
    d["shroud"].update(form="fair", rounds=1, **shroud)
    return d


def test_harmonics_are_orthonormal():
    x, w = np.polynomial.legendre.leggauss(12)
    t = np.arange(24) * 2 * np.pi / 24
    T, P = np.meshgrid(t, np.arccos(x), indexing="ij")
    B = harmonics(T.ravel(), P.ravel(), 9)
    W = np.tile(w * 2 * np.pi / 24, 24)
    assert np.abs(B.T @ (W[:, None] * B) - np.eye(B.shape[1])).max() < 1e-12


def test_distance_to_a_ball():
    b = Body.ellipsoid([1, 2, 3], [5, 5, 5], 0)
    p = np.array([[1, 2, 3], [9, 2, 3], [1, 2, 7.]])
    assert np.allclose(b.sdf(p), [-5, 3, -1], atol=0.01)


def test_fair_link_holds_everything_and_writes_an_exact_class_a_step(tmp_path):
    (tmp_path / "link.json").write_text(json.dumps(_link()))
    r = write_shroud(str(tmp_path / "link.json"), str(tmp_path / "out"), base_dir=str(ROOT))
    rep = r["shroud"]["envelope"]["fair"]
    # the holds are met to well inside the half cell they are given over the skin and its gap
    assert min(rep["slack"].values()) > -0.5 * r["shroud"]["envelope"]["pitch"]
    J = [h["J"] for h in rep["history"]]
    assert J == sorted(J, reverse=True)
    ext = r["exterior"]
    assert ext["class"] in ("A", "A+") and ext["counts"]["openEdges"] == 0 and ext["counts"]["faces"] < 30

    from loadpath.booleans import volume
    from loadpath.step import read_step
    z = np.load(r["envelope"])
    grid = (z["distance"] <= 0).sum() * float(z["pitch"]) ** 3
    bores = 2 * np.pi * 25 * 14                       # the bosses' two, which the envelope does not cut
    assert volume(read_step(ext["step"])) + bores == pytest.approx(grid, rel=0.1)


def test_a_finished_part_keeps_the_exact_outside(tmp_path):
    """Its outside is the body's own eight faces, its inside the mesh's; a
    hole no bore makes is refused, not closed over."""
    import manifold3d as m3d

    from loadpath.fairbody import _man, _normals, of
    from loadpath.shapes import trimesh_from_manifold
    from loadpath.step import export_step

    d = expand_shroud(_link(), str(ROOT))
    study = study_from_dict(d, str(ROOT))
    body, walls = of(study)
    assert walls == []
    V, F = body.mesh()
    hollow = _man(V, F) - _man(V - 2.0 * _normals(V, F), F)
    for r in study.preserve:
        if r.id != "skin":
            hollow += r.shape.to_manifold()
    for r in study.keep_out:
        if r.bore:
            hollow -= r.shape.to_manifold()
    part = trimesh_from_manifold(hollow)
    rep = export_step(part, str(tmp_path / "part.step"), faces=3000, study=study)
    assert any(x.get("leaf") == "fair" for x in rep["decimated"]), rep.get("decimated")
    assert rep["valid"] and rep["solids"] == 1
    assert rep["volume"] == pytest.approx(part.volume, rel=0.01)

    # graded in the file itself: rounded to the writer's usual decimals, its joints kinked
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from loadpath import classa
    from loadpath.step import read_step
    from loadpath.surfacing import sew
    ex, outside = TopExp_Explorer(read_step(rep["path"]), TopAbs_FACE), []
    while ex.More():
        f = TopoDS.Face(ex.Current())
        if BRepAdaptor_Surface(f).GetType() == GeomAbs_BSplineSurface:
            outside.append(f)
        ex.Next()
    assert len(outside) == 8 and classa.check(sew(outside))["class"] != "none"

    at = V[np.linalg.norm(V - [30, 0, 9], axis=1).argmin()]           # the roof, between the bosses
    drained = trimesh_from_manifold(hollow - m3d.Manifold.cylinder(8, 1.5, 1.5, 32, True).translate(tuple(at)))
    rep = export_step(drained, str(tmp_path / "drained.step"), faces=3000, study=study)
    assert any("no bore makes" in x.get("warning", "") for x in rep["decimated"]), rep["decimated"]


def test_openings_of_any_shape_are_cut_through_the_exact_outside(tmp_path):
    """A rectangular port, a slot, a slanted drain, a countersink and an
    opening of the skin: one valid solid, and nothing left standing in a hole."""
    import trimesh

    from loadpath.fairbody import _man, _normals, finished_solid, of
    from loadpath.shapes import trimesh_from_manifold
    from loadpath.step import shape_to_trimesh

    d = expand_shroud(_link(), str(ROOT))
    slot = [{"type": "box", "min": [31, -3, 3], "max": [37, 3, 15]},
            *({"type": "cylinder", "p0": [x, 0, 3], "p1": [x, 0, 15], "r": 3} for x in (31, 37))]
    d["keepOut"] += [
        {"id": "slot", "shape": {"type": "union", "shapes": slot}},
        {"id": "usb", "shape": {"type": "box", "min": [16, -20, -2], "max": [22, -4, 2]}},
        {"id": "drain", "shape": {"type": "cylinder", "p0": [30, 2, -3], "p1": [33, 4, -14], "r": 2}},
        {"id": "sink", "shape": {"type": "cone", "p0": [20, 0, 3], "p1": [20, 0, 13], "r0": 1, "r1": 4}}]
    d["skin"]["openings"] = [{"shape": {"type": "box", "min": [40, -4, -14], "max": [46, 4, -3]}}]
    study = study_from_dict(d, str(ROOT))
    body, walls = of(study)
    V, F = body.mesh()
    hollow = _man(V, F) - _man(V - 2.0 * _normals(V, F), F)
    for r in study.preserve:
        if r.id != "skin":
            hollow += r.shape.to_manifold()
    skin = next(r.shape for r in study.preserve if r.id == "skin")
    for x in [r.shape for r in study.keep_out if r.bore] + skin.inner.shapes[1:]:
        hollow -= x.to_manifold()
    part = trimesh_from_manifold(hollow)
    solid, _ = finished_solid(study, part, 3000, 2.0)

    from loadpath import booleans
    assert booleans.is_valid(solid) and len(booleans.solids(solid)) == 1
    P = shape_to_trimesh(solid, 0.05, 0.3).sample(8000, seed=0)
    assert trimesh.proximity.closest_point(part, P)[1].max() < 0.3


def test_the_loads_never_hollow_a_full_surface():
    d = _link()
    d.pop("shroud")
    h = Holder(study_from_dict(d, str(ROOT)), ["board"], 3.0)
    h.outside = []                                    # nothing now asks for a hollow
    m = Mover(h)
    b = m.first()
    pull = np.full(len(m.B), -1.5)
    sagged = m._hollow(m.settle(b, pull, 1.0))[1]
    m.keep_full(b)
    assert m._hollow(m.settle(b, pull, 1.0))[1][m.full].max() < 0.01 < sagged[m.full].max()


def test_a_mounting_face_is_cut_not_avoided():
    d = _link()
    d["designSpace"]["min"][2] = -7                   # both bosses stand on the floor now
    d.pop("shroud")
    study = study_from_dict(d, str(ROOT))
    h = Holder(study, ["board"], 3.0)
    assert h.walls == [(2, -1, -7.0)]
    b = Mover(h).first()
    assert b.mesh()[0][:, 2].min() < -7


def test_what_cannot_be_held_is_refused():
    d = _link()
    d["designSpace"]["max"][0] = 69                   # flush with the far boss: no room for a smooth end
    d["designSpace"]["min"][2], d["designSpace"]["max"][2] = -7.5, 7.5
    d["shroud"]["conceal"] = ["neighbour"]            # against a wall, no room for its skin
    with pytest.raises(ValueError, match="no smooth closed body"):
        expand_shroud(d, str(ROOT))
    with pytest.raises(ValueError, match="form"):
        _options({"form": "round"})
