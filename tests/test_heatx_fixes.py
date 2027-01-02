"""Heat-exchanger path fixes: `check` on an exchanger spec, sizing that takes
its options and returns only designs that mesh, placed in the envelope, the
design report's mass, warnings and status file, and the duty's sign. Small
grids only."""
import json
import os

import numpy as np
import pytest

from loadpath.__main__ import main
from loadpath.heatx import design_heat_exchanger, grid_plan, heat_exchanger_from_spec
from loadpath.heatx_thermal import rate, size_core
from loadpath.sizing import PROCESS_LIMITS, size_exchanger
from loadpath.tasks import check_document, heat_exchanger, size_heat_exchanger

DUTY = {"A": {"fluid": "water", "lPerMin": 1.0, "tIn": 80}, "B": {"fluid": "water", "lPerMin": 1.0, "tIn": 20},
        "wall": "alsi10mg"}
ENV = [80, 70, 40]
CUBE = {"name": "cube", "core": {"type": "box", "min": [0, 0, 0], "max": [30, 30, 30]}, "layout": "cross",
        "axes": "xy", "cell": 8, "wall": 1.0, "header": 4, "portDiameter": 6, "portLength": 4, "step": 0.45}


def _write(tmp_path, doc, name="spec.json"):
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


def test_check_reads_an_exchanger_spec_with_its_grid_and_memory(tmp_path, capsys):
    res = check_document(CUBE)
    assert res["ok"] and res["kind"] == "heatExchanger"
    assert res["gridStep"] == 0.45 and res["gridPoints"] > 1e6 and 0 < res["peakMemoryGB"] < 3
    assert main(["check", _write(tmp_path, CUBE)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "designSpace" not in json.dumps(out) and out["gridPoints"] == res["gridPoints"]
    # a core too big for the point cap at this wall: refused, saying how to raise the cap
    big = {**CUBE, "core": {"type": "box", "min": [0, 0, 0], "max": [300, 300, 300]}, "wall": 0.5, "cell": 4}
    big.pop("step")
    bad = check_document(big)
    assert not bad["ok"] and "--max-points" in bad["error"] and bad["maxPointsNeeded"] > 16e6
    # an envelope spec checks for sizing; lattice options lint as lattice
    env = check_document({"envelope": ENV, "duty": DUTY})
    assert env["ok"] and env["mode"] == "envelope"
    assert check_document({"cell": 6, "minWall": 0.8, "maxWall": 2})["kind"] == "lattice"
    assert not check_document({"envelope": ENV})["ok"]


def test_envelope_sizing_takes_min_wall_splits_and_axes_and_sits_in_the_envelope():
    kw = dict(process="lpbf", cells=[6.0, 8.0], fractions=(0.6, 1.0), max_pressure_drop={"A": 5000, "B": 5000})
    res = size_exchanger(DUTY, ENV, min_wall=0.8, splits=(0.5,), axes="yx", **kw)
    assert res["candidates"]
    for c in res["candidates"]:
        assert c["wall"] >= 0.8 and c["split"] == 0.5 and c["axes"] == "yx"
        assert c["fluidAxes"] == {"A": "y", "B": "x"} and "coreMass" in c and "mass" not in c
        s = c["spec"]
        lo, hi = np.array(s["core"]["min"]), np.array(s["core"]["max"])
        allow = s["header"] + s["shell"] + s["portLength"]
        # centred in the envelope's frame: ports and plenums inside [0, ENV]
        assert np.all(lo[:2] >= allow - 0.1) and np.all(hi[:2] <= np.array(ENV[:2]) - allow + 0.1)
        assert lo[2] >= s["shell"] - 0.1 and hi[2] <= ENV[2] - s["shell"] + 0.1
    assert res["envelopeFrame"]["max"] == ENV
    with pytest.raises(ValueError):
        size_exchanger(DUTY, ENV, axes="xz", **kw)
    # the CLI names: mass (metal the old name) and pressure, in both sizers
    for obj in ("mass", "metal", "pressure", "effectiveness"):
        assert size_exchanger(DUTY, ENV, objective=obj, walls=[0.8], splits=(0.5,), **kw)["candidates"]
        assert size_core("gyroid", 30e3, [30, 30], DUTY, objective=obj, cells=[6.0, 8.0])["best"]


def test_the_sizer_returns_only_designs_that_mesh_within_the_cap():
    kw = dict(process="lpbf", cells=[5.0, 6.0], walls=[0.5, 0.8], splits=(0.5,), fractions=(0.6, 1.0),
              max_pressure_drop={"A": 5000, "B": 5000}, objective="mass")
    res = size_exchanger(DUTY, ENV, max_points=2_000_000, **kw)
    assert res["unmeshable"] > 0 and "--max-points" in res["note"]
    for c in res["candidates"]:
        hx = heat_exchanger_from_spec({k: v for k, v in c["spec"].items() if k not in ("name", "duty")})
        hx.max_points = 2_000_000
        assert grid_plan(hx)["fits"] and c["grid"]["points"] <= 2.1e6
    # and the design step's refusal says how to raise the cap
    hx = heat_exchanger_from_spec({k: v for k, v in CUBE.items() if k not in ("name", "step")})
    hx.max_points = 200_000
    with pytest.raises(ValueError, match="--max-points"):
        design_heat_exchanger(hx)


def test_size_out_writes_the_ranked_json(tmp_path, capsys):
    spec = {**CUBE, "duty": DUTY, "process": "lpbf"}
    out = tmp_path / "sized"
    assert main(["heatx", _write(tmp_path, spec), "--size", "--out", str(out), "--objective", "mass",
                 "--min-wall", "0.6"]) == 0
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads((out / "sizing.json").read_text())
    assert saved["candidates"] == printed["candidates"] and saved["objective"] == "mass"
    assert all(c["wall"] >= 0.6 for c in saved["candidates"])
    best = json.loads((out / "best.json").read_text())
    assert best["wall"] == saved["best"]["wall"] and best["cell"] == saved["best"]["cell"]
    # an envelope spec writes there too
    res = size_heat_exchanger({"name": "env", "envelope": [60, 50, 30], "duty": DUTY, "layout": "cross",
                               "sizing": {"process": "lpbf"}}, splits=[0.5], axes="xy", out_dir=str(tmp_path / "e"))
    assert os.path.exists(res["files"]["sizing"]) and json.load(open(res["files"]["best"]))["axes"] == "xy"


def test_rated_duty_is_a_magnitude_whichever_fluid_comes_first():
    hot_first = rate("gyroid", 8, 0.8, 40e3, [50, 50], DUTY, "counter")
    cold_first = rate("gyroid", 8, 0.8, 40e3, [50, 50], {"B": DUTY["B"], "A": DUTY["A"], "wall": "alsi10mg"},
                      "counter")
    assert hot_first["duty"] > 0 and np.isclose(cold_first["duty"], hot_first["duty"])
    assert hot_first["dutySign"] == 1 and cold_first["dutySign"] == -1 and cold_first["hotFluid"] == "A"


def test_design_reports_mass_warnings_and_status(tmp_path):
    # cold fluid listed first, a shell under lpbf's minimum (Materialize: 1 mm), a big sideways port (its crown)
    spec = {"name": "thin", "core": {"type": "box", "min": [0, 0, 0], "max": [24, 24, 20]}, "layout": "cross",
            "fluids": ["cold", "hot"], "cell": 8, "wall": 1.0, "header": 6, "shell": 0.35, "portDiameter": 10,
            "portLength": 3, "process": "lpbf", "step": 0.3,
            "duty": {"cold": {"fluid": "water", "lPerMin": 1, "tIn": 20},
                     "hot": {"fluid": "water", "lPerMin": 1, "tIn": 80}, "wall": "alsi10mg"}}
    out = tmp_path / "out"
    assert main(["heatx", _write(tmp_path, spec), "--out", str(out), "--no-render", "--no-viewer"]) == 0
    status = json.loads((out / "status.json").read_text())
    assert status["state"] == "done" and status["pid"] == os.getpid()
    rep = json.loads((out / "report.json").read_text())
    r = rep["report"]
    assert np.isclose(r["mass"], r["solidVolume"] * 2.67 / 1000.0) and r["massMaterial"]["name"] == "alsi10mg"
    assert rep["rating"]["duty"] > 0 and rep["rating"]["hotFluid"] == "hot"
    assert r["minOuterWall"] < 0.5
    assert any("outer wall" in w and "1 mm" in w for w in r["warnings"]), r["warnings"]


def test_sideways_crowned_port_has_no_thin_outer_wall():
    """A 14 mm port run level in powder-bed metal, past the ~8 mm it builds
    round: its bore rises over the axis to a round tip (selfsupport). The
    mouth's check leaves that far out, and the tube closes the bore's root
    where the crown rises over the plenum's vault."""
    hx = heat_exchanger_from_spec({"core": {"type": "box", "min": [0, 0, 0], "max": [36, 36, 30]},
                                   "layout": "cross", "cell": 8, "wall": 1.0, "header": 8, "portDiameter": 14,
                                   "portLength": 4, "process": "lpbf"})
    hx.step = 0.45
    _, rep = design_heat_exchanger(hx)
    assert rep["isolated"] and all(rep["connected"].values())
    assert all(z["portCrown"] > 8.0 for z in rep["zones"].values())     # 8.4 mm: (7 - 3.6) sqrt 2 + 3.6
    assert rep["minOuterWall"] > 0.9 * hx.shell, (rep["minOuterWall"], rep["minOuterWallAt"])
    assert not any("outer wall" in w for w in rep["warnings"])


def test_design_refused_up_front_when_memory_is_short(tmp_path, monkeypatch, capsys):
    import loadpath.study as study

    monkeypatch.setattr(study, "_available_bytes", lambda: 0.2e9)
    with pytest.raises(ValueError, match="GB is free"):
        heat_exchanger(CUBE, str(tmp_path / "x"), render=False, viewer=False)
    out = tmp_path / "y"
    assert main(["heatx", _write(tmp_path, CUBE), "--out", str(out), "--no-render", "--no-viewer"]) == 2
    status = json.loads((out / "status.json").read_text())
    assert status["state"] == "failed" and "GB is free" in status["error"]
    assert "GB is free" in json.loads(capsys.readouterr().out)["error"]
    assert any("GB" in w for w in check_document(CUBE)["warnings"])
    assert PROCESS_LIMITS["lpbf"]["minWall"] == 1.0


def test_exterior_blend_fillets_the_outside_and_leaves_the_fluids_alone():
    """exteriorBlend smooth-unions the core's, headers' and ports' outer walls:
    material is only added outside the sharp union (in the valleys where they
    meet), so each fluid space and the part's isolation stay as designed."""
    out = {}
    for xb in (0.0, 6.0):
        hx = heat_exchanger_from_spec({**{k: v for k, v in CUBE.items() if k not in ("name", "step")},
                                       "build": "none", "exteriorBlend": xb})
        hx.step = 0.45
        mesh, rep, spaces = design_heat_exchanger(hx, fluid_meshes=True)
        assert rep["isolated"] and all(rep["connected"].values()) and rep["watertight"]
        out[xb] = (rep["solidVolume"], {k: m.volume for k, m in spaces.items()})
    (v0, f0), (v1, f1) = out[0.0], out[6.0]
    assert v1 > v0 * 1.02, (v0, v1)
    for k in f0:
        assert abs(f1[k] - f0[k]) < 0.01 * f0[k], (k, f0[k], f1[k])


def test_loft_headers_funnel_each_zone_into_its_port():
    """headers: "loft" makes each plenum the convex hull of its zone and its
    port's root, smoothed, so the outside sweeps from core to port: still
    isolated, connected and watertight, with channels in the core for both
    fluids and the outer wall kept."""
    spec = {**{k: v for k, v in CUBE.items() if k not in ("name", "step")}, "build": "none",
            "core": {"type": "box", "min": [0, 0, 0], "max": [30, 30, 24], "radius": 6}}
    hx = heat_exchanger_from_spec({**spec, "headers": "loft"})
    hx.step = 0.45
    mesh, rep, spaces = design_heat_exchanger(hx, fluid_meshes=True)
    assert rep["isolated"] and all(rep["connected"].values()) and rep["watertight"]
    assert all(rep[n]["hydraulicDiameter"] for n in hx.names)
    assert rep["minOuterWall"] >= 0.9 * hx.shell
    with pytest.raises(ValueError):
        heat_exchanger_from_spec({**spec, "headers": "domed"})


def test_header_ribs_are_retired_and_no_wall_is_thicker_than_it_needs():
    """headerRibs no longer adds hand-placed fins (a warning says so), and
    the outside of a lofted, blended exchanger stays within a shell of the
    fluid spaces or the core: the blend keeps fillets, not lumps of metal."""
    from scipy import ndimage

    spec = {**{k: v for k, v in CUBE.items() if k not in ("name", "step")}, "build": "none",
            "core": {"type": "box", "min": [0, 0, 0], "max": [30, 30, 24], "radius": 6}, "headers": "loft",
            "exteriorBlend": 6}
    vols = []
    for ribs in (0, 4):
        hx = heat_exchanger_from_spec({**spec, "headerRibs": ribs})
        hx.step = 0.45
        mesh, rep, extra = design_heat_exchanger(hx, grids=True)
        assert rep["isolated"] and all(rep["connected"].values()) and rep["watertight"]
        vols.append(mesh.volume)
    assert abs(vols[1] - vols[0]) < 1e-6 * vols[0]
    assert any("headerRibs is retired" in w for w in rep["warnings"])
    # the thickest metal outside the core: no deeper than the shell plus a fillet's worth
    step = extra["step"]
    vox = mesh.voxelized(step).fill()
    inside = vox.matrix
    depth = ndimage.distance_transform_edt(inside) * step
    pts = vox.indices_to_points(np.argwhere(inside))
    core = hx.core.sdf(pts) > hx.shell + step
    assert depth[inside][core].max() < 2.0 * hx.shell + 2 * step, depth[inside][core].max()
    with pytest.raises(ValueError):
        heat_exchanger_from_spec({**spec, "headerRibs": -1})


def test_box_radius_rounds_every_edge_exactly():
    from loadpath.shapes import shape_from_spec

    s = shape_from_spec({"type": "box", "min": [0, 0, 0], "max": [40, 30, 20], "radius": 5})
    lo, hi = s.bounds()
    assert np.allclose(lo, 0) and np.allclose(hi, [40, 30, 20])
    # a face's middle is on the surface, a corner of the box is 5 (sqrt 3 - 1) outside it
    assert abs(s.sdf(np.array([[20.0, 15.0, 20.0]]))[0]) < 1e-9
    assert abs(s.sdf(np.array([[0.0, 0.0, 0.0]]))[0] - 5 * (np.sqrt(3) - 1)) < 1e-9
    with pytest.raises(ValueError):
        shape_from_spec({"type": "box", "min": [0, 0, 0], "max": [40, 30, 8], "radius": 5})


def test_seal_rounding_preserves_planes_and_protects_the_opposite_passage():
    from loadpath.heatx import _round_seals

    # A planar wall, a one-sample notch cut into one passage, and the
    # same notch far inside the core. Distances are negative inside fluid.
    step, wall, cap = .25, 1., 2.
    x, z = np.mgrid[-3:3:step, -5:2:step]
    front = x.copy()
    front[12, 12] += step
    front[12, 2] += step
    for separation in (wall, 3 * wall):
        fields = [front.copy().ravel(), (separation - x).ravel()]
        _round_seals(fields, z.ravel(), z.shape, step, cap, wall, wall)
        face = fields[0].reshape(z.shape)
        assert face[12, 2] == step
        assert face[12, 22] == pytest.approx(0.)
        if separation == wall:
            assert face[12, 12] == step
        else:
            assert 0 < face[12, 12] < step


@pytest.mark.parametrize("process", ["fdm", "sls", "lpbf"])
def test_channels_end_without_slivers_where_the_headers_meet_the_core(process):
    from loadpath.heatx import design_heat_exchanger, heat_exchanger_from_spec

    hx = heat_exchanger_from_spec({"core": {"type": "box", "min": [0, 0, 0], "max": [24, 24, 24]}, "layout": "cross",
                                   "axes": "xy", "cell": 8, "wall": 1.0, "header": 4, "portDiameter": 5,
                                   "portLength": 3, "process": process})
    hx.step = 0.4
    mesh, rep = design_heat_exchanger(hx)
    assert rep["isolated"] and rep["watertight"] and all(rep["connected"].values())
    # edges folding back over 90 degrees at the core's surface: a knife edge, metal or fluid
    at = mesh.vertices[mesh.face_adjacency_edges].mean(axis=1)
    folds = (mesh.face_adjacency_angles > np.pi / 2) & (np.abs(hx.core.sdf(at)) < 4.0)
    # 3, 10 and 9; 49, 81 and 197 while the other fluid's cut-off field held the rounding back
    assert folds.sum() < 30, folds.sum()


def test_the_distance_past_an_edge_of_the_core_is_exact(monkeypatch):
    from loadpath import heatx

    class Seen(Exception):
        pass

    def look(hx, zones, pitch, lo, hi, up=None):
        _, _, far, lo, pitch, _ = zoned(hx, zones, pitch, lo, hi, up)
        at = np.stack(np.meshgrid(*[lo[a] + (np.arange(n) + 0.5) * pitch for a, n in enumerate(far.shape)],
                                  indexing="ij"), -1).reshape(-1, 3)
        d = hx.core.sdf(at)                       # a box: its own distance is exact outside
        near = (d > 0) & (d < hx.header + hx.shell)
        raise Seen(np.abs(far.ravel() - d)[near].max() / pitch)

    zoned = heatx._surface_zones
    monkeypatch.setattr(heatx, "_surface_zones", look)
    hx = heatx.heat_exchanger_from_spec({"core": {"type": "box", "min": [0, 0, 0], "max": [24, 24, 24]},
                                         "layout": "cross", "axes": "xy", "cell": 8, "wall": 1.0, "header": 4,
                                         "portDiameter": 5, "portLength": 3})
    with pytest.raises(Seen) as seen:
        heatx.design_heat_exchanger(hx)
    assert seen.value.args[0] < 0.3               # of a grid step; header ends frayed at 0.38


def test_a_roof_is_measured_from_the_face_above_it_not_the_nearest():
    from loadpath.heatx import _toward_face

    n, step = 20, 0.5
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) * step] * 3, indexing="ij")
    d = np.max([2.0 - x, x - 8.0, 2.0 - y, y - 8.0, 2.0 - z, z - 8.0], axis=0)
    depth, level, _ = _toward_face(d.ravel(), d.shape, step, 2, True)
    inside = d.ravel() < 0
    # a column a step in from the sides: near its foot a side is nearer, but the roof is no lower
    column = inside & (np.minimum(np.minimum(x - 2, 8 - x), np.minimum(y - 2, 8 - y)).ravel() > step)
    assert np.allclose(depth[column], (8.0 - z).ravel()[column], atol=1e-5) and np.allclose(level[column], 1.0)
    assert not depth[~inside].any()


def test_a_closed_port_mouth_reads_as_unconnected(monkeypatch):
    from loadpath import heatx

    spec = {"core": {"type": "box", "min": [0, 0, 0], "max": [24, 24, 24]}, "layout": "cross", "axes": "xy",
            "cell": 8, "wall": 1.0, "header": 4, "portDiameter": 5, "portLength": 3}
    hx = heatx.heat_exchanger_from_spec(spec)
    assert hx.skirt
    hx.step = 0.5
    assert all(heatx.design_heat_exchanger(hx)[1]["connected"].values())
    # a skirt let into the fluids' spaces puts a skin over every level port
    skirt = heatx._skirt
    monkeypatch.setattr(heatx, "_skirt", lambda *a: skirt(*a[:-1], np.full_like(a[-1], 1e3)))
    assert not any(heatx.design_heat_exchanger(hx)[1]["connected"].values())


def test_outside_blend_is_curvature_continuous_and_defaults_to_three_shells():
    """The outside of core, plenums and ports is joined by a G2 fillet whose size defaults to 3 shells
    (a flowing body, not blocks stuck on a box); explicit 0 stays sharp."""
    from loadpath.heatx import HeatExchangerSpec, _blend_outside

    assert HeatExchangerSpec(core=None).exterior_blend is None
    x = np.linspace(-6, 6, 4001)
    k = 3.0
    r = _blend_outside(x, 0.0 * x, k)                    # a plane against the plane through the corner
    assert np.allclose(r[np.abs(x) > 1.4 * k * 1.38], np.minimum(x, 0.0)[np.abs(x) > 1.4 * k * 1.38])
    assert r.min() < 0 and np.all(r <= np.minimum(x, 0.0) + 1e-12)
    # no kink where the fillet starts: the second difference is continuous (no jump over one step)
    dd = np.diff(r, 2) / (x[1] - x[0]) ** 2
    assert np.abs(np.diff(dd)).max() < 5.0


def test_fairing_keeps_the_sheets_and_ends_each_port_on_an_exact_plane():
    """The skin is faired (fair: true) without moving the part by more than a quarter of a millimetre
    in volume terms, and every port ends on one plane to the last digit, not a meshed ragged face."""
    spec = {**CUBE}
    mesh, rep = design_heat_exchanger(heat_exchanger_from_spec({**spec, "fair": False}))
    mf, repf = design_heat_exchanger(heat_exchanger_from_spec(spec))
    assert mf.is_watertight and abs(mf.volume - mesh.volume) < 0.03 * mesh.volume
    for z in repf["zones"].values():
        p1, ax = np.array(z["port"][0]), np.array(z["port"][1])
        plane = float(p1 @ ax) - 0.3
        on = np.abs(mf.vertices @ ax - plane) < 1e-6
        assert on.sum() > 8, (z["port"], on.sum())      # a face of vertices on one exact plane


def test_bent_flared_ports_keep_the_fluids_apart_and_end_square():
    """A port can turn and flare (portBend, portFlare): the part still isolates the fluids, stays watertight,
    and each port still ends on one exact plane, square to where its last stretch points."""
    spec = {**CUBE, "portBend": 30, "portFlare": 1.0}
    mesh, rep = design_heat_exchanger(heat_exchanger_from_spec(spec))
    assert rep["isolated"] and mesh.is_watertight
    for z in rep["zones"].values():
        p1, ax = np.array(z["port"][0]), np.array(z["port"][1])
        plane = float(p1 @ ax) - 0.3
        assert (np.abs(mesh.vertices @ ax - plane) < 1e-4).sum() >= 8            # (a tilted plane: float32 rounding, not axis-exact)


def test_horn_port_radius_only_shrinks_toward_the_open_end():
    """With portRootSlope the bore starts at portDiameter/2 + portFlare and narrows to portDiameter/2 with
    slope and curvature zero at the open end; the radius never grows on the way out, and the tube follows."""
    from loadpath.heatx import _horn, _port_path

    t = np.linspace(0.0, 1.0, 2001)
    for m in (0.3, 1.0, 2.0, 2.5):
        h = _horn(t, m)
        assert abs(h[0] - 1.0) < 1e-12 and abs(h[-1]) < 1e-12 and np.all(np.diff(h) <= 1e-12), m
        assert abs((h[1] - h[0]) / (t[1] - t[0]) + m) < 0.01 * max(m, 1)        # the root slope asked for
        assert abs(h[-1] - h[-2]) < 1e-5 and abs(h[-1] - 2 * h[-2] + h[-3]) < 1e-7  # slope and curvature 0 at the end
    hx = heat_exchanger_from_spec({**CUBE, "portDiameter": 10, "portLength": 12, "portFlare": 2.0, "portRootSlope": 0.3,
                                   "portBend": 20})
    zi = {"port": (np.zeros(3), np.array([0.0, 0.0, 16.0])), "portDiameter": 10.0, "center": np.array([3.0, 0.0, 0.0])}
    _port_path(hx, zi, np.zeros(3))
    rad = zi["path"][1]
    assert abs(rad[zi["path_start"]] - 7.0) < 1e-9 and abs(rad[-1] - 5.0) < 1e-9 and np.all(np.diff(rad) <= 1e-12)
    # behind the root (the tube only) it carries on at the same slope: wider, never narrower
    k, path = zi["path_start"], zi["path"][0]
    assert rad[0] > 7.0 and abs((rad[0] - rad[k]) / np.linalg.norm(path[k] - path[0]) - 0.3) < 1e-6
