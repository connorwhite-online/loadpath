"""
Tests for loadpath (topology optimization). Small grids only: the
whole file runs in well under a minute. The slow, realistic parts live in
the eval suite (`python -m loadpath.evals.run`), which scores delivered
meshes against engineering requirements rather than unit contracts.

Run: `python3 tests/test_loadpath.py` (numpy, scipy, pyamg,
scikit-image, trimesh, manifold3d — the default dependency set).
"""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import trimesh

from loadpath.domain import build_domain
from loadpath.fem import Solver, Stiffness
from loadpath.reconstruct import reconstruct
from loadpath.shapes import Box, Cylinder, shape_from_spec
from loadpath.simp import SimpOptions, filter_radius, optimize
from loadpath.spec import study_from_dict
from loadpath.study import run_study
from loadpath.verify import verify_part, voxelize

BEAM = {
    "designSpace": {"type": "box", "min": [0, 0, 0], "max": [100, 10, 10]},
    "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.01, 11, 11]}}],
    "loadCases": [{"name": "tip", "loads": [
        {"shape": {"type": "box", "min": [99.99, -1, -1], "max": [101, 11, 11]}, "force": [0, 0, -10]}]}],
    "material": {"E": 2000, "nu": 0.3, "strength": 50, "density": 1.0},
    "goal": {"volumeFraction": 0.5},
    "resolution": {"pitch": 2.0},
}

# A small plate with a bore near the free end: exercises preserve, keep-out
# and the exact booleans without a long solve.
LUG = {
    "name": "lug",
    "designSpace": {"type": "box", "min": [0, -15, -4], "max": [60, 15, 4]},
    "preserve": [{"id": "eye", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z",
                                         "length": 8, "r": 9}}],
    "keepOut": [{"id": "pin", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z",
                                        "length": 12, "r": 4}}],
    "supports": [{"shape": {"type": "box", "min": [-1, -16, -5], "max": [0.01, 16, 5]}}],
    "loadCases": [{"name": "pull", "loads": [{"region": "pin", "force": [0, -80, 0]}]}],
    "material": "pa12",
    "goal": {"volumeFraction": 0.35},
    "symmetry": ["z"],
    "resolution": {"pitch": 2.0},
    "maxIterations": 60,
}


def test_shapes_sdf_and_exact_volume():
    b = Box([0, 0, 0], [10, 20, 30])
    assert abs(b.sdf(np.array([[5, 10, 15]]))[0] + 5) < 1e-9
    assert abs(b.sdf(np.array([[15, 10, 15]]))[0] - 5) < 1e-9
    c = Cylinder([0, 0, 0], [0, 0, 10], 5)
    assert abs(c.sdf(np.array([[0, 0, 5]]))[0] + 5) < 1e-9
    assert abs(c.sdf(np.array([[8, 0, 5]]))[0] - 3) < 1e-9
    tube = shape_from_spec({"type": "cylinder", "center": [0, 0, 0], "axis": "x", "length": 10,
                            "r": 6, "rInner": 4})
    assert tube.contains(np.array([[0, 5, 0]]))[0]
    assert not tube.contains(np.array([[0, 0, 0]]))[0]
    vol = tube.to_manifold().volume()
    exact = np.pi * (36 - 16) * 10
    assert abs(vol - exact) / exact < 0.002, vol
    lo, hi = tube.bounds()
    assert np.allclose(lo, [-5, -6, -6]) and np.allclose(hi, [5, 6, 6])


def test_spec_errors_name_the_field():
    cases = [
        ({**BEAM, "supports": []}, "support"),
        ({**BEAM, "loadCases": [{"loads": [{"region": "nope", "force": [0, 0, 1]}]}]}, None),
        ({**BEAM, "loadCases": [{"loads": [{"shape": BEAM["supports"][0]["shape"], "force": [0, 0, 0]}]}]},
         "force"),
        ({**BEAM, "goal": {"volumeFraction": 1.5}}, "volumeFraction"),
        ({**BEAM, "material": "unobtainium"}, "material"),
    ]
    for raw, word in cases:
        try:
            s = study_from_dict(raw)
            build_domain(s)
        except ValueError as exc:
            if word:
                assert word in str(exc), str(exc)
            continue
        raise AssertionError(f"expected a ValueError for {raw}")


def test_fem_matches_beam_theory():
    s = study_from_dict({**BEAM, "resolution": {"pitch": 1.25}})
    d = build_domain(s)
    st = Stiffness(d.mesh, 0.3, d.fixed)
    u = Solver(d.mesh, rtol=1e-8).solve(st.assemble(np.full(d.n_elem, 2000.0)), d.loads[0])
    tip = u[2::3][d.load_nodes].mean()
    analytic = -10 * 100 ** 3 / (3 * 2000 * 10 * 10 ** 3 / 12)   # -2.0 mm
    assert abs(tip - analytic) / abs(analytic) < 0.03, tip


def test_simp_keeps_volume_and_symmetry():
    s = study_from_dict(LUG)
    d = build_domain(s)
    res = optimize(d, 0.39, SimpOptions(volume_fraction=0.35, filter_radius=filter_radius(d, None),
                                        max_iterations=60))
    design = ~d.preserve
    assert abs(res.xphys[design].mean() - 0.35) < 0.01, res.xphys[design].mean()
    assert res.history[-1]["compliance"] < res.history[0]["compliance"] * 0.5
    m = d.mirror["z"]
    has = m >= 0
    assert np.abs(res.xphys[has] - res.xphys[m[has]]).max() < 1e-6
    grey = ((res.xphys > 0.1) & (res.xphys < 0.9))[design].mean()
    assert grey < 0.1, grey


def test_deflation_finds_another_layout_at_the_same_volume():
    # A run deflated from a first design settles somewhere else, at the same
    # volume and still a working part (compliance within a few times).
    from dataclasses import replace
    s = study_from_dict(LUG)
    d = build_domain(s)
    opts = SimpOptions(volume_fraction=0.35, filter_radius=filter_radius(d, None), max_iterations=60)
    a = optimize(d, 0.39, opts)
    b = optimize(d, 0.39, replace(opts, deflate=(a.xphys,), deflate_weight=0.05))
    design = ~d.preserve
    assert abs(b.xphys[design].mean() - 0.35) < 0.01, b.xphys[design].mean()
    dist = np.sqrt(np.mean((a.xphys[design] - b.xphys[design]) ** 2))
    assert dist > 0.15, dist
    assert b.compliance < 3.0 * a.compliance, (a.compliance, b.compliance)


def test_reconstruct_keeps_bores_exact_and_preserve_whole():
    # "none": the bore as drawn. PA12 with no process named is taken as SLS
    # (spec._infer_process), whose holes are opened for the powder's shrink
    s = study_from_dict({**LUG, "process": "none"})
    d = build_domain(s)
    res = optimize(d, 0.39, SimpOptions(volume_fraction=0.35, filter_radius=filter_radius(d, None),
                                        max_iterations=60))
    mesh, info = reconstruct(s, d, res.xphys)
    assert mesh.is_watertight and info["bodies"] == 1
    rep = verify_part(s, mesh, contact_band=d.pitch)
    assert rep["keepOutIntrusion"] < 1e-3, rep["keepOutIntrusion"]
    assert rep["preserveMissing"] < 1e-3, rep["preserveMissing"]
    # The bore is exactly r=4: a 3.98 pin fits with no material inside it,
    # and the ring 4.02..4.5 is solid all the way round.
    from loadpath.shapes import manifold_from_trimesh
    part = manifold_from_trimesh(mesh)
    pin = Cylinder([48, 0, -3.9], [48, 0, 3.9], 3.98).to_manifold()
    assert (part ^ pin).volume() < 1e-6
    ring = shape_from_spec({"type": "cylinder", "center": [48, 0, 0], "axis": "z", "length": 7.8,
                            "r": 4.5, "rInner": 4.02}).to_manifold()
    assert abs((part ^ ring).volume() - ring.volume()) < 1e-3 * ring.volume()
    assert rep["safetyFactor"] > 1 and rep["mass"] > 0


def test_reconstruct_drops_zero_volume_slivers():
    # Two coincident triangles facing apart on a cube's top face, on vertices
    # of their own (as manifold3d leaves them): closed in memory, but welded
    # into the cube by any STL reader they make non-manifold edges.
    from loadpath.reconstruct import _drop_slivers
    cube = trimesh.creation.box(extents=[10, 10, 10])
    top = cube.vertices[cube.vertices[:, 2] > 4.9][:3]
    n = len(cube.vertices)
    m = trimesh.Trimesh(np.vstack([cube.vertices, top]),
                        np.vstack([cube.faces, [[n, n + 1, n + 2], [n, n + 2, n + 1]]]), process=False)
    m.merge_vertices()
    assert not m.is_watertight
    fixed = _drop_slivers(trimesh.Trimesh(m.vertices, m.faces, process=False))
    assert fixed.is_watertight and len(fixed.faces) == 12 and abs(fixed.volume - 1000) < 1e-6
    assert _drop_slivers(cube) is cube


def test_verify_bar_stress_matches_beam_theory():
    s = study_from_dict(BEAM)
    bar = trimesh.creation.box(extents=[100, 10, 10])
    bar.apply_translation([50, 5, 5])
    rep = verify_part(s, bar, max_cells=40_000)
    # Root bending stress M c / I = (10 N * 100 mm) * 5 / (10^4 / 12) = 6 MPa.
    # The peak is the hotspot submodel's, on the clamped edge just past the
    # 0.94 mm band, where the fully held root (Poisson restrained, a corner
    # singularity) concentrates it: 6.58 on the plain hex8, whose shear
    # locking under-read bending, 7.00 on the bubble element.
    peak = rep["cases"][0]["peakStress"]
    assert 4.5 < peak < 7.5, peak
    assert abs(rep["cases"][0]["deflection"] - 2.0) < 0.15, rep["cases"][0]["deflection"]
    assert abs(rep["mass"] - 10.0) < 1e-6
    assert rep["bodies"] == 1 and rep["keepOutIntrusion"] == 0.0


def test_verify_hole_stress_concentration():
    # Plate with a hole in tension: Peterson's net-section Kt = 2.43 for
    # d/W = 0.25, so the peak is ~81 MPa against a 33.3 MPa net stress. Voxel
    # stress at the hole is the hard case for this method; the submodel
    # refinement plus nodal averaging has to land near it, and the reported
    # safety factor has to carry the allowance.
    from loadpath.shapes import trimesh_from_manifold
    from loadpath.verify import STRESS_ALLOWANCE
    plate = trimesh_from_manifold(Box([0, -20, -2], [120, 20, 2]).to_manifold()
                                  - Cylinder([60, 0, -5], [60, 0, 5], 5).to_manifold())
    s = study_from_dict({
        "designSpace": {"type": "box", "min": [0, -20, -2], "max": [120, 20, 2]},
        "supports": [{"shape": {"type": "box", "min": [-1, -21, -3], "max": [0.01, 21, 3]}}],
        "loadCases": [{"name": "pull", "loads": [
            {"shape": {"type": "box", "min": [119.99, -21, -3], "max": [121, 21, 3]}, "force": [4000, 0, 0]}]}],
        "material": {"E": 70000, "nu": 0.33, "strength": 250, "density": 2.7},
        "goal": {"volumeFraction": 0.5},
    })
    rep = verify_part(s, plate, max_cells=10 ** 7, min_pitch=0.7, contact_band=3.0)
    c = rep["cases"][0]
    assert 70 < c["peakStress"] < 100, c["peakStress"]
    assert abs(c["peakAt"][0] - 60) < 2.5 and 3.5 < abs(c["peakAt"][1]) < 6.5, c["peakAt"]
    assert abs(rep["safetyFactor"] - 250 / (c["peakStress"] * STRESS_ALLOWANCE)) < 1e-9


def test_am_filter_gradient_and_behavior():
    from loadpath.am import AMFilter
    rng = np.random.default_rng(0)
    x = rng.random((5, 4, 6))
    pin = np.zeros(x.shape, bool)
    pin[2, 1, 3] = True
    f = AMFilter(x.shape, (1, -1), pin)
    w = rng.random(x.shape)
    y = f.forward(x)
    g = f.backward(w)
    num = np.zeros_like(x)
    for idx in [(0, 0, 0), (2, 3, 4), (4, 2, 1), (1, 1, 5)]:
        xp = x.copy()
        xp[idx] += 1e-6
        num[idx] = ((f.forward(xp) * w).sum() - (y * w).sum()) / 1e-6
        assert abs(num[idx] - g[idx]) < 1e-4 * max(1.0, abs(g[idx])), (idx, num[idx], g[idx])
    # A floating slab is not printable; a column from the plate is.
    field = np.zeros((20, 3, 20))
    field[:, 1, 15] = 1.0
    field[2:4, 1, 0:16] = 1.0
    out = AMFilter(field.shape, (2, 1)).forward(field)
    assert out[15, 1, 15] < 0.05 and out[3, 1, 10] > 0.95


def test_voxelize_volume():
    m = trimesh.creation.cylinder(radius=10, height=20, sections=96)
    solid, _ = voxelize(m, 0.5)
    vol = solid.sum() * 0.125
    assert abs(vol - m.volume) / m.volume < 0.03, (vol, m.volume)


def test_unreachable_load_is_refused_helpfully():
    raw = {**BEAM, "loadCases": [{"loads": [
        {"shape": {"type": "sphere", "center": [500, 0, 0], "r": 1}, "force": [0, 0, -1]}]}]}
    try:
        build_domain(study_from_dict(raw))
    except ValueError as exc:
        assert "touches no material" in str(exc), str(exc)
        return
    raise AssertionError("expected refusal")


def test_a_search_cut_off_by_its_time_limit_says_the_part_is_heavier_than_needed():
    """One fraction that takes the whole --time-limit leaves a part holding
    far more than the goal (Flipper One body: 110 g at SF 6.5 for 1.5, one
    fraction in 56 min). The delivered outcome must say so."""
    s = study_from_dict({**LUG, "goal": {"safetyFactor": 1.0, "volumeFraction": 0.6}, "maxIterations": 30})
    seen = {"o": 0}

    def progress(ev, x=None):
        seen["o"] += ev.get("stage") == "outcome"
    r = run_study(s, on_progress=progress, should_stop=lambda: seen["o"] >= 1)
    ws = [w for q in r.outcomes for w in q.report.get("warnings", [])]
    assert any("heavier than the goal needs" in w for w in ws), ws


def test_run_study_end_to_end():
    s = study_from_dict({**LUG, "goal": {"volumeFraction": 0.35, "outcomes": [0.5]}, "maxIterations": 40})
    result = run_study(s)
    assert len(result.outcomes) == 2
    a, b = result.outcomes
    assert b.report["mass"] > a.report["mass"]
    assert b.report["safetyFactor"] > a.report["safetyFactor"] * 0.9
    out = result.to_dict()
    assert out["outcomes"][0]["bodies"] == 1



def test_local_mcp_job_functions():
    # The tool bodies of `loadpath mcp`, without the MCP SDK: validate, run
    # a job in a child process, read back outcomes with STL paths.
    import os
    import tempfile
    os.environ["LOADPATH_HOME"] = tempfile.mkdtemp(prefix="loadpath-home-")
    from loadpath import mcp_server
    bad = mcp_server.check({**LUG, "supports": []})
    assert not bad["ok"] and "support" in bad["error"]
    job = mcp_server.start({**LUG, "maxIterations": 20})
    assert job["ok"], job
    deadline = time.time() + 300
    while True:
        info, pngs = mcp_server.status(job["jobId"])
        if info["status"] != "running" or time.time() > deadline:
            break
        time.sleep(1.0)
    assert info["status"] == "done", info
    assert os.path.exists(info["outcomes"][0]["stl"])
    try:
        import matplotlib  # noqa: F401  (renders need the render extra)
        assert pngs and pngs[0][:4] == b"\x89PNG"
    except ImportError:
        pass
    try:
        mcp_server.status("../etc")
    except ValueError:
        pass
    else:
        raise AssertionError("job ids must not be paths")


def test_boundary_condition_types():
    from loadpath.domain import boundary_conditions
    from loadpath.fem import HexMesh
    s = study_from_dict({
        **LUG,
        "supports": [{"region": "pin", "fix": "pin"},
                     {"shape": {"type": "box", "min": [-1, -16, -5], "max": [0.01, 16, 5]}}],
        "loadCases": [
            {"name": "torque", "loads": [{"region": "eye", "moment": [0, 0, 5000]}]},
            {"name": "bearing", "loads": [{"region": "pin", "force": [0, -300, 0], "distribution": "bearing"}]},
        ],
    })
    d = build_domain(s)
    bc = boundary_conditions(s, d.mesh, check_loads=False)
    xyz = d.mesh.node_xyz
    # Pure moment: no net force, exactly the requested moment about the centroid.
    f = bc.loads[0].reshape(-1, 3)
    on = np.abs(f).sum(axis=1) > 0
    c = xyz[on].mean(axis=0)
    assert np.allclose(f.sum(axis=0), 0, atol=1e-6)
    assert np.allclose(np.cross(xyz[on] - c, f[on]).sum(axis=0), [0, 0, 5000], rtol=1e-6, atol=1e-6)
    # Bearing: sums to the force and only pushes the half of the bore it faces.
    fb = bc.loads[1].reshape(-1, 3)
    onb = np.abs(fb).sum(axis=1) > 0
    assert np.allclose(fb.sum(axis=0), [0, -300, 0], atol=1e-6)
    assert np.all(xyz[onb][:, 1] <= 1e-6)
    # Pin: springs resist radial and axial motion, not rotation about the axis.
    rows = bc.springs.tocoo()
    n0 = rows.row[0] // 3
    blk = bc.springs[3 * n0:3 * n0 + 3, 3 * n0:3 * n0 + 3].toarray()
    rad = xyz[n0] - np.array([48, 0, xyz[n0][2]])
    tang = np.cross([0, 0, 1], rad / np.linalg.norm(rad))
    assert abs(tang @ blk @ tang) < 1e-9 * np.abs(blk).max()
    assert blk[2, 2] > 0


def test_gravity_matches_beam_theory():
    # Self-weight only on a clamped bar: w L^4 / (8 E I), with w = rho g A.
    s = study_from_dict({**BEAM, "gravity": [0, 0, -9.81], "loadCases": [{"name": "tip", "loads": [
        {"shape": {"type": "box", "min": [99.99, -1, -1], "max": [101, 11, 11]}, "force": [0, 0, -1e-9]}]}],
        "material": {"E": 2000, "nu": 0.3, "strength": 50, "density": 7.85}})
    bar = trimesh.creation.box(extents=[100, 10, 10])
    bar.apply_translation([50, 5, 5])
    rep = verify_part(s, bar, max_cells=40_000, refine=0)
    w = 7.85e-6 * 9.81 * 100          # N/mm
    analytic = w * 100 ** 4 / (8 * 2000 * 10 * 10 ** 3 / 12)
    assert abs(rep["cases"][0]["deflection"] - analytic) / analytic < 0.05, (rep["cases"][0]["deflection"], analytic)


def test_extrusion_and_materials():
    # Extrusion: every column along z carries one density (a 2.5D profile).
    s = study_from_dict({**LUG, "extrusion": "z", "symmetry": []})
    d = build_domain(s)
    res = optimize(d, 0.39, SimpOptions(volume_fraction=0.35, filter_radius=filter_radius(d, None),
                                        max_iterations=40, extrusion=s.extrusion))
    g = d.full_grid(res.x)
    act = d.full_grid(np.ones(d.n_elem)) > 0
    des = act & ~(d.full_grid(d.preserve.astype(float)) > 0.5)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            col = g[i, j][des[i, j]]
            if col.size:
                assert np.ptp(col) < 1e-9
    # Several materials: one outcome each, tagged, best is the lightest.
    r = run_study(study_from_dict({**LUG, "material": ["pa12", "petg"], "maxIterations": 25}))
    names = [o.summary()["material"] for o in r.outcomes]
    assert names == ["pa12", "petg"], names
    assert r.best == int(np.argmin([o.report["mass"] for o in r.outcomes]))


def test_mma_matches_svanberg_toy_problem():
    # Svanberg's reference problem: minimize |x|^2 inside two spheres.
    from loadpath.mma import MMA
    opt = MMA(3, 2, xmin=0, xmax=5, move=1.0)
    x = np.array([4.0, 3.0, 2.0])
    for _ in range(40):
        f = np.array([((x - [5, 2, 1]) ** 2).sum() - 9, ((x - [3, 4, 3]) ** 2).sum() - 9])
        df = np.array([2 * (x - [5, 2, 1]), 2 * (x - [3, 4, 3])])
        xn = opt.update(x, (x ** 2).sum(), 2 * x, f, df)
        if np.abs(xn - x).max() < 1e-8:
            break
        x = xn
    assert np.allclose(x, [2.0175, 1.7800, 1.2375], atol=2e-4), x


def test_constrained_deflection_limit_is_met():
    # Minimum mass with a deflection limit: the optimizer's own measure must
    # land on the limit, from a solid start.
    from loadpath.constrained import Limits, optimize_constrained
    s = study_from_dict(LUG)
    d = build_domain(s)
    res = optimize_constrained(d, s.material.nu,
                               SimpOptions(volume_fraction=0.5, filter_radius=filter_radius(d, None),
                                           max_iterations=60),
                               Limits(None, 0.3, s.material.E))
    last = res.history[-1]
    assert abs(last["deflection.pull"] - 0.3) < 0.03, last


def test_constrained_runs_until_the_lightest_design_stops_gaining():
    # A part that fills a few percent of its box: the stop rule called a
    # volume that moved under 0.002 of the box a stall, which is 5% of this
    # part, and it stopped at 0.042 with the design still shedding 1% an
    # iteration. What is delivered is the lightest design the run checked
    # inside the limit at the sharpest projection, not the step after it.
    from loadpath.constrained import STALL_GAIN, Limits, optimize_constrained
    spec = dict(LUG, designSpace={"type": "box", "min": [0, -30, -4], "max": [60, 30, 4]},
                supports=[{"shape": {"type": "box", "min": [-1, -31, -5], "max": [0.01, 31, 5]}}])
    s = study_from_dict(spec)
    d = build_domain(s)
    opts = SimpOptions(volume_fraction=0.5, filter_radius=filter_radius(d, None), max_iterations=200)
    res = optimize_constrained(d, s.material.nu, opts, Limits(None, 1.0, s.material.E))
    assert res.converged and res.delivered is not None, res.iterations
    inside = [r for r in res.history if r["beta"] >= opts.beta_max and max(r["constraints"]) <= 0.02]
    assert res.delivered["volume"] == min(r["volume"] for r in inside)
    assert abs(res.volume_fraction - res.delivered["volume"]) < 1e-12
    assert abs(res.delivered["deflection.pull"] - 1.0) < 0.03, res.delivered
    assert res.volume_fraction < 0.039, res.volume_fraction
    # over: the lightest design a window back was within STALL_GAIN of it
    back = [r for r in inside if r["iteration"] <= res.iterations - opts.stall_window]
    assert res.delivered["volume"] > (1 - STALL_GAIN) * min(r["volume"] for r in back)
    assert res.volume_fraction < 0.5

def test_union_region_and_dead_material_pruning():
    u = shape_from_spec({"type": "union", "shapes": [
        {"type": "box", "min": [0, 0, 0], "max": [1, 1, 1]},
        {"type": "sphere", "center": [5, 0, 0], "r": 1}]})
    assert u.contains(np.array([[0.5, 0.5, 0.5], [5, 0, 0]])).all()
    assert not u.contains(np.array([[3, 0, 0]]))[0]
    assert abs(u.to_manifold().volume() - (1 + 4 / 3 * np.pi)) < 0.05

    # A cantilever with a strut hanging off its middle into free space: the
    # strut carries nothing and goes, all but a stub at its root (strained
    # by the beam's surface it is welded to); the cantilever stays whole.
    from loadpath.simp import _Analysis, _prune_dead, E_MIN, PENALTY
    spec = dict(BEAM, designSpace={"type": "box", "min": [0, 0, 0], "max": [100, 10, 30]})
    d = build_domain(study_from_dict(spec))
    c = d.mesh.node_xyz[d.mesh.enode].mean(axis=1)
    beam = c[:, 2] < 10
    strut = (np.abs(c[:, 0] - 50) < 3) & (c[:, 2] >= 10)
    xp = np.where(beam | strut, 1.0, 0.0)
    fe = _Analysis(d, 0.3, 1e-8)
    e = E_MIN + xp ** PENALTY * (1 - E_MIN)
    us = fe.solve(e, xp, [None] * len(d.loads), rtol=1e-8)
    out, _ = _prune_dead(fe, d, xp, us, d.loads, ~d.preserve, d.preserve)
    assert (out[beam] == 1.0).all()
    # (stress dies away over about one strut width from the root)
    assert (out[strut & (c[:, 2] > 18)] == 0.0).all()

    # The same strut with a drawn block at its end: it still carries next to
    # nothing, but cutting it would leave the block on its own. The pass is
    # undone and the design comes back as it went in (asked of the shape: a
    # factorization solves the floating block on the void's stiffness where
    # CG would have run out of iterations and raised).
    spec2 = dict(spec, preserve=[{"id": "block", "shape": {"type": "box", "min": [44, 0, 24], "max": [56, 10, 30]}}])
    d2 = build_domain(study_from_dict(spec2))
    assert d2.preserve[(np.abs(c[:, 0] - 50) < 6) & (c[:, 2] > 24)].all()
    xp2 = np.where(beam | strut | d2.preserve, 1.0, 0.0)
    fe2 = _Analysis(d2, 0.3, 1e-8)
    us2 = fe2.solve(E_MIN + xp2 ** PENALTY * (1 - E_MIN), xp2, [None] * len(d2.loads), rtol=1e-8)
    from loadpath.simp import _held_pieces
    assert _held_pieces(fe2, d2, xp2) == 1
    out2, _ = _prune_dead(fe2, d2, xp2, us2, d2.loads, ~d2.preserve, d2.preserve)
    assert (out2 == xp2).all()
    assert _held_pieces(fe2, d2, np.where(strut & (c[:, 2] > 18), 0.0, xp2)) == 2


def test_compliant_inverter():
    # Sigmund's force inverter, small: push right at the left middle, and the
    # right middle should move LEFT. A stiffness design moves it right.
    from loadpath.mechanism import MechanismOptions, optimize_mechanism
    spec = {
        "designSpace": {"type": "box", "min": [0, 0, 0], "max": [40, 20, 2]},
        "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [2.1, 2.1, 3]}},
                     {"shape": {"type": "box", "min": [-1, 17.9, -1], "max": [2.1, 21, 3]}}],
        "loadCases": [
            {"name": "in", "loads": [{"shape": {"type": "box", "min": [-1, 8, -1], "max": [1.1, 12, 3]}, "force": [10, 0, 0]}]},
            {"name": "out", "loads": [{"shape": {"type": "box", "min": [38.9, 8, -1], "max": [41, 12, 3]}, "force": [-1, 0, 0]}]}],
        "material": {"E": 26, "nu": 0.45, "strength": 30, "density": 1.2},
        "goal": {"volumeFraction": 0.3}, "resolution": {"pitch": 2.0}}
    d = build_domain(study_from_dict(spec))
    r = optimize_mechanism(d, 0.45, MechanismOptions(volume_fraction=0.3, filter_radius=3.0, modulus=26,
                                                      k_in=26.0, k_out=1.3, extrusion=2, max_iterations=60))
    assert r.output_displacement > 0, r.output_displacement
    assert r.history[-1]["outputDisplacement"] > 2 * r.history[0]["outputDisplacement"]
    assert abs(r.xphys[~d.preserve].mean() - 0.3) < 0.02


def test_crosscheck_cantilever():
    # the independent tet check against beam theory; optional dependencies
    try:
        import gmsh  # noqa: F401
    except (ImportError, OSError):  # not installed, or its system libs (libGLU) are missing
        print("  (skipped: pip install loadpath[crosscheck])")
        return
    import manifold3d as m3d
    from loadpath.crosscheck import crosscheck
    from loadpath.shapes import trimesh_from_manifold
    spec = dict(BEAM, minMember=4)
    mesh = trimesh_from_manifold(m3d.Manifold.cube((100, 10, 10)).refine(20))
    r = crosscheck(study_from_dict(spec), mesh, size=2.5, contact_band=12)
    c = r["cases"][0]
    # tip deflection F L^3 / 3 E I = 2.0 mm (a clamped face reads a little stiff)
    assert 1.8 < c["deflection"] < 2.1, c["deflection"]
    # bending stress at the clamp, read inside the support's band since PR 118: M c / I there is 6.0 MPa at the
    # surface, and the reading is its average over the material within 1.25 mm (half an element here; crosscheck.
    # _averaged_stress), a hemisphere whose centroid is 3/8 of that deep in a 10 mm section:
    # 6.0 x (1 - 0.375 x 1.25 / 5) = 5.44 MPa (4.79 at the band's edge, x = 12, which was the first place read)
    assert abs(c["peakStress"] - 5.44) < 0.25, c["peakStress"]


def test_crosscheck_layered_beam():
    # FDM layers stacked along the beam (buildDirection +x): the cross-check
    # solves the voxel verify's transversely isotropic stiffness (across the
    # layers 0.85 E, interlayer shear 0.75 G) and checks the bending tension
    # pulling the layers apart against interlayer (0.6) x strength.
    # Timoshenko: 1000e3 / (3 * 1700 * 833.3) + 10 * 100 / (5/6 * 577 * 100)
    # = 2.37 mm; M c / I at the clamp is 6.0 MPa, read as its average over
    # 1.25 mm of material (as test_crosscheck_cantilever): 5.44 MPa.
    try:
        from loadpath.crosscheck import mesher_missing
        if mesher_missing():
            raise ImportError
    except ImportError:
        print("  (skipped: pip install loadpath[crosscheck])")
        return
    import manifold3d as m3d
    from loadpath.crosscheck import crosscheck, unsupported
    from loadpath.shapes import trimesh_from_manifold
    from loadpath.verify import STRESS_ALLOWANCE
    st = study_from_dict(dict(BEAM, minMember=4, process={"type": "fdm", "buildDirection": "+x"}))
    assert unsupported(st) is None
    mesh = trimesh_from_manifold(m3d.Manifold.cube((100, 10, 10)).refine(20))
    r = crosscheck(st, mesh, size=2.5, contact_band=12)
    c = r["cases"][0]
    assert 2.25 < c["deflection"] < 2.45, c["deflection"]
    assert abs(c["interlayerStress"] - 5.44) < 0.25, c["interlayerStress"]
    # the bond governs: 0.6 * 50 / (5.44 * allowance)
    assert abs(r["safetyFactor"] - 0.6 * 50 / (5.44 * STRESS_ALLOWANCE)) < 0.06 * r["safetyFactor"], r["safetyFactor"]


def test_crosscheck_calculix_layered():
    # CalculiX on the same quadratic mesh, the layered FDM beam (layers
    # stacked along it): engineering constants in the layers' frame and an
    # *ORIENTATION on the build direction, the bond check from its stresses.
    # It agreed with the native P2 solve to 4 digits.
    import shutil
    from loadpath.crosscheck import mesher_missing
    if shutil.which("ccx") is None or mesher_missing():
        print("  (skipped: CalculiX ccx not on PATH, or no tet mesher)")
        return
    import manifold3d as m3d
    from loadpath.crosscheck import crosscheck
    from loadpath.shapes import trimesh_from_manifold
    st = study_from_dict(dict(BEAM, minMember=4, process={"type": "fdm", "buildDirection": "+x"}))
    mesh = trimesh_from_manifold(m3d.Manifold.cube((100, 10, 10)).refine(20))
    r = crosscheck(st, mesh, size=2.5, contact_band=12, backend="both")
    a, b = r["cases"][0], r["calculix"]["cases"][0]
    assert abs(a["deflection"] - b["deflection"]) < 0.01 * a["deflection"], (a["deflection"], b["deflection"])
    assert abs(a["interlayerStress"] - b["interlayerStress"]) < 0.03 * a["interlayerStress"], \
        (a["interlayerStress"], b["interlayerStress"])
    assert abs(r["safetyFactor"] - r["calculix"]["safetyFactor"]) < 0.03 * r["safetyFactor"]
    # Timoshenko with E across the layers 0.85 E and interlayer shear 0.75 G
    assert 2.25 < b["deflection"] < 2.45, b["deflection"]


def test_search_confirms_on_tets():
    # goal.confirm "tet": the delivered pick is the tet mesh's reading, at
    # or above the target, and the rest of the search is read through it
    from loadpath.crosscheck import unsupported
    assert "heat" in unsupported(study_from_dict({**LUG, "thermal": {"ambient": 60}}))
    assert unsupported(study_from_dict({**LUG, "gravity": [0, 0, -9.81]})) is None   # its weight (test_crosscheck_loads.py)
    if unsupported(study_from_dict(LUG)):
        print("  (skipped: pip install loadpath[crosscheck])")
        return
    s = study_from_dict({**LUG, "goal": {"safetyFactor": 4.0, "volumeFraction": 0.3, "confirm": "tet"},
                         "maxIterations": 40})
    result = run_study(s)
    best = result.outcomes[result.best]
    c = best.report["confirm"]
    assert c["method"] == "tet" and best.report["safetyFactor"] == c["safetyFactor"] >= 4.0, c
    assert best.report["voxelSafetyFactor"] > 0
    others = [o for o in result.outcomes if o is not best and "confirm" not in o.report]
    assert all("calibration" in o.report for o in others) or not others


def test_auto_method_keeps_the_lighter():
    # goal.method auto: the search first; the constrained method runs only
    # when the search's part idles (low stressUtilization), and the lighter
    # passing part is kept
    import loadpath.study as ST
    from loadpath.study import Outcome, StudyResult
    s = study_from_dict({**LUG, "goal": {"safetyFactor": 2.0, "method": "auto"}})
    calls = []

    def fake(st, on_progress=None, should_stop=None, fallback=True):
        calls.append(st.goal.method)
        mass, util = {"search": (30.0, U[0]), "constrained": (20.0, 0.3)}[st.goal.method]
        o = Outcome(0.2, None, {"mass": mass, "stressUtilization": util, "safetyFactor": SF[0], "cases": []},
                    {}, {}, passes=True)
        return StudyResult(st, {}, [o], 0, 1.0)

    real = ST._run_single
    try:
        ST._run_single = lambda st, *a, **k: real(st, *a, **k) if st.goal.method == "auto" else fake(st, *a, **k)
        U, SF = [0.1], [2.1]
        r = ST._run_single(s)
        assert calls == ["search", "constrained"] and r.choice["method"] == "constrained", r.choice
        assert r.outcomes[r.best].report["mass"] == 20.0
        calls.clear()
        U = [0.36]   # past the probe's outer band, and close to its limit (margin 1.05)
        r = ST._run_single(s)
        assert calls == ["search"] and r.choice["method"] == "search", r.choice
        calls.clear()
        # ... the same part with strength to spare (the search stepped over a
        # cliff: safety factor 7.7 for a goal of 3 on the bell crank): however
        # evenly it is worked, the constrained method gets a part
        SF = [5.2]
        r = ST._run_single(s)
        assert calls == ["search", "constrained"] and r.choice["method"] == "constrained", r.choice
        assert r.outcomes[r.best].report["mass"] == 20.0 and abs(r.choice["searchMargin"] - 2.6) < 1e-9
        assert ST._strength_to_spare(1.3) and not ST._strength_to_spare(1.29)
        assert not ST._strength_to_spare(None) and not ST._strength_to_spare(float("inf"))
    finally:
        ST._run_single = real


def test_crosscheck_calculix_agrees():
    # CalculiX on the same quadratic mesh and boundary conditions: the two
    # solvers' deflection and peak stress agree; a support sliding in x and y
    # (held in z only) at the tip side is honoured by both
    import shutil
    try:
        import gmsh  # noqa: F401
    except (ImportError, OSError):
        print("  (skipped: pip install loadpath[crosscheck])")
        return
    if shutil.which("ccx") is None:
        print("  (skipped: CalculiX ccx not on PATH)")
        return
    import manifold3d as m3d
    from loadpath.crosscheck import crosscheck
    from loadpath.shapes import trimesh_from_manifold
    mesh = trimesh_from_manifold(m3d.Manifold.cube((100, 10, 10)).refine(20))
    spec = dict(BEAM, minMember=4, supports=BEAM["supports"] + [
        {"shape": {"type": "box", "min": [60, -1, -1], "max": [70, 11, 0.01]}, "fix": "z"}])
    r = [crosscheck(study_from_dict(spec), mesh, size=2.5, contact_band=12, backend=b, mesher="gmsh")
         for b in ("native", "ccx")]
    a, b = r[0]["cases"][0], r[1]["cases"][0]
    assert abs(a["deflection"] - b["deflection"]) < 0.01 * a["deflection"], (a["deflection"], b["deflection"])
    assert abs(a["peakStress"] - b["peakStress"]) < 0.05 * a["peakStress"], (a["peakStress"], b["peakStress"])
    # propped: far stiffer than the 2.0 mm free cantilever
    assert a["deflection"] < 1.0, a["deflection"]


def test_process_layers_weaken_across_build_direction():
    # A cantilever bent along x: printed with layers stacking along x (FDM,
    # buildDirection +x) its bending tension pulls the layers apart, so the
    # safety factor drops to the interlayer fraction; stacked along z it
    # does not. SLS sets no layer penalty and no overhang control.
    mesh = trimesh.creation.box(extents=[100, 10, 10])
    mesh.apply_translation([50, 5, 5])
    plain = verify_part(study_from_dict(BEAM), mesh, refine=0)["safetyFactor"]
    across = verify_part(study_from_dict(dict(BEAM, process={"type": "fdm", "buildDirection": "+x"})), mesh,
                         refine=0)["safetyFactor"]
    along = verify_part(study_from_dict(dict(BEAM, process={"type": "fdm", "buildDirection": "+z"})), mesh,
                        refine=0)["safetyFactor"]
    assert abs(across / plain - 0.6) < 0.05, (across, plain)
    assert along > 0.9 * plain, (along, plain)
    s = study_from_dict(dict(BEAM, process="fdm"))
    assert s.print_direction == (2, 1) and s.min_member >= 1.6
    assert study_from_dict(dict(BEAM, process="sls")).print_direction is None




def test_crease_metric_finds_unfilleted_junctions():
    """A post stuck on a plate has a sharp concave ring where they meet; the
    same post on the plate as preserved geometry is the user's, and a plate
    alone has none."""
    from loadpath.verify import _creases

    plate = trimesh.creation.box(extents=(40, 40, 4))
    post = trimesh.creation.cylinder(radius=5, height=20, sections=64)
    post.apply_translation((0, 0, 10))
    part = trimesh.boolean.union([plate, post], engine="manifold")
    st = study_from_dict({**BEAM, "designSpace": {"type": "box", "min": [-20, -20, -2], "max": [20, 20, 20]}})
    ring = _creases(st, part)
    assert abs(ring["creaseLength"] - 2 * np.pi * 5) < 1.5, ring["creaseLength"]
    assert np.allclose(ring["creaseAt"][0]["at"][2], 2.0, atol=0.2), ring["creaseAt"]
    assert _creases(st, plate)["creaseLength"] == 0.0
    st_p = study_from_dict({**BEAM, "designSpace": {"type": "box", "min": [-20, -20, -2], "max": [20, 20, 20]},
                            "preserve": [{"id": "plate", "shape": {"type": "box", "min": [-20, -20, -2], "max": [20, 20, 2]}},
                                         {"id": "post", "shape": {"type": "cylinder", "p0": [0, 0, 0], "p1": [0, 0, 20], "r": 5}}]})
    assert _creases(st_p, part)["creaseLength"] < 1.0


def test_closed_bore_is_flagged():
    """A bore the part closes over at one end is a blind hole no screw can be
    driven through; a through bore is fine."""
    from loadpath.verify import _closed_bores

    block = trimesh.creation.box(extents=(20, 20, 20))
    base = {**BEAM, "designSpace": {"type": "box", "min": [-10, -10, -10], "max": [10, 10, 10]}}
    for z1, closed in ((4.0, True), (12.0, False)):
        st = study_from_dict({**base, "keepOut": [
            {"id": "bore", "shape": {"type": "cylinder", "p0": [0, 0, -12], "p1": [0, 0, z1], "r": 2.5}}]})
        bore = trimesh.creation.cylinder(radius=2.5, segment=[[0, 0, -12], [0, 0, z1]])
        part = trimesh.boolean.difference([block, bore], engine="manifold")
        found = _closed_bores(st, part)
        assert bool(found) == closed, (z1, found)
        if closed:
            assert found[0]["end"] == "p1"
    # a clearance volume (a drive, a spring's sweep) may end against material
    st = study_from_dict({**base, "keepOut": [
        {"id": "drive", "bore": False,
         "shape": {"type": "cylinder", "p0": [0, 0, -12], "p1": [0, 0, 4.0], "r": 2.5}}]})
    bore = trimesh.creation.cylinder(radius=2.5, segment=[[0, 0, -12], [0, 0, 4.0]])
    assert _closed_bores(st, trimesh.boolean.difference([block, bore], engine="manifold")) == []


def test_a_blind_tapped_hole_is_not_a_closed_bore():
    """A screw from the mating part threads into a blind hole: material past
    the hole's far end is its floor."""
    from loadpath.verify import _closed_bores

    block = trimesh.creation.box(extents=(20, 20, 20))
    st = study_from_dict({**BEAM, "designSpace": {"type": "box", "min": [-10, -10, -10], "max": [10, 10, 10]},
                          "fasteners": [{"id": "s", "size": "M4", "seat": [0, 0, -10], "direction": "+z", "grip": 0,
                                         "end": "thread", "headOn": "mating", "threadLength": 8}]})
    tap = next(k.shape for k in st.keep_out if k.id == "s-tap")
    hole = trimesh.creation.cylinder(radius=tap.r, segment=[tap.p0 - [0, 0, 2], tap.p1])
    assert _closed_bores(st, trimesh.boolean.difference([block, hole], engine="manifold")) == []
    # ...and an ordinary bore of the same shape, closed at that end, still is one
    plain = study_from_dict({**BEAM, "designSpace": {"type": "box", "min": [-10, -10, -10], "max": [10, 10, 10]},
                             "keepOut": [{"id": "bore", "shape": {"type": "cylinder", "p0": list(tap.p0),
                                                                  "p1": list(tap.p1), "r": tap.r}}]})
    assert _closed_bores(plain, trimesh.boolean.difference([block, hole], engine="manifold"))



def test_closed_bore_names_a_drawn_shape_filling_its_clearance():
    """A bore running into a bearing pocket marked "bore": false is closed when
    a drawn hub fills the pocket (a clearance keep-out does not cut what is
    drawn); the check names the pocket and the hub, and the warning says to
    set cutsPreserve (the wrist link's insert bore, closed by its idler hub)."""
    from loadpath.study import closed_bore_warning
    from loadpath.verify import _closed_bores

    block = trimesh.creation.box(extents=(20, 20, 20))
    st = study_from_dict({**BEAM, "designSpace": {"type": "box", "min": [-10, -10, -10], "max": [10, 10, 10]},
                          "preserve": [{"id": "hub", "shape": {"type": "cylinder", "p0": [0, 0, 3],
                                                               "p1": [0, 0, 9], "r": 6}}],
                          "keepOut": [{"id": "insert", "shape": {"type": "cylinder", "p0": [0, 0, -12],
                                                                 "p1": [0, 0, 4], "r": 2.5}},
                                      {"id": "pocket", "bore": False,
                                       "shape": {"type": "cylinder", "p0": [0, 0, 4], "p1": [0, 0, 8], "r": 4}}]})
    bore = trimesh.creation.cylinder(radius=2.5, segment=[[0, 0, -12], [0, 0, 4]])
    found = _closed_bores(st, trimesh.boolean.difference([block, bore], engine="manifold"))
    assert found and found[0]["filledClearances"] == [{"keepOut": "pocket", "drawn": ["hub"]}], found
    assert "cutsPreserve" in closed_bore_warning(found)
    # a pocket cut out of the drawn hub leaves the bore open
    pocket = trimesh.creation.cylinder(radius=4, segment=[[0, 0, 4], [0, 0, 8]])
    open_part = trimesh.boolean.difference([block, bore, pocket], engine="manifold")
    assert _closed_bores(st, open_part) == []

def test_surface_thickness_reads_a_plate_without_a_grid():
    """A 2.05 mm plate reads 2.05 from the surface rays, at any grid."""
    from loadpath.verify import surface_thickness

    plate = trimesh.creation.box(extents=(40, 40, 2.05))
    p1, p5 = surface_thickness(plate, samples=3000)
    assert abs(p5 - 2.05) < 0.02 and abs(p1 - 2.05) < 0.02, (p1, p5)


def test_surface_thickness_reads_walls_and_not_the_edges_of_a_block():
    # a 30 x 30 x 12 mm block with one side slanted 30 degrees: rays beside its 60 degree edge leave by the slant.
    # A 1 mm fin on it is thin and still read
    from loadpath.verify import surface_thickness

    x = 12.0 * np.tan(np.radians(30.0))
    block = trimesh.convex.convex_hull([(a, y, z) for y in (0, 30) for a, z in ((0, 0), (30, 0), (0, 12), (30 - x, 12))])
    assert surface_thickness(block, samples=2000)[0] > 11.5
    fin = trimesh.creation.box((1.0, 30.0, 20.0), trimesh.transformations.translation_matrix((5.0, 15.0, 21.0)))
    assert abs(surface_thickness(trimesh.boolean.union([block, fin]), samples=2000)[1] - 1.0) < 0.01


def test_surface_thickness_leaves_out_the_users_own_walls():
    """A 1.5 mm plate that is the study's own preserved geometry is not read
    as a thin member; a 4 mm block grown onto it is what gets measured."""
    from types import SimpleNamespace

    from loadpath.verify import surface_thickness

    plate = trimesh.creation.box(bounds=[[-20, -20, 0], [20, 20, 1.5]])
    # the block overlaps the plate by 1 mm (meeting it only along an edge, it was two bodies: integrity refuses that)
    block = trimesh.creation.box(bounds=[[-30, -20, 1.5], [-19, 20, 5.5]])
    part = trimesh.boolean.union([plate, block], engine="manifold")
    study = SimpleNamespace(preserve=[SimpleNamespace(shape=Box([-20, -20, 0], [20, 20, 1.5]))], keep_out=[])
    assert surface_thickness(part, samples=3000)[1] < 1.6
    assert surface_thickness(part, samples=3000, study=study)[1] > 3.5


def test_snap_runs_the_body_flush_with_a_boss_face():
    """A body whose underside lies 0.3 mm above a boss's end face goes onto
    the face's plane over the boss and a cell past its rim, eases back to
    where it was further out, and keeps its sides and top where they were."""
    from loadpath.reconstruct import _snap_to_flat_faces

    boss = Cylinder([0, 0, 0], [0, 0, 5], 10)
    slab = trimesh.creation.box(extents=(60, 60, 2.6), transform=trimesh.transformations.translation_matrix([0, 0, 1.6]))
    slab = slab.subdivide().subdivide().subdivide()
    before = slab.vertices.copy()
    _snap_to_flat_faces(slab, [boss], reach=1.0, spread=4.0)
    v = slab.vertices
    r = np.hypot(before[:, 0], before[:, 1])
    under = np.isclose(before[:, 2], 0.3)
    assert np.allclose(v[under & (r < 11.0), 2], 0.0, atol=1e-9)
    assert np.allclose(v[under & (r > 15.0), 2], 0.3)
    assert np.allclose(v[~under], before[~under])


def test_snap_moves_a_wall_with_the_floor_beside_it():
    """A floor just off two bosses' common plane, with steep dimples in it: the floor goes onto the plane, whatever stood
    higher off it still does (moved by each vertex's own normal, a wall's foot fell behind the floor and the skin folded
    over: flakes on the motor mount), and the second face in the same plane moves nothing twice."""
    from loadpath.reconstruct import _snap_to_flat_faces

    def floor():
        x, y = np.meshgrid(np.arange(-12, 12.1, 0.5), np.arange(-12, 12.1, 0.5), indexing="ij")
        z = 0.3 + 1.6 * np.clip(np.sin(1.3 * x) * np.sin(1.1 * y) - 0.4, 0.0, None)
        i = np.arange(x.size).reshape(x.shape)
        a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
        return trimesh.Trimesh(np.c_[x.ravel(), y.ravel(), z.ravel()], np.r_[np.c_[a, c, b], np.c_[a, d, c]], process=False)

    bosses = [Cylinder([x, 0, 0], [x, 0, 5], 6) for x in (-5, 5)]
    was = floor()
    one, two = (_snap_to_flat_faces(floor(), b, reach=1.0, spread=4.0) for b in (bosses[:1], bosses[:1] * 2))
    assert np.allclose(one.vertices, two.vertices)
    both = _snap_to_flat_faces(floor(), bosses, reach=1.0, spread=4.0)
    flat = np.isclose(was.vertices[:, 2], 0.3) & (np.abs(was.vertices[:, 0]) < 8) & (np.abs(was.vertices[:, 1]) < 3)
    assert np.allclose(both.vertices[flat, 2], 0.0, atol=1e-9)
    order = np.argsort(was.vertices[:, 2])
    near = np.hypot(np.abs(was.vertices[:, 0]) - 5, was.vertices[:, 1]) < 6
    z0, z1 = was.vertices[order][near[order], 2], both.vertices[order][near[order], 2]
    assert (np.diff(z1)[np.diff(z0) > 1e-6] > -1e-9).all()


def test_lattice_infill_is_lighter_and_walled():
    """A gyroid infill under a skin: much lighter than solid, one body, its
    voids enclosed; open (no skin) leaves nothing enclosed; graded by the
    stress, it keeps more material than the uniform one."""
    from loadpath.lattice import LatticeOptions, lattice_infill, tpms

    # the distance approximation: a step along the gradient by d lands on
    # the surface, to within a few percent of d
    p = np.random.default_rng(0).uniform(0, 10, (2000, 3))
    d = tpms("gyroid", p, 10.0)
    near = np.abs(d) < 0.5
    eps = 1e-4
    g = np.stack([(tpms("gyroid", p + eps * e, 10.0) - d) / eps for e in np.eye(3)], axis=1)
    q = p - d[:, None] * g / np.linalg.norm(g, axis=1, keepdims=True)
    assert np.abs(tpms("gyroid", q[near], 10.0)).max() < 0.05
    st = study_from_dict({**BEAM, "designSpace": {"type": "box", "min": [0, 0, 0], "max": [40, 20, 20]},
                          "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.01, 21, 21]}}],
                          "loadCases": [{"name": "tip", "loads": [
                              {"shape": {"type": "box", "min": [39.99, -1, -1], "max": [41, 21, 21]},
                               "force": [0, 0, -400]}]}]})
    block = trimesh.creation.box(extents=(40, 20, 20))
    block.apply_translation((20, 10, 10))
    o = LatticeOptions(cell=8.0, step=0.4)
    m, info = lattice_infill(st, block, None, o)
    assert 0.3 < info["volumeRatio"] < 0.7, info
    rep = verify_part(st, m, refine=0)
    assert rep["bodies"] == 1 and rep["enclosedCavityVolume"] > 1000, rep["enclosedCavityVolume"]
    o_open = LatticeOptions(cell=8.0, step=0.4, skin=0.0)
    m2, info2 = lattice_infill(st, block, None, o_open)
    assert info2["volumeRatio"] < info["volumeRatio"]
    assert verify_part(st, m2, refine=0)["enclosedCavityVolume"] < 1.0
    solid = verify_part(st, block, refine=0, fields=True)
    _, graded = lattice_infill(st, block, solid["fields"], o)
    assert graded["volumeRatio"] > info["volumeRatio"]


def test_lattice_homogenization_matches_the_fits():
    """A coarse unit-cell homogenization lands within 15% of the fitted
    modulus and wall stress factor the sizing uses."""
    from loadpath.lattice import homogenize, sheet_modulus, sheet_stress_factor

    h = homogenize("gyroid", 0.12, n=24)
    assert 0.3 < h["rho"] < 0.4 and 0.3 < h["nu"] < 0.36, h
    assert abs(h["E"] / float(sheet_modulus("gyroid", h["rho"])) - 1) < 0.15, h
    assert abs(h["stressFactor"] / float(sheet_stress_factor("gyroid", h["rho"])) - 1) < 0.15, h


def test_lattice_sized_to_a_safety_factor_drains_and_holds():
    """Homogenized sizing on a cantilever block printed in SLS: much lighter
    than solid, the delivered lattice verifies at the target (the prediction
    errs safe), drain holes open every void and sit on flat faces, and no
    wall is under the process's minimum."""
    from loadpath.lattice import LatticeOptions, lattice_infill

    st = study_from_dict({**BEAM, "designSpace": {"type": "box", "min": [0, 0, 0], "max": [48, 20, 20]},
                          "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.01, 21, 21]}}],
                          "process": "sls",
                          "loadCases": [{"name": "tip", "loads": [
                              {"shape": {"type": "box", "min": [47.99, -1, -1], "max": [49, 21, 21]},
                               "force": [0, 0, -500]}]}]})
    block = trimesh.creation.box(extents=(48, 20, 20))
    block.apply_translation((24, 10, 10))
    # scalar sizing pinned: a drain hole's cut can leave a one-sample sliver
    # next to the wall it passes (wallP1 0.48 mm); which layouts it hits is
    # luck (the tensor sizing here, or the scalar one at target 1.3 or 1.4)
    m, info = lattice_infill(st, block, None, LatticeOptions(cell=8.0, target_sf=1.2, anisotropic=False))
    pr = info["printability"]
    assert info["volumeRatio"] < 0.75, info["volumeRatio"]
    assert pr["drainHoles"] and pr["trappedVolume"] < 1.0 and pr["drainOk"], pr
    for h in pr["drainHoles"]:
        assert max(abs(c) for c in h["normal"]) > 0.95, h      # on a face, not an edge
    assert pr["wallP1"] > 0.9 * 0.8, pr["wallP1"]
    rep = verify_part(st, m, refine=0, max_cells=120_000)
    assert rep["bodies"] == 1 and rep["enclosedCavityVolume"] < 1.0, rep["enclosedCavityVolume"]
    assert rep["safetyFactor"] > 0.9 * 1.2, (rep["safetyFactor"], info["sizing"]["predictedSF"])


def test_heat_exchanger_fluids_are_isolated_and_connected():
    """Two fluids through one gyroid: each port reaches its partner and never
    the other fluid, the wall between them is the sheet's, and the mesh is
    closed."""
    from loadpath.heatx import design_heat_exchanger, heat_exchanger_from_spec

    hx = heat_exchanger_from_spec({"core": {"type": "box", "min": [0, 0, 0], "max": [20, 20, 16]},
                                   "cell": 8, "wall": 1.0, "header": 4, "portDiameter": 5, "portLength": 3})
    mesh, rep = design_heat_exchanger(hx)
    assert rep["isolated"] and all(rep["connected"].values()), rep["ports"]
    assert rep["minWallBetweenFluids"] > 0.8, rep["minWallBetweenFluids"]
    assert mesh.is_watertight
    assert 0.5 < rep["A"]["coreVolume"] / rep["B"]["coreVolume"] < 2.0
    # rounded mouths (blend, a quarter cell by default) open the channels' ends a little
    # and cut their entry loss, without coming nearer the other fluid
    assert rep["blend"] == 2.0
    hx.blend = 0.0
    _, sharp = design_heat_exchanger(hx)
    assert sharp["isolated"] and rep["A"]["volume"] > sharp["A"]["volume"]
    from loadpath.heatx_thermal import rate_design
    duty = {"A": {"fluid": "water", "lPerMin": 1}, "B": {"fluid": "water", "lPerMin": 1}}
    k_round, k_sharp = (rate_design(hx, r, duty)["fluids"]["A"]["mouthEntryK"] for r in (rep, sharp))
    assert k_round < 0.3 * k_sharp, (k_round, k_sharp)
    try:
        heat_exchanger_from_spec({"core": {"type": "box", "min": [0, 0, 0], "max": [20, 20, 16]},
                                  "cell": 2, "wall": 1.0})
        raise AssertionError("a cell under 3 walls should be refused")
    except ValueError:
        pass


def test_heat_exchanger_on_a_cylinder_counterflow():
    """A cylindrical core, A through the end caps and B in and out through
    the side: the zones follow the curved surface, the plenums print
    without support, and the two fluids stay apart."""
    from loadpath.heatx import design_heat_exchanger, heat_exchanger_from_spec

    hx = heat_exchanger_from_spec({"core": {"type": "cylinder", "center": [0, 0, 16], "axis": "z", "length": 32, "r": 10},
                                   "layout": "counter", "axes": "zx", "cell": 7, "wall": 1.2, "header": 4,
                                   "portDiameter": 4, "portLength": 3})
    hx.step = 0.45
    mesh, rep = design_heat_exchanger(hx)
    assert rep["isolated"] and all(rep["connected"].values()), rep["ports"]
    assert rep["minWallBetweenFluids"] > 1.0, rep["minWallBetweenFluids"]
    assert rep["minOuterWall"] > 1.0, rep["minOuterWall"]
    assert mesh.is_watertight
    z = rep["zones"]
    assert z["A-in"]["roof"] == z["A-out"]["roof"] == "pyramid"
    assert z["A-out"]["port"][1] == [0.0, 0.0, 1.0] and abs(z["B-in"]["port"][1][2]) < 1e-6
    # what leans past 45 degrees is the side plenums' round vault crowns (4 mm spans FDM bridges):
    # nothing inside is wider than a crown the process closes
    assert rep["overhangArea"] < 250.0, rep["overhangArea"]
    assert rep["internalCeilings"]["unbuildableArea"] < 10.0, rep["internalCeilings"]
    assert min(rep["A"]["coreReached"], rep["B"]["coreReached"]) > 0.95


def test_heat_exchanger_rating_limits_and_geometry():
    """Effectiveness-NTU at its limits, the gyroid's hydraulic diameter
    against a published exchanger, and the wall's share for polymer."""
    from loadpath.heatx_thermal import _effectiveness, rate, tpms_geometry

    assert np.isclose(_effectiveness(2.0, 1.0, "counter"), 2.0 / 3.0)
    assert np.isclose(_effectiveness(1.5, 0.0, "cross"), 1 - np.exp(-1.5))
    assert _effectiveness(2.0, 0.5, "counter") > _effectiveness(2.0, 0.5, "cross")
    # Dixit et al. 2022: 4.6 mm gyroid at 80% porosity, Dh 2.39 mm
    t = 0.2 * 4.6 / 3.09
    assert abs(tpms_geometry("gyroid", 4.6, t)["dh"] - 2.39) < 0.05
    duty = {"A": {"fluid": "water60", "lPerMin": 1, "tIn": 60}, "B": {"fluid": "water", "lPerMin": 1, "tIn": 20}}
    poly = rate("gyroid", 8, 0.8, 40e3, [50, 50], {**duty, "wall": "petg"}, "counter")
    metal = rate("gyroid", 8, 0.8, 40e3, [50, 50], {**duty, "wall": "alsi10mg"}, "counter")
    assert poly["wallResistanceShare"] > 0.6 and metal["wallResistanceShare"] < 0.05
    assert metal["effectiveness"] > poly["effectiveness"]
    q = poly["duty"]
    assert np.isclose(q, poly["fluids"]["A"]["massFlow"] * 4185 * (60 - poly["tOut"]["A"]))


def test_fasteners_expand_to_rings_keepouts_and_preload():
    """A fastener becomes a seat ring and a face ring (or a thread sleeve),
    a clear bore and head path, and a self-balanced preload case."""
    base = {**BEAM, "designSpace": {"type": "box", "min": [0, -10, -10], "max": [30, 10, 10]}}
    st = study_from_dict({**base, "fasteners": [
        {"id": "a", "size": "M4", "seat": [30, 0, 0], "direction": "-x", "grip": 20, "end": "face"},
        {"id": "b", "size": "M3", "seat": [30, 5, 5], "direction": [-1, 0, 0], "grip": 10, "end": "thread",
         "insert": 4.0, "preload": 100}]})
    pres = {r.id: r.shape for r in st.preserve}
    keep = {r.id: r.shape for r in st.keep_out}
    assert set(pres) == {"a-seat", "a-face", "b-seat", "b-thread"}
    assert set(keep) == {"a-bore", "a-head", "b-bore", "b-head", "b-tap"}
    assert pres["a-seat"].r_inner == keep["a-bore"].r and pres["a-seat"].r > 4.25
    assert abs(pres["a-face"].p1[0] - 10.0) < 1e-9          # 20 mm in from the seat
    assert keep["a-head"].p1[0] > 30 + 50                    # driver room out past the seat
    assert abs(pres["b-thread"].r_inner - 2.0) < 1e-9        # the insert's bore
    pre = [c for c in st.load_cases if c.name == "preload"][0]
    total = sum(ld.force for ld in pre.loads)
    assert np.allclose(total, 0.0) and len(pre.loads) == 4
    assert np.isclose(np.linalg.norm(pre.loads[2].force), 100.0)
    # driven from the mating part into a tapped hole: nothing to keep clear
    # for a head here
    st = study_from_dict({**base, "fasteners": [
        {"id": "c", "size": "M3", "seat": [30, 0, 0], "direction": "-x", "grip": 0.0, "end": "thread",
         "headOn": "mating", "threadLength": 8}]})
    assert {r.id for r in st.keep_out} == {"c-bore", "c-tap"}
    assert {r.id for r in st.preserve} == {"c-seat", "c-thread"}
    # ISO 4762 heads by default (M4: 7 mm, so a 9 mm head path with the
    # 1 mm ring), and a counterbore sets the head path's width
    assert abs(keep["a-head"].r - 4.5) < 1e-9, keep["a-head"].r
    st = study_from_dict({**base, "fasteners": [
        {"id": "a", "size": "M4", "seat": [30, 0, 0], "direction": "-x", "grip": 20, "counterbore": 8}]})
    assert abs({r.id: r.shape for r in st.keep_out}["a-head"].r - 4.0) < 1e-9
    # a slab over the whole face the bolts go through glues it down: noted
    from loadpath.tasks import _glued_faces
    glued = study_from_dict({**base, "supports": [{"shape": {"type": "box", "min": [29.5, -11, -11],
                                                             "max": [30.5, 11, 11]}, "fix": "x"}],
                             "fasteners": [{"id": "a", "size": "M4", "seat": [30, 0, 0], "direction": "-x",
                                            "grip": 20}]})
    # ...and is written as what it is: a plate that pushes (away from it), the bolt bores held
    # across, the screw head holding the part along its axis (no glued face left to name)
    assert not _glued_faces(glued)
    sup = {(x.region, x.push is not None): x for x in glued.supports}
    slab = [x for x in glued.supports if x.region is None][0]
    assert tuple(slab.push) == (-1.0, 0.0, 0.0) and not any(slab.fix)
    assert (None, True) in sup and ("a-bore", False) in sup and ("a-seat", True) in sup
    assert not _glued_faces(study_from_dict(base))
    try:
        study_from_dict({**base, "fasteners": [
            {"id": "a", "size": "M4", "seat": [30, 0, 0], "direction": "-x", "grip": 20, "counterbore": 6}]})
        raise AssertionError("a counterbore narrower than the head passed")
    except ValueError as exc:
        assert "counterbore" in str(exc)


def test_mesh_fidelity_counts_cells_the_mesh_dropped():
    """The run compares the delivered mesh with the optimized field on the
    optimizer's grid: a mesh that keeps the field loses nothing, one that
    keeps half of it is reported (and warned about) as losing half."""
    import trimesh

    from loadpath.domain import build_domain
    from loadpath.study import mesh_fidelity

    d = build_domain(study_from_dict(BEAM))
    xp = np.ones(d.mesh.n_elem)
    lo = np.asarray(d.origin); hi = lo + np.asarray(d.dims) * d.pitch
    whole = trimesh.creation.box(bounds=[lo, hi])
    assert mesh_fidelity(d, xp, whole)["lostSolidCells"] < 0.01
    half = trimesh.creation.box(bounds=[lo, [0.5 * (lo[0] + hi[0]), hi[1], hi[2]]])
    f = mesh_fidelity(d, xp, half)
    assert 0.4 < f["lostSolidCells"] < 0.6, f
    # a cell is lost when its centre is outside: a face pulled in by less
    # than half a cell on the low side of every axis loses none (read a
    # quarter cell off-centre, the whole low layer of each counted as lost)
    shy = trimesh.creation.box(bounds=[lo + 0.3 * d.pitch, hi])
    assert mesh_fidelity(d, xp, shy)["lostSolidCells"] == 0.0


def test_status_file_is_never_read_half_written():
    # the writer used to truncate status.json in place: a reader polling it
    # (the MCP status call) could open it empty
    import json, os, tempfile, threading
    from loadpath.__main__ import _put_json
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "status.json")
        _put_json(path, {"state": "running", "n": 0})
        stop = threading.Event()

        def write():
            n = 0
            while not stop.is_set():
                n += 1
                _put_json(path, {"state": "running", "n": n, "pad": "x" * 4000})
        th = threading.Thread(target=write)
        th.start()
        try:
            for _ in range(3000):
                with open(path) as fh:
                    assert json.load(fh)["state"] == "running"
        finally:
            stop.set()
            th.join()
        assert os.listdir(d) == ["status.json"]


def test_run_status_notices_a_dead_run():
    """A run killed outright cannot write its own end: `loadpath status`
    checks the pid and says `died` instead of `running` forever."""
    import json
    import os
    import tempfile

    from loadpath.__main__ import run_status

    d = tempfile.mkdtemp()
    with open(os.path.join(d, "status.json"), "w") as fh:
        json.dump({"state": "running", "pid": 2 ** 22 + 12345, "started": 0}, fh)
    assert run_status(d)["state"] == "died"
    with open(os.path.join(d, "status.json"), "w") as fh:
        json.dump({"state": "running", "pid": os.getpid(), "started": 1.0}, fh)
    st = run_status(d)       # pytest's own process: alive, and its command line names loadpath's tests
    assert st["state"] == "running" and st["elapsedSeconds"] > 0, st
    assert run_status(os.path.join(d, "nope"))["state"] == "none"


def test_status_hands_over_a_confirmed_part():
    """While a run goes on, `loadpath status` offers the lightest part that
    has passed its re-check (the tet cross-check), not a lighter one that
    has only passed its analysis grid; a part read again replaces its own
    line, and two parts at one fraction keep a file each."""
    import json
    import os
    import tempfile

    import trimesh

    from loadpath.__main__ import run_status
    from loadpath.study import Outcome, _save_partial

    d = tempfile.mkdtemp()
    with open(os.path.join(d, "status.json"), "w") as fh:
        json.dump({"state": "running", "pid": os.getpid(), "started": 1.0}, fh)

    def part(vf, mass, size):
        o = Outcome(vf, trimesh.creation.box((size, 1.0, 1.0)), {"mass": mass, "safetyFactor": 2.0}, {}, {})
        o.passes = True
        return o

    old = os.environ.get("LOADPATH_PARTIAL_DIR")
    os.environ["LOADPATH_PARTIAL_DIR"] = os.path.join(d, "partial")
    try:
        a, b = part(0.2, 30.0, 3.0), part(0.2, 25.0, 2.0)
        _save_partial(a)
        _save_partial(b)
        st = run_status(d)
        assert st["partialOutcomes"] == 2 and st["bestSoFar"]["mass"] == 25.0 and not st["bestSoFar"]["confirmed"], st
        assert a.partial_stem != b.partial_stem
        got = trimesh.load(os.path.join(d, "partial", a.partial_stem + ".stl"))
        assert abs(got.extents[0] - 3.0) < 1e-6         # a's file is still a's part
        a.report["confirm"] = {"method": "tet", "margin": 1.2}
        _save_partial(a)
        st = run_status(d)
        best = st["bestSoFar"]
        assert st["partialOutcomes"] == 2 and best["mass"] == 30.0 and best["confirmed"], st
        assert best["confirmedBy"] == "tet" and best["stl"].endswith(a.partial_stem + ".stl") and best["afterSeconds"] > 0
        b.report["confirm"] = {"method": "tet", "margin": 0.8}
        b.passes = False
        _save_partial(b)
        assert run_status(d)["bestSoFar"]["mass"] == 30.0
        c = part(0.15, 22.0, 1.5)
        c.report["confirm"] = {"margin": 1.1}            # the finer voxel grid's confirm
        _save_partial(c)
        best = run_status(d)["bestSoFar"]
        assert best["mass"] == 22.0 and best["confirmedBy"] == "voxel-fine", best
    finally:
        if old is None:
            os.environ.pop("LOADPATH_PARTIAL_DIR", None)
        else:
            os.environ["LOADPATH_PARTIAL_DIR"] = old


def test_viewer_page_carries_fields_and_history():
    """The viewer page embeds the part, its stress and displacement per
    load case, the study's context and the optimization frames, packed so
    they decode back to the numbers they came from."""
    import base64
    import json
    import re

    from loadpath.viewer import HistoryRecorder, study_viewer

    s = study_from_dict({**LUG, "maxIterations": 12})
    rec = HistoryRecorder(every=3)
    result = run_study(s, on_progress=rec)
    page = study_viewer(result, history=rec)
    assert page.startswith("<!doctype html>") and "three@0.160.0" in page
    data = json.loads(re.search(r'id="loadpath-data">(.*?)</script>', page, re.S).group(1))
    part = data["parts"][0]
    nv = len(base64.b64decode(part["mesh"]["p"]["d"])) // 12
    assert nv > 100 and len(part["cases"]) == 1
    c = part["cases"][0]
    q = np.frombuffer(base64.b64decode(c["vonMises"]["d"]), np.uint16)
    assert len(q) == nv and c["vonMises"]["hi"][0] <= c["peak"] * 1.0001 + 1e-9
    vm = c["vonMises"]["lo"][0] + q / 65535 * (c["vonMises"]["hi"][0] - c["vonMises"]["lo"][0])
    assert vm.max() > 0
    assert {o["group"] for o in data["overlays"]} >= {"keep-outs", "supports", "design space"}
    assert data["arrows"] and data["arrows"][0]["label"] == "80 N"
    frames = data["history"]["frames"]
    assert len(frames) >= 4 and frames[-1]["iteration"] == result.outcomes[0].optimizer["iterations"]
    assert frames[-1]["mesh"] is not None
    assert "<!doctype" not in study_viewer(result, standalone=False, fields=False)
    # a part already verified with its fields (the run's bundle) keeps them with
    # fields off, as `run` shows it past its time limit; the others go without
    from loadpath.verify import verify_part

    bi = result.best if result.best is not None else len(result.outcomes) - 1
    rep = verify_part(s, result.outcomes[bi].mesh, fields=True)

    def cases(page):
        return json.loads(re.search(r'id="loadpath-data">(.*?)</script>', page, re.S).group(1))["parts"][0]["cases"]

    assert len(cases(study_viewer(result, fields=False, verified={bi: rep}))) == 1
    assert not cases(study_viewer(result, fields=False))



def test_optimize_is_reproducible():
    """Same study, same machine, threads on: bit-identical densities. pyamg
    draws its spectral-radius estimates from np.random's global stream, which
    made every eval comparison noisy until fem.amg_solver seeded it."""
    two = {**BEAM, "loadCases": BEAM["loadCases"] + [{"name": "side", "loads": [
        {"shape": {"type": "box", "min": [99.99, -1, -1], "max": [101, 11, 11]}, "force": [0, 5, 0]}]}]}
    s = study_from_dict(two)
    outs = []
    for _ in range(2):
        np.random.rand(7)          # a caller that uses the global stream too
        d = build_domain(s)
        outs.append(optimize(d, s.material.nu, SimpOptions(volume_fraction=0.4, filter_radius=filter_radius(d, 4.0),
                                                           max_iterations=8)).xphys)
    assert np.array_equal(outs[0], outs[1])

def test_sharp_stage_settles_instead_of_chattering():
    """At the sharpest projection a fixed move limit is past the stable step:
    the design flickered between two states and compliance climbed about 1%
    an iteration (docs/development-notes/CONVERGENCE.md). The step now follows the measured
    curvature along the last step, so compliance at the last stage falls, and
    the volume lands on the target to rounding rather than to 1e-4."""
    s = study_from_dict(LUG)
    d = build_domain(s)
    r = optimize(d, 0.39, SimpOptions(volume_fraction=0.35, filter_radius=filter_radius(d, None), max_iterations=150))
    last = [h for h in r.history if h["beta"] >= 32][3:]   # the stage change itself takes a few steps to absorb
    assert len(last) >= 5
    rise = max(b["compliance"] / a["compliance"] - 1 for a, b in zip(last, last[1:]))
    assert rise < 1e-3, rise                                # the fixed step: 1.1e-2
    assert last[-1]["compliance"] < last[0]["compliance"]
    assert max(abs(h["volume"] - 0.35) for h in last) < 1e-10
    assert all(h["move"] <= 0.2 + 1e-12 for h in r.history)


def test_printed_search_does_not_amplify_rounding():
    """Two runs that start 1e-9 apart must stay together. The overhang
    filter's smooth minimum has a kink of width eps; on the grey early design
    every cell sat on it and the difference doubled each iteration. eps now
    follows the projection and ends at the same value."""
    import os
    from loadpath.am import _EPS, overhang_eps
    assert overhang_eps(32) == _EPS
    widths = [overhang_eps(b) for b in (1, 2, 4, 8, 16, 32)]
    assert widths == sorted(widths, reverse=True) and widths[0] == 1e-2
    s = study_from_dict(LUG)
    d = build_domain(s)
    old = os.environ.get("LOADPATH_JITTER")
    runs = []
    try:
        for seed in ("1", "2"):
            os.environ["LOADPATH_JITTER"] = seed
            runs.append(optimize(d, 0.39, SimpOptions(volume_fraction=0.35, filter_radius=filter_radius(d, None),
                                                      max_iterations=24, build_direction=(1, 1), solve_rtol=1e-9,
                                                      adaptive_rtol=False)).history)
    finally:
        if old is None:
            os.environ.pop("LOADPATH_JITTER", None)
        else:
            os.environ["LOADPATH_JITTER"] = old
    apart = max(abs(a["compliance"] - b["compliance"]) / a["compliance"] for a, b in zip(*runs))
    assert 0 < apart < 1e-6, apart                          # before: 2e-4 and growing


def test_last_stage_ends_on_its_schedule(monkeypatch):
    """The sharpest projection stage ends on its schedule like the ones
    before it. Waiting for the compliance to stall ended two runs a last bit
    apart at different iterations, and the iterations it waited through
    bought no strength a larger volume fraction does not (CONVERGENCE.md,
    cause 5). So two runs a rounding error apart take the same number of
    iterations and deliver the same volume, and the volume multiplier, which
    is bracketed from the last step's, costs a handful of filter passes."""
    from loadpath.simp import _beta_hold
    s = study_from_dict(LUG)
    d = build_domain(s)
    opts = SimpOptions(volume_fraction=0.35, filter_radius=filter_radius(d, None), max_iterations=200)
    runs = []
    for seed in ("1:1e-15", "2:1e-15"):
        monkeypatch.setenv("LOADPATH_JITTER", seed)
        runs.append(optimize(d, 0.39, opts))
    monkeypatch.delenv("LOADPATH_JITTER")
    a, b = runs
    assert a.converged and a.iterations == b.iterations < 200
    last = [h for h in a.history if h["beta"] == opts.beta_max]
    assert len(last) == _beta_hold(opts, opts.beta_max), len(last)
    design = ~d.preserve
    assert abs(a.xphys[design].mean() - b.xphys[design].mean()) < 1e-6
    assert abs(a.history[-1]["volume"] - 0.35) < 1e-9
    assert np.median([h["volumeSolves"] for h in a.history[1:]]) <= 12


def test_stiffness_bound_part_runs_to_the_stall():
    """A part held by a stiffness limit does not end its sharpest stage on
    the schedule: the iterations past it are stiffness at the same volume
    (the MJF wrist link, 0.82 to 1.10 of its travel limit at 54 g on the
    schedule and 1.42 run on). The schedule holds for the rest."""
    import dataclasses
    from loadpath import study as S
    s = study_from_dict(LUG)
    d = build_domain(s)
    opts = SimpOptions(volume_fraction=0.35, filter_radius=filter_radius(d, None), max_iterations=200)
    a = optimize(d, 0.39, opts)
    b = optimize(d, 0.39, dataclasses.replace(opts, stiffness_bound=True))
    assert a.converged and b.converged and b.iterations > a.iterations
    assert b.compliance < a.compliance
    assert abs(b.xphys[~d.preserve].mean() - a.xphys[~d.preserve].mean()) < 1e-3
    g = s.goal
    assert not S._stiffness_limited(s) or g.max_deflection or g.clearances
    assert S._stiffness_limited(dataclasses.replace(s, goal=dataclasses.replace(g, max_deflection=0.5)))
    assert not S._stiffness_limited(dataclasses.replace(s, goal=dataclasses.replace(
        g, max_deflection=None, clearances=[], max_displacement=None)))


def test_cold_rerun_does_not_replace_a_passing_part_with_a_failing_one():
    """A malformed warm start is run cold too (study._cold_instead). The
    cold part is kept when it is clean or stronger, but not when the warm
    one holds the limits and it does not: the wrist link's 54.1 g part at
    margin 1.10, 231 mm of crease, was replaced by a clean one at 0.82."""
    from types import SimpleNamespace as NS
    from loadpath import study as S
    s = study_from_dict(LUG)

    def part(margin, crease):
        return NS(passes=margin >= 1.0, report={"margin": margin, "creaseLength": crease})

    assert not S._cold_instead(s, part(1.10, 231.0), part(0.82, 30.0))
    assert S._cold_instead(s, part(0.90, 231.0), part(1.05, 250.0))      # the cold one passes
    assert S._cold_instead(s, part(1.10, 231.0), part(1.02, 30.0))       # both pass: the clean one
    assert S._cold_instead(s, part(0.70, 231.0), part(0.60, 30.0))       # both fail: the clean one
    assert not S._cold_instead(s, part(1.30, 231.0), part(1.10, 260.0))  # both creased: the margin
    assert S._cold_instead(s, part(1.10, 231.0), part(1.30, 260.0))


def test_voxelize_keeps_a_whole_grid_box():
    """A box a whole number of cells across voxelizes to exactly that many:
    (hi - lo) / pitch read just over n at 107 of 400 pitches, and the
    access report's grid then mismatched the design grid (crash)."""
    m = trimesh.creation.box(extents=[50, 20, 10])
    lo, dims = np.array([-25.3, -10.1, -5.2]), np.array([57, 12, 8])
    for p in np.linspace(1.0, 3.0, 400):
        s, _ = voxelize(m, p, box=(lo, lo + dims * p))
        assert s.shape == tuple(dims), (p, s.shape)


def test_pitch_starts_keep_the_lightest_passing_grid():
    from loadpath.study import pitch_starts

    raw = {**BEAM, "goal": {"safetyFactor": 2.0}, "resolution": {"maxElements": 1500, "pitchStarts": 2},
           "maxIterations": 15}
    s = study_from_dict(raw)
    assert pitch_starts(s) == 2
    assert pitch_starts(study_from_dict({**raw, "resolution": {"maxElements": 1500}})) == 3
    assert pitch_starts(study_from_dict({**raw, "resolution": {"pitch": 2.0}})) == 1
    assert pitch_starts(study_from_dict({**raw, "goal": {"volumeFraction": 0.3}, "resolution": {}})) == 1
    r = run_study(s)
    assert len(r.starts) == 2 and abs(r.starts[1]["pitch"] / r.starts[0]["pitch"] - 1.01) < 1e-9
    picked = [x for x in r.starts if x.get("picked")]
    assert len(picked) == 1
    passing = [x for x in r.starts if x["passes"]]
    if passing:
        assert picked[0]["mass"] == min(x["mass"] for x in passing)
        assert abs(r.outcomes[r.best].report["mass"] - picked[0]["mass"]) < 1e-9
    assert "pitchStarts" in r.to_dict()


def test_the_other_grids_run_only_where_the_constrained_part_does_not_win(monkeypatch):
    """One grid, then the constrained method, then the other grids only if they can still matter (stand-in runs)."""
    from loadpath import study as S

    raw = {**BEAM, "goal": {"safetyFactor": 2.0, "method": "auto"}, "minMember": 4, "resolution": {"maxElements": 1500}}
    st = study_from_dict(raw)
    assert S._one_grid_first(st)
    assert not S._one_grid_first(study_from_dict({**raw, "resolution": {"maxElements": 1500, "pitchStarts": 3}}))

    def part(mass, choice=None):
        o = S.Outcome(0.3, None, {"mass": mass, "safetyFactor": 2.1}, {}, {}, passes=True)
        return S.StudyResult(study=st, domain={}, outcomes=[o], best=0, seconds=1.0, choice=choice)

    asked, grids = [], []

    def auto(study, on_progress=None, should_stop=None, search=None):
        asked.append(S.pitch_starts(study))
        return first if len(asked) == 1 else search(study)

    def others(studies, *a):
        grids.extend(s.pitch for s in studies)
        return [part(40.0), part(44.0)]

    monkeypatch.setattr(S, "_run_auto", auto)
    monkeypatch.setattr(S, "_parallel", others)
    first = part(30.0, {"method": "constrained", "searchMass": 50.0, "constrainedMass": 30.0})
    r = S._run_auto_staged(st)
    assert r.outcomes[0].report["mass"] == 30.0 and r.choice["gridsSkipped"] == 2 and not grids and asked == [1]
    # a win smaller than another grid may gain: they run, and here one of them is lighter still
    first, asked[:] = part(45.0, {"method": "constrained", "searchMass": 50.0, "constrainedMass": 45.0}), []
    r = S._run_auto_staged(st)
    assert r.outcomes[0].report["mass"] == 40.0 and r.choice["method"] == "search" and r.choice["searchMass"] == 40.0
    grids.clear()
    # tried and lost: the other two grids run, and the lightest part of the three is kept
    first, asked[:] = part(50.0, {"method": "search", "searchMass": 50.0, "constrainedMass": None}), []
    r = S._run_auto_staged(st)
    assert r.outcomes[0].report["mass"] == 40.0 and r.choice["searchMass"] == 40.0
    assert len(grids) == 2 and len(r.starts) == 3 and asked == [1]
    # not tried on the first grid's part: asked again on the lightest one
    first, asked[:] = part(50.0, {"method": "search", "reason": "worked evenly"}), []
    assert S._run_auto_staged(st).outcomes[0].report["mass"] == 40.0 and asked == [1, 3]


def test_restarts_deliver_the_lightest_confirmed_pick():
    """goal.restarts runs the search from several starts and keeps the
    lightest of their own picks (a stand-in search here: no optimizing)."""
    from loadpath import study as S
    from loadpath.study import Outcome, StudyResult

    st = study_from_dict({**LUG, "goal": {"safetyFactor": 2.0, "volumeFraction": 0.3, "restarts": 3},
                          "resolution": {**(LUG.get("resolution") or {}), "pitchStarts": 1}})
    seen = []

    def fake(study, on_progress=None, should_stop=None):
        vf = study.goal.volume_fraction
        seen.append(vf)
        mass = {0.3: 50.0, 0.24: 45.0, 0.375: 55.0}[round(vf, 3)]
        picks = [Outcome(vf, None, {"mass": mass, "safetyFactor": 2.1}, {}, {}, passes=True),
                 Outcome(vf * 0.9, None, {"mass": mass - 10, "safetyFactor": 2.2}, {}, {}, passes=True)]
        return StudyResult(study=study, domain={}, outcomes=picks, best=0, seconds=0.0)

    orig = S._run_single
    S._run_single = fake
    try:
        r = S._run_restarts(st)
    finally:
        S._run_single = orig
    assert [round(v, 3) for v in seen] == [0.3, 0.24, 0.375]
    # the lightest pick (45 g), not a lighter unconfirmed outcome (35 g)
    assert r.outcomes[r.best].report["mass"] == 45.0 and len(r.domain["restarts"]) == 3


def test_auto_method_holds_a_lighter_part_to_the_process_check():
    """The constrained method's lighter part takes the search's place only
    if the process can make it where it can make the search's: of the
    constrained run's passing parts, the lightest whose process check
    passes. (The MJF wrist link: 20.7 g with walls under 0.8 mm against
    34.5 g.)"""
    import trimesh
    from loadpath import study as S

    raw = {"name": "lug",
           "designSpace": {"type": "box", "min": [0, -15, -4], "max": [60, 15, 4]},
           "preserve": [{"id": "eye", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z", "length": 8,
                                                "r": 9}}],
           "keepOut": [{"id": "pin", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z", "length": 12,
                                               "r": 4}}],
           "supports": [{"shape": {"type": "box", "min": [-1, -16, -5], "max": [0.01, 16, 5]}}],
           "loadCases": [{"name": "pull", "loads": [{"region": "pin", "force": [0, -80, 0]}]}],
           "material": "pa12", "process": "mjf", "goal": {"safetyFactor": 2.0}, "resolution": {"pitch": 2.0}}

    def part(thickness, mass, passes=True):
        return S.Outcome(volume_fraction=0.1, mesh=trimesh.creation.box(extents=(40, 20, thickness)),
                         report={"mass": mass, "material": {"name": "pa12"}}, optimizer={}, reconstruction={},
                         passes=passes)

    study = study_from_dict(raw)
    search = part(6.0, 30.0)
    # a 2 mm plate, a 0.4 mm foil (under MJF's 0.8 mm wall), and a lighter foil that failed its own checks
    rc = S.StudyResult(study, {}, [part(2.0, 20.0), part(0.4, 10.0), part(0.4, 8.0, passes=False)], 1, 0.0)
    best, unmade = S._makeable(study, search, rc, 30.0)
    assert best == 0 and [u["mass"] for u in unmade] == [10.0] and "0.8 mm" in unmade[0]["why"], (best, unmade)
    # nothing lighter the process can make: no constrained part
    best, unmade = S._makeable(study, search, S.StudyResult(study, {}, [part(0.4, 10.0)], 0, 0.0), 30.0)
    assert best is None and len(unmade) == 1
    # the search's own part fails the check: by mass, as before
    assert S._makeable(study, part(0.4, 30.0), rc, 30.0) == (1, [])
    # a process whose print checks are not these (FDM): by mass
    fdm = study_from_dict({**raw, "material": "petg", "process": "fdm"})
    assert S._makeable(fdm, search, rc, 30.0) == (1, [])


def test_deflection_bound_needs_strength_well_to_spare():
    """The auto method keeps the search's part without a constrained run
    when the part sits at its deflection limit with twice the goal's
    safety factor or more (the arm link, SF 18 for 3), and runs it when
    strength is nearer the goal: the motor mount's search part read 2.607
    and 2.597 for 2 run to run, either side of the old 1.3x cut, and was
    delivered at 30.0 or 26-28 g by which. The idle compliance share is
    what the search spent on a case well under the worst one's
    deflection."""
    from loadpath import study as S

    raw = {"name": "two-way", "designSpace": {"type": "box", "min": [0, 0, 0], "max": [40, 10, 10]},
           "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.5, 11, 11]}}],
           "loadCases": [{"name": name, "loads": [{"shape": {"type": "box", "min": [39, -1, -1], "max": [41, 11, 11]},
                                                  "force": f}]}
                         for name, f in (("side", [25, 0, 0]), ("up", [0, 0, 25]))],
           "material": "pla", "goal": {"safetyFactor": 2.0, "maxDeflection": 0.5}}
    st = study_from_dict(raw)

    def rep(sf, d_side, d_up, c_side, c_up):
        return {"safetyFactor": sf, "cases": [{"name": "side", "deflection": d_side, "compliance": c_side},
                                              {"name": "up", "deflection": d_up, "compliance": c_up}]}

    for sf in (2.597, 2.607, 3.9):     # the motor mount's readings, and short of 2x
        bound, idle = S._deflection_bound(st, rep(sf, 0.243, 0.491, 25.6, 28.6))
        assert not bound and abs(idle - 0.239) < 2e-3, (sf, bound, idle)
    bound, idle = S._deflection_bound(st, rep(13.6, 0.464, 0.478, 7.0, 19.1))    # the arm link's
    assert bound and idle < 0.01, (bound, idle)
    assert S._deflection_bound(st, rep(13.6, 0.2, 0.3, 7.0, 19.1))[0] is False    # well under the limit
    st.goal.safety_factor = None
    assert S._deflection_bound(st, rep(1.1, 0.464, 0.478, 7.0, 19.1))[0] is True   # a stiffness goal alone


TESTS = [
    test_voxelize_keeps_a_whole_grid_box,
    test_pitch_starts_keep_the_lightest_passing_grid,
    test_shapes_sdf_and_exact_volume,
    test_spec_errors_name_the_field,
    test_fem_matches_beam_theory,
    test_simp_keeps_volume_and_symmetry,
    test_reconstruct_keeps_bores_exact_and_preserve_whole,
    test_reconstruct_drops_zero_volume_slivers,
    test_verify_bar_stress_matches_beam_theory,
    test_verify_hole_stress_concentration,
    test_am_filter_gradient_and_behavior,
    test_voxelize_volume,
    test_unreachable_load_is_refused_helpfully,
    test_run_study_end_to_end,
    test_local_mcp_job_functions,
    test_boundary_condition_types,
    test_gravity_matches_beam_theory,
    test_extrusion_and_materials,
    test_mma_matches_svanberg_toy_problem,
    test_constrained_deflection_limit_is_met,
    test_union_region_and_dead_material_pruning,
    test_compliant_inverter,
    test_crosscheck_cantilever,
    test_search_confirms_on_tets,
    test_auto_method_keeps_the_lighter,
    test_crosscheck_calculix_agrees,
    test_process_layers_weaken_across_build_direction,
    test_crease_metric_finds_unfilleted_junctions,
    test_closed_bore_is_flagged,
    test_closed_bore_names_a_drawn_shape_filling_its_clearance,
    test_surface_thickness_reads_a_plate_without_a_grid,
    test_surface_thickness_reads_walls_and_not_the_edges_of_a_block,
    test_surface_thickness_leaves_out_the_users_own_walls,
    test_snap_runs_the_body_flush_with_a_boss_face,
    test_lattice_infill_is_lighter_and_walled,
    test_lattice_homogenization_matches_the_fits,
    test_lattice_sized_to_a_safety_factor_drains_and_holds,
    test_heat_exchanger_fluids_are_isolated_and_connected,
    test_heat_exchanger_on_a_cylinder_counterflow,
    test_heat_exchanger_rating_limits_and_geometry,
    test_fasteners_expand_to_rings_keepouts_and_preload,
    test_mesh_fidelity_counts_cells_the_mesh_dropped,
    test_status_file_is_never_read_half_written,
    test_run_status_notices_a_dead_run,
    test_status_hands_over_a_confirmed_part,
    test_viewer_page_carries_fields_and_history,
    test_optimize_is_reproducible,
    test_sharp_stage_settles_instead_of_chattering,
    test_printed_search_does_not_amplify_rounding,
    test_restarts_deliver_the_lightest_confirmed_pick,
    test_auto_method_holds_a_lighter_part_to_the_process_check,
    test_deflection_bound_needs_strength_well_to_spare,
]


def main():
    failures = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    if failures:
        print(f"\n{failures}/{len(TESTS)} FAILED")
        sys.exit(1)
    print(f"\nall {len(TESTS)} passed")


if __name__ == "__main__":
    main()


def test_reconstruct_smooths_the_staircase_off_a_tilted_member():
    # A round member tilted ~10 degrees off the grid, voxelized on 2.8 mm
    # cells, came out with a row of bumps and necks along it (the grid's
    # staircase, period cell / tan(tilt)). Averaging along the member's axis
    # takes the ripple out and keeps its section.
    import trimesh
    from loadpath.reconstruct import ReconstructOptions
    s = study_from_dict({
        "name": "rod", "designSpace": {"type": "box", "min": [0, -20, -20], "max": [120, 20, 20]},
        "supports": [{"shape": {"type": "box", "min": [-1, -21, -21], "max": [0.01, 21, 21]}}],
        "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [119.9, -21, -21],
                                                          "max": [121, 21, 21]}, "force": [0, 0, -10]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.1}, "resolution": {"pitch": 2.8}})
    d = build_domain(s)
    c = d.origin + (d.mesh.elem_ijk + 0.5) * d.pitch
    p0, p1 = np.array([15.0, -8, -3]), np.array([105.0, 8, 4])
    L = np.linalg.norm(p1 - p0)
    a = (p1 - p0) / L
    t = (c - p0) @ a
    x = (np.linalg.norm(c - p0 - t[:, None] * a, axis=1) <= 5.6).astype(float)

    def profile(mesh):
        pts, _ = trimesh.sample.sample_surface(mesh, 200_000, seed=1)
        t = (pts - p0) @ a
        r = np.linalg.norm(pts - p0 - t[:, None] * a, axis=1)
        keep = (t > 0) & (t < L) & (r < 11)
        bins = np.digitize(t[keep], np.arange(0, L, 0.5))
        med = np.array([np.median(r[keep][bins == i]) for i in np.unique(bins)])
        res = med - np.polyval(np.polyfit(np.arange(len(med)), med, 1), np.arange(len(med)))
        return med.mean(), 0.5 * (np.percentile(res, 98) - np.percentile(res, 2))

    r0, ripple0 = profile(reconstruct(s, d, x, ReconstructOptions(axial=False, fair=False))[0])
    r1, ripple1 = profile(reconstruct(s, d, x)[0])
    assert ripple0 > 0.25, ripple0             # the staircase is there without it
    assert ripple1 < 0.4 * ripple0, (ripple0, ripple1)
    assert abs(r1 - r0) < 0.1, (r0, r1)        # same section


def test_smoothing_keeps_members_at_the_minimum():
    # The opening in reconstruct keeps members at about minMember, and the
    # shrinking surface smoothing after it used to take 1.2-1.7 mm off a
    # thin strut's diameter: a 4.4 mm rod on 2.44 mm cells (minMember 3)
    # came out 2.0 mm across, and re-meshes of the robot arm's wrist link grew
    # slivers a third of minMember that set its safety factor.
    import trimesh
    s = study_from_dict({
        "name": "rod", "designSpace": {"type": "box", "min": [0, -20, -20], "max": [120, 20, 20]},
        "supports": [{"shape": {"type": "box", "min": [-1, -21, -21], "max": [0.01, 21, 21]}}],
        "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [119.9, -21, -21],
                                                          "max": [121, 21, 21]}, "force": [0, 0, -10]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.1}, "resolution": {"pitch": 2.44}, "minMember": 3.0})
    d = build_domain(s)
    c = d.origin + (d.mesh.elem_ijk + 0.5) * d.pitch
    p0, p1 = np.array([15.0, -8, -3]), np.array([105.0, 8, 4])
    L = np.linalg.norm(p1 - p0)
    a = (p1 - p0) / L
    t = (c - p0) @ a
    r = np.linalg.norm(c - p0 - t[:, None] * a, axis=1)
    x = np.clip(0.5 + (2.2 - r) / d.pitch, 0.0, 1.0)
    mesh, _ = reconstruct(s, d, x)
    pts, _ = trimesh.sample.sample_surface(mesh, 50_000, seed=1)
    t = (pts - p0) @ a
    rr = np.linalg.norm(pts - p0 - t[:, None] * a, axis=1)
    keep = (t > 20) & (t < L - 20) & (rr < 9)
    assert 2.0 * np.median(rr[keep]) > 3.0, 2.0 * np.median(rr[keep])


def test_reconstruct_holds_tilted_struts_at_the_minimum_or_drops_them():
    # A strut beside a thick one (so not the only joint), tilted off the
    # grid so its section wanders along its length. The voxel-ball opening
    # passed struts down to ~2.3 mm at minMember 3 and necked those near
    # the minimum to 1.3-2.2 mm; now a strut comes out at least the
    # minimum across, or not at all.
    import trimesh
    s = study_from_dict({
        "name": "rod", "designSpace": {"type": "box", "min": [0, -20, -20], "max": [120, 20, 20]},
        "supports": [{"shape": {"type": "box", "min": [-1, -21, -21], "max": [0.01, 21, 21]}}],
        "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [119.9, -21, -21],
                                                          "max": [121, 21, 21]}, "force": [0, 0, -10]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.1}, "resolution": {"pitch": 2.44}, "minMember": 3.0})
    d = build_domain(s)
    c = d.origin + (d.mesh.elem_ijk + 0.5) * d.pitch
    p0, p1 = np.array([5.0, -8, -3]), np.array([115.0, 8, 4])
    L = np.linalg.norm(p1 - p0)
    a = (p1 - p0) / L

    def axis_dist(q, o):
        return np.linalg.norm(q - o - ((q - o) @ a)[:, None] * a, axis=1)

    thick = np.clip(0.5 + (3.5 - axis_dist(c, p0 + [0, 10, 0])) / d.pitch, 0, 1)
    ends = (c[:, 0] < 12) | (c[:, 0] > 108)
    for D in (2.4, 3.6, 4.4):
        x = np.maximum(thick, np.clip(0.5 + (D / 2 - axis_dist(c, p0)) / d.pitch, 0, 1))
        mesh, _ = reconstruct(s, d, np.where(ends, 1.0, x))
        pts, fi = trimesh.sample.sample_surface_even(mesh, 20000, seed=1)
        t = (pts - p0) @ a
        on = (t > 25) & (t < L - 25) & (axis_dist(pts, p0) < 4.5)
        if D < 3.0:
            assert on.sum() < 20, (D, on.sum())          # gone, whole
            continue
        n = mesh.face_normals[fi][on]
        o = pts[on] - n * 1e-3
        loc, ri, _ = mesh.ray.intersects_location(o, -n, multiple_hits=False)
        sd = np.linalg.norm(loc - o[ri], axis=1)
        assert np.percentile(sd, 1) > 2.85, (D, np.percentile(sd, 1))


def test_reconstruct_keeps_a_thin_member_that_is_the_only_joint():
    # A member under minMember that alone joins the loaded end to the held
    # one used to go with the opening, leaving the load on a separate body
    # (the Ti64 arm link's wrist bearing). It stays, built out to minMember;
    # the same member hanging free still goes.
    s = study_from_dict({
        "name": "joint", "designSpace": {"type": "box", "min": [0, -20, -20], "max": [120, 20, 20]},
        "supports": [{"shape": {"type": "box", "min": [-1, -21, -21], "max": [0.01, 21, 21]}}],
        "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [119.9, -21, -21],
                                                          "max": [121, 21, 21]}, "force": [0, 0, -10]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.1}, "resolution": {"pitch": 2.44}, "minMember": 3.0})
    d = build_domain(s)
    c = d.origin + (d.mesh.elem_ijk + 0.5) * d.pitch
    ends = (c[:, 0] < 25) | (c[:, 0] > 95)
    rod = np.linalg.norm(c[:, 1:], axis=1)
    x = np.where(ends, 1.0, np.clip(0.5 + (0.8 - rod) / d.pitch, 0.0, 1.0))
    mesh, info = reconstruct(s, d, x)
    assert info["bodies"] == 1, info
    g = np.mgrid[-4:4:0.1, -4:4:0.1].reshape(2, -1).T
    area = mesh.contains(np.column_stack([np.full(len(g), 60.0), g])).sum() * 0.01
    assert area > 0.8 * np.pi * 1.5 ** 2, area      # at least minMember across
    # the same rod, joined to the held end only, is a fin: it goes
    x2 = np.where(c[:, 0] > 95, 0.0, x)
    mesh2, _ = reconstruct(s, d, x2)
    assert mesh2.bounds[1][0] < 40, mesh2.bounds


def test_axial_smoothing_keeps_thin_members():
    # Averaging a round member's distance along a slightly-off axis reads
    # every sample further out (the distance is convex), and one pass shrank
    # thin members: a graded rod two cells across lost 15% of its volume.
    # The debiased average (opt-in, ReconstructOptions(axial_debias=True) or
    # resolution.keepThinMembers) keeps it. (minMember under a fine cell, so
    # the member hold stays out of it: it builds the 1.6 mm rod out.)
    from loadpath.reconstruct import ReconstructOptions
    s = study_from_dict({
        "name": "rod", "designSpace": {"type": "box", "min": [0, -20, -20], "max": [120, 20, 20]},
        "supports": [{"shape": {"type": "box", "min": [-1, -21, -21], "max": [0.01, 21, 21]}}],
        "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [119.9, -21, -21],
                                                          "max": [121, 21, 21]}, "force": [0, 0, -10]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.1}, "resolution": {"pitch": 2.2}, "minMember": 1.0,
        "process": "none"})
    d = build_domain(s)
    c = d.origin + (d.mesh.elem_ijk + 0.5) * d.pitch
    p0, p1 = np.array([15.0, -8, -3]), np.array([105.0, 8, 4])
    L = np.linalg.norm(p1 - p0)
    a = (p1 - p0) / L
    t = (c - p0) @ a
    r = np.linalg.norm(c - p0 - t[:, None] * a, axis=1)
    for radius in (1.6, 2.2):
        x = np.clip(0.5 + (radius - r) / (1.2 * d.pitch), 0, 1) * ((t > 0) & (t < L))
        v0 = reconstruct(s, d, x, ReconstructOptions(axial=False))[0].volume
        v1 = reconstruct(s, d, x, ReconstructOptions(axial_debias=True))[0].volume
        assert abs(v1 / v0 - 1) < 0.04, (radius, v0, v1)
        assert reconstruct(s, d, x)[0].volume < 0.97 * v0     # the default one pass still shrinks them


def test_smoothing_holds_a_rod_at_the_process_minimum():
    # PA12 is sintered: minMember 1.6 mm (twice SLS's 0.8 mm wall). The
    # smoothing's member hold read each vertex's half-thickness off a
    # distance whose gradient band runs deep on a member a few cells
    # across (1.44 mm on a rod 1.26 mm in radius), so it let the shrinking
    # smoothing take a 2.5 mm rod to 1.3 mm, under the process's minimum.
    s = study_from_dict({
        "name": "rod", "designSpace": {"type": "box", "min": [0, -20, -20], "max": [120, 20, 20]},
        "supports": [{"shape": {"type": "box", "min": [-1, -21, -21], "max": [0.01, 21, 21]}}],
        "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [119.9, -21, -21],
                                                          "max": [121, 21, 21]}, "force": [0, 0, -10]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.1}, "resolution": {"pitch": 2.2}})
    assert s.min_member == 1.6
    d = build_domain(s)
    c = d.origin + (d.mesh.elem_ijk + 0.5) * d.pitch
    p0, p1 = np.array([15.0, -8, -3]), np.array([105.0, 8, 4])
    L = np.linalg.norm(p1 - p0)
    a = (p1 - p0) / L
    t = (c - p0) @ a
    r = np.linalg.norm(c - p0 - t[:, None] * a, axis=1)
    x = np.clip(0.5 + (1.6 - r) / (1.2 * d.pitch), 0, 1) * ((t > 0) & (t < L))
    m = reconstruct(s, d, x)[0]
    # mean across the rod, from its volume (the ends taper out of it)
    assert 2.0 * np.sqrt(m.volume / (np.pi * L)) > 0.95 * s.min_member, m.volume   # 1.17 before


def test_reconstruct_leaves_cast_parts_off_the_axial_pass(monkeypatch):
    # Averaging along a tilted member's axis leans a cast part's walls off
    # the draw: the cast arm link's undercut went 141 -> 630 mm^3 (limit 150).
    from loadpath import reconstruct as R
    calls = []
    monkeypatch.setattr(R, "_axial_smooth", lambda fine, *a, **k: calls.append(1) or fine)
    base = {"name": "slab", "designSpace": {"type": "box", "min": [0, 0, 0], "max": [40, 20, 10]},
            "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.01, 21, 11]}}],
            "loadCases": [{"name": "a", "loads": [{"shape": {"type": "box", "min": [39.9, -1, -1],
                                                              "max": [41, 21, 11]}, "force": [0, 0, -10]}]}],
            "material": "pa12", "goal": {"volumeFraction": 0.3}, "resolution": {"pitch": 2.0}}
    for extra, want in (({}, 1), ({"casting": {"draw": "+z"}}, 0)):
        calls.clear()
        s = study_from_dict({**base, **extra})
        d = build_domain(s)
        reconstruct(s, d, np.full(d.mesh.n_elem, 0.6))
        assert len(calls) == want, (extra, calls)


def test_constrained_box_waits_for_min_runs():
    import time as _t
    from loadpath import study as S
    past = _t.time() - 10.0
    assert not S._box_over(past, 100.0, S._AUTO_MIN_RUNS - 1)   # over the box, too few parts
    assert S._box_over(past, 100.0, S._AUTO_MIN_RUNS)
    assert S._box_over(past, 5.0, 0)                            # past twice the box: stop anyway
    assert not S._box_over(_t.time() + 60.0, 60.0, 10)          # inside the box


def test_constrained_probe_stops_on_heavy_failing_part():
    from types import SimpleNamespace
    from loadpath import study as S
    goal = SimpleNamespace(safety_factor=2.0, buckling=True, max_deflection=None)
    heavy = 18.3 * S._PROBE_HEAVY + 0.1
    assert S._probe_beaten(goal, {"mass": heavy, "safetyFactor": 1.6}, 18.3)        # fails, heavy: stop
    assert not S._probe_beaten(goal, {"mass": 14.0, "safetyFactor": 1.6}, 18.3)     # fails but lighter
    assert not S._probe_beaten(goal, {"mass": heavy, "safetyFactor": 2.4}, 18.3)    # heavy but passes
    assert S._probe_beaten(goal, {"mass": heavy, "safetyFactor": 2.4, "bucklingFactor": 1.5}, 18.3)
    # a tet-confirmed margin decides over the voxel reading
    assert not S._probe_beaten(goal, {"mass": heavy, "safetyFactor": 1.6}, 18.3, margin=1.1)
    assert S._probe_beaten(goal, {"mass": heavy, "safetyFactor": 2.4}, 18.3, margin=0.9)
    dg = SimpleNamespace(safety_factor=None, buckling=False, max_deflection=0.5)
    assert S._probe_beaten(dg, {"mass": heavy, "cases": [{"deflection": 0.6}]}, 18.3)
    assert S._AUTO_UTILIZATION_CUT < S._AUTO_PROBE_UTILIZATION


def test_constrained_run_stops_when_its_part_cannot_reach_the_search():
    """A passing constrained part can shed at most its spare ratio by
    having its limits relaxed (study._PROBE_REACH): one whose mass over
    that ratio is still over the search's part ends the constrained run."""
    from loadpath import study as S
    # the printed hook, search 37.6 g: 61.0 g at 1.206 to spare is 50.6 g at best
    assert S._out_of_reach(61.0, 1.206, 37.6)
    # the wall bracket's winning part, and a heavy one with room to come down
    assert not S._out_of_reach(31.2, 1.067, 53.4)
    assert not S._out_of_reach(61.0, 1.8, 37.6)
    # a failing part is the heavy-failing rule's business, and no reading is no verdict
    assert not S._out_of_reach(61.0, 0.9, 37.6)
    assert not S._out_of_reach(61.0, None, 37.6) and not S._out_of_reach(None, 1.2, 37.6)
    assert not S._out_of_reach(61.0, float("inf"), 37.6)
    assert S._PROBE_REACH >= 1.0


def test_a_constrained_part_out_of_reach_on_voxels_skips_its_tet_check():
    """The tet check of a constrained part is skipped only when no reading
    it could give brings the part within reach of the search's: its voxel
    margin lifted by the largest tet over voxel factor of the run's own
    confirmed parts (never under one) still leaves it out of reach. A near
    miss under its target is one the next run warm-starts from."""
    from loadpath import study as S

    def stop():
        return False
    stop.beat, stop.lift = 10.13, 0.99
    # the held-out pegboard holder's constrained part: 19.2 g at voxel 1.23 against 10.1 g
    assert S._reach_settled({"mass": 19.24, "margin": 1.225}, stop)
    # a lighter one could reach it, and a run that measured tets lifting voxels by 1.6 keeps the check
    assert not S._reach_settled({"mass": 12.0, "margin": 1.225}, stop)
    stop.lift = 1.6
    assert not S._reach_settled({"mass": 19.24, "margin": 1.225}, stop)
    # no search part confirmed on tets: no bound
    stop.lift = None
    assert not S._reach_settled({"mass": 19.24, "margin": 1.225}, stop)
    whole = {"bodies": 1, "sound": {"ok": True}}
    assert S._near_miss(0.988, whole) and not S._near_miss(0.85, whole) and not S._near_miss(1.02, whole)
    assert not S._near_miss(0.988, {"bodies": 1, "sound": {"ok": False}})


def test_constrained_probe_settles_once_it_wins():
    from loadpath import study as S
    # the full-tier wrist yoke's probe: parts at 1313, 2780 and 4021 s, the
    # search 1411 s, its part 17.2 g; the probe's box 3.5x the search
    deadline = S._AUTO_BUDGET * 1411.0
    assert S._probe_won({"mass": 15.6, "margin": 0.95}, 17.2, margin=1.66)   # tet margin decides
    assert not S._probe_won({"mass": 15.6, "margin": 1.2}, 17.2, margin=0.9)
    assert not S._probe_won({"mass": 17.6, "margin": 1.6}, 17.2)              # passes, but heavier
    assert S._probe_won({"mass": 14.4, "margin": 1.45}, 17.2)
    assert not S._probe_settled(True, 0.0, deadline, 2, now=2780.0)   # a third part fits
    assert S._probe_settled(True, 0.0, deadline, 3, now=4021.0)       # a fourth does not
    assert not S._probe_settled(False, 0.0, deadline, 3, now=4021.0)  # nothing won yet: the box rules
    assert not S._probe_settled(True, 0.0, 600.0, 1, now=1900.0)      # past the box, but one part
    assert S._probe_settled(True, 0.0, 600.0, 2, now=4500.0)
    assert S._AUTO_PROBE_UTILIZATION < S._AUTO_PROBE_OUTER


def test_malformed_warm_outcome_is_flagged():
    from types import SimpleNamespace
    from loadpath import study as S
    st = SimpleNamespace(min_member=3.0)
    assert S._malformed(st, {"p5Member": 1.46, "creaseLength": 303.0})       # the full-tier yoke's warm pick
    assert S._malformed(st, {"p5Member": 2.8, "creaseLength": 303.0})
    assert S._malformed(st, {"p5Member": 1.46, "creaseLength": 0.0})
    assert S._malformed(st, {"p5Member": 1.97, "creaseLength": 124.0}) is None   # coarse clean parts
    assert S._malformed(SimpleNamespace(min_member=None), {"p5Member": 0.5}) is None
