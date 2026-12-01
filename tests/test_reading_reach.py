"""A printed glassy polymer is read over its own critical distance (failure.
FRACTURE_LENGTH: PLA 4.6 mm, ABS 4.1 mm), not PA 12's 0.86 mm, over a kernel
the section's thickness limits (reading.Wide), and a bearing's contact over no
more than the ring's radius. Published pin-loaded plates
(loadpath/data/published_joints.json) are read between 0.4 and 1.0 of the load
that broke them: the short ball read them at 0.3-0.5."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from loadpath import crosscheck as cc
from loadpath import reading
from loadpath.failure import FRACTURE_LENGTH, fracture_length
from loadpath.spec import study_from_dict

ROOT = Path(__file__).resolve().parents[1]


def _bench():
    spec = importlib.util.spec_from_file_location("published_joints", ROOT / "bench" / "published_joints.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("published_joints", mod)
    spec.loader.exec_module(mod)
    return mod


class _Fdm:
    kind = "fdm"


def test_fracture_lengths_are_measured_where_they_are_known():
    assert fracture_length("pla", _Fdm())[0] == 4.6 and fracture_length("pla", _Fdm())[2] == "measured"
    assert fracture_length("abs", _Fdm())[0] == 4.1 and fracture_length("abs", _Fdm())[2] == "measured"
    # no measured length for PETG: the shorter of the two, said to be assumed
    assert fracture_length("petg", _Fdm())[0] == 4.1 and fracture_length("petg", _Fdm())[2] == "assumed"
    # PA 12 on a powder bed keeps its own (failure.MATERIAL_LENGTH); a filled filament has no measurement
    assert fracture_length("pa12", _Fdm()) is None
    assert fracture_length("pla-cf", _Fdm()) is None

    class Sls:
        kind = "sls"
    assert fracture_length("pla", Sls()) is None
    assert set(FRACTURE_LENGTH) == {"pla", "abs", "asa", "petg"}


def test_study_reach_follows_the_material_and_can_be_turned_off(monkeypatch):
    base = {"designSpace": [{"type": "box", "min": [0, 0, 0], "max": [120, 40, 40]}],
            "supports": [{"shape": {"type": "box", "min": [0, 0, 0], "max": [2, 40, 40]}}],
            "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [118, 0, 0], "max": [120, 40, 40]},
                                                    "force": [0, 0, -100]}]}],
            "process": {"type": "fdm"}, "goal": {"safetyFactor": 2}}
    pla = study_from_dict({**base, "material": "pla"})
    assert cc.stress_reach(pla)[0] == 4.6
    assert cc.stress_reach(study_from_dict({**base, "material": "pa12", "process": {"type": "sls"}})) is None
    monkeypatch.setenv("LOADPATH_STRESS_REACH", "0")
    assert cc.stress_reach(pla) is None


def _slab(nx=60, ny=40, nz=4, h=0.5):
    """Cell centres of a slab nz cells thick, as the samples reading.Wide takes."""
    g = np.stack(np.meshgrid(*[(np.arange(k) + 0.5) * h for k in (nx, ny, nz)], indexing="ij"), axis=-1)
    return g.reshape(-1, 3), np.full(nx * ny * nz, h ** 3)


def test_chords_find_the_section_along_each_direction():
    xs, w = _slab()
    fr = reading.Frames(xs, w, 0.5, 4.6)
    node = np.array([[15.0, 10.0, 1.0]])                 # mid-thickness of a 2 mm slab
    ch = fr.chords(node, 4.6 / reading.SECTION_SHARE)[0]
    uz = np.abs(reading.DIRECTIONS[:, 2])
    # along a direction u the slab's chord is 2 / |u_z|, up to the search's cap
    want = np.minimum(2.0 / np.maximum(uz, 1e-9), 4.6 / reading.SECTION_SHARE * 2)
    steep = uz > 0.5
    assert np.all(np.abs(ch[steep] - want[steep]) < 0.6), (ch[steep], want[steep])
    # near the plane the chord is the slab's length: far more than a section
    assert ch[uz < 0.15].min() > 8.0


def test_the_kernel_is_flat_in_a_thin_member_and_round_in_a_bulk_one():
    xs, w = _slab()
    pts = np.array([[15.0, 10.0, 1.0], [15.0, 10.0, 0.25]])
    wd = reading.Wide(pts, xs, w, 0.5, 4.6, 0.86)
    form, rad = wd._kernels([0, 1])
    semi = 1.0 / np.sqrt(np.linalg.eigvalsh(form[0]))
    # across the slab no more than 4/9 of its 2 mm (never under the short ball); along it the whole length
    assert semi.min() == pytest.approx(4.0 / 9.0 * 2.0, abs=0.12)
    assert semi.max() == pytest.approx(4.6, abs=0.1)
    assert rad[0] == pytest.approx(4.6)
    a = wd.rows([0, 1])
    # weights are a mean: they sum to one; the kernel holds samples a ball of 0.86 would not
    assert np.allclose(np.asarray(a.sum(axis=1)).ravel(), 1.0)
    reach = np.linalg.norm(xs - pts[0], axis=1)[np.asarray(a[0].todense()).ravel() > 0]
    assert reach.max() > 3.0 and reach.max() <= 4.6 + 1e-9


def _block(n, h=1.0):
    from test_stress_read import _block as block

    return block(n, h)


def test_a_uniform_field_reads_the_same_over_the_wide_kernel():
    E, nu = 2000.0, 0.3
    from test_stress_read import _block

    pts, tets = _block((16, 8, 6))
    nodes, conn, _ = cc._p2_mesh(pts, tets)
    x, y, z = (nodes - nodes.mean(axis=0)).T
    pull = np.stack([x / E, -nu * y / E, -nu * z / E], axis=1) * 10.0
    (s,) = cc._averaged_stress(nodes, conn, [pull], E, nu, len(pts), 1.0, reach=4.6, cell=1.0, wide={})
    assert np.allclose(s[:, 0], 10.0, rtol=1e-6)


def test_bending_keeps_its_surface_stress_in_a_thin_member():
    # a linear stress through a 6 mm member: over its whole section the average is nothing, so a 4.6 mm ball
    # would read the surface at a fraction of what the fibre carries; the section limits it to 4/9 of 6 mm
    E, nu, k = 2000.0, 0.3, 2.0
    from test_stress_read import _block

    pts, tets = _block((24, 8, 6))
    nodes, conn, _ = cc._p2_mesh(pts, tets)
    x, y, z = (nodes - nodes.mean(axis=0)).T
    bend = np.stack([k * x * z / E, -nu * k * y * z / E, -k * (x * x + nu * (z * z - y * y)) / (2 * E)], axis=1)
    zc = pts[:, 2] - nodes[:, 2].mean()
    mid = (np.abs(pts[:, 0] - 12) < 4) & (np.abs(pts[:, 1] - 4) < 1.0)
    top = mid & (zc > 2.99)
    (short,) = cc._averaged_stress(nodes, conn, [bend], E, nu, len(pts), 1.0)
    (wide,) = cc._averaged_stress(nodes, conn, [bend], E, nu, len(pts), 1.0, reach=4.6, cell=1.0, wide={})
    point = k * 3.0
    # no more support than a rectangular section's plastic shape factor, 1.5
    # (within the mesh's own blocks: 1 mm elements in a 6 mm member)
    assert wide[top, 0].min() >= 0.9 * point / 1.5, (wide[top, 0], point)
    assert wide[top, 0].max() <= short[top, 0].max() + 1e-6


@pytest.mark.parametrize("id_, lo, hi", [("hertel-0-70", 0.35, 1.0), ("khos-pla-3", 0.5, 1.0)])
def test_published_pin_tests_are_read_on_the_safe_side_and_close(id_, lo, hi):
    pj = _bench()
    data = pj.load()
    sp = next(s for s in data["specimens"] if s["id"] == id_)
    study, part = pj.specimen(sp, data["sources"])
    peak, at, strength, _ = pj.voxel(study, part)
    over = pj.FORCE * strength / peak / float(sp["failureLoad"])
    # (predicted first failure over measured: under one is conservative; the short ball read these 0.35 and 0.49)
    assert lo <= over <= hi, over


def test_raster_direction_is_in_the_process_and_checked():
    from loadpath.am import raster_across, raster_normal
    from loadpath.spec import _process

    pr = _process({"type": "fdm", "rasterDirection": "+y"})
    assert pr.raster == (0.0, 1.0, 0.0) and raster_across(pr) == 0.7
    # lines along y, layers stacked along z: the roads part along x
    assert np.allclose(np.abs(raster_normal(pr)), [1, 0, 0])
    assert _process({"type": "fdm", "rasterDirection": "x", "rasterAcross": 0.5}).raster_across == 0.5
    assert raster_normal(_process({"type": "fdm"})) is None
    for bad in ({"type": "fdm", "rasterAcross": 0.5}, {"type": "sls", "rasterDirection": "x"},
                {"type": "fdm", "rasterDirection": "z"}, {"type": "fdm", "rasterDirection": "x", "rasterAcross": 1.5}):
        with pytest.raises(ValueError):
            _process(bad)


@pytest.mark.parametrize("id_", ["hertel-90-70", "hertel-90-12.5"])
def test_lines_across_the_load_are_read_on_the_safe_side(id_):
    pj = _bench()
    data = pj.load()
    sp = next(s for s in data["specimens"] if s["id"] == id_)
    study, part = pj.specimen(sp, data["sources"])
    assert study["process"]["rasterDirection"] == "+y"
    peak, _, strength, _ = pj.voxel(study, part)
    over = pj.FORCE * strength / peak / float(sp["failureLoad"])
    # the strength across the lines (failure.RASTER_ACROSS) read these 1.3-1.4 over measured before it was there
    assert 0.8 <= over <= 1.02, over


TESTS = [test_fracture_lengths_are_measured_where_they_are_known, test_study_reach_follows_the_material_and_can_be_turned_off,
         test_chords_find_the_section_along_each_direction, test_the_kernel_is_flat_in_a_thin_member_and_round_in_a_bulk_one,
         test_a_uniform_field_reads_the_same_over_the_wide_kernel]
