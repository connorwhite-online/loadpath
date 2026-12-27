"""What a part's section carries inside the contact band is read, and the
contact's own peak is not (loadpath/sectionread.py).

Run: python3 tests/test_sectionread.py
"""
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath.sectionread import SectionRead, _inplane  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402


def _bx(lo, hi):
    return {"type": "box", "min": [float(v) for v in lo], "max": [float(v) for v in hi]}


def _slab(t=6.0, h=0.5, w=12.0):
    """Cell centres and nodes of a slab w x w x t."""
    c = [np.arange(h / 2, s, h) for s in (w, w, t)]
    n = [np.arange(0, s + h / 2, h) for s in (w, w, t)]
    return [np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3) for g in (c, n)]


def test_a_linear_stress_is_read_and_a_self_balanced_peak_is_not():
    t, h = 6.0, 0.5
    xs, nodes = _slab(t, h)
    top = np.flatnonzero((np.abs(nodes[:, 2] - t) < 1e-9) & (np.abs(nodes[:, :2] - 6.0).max(axis=1) < 2.0))
    read = SectionRead(nodes, top, xs, np.full(len(xs), h ** 3), h, 0.0)
    assert read.has[top].all() and np.allclose(read.thickness, t, atol=0.2 * h)
    z = xs[:, 2]
    sig = np.zeros((len(xs), 6))
    sig[:, 0] = 5.0 + 20.0 * (z - t / 2) / (t / 2)            # membrane 5, bending 20
    got = read(sig)
    assert np.allclose(got[:, 0], 25.0, rtol=0.02), got[:, 0]
    # a peak near the face with no force and no moment over the thickness
    peak = np.exp(-(t - z) / 0.6)
    line = np.polynomial.polynomial.polyfit(z, peak, 1)
    sig[:, 0] += 200.0 * (peak - line[0] - line[1] * z)
    assert np.allclose(read(sig)[:, 0], 25.0, rtol=0.02)
    # a traction on the face (stress along the line, shear on it) counts by its mean
    sig[:] = 0.0
    sig[:, 2] = sig[:, 4] = z - t / 2
    assert np.abs(read(sig)).max() < 0.05


def test_the_averaging_length_takes_off_what_it_takes_off_outside_the_band():
    """3/8 r of the gradient, and never more than a third of the bending
    (a rectangle's plastic shape factor, 1.5)."""
    t, h = 6.0, 0.5
    xs, nodes = _slab(t, h)
    top = np.flatnonzero((np.abs(nodes[:, 2] - t) < 1e-9) & (np.abs(nodes[:, :2] - 6.0).max(axis=1) < 1.0))
    sig = np.zeros((len(xs), 6))
    sig[:, 0] = 30.0 * (xs[:, 2] - t / 2) / (t / 2)
    w = np.full(len(xs), h ** 3)
    assert np.allclose(SectionRead(nodes, top, xs, w, h, 0.86)(sig)[:, 0], 30.0 - 3 / 8 * 0.86 * 10.0, rtol=0.02)
    assert np.allclose(SectionRead(nodes, top, xs, w, h, 0.86, reach=4.6)(sig)[:, 0], 20.0, rtol=0.02)


def test_the_adjoint_is_the_readings_transpose():
    xs, nodes = _slab()
    rng = np.random.default_rng(0)
    read = SectionRead(nodes, np.arange(0, len(nodes), 7), xs, rng.uniform(0.5, 1.0, len(xs)), 0.5, 0.86)
    s, g = rng.normal(size=(len(xs), 6)), rng.normal(size=(len(read.nodes), 6))
    assert abs((read(s) * g).sum() - (read.adjoint(g) * s).sum()) < 1e-9 * len(xs)
    n = np.array([[0.0, 0.0, 1.0]])
    assert np.allclose(_inplane(n)[0] @ np.arange(1.0, 7.0), [1, 2, 0, 4, 0, 0])


def _cantilever(t, support, L=60.0, b=12.0, F=20.0, mat="6061-t6"):
    """A bar held over its first 12 mm or at its end, its load drawn over the whole of it."""
    m = trimesh.creation.box(extents=(L, b, t))
    m.apply_translation([L / 2, b / 2, t / 2])
    x0 = {"end": 0.1, "grip": 12.0}[support]
    st = study_from_dict({
        "designSpace": _bx((0, 0, 0), (L, b, t)),
        "supports": [{"shape": _bx((-1, -1, -1), (x0, b + 1, t + 1))}],
        "loadCases": [{"name": "p", "loads": [{"shape": _bx((0, 0, 0), (L, b, t)), "force": [0, 0, -F]}]}],
        "material": mat, "goal": {"safetyFactor": 1}})
    arm = L - (0.0 if support == "end" else x0)
    return st, m, 6 * (F / L * arm ** 2 / 2) / (b * t * t)


def test_a_member_loaded_over_its_whole_length_reads_its_root():
    """The load's band covers the bar from end to end: until 2026-12-26 no
    node of it was read, and the check passed it on what was left. Beam
    theory, by thickness, cell size, support and check."""
    from loadpath.crosscheck import crosscheck
    from loadpath.verify import verify_part

    for t, support, cells in ((3.0, "end", 6000), (5.0, "end", 12000), (5.0, "grip", 6000)):
        st, m, hand = _cantilever(t, support)
        c = verify_part(st, m, max_cells=cells, refine=0)["cases"][0]
        assert 0.8 < c["peakStress"] / hand < 1.2, (t, support, cells, c["peakStress"], hand)
        assert c["contactSectionStress"] > 0.8 * hand
    st, m, hand = _cantilever(5.0, "end")
    assert 0.75 < crosscheck(st, m, size=1.5)["cases"][0]["peakStress"] / hand < 1.15


def test_a_small_patchs_own_peak_is_still_left_out():
    """A 2 mm patch pressed into a thick block: the stress under it is the
    patch's, and the block carries next to none of it."""
    from loadpath.verify import verify_part

    m = trimesh.creation.box(extents=(30, 30, 20))
    m.apply_translation([0, 0, 10])
    st = study_from_dict({
        "designSpace": _bx((-15, -15, 0), (15, 15, 20)),
        "supports": [{"shape": _bx((-16, -16, -1), (16, 16, 0.1))}],
        "loadCases": [{"name": "p", "loads": [{"shape": _bx((-1, -1, 19.9), (1, 1, 21)), "force": [0, 0, -200]}]}],
        "material": "6061-t6", "goal": {"safetyFactor": 1}})
    c = verify_part(st, m, max_cells=15_000, refine=0, contact_band=3.0)["cases"][0]
    own = c["contactPeakStress"]
    assert c["contactSectionStress"] < 0.5 * own and c["peakStress"] < 0.5 * own, (
        c["peakStress"], c["contactSectionStress"], own)


def test_the_optimizer_reads_the_same_section():
    """The stress-limited optimizer on a 5 mm shelf, loaded over all of it,
    with nothing yet under it: it counted no stress in the shelf at all."""
    from loadpath.constrained import Limits, optimize_constrained
    from loadpath.domain import build_domain
    from loadpath.simp import SimpOptions

    st, _, hand = _cantilever(5.0, "end")
    st = study_from_dict({**st.raw, "designSpace": _bx((0, 0, -10), (60, 12, 5)),
                          "supports": [{"shape": _bx((-1, -1, -11), (0.1, 13, 6))}],
                          "preserve": [{"id": "shelf", "shape": _bx((0, 0, 0), (60, 12, 5))}],
                          "goal": {"volumeFraction": 0.5}, "resolution": {"pitch": 1.0}, "symmetry": False})
    d = build_domain(st)
    o = SimpOptions(volume_fraction=0.5, filter_radius=1.5, max_iterations=1, x0=np.zeros(d.mesh.n_elem),
                    beta_start=8.0)
    res = optimize_constrained(d, st.material.nu, o, Limits(100.0, None, st.material.E, contact_band=3.0, radius=0.5))
    read = res.history[0]["stress.p"]
    assert 0.75 < read / hand < 1.25, (read, hand)


def test_beside_a_support_the_layer_bond_is_a_range():
    """A bar held at its end: standing up, its root pulls the layers apart and
    counts; lying flat only the squeeze of the rigid hold does, which is
    reported as what the fixing may add, not as a clean pass."""
    from loadpath.verify import verify_part

    def bar(build, F, sf):
        m = trimesh.creation.box(extents=(40, 10, 5))
        m.apply_translation([20, 5, 2.5])
        st = study_from_dict({
            "designSpace": _bx((0, 0, 0), (40, 10, 5)),
            "supports": [{"shape": _bx((-1, -1, -1), (0.1, 11, 6))}],
            "loadCases": [{"name": "p", "loads": [{"shape": _bx((39.9, -1, -1), (41, 11, 6)), "force": [0, 0, -F]}]}],
            "material": "petg", "process": {"type": "fdm", "buildDirection": build}, "goal": {"safetyFactor": sf}})
        return verify_part(st, m, max_cells=6000, refine=0)

    hand = 6 * 10.0 * 40 / (10 * 25)
    up, flat = bar("+x", 10.0, 1.0)["cases"][0], bar("+z", 10.0, 1.0)["cases"][0]
    assert 0.75 < up["interlayerStress"] / hand < 1.2, (up["interlayerStress"], hand)
    assert flat["interlayerStress"] < 0.25 * hand < flat["supportBond"]["stress"], (flat, hand)
    # a goal between the two readings
    low, sf = flat["supportBond"]["safetyFactor"], flat["safetyFactor"]
    assert low < sf
    r = bar("+z", 10.0, float(np.sqrt(low * sf)))
    assert r["uncertain"] == ["p"] and any("uncertain" in w for w in r["warnings"])


def test_the_optimizers_gradient_beside_a_support():
    """A bar held by a corner of its end, so the way to the support is
    oblique, its layers square to it or along it: the limit's gradient, sections and layer bond beside the support included, against
    central differences of the limit itself."""
    from unittest.mock import patch

    from loadpath import constrained
    from loadpath.domain import build_domain
    from loadpath.simp import SimpOptions

    st = study_from_dict({
        "designSpace": _bx((0, 0, 0), (20, 6, 5)),
        "supports": [{"shape": _bx((-1, -1, -1), (0.1, 3.1, 2.1))}],
        "loadCases": [{"name": "p", "loads": [{"shape": _bx((19.9, -1, -1), (21, 7, 6)), "force": [3, 2, -10]}]}],
        "material": "petg", "goal": {"volumeFraction": 0.5}, "resolution": {"pitch": 1.0}, "symmetry": False})
    d = build_domain(st)
    rng = np.random.default_rng(0)
    x0 = rng.uniform(0.65, 0.85, d.mesh.n_elem)

    def limit(x, bond, band=25.0):
        """(the stress limit's value, its gradient): what the first step is handed."""
        got = []

        def seen(self, x, f0, df0, g, dg):
            got.append((float(g[-1]), np.array(dg[-1])))
            return x

        o = SimpOptions(volume_fraction=0.5, filter_radius=1.5, max_iterations=1, x0=x, beta_start=1.0, solve_rtol=1e-11)
        lim = constrained.Limits(10.0, None, st.material.E, contact_band=band, radius=0.9, bond=bond)
        # (the aggregate's scale is held through a step, so the gradient is taken at a fixed one)
        with patch.object(constrained.MMA, "update", seen), patch.object(constrained, "_normalize", lambda *a: 1.0):
            constrained.optimize_constrained(d, st.material.nu, o, lim)
        return got[0]

    # (the band covers the bar: every reading is a section's, and with a bond the weak layers govern)
    for bond in (None, (0.01, (1.0, 0.0, 0.0), 1.5), (0.01, (0.0, 0.0, 1.0), 1.5)):
        dg = np.zeros(d.mesh.n_elem)
        dg[~d.preserve] = limit(x0, bond)[1]
        root = dg * (d.mesh.elem_ijk[:, 0] < 4)                 # the cells beside the support alone, then all
        for way in (root, dg):
            h = 1e-4 / np.abs(way).max()
            fd = (limit(x0 + h * way, bond)[0] - limit(x0 - h * way, bond)[0]) / (2 * h)
            assert abs(fd / (dg @ way) - 1.0) < 1e-3, (bond, fd, dg @ way)


def test_a_plate_held_in_its_screw_holes_reads_its_net_section():
    # against 6 M / b t^2 on the net width: directions from a fill grid lean away from the bore and read 0.82 of it
    # at 1.5 mm elements and 0.89 at 1.0; the surface's own 1.02 and 0.98
    from loadpath.crosscheck import crosscheck

    m = trimesh.creation.box(bounds=[[0, 0, 0], [40, 20, 6]])
    hole = trimesh.creation.cylinder(radius=2.75, height=20, sections=64)
    m = trimesh.boolean.difference([m, hole.apply_translation([10, 10, 3])], engine="manifold")
    st = study_from_dict({
        "designSpace": {"type": "box", "min": [0, 0, 0], "max": [40, 20, 6]}, "material": "pa12", "minMember": 3,
        "supports": [{"shape": {"type": "cylinder", "p0": [10, 10, -1], "p1": [10, 10, 7], "r": 2.85}}],
        "loadCases": [{"name": "p", "loads": [{"shape": {"type": "box", "min": [37, -1, 5.9], "max": [41, 21, 7]},
                                                "force": [0, 0, -100]}]}], "goal": {"safetyFactor": 1}})
    hand = 6.0 * 100.0 * 28.5 / ((20 - 5.5) * 36.0)
    assert 0.95 < crosscheck(st, m, size=1.5)["cases"][0]["peakStress"] / hand < 1.2


def test_the_way_into_the_part_is_the_surfaces_own():
    # the tet check reads down the normal of its own mesh, not of a fill grid (some 20 degrees rough at a corner)
    from loadpath.crosscheck import _boundary_nodes, _inward, _tet_mesh

    p, t = _tet_mesh(trimesh.creation.icosphere(subdivisions=4, radius=10.0), 1.5)
    i = np.asarray(_boundary_nodes(t))
    assert np.einsum("ij,ij->i", _inward(p, t, i, 0.86), -p[i] / 10.0).min() > 0.995


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
