"""fair_fit against the generated-mesh bench's truth: closer than the mesh
and than a least-squares fit, fairer, the lumps read from the data, and
the structure held (exact symmetry, creases on their lines, a plane flat)."""
import numpy as np

from loadpath import fairfit as ff
from loadpath import subd
from loadpath.benchmarks import generated as g


def box_cage(mesh, k):
    """A box of k[0] x k[1] x k[2] quads round the mesh, its points dropped
    onto it: a cage that is mirror-symmetric in its layout about the
    box's three mid-planes. Returns (cage, integer grid coordinates)."""
    idx, V, Q = {}, [], []

    def vid(p):
        if p not in idx:
            idx[p] = len(V)
            V.append(p)
        return idx[p]
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        for side in (0, k[ax]):
            for a in range(k[u]):
                for b in range(k[v]):
                    c = []
                    for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0, 0, 0]
                        p[ax], p[u], p[v] = side, a + da, b + db
                        c.append(vid(tuple(p)))
                    Q.append(c if side else c[::-1])
    G = np.array(V)
    lo, hi = mesh.bounds
    P = lo + (hi - lo) * G / np.array(k)
    return subd.Cage(subd._closest(mesh, P, subd._edge_for(mesh))[0], np.array(Q)), G


def mirror_pairs(G, k, axis):
    """Each grid point's image in the box's mid-plane across `axis`."""
    key = {tuple(p): i for i, p in enumerate(G.tolist())}
    R = G.copy()
    R[:, axis] = k[axis] - R[:, axis]
    return np.array([key[tuple(p)] for p in R.tolist()])


def truth_rms(H, name):
    return g.to_truth(ff.limit_mesh(H), name, pitch=1.0, n=6000)["rms"]


MOUSE = {}


def mouse():
    if not MOUSE:
        mesh, info = g.generate("mouse", "typical", 0, pitch=1.0)
        MOUSE.update(mesh=mesh, info=info, off=g.to_truth(mesh, "mouse", pitch=1.0, n=6000)["rms"])
    return MOUSE


def test_closer_to_truth_and_fairer_than_the_mesh_and_than_least_squares():
    import trimesh

    m = mouse()
    k = (12, 8, 4)
    cage, _ = box_cage(m["mesh"], k)
    V0 = cage.V.copy()
    cell = float(np.linalg.norm(V0[cage.E[:, 0]] - V0[cage.E[:, 1]], axis=1).mean())
    _, H0 = subd.fit_cage(subd.Cage(V0, cage.Q), m["mesh"], level=2)
    _, H1, r1 = ff.fair_fit(subd.Cage(V0, cage.Q), m["mesh"], sigma=m["info"]["lumps"])
    d0, d1 = truth_rms(H0, "mouse"), truth_rms(H1, "mouse")
    assert d1 < d0 < m["off"], (m["off"], d0, d1)
    # the skin: limit points more than a cage edge above the base. Below that this cage, which has no
    # loop along the base's 2 mm edge, rounds the edge off the more the fairer it is (measured: 0.23 mm
    # there by least squares on the mesh without lumps, 0.41 at the weight the lumps ask for), and that
    # is the cage's error to mend (sparse_cage lays a loop there), not the weight's
    truth = g.truth("mouse", 1.0)

    def skin(H):
        P = H.M @ H.cage.V
        return float(np.sqrt((trimesh.proximity.closest_point(truth, P[P[:, 2] > cell])[1] ** 2).mean()))
    s0, s1 = skin(H0), skin(H1)
    assert s1 < 0.8 * s0, (s0, s1)
    v0, v1 = ff.curvature_variation(H0)["variation"], r1["curvatureVariation"]["after"]["variation"]
    assert v1 < 0.7 * v0, (v0, v1)
    # the residual it leaves is the residual lumps of that size would leave of themselves
    assert 0.7 < r1["residual"] / r1["expectedResidual"] < 1.4, r1
    print("  truth: mesh %.3f, fit_cage %.3f, fair_fit %.3f; skin %.3f -> %.3f; variation %.3f -> %.3f"
          % (m["off"], d0, d1, s0, s1, v0, v1))


def test_lumps_are_read_from_the_data_and_from_the_mirror():
    m = mouse()
    cage, _ = box_cage(m["mesh"], (12, 8, 4))
    V0 = cage.V.copy()
    _, H, r = ff.fair_fit(subd.Cage(V0, cage.Q), m["mesh"])
    # 0.4 mm in the field; on the surface the mesh is `off` from the truth, lumps and lean together
    assert 0.6 * m["off"] < r["sigma"] < 1.5 * m["off"], (r["sigma"], m["off"])
    assert 0.5 * 12.0 < r["wavelength"] < 2.0 * 12.0, r["wavelength"]
    assert truth_rms(H, "mouse") < 0.9 * m["off"]
    sym = [dict(kind="mirror", point=p, normal=n) for p, n in m["info"]["mirrors"]]
    _, H, r = ff.fair_fit(subd.Cage(V0, cage.Q), m["mesh"], symmetry=sym)
    assert r["noise"] == "image mismatch" and r["symmetric"] == "images" and "note" in r
    assert 0.75 * 0.4 < r["sigma"] < 1.25 * 0.4, r["sigma"]
    assert 0.7 * 12.0 < r["wavelength"] < 1.4 * 12.0, r["wavelength"]
    # two independent sides: closer than one side's fit can be
    assert truth_rms(H, "mouse") < 0.75 * m["off"]


def test_a_cage_that_declares_its_mirror_comes_out_exactly_symmetric():
    m = mouse()
    k = (12, 8, 4)
    cage, G = box_cage(m["mesh"], k)
    (p, n), = m["info"]["mirrors"]
    sym = [dict(kind="mirror", point=p, normal=n)]
    # as sparsecage.sparse_cage declares it: every plane with its point, normal and image index
    cage.mirrors = [dict(point=np.array(p, float), normal=np.array(n, float), index=mirror_pairs(G, k, 1))]
    cage.mirror = cage.mirrors[0]["index"]
    cage, H, r = ff.fair_fit(cage, m["mesh"], sigma=m["info"]["lumps"], symmetry=sym)
    V = cage.V
    image = V - 2.0 * np.outer((V - np.array(p)) @ np.array(n), n)
    assert np.abs(V[cage.mirror] - image).max() < 1e-9
    assert r["symmetric"] == "exact" and r["unknowns"] < 3 * cage.n * 0.6
    P = H.M @ V
    assert abs(P[:, 1].max() + P[:, 1].min()) < 1e-9
    assert truth_rms(H, "mouse") < 0.75 * m["off"]


class Line:
    kind, closed = "crease", True

    def __init__(self, points, radius):
        self.points, self.radius = points, radius


class TopPlane:
    """The remote's top as a families object would hand it over."""

    class Region:
        kind, params = "plane", dict(point=(0, 0, 16.0), normal=(0, 0, 1.0))

    def __init__(self, mesh):
        top = (mesh.triangles_center[:, 2] > 15.0) & (mesh.face_normals[:, 2] > 0.9)
        self.labels = np.where(top, 0, -1)
        self.regions = [self.Region()]

    def project(self, points, region):
        out = np.array(points, float)
        out[:, 2] = 16.0
        return out


def test_creases_stay_on_their_line_and_a_plane_region_comes_out_flat():
    mesh, info = g.generate("remote", "typical", 0, pitch=1.0)
    k = (14, 5, 2)
    cage, G = box_cage(mesh, k)
    rim = (G[:, 2] == k[2]) & ((G[:, 0] % k[0] == 0) | (G[:, 1] % k[1] == 0))
    E = cage.E
    top = E[rim[E].all(1) & ((G[E[:, 0], 0] == G[E[:, 1], 0]) & (G[E[:, 0], 0] % k[0] == 0)
                             | (G[E[:, 0], 1] == G[E[:, 1], 1]) & (G[E[:, 0], 1] % k[1] == 0))]
    cage = subd.Cage(cage.V, cage.Q, sharp=top)
    assert cage.crease.sum() == 2 * (k[0] + k[1])
    # the design's top edge: the rounded rectangle at z = 16 (generated.remote_sdf)
    t = np.linspace(0, 0.5 * np.pi, 9)
    pts = []
    for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, 0.5 * np.pi), (-1, -1, np.pi), (1, -1, 1.5 * np.pi)):
        pts.append(np.stack([sx * 62.0 + 8.0 * np.cos(a0 + t), sy * 14.0 + 8.0 * np.sin(a0 + t), np.full(9, 16.0)], 1))
    line = Line(np.concatenate(pts), info["melt"])
    V0, sharp = cage.V.copy(), cage.sharp.copy()
    out = {}
    for key, kw in (("bare", {}), ("held", dict(lines=[line], families=TopPlane(mesh)))):
        c, H, r = ff.fair_fit(subd.Cage(V0, cage.Q, sharp=sharp), mesh, sigma=info["lumps"], **kw)
        assert c.crease.sum() == len(sharp) and r["creases"] == len(sharp)
        P = H.M @ c.V
        F = H.fine
        on = F.sharpness >= 2
        inside = (np.abs(P[:, 0]) < 55.0) & (np.abs(P[:, 1]) < 12.0) & (P[:, 2] > 12.0)
        out[key] = (float(np.sqrt((ff._on_lines(P[on], [line])[1] ** 2).mean())), float(np.abs(P[inside, 2] - 16.0).max()),
                    truth_rms(H, "remote"))
        if key == "held":
            # held hard, not drawn to: the middle of the top (its faces' control points all inside the
            # region) is one plane to rounding, where a target leaves the ripple the weight passes
            deep = (np.abs(P[:, 0]) < 40.0) & (np.abs(P[:, 1]) < 5.0) & (P[:, 2] > 12.0)
            print("  plane points held:", r["planePoints"], "middle of the top off one plane:", float(np.ptp(P[deep, 2])))
            assert r["planePoints"] > 0 and deep.sum() > 50 and np.ptp(P[deep, 2]) < 1e-9, (r["planePoints"], np.ptp(P[deep, 2]))
    # the lumps (0.4 mm) and the warp move the bare fit's edge and top; held, both are the design's
    print("  crease off its line, top off flat, truth:", {k: tuple(round(x, 3) for x in v) for k, v in out.items()})
    assert out["held"][0] < 0.5 * out["bare"][0] and out["held"][0] < 0.25, out
    assert out["held"][1] < 0.25 * out["bare"][1] and out["held"][1] < 0.1, out
    assert out["held"][2] < out["bare"][2], out


def test_two_declared_planes_reduce_the_unknowns_to_a_quarter_and_every_solution_is_symmetric():
    import trimesh

    k = (6, 4, 2)
    cage, G = box_cage(trimesh.creation.box((60.0, 40.0, 20.0)), k)
    planes = [dict(point=np.zeros(3), normal=np.eye(3)[a], index=mirror_pairs(G, k, a)) for a in (0, 1)]
    cage.mirrors, cage.mirror = planes, planes[0]["index"]
    # the given mirror is the cage's second plane: matched by its normal, not by its place in the list
    Z, c0, held = ff._symmetry_basis(cage, [dict(kind="mirror", point=(0, 0, 0), normal=(0, 1, 0))])
    assert held == (0,)
    assert Z.shape[1] < 3 * cage.n * 0.4
    C = (Z @ np.random.default_rng(0).normal(size=Z.shape[1]) + c0).reshape(3, -1).T
    for pl in planes:
        image = C - 2.0 * np.outer(C @ pl["normal"], pl["normal"])
        assert np.abs(C[pl["index"]] - image).max() < 1e-12
    # `cage.mirror` alone stands for the first mirror given
    del cage.mirrors
    Z1, _, held = ff._symmetry_basis(cage, [dict(kind="mirror", point=(0, 0, 0), normal=(1, 0, 0))])
    assert held == (0,) and Z.shape[1] < Z1.shape[1] < 3 * cage.n * 0.7


def test_curvature_variation_reads_a_sphere_as_its_analytic_value_and_grows_with_lumps():
    import trimesh

    radius = 20.0
    s = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    cage, _ = box_cage(s, (6, 6, 6))
    cage, H = subd.fit_cage(cage, s, level=2, iterations=4)
    clean = ff.curvature_variation(H)
    assert abs(clean["bending"] - 1 / radius) < 0.01 / radius       # mean curvature of the sphere
    # Y = 2 H n turns with the normal: |grad Y| = 2 H sqrt(k1^2 + k2^2) = 2 sqrt(2) / R^2 on a sphere; the
    # cage's eight three-sided corners add to it (measured 16% over)
    exact = 2.0 * np.sqrt(2.0) / radius ** 2
    assert exact < clean["variation"] < 1.25 * exact, (clean, exact)
    # the scalar form is zero on a sphere: what is left is the corners'
    assert clean["meanCurvatureVariation"] < 0.5 * exact
    rng = np.random.default_rng(0)
    B = cage.V + rng.normal(0, 0.5, cage.V.shape)
    bumpy = ff.curvature_variation(H, B)
    assert bumpy["variation"] > 3 * clean["variation"]
    assert bumpy["meanCurvatureVariation"] > 5 * clean["meanCurvatureVariation"]
    # the quadratic form is the same integral: the square of the RMS times the area
    R, coupled = ff.fairness_matrix(H, cage.V)
    e = lambda C: float(np.einsum("ij,ij->", C, R @ C))         # noqa: E731
    assert not coupled and abs(e(cage.V) / (clean["variation"] ** 2 * ff.limit_mesh(H).area) - 1) < 1e-3
    assert e(B) > 10 * e(cage.V)


if __name__ == "__main__":
    import time
    for f in (test_closer_to_truth_and_fairer_than_the_mesh_and_than_least_squares,
              test_lumps_are_read_from_the_data_and_from_the_mirror,
              test_a_cage_that_declares_its_mirror_comes_out_exactly_symmetric,
              test_creases_stay_on_their_line_and_a_plane_region_comes_out_flat,
              test_two_declared_planes_reduce_the_unknowns_to_a_quarter_and_every_solution_is_symmetric,
              test_curvature_variation_reads_a_sphere_as_its_analytic_value_and_grows_with_lumps):
        t = time.time()
        f()
        print(f.__name__, round(time.time() - t, 1), "s")
    print("ok")
