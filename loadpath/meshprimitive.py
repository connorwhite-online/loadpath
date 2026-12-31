"""Replace one measured panel by a simple exact support within a peak budget.

The developables here include straight extrusions of a cubic graph. A
constant-radius circular sweep along a circle is a ring torus. Neither
family is a claim to recognise arbitrary ruled surfaces or spine curves.
Checked on rotated open patches, a crowned plane and a saddle. All lengths
including tol use the input units. Neighbouring blends are a separate step.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import families as F

KINDS = ("plane", "cylinder", "cone", "sphere", "torus", "extrusion")


def _cubic(u):
    v = 1 - u
    return np.stack((v**3, 3*v*v*u, 3*v*u*u, u**3), axis=-1)


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if (length == 0).any():
        raise ValueError("singular primitive direction")
    return v / length


@dataclass
class Snap:
    """Accepted support. RMS and peak refer to the measured correspondences.

    params['c'] is the plane point, centre, axis point or cone apex.
    The cone semi-angle alpha is in radians. For a cubic extrusion the
    projection follows the height coordinate of its profile rather than
    searching for a nearer point along the profile.
    """
    kind: str
    params: dict
    rms: float = 0.
    peak: float = 0.
    bound: float | None = None

    def uv(self, points):
        """Parameters of projected points in the exact support's frame."""
        p, k = self.params, self.kind
        v = np.asarray(points, float) - p["c"]
        x, y = v @ p["x"], v @ p["y"]
        if k == "plane":
            return np.stack((x, y), axis=-1)
        t = v @ p["a"]
        if k == "extrusion":
            return np.stack(((x-p["lo"])/p["width"], t), axis=-1)
        u = np.arctan2(y, x)
        rho = np.hypot(x, y)
        if np.any(rho == 0):
            raise ValueError("primitive projection meets axis")
        if k == "cone":
            t = t*np.cos(p["alpha"]) + rho*np.sin(p["alpha"])
            if np.any(t <= 0):
                raise ValueError("cone projection meets apex")
        elif k == "sphere":
            t = np.arctan2(t, rho)
        elif k == "torus":
            if np.any((rho == p["R"]) & (t == 0)):
                raise ValueError("torus projection meets spine")
            t = np.arctan2(t, rho-p["R"])
        return np.stack((u, t), axis=-1)

    def evaluate(self, uv):
        """Evaluate on the analytic support, keeping leading dimensions."""
        p, k = self.params, self.kind
        u, v = np.moveaxis(np.asarray(uv, float), -1, 0)
        if k == "plane":
            return p["c"] + u[..., None]*p["x"] + v[..., None]*p["y"]
        if k == "extrusion":
            return _cubic(u) @ p["poles"] + v[..., None]*p["a"]
        radial = np.cos(u)[..., None]*p["x"] + np.sin(u)[..., None]*p["y"]
        if k == "cylinder":
            return p["c"] + p["r"]*radial + v[..., None]*p["a"]
        if k == "cone":
            return p["c"] + v[..., None]*(np.sin(p["alpha"])*radial + np.cos(p["alpha"])*p["a"])
        r = p.get("R", 0.) + p["r"]*np.cos(v)
        return p["c"] + r[..., None]*radial + (p["r"]*np.sin(v))[..., None]*p["a"]

    def project(self, points):
        return self.evaluate(self.uv(points))

    @property
    def geom(self):
        """Native OpenCascade support, without its boundary wires."""
        from OCP import Geom
        from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

        p = self.params
        if self.kind == "extrusion":
            from .surfacing import Curve
            return Geom.Geom_SurfaceOfLinearExtrusion(Curve(p["poles"]).geom, gp_Dir(*p["a"]))
        frame = gp_Ax3(gp_Pnt(*p["c"]), gp_Dir(*p["a"]), gp_Dir(*p["x"]))
        if self.kind == "plane":
            return Geom.Geom_Plane(frame)
        if self.kind == "cylinder":
            return Geom.Geom_CylindricalSurface(frame, p["r"])
        if self.kind == "cone":
            return Geom.Geom_ConicalSurface(frame, p["alpha"], 0.)
        if self.kind == "sphere":
            return Geom.Geom_SphericalSurface(frame, p["r"])
        return Geom.Geom_ToroidalSurface(frame, p["R"], p["r"])

    def surface(self, uv_min, uv_max):
        """Exact single-span NURBS rectangle on a normalised domain.

        Non-angular coordinates are affine. An arc [lo, hi] spans less
        than pi. Its angle at t is the mid-angle plus
        2*atan((2*t-1)*tan((hi-lo)/4)). Only U is angular on cylinders
        and cones, both U and V on spheres and tori.
        """
        from .surfacing import Surface

        k, p = self.kind, self.params
        bounds = np.asarray([uv_min, uv_max], float)
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
            raise ValueError("expected increasing UV rectangle corners")
        u, v = bounds.T
        if k == "plane":
            return Surface(self.evaluate(np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1)), 1, 1)
        if k == "extrusion":
            if u[0] < 0 or u[1] > 1:
                raise ValueError("extrusion profile outside its support")
            # Restrict a cubic by evaluating its symmetric blossom at
            # the two new endpoints, repeated in all four combinations.
            poles = []
            for i in range(4):
                q = p["poles"]
                for t in [u[0]]*(3-i) + [u[1]]*i:
                    q = (1-t)*q[:-1] + t*q[1:]
                poles.append(q[0])
            return Surface(np.array(poles)[:, None] + v[:, None]*p["a"], 3, 1)
        if k == "cone" and v[0] <= 0:
            raise ValueError("cone rectangle reaches its apex")
        if k == "sphere" and np.max(np.abs(v)) >= np.pi/2:
            raise ValueError("sphere rectangle reaches a pole")

        def arc(interval):
            lo, hi = interval
            if hi-lo >= np.pi:
                raise ValueError("expected angular span below pi")
            w = np.array([1., np.cos((hi-lo)/2), 1.])
            angles = np.linspace(lo, hi, 3)
            return np.cos(angles)/w, np.sin(angles)/w, w

        x, y, wu = arc(u)
        radial = x[:, None]*p["x"] + y[:, None]*p["y"]
        if k in ("sphere", "torus"):
            x, y, wv = arc(v)
            radius, z = p.get("R", 0.) + p["r"]*x, p["r"]*y
        elif k == "cone":
            radius, z, wv = v*np.sin(p["alpha"]), v*np.cos(p["alpha"]), np.ones(2)
        else:
            radius, z, wv = np.full(2, p["r"]), v, np.ones(2)
        poles = p["c"] + radius[:, None]*radial[:, None] + z[:, None]*p["a"]
        return Surface(poles, 2, len(wv)-1, weights=np.outer(wu, wv))

    def trim(self, vertices, triangles):
        """Lift the original sheet's UV polygon, including any holes."""
        from .surfacing import trim_panel

        uv = self.uv(vertices)
        _check_chart(self.kind, uv[triangles])
        return trim_panel(SimpleNamespace(sample_uv=uv, geom=self.geom), triangles)


def _plane(P, N, tol=None):
    p = F.fit_plane(P).p
    n = p["n"]
    if N is not None and (N @ n).sum() < 0:
        n = -n
    # Midrange minimises the peak error for a fixed normal. A dense
    # cluster of points near one rim must not pull the plane to that rim.
    h = (P - p["c"]) @ n
    x, y = F._frame(n)
    c = p["c"] + .5*(h.min()+h.max())*n
    if tol is not None and np.ptp(h) > 2*tol:
        # Minimise peak heights over tilted planes in the PCA frame.
        # Normalising the tilted normal can only reduce these distances.
        from scipy.optimize import linprog
        A = np.c_[(P-p["c"]) @ x, (P-p["c"]) @ y, np.ones(len(P))]
        result = linprog([0, 0, 0, 1], np.c_[np.vstack((A, -A)), -np.ones(2*len(P))],
                         np.r_[h, -h], bounds=(None, None))
        if result.success:
            dx, dy, offset, _ = result.x
            c, n = p["c"] + offset*n, _unit(n-dx*x-dy*y)
            x, y = F._frame(n)
    return Snap("plane", dict(c=c, n=n, a=n, x=x, y=y))


def _axial(prim, P):
    p = prim.public()
    if prim.kind == "torus" and p["R"] <= p["r"]:
        raise ValueError("self-intersecting sweep")
    x = P.mean(axis=0) - p["c"]
    if prim.kind == "sphere":
        # Put the poles away from the measured patch.
        p["a"] = F._frame(_unit(x))[0]
    a = p["a"]
    # Two crosses keep the frame orthogonal on nearly complete wraps
    # where the centroid can be close to the axis.
    cross = np.cross(a, x)
    if not np.any(cross):
        cross = F._frame(a)[0]
    y = _unit(cross)
    return Snap(prim.kind, dict(p, x=np.cross(y, a), y=y))


def _extrusion(P, N):
    from scipy.optimize import least_squares

    # An exact translational symmetry is a common null direction of
    # all normals. Also fit the profile orientation. A principal axis
    # alone can turn a cubic graph into a non-polynomial height field.
    a = np.linalg.eigh(N.T @ N)[1][:, 0]
    c = P.mean(0)
    Q = P - c
    x = np.linalg.svd(Q - (Q @ a)[:, None]*a, full_matrices=False)[2][0]
    y = np.cross(a, x)

    def fit(t):
        d = _unit(a+t[0]*x+t[1]*y)
        v = np.cos(t[2])*x + np.sin(t[2])*y
        f = _unit(v - (v @ d)*d)
        g = np.cross(d, f)
        u = Q @ f
        lo, width = u.min(), np.ptp(u)
        if not width:
            raise ValueError("collapsed profile")
        B = _cubic((u-lo)/width)
        h, _, rank, _ = np.linalg.lstsq(B, Q @ g, rcond=None)
        if rank < 4:
            raise ValueError("underdetermined cubic profile")
        poles = c + np.linspace(lo, lo+width, 4)[:, None]*f + h[:, None]*g
        return B @ h - Q @ g, dict(c=c, a=d, x=f, y=g, poles=poles, lo=lo, width=width)

    t = least_squares(lambda t: fit(t)[0], np.zeros(3)).x
    return Snap("extrusion", fit(t)[1])


def _sphere(P, tol):
    sphere = F.fit_sphere(P, tol)
    miss = np.max(np.abs(np.linalg.norm(P - sphere.p["c"], axis=1) - sphere.p["r"]))
    if miss <= tol:
        return sphere
    # Minimise peak *radial* error, not its squared-radius proxy
    # (the latter favours small spheres on nearly flat panels).
    from scipy.optimize import minimize

    def constraints(x):
        residual = np.linalg.norm(P - x[:3], axis=1) - x[3]
        return x[4] - np.r_[residual, -residual]

    def jacobian(x):
        d = x[:3] - P
        r = np.linalg.norm(d, axis=1, keepdims=True)
        J = np.c_[np.divide(d, r, where=r > 0, out=np.zeros_like(d)), -np.ones(len(P))]
        return np.c_[np.vstack((-J, J)), np.ones(2*len(P))]

    x0 = np.r_[sphere.p["c"], sphere.p["r"], miss]
    result = minimize(lambda x: x[4], x0, jac=lambda x: np.eye(5)[4], method="SLSQP",
                      constraints=dict(type="ineq", fun=constraints, jac=jacobian),
                      options={"ftol": 1e-10})
    if result.success and result.x[3] > 0:
        c, r = result.x[:3], result.x[3]
        if np.max(np.abs(np.linalg.norm(P - c, axis=1) - r)) < miss:
            return F.Prim("sphere", c=c, r=r)
    return sphere


def _fit(kind, P, N, tol, minimax=False):
    if kind == "plane":
        return _plane(P, N, tol if minimax else None)
    if kind == "sphere":
        if minimax:
            centre = P.mean(0)
            scale = np.linalg.norm(np.ptp(P, axis=0))
            fit = _sphere((P-centre)/scale, tol/scale)
            fit.p["c"] = centre + fit.p["c"]*scale
            fit.p["r"] *= scale
            return _axial(fit, P)
        return _axial(F.fit_sphere(P, tol), P)
    if kind == "cylinder":
        return _axial(F.fit_cylinder(P, tol, F.init_cylinder(P, N)), P)
    if kind == "cone":
        start = F.init_cone(P, N)
        sigma = max(tol, float(np.median(start.dist(P))))
        return _axial(F.fit_cone(P, sigma, start), P)
    if kind == "torus":
        c, a, _, _ = F.complex_axes(P, N)[0]
        if a is None:
            raise ValueError("no axis of revolution")
        return _axial(F.fit_torus(P, tol, a, c), P)
    return _extrusion(P, N)


def _normals(points):
    if points.ndim == 3:
        du, dv = np.gradient(points, axis=(0, 1), edge_order=min(2, min(points.shape[:2])-1))
        return _unit(np.cross(du, dv)).reshape(-1, 3)
    from scipy.spatial import cKDTree
    # Local tangent planes seed the nonlinear fit only. The neighbourhood
    # includes at least the six samples needed to resolve a quadratic.
    _, ix = cKDTree(points).query(points, k=min(len(points), 12))
    q = points[ix]
    n = np.linalg.svd(q - q.mean(axis=1, keepdims=True), full_matrices=False)[2][:, -1]
    ref = F.fit_plane(points).p["n"]
    return np.where((n @ ref < 0)[:, None], -n, n)


def fit_primitive(points, tol=.5, *, normals=None, kinds=None, diagnostics=None,
                  minimax=False, validation=None):
    """Fit a single point cloud (n,3) or regular panel grid (nu,nv,3).

    Return the first requested family meeting tol at every sample, else
    None. KINDS gives the default priority. Pass a list as diagnostics
    to receive the attempted fits and any rejection reasons. Use
    snap_panel for triangle and topology checks before replacing a mesh.
    Set minimax to retry missed planes and spheres at a smaller peak.
    Optional validation points enter the acceptance check only. The
    returned RMS and peak still describe the fitting samples.
    """
    return _select(points, tol, normals, kinds, diagnostics, None, minimax, validation)


def _select(points, tol, normals, kinds, diagnostics, triangles, minimax=False, validation=None):
    points = np.asarray(points, float)
    if points.ndim not in (2, 3) or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("expected finite xyz points or a grid of points")
    P = points.reshape(-1, 3)
    if len(P) < 3 or (points.ndim == 3 and min(points.shape[:2]) < 2) or np.linalg.matrix_rank(P-P.mean(0)) < 2:
        raise ValueError("points must span a panel")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("expected a finite positive tolerance")
    if validation is not None:
        validation = np.asarray(validation, float)
        if (validation.ndim not in (2, 3) or validation.shape[-1] != 3
                or not validation.size or not np.isfinite(validation).all()):
            raise ValueError("expected finite validation XYZ samples")
        validation = validation.reshape(-1, 3)
    kinds = KINDS if kinds is None else tuple(kinds)
    if not kinds or not set(kinds).issubset(KINDS):
        raise ValueError(f"choose among {KINDS}")
    N = None
    if normals is not None:
        N = np.asarray(normals, float)
        if N.shape != points.shape or not np.isfinite(N).all():
            raise ValueError("expected one finite normal per point")
        N = _unit(N.reshape(-1, 3))
    for kind in kinds:
        row = dict(kind=kind, rms=None, peak=None, accepted=False)
        if diagnostics is not None:
            diagnostics.append(row)
        try:
            if len(P) < F.NPAR.get(kind, 7):
                raise ValueError("insufficient samples")
            if kind not in ("plane", "sphere") and N is None:
                N = _normals(points)
            result = _fit(kind, P, N, tol, minimax)
            uv = result.uv(P)
            err = np.linalg.norm(result.evaluate(uv) - P, axis=-1)
            if triangles is not None:
                err = _measure_mesh(result, uv, P, triangles, err)
                row["bound"] = result.bound
            if not np.isfinite(err).all():
                raise ValueError("non-finite projection")
            result.rms = row["rms"] = float(np.sqrt(np.mean(err*err)))
            result.peak = row["peak"] = float(err.max())
            if validation is not None:
                err = np.linalg.norm(result.project(validation) - validation, axis=1)
                row["validationPeak"] = float(err.max())
                if not np.all(err <= tol):
                    row["reason"] = "validation sample outside tolerance"
                    continue
            if result.peak > tol:
                row["reason"] = "sample outside tolerance"
                continue
            if triangles is not None:
                if result.bound > tol:
                    row["reason"] = "triangle bound exceeds tolerance"
                    continue
                face = result.trim(P, triangles)
            row["accepted"] = True
            return result if triangles is None else (result, face)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            row["reason"] = str(exc)
    return None


def _check_chart(kind, uv):
    # A segment across the angle cut would wrap around the other side.
    if kind not in ("plane", "extrusion"):
        periodic = uv if kind == "torus" else uv[..., :1]
        if np.any(np.ptp(periodic, axis=1) >= np.pi):
            raise ValueError("patch crosses angular seam")


def _measure_mesh(result, uv, points, faces, errors):
    """Bound displacement over each triangle by Taylor's theorem.

    Map the triangle affinely to UV. About the same barycentric point in
    UV, the first-order terms of the three corner expansions cancel.
    Each coordinate variance is at most its squared range / 4. The
    mixed term uses Cauchy-Schwarz. Bound the three vector second
    partials across the whole triangle, including its sides.
    """
    p, k = result.params, result.kind
    chart = uv[faces]
    _check_chart(k, chart)
    du, dv = np.ptp(chart, axis=1).T
    uu = uv2 = vv = 0.
    if k == "cylinder":
        uu = p["r"]
    elif k == "cone":
        uv2 = np.sin(p["alpha"])
        uu = uv2 * chart[:, :, 1].max(axis=1)
    elif k in ("sphere", "torus"):
        uu = p.get("R", 0.) + p["r"]
        uv2 = vv = p["r"]
    elif k == "extrusion":
        # The second derivative of the cubic is a linear Bezier.
        uu = 6 * np.linalg.norm(np.diff(p["poles"], n=2, axis=0), axis=1).max()
    remainder = (uu*du**2 + 2*uv2*du*dv + vv*dv**2) / 8
    result.bound = float((errors[faces].max(axis=1) + remainder).max())
    centre = result.evaluate(chart.mean(axis=1))
    return np.r_[errors, np.linalg.norm(centre - points[faces].mean(axis=1), axis=1)]


def snap_panel(mesh, tol=.5, *, kinds=None, diagnostics=None, minimax=False):
    """Replace one open, welded mesh patch by an exact trimmed face.

    Return (Snap, TopoDS_Face) or None. Every source triangle must fit
    within tol under its affine map to primitive UV. The bound applies
    to the ideal surface, before STEP export. The sample metrics combine
    all vertices and triangle centres with equal weight. Folded trims,
    seam crossings, disconnected panels and pinched rims are rejected.
    Minimax retries planes and spheres that miss the vertex budget.
    """
    if not len(mesh.faces) or (mesh.area_faces <= 0).any():
        raise ValueError("expected nondegenerate triangles")
    return _select(mesh.vertices, tol, mesh.vertex_normals, kinds, diagnostics, mesh.faces, minimax)


def denoise_primitives(mesh):
    """Return a working copy for resurface(denoise_primitives(m), source=m).

    For a lumpy machined part, only some panels may have enough independent
    bumps to identify their support. Use those fits locally without claiming
    an exact layout for the rest. The original remains the shape reference.
    Checked against both SO-ARM101 arms at the truth suite's typical noise.
    """
    from . import primitiveread as reader

    result = mesh.copy()
    if not mesh.is_volume:
        return result
    measured = reader.Mesh(mesh)
    fit = reader.noise_level(measured)
    if fit is None:
        return result
    sigma, labels, surfaces, coarse = fit
    if not coarse or not surfaces:
        return result
    labels, surfaces, _, _ = reader.trusted(measured, labels, surfaces, sigma)
    if not surfaces:
        return result

    offsets = np.zeros_like(measured.C)
    for i, surface in enumerate(surfaces):
        mask = labels == i
        points = measured.C[mask]
        offsets[mask] = surface.onto(points) - points
    shift = _panel_field(measured, offsets)
    return _move_panels(mesh, shift)


def _panel_field(measured, offsets):
    """Average face corrections over one median edge length (Gaussian
    truncated at three standard deviations). Include the area of unread
    faces with zero correction so the motion tapers at panel boundaries.
    Spatial distance keeps nearby vertices together even on slivers."""
    from scipy.spatial import cKDTree

    tree = cKDTree(measured.C)
    shift = np.zeros_like(measured.V)
    weighted = measured.A[:, None] * offsets
    h = measured.h
    for start in range(0, len(shift), 4096):
        points = measured.V[start:start + 4096]
        weights = cKDTree(points).sparse_distance_matrix(tree, 3*h, output_type="coo_matrix").tocsr()
        weights.data = np.exp(-0.5 * (weights.data / h)**2)
        area = weights @ measured.A
        np.divide(weights @ weighted, area[:, None], where=area[:, None] > 0,
                  out=shift[start:start + len(points)])
    return shift


def _move_panels(mesh, shift):
    """Backtrack locally on overturned triangles. Give up if the repair
    spreads instead of settling within the iteration budget."""
    result = mesh.copy()
    for _ in range(12):
        result.vertices = np.asarray(mesh.vertices) + shift
        bad = np.einsum("ij,ij->i", result.face_normals, mesh.face_normals) <= 0
        if not bad.any():
            return result
        shift[np.unique(mesh.faces[bad])] *= 0.5
    return mesh.copy()
