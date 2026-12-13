"""Adaptive quadratic patches for a closed housing with through holes.

The starting layout is an intersection-blocking quadric collapse of the
source, checked for connectivity and bidirectional error. Each edge has
one fitted midpoint on the source, shared even where a strip meets a
three-sided corner. Fit adjacent triangles together where the patch is
regular and does not straddle a design crease. Else use a triangular
quadratic in tensor form with a single collapsed side. Planar corners
with straight edges become exact trimmed planes. Only positions
are shared. The usual STEP shape, topology and Class A checks still
decide independently. Checked on a perforated solid and CAD housings.
"""
import numpy as np


def _regions(mesh):
    from trimesh.graph import connected_component_labels
    # Use the same design crease angle as classa.check.
    adj = mesh.face_adjacency[mesh.face_adjacency_angles < np.deg2rad(10.)]
    return connected_component_labels(adj, node_count=len(mesh.faces))


def _seats(mesh, labels, eps):
    """CAD evidence for the automatic route: a flat seat around an
    aperture and a second, opposed parallel support. A coarse torus
    or a noisy scan can have many creases without either kind of seat.
    Require planes to agree to sewing precision across the aperture."""
    count = np.bincount(labels)
    n = len(mesh.vertices)
    pairs = np.unique(mesh.faces + labels[:, None] * n)
    vertices = np.bincount(pairs // n, minlength=len(count))
    adj = labels[mesh.face_adjacency]
    boundary = np.bincount(adj[adj[:, 0] != adj[:, 1]].ravel(), minlength=len(count))
    # 2*Euler = 2*V - F - E_boundary. A connected plane with at
    # least one interior rim has Euler <= 0, a disk has Euler 1.
    holes = 2 * vertices <= count + boundary
    if not holes.any():
        return None
    normal = np.zeros((len(count), 3))
    np.add.at(normal, labels, mesh.face_normals * mesh.area_faces[:, None])
    length = np.linalg.norm(normal, axis=1)
    normal /= np.where(length > 0., length, 1.)[:, None]
    region = pairs // n
    xyz = mesh.vertices[pairs % n]
    centre = np.zeros_like(normal)
    np.add.at(centre, region, xyz)
    centre /= vertices[:, None]
    xyz = xyz - centre[region]
    error = np.zeros(len(count))
    np.maximum.at(error, region, np.abs(np.einsum("ij,ij->i", xyz, normal[region])))
    flat = (count > 1) & (error <= eps) & (length > eps**2)
    for i in np.flatnonzero(holes & flat):
        span = np.max(np.linalg.norm(xyz[region == i], axis=1))
        parallel = np.linalg.norm(normal[flat] + normal[i], axis=1) * span <= eps
        separation = (centre[flat] - centre[i]) @ normal[i]
        if np.any(parallel & (separation < -eps)):
            return flat, normal, centre
    return None


def _plate(mesh, labels, tolerance):
    """A single extrusion can use the same trims on both end planes.
    Require *every* vertex on an end and all sides parallel to the axis;
    a taper or recess needs the full patch fit."""
    from . import families, lathefit, subd
    try:
        import shapely as sh
    except ImportError:
        return None
    if not hasattr(sh, "coverage_union_all"):
        return None
    # A perforated plate has at least as many triangles in the two
    # caps as around its rims (Euler's formula). Search the largest
    # smooth regions only. Narrow cylindrical walls can have more area
    # than one cap, but their area-weighted normal sums to zero.
    eps = min(subd.SEW, tolerance)
    for label in np.flatnonzero(np.bincount(labels) >= len(mesh.faces)/4):
        patch = labels == label
        n = mesh.area_faces[patch] @ mesh.face_normals[patch]
        if np.linalg.norm(n) <= eps**2:
            continue
        n /= np.linalg.norm(n)
        frame = np.stack([*families._frame(n), n])
        points = mesh.vertices @ frame.T
        lo, hi = points[:, 2].min(), points[:, 2].max()
        if hi - lo <= 2*eps or np.max(np.minimum(points[:, 2]-lo, hi-points[:, 2])) > eps:
            continue
        points[:, 2] = np.where(points[:, 2] < (lo+hi)/2, lo, hi)
        sides = np.ptp(points[mesh.faces, 2], axis=1) > 0.
        if np.any(np.abs(mesh.face_normals[sides] @ n) * (hi-lo) > eps):
            continue
        local = mesh.copy()
        local.vertices = points
        try:
            z, sections = lathefit._sections(local, tolerance)
            solid, seats, walls = lathefit._build(z, sections, frame, tolerance)
        except (ValueError, sh.errors.GEOSException):
            return None
        return solid, dict(layout="housing", seats=seats, walls=walls, openings=int(1-mesh.euler_number//2))
    return None


def _reduce(mesh, labels, tolerance):
    """Curvature error of an inscribed chord scales with length squared,
    hence inversely with triangle count for a two-dimensional layout.
    Refine the budget by the measured error ratio, up to two triangles
    per allowed quad. No repair of a broken link after a collapse."""
    import igl
    import trimesh
    from . import resurface, sparsecage
    stop = min(len(mesh.faces), 2*sparsecage.QUADS_DENSE)
    count = min(sparsecage.QUADS_DENSE, stop)
    while True:
        if count == len(mesh.faces):
            return mesh, labels
        v, f, birth, _ = igl.qslim(np.asfortranarray(mesh.vertices, dtype=float),
                                   np.asfortranarray(mesh.faces, dtype=np.int32), count, True)
        q = trimesh.Trimesh(v, f, process=False)
        if (not q.is_volume or q.euler_number != mesh.euler_number
                or q.body_count != mesh.body_count or len(q.faces) > stop):
            return None
        delta = max(resurface.deviation(a, b)["rms"] for a, b in ((q, mesh), (mesh, q)))
        if delta <= tolerance:
            return q, labels[birth]
        if count >= stop:
            return None
        count = min(stop, max(count+2, 2*int(np.ceil(count*delta / (2*tolerance)))))


def _positive(du, dv, normals):
    """Every pair of derivative control vectors has positive projected
    area. Suffices throughout, by positivity of the Bernstein basis."""
    cross = np.cross(du[:, :, None], dv[:, None, :])
    return np.einsum('nijk,nk->nij', cross, normals).min(axis=(1, 2)) > 0


def _displace(source, pts, tolerance):
    from .resurface import _nearest
    closest, dist, _ = _nearest(source, pts)
    return (closest-pts) * (tolerance / np.maximum(dist, tolerance))[:, None]


def _edges(source, layout, tolerance, blocked):
    """Shared quadratic edge poles. Back off the displacement on all
    edges of a folding triangle, retaining one pole for each pair."""
    tri = layout.triangles
    sides = layout.edges_unique_inverse.reshape(-1, 3)
    mid = layout.vertices[layout.edges_unique].mean(axis=1)
    shift = 2*_displace(source, mid, tolerance)
    shift[sides[blocked]] = 0.
    a, b, c = np.moveaxis(tri, 1, 0)
    while True:
        poles = mid + shift
        ab, bc, ca = np.moveaxis(poles[sides], 1, 0)
        du = np.stack([ab-a, b-ab, bc-ca], axis=1)
        dv = np.stack([ca-a, bc-ab, c-ca], axis=1)
        regular = _positive(du, dv, layout.face_normals)
        if regular.all():
            return poles
        bad = np.unique(sides[~regular])
        shift[bad] *= .5
        if np.array_equal(mid[bad]+shift[bad], poles[bad]):
            return None


def _pairs(source, q, labels, poles, tolerance, blocked, flat):
    """A regular four-sided patch is eligible if its centre lies within
    the fitting tolerance and its diagonal belongs to one smooth region.
    Prefer rectangles (large ratio of projected area to side lengths)."""
    from .resurface import _nearest
    adj = q.face_adjacency
    idx = np.flatnonzero((labels[adj[:, 0]] == labels[adj[:, 1]]) & ~blocked[adj].any(axis=1))
    if not len(idx):
        return np.empty((0, 3, 3, 3)), np.ones(len(q.faces), bool), adj[idx]
    lo, hi = q.face_adjacency_edges[idx].T
    lhs, rhs = q.face_adjacency_unshared[idx].T.copy()
    n = q.face_normals[adj[idx]].mean(axis=1)
    v = q.vertices
    turn = np.einsum('ij,ij->i', np.cross(v[lhs]-v[lo], v[hi]-v[lo]), n)
    flip = turn < 0
    lhs[flip], rhs[flip] = rhs[flip], lhs[flip]
    corners = np.stack([lo, lhs, hi, rhs], axis=1)
    side = np.stack([corners, np.roll(corners, -1, axis=1)], axis=2)
    stride = len(v)
    key = q.edges_unique[:, 0]*stride + q.edges_unique[:, 1]
    order = np.argsort(key)
    cuts = order[np.searchsorted(key[order], side.min(2)*stride + side.max(2))]
    P = np.empty((len(idx), 3, 3, 3))
    P[:, [0, 2, 2, 0], [0, 0, 2, 2]] = v[corners]
    P[:, [1, 2, 1, 0], [0, 1, 2, 1]] = poles[cuts]
    # Coons interpolation of the four sides, then fit the centre with
    # its Bernstein weight of 1/4, leaving all boundaries untouched.
    mid = v[corners].mean(axis=1)
    P[:, 1, 1] = 2*poles[cuts].mean(axis=1)-mid
    base = (mid+P[:, 1, 1])*.5
    centres, dist, _ = _nearest(source, base)
    # Projecting each centre independently can pull it to a nearby
    # upright. Across a planar support keep the bilinear centre.
    P[:, 1, 1] += 4*(centres-base)
    on_plane = flat[adj[idx]].all(1)
    P[on_plane, 1, 1] = mid[on_plane]
    du = np.diff(P, axis=1).reshape(len(idx), -1, 3)
    dv = np.diff(P, axis=2).reshape(len(idx), -1, 3)
    ok = _positive(du, dv, n) & (dist <= tolerance)
    lengths = np.linalg.norm(v[side[:, :, 0]] - v[side[:, :, 1]], axis=2)
    score = q.area_faces[adj[idx]].sum(axis=1) / np.square(lengths).sum(axis=1)
    keep = np.zeros(len(idx), bool)
    unused = np.ones(len(q.faces), bool)
    for k in np.argsort(-score, kind='stable'):
        i, j = adj[idx[k]]
        if ok[k] and unused[i] and unused[j]:
            keep[k] = True
            unused[[i, j]] = False
    return P[keep], unused, adj[idx[keep]]


def _corners(q, unused, poles):
    """Duffy map (u,v) -> (u*(1-v),v). At v=1 a whole side maps
    to the apex. Collapse towards the tip across the shortest edge.
    This keeps the two longest edges on adjacent meridians, avoiding
    folded sliver triangles in OCCT at the collapsed corner."""
    side = q.edges_unique_inverse.reshape(-1, 3)[unused]
    first = q.edges_unique_length[side].argmin(axis=1)
    order = (first[:, None] + np.arange(3)) % 3
    a, b, c = np.take_along_axis(q.triangles[unused], order[:, :, None], axis=1).transpose(1, 0, 2)
    ab, bc, ca = poles[np.take_along_axis(side, order, axis=1)].transpose(1, 0, 2)
    P = np.empty((len(a), 3, 3, 3))
    P[:, :, 0] = np.stack([a, ab, b], axis=1)
    P[:, :, 1] = np.stack([ca, (ca+bc)*.5, bc], axis=1)
    P[:, :, 2] = c[:, None]
    return P


def _crossings(panels, steps):
    """Check the fitted shell on a conforming grid. Sample all patches
    with the same subdivision and weld their shared boundary samples."""
    import trimesh
    from . import selfx
    t = np.linspace(0., 1., steps+1)
    basis = np.stack([(1-t)**2, 2*t*(1-t), t*t], axis=1)
    pts = np.einsum("ui,nijc,vj->nuvc", basis, panels, basis, optimize=True)
    i = np.arange(pts.size//3).reshape(pts.shape[:-1])
    quad = np.stack([i[:, :-1, :-1], i[:, 1:, :-1], i[:, 1:, 1:], i[:, :-1, 1:]], axis=-1)
    faces = quad.reshape(-1, 4)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    mesh = trimesh.Trimesh(pts.reshape(-1, 3), faces, process=False)
    mesh.merge_vertices()
    keep = (mesh.faces != np.roll(mesh.faces, 1, axis=1)).all(axis=1)
    crossing = selfx.crossing_faces(mesh.vertices, mesh.faces[keep], np.arange(keep.sum()))
    return np.unique(np.flatnonzero(keep)[crossing] // (steps*steps*2))


def _fit(source, q, tags, tolerance, flat, crossings=None):
    """Local regularity cannot detect one web reaching across a slot to
    another. Revert those faces to their measured support on both banks,
    then refit neighbours sharing the changed edges."""
    from . import subd
    # An altitude below the STEP chord budget (productfit._measure)
    # cannot resolve the displacement of both sides. Hold the measured
    # support here and on the opposite side of each shared edge.
    width = 2 * q.area_faces / q.edges_unique_length[q.edges_unique_inverse.reshape(-1, 3)].max(1)
    narrow = width <= tolerance / 10
    blocked = narrow.copy()
    around = q.face_adjacency
    blocked[around[narrow[around].any(1)]] = True
    if crossings is not None:
        # Use coordinates, not STEP indices. A reader may reorder the
        # faces. Hold the one-ring on both banks of every crossing.
        from .resurface import _nearest
        affected = _nearest(q, crossings)[2]
        blocked |= np.isin(q.faces, q.faces[affected]).any(axis=1)
    while True:
        poles = _edges(source, q, tolerance, blocked | flat)
        if poles is None:
            return None
        paired, unused, ids = _pairs(source, q, tags, poles, tolerance, blocked, flat)
        if not len(paired):
            return None
        corners = _corners(q, unused, poles)
        panels = np.concatenate([paired, corners])
        hit = _crossings(panels, 1 << subd.LEVEL)
        if not len(hit):
            return panels, len(paired), int(blocked.sum())
        pairs = hit < len(ids)
        failed = np.r_[ids[hit[pairs]].ravel(), np.flatnonzero(unused)[hit[~pairs]-len(ids)]]
        if blocked[failed].all():
            return None
        blocked[failed] = True


def _solid(panels):
    """Straight-sided planar corners have no physical pole. Trim a
    plane there instead of collapsing one side of a rectangular patch,
    which can fold triangles during STEP meshing on a thin wedge."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.Precision import Precision
    from . import step, subd, surfacing

    a, b, c = panels[:, 0, 0], panels[:, -1, 0], panels[:, -1, -1]
    u, v = np.mgrid[0:1:4j, 0:1:4j]
    # Degree-elevated controls of (1-v)((1-u)a+u b)+v c.
    base = a[:, None, None] + u[..., None]*(b-a)[:, None, None]
    expected = (1-v[..., None])*base + v[..., None]*c[:, None, None]
    distance = np.linalg.norm(panels-expected, axis=3)
    flat = np.max(distance, axis=(1, 2)) < Precision.Confusion_s()
    faces = []
    for p, planar in zip(panels, flat):
        if planar:
            poly = BRepBuilderAPI_MakePolygon()
            for pt in (p[0, 0], p[-1, 0], p[-1, -1]):
                poly.Add(step._pnt(pt))
            poly.Close()
            faces.append(BRepBuilderAPI_MakeFace(poly.Wire(), True).Face())
        else:
            faces.append(surfacing.Surface(p, 3, 3).face())
    return surfacing.sew_solid(faces, tol=subd.SEW), int(flat.sum())


def recover(mesh, tolerance, *, crossings=None):
    """A connected solid with through holes only. No hole filling or
    automatic union. Use when a conventional quad layout cannot close."""
    from . import subd
    if tolerance is None:
        tolerance = subd.pick_tolerance()[0]
    if (not mesh.is_volume or mesh.body_count != 1 or mesh.euler_number >= 2
            or not np.isfinite(tolerance) or tolerance <= 0):
        return None
    labels = _regions(mesh)
    seats = _seats(mesh, labels, min(subd.SEW, tolerance))
    if seats is None:
        return None
    plate = _plate(mesh, labels, tolerance)
    if plate is not None:
        return plate
    reduced = _reduce(mesh, labels, tolerance)
    if reduced is None:
        return None
    q, tags = reduced
    # A collapse can land off the original supporting plane. Hold the
    # shared straight edges only where every corner remains within budget.
    support, normal, centre = seats
    offsets = np.einsum("ijk,ik->ij", q.triangles-centre[tags, None], normal[tags])
    flat = support[tags] & (np.abs(offsets).max(axis=1) <= tolerance)
    fit = _fit(mesh, q, tags, tolerance, flat, crossings)
    if fit is None:
        return None
    panels, paired, held = fit
    # Degree-elevate both directions for the native bicubic B-spline writer.
    E = np.array([[1., 0., 0.], [1/3, 2/3, 0.], [0., 2/3, 1/3], [0., 0., 1.]])
    panels = np.einsum("ui,nijc,vj->nuvc", E, panels, E)
    shape, planes = _solid(panels)
    return shape, dict(layout="housing", regions=int(labels.max()+1), paired=paired, held=held, planes=planes,
                       corners=len(panels)-paired, openings=int(1-mesh.euler_number//2))
