"""Extract shallow triangle sheets for fit_scattered_panel and trim_panel.

A narrow return can turn through a whole right angle in sub-crease steps.
Use the normal of the area-weighted quadratic crown (the zero-jerk limit)
to separate these returns from the visible panel. Checked on a perforated
sheet, a half-cylinder and PlayCanvas Carrera bodywork. All distances are
in source units.
"""
import numpy as np


def _region_ids(mesh, links, min_area, mask=None):
    """Large edge-connected regions, plus any small islands enclosed by one.

    A few skinny triangles can exceed the crease angle on every side.
    Reclaim them only if the rest of the mesh encloses them entirely,
    with one owner. An open rim or a second panel prevents reclamation.
    """
    from trimesh.graph import connected_component_labels

    n = len(mesh.faces)
    if not n:
        return
    labels = connected_component_labels(links, n)
    weights = mesh.area_faces if mask is None else mesh.area_faces * mask
    area = np.bincount(labels, weights=weights)
    if not (area >= min_area).any():
        return
    large = area[labels] >= min_area
    adj = mesh.face_adjacency
    islands = connected_component_labels(adj[~large[adj].any(axis=1)], n)
    exposed = np.bincount(adj.ravel(), minlength=n) != 3
    # A small region can be split into many slivers. Count its combined
    # area before attaching it, and require the same neighbour on every side.
    eligible = np.bincount(islands, weights=mesh.area_faces) < min_area
    eligible[islands[exposed]] = False
    pairs = adj[large[adj].sum(axis=1) == 1]
    small = islands[pairs[~large[pairs]]]
    owner = labels[pairs[large[pairs]]]
    first, last = np.full(n, n), np.full(n, -1)
    np.minimum.at(first, small, owner)
    np.maximum.at(last, small, owner)
    attach = ~large & eligible[islands] & (first[islands] == last[islands])
    labels[attach] = first[islands[attach]]
    for idx in np.flatnonzero(area >= min_area):
        yield np.flatnonzero(labels == idx)


def _frame(mesh):
    """Principal axes of the area-weighted triangle centroids."""
    p, w = mesh.triangles_center, mesh.area_faces
    d = p - np.average(p, axis=0, weights=w)
    axes = np.linalg.svd(d * np.sqrt(w[:, None]), full_matrices=False)[2]
    return d, axes


def _crown(mesh, angle, trim_spurs, local=False):
    """Compare the triangle normal with the crown at the same centroid."""
    d, axes = _frame(mesh)
    w = mesh.area_faces
    normals = mesh.face_normals @ axes.T
    if normals[:, 2] @ w < 0:
        normals = -normals
    x, y, z = (d @ axes.T).T
    # A flipped face may belong to the return behind the crown.
    root = np.sqrt(w * (normals[:, 2] > 0))
    A = np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))
    _, a, b, c, e, f = np.linalg.lstsq(A * root[:, None], z * root, rcond=None)[0]
    expected = np.column_stack((-a - 2*c*x - e*y, -b - e*x - 2*f*y, np.ones_like(x)))
    keep = (normals * expected).sum(axis=1) >= np.cos(angle) * np.linalg.norm(expected, axis=1)
    if local:
        # A local quadratic can follow a rolled edge. Allow one crease
        # angle of crown tilt and one of local deviation from that crown
        # in the total tilt away from the chart's mean normal.
        mean = np.average(normals, axis=0, weights=w)
        keep &= normals @ mean >= np.cos(2 * angle) * np.linalg.norm(mean)

    return _trim_spurs(keep, mesh.face_adjacency) if trim_spurs else keep


def _trim_spurs(keep, adjacency):
    # A lone triangle with two sides against the return makes a sawtooth.
    # Replace both sides by its shorter chord. Never count a free boundary
    # (including an opening) as an edge against the return.
    a, b = adjacency.T
    while True:
        cut = keep[a] != keep[b]
        degree = np.bincount(np.r_[a[cut], b[cut]], minlength=len(keep))
        ears = keep & (degree >= 2)
        if not ears.any():
            return keep
        keep[ears] = False


def _charts(part, remaining, min_area):
    """Split each unclaimed component by its best signed projection axis."""
    from trimesh.graph import connected_component_labels

    adj = part.face_adjacency
    labels = connected_component_labels(adj[remaining[adj].all(axis=1)], len(remaining))
    area = np.bincount(labels, weights=part.area_faces * remaining)
    for i in np.flatnonzero(area >= min_area):
        piece = part.submesh([labels == i], append=True, repair=False)
        if len(piece.faces) < 3:
            continue
        # A triangle has maximum projected area along the principal axis
        # with the largest absolute normal component. Separate opposite
        # sides even when both choose the same axis.
        _, axes = _frame(piece)
        n = piece.face_normals @ axes.T
        axis = np.argmax(np.abs(n), axis=1)
        side = 2 * axis + (n[np.arange(len(n)), axis] > 0)
        a, b = piece.face_adjacency.T
        links = piece.face_adjacency[side[a] == side[b]]
        for mask in _region_ids(piece, links, min_area):
            yield piece.submesh([mask], append=True, repair=False)


def _split_returns(part, used, min_area):
    """Bisect each large remainder along its principal variation in normal."""
    from trimesh.constants import tol
    from trimesh.graph import connected_components

    adj = part.face_adjacency
    free = adj[~used[adj].any(axis=1)]
    side = np.zeros(len(part.faces), dtype=np.int8)
    for group in connected_components(free):
        w = part.area_faces[group]
        if w.sum() < 2 * min_area:
            continue
        normals = part.face_normals[group]
        d = normals - np.average(normals, axis=0, weights=w)
        axis = np.linalg.eigh((d * w[:, None]).T @ d)[1][:, -1]
        # Keep coplanar triangles exactly on the cut together despite roundoff.
        positive = d @ axis > tol.zero
        if positive.any() and not positive.all():
            side[group] = np.where(positive, 1, -1)

    # Disconnect the halves before fitting. An island on one side of the
    # split must never be reclaimed by the other.
    a, b = free.T
    links = free[(side[a] != 0) & (side[a] == side[b])]
    for group in connected_components(links):
        if part.area_faces[group].sum() >= min_area:
            yield part.submesh([group], append=True, repair=False)


def _trim_pinches(patch, min_area):
    """Open a point contact between rim loops by keeping the largest fan."""
    from trimesh.graph import connected_components

    original = patch
    while True:
        counts = np.bincount(patch.edges_unique_inverse)
        if (counts > 2).any():
            return original
        rim = patch.edges_unique[counts == 1]
        branches = np.flatnonzero(np.bincount(rim.ravel()) > 2)
        if not len(branches):
            break
        # A cut may leave several edge-disjoint fans at the same vertex.
        # Recompute the rim after each cut, since adjacent fans may change.
        incident = np.flatnonzero((patch.faces == branches[0]).any(axis=1))
        fans = connected_components(patch.face_adjacency, nodes=incident)
        if len(fans) < 2:
            return original
        keep = np.ones(len(patch.faces), bool)
        keep[incident] = False
        keep[max(fans, key=lambda g: patch.area_faces[g].sum())] = True
        if patch.area_faces[keep].sum() < min_area:
            return original
        # Never reclaim the omitted fan as an island or lose a component.
        if len(connected_components(patch.face_adjacency, nodes=np.flatnonzero(keep))) != 1:
            return original
        patch = patch.submesh([keep], append=True, repair=False)
        if len(patch.vertices) < 6:
            return original
    if patch is not original:
        patch.metadata.update(area_before_pinch_trim=float(original.area),
                              pinch_faces_removed=len(original.faces) - len(patch.faces))
    return patch


def _crowns(part, angle, min_area, trim_spurs, local=False):
    if len(part.vertices) < 6 or len(part.faces) < 3:
        return []
    keep = _crown(part, angle, trim_spurs, local)
    adj = part.face_adjacency
    regions = _region_ids(part, adj[keep[adj].all(axis=1)], min_area, keep)
    return [g for g in regions if len(np.unique(part.faces[g])) >= 6]


def panel_regions(mesh, min_area, crease_deg=10., *, trim_spurs=True, split_returns=False,
                  trim_pinches=False):
    """Yield disjoint shallow panels at least `min_area` in area.

    Input is an oriented triangle mesh. Stop at sharp edges and at gradual
    returns turning further from a quadratic crown than `crease_deg`.
    By default remove single-triangle spurs along the resulting cut.
    With `split_returns`, split unused regions of at least twice the
    minimum area once by surface normal and try the same crown test on
    each connected piece. Already extracted panels stay intact.
    With `trim_pinches`, also open branching rims on these new pieces
    when the panel stays connected and large enough. Changed meshes
    record `area_before_pinch_trim` and `pinch_faces_removed` in metadata.
    """
    yield from _extract(mesh, min_area, crease_deg, trim_spurs, split_returns, trim_pinches=trim_pinches)


def panel_region_groups(mesh, min_area, crease_deg=10., *, trim_spurs=True):
    """Return (original panels, additional local panels) as two lists.

    The first list matches panel_regions in order. The second uses only
    unclaimed triangles, fitting a separate crown to each connected group
    facing one of the principal directions of its remaining component.
    These are candidate sheets. Check each fit against its RMS budget.
    """
    extras = []
    primary = list(_extract(mesh, min_area, crease_deg, trim_spurs, False, extras))
    return primary, extras


def _extract(mesh, min_area, crease_deg, trim_spurs, split_returns, extras=None, trim_pinches=False):
    sheets = _sheets(mesh, min_area, crease_deg)
    for part, groups, _ in _panels(sheets, min_area, crease_deg, trim_spurs):
        for g in groups:
            yield part.submesh([g], append=True, repair=False)
        if split_returns or extras is not None:
            # Include reclaimed islands, excluding undersized fragments.
            used = np.zeros(len(part.faces), dtype=bool)
            for g in groups:
                used[g] = True
        if extras is not None and part.area_faces[~used].sum() >= min_area:
            for chart in _charts(part, ~used, min_area):
                for g in _crowns(chart, np.radians(crease_deg), min_area, trim_spurs, local=True):
                    extras.append(chart.submesh([g], append=True, repair=False))
        if split_returns:
            for half in _split_returns(part, used, min_area):
                for g in _crowns(half, np.radians(crease_deg), min_area, trim_spurs):
                    patch = half.submesh([g], append=True, repair=False)
                    yield _trim_pinches(patch, min_area) if trim_pinches else patch


def _sheets(mesh, min_area, crease_deg):
    from .exterior import _weld

    if not np.isfinite(min_area) or min_area <= 0 or not 0 < crease_deg < 90:
        raise ValueError("expected a positive minimum area and crease angle between 0 and 90 degrees")
    if mesh.is_empty:
        return
    m = _weld(mesh.copy())
    source = np.flatnonzero(m.area_faces > 0)
    m.update_faces(source)
    angle = np.radians(crease_deg)
    links = m.face_adjacency[m.face_adjacency_angles < angle]
    return m, source, links


def _panels(sheets, min_area, crease_deg, trim_spurs):
    if sheets is None:
        return
    m, source, links = sheets
    for ids in _region_ids(m, links, min_area):
        part = m.submesh([ids], append=True, repair=False)
        if len(part.vertices) < 6 or len(part.faces) < 3:
            continue
        yield part, _crowns(part, np.radians(crease_deg), min_area, trim_spurs), source[ids]


def _fill_remainders(sheets, fits, rejected, min_area, rms_tolerance, max_deviation):
    """Try whole sheets left between fitted regions without moving their rims."""
    from trimesh.graph import connected_component_labels

    if not fits:
        return
    m, source, links = sheets
    taken = np.concatenate([panel.face_attributes["source"] for panel, _, _ in fits])
    busy = np.zeros(len(m.vertices), bool)
    busy[m.faces[np.searchsorted(source, taken)]] = True
    free = ~busy[m.faces].any(axis=1)
    # A small island in this pass could be an already fitted panel.
    # Cut at every incident triangle, including welded texture copies.
    labels = connected_component_labels(links[free[links].all(axis=1)], len(free))
    area = np.bincount(labels, weights=m.area_faces * free)
    large = np.flatnonzero(area >= min_area)
    for i in large[np.argsort(-area[large], kind="stable")]:
        ids = np.flatnonzero(labels == i)
        # Two edge components may touch at a point. Reserve vertices
        # only when the larger component actually passes the checks.
        if busy[m.faces[ids]].any():
            continue
        panel = m.submesh([ids], append=True, repair=False)
        if len(panel.vertices) < 6:
            continue
        panel.face_attributes["source"] = source[ids]
        panel.metadata["remainder"] = True
        try:
            fit = _fit_region(panel, rms_tolerance, range(6, 11), max_deviation)
        except ValueError as exc:
            rejected.append(dict(area=float(panel.area), centre=panel.centroid.tolist(), reason=str(exc)))
            continue
        busy[m.faces[ids]] = True
        fits.append(fit)


def _cones(mesh, min_area, angles, trim_spurs, level):
    """Propose local height fields on a sheet which turns through a fold.

    Each view covers faces whose normals lie in the cone around that view.
    Average normals over the incident faces to suppress tessellation noise,
    leaving all original points and triangle indices intact. Orient the
    view sphere in the principal frame so rotating the part rotates the
    views (assuming distinct principal moments).
    """
    import trimesh

    incidence = mesh.faces_sparse.astype(float).tocsr()

    def unit(v):
        length = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(length > 0, length, 1.)

    normals = unit(incidence.T @ unit(incidence @ mesh.triangles_cross))
    area = mesh.area_faces
    _, frame = _frame(mesh)
    # At subdivision 2 there are 162 views, about one per 10-degree
    # spherical cap. The next subdivision halves the angular spacing.
    views = trimesh.creation.icosphere(subdivisions=level).vertices @ frame
    limits = np.cos(np.radians(angles))
    scores = np.empty((len(limits), len(views)))
    for j, view in enumerate(views):
        dot = normals @ view
        scores[:, j] = [area[dot > threshold].sum() for threshold in limits]

    adj = mesh.face_adjacency
    # Equal-area windows on a cylindrical band can swap order with a rigid
    # transform. Retain ties within the roundoff of summing the face areas.
    roundoff = np.finfo(float).eps * len(area) * area.sum()
    seen = set()
    for threshold, score in zip(limits, scores):
        picked = []
        for j in np.argsort(-score):
            if score[j] < min_area:
                break
            # Keep the largest view in each angular neighbourhood.
            if any(score[k] - score[j] > roundoff and views[j] @ views[k] > threshold for k in picked):
                continue
            picked.append(j)
            keep = normals @ views[j] > threshold
            signature = np.packbits(keep).tobytes()
            if signature in seen:
                continue
            seen.add(signature)
            if trim_spurs:
                keep = _trim_spurs(keep, adj)
            yield from _region_ids(mesh, adj[keep[adj].all(axis=1)], min_area, keep)


def _selection(mesh, groups):
    """Maximum total source area with no vertex shared by two proposals."""
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp

    # Build this conflict graph once. A failed fit only deactivates a
    # column, even if many subsequent choices also need a second try.
    vertices = [np.flatnonzero(np.bincount(mesh.faces[g].ravel())) for g in groups]
    indptr = np.cumsum([0] + list(map(len, vertices)))
    used = sparse.csc_matrix((np.ones(indptr[-1]), np.concatenate(vertices), indptr),
                             shape=(len(mesh.vertices), len(groups)))
    i, j = sparse.triu(used.T @ used, k=1).nonzero()
    conflicts = sparse.csr_matrix((np.ones(2*len(i)), (np.tile(np.arange(len(i)), 2), np.r_[i, j])),
                                  shape=(len(i), len(groups)))
    areas = np.array([mesh.area_faces[g].sum() for g in groups])

    def choose(active):
        if not (active[i] & active[j]).any():
            return np.flatnonzero(active)
        opt = milp(-areas, integrality=1, bounds=Bounds(0, active), constraints=LinearConstraint(conflicts, ub=1))
        if not opt.success:
            raise RuntimeError(f"could not select disjoint panel regions: {opt.message}")
        return np.flatnonzero(opt.x > .5)

    return choose


def _regular_trim(face, reference_turns=None):
    from . import classa

    # Check every density, without computing dimensional curvature
    # statistics for rejected trims. Thin cuts need usable sections.
    grids = (12, 36, 72)
    if reference_turns is not None:
        # Insert a midpoint between each pair of stations. Sampling
        # exactly twice as many points would shift the original lines.
        grids += (2 * (grids[-1] - 1) + 1,)
    for grid in grids:
        metrics = classa._comb_metrics(face, grid, [face])
        if not metrics or metrics[0]["wiggle"] or metrics[0]["singular"]:
            return False
        if reference_turns is not None and grid >= 72 and metrics[0]["extrema"] > reference_turns:
            return False
        if grid >= 36 and not all(metrics[0]["combSections"].values()):
            return False
    return True


def _refine_region(panel, surface, face):
    from . import classa, surfacing

    reference_turns = classa._comb_metrics(face, 72, [face])[0]["extrema"]
    for candidate in surfacing.scattered_refinements(panel.vertices, surface):
        try:
            trim = surfacing.trim_panel(candidate, panel.faces)
        except ValueError:
            continue
        if _regular_trim(trim, reference_turns):
            return panel, candidate, trim
    return panel, surface, face


def _fit_region(panel, rms_tolerance, poles, max_deviation):
    from . import surfacing

    for n in poles:
        try:
            s = surfacing.fit_scattered_panel(panel.vertices, rms_tolerance, (n, n), max_deviation=max_deviation)
        except ValueError:
            continue
        # A fold or pinched boundary is independent of the pole count.
        face = surfacing.trim_panel(s, panel.faces)
        if _regular_trim(face):
            return panel, s, face
    raise ValueError("no regular face met both the RMS and curvature checks")


def fit_panel_regions(mesh, min_area, rms_tolerance, *, crease_deg=10., trim_spurs=True,
                      angles=(10, 15, 20, 25, 30), max_deviation=None, fill=False, refine=False):
    """Fit disjoint open quintic faces, including local regions of folded panels.

    Return a list of (triangle mesh, Surface, trimmed face) and rejection
    records. Areas use squared input units. Preserve the original 10 × 10
    fit when the crown gives one continuous panel. Where that fails or
    leaves separate islands, also search local cones of the given half-angles
    in degrees. Try a single quintic span first there, adding spans up to the
    same 10 × 10 pole budget. Select disjoint vertices within each smooth
    component. Each mesh's face_attributes["source"] holds the input triangle
    indices, including when the input had texture seams or degenerate faces.
    Grades apply to individual faces only. An optional max_deviation
    bounds the fit at each input vertex of every accepted patch.
    With fill=True, try the remaining whole smooth sheets without
    sharing vertices or modifying any of the earlier fits.
    With refine=True, try to reduce peak vertex errors on the final
    cuts. This can increase curvature variation. Keep the original
    support if no closer fit passes all the trim and curvature checks.
    """
    from .surfacing import _check_peak

    _check_peak(max_deviation)
    if not np.isfinite(rms_tolerance) or rms_tolerance <= 0:
        raise ValueError("expected a positive RMS tolerance")
    if any(not 0 < a < 90 for a in angles):
        raise ValueError("expected cone angles between 0 and 90 degrees")
    result, rejected = [], []
    sheets = _sheets(mesh, min_area, crease_deg)
    for part, base, source in _panels(sheets, min_area, crease_deg, trim_spurs):
        def attempt(ids, poles):
            panel = part.submesh([ids], append=True, repair=False)
            panel.face_attributes["source"] = source[ids]
            try:
                return _fit_region(panel, rms_tolerance, poles, max_deviation)
            except ValueError as exc:
                rejected.append(dict(area=float(panel.area), centre=panel.centroid.tolist(), reason=str(exc)))
                return None

        if len(base) == 1:
            fit = attempt(base[0], (10,))
            if fit is not None:
                result.append(fit)
                continue
            base = []
        groups = {g.tobytes(): g for g in base}
        for level in (2, 3):
            for g in _cones(part, min_area, angles, trim_spurs, level):
                groups[g.tobytes()] = g
        if not groups:
            continue
        candidates = list(groups.values())
        choose = _selection(part, candidates)
        active = np.ones(len(candidates), bool)
        # Only fit proposals selected by the area objective. If any fail,
        # discard those and solve again, keeping verified alternatives.
        valid = {}
        while active.any():
            selected = choose(active)
            for i in selected:
                if i not in valid:
                    fit = attempt(candidates[i], (10,) if i < len(base) else range(6, 11))
                    if fit is None:
                        active[i] = False
                    else:
                        valid[i] = fit
            if active[selected].all():
                result.extend(valid[i] for i in selected)
                break
    if fill:
        _fill_remainders(sheets, result, rejected, min_area, rms_tolerance, max_deviation)
    if refine:
        result = [_refine_region(*fit) for fit in result]
    return result, rejected


def fit_trimmed_panel(mesh, rms_tolerance, poles=(10, 10), *, max_deviation=None):
    """Return a quintic support and its Class A trimmed face.

    If the trimmed comb ripples, try one fewer pole in both directions
    until one direction reaches a single quintic span. Keep the vertices,
    trim triangles and both vertex error limits fixed. A change of knot
    spacing can remove a ripple even if an intermediate net fails.
    """
    from . import surfacing as S, turned

    surface = S.fit_scattered_panel(mesh.vertices, rms_tolerance, poles, max_deviation=max_deviation)
    face = S.trim_panel(surface, mesh.faces)
    report = turned.grade(face, "A")
    if report["pass"]:
        return surface, face
    if any(f["metric"] == "wiggle" for f in report["failures"]):
        nu, nv = poles
        for i in range(1, min(nu, nv) - 5):
            try:
                candidate = S.fit_scattered_panel(mesh.vertices, rms_tolerance, (nu-i, nv-i),
                                                  max_deviation=max_deviation)
                trim = S.trim_panel(candidate, mesh.faces)
            except ValueError:
                continue
            if turned.grade(trim, "A")["pass"]:
                return candidate, trim
    raise ValueError(f"trimmed panel failed Class A: {report['failures']}")
