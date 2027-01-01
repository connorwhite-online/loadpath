"""Extract shallow triangle sheets for fit_scattered_panel and trim_panel.

A narrow return can turn through a whole right angle in sub-crease steps.
Use the normal of the area-weighted quadratic crown (the zero-jerk limit)
to separate these returns from the visible panel. Checked on a perforated
sheet, a half-cylinder and PlayCanvas Carrera bodywork. Cross-component
selection is checked on sheets touching at a point or a welded crease.
Blocked cone scores are checked against individual views at threshold
ties and against the ordered proposals on the Carrera sheets.
Sharing scores between resolutions was checked on a folded sheet
and the complete disjoint Carrera search.
The area bound for keeping staged fits is checked against exhaustive
choices on overlapping strips and the disjoint Carrera STEP export.
Fixed-cut fairing with bisection, trisection and pole redistribution
is checked on cosine, off-centre polynomial, perforated and double
crowns and the disjoint Carrera trims. Facet-guided splitting is
checked on tapered crowns and against the reopened Carrera rear glass.
A slope retry without adding knots is checked on a curved strip
and a dense Carrera trim after STEP readback. For fewer vertices
than poles, balancing fit and jerk gradients is checked on sparse
strips and a disjoint Carrera trim. A symmetric midpoint retry
on a single span is checked on a crown and a reopened Carrera trim.
Retrying in the original single span with vertex and edge reflection
gradients is checked on tapered sheets and a reopened Carrera trim.
Normal-section gradients on sparse graphs are checked against direct
section measurements and a reopened Carrera strip.
Reflection gradients on dense grids are checked against surface
derivatives, a tapered crown and reopened Carrera trims, including
fits at the vertex RMS limit. A final reflection step on grids
with fewer samples than poles balances each transverse knot span
separately. This is checked on a sparse crown and
a reopened Carrera paint trim. The slope-weighted stripe retry is
checked on the same grid against reopened Carrera trims. Separate
curvature-rate components are checked against moving normal sections
and the reopened disjoint Carrera panels. Graph objectives that skip
unused residuals are checked against the full calculation on curved
sheets and the disjoint Carrera trials. Retrying after a reflection
failure is checked on curved sheets and a reopened Carrera trim.
Bisecting the last step after a comb rejection is checked on tapered
sheets and against the reopened Carrera curvature combs.
Backtracking after a reflection peak moves to another vertex is
checked on curved strips and reopened Carrera trims, including
the case where a later direction fails the comb comparison.
Protecting the worst triangle in a stripe retry is checked on
tapered sheets and a reopened Carrera trim.
A stalled stripe step can exchange the worst vertex and facet with
near ties. Retrying with both sites is checked on a curved sheet
and the reopened Carrera windshield. Stripe descent after bisecting
the first principal axis is checked on curved sheets and against a
reopened Carrera trim in the knot-refined basis.
Adding midpoint reflection gradients after a multi-span stripe
rejection is checked on a tapered crown and a reopened Carrera trim.
Iso-curve gradients after two comb rejections are checked against
graph derivatives and the combs of reopened Carrera trims.
Section peaks in individual knot rectangles are checked on a tapered
sheet and at independent interior sites on reopened STEP sheets.
Blocked fairing gradients are checked against single-block reductions
on curved sheets and against a reopened Carrera paint panel.
Batched light energies, including compiled third-derivative steps,
are checked against separate lights on sloped graphs and the dense
Carrera retries. Batched reflection checks at trim vertices are
checked against individual light reports on crowned sheets and
the disjoint Carrera cuts. Shorter steps along the same direction
are checked on a tapered crown and
reopened Carrera trims. Batched section rates are checked against
separate directions at vertices and edge midpoints. The compiled
section terms and fused cubic projections are checked against
classa.local on skew charts, tapered crowns and all disjoint
Carrera fairing trials.
A crown with a ripple between rows checks the edge-midpoint screen.
Screening local errors before the combs reproduced the original
fits and STEP geometry on all 163 disjoint Carrera cuts.
Reusing face evaluators during fairing is checked against fresh
curvature reports on perforated sheets and the disjoint Carrera cuts.
Reusing paired basis rows within one layout is checked on a tapered
crown and against the original STEP export of all 163 Carrera cuts.
Reusing position fits for slope retries is checked on a two-span
crown and against fresh solves on the disjoint Carrera trims.
Facet angles computed directly from indexed vertices are checked
against NumPy on reversed sheets and the disjoint Carrera search.
Trying the last failed grid first is checked against fresh screens
on changing height nets and the six Carrera windows.
All distances are in source units.
"""
from functools import lru_cache

import numpy as np
from numba import njit

_REGION_POLES = range(6, 11)  # square nets in the initial search
_MAX_BRANCH_GROUPS = 256  # a branch consumes at most one stack frame per proposal
_STRIPE_ANGLES = np.linspace(0., 180., 32, endpoint=False)  # four samples per screening interval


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


def _sheets(mesh, min_area, crease_deg, used=None):
    from .exterior import _weld

    if not np.isfinite(min_area) or min_area <= 0 or not 0 < crease_deg < 90:
        raise ValueError("expected a positive minimum area and crease angle between 0 and 90 degrees")
    if mesh.is_empty:
        return
    m = _weld(mesh.copy())
    available = m.area_faces > 0
    if used is not None:
        # Texture and normal splits may duplicate vertices along an edge.
        # Apply the exclusion after welding, before connected components
        # and island reclamation can cross an already fitted patch.
        locked = np.zeros(len(m.vertices), bool)
        locked[m.faces[used]] = True
        available &= ~locked[m.faces].any(axis=1)
    source = np.flatnonzero(available)
    if not len(source):
        return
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


def _fill_remainders(sheets, fits, rejected, min_area, fit_cut):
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
        try:
            fit = fit_cut(panel, _REGION_POLES)
        except ValueError as exc:
            rejected.append(dict(area=float(panel.area), centre=panel.centroid.tolist(), reason=str(exc)))
            continue
        fit[0].metadata["remainder"] = True
        busy[m.faces[np.searchsorted(source, fit[0].face_attributes["source"])]] = True
        fits.append(fit)


@njit(cache=True)
def _cone_labels(offsets, neighbours, area, min_area, keep, trim_spurs):
    """_trim_spurs and _region_ids on a fixed adjacency, many different masks.

    The queue visits each face once per pass. Label components by the
    lowest face index and add areas in mesh order as in _region_ids.
    """
    n = len(keep)
    queue = np.empty(n, np.int64)
    if trim_spurs:
        # Propagate every new cut. A face with two neighbours excluded
        # leaves the mask, whether the two cuts arrive together or apart.
        cut = np.zeros(n, np.int8)
        end = 0
        for i in range(n):
            if not keep[i]:
                queue[end] = i
                end += 1
        cursor = 0
        while cursor < end:
            i = queue[cursor]
            cursor += 1
            for j in neighbours[offsets[i]:offsets[i + 1]]:
                if keep[j]:
                    cut[j] += 1
                    if cut[j] == 2:
                        keep[j] = False
                        queue[end] = j
                        end += 1

    labels = np.full(n, -1, np.int64)
    for islands in (False, True):
        # First find the large kept components. Then test the connected
        # remainder for small islands enclosed by just one component.
        owner = np.full(n, -1, np.int64)
        for k in range(n):
            if labels[k] != -1 or (not islands and not keep[k]):
                continue
            labels[k] = k
            queue[0] = k
            end = 1
            cursor = 0
            while cursor < end:
                i = queue[cursor]
                cursor += 1
                if islands and offsets[i + 1] - offsets[i] != 3:
                    owner[k] = -2   # exposed rim
                for j in neighbours[offsets[i]:offsets[i + 1]]:
                    if labels[j] == -1 and (islands or keep[j]):
                        labels[j] = k
                        queue[end] = j
                        end += 1
                    elif islands and keep[j]:
                        if owner[k] == -1:
                            owner[k] = labels[j]
                        elif owner[k] != labels[j]:
                            owner[k] = -2
        totals = np.zeros(n)
        for i in range(n):
            if labels[i] >= 0 and keep[i] != islands:
                totals[labels[i]] += area[i]
        if not islands:
            for i in range(n):
                if keep[i] and totals[labels[i]] < min_area:
                    keep[i] = False
                    labels[i] = -1
        else:
            for i in range(n):
                if not keep[i]:
                    k = labels[i]
                    labels[i] = owner[k] if totals[k] < min_area and owner[k] >= 0 else -1
    return labels


def _cone_adjacency(adjacency, count):
    # Build the undirected adjacency once for all masks. Preserve each
    # edge separately even if duplicate faces share multiple sides.
    a, b = adjacency.T
    source = np.r_[a, b]
    offsets = np.cumsum(np.r_[0, np.bincount(source, minlength=count)])
    neighbours = np.r_[b, a][np.argsort(source, kind="stable")]
    return offsets, neighbours


@lru_cache(maxsize=2)
def _cone_directions(level):
    """Only the two unit spheres are shared. Each sheet has its own frame."""
    import trimesh

    directions = np.array(trimesh.creation.icosphere(subdivisions=level).vertices)
    directions.flags.writeable = False
    return directions


def _cone_scores(normals, area, views, limits):
    """Sum face areas in mesh order, including for nearly tied views."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    scores = np.zeros((len(limits), len(views)))
    widest = limits.min()
    block = max(1, _BASIS_CACHE_MAX_ENTRY // (len(normals) * normals.itemsize))
    for start in range(0, len(views), block):
        # Keep one column per product. A wide matrix multiply can round
        # across a cone boundary and disagree with the selected view.
        dots = (normals @ views[start:start+block, :, None])[..., 0]
        empty = dots.max(axis=1) <= widest
        for i in np.flatnonzero(~empty):
            scores[:, start+i] = [area[dots[i] > threshold].sum() for threshold in limits]
        del dots
    return scores


def _cone_sweeps(normals, area, frame, limits):
    """Score each distinct view once, then restore both original sphere orders."""
    coarse, fine = (_cone_directions(level) @ frame for level in (2, 3))
    # Subdivision can renormalize an inherited vertex by one ulp.
    # Only equal directions in this sheet's frame share a projection.
    views, index = np.unique(np.vstack((coarse, fine)), axis=0, return_inverse=True)
    scores = _cone_scores(normals, area, views, limits)
    index = index.ravel()
    return (coarse, scores[:, index[:len(coarse)]]), (fine, scores[:, index[len(coarse):]])


def _cone_candidates(mesh, min_area, angles, trim_spurs):
    """Propose local height fields on a sheet which turns through a fold.

    Each view covers faces whose normals lie in the cone around that view.
    Average normals over the incident faces to suppress tessellation noise,
    leaving all original points and triangle indices intact. Orient the
    view sphere in the principal frame so rotating the part rotates the
    views (assuming distinct principal moments).
    """
    incidence = mesh.faces_sparse.astype(float).tocsr()

    def unit(v):
        length = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(length > 0, length, 1.)

    normals = unit(incidence.T @ unit(incidence @ mesh.triangles_cross))
    area = np.asarray(mesh.area_faces)
    _, frame = _frame(mesh)
    # At subdivision 2 there are 162 views, about one per 10-degree
    # spherical cap. The next subdivision halves the angular spacing.
    limits = np.cos(np.radians(angles))
    if not len(limits):
        return

    offsets, neighbours = _cone_adjacency(mesh.face_adjacency, len(area))
    ids = np.arange(len(area))
    # Equal-area windows on a cylindrical band can swap order with a rigid
    # transform. Retain ties within the roundoff of summing the face areas.
    roundoff = np.finfo(float).eps * len(area) * area.sum()
    seen = set()
    # A repeated mask gives the same components. Neighbourhoods and
    # ties still belong to each resolution and cone angle separately.
    for views, scores in _cone_sweeps(normals, area, frame, limits):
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
                labels = _cone_labels(offsets, neighbours, area, min_area, keep, trim_spurs)
                for root in np.flatnonzero(labels == ids):
                    yield np.flatnonzero(labels == root)


def _independent_sets(areas, i, j):
    """Re-use exact subproblems across successive rejected fits.

    Branch on a remaining window. Either discard it, or take it and
    exclude its neighbours. Dense overlaps prune most of the tree.
    Keep the general MILP path for ties and graphs with many states.
    """
    adjacent = [0] * len(areas)
    for u, v in zip(i.tolist(), j.tolist()):
        adjacent[u] |= 1 << v
        adjacent[v] |= 1 << u
    # Keep integer weights exact when bounding the final area comparison.
    memo = {0: (0, 0)}

    def solve(mask):
        if mask in memo:
            return memo[mask]
        # Bound cache growth even on adversarial conflict graphs.
        if len(memo) >= 65536:
            return None
        k = mask.bit_length() - 1
        rest = mask ^ (1 << k)
        take = solve(rest & ~adjacent[k])
        if take is None:
            return None
        score = take[0] + areas[k]
        selected = take[1] | (1 << k) if take[1] is not None else None
        if adjacent[k] & rest:
            skip = solve(rest)
            if skip is None:
                return None
            if skip[0] > score:
                score, selected = skip
            elif skip[0] == score:
                selected = None
        memo[mask] = score, selected
        return memo[mask]

    return solve


def _conflicts(mesh, groups):
    """Pairs of proposals sharing at least one welded vertex."""
    from scipy import sparse

    vertices = [np.flatnonzero(np.bincount(mesh.faces[g].ravel())) for g in groups]
    indptr = np.cumsum([0] + list(map(len, vertices)))
    used = sparse.csc_matrix((np.ones(indptr[-1]), np.concatenate(vertices), indptr),
                             shape=(len(mesh.vertices), len(groups)))
    return sparse.triu(used.T @ used, k=1).nonzero()


def _selection(mesh, groups, *, pairs=None):
    """Maximum total source area with no vertex shared by two proposals."""
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp

    # Build this conflict graph once. A failed fit only deactivates a
    # column, even if many subsequent choices also need a second try.
    i, j = _conflicts(mesh, groups) if pairs is None else pairs
    areas = np.array([mesh.area_faces[g].sum() for g in groups])
    solve = _independent_sets(areas.tolist(), i, j) if len(groups) <= _MAX_BRANCH_GROUPS else None
    conflicts = None

    def choose(active):
        nonlocal conflicts
        if not (active[i] & active[j]).any():
            return np.flatnonzero(active)
        if solve is not None:
            result = solve(int.from_bytes(np.packbits(active, bitorder="little"), "little"))
            if result is not None and result[1] is not None:
                return np.array([k for k in range(len(areas)) if result[1] & (1 << k)], dtype=int)
        if conflicts is None:
            conflicts = sparse.csr_matrix((np.ones(2*len(i)), (np.tile(np.arange(len(i)), 2), np.r_[i, j])),
                                          shape=(len(i), len(groups)))
        opt = milp(-areas, integrality=1, bounds=Bounds(0, active), constraints=LinearConstraint(conflicts, ub=1))
        if not opt.success:
            raise RuntimeError(f"could not select disjoint panel regions: {opt.message}")
        return np.flatnonzero(opt.x > .5)

    return choose


@njit(cache=True, boundscheck=True)
def _facet_terms(vertices, faces, du, dv, reverse):
    """Form the two normals and their cross length without gathering triangles."""
    def edge(a, b):
        return b[0] - a[0], b[1] - a[1], b[2] - a[2]

    def cross(a, b):
        return a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]

    normal, source = np.empty((2, len(faces), 3))
    sine = np.empty(len(faces))
    for i in range(len(faces)):
        ia, ib, ic = faces[i]
        a, b, c = vertices[ia], vertices[ib], vertices[ic]
        x, y, z = cross(du[i], dv[i])
        if reverse:
            x, y, z = -x, -y, -z
        normal[i, 0], normal[i, 1], normal[i, 2] = x, y, z
        source[i, 0], source[i, 1], source[i, 2] = cross(edge(a, b), edge(a, c))
        x, y, z = cross(normal[i], source[i])
        sine[i] = np.sqrt(x*x + y*y + z*z)
        if not np.isfinite(sine[i]):
            return None
    return normal, source, sine


def _normal_error(panel, uv, derivatives):
    """Angle in degrees between source facets and spline normals at their centres.

    The UV winding fixes the sign for the entire graph, independently of
    STEP face orientation. An individual backward normal is still an error.
    """
    faces = np.asarray(panel.faces)
    a, b, c = uv[faces[0]]
    x, y = b - a, c - a
    reverse = x[0]*y[1] < x[1]*y[0]
    du, dv = derivatives[1, 0], derivatives[0, 1]
    # Derive facet normals from positions. A mesh can carry stale or
    # artist-supplied normals that disagree with its actual winding.
    terms = None
    if (hasattr(_facet_terms, "py_func") and np.geterr()["under"] == "ignore"
            and set(np.geterr().values()) <= {"warn", "ignore"}
            and faces.dtype == np.intp and du.shape == dv.shape == faces.shape
            and du.dtype == dv.dtype == panel.vertices.dtype == np.float64):
        terms = _facet_terms(np.asarray(panel.vertices), faces, du, dv, reverse)
    if terms is None:
        normal = np.cross(du, dv)
        if reverse:
            normal *= -1
        a, b, c = panel.triangles.transpose(1, 0, 2)
        source = np.cross(b - a, c - a)
        sine = np.linalg.norm(np.cross(normal, source), axis=1)
    else:
        normal, source, sine = terms
    # Keep NumPy's dot reduction and angle rounding at the cutoff.
    cosine = np.einsum("ij,ij->i", normal, source)
    # hypot(inf, nan) is positive even though the angle is undefined.
    # Check the arctan2 inputs directly before applying a normal limit.
    if not (np.isfinite(sine) & np.isfinite(cosine) & ((sine > 0) | (cosine != 0))).all():
        raise ValueError("undefined panel normal")
    return np.degrees(np.arctan2(sine, cosine))


def _centre_angles(panel, surface, face):
    from . import classa

    uv = surface.sample_uv
    d = classa._face_eval(face).derivs(uv[panel.faces].mean(axis=1), order=1)
    return _normal_error(panel, uv, d)


_COMB_GRIDS = (12, 36, 72)
# Insert a midpoint between each pair of stations. Sampling exactly
# twice as many points would shift the original lines.
_MIDPOINT_GRID = 2 * (_COMB_GRIDS[-1] - 1) + 1


def _regular_trim(face, reference_turns=None, *, nested_comb=False, loops=None, evaluator=None,
                  bracket_turns=False):
    from . import classa

    # Check every density, without computing dimensional curvature
    # statistics for rejected trims. Thin cuts need usable sections.
    grids = _COMB_GRIDS
    if nested_comb or reference_turns is not None:
        grids += (_MIDPOINT_GRID,)
    panel = classa._CombFace(face, evaluator=evaluator)
    # A shorter step often fails at the same density. Remember only
    # which grid to try first. Every passing trial still needs all grids
    # on the new face, with bracketing tied to density, not order.
    first = getattr(evaluator, "_failed_comb_grid", None)
    order = (first,) + tuple(g for g in grids if g != first) if first in grids else grids
    for grid in order:
        # Use the tightest sampling interval for the extra reversal
        # check. Coarse brackets can span unrelated curvature features.
        metrics = classa._comb_metrics(face, grid, [panel], panel_loops=loops,
                                      bracket_turns=bracket_turns and grid == grids[-1])
        if (not metrics or metrics[0]["wiggle"] or metrics[0]["singular"]
                or (reference_turns is not None and grid >= 72 and metrics[0]["extrema"] > reference_turns)
                or (grid >= 36 and not all(metrics[0]["combSections"].values()))):
            if evaluator is not None:
                evaluator._failed_comb_grid = grid
            return False
    if evaluator is not None:
        evaluator._failed_comb_grid = None
    return True


def _refine_region(panel, surface, face, max_normal_deg=None):
    from . import classa, surfacing

    reference_turns = classa._comb_metrics(face, 72, [face])[0]["extrema"]
    for candidate in surfacing.scattered_refinements(panel.vertices, surface):
        try:
            trim, loops = surfacing._trim_panel_with_loops(candidate, panel.faces)
        except ValueError:
            continue
        if max_normal_deg is not None and _centre_angles(panel, candidate, trim).max() > max_normal_deg:
            continue
        if _regular_trim(trim, reference_turns, loops=loops):
            return panel, candidate, trim
    return panel, surface, face


def _fairer_trim(face, candidate, reference=None):
    """Compare the same trimmed graph at the same physical scale.

    Reuse the original face's size and combs across trials on this cut.
    Each trial gets its own evaluator and trim classifier. Reclassify
    every grid, including the repeat at the candidate's own size.
    """
    from . import classa

    if reference is None:
        reference = {}
    if "panel" not in reference:
        reference["panel"] = classa._CombFace(face)
    if "size" not in reference:
        reference["size"] = classa.part_size(reference["panel"])
    size = reference["size"]
    trial = classa._CombFace(candidate)
    for grid in (72, 143):
        if grid not in reference:
            reference[grid] = classa._comb_metrics(face, grid, [reference["panel"]], size)
        old = reference[grid]
        new = classa._comb_metrics(candidate, grid, [trial], size)
        if not old or not new:
            return False
        a, b = old[0], new[0]
        if not (b["cvEnergy"] < a["cvEnergy"] and b["rate"] < a["rate"]
                and b["extrema"] <= a["extrema"] and b["inflections"] <= a["inflections"]):
            return False
    # Reselection compares grid-72 energy at each trim's own size.
    # The mean squared rate gets multiplied by size**4, so a smaller
    # candidate already passed. For a larger one repeat at its own scale.
    own = classa.part_size(trial)
    if own <= size:
        return True
    measured = classa._comb_metrics(candidate, 72, [trial], own)
    return bool(measured) and measured[0]["cvEnergy"] <= reference[72][0]["cvEnergy"]


def _section_variation(face, uv):
    """Mean squared normal-section curvature rate over directions at each site.

    The rate at a fixed point is cubic in the unit tangent, so its square
    has only harmonics 0, 2, 4 and 6. Four equally spaced directions over
    a half turn integrate it exactly, including the mixed derivatives
    missed by inspecting the U and V combs alone.
    """
    from . import classa

    return _section_rates(classa._face_eval(face).derivs(uv, order=3))


@njit(cache=True, error_model="numpy")
def _section_terms(su, sv, suu, suv, svv):
    """First and last terms of classa.local's k3 on four sections per site.

    Keep the reciprocal frame for skew charts and the projection of each
    tangent into the plane. Only k3 is needed, so omit the TT curvature.
    """
    def dot(a, b):
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

    def cross(a, b):
        return a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]

    def unit(a):
        length = max(np.sqrt(dot(a, a)), 1e-300)
        return a[0]/length, a[1]/length, a[2]/length

    normal = np.empty((len(su), 3))
    x, y, first, last = np.empty((4, 4, len(su)))
    hdd, htd = np.empty(3), np.empty(3)
    for i in range(len(su)):
        area = cross(su[i], sv[i])
        n = unit(area)
        normal[i, 0], normal[i, 1], normal[i, 2] = n
        g = max(dot(area, area), 1e-300)
        r = area[0]/g, area[1]/g, area[2]/g
        du, dv = cross(sv[i], r), cross(r, su[i])
        u = unit(su[i])
        v = cross(n, u)
        plus = u[0]+v[0], u[1]+v[1], u[2]+v[2]
        minus = v[0]-u[0], v[1]-u[1], v[2]-u[2]
        for j, t in enumerate((u, plus, v, minus)):
            s = dot(t, n)
            T = unit((t[0]-s*n[0], t[1]-s*n[1], t[2]-s*n[2]))
            d = cross(n, T)
            p, q = dot(du, T), dot(dv, T)
            a, b = dot(du, d), dot(dv, d)
            x[j, i], y[j, i] = a, b
            for k in range(3):
                hdd[k] = suu[i, k]*(a*a) + suv[i, k]*(a*b + b*a) + svv[i, k]*(b*b)
                htd[k] = suu[i, k]*(p*a) + suv[i, k]*(p*b + q*a) + svv[i, k]*(q*b)
            first[j, i] = 3. * (-dot(hdd, T)) * dot(htd, n)
            last[j, i] = 3. * dot(hdd, n) * dot(hdd, d)
    return normal, x, y, first, last


@njit(cache=True)
def _finish_section_rates(third, n, x, y, x3, y3, rates, last, out):
    """Complete the signed rates in the first-term buffer and average their squares."""
    uuu, uuv, uvv, vvv = third
    for i in range(len(n)):
        total = 0.
        for j in range(4):
            u, v = x[j, i], y[j, i]
            # Match _dot(_T3(...), n) in XYZ order without materializing
            # the four scaled vector fields for every section.
            cubic = -0.
            for k in range(3):
                cubic += (uuu[i, k]*x3[j, i] + 3*uuv[i, k]*(u*u*v)
                          + 3*uvv[i, k]*(u*v*v) + vvv[i, k]*y3[j, i]) * n[i, k]
            rate = rates[j, i] + cubic - last[j, i]
            rates[j, i] = rate
            total += rate * rate
        out[i] = total / 4


def _section_rates(d):
    from . import classa, surfacing

    # Share the reciprocal frame without changing the four projections
    # or their reduction order. Budget the input and normalized tangents,
    # cross direction, second derivative, four parameters and four rates.
    out = np.empty(len(d[1, 0]))
    block = surfacing._probe_block_size(4 * (4*3 + 4 + 4) * out.itemsize)
    compiled = (hasattr(_section_terms, "py_func") and np.geterr()["under"] == "ignore"
                and set(np.geterr().values()) <= {"warn", "ignore"}
                and all(a.shape == (len(out), 3) and a.dtype == np.float64 and a.flags.c_contiguous
                        for a in d.values()))
    for sl in surfacing._probe_blocks(len(out), block):
        D = {k: a[sl] for k, a in d.items()}
        if compiled:
            n, x, y, first, last = _section_terms(D[1, 0], D[0, 1], D[2, 0], D[1, 1], D[0, 2])
            # Keep the NumPy cubes from _T3. Compiled integer powers can
            # round differently, enough to change a near-tie in fairing.
            third = D[3, 0], D[2, 1], D[1, 2], D[0, 3]
            _finish_section_rates(third, n, x, y, x**3, y**3, first, last, out[sl])
            if np.isfinite(out[sl]).all():
                continue
        n = classa._unit(np.cross(D[1, 0], D[0, 1]))
        u = classa._unit(D[1, 0])
        v = np.cross(n, u)
        directions = np.stack((u, u + v, v, v - u))
        k3 = classa.local(D, n, directions)["k3"]
        out[sl] = np.mean(k3**2, axis=0)
    return out


def _front_reflections(evaluator, uv, view):
    """Do all sampled mirror rays stay in the viewer's hemisphere?"""
    d = evaluator.derivs(uv, order=1)
    normals = np.cross(d[1, 0], d[0, 1])
    # The mirror doubles the angle. Compare cos and sin directly so
    # a grazing ray fails even without normalizing either vector.
    return np.all(np.abs(normals @ view) > np.linalg.norm(np.cross(normals, view), axis=1))


def _preserves_stripes(panel, uv, axes, face, trial, *, bisect=False, moved_peaks=None, rms_only=None):
    """Compare reflection variation along the principal axes and both diagonals.

    Integrate the vertex samples over source triangles. Keep triangle
    centres and interior light sweeps separate for independent checks.
    Report moved peaks only when every RMS passes. Report RMS failures
    separately only when every peak passes. Neither is an acceptance.
    """
    from . import classa, fairfit, stripefield

    area = np.bincount(panel.faces.ravel(), np.repeat(panel.area_faces / 3, 3), minlength=len(uv))
    # A new knot in each direction can improve both diagonals yet
    # increase the peak between a diagonal and an axis on a tapered trim.
    angles = np.arange(0., 180., 22.5 if bisect else 45.)
    field = stripefield.Field(view=axes[2], right=axes[0], angles=angles)

    def measure(f):
        d = classa._face_eval(f).derivs(uv, order=3)
        jets = np.stack([d[k] for k in fairfit._DERIVS], axis=1)
        tensor, _, frame = fairfit._Exact.tensor(jets, frame=True)
        sites = uv if moved_peaks is not None else None
        return field._inspect(tensor, frame, area=area, centres=sites)

    peaks, increases = [], []
    for angle, a, b in zip(angles, measure(face), measure(trial), strict=True):
        if not (a["excludedArea"] == b["excludedArea"] == 0):
            return False
        if not b["fieldRms"] <= a["fieldRms"]:
            if rms_only is None or not (np.isfinite(a["fieldRms"]) and np.isfinite(b["fieldRms"])):
                return False
            increases.append(angle)
        if not b["fieldPeak"] <= a["fieldPeak"]:
            if moved_peaks is None or a["fieldPeakUV"] == b["fieldPeakUV"]:
                return False
            peaks.append(angle)
    if increases:
        if not peaks:
            rms_only.extend(increases)
        return False
    if peaks:
        moved_peaks.extend(peaks)
        return False
    return True


def _quintic_rows(nu, nv, q, du, dv, scale=1.):
    """Dense height or partial derivative rows for an open quintic graph."""
    from . import surfacing as S

    U = S.basis(nu, 5, False, q[:, 0], du)
    V = S.basis(nv, 5, False, q[:, 1], dv)
    return S._panel_rows(U, V, scale)


def _facet_normals(panel, axes):
    # Derive normals from the triangles, as in _normal_error. Reversing
    # the winding flips both sides of each equation.
    a, b, c = panel.triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a) @ axes.T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals


def _slope_weights(panel, rms, angles, count):
    """Express area-weighted slope residuals in squared position units."""
    area = panel.area_faces / panel.area
    variance = area @ np.radians(angles)**2
    if not variance > 0:
        raise ValueError("no normal refit needed")
    return count * rms**2 / variance * area


def _normal_fit_poles(panel, target, rms, angles, *, retry_spans=0):
    """Refit graph heights using facet normals as well as vertex positions.

    In the principal frame the physical tangents are (1,0,hx) and
    (0,1,hy). Their dot products with the source unit normal should
    vanish. Compare these residuals to the original angular RMS (in
    radians), and distances to the original vertex RMS. Use the jerk
    weight of the position-only fit in the same basis. Trisection
    sums the two normalized mean errors. A guided retry halves
    both data terms. For one span, retain the equal weighting of
    the two means. For multiple spans, count one observation per
    vertex and one per facet, distributing the latter by area.
    """
    from . import surfacing as S

    centre, axes, _, _, sx, sy, penalty = target._scattered
    if penalty is None:
        raise ValueError("no normal refit needed")
    p, uv = panel.vertices, target.sample_uv
    count = len(panel.faces) if retry_spans > 1 else len(p)
    w = _slope_weights(panel, rms, angles, count)
    nu, nv = target.poles.shape[:2]
    A = penalty * S._energy(nu, nv, 5, 5, False, False, "jerk", sx, sy, dense=True)
    if retry_spans:
        # Equivalent to halving both data terms, including the RHS.
        A *= 2
    rhs = np.zeros(nu * nv)
    block = S._probe_block_size(nu * nv * p.itemsize)

    for sl in S._probe_blocks(len(p), block):
        R = _quintic_rows(nu, nv, uv[sl], 0, 0)
        A += R.T @ R
        rhs += R.T @ ((p[sl] - centre) @ axes[2])

    normals = _facet_normals(panel, axes)
    sites = uv[panel.faces].mean(axis=1)
    for sl in S._probe_blocks(len(sites), block):
        for i, span in enumerate((sx, sy)):
            G = _quintic_rows(nu, nv, sites[sl], 1-i, i)
            G *= normals[sl, 2:3] / span
            A += G.T @ (w[sl, None] * G)
            rhs -= G.T @ (w[sl] * normals[sl, i])
    try:
        heights = np.linalg.solve(A, rhs).reshape(nu, nv)
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular normal refit") from exc
    if not np.isfinite(heights).all():
        raise ValueError("nonfinite normal refit")
    delta = heights - (target.poles - centre) @ axes[2]
    return target.poles + delta[:, :, None] * axes[2]


def _graph_section_variation(jet):
    """Mean squared normal-section curvature rate on a physical height graph."""
    from . import fairfit

    # For a unit tangent (x,y) the rate is a*x³ + 3*b*x²*y + 3*c*x*y² + d*y³.
    # The angular means of x^6 and x^4*y^2 are 5/16 and 1/16, respectively.
    a, b, c, d = fairfit._graph_tensor(*fairfit._graph_factors(jet)).T
    return (5*(a*a + d*d) + 9*(b*b + c*c) + 6*(a*c + b*d)) / 16


def _graph_stripe_energy(jet):
    """Squared phase Hessian per light in the graph's principal view."""
    from . import fairfit, stripefield, surfacing

    # In graph coordinates the camera looks along the height axis.
    # Keep the phase normalization inside the complex-step derivative.
    field = stripefield.Field(angles=_STRIPE_ANGLES)
    t, n, e, f, B, _ = fairfit._graph_lighting(jet, *fairfit._graph_factors(jet))

    def dots(rays):
        # One column per matrix product preserves the individual dot
        # products. A single wide multiply can change the descent step.
        return tuple((a @ rays[..., None])[..., 0] for a in (n, e, f))

    # Third derivatives change only the curvature gradient t. With
    # real slopes and second derivatives the phase numerator is affine
    # in t. Keep NumPy's complex products for the other perturbations.
    evaluate = None
    if (len(t) > 1 and t.dtype in (np.float64, np.complex128)
            and field._packed_frame(len(t), n, e, f, t, B, dtype=t.dtype)
            and not jet[:, :5].imag.any()):
        evaluate = stripefield._graph_phase_kernel()
    eye = dots(field.view)
    real_eye = tuple(a.real for a in eye)
    view = None
    out = np.empty((len(t), len(field.across)), dtype=np.result_type(t, field.across))
    # Budget six projection columns and six phase columns per light
    # (value, two first and three second derivatives).
    block = surfacing._probe_block_size(12 * max(1, len(t)) * out.itemsize)
    for sl in surfacing._probe_blocks(len(field.across), block):
        axes = field.across[sl]
        strip = dots(axes)
        if evaluate is not None:
            m = np.empty((len(axes), len(t)), dtype=t.dtype)
            packed = np.empty((*m.shape, 3), dtype=t.dtype)
            evaluate(t, B.real, real_eye, tuple(a.real for a in strip), packed, m)
            if (np.all(m.real > np.finfo(float).eps) and np.isfinite(m).all()
                    and np.isfinite(packed).all()):
                out[:, sl] = stripefield._hessian_and_norm2(packed, m[..., None])[1].T
                continue
        # Replay singular and nonfinite blocks with NumPy diagnostics.
        if view is None:
            square = stripefield._shape_square(B.T)
            view = stripefield._projection(t.T, B.T, square, *eye)
            terms = stripefield._view_terms(view)
        across = stripefield._projection(t.T, B.T, square, *strip)
        _, h, m = stripefield._phase_components(view, across, terms)
        if not np.all(m.real > np.finfo(float).eps):
            raise ValueError("undefined reflected phase")
        # Keep the sites contiguous within each Hessian component,
        # as in the separate-light reduction.
        packed = np.stack(h, axis=1).swapaxes(1, 2)
        out[:, sl] = stripefield._hessian_and_norm2(packed, m[..., None])[1].T
        del strip, across, h, m, packed
    return out


def _graph_rate_squares(jet):
    """Squares of the four independent curvature-rate tensor components."""
    from . import fairfit

    return fairfit._graph_tensor(*fairfit._graph_factors(jet))**2


def _graph_comb_rates(jet):
    """Squared arc-length rates of normal curvature along the two graph axes."""
    x, y, xx, xy, yy, xxx, _, _, yyy = jet.T
    G = 1 + x*x + y*y

    def rate(p, q, a, c):
        # Along X, k = hxx / (E sqrt(G)) and ds/dx = sqrt(E).
        # Differentiate the surface normal too, including the transverse slope.
        E = 1 + p*p
        change = c - a * (2*p*a/E + (p*a + q*xy)/G)
        return change**2 / (E**3 * G)

    return np.column_stack((rate(x, y, xx, xxx), rate(y, x, yy, yyy)))


def _fair_blocks(count, row_bytes):
    """Keep the original reduction order whenever the whole matrix fits."""
    from . import surfacing as S

    if count * row_bytes <= S._BASIS_CACHE_MAX_ENTRY:
        yield slice(0, count)
    else:
        yield from S._probe_blocks(count, S._probe_block_size(row_bytes))


def _field_gradients(energy, jet, weights, rows, count, *, sites=None):
    """Gradients of the sum and peak of each column of a graph energy."""
    from . import fairfit, highlight

    peak = energy(jet).argmax(axis=0)
    total = np.zeros((len(peak), count))
    worst = np.zeros_like(total)
    # A light can peak in any block. Pick its first maximizer globally,
    # then use only that site's partials while summing over every site.
    row_bytes = max(count, len(peak) * len(fairfit._DERIVS)) * jet.itemsize
    blocks = _fair_blocks(len(jet), row_bytes) if sites is not None else [slice(0, len(jet))]
    for sl in blocks:
        partials = highlight._partials(energy, jet[sl])
        lights = np.flatnonzero((peak >= sl.start) & (peak < sl.stop))
        local = peak[lights] - sl.start
        for i, k in enumerate(fairfit._DERIVS):
            D = rows(sites[sl], *k) if sites is not None else rows(*k)
            total += (weights[sl, None] * partials[:, :, i]).T @ D
            worst[lights] += partials[local, lights, i, None] * D[local]
    return total, worst


def _stripe_gradients(jet, weights, rows, count, *, sites=None):
    """Gradients of the integrated and worst sampled energy for each light."""
    return _field_gradients(_graph_stripe_energy, jet, weights, rows, count, sites=sites)


def _cell_section_gradients(surface, sites, jet, rows):
    """Gradients of the worst sampled section energy in each occupied knot rectangle."""
    from . import fairfit, highlight

    cells = np.column_stack([np.searchsorted(surface.breaks(axis)[1:-1], q, side="right")
                             for axis, q in zip(("u", "v"), sites.T)])
    order = np.argsort(-_graph_section_variation(jet), kind="stable")
    _, first = np.unique(cells[order], axis=0, return_index=True)
    # The whole-trim maximum already has its own objective.
    active = order[first[first != 0]]
    if not len(active):
        return np.empty((0, surface.poles.size // 3))
    partials = highlight._partials(lambda j: _graph_section_variation(j)[:, None], jet[active])
    return sum(partials[:, :, i] * rows(sites[active], *k) for i, k in enumerate(fairfit._DERIVS))


def _balanced_trim_poles(panel, surface, target, angles, *, sections=False, stripes=False,
                         component_retry=False, retry_facet=None, retry_peaks=None, retry_edges=None,
                         defer_comb=None):
    """Yield common descent steps in the shared quintic basis.

    Stay in the original graph. The jerk term from the position fit
    regularizes directions invisible at the vertices. In addition to
    normal sections, a dense fit can target the reflected field
    directly. With component_retry, a stripe direction also
    accounts for each component of the curvature-rate tensor. If
    retry_facet requests another direction, include the worst
    triangle by mean squared error at its three edge midpoints.
    If the first step stalls, retry_peaks can supply competing
    vertex and facet maxima for the component solve.
    After a reflection veto, retry_edges can request the midpoint
    reflection objectives as well as the vertex objectives.
    defer_comb saves a further solve until the caller has tried
    shortening the component step and checked for a moving peak.
    If those iso-curve objectives still fail the combs, also seek
    descent at each occupied knot rectangle's worst normal section.
    The independent geometry checks decide acceptance.
    """
    from . import fairfit, highlight, surfacing as S

    centre, axes, _, _, sx, sy, penalty = target._scattered
    if penalty is None:
        return
    uv = target.sample_uv
    nu, nv = surface.poles.shape[:2]
    h = ((surface.poles - centre) @ axes[2]).ravel()
    # Retain the vertex basis for the metric and each line search.
    # Stream the larger facet, edge and reflection derivative matrices.
    if len(uv) * h.nbytes > S._BASIS_CACHE_MAX_ENTRY:
        return
    z = (panel.vertices - centre) @ axes[2]

    def rows(q, du=0, dv=0):
        return _quintic_rows(nu, nv, q, du, dv, sx**du * sy**dv)

    # Gradient lengths cancel in the common descent solve. Use squared
    # errors for RMS and peak objectives and absolute errors for the mean.
    R = rows(uv)
    e = R @ h - z
    j = np.abs(e).argmax()
    gradients = [e @ R, e[j] * R[j], np.sign(e) @ R]

    # As in the slope fit, drive each tangent's dot product with the
    # source normal to zero. Include the worst angular mismatch separately.
    sites = uv[panel.faces].mean(axis=1)
    nx, ny, nz = _facet_normals(panel, axes).T
    area = panel.area_faces
    j = angles.argmax()
    slope = np.zeros_like(h)
    for sl in _fair_blocks(len(sites), h.nbytes):
        X, Y = rows(sites[sl], 1, 0), rows(sites[sl], 0, 1)
        dx = nx[sl] + nz[sl] * (X @ h)
        dy = ny[sl] + nz[sl] * (Y @ h)
        slope += (area[sl] * nz[sl] * dx) @ X + (area[sl] * nz[sl] * dy) @ Y
        if sl.start <= j < sl.stop:
            k = j - sl.start
            worst = nz[j] * (dx[k] * X[k] + dy[k] * Y[k])
    gradients.extend((slope, worst))

    # Include triangle area so dense rows cannot dominate, and sample
    # the gaps between vertices without using the centre distance checks.
    weights = np.bincount(panel.faces.ravel(), np.repeat(area / 3, 3), minlength=len(uv))
    edges = panel.edges_unique
    mid = uv[edges].mean(axis=1)
    w = np.bincount(panel.edges_unique_inverse.ravel(), np.repeat(area / 3, 3))
    residuals = np.empty(len(mid)) if stripes and retry_facet is not None else None
    edge_sum = np.zeros_like(h)
    edge_peak = -1.
    for sl in _fair_blocks(len(mid), h.nbytes):
        F = rows(mid[sl])
        d = F @ h - z[edges[sl]].mean(axis=1)
        if residuals is not None:
            residuals[sl] = d
        edge_sum += (w[sl] * d) @ F
        j = np.abs(d).argmax()
        if not np.isfinite(d[j]):
            raise ValueError("nonfinite midpoint error")
        if abs(d[j]) > edge_peak:
            edge_peak, worst_edge = abs(d[j]), d[j] * F[j]
    gradients.extend(((weights * e) @ R, edge_sum, worst_edge))

    stripe_rows = ()
    rate_sites = []
    for q, area_weights in ((uv, weights), (mid, None)):
        total = np.zeros_like(h)
        peak = -np.inf
        jets = []
        # A sparse strip can lower the whole-face mean by sharpening
        # one band across its width. Split the section objective along
        # the second principal axis. Keep the vertex and midpoint
        # quadratures separate, with one gradient per occupied span.
        bands = None
        if stripes and len(uv) < len(h):
            knots = surface.breaks("v")[1:-1]
            _, bands = np.unique(np.searchsorted(knots, q[:, 1], side="right"), return_inverse=True)
            band_totals = np.zeros((bands.max() + 1, len(h)))
            quadrature = w if area_weights is None else area_weights
        for sl in _fair_blocks(len(q), h.nbytes):
            sites_block = q[sl]
            M = np.zeros((len(sites_block), len(h)))
            if sections or stripes:
                # Include the change of tangent frame with slope.
                jet = np.column_stack([rows(sites_block, *k) @ h for k in fairfit._DERIVS])
                if stripes:
                    jets.append(jet)
                energy = _graph_section_variation(jet)
                partials = highlight._partials(lambda j: _graph_section_variation(j)[:, None], jet)
                for i, k in enumerate(fairfit._DERIVS):
                    M += partials[:, :, i] * rows(sites_block, *k)
            else:
                # Each row of M is half the gradient of the local squared jerk.
                for du, dv, factor in S._energy_terms("jerk", 1., 1.):
                    D = rows(sites_block, du, dv)
                    M += factor * (D @ h)[:, None] * D
                energy = M @ h
            if area_weights is not None:  # The vertex basis fits in one block.
                gradients.append(area_weights @ M)
            if bands is not None:
                np.add.at(band_totals, bands[sl], quadrature[sl, None] * M)
            total += M.sum(axis=0)
            j = energy.argmax()
            if not np.isfinite(energy[j]):
                raise ValueError("nonfinite section energy")
            if energy[j] > peak:
                peak, worst = energy[j], M[j].copy()
        if bands is not None:
            gradients.extend(band_totals)
        gradients.extend((total, worst))
        if stripes:
            jet = np.vstack(jets)
            if component_retry:
                rate_sites.append((q, jet))
            # A single span couples both rims. Give the gaps between
            # rows their own area and peak objectives for every light.
            if area_weights is not None or nu == nv == surface.udeg + 1:
                # A ray parallel to a light has undefined phase.
                if not np.all(np.sum(jet[:, :2]**2, axis=1) < 1.):
                    return
                quadrature = w if area_weights is None else area_weights
                stripe_rows += _stripe_gradients(jet, quadrature, rows, len(h), sites=q)

    for group in stripe_rows:
        gradients.extend(group)
    gradients = np.asarray(gradients)
    metric = R.T @ R + penalty * S._energy(nu, nv, 5, 5, False, False, "jerk", sx, sy, dense=True)

    def proposal(L, gradients):
        direction = highlight._common_descent(L, gradients)
        if direction is None:
            return
        # Stop at the minimum of the vertex RMS along the descent ray.
        shift = R @ direction
        if not (shift @ shift > 0 and e @ shift < 0):
            return
        step = -(e @ shift) / (shift @ shift)
        return surface.poles + (step * direction).reshape(nu, nv, 1) * axes[2]

    for use_slopes in ((False, True) if stripes else (False,)):
        if use_slopes:
            # Height changes can be small at vertices yet tilt the graph
            # between them. Penalize changes to both tangent residuals
            # in the units of the multi-span normal fit. Keep the same
            # gradients and start again from the original poles.
            # Knot insertion preserves the graph but drops the fit report.
            # In that case use its vertex residuals in the refined basis.
            rms = surface.fit.get("rmsDeviation")
            if rms is None:
                rms = np.sqrt(e @ e / len(e))
            weight = _slope_weights(panel, rms, angles, len(area)) * nz**2
            for sl in _fair_blocks(len(sites), h.nbytes):
                # Reuse the original slopes if there was only one block.
                if sl.stop - sl.start < len(sites):
                    X, Y = rows(sites[sl], 1, 0), rows(sites[sl], 0, 1)
                metric += X.T @ (weight[sl, None] * X) + Y.T @ (weight[sl, None] * Y)
        try:
            L = np.linalg.cholesky(metric)
        except np.linalg.LinAlgError:
            return
        if use_slopes and rate_sites and retry_peaks is not None:
            peaks = retry_peaks()
            if peaks is not None:
                # The original peak gradients do not protect a near tie.
                # Add the competitors at the original net, keeping the
                # slope metric and all component objectives below.
                i, j = peaks
                Xj = rows(sites[[j]], 1, 0)[0]
                Yj = rows(sites[[j]], 0, 1)[0]
                dx = nx[j] + nz[j] * (Xj @ h)
                dy = ny[j] + nz[j] * (Yj @ h)
                gradients = np.vstack([gradients, e[i] * R[i], nz[j] * (dx * Xj + dy * Yj)])
                break
        goal = proposal(L, gradients)
        if goal is None:
            return
        yield goal

    if rate_sites:
        # A lower angular mean can hide a sharper comb. Keep the slope
        # penalty and every earlier objective. Also seek descent in the
        # sum and peak of each squared component at both sets of sites.
        extra = []
        for q, jet in rate_sites:
            total, peak = _field_gradients(_graph_rate_squares, jet, np.ones(len(q)),
                                           rows, len(h), sites=q)
            extra.extend((total, peak))
        extended = np.vstack([gradients, *extra])
        goal = proposal(L, extended)
        if goal is None:
            return
        yield goal
        if retry_facet is not None and retry_facet():
            # The largest single edge error can hide a cluster of large
            # errors on a different facet. The three midpoints integrate
            # a squared linear residual exactly. Use the actual graph at
            # those sites and leave triangle centres out of the solve.
            ids = panel.edges_unique_inverse.reshape(-1, 3)
            worst = ids[(residuals[ids]**2).sum(axis=1).argmax()]
            gradient = residuals[worst] @ rows(mid[worst])
            goal = proposal(L, np.vstack([extended, gradient]))
            if goal is not None:
                yield goal
        elif retry_edges is not None and retry_edges():
            # A step that reduces vertex stripe energy to first order
            # can sharpen the reflection between samples. Reuse the
            # original midpoint jets and incident triangle areas.
            q, jet = rate_sites[-1]
            if not np.all(np.sum(jet[:, :2]**2, axis=1) < 1.):
                return
            lights = _stripe_gradients(jet, w, rows, len(h), sites=q)
            goal = proposal(L, np.vstack([extended, *lights]))
            if goal is not None:
                yield goal
        elif defer_comb is not None:
            q, jet = rate_sites[0]

            def comb_goals():
                # A graph iso-curve need not be a normal section. Add
                # each axis's peak and integral on the same vertex
                # areas as the reflections. Leave both comb grids out.
                total, peak = _field_gradients(_graph_comb_rates, jet, weights, rows, len(h), sites=q)
                combs = np.vstack([extended, total, peak])
                yield proposal(L, combs)
                # A lower global peak can hide a rising section on
                # another span. Keep vertices and midpoints separate.
                local = [_cell_section_gradients(surface, sites, values, rows)
                         for sites, values in rate_sites]
                if any(len(group) for group in local):
                    yield proposal(L, np.vstack([combs, *local]))

            defer_comb(comb_goals)


def _fair_region(panel, surface, face, max_normal_deg, triangle_precision):
    """Fair a square quintic in the same trim and principal frame.

    Keep the first passing layout in the original UV frame. Blend only
    in a common basis. When bisection exceeds the pole budget,
    test different grids directly, then retry slopes in the original basis.
    For reflection descent, reuse a bisection along the first axis if
    it fits. On a single span try common descent on the bisected grid
    first, then reflection descent in the original basis.
    """
    from . import classa, panelerror, surfacing

    original = panel, surface, face
    fit = surface.fit
    # A quadratic already has zero third-derivative penalty.
    n, m = fit["poles"]
    if n != m or "fairFraction" in fit or surface._scattered[-1] is None:
        return original
    # Bisect each existing span of a multi-span fit. Keep the same
    # total pole budget as the largest square in the initial search.
    limit = _REGION_POLES[-1]
    single = n == surface.udeg + 1
    bisected = n + (n - surface.udeg)
    trisected = n + 2*(n - surface.udeg)
    dense = bisected * n > limit**2
    uv, points = surface.sample_uv, panel.vertices
    can_trisect = trisected * (trisected if single else n) <= limit**2
    centres = uv[panel.faces].mean(axis=1)
    rms, peak = fit["rmsDeviation"], fit["maxDeviation"]
    tol = np.sqrt(np.finfo(float).eps)
    reference = {}
    bisected_fits = {}
    # A single span has no interior knots. Add the same simple
    # midpoint in both directions so the step can adjust mixed curvature.
    # Dense grids have no such room. Reuse the original layout.
    balance_layout = None
    if single:
        balance_layout = (bisected, bisected)
        objectives = ("jerk", "stripes") if triangle_precision is not None else ("jerk",)
    elif dense and n * m > len(points):
        balance_layout = (n, m)
        objectives = ("jerk", "sections")
        # Sparse vertex data can leave many possible height changes
        # between samples. After the two curvature proposals fail,
        # try the reflected field with the same motion floor and
        # whole-triangle bound as on a fully sampled net.
        if triangle_precision is not None:
            objectives += ("stripes",)
    elif triangle_precision is not None:
        # Reuse the first slope retry along the leading principal axis
        # when its bisected spans fit the pole budget. Otherwise stay in
        # the original basis. Both steps must descend in vertex RMS.
        balance_layout = (n, m) if dense else (bisected, n)
        objectives = ("stripes",)

    def preserves_errors(d, angles):
        if d.mean() > fit["meanDeviation"]:
            return False
        if "angles" not in reference:
            reference["angles"] = _centre_angles(panel, surface, face)
        old = reference["angles"]
        return angles.max() <= old.max() and angles**2 @ panel.area_faces <= old**2 @ panel.area_faces

    def attempt(layout, guided_retry, *, balance=None, goal=None, fraction=1., check_peaks=False):
        refit = dense and not guided_retry
        guided_multi = guided_retry and not single
        limit_motion = guided_retry or (can_trisect and trisected in layout)
        strict = refit or limit_motion
        # Also use the visible trim to set the jerk weight for a dense
        # slope retry. The slope solve penalizes the whole rectangle.
        trim_faces = panel.faces if dense and min(layout) > surface.udeg + 1 else None
        # Leave room for roundoff when evaluating world-space poles.
        if balance:
            target, start = reference["balance"]
        elif guided_retry and not dense:
            # The earlier position trial used the same budget and knots.
            # A failed fit or insertion leaves no basis for a slope retry.
            if layout not in bisected_fits:
                return None
            target, start = bisected_fits.pop(layout)
        else:
            target = surfacing._fit_scattered_panel(points, rms * (1 - tol), layout,
                                                    max_deviation=peak, peak_method="project", trim=trim_faces)
            if not np.array_equal(uv, target.sample_uv):
                return None
            if dense:
                start = surface
            else:
                start = surface.insert_knots(u=np.setdiff1d(target.breaks("u"), surface.breaks("u")),
                                             v=np.setdiff1d(target.breaks("v"), surface.breaks("v")))
                if bisected in layout:
                    # Keep at most three grid pairs for this cut. Share the
                    # identical UV array instead of retaining copies per grid.
                    target.sample_uv = uv
                    bisected_fits[layout] = target, start
        if not balance:
            goal = target.poles
            if guided_retry or (single and limit_motion):
                if "angles" not in reference:
                    reference["angles"] = _centre_angles(panel, surface, face)
                if guided_retry and layout == balance_layout:
                    reference["balance"] = target, start
                spans = n - surface.udeg if guided_retry else 0
                goal = _normal_fit_poles(panel, target, rms, reference["angles"], retry_spans=spans)
        if limit_motion and "positions" not in reference:
            reference["positions"] = classa._BSplineFace.from_surface(surface).derivs(uv, order=0)[0, 0]
        # Every fraction uses the target's open uniform quintic basis.
        # Reuse only the rows at fixed UV sites. Recompute all positions
        # and derivatives from the actual rounded poles at each step.
        ev = classa._BSplineFace.from_surface(target, cache_pairs=not refit)

        def preserves_local(trim):
            def variation(q):
                if trim is None:
                    return _section_rates(ev.derivs(q, order=3))
                return _section_variation(trim, q)

            # A fit can improve the two combs while sharpening an
            # oblique section near the rim. Leave triangle centres out.
            if "variation" not in reference:
                reference["variation"] = _section_variation(face, uv)
            old, new = reference["variation"], variation(uv)
            if not (new.mean() <= old.mean() and new.max() <= old.max()):
                return False
            if strict:
                # A finely tessellated rim can dominate a vertex average.
                # Also integrate the linear interpolant on each triangle.
                change = (new - old)[panel.faces].mean(axis=1)
                if not (change @ panel.area_faces <= 0):
                    return False
            if guided_multi or balance:
                # Added knots can sharpen a ripple between vertex rows.
                # Check the edge midpoints separately so a high peak at
                # a vertex cannot mask a new one between rows.
                mid = uv[panel.edges_unique].mean(axis=1)
                if balance:
                    # The midpoint fit is linear in the poles. Check its
                    # actual peak and area-weighted RMS at the chosen step.
                    samples = points[panel.edges_unique].mean(axis=1)
                    before = classa._face_eval(face).derivs(mid, order=0)[0, 0]
                    after = ev.derivs(mid, order=0)[0, 0]
                    a, b = (np.sum((p - samples)**2, axis=1) for p in (before, after))
                    weights = np.bincount(panel.edges_unique_inverse.ravel(), np.repeat(panel.area_faces, 3))
                    if not (b.max() <= a.max() and b @ weights <= a @ weights):
                        return False
                if "midpoints" not in reference:
                    reference["midpoints"] = _section_variation(face, mid)
                old, new = reference["midpoints"], variation(mid)
                if not (new.mean() <= old.mean() and new.max() <= old.max()):
                    return False
            return True

        while fraction > tol:
            poles = goal if refit else start.poles + fraction * (goal - start.poles)
            ev._replace_polynomial_poles(poles)
            positions = ev.derivs(uv, order=0)[0, 0]
            # A finer grid can move one vertex far while lowering the
            # overall RMS. Limit that motion to the measured RMS too.
            if limit_motion:
                motion = np.linalg.norm(positions - reference["positions"], axis=1).max()
                # On an already dense fit the normal check can shorten a
                # stripe step until even its largest vertex displacement
                # falls below the requested deviation resolution.
                if balance == "stripes" and motion <= triangle_precision:
                    if check_peaks:
                        # Look along the full rejected ray. A vertex
                        # veto can hide a simultaneous normal overshoot.
                        ev._replace_polynomial_poles(goal)
                        errors = np.linalg.norm(ev.derivs(uv, order=0)[0, 0] - points, axis=1)
                        angles = _normal_error(panel, uv, ev.derivs(centres, order=1))
                        old = np.linalg.norm(reference["positions"] - points, axis=1)
                        normals = reference["angles"]
                        i, j = errors.argmax(), angles.argmax()
                        if (errors[i] > peak and i != old.argmax()
                                and angles[j] > normals.max() and j != normals.argmax()):
                            reference["competitors"] = i, j
                            reference["retry_stripes"] = True
                    return None
                if motion > rms:
                    # In the common basis, motion scales with fraction.
                    fraction = float((1 - tol) * rms / motion) if fraction == 1. else fraction * .5
                    continue
            d = np.linalg.norm(positions - points, axis=1)
            error = float(np.sqrt(np.mean(d*d)))
            if error <= rms and d.max() <= peak:
                if max_normal_deg is None and not strict:
                    break
                angles = _normal_error(panel, uv, ev.derivs(centres, order=1))
                if max_normal_deg is None or angles.max() <= max_normal_deg:
                    if not strict or preserves_errors(d, angles):
                        # The vertex RMS minimum can overshoot a section
                        # or midpoint minimum on the same descent ray.
                        # Screen the rounded poles before building a trim.
                        # Still repeat every check on the surviving step.
                        if balance == "stripes" and not preserves_local(None):
                            fraction *= .5
                            continue
                        break
                    # A multi-span slope fit can lower the vertex RMS
                    # before it recovers the original normal agreement.
                    if not guided_multi:
                        return None
            if refit:
                return None
            fraction *= .5
        else:
            return None

        if strict or (single and bisected in layout):
            # Along the principal-plane normal, a grazing reflection can
            # align with a strip light and make its phase undefined.
            view = target._scattered[1][2]
            if not _front_reflections(ev, uv, view):
                return None
        # Only the surviving step needs an OCCT surface for trimming.
        trial = surfacing.Surface(poles, 5, 5)
        trial.sample_uv = uv
        trim, loops = surfacing._trim_panel_with_loops(trial, panel.faces)
        # Reject local regressions before sampling the comb grids and
        # finding exact bounding boxes for the dimensional comparison.
        if strict or bisected in layout:
            if not preserves_local(trim):
                return None
        if triangle_precision is not None:
            def upper(f):
                return panelerror.triangle_peak(f, points, panel.faces, uv, triangle_precision/2)["upper"]

            bound = upper(trim)
            if "upper" not in reference:
                reference["upper"] = upper(face)
            if bound > min(reference["upper"], fit["maxDeviationLimit"] - triangle_precision/2):
                return None
        # A direction can improve both combs yet sharpen a reflection.
        # After either rejection let the next stripe direction start
        # from the original poles with the same checks.
        check_stripes = balance or (dense and guided_retry)
        bisect = single or balance in ("sections", "stripes")
        regular = _regular_trim(trim, nested_comb=True, loops=loops)
        fairer = regular and _fairer_trim(face, trim, reference)
        moved_peaks = [] if balance == "stripes" else None
        rms_only = [] if balance == "stripes" else None
        if not fairer or (check_stripes and not _preserves_stripes(
                panel, uv, target._scattered[1], face, trim, bisect=bisect,
                moved_peaks=moved_peaks, rms_only=rms_only)):
            if single and balance == "jerk" and fairer:
                # Keep the reflection veto on a fairer bisected span.
                return original
            if balance == "stripes":
                reference["retry_stripes"] = True
                if regular and not fairer:
                    reference["comb_step"] = goal, fraction
                elif rms_only:
                    reference["rms_only"] = True
                elif moved_peaks:
                    reference["peak_step"] = goal, fraction
                elif fairer:
                    # The combs passed, but neither an RMS-only retry
                    # nor shortening a moved peak covers this veto.
                    reference["edge_lights"] = True
            return None

        trial.fit = dict(fit, poles=list(poles.shape[:2]), rmsDeviation=error, meanDeviation=float(d.mean()),
                         maxDeviation=float(d.max()), fairFraction=fraction)
        return panel, trial, trim

    if dense:
        # Reserve one quintic span across the strip and spend the rest
        # of the budget along it. Try both principal directions.
        short = surface.udeg + 1
        long = limit**2 // short
        layouts = [(long, short), (short, long)]
        # For a crown that bends both ways, trade just one row of the
        # largest square for one column. This keeps all but one pole.
        layouts.extend(((limit + 1, limit - 1), (limit - 1, limit + 1)))
    else:
        # A finer net can sharpen the rim. Try a single midpoint on a
        # single span if none of the full extensions passes.
        layouts = []
        for extended in ((limit, bisected) if single else (bisected,)):
            layouts.extend(((extended, n), (n, extended)))
            if extended <= limit:
                layouts.append((extended, extended))
        if single and can_trisect:
            # Allow slopes to adjust in both directions on a single
            # span only after the position-only layouts fail.
            layouts.append((trisected, trisected))
        elif can_trisect:
            # Try thirds only after all bisections fail. As with halves,
            # preserve every original knot and start from the old net.
            layouts.extend(((trisected, n), (n, trisected)))
    trials = [(layout, False) for layout in layouts]
    if dense:
        # Different grids may miss a narrow crown. The original basis
        # still permits a partial step towards the facet normals.
        if n <= limit:
            trials.append(((n, n), True))
    else:
        # Retry only the midpoint layouts, smallest net first.
        trials.extend((layout, True) for layout in layouts if bisected in layout)
    for layout, guided_retry in trials:
        try:
            result = attempt(layout, guided_retry)
        except ValueError:
            # A failed projection or unresolved bound loses only this trial.
            continue
        if result is not None:
            return result
    # Reuse the matching position fit and exact starting net from
    # the slope retry only after every earlier proposal failed.
    if "balance" in reference:
        target, start = reference["balance"]
        for objective in objectives:
            if single and objective == "stripes":
                # The midpoint grid could not improve the geometry.
                # Reuse the original graph, frame and jerk penalty so
                # the reflection step needs no additional knots.
                balance_layout = (n, m)
                target = start = surface
                reference["balance"] = target, start
            try:
                comb_retry = []
                goals = _balanced_trim_poles(panel, start, target, reference["angles"],
                                              sections=objective == "sections", stripes=objective == "stripes",
                                              component_retry=not single,
                                              retry_facet=None if single else lambda: reference.get("rms_only"),
                                              retry_peaks=lambda: reference.get("competitors"),
                                              retry_edges=lambda: reference.get("edge_lights"),
                                              defer_comb=comb_retry.append)
                # Remember a direction that passed both combs and every
                # stripe RMS but moved a peak to a different vertex.
                earlier_peak = None
                for index, goal in enumerate(goals):
                    reference.pop("rms_only", None)
                    reference.pop("edge_lights", None)
                    reference.pop("comb_step", None)
                    earlier_peak = reference.pop("peak_step", earlier_peak)
                    result = attempt(balance_layout, True, balance=objective, goal=goal,
                                     check_peaks=not single and index == 0)
                    if result is not None:
                        return result
                    if not reference.pop("retry_stripes", False):
                        break
                # The vertex RMS minimum can overshoot the minimum of
                # the comb energy. Only if the last direction failed
                # that comparison, test its midpoint from the original
                # net. Rebuild the trim and repeat every acceptance test.
                if "comb_step" in reference:
                    goal, fraction = reference.pop("comb_step")
                    result = attempt(balance_layout, True, balance=objective, goal=goal, fraction=fraction/2)
                    if result is not None:
                        return result
                    # If both lengths failed the combs, shorten the
                    # earlier direction instead. A reflection failure
                    # on the bisected comb step still ends that retry.
                    if "comb_step" not in reference:
                        continue
                    if earlier_peak is not None:
                        reference["peak_step"] = earlier_peak
                    elif comb_retry:
                        # Both lengths failed the combs. Restart from
                        # the original net and repeat every check.
                        fraction = 1.
                        for goal in comb_retry[0]():
                            if goal is None:
                                break
                            reference.pop("comb_step")
                            result = attempt(balance_layout, True, balance=objective, goal=goal,
                                             fraction=fraction)
                            if result is not None:
                                return result
                            if "comb_step" not in reference:
                                break
                            # Only another comb rejection warrants the
                            # local objectives. Start the new ray at half
                            # the rejected fraction of its RMS minimum.
                            fraction = reference["comb_step"][1] / 2
                # The peak gradient follows the original worst vertex.
                # A different vertex can overtake it along the ray.
                # Halve only while this is the sole rejection, with
                # the same motion floor and all checks from the start.
                while "peak_step" in reference:
                    goal, fraction = reference.pop("peak_step")
                    result = attempt(balance_layout, True, balance=objective, goal=goal, fraction=fraction/2)
                    if result is not None:
                        return result
            except ValueError:
                continue
    return original


def _fit_region(panel, rms_tolerance, poles, max_deviation, peak_method, triangle_precision, nested_comb):
    from . import surfacing

    triangles = panel.faces if triangle_precision is not None else None
    for n in poles:
        try:
            s = surfacing.fit_scattered_panel(panel.vertices, rms_tolerance, (n, n),
                                              max_deviation=max_deviation, peak_method=peak_method,
                                              triangles=triangles, triangle_precision=triangle_precision)
        except ValueError:
            continue
        # A fold or pinched boundary is independent of the pole count.
        face, loops = surfacing._trim_panel_with_loops(s, panel.faces)
        if _regular_trim(face, nested_comb=nested_comb, loops=loops):
            return panel, s, face
    raise ValueError("no regular face met both the RMS and curvature checks")


def _cut_sheet(panel, keep, min_area, trim_spurs, constraint):
    """Keep the largest surviving sheet and open any point contacts.

    An excluded facet can sit inside an island, so never reclaim islands
    here. Each pass removes at least one face or returns a simple rim.
    """
    from trimesh.graph import connected_component_labels

    adj = panel.face_adjacency
    edges = panel.edges_unique_inverse.reshape(-1, 3)
    while True:
        if trim_spurs:
            keep = _trim_spurs(keep, adj)
        labels = connected_component_labels(adj[keep[adj].all(axis=1)], len(keep))
        area = np.bincount(labels, weights=panel.area_faces * keep)
        if area.max() < min_area:
            raise ValueError(f"{constraint} leaves too little connected area")
        keep = labels == area.argmax()
        counts = np.bincount(edges[keep].ravel(), minlength=len(panel.edges_unique))
        rim = panel.edges_unique[counts == 1]
        branch = np.bincount(rim.ravel(), minlength=len(panel.vertices)) > 2
        if not branch.any():
            break
        keep &= ~branch[panel.faces].any(axis=1)

    cut = panel.submesh([keep], append=True, repair=False)
    cut.face_attributes["source"] = panel.face_attributes["source"][keep]
    return cut


def _refit_poles(surface):
    n = surface.fit["poles"][0]
    return [n] + [i for i in _REGION_POLES if i != n]


def _fit_cut(panel, poles, *, rms_tolerance, max_deviation, peak_method, min_area, trim_spurs,
             max_normal_deg, triangle_precision=None, nested_comb=False):
    # A small height error can hide a rolled edge. Refit the retained
    # vertices so the spline, source mapping and trim use the same frame.
    while True:
        fit = _fit_region(panel, rms_tolerance, poles, max_deviation, peak_method, triangle_precision, nested_comb)
        if max_normal_deg is None:
            return fit
        keep = _centre_angles(*fit) <= max_normal_deg
        if keep.all():
            return fit
        panel = _cut_sheet(panel, keep, min_area, trim_spurs, "normal limit")
        poles = _refit_poles(fit[1])


def _disjoint_fits(sheets, fits, rejected, min_area, trim_spurs, fit_cut):
    """Offer cuts clear of one neighbouring sheet or all of them.

    At a chain of contacts the middle sheet may have enough area to
    relinquish either corner but not both. Compare the retained areas
    on the welded mesh after all fits and normal cuts.
    """
    if len(fits) < 2:
        return fits
    mesh, source, _ = sheets
    groups = [np.searchsorted(source, p.face_attributes["source"]) for p, _, _ in fits]
    vertices = [np.unique(mesh.faces[ids]) for ids in groups]
    counts = np.bincount(np.concatenate(vertices))
    if counts.max() == 1:
        return fits
    contacts = [v[counts[v] > 1] for v in vertices]
    owners = {}
    for i, shared in enumerate(contacts):
        for v in shared:
            owners.setdefault(v, []).append(i)

    candidates, indices = [], []
    for fit, ids, shared in zip(fits, groups, contacts):
        candidates.append(fit)
        indices.append(ids)
        if not len(shared):
            continue
        panel, surface, _ = fit
        faces = mesh.faces[ids]
        marked = counts[faces] > 1
        rows = np.nonzero(marked)[0]
        # A single vertex gives just one cut however many sheets meet
        # there. Different contacts can also remove the same triangles.
        cuts = {frozenset(rows): None}
        if len(shared) > 1:
            by_owner = {}
            for row, v in zip(rows, faces[marked]):
                for j in owners[v]:
                    by_owner.setdefault(j, set()).add(row)
            for group in by_owner.values():
                cuts[frozenset(group)] = None
        seen = set()
        for removed in cuts:
            keep = np.ones(len(ids), bool)
            keep[list(removed)] = False
            try:
                cut = _cut_sheet(panel, keep, min_area, trim_spurs, "vertex exclusion")
                # Different masks can leave the same largest component.
                if len(cuts) > 1:
                    key = cut.face_attributes["source"].tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                alternative = fit_cut(cut, _refit_poles(surface))
            except ValueError as exc:
                rejected.append(dict(area=float(panel.area), centre=panel.centroid.tolist(), reason=str(exc)))
                continue
            candidates.append(alternative)
            indices.append(np.searchsorted(source, alternative[0].face_attributes["source"]))
    selected = _selection(mesh, indices)(np.ones(len(indices), bool))
    return [candidates[i] for i in selected]


def _remember_fit(fit_cut, pool, level, panel, poles):
    fit = fit_cut(panel, poles)
    pool.setdefault(fit[0].face_attributes["source"].tobytes(), (fit, level))
    return fit


def _keep_staged(areas, pairs, staged, eligible):
    """Can we rule out a strict area gain before grading every alternative?"""
    from scipy import sparse

    n = len(areas)
    if n > _MAX_BRANCH_GROUPS or not np.isfinite(areas).all():
        return False
    # Keep independent components together so choices in one component
    # share the same remaining subproblem. Only the bound uses this order.
    i, j = pairs
    graph = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, labels = sparse.csgraph.connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable").tolist()
    index = np.argsort(order)

    # Use the very areas compared by fsum at the end, in a common binary
    # unit. A rounded running sum could hide a strict gain on a small trim.
    ratios = [float(a).as_integer_ratio() for a in areas]
    unit = max(d for _, d in ratios)
    weights = [a * (unit // d) for a, d in ratios]
    target = sum(weights[:staged])
    solve = _independent_sets([weights[k] for k in order], index[i], index[j])
    active = (1 << n) - 1
    while True:
        best = solve(active)
        if best is None:
            return False
        if best[0] <= target:
            return True
        # Only a curvature veto can remove a candidate from this upper
        # bound. Leave ties and all actual replacements to the full search.
        if best[1] is None:
            return False
        for bit, k in enumerate(order):
            if k >= staged and best[1] & (1 << bit) and not eligible(k):
                active ^= 1 << bit
                break
        else:
            return False


def _reselect_fits(mesh, fits, pool, min_area, refine, max_normal_deg):
    """Reconsider verified cuts after the last detail pass.

    A view can lose to a larger proposal whose normal cut then leaves
    less area. Replacing it immediately can crowd out later details.
    Compare complete sets on the original welded mesh, keeping the
    staged result on ties. A replacement must also preserve or improve
    grid-72 curvature variation on every trim it displaces.
    """
    from functools import cache
    from math import fsum
    from . import classa
    from .exterior import _weld

    for panel, _, _ in fits:
        pool.pop(panel.face_attributes["source"].tobytes(), None)
    if not pool:
        return fits
    candidates = list(fits)
    for fit, level in pool.values():
        if level != min_area:
            fit[0].metadata["detail_area"] = level
        candidates.append(_refine_region(*fit, max_normal_deg) if refine else fit)

    # Score on the final supports. Ownership uses original mesh indices,
    # even for texture copies and faces excluded by earlier detail passes.
    welded = _weld(mesh.copy())
    groups = [p.face_attributes["source"] for p, _, _ in candidates]
    owner = np.full(len(welded.vertices), -1, int)
    for i in range(len(fits)):
        owner[welded.faces[groups[i]]] = i

    @cache
    def energy(i):
        return classa.face_metrics(candidates[i][2], grid=72)[0]["cvEnergy"]

    @cache
    def eligible(i):
        neighbours = np.unique(owner[welded.faces[groups[i]]])
        return all(energy(i) <= energy(j) for j in neighbours if j >= 0)

    pairs = _conflicts(welded, groups)
    if _keep_staged([p.area for p, _, _ in candidates], pairs, len(fits), eligible):
        return fits
    active = np.ones(len(groups), bool)
    for i in range(len(fits), len(groups)):
        active[i] = eligible(i)
    if not active[len(fits):].any():
        return fits
    selected = _selection(welded, groups, pairs=pairs)(active)
    best = [candidates[i] for i in selected]
    if fsum(p.area for p, _, _ in best) > fsum(p.area for p, _, _ in fits):
        return best
    return fits


def fit_panel_regions(mesh, min_area, rms_tolerance, *, crease_deg=10., trim_spurs=True,
                      angles=(10, 15, 20, 25, 30), max_deviation=None, peak_method="backoff", fill=False,
                      detail_areas=(), refine=False, max_normal_deg=None, triangle_precision=None,
                      nested_comb=False, disjoint_vertices=False, reselect=False, fair=False):
    """Fit disjoint open quintic faces, including local regions of folded panels.

    Return a list of (triangle mesh, Surface, trimmed face) and rejection
    records. Areas use squared input units. Preserve the original 10 × 10
    fit when the crown gives one continuous panel. Where that fails or
    leaves separate islands, also search local cones of the given half-angles
    in degrees. Try a single quintic span first there, adding spans up to the
    same 10 × 10 pole budget. Select disjoint vertices within each smooth
    component. With disjoint_vertices=True, enforce this across components
    of the input mesh too. Try refitting the largest piece left after
    excluding triangles incident to vertices shared with each touching
    neighbour separately or all of them together. Choose the maximum-area
    compatible set of whole fits and successful refits.
    Each mesh's face_attributes["source"] holds the input triangle
    indices, including when the input had texture seams or degenerate faces.
    Grades apply to individual faces only. An optional max_deviation
    bounds the fit at each input vertex of every accepted patch.
    With triangle_precision, enforce it across all source triangles too.
    With nested_comb=True, also check the midpoints of the grid-72
    curvature stations before accepting any trim, including remainders.
    With fill=True, try the remaining whole smooth sheets without
    sharing vertices or modifying any of the earlier fits.
    With refine=True, try to reduce peak vertex errors on the final
    cuts. This can increase curvature variation. Keep the original
    support if no closer fit passes all the trim and curvature checks.
    Alternatively, fair=True tries extra spans along the first principal
    direction, then the second, then both within 100 total poles.
    Bisect multi-span fits when the budget allows. If those layouts
    fail, try thirds along one axis within the same budget. Limit
    vertex motion to the original measured RMS on that finer grid.
    If no split passes, retry bisection with facet normals and
    check section variation at edge midpoints as well as vertices.
    When even bisection would exceed the budget, refit with
    one span across the strip and the remaining poles along it. If that
    fails, trade one pole row for a column or vice versa. Add the
    projected trim's squared jerk to the rectangle integral. If all
    these direct refits fail, retry the original grid with facet
    normals and the same motion and midpoint checks as for guided
    multi-span bisection. On this grid also preserve RMS and peak
    reflection variation for four strip lights in the principal view.
    If that fails with at least as many vertices as poles and a
    whole-triangle bound, try a common descent step in the same basis.
    If the combs reject that step, retry with a penalty on slope
    changes between vertices. If the combs reject both steps, target
    the curvature-rate components separately too. Check midpoint
    distances and eight strip lights on every step. If only stripe
    RMS rejects the component step, seek descent also on the worst
    triangle by midpoint RMS. If the last direction fails only at
    new reflection peaks, halve the motion
    while those peaks remain the only failures.
    Direct refits, trisections and guided retries preserve mean deviation and
    peak and RMS normal agreement, as well as area-weighted vertex
    section variation. For single spans, try bisection only if every
    full extension fails. If the normal-guided trisection also fails,
    retry those midpoint layouts with equal weight for normalized
    position and slope errors, retaining the stricter trisection checks.
    If these fail, try a shared descent step with a simple midpoint
    knot in each direction. This retry also checks midpoint deviation,
    section variation and eight strip lights. It requires the dense
    basis matrices to fit the per-matrix memory budget.
    Direct refits, trisections, guided retries and single-span
    bisections must reflect the principal view forwards at every sample
    vertex. Direct refits, trisections and bisections require the
    vertex mean and peak of direction-averaged squared
    curvature rate to stay level or fall.
    Keep the first layout that lowers both mean squared and peak
    curvature variation at grids 72 and 143, with
    no extra turns or inflections, no increase in vertex RMS or peak
    and no increase in the triangle upper bound when requested.
    peak_method selects the peak treatment in fit_scattered_panel.
    max_normal_deg optionally limits the angle from each triangle normal
    at its projected centre. Cut and refit the largest remaining sheet
    until every sample passes. Selection uses pre-cut proposal areas.
    The limit measures facet agreement, not inter-panel continuity.

    Give decreasing positive detail_areas to fit smaller features after
    the main sheets. Each pass excludes all triangles touching a vertex
    used by earlier passes, even across texture seams. This leaves a
    strip of original mesh between passes. Each added patch records
    its area threshold in metadata["detail_area"]. Existing fits keep
    their indices, control nets and trims by default. With reselect=True
    and disjoint_vertices=True, reconsider all successful fits after the
    last pass. Alternatives may replace earlier fits and change their
    indices to retain more area only if their grid-72 curvature variation
    energy does not exceed that of any fit they displace.
    """
    from functools import partial
    from .surfacing import _check_peak

    _check_peak(max_deviation)
    if reselect and not disjoint_vertices:
        raise ValueError("reselect requires disjoint_vertices")
    if fair and refine:
        raise ValueError("choose either curvature fairing or peak refinement")
    if max_normal_deg is not None and not 0 < max_normal_deg < 90:
        raise ValueError("max_normal_deg must be between 0 and 90 degrees")
    if peak_method not in ("backoff", "project"):
        raise ValueError("peak_method must be 'backoff' or 'project'")
    if triangle_precision is not None:
        from .panelerror import _check_precision
        _check_precision(triangle_precision, max_deviation)
    if not np.isfinite(rms_tolerance) or rms_tolerance <= 0:
        raise ValueError("expected a positive RMS tolerance")
    if any(not 0 < a < 90 for a in angles):
        raise ValueError("expected cone angles between 0 and 90 degrees")
    levels = (min_area, *detail_areas)
    if any(not np.isfinite(b) or not 0 < b < a for a, b in zip(levels, levels[1:])):
        raise ValueError("detail_areas must decrease from min_area and stay finite and positive")
    used = None
    result, rejected = [], []
    pool = {}
    for level in levels:
        sheets = _sheets(mesh, level, crease_deg, used)
        if sheets is None:
            break
        parts = _panels(sheets, level, crease_deg, trim_spurs)
        fit_cut = partial(_fit_cut, rms_tolerance=rms_tolerance, max_deviation=max_deviation,
                          peak_method=peak_method, min_area=level, trim_spurs=trim_spurs,
                          max_normal_deg=max_normal_deg, triangle_precision=triangle_precision,
                          nested_comb=nested_comb)
        if reselect:
            fit_cut = partial(_remember_fit, fit_cut, pool, level)
        chosen, failed = _fit_regions(parts, level, trim_spurs, angles, fit_cut)
        if disjoint_vertices:
            chosen = _disjoint_fits(sheets, chosen, failed, level, trim_spurs, fit_cut)
        if fill:
            _fill_remainders(sheets, chosen, failed, level, fit_cut)
        if refine:
            chosen = [_refine_region(*fit, max_normal_deg) for fit in chosen]
        if level != min_area:
            for panel, _, _ in chosen:
                panel.metadata["detail_area"] = level
        if level != levels[-1]:
            if used is None:
                used = np.zeros(len(mesh.faces), bool)
            for panel, _, _ in chosen:
                used[panel.face_attributes["source"]] = True
        result.extend(chosen)
        rejected.extend(failed)
    if reselect:
        result = _reselect_fits(mesh, result, pool, min_area, refine, max_normal_deg)
    if fair:
        result = [_fair_region(*fit, max_normal_deg, triangle_precision) for fit in result]
    return result, rejected


def _fit_regions(parts, min_area, trim_spurs, angles, fit_cut):
    result, rejected = [], []
    for part, base, source in parts:
        def attempt(ids, poles):
            panel = part.submesh([ids], append=True, repair=False)
            panel.face_attributes["source"] = source[ids]
            try:
                return fit_cut(panel, poles)
            except ValueError as exc:
                rejected.append(dict(area=float(panel.area), centre=panel.centroid.tolist(), reason=str(exc)))
                return None

        if len(base) == 1:
            fit = attempt(base[0], (_REGION_POLES[-1],))
            if fit is not None:
                result.append(fit)
                continue
            base = []
        groups = {g.tobytes(): g for g in base}
        for g in _cone_candidates(part, min_area, angles, trim_spurs):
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
                    fit = attempt(candidates[i], (_REGION_POLES[-1],) if i < len(base) else _REGION_POLES)
                    if fit is None:
                        active[i] = False
                    else:
                        valid[i] = fit
            if active[selected].all():
                result.extend(valid[i] for i in selected)
                break
    return result, rejected


def fit_trimmed_panel(mesh, rms_tolerance, poles=(10, 10), *, max_deviation=None, peak_method="backoff"):
    """Return a quintic support and its Class A trimmed face.

    If the trimmed comb ripples, try one fewer pole in both directions
    until one direction reaches a single quintic span. Keep the vertices,
    trim triangles and both vertex error limits fixed. A change of knot
    spacing can remove a ripple even if an intermediate net fails.
    """
    from . import surfacing as S, turned

    limits = dict(max_deviation=max_deviation, peak_method=peak_method)
    surface = S.fit_scattered_panel(mesh.vertices, rms_tolerance, poles, **limits)
    face = S.trim_panel(surface, mesh.faces)
    report = turned.grade(face, "A")
    if report["pass"]:
        return surface, face
    if any(f["metric"] == "wiggle" for f in report["failures"]):
        nu, nv = poles
        for i in range(1, min(nu, nv) - 5):
            try:
                candidate = S.fit_scattered_panel(mesh.vertices, rms_tolerance, (nu-i, nv-i),
                                                  **limits)
                trim = S.trim_panel(candidate, mesh.faces)
            except ValueError:
                continue
            if turned.grade(trim, "A")["pass"]:
                return candidate, trim
    raise ValueError(f"trimmed panel failed Class A: {report['failures']}")
