"""Extract shallow triangle sheets for fit_scattered_panel and trim_panel.

A narrow return can turn through a whole right angle in sub-crease steps.
Use the normal of the area-weighted quadratic crown (the zero-jerk limit)
to separate these returns from the visible panel. Checked on a perforated
sheet, a half-cylinder and PlayCanvas Carrera bodywork. All distances are
in source units.
"""
import numpy as np


def _region_masks(mesh, links, min_area, mask=None):
    """Face masks for large edge-connected regions and their enclosed islands.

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
        yield labels == idx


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

    if not trim_spurs:
        return keep

    # A lone triangle with two sides against the return makes a sawtooth.
    # Replace both sides by its shorter chord. Never count a free boundary
    # (including an opening) as an edge against the return.
    a, b = mesh.face_adjacency.T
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
        for mask in _region_masks(piece, links, min_area):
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


def _panels(part, angle, min_area, trim_spurs, split_returns, extras=None, local=False):
    if len(part.vertices) < 6 or len(part.faces) < 3:
        return
    keep = _crown(part, angle, trim_spurs, local)
    adj = part.face_adjacency
    links = adj[keep[adj].all(axis=1)]
    if split_returns or extras is not None:
        used = np.zeros_like(keep)
    for mask in _region_masks(part, links, min_area, keep):
        patch = part.submesh([mask], append=True, repair=False)
        if len(patch.vertices) >= 6:
            if split_returns or extras is not None:
                # Count actual output, including reclaimed islands and
                # excluding undersized fragments of the initial crown.
                used |= mask
            yield patch
    if extras is not None and part.area_faces[~used].sum() >= min_area:
        for chart in _charts(part, ~used, min_area):
            extras.extend(_panels(chart, angle, min_area, trim_spurs, False, local=True))
    if split_returns:
        for half in _split_returns(part, used, min_area):
            yield from _panels(half, angle, min_area, trim_spurs, False)


def panel_regions(mesh, min_area, crease_deg=10., *, trim_spurs=True, split_returns=False):
    """Yield disjoint shallow panels at least `min_area` in area.

    Input is an oriented triangle mesh. Stop at sharp edges and at gradual
    returns turning further from a quadratic crown than `crease_deg`.
    By default remove single-triangle spurs along the resulting cut.
    With `split_returns`, split unused regions of at least twice the
    minimum area once by surface normal and try the same crown test on
    each connected piece. Already extracted panels stay intact.
    """
    yield from _extract(mesh, min_area, crease_deg, trim_spurs, split_returns)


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


def _extract(mesh, min_area, crease_deg, trim_spurs, split_returns, extras=None):
    from .exterior import _weld

    if not np.isfinite(min_area) or min_area <= 0 or not 0 < crease_deg < 90:
        raise ValueError("expected a positive minimum area and crease angle between 0 and 90 degrees")
    if mesh.is_empty:
        return
    m = _weld(mesh.copy())
    m.update_faces(m.area_faces > 0)
    angle = np.radians(crease_deg)
    links = m.face_adjacency[m.face_adjacency_angles < angle]
    for mask in _region_masks(m, links, min_area):
        part = m.submesh([mask], append=True, repair=False)
        yield from _panels(part, angle, min_area, trim_spurs, split_returns, extras)


def fit_trimmed_panel(mesh, rms_tolerance, poles=(10, 10)):
    """Return a quintic support and its Class A trimmed face.

    If the trimmed comb ripples, try one fewer pole in both directions
    down to a single quintic span. Keep the same vertices, trim triangles
    and vertex RMS limit throughout. A change of knot spacing can remove
    a local oscillation even when the next smaller net misses the budget.
    """
    from . import surfacing as S, turned

    surface = S.fit_scattered_panel(mesh.vertices, rms_tolerance, poles)
    face = S.trim_panel(surface, mesh.faces)
    report = turned.grade(face, "A")
    if report["pass"]:
        return surface, face
    if any(f["metric"] == "wiggle" for f in report["failures"]):
        nu, nv = poles
        for i in range(1, min(nu, nv) - 5):
            try:
                candidate = S.fit_scattered_panel(mesh.vertices, rms_tolerance, (nu-i, nv-i))
                trim = S.trim_panel(candidate, mesh.faces)
            except ValueError:
                continue
            if turned.grade(trim, "A")["pass"]:
                return candidate, trim
    raise ValueError(f"trimmed panel failed Class A: {report['failures']}")
