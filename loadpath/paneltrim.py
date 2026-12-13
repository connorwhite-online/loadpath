"""Extract shallow triangle sheets for fit_scattered_panel and trim_panel.

A narrow return can turn through a whole right angle in sub-crease steps.
Use the normal of the area-weighted quadratic crown (the zero-jerk limit)
to separate these returns from the visible panel. Checked on a perforated
sheet and PlayCanvas Carrera bodywork. All distances are in source units.
"""
import numpy as np


def _regions(mesh, links, min_area, mask=None):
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
        yield mesh.submesh([labels == idx], append=True, repair=False)


def _crown(mesh, angle, trim_spurs):
    """Compare the triangle normal with the crown at the same centroid."""
    p, w = mesh.triangles_center, mesh.area_faces
    d = p - np.average(p, axis=0, weights=w)
    axes = np.linalg.svd(d * np.sqrt(w[:, None]), full_matrices=False)[2]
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


def panel_regions(mesh, min_area, crease_deg=10., *, trim_spurs=True):
    """Yield disjoint shallow panels at least `min_area` in area.

    Input is an oriented triangle mesh. Stop at sharp edges and at gradual
    returns turning further from a quadratic crown than `crease_deg`.
    By default remove single-triangle spurs along the resulting cut.
    """
    from .exterior import _weld

    if not np.isfinite(min_area) or min_area <= 0 or not 0 < crease_deg < 90:
        raise ValueError("expected a positive minimum area and crease angle between 0 and 90 degrees")
    if mesh.is_empty:
        return
    m = _weld(mesh.copy())
    m.update_faces(m.area_faces > 0)
    angle = np.radians(crease_deg)
    links = m.face_adjacency[m.face_adjacency_angles < angle]
    for part in _regions(m, links, min_area):
        if len(part.vertices) < 6 or len(part.faces) < 3:
            continue
        keep = _crown(part, angle, trim_spurs)
        adj = part.face_adjacency
        for patch in _regions(part, adj[keep[adj].all(axis=1)], min_area, keep):
            if len(patch.vertices) >= 6:
                yield patch
