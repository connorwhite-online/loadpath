"""Does an area that reads as flat come out as one true plane?

    python -m loadpath.flatfaces part.stl|part.step     exit 1 if a flat is a patchwork

A mounting face, a seat, a lid or a shell wall that is meant to be flat has one plane. Ours can come out as many pieces a few
hundredths to a few tenths of a millimetre off each other, joined by shallow ramps: each piece passes a strength or an edge check,
and in raking light or zebra stripes the face is a patchwork. `flat_faces` finds the areas that read as flat, on a mesh or a STEP, and
says of each: how many STEP faces (on a mesh: flat pieces) it is made of, how far it is from its own plane, and the largest step
between neighbouring pieces.

How an area is found: facets that face within TILT of one direction and lie within BAND of one plane, joined to each other. An area
counts as flat when most of it (FLAT) faces within 2 degrees of that plane, so a rounded body does not. Drawn steps are not joined by facets that
face the same way (their riser stands across), so a recess is its own area. Left out of the reading: the outermost RIM of every
area; a strip of up to ROUND from its edge that leans away from the plane without a break, which is an edge round or a fillet; and,
in a STEP, any face that runs on out of the area.

What is not failed: a gentle crown. A lid drawn with a large radius reads as flat to this and is not; the smooth quadric nearest the
area is taken out before the step is read, and an area that is one STEP face is never a patchwork. Nor are a few large faces that
meet each other at a shallow angle (`_drawn`): a designer's taper. Read on 23 designers' STEP files, no area fails (issue #221).
The indexed plane search was checked against exhaustive scans on stepped and crowned slabs, tied planes and the reopened
Carrera panels. The compiled box and leaf tests were compared to direct facet scans on rotated and translated planes.
Direct neighbour walks were checked against sparse connected components on the Carrera and on curved and disconnected meshes.
Local step readings were checked before rounding against the dense fits on both Carrera flats and against direct fits on uneven grids.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

TILT = 12.0          # degrees off the plane a facet may lean and still be on a ramp between two pieces of one face
BAND = 0.35          # mm off the plane: over the 0.2 to 0.3 mm our two-level faces were apart (issue #221), under a drawn 0.4 mm layer
FLAT = 0.6           # share of an area that must face within LEVEL degrees of its plane
LEVEL = 2.0
RIM = 1.0            # mm at an area's edge where rounds and fillets begin
ROUND = 4.0          # mm: the widest strip along an edge taken for a round: an arc leaves BAND or TILT within BAND / tan(TILT / 2) = 3.3
LEAST = 40.0         # mm2: smaller areas are not read
STEP = 0.01          # mm between neighbouring pieces a finger and a zebra stripe find (issue #221's limit)
NEAR = 2.0           # mm: neighbouring
DRAWN = 0.05         # share of an area over which a piece is large enough to have been drawn
PITCH = 0.4          # mm between readings
PIECE = 1.0          # mm2: a mesh's flat piece smaller than this is a facet of a ramp, not a piece


def _plane(P, w):
    c = (w[:, None] * P).sum(0) / w.sum()
    _, _, vt = np.linalg.svd((P - c) * np.sqrt(w)[:, None], full_matrices=False)
    return c, vt[2]


def _seeds(N, A, C, free, scale):
    """Visit the heaviest remaining plane bin, breaking ties in key order."""
    import heapq

    i = np.flatnonzero(free)
    if A[i].sum() < LEAST:
        return
    d = np.einsum("ij,ij->i", N[i], C[i])
    key = np.c_[np.round(N[i] / 0.05), np.round(d / BAND)].astype(np.int64) + int(2 * scale / BAND) + 100
    direction = (key[:, 0] * 256 + key[:, 1]) * 256 + key[:, 2]
    # The initial radix preserves the order of surviving keys unless
    # packing can overflow. In that case retain the original live radix.
    m = int(key.max()) + 1
    if key.min() < 0 or (256**2 + 256 + 1) * m**2 > np.iinfo(np.int64).max:
        live = np.arange(len(i))
        while A[i[live]].sum() >= LEAST:
            packed = direction[live] * (key[live].max() + 1) + key[live, 3]
            _, inv = np.unique(packed, return_inverse=True)
            area = np.bincount(inv, A[i[live]])
            if area.max() < 0.1 * LEAST:
                return
            yield i[live[inv == area.argmax()]]
            live = live[free[i[live]]]
        return

    _, labels = np.unique(direction * m + key[:, 3], return_inverse=True)
    area = np.bincount(labels, A[i])
    groups = i[np.argsort(labels, kind="stable")]
    ends = np.r_[0, np.cumsum(np.bincount(labels))]
    queue = [(-area[j], j) for j in np.flatnonzero(area >= 0.1 * LEAST)]
    heapq.heapify(queue)
    large = list(i[A[i] >= LEAST])
    # Once the large facets are gone, look for a block with enough
    # smaller ones. Balance block size and number of blocks at about
    # sqrt(n). A power of two makes each share of LEAST exact.
    needed = 1 << (len(A).bit_length() // 2)
    start = 0
    while queue:
        _, j = heapq.heappop(queue)
        group = groups[ends[j]:ends[j+1]]
        k = group[free[group]]
        if not len(k):
            continue
        # Removals can only lower a bin's weight. Rescore the leader in
        # original facet order to preserve exact ties after partial removal.
        if len(k) < len(group):
            weight = np.bincount(np.zeros(len(k), dtype=int), A[k])[0]
            if weight < 0.1 * LEAST:
                continue
            if queue and (-weight, j) > queue[0]:
                heapq.heappush(queue, (-weight, j))
                continue
        # One unclaimed large facet proves enough total area remains.
        while large and not free[large[-1]]:
            large.pop()
        if not large:
            # Claims only remove facets. Recheck a successful block,
            # retire a failed one and keep the original sum as fallback.
            while start < len(A):
                block = slice(start, start + 2 * needed)
                if np.count_nonzero(free[block] & (A[block] >= LEAST / needed)) >= needed:
                    break
                start = block.stop
            else:
                if A[free].sum() < LEAST:
                    return
        yield k


@lru_cache(maxsize=1)
def _plane_kernel():
    """Expand surviving boxes directly, without gathering their rows."""
    from .raster import njit

    @njit(cache=True)
    def expand(ids, centres, radii, count, width, n, offset, tilt, band):
        x, y, z = n
        ax, ay, az = abs(x), abs(y), abs(z)
        out = np.empty(min(len(ids) * width, count), dtype=np.intp)
        end = 0
        for i in ids:
            p = centres[i]
            angle = p[3]*x + p[4]*y + p[5]*z
            distance = abs(p[0]*x + p[1]*y + p[2]*z - offset)
            if len(radii):
                r = radii[i]
                angle += r[3]*ax + r[4]*ay + r[5]*az
                distance -= r[0]*ax + r[1]*ay + r[2]*az
            if angle >= tilt and distance <= band:
                for j in range(i*width, min((i+1)*width, count)):
                    out[end] = j
                    end += 1
        return out[:end]

    return expand if hasattr(expand, "py_func") else None


def _plane_index(T, N, C, scale):
    """Bound the first vertex and normal of spatially adjacent facets."""
    from scipy.spatial import cKDTree

    tree = cKDTree(C)
    order, width = tree.indices, tree.leafsize
    low = high = np.column_stack((T[order, 0], N[order]))
    # Compilation cost exceeded the savings on the elbow and saddle
    # (up to three reductions). Keep shallow trees on the NumPy path.
    expand = _plane_kernel() if len(T) > width**4 and T.dtype == N.dtype == np.float64 else None
    # At the leaves each box is a single vertex and normal with zero
    # radius. Cull these before sorting and testing all three vertices.
    levels = [(low, low[:0], len(low), 1)] if expand is not None else []
    while len(low) > width:
        rows = np.arange(0, len(low), width)
        count = len(low)
        low, high = np.minimum.reduceat(low, rows), np.maximum.reduceat(high, rows)
        levels.append(((low + high)/2, (high - low)/2, count, width))
    children = np.arange(width)
    # Bound roundoff in the box test (centre and radius, two dot
    # products and the projected offset) in units of coordinate scale.
    # Keep the strict facet tests at the original tolerances.
    eps = 16 * np.finfo(float).eps

    def candidates(free, c, n, cos):
        ids = np.arange(len(low))
        offset = c @ n
        size = np.abs(n)
        for centres, radii, count, step in reversed(levels):
            if expand is not None:
                ids = expand(ids, centres, radii, count, step, n, offset, cos - eps, BAND + scale*eps)
            else:
                p, r = centres[ids], radii[ids]
                keep = (p[:, 3:] @ n + r[:, 3:] @ size >= cos - eps) & (
                    np.abs(p[:, :3] @ n - offset) <= BAND + r[:, :3] @ size + scale*eps)
                ids = (ids[keep, None]*width + children).ravel()
                ids = ids[ids < count]
            if not len(ids):
                return ids
        ids = order[ids]
        ids = ids[free[ids]]
        dot = N[ids] @ n
        # At a strict threshold BLAS may round a shorter matrix product
        # differently. Replay the original product in that case.
        if (np.abs(dot - cos) <= eps).any():
            return np.flatnonzero(free & (N @ n > cos))
        return np.sort(ids[dot > cos])

    return candidates


@lru_cache(maxsize=1)
def _component_kernel():
    """Label the induced subgraph directly on the mesh's symmetric neighbour table."""
    from .raster import njit

    @njit(cache=True)
    def components(on, beside, at):
        labels = np.empty(len(on), dtype=np.intp)
        queue = np.empty_like(on)
        for i, facet in enumerate(on):
            at[facet] = i
        # Seed in facet order so area ties still favour the first component.
        # Clear each slot when enqueued, leaving at empty for the next plane.
        count = 0
        for facet in on:
            if at[facet] < 0:
                continue
            labels[at[facet]] = count
            at[facet] = -1
            queue[0] = facet
            head, tail = 0, 1
            while head < tail:
                for other in beside[queue[head]]:
                    j = at[other]
                    if j >= 0:
                        labels[j] = count
                        at[other] = -1
                        queue[tail] = other
                        tail += 1
                head += 1
            count += 1
        return labels

    return components if hasattr(components, "py_func") else None


def _sparse_labels(on, beside, at):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    at[on] = np.arange(len(on))
    e = at[beside[on]]
    row, col = np.nonzero(e >= 0)
    at[on] = -1
    return connected_components(coo_matrix((np.ones(len(row)), (row, e[row, col])), shape=(len(on),) * 2), directed=False)[1]


def _areas(mesh):
    """Facet groups that read as flat: [(facets, point, normal)], largest first."""
    label, trials = _sparse_labels, 0
    N, A, C = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces), np.asarray(mesh.triangles_center)
    T, adj = np.asarray(mesh.triangles), np.asarray(mesh.face_adjacency)
    free, out = A > 1e-9, []
    # each facet's neighbours, three at most on a closed mesh (padded with itself)
    ends = np.r_[adj, adj[:, ::-1]]
    ends = ends[np.argsort(ends[:, 0], kind="stable")]
    slot = np.arange(len(ends)) - np.searchsorted(ends[:, 0], ends[:, 0])
    beside = np.repeat(np.arange(len(N))[:, None], max(int(slot.max(initial=0)) + 1, 1), axis=1)
    beside[ends[:, 0], slot] = ends[:, 1]
    at = np.full(len(N), -1)
    cos, scale = np.cos(np.radians(TILT)), float(np.abs(mesh.bounds).max()) + 1.0
    # Building the spatial index costs O(n log n). Start with scans so
    # a box with just a few planes never has to pay that cost.
    scans = len(N).bit_length()
    candidates = None
    for k in _seeds(N, A, C, free, scale):
        c, n = _plane(C[k], A[k]) if len(k) > 2 else (C[k[0]], N[k[0]])
        n = n if n @ N[k[0]] > 0 else -n
        got = None
        for _ in range(6):
            if scans:
                scans -= 1
                on = np.flatnonzero(free & (N @ n > cos))
            else:
                if candidates is None:
                    candidates = _plane_index(T, N, C, scale)
                on = candidates(free, c, n, cos)
            on = on[np.abs((T[on] - c) @ n).max(1) < BAND]
            if A[on].sum() < 0.1 * LEAST:
                break
            # Compiling the walk took 0.33 s and saved about 170 us per
            # trial on small graphs. Spare short checks that startup cost.
            trials += 1
            if trials == 2000:
                label = _component_kernel() or label
            lab = label(on, beside, at)
            new = on[lab == np.bincount(lab, A[on]).argmax()]
            if got is not None and len(new) == len(got) and (new == got).all():
                break
            got = new
            # the plane most of it lies on, not the mean of its levels: the facets nearest level weigh in
            lev = got[N[got] @ n > np.cos(np.radians(LEVEL))]
            lev = lev if A[lev].sum() > 0.2 * A[got].sum() else got
            h = (C[lev] - c) @ n
            o = np.argsort(h)
            mid = h[o][np.searchsorted(np.cumsum(A[lev][o]), 0.5 * A[lev].sum())]
            nn = (A[lev][:, None] * N[lev]).sum(0)
            n = nn / np.linalg.norm(nn)
            c = C[lev][np.abs(h - mid).argmin()]
        if got is None:
            free[k] = False
            continue
        free[got] = False
        free[k] = False
        if A[got].sum() >= LEAST and A[got][N[got] @ n > np.cos(np.radians(LEVEL))].sum() >= FLAT * A[got].sum():
            out.append((got, c, n))
    return sorted(out, key=lambda x: -A[x[0]].sum())


def _pieces(mesh, facets):
    """Coplanar groups of a mesh's facets: a label per facet."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    at = np.full(len(mesh.faces), -1)
    at[facets] = np.arange(len(facets))
    adj, ang = np.asarray(mesh.face_adjacency), np.asarray(mesh.face_adjacency_angles)
    e = at[adj[(at[adj] >= 0).all(1) & (ang < np.radians(0.05))]]
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(facets),) * 2), directed=False)[1]


def flat_faces(mesh, least=LEAST) -> dict:
    """{"ok", "flats": [{"area", "at", "normal", "pieces", "flatness", "step", "stepAt", "ok"}], "worst"} of a trimesh. A mesh from
    `step.shape_to_trimesh` is read by its STEP faces, any other by its flat pieces."""
    from scipy.spatial import cKDTree

    A, C = np.asarray(mesh.area_faces), np.asarray(mesh.triangles_center)
    brep = mesh.metadata.get("brepFace")
    whole = np.bincount(brep, A) if brep is not None else None
    adj, edges = np.asarray(mesh.face_adjacency), np.asarray(mesh.face_adjacency_edges)
    V, rows = np.asarray(mesh.vertices), []
    for facets, c, n in _areas(mesh):
        if A[facets].sum() < least:
            continue
        if brep is not None:
            # A face running out of this area cannot supply a core point.
            # If none can, there is no rim or local step to sample.
            f, piece = np.unique(np.asarray(brep)[facets], return_inverse=True)
            held_face = np.bincount(piece, A[facets]) > 0.9 * whole[f]
            if not held_face.any():
                continue
        inside = np.zeros(len(A), bool)
        inside[facets] = True
        rim = V[edges[inside[adj].sum(1) == 1]].reshape(-1, 2, 3)
        # points on the rim close enough that none is missed
        k = np.maximum(1, np.ceil(np.linalg.norm(rim[:, 1] - rim[:, 0], axis=1) / (0.5 * RIM)).astype(int)) if len(rim) else []
        rim = np.concatenate([a + np.linspace(0, 1, q + 1)[:, None] * (b - a) for (a, b), q in zip(rim, k)]) if len(rim) else rim.reshape(-1, 3)
        # read at points spread over the area, not at its corners: a large facet is one corner's worth otherwise
        P, on = _spread(mesh, facets, PITCH)
        P, i = _thin(P, PITCH)
        on = on[i]
        core = np.ones(len(P), bool)
        if len(rim):
            t = cKDTree(rim)
            core = (t.query(P, distance_upper_bound=RIM)[0] >= RIM) & ~_round(mesh, inside, n, t)[facets][on]
        if brep is not None:
            core &= held_face[piece][on]
        else:
            piece = _pieces(mesh, facets)
        P, on = P[core], on[core]
        row = {"area": round(float(A[facets].sum()), 1), "at": np.round(c, 2).tolist(), "normal": np.round(n, 4).tolist()}
        held = np.bincount(piece[on], minlength=piece.max() + 1) if len(on) else np.zeros(1)
        area = np.bincount(piece, A[facets])
        count = held > 0
        if brep is None and (count & (area > PIECE)).any():
            count &= area > PIECE
        row["pieces"] = int(count.sum())
        if len(P) < 10:
            continue
        h = (P - c) @ n
        x = np.linalg.svd(np.eye(3) - np.outer(n, n))[0][:, :2]
        uv = (P - P.mean(0)) @ x
        scale = max(float(np.abs(uv).max()), 1e-9)
        uv /= scale
        Q = np.c_[np.ones(len(uv)), uv, uv[:, :1] ** 2, uv[:, :1] * uv[:, 1:], uv[:, 1:] ** 2]
        tilt = Q[:, :3] @ np.linalg.lstsq(Q[:, :3], h, rcond=None)[0]
        crown = Q @ np.linalg.lstsq(Q, h, rcond=None)[0]
        flat = h - tilt if np.ptp(h - tilt) < np.ptp(h) else h
        row["flatness"] = round(float(np.ptp(flat)), 4)
        rest = h - crown if np.ptp(h - crown) < np.ptp(h) else h
        local = _local(np.c_[uv * scale, rest])
        j = int(np.argmax(local))
        row["step"], row["stepAt"] = round(float(local[j]), 4), np.round(P[j], 2).tolist()
        row["ok"] = bool(row["step"] <= STEP or _drawn(P, h, piece[on], brep is not None))
        rows.append(row)
    bad = [r for r in rows if not r["ok"]]
    worst = max(bad, key=lambda r: r["area"] * r["step"]) if bad else None
    return {"ok": not bad, "limit": STEP, "flats": rows, "worst": worst, "patchworkArea": round(sum(r["area"] for r in bad), 1),
            "flatArea": round(sum(r["area"] for r in rows), 1)}


def _drawn(P, h, piece, faces):
    """Whether an area is a few large pieces meeting each other: STEP `faces` (one, or a finger's 1.5 degree taper), or true planes."""
    held = np.bincount(piece)
    big = np.flatnonzero(held >= DRAWN * len(piece))
    if held[big].sum() < 0.99 * len(piece):
        return False
    if faces or len(big) == 1:
        return True
    for b in big:
        k = piece == b
        Q = np.c_[np.ones(k.sum()), P[k]]
        if np.ptp(h[k] - Q @ np.linalg.lstsq(Q, h[k], rcond=None)[0]) > STEP:
            return False
    return True


def _round(mesh, inside, n, rim):
    """Facets of an area on a strip that leaves its plane at the edge (a round, a fillet): leaning over a degree, within ROUND of
    the edge, joined to it by others like them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lean = inside & (np.asarray(mesh.face_normals) @ n < np.cos(np.radians(0.5 * LEVEL)))
    k = np.flatnonzero(lean)
    lean[k] = rim.query(np.asarray(mesh.triangles_center)[k], distance_upper_bound=ROUND)[0] < ROUND
    adj = np.asarray(mesh.face_adjacency)
    e = adj[lean[adj].all(1)]
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(lean),) * 2), directed=False)[1]
    edge = np.zeros(len(lean), bool)
    out = adj[inside[adj].sum(1) == 1]
    edge[out[inside[out]]] = True
    return lean & np.isin(lab, lab[lean & edge])


def _local(uvh, chunk=1024):
    """How far the surface leaves its own local plane within NEAR of each reading: the spread of heights there once the plane through
    them is out. A step or a ridge stays; the slope of a long gentle wave does not count as one."""
    from scipy.spatial import cKDTree

    out, t = np.zeros(len(uvh)), cKDTree(uvh[:, :2])
    # One column of 125 neighbours per reading fits in 1 MiB per batch.
    # Gather each coordinate once, with a zero for the tree's missing index.
    pad = np.zeros((3, len(uvh) + 1), dtype=np.result_type(uvh, np.float64))
    pad[:, :-1] = uvh.T
    for a in range(0, len(uvh), chunk):
        b = uvh[a:a + chunk]
        k = t.query(b[:, :2], k=min(int(5 * (NEAR / PITCH) ** 2), len(uvh)), distance_upper_bound=NEAR)[1]
        ok = k < len(uvh)
        X = np.empty(k.shape + (3,), dtype=pad.dtype)
        X[..., 0] = ok
        for i in range(2):
            X[..., i + 1] = ok * (np.take(pad[i], k) - b[:, None, i])
        h = ok * (np.take(pad[2], k) - b[:, None, 2])
        M = np.einsum("ijk,ijl->ikl", X, X) + 1e-9 * np.eye(3)
        r = h - np.einsum("ijk,ik->ij", X, np.linalg.solve(M, np.einsum("ijk,ij->ik", X, h)[..., None])[..., 0])
        out[a:a + chunk] = np.where(ok, r, -np.inf).max(1) - np.where(ok, r, np.inf).min(1)
    return out


def _thin(P, pitch):
    """One of the points in each cell of a grid: a fine mesh has more facets than readings, and the same area counts the same."""
    i = np.unique(np.floor(P / pitch).astype(np.int64), axis=0, return_index=True)[1]
    return P[i], i


def _spread(mesh, facets, pitch):
    """Points about `pitch` mm apart over the facets, at least one on each over a hundredth of a pitch cell: (points, index into `facets`)."""
    A = np.asarray(mesh.area_faces)[facets]
    k = np.maximum(np.ceil(np.sqrt(2.0 * A) / pitch).astype(int), 1)
    T, P, on = np.asarray(mesh.triangles)[facets], [], []
    for q in np.unique(k):
        i = np.flatnonzero((k == q) & (A > 0.01 * pitch * pitch))
        if not len(i):
            continue
        a, b = np.meshgrid(np.arange(q), np.arange(q), indexing="ij")
        a, b = a[a + b < q], b[a + b < q]
        w = np.c_[(a + 1 / 3) / q, (b + 1 / 3) / q]
        w = np.c_[w, 1 - w.sum(1)]
        P.append(np.einsum("kj,ijl->ikl", w, T[i]).reshape(-1, 3))
        on.append(np.repeat(i, len(w)))
    return (np.concatenate(P), np.concatenate(on)) if P else (np.zeros((0, 3)), np.zeros(0, int))


def flat_shape(shape) -> dict:
    """`flat_faces` of an OpenCascade shape, by its faces."""
    from .step import shape_to_trimesh

    return flat_faces(shape_to_trimesh(shape, deflection=0.01, angle=0.1))


def read(path) -> dict:
    """`flat_faces` of an STL or a STEP file."""
    if str(path).lower().endswith((".step", ".stp")):
        from .step import read_step

        return flat_shape(read_step(path))
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    mesh.merge_vertices()
    return flat_faces(mesh)


def main(argv=None) -> int:
    import argparse
    import json

    a = argparse.ArgumentParser(prog="python -m loadpath.flatfaces", description=__doc__.splitlines()[0])
    a.add_argument("part")
    rep = read(a.parse_args(argv).part)
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
