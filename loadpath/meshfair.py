"""Fair the generated free surfaces of a delivered part, nothing else.

Marching cubes + 25 Laplacian passes leave ripples on struts at about the design grid's
pitch (a few 0.1 mm, invisible in a shaded view, plain under zebra stripes). `fair_mesh`
low-passes the surface (Taubin: no shrink) and clips each vertex's shift to a cap:

    cap_i = max_move * smoothstep((d_i - hold) / blend)

where d_i is the vertex's distance to the nearest drawn face, bore, seat or keep-out
(`shapes`: anything with `.sdf`, as `study.preserve` / `study.keep_out` regions hold). Inside
`hold` the vertex is pinned exactly; the cap rises to `max_move` over `blend` mm, so drawn
faces stay exact and the faired skin meets them with a smooth blend. The bound is exact
(the report's maxMove <= max_move); it is not a volume-preserving filter, so the caller
re-runs mass, wall and strength on the result (see tests/test_meshfair.py for the checks).

`fair_mesh` is a graph low-pass: its reach is set by passes x edge length, and on the wrist link's
irregular 0.8 mm mesh it left the 4-5 mm beading on struts (refining the mesh did not help either).
`fair_axial` takes that off: on each rod-like patch it fits the surface height over the axis
+- `win` mm (a quadratic in axial and circumferential offsets, so a curved strut does not shrink)
and moves the vertex to the fit, clipped by the same cap, then restores the volume with a uniform
normal offset. Checked on
the robot-arm wrist link (35 g, MJF): 0.3 mm cap, mass unchanged, SF 5.20 against 5.10 before,
keep-out intrusion 0.007 mm3, drawn faces exact, struts clean under glossy shading.

Assumption: uniform graph Laplacian; on a very uneven mesh a vertex may slide along the
surface, which the cap bounds too. Not a bound on wall thickness: re-run verify (mass, SF, walls). """
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _graph_laplacian(n, edges):
    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n)).tocsr()
    d = np.asarray(A.sum(1)).ravel()
    return sp.identity(n) - sp.diags(1.0 / np.maximum(d, 1)) @ A


def free_distance(vertices, shapes):
    """Distance of each vertex to the nearest surface of `shapes` (0 where there are none: inf)."""
    d = np.full(len(vertices), np.inf)
    for sh in shapes:
        d = np.minimum(d, np.abs(sh.sdf(np.asarray(vertices, float))))
    return d


def thickness(mesh):
    """Material straight behind each vertex (mm): the nearest of its faces' inward rays."""
    at = mesh.triangles_center - 1e-4 * mesh.face_normals
    loc, ray, _ = mesh.ray.intersects_location(at, -mesh.face_normals, multiple_hits=False)
    t = np.full(len(at), np.inf)
    np.minimum.at(t, ray, np.linalg.norm(loc - at[ray], axis=1))
    out = np.full(len(mesh.vertices), np.inf)
    np.minimum.at(out, mesh.faces.ravel(), np.repeat(t, 3))
    return out


def _necks(vertices, t):
    """The thinnest the part is within each vertex's own thickness of it: a
    member's neck, which carries what the member carries."""
    from scipy.spatial import cKDTree
    low, tree = t.copy(), cKDTree(vertices)
    for i in np.argsort(t):                       # thinnest first: each claims what lies within its reach once
        if not np.isfinite(t[i]):
            break
        near = np.asarray(tree.query_ball_point(vertices[i], t[i]), int)
        low[near] = np.minimum(low[near], t[i])
    return low


NECK = 0.95    # a neck may read this much thinner: a ray through moved facets lands a little off its old spot


def fair_mesh(mesh, shapes=(), max_move=0.15, hold=0.6, blend=3.0, passes=150, lamb=0.5, nu=None, keep_necks=True):
    """Faired copy of trimesh `mesh` and a report. `max_move`: mm any vertex may move;
    `hold`/`blend`: mm from a drawn surface that vertices are pinned / ramp to the full cap.

    The low-pass is Taubin's (shrink step `lamb`, inflate step `nu`, `passes` pairs), so a rod
    keeps its radius while ripples a few edges long come off; a thin-plate (bi-Laplacian)
    minimiser was tried first and spent the cap on shrinking rods (a ripple of 0.05 mm on a
    1.5 mm rod fell to 0.72 of its spread at the optimum, the rest of the budget went into
    shrinking the rod). Each vertex's shift to the filtered surface is clipped to its cap. `keep_necks`: no
    member ends up thinner than its own thinnest place was (`_necks`)."""
    if max_move <= 0:
        raise ValueError("max_move must be positive")
    import trimesh
    x0 = np.asarray(mesh.vertices, float).copy()
    n = len(x0)
    d = free_distance(x0, shapes)
    t = np.clip((d - hold) / max(blend, 1e-9), 0.0, 1.0)
    cap = max_move * t * t * (3 - 2 * t)
    A = sp.identity(n) - _graph_laplacian(n, mesh.edges_unique)     # row-stochastic neighbour mean
    def run(nu_):
        x = x0.copy()
        for _ in range(passes):
            x = x + lamb * (A @ x - x)
            x = x - nu_ * (A @ x - x)
        e = x - x0                                # clipped to the caps: the volume it leaves is what counts
        r = np.linalg.norm(e, axis=1, keepdims=True)
        return x0 + e * np.minimum(1.0, cap[:, None] / np.maximum(r, 1e-300))
    v0 = float(mesh.volume)
    if nu is None:
        # nu in [lamb, 0.55]: the inflate step that leaves the volume alone (thin struts, a few edges
        # across, inflate under the textbook 0.53 and shrink under lamb: bisect between them)
        lo, hi = 0.47, 0.56
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            vol = trimesh.Trimesh(run(mid), mesh.faces, process=False).volume
            lo, hi = (mid, hi) if vol < v0 else (lo, mid)
        nu = 0.5 * (lo + hi)
    z = run(nu)
    out = mesh.copy()
    out.vertices = z
    held = 0
    if keep_necks:
        # crests may go, a neck may not get thinner: where one does, the moves round it halve till it
        # does not. On the 3D bridge benchmark's optimized field a 0.1 mm cap otherwise parted a link
        t0 = thickness(mesh)
        low = _necks(x0, t0)
        cap0 = cap.copy()
        tree = None
        for step in range(8):
            t1 = thickness(out)
            thin = np.flatnonzero((t1 < NECK * low) & (cap > 0))
            if not len(thin):
                break
            if tree is None:
                from scipy.spatial import cKDTree
                tree = cKDTree(x0)
            near = np.unique(np.concatenate(tree.query_ball_point(x0[thin], np.minimum(low[thin], 3.0) + 1e-9)).astype(int))
            cap[near] = 0.5 * cap[near] if step < 5 else 0.0
            z = run(nu)
            out.vertices = z
        held = int((cap < cap0).sum())
    move = np.linalg.norm(z - x0, axis=1)
    rep = {"maxMove": float(move.max()), "p99Move": float(np.percentile(move, 99)), "meanMove": float(move.mean()),
           "pinned": int((cap <= 1e-9).sum()), "free": int((cap >= max_move * 0.999).sum()),
           "nu": float(nu), "heldAtNecks": held, "atCap": float((move[cap > 0] >= 0.98 * cap[cap > 0]).mean()) if (cap > 0).any() else 0.0,
           "volumeBefore": float(mesh.volume), "volumeAfter": float(out.volume)}
    return out, rep


def fair_axial(mesh, shapes=(), max_move=0.3, hold=1.6, blend=3.0, win=6.0, sigma_axial=3.5,
               sigma_around=0.7, rod_radius=3.0):
    """(faired copy, report): rod-like free surface patches replaced by their local fit along the
    axis, see the module docstring. A vertex is rod-like when the normals within `rod_radius` mm
    spread over a plane (smallest covariance eigenvalue < 6% of the sum, second > 25%); its axis is
    that smallest eigenvector. Moves are clipped to the same cap as `fair_mesh`
    (cap = max_move * smoothstep((d - hold) / blend); `hold` is larger because the fit is not
    anchored to drawn faces). Volume is restored by a uniform offset of the moved vertices."""
    import trimesh
    from scipy.spatial import cKDTree

    V = np.asarray(mesh.vertices, float)
    N = np.asarray(mesh.vertex_normals, float)
    n = len(V)
    d = free_distance(V, shapes)
    t = np.clip((d - hold) / max(blend, 1e-9), 0.0, 1.0)
    cap = max_move * t * t * (3 - 2 * t)
    tree = cKDTree(V)
    near = tree.query_ball_point(V, rod_radius)
    wide = tree.query_ball_point(V, win)
    delta = np.zeros(n)
    rod = np.zeros(n, bool)
    for i in range(n):
        if cap[i] <= 1e-9:
            continue
        q = N[near[i]]
        w, ev = np.linalg.eigh(q.T @ q / len(q))
        if w[0] / w.sum() > 0.06 or w[1] / w.sum() < 0.25:
            continue
        ax = ev[:, 0]
        ni = N[i]
        circ = np.cross(ax, ni)
        circ /= np.linalg.norm(circ) + 1e-12
        j = np.array(wide[i])
        off = V[j] - V[i]
        s_, c_, y_ = off @ ax, off @ circ, off @ ni
        wt = np.exp(-s_ ** 2 / (2 * sigma_axial ** 2) - c_ ** 2 / (2 * sigma_around ** 2)) * (N[j] @ ni > 0.8)
        if wt.sum() < 30 or (wt * np.abs(s_)).sum() / wt.sum() < 0.8:      # too few, or only on one side
            continue
        basis = np.stack([np.ones_like(s_), s_, s_ * s_, c_, c_ * c_, s_ * c_], 1)
        sw = np.sqrt(wt)
        coef = np.linalg.lstsq(basis * sw[:, None], y_ * sw, rcond=None)[0]
        delta[i] = np.clip(coef[0], -cap[i], cap[i])
        rod[i] = True
    moved = V + N * delta[:, None]
    v0 = float(mesh.volume)
    lo, hi = -0.1, 0.1
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        vol = trimesh.Trimesh(moved + N * (mid * rod)[:, None], mesh.faces, process=False).volume
        lo, hi = (mid, hi) if vol < v0 else (lo, mid)
    out = trimesh.Trimesh(moved + N * (mid * rod)[:, None], mesh.faces, process=False)
    shift = np.linalg.norm(out.vertices - V, axis=1)
    return out, {"rodVertices": int(rod.sum()), "vertices": n, "maxMove": float(shift.max()),
                 "rmsDelta": float(delta[rod].std()) if rod.any() else 0.0, "volumeOffset": float(mid),
                 "volumeBefore": v0, "volumeAfter": float(out.volume)}
