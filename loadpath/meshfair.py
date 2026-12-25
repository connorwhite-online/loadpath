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


RHO = 0.02     # ADMM penalty as a share of the mean energy diagonal: low = fast progress to the capped minimum


def fair_mesh(mesh, shapes=(), max_move=0.15, hold=0.6, blend=3.0, passes=150, lamb=0.5, nu=None):
    """Faired copy of trimesh `mesh` and a report. `max_move`: mm any vertex may move;
    `hold`/`blend`: mm from a drawn surface that vertices are pinned / ramp to the full cap.

    The low-pass is Taubin's (shrink step `lamb`, inflate step `nu`, `passes` pairs), so a rod
    keeps its radius while ripples a few edges long come off; a thin-plate (bi-Laplacian)
    minimiser was tried first and spent the cap on shrinking rods (a ripple of 0.05 mm on a
    1.5 mm rod fell to 0.72 of its spread at the optimum, the rest of the budget went into
    shrinking the rod). Each vertex's shift to the filtered surface is clipped to its cap."""
    if max_move <= 0:
        raise ValueError("max_move must be positive")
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
    import trimesh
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
    move = np.linalg.norm(z - x0, axis=1)
    rep = {"maxMove": float(move.max()), "p99Move": float(np.percentile(move, 99)), "meanMove": float(move.mean()),
           "pinned": int((cap <= 1e-9).sum()), "free": int((cap >= max_move * 0.999).sum()),
           "nu": float(nu), "atCap": float((move[cap > 0] >= 0.98 * cap[cap > 0]).mean()) if (cap > 0).any() else 0.0,
           "volumeBefore": float(mesh.volume), "volumeAfter": float(out.volume)}
    return out, rep
