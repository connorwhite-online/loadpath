"""Fair a SubD cage without moving the surface more than a stated distance.

Ripples in a cage's control points show up in the STEP as stripe wiggle and G3
kinks. `fair(cage, max_move)` smooths the control net (thin-plate energy: the
squared bi-Laplacian of the control points) subject to every control point
staying within `max_move` mm of where it was. The bound carries to the surface:
a Catmull-Clark limit point is a convex combination of control points (B-spline
bases are non-negative), so the limit surface moves no more than the largest
control-point move. Connectivity is untouched; creased edges and their end
vertices are held (`keep` holds more); the surface of a creased box stays a box.

Solved by ADMM (one sparse factorisation, a ball projection per round). The
energy uses the uniform graph Laplacian, so on a very uneven net a vertex may
slide along the surface; the cap bounds that too.

    new, rep = fair(cage, 0.1, grade=True)      # rep: maxMove, where, p99Move, wiggle/G3 before and after

Assumption: the bound is on control points, a sufficient (not tight) bound on
the limit surface, which usually moves less.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .subd import Cage


def _laplacian(cage):
    n = cage.n
    E = cage.E
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    d = np.asarray(A.sum(1)).ravel()
    return sp.identity(n) - sp.diags(1.0 / d) @ A


def fair(cage, max_move=0.1, keep=None, iterations=300, grade=False, tolerance=0.02):
    """Faired copy of `cage` and a report. `max_move`: mm each control point may move.
    `keep`: vertex indices to hold fixed besides the creases. `grade`: also write the STEP of
    both cages and report class-A wiggle and G3 before and after (seconds each)."""
    if max_move <= 0:
        raise ValueError("max_move must be positive")
    n = cage.n
    x0 = cage.V.copy()
    held = cage.sharpness > 0
    if keep is not None:
        held[np.asarray(keep, int)] = True
    L = _laplacian(cage)
    free = sp.diags((~held).astype(float))                      # a crease's own rows would couple the two faces across it
    B = (free @ L @ free @ L).tocsr()
    Q = (B.T @ B).tocsc()
    scale = float(Q.diagonal().mean())
    rho = scale
    pin = sp.diags(np.where(held, 1e6 * scale, 0.0))
    lu = splu((Q + rho * sp.identity(n) + pin).tocsc())
    x, z, u = x0.copy(), x0.copy(), np.zeros_like(x0)
    for _ in range(iterations):
        x = lu.solve(rho * (z - u) + (1e6 * scale) * np.where(held[:, None], x0, 0.0))
        d = x + u - x0
        r = np.linalg.norm(d, axis=1, keepdims=True)
        z = x0 + d * np.minimum(1.0, max_move / np.maximum(r, 1e-300))
        z[held] = x0[held]
        u += x - z
        if np.abs(x - z).max() < 1e-4 * max_move:
            break
    V = z
    move = np.linalg.norm(V - x0, axis=1)
    w = int(np.argmax(move))
    out = Cage(V, cage.Q, sharp=cage.sharp)
    rep = {"maxMove": float(move.max()), "where": {"vertex": w, "at": x0[w].tolist()},
           "p99Move": float(np.percentile(move, 99)), "meanMove": float(move.mean()),
           "heldVertices": int(held.sum()), "iterations": _ + 1, "ok": bool(move.max() <= max_move * (1 + 1e-9))}
    if grade:
        from .cagestep import cage_to_step
        for name, c in (("before", cage), ("after", out)):
            with tempfile.TemporaryDirectory() as d:
                g = cage_to_step(c, os.path.join(d, "c.step"), tolerance=tolerance, grade=True)
            rep[name] = {"classA": g["classA"], "stepFaces": g["stepFaces"], "valid": g["valid"]}
    return out, rep


def fair_obj(src, dst, max_move=0.1, sharp=None, **kw):
    """`fair` of the OBJ cage `src` (creases as vertex pairs `sharp`, 0-based, as OBJ has no tag),
    written to `dst` (quads only; the crease pairs go in `dst`'s comments as `# sharp a b`)."""
    from .cagestep import read_obj
    new, rep = fair(read_obj(src, sharp=sharp), max_move, **kw)
    with open(dst, "w") as f:
        f.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in new.V)
        f.writelines("f " + " ".join(str(int(i) + 1) for i in q) + "\n" for q in new.Q)
        f.writelines(f"# sharp {a} {b}\n" for a, b in new.sharp)
    return rep
