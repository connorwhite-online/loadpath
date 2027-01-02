"""
A snap where the outer wall gives.

A hook or a lip bar bends into the product, and needs the room to: its own
thickness, the gap and its travel, about 2 mm all along it. Beside a round
board in a round case, or a development board in its box, there is 1.4 to
1.7. There the lip stays stiff, a short strap over a window, and the other
half's wall rides over it on the teeth: a ring stretches and goes oval, a box
opens like a U, floor and walls together. That takes the gap and the lip's
own thickness, nothing more.

How far a wall gives, and what it strains, depends on the whole half (its
corners, its depth, an opening beside the tooth), so no ring or beam formula
is used: `Give` solves the half on quadratic tetrahedra. Three things are read:

- the push on each tooth that spreads the wall by the undercut at all of them
  together, and the wall's strain then, along the layers and across them;
- how far a pull on the teeth turns the wall outward. The strap bears on the
  tooth inside the wall's own middle, so a pull tips the wall off it; the
  catch that is left has to outlast that (`let_go`). Friction, which helps,
  is left out;
- the same on a finished half (`check_delivered_half`), whose ribs stiffen it.

The lip is taken as rigid: it gives a little too, so the wall's strain reads
high. The half is taken as its bare skin in the plan.

Checked: a thin ring pushed outward at two opposite places against Roark's
closed form (tests/test_wallsnap.py). No printed closure has been measured.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["Give", "check_delivered_half", "easiest"]

_CATCH_LEFT = 0.1      # mm of catch below which shells.py says a snap may slip


def _one_piece(n: int, tets) -> bool:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = coo_matrix((np.ones(3 * len(tets)), (np.repeat(tets[:, 0], 3), tets[:, 1:].ravel())), shape=(n, n))
    lab = connected_components(a, directed=False)[1]
    return bool(np.ptp(lab[tets[:, 0]]) == 0)


class Give:
    """One half as an elastic body its teeth push on. `solid`: a manifold;
    `n`: along the lift; `t`: its wall. A tooth is (point on the wall's inner
    face at its middle, the way inward, its width, its height along n)."""

    def __init__(self, solid, n, t: float, E: float, nu: float, size: float | None = None):
        from . import crosscheck as cc
        from .shapes import trimesh_from_manifold

        self.n, self.E, self.nu, self.t = np.asarray(n, float), float(E), float(nu), float(t)
        # quadratic elements carry a wall's bending at about its own thickness, but the mesher needs them smaller to follow
        # a curved one: at 1.0 t a 0.8 mm ring came apart in eight pieces, at 0.75 t it is whole and 1% light
        mesh, self.size = trimesh_from_manifold(solid), float(size or 0.6 * t)
        for _again in range(4):
            pts, tets = cc._tet_mesh(mesh, self.size)
            got = np.abs(np.linalg.det(pts[tets[:, 1:]] - pts[tets[:, :1]])).sum() / 6.0
            if _one_piece(len(pts), tets) and got > 0.97 * solid.volume():
                break
            self.size *= 0.8
        else:
            raise ValueError("the half's wall is too thin in places to be solved")
        self.nodes, self.conn, edges = cc._p2_mesh(pts, tets)
        self.nv, N = len(pts), len(self.nodes)
        self.mass = np.zeros(N)
        np.add.at(self.mass, self.conn[:, 4:].ravel(), np.repeat(cc._grads(self.nodes, self.conn)[0] / 6.0, 6))
        self.skin = np.unique(cc._boundary_faces(tets))
        # it floats: what a load has over is taken up by the half's own mass, and its motion as a whole is taken out
        # again. The springs the solve needs besides lie as that mass does, so a load in balance does not lean on them;
        # together they are a hundred-thousandth of E t. (A millionth of E on every node held a box ten times too stiffly)
        d = self.nodes - self.mass @ self.nodes / self.mass.sum()
        self.rigid = np.concatenate([np.tile(np.eye(3), (N, 1, 1)), np.stack([np.cross(e, d) for e in np.eye(3)], axis=2)], axis=2)
        self.grip = np.linalg.inv(np.einsum("nij,n,nik->jk", self.rigid, self.mass, self.rigid))
        soft = (1e-5 * self.E * self.t * self.mass / self.mass.sum())[:, None, None] * np.eye(3)
        self._cc = cc
        self._solver = cc._solver(self.nodes, self.conn, self.E, self.nu, np.zeros(3 * N, bool), [(np.arange(N), soft)], self.nv, edges)

    def close(self):
        """Its solve done with: the stiffness, its factor and the rigid motions let go, and given back to the machine (a ring of
        210,000 nodes left 0.3 GB in the allocator, under the next half's solve). What was solved can still be read."""
        if self._solver is None:
            return
        self._solver.close()
        self._solver = self.rigid = None
        from .reconstruct import _release_memory
        _release_memory()

    def _patch(self, tooth):
        """The surface nodes a tooth pushes at: the innermost over its foot."""
        P, u, b, h = tooth
        u = np.asarray(u, float)
        d = self.nodes[self.skin] - np.asarray(P, float)
        deep = d @ u
        k = np.flatnonzero((np.abs(d @ np.cross(self.n, u)) <= 0.5 * b) & (np.abs(d @ self.n) <= 0.5 * max(h, self.size))
                           & (deep > -0.5 * self.t) & (deep < 1.5 * self.t + 1.0))
        if not len(k):
            return None
        k = k[deep[k] > deep[k].max() - 0.35 * self.size - b * b / 80.0]
        return self.skin[k]

    def _solve(self, loads):
        M = self.mass[:, None]
        whole = [f - M * (self.rigid @ (self.grip @ np.einsum("nij,ni->j", self.rigid, f))) for f in loads]
        out = [np.asarray(q).reshape(-1, 3) for q in self._solver.solve([("", f, None) for f in whole])]
        return [u - self.rigid @ (self.grip @ np.einsum("nij,ni->j", self.rigid, M * u)) for u in out]

    def spread(self, teeth) -> np.ndarray | None:
        """(teeth, teeth): how far out each goes for 1 N outward on another."""
        self.patches = [self._patch(q) for q in teeth]
        if any(k is None for k in self.patches):
            return None
        loads = []
        for k, q in zip(self.patches, teeth):
            f = np.zeros((len(self.nodes), 3))
            f[k] = -np.asarray(q[1], float) / len(k)
            loads.append(f)
        self.opened = self._solve(loads)
        return np.array([self._out(u, teeth) for u in self.opened]).T

    def _out(self, u, teeth):
        return np.array([-float((u[k] @ np.asarray(q[1], float)).mean()) for k, q in zip(self.patches, teeth)])

    def ride(self, teeth, by: float) -> dict | None:
        """Every tooth pushed `by` mm outward at once: {"push" (N each),
        "strain", "strainAcross", "at"}."""
        A = self.spread(teeth)
        if A is None:
            return None
        f = np.linalg.solve(A, np.full(len(teeth), float(by)))
        u = sum(a * q for a, q in zip(f, self.opened))
        r = min(max(0.25 * self.t, self._cc._RESOLVED * self.size), 0.5 * self.t)
        s = self._cc._averaged_stress(self.nodes, self.conn, [u], self.E, self.nu, self.nv, r)[0]
        T = s[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(-1, 3, 3)
        top, along = np.linalg.eigvalsh(T)[:, 2], np.einsum("i,kij,j->k", self.n, T, self.n)
        return {"push": f, "strain": float(top.max()) / self.E, "strainAcross": float(along.max()) / self.E,
                "at": self.nodes[int(top.argmax())]}

    def let_go(self, teeth, arm: float, way: float) -> np.ndarray:
        """How far out each tooth goes for 1 N of pull on every one of them
        along `way` x n, `arm` mm inside the wall's face, the half's own mass
        pulling back."""
        if getattr(self, "patches", None) is None or len(self.patches) != len(teeth):
            self.patches = [self._patch(q) for q in teeth]
        f = np.zeros((len(self.nodes), 3))
        for k, (P, u, _b, _h) in zip(self.patches, teeth):
            u, d = np.asarray(u, float), self.nodes[k] - np.asarray(P, float)
            f[k] += way * self.n / len(k)
            z = d @ self.n
            z = z - z.mean()
            # the couple of a pull that passes `arm` inside these nodes' own depth
            f[k] -= np.outer(way * (arm - float((d @ u).mean())) * z / max(float(z @ z), 1e-9), u)
        return self._out(self._solve([f])[0], teeth)



ASIDE = 0.2                 # of all the teeth push with, what may be over to one side


def can_open(ways) -> bool:
    """Whether teeth that push along `ways` can balance as `easiest` asks,
    whatever each pushes with: the shares, all positive, that leave least over."""
    from scipy.optimize import nnls
    U = np.asarray(ways, float)
    # (the row of ones, heavy, makes them shares of one)
    f = nnls(np.vstack([U.T, np.full(len(U), 1e3)]), np.r_[np.zeros(U.shape[1]), 1e3])[0]
    return float(np.linalg.norm(f @ U)) < ASIDE * f.sum() + 1e-6


def easiest(A, ways, k: int, most: int = 40, among=None) -> list:
    """Which k of the sites `A` (`Give.spread`) was read at open the half
    with the least push, best first: lists of indices. `ways`: each one's
    inward normal. Teeth on one side only push the half aside until its other
    side rests on the lip: the pushes of a set that opens it balance.
    among: the sets to choose from (all of them)."""
    if len(A) < k:
        return []
    A = 0.5 * (A + A.T)
    sets = np.array(list(itertools.combinations(range(len(A)), k)) if among is None else among)
    sets = sets[:: len(sets) // 60_000 + 1]
    f = np.linalg.solve(A[sets[:, :, None], sets[:, None, :]], np.ones((len(sets), k, 1)))[..., 0]
    net = np.linalg.norm(np.einsum("si,sij->sj", f, np.asarray(ways, float)[sets]), axis=1)
    dear = np.where((f > 0).all(1) & (net < ASIDE * np.abs(f).sum(1)), f.max(1), np.inf)
    return [sets[j].tolist() for j in np.argsort(dear, kind="stable")[:most] if np.isfinite(dear[j])]


def bare_half(ext, cut, side: str, t: float, openings):
    """A half's skin alone, its openings cut."""
    from .shapes import Offset, shape_from_spec
    solid = (ext.to_manifold() - Offset(ext, -t).to_manifold()) ^ shape_from_spec(cut.half_spec(ext, side)).to_manifold()
    for q in openings:
        solid = solid - q.to_manifold()
    return max(solid.decompose(), key=lambda m: m.volume())


def judged(ride: dict, slope, spec: dict) -> dict:
    """What `Give` read, against what the material and the seam allow. spec:
    {"allowable", "allowableAcross", "least", "pull" (N a tooth, the goal in it)}."""
    slips = float(np.max(slope)) * spec["pull"]
    left = spec["least"] - max(slips, 0.0)
    ok = ride["strain"] <= spec["allowable"] and ride["strainAcross"] <= spec["allowableAcross"] and left >= _CATCH_LEFT
    why = [f"the wall strains {100 * ride['strain']:.1f}% of {100 * spec['allowable']:.1f}% allowed"] * (ride["strain"] > spec["allowable"])
    why += [f"{100 * ride['strainAcross']:.1f}% across the layers of {100 * spec['allowableAcross']:.1f}% allowed"] \
        * (ride["strainAcross"] > spec["allowableAcross"])
    why += [f"a drop turns the wall {slips:.2f} mm off the {spec['least']:.2f} mm it catches"] * (left < _CATCH_LEFT)
    return {"ok": bool(ok), "strain": round(ride["strain"], 5), "strainAcross": round(ride["strainAcross"], 5),
            "allowable": spec["allowable"], "allowableAcross": spec["allowableAcross"], "pushOut": round(float(np.max(ride["push"])), 1),
            "slips": round(max(slips, 0.0), 3), "catchLeft": round(left, 3), "why": "; ".join(why)}


def check_delivered_half(mesh, snaps: dict) -> dict:
    """The closure read on the finished outer half: `snaps` is
    enclosure.json's split.snaps (its `gives` block says where the teeth are)."""
    from .shapes import manifold_from_trimesh
    g = snaps["gives"]
    teeth = [(np.array(q["at"]), np.array(q["inward"]), snaps["width"], g["toothHeight"]) for q in g["teeth"]]
    give = Give(manifold_from_trimesh(mesh), g["n"], g["wall"], g["E"], g["nu"])
    try:
        ride = give.ride(teeth, g["by"])
        if ride is None:
            return {"ok": False, "why": "a tooth is not on the finished half"}
        return judged(ride, give.let_go(teeth, g["arm"], g["way"]), g)
    finally:
        give.close()
