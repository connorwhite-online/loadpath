"""
A part nothing holds, under loads that balance (`inertiaRelief.balanced`): an enclosure's half in a drop, a squeeze or a
hand, whose cases are written with the floor's push, the fingers and the parts' weight all in them.

A solve needs six ways held or the part drifts. Held on a patch, as an enclosure's rest face was, the patch is a clamp on
whatever wall it is on: of the sensor puck's cover in a drop on its face, 334 N of loads that balance, 462 N went through a
6 mm disc no one touches, and a dev board case's floor read 0.89 of 1.5 at the disc's edge and 4.14 without it. Held at
three points, three ways, two and one (`three_points`), nothing is clamped: a balanced load leaves each of them alone.

What a mesh makes of a load does not balance to the last bit: a push spread over the triangles it covers stands a little off
the middle it was written for (up to 4 % of the force times the part's half diagonal, on those two parts). `at_rest` lets the part's own
inertia take that, as `domain._inertia_relief` does on a grid, and raises past what a mesh can make of it: a case that lost a load
is no case. So a reader of a free part says the same wherever its three points are; tests/test_balance.py holds the tetrahedra to
that on a bent plate, whose stress is in the books.
"""
from __future__ import annotations

import numpy as np

from .domain import _IMBALANCE_MAX, inertia_balance, rigid_free
from .fem import rigid_body_modes

# The moment a mesh may leave over, as a share of the forces times the part's half diagonal. The forces themselves are
# shared out whole, so they are held to domain's own _IMBALANCE_MAX.
_TURN_MAX = 0.1


def three_points(xyz, among) -> np.ndarray:
    """(n, 3) ways held at three of the points `among`, so that no rigid motion is left and none is stopped twice."""
    from types import SimpleNamespace

    from .pressure import stabilize
    on = np.zeros(len(xyz), bool)
    on[among] = True
    return stabilize(SimpleNamespace(node_xyz=np.asarray(xyz, float), n_nodes=len(xyz), n_dof=3 * len(xyz)), on)[0].reshape(-1, 3)


def tet_mass(pts, tets) -> np.ndarray:
    """Each vertex's share of the solid, mm^3."""
    v = np.abs(np.linalg.det(pts[tets[:, 1:]] - pts[tets[:, :1]])) / 6.0
    return np.bincount(tets.ravel(), weights=np.repeat(v / 4.0, 4), minlength=len(pts))


def at_rest(name: str, f, xyz, mass=None) -> np.ndarray:
    """The nodal force `f` of a case said to balance, less what it does not (taken by `mass`, per node). Raises
    ValueError where that is more than a mesh makes of it; without `mass` it only looks."""
    p, xyz = np.asarray(f, float).reshape(-1, 3), np.asarray(xyz, float)
    size = float(np.linalg.norm(p, axis=1).sum())
    if not size:
        return f
    F = p.sum(axis=0)
    M = np.cross(xyz - xyz.mean(axis=0), p).sum(axis=0)
    reach = 0.5 * float(np.linalg.norm(np.ptp(xyz, axis=0)))
    if np.linalg.norm(F) > _IMBALANCE_MAX * size or np.linalg.norm(M) > _TURN_MAX * size * reach:
        raise ValueError(f"load case {name!r} does not balance, and the study says that its cases do (inertiaRelief.balanced): "
                         f"{np.linalg.norm(F):.2f} N and {np.linalg.norm(M):.0f} N mm are left over of {size:.1f} N. Add what "
                         "takes them (a hand, the floor, a part's weight), or give the study the supports that do")
    if mass is None:
        return f
    return inertia_balance(p.ravel(), mass, rigid_body_modes(xyz))[0].reshape(np.shape(f))


def own_shape(u, nodes, mass) -> np.ndarray:
    """The displacements (n, 3) of a free part less the rigid motion it makes as a body. `mass`: of the first nodes."""
    return rigid_free(np.ravel(u), np.pad(mass, (0, len(nodes) - len(mass))), rigid_body_modes(nodes)).reshape(-1, 3)
