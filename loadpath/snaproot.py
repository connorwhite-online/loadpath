"""
How sharply a snap's arm meets what it hangs from, read off the finished solid, and what that does to its strain.

A hook bends about its root, and the face it catches with is the one that stretches. Where that face meets the wall in a
square corner the strain piles up there, past anything the beam formula or a solve smoothed over the arm's thickness says;
it is where printed hooks break. `radius` is the largest disc that rolls through that corner without leaving a gap
(a morphological closing of the section through the catch), so a fillet and facets get a number; a chamfer
reads up to 1.7 times its size, the fillet that clears its corner by as much.

`rise(r / t)` is the factor on the beam's strain: Peterson's stepped flat bar in bending, widest step (Norton, Machine Design,
fig. E-10: 0.9072 (r/d)^-0.3333). Checked 2027-01-02 on our own plane-stress solves of an arm on a rim with the tip pushed a
set way: with a radius of 0.6 of the thickness they gave 0.76, 0.87 and 1.04 of the beam formula at 4.5, 5.5 and 8 thicknesses long
against 1.08 here, and 1.03, 1.18 and 1.40 against 1.55 at 0.2: the root gives a little, so this reads high, the more the shorter
the arm. ROOT is the resin makers' own advice (Bayer, Snap-Fit Joints for Plastics: past 0.6 more radius
gains little). No printed hook was broken to check it.
"""
from __future__ import annotations

import numpy as np

__all__ = ["ROOT", "needed", "radius", "rise"]

ROOT = 0.6                 # of the arm's thickness
SLIGHT = 0.04              # of a disc's radius squared: a square corner leaves 0.215 of it empty, the 45 degree ones of a chamfer 0.02


def rise(ratio: float) -> float:
    """Strain at the root over the beam's, for a root radius of `ratio` thicknesses."""
    return max(1.0, 0.9072 * max(float(ratio), 1e-6) ** (-1.0 / 3.0))


def needed(use: float) -> float:
    """The root radius, in thicknesses, at which a beam strain of `use` times the allowance is just allowed (None: no radius is enough)."""
    return None if use > 1.0 else (0.9072 * use) ** 3


def radius(solid, at, bend, along, thick: float, tall: float, most: float | None = None) -> tuple | None:
    """(the root's radius, the arm's own thickness past its barb) in mm, of the arm through `at` whose tip bends toward `bend` and which
    runs off along `along`; the radius is read up to `most` (default that thickness); `thick` is about how thick it is. None where the stretched face runs on with no wall to meet."""
    from shapely.geometry import Point, Polygon, box
    bend, along = (np.asarray(q, float) / np.linalg.norm(q) for q in (bend, along))
    T = np.zeros((3, 4))
    T[0, :3], T[1, :3], T[2, :3] = bend, along, np.cross(bend, along)
    T[:, 3] = -T[:, :3] @ np.asarray(at, float)
    rings = [np.asarray(q) for q in solid.transform(T).slice(0.0).to_polygons()]
    poly = Polygon()
    for q in sorted((Polygon(q).buffer(0) for q in rings if len(q) > 2), key=lambda q: -q.area):
        poly = poly.symmetric_difference(q)                     # holes come as rings of their own
    parts = [q for q in getattr(poly, "geoms", [poly]) if q.area > 1e-6]
    if not parts:
        return None
    arm = min(parts, key=lambda q: q.distance(Point(0.0, 0.0)))
    past = 0.5 * tall + 0.25 * thick                            # clear of the barb's own corner
    face = arm.intersection(box(-3.0 * thick, past, 3.0 * thick, past + 0.25 * thick))
    if face.is_empty:
        return None
    face = min(getattr(face, "geoms", [face]), key=lambda q: abs(q.bounds[2]))
    x, own = face.bounds[0], face.bounds[2] - face.bounds[0]
    most = float(most or own)
    # the corner lies on the stretched side of the arm's face, the first one met going away from the catch
    near = arm.intersection(box(x - 8.0 * thick, past - 4.0 * most, x + 4.0 * thick, past + 60.0 * thick))

    # further in than its own thickness it is twice as thick and strains a quarter as much: a corner there is another
    # feature's (a pendant's wall met a board's stop 1.2 mm behind its 0.87 mm)
    def filled(rho):
        look = box(x - own, max(past, 0.5 * tall + 1.1 * rho), x + 0.02 * thick, past + 40.0 * thick)       # (the barb's corner fills too)
        got = near.buffer(rho, quad_segs=32).buffer(-rho, quad_segs=32).difference(near).intersection(look)
        bits = [q for q in getattr(got, "geoms", [got]) if q.area > SLIGHT * rho * rho]
        return bool(bits)
    if not _corner(arm, x, past, own):
        return None
    if not filled(most):
        return most, own
    lo, hi = 0.0, most
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if filled(mid) else (mid, hi)
    return lo * (1.0 - SLIGHT / (1.0 - 0.25 * np.pi)) ** 0.5, own


def _corner(arm, x, past, own) -> bool:
    """Whether the body reaches a whole thickness past the arm's stretched face further along: what the arm hangs from. A
    smaller step is a change in the arm itself (a room sensor's wall is 1 mm thicker 5 mm above its snap ridge, and bends over 40)."""
    from shapely.geometry import box
    return arm.intersection(box(x - 1.05 * own, past, x - 0.95 * own, past + 40.0 * own)).area > 0.01 * own ** 2
