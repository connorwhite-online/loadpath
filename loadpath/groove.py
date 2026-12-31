"""
A groove or part line cut into the skin along a curve: `project_curve`, `groove`.

The curve (an open 3D polyline, e.g. a split line sketched in the front view)
is projected onto the skin along `direction`, widened to a strip `width` mm
across, and cut `depth` mm deep with the floor parallel to the skin, through
`recess.pocket`. An optional `lip=(extra_width, depth)` first cuts a wider,
shallower step round the groove (the seat of a part line).

    body, rep = groove(body, curve, width=1.2, depth=1.5, direction=(0, -1, 0),
                       lip=(2.0, 0.4))

`project_curve` is the reusable half: it casts rays along `direction` onto the
skin and returns the hit points and normals; places where the ray finds no
skin are reported, never snapped to the nearest point (which jumps on steep
walls).

Assumptions: the strip is built in the view plane (flat ends, mitred
corners) and must not fold on itself (a curve tighter than width/2 is
reported); depth is along `direction` as in `recess.pocket`. Checked on a
sphere: removed volume = strip area x depth to 1 % (tests/test_groove.py).
"""
from __future__ import annotations

import numpy as np

from . import booleans as B
from . import recess as R


def project_curve(body, curve, direction=(0, 0, -1)):
    """Cast `curve`'s points along `direction` onto `body`'s skin. Returns
    (points, normals, report): the first hit from the side the curve is on,
    and misses (indices with no skin on that ray) in report["missed"]."""
    from . import surfacing as S
    d = R._unit(direction)
    m = S.mesh(B._shape(body))
    C = np.asarray(curve, float)
    reach = float(np.ptp(m.vertices, axis=0).max()) * 2
    origins = C - d * reach
    loc, ray, tri = m.ray.intersects_location(origins, np.tile(d, (len(C), 1)), multiple_hits=False)
    pts = np.full(C.shape, np.nan)
    nrm = np.full(C.shape, np.nan)
    pts[ray] = loc
    nrm[ray] = m.face_normals[tri]
    missed = [int(i) for i in np.where(np.isnan(pts[:, 0]))[0]]
    return pts, nrm, {"ok": not missed, "missed": missed}


def _through(P):
    """A smooth curve through P and P's arc positions, or None where P turns a real corner."""
    from scipy.interpolate import make_interp_spline
    P = np.asarray(P, float)
    d = np.diff(P, axis=0)
    L = np.linalg.norm(d, axis=1)
    if len(P) < 3 or np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1) / (L[1:] * L[:-1]), -1, 1))).max() > R.CORNER_DEGREES:
        return None
    s = np.r_[0, np.cumsum(L)]
    k = min(R.OUTLINE_DEGREE, len(P) - 1 - (len(P) % 2))
    return make_interp_spline(s, P, k=max(k, 1)), s


def _densify(P, step):
    """P with points between, at most `step` apart: on a smooth curve through it if it has no corners."""
    c = _through(P)
    if c is not None:
        c, s = c
        return c(np.linspace(0, s[-1], max(len(P), int(np.ceil(s[-1] / step)) + 1)))
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)


def strip(points, width, direction):
    """Closed outline of the strip `width` wide round the polyline `points`,
    measured in the view plane perpendicular to `direction` (flat ends)."""
    d = R._unit(direction)
    u, v = R._frame(d)
    P = np.asarray(points, float)
    xy = np.c_[P @ u, P @ v]
    c = _through(xy)                                         # central differences would leave the ends askew
    t = np.gradient(xy, axis=0) if c is None else c[0](c[1], 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.c_[-t[:, 1], t[:, 0]] * (width / 2)
    left, right = xy + n, xy - n
    ring2 = np.vstack([left, right[::-1]])
    h = P @ d
    hh = np.r_[h, h[::-1]]
    return ring2[:, 0:1] * u + ring2[:, 1:2] * v + hh[:, None] * d, xy


def _unit_to(a, b):
    return (b - a) / np.linalg.norm(b - a)


def _folds(xy, width):
    """True when the strip folds on itself: the curve's radius of curvature falls under half the width."""
    a, b, c = xy[:-2], xy[1:-1], xy[2:]
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1))
    area2 = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = ab * bc * ca / (2 * area2)
    return bool(np.any(r < width / 2))


def groove(body, curve, width, depth, direction=(0, 0, -1), lip=None, draft=0.0, step=None, round_top=0.0, round_floor=0.0):
    """Cut a groove `width` x `depth` along `curve` (see module docstring).
    `round_top`, `round_floor`: curvature-continuous blends on every rim and floor, as in `recess.pocket`;
    a lip then runs its extra width past the groove's ends too.
    Returns (shape, report); the body is unchanged if a step fails."""
    body = B._shape(body)
    C = np.asarray(curve, float)
    step = step or max(width / 2, B.size(body) / 400)
    pts, nrm, pr = project_curve(body, _densify(C, step), direction)
    if not pr["ok"]:
        return body, {"ok": False, "failed": f"{len(pr['missed'])} of {len(pts)} curve points have no skin along direction", "projection": pr}
    steps = []
    cuts = ([(width + 2 * lip[0], lip[1])] if lip else []) + [(width, depth)]
    cur = body
    for w, dep in cuts:
        line = pts
        if w > width and (round_top or round_floor):         # a lip flush with the groove's ends leaves corners of four faces
            ends = [_unit_to(pts[1], pts[0]), _unit_to(pts[-2], pts[-1])]
            line = np.vstack([pts[0] + lip[0] * ends[0], pts[1:-1], pts[-1] + lip[0] * ends[1]])
        outline, xy = strip(line, w, direction)
        if _folds(xy, w):
            return body, {"ok": False, "failed": f"the curve bends tighter than half the {w} mm width", "projection": pr}
        cur2, rep = R.pocket(cur, outline, depth=dep, direction=direction, draft=draft, round_top=round_top, round_floor=round_floor)
        steps.append(rep)
        if not rep["ok"]:
            return body, {"ok": False, "failed": rep.get("failed"), "steps": steps, "projection": pr}
        cur = cur2
    return cur, {"ok": True, "operation": "groove", "steps": steps, "projection": pr,
                 "removed": B.volume(body) - B.volume(cur)}


def seam(faces, curve, width, depth, direction=(0, 0, -1), blend=None, max_poles=700, **kw):
    """A groove as an inset seam in the skin itself, no boolean: the strip round
    `curve` (`width` wide in the view along `direction`) is pulled `depth` mm
    into the part with a smooth wall `blend` mm wide (default width / 2), by
    `regionpull`. `faces` are `surfacing.Surface` skins. A boolean pocket on a
    22 x 56-pole skin timed out at 180 s; this refits the faces instead, and
    leaves a rounded (smootherstep) wall rather than a sharp-edged slot, with
    the floor `depth` below the skin along `direction`. Returns (faces, report)
    with regionpull's report (peak = the realised depth, fitMiss, beyondBlend).
    A narrow seam on a coarse face refines it a lot (8 x 30 poles to 163 x 675 for a
    6 mm strip on a 200 mm panel, 3.7 s, depth realised to 0.01 mm)."""
    from . import regionpull as RP
    d = R._unit(direction)
    pts = np.asarray(curve, float)
    xy_step = max(width / 3, 0.5)
    pts = _densify(pts, xy_step)
    outline, _ = strip(pts, width, d)
    region = RP.Region.from_outline(faces, outline, d, pitch=min(RP.PITCH, width / 3))
    new, rep = RP.region_pull(faces, region, float(depth), blend or width / 2, direction=d, pitch=min(RP.PITCH, width / 3), max_poles=max_poles, **kw)
    rep["operation"] = "seam"
    return new, rep
