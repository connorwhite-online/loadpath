"""
How big is the wave inside one STEP face, and is it a ripple or the form?

`classa` already says that a face waves: an iso-curve whose curvature turns
more often than one bump and one dip (three extrema, or five round a closed
section). That is a count. It does not say how deep the wave is, and it
fails form as well as ripple: a pill's domed end, a waist, four rounded
corners all turn that often. Good designers' parts have dozens of such faces.

A form asks for one more bump; a fit that oscillates repeats it. So take the
curvature turns of a section (classa's stations, walk and rests, turns from
a tenth of its 1 degree), cancel neighbouring turns, the smallest first,
until the section is as simple as classa allows, and rank what was cancelled:
each cancelled pair is one extra wave. The largest is put down to form (the
two largest round a closed section, since four rounded corners make eight
turns). The next one is the wave that *repeats*, and is what is read here:

- `peakToPeak`: curvature from its crest to its trough (1/mm), and
  `relative`, that over the section's mean curvature;
- `turnDeg`: peakToPeak times the arclength between them, classa's measure
  of a wave (its limit, KINK_DEG, is 1 degree);
- `heightUm`: the height of the sine wave with that swing and length,
  turn x wavelength / (4 pi^2).

A wave counts as a `ripple` when it turns more than KINK_DEG and is higher
than DESIGNER_UM. That height is the highest repeating wave found on the
B-spline faces of five designed products, read on 2026-12-31 from their own
STEP files (evals/truth/manifest.json): Flipper One 3.8 um (face 1191, a
port rim), Flipper Zero 0.1, Passport's rear housing 0.2, the NearDAP
enclosure 0.2, TinyWATCH's front 0.3. One face of theirs is left out of that and
is still flagged, Flipper One's face 3774: a thin round bead whose path
turns four real corners in one face. A path like that cannot be told from a
ripple here.

Checked on faces whose answer is known (tests/test_facewiggle.py): plane,
cylinder, sphere and torus read nothing; a sine of known height on a sheet
gives back its height, length and curvature swing after a STEP round trip.
Assumed: waves shorter than EYE_MM from crest to trough are not seen.
"""
from __future__ import annotations

import numpy as np

from . import classa

DESIGNER_UM = 4.0
EYE_MM = 0.073                   # one arcminute, the eye's resolution, at the 250 mm near point
FORM = {False: 1, True: 2}       # extra waves put down to form on an open and on a closed section
BLOCK = 200_000                  # surface points read at a time


def _extra(k, s, allowed, lap):
    """Cancel the smallest neighbouring turns (curvature `k` at stations `s`,
    in order) until `allowed` are left. Each pair cancelled, as (turning in
    rad, crest-to-trough mm, k one side, k the other, its two indices).
    `lap`: the length round a closed section, None for an open one."""
    left, out = list(range(len(k))), []
    while len(left) > allowed:
        n = len(left)
        pairs = []
        for i in range(n if lap else n - 1):
            a, b = left[i], left[(i + 1) % n]
            gap = s[b] - s[a] if i + 1 < n else lap - s[a] + s[b]
            pairs.append((abs(k[b] - k[a]) * gap, gap, a, b))
        turn, gap, a, b = min(pairs)
        out.append((turn, gap, k[a], k[b], a, b))
        left.remove(a)
        left.remove(b)
    return out


def _severity(wave):
    """How far over both limits: 1 is on the line."""
    turn, gap = wave[:2]
    return min(turn / np.radians(classa.KINK_DEG), 1e3 * _height(turn, gap) / DESIGNER_UM)


def _height(turn, gap):
    return turn * 2.0 * gap / (4.0 * np.pi ** 2)


def _combs(panel, us, vs, inside, gap):
    """Curvature combs a block of sections at a time: (tag, K, seg, closed,
    points), stations along the last axis; NaN off the face and where the
    parametrisation collapses."""
    e = panel.evaluator
    spline = isinstance(e, classa._BSplineFace)

    def derivs(u, v):
        if spline:
            return e.grid_derivs(u, v, order=2)
        return e.derivs(np.column_stack([np.repeat(u, len(v)), np.tile(v, len(u))]), order=2)

    # the usual speed along each direction, from a thinner grid: under a share of it a curve has collapsed
    i, j = (np.unique(np.linspace(0, len(t) - 1, 48).astype(int)) for t in (us, vs))
    keep = inside[np.ix_(i, j)].ravel()
    D = derivs(us[i], vs[j])
    slow = [classa.SINGULAR * np.median(np.linalg.norm(D[a][keep] if keep.any() else D[a], axis=1)) for a in ((1, 0), (0, 1))]
    del D
    for ax, tag in enumerate("uv"):
        along, across = (us, vs) if ax == 0 else (vs, us)
        first, second = ((1, 0), (2, 0)) if ax == 0 else ((0, 1), (0, 2))
        step = np.diff(along, append=2 * along[-1] - along[-2])
        rows = max(2, BLOCK // len(along))
        for at in range(0, len(across), rows):
            part = across[at:at + rows]
            D = derivs(along, part) if ax == 0 else derivs(part, along)
            within = inside[:, at:at + rows] if ax == 0 else inside[at:at + rows]
            shape, width = within.shape, float(np.ptp(across))
            n, _ = classa._comb_frame(D, tag, shape[1], width, classa._comb_normal(np.cross(D[1, 0], D[0, 1])),
                                      derivative=False)
            E = classa._dot(D[first], D[first])
            speed = np.sqrt(E)
            ok = within.ravel() & (speed > 0) & (speed >= slow[ax]) & (classa._dot(n, n) > 0)
            k = np.full(len(E), np.nan)
            k[ok] = classa._dot(D[second], n)[ok] / E[ok]
            K, speed = (np.ascontiguousarray(x.reshape(shape).swapaxes(ax, 1)) for x in (k, speed))
            points, tangents = (D[key].reshape(*shape, 3).swapaxes(ax, 1) for key in ((0, 0), first))
            yield tag, K, speed * step, classa._closed(points, tangents, gap, classa.CLASSES["A"]["G1"]), points


def face_wiggle(face, size=None):
    """The worst repeating wave of one face (module docstring), or None
    where none repeats: {"turnDeg", "peakToPeak" (1/mm), "relative",
    "heightUm", "halfWaveMm" (crest to trough), "waves" (how many repeat on
    that section with at least half its turning), "direction" ("u" or "v"),
    "closed", "from", "to" (its two turns), "ripple" (over both limits)}."""
    panel = face if isinstance(face, classa._CombFace) else classa._CombFace(face)
    if isinstance(panel.evaluator, classa._ElementaryFace):
        return None                     # a plane or a cylinder: constant curvature by construction
    us, vs = classa._comb_stations(panel)
    if panel.rectangle:
        inside = np.ones(len(us) * len(vs), bool)
    elif isinstance(panel.evaluator, classa._BSplineFace) and panel.evaluator.wrap is None:
        inside = classa._spline_inside(panel.face, classa._GridUV(us, vs), us, vs)
    else:
        inside = classa._inside(panel.face, classa._GridUV(us, vs)[np.arange(len(us) * len(vs))])
    inside = np.asarray(inside, bool).reshape(len(us), len(vs))
    gap = classa.thresholds("A", size or classa.part_size(panel.face))["G0"]
    eps = np.radians(classa.KINK_DEG) / 10
    best, worst = None, 0.0
    for tag, K, seg, closed, points in _combs(panel, us, vs, inside, gap):
        for r, loop, turns, _ in classa._comb_sections(K, seg, closed, eps, True):
            allowed = classa.EXTREMA_CLOSED if loop else classa.EXTREMA_OPEN
            if (len(turns) - allowed + 1) // 2 <= FORM[bool(loop)]:
                continue                # too few turns for a wave to repeat
            turns = np.sort(np.asarray(turns, int))
            s = np.concatenate([[0.0], np.cumsum(seg[r])])
            extra = _extra(K[r, turns], s[turns], allowed, s[len(K[r]) - 1] if loop else None)
            extra = sorted((w for w in extra if w[1] >= EYE_MM), key=_severity, reverse=True)[FORM[bool(loop)]:]
            if not extra or _severity(extra[0]) <= worst:
                continue
            worst = _severity(extra[0])
            turn, length, ka, kb, a, b = extra[0]
            best = {"turnDeg": float(np.degrees(turn)), "peakToPeak": float(abs(kb - ka)),
                    "relative": float(abs(kb - ka) / np.nanmean(np.abs(K[r]))), "heightUm": float(1e3 * _height(turn, length)),
                    "halfWaveMm": float(length), "waves": sum(1 for w in extra if w[0] >= turn / 2), "direction": tag,
                    "closed": bool(loop), "from": np.round(points[r, turns[a]], 2).tolist(),
                    "to": np.round(points[r, turns[b]], 2).tolist(), "ripple": bool(worst > 1)}
    return best


def read(faces, size, only=None):
    """`face_wiggle` over a part's faces (`classa` numbering; `only`: the
    faces to read). {"limit", "faces" (how many ripple), "read", "worst":
    the furthest over the limits, "failures": every rippling face, worst
    first}. A face classa passes cannot hold a repeating wave over the
    limits, so `classa.check` reads only those it fails."""
    rows = []
    only = range(len(faces)) if only is None else only
    for fi in only:
        found = face_wiggle(faces[fi], size)
        if found:
            rows.append({"face": int(fi), **found})
    rows.sort(key=lambda w: min(w["turnDeg"] / classa.KINK_DEG, w["heightUm"] / DESIGNER_UM), reverse=True)
    ripples = [w for w in rows if w["ripple"]]
    return {"limit": {"turnDeg": classa.KINK_DEG, "heightUm": DESIGNER_UM}, "faces": len(ripples), "read": len(only),
            "worst": rows[0] if rows else None, "failures": ripples}
