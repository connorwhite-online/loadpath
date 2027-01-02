"""What would make a study workable when even its solid block falls short, from the block's own reactions.

Three things are offered, each only where the statics say it helps:

- a stronger material of the same process. The loads are forces, so the stress does not depend on the material, and the
  safety factor goes with the strength;
- one more bolt, where the peak is at a bolt hole that is bent. Holes in one line (or a single hole) hold a moment about
  that line only by bending the part round each hole; moving them along the line changes nothing. A bolt off the line takes
  the moment as a pull, moment / distance. Checked on the generated mount corpus-tri-mount-5 (2027-01-02): its solid
  block reads 2.5 for 3 on two bolts, 6.5 with a third one 86 mm off their line;
- more distance between two bolts, where the peak is at a hole that is pushed, and enough of the push is the couple that
  turns the part (moment / distance) for that to do. At least, because the rest of the hole's stress stays: a 120 x 80 x
  8 mm plate on bolts 16 mm apart, told 20 mm for 1.25x, read 1.21x there and 1.47x at 24 mm.

Bent or pushed is the larger of two nominal stresses at the hole's rim, both over its circumference or width: a plate
round a clamped disc, 3 M / (pi r t^2), and bearing, F / (2 r t). They only choose what is said; no number of theirs is.
"""
from __future__ import annotations

import numpy as np

__all__ = ["remedies"]


def _holes(study):
    """[(name, axis, centre, radius)] when every support is a held round hole and all are parallel, else []."""
    out = []
    for i, s in enumerate(study.supports):
        shape = s.shape if s.shape is not None else study.region_shape(s.region)[0]
        if getattr(shape, "kind", None) != "cylinder" or s.push is not None or not all(s.fix):
            return []
        d = shape.p1 - shape.p0
        out.append((s.region or f"supports[{i}]", d / np.linalg.norm(d), 0.5 * (shape.p0 + shape.p1), shape.r))
    return out if all(abs(h[1] @ out[0][1]) > 0.999 for h in out) else []


def _depth(study, hole) -> tuple:
    """(how much of the design space's material a hole runs through along its axis, 1.5 radii out, the middle of it)."""
    _, a, c, r = hole
    u = np.cross(a, np.eye(3)[np.argmin(abs(a))])
    u /= np.linalg.norm(u)
    lo, hi = study.bounds()
    z = np.linspace(-1.0, 1.0, 401) * float(np.linalg.norm(hi - lo))
    at = max((_inside(study, c + 1.5 * r * w + z[:, None] * a) for w in (u, -u, np.cross(a, u), -np.cross(a, u))), key=np.sum)
    return (float(at.sum() * (z[1] - z[0])), c + z[at].mean() * a) if at.any() else (0.0, c)


def _inside(study, pts):
    ok = np.zeros(len(pts), bool)
    for s in list(study.design_space) + [r.shape for r in study.preserve]:
        ok |= s.contains(pts)
    for r in study.keep_out:
        ok &= ~r.shape.contains(pts)
    return ok


def _furthest(study, c, a, across, r):
    """(distance, point): where in the design space a hole of radius `r` fits furthest from `c` along `across`, with a
    wall of its own radius round it."""
    lo, hi = study.bounds()
    along = np.cross(a, across)
    span = float(np.linalg.norm(hi - lo))
    g = np.linspace(-span, span, 161)
    X, Y = (v.ravel() for v in np.meshgrid(g, g))
    pts = c + X[:, None] * across + Y[:, None] * along
    ok = _inside(study, pts)
    for t in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        ok[ok] &= _inside(study, pts[ok] + 2.0 * r * (np.cos(t) * across + np.sin(t) * along))
    if not ok.any():
        return None
    i = np.flatnonzero(ok)[np.argmax(abs(X[ok]))]
    return float(abs(X[i])), pts[i]


def _stronger(study, short: float) -> str:
    from .materials import MATERIALS

    mat, kind = study.material, getattr(study.process, "kind", None)
    need = short * mat.strength
    if kind is None:
        return f"a material {short:.2g}x as strong ({need:.0f} MPa)"
    ok = sorted((m for m in MATERIALS.values() if kind in m.processes and m.strength >= need), key=lambda m: m.density)
    if ok:
        return f"a material {short:.2g}x as strong: {' or '.join(f'{m.name} ({m.strength:.0f} MPa)' for m in ok[:2])}"
    return f"a material {short:.2g}x as strong ({need:.0f} MPa; none of the library's for {kind} is)"


def remedies(study, report: dict, case: dict, short: float) -> list[str]:
    """What would carry the load of `case` (a row of report["cases"], with peakAt), whose safety factor has to grow
    `short` times, as phrases. The bolts come first when the peak is at one of theirs."""
    out = [_stronger(study, short)]
    holes, at = _holes(study), case.get("peakAt")
    rows = {r["support"]: next((c for c in r["cases"] if c["name"] == case.get("name")), None)
            for r in report.get("reactions") or []}
    if not holes or at is None or any(rows.get(h[0]) is None for h in holes):
        return out

    def away(h):
        d = np.asarray(at, float) - h[2]
        return float(np.linalg.norm(d - (d @ h[1]) * h[1]))

    k = min(range(len(holes)), key=lambda i: away(holes[i]) / holes[i][3])
    name, a, c, r = holes[k]
    if away(holes[k]) > 2.0 * r:
        return out
    F, M = (np.asarray(rows[name][q], float) for q in ("force", "moment"))
    t, mid = _depth(study, holes[k])
    if t <= 0:
        return out
    bent = float(np.linalg.norm(M - (M @ a) * a))
    pushed = float(np.linalg.norm(F - (F @ a) * a))
    C = np.array([h[2] for h in holes])
    flat = (C - c) - ((C - c) @ a)[:, None] * a
    far = flat[np.argmax(np.linalg.norm(flat, axis=1))]
    span = float(np.linalg.norm(far))
    total = sum(np.asarray(rows[h[0]]["moment"], float) for h in holes)
    if 3.0 * bent / (np.pi * r * t * t) >= pushed / (2.0 * r * t):
        line = far / span if span > r else None
        if line is not None and np.linalg.norm(np.cross(flat, line), axis=1).max() > r:
            return out       # (not in one line: another bolt is no sure help)
        turn = total - (total @ a) * a if line is None else (total @ line) * line
        m = float(np.linalg.norm(turn))
        if m < 0.5 * bent:
            return out
        spot = _furthest(study, mid, a, np.cross(turn / m, a), r)
        if spot is None or spot[0] < 4.0 * r:
            return out
        d, p = spot
        whose = f"{name!r} has to hold" if line is None else \
            "the bolts are in one line, so they have to hold"
        out.insert(0, f"one more bolt: {whose} {m / 1000:.3g} N m by bending the part round "
                      f"{'its hole' if line is None else 'their holes'}"
                      + ("" if line is None else ", however far apart they are")
                      + f", and a bolt {d:.0f} mm off {'it' if line is None else 'that line'}, about "
                      f"{[round(float(v)) for v in p]}, would take it as a {m / d:.0f} N pull")
    elif len(holes) == 2 and span > 2.0 * r:
        D = 0.5 * sum(np.asarray(rows[h[0]]["force"], float) for h in holes)   # each bolt's half of the load
        D, K = D - (D @ a) * a, (F - (F @ a) * a) - (D - (D @ a) * a)            # and the couple's part, as 1 / distance
        q2, q1, q0 = K @ K, 2.0 * D @ K, D @ D - (pushed / short) ** 2
        root = q1 * q1 - 4.0 * q2 * q0
        q = (-q1 + np.sqrt(root)) / (2.0 * q2) if q2 > 0 and root > 0 else 0.0
        if 0.0 < q < 1.0:
            out.insert(0, f"the two bolts at least {span / q:.0f} mm apart instead of {span:.0f}: {name!r} is pushed with {pushed:.0f} N, "
                          f"and {np.sqrt(q2):.0f} N of that is the pair keeping the part from turning")
    return out
