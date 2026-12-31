"""
A duct designed from its two ports and a flow rate.

Give each port (centre, the way it opens, round or rectangular), the flow and
what flows, and the process; `design` returns the passage that loses the least
total pressure between them, its wall as a closed mesh, what it is expected to
lose, and whether it prints.

What is chosen, and by what:

- **The path** is a fifth-order B-spline that leaves each port square to it
  with zero curvature there, so the duct meets a straight pipe without a
  crease in its curvature. Where its control points sit is what the search
  moves, and the loss below is what it minimizes. A long sweeping bend rubs
  more wall, a tight one swirls and separates; the flow settles which.
- **The change of section** from one port to the other is spread over a part
  of the path the same search picks: a short one separates, a long one leaves
  the narrow end's fast flow rubbing for longer.
- **The section** is the ports' own: round between round ports. It is changed
  only where the build direction leaves a ceiling the process cannot close
  (selfsupport.py): the crown rises to the lowest smooth top that builds, and
  only in the stretches that lean flatter than the critical angle.

The loss, all as total pressure (the flow-weighted p + rho u^2 / 2):

- wall friction: Muzychka & Yovanovich (2009) for laminar flow in any convex
  section (64/Re when round), Haaland (1983) when turbulent;
- bends, turbulent: Ito (1960), from smooth bends tested at Re 2e4 to 4e5 and
  R/D 1 to 7.5. Laminar: White's (1929) curved-pipe friction, which is for a
  coil, plus an end loss for the swirl a short bend hands to the pipe after it
  (`LAMINAR_END`, `SETTLE`). At Re 200 that is more than the coil friction. The
  end loss is loadpath's own, fitted to its laminar solver (airflow.py) on
  arcs of R/D 1 to 3 at Re 25 to 400. It is not a published number;
- widening: Rennels & Hudson (2012), narrowing: Crane TP-410, both turbulent
  and written per unit of speed change, so a smooth taper that is no cone can
  be rated. Laminar widening: the sudden one's loss (Kays 1950) eased by how
  gently it opens, a rough allowance (`LAMINAR_WIDENING`);
- entry: what the flow spends turning from uniform to developed.

The spline's curvature varies along a bend, and the published bends are arcs:
each bend is rated as the arc with the same turn and the curvature its flow
sees (the turn-weighted mean). Laminar losses still to come when the flow
leaves are `settlingAfter`, not part of the duct's own.

Range: laminar below Re 2300, turbulent above 4000, blended and flagged in
between. `solve_laminar` runs the duct itself through airflow.py; nothing in
loadpath solves a turbulent duct well enough to be a check (flow.network_flow
reads a straight pipe at Re 1000 five times too high on 14 cells), so those
rest on the published tests alone. What is outside a model's own range is in
`report["flags"]`; docs/DUCTS.md has the comparisons. Two turbulent bends
close together are added as if apart (flagged). Not here: branches,
compressible flow, heat, noise, and the flanges or sleeves that hold the ends.

Units: mm, m^3/s inside; flow is given in L/min.

    from loadpath import duct
    d = duct.design({"ports": [{"center": [0, 0, 0], "direction": [0, 0, -1], "diameter": 40},
                               {"center": [80, 0, 90], "direction": [1, 0, 0], "diameter": 30}],
                     "flow": 300, "medium": "air", "process": "sls"})
    d.report["totalPressureLoss"], d.mesh.export("duct.stl")
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

__all__ = ["design", "rate", "check", "solve_laminar", "bend_loss", "friction", "Port", "Duct", "LAMINAR_END"]

LAMINAR, TURBULENT = 2300.0, 4000.0
MIN_BEND = 1.0                   # R/D: the tightest bend Ito's tests cover, and the inside starts to separate below it
ITO_RE, ITO_RD = (2e4, 4e5), (1.0, 7.5)
# end loss of a laminar bend, in velocity heads: a (R/D)^b (1 - exp(-Re / c)) x min(turn / 90, 1); see the docstring
LAMINAR_END = (0.98, -0.83, 80.0)
LAMINAR_END_RE = 400.0           # the highest Re it was fitted at
# it is spent downstream, falling off over a (Re / 100)^b diameters: a port nearer than that passes some of it on
SETTLE = (0.85, 0.6)
# a laminar widening loses 1 - exp(-Re tan(half angle) / this) of a sudden one's: gentle ones never separate
LAMINAR_WIDENING = 6.0
CORNER = 0.2                     # mm
SAG = 0.02                       # mm: how far the mesh's flats may cut inside the round section


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if v.shape != (3,) or not n > 0:
        raise ValueError(f"expected a direction [x, y, z], got {v.tolist()}")
    return v / n


# --------------------------------------------------------------------- losses

def _laminar_fre(aspect):
    """Fanning f Re on sqrt(area) (Muzychka & Yovanovich 2009): 14.2 for a round or square section, and within
    about 10% for any convex one of that width-to-height ratio (<= 1)."""
    e = np.clip(aspect, 0.01, 1.0)
    return 12.0 / (np.sqrt(e) * (1 + e) * (1 - 192 * e / math.pi ** 5 * np.tanh(math.pi / (2 * e))))


def friction(re, *, roughness=0.0, aspect=1.0, dh_over_root_a=2.0 / math.sqrt(math.pi)):
    """Darcy friction factor on the hydraulic diameter. `roughness` is relative to it."""
    re = np.asarray(re, float)
    # exact for round: the correlation's 14.13 there is 16 / 1.128 = 14.18
    lam = 64.0 / re * (_laminar_fre(aspect) / _laminar_fre(1.0)) * (dh_over_root_a * math.sqrt(math.pi) / 2.0)
    r = np.maximum(re, TURBULENT)
    turb = (-1.8 * np.log10(6.9 / r + (np.asarray(roughness) / 3.7) ** 1.11)) ** -2
    return np.where(re < LAMINAR, lam, np.where(re > TURBULENT, turb, _blend(re, lam, turb)))


def _blend(re, low, high):
    w = np.clip((re - LAMINAR) / (TURBULENT - LAMINAR), 0.0, 1.0)
    return (1 - w) * low + w * high


def _ito(turn, rd, re):
    """Ito's (1960) smooth bend, friction along it included; turn in degrees."""
    a45 = 1 + 5.13 * rd ** -1.47
    a90 = 0.95 + 4.42 * rd ** -1.96 if rd < 9.85 else 1.0
    a180 = 1 + 5.06 * rd ** -4.52
    alpha = float(np.interp(turn, [45, 90, 180], [a45, a90, a180]))
    if re / rd ** 2 > 364:
        return 0.00431 * alpha * turn * re ** -0.17 * rd ** 0.84
    fc = 0.304 * re ** -0.25 + 0.029 * (2 * rd) ** -0.5            # his long coils (1959)
    return alpha * fc * math.radians(turn) * rd


def _laminar_bend(turn, rd, re):
    """(along it, after it): White's coil friction, and the swirl it leaves to die out."""
    f = 64.0 / re
    de = re / math.sqrt(2 * rd)
    ratio = 1.0 if de <= 11.6 else 1.0 / (1 - (1 - (11.6 / de) ** 0.45) ** (1 / 0.45))
    a, b, c = LAMINAR_END
    return f * ratio * math.radians(turn) * rd, a * rd ** b * (1 - math.exp(-re / c)) * min(turn / 90.0, 1.0)


def bend_loss(turn, rd, re, roughness=0.0) -> float:
    """Velocity heads lost in a round bend of `turn` degrees and centreline radius `rd` diameters, wall friction
    along it included. Above Re 4000 a rough wall scales Ito's smooth one by the straight pipe's friction ratio."""
    if turn <= 0:
        return 0.0
    turb = _ito(turn, rd, max(re, TURBULENT))
    if roughness:
        r = max(re, TURBULENT)
        turb *= float(friction(r, roughness=roughness) / friction(r))
    if re >= TURBULENT:
        return turb
    lam = sum(_laminar_bend(turn, rd, min(re, LAMINAR)))
    return lam if re <= LAMINAR else float(_blend(re, lam, turb))


def _widening(half):
    """Rennels & Hudson's cone factor on (v1 - v2)^2: friction left out, `half` the wall's angle to the axis (rad)."""
    deg = np.degrees(2 * np.asarray(half, float))
    small = 8.30 * np.tan(np.minimum(half, math.radians(10))) ** 1.75
    mid = 1.366 * np.sqrt(np.sin(np.radians(2 * (np.clip(deg, 20, 60) - 15)))) - 0.170
    return np.where(deg <= 20, small, np.where(deg <= 60, mid, 1.205 - 0.2 * np.sqrt((np.clip(deg, 60, 180) - 60) / 120)))


def _tapers(s, area, q, re):
    """Each run of widening or narrowing: {kind, at, end (mm along), wallAngle (deg), loss (over rho / 2, m^2/s^2),
    laminar (the share of a widening's loss that is laminar)}. s in mm, area in mm^2, q in m^3/s."""
    v = q / (area * 1e-6)
    r = np.sqrt(area / math.pi)
    half = np.arctan(np.abs(np.diff(r)) / np.diff(s))
    sign = np.sign(np.round(np.diff(v) / v.max(), 9))
    out, i = [], 0
    while i < len(sign):
        j = i
        while j < len(sign) and sign[j] == sign[i]:
            j += 1
        v1, v2 = v[i], v[j]
        if sign[i] != 0 and abs(v1 - v2) > 0.01 * max(v1, v2):
            vm, dv, h = 0.5 * (v[i:j] + v[i + 1:j + 1]), np.abs(np.diff(v[i:j + 1])), half[i:j]
            t = {"at": float(s[(i + j) // 2]), "end": float(s[j]), "wallAngle": math.degrees(float(h.max())), "laminar": 0.0}
            if sign[i] < 0:
                turb = 2 * float(np.sum(_widening(h) * (v1 - vm) * dv))
                n, rm = v2 / v1, float(np.mean(re[i:j + 1]))
                # a developed laminar profile meeting a sudden widening (Kays 1950), eased by how gently it opens
                ease = 1 - math.exp(-rm * float(np.sum(np.tan(h) * dv) / dv.sum()) / LAMINAR_WIDENING)
                lam = v1 ** 2 * (2 - 8 / 3 * n + 2 / 3 * n * n) * ease
                w = min(max((rm - LAMINAR) / (TURBULENT - LAMINAR), 0.0), 1.0)
                t |= {"kind": "widening", "loss": (1 - w) * lam + w * turb}
                t["laminar"] = (1 - w) * lam / max(t["loss"], 1e-30)
            else:
                t |= {"kind": "narrowing", "loss": 0.8 * float(np.sum(np.sin(h) * dv)) / (v2 - v1) * (v2 ** 2 - v1 * v2)}
            out.append(t)
        i = j
    return out


def _bends(s, path, kappa, d):
    """Each bend of a path as the arc the flow feels: [(turn deg, radius mm, from index, to index)]. Two peaks of
    curvature are one bend unless they turn different ways or a near-straight diameter (`d`, mm) lies between."""
    k = np.linalg.norm(kappa, axis=1)
    if k.max() * s[-1] < math.radians(3):
        return []
    axis = np.cross(np.gradient(path, axis=0), kappa)
    axis /= np.maximum(np.linalg.norm(axis, axis=1), 1e-12)[:, None]
    q = np.r_[-1.0, k, -1.0]
    peaks = np.flatnonzero((k >= q[:-2]) & (k > q[2:]) & (k > 0.05 * k.max()))
    cuts, last = [0], peaks[0]
    for p in peaks[1:]:
        m = last + int(np.argmin(k[last:p + 1]))
        low = s[last:p + 1][k[last:p + 1] < 0.1 * min(k[last], k[p])]
        gap = low[-1] - low[0] if len(low) else 0.0
        if axis[last] @ axis[p] < 0.5 or gap > d:
            cuts.append(m)
            last = p
        elif k[p] > k[last]:
            last = p
    cuts.append(len(k) - 1)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        ds = np.diff(s[a:b + 1])
        km = 0.5 * (k[a:b] + k[a + 1:b + 1])
        turn = float(km @ ds)
        if turn > math.radians(3):
            out.append((math.degrees(turn), turn / float((km ** 2) @ ds), a, b))
    return out


def _curve(path, ends=None):
    """Arclength and curvature vector of a polyline. ends: the directions it must leave and arrive in, so a turn
    squeezed in before the second point counts."""
    d = np.diff(path, axis=0)
    ds = np.linalg.norm(d, axis=1)
    s = np.r_[0.0, np.cumsum(ds)]
    t = d / ds[:, None]
    k = np.zeros_like(path)
    k[1:-1] = np.diff(t, axis=0) / (0.5 * (ds[1:] + ds[:-1]))[:, None]
    if ends is not None:
        k[0], k[-1] = (t[0] - ends[0]) / (0.5 * ds[0]), (ends[1] - t[-1]) / (0.5 * ds[-1])
    return s, k


def _left(length, re, d):
    """Share of a laminar end loss still to be spent `length` mm on."""
    return math.exp(-max(length, 0.0) / (d * SETTLE[0] * (min(re, LAMINAR) / 100.0) ** SETTLE[1]))


def _fluid(medium):
    from .heatx_thermal import FLUIDS, Fluid
    if isinstance(medium, Fluid):
        return medium
    if medium not in FLUIDS:
        raise ValueError(f"medium must be one of {sorted(FLUIDS)} or a heatx_thermal.Fluid, got {medium!r}")
    return FLUIDS[medium]


def rate(path, area, flow, *, perimeter=None, aspect=None, medium="air", roughness=0.0, entry="uniform",
         ends=None) -> dict:
    """The total pressure a duct loses, from published coefficients (module docstring).

    path: (n, 3) mm along the centreline. area, perimeter: mm^2, mm, one per point or a number (perimeter: round
    when left out). aspect: the section's short over long side. flow: L/min. roughness: the wall's sand-grain
    height, mm (0 smooth; a printed wall is not, so give it when you have it). entry: "uniform" (a plenum with a
    rounded lip, a fan), "developed" (a long pipe before it) or "sharp" (a square-edged hole in a wall).
    ends: the flow's direction at each end, if the path's own first and last steps may turn from it."""
    path = np.asarray(path, float)
    n = len(path)
    fl = _fluid(medium)
    s, kappa = _curve(path, ends)
    A = np.broadcast_to(np.asarray(area, float), n).astype(float)
    P = np.broadcast_to(np.asarray(perimeter, float), n) if perimeter is not None else 2 * np.sqrt(math.pi * A)
    asp = np.broadcast_to(np.asarray(1.0 if aspect is None else aspect, float), n)
    if not flow > 0 or not (A > 0).all():
        raise ValueError("flow and area must be positive")
    dh = 4 * A / P
    q = flow / 60000.0
    v = q / (A * 1e-6)
    re = fl.rho * v * dh * 1e-3 / fl.mu
    head = 0.5 * fl.rho
    f = friction(re, roughness=roughness / dh, aspect=asp, dh_over_root_a=dh / np.sqrt(A))
    g = f / dh * v ** 2
    wall = float(np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(s)))
    after = 0.0
    flags, parts, bends = [], {"friction": head * wall}, []
    re_max, re_min = float(re.max()), float(re.min())
    for turn, radius, a, b in _bends(s, path, kappa, float(dh.mean())):
        w = np.linalg.norm(kappa[a:b + 1], axis=1) + 1e-12
        d, vb, rb = (float(np.average(x[a:b + 1], weights=w)) for x in (dh, v, re))
        rd = radius / d
        k = bend_loss(turn, rd, rb, roughness / d)
        fb = float(friction(rb, roughness=roughness / d))
        excess = max(k - fb * math.radians(turn) * rd, 0.0)          # friction along it is in `wall` already
        if rb < TURBULENT:                                            # what its swirl still costs past the port
            mid = float(np.average(s[a:b + 1], weights=w))
            left = _left(s[-1] - mid - 0.5 * math.radians(turn) * radius, rb, d)
            tail = _laminar_bend(turn, rd, min(rb, LAMINAR))[1] * min((TURBULENT - rb) / (TURBULENT - LAMINAR), 1.0) * left
            excess -= tail
            after += head * vb ** 2 * tail
        bends.append({"turn": round(turn, 2), "radius": round(radius, 2), "radiusOverDiameter": round(rd, 3),
                      "lossCoefficient": k, "pressure": head * vb ** 2 * excess, "at": path[(a + b) // 2].round(2).tolist()})
        if rb > TURBULENT and not (ITO_RE[0] <= rb <= ITO_RE[1] and ITO_RD[0] <= rd <= ITO_RD[1]):
            flags.append(f"bend at Re {rb:.0f}, R/D {rd:.2f}: outside Ito's tests (Re 2e4 to 4e5, R/D 1 to 7.5)")
        elif rb <= LAMINAR and rb > LAMINAR_END_RE:
            flags.append(f"laminar bend at Re {rb:.0f}: the end loss was fitted up to Re {LAMINAR_END_RE:.0f}")
    if len(bends) > 1:
        flags.append("bends follow each other: rated as if apart, no published coefficient for the pair")
    parts["bends"] = float(sum(b["pressure"] for b in bends))
    tapers = _tapers(s, A, q, re)
    for t in tapers:
        t["pressure"] = head * t["loss"]
        if t["laminar"]:
            tail = t["pressure"] * t["laminar"] * _left(s[-1] - t["end"], re_min, float(dh[-1]))
            t["pressure"] -= tail
            after += tail
    for kind in ("widening", "narrowing"):
        parts[kind] = float(sum(t["pressure"] for t in tapers if t["kind"] == kind))
    if any(t["laminar"] for t in tapers):
        flags.append("laminar widening: a rough allowance, fitted to a few solved cases; use solve_laminar")
    # uniform to developed: the pressure spent beyond friction and the profile's own energy; Shah & London 1978
    # give 1.25 (laminar, one of it kinetic), about 0.04 of a head is left turbulent (Idelchik's rounded entry)
    k_in = {"developed": 0.0, "uniform": 0.25 if re[0] < LAMINAR else 0.04, "sharp": 0.5}
    if entry not in k_in:
        raise ValueError(f"entry must be one of {sorted(k_in)}, got {entry!r}")
    parts["entry"] = head * v[0] ** 2 * k_in[entry]
    total = float(sum(parts.values()))
    if re_min < TURBULENT and re_max > LAMINAR:
        flags.append(f"Re {re_min:.0f} to {re_max:.0f}: between laminar (2300) and turbulent (4000), either can happen")
    # kinetic energy per head of the mean speed: 2 for a developed laminar profile, ~1.06 turbulent
    a1, a2 = (1.0 if entry != "developed" else 2.0 if re[0] < LAMINAR else 1.06), (2.0 if re[-1] < LAMINAR else 1.06)
    return {"totalPressureLoss": total, "lossCoefficient": total / (head * v[0] ** 2),
            "staticPressureDrop": total + head * (a2 * v[-1] ** 2 - a1 * v[0] ** 2),
            "exitVelocityPressure": head * a2 * v[-1] ** 2,      # lost too if it blows into a room
            "parts": {k: float(x) for k, x in parts.items()}, "bends": bends,
            "tapers": [{"kind": t["kind"], "at": round(t["at"], 2), "wallAngle": round(t["wallAngle"], 2),
                        "pressure": float(t["pressure"])} for t in tapers],
            "settlingAfter": float(after),                       # spent in a pipe that follows, not in the duct
            "reynolds": [re_min, re_max], "velocity": [float(v[0]), float(v[-1])], "length": float(s[-1]),
            "flags": flags}


# ------------------------------------------------------------------- geometry

@dataclass
class Port:
    """One open end: `center` (mm), `direction` pointing out of the duct, and `diameter`, or `size` [width, height]
    with `across` the way its width runs."""
    center: np.ndarray
    direction: np.ndarray
    diameter: float | None = None
    size: tuple | None = None
    across: np.ndarray | None = None

    @classmethod
    def read(cls, spec, name="port"):
        if isinstance(spec, Port):
            return spec
        extra = set(spec) - {"center", "direction", "diameter", "size", "across"}
        if extra:
            raise ValueError(f"{name}: unknown {sorted(extra)}; a port has center, direction, and diameter, or size and across")
        try:
            c, d = np.asarray(spec["center"], float), _unit(spec["direction"])
        except KeyError as exc:
            raise ValueError(f"{name} is missing {exc.args[0]!r}") from None
        dia, size = spec.get("diameter"), spec.get("size")
        if c.shape != (3,) or (dia is None) == (size is None):
            raise ValueError(f"{name} needs a center [x, y, z] and either a diameter or a size [width, height]")
        if min(np.atleast_1d(dia if size is None else size)) <= 0 or (size is not None and len(size) != 2):
            raise ValueError(f"{name}: diameter or size must be positive")
        across = None
        if size is not None:
            if spec.get("across") is None:
                raise ValueError(f"{name}: a rectangular port needs `across`, the way its width runs")
            a = _unit(spec["across"])
            across = a - (a @ d) * d
            if np.linalg.norm(across) < 0.5:
                raise ValueError(f"{name}: `across` must lie in the port's plane")
            across = _unit(across)
        return cls(c, d, None if dia is None else float(dia), None if size is None else tuple(map(float, size)), across)

    @property
    def area(self):
        return math.pi / 4 * self.diameter ** 2 if self.size is None else self.size[0] * self.size[1]

    def reach(self):
        """Half its longest way across."""
        return 0.5 * (self.diameter if self.size is None else math.hypot(*self.size))

    def outline(self):
        """Width, height and corner radius: every section between two ports is a rounded rectangle, a circle one
        that is all corner. A sharp corner is drawn at CORNER, finer than any of the processes print one."""
        if self.size is None:
            return np.array([self.diameter, self.diameter, self.diameter / 2])
        return np.array([*self.size, min(CORNER, min(self.size) / 4)])


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _spline(ctrl, n):
    from scipy.interpolate import BSpline
    m = len(ctrl)
    k = 5
    t = np.r_[np.zeros(k), np.linspace(0, 1, m - k + 1), np.ones(k)]
    return BSpline(t, ctrl, k)(np.linspace(0, 1, n))


def _resample(path, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    from scipy.interpolate import CubicSpline
    return CubicSpline(s, path)(q)


def _frames(path, t0, t1, across0):
    """Tangents and a section frame carried along the path without spinning (double reflection, Wang 2008)."""
    T = np.gradient(path, axis=0, edge_order=2)
    T /= np.linalg.norm(T, axis=1)[:, None]
    T[0], T[-1] = t0, t1
    X = np.empty_like(path)
    X[0] = across0
    for i in range(len(path) - 1):
        v = path[i + 1] - path[i]
        c = v @ v
        r = X[i] - 2 / c * (v @ X[i]) * v
        t = T[i] - 2 / c * (v @ T[i]) * v
        w = T[i + 1] - t
        cc = w @ w
        x = r - (2 / cc * (w @ r) * w if cc > 1e-24 else 0)
        x -= (x @ T[i + 1]) * T[i + 1]
        X[i + 1] = x / np.linalg.norm(x)
    return T, X, np.cross(T, X)


def _any_across(d):
    e = np.eye(3)[int(np.argmin(np.abs(d)))]
    return _unit(np.cross(d, e))


@dataclass
class Duct:
    """path: centreline points; tangent, x, y: the section frame at each; inner, outer: (path points, section
    points, 2) the outlines of the passage and of the outside in that frame, point against point; mesh: the
    printed wall, closed; passage: the space inside, closed; report: `rate`'s, plus the design's own numbers."""
    ports: list
    path: np.ndarray
    tangent: np.ndarray
    x: np.ndarray
    y: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    spec: dict
    process: str
    build: np.ndarray | None = None
    report: dict = field(default_factory=dict)

    def _loops(self, p):
        return self.path[:, None] + p[..., :1] * self.x[:, None] + p[..., 1:] * self.y[:, None]

    @property
    def mesh(self):
        return _tube(self._loops(self.outer), self._loops(self.inner))

    @property
    def passage(self):
        return _tube(self._loops(self.inner))

    def section(self):
        """area, perimeter, short over long side at each point of the path."""
        p = self.inner
        q = np.roll(p, -1, axis=1)
        area = 0.5 * np.sum(p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0], axis=1)
        w = np.ptp(p, axis=1)
        return area, np.linalg.norm(q - p, axis=2).sum(1), w.min(1) / w.max(1)

    def inside(self, points):
        """Which points lie in the passage, and how far along the path (mm) each is."""
        from scipy.spatial import cKDTree
        far = np.linalg.norm(self.inner, axis=2)
        phi = np.unwrap(np.arctan2(self.inner[..., 1], self.inner[..., 0]), axis=1)
        fine = _resample(self.path, 8 * len(self.path))
        d, i = cKDTree(fine).query(points, distance_upper_bound=1.01 * far.max())
        out, at = np.zeros(len(points), bool), np.zeros(len(points))
        hit = np.flatnonzero(np.isfinite(d))
        s = np.linspace(0, _curve(self.path)[0][-1], len(fine))
        at[hit] = s[i[hit]]
        j = np.clip(np.rint(i[hit] / 8 * (len(self.path) - 1) / (len(self.path) - 1 / 8)).astype(int), 0, len(self.path) - 1)
        rel = points[hit] - fine[i[hit]]
        ph = np.arctan2(np.sum(rel * self.y[j], 1), np.sum(rel * self.x[j], 1))
        lim = np.empty(len(hit))
        for st in np.unique(j):
            m = j == st
            lim[m] = _reach_at(self.inner[st], phi[st], ph[m])
        out[hit] = d[hit] < lim
        a, b = self.path[0], self.path[-1]
        ends = ((points - a) @ self.tangent[0] < 0) & (at < far.max()) | \
               ((points - b) @ self.tangent[-1] > 0) & (at > s[-1] - far.max())
        return out & ~ends, at


def _reach_at(p, phi, angle):
    """How far the closed outline `p`, its points at rising angles `phi`, reaches in each direction `angle`."""
    m = len(p)
    a = phi[0] + (angle - phi[0]) % (2 * math.pi)
    k = np.clip(np.searchsorted(np.r_[phi, phi[0] + 2 * math.pi], a, side="right") - 1, 0, m - 1)
    p0, e = p[k], p[(k + 1) % m] - p[k]
    u = np.stack([np.cos(angle), np.sin(angle)], -1)
    return (p0[:, 0] * e[:, 1] - p0[:, 1] * e[:, 0]) / (u[:, 0] * e[:, 1] - u[:, 1] * e[:, 0])


def _tube(outer, inner=None):
    """A closed mesh from rings of points: a tube wall, or a solid when there is no inner surface."""
    import trimesh
    n, m = outer.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    a, b = (i * m + j).ravel(), (i * m + (j + 1) % m).ravel()
    side = np.r_[np.c_[a, b, b + m], np.c_[a, b + m, a + m]]
    k = np.arange(m)
    k1 = (k + 1) % m
    if inner is None:
        v = np.r_[outer.reshape(-1, 3), outer[0].mean(0)[None], outer[-1].mean(0)[None]]
        end = (n - 1) * m
        f = np.r_[side, np.c_[k1, k, np.full(m, n * m)], np.c_[end + k, end + k1, np.full(m, n * m + 1)]]
    else:
        v = np.r_[outer.reshape(-1, 3), inner.reshape(-1, 3)]
        o, e = n * m, (n - 1) * m
        f = np.r_[side, side[:, ::-1] + o, np.c_[k1, k, o + k], np.c_[k1, o + k, o + k1],
                  np.c_[e + k, e + k1, o + e + k1], np.c_[e + k, o + e + k1, o + e + k]]
    return trimesh.Trimesh(v, f, process=False)


def _crown(psi, r, lean, process, grow=0.0):
    """Distance to a round section's outline at angle `psi` from straight up, its top raised to the least height
    `process` closes (selfsupport.py, generalized to an axis leaning `lean` radians from level: the crown flatter
    than the critical angle narrows as the bore stands up, and is gone once it leans past that angle)."""
    from .selfsupport import DESIGN_MARGIN, SELF_SUPPORT, needs_shaping, round_limit
    base = np.full_like(psi, r + grow)
    if not needs_shaping(process):
        return base
    crit = math.radians(SELF_SUPPORT[process]["criticalAngle"])
    c = math.cos(crit) / max(math.cos(lean), 1e-9)
    if c >= 1:
        return base
    pc = math.acos(c)                                                  # where the round top turns too flat
    tip = DESIGN_MARGIN * round_limit(process) * math.sin(crit) / (2 * math.sin(pc))
    if tip >= r:
        return base
    up = (r - tip) / math.cos(pc)
    psi = np.abs((psi + math.pi) % (2 * math.pi) - math.pi)
    t = tip + grow
    pt = math.atan2(t * math.sin(pc), up + t * math.cos(pc))
    flank = (r + grow) / np.cos(np.minimum(np.abs(psi - pc), 1.5))
    cap = up * np.cos(psi) + np.sqrt(np.maximum(t * t - (up * np.sin(psi)) ** 2, 0))
    return np.where(psi <= pt, cap, np.where(psi <= pc, flank, base))


def _sections(ports, path, window, wall, process=None, build=None):
    """Frames and inner / outer polar sections for a path."""
    a, b = ports
    x0 = a.across if a.across is not None else _any_across(a.direction)
    T, X, Y = _frames(path, -a.direction, b.direction, x0)
    s = _curve(path)[0]
    if b.across is not None:                                          # turn to meet the far port's sides, the short way
        ang = math.atan2(b.across @ Y[-1], b.across @ X[-1])
        step = math.pi / 2 if b.size[0] == b.size[1] and a.size is None else math.pi
        ang -= step * round(ang / step)
        if a.size is None:
            tw = np.full(len(s), ang)                                 # round start: no twist needed, only another zero
        else:
            tw = ang * _smooth(s / s[-1])
        X, Y = (np.cos(tw)[:, None] * X + np.sin(tw)[:, None] * Y, -np.sin(tw)[:, None] * X + np.cos(tw)[:, None] * Y)
    r = max(p.reach() for p in ports) + wall
    quarter = int(np.clip(math.ceil(math.pi / 4 / math.acos(max(1 - SAG / r, 0.5))), 6, 64))
    # half a step in from each quarter's ends, so neither a circle's quarters nor a square's sides share a point
    al = ((np.arange(quarter) + 0.5) / quarter + np.arange(4)[:, None]).ravel() * math.pi / 2
    normal = np.stack([np.cos(al), np.sin(al)], -1)
    side = np.sign(np.round(normal, 12))
    w = _smooth((s / s[-1] - window[0]) / max(window[1] - window[0], 1e-6))[:, None]
    W, H, C = (((1 - w) * a.outline() + w * b.outline())[:, i, None] for i in range(3))
    inner = side * np.stack([np.broadcast_to(z, (len(s), len(al))) for z in (W / 2 - C, H / 2 - C)], -1) + C[..., None] * normal
    slope = np.sum(np.gradient(inner, s, axis=0) * normal, -1)
    t = wall * np.sqrt(1 + slope ** 2)                                # the wall is measured square to its surface
    outer = inner + t[..., None] * normal
    if build is not None and all(p.size is None for p in ports):
        u = np.asarray(build, float)
        for i in range(len(path)):
            lean = math.asin(min(abs(float(T[i] @ u)), 1.0))
            up = u - (u @ T[i]) * T[i]
            if np.linalg.norm(up) < 1e-6:
                continue
            psi = al - math.atan2(up @ Y[i], up @ X[i])
            ri, ti = float(C[i, 0]), float(t[i, 0])
            # the port is as drawn: the top rises over the first diameter, where a support still comes out again
            g = float(_smooth(min(s[i] / a.diameter, (s[-1] - s[i]) / b.diameter)))
            inner[i] += g * (_crown(psi, ri, lean, process) - ri)[:, None] * normal
            outer[i] += g * (_crown(psi, ri, lean, process, ti) - ri - ti)[:, None] * normal
    return T, X, Y, inner, outer


# --------------------------------------------------------------------- design

def _controls(x, ports, free):
    a, b = ports
    ha, ka, hb, kb = np.exp(x[:4]) + 0.05 * (a.reach() + b.reach())     # apart, or the bend hides in a point
    c = [a.center, a.center - a.direction * ha, a.center - a.direction * (ha + ka)]
    c += [np.asarray(x[6 + 3 * i:9 + 3 * i]) for i in range(free)]
    c += [b.center - b.direction * (hb + kb), b.center - b.direction * hb, b.center]
    return np.array(c)


def _window(x):
    mid, half = 1 / (1 + math.exp(-x[4])), 0.5 / (1 + math.exp(-x[5]))
    lo, hi = max(mid - half, 0.0), min(mid + half, 1.0)
    return lo, max(hi, lo + 0.02)


def _search(ports, flow, medium, roughness, entry, wall, avoid, clearance, inside):
    """The path and taper that lose the least, among those that fit."""
    from scipy.optimize import minimize
    a, b = ports
    span = float(np.linalg.norm(b.center - a.center))
    size = 2 * max(p.reach() for p in ports)
    ref = 0.5 * _fluid(medium).rho * (flow / 60000 / (min(a.area, b.area) * 1e-6)) ** 2
    ra, rb = a.reach(), b.reach()
    ends = (-a.direction, b.direction)

    def misfit(path, w):
        """How far it breaks the rules, in diameters: bends tighter than MIN_BEND or folding the wall, a keep-out
        entered, the envelope left, and a passage that runs into itself."""
        s, k = _curve(path, ends)
        r = (1 - w) * ra + w * rb
        out = max(float(np.max(np.linalg.norm(k, axis=1) * np.maximum(2 * r * MIN_BEND, r + wall))) - 1.0, 0.0)
        full = r + wall + clearance
        for sh in avoid:
            out += max(float(np.max(full - sh.sdf(path))), 0.0) / size
        if inside is not None:                                       # (the ports may sit on the envelope's own face)
            m = (s > full[0]) & (s < s[-1] - full[-1])
            if m.any():
                out += max(float(np.max((inside.sdf(path) + r + wall)[m])), 0.0) / size
        far = np.abs(s[:, None] - s[None]) > math.pi * full.max()
        if far.any():
            d = np.linalg.norm(path[:, None] - path[None], axis=2)
            out += max(float(np.max((full[:, None] + full[None] - d)[far])), 0.0) / size
        return out

    def folded(fine):
        """How sharply the spline doubles back between two of its own points: too short a loop to show in `path`."""
        t = np.diff(fine, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
        return max(0.8 - float(np.min(np.sum(t[1:] * t[:-1], axis=1))), 0.0)

    def cost(x, free, n=60):
        if np.any(np.abs(x[:4]) > 12) or np.any(np.abs(x[4:6]) > 8):
            return 1e6
        fine = _spline(_controls(x, ports, free), 3 * n)
        path = _resample(fine, n)
        s = np.linspace(0, 1, n)
        lo, hi = _window(x)
        w = _smooth((s - lo) / (hi - lo))
        area = (math.sqrt(a.area) * (1 - w) + math.sqrt(b.area) * w) ** 2
        got = rate(path, area, flow, medium=medium, roughness=roughness, entry=entry, ends=ends)
        loss = (got["totalPressureLoss"] + got["settlingAfter"]) / ref
        return loss + 100 * (misfit(path, w) + folded(fine)) * (1 + loss)

    best = None
    chord = (b.center - a.center) / max(span, 1e-9)
    side = [_any_across(chord)]
    side.append(np.cross(chord, side[0]))
    for free in (0, 1, 2):
        starts = []
        for h in (0.12, 0.25, 0.45):
            head = [math.log(max(h * span, 0.2 * size))] * 4 + [0.0, 2.0]
            if free == 0:
                starts.append(head)
            elif h == 0.25:                                          # past an obstacle on any side
                for d in (side[0], -side[0], side[1], -side[1]):
                    mids = [a.center + (b.center - a.center) * (i + 1) / (free + 1) + d * (0.4 * span + size)
                            for i in range(free)]
                    starts.append(head + list(np.concatenate(mids)))
        tries = [minimize(cost, x0, args=(free,), method="Nelder-Mead",
                          options={"maxiter": 250 * (1 + free), "xatol": 1e-2, "fatol": 1e-4, "adaptive": True}) for x0 in starts]
        r = min(tries, key=lambda t: t.fun)
        r = minimize(cost, r.x, args=(free, 120), method="Nelder-Mead", options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-5})
        fine = _spline(_controls(r.x, ports, free), 2000)
        path = _resample(fine, 120)
        lo, hi = _window(r.x)
        bad = misfit(path, _smooth((np.linspace(0, 1, 120) - lo) / (hi - lo))) + folded(fine)
        if best is None or bad < best[2]:
            best = (r.x, free, bad)
        if bad < 0.01:
            break
    x, free, bad = best
    if bad >= 0.01:
        raise ValueError(f"no duct fits: the best path found still breaks a limit by {bad:.2f} diameters (bend radius "
                         f"under {MIN_BEND:g} diameter, a keep-out, the envelope, or the duct meeting itself). Move the "
                         "ports apart, turn them toward each other, or make the duct smaller")
    return _controls(x, ports, free), _window(x)


_SPEC = {"ports", "flow", "medium", "process", "wall", "roughness", "entry", "keepOut", "clearance", "envelope", "build"}


def design(spec: dict, base_dir=None) -> Duct:
    """A duct from `spec`:

    ports: two of {center, direction (out of the duct), diameter | size [width, height] + across}, inlet first.
    flow: L/min. medium: air (default), water, glycol50, oil, water60 or a heatx_thermal.Fluid.
    process: sls (default), mjf, fdm, sla, dlp, lpbf. build: the way layers stack ([x, y, z]); chosen when left out.
    wall: mm; the process's published minimum (dfm_reference), with 20% over it, when left out.
    roughness: mm; entry: as `rate`. keepOut: shapes (loadpath.shapes) to stay `clearance` mm (1) off.
    envelope: a shape the duct stays inside, except where it leaves through its ports."""
    from .dfm_reference import PROCESSES
    from .selfsupport import SELF_SUPPORT
    from .shapes import shape_from_spec

    extra = set(spec) - _SPEC
    if extra:
        raise ValueError(f"unknown duct field {sorted(extra)}; a duct has {sorted(_SPEC)}")
    if not isinstance(spec.get("ports"), (list, tuple)) or len(spec["ports"]) != 2:
        raise ValueError("a duct has two ports, the inlet first")
    ports = [Port.read(p, n) for p, n in zip(spec["ports"], ("inlet", "outlet"))]
    flow = spec.get("flow")
    if not isinstance(flow, (int, float)) or not flow > 0:
        raise ValueError("flow must be a positive number, L/min")
    process = spec.get("process", "sls")
    if process not in SELF_SUPPORT:
        raise ValueError(f"process must be one of {sorted(SELF_SUPPORT)}, got {process!r}")
    wall = float(spec.get("wall") or 1.2 * PROCESSES[process]["minWall"])
    kw = {"medium": spec.get("medium", "air"), "roughness": float(spec.get("roughness", 0.0)), "entry": spec.get("entry", "uniform")}
    _fluid(kw["medium"])
    avoid = [shape_from_spec(k, base_dir) for k in spec.get("keepOut", [])]
    env = shape_from_spec(spec["envelope"], base_dir) if spec.get("envelope") is not None else None
    ctrl, window = _search(ports, flow, kw["medium"], kw["roughness"], kw["entry"], wall, avoid,
                           float(spec.get("clearance", 1.0)), env)
    rough = _spline(ctrl, 2000)
    length = _curve(rough)[0][-1]
    k = np.linalg.norm(_curve(rough)[1], axis=1).max()
    # stations close enough that the mesh stays SAG inside the bend's outer wall, and no longer than a mesh face is wide
    r = max(p.reach() for p in ports) + wall
    step = min(math.sqrt(8 * SAG * r) if k * r < 1e-6 else math.sqrt(8 * SAG / (k * (1 + k * r))), r / 4)
    path = _resample(rough, int(np.clip(math.ceil(length / step) + 1, 40, 600)))

    def make(build):
        T, X, Y, inner, outer = _sections(ports, path, window, wall, process, build)
        return Duct(ports, path, T, X, Y, inner, outer, dict(spec), process, build)

    build = spec.get("build")
    d = make(_unit(build)) if build is not None else min((make(u) for u in _directions(ports, path)), key=_build_cost)
    area, per, asp = d.section()
    d.report = {**rate(path, area, flow, perimeter=per, aspect=asp, ends=(-ports[0].direction, ports[1].direction), **kw), "wall": wall, "process": process,
                "build": d.build.round(4).tolist(), "volume": float(d.mesh.volume), "taperOver": [round(v, 3) for v in window],
                "raisedCrown": round(_raised(d), 3)}
    return d


def _raised(d):
    """The most a round section's top stands above its circle, as a share of the radius."""
    if any(p.size is not None for p in d.ports):
        return 0.0
    r = np.linalg.norm(d.inner, axis=2)
    return float((r.max(1) / r.min(1)).max() - 1)


def _directions(ports, path):
    """Ways up worth trying: each port on the plate, the path's own plane on the plate, and the axes."""
    c = path - path.mean(0)
    flat = np.linalg.svd(c, full_matrices=False)[2][2]
    out = []
    for u in [-ports[0].direction, ports[0].direction, -ports[1].direction, ports[1].direction, flat, -flat, *np.eye(3), *-np.eye(3)]:
        if not any(u @ o > 0.9999 for o in out):
            out.append(np.asarray(u, float))
    return out


def _build_cost(d):
    """What a way up costs: the passage's ceilings that cannot be built (nothing removes a support there), then the
    outside that needs one, then height. Powder carries everything, so there only height counts."""
    from .selfsupport import needs_shaping
    h = float(np.ptp(d.mesh.vertices @ d.build))
    if not needs_shaping(d.process):
        return 0.0, 0.0, h
    m = d.mesh
    out = np.arange(len(m.faces)) < 2 * (len(d.path) - 1) * d.inner.shape[1]
    down = -(m.face_normals @ d.build) > math.cos(math.radians(45)) + 1e-3
    return round(_ceilings(d)["unbuildableArea"], 1), float(m.area_faces[out & down].sum()), h


def _ceilings(d):
    """The passage's ceilings against what the process closes unsupported (heatx's rule for a plenum), leaving out
    one diameter at each open end, where a support can be pulled out."""
    from .heatx import _ceiling_spans
    from .selfsupport import SELF_SUPPORT, needs_shaping
    if not needs_shaping(d.process):
        return {"unbuildableArea": 0.0, "widestSpan": 0.0}
    m = d.passage
    n = (len(d.path) - 1) * d.inner.shape[1]
    s = _curve(d.path)[0]
    mid = 0.5 * (s[1:] + s[:-1])
    deep = (mid > 2 * d.ports[0].reach()) & (mid < s[-1] - 2 * d.ports[1].reach())
    keep = np.r_[np.tile(np.repeat(deep, d.inner.shape[1]), 2), np.zeros(len(m.faces) - 2 * n, bool)]
    up = m.face_normals @ d.build                                    # the passage's top is the wall's ceiling
    crit = float(SELF_SUPPORT[d.process]["criticalAngle"])
    runs = [_ceiling_spans(SimpleNamespace(process=d.process), m, keep & (up > math.cos(math.radians(t)) + 1e-3), t)
            for t in (5.0, 15.0, 30.0, crit)]
    return max(runs, key=lambda r: (r["unbuildableArea"], r["widestSpan"]))


def check(d: Duct) -> dict:
    """Can `d.process` make it: one closed body, a wall that forms, no ceiling inside that a support would have to
    hold, and what the outside needs. `ok` is all but the last, which is a cost: those supports come off."""
    from .dfm_reference import PROCESSES
    mesh = d.mesh
    out = {"process": d.process, "build": d.build.round(4).tolist(), "closed": bool(mesh.is_watertight and mesh.volume > 0)}
    ceilings = _ceilings(d)
    out["ceilings"] = ceilings
    problems = [] if out["closed"] else ["the wall is not a closed body"]
    if ceilings["unbuildableArea"] > 1.0:
        problems.append(f"{ceilings['unbuildableArea']:.0f} mm^2 of ceiling inside spans {ceilings['widestSpan']:g} mm, more than "
                        f"{d.process} closes, and no support comes out from there")
    # square to the wall, from each inner point to the outer surface
    import trimesh
    outer = _tube(d._loops(d.outer))
    outer = trimesh.Trimesh(outer.vertices, outer.faces[:2 * (len(d.path) - 1) * d.inner.shape[1]], process=False)   # no end faces
    pts = d._loops(d.inner)[2:-2:max(len(d.path) // 20, 1), ::max(d.inner.shape[1] // 24, 1)].reshape(-1, 3)
    thin = float(np.abs(trimesh.proximity.closest_point(outer, pts)[1]).min())
    out["thinnestWall"] = round(thin, 3)
    limit = PROCESSES[d.process]["minWall"]
    if thin < limit:
        problems.append(f"the wall is {thin:.2f} mm at its thinnest, under {d.process}'s {limit:g} mm")
    if d.process in ("sls", "mjf", "sla", "dlp"):
        from .processcheck import check_process
        rep = check_process(mesh, d.process, build=tuple(d.build))
        out["processCheck"] = {"ok": rep["ok"], "warnings": rep["warnings"]}
        if not rep["ok"]:
            problems += rep["warnings"]
    else:
        from .printcheck import check_print
        rep = check_print(mesh, d.build, process=d.process)
        out["supports"] = {k: rep[k] for k in ("supportArea", "supportVolume")}
        out["warnings"] = rep["warnings"]
    return {"ok": not problems, "problems": problems, **out}


def solve_laminar(d: Duct, flow=None, *, medium=None, cells: int = 14, max_iter: int = 800, relax=(0.7, 0.9, 1.0),
                  verbose=False) -> dict:
    """The duct's total pressure loss solved by loadpath's laminar solver (airflow.solve) in place of coefficients,
    against `rate` at the same flow: {"solved", "rated" (Pa), "ratio", "reynolds", "converged"}.

    flow, medium: as the design's unless given. The solver knows air; another fluid is run as air at the same
    Reynolds number, which is the same flow. cells: voxels across the narrower port. The far port has to open
    along an axis when the near one does (square, straight or offset), since the solver's box opens on its faces.
    Curved walls are stairs on this grid and rub more: a creeping bend reads 1.7 / cells too much friction, so
    15% at 14 cells and 9% at 20, straight pipes about 1%."""
    from . import airflow
    from .convection import air_properties

    a, b = d.ports
    flow = float(flow if flow is not None else d.spec["flow"])
    fl = _fluid(medium if medium is not None else d.spec.get("medium", "air"))
    area, per, asp = d.section()
    rated = rate(d.path, area, flow, perimeter=per, aspect=asp, medium=fl, ends=(-a.direction, b.direction))
    if rated["reynolds"][1] > LAMINAR:
        raise ValueError(f"Re {rated['reynolds'][1]:.0f}: solve_laminar is for laminar flow, under {LAMINAR:.0f}")
    x = -a.direction
    y = b.direction - (b.direction @ x) * x
    y = _unit(y) if np.linalg.norm(y) > 1e-3 else _any_across(x)
    R = np.stack([x, y, np.cross(x, y)])
    out_dir = R @ b.direction
    ax = int(np.argmax(np.abs(out_dir)))
    if abs(out_dir[ax]) < 0.9999 or (ax == 0 and out_dir[0] < 0):
        raise ValueError("solve_laminar needs the outlet square to the inlet or along it, so both open on faces of its box")
    h = min(np.ptp(d.inner, axis=1).min(), *(p.outline()[:2].min() for p in d.ports)) / cells
    pts = d._loops(d.inner).reshape(-1, 3) @ R.T
    lo, hi = pts.min(0) - 1.01 * h, pts.max(0) + 1.01 * h
    start, stop = float(R[0] @ a.center), float(R[ax] @ b.center)
    if pts[:, 0].min() < start - 0.02 * h or pts[:, ax].max() > stop + 0.02 * h:
        raise ValueError("solve_laminar needs the duct to lie between its ports' planes")
    lo[0] = start
    n = np.ceil((hi - lo) / h).astype(int)
    n[ax] = max(round((stop - lo[ax]) / h), 1)
    if ax != 0:
        lo[ax] = stop - n[ax] * h                                     # the outlet lies on a cell face, the inlet too
    c = np.stack(np.meshgrid(*(lo[i] + h * (np.arange(n[i]) + 0.5) for i in range(3)), indexing="ij"), -1).reshape(-1, 3)
    wet, _ = d.inside(c @ R)
    wet = wet.reshape(n)
    rho, _, _, mu = (float(v) for v in air_properties(25.0))
    q = flow / 60000 * (fl.rho / fl.mu) * (mu / rho)                  # the same Reynolds number, in air
    sides = {f"{i}{e}": "wall" for i in "xyz" for e in "-+"}
    sides["x-"] = {"kind": "inlet", "velocity": q / (float(wet[0].sum()) * (h * 1e-3) ** 2)}
    sides["xyz"[ax] + "+"] = "open"
    r = airflow.solve(~wet, h, k=1.0, ambient=25.0, film=25.0, sides=sides, gravity=(0, 0, 0), relax=relax, tol=1e-3,
                      max_iter=max_iter, verbose=verbose)
    pt = r.p + 0.5 * rho * np.sum(r.velocity ** 2, axis=0)

    def through(axis, i):
        m = np.take(wet, i, axis)
        un = np.take(r.velocity[axis], i, axis)[m]
        return float((np.take(pt, i, axis)[m] * un).sum() / un.sum())

    scale = fl.rho / rho * (flow / 60000 / q) ** 2
    solved = (through(0, 0) - through(ax, n[ax] - 1)) * scale
    return {"solved": solved, "rated": rated["totalPressureLoss"], "ratio": rated["totalPressureLoss"] / solved,
            "reynolds": rated["reynolds"], "converged": bool(r.converged), "iterations": r.iterations,
            "cells": int(wet.sum()), "voxel": float(h)}
