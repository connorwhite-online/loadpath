"""Shafts, springs, gear teeth and fillet welds, by their textbook closed forms.

hardware.py reads a bearing or a pin against the reaction on its seat. The
elements here need more than one reaction: a shaft's deflection and critical
speed need the whole shaft, a spring its winding, a gear its mating gear, a
weld its whole bead. The study lists them in `machineElements`; the result is
report["machineElements"], one row per element with a list of `checks`
(value, limit, margin, required margin, criterion), and a warning for each
check that fails. Shafts, springs and gears do not depend on the part, so
`loadpath check` reads them before a solve too. A weld may take its load from
the reaction on a support (`support`), case by case.

- Shaft (`shaft`): Timoshenko beam elements over the stepped shaft with a node
  at every step, bearing and load, so point loads are exact. Deflection, slope
  at the bearings against the bearing type's limit, first critical speed
  (lateral natural frequency of the shaft and its discs), von Mises yield, and
  DE-Goodman fatigue at every section with the shoulder's stress concentration.
- Spring (`spring`): helical compression, extension and torsion springs. Rate,
  wire stress, solid height, buckling, surge, fatigue.
- Gear (`gear`): spur tooth bending by ISO 6336-3 method B (tooth form from
  the generated root, not a chart, so any pressure angle or profile shift),
  the Lewis stress beside it, and Hertz contact stress at the pitch point.
- Weld (`weld`): a fillet weld group as lines, elastic vector method: the
  throat stress of any 3D bead under any force and moment.

Checked against (tests/test_machine_elements.py): beam deflections and
critical speeds in closed form (uniform, stepped, overhung; within 0.5%);
Shigley's problems 9-19, 9-21, 9-25 (welds), 10-3, 10-17 (springs) and
examples 14-1 and 14-3 (gears) within 1%; the Lewis form factors of Shigley
table 14-2 derived from the generated tooth (0.3 m root radius) within 3%.
The tooth root stress YF YS was also set against plane-stress finite elements
of the generated tooth (2026-12-31, quadratic triangles, 14 to 100 teeth): it
reads 2 to 5% over them for standard 20 degree teeth, 8% at 25 degrees and
11% with a 0.4 shift, so on the safe side.

Not covered: gyroscopic stiffening (discs are point masses), whirl on fluid
films, helical, bevel and worm gears, scuffing, dynamic tooth load beyond the
velocity factor, partial-penetration and butt welds, and a weld toe's own
hot-spot stress. MPa, mm, N, N·mm, kg.
"""
from __future__ import annotations

import math

import numpy as np

from .hardware import marin_endurance, shaft_fatigue

__all__ = ["shaft_solve", "shoulder_kt", "notch_kf", "spring_rate", "spring_stress", "wire_strength",
           "wire_moduli", "gear_mesh", "tooth_form", "lewis_y", "agma_kv", "agma_km", "contact_stress",
           "weld_stress", "machine_element_rows", "standalone_warnings"]

STEEL = {"E": 205000.0, "nu": 0.29, "density": 7.85}


# ---------------------------------------------------------------- shaft

def _cowper(m, nu):
    """Shear coefficient of a (hollow) circular section, m = bore / diameter
    (Cowper, J. Appl. Mech. 1966)."""
    a = (1 + m * m) ** 2
    return 6 * (1 + nu) * a / ((7 + 6 * nu) * a + (20 + 12 * nu) * m * m)


def _beam_element(L, EI, kGA, rhoA):
    """Timoshenko beam element (Przemieniecki 1968): stiffness and consistent
    mass over [w1, th1, w2, th2]; exact for loads at the nodes."""
    p = 12 * EI / (kGA * L * L)
    k = EI / (L ** 3 * (1 + p)) * np.array([
        [12, 6 * L, -12, 6 * L],
        [6 * L, (4 + p) * L * L, -6 * L, (2 - p) * L * L],
        [-12, -6 * L, 12, -6 * L],
        [6 * L, (2 - p) * L * L, -6 * L, (4 + p) * L * L]])
    # the translational mass of the Euler-Bernoulli shape: O(h^4) in the frequency, shear is in k
    m = rhoA * L / 420 * np.array([
        [156, 22 * L, 54, -13 * L],
        [22 * L, 4 * L * L, 13 * L, -3 * L * L],
        [54, 13 * L, 156, -22 * L],
        [-13 * L, -3 * L * L, -22 * L, 4 * L * L]])
    return k, m


def shaft_solve(segments, bearings, loads=(), masses=(), axis=(0, 0, 1), E=STEEL["E"], nu=STEEL["nu"],
                density=STEEL["density"], divisions=40):
    """Statics and first lateral frequency of a stepped round shaft.

    segments: [{length, diameter, bore?}] end to end from x = 0; bearings:
    [{at, stiffness? (N/mm, None = rigid), clamped?}]; loads: [{at, force,
    moment}] as 3-vectors in the frame `axis` is given in; masses: [{at,
    mass}] in kg. Returns the stations x, the lateral deflection and slope
    vectors there, the moment each side of every station, the bearing
    reactions (force of the shaft on the bearing) and `criticalRpm`."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    e1 = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    ends = np.concatenate([[0.0], np.cumsum([float(s["length"]) for s in segments])])
    total = ends[-1]
    pts = list(ends)
    for what in (*bearings, *loads, *masses):
        x = float(what["at"])
        if not -1e-9 <= x <= total + 1e-9:
            raise ValueError(f"at = {x:g} mm is off the shaft (0 to {total:g} mm)")
        pts.append(min(max(x, 0.0), total))
    pts = np.unique(np.round(pts, 9))
    h = total / divisions
    xs = np.unique(np.concatenate([np.linspace(p, q, max(1, math.ceil((q - p) / h)) + 1)
                                   for p, q in zip(pts[:-1], pts[1:])]).round(9))
    n = len(xs)

    def node(x):
        return int(np.argmin(np.abs(xs - float(x))))
    G = E / (2 * (1 + nu))
    K, M = np.zeros((2 * n, 2 * n)), np.zeros((2 * n, 2 * n))
    ke, seg_of = [], []
    for i in range(n - 1):
        j = min(int(np.searchsorted(ends, 0.5 * (xs[i] + xs[i + 1]), side="right")) - 1, len(segments) - 1)
        d, b = float(segments[j]["diameter"]), float(segments[j].get("bore", 0.0))
        A, I = math.pi * (d * d - b * b) / 4, math.pi * (d ** 4 - b ** 4) / 64
        k, m = _beam_element(xs[i + 1] - xs[i], E * I, _cowper(b / d, nu) * G * A, density * 1e-9 * A)
        s = slice(2 * i, 2 * i + 4)
        K[s, s] += k
        M[s, s] += m
        ke.append(k)
        seg_of.append(j)
    for q in masses:
        M[2 * node(q["at"]), 2 * node(q["at"])] += float(q["mass"]) * 1e-3        # kg -> tonne
    fixed = set()
    for b in bearings:
        i = node(b["at"])
        if b.get("stiffness"):
            K[2 * i, 2 * i] += float(b["stiffness"])
        else:
            fixed.add(2 * i)
        if b.get("clamped"):
            fixed.add(2 * i + 1)
    if len(fixed) + sum(1 for b in bearings if b.get("stiffness")) < 2:
        raise ValueError("a shaft needs two bearings, or one that is clamped")
    F = np.zeros((2 * n, 2))
    for q in loads:
        i = node(q["at"])
        f, m = np.asarray(q.get("force", (0, 0, 0)), float), np.asarray(q.get("moment", (0, 0, 0)), float)
        F[2 * i] += f @ e1, f @ e2
        F[2 * i + 1] += m @ e2, -(m @ e1)       # a turn about e2 slopes the shaft toward e1, about -e1 toward e2
    free = np.array([i for i in range(2 * n) if i not in fixed])
    U = np.zeros_like(F)
    U[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    react = []
    for b in bearings:
        i = node(b["at"])
        r = -float(b["stiffness"]) * U[2 * i] if b.get("stiffness") else K[2 * i] @ U - F[2 * i]
        react.append(-(r[0] * e1 + r[1] * e2))          # what the shaft puts on the bearing
    mom = np.zeros((n - 1, 2))                           # |M| at each element's two ends
    for i in range(n - 1):
        fe = ke[i] @ U[2 * i:2 * i + 4]
        mom[i] = np.linalg.norm(fe[1]), np.linalg.norm(fe[3])
    rpm = None
    Mf = M[np.ix_(free, free)]
    if density > 0 or len(masses):
        from scipy.linalg import eigh
        if density <= 0:                                 # massless shaft: give the free dofs none, solve K^-1 M
            lam = np.linalg.eigvals(np.linalg.solve(K[np.ix_(free, free)], Mf)).real.max()
        else:                                            # largest 1/w^2 of M v = (1/w^2) K v
            lam = eigh(Mf, K[np.ix_(free, free)], eigvals_only=True, subset_by_index=[len(free) - 1] * 2)[0]
        rpm = 60 / (2 * math.pi) / math.sqrt(lam) if lam > 0 else None
    return {"x": xs, "deflection": U[0::2] @ np.array([e1, e2]), "slope": np.linalg.norm(U[1::2], axis=1),
            "moment": mom, "segment": np.array(seg_of), "reactions": react, "criticalRpm": rpm, "ends": ends}


_KT_BEND = ((0.947, 1.206, -0.131, 0.022, -3.405, 0.915, 0.869, 1.777, -0.555, -0.810, 0.422, -0.260),
            (1.232, 0.832, -0.008, -3.813, 0.968, -0.260, 7.423, -4.868, 0.869, -3.839, 3.070, -0.600))
_KT_TORSION = (0.905, 0.783, -0.075, -0.437, -1.969, 0.553, 1.557, 1.073, -0.578, -1.061, 0.171, 0.086)


def shoulder_kt(D, d, r):
    """(Kt bending, Kts torsion) of a shoulder fillet of radius r between
    diameters D > d: Pilkey, Peterson's Stress Concentration Factors, charts
    3.10 and 3.12 (h/r from 0.1 to 20 in bending, 0.25 to 4 in torsion).
    A sharper fillet than that grows as the elastic field at a square inside
    corner does, r^-0.4555 in bending (Williams 1952) and r^-1/3 in torsion."""
    h = 0.5 * (D - d)
    if h <= 0:
        return 1.0, 1.0

    def fit(c, q):
        s, x = math.sqrt(q), 2 * h / D
        C = [c[3 * i] + c[3 * i + 1] * s + c[3 * i + 2] * q for i in range(4)]
        return C[0] + C[1] * x + C[2] * x * x + C[3] * x ** 3
    q = h / r
    qb = min(max(q, 0.1), 20.0)
    kt = fit(_KT_BEND[0 if qb <= 2 else 1], qb) * max(1.0, q / 20.0) ** 0.4555
    qt = min(max(q, 0.25), 4.0)
    kts = fit(_KT_TORSION, qt) * max(1.0, q / 4.0) ** (1 / 3)
    return max(kt, 1.0), max(kts, 1.0)


def notch_kf(kt, r, Sut, torsion=False):
    """Fatigue factor Kf = 1 + (Kt - 1) / (1 + sqrt(a / r)), Neuber's sqrt(a)
    for steels as the cubic of Shigley eq. 6-35 (r in mm, Sut in MPa)."""
    s = min(Sut / 6.894757, 250.0 if not torsion else 220.0)
    c = (0.190, -2.51e-3, 1.35e-5, -2.67e-8) if torsion else (0.246, -3.08e-3, 1.51e-5, -2.67e-8)
    root_a = max(c[0] + c[1] * s + c[2] * s * s + c[3] * s ** 3, 0.0) * math.sqrt(25.4)
    return 1.0 + (kt - 1.0) / (1.0 + root_a / math.sqrt(r))


# ---------------------------------------------------------------- spring

# Shigley table 10-4: Sut = A / d^m (MPa, mm), and the wire sizes it was fitted over
_WIRE = {"music": ((0.10, 6.5, 2211.0, 0.145),), "oil-tempered": ((0.5, 12.7, 1855.0, 0.187),),
         "hard-drawn": ((0.7, 12.7, 1783.0, 0.190),), "chrome-vanadium": ((0.8, 11.1, 2005.0, 0.168),),
         "chrome-silicon": ((1.6, 9.5, 1974.0, 0.108),),
         "302": ((0.3, 2.5, 1867.0, 0.146), (2.5, 5.0, 2065.0, 0.263), (5.0, 10.0, 2911.0, 0.478))}
# Shigley table 10-5: (E, G) in MPa by wire diameter up to 0.8, 1.6, 3 mm and over
_WIRE_E = {"music": ((203400, 82700), (200000, 81700), (196500, 81000), (193000, 80000)),
           "hard-drawn": ((198600, 80700), (197900, 80000), (197200, 79300), (196500, 78600)),
           "oil-tempered": ((196500, 77200),) * 4, "chrome-vanadium": ((203400, 77200),) * 4,
           "chrome-silicon": ((203400, 77200),) * 4, "302": ((193000, 69000),) * 4}
_WIRE_RHO = {"302": 7.92}
# share of Sut: body torsion (table 10-6, before set is removed), hook torsion and hook bending (table 10-7),
# bending of a torsion spring's wire (eq. 10-57)
_WIRE_S = {"music": (0.45, 0.40, 0.75, 0.78), "hard-drawn": (0.45, 0.40, 0.75, 0.78),
           "oil-tempered": (0.50, 0.40, 0.75, 0.87), "chrome-vanadium": (0.50, 0.40, 0.75, 0.87),
           "chrome-silicon": (0.50, 0.40, 0.75, 0.87), "302": (0.35, 0.30, 0.55, 0.61)}


def wire_strength(wire, d):
    """Tensile strength of spring wire, Sut = A / d^m (Shigley eq. 10-14 and
    table 10-4), and whether d is inside the sizes the fit covers."""
    rows = _WIRE[wire]
    row = next((r for r in rows if d <= r[1]), rows[-1])
    return row[2] / d ** row[3], rows[0][0] <= d <= rows[-1][1]


def wire_moduli(wire, d):
    """(E, G) of spring wire, Shigley table 10-5."""
    return _WIRE_E[wire][0 if d < 0.8 else 1 if d <= 1.6 else 2 if d <= 3.0 else 3]


def spring_rate(d, D, Na, G):
    """Helical spring rate k = d^4 G / (8 D^3 Na), N/mm (Shigley eq. 10-9)."""
    return d ** 4 * G / (8.0 * D ** 3 * Na)


def spring_stress(F, d, D):
    """Wire shear stress K_B 8 F D / (pi d^3) with the Bergstrasser curvature
    and direct shear factor K_B = (4C + 2) / (4C - 3) (Shigley eq. 10-5, 10-7)."""
    C = D / d
    return (4 * C + 2) / (4 * C - 3) * 8.0 * F * D / (math.pi * d ** 3)


# ---------------------------------------------------------------- gear

# Shigley table 14-2: Lewis form factor, 20 degree full-depth teeth, load at the tip
_LEWIS = ((12, .245), (13, .261), (14, .277), (15, .290), (16, .296), (17, .303), (18, .309), (19, .314),
          (20, .322), (21, .328), (22, .331), (24, .337), (26, .346), (28, .353), (30, .359), (34, .371),
          (38, .384), (43, .397), (50, .409), (60, .422), (75, .435), (100, .447), (150, .460), (300, .472),
          (400, .480), (1e9, .485))


def lewis_y(z):
    """Lewis form factor Y (Shigley table 14-2), linear in 1/z between rows."""
    if z < 12:
        raise ValueError("the Lewis table starts at 12 teeth")
    q = np.array([1.0 / r[0] for r in _LEWIS])
    return float(np.interp(1.0 / z, q[::-1], [r[1] for r in _LEWIS][::-1]))


def _inv(a):
    return math.tan(a) - a


def gear_mesh(m, z1, z2, alpha=20.0, x1=0.0, x2=0.0, ha=1.0):
    """Geometry of an external spur pair without backlash: working pressure
    angle (deg), centre distance, tip diameters and transverse contact ratio
    (ISO 21771). The tip is lowered by the shift's lost depth k m, so the
    clearance stays the rack's."""
    al = math.radians(alpha)
    target = _inv(al) + 2 * (x1 + x2) * math.tan(al) / (z1 + z2)
    if target <= 0:
        raise ValueError("the profile shifts leave no centre distance")
    aw = al
    for _ in range(100):
        step = (_inv(aw) - target) / max(math.tan(aw) ** 2, 1e-9)
        aw = min(max(aw - step, 0.5 * aw), 1.4)
        if abs(step) < 1e-13:
            break
    a = m * (z1 + z2) / 2 * math.cos(al) / math.cos(aw)
    k = min(a / m - (z1 + z2) / 2 - (x1 + x2), 0.0)
    da = [m * (z + 2 * (ha + x + k)) for z, x in ((z1, x1), (z2, x2))]
    db = [m * z * math.cos(al) for z in (z1, z2)]
    path = sum(math.sqrt(max(p * p - q * q, 0.0)) / 2 for p, q in zip(da, db)) - a * math.sin(aw)
    return {"workingPressureAngle": math.degrees(aw), "centreDistance": a, "tipDiameters": da,
            "contactRatio": path / (math.pi * m * math.cos(al))}


def tooth_form(z, contact_ratio=None, tip_diameter=None, alpha=20.0, x=0.0, hf=1.25, rho=0.38):
    """(YF, YS, detail): the tooth form and stress correction factors of an
    external spur tooth, ISO 6336-3 method B, for a tooth cut by a rack with
    dedendum hf and tip radius rho (both in modules). The critical section is
    where a 30 degree line touches the generated root fillet. The load sits
    at the outer point of single pair contact, or at the tip when
    `contact_ratio` is None. Lengths in modules; tip_diameter defaults to z + 2 + 2x."""
    al = math.radians(alpha)
    ca, sa, ta = math.cos(al), math.sin(al), math.tan(al)
    if rho * (1 - sa) > hf or math.pi / 4 - hf * ta - rho * (1 - sa) / ca < -1e-6:
        raise ValueError(f"no rack has a {hf:g} m dedendum and a {rho:g} m tip radius at {alpha:g} degrees: "
                         f"the largest tip radius is {max((math.pi / 4 - hf * ta) * ca / (1 - sa), 0):.2f} m")
    E = math.pi / 4 - hf * ta - (1 - sa) * rho / ca
    G = rho - hf + x
    H = 2 / z * (math.pi / 2 - E) - math.pi / 3
    th = math.pi / 6
    for _ in range(200):
        new = 2 * G / z * math.tan(th) - H
        if abs(new - th) < 1e-12:
            break
        th = 0.5 * (th + new)
    c = G / math.cos(th) - rho
    sF = z * math.sin(math.pi / 3 - th) + math.sqrt(3) * c
    rF = rho + 2 * G * G / (math.cos(th) * (z * math.cos(th) ** 2 - 2 * G))
    da = float(tip_diameter) if tip_diameter else z + 2 + 2 * x
    db = z * ca
    reach = math.sqrt(max((da / 2) ** 2 - (db / 2) ** 2, 0.0))
    if contact_ratio is not None and contact_ratio > 1:
        reach -= math.pi * ca * (contact_ratio - 1)
    de = 2 * math.sqrt(reach ** 2 + (db / 2) ** 2)
    ae = math.acos(db / de)
    ge = (math.pi / 2 + 2 * ta * x) / z + _inv(al) - _inv(ae)
    aF = ae - ge
    hF = 0.5 * ((math.cos(ge) - math.sin(ge) * math.tan(aF)) * de - z * math.cos(math.pi / 3 - th) - c)
    if sF <= 0 or hF <= 0:
        raise ValueError(f"no tooth is left at the root ({z} teeth, shift {x:g})")
    YF = 6 * hF * math.cos(aF) / (sF ** 2 * ca)
    L, q = sF / hF, sF / (2 * rF)
    YS = (1.2 + 0.13 * L) * max(q, 1.0) ** (1 / (1.21 + 2.3 / L))
    return YF, YS, {"rootThickness": sF, "leverArm": hF, "rootRadius": rF, "loadAngle": math.degrees(aF),
                    "notch": q}


def agma_kv(v, Qv=6):
    """AGMA dynamic factor (Shigley eq. 14-27), v the pitch-line speed in m/s
    and Qv the transmission accuracy number, 3 to 11."""
    B = 0.25 * (12 - Qv) ** (2 / 3)
    A = 50 + 56 * (1 - B)
    return ((A + math.sqrt(200 * v)) / A) ** B


def agma_km(face, d):
    """AGMA load distribution factor, uncrowned teeth of a commercial
    enclosed unit (Shigley eq. 14-30 to 14-34); face and pitch diameter in mm."""
    F, r = face / 25.4, max(face / (10 * d), 0.05)
    cpf = r - 0.025 if F <= 1 else r - 0.0375 + 0.0125 * F if F <= 17 else r - 0.1109 + 0.0207 * F - 0.000228 * F * F
    return 1 + cpf + 0.127 + 0.0158 * F - 0.930e-4 * F * F


def contact_stress(Ft, face, d1, u, aw, E1, nu1, E2, nu2, K=1.0):
    """Hertz pressure at the pitch point of an external pair (Shigley eq.
    14-11 to 14-14): Ft at the working pitch diameter d1, ratio u = z2 / z1."""
    a = math.radians(aw)
    r1 = d1 * math.sin(a) / 2
    ze2 = 1 / (math.pi * ((1 - nu1 ** 2) / E1 + (1 - nu2 ** 2) / E2))
    return math.sqrt(ze2 * K * Ft / (face * math.cos(a)) * (1 / r1 + 1 / (r1 * u)))


# ---------------------------------------------------------------- weld

def _circle(c):
    ax = np.asarray(c["axis"], float)
    ax = ax / np.linalg.norm(ax)
    e = np.cross(ax, np.eye(3)[int(np.argmin(np.abs(ax)))])
    e /= np.linalg.norm(e)
    t = np.linspace(0, 2 * math.pi, 121)[:, None]
    p = np.asarray(c["center"], float) + float(c["radius"]) * (np.cos(t) * e + np.sin(t) * np.cross(ax, e))
    return np.stack([p[:-1], p[1:]], axis=1)


def weld_stress(lines, leg, force, moment=(0, 0, 0), at=(0, 0, 0)):
    """Largest throat stress (MPa) of a fillet weld group treated as lines of
    throat 0.707 leg: the elastic vector method (Shigley sections 9-3 and
    9-4, tables 9-1 and 9-2; Blodgett, Design of Welded Structures 7.4) with
    the line's full 3 x 3 inertia, so torsion and bending of any bead in space
    are one formula. lines: (n, 2, 3) segment ends; force and moment act at
    `at`. Returns stress, where, throat area, centroid, and the share of the
    moment no bead can resist (a straight weld twisted about itself)."""
    P = np.asarray(lines, float).reshape(-1, 2, 3)
    L = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
    if not len(P) or L.min() <= 0:
        raise ValueError("a weld line has no length")
    c = (P.mean(axis=1) * L[:, None]).sum(axis=0) / L.sum()
    a, b = P[:, 0] - c, P[:, 1] - c
    # integral of r r^T along a straight segment
    S = np.einsum("n,nij->ij", L / 6, 2 * np.einsum("ni,nj->nij", a, a) + 2 * np.einsum("ni,nj->nij", b, b)
                  + np.einsum("ni,nj->nij", a, b) + np.einsum("ni,nj->nij", b, a))
    J = np.trace(S) * np.eye(3) - S
    F = np.asarray(force, float)
    M = np.asarray(moment, float) + np.cross(np.asarray(at, float) - c, F)
    w, V = np.linalg.eigh(J)
    ok = w > 1e-9 * max(w.max(), 1e-30)
    comp = V.T @ M
    theta = V @ np.where(ok, comp / np.where(ok, w, 1.0), 0.0)
    r = np.concatenate([a, b])
    f = F / L.sum() + np.cross(theta, r)                    # N per mm of bead; |f| peaks at a segment's end
    mag = np.linalg.norm(f, axis=1)
    i = int(np.argmax(mag))
    throat = float(leg) / math.sqrt(2)
    return {"stress": float(mag[i] / throat), "where": (r[i] + c).tolist(), "throat": throat,
            "length": float(L.sum()), "area": float(throat * L.sum()), "centroid": c.tolist(),
            "unresisted": float(np.linalg.norm(comp[~ok]))}


# ---------------------------------------------------------------- the study's rows

def _need(h, *keys):
    miss = [k for k in keys if h.get(k) is None]
    if miss:
        raise ValueError(f"needs {', '.join(miss)}")


class _Row:
    """Collects one element's checks."""

    def __init__(self, h, goal):
        self.h, self.checks, self.assumed = h, [], []
        self.sf = float(h.get("safetyFactor") or goal or 1.0)

    def add(self, name, value, limit, unit, criterion, required=1.0, over=False, **more):
        """value against limit; `over`: the value must be at least the limit."""
        if not (limit if over else value):
            return
        margin = float(value / limit) if over else float(limit / value)
        self.checks.append({"check": name, "value": float(value), "limit": float(limit), "unit": unit,
                            "margin": margin, "required": float(required), "ok": bool(margin >= required * (1 - 1e-9)),
                            "criterion": criterion, **more})

    def out(self, **detail):
        row = {"id": self.h["id"], "type": self.h["type"], **detail, "checks": self.checks}
        if self.checks:
            g = min(self.checks, key=lambda c: c["margin"] / c["required"])
            row.update({"margin": g["margin"] / g["required"], "governs": g["check"]})
        row["ok"] = all(c["ok"] for c in self.checks)
        if self.assumed:
            row["assumed"] = self.assumed
        return row


def _material(h, study, row, key="material"):
    """({E, nu, density, strength}, Material or None): the entry's own numbers
    over its named material's ("part": the study's), steel's elasticity when
    neither is given."""
    from .materials import material_from_spec
    spec, mat = h.get(key), None
    if spec is not None:
        mat = study.material if spec == "part" and study is not None else material_from_spec(spec)
    if mat is None:
        out = dict(STEEL, strength=None)
        if key == "material" and h.get("E") is None:
            row.assumed.append(f"steel: E {STEEL['E']:g} MPa, nu {STEEL['nu']:g}, {STEEL['density']:g} g/cm3")
    else:
        out = {"E": mat.E, "nu": mat.nu, "density": mat.density, "strength": mat.strength}
    if key == "material":
        for k in ("E", "nu", "density"):
            if h.get(k) is not None:
                out[k] = float(h[k])
        if h.get("yield") is not None:
            out["strength"] = float(h["yield"])
    return out, mat


def _cycles(h):
    if h.get("cycles"):
        return float(h["cycles"])
    if h.get("rpm") and h.get("hours"):
        return 60.0 * float(h["rpm"]) * float(h["hours"])
    return None


def _sn(row, name, sigma, mat, strength, cycles):
    """Fatigue on the material's own S-N curve (durability.py): the largest
    stress of the cycle against what survives `cycles`."""
    from .durability import durability_data, fatigue_strength
    data = durability_data(mat)
    row.add(name, sigma, fatigue_strength(data, strength, cycles), "MPa",
            f"S-N at {cycles:.3g} cycles (durability.py, {data.quality} data)", row.sf)


_SLOPE = {"ball": 0.001, "cylindrical": 0.0008, "tapered": 0.0005, "self-aligning": 0.026}


def _seat_note(study, name, force):
    """A warning when the study loads the seat `name` with less than the
    shaft puts on it. Loads named by region only."""
    raw = getattr(study, "raw", None) or {}
    cases = raw.get("loadCases") or ([{"loads": raw["loads"]}] if raw.get("loads") else [])
    most, found = 0.0, False
    for c in cases:
        fs = [np.asarray(q["force"], float) for q in c.get("loads") or [] if q.get("region") == name and q.get("force")]
        if fs:
            found = True
            most = max(most, float(np.linalg.norm(np.sum(fs, axis=0))))
    if not found or most >= 0.95 * force:
        return None
    return f"the shaft puts {force:.0f} N on {name!r}, and the study's load cases put at most {most:.0f} N there"


def _shaft(h, study, reactions, goal):
    row, warns = _Row(h, goal), []
    _need(h, "segments", "bearings", "axis")
    el, mat = _material(h, study, row)
    segs, brg, loads = h["segments"], h["bearings"], h.get("loads") or []
    axis = np.asarray(h["axis"], float)
    axis = axis / np.linalg.norm(axis)
    s = shaft_solve(segs, brg, loads, h.get("masses") or [], axis, el["E"], el["nu"], el["density"])
    x, ends, total = s["x"], s["ends"], float(s["ends"][-1])
    defl = np.linalg.norm(s["deflection"], axis=1)
    at = [int(np.argmin(np.abs(x - float(q["at"])))) for q in loads]
    i = int(np.argmax(defl))
    detail = {"length": total, "maxDeflection": float(defl[i]), "maxDeflectionAt": float(x[i])}
    if h.get("maxDeflection"):
        row.add("deflection", defl[i], float(h["maxDeflection"]), "mm", "largest lateral deflection, Timoshenko beam")
    for q, j in zip(loads, at):
        for key, val, unit in (("maxDeflection", defl[j], "mm"), ("maxSlope", s["slope"][j], "rad")):
            if q.get(key):
                row.add(f"{key[3:].lower()} at {float(q['at']):g} mm", val, float(q[key]), unit,
                        "lateral, Timoshenko beam")

    # thrust: taken by the bearing marked for it
    thrust = sum(float(np.asarray(q.get("force", (0, 0, 0)), float) @ axis) for q in loads)
    tb = next((k for k, b in enumerate(brg) if b.get("thrust")), 0)
    ax_in = [(float(q["at"]), float(np.asarray(q.get("force", (0, 0, 0)), float) @ axis)) for q in loads]
    if any(abs(f) > 0 for _, f in ax_in):
        ax_in.append((float(brg[tb]["at"]), -thrust))
        if not any(b.get("thrust") for b in brg):
            row.assumed.append(f"the bearing at {float(brg[tb]['at']):g} mm takes the {abs(thrust):.0f} N thrust")
    tq = [(float(q["at"]), float(q.get("torque", 0.0))) for q in loads]
    if abs(sum(t for _, t in tq)) > 0.01 * max((abs(t) for _, t in tq), default=0.0):
        warns.append(f"the torques on it add up to {sum(t for _, t in tq):.4g} N·mm, not zero: a shaft at steady "
                     "speed gives out what it takes in (give the drive's torque and the load's, opposite signs)")

    rows = []
    for k, b in enumerate(brg):
        j = int(np.argmin(np.abs(x - float(b["at"]))))
        f = s["reactions"][k] + (thrust * axis if k == tb else 0)
        rows.append({"at": float(b["at"]), "force": f.tolist(), "magnitude": float(np.linalg.norm(f)),
                     "slope": float(s["slope"][j]), **({"seat": b["seat"]} if b.get("seat") else {})})
        kind = b.get("kind", "ball")
        lim = b.get("maxSlope") or _SLOPE.get(kind)
        if lim and not b.get("clamped"):
            row.add(f"slope at the bearing at {float(b['at']):g} mm", s["slope"][j], float(lim), "rad",
                    "given" if b.get("maxSlope") else f"Shigley table 7-2, {kind} bearing, low end of its range")
        if b.get("seat"):
            note = _seat_note(study, b["seat"], rows[-1]["magnitude"])
            if note:
                warns.append(note)
    detail["bearings"] = rows
    if s["criticalRpm"]:
        detail["criticalRpm"] = s["criticalRpm"]
        if h.get("rpm"):
            need = float(h.get("minCriticalRatio", 2.0))
            row.add("critical speed", s["criticalRpm"], float(h["rpm"]), "rpm",
                    "first lateral critical speed over running speed (Shigley 7-6: at least 2)", need, over=True)

    # stress at every element end
    Sut, Sy = h.get("ultimate"), el["strength"]
    rotating = bool(h.get("rotating", bool(h.get("rpm"))))
    worst = {"vm": (0.0, 0.0), "n": (math.inf, 0.0), "peak": (0.0, 0.0)}
    nseg = len(segs)
    sharp = set()
    twist = 0.0
    G = el["E"] / (2 * (1 + el["nu"]))
    for e in range(len(x) - 1):
        j = int(s["segment"][e])
        d, bore = float(segs[j]["diameter"]), float(segs[j].get("bore", 0.0))
        mid = 0.5 * (x[e] + x[e + 1])
        T = sum(t for p, t in tq if p < mid)
        N = sum(f for p, f in ax_in if p < mid)
        hollow = 1 - (bore / d) ** 4
        W = math.pi * d ** 3 / 32 * hollow
        A = math.pi * (d * d - bore * bore) / 4
        twist += T * (x[e + 1] - x[e]) / (G * 2 * W * d / 2)
        for side in (0, 1):
            xe, M = float(x[e + side]), float(s["moment"][e, side])
            kf = kfs = kt = kts = 1.0
            step = next((k for k in range(1, nseg) if abs(ends[k] - xe) < 1e-6), None)
            if step is not None:
                g = segs[step]
                D1, D2 = float(segs[step - 1]["diameter"]), float(g["diameter"])
                if d <= min(D1, D2) + 1e-9 and abs(D1 - D2) > 1e-9:
                    # Size from nominal stress, never from an already concentrated peak.
                    if Sy and not N and (M or T) and not any(q.get("bore") for q in segs[step-1:step+1]):
                        from .failure import shoulder_radius

                        room = float(segs[j]["length"])
                        sizing = shoulder_radius(max(D1, D2), d, M / W, T / (2 * W), Sy, row.sf, room)
                        detail.setdefault("shoulderRadii", []).append(
                            {"at": xe, "criterion": "static yield, Peterson 3.10/3.12", **sizing})
                    r = g.get("fillet")
                    if r:
                        kt, kts = shoulder_kt(max(D1, D2), d, float(r))
                    else:
                        kt, kts, r = 2.7, 2.2, 0.02 * d
                        sharp.add(round(xe, 3))
                    kf = notch_kf(kt, float(r), float(Sut)) if Sut else kt
                    kfs = notch_kf(kts, float(r), float(Sut), True) if Sut else kts
                kf, kfs = float(g.get("Kf", kf)), float(g.get("Kfs", kfs))
            sig, tau = M / W + abs(N) / A, abs(T) / (2 * W)
            vm = math.sqrt(sig ** 2 + 3 * tau ** 2)
            if vm > worst["vm"][0]:
                worst["vm"] = (vm, xe)
            pk = math.sqrt((kt * sig) ** 2 + 3 * (kts * tau) ** 2)
            if pk > worst["peak"][0]:
                worst["peak"] = (pk, xe)
            if Sut:
                Mn = abs(N) / A * math.pi * d ** 3 / 32
                n, _ = shaft_fatigue(d, float(Sut), Ma=M / hollow if rotating else 0.0,
                                     Mm=Mn if rotating else Mn + M / hollow, Tm=T / hollow, Kf=kf, Kfs=kfs,
                                     surface=h.get("surface", "machined"), reliability=float(h.get("reliability", 0.90)))
                if n < worst["n"][0]:
                    worst["n"] = (n, xe, kf)
    if any(t for _, t in tq):
        detail["twist"] = math.degrees(abs(twist))
    if Sy:
        row.add("yield", worst["vm"][0], Sy, "MPa", "von Mises, bending, torsion and thrust", row.sf, at=worst["vm"][1])
    if Sut and worst["n"][0] < math.inf:
        n, xe, kf = worst["n"]
        se = marin_endurance(float(Sut), float(min(q["diameter"] for q in segs)), h.get("surface", "machined"),
                             float(h.get("reliability", 0.90)))
        row.checks.append({"check": "fatigue", "value": se / n, "limit": se, "unit": "MPa", "margin": n,
                           "required": row.sf, "ok": bool(n >= row.sf), "at": xe, "Kf": kf,
                           "criterion": "DE-Goodman (Shigley eq. 7-8), endurance limit by Marin's factors for steel"})
    elif mat is not None and rotating and _cycles(h):
        _sn(row, "fatigue", worst["peak"][0], mat, Sy, _cycles(h))
    if sharp:
        row.assumed.append(f"sharp shoulders at {sorted(sharp)} mm: Kt 2.7, Kts 2.2 (Shigley table 7-1); give fillet")
    if not Sy and not Sut:
        warns.append("no yield, ultimate or material given, so its strength was not read")
    return row.out(**detail), warns


def _spring(h, study, reactions, goal):
    row, warns = _Row(h, goal), []
    kind = h.get("kind", "compression")
    _need(h, "wireDiameter")
    d = float(h["wireDiameter"])
    if h.get("meanDiameter") is None and h.get("outerDiameter") is None:
        raise ValueError("needs meanDiameter or outerDiameter")
    D = float(h["meanDiameter"]) if h.get("meanDiameter") is not None else float(h["outerDiameter"]) - d
    C = D / d
    if C <= 1.5:
        raise ValueError(f"spring index D/d = {C:.2f}: the coil has no room for its wire")
    wire = h.get("wire")
    mat = None
    if h.get("material") is not None:
        el, mat = _material(h, study, row)
        E, G, rho = el["E"], el["E"] / (2 * (1 + el["nu"])), el["density"]
        Sut = float(h.get("ultimate") or el["strength"])
        Ssy = Shook = el["strength"] / math.sqrt(3)
        Sb = Sbend = el["strength"]
        src = f"{mat.name}: shear strength from von Mises"
    else:
        if wire is None:
            wire = "music"
            row.assumed.append("music wire (ASTM A228)")
        Sut, inside = wire_strength(wire, d)
        if h.get("ultimate"):
            Sut = float(h["ultimate"])
        elif not inside:
            warns.append(f"{d:g} mm {wire} wire is outside the sizes its strength was fitted over (Shigley table 10-4)")
        E, G = wire_moduli(wire, d)
        E, G = float(h.get("E", E)), float(h.get("G", G))
        rho = _WIRE_RHO.get(wire, 7.85)
        a, b, c, e = _WIRE_S[wire]
        Ssy, Shook, Sb, Sbend = a * Sut, b * Sut, c * Sut, e * Sut
        src = f"{wire} wire, share of Sut {Sut:.0f} MPa (Shigley tables 10-6 and 10-7)"
    ends = h.get("ends", "squared-ground")
    extra = {"plain": 0, "plain-ground": 1, "squared": 2, "squared-ground": 2}[ends]
    if h.get("activeCoils") is None and h.get("totalCoils") is None:
        raise ValueError("needs activeCoils or totalCoils")
    if kind == "compression":
        Na = float(h["activeCoils"]) if h.get("activeCoils") is not None else float(h["totalCoils"]) - extra
        Nt = float(h["totalCoils"]) if h.get("totalCoils") is not None else Na + extra
    else:
        # a hook adds G/E of a coil (Shigley eq. 10-40), a torsion spring's legs (l1 + l2) / (3 pi D) (eq. 10-48)
        Nb = float(h.get("totalCoils") or h["activeCoils"])
        Na = Nt = float(h["activeCoils"]) if h.get("activeCoils") is not None else (
            Nb + (G / E if kind == "extension" else sum(map(float, h.get("legs") or (0,))) / (3 * math.pi * D)))
    if Na <= 0:
        raise ValueError("no active coils are left")
    if not 4 <= C <= 12:
        warns.append(f"spring index {C:.1f} is outside 4 to 12: "
                     + ("hard to coil and quick to crack inside" if C < 4 else "it tangles and sags"))
    detail = {"kind": kind, "index": C, "activeCoils": Na}
    lo, hi = float(h.get("minForce", 0.0)), h.get("force")
    if kind == "torsion":
        kr = d ** 4 * E / (10.8 * D * Na) / (2 * math.pi)            # N·mm per radian (eq. 10-51)
        Ki = (4 * C * C - C - 1) / (4 * C * (C - 1))                  # inner fibre (eq. 10-43)
        detail["rate"], detail["rateUnit"] = kr, "N·mm/rad"
        M = h.get("moment")
        if M is None and h.get("angle") is not None:
            M = kr * math.radians(float(h["angle"]))
        _need({"moment (or angle)": M}, "moment (or angle)")
        M = float(M)
        detail["angle"] = math.degrees(M / kr)
        row.add("wire bending", Ki * 32 * M / (math.pi * d ** 3), Sbend, "MPa", src, row.sf)
        if h.get("rod"):
            Dw = Nt * D / (Nt + M / kr / (2 * math.pi)) - d          # wound up, the coil closes on its rod (eq. 10-53)
            row.add("clearance on the rod", Dw, float(h["rod"]), "mm", "inside diameter when wound", over=True)
        return row.out(**detail), warns
    k = spring_rate(d, D, Na, G)
    detail["rate"], detail["rateUnit"] = k, "N/mm"
    if h.get("rate"):
        tol = float(h.get("rateTolerance", 0.05))
        row.add("rate", abs(k / float(h["rate"]) - 1) or 1e-12, tol, "of the rate asked", "k = d^4 G / (8 D^3 Na)")
    Fi = float(h.get("initialTension", 0.0)) if kind == "extension" else 0.0
    if hi is None and h.get("deflection") is not None:
        hi = Fi + k * float(h["deflection"])
    _need({"force (or deflection)": hi}, "force (or deflection)")
    hi = float(hi)
    detail["deflection"] = max(hi - Fi, 0.0) / k
    tau = spring_stress(hi, d, D)
    row.add("wire shear", tau, Ssy, "MPa", src, row.sf)
    if kind == "extension":
        r1, r2 = float(h.get("hookRadius", D / 2)), float(h.get("hookBend", 2 * d))
        if "hookBend" not in h:
            row.assumed.append("hook side bend of radius 2 d")
        c1, c2 = 2 * r1 / d, 2 * r2 / d
        ka, kb = (4 * c1 * c1 - c1 - 1) / (4 * c1 * (c1 - 1)), (4 * c2 - 1) / (4 * c2 - 4)
        row.add("hook bending", hi * (ka * 16 * D / (math.pi * d ** 3) + 4 / (math.pi * d * d)), Sb, "MPa",
                "Shigley eq. 10-34; " + src, row.sf)
        row.add("hook torsion", kb * 8 * hi * D / (math.pi * d ** 3), Shook, "MPa", "Shigley eq. 10-36; " + src, row.sf)
    else:
        # a ground end takes half a turn off the stack only where the end is not already squared (table 10-1)
        Ls = d * (Nt + 1) if ends in ("plain", "squared") else d * Nt
        detail["solidHeight"] = Ls
        L0 = h.get("freeLength")
        if L0:
            L0, y = float(L0), hi / k
            if L0 <= Ls:
                raise ValueError(f"free length {L0:g} mm is under its solid height {Ls:.2f} mm")
            Fs = k * (L0 - Ls)
            row.add("solid force over working force", Fs, hi, "N",
                    "clash allowance: at least 15% of travel left (Shigley eq. 10-17)", 1.15, over=True)
            row.add("wire shear when solid", spring_stress(Fs, d, D), Ssy, "MPa",
                    "at least 1.2 (Shigley eq. 10-21)", 1.2)
            if not h.get("guided"):
                # Wahl's elastic stability (eq. 10-10): none below C2'^0.5, else the deflection it buckles at
                lam = float(h.get("endFixity", 0.5)) * L0 / D
                c2 = 2 * math.pi ** 2 * (E - G) / (2 * G + E)
                if c2 / lam ** 2 < 1:
                    ycr = L0 * E / (2 * (E - G)) * (1 - math.sqrt(1 - c2 / lam ** 2))
                    row.add("buckling", y, ycr, "mm", "deflection it buckles at (Shigley eq. 10-10); guide it on a "
                            "rod or in a bore otherwise")
                if "endFixity" not in h:
                    row.assumed.append("ends between flat parallel plates (fixity 0.5, Shigley table 10-2)")
    if h.get("frequency"):
        mass = math.pi * d * d / 4 * math.pi * D * Na * rho * 1e-9             # tonne
        fn = 0.5 * math.sqrt(k / mass)
        detail["surgeFrequency"] = fn
        row.add("surge", fn, float(h["frequency"]), "Hz",
                "first surge frequency between plates (Shigley eq. 10-25), 15 times the working rate", 15.0, over=True)
    if h.get("cycles"):
        ta, tm = spring_stress((hi - lo) / 2, d, D), spring_stress((hi + lo) / 2, d, D)
        if mat is not None:
            _sn(row, "fatigue", math.sqrt(3) * tau, mat, el["strength"], float(h["cycles"]))
        elif ta > 0:
            ssa, ssm = (398.0, 534.0) if h.get("peened") else (241.0, 379.0)
            ssu = 0.67 * Sut
            sse = ssa / (1 - ssm / ssu)
            n = 1 / (ta / sse + tm / ssu)
            row.checks.append({"check": "fatigue", "value": ta, "limit": ta * n, "unit": "MPa", "margin": n,
                               "required": row.sf, "ok": bool(n >= row.sf),
                               "criterion": "infinite life, Zimmerli's data with Goodman (Shigley eq. 10-28 to 10-30)"})
    return row.out(**detail), warns


def _gear(h, study, reactions, goal):
    row, warns = _Row(h, goal), []
    _need(h, "module", "teeth", "mateTeeth", "face")
    m, z, z2, b = float(h["module"]), int(h["teeth"]), int(h["mateTeeth"]), float(h["face"])
    al, x, x2 = float(h.get("pressureAngle", 20.0)), float(h.get("shift", 0.0)), float(h.get("mateShift", 0.0))
    ha, hf = float(h.get("addendum", 1.0)), float(h.get("dedendum", 1.25))
    d = m * z
    if h.get("tangentialForce") is not None:
        Ft = abs(float(h["tangentialForce"]))
    elif h.get("torque") is not None:
        Ft = 2 * abs(float(h["torque"])) / d
    else:
        raise ValueError("needs torque or tangentialForce")
    el, mat = _material(h, study, row)
    mesh = gear_mesh(m, z, z2, al, x, x2, ha)
    eps = mesh["contactRatio"]
    a = math.radians(al)
    largest = max((math.pi / 4 - hf * math.tan(a)) * math.cos(a) / (1 - math.sin(a)), 0.0)
    rho = float(h["rootRadius"]) / m if h.get("rootRadius") is not None else min(0.38, largest)
    if "rootRadius" not in h:
        row.assumed.append(f"cut by a rack with a {rho:.2f} m tip radius")
    tip = mesh["tipDiameters"][0] / m
    YF, YS, form = tooth_form(z, None if h.get("loadAt") == "tip" or eps <= 1 else eps, tip, al, x, hf, rho)
    v = math.pi * d * float(h.get("rpm", 0.0)) / 60e3
    Qv = float(h.get("accuracy", 6))
    Kv = agma_kv(v, Qv)
    if v and "accuracy" not in h:
        row.assumed.append("AGMA accuracy number 6")
    Km = float(h["loadDistribution"]) if h.get("loadDistribution") else agma_km(b, d)
    Ka = float(h.get("overload", 1.0))
    if "overload" not in h:
        row.assumed.append("overload factor 1 (smooth drive and load)")
    K = Ka * Kv * Km
    nominal = K * Ft / (b * m) * YF
    root = nominal * YS
    aw = math.radians(mesh["workingPressureAngle"])
    dw = 2 * mesh["centreDistance"] * z / (z + z2)
    detail = {"tangentialForce": Ft, "radialForce": Ft * d / dw * math.tan(aw), "pitchLineSpeed": v,
              "centreDistance": mesh["centreDistance"], "contactRatio": eps, "YF": YF, "YS": YS,
              "loadFactors": {"overload": Ka, "velocity": Kv, "distribution": Km}, "rootStress": root}
    if z >= 12 and abs(al - 20) < 1e-9 and ha == 1.0 and x == 0:
        detail["lewisStress"] = Kv * Ft / (b * m * lewis_y(z))
    if eps < 1.0:
        warns.append(f"contact ratio {eps:.2f}: one pair of teeth lets go before the next takes over")
    elif eps < 1.2:
        warns.append(f"contact ratio {eps:.2f} is under 1.2, the least usually accepted")
    zmin = 2 * (hf - rho * (1 - math.sin(a)) - x) / math.sin(a) ** 2
    if z < zmin - 0.5:
        warns.append(f"{z} teeth are undercut (this rack needs {math.ceil(zmin)} at shift {x:g})")
    Sut, Sy, ductile = h.get("ultimate"), el["strength"], h.get("yield") is not None
    if Sy:
        row.add("tooth root, static", nominal if ductile else root, Sy, "MPa",
                "ISO 6336-3 method B" + (", without YS (a ductile root yields locally)" if ductile else " with YS"), row.sf)
    if h.get("bendingLimit"):
        row.add("tooth root", root, float(h["bendingLimit"]), "MPa", "ISO 6336-3 method B against the limit given", row.sf)
    if Sut:
        de = 0.808 * math.sqrt(b * form["rootThickness"] * m)
        se = marin_endurance(float(Sut), de, h.get("surface", "machined"), float(h.get("reliability", 0.90)))
        amp, mean = (root, 0.0) if h.get("reversing") else (root / 2, root / 2)
        row.add("tooth root, fatigue", amp / se + mean / float(Sut), 1.0, "of the Goodman line",
                "ISO 6336-3 root stress, " + ("fully reversed (idler, planet)" if h.get("reversing") else "zero to peak")
                + ", endurance limit by Marin's factors for steel", row.sf)
    elif mat is not None and _cycles(h):
        _sn(row, "tooth root, fatigue", root, mat, Sy, _cycles(h))
        if h.get("reversing"):
            warns.append("its teeth are bent both ways; the S-N curve used is for one-way or R = -1 data as "
                         "durability.py says, not corrected")
    if h.get("contactLimit"):
        el2, _ = _material(h, study, row, "mateMaterial")
        if h.get("mateMaterial") is None:
            el2 = el
            row.assumed.append("the mating gear is of the same material")
        row.add("tooth contact", contact_stress(Ft * d / dw, b, dw, z2 / z, mesh["workingPressureAngle"], el["E"],
                                                el["nu"], el2["E"], el2["nu"], K),
                float(h["contactLimit"]), "MPa", "Hertz pressure at the pitch point (Shigley eq. 14-14)", row.sf)
    if not row.checks:
        warns.append("no yield, ultimate, bendingLimit or material given, so its strength was not read")
    return row.out(**detail), warns


def _weld(h, study, reactions, goal):
    row, warns = _Row(h, goal), []
    _need(h, "leg")
    segs = [np.asarray(q, float).reshape(1, 2, 3) for q in h.get("lines") or []] + [_circle(c) for c in
                                                                                   h.get("circles") or []]
    if not segs:
        raise ValueError("needs lines or circles")
    lines = np.concatenate(segs)
    if h.get("support"):
        r = next((q for q in reactions or [] if q.get("support") == h["support"]), None)
        if r is None:
            raise ValueError(f"no support named {h['support']!r} in the reactions")
        cases = [(c["name"], c["force"], c.get("moment", (0, 0, 0)), r["at"]) for c in r["cases"]
                 if c["name"] != "preload"]
    else:
        _need(h, "force", "at")
        cases = [("given", h["force"], h.get("moment", (0, 0, 0)), h["at"])]
    if not cases:
        return None, []
    got = [(weld_stress(lines, h["leg"], f, m, at), name, f) for name, f, m, at in cases]
    w, name, f = max(got, key=lambda q: q[0]["stress"])
    fexx = float(h.get("electrodeStrength", 482.0))
    if "electrodeStrength" not in h:
        row.assumed.append("E70 electrode, 482 MPa")
    # AWS D1.1 as Shigley table 9-4: 0.30 of the electrode's or the plate's tensile strength, 0.40 of its yield, on
    # the throat. The factor of safety (1.67 on shear yield) is inside, so the margin asked for is 1
    caps = [(0.30 * fexx, "0.30 of the electrode's strength")]
    if h.get("ultimate"):
        caps.append((0.30 * float(h["ultimate"]), "0.30 of the plate's tensile strength"))
    if h.get("yield"):
        caps.append((0.40 * float(h["yield"]), "0.40 of the plate's yield"))
    else:
        row.assumed.append("the plate is stronger than the weld (give yield, as welded)")
    lim, why = min(caps)
    row.add("throat stress", w["stress"], lim, "MPa", f"elastic vector method against {why} (Shigley table 9-4)",
            float(h.get("safetyFactor", 1.0)), case=name)
    if h.get("cycles"):
        fat = 12.0 if h.get("metal") == "aluminium" else 36.0
        rng = w["stress"] * (1 - float(h.get("loadRatio", 0.0)))
        N = float(h["cycles"])
        cap = fat * (2e6 / N) ** (1 / 3) if N <= 1e7 else fat * (0.2 ** (1 / 3)) * (1e7 / N) ** (1 / 22)
        row.add("throat fatigue", rng, cap, "MPa",
                f"IIW FAT {fat:.0f}, root cracking of a fillet weld, stress range on the throat", case=name)
    detail = {k: w[k] for k in ("throat", "length", "area", "centroid", "where")}
    detail["case"] = name
    size = max(float(np.linalg.norm(np.ptp(lines.reshape(-1, 3), axis=0))), float(h["leg"]))
    row_out = row.out(**detail)
    loose = [q for q in got if q[0]["unresisted"] > 0.01 * max(np.linalg.norm(q[2]) * size, 1e-9)]
    if loose:
        row_out["ok"] = False
        warns.append(f"case {loose[0][1]!r} twists it by {loose[0][0]['unresisted']:.4g} N·mm about its own line, which "
                     "a single fillet resists only at its root: weld the other side too")
    return row_out, warns


_ROWS = {"shaft": _shaft, "spring": _spring, "gear": _gear, "weld": _weld}


def machine_element_rows(study, reactions=None, goal=None, only=None):
    """(rows, warnings) for the study's `machineElements`. An entry that
    cannot be read gives a warning and a row with ok False, never an
    exception: the solve it rides on is not lost. `only`: a predicate."""
    raw = getattr(study, "raw", None) or {}
    rows, warns = [], []
    for h in raw.get("machineElements") or []:
        if only is not None and not only(h):
            continue
        label = f"{h.get('type')} {h.get('id')!r}"
        try:
            row, w = _ROWS[h["type"]](h, study, reactions, goal)
        except (ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            rows.append({"id": h.get("id"), "type": h.get("type"), "checks": [], "ok": False, "error": str(exc)})
            warns.append(f"machine element {label} was not read: {exc}")
            continue
        if row is None:
            continue
        rows.append(row)
        warns += [f"machine element {label}: {q}" for q in w]
        for c in row["checks"]:
            if not c["ok"]:
                warns.append(f"machine element {label}: {c['check']} is {c['value']:.4g} against {c['limit']:.4g} "
                             f"{c['unit']}, a margin of {c['margin']:.2f} where {c['required']:.2f} is asked "
                             f"({c['criterion']})")
    return rows, warns


def standalone_warnings(study):
    """The warnings of the elements that need no solve, for `loadpath check`."""
    return machine_element_rows(study, None, study.goal.safety_factor,
                                only=lambda h: not h.get("support"))[1]
