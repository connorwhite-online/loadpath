"""A car exterior as a modeller hands it over, generated in code: body
panels as separate open sheets with a shut-line gap between them, glass,
wheels and mirrors as parts of their own, an open underside. The input for
`loadpath resurface --panels` with a known theme surface to measure against
(no outside model file).

The theme is one smooth implicit body, mm, x forward, z up, mirror
symmetric in y: a superquadric in plan whose upper half rises from the hood
and deck height to the roof over the cabin (quintic ramps: the windshield and
the backlight) and whose sides tuck in above the middle (the tumblehome). It
is marched on a grid, every vertex put back on the zero set (Newton on the
field over its gradient), and cut into pieces by planes and by the wheel
arches' cylinders, each moved half a gap off the line it shares with its
neighbour measured along the surface, so two panels' edges run `gap` mm
apart however obliquely the cut meets the theme.

Pieces (`PANELS`, `GLASS`; three tyres and the mirrors are closed solids): hood,
roof, trunk lid, front and rear bumper, and per side the fender, front door,
rear door and rear quarter (13 panels); windshield, backlight and the two
side windows (glass, a transparent material in the GLB); four tyres, two
mirrors; the roof is one node of two pieces that meet at a seam with no
gap and share no edge (`_seamed`); the hood vent (`vent`: one node that is three sheets joined at
edges only, one of them louvres standing on a slotted plate, as a real
car's vent crashed the panel path). And what a real car's export read as
panels: per wheel a spoked rim (`rim`) and a caliper behind it (`caliper`),
a badge on the trunk lid (`badge`) and a node of `TRIM_BITS` 5-20 mm trim
bits lying on the skin (`trim_bits`), each an open sheet seen from outside;
and the front left tyre as one open sheet whose tread and lettering lay
it on itself at no turn (`tyre`).
And what a real car's body lost to the rules that read those: a rear wing,
a panel 100 mm over the trunk lid (`wing`), and a hood whose tessellation
folds at two points (`_pleated`), so LSCM turns 5 of its triangles over.
The underside below the sill and the wheel arches are open.

    from loadpath.benchmarks.panelcar import write_glb, theme_distance
    info = write_glb("car.glb")            # glTF axes: y up, as a GLB comes
    loadpath resurface car.glb --panels --out car.step

`theme_distance(P)` is the unsigned distance from points (mm, z up) to the
theme surface: the truth the panels are measured against. Checked against:
the marched vertices sit on the zero set to 1e-6 mm after projection, and
every shut line's two edges lie `gap` apart to 5 % (tests/test_panels.py).

`evaluate(out)` is the eval: the car at a 20 mm pitch through the panel
path, scored against the theme (CI: surfacing.yml's panelcar case).
"""
from __future__ import annotations

import numpy as np

LENGTH, WIDTH = 4400.0, 1800.0
Z0, C_LOW, C_HOOD, C_ROOF = 600.0, 380.0, 380.0, 800.0      # body centre height; half heights below, at the hood, at the roof
EXP_X, EXP_Y, EXP_Z = 6.0, 4.0, 4.0
X_COWL, X_A, X_C, X_DECK = 900.0, 500.0, -950.0, -1350.0    # windshield foot and top, backlight top and foot
X_FB, X_RB = 1850.0, -1850.0                                # bumper lines
X_DOOR = (900.0, 0.0, -900.0)                               # fender | front door | rear door | quarter
Z_BELT, Z_ROOF, Z_SILL = 930.0, 1280.0, 300.0
WHEEL_X, WHEEL_Z, WHEEL_R, WHEEL_W, ARCH_R = 1350.0, 330.0, 320.0, 220.0, 380.0
RIM_R, RIM_HUB, RIM_INSET, RIM_LIP, SPOKES = 228.0, 60.0, 20.0, 40.0, 5    # the tyre's bead seat; the rim's face inset, its lip
TRIM_LIFT, TRIM_BITS = 1.5, 30                              # trim bits on the skin: height off it, how many
LETTER_H, GROOVE = 2.0, 8.0                                   # the open tyre's raised lettering, its tread's depth, mm
PITCHES = (2, 3, 4)                                           # its tread's pitch lengths, sectors of 96, in a random sequence
WORDS = ((10.0, 25.0), (55.0, 15.0), (95.0, 30.0), (170.0, 20.0), (230.0, 35.0), (300.0, 10.0))   # its words: (from, arc), deg
WING_X, WING_CHORD, WING_SPAN, WING_LIFT = -1755.0, 160.0, 1100.0, 100.0   # a rear wing over the trunk lid
PLEATS = ((1500.0, -250.0), (1200.0, -350.0))                # where the hood's tessellation folds (plan x, y)
GAP = 4.0
X_ROOF_SEAM = -200.0                                        # the roof node's two pieces meet here, no gap
VENT_X, VENT_Y, VENT_CELL, VENT_LIFT, VENT_FIN = 1350.0, 250.0, 10.0, 3.0, 12.0   # the hood vent: centre, cell, height off the hood, louvre height

PANELS = ["hood", "roof", "trunk", "front_bumper", "rear_bumper"] + [
    f"{p}_{s}" for s in ("left", "right") for p in ("fender", "front_door", "rear_door", "quarter")]
GLASS = ["windshield", "backlight", "side_window_left", "side_window_right"]
BODY = [n for n in PANELS if n != "roof"] + ["roof.0", "roof.1", "wing"]     # the panels as the run names them


def _ramp(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def _half_height(x):
    """The upper half height over x: the hood and deck, the roof over the cabin, quintic ramps between."""
    up = _ramp((x - X_DECK) / (X_C - X_DECK)) * _ramp((X_COWL - x) / (X_COWL - X_A))
    return C_HOOD + (C_ROOF - C_HOOD) * up


def field(P):
    """The theme's implicit function (negative inside; not a distance)."""
    P = np.atleast_2d(np.asarray(P, float))
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    c = np.where(z >= Z0, _half_height(x), C_LOW)
    tuck = 1.0 - 0.18 * _ramp((z - Z_BELT) / (Z0 + C_ROOF - Z_BELT))
    return (np.abs(x / (0.5 * LENGTH)) ** EXP_X + np.abs(y / (0.5 * WIDTH * tuck)) ** EXP_Y
            + np.abs((z - Z0) / c) ** EXP_Z) - 1.0


def _grad(P, h=1e-3):
    g = np.empty_like(P)
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        g[:, k] = (field(P + d) - field(P - d)) / (2 * h)
    return g


def project(P, steps=8):
    """Points moved onto the theme's zero set (Newton along the gradient)."""
    X = np.array(P, float)
    for _ in range(steps):
        g = _grad(X)
        X -= (field(X) / np.maximum((g * g).sum(1), 1e-300))[:, None] * g
    return X


def theme_distance(P):
    """Unsigned distance, mm, from points to the theme surface."""
    P = np.atleast_2d(np.asarray(P, float))
    return np.linalg.norm(P - project(P), axis=1)


def theme_mesh(pitch=20.0):
    """The whole theme surface, marched at `pitch` mm and put on the zero set."""
    import trimesh
    from skimage.measure import marching_cubes

    lo = np.array([-0.5 * LENGTH, -0.5 * WIDTH, Z0 - C_LOW]) - 2.37 * pitch
    hi = np.array([0.5 * LENGTH, 0.5 * WIDTH, Z0 + C_ROOF]) + 2.37 * pitch
    n = np.ceil((hi - lo) / pitch).astype(int) + 1
    ax = [lo[i] + np.arange(n[i]) * pitch for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    F = field(G).reshape(n)
    V, T, _, _ = marching_cubes(F, 0.0, spacing=(pitch,) * 3)
    m = trimesh.Trimesh(project(V + lo), T, process=False)
    m.merge_vertices()
    if m.volume < 0:
        m.invert()
    return m


# ---- cutting ------------------------------------------------------------------

def clip(V, F, f):
    """The part of a triangle mesh where f >= 0, cut along the zero set of
    `f` (a function of points) by linear interpolation on each crossing
    edge; shared crossings stay one vertex. Returns (V, F)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    s = f(V)
    keep = s >= 0
    inside = keep[F]
    n_in = inside.sum(1)
    out = [F[n_in == 3]]
    newV = [V]
    cache = {}

    def cross(a, b):
        k = (min(a, b), max(a, b))
        if k not in cache:
            t = s[a] / (s[a] - s[b])
            cache[k] = len(V) + len(cache)
            newV.append((V[a] + t * (V[b] - V[a]))[None])
        return cache[k]

    for tri, ins in zip(F[(n_in == 1) | (n_in == 2)], inside[(n_in == 1) | (n_in == 2)]):
        r = int(np.argmax(ins)) if ins.sum() == 1 else int(np.argmin(ins))
        a, b, c = tri[r], tri[(r + 1) % 3], tri[(r + 2) % 3]
        ab, ac = cross(a, b), cross(a, c)
        if ins.sum() == 1:
            out.append(np.array([[a, ab, ac]]))
        else:
            out.append(np.array([[ab, b, c], [ab, c, ac]]))
    V2 = np.vstack(newV)
    F2 = np.vstack(out) if out else np.zeros((0, 3), np.int64)
    used = np.unique(F2)
    remap = -np.ones(len(V2), np.int64)
    remap[used] = np.arange(len(used))
    return V2[used], remap[F2]


def _planes(name):
    """Cuts (normal, offset, gap): the piece keeps n . p >= d; `gap` (bool)
    when the cut is a shut line, moved half a gap off it."""
    X, Y, Z = np.eye(3)
    side = 1.0 if name.endswith("left") else -1.0
    cuts = {
        "front_bumper": [(X, X_FB)],
        "rear_bumper": [(-X, -X_RB)],
        "hood": [(-X, -X_FB), (X, X_COWL), (Z, Z_BELT)],
        "trunk": [(X, X_RB), (-X, -X_DECK), (Z, Z_BELT)],
        "roof": [(-X, -X_COWL), (X, X_DECK), (Z, Z_ROOF)],
        "windshield": [(X, X_A), (-X, -X_COWL), (Z, Z_BELT), (-Z, -Z_ROOF)],
        "backlight": [(-X, -X_C), (X, X_DECK), (Z, Z_BELT), (-Z, -Z_ROOF)],
    }
    if name in cuts:
        return [(n, d, True) for n, d in cuts[name]]
    base = name.rsplit("_", 1)[0]
    lat = (side * Y, 0.0, False)
    if base == "side_window":
        return [(X, X_C, True), (-X, -X_A, True), (Z, Z_BELT, True), (-Z, -Z_ROOF, True), lat]
    xs = {"fender": (X_DOOR[0], X_FB), "front_door": (X_DOOR[1], X_DOOR[0]),
          "rear_door": (X_DOOR[2], X_DOOR[1]), "quarter": (X_RB, X_DOOR[2])}
    a, b = xs[base]
    return [(Z, Z_SILL, False), (-Z, -Z_BELT, True), lat, (X, a, True), (-X, -b, True)]


def _cut(n, d, s):
    """The cut n . p >= d moved `s` mm off its line measured along the
    surface (the plane's distance over the length of its normal's part in
    the tangent plane), so a gap is `2 s` wide on the panel however
    obliquely the plane meets the theme."""
    def f(P):
        N = _grad(P)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
        nt = n[None, :] - (N @ n)[:, None] * N
        return (P @ n - d) / np.maximum(np.linalg.norm(nt, axis=1), 0.1) - s
    return f


def _arches(P):
    """Outside both wheel arches (>= 0), mm."""
    d = [np.hypot(P[:, 0] - sx * WHEEL_X, P[:, 2] - WHEEL_Z) - ARCH_R for sx in (1.0, -1.0)]
    return np.minimum(d[0], d[1])


def pieces(pitch=20.0, gap=GAP):
    """{name: (V, F, kind)}: kind "panel", "glass", "part" (a closed
    solid) or "trim" (the hood vent, `vent`). Panels and glass are the
    theme marched at `pitch`, cut."""
    import trimesh

    m = theme_mesh(pitch)
    V0, F0 = np.asarray(m.vertices), np.asarray(m.faces)
    V0, F0 = clip(V0, F0, lambda P: P[:, 2] - Z_SILL)             # the open underside
    V0, F0 = clip(V0, F0, _arches)
    out = {}
    for name in PANELS + GLASS:
        V, F = V0, F0
        for n, d, g in _planes(name):
            V, F = clip(V, F, _cut(n, d, 0.5 * gap if g else 0.0))
        if name == "roof":
            V, F = _seamed(project(V), F)
        V = project(V)                                                      # a cut's vertices off the chord, onto the theme
        if name == "hood":
            V = _pleated(V, F, PLEATS)
        out[name] = (V, F, "glass" if name in GLASS else "panel")
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        c = np.array([sx * WHEEL_X, sy * (0.5 * WIDTH - 0.5 * WHEEL_W - 20.0), WHEEL_Z])
        at = f"{'front' if sx > 0 else 'rear'}_{'left' if sy > 0 else 'right'}"
        if (sx, sy) == (1, 1):
            out[f"tyre_{at}"] = (*tyre(c, sy), "tyre")
        else:
            w = trimesh.creation.annulus(r_min=RIM_R, r_max=WHEEL_R, height=WHEEL_W, sections=48)
            w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            w.apply_translation(c)
            out[f"tyre_{at}"] = (np.asarray(w.vertices), np.asarray(w.faces), "part")
        out[f"rim_{at}"] = (*rim(c, sy), "rim")
        out[f"caliper_{at}"] = (*caliper(c, sy, sx), "caliper")
    for sy in (1, -1):
        e = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        e.apply_scale([80.0, 100.0, 60.0])
        e.apply_translation([X_COWL - 60.0, sy * (0.5 * WIDTH * 0.93 + 60.0), Z_BELT + 60.0])
        out[f"mirror_{'left' if sy > 0 else 'right'}"] = (np.asarray(e.vertices), np.asarray(e.faces), "part")
    out["hood_vent"] = (*vent(), "trim")
    out["badge"] = (*badge(), "trim")
    out["trim"] = (*trim_bits(), "trim")
    out["wing"] = (*wing(), "wing")
    return out


def _pleated(V, F, at):
    """The panel's tessellation folded at each plan point of `at`: the
    nearest inner vertex pushed along the theme past its farthest neighbour
    (a diagonal) to twice that distance, so its triangles turn over in 3D,
    as a tessellator's glitch leaves a few in a CAD export. Each vertex
    stays on the theme."""
    V = np.array(V, float)
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
    edge, cnt = E
    rim = np.unique(edge[cnt == 1])
    inner = np.setdiff1d(np.arange(len(V)), rim)
    for x, y in at:
        v = inner[np.argmin(np.hypot(V[inner, 0] - x, V[inner, 1] - y))]
        nb = np.unique(edge[(edge == v).any(1)])
        nb = nb[nb != v]
        w = nb[np.argmax(np.linalg.norm(V[nb] - V[v], axis=1))]
        V[v] = project((V[v] + 2.0 * (V[w] - V[v]))[None])[0]
    return V


def wing():
    """A rear wing: a body panel `WING_LIFT` mm over the trunk lid, a
    `WING_CHORD` x `WING_SPAN` mm blade cambered 10 mm, an open sheet. Smaller
    than the lid and inside its outline seen from above, it stands off it
    by less than its own chord: skin all the same, not fixed on the lid. (V, F)."""
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, 9), np.linspace(-0.5, 0.5, 23), indexing="ij")
    x = WING_X + WING_CHORD * u.ravel()
    y = WING_SPAN * v.ravel()
    top = project(np.column_stack([x, y, np.full(x.shape, Z0 + C_HOOD + 50.0)]))
    z = top[:, 2] + WING_LIFT + 10.0 * (1.0 - 4.0 * u.ravel() ** 2)
    V = np.column_stack([x, y, z])
    n = v.shape[1]
    F = [[i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1] for i in range(8) for j in range(22)] + \
        [[i * n + j, (i + 1) * n + j + 1, i * n + j + 1] for i in range(8) for j in range(22)]
    return V, np.array(F, np.int64)


def _wheel_point(c, sy, r, t, a):
    """A point of the wheel at `c` (axis along y, outboard side `sy`): radius r, angle t from +x towards +z, a mm outboard
    of its middle."""
    t = np.asarray(t, float)
    return np.column_stack([c[0] + r * np.cos(t), np.full(t.shape, c[1] + sy * a), c[2] + r * np.sin(t)])


def _polar(c, sy, rings, sectors, a, keep=lambda i, j: True):
    """An annulus of the wheel's face as a sheet: radii `rings`, `sectors` around, at `a`; cell (ring i, sector j) kept
    where `keep`. (V, F) with vertex (i, j) at i * sectors + j."""
    t = 2.0 * np.pi * np.arange(sectors) / sectors
    V = np.vstack([_wheel_point(c, sy, r, t, a) for r in rings])
    F = []
    for i in range(len(rings) - 1):
        for j in range(sectors):
            if keep(i, j):
                p, q = i * sectors + j, i * sectors + (j + 1) % sectors
                F += [[p, q, q + sectors], [p, q + sectors, p + sectors]]
    return V, np.array(F, np.int64)


def rim(c, sy):
    """A wheel's rim as an alloy wheel's is modelled: one open sheet, a face
    of `SPOKES` spokes (a window between each pair, 7 of 12 sectors wide,
    100-200 mm out) from the hub to the bead seat, inset `RIM_INSET` from
    the tyre's outer wall, and a lip of `RIM_LIP` mm running in from it.
    Turned by a fifth it lies on itself."""
    sectors = 12 * SPOKES
    a = 0.5 * WHEEL_W - RIM_INSET
    r_out = RIM_R - 3.0
    V, F = _polar(c, sy, [RIM_HUB, 100.0, 130.0, 160.0, 200.0, r_out], sectors, a,
                  keep=lambda i, j: not (1 <= i <= 3 and 3 <= j % 12 <= 9))
    t = 2.0 * np.pi * np.arange(sectors) / sectors
    lip = np.vstack([_wheel_point(c, sy, r_out, t, a - RIM_LIP * k / 2.0) for k in (1, 2)])
    base = (5 * sectors) + np.arange(sectors)                  # the face's outer ring, then the lip's two rings
    G = []
    for k in range(2):
        p0 = base if k == 0 else len(V) + np.arange(sectors)
        p1 = len(V) + k * sectors + np.arange(sectors)
        for j in range(sectors):
            jn = (j + 1) % sectors
            G += [[p0[j], p1[jn], p1[j]], [p0[j], p0[jn], p1[jn]]]
    return np.vstack([V, lip]), np.vstack([F, np.array(G, np.int64)])


def tyre(c, sy):
    """A tyre as a game export often models it: one open sheet, its
    outboard wall from the bead seat out and its tread, no inboard wall,
    with lettering standing `LETTER_H` mm off the wall, 250-290 mm out,
    in `WORDS` at irregular places round it, and transverse grooves
    `GROOVE` mm deep at a pitch sequence of `PITCHES` (as a tread spreads
    its noise), so no turn lays it on itself (a real car's tyre read as a
    panel, then as attached to its rim)."""
    sectors, a = 96, 0.5 * WHEEL_W
    rings = [RIM_R, 250.0, 270.0, 290.0, 310.0, WHEEL_R]
    V, F = _polar(c, sy, rings, sectors, a)
    t = 2.0 * np.pi * np.arange(sectors) / sectors
    deg = np.degrees(t)
    word = np.zeros(sectors, bool)
    for a0, arc in WORDS:
        word |= (deg - a0) % 360.0 <= arc
    for ring in (1, 2, 3):
        V[ring * sectors + np.nonzero(word)[0], 1] += sy * LETTER_H
    rng, j, groove = np.random.default_rng(11), 0, np.zeros(sectors, bool)
    while j < sectors:
        groove[j] = True
        j += int(rng.choice(PITCHES))
    r = WHEEL_R - GROOVE * groove
    steps = 6
    tread = np.vstack([np.column_stack([c[0] + r * np.cos(t), np.full(sectors, c[1] + sy * (a - WHEEL_W * k / steps)),
                                        c[2] + r * np.sin(t)]) for k in range(1, steps + 1)])
    base = (len(rings) - 1) * sectors + np.arange(sectors)
    G = []
    for k in range(steps):
        p0 = base if k == 0 else len(V) + (k - 1) * sectors + np.arange(sectors)
        p1 = len(V) + k * sectors + np.arange(sectors)
        for j in range(sectors):
            jn = (j + 1) % sectors
            G += [[p0[j], p1[jn], p1[j]], [p0[j], p0[jn], p1[jn]]]
    return np.vstack([V, tread]), np.vstack([F, np.array(G, np.int64)])


def caliper(c, sy, sx):
    """A brake caliper's face: an annular sector plate 150-200 mm out, 40
    degrees wide, behind the spokes (45 mm in from the rim's face), seen
    through the windows."""
    a = 0.5 * WHEEL_W - RIM_INSET - 45.0
    t0 = np.radians(110.0 if sx > 0 else 70.0)
    t = t0 + np.radians(40.0) * (np.arange(9) / 8.0 - 0.5)
    V = np.vstack([_wheel_point(c, sy, r, t, a) for r in (150.0, 175.0, 200.0)])
    F = [[i * 9 + j, i * 9 + j + 1, (i + 1) * 9 + j + 1] for i in range(2) for j in range(8)] + \
        [[i * 9 + j, (i + 1) * 9 + j + 1, (i + 1) * 9 + j] for i in range(2) for j in range(8)]
    return V, np.array(F, np.int64)


def _on_skin(c, t, w, h, lift, n=2):
    """A w x h mm plate lying `lift` mm off the theme at c, its long side along tangent direction t: (V, F), an n x n grid."""
    c = project(np.asarray(c, float)[None])[0]
    nrm = _grad(c[None])[0]
    nrm /= np.linalg.norm(nrm)
    t1 = np.asarray(t, float) - (np.asarray(t, float) @ nrm) * nrm
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(nrm, t1)
    i, j = np.meshgrid(np.linspace(-0.5, 0.5, n + 1), np.linspace(-0.5, 0.5, n + 1), indexing="ij")
    P = project(c + h * i.reshape(-1, 1) * t1 + w * j.reshape(-1, 1) * t2)
    N = _grad(P)
    V = P + lift * N / np.linalg.norm(N, axis=1, keepdims=True)
    F = [[a * (n + 1) + b, (a + 1) * (n + 1) + b, (a + 1) * (n + 1) + b + 1] for a in range(n) for b in range(n)] + \
        [[a * (n + 1) + b, (a + 1) * (n + 1) + b + 1, a * (n + 1) + b + 1] for a in range(n) for b in range(n)]
    return V, np.array(F, np.int64)


def trim_bits(count=TRIM_BITS, seed=7):
    """A node of `count` trim bits, each its own piece: 5-20 mm plates lying
    `TRIM_LIFT` mm off the skin (none square, so none turns onto itself),
    half as a row of letters across the trunk lid and half along the doors
    below the belt, clear of the shut lines. (V, F)."""
    rng = np.random.default_rng(seed)
    Vs, Fs, off = [], [], 0
    half = count // 2
    for k in range(count):
        w = rng.uniform(5.0, 12.0)
        h = rng.uniform(w + 4.0, 20.0)
        if k < half:
            c = [0.5 * (X_DECK + X_RB), (k - 0.5 * (half - 1)) * 30.0, Z0 + C_HOOD + 50.0]
            t = [1.0, 0.0, 0.0]
        else:
            m = k - half
            sy = 1.0 if m % 2 else -1.0
            x = (X_DOOR[0] - 80.0) - (m // 2) * ((X_DOOR[0] - X_DOOR[2] - 160.0) / max(1, (count - half + 1) // 2 - 1))
            if min(abs(x - xd) for xd in X_DOOR) < 40.0:
                x -= 60.0
            c = [x, sy * 0.5 * WIDTH, 0.5 * (Z_SILL + Z_BELT)]
            t = [0.0, 0.0, 1.0]
        V, F = _on_skin(c, t, w, h, TRIM_LIFT)
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def badge():
    """A crest on the trunk lid: a shield 50 x 64 mm (mirror symmetric, so
    no turn lays it on itself), 2 mm off the skin, a fan from its middle. (V, F)."""
    c = project(np.array([[0.5 * (X_DECK + X_RB) + 100.0, 0.0, Z0 + C_HOOD + 50.0]]))[0]
    nrm = _grad(c[None])[0]
    nrm /= np.linalg.norm(nrm)
    t1 = np.array([1.0, 0.0, 0.0]) - nrm[0] * nrm
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(nrm, t1)
    outline = [(32, 0), (30, 20), (26, 25), (10, 25), (-15, 24), (-28, 15), (-32, 0), (-28, -15), (-15, -24),
               (10, -25), (26, -25), (30, -20)]
    P = np.vstack([c] + [c + u * t1 + v * t2 for u, v in outline])
    P = project(P)
    N = _grad(P)
    V = P + 2.0 * N / np.linalg.norm(N, axis=1, keepdims=True)
    k = len(outline)
    F = np.array([[0, 1 + i, 1 + (i + 1) % k] for i in range(k)], np.int64)
    return V, F


def _seamed(V, F):
    """A panel as a modeller's CAD export often is: one node of two pieces
    cut at x = `X_ROOF_SEAM` with no gap, each tessellated on its own (the
    rear one subdivided once), so the rear piece's vertices sit part way
    along the front piece's edges on the seam and the two share no edge."""
    import trimesh
    front = clip(V, F, lambda P: P[:, 0] - X_ROOF_SEAM)
    rear = clip(V, F, lambda P: X_ROOF_SEAM - P[:, 0])
    Vr, Fr = trimesh.remesh.subdivide(*rear)
    return np.vstack([front[0], Vr]), np.vstack([front[1], Fr + len(front[0])])


def vent():
    """The hood vent: one node holding what a modeller's vent often is,
    none of it one sheet. A slotted plate (18 x 12 cells, three slots)
    lying `VENT_LIFT` mm off the hood, two louvres standing on interior
    edges of it (each edge then on three faces), a fin touching the plate
    at one corner only, and a small cover plate apart from them. (V, F),
    mm, z up. Its pieces as `loadpath resurface --panels` should take them:
    the plate with its louvres is not one sheet (a part); the fin and the
    cover are sheets of their own (each its own panel, if seen)."""
    c = project(np.array([[VENT_X, VENT_Y, Z0 + C_HOOD + 50.0]]))[0]
    n = _grad(c[None])[0]
    n /= np.linalg.norm(n)
    t1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)

    def lift(P):
        P = project(P)
        N = _grad(P)
        return P + VENT_LIFT * N / np.linalg.norm(N, axis=1, keepdims=True)

    def grid(i0, j0, ni, nj):
        i, j = np.meshgrid(np.arange(i0, i0 + ni + 1), np.arange(j0, j0 + nj + 1), indexing="ij")
        P = c + VENT_CELL * (i.reshape(-1, 1) * t1 + j.reshape(-1, 1) * t2)
        return lift(P), (lambda a, b: (a - i0) * (nj + 1) + (b - j0))

    V, idx = grid(-9, -6, 18, 12)
    F = []
    slots = {(a, b) for a in range(-7, 7) for b in (-4, 0, 3)}
    for a in range(-9, 9):
        for b in range(-6, 6):
            if (a, b) not in slots:
                F += [[idx(a, b), idx(a + 1, b), idx(a + 1, b + 1)], [idx(a, b), idx(a + 1, b + 1), idx(a, b + 1)]]
    Vs, Fs = [V], [np.array(F)]
    off = len(V)
    for b in (-2, 2):                     # louvres on the plate's interior edges between the slots
        base = np.array([idx(a, b) for a in range(-7, 8)])
        top = V[base] + VENT_FIN * n
        k = len(base)
        Ff = [[base[m], base[m + 1], off + m + 1] for m in range(k - 1)] + [[base[m], off + m + 1, off + m] for m in range(k - 1)]
        Vs.append(top)
        Fs.append(np.array(Ff))
        off += k
    corner = V[idx(9, 6)]                 # a fin on the plate's corner vertex only
    fin = np.array([corner + VENT_CELL * 4 * t1, corner + VENT_CELL * 4 * t1 + VENT_FIN * n, corner + VENT_FIN * n])
    Vs.append(fin)
    Fs.append(np.array([[idx(9, 6), off, off + 1], [idx(9, 6), off + 1, off + 2]]))
    off += 3
    Vc, idc = grid(-9, -16, 6, 6)          # the cover plate, apart
    Vs.append(Vc)
    Fs.append(np.array([[idc(a, b), idc(a + 1, b), idc(a + 1, b + 1)] for a in range(-9, -3) for b in range(-16, -10)]
                       + [[idc(a, b), idc(a + 1, b + 1), idc(a, b + 1)] for a in range(-9, -3) for b in range(-16, -10)]) + off)
    return np.vstack(Vs), np.vstack(Fs)


def write_glb(path, pitch=20.0, gap=GAP):
    """The pieces as one GLB in glTF axes (y up): each piece a node with its
    own mesh and material, glass transparent. Returns {name: kind}."""
    import trimesh
    from trimesh.visual.material import PBRMaterial

    mats = {"panel": PBRMaterial(name="paint", baseColorFactor=[200, 40, 40, 255], metallicFactor=0.3),
            "glass": PBRMaterial(name="glass", baseColorFactor=[40, 60, 80, 90], alphaMode="BLEND"),
            "part": PBRMaterial(name="rubber", baseColorFactor=[30, 30, 30, 255]),
            "tyre": PBRMaterial(name="rubber", baseColorFactor=[30, 30, 30, 255]),
            "trim": PBRMaterial(name="black plastic", baseColorFactor=[20, 20, 20, 255]),
            "rim": PBRMaterial(name="alloy", baseColorFactor=[180, 182, 186, 255], metallicFactor=0.9),
            "caliper": PBRMaterial(name="caliper", baseColorFactor=[200, 30, 20, 255]),
            "wing": PBRMaterial(name="paint", baseColorFactor=[200, 40, 40, 255], metallicFactor=0.3)}
    scene = trimesh.Scene()
    kinds = {}
    for name, (V, F, kind) in pieces(pitch, gap).items():
        gl = np.column_stack([V[:, 0], V[:, 2], -V[:, 1]])          # z up -> glTF y up
        m = trimesh.Trimesh(gl, F, process=False)
        m.visual = trimesh.visual.TextureVisuals(material=mats[kind])
        scene.add_geometry(m, node_name=name, geom_name=name)
        kinds[name] = kind
    scene.export(path)
    return kinds


def evaluate(out="panelcar", pitch=20.0, gap=GAP, progress=print):
    """The eval: the car written at `pitch`, `loadpath resurface --panels`'s
    path on it (the STEP, the .json report and the zebra sheet in `out`),
    and the delivered surface of the theme's panels measured against the
    theme they were cut from (its tessellation sampled, `theme_distance`). Returns the summary (also
    `<out>/summary.json`): the report's verdicts and the truth distances.
    `pass` = every body panel read as a panel (`lost` empty: `BODY`, the
    theme's panels and the wing), every face valid, the shape gate passed
    and every shut line continuous but a join (a design crease). `extra`: other pieces read as panels
    (the vent's fin: docs/RESURFACE.md, Not there). Run: `python -m loadpath.benchmarks.panelcar [out]`."""
    import json
    import os
    import time

    import trimesh

    from ..panels import resurface_panels, write_report
    os.makedirs(out, exist_ok=True)
    src = os.path.join(out, "car.glb")
    write_glb(src, pitch=pitch, gap=gap)
    t = time.time()
    step = os.path.join(out, "car.step")
    r = resurface_panels(src, out=step, progress=progress)
    sec = time.time() - t
    write_report(r, step)
    names = [p["name"] for p in r["panels"]]
    on = np.isin(np.asarray(r["surfacePanel"]), [k for k, n in enumerate(names) if n.split(".")[0] in PANELS])
    X, _ = trimesh.sample.sample_surface(r["surface"].submesh([np.nonzero(on)[0]], append=True), 30000, seed=0)
    d = theme_distance(X)                       # the theme's panels (the vent's sheets stand off it by design)
    s = dict(pitch=pitch, gap=gap, seconds=round(sec, 1), stages=r["stages"], valid=r["valid"],
             panels=len(r["panels"]), surfaces=[x["panels"] for x in r["surfaces"]],
             shapeGate={k: r["shapeGate"][k] for k in ("lostP99", "limit", "ratio", "pass")},
             panelGates={p["name"]: p["shapeGate"]["lostP99"] for p in r["panels"]},
             shutLines=len(r["shutLines"]), joins=sum(x["join"] for x in r["shutLines"]),
             continuous=sum(x["continuous"] for x in r["shutLines"] if not x["join"]),
             worstLine={k: max(x[k] for x in r["shutLines"]) for k in ("G0", "G1", "stripeOffset", "stripeKink")},
             classA={p["name"]: p["quality"]["cls"] for p in r["panels"]},
             parts={k: [p["kind"] for p in r["parts"]].count(k) for k in sorted({p["kind"] for p in r["parts"]})},
             lost=sorted(n for n in BODY if n not in names),
             extra=sorted(n for n in names if n not in BODY), skin=r["skin"]["share"],
             tolerance=r["tolerance"],
             toTheme=dict(rms=round(float(np.sqrt((d ** 2).mean())), 4), p99=round(float(np.percentile(d, 99)), 4),
                          max=round(float(d.max()), 4)))
    s["pass"] = bool(not s["lost"] and s["valid"] and s["shapeGate"]["pass"] and s["continuous"] + s["joins"] == s["shutLines"])
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1, default=float)
    return s


if __name__ == "__main__":
    import json
    import sys
    summary = evaluate(sys.argv[1] if len(sys.argv) > 1 else "panelcar")
    print(json.dumps(summary, indent=1, default=float))
    sys.exit(0 if summary["pass"] else 1)
