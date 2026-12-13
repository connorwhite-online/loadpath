"""A car body as a generator hands it over fused: one closed skin with its
shut lines moulded in as shallow V and U channels, generated in code. The
input for cutting a fused body into panels (`loadpath/cut.py`) and then
`loadpath resurface --panels`, with the designed panels known.

The form is the panel car's theme (`panelcar.field`: superquadric plan, the
cabin's quintic ramps, the tumblehome) scaled to `size` mm long and closed
underneath. Its grooves (`GROOVES`) run where the panel car's cuts run, each
the zero set of a plane measured along the surface (`panelcar._cut`): the
two bumper lines all round, the cowl and the deck over the belt, per side
the belt line, the sill line and the three door lines. The 14 panels they
close off (`PANELS`): two bumpers, hood, cabin, trunk, floor, and per side
fender, front door, rear door, quarter. Widths 2-6 mm, absolute (a shut
line does not scale with the car), V or U in section. A groove's depth fades
to nothing across the channel of a groove that bounds it, so the two
channels meet without a step.

Two lines that must not be cut: a fender line per side, a convex crease
(the surface above it turns in by `FENDER_TURN`) running across the fender
and the doors; and a groove down the hood's middle (`hood_crease`) that
leaves the cowl line and fades out halfway along the hood, so it closes
off no sheet.

The mesh: the theme marched at `coarse` mm (`panelcar.theme_mesh`), then
refined by longest-edge bisection (conforming, angles bounded: Rivara
1984) to `fine` mm across each channel, grading back to `coarse` at a
millimetre per millimetre; every vertex put back on the theme, then moved
in along its normal by the channels' depth, out by the fender line, and by
`jitter` mm of white noise (the noise floor `subd.noise` reads).

    from loadpath.benchmarks.fusedcar import body
    mesh, info = body()                   # trimesh, z up, mm; info["design"]: each vertex's panel

`evaluate(out)` is the eval: the fused body cut (`cut.cut`) and run through
`loadpath resurface --panels`; panels found against designed, each cut's
width against its groove's, each shut line's G0/G1.
"""
from __future__ import annotations

import numpy as np

from . import panelcar as pc

SIZE = 1100.0                  # mm, the body's length: the panel car at a quarter (its CI test runs at --size 1100)
# edge lengths, mm: across a channel (the 2-4 mm grooves split, the wider gap), away from one (the panel
# test car's 40 mm at this quarter scale); growth per mm
FINE, COARSE, GRADE = 1.5, 10.0, 1.0
JITTER = 0.01                  # mm, white noise along the normal
FENDER_Z, FENDER_TURN, FENDER_SPAN, FENDER_RADIUS = 760.0, 0.15, 160.0, 1.0   # panel-car mm; tan of the turn; mm, mm (absolute)
X, Y, Z = np.eye(3)


def _groove(name, n, d, profile, width, bounds=(), side=0, fade=None):
    """A groove: the plane n . p = d (panel-car mm) measured along the
    surface; `profile` "V" or "U"; `width` mm, its depth half that (a 90
    degree V; the U a superellipse of exponent 4, its walls vertical at the
    lips); `bounds` [(n, d, width of the bounding groove)], the half-spaces
    n . p <= d it runs in; `side` the sign of y it runs on (0 both); `fade`
    (n, d0, d1): the depth falls linearly to 0 from n . p = d0 to d1."""
    return dict(name=name, n=n, d=d, profile=profile, width=width, depth=0.5 * width, bounds=list(bounds),
                side=side, fade=fade)


def _grooves():
    out = [_groove("front_bumper", X, pc.X_FB, "V", 4.0), _groove("rear_bumper", X, pc.X_RB, "U", 6.0),
           _groove("cowl", X, pc.X_COWL, "V", 3.0, bounds=[(-Z, -pc.Z_BELT, 2.0)]),
           _groove("deck", X, pc.X_DECK, "U", 5.0, bounds=[(-Z, -pc.Z_BELT, 2.0)]),
           _groove("hood_crease", Y, 0.0, "V", 3.0, bounds=[(-X, -pc.X_COWL, 3.0), (-Z, -pc.Z_BELT, 2.0)],
                   fade=(X, pc.X_COWL, pc.X_COWL + 0.5 * (pc.X_FB - pc.X_COWL)))]
    ends = [(X, pc.X_FB, 4.0), (-X, -pc.X_RB, 6.0)]
    doors = [("V", 3.0), ("U", 5.0), ("V", 6.0)]
    for s, side in ((1, "left"), (-1, "right")):
        out += [_groove(f"belt_{side}", Z, pc.Z_BELT, "V", 2.0, bounds=ends, side=s),
                _groove(f"sill_{side}", Z, pc.Z_SILL, "U", 4.0, bounds=ends, side=s)]
        out += [_groove(f"door{k}_{side}", X, x, p, w, bounds=[(Z, pc.Z_BELT, 2.0), (-Z, -pc.Z_SILL, 4.0)], side=s)
                for k, (x, (p, w)) in enumerate(zip(pc.X_DOOR, doors))]
    return out


GROOVES = _grooves()
PANELS = ["front_bumper", "rear_bumper", "hood", "cabin", "trunk", "floor"] + [
    f"{p}_{s}" for s in ("left", "right") for p in ("fender", "front_door", "rear_door", "quarter")]


def _normals(P4):
    N = pc._grad(P4)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)


def _u(P4, N, n, d):
    """Signed distance along the surface from the line n . p = d, panel-car mm (as `panelcar._cut`; N the theme's
    unit normals at P4)."""
    n = np.asarray(n, float)
    nt = n[None, :] - (N @ n)[:, None] * N
    return (P4 @ n - d) / np.maximum(np.linalg.norm(nt, axis=1), 0.1)


def _depth(P4, s, N=None, only=None):
    """(depth mm inward, distance mm from the nearest groove's lips) of points P4 (panel-car mm, on the theme);
    `only`: that groove's alone."""
    N = _normals(P4) if N is None else N
    depth = np.zeros(len(P4))
    near = np.full(len(P4), np.inf)
    for g in GROOVES if only is None else [x for x in GROOVES if x["name"] == only]:
        u = s * _u(P4, N, g["n"], g["d"])
        f = np.ones(len(P4))
        for n, d, w in g["bounds"]:
            f *= np.clip((-s * _u(P4, N, n, d) + 0.5 * w) / w, 0.0, 1.0)
        if g["side"]:
            f *= (g["side"] * P4[:, 1]) > 0
        if g["fade"] is not None:
            n, d0, d1 = g["fade"]
            f *= np.clip((P4 @ n - d1) / (d0 - d1), 0.0, 1.0)
        on = f > 0
        near[on] = np.minimum(near[on], np.abs(u[on]) - 0.5 * g["width"])
        t = np.abs(u) / (0.5 * g["width"])
        h = np.clip(1.0 - t, 0.0, None) if g["profile"] == "V" else np.clip(1.0 - t ** 4, 0.0, None) ** 0.25
        depth = np.maximum(depth, f * g["depth"] * h)
    return depth, near


def _fender(P4, s, N=None):
    """(outward offset mm, distance mm from the line) of the fender line: below it nothing, above it the side turns
    in by FENDER_TURN, easing back over FENDER_SPAN (an inward bump t e^-t), the crease rounded at FENDER_RADIUS.
    It runs along the sides (where the theme faces sideways), fading out over the last 300 mm to each bumper line."""
    N = _normals(P4) if N is None else N
    u = s * _u(P4, N, Z, FENDER_Z)
    up = 0.5 * (u + np.sqrt(u * u + FENDER_RADIUS ** 2)) - 0.5 * FENDER_RADIUS
    span = s * FENDER_SPAN

    def ease(t):
        t = np.clip(t, 0.0, 1.0)
        return t * t * (3 - 2 * t)

    w = ease((pc.X_FB - P4[:, 0]) / 300.0) * ease((P4[:, 0] - pc.X_RB) / 300.0) * ease((np.abs(N[:, 1]) - 0.5) / 0.3)
    return -w * FENDER_TURN * up * np.exp(-up / span), np.where(w > 0, np.abs(u), np.inf)


def _refine(V, F, target, project):
    """Longest-edge bisection until every face's longest edge is under
    `target` at its centroid. Conforming: an edge is split only when it is
    the longest of both its faces; a face whose longest edge is not marks
    the neighbour across it, which splits first (Rivara's LEPP). New
    vertices are put on the surface by `project`."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    marked = np.zeros(len(F), bool)
    while True:
        e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)          # (nF, 3, 2)
        key = np.sort(e, 2).reshape(-1, 2)
        u, eid = np.unique(key, axis=0, return_inverse=True)
        eid = eid.reshape(-1, 3)
        L = np.linalg.norm(V[u[:, 0]] - V[u[:, 1]], axis=1)
        Lf = L[eid] + 1e-9 * (eid % 997) / 997.0                              # ties broken by edge id
        k = np.argmax(Lf, 1)
        le = eid[np.arange(len(F)), k]
        big = Lf.max(1) > target.floor
        need = np.zeros(len(F), bool)
        need[big] = Lf[big].max(1) > target(V[F[big]].mean(1))
        marked |= need
        if not marked.any():
            return V, F
        # the two faces of every edge (closed manifold)
        order = np.argsort(eid.ravel(), kind="stable")
        faces_of = (order // 3).reshape(-1, 2)
        mutual = (le[faces_of[:, 0]] == np.arange(len(u))) & (le[faces_of[:, 1]] == np.arange(len(u)))
        want = np.zeros(len(u), bool)
        want[le[marked]] = True
        split = want & mutual
        # a marked face whose longest edge is not its neighbour's longest marks that neighbour
        blocked = marked & ~split[le]
        other = np.where(faces_of[le[blocked], 0] == np.nonzero(blocked)[0], faces_of[le[blocked], 1],
                         faces_of[le[blocked], 0])
        mid = np.full(len(u), -1)
        sid = np.nonzero(split)[0]
        mid[sid] = len(V) + np.arange(len(sid))
        V = np.vstack([V, project(0.5 * (V[u[sid, 0]] + V[u[sid, 1]]))])
        hit = split[le]
        f, kk = F[hit], k[hit]
        r = np.arange(len(f))
        a, b, c = f[r, kk], f[r, (kk + 1) % 3], f[r, (kk + 2) % 3]
        m = mid[le[hit]]
        newF = np.vstack([np.column_stack([a, m, c]), np.column_stack([m, b, c])])
        keep = ~hit
        marked = np.concatenate([marked[keep], np.zeros(len(newF), bool)])
        marked[np.nonzero(keep)[0].searchsorted(other[~hit[other]])] = True
        F = np.vstack([F[keep], newF])


def design(P4):
    """The designed panel (index into PANELS) of points (panel-car mm, on the theme), read off the grooves' middles."""
    x, y, z = P4[:, 0], P4[:, 1], P4[:, 2]
    out = np.empty(len(P4), np.int64)
    side = np.where(y > 0, 0, 1)
    i = PANELS.index
    out[:] = np.select([x > pc.X_FB, x < pc.X_RB, z < pc.Z_SILL, (z > pc.Z_BELT) & (x > pc.X_COWL),
                        (z > pc.Z_BELT) & (x < pc.X_DECK), z > pc.Z_BELT],
                       [i("front_bumper"), i("rear_bumper"), i("floor"), i("hood"), i("trunk"), i("cabin")], -1)
    rest = out < 0
    k = np.select([x > pc.X_DOOR[0], x > pc.X_DOOR[1], x > pc.X_DOOR[2]], [0, 1, 2], 3)
    out[rest] = 6 + 4 * side[rest] + k[rest]
    return out


def body(size=SIZE, fine=FINE, coarse=COARSE, jitter=JITTER, seed=0):
    """The fused body: (trimesh, info). Vertices mm, z up. info: design
    (each vertex's designed panel, index into PANELS), depth (each vertex's
    channel depth, mm), near (mm to the nearest groove's lips), fender (mm
    to the fender line, inf off it), fading (the hood crease's depth),
    grooves, panels."""
    import trimesh

    s = float(size) / pc.LENGTH

    def project(P):
        return s * pc.project(P / s) if len(P) else P

    def target(C):
        P4 = C / s
        N = _normals(P4)
        _, near = _depth(P4, s, N)
        _, nf = _fender(P4, s, N)
        near = np.minimum(np.maximum(near, 0.0), np.maximum(nf - 2.0 * FENDER_RADIUS, 0.0))
        return np.minimum(fine + GRADE * near, coarse)

    target.floor = fine
    m = pc.theme_mesh(coarse / s)
    V, F = _refine(np.asarray(m.vertices) * s, np.asarray(m.faces), target, project)
    V = project(V)
    P4 = V / s
    N = _normals(P4)
    depth, near = _depth(P4, s, N)
    out, fender = _fender(P4, s, N)
    rng = np.random.default_rng(seed)
    V = V + N * (out - depth + jitter * rng.standard_normal(len(V)))[:, None]
    mesh = trimesh.Trimesh(V, F, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh, dict(design=design(P4), depth=depth, near=near, fender=fender,
                      fading=_depth(P4, s, N, only="hood_crease")[0], panels=PANELS, size=size, fine=fine, coarse=coarse,
                      jitter=jitter, grooves=[dict(name=g["name"], profile=g["profile"], width=g["width"],
                                                   depth=g["depth"]) for g in GROOVES])


def _between(a, b):
    """The groove designed between panels a and b (names), or None."""
    pair = {a, b}
    side = lambda n: n.rsplit("_", 1)[-1] if n.endswith(("left", "right")) else None   # noqa: E731
    sides = {side(n) for n in pair} - {None}
    if len(sides) > 1:
        return None
    s = sides.pop() if sides else None
    base = {n.rsplit("_", 1)[0] if side(n) else n for n in pair}
    if "front_bumper" in base:
        return "front_bumper"
    if "rear_bumper" in base:
        return "rear_bumper"
    if base == {"hood", "cabin"}:
        return "cowl"
    if base == {"cabin", "trunk"}:
        return "deck"
    if "floor" in base:
        return f"sill_{s}"
    if base & {"hood", "cabin", "trunk"}:
        return f"belt_{s}"
    door = {frozenset({"fender", "front_door"}): 0, frozenset({"front_door", "rear_door"}): 1,
            frozenset({"rear_door", "quarter"}): 2}.get(frozenset(base))
    return None if door is None else f"door{door}_{s}"


def score(mesh, info, sheets, report):
    """The cut against the design: each sheet's designed panel (most of its
    area), its purity (share of its area in that panel) and cover (share of
    the panel's area it holds); panels designed and not found, sheets that
    are no designed panel; each cut against the groove designed there; how
    much of the fading hood crease the cut kept, and how much of the fender
    line lies on a sheet's edge (both should be untouched)."""
    from scipy.spatial import cKDTree

    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    tree = cKDTree(V)
    des = info["design"]

    def areas(v, f):
        return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)

    total = np.bincount(des[F[:, 0]], weights=areas(V, F), minlength=len(PANELS))
    rows, kept, edge = [], np.zeros(len(V), bool), np.zeros(len(V), bool)
    for k, (v, f) in enumerate(sheets):
        a = areas(v, f)
        lab = des[tree.query(v[f].mean(1))[1]]
        by = np.bincount(lab, weights=a, minlength=len(PANELS))
        top = int(np.argmax(by))
        rows.append(dict(sheet=k, panel=PANELS[top], purity=round(float(by[top] / a.sum()), 4),
                         cover=round(float(by[top] / total[top]), 4)))
        d, i = tree.query(v)
        kept[i[d < 1e-6]] = True
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        u, c = np.unique(e, axis=0, return_counts=True)
        rim = np.unique(u[c == 1])
        d, i = tree.query(v[rim])
        edge[i[d < 1e-6]] = True
    found = [r["panel"] for r in rows]
    cuts = []
    groove = {g["name"]: g for g in info["grooves"]}
    for c in report["cuts"]:
        a, b = (found[i] for i in c["panels"])
        g = _between(a, b)
        cuts.append(dict(between=[a, b], groove=g, profile=groove[g]["profile"] if g else None,
                         designed=groove[g]["width"] if g else None, width=c["width"], mode=c["mode"],
                         depth=c["depth"], designedDepth=groove[g]["depth"] if g else None))
    fading = info["fading"] > 0.1 * max(float(info["fading"].max()), 1e-9)
    on_fender = (info["fender"] < 0.5) & (info["near"] > 5.0)
    return dict(designed=len(PANELS), found=len(sheets), sheets=rows,
                lost=sorted(set(PANELS) - set(found)), twice=sorted({n for n in found if found.count(n) > 1}),
                cuts=cuts, fadingKept=round(float(kept[fading].mean()), 4) if fading.any() else None,
                fenderOnEdge=int((edge | ~kept)[on_fender].sum()), fenderVertices=int(on_fender.sum()))


def evaluate(out="fusedcar", size=SIZE, fine=FINE, coarse=COARSE, jitter=JITTER, progress=print, deadline=None):
    """The eval: the fused body written to `out`/car.ply, cut (`cut.cut`) and
    scored against the design (`score`), then `loadpath resurface --panels`'s
    path on it (the STEP, .json and zebra sheet in `out`): each shut line's
    width, G0, G1 and continuity. Returns the summary (also
    `<out>/summary.json`). `pass`: every designed panel found once and pure
    (95% of its sheet's area), nothing extra, the fading crease kept, the
    fender line on no sheet's edge, every face valid and every shut line
    continuous. `deadline`: seconds for the panel path (its `--deadline`);
    when it passes, the summary's `resurface` holds the error. Run:
    `python -m loadpath.benchmarks.fusedcar [out [deadline]]`."""
    import json
    import os
    import time

    from .. import cut as cutmod
    from ..panels import resurface_panels, write_report

    os.makedirs(out, exist_ok=True)
    t = time.time()
    mesh, info = body(size=size, fine=fine, coarse=coarse, jitter=jitter)
    src = os.path.join(out, "car.ply")
    mesh.export(src)
    made = time.time() - t
    t = time.time()
    sheets, report = cutmod.cut(np.asarray(mesh.vertices), np.asarray(mesh.faces), progress=progress)
    cut_s = time.time() - t
    sc = score(mesh, info, sheets, report)
    s = dict(size=size, fine=fine, coarse=coarse, jitter=jitter, vertices=len(mesh.vertices),
             seconds=dict(body=round(made, 1), cut=round(cut_s, 1)),
             cut={k: v for k, v in report.items() if k not in ("cuts", "areas")}, **sc)
    t = time.time()
    try:
        r = resurface_panels(src, out=os.path.join(out, "car.step"), progress=progress, deadline=deadline)
        write_report(r, os.path.join(out, "car.step"))
        name = {f"car.{k}": row["panel"] for k, row in enumerate(sc["sheets"])}
        s["resurface"] = dict(
            valid=r["valid"], panels=len(r["panels"]), parts={p["name"]: p["kind"] for p in r["parts"]},
            shapeGate={k: r["shapeGate"][k] for k in ("lostP99", "limit", "pass")},
            shutLines=[dict(panels=[name.get(n, n) for n in x["panels"]], width=x["width"], seam=x.get("seam", False),
                            G0=x["G0"], G1=x["G1"], continuous=x["continuous"]) for x in r["shutLines"]],
            classA={name.get(p["name"], p["name"]): p["quality"]["cls"] for p in r["panels"]})
        s["resurface"]["continuous"] = sum(x["continuous"] for x in s["resurface"]["shutLines"])
    except (ValueError, RuntimeError, TimeoutError) as e:
        s["resurface"] = dict(error=f"{type(e).__name__}: {e}")
    s["seconds"]["resurface"] = round(time.time() - t, 1)
    rs = s["resurface"]
    s["pass"] = bool(not s["lost"] and not s["twice"] and s["found"] == s["designed"]
                     and all(r["purity"] >= 0.95 for r in s["sheets"]) and (s["fadingKept"] or 0) >= 0.9
                     and s["fenderOnEdge"] == 0 and rs.get("valid")
                     and rs.get("continuous") == len(rs.get("shutLines", [None])))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1, default=float)
    return s


if __name__ == "__main__":
    import json
    import sys
    summary = evaluate(sys.argv[1] if len(sys.argv) > 1 else "fusedcar",
                       deadline=float(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(json.dumps(summary, indent=1, default=float))
    sys.exit(0 if summary["pass"] else 1)
