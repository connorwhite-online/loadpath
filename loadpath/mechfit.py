"""
Does a mechanism go together, stay together and move: shafts, bearings, pins, screws and joints.

docs/FIT.md's questions, asked of an assembly with no exterior. A product file lists the parts at their places in the
closed assembly, which round surface sits in which, and what turns:

    {"parts": [{"id": "housing", "shape": "housing.stl", "process": "milled", "ground": true},
               {"id": "bearing", "shape": "608.stl", "kind": "bearing"},
               {"id": "shaft", "shape": "shaft.stl", "process": "milled"},
               {"id": "arm", "shape": "arm.stl", "process": "fdm", "material": "pla"}],
     "fits": [{"inner": "bearing", "outer": "housing", "class": "press"},
              {"inner": "shaft", "outer": "bearing", "class": "H7/g6"}],
     "moves": [{"part": "arm", "with": ["shaft"], "about": "+z", "at": [0, 0, 0], "range": [-90, 90]}],
     "assembly": ["housing", "bearing", "shaft", "arm"]}

    from loadpath.mechfit import grade
    grade(product, base_dir)          # rows, and the `fit` block of docs/FIT.md
    python -m loadpath.mechfit PRODUCT.json

`ask`, in the file or the call, picks the questions: a file that leaves its screws out has no answer to what holds it.

**linesUp.** Each fit's shaft and bore are read back from the triangles (`cylinders`: a tessellated cylinder's vertices lie
on it, so three neighbouring edges give its radius exactly), and their play is taken at both limits of size. `class` is an
ISO 286 pair ("H7/g6"), a use from fits.py ("press", "slip", "clearance", "normal"...), "thread", or left out: then it only has
to go in. `play: [min, max]` states the limits outright. Sizes vary by the part's `tolerance` (mm on the diameter, +- or [low,
high]), by ISO 492 normal class for `kind: "bearing"`, by ISO 965 6g for `kind: "screw"`, or by the process (fits.HOLES).
Printed holes come out small by an amount that is the printer's own, and slicers correct for it, so a printed fit fails only
where no printer in the range makes it and is `unmeasured` where some do: the row asks for `holeBias`, a measured test hole.

**seats.** No two parts share volume, but for the ring where a declared press or thread bites.

**held.** Push a part along an axis: it meets others, which are pushed on in turn. It is held when every such chain ends at the
`ground` part (default the largest), and the shortest chain is its end play. A press or thread that passes ties its two
parts both ways; glue is a claim nothing here can see, so what hangs on it alone is `unmeasured`. A stop narrower than the
sideways play and the tolerances at its limits is no stop. `endPlay` says how far a part is meant to slide.

**in, room.** Parts are taken off along the axes of the fits and of the frame, one or several together: for each direction
the graph of who blocks whom is cut into the groups that can leave (Wilson and Latombe's directional blocking graph, 1994),
so within straight pulls the search is complete. `assembly` gives an order, and then each part has to go in alone at its
turn. What stays shut in is a fail only where the fits leave it nothing but the slide that is blocked; otherwise no way was
found, which is `unmeasured`. A screw that leaves along its own axis leaves room for a driver no wider than its head.

**moves.** Each joint turns through its range with everything else where it is drawn. The least gap is searched, not
sampled: no point of the moving part goes faster than its radius times the angle, so between two poses the gap cannot fall
below (g1 + g2 - R dphi) / 2, and an interval is halved until that says it is clear. No contact at a single angle can hide between
two steps. The two parts of a joint touch where they turn; there both are read a hair (SHAVE) thinner, and a gap that gets smaller than
in the drawn pose is a contact. A gap that is there, and that the sizes may use up, warns.

What it cannot see: threads as threads (a screw is a cylinder), tilted or turned ways in, two joints moving at once, whether
a turn is stopped, bending, hands. Ways and stops are read on a grid of `h` mm, so a catch narrower than that is missed.
Assumed: parts are rigid; a printed outside grows by as much as a hole closes (interiorfits.py's reading). Checked on closed forms and planted
faults in tests/test_mechfit.py and, on two published mechanisms, `python -m loadpath.mechfit evals` (docs/FIT.md has the counts).
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass

import numpy as np

from .contacts import TOUCH
from .interior import Columns, _gaps, _mesh_of, _row, _Tri

__all__ = ["cylinders", "Cylinder", "mating", "iso_fit", "least_gap", "grade"]

SHAVE = 0.1             # mm taken off both parts of a joint, twice TOUCH: a contact in the drawn pose has to come out as a gap
# ISO 492 normal class, mean bore and outside diameter, 0/-um up to the size (SKF rolling bearings catalogue, tables of tolerances)
_BEARING_BORE = ((18, 8), (30, 10), (50, 12), (80, 15), (120, 20), (180, 25))
_BEARING_OD = ((18, 8), (30, 9), (50, 11), (80, 13), (120, 15), (150, 18), (180, 25))
# ISO 262 coarse pitches
_COARSE = {1.6: 0.35, 2: 0.4, 2.5: 0.45, 3: 0.5, 4: 0.7, 5: 0.8, 6: 1.0, 8: 1.25, 10: 1.5, 12: 1.75, 16: 2.0, 20: 2.5}


# ------------------------------------------------------------------ round surfaces
@dataclass
class Cylinder:
    axis: np.ndarray            # unit
    at: np.ndarray              # the point of the axis nearest the origin
    d: float
    shaft: bool                 # material inside (a shaft), or outside (a bore)
    spans: list                 # [(from, to)] along the axis, from `at`
    cover: float                # degrees of the circle that are there

    @property
    def length(self):
        return sum(b - a for a, b in self.spans)


def _merge(iv, gap):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def cylinders(mesh, tol: float = 0.02, cover: float = 100.0) -> list[Cylinder]:
    """The round surfaces of a tessellated solid. Two neighbouring facets of a cylinder meet in a line along it, and that line and
    their far corners are three points of its circle; each such pair proposes a cylinder, and the ones whose own facets go
    round at least `cover` degrees are kept."""
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    N, A = np.asarray(mesh.face_normals, float), np.asarray(mesh.area_faces, float)
    if float(mesh.volume) < 0:
        N = -N
    pair, e = np.asarray(mesh.face_adjacency), np.asarray(mesh.face_adjacency_edges)
    a = np.cross(N[pair[:, 0]], N[pair[:, 1]])
    s, c = np.linalg.norm(a, axis=1), (N[pair[:, 0]] * N[pair[:, 1]]).sum(1)
    E = V[e[:, 1]] - V[e[:, 0]]
    # facets 0.5 to 50 degrees apart (a circle of 720 to 7 sides), meeting along the axis
    ok = (s > math.sin(math.radians(0.5))) & (c > math.cos(math.radians(50.0)))
    ok &= np.abs((E * a).sum(1)) > math.cos(math.radians(1.0)) * s * np.linalg.norm(E, axis=1)
    pair, e, a = pair[ok], e[ok], a[ok] / s[ok][:, None]
    if not len(pair):
        return []

    def far(f):
        return V[np.where((F[f][:, :, None] != e[:, None, :]).all(2), F[f], 0).sum(1)]
    p = V[e[:, 0]]
    q1, q2 = far(pair[:, 0]) - p, far(pair[:, 1]) - p
    q1, q2 = q1 - (q1 * a).sum(1)[:, None] * a, q2 - (q2 * a).sum(1)[:, None] * a
    n = np.cross(q1, q2)
    d = 2.0 * (n ** 2).sum(1)
    ok = d > 1e-18
    pair, a, p, q1, q2, n, d = (x[ok] for x in (pair, a, p, q1, q2, n, d))
    o = ((q1 ** 2).sum(1)[:, None] * np.cross(q2, n) + (q2 ** 2).sum(1)[:, None] * np.cross(n, q1)) / d[:, None]
    R, O = np.linalg.norm(o, axis=1), o + p
    size = float(np.linalg.norm(np.ptp(V, axis=0)))
    weight = np.minimum(A[pair[:, 0]], A[pair[:, 1]])
    ok = (R < size) & (R > 0.2)
    # a circle whose own edges do not add up to a good part of `cover` is a fillet or a tooth flank
    k = np.argmax(np.abs(a) > 0.5, axis=1)
    up = a * np.sign(a[np.arange(len(a)), k])[:, None]
    foot = O - (O * up).sum(1)[:, None] * up
    angle = np.degrees(np.arccos(np.clip((N[pair[:, 0]] * N[pair[:, 1]]).sum(1), -1, 1)))
    sums = 0.0
    for shift in (0.0, 0.5):                                    # two grids, so that rounding cannot split a circle in both
        _, g = np.unique(np.floor(np.c_[up / 0.05, foot / 0.5, R / 0.5] + shift).astype(np.int64), axis=0, return_inverse=True)
        sums = np.maximum(sums, np.bincount(g.ravel(), angle)[g.ravel()])
    ok &= sums >= 0.4 * cover
    used, tried, out = np.zeros(len(F), bool), np.zeros(len(F), bool), []
    C = V[F]
    for i in np.flatnonzero(ok)[np.argsort(-weight[ok])]:
        f0, f1 = pair[i]
        if used[f0] or used[f1] or (tried[f0] and tried[f1]):
            continue
        tried[[f0, f1]] = True
        ax, pt, r = a[i], O[i], R[i]
        sign = 1.0 if ((C[f0].mean(0) - pt) @ N[f0]) > 0 else -1.0
        for turn in range(4):                                   # gather, then refit on all that was gathered
            near = np.zeros(len(F), bool)
            if not turn:                                        # first what the pairs like this one hold: one pair's axis is rough
                q = O - pt
                like = (np.abs(a @ ax) > 0.9994) & (np.abs(R - r) < 0.05 + 0.02 * r)
                like &= np.linalg.norm(q - (q @ ax)[:, None] * ax, axis=1) < 0.05 + 0.02 * r + 0.035 * np.abs(q @ ax)
                near[pair[like].ravel()] = True
                near &= ~used
            else:
                f = np.flatnonzero((np.abs(N @ ax) < 0.02) & ~used)
                x = C[f] - pt
                rad = x - (x @ ax)[..., None] * ax
                near[f[(np.abs(np.linalg.norm(rad, axis=2) - r).max(1) < max(tol, 1e-3 * r)) & (sign * (rad.mean(1) * N[f]).sum(1) > 0)]] = True
            if near.sum() < 4:
                break
            w, vec = np.linalg.eigh((N[near] * A[near][:, None]).T @ N[near])
            if w[1] < 1e-4 * w[2]:                              # facets that all face one way say nothing of the axis
                break
            ax = vec[:, 0] * (1 if vec[:, 0] @ ax > 0 else -1)
            u = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 1.0, 0])
            u /= np.linalg.norm(u)
            v = np.cross(ax, u)
            P = V[np.unique(F[near])]
            xy = np.c_[P @ u, P @ v]
            g = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy ** 2).sum(1), rcond=None)[0]
            pt, r = g[0] * u + g[1] * v, math.sqrt(max(g[2] + g[0] ** 2 + g[1] ** 2, 0.0))
        else:
            x = C[near] - pt
            th = np.arctan2(x @ v, x @ u)
            lo = th[:, :1] + np.angle(np.exp(1j * (th - th[:, :1])))
            turn = np.zeros(360, bool)
            for b0, b1 in zip(np.floor(np.degrees(lo.min(1))).astype(int), np.ceil(np.degrees(lo.max(1))).astype(int)):
                turn[np.arange(b0, b1) % 360] = True
            tried[near] = True
            if turn.sum() >= cover:
                used |= near
                t = C[near] @ ax
                k = int(np.argmax(np.abs(ax)))                  # one axis, one direction: the way its largest part points up
                if ax[k] < 0:
                    ax, t = -ax, -t
                out.append(Cylinder(ax, pt, 2 * r, sign > 0, _merge(zip(t.min(1), t.max(1)), 0.02), float(turn.sum())))
    return out


def mating(inner: list, outer: list, d: float | None = None):
    """The shaft of one part and the bore of another that sit in each other: (shaft, bore, length they share, how far apart their
    axes are), the pair with the least between them; None if there is none. `d` picks among several by diameter."""
    best = None
    for s in inner:
        for b in outer:
            if not s.shaft or b.shaft or abs(s.axis @ b.axis) < math.cos(math.radians(1.0)):
                continue
            if d is not None and abs(s.d - d) > 0.1 * d:
                continue
            flip = 1.0 if s.axis @ b.axis > 0 else -1.0
            iv = [sorted((flip * p, flip * q)) for p, q in b.spans]
            both = [(max(p, x), min(q, y)) for p, q in s.spans for x, y in iv if min(q, y) - max(p, x) > 1e-3]
            if not both or abs(b.d - s.d) > max(1.0, 0.2 * s.d):
                continue
            mid = s.at + 0.5 * (both[0][0] + both[-1][1]) * s.axis - b.at
            off = float(np.linalg.norm(mid - (mid @ b.axis) * b.axis))
            L = sum(y - x for x, y in both)
            if off > 0.5 * abs(b.d - s.d) + 0.25:
                continue
            score = abs(b.d - s.d) + 2 * off - 0.01 * L
            if best is None or score < best[0]:
                best = (score, s, b, L, off, both)
    return best and best[1:]


# ------------------------------------------------------------------ limits of size
def iso_fit(cls: str, d: float) -> dict:
    """ISO 286 limits of a hole and shaft pair ("H7/g6") at nominal `d`: deviations of each, mm, from the standard's
    formulas (within 1 um of its rounded tables at the sizes in tests/test_mechfit.py)."""
    from .fits import _it
    m = re.fullmatch(r"\s*([A-Z]+)(\d+)\s*/\s*([a-z]+)(\d+)\s*", str(cls))
    if not m:
        raise ValueError(f"{cls!r} is not an ISO 286 pair such as H7/g6")

    def upper(z, grade):                                        # a shaft's upper and lower deviation, um
        it, dm = _it(grade, d)
        it *= 1000.0
        i7, i6, i8 = (1000.0 * _it(g, d)[0] for g in (7, 6, 8))
        above = {"d": 16 * dm ** 0.44, "e": 11 * dm ** 0.41, "f": 5.5 * dm ** 0.41, "g": 2.5 * dm ** 0.34, "h": 0.0}
        below = {"k": 0.6 * dm ** (1 / 3) if grade <= 7 else 0.0, "m": i7 - i6, "n": 5 * dm ** 0.34, "p": i7 + 1.0}
        below["r"] = math.sqrt(below["p"] * (i8 + 2.5))
        below["s"] = i8 + 2.5
        if z in above:
            return -above[z], -above[z] - it
        if z == "js":
            return 0.5 * it, -0.5 * it
        if z in below:
            return below[z] + it, below[z]
        raise ValueError(f"no ISO 286 deviation for {z!r} here: give `play` (mm, [min, max])")
    H, hg, s, sg = m[1], int(m[2]), m[3], int(m[4])
    if H == "JS":
        hi, lo = upper("js", hg)
    elif H.lower() in "defgh" and len(H) == 1:
        a, b = upper(H.lower(), hg)
        hi, lo = -b, -a
    else:
        raise ValueError(f"no ISO 286 deviation for {H!r} here: give `play` (mm, [min, max])")
    es, ei = upper(s, sg)
    return {"hole": (lo / 1000, hi / 1000), "shaft": (ei / 1000, es / 1000), "play": ((lo - es) / 1000, (hi - ei) / 1000)}


def _process(p: dict) -> str:
    from .fits import HOLES
    pr = p.get("process")
    k = str((pr.get("type") if isinstance(pr, dict) else pr) or "").lower()
    k = {"milling": "milled", "cnc": "milled", "turned": "milled", "turning": "milled", "casting": "cast"}.get(k, k)
    return k if k in HOLES else ""


def _limits(p: dict, d: float, shaft: bool):
    """(low, high deviation on the diameter, source, printer: the size hangs on a machine nobody measured), or None."""
    from .fits import HOLES
    t = p.get("tolerance")
    if t is not None:
        lo, hi = (-float(t), float(t)) if np.isscalar(t) else map(float, t)
        return lo, hi, "given", False
    kind = str(p.get("kind") or "").lower()
    if kind == "bearing":
        for top, um in _BEARING_OD if shaft else _BEARING_BORE:
            if d <= top:
                return -um / 1000, 0.0, "ISO 492 normal class", False
    if kind == "screw":
        N = min(_COARSE, key=lambda q: abs(q - d))
        P = _COARSE[N]
        es = -(15 + 11 * P) / 1000                              # ISO 965-1, 6g
        ei = es - (180 * P ** (2 / 3) - 3.15 / math.sqrt(P)) / 1000
        off = N - d if ei - 1e-3 <= d - N <= 0 else 0.0         # drawn at a size inside its own limits
        return ei + off, es + off, "ISO 965 6g", False
    k = _process(p)
    if not k:
        return None
    h, pr = HOLES[k], p.get("process")
    tol = h["tol"] + h["tolPerMm"] * d
    if isinstance(pr, dict) and pr.get("holeBias") is not None:
        b = (-1 if shaft else 1) * float(pr["holeBias"])
        tol = float(pr.get("holeTolerance", h["repeat"] * tol))
        return b - tol, b + tol, f"{k}, measured", False
    if h["bias"] == 0 and k == "milled":
        return -tol, tol, k, False
    b = -min(h["bias"], h["biasAcross"])                        # from none, as a slicer that corrects for it, to all of it
    return (-tol, b + tol, k, True) if shaft else (-b - tol, tol, k, True)


def _accuracy(p: dict) -> float:
    """+- mm a face of the part may be out."""
    from .dfm_reference import material_entry
    if p.get("accuracy") is not None:
        return float(p["accuracy"])
    if p.get("tolerance") is not None:
        return float(np.abs(p["tolerance"]).max())
    if str(p.get("kind") or "").lower() in ("bearing", "screw"):
        return 0.05
    k, m = _process(p), p.get("material")
    e = material_entry(m.get("name") if isinstance(m, dict) else m, k) if m and k else None
    if e and e.get("accuracy") and float(e["accuracy"]) <= 1.0:
        return float(e["accuracy"])
    return {"milled": 0.05}.get(k, 0.3)                         # ISO 2768-f; the printed plastics' figure (dfm_reference)


def _plastic(p: dict) -> bool:
    return _process(p) in ("fdm", "sls", "mjf", "sla", "dlp", "jetting", "volumetric") and str(p.get("kind") or "") == ""


# ------------------------------------------------------------------ the assembly
def _solid(mesh, name):
    import manifold3d as m3
    m = mesh
    if m.volume < 0:
        m = m.copy()
        m.invert()
    k = m3.Manifold(m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
    if k.status() != m3.Error.NoError or k.is_empty():
        raise ValueError(f"part {name}: not a closed solid")
    return k


def _to_z(a) -> np.ndarray:
    """The rotation that takes unit `a` to +z and keeps the other two close to the drawing's axes."""
    a = np.asarray(a, float)
    u = np.eye(3)[(int(np.argmax(np.abs(a))) + 1) % 3]
    u = u - (u @ a) * a
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(a, u), a])


def _cyl(axis, at, r, lo, hi):
    import manifold3d as m3
    A = _to_z(axis).T
    # a circle drawn round the true one, so nothing inside r is left standing
    return m3.Manifold.cylinder(hi - lo, r / math.cos(math.pi / 180), -1, 180).transform(
        np.c_[A, np.asarray(at) + lo * np.asarray(axis)])


class _Assembly:
    def __init__(self, product, base_dir, h):
        self.p = {q["id"]: q for q in product["parts"]}
        self.ids = list(self.p)
        if len(self.ids) < 2 or len(self.ids) != len(product["parts"]):
            raise ValueError("a mechanism needs at least two `parts`, each with its own id")
        self.mesh = {}
        for i, q in self.p.items():
            m = _mesh_of(q["shape"], base_dir)
            m = m.copy()
            m.merge_vertices()
            if m.volume < 0:
                m.invert()
            self.mesh[i] = m
        self.solid = {i: _solid(m, i) for i, m in self.mesh.items()}
        if h is None:                                           # 0.1 mm, a printed edge's accuracy, up to 150 mm; then as fine as 1500 columns allow
            h = max(0.1, float(np.ptp([m.bounds for m in self.mesh.values()], axis=(0, 1)).max()) / 1500)
        self.round = {}
        self.h = h
        g = [i for i, q in self.p.items() if q.get("ground")]
        self.ground = g[0] if g else max(self.ids, key=lambda i: self.solid[i].volume())
        self.fits, self._c, self._g = [], {}, {}

    def cylinders(self, i):
        if i not in self.round:
            self.round[i] = cylinders(self.mesh[i])
        return self.round[i]

    def near(self, i, j, by=0.0):
        a, b = self.mesh[i].bounds, self.mesh[j].bounds
        return bool((np.maximum(a[0], b[0]) <= np.minimum(a[1], b[1]) + by).all())

    def seat(self, i, j):
        """The declared fits of a pair, whichever is the inner one."""
        return [f for f in self.fits if {f["inner"], f["outer"]} == {i, j} and f.get("mate")]

    def eased(self, i, j):
        """`j` with the bores that `i` sits in opened past the grid, so a press or a thread does not read as a wall."""
        k = self.solid[j]
        for f in self.seat(i, j):
            if f["outer"] == j:
                s, b = f["mate"][:2]
                for lo, hi in b.spans:
                    # past its end only where the bore is open: a shoulder there has to stay
                    a, z = ((k ^ _cyl(b.axis, b.at, 0.49 * min(s.d, b.d), x, x + TOUCH)).volume() < 1e-6 for x in (lo - TOUCH, hi))
                    k = k - _cyl(b.axis, b.at, 0.5 * max(s.d, b.d) + 2 * self.h, lo - TOUCH * a, hi + TOUCH * z)
        return k

    # -------------------------------------------------- who meets whom along an axis
    def cols(self, i, axis, solid=None, tag=None):
        key = (i, tuple(np.round(axis, 6)), tag)
        if key not in self._c:
            R = _to_z(axis)
            if ("frame", key[1]) not in self._c:
                P = np.concatenate([np.array(self.mesh[q].bounding_box_oriented.vertices) for q in self.ids]) @ R.T
                lo, hi = P.min(0), P.max(0)
                self._c["frame", key[1]] = (lo[0] - 1.0137 * self.h, lo[1] - 1.0291 * self.h, self.h,
                                            int((hi[0] - lo[0]) / self.h) + 4, int((hi[1] - lo[1]) / self.h) + 4)
            if solid is None:
                tri = self.mesh[i].triangles
            else:
                m = solid.to_mesh()
                tri = np.asarray(m.vert_properties[:, :3], float)[m.tri_verts]
            self._c[key] = Columns.of(_Tri(np.asarray(tri) @ R.T), 2, {2: self._c["frame", key[1]]})
        return self._c[key]

    def inner(self, i, axis, solid=None, tag=None):
        key = (i, tuple(np.round(axis, 6)), tag, "inner")
        if key not in self._c:
            self._c[key] = self.cols(i, axis, solid, tag).inner()
        return self._c[key]

    def meets(self, i, j, axis):
        """((gap up, how wide the contact is), (gap down, ...)) of `i` pushed along +axis and -axis until it meets `j`;
        inf when it never does."""
        key = (i, j, tuple(np.round(axis, 6)))
        if key not in self._g:
            inner = any(f["inner"] == i for f in self.seat(i, j))
            outer = any(f["outer"] == i for f in self.seat(i, j))
            R = _to_z(axis)[:2]
            (a0, a1), (b0, b1) = ((q.min(0), q.max(0)) for q in (self.mesh[x].vertices @ R.T for x in (i, j)))
            if (np.maximum(a0, b0) >= np.minimum(a1, b1)).any():
                self._g[key] = ((math.inf, 0.0),) * 2           # one never passes over the other
            else:
                a = self.inner(i, axis, self.eased(j, i) if outer else None, j if outer else None)
                b = self.cols(j, axis, self.eased(i, j) if inner else None, i if inner else None)
                self._g[key] = tuple(self._meet(a, b, side) for side in (1, -1))
        return self._g[key]

    def _meet(self, a, b, side):
        from scipy import ndimage
        g = _gaps(a, b, side)
        if not np.isfinite(g).any():
            return math.inf, 0.0
        least = float(g.min())
        on = a.cell[g <= least + TOUCH]
        i, j = on // a.nv, on % a.nv
        m = np.zeros((np.ptp(i) + 3, np.ptp(j) + 3), bool)
        m[i - i.min() + 1, j - j.min() + 1] = True
        return least, (2.0 * float(ndimage.distance_transform_edt(m).max()) + 1.0) * self.h     # +1: the ring `inner` took off


def _axes(asm) -> list:
    """The drawing's axes, and those of the fits that lie along none of them."""
    out = [np.eye(3)[k] for k in (2, 0, 1)]
    for f in asm.fits:
        if f.get("mate") and all(abs(f["mate"][0].axis @ a) < 0.9999 for a in out):
            out.append(f["mate"][0].axis)
    return out


def _say(axis, side):
    a = side * np.asarray(axis)
    k = int(np.argmax(np.abs(a)))
    if abs(a[k]) > 0.9999:
        return ("+" if a[k] > 0 else "-") + "xyz"[k]
    return "[" + ", ".join(f"{x:.3g}" for x in a) + "]"


# ------------------------------------------------------------------ linesUp
def _fits(asm, rows):
    from .fits import FITS, fit_window
    for f in asm.fits:
        i, o, cls = f["inner"], f["outer"], f.get("class")
        name = f"{i} in {o}"
        f["state"] = "unmeasured"
        for q in (i, o):
            if q not in asm.p:
                raise ValueError(f"fits: there is no part {q!r}")
        got = mating(asm.cylinders(i), asm.cylinders(o), f.get("d"))
        f["mate"], f["grips"] = got, cls == "thread"

        def row(value, verdict, why, **more):
            f["state"] = verdict
            rows.append(_row(name, value, verdict, why, fit="closes" if cls == "thread" else "linesUp", part=i, case="worst", **more))
        if got is None:
            row(None, "unmeasured", f"no round face of {i} was found inside one of {o}",
                needs=f"{i} drawn at its place in {o}, both with their round faces")
            continue
        s, b, L, off, _ = got
        drawn = b.d - s.d
        size = f"{s.d:.3f} in {b.d:.3f} mm over {L:.1f} mm"
        if cls == "thread":
            _thread(asm, f, row, s, b, L, size)
            continue
        ls, lb = _limits(asm.p[i], s.d, True), _limits(asm.p[o], b.d, False)
        window, std = (f.get("play") and tuple(map(float, f["play"]))), "the play given"
        iso = None
        if window is None and cls in FITS:
            w = fit_window(cls, s.d, "plastic" if _plastic(asm.p[i]) or _plastic(asm.p[o]) else "metal")
            window, std = w["clearance"], f"{cls} ({w['standard']})"
        elif window is None and cls:
            N = round(b.d, 1)
            iso = iso_fit(cls, N)
            window, std = iso["play"], f"{cls} at {N:g} mm"
            # drawn at the nominal size, or anywhere inside its own limits, the part is made to the class
            for q, x, (lo, hi), was in ((o, b.d - N, iso["hole"], lb), (i, s.d - N, iso["shaft"], ls)):
                if (abs(x) < 2e-3 or lo - 2e-3 <= x <= hi + 2e-3) and _process(asm.p[q]) in ("milled", "") and (
                        was is None or was[2] == "milled"):
                    lim = (lo - x, hi - x, cls, False)
                    ls, lb = (lim, lb) if q == i else (ls, lim)
        elif window is None:
            window, std = (0.0, math.inf), "it only has to go in"
        f["grips"] = window[1] <= 0.0                            # an interference whatever is made: it holds by itself
        if ls is None or lb is None:
            q = i if ls is None else o
            row(drawn, "unmeasured", f"{size}: how far {q} may be out is not known", needs=f"`tolerance` (mm on the diameter) or `process` of {q}")
            continue
        lo, hi = drawn + lb[0] - ls[1], drawn + lb[1] - ls[0]
        f["band"] = (lo, hi)
        said = (f"{size}: {drawn:+.3f} mm of play drawn, {lo:+.3f} to {hi:+.3f} made ({i}: {ls[2]}; {o}: {lb[2]}); "
                f"{std} is {window[0]:+.3f} to " + (f"{window[1]:+.3f}" if math.isfinite(window[1]) else "any"))
        limit = {"min": round(window[0], 4), **({"max": round(window[1], 4)} if math.isfinite(window[1]) else {})}
        eps = 1e-3
        if off > max(0.5 * hi, 0.0) + 0.02:
            row(drawn, "fail", f"{said}; and their axes are drawn {off:.2f} mm apart", limit=limit, fix="line up the two axes")
        elif lo >= window[0] - eps and hi <= window[1] + eps:
            row(drawn, "pass", said, limit=limit, made=[round(lo, 4), round(hi, 4)])
        elif hi < window[0] - eps or lo > window[1] + eps or not (ls[3] or lb[3]):
            tight = lo < window[0] - eps
            row(drawn, "fail", said + ("; too tight" if tight else "; too loose"), limit=limit, made=[round(lo, 4), round(hi, 4)],
                fix=f"draw {o}'s bore {abs((window[0] - lo) if tight else (hi - window[1])):.3f} mm {'larger' if tight else 'smaller'}, or hold the sizes closer")
        else:
            q = i if ls[3] else o
            row(drawn, "unmeasured", said + "; some printers make it and some do not", limit=limit, made=[round(lo, 4), round(hi, 4)],
                needs=f"a test hole off the printer that makes {q}: `process: {{\"type\": \"{_process(asm.p[q])}\", \"holeBias\": mm}}`; or a reamed bore")


def _thread(asm, f, row, s, b, L, size):
    P = f.get("pitch") or _COARSE[min(_COARSE, key=lambda q: abs(q - s.d))]
    d = s.d
    if b.d > d + 0.25 * P:
        row(L, "fail", f"{size}: the hole is wider than the screw, so there is no thread to hold it", fix=f"a {d - P:.2f} mm hole to tap")
    elif b.d < d - 1.6 * P:
        row(L, "fail", f"{size}: the hole is too narrow for the screw's core", fix=f"a {d - P:.2f} mm hole to tap")
    elif L < P:
        row(L, "fail", f"{size}: less than one turn of thread", fix="a longer screw")
    else:
        need = 2.0 * d if _plastic(asm.p[f["outer"]]) else 0.8 * d       # enclosure.py's rule in plastic; an ISO 4032 nut
        if L >= need:
            row(L, "pass", f"{size}, {L / P:.1f} turns; {need:.1f} mm holds the screw's full strength", limit={"min": round(need, 2)})
        else:
            row(L, "unmeasured", f"{size}, {L / P:.1f} turns; under the {need:.1f} mm that holds the screw's full strength",
                limit={"min": round(need, 2)}, needs=f"the pull on {f['inner']}, or {need - L:.1f} mm more thread")
            f["state"] = "pass"                                  # it still ties the two parts: how hard is the question


# ------------------------------------------------------------------ seats
def _seats(asm, rows):
    for n, i in enumerate(asm.ids):
        worst = None
        for j in asm.ids:
            if i == j or not asm.near(i, j) or (worst and worst[0] > 1.0):
                continue
            k = asm.solid[i] ^ asm.solid[j]
            if k.is_empty() or k.volume() <= 0:
                continue
            for f in asm.seat(i, j):
                s, b, *_ = f["mate"]
                r0, r1 = sorted((0.5 * s.d, 0.5 * b.d))
                bite = f["grips"] or f["state"] == "pass"
                lo, hi = b.spans[0][0] - TOUCH, b.spans[-1][1] + TOUCH
                if bite:
                    k = k - (_cyl(b.axis, b.at, r1 + 0.02, lo, hi) - _cyl(b.axis, b.at, r0 - 0.02, lo - 1, hi + 1))
            for q in k.decompose():
                if q.volume() <= 1e-6:
                    continue
                t = 2.0 * q.volume() / q.surface_area()          # the mean thickness of a sheet; a lump's is less than it is deep
                if t > (worst[0] if worst else TOUCH):
                    bb = q.bounding_box()
                    worst = (t, j, float(q.volume()), [round(0.5 * (bb[a] + bb[a + 3]), 2) for a in range(3)])
        if worst:
            rows.append(_row(i, -worst[0], "fail", f"stands inside {worst[1]}: {worst[2]:.2f} mm^3, {worst[0]:.2f} mm thick on average",
                             limit={"min": 0.0}, at=worst[3], fix=f"cut {worst[1]} back or move {i}", fit="seats", part=i, case="drawn", by=worst[1]))
            continue
        # what is drawn just clear of a neighbour may meet it once made; what is drawn touching is meant to
        near = []
        for j in asm.ids:
            s = 0.5 * (_accuracy(asm.p[i]) + _accuracy(asm.p[j]))
            if i != j and asm.near(i, j, s) and not asm.seat(i, j):
                g = float(asm.solid[i].min_gap(asm.solid[j], s + TOUCH))
                if TOUCH < g < s:
                    near.append((g, j, s))
        if near:
            g, j, s = min(near)
            rows.append(_row(i, g, "warn", f"stands {g:.2f} mm from {j}, less than the {s:.2f} their sizes may be out", limit={"min": round(s, 3)},
                             fix="more room, or a fit between them", fit="seats", part=i, case="worst", by=j))
        else:
            rows.append(_row(i, 0.0, "pass", "shares no room with any other part", limit={"min": 0.0}, fit="seats", part=i, case="worst"))


# ------------------------------------------------------------------ held
def _chains(asm, axis, side, ties):
    """{part: (how far it goes along the axis until everything it pushes stands on the ground, by what)}."""
    ids, G = asm.ids, asm.ground
    edge = {}
    for i in ids:
        for j in ids:
            if i == j:
                continue
            across = [f for f in asm.seat(i, j) if abs(f["mate"][0].axis @ axis) < 0.7]
            if across:                                           # a shaft and its bore stop each other sideways by their play
                f = min(across, key=lambda f: f["mate"][1].d - f["mate"][0].d)
                edge[i, j] = (max(0.0, 0.5 * (f["mate"][1].d - f["mate"][0].d)), math.inf, 0.0)
                continue
            g, wide = asm.meets(i, j, axis)[0 if side > 0 else 1]
            if not math.isfinite(g):
                continue
            play = max((f["band"][1] for f in asm.fits if f["inner"] == i and "band" in f), default=0.0)
            need = 0.5 * (_accuracy(asm.p[i]) + _accuracy(asm.p[j])) + 0.5 * max(play, 0.0)
            edge[i, j] = (g, wide, need)
    reach = {G: (0.0, None)}
    for _ in ids:
        for (i, j), (g, wide, need) in edge.items():
            if j in reach and wide >= need and g + reach[j][0] < reach.get(i, (math.inf,))[0] - 1e-9:
                reach[i] = (g + reach[j][0], j)
        for a, b in ties:                                       # a goes nowhere without b
            if b in reach and reach[b][0] < reach.get(a, (math.inf,))[0] - 1e-9:
                reach[a] = (reach[b][0], b)
    return reach, edge


def _held(asm, rows, axes):
    sure = [(f["inner"], f["outer"]) for f in asm.fits if f["grips"] and (
        f["state"] == "pass" or f.get("band", (0, 1))[1] <= 0)]             # too tight still grips
    maybe = [(f["inner"], f["outer"]) for f in asm.fits if f["grips"] and f["state"] == "unmeasured"]
    sure, maybe = ([*ties, *((b, a) for a, b in ties)] for ties in (sure, maybe))
    claims = {}                                                 # says that this part is held, not that it holds what touches it
    for i, q in asm.p.items():
        by = q.get("held")
        by = by.get("by") if isinstance(by, dict) else by
        if by:
            for a in axes:
                for j in asm.ids:
                    if i != j and min(asm.meets(i, j, a)[0][0], asm.meets(i, j, a)[1][0]) <= TOUCH:
                        claims.setdefault(i, by)
                        maybe.append((i, j))
    found = {(n, side): (_chains(asm, a, side, sure), _chains(asm, a, side, sure + maybe)) for n, a in enumerate(axes) for side in (1, -1)}
    for i in asm.ids:
        if i == asm.ground:
            continue
        mine = [f for f in asm.fits if i == f["inner"] and f.get("mate")] or [f for f in asm.fits if i == f["outer"] and f.get("mate")]
        seat = min((f["mate"][2] for f in mine), default=math.inf)
        allow = asm.p[i].get("endPlay")
        out = []
        for (n, side), ((hard, edge), (soft, _)) in found.items():
            if n > 2 and not any(abs(f["mate"][0].axis @ axes[n]) > 0.9999 for f in mine):
                continue
            d = _say(axes[n], side)
            if i in hard:
                g, by = hard[i]
                slack = 2 * (_accuracy(asm.p[i]) + _accuracy(asm.p[by])) if by else 0.0
                along = not mine or any(abs(f["mate"][0].axis @ axes[n]) > 0.9999 for f in mine)
                if i in soft and soft[i][0] < g - TOUCH and g > slack + TOUCH:
                    out.append(("unmeasured", None, d, f"toward {d} it is " + (f"held by {claims[i]}, as declared" if i in claims else "held only through a hold that is declared or not settled yet")))
                elif g >= seat and along:
                    out.append(("fail", g, d, f"slides {g:.2f} mm toward {d} before {by} stops it, out of a seat {seat:.2f} mm long"))
                elif allow is not None and g > float(allow) + 1e-6:
                    out.append(("fail", g, d, f"slides {g:.2f} mm toward {d} before {by} stops it; {float(allow):g} meant"))
                elif allow is None and g > slack + TOUCH and along:
                    out.append(("unmeasured", g, d, f"slides {g:.2f} mm toward {d} before {by} stops it"))
                else:
                    out.append(("pass", g, d, f"{d}: {by}, {g:.2f} mm away"))
            elif i in soft:
                why = f"held by {claims[i]}, as declared" if i in claims else "held only through a hold that is declared or not settled yet"
                out.append(("unmeasured", None, d, f"toward {d} it is {why}"))
            else:
                thin = [(j, w, need) for (a, j), (g, w, need) in edge.items() if a == i and w < need]
                out.append(("fail", None, d, f"nothing stops it toward {d}" + (
                    f"; {thin[0][0]} catches it by {thin[0][1]:.2f} mm, less than the {thin[0][2]:.2f} its sizes and play can take away" if thin else "")))
        v = next(x for x in ("fail", "unmeasured", "pass") if any(q[0] == x for q in out))
        bad = [q for q in out if q[0] == v]
        g = max((q[1] for q in bad if q[1] is not None), default=None)
        rows.append(_row(i, g, v, "; ".join(q[3] for q in bad), fit="held", part=i, case="worst",
                         limit={"max": float(allow)} if allow is not None else None, toward=[q[2] for q in bad],
                         fix="a shoulder, a retaining ring, a cap or a screw across that way",
                         **({"needs": "`endPlay` (mm) if it is meant to slide" if g is not None else "the hold shown in the shapes, or a measured press"}
                            if v == "unmeasured" else {})))


# ------------------------------------------------------------------ in, room
def _leaves(ids, blocks):
    """The smallest set of `ids` that nothing outside it blocks; blocks[i]: who stands in i's way."""
    best = None
    for i in ids:
        s, todo = {i}, [i]
        while todo:
            for j in blocks[todo.pop()]:
                if j not in s:
                    s.add(j)
                    todo.append(j)
        if len(s) < len(ids) and (best is None or len(s) < len(best)):
            best = s
    return best


def _pairs(asm, ids, axis, side):
    return {i: [j for j in ids if j != i and math.isfinite(asm.meets(i, j, axis)[0 if side > 0 else 1][0])] for i in ids}


def _pinned(asm, i, others):
    """The one axis along which the parts round `i` let it move at all, or None: it sits in or round one of them in a fit."""
    ax = [f["mate"][0].axis for o in others for f in asm.seat(i, o)]
    return ax[0] if ax and all(abs(a @ ax[0]) > 0.9999 for a in ax) else None


def _close(asm, i, others, axis, side):
    """Who `i` passes nearer than their tolerances on its way out, though it is clear as drawn: (part, mm)."""
    out = []
    for j in others:
        if asm.seat(i, j):
            continue                                            # their fit is judged at its limits by its own row
        R = _to_z(axis)[:2]
        (a0, a1), (b0, b1) = ((q.min(0), q.max(0)) for q in (asm.mesh[x].vertices @ R.T for x in (i, j)))
        if (np.maximum(a0, b0) >= np.minimum(a1, b1) + 1.0).any():
            continue
        s = 0.5 * (_accuracy(asm.p[i]) + _accuracy(asm.p[j]))
        n = int(math.ceil(s / asm.h - 1e-9))
        a, b = asm.inner(i, axis), asm.cols(j, axis)
        if any(np.isfinite(_gaps(a.moved((x * n, y * n, 0)), b, side)).any() for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            out.append((j, s))
    return out


def _order(asm, rows, axes, order):
    ways = [(a, s) for a in axes for s in (1, -1)]
    steps = []

    def passed(i, axis, side, others, where):
        d = _say(axis, side)
        near = _close(asm, i, others, axis, side)
        if near:
            rows.append(_row(i, None, "unmeasured", f"goes in along {_say(axis, -side)} as drawn, past " + ", ".join(
                f"{j} nearer than the {s:.2f} mm their sizes may be out" for j, s in near), fit="in", part=i, case="drawn",
                needs=f"a fit between {i} and {near[0][0]}, or more room"))
        else:
            rows.append(_row(i, None, "pass", f"goes in along {_say(axis, -side)}{where}", fit="in", part=i, case="worst", toward=_say(axis, -side)))
        if str(asm.p[i].get("kind") or "").lower() == "screw":
            f = next((f for f in asm.fits if f["inner"] == i and f.get("mate")), None)
            along = f and abs(f["mate"][0].axis @ axis) > 0.9999
            rows.append(_row(f"driver for {i}", None, "pass" if along else "unmeasured",
                             f"clear along {d} for a driver no wider than the head" if along else "its axis is not read", fit="room", part=i, case="drawn" if near else "worst",
                             **({} if along else {"needs": f"a fit that names {i}"})))

    def shut(i, others, why):
        a = _pinned(asm, i, others)
        if a is None:
            rows.append(_row(i, None, "unmeasured", f"no straight way in was found {why}", fit="in", part=i, case="drawn", needs="its way in (`insertFrom`), or a split"))
            return
        by = [sorted(_pairs(asm, [i, *others], a, s)[i]) for s in (1, -1)]
        rows.append(_row(i, None, "fail", f"cannot go in {why}: its fit leaves it only the slide along {_say(a, 1)}, which "
                         f"{by[0][0]} blocks one way and {by[1][0]} the other", fit="in", part=i, case="drawn", fix="split a part, or put it in earlier"))

    if order:
        if sorted(order) != sorted(asm.ids):
            raise ValueError("`assembly` has to name every part once: " + ", ".join(sorted(set(asm.ids) ^ set(order))))
        for n in range(len(order) - 1, 0, -1):
            i, others = order[n], order[:n]
            mine = [f["mate"][0].axis for f in asm.fits if i in (f["inner"], f["outer"]) and f.get("mate")]
            for a, s in sorted(ways, key=lambda w: not any(abs(w[0] @ m) > 0.9999 for m in mine)):
                if not _pairs(asm, [i, *others], a, s)[i]:
                    passed(i, a, s, others, f" after {order[n - 1]}")
                    steps.append([i])
                    break
            else:
                shut(i, others, "after " + ", ".join(order[max(0, n - 3):n]))
        return list(reversed(steps))

    def apart(ids):
        if len(ids) < 2:
            return
        best = None
        for a, s in ways:
            out = _leaves(ids, _pairs(asm, ids, a, s))
            if out and asm.ground in out:                        # the ground stays; the rest leaves the other way
                out, s = set(ids) - out, -s
            if out and (best is None or len(out) < len(best[0])):
                best = (out, a, s)
        if best is None:
            for i in ids:
                if i != asm.ground:
                    shut(i, [j for j in ids if j != i], "with " + ", ".join(j for j in ids if j != i))
            return
        out, a, s = best
        rest = [i for i in ids if i not in out]
        for i in ids:
            if i in out:
                passed(i, a, s, rest, f" with {', '.join(j for j in out if j != i)}" if len(out) > 1 else "")
        steps.append(sorted(out))
        apart(rest)
        apart([i for i in ids if i in out])
    apart(list(asm.ids))
    return list(reversed(steps))


# ------------------------------------------------------------------ moves
def _thinner(mesh, by: float):
    """The solid with every face moved in by `by`: each corner goes where its own faces, moved, meet."""
    V, F, N = np.asarray(mesh.vertices, float), np.asarray(mesh.faces), np.asarray(mesh.face_normals, float)
    ang = np.asarray(mesh.face_angles)
    M, b = np.zeros((len(V), 3, 3)), np.zeros((len(V), 3))
    for k in range(3):
        np.add.at(M, F[:, k], ang[:, k, None, None] * N[:, :, None] * N[:, None, :])
        np.add.at(b, F[:, k], ang[:, k, None] * N)
    # directions no face fixes stay put; a knife edge moves no more than twice `by`
    w, Q = np.linalg.eigh(M)
    c = np.einsum("nji,nj->ni", Q, b)
    d = np.einsum("nij,nj->ni", Q, np.where(w > 0.02 * w[:, 2:], c / np.maximum(w, 1e-12), 0.0))
    L = np.linalg.norm(d, axis=1, keepdims=True)
    out = mesh.copy()
    out.vertices = V - by * d * np.minimum(1.0, 2.0 / np.maximum(L, 1e-12))
    return out


def least_gap(moving, still, axis, at, lo: float, hi: float, need: float = 0.0, reach: float = 5.0, fine: float = 0.05,
              most: int = 3000) -> dict:
    """The least gap (mm, up to `reach`) between solid `moving`, turned `lo` to `hi` degrees about `axis` through `at`, and
    `still` (manifold3d solids). {gap, angle, floor}: a gap found, and what no angle in the range can be under. Halves
    intervals until the floor clears `need` or stands within `fine` of the gap found (within half of it, once that is under
    `need`: what is left to know is whether they touch), or `most` poses are spent."""
    import heapq
    axis, at = np.asarray(axis, float) / np.linalg.norm(axis), np.asarray(at, float)
    far = [np.asarray(k.to_mesh().vert_properties[:, :3], float) - at for k in (moving, still)]
    radius = [np.linalg.norm(p - (p @ axis)[:, None] * axis, axis=1).max() for p in far]
    along = [(float((p @ axis).min()), float((p @ axis).max())) for p in far]
    if max(along[0][0], along[1][0]) - min(along[0][1], along[1][1]) >= reach:
        return {"gap": reach, "angle": lo, "floor": reach, "poses": 0}
    # each only as far as the other can come within `reach` of it: the faces this cuts are further off than any gap that counts
    moving, still = (k ^ _cyl(axis, at, radius[1 - n] + 1.01 * reach, along[1 - n][0] - 1.01 * reach, along[1 - n][1] + 1.01 * reach)
                     for n, k in enumerate((moving, still)))
    if moving.is_empty() or still.is_empty():
        return {"gap": reach, "angle": lo, "floor": reach, "poses": 0}
    R = min(radius[0], radius[1] + reach)                       # beyond the still part's own reach nothing can touch
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    sb = still.bounding_box()
    seen = [0]

    def gap(deg):
        t = math.radians(deg)
        A = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
        k = moving.transform(np.c_[A, at - A @ at])
        mb = k.bounding_box()
        d = max([0.0] + [max(sb[q] - mb[q + 3], mb[q] - sb[q + 3]) for q in range(3)])
        seen[0] += 1
        if d >= reach:
            return reach
        for far in (0.2 * reach, reach):                        # a short look first: it costs a tenth of the long one
            g = float(k.min_gap(still, far))
            if g < far:
                return g
        return reach

    n = max(2, int(math.ceil(math.radians(hi - lo) * R / (2 * reach))) + 1)
    x = np.linspace(lo, hi, n)
    g = [gap(q) for q in x]
    k = int(np.argmin(g))
    best, where = g[k], float(x[k])

    def under(a, b, ga, gb):
        return 0.5 * (ga + gb - R * math.radians(b - a))
    heap = [(under(x[q], x[q + 1], g[q], g[q + 1]), x[q], x[q + 1], g[q], g[q + 1]) for q in range(n - 1)]
    heapq.heapify(heap)
    while heap and seen[0] < most:
        f, a, b, ga, gb = heap[0]
        if best <= 0 or f >= best - fine or (f >= need and need > 0) or 0.5 * best <= f and best < need:
            break
        heapq.heappop(heap)
        m = 0.5 * (a + b)
        gm = gap(m)
        if gm < best:
            best, where = gm, float(m)
        heapq.heappush(heap, (under(a, m, ga, gm), a, m, ga, gm))
        heapq.heappush(heap, (under(m, b, gm, gb), m, b, gm, gb))
    floor = max(0.0, min(best, heap[0][0])) if heap else best
    return {"gap": best, "angle": where, "floor": floor, "poses": seen[0]}


def _first(a, b, axis, at, end: float, fine: float = 0.1) -> float:
    """How far `a` turns from the drawn pose toward `end` (degrees) before it meets `b`, to `fine`: halve down to where a contact
    starts, then ask whether there is an earlier one."""
    for _ in range(20):
        g = least_gap(a, b, axis, at, min(0.0, end), max(0.0, end), 0.0, reach=1.0)
        if g["gap"] > 0:
            return end
        free, met = 0.0, g["angle"]
        while abs(met - free) > fine:
            mid = 0.5 * (free + met)
            if float(_turned(a, axis, at, mid).min_gap(b, 0.1)) > 0:
                free = mid
            else:
                met = mid
        if free == 0.0:
            return 0.0
        end = free
    return end


def _turned(solid, axis, at, deg):
    t = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    A = np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
    return solid.transform(np.c_[A, at - A @ at])


def _where(a, b):
    """The middle of what two solids share, or of where they come nearest."""
    import trimesh
    k = a ^ b
    if not k.is_empty():
        bb = k.bounding_box()
        return [round(0.5 * (bb[q] + bb[q + 3]), 1) for q in range(3)]
    ms = [trimesh.Trimesh(np.asarray(q.to_mesh().vert_properties[:, :3], float), q.to_mesh().tri_verts, process=False) for q in (a, b)]
    P, _ = trimesh.sample.sample_surface(ms[0], 3000, seed=0)
    P = np.vstack([P, ms[0].vertices[:: max(1, len(ms[0].vertices) // 3000)]])
    from scipy.spatial import cKDTree
    S, _ = trimesh.sample.sample_surface(ms[1], 20000, seed=0)
    return [round(float(x), 1) for x in P[int(np.argmin(cKDTree(S).query(P)[0]))]]


def _moves(asm, rows, moves):
    from .motion import _vec
    thin = {}

    def shaved(i):
        if i not in thin:
            thin[i] = _solid(_thinner(asm.mesh[i], SHAVE), i)
        return thin[i]
    for mv in moves:
        axis = _vec(mv["about"]) if isinstance(mv["about"], str) else np.asarray(mv["about"], float)
        axis, at = axis / np.linalg.norm(axis), np.asarray(mv.get("at", [0, 0, 0]), float)
        lo, hi = map(float, mv["range"])
        go = [mv["part"], *(mv.get("with") or [])]
        for q in go:
            if q not in asm.p:
                raise ValueError(f"moves: there is no part {q!r}")
        # the joint's own slop: its play tilts the arm over the length it is held on
        slop = lambda r: max((0.5 * f["band"][1] + f["band"][1] * r / max(f["mate"][2], 1e-6) for f in asm.fits
                              if f.get("mate") and "band" in f and f["band"][1] > 0 and (f["inner"] in go) != (f["outer"] in go)
                              and abs(f["mate"][0].axis @ axis) > 0.9999), default=0.0)
        for i in go:
            r = float(np.linalg.norm(np.cross(asm.mesh[i].vertices - at, axis), axis=1).max())
            worst = None
            for j in asm.ids:
                if j in go:
                    continue
                need = _accuracy(asm.p[i]) + _accuracy(asm.p[j]) + slop(r)
                a, b, rest = asm.solid[i], asm.solid[j], None
                near = asm.near(i, j, TOUCH) and float(a.min_gap(b, 2 * TOUCH)) <= TOUCH
                if near:                                        # they touch where they turn
                    a, b = shaved(i), shaved(j)
                    rest = float(a.min_gap(b, 4 * SHAVE))
                    if rest <= 0:
                        got = {"v": "unmeasured", "gap": 0.0, "angle": 0.0, "why": f"stands in {j} as drawn, so its turn against it cannot be read",
                               "needs": f"{i} and {j} drawn clear of each other"}
                    else:
                        got = _joint(a, b, axis, at, lo, hi, rest, j)
                else:
                    g = least_gap(a, b, axis, at, lo, hi, need, reach=max(5.0, 2 * need))
                    v = "fail" if g["gap"] <= 0 else "warn" if g["gap"] < need and g["floor"] > 0 else "pass" if g["floor"] >= min(need, g["gap"] - 0.05) - 1e-9 else "unmeasured"
                    how = "touches" if g["gap"] <= 0 else f"comes within {g['gap']:.2f} mm of" if g["gap"] < max(5.0, 2 * need) else "stays 5 mm or more from"
                    got = {**g, "v": v, "why": f"{how} {j} at {g['angle']:.1f} degrees; {need:.2f} mm can be lost to their sizes"
                           + (" and the joint's play" if slop(r) else "") + ("" if v != "unmeasured" else f"; no angle is proved under {g['floor']:.2f} mm")}
                got.update(by=j, need=need)
                rank = ("pass", "warn", "unmeasured", "fail").index(got["v"])
                if worst is None or (rank, -got["gap"]) > (worst[0], -worst[1]["gap"]):
                    worst = (rank, got)
            if worst is None:
                continue
            g = worst[1]
            if g["v"] == "fail" and g["gap"] <= 0 and lo <= 0 <= hi and "ring" not in g:
                to = [_first(asm.solid[i], asm.solid[g["by"]], axis, at, e) if e else 0.0 for e in (lo, hi)]
                g["why"] += f"; clear of it from {to[0]:.1f} to {to[1]:.1f}"
            where = _where(_turned(asm.solid[i], axis, at, g["angle"]), asm.solid[g["by"]]) if g["v"] in ("warn", "fail") else None
            rows.append(_row(f"{i} turned {lo:g} to {hi:g} degrees", float(g["gap"]), g["v"], g["why"], limit={"min": round(g["need"], 3)}, at=where,
                             fit="seats", part=i, case="worst", by=g["by"], angle=round(float(g["angle"]), 2), move=mv["part"],
                             fix=f"cut {i} or {g['by']} back there, or stop the joint sooner", **({"needs": g["needs"]} if "needs" in g else {})))


def _joint(a, b, axis, at, lo, hi, rest, j) -> dict:
    """Two parts that touch in the drawn pose, both SHAVE thinner. Near the axis the gap stays what it is, so the search
    has to step finely there, and can, for nothing there goes fast: the moving part is read in rings, each twice the last."""
    import manifold3d as m3
    p = np.asarray(a.to_mesh().vert_properties[:, :3], float) - at
    t = p @ axis
    r = float(np.linalg.norm(p - t[:, None] * axis, axis=1).max())
    allow = max(rest - TOUCH, 0.25 * rest)                      # facets of two round faces slide past each other by under TOUCH
    out, r0, r1, spent = None, 0.0, min(4.0, r), 0
    while r0 < r:
        ring = a ^ (_cyl(axis, at, r1, t.min() - 1, t.max() + 1) - (_cyl(axis, at, r0, t.min() - 2, t.max() + 2) if r0 else m3.Manifold()))
        if not ring.is_empty():
            g = least_gap(ring, b, axis, at, lo, hi, allow, reach=max(2.0, 4 * rest))
            spent += g["poses"]
            v = "fail" if g["gap"] < allow - 1e-9 else "pass" if g["floor"] >= allow - 1e-9 or g["gap"] - g["floor"] <= 0.05 else "unmeasured"
            if out is None or ("pass", "unmeasured", "fail").index(v) > ("pass", "unmeasured", "fail").index(out["v"]) or (v == out["v"] and g["gap"] < out["gap"]):
                out = {**g, "v": v}
        r0, r1 = r1, min(2 * r1, r) if r1 < r else math.inf
        if r0 >= r:
            break
    gap = max(0.0, out["gap"] - rest)
    say = {"pass": f"turns on {j}, touching it no deeper at any angle than as drawn",
           "fail": f"runs into {j}, which it turns on, at {out['angle']:.1f} degrees",
           "unmeasured": f"turns on {j}; {spent} poses did not settle whether it touches more than as drawn"}
    return {**out, "gap": gap, "why": say[out["v"]], "ring": True}


# ------------------------------------------------------------------ the whole
def _block(asm, rows) -> dict:
    """docs/FIT.md's `fit` block."""
    order = ("fail", "undecided", "marginal", "pass")

    def answer(r):                                              # a pass read only as drawn is not one
        return {"unmeasured": "undecided", "warn": "marginal"}.get(r["verdict"], r["verdict"] if r["verdict"] != "pass" or r["case"] == "worst" else "undecided")
    parts, needs = {}, []
    for i in asm.ids:
        parts[i] = {}
        for q in ("in", "seats", "held", "linesUp", "room", "closes"):
            mine = [r for r in rows if r["fit"] == q and r["part"] == i]
            v = [answer(r) for r in mine]
            parts[i][q] = next((x for x in order if x in v), "n/a")
            needs += [f"{i}: {q}: {r['needs']}" for r in mine if r["verdict"] == "unmeasured" and r.get("needs")]
    every = [v for p in parts.values() for v in p.values()]
    return {"verdict": next((x for x in order if x in every), "undecided"), "parts": parts, "needs": needs}


def grade(product: dict, base_dir: str | None = None, h: float | None = None, ask=None) -> dict:
    """{"fit": the block of docs/FIT.md, "rows": one per part and question, "order": what is put to the rest at each step; what goes in as
    one is put together first}. `ask`, here or in the product, picks from linesUp (always read: the others lean on it), seats,
    held, in and moves: a file without its screws has no answer to what holds it."""
    ask = ask or product.get("ask") or ("linesUp", "seats", "held", "in", "moves")
    asm = _Assembly(product, base_dir, h)
    asm.fits = [dict(f) for f in product.get("fits") or []]
    rows = []
    _fits(asm, rows)
    axes = _axes(asm)
    if "seats" in ask:
        _seats(asm, rows)
    if "held" in ask:
        _held(asm, rows, axes)
    order = _order(asm, rows, axes, product.get("assembly")) if "in" in ask else None
    if "moves" in ask:
        _moves(asm, rows, product.get("moves") or [])
    return {"name": product.get("name"), "ground": asm.ground, "fit": _block(asm, rows), "order": order, "rows": rows}


def _evals() -> int:
    from .evals.fits import openbvm, so101
    bad = 0
    for m in (openbvm, so101):
        for n, make in m.GOOD.items():
            fails = [f"{q['part']}: {q['why']}" for q in grade(make())["rows"] if q["verdict"] == "fail"]
            bad += len(fails)
            print(f"{'FALSE ALARM' if fails else 'good':10} {n} {'; '.join(fails)}", flush=True)
        for n, f in m.FAULTS.items():
            got = grade(f.make())["fit"]["parts"][f.part][f.question]
            bad += got != "fail"
            print(f"{'caught' if got == 'fail' else got:10} {f.question:8} {n}", flush=True)
    return min(bad, 1)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m loadpath.mechfit", description="Does a mechanism go together, stay together and move")
    ap.add_argument("product", help="its file, or `evals`: the real mechanisms of evals/fits, sound and with one fault each (about 5 minutes)")
    ap.add_argument("--json", action="store_true", help="the whole report")
    a = ap.parse_args(argv)
    if a.product == "evals":
        return _evals()
    with open(a.product) as fh:
        r = grade(json.load(fh), os.path.dirname(os.path.abspath(a.product)))
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        for q in r["rows"]:
            print(f"{q['verdict']:10} {q['fit']:8} {q['subject']}: {q['why']}")
        print(f"{r['fit']['verdict']}" + (f"; goes together as {', '.join(' + '.join(s) for s in r['order'])}" if r["order"] else ""))
    return 0 if r["fit"]["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
