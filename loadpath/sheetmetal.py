"""Design a bent sheet metal part from its mounts and loads: gauge, folds, stiffening lips and beads, the flat pattern.

`design(spec)` returns the lightest part it finds that holds the loads and that a shop can cut and bend; `evaluate`
judges one given layout with the same checks, which is how a conventional design is compared. docs/SHEETMETAL.md has
the spec, an example and results.

How a part is described. Flat panels joined by bends, drawn on the flat blank; folding is a map from the blank to space,
so the flat pattern, the solid and the strength mesh are one geometry. Which way the panels run follows from the mounts:
  plate  every hole in one plane: one panel
  fold   two planes: the two panels meet in one bend
  web    two planes: a third panel square to both, its edge along the load, with the mounts on flanges folded off it
Lips are folded up along free edges and beads pressed into the flats where the search finds they pay.

What decides, and against what it was checked:
- Strength, deflection and buckling: thin-shell elements (shell.py, checked against closed forms). At the inside of a
  bend the bending stress is raised by the curved-bar factor (Winkler), which flat facets do not see.
- Screws clamp the sheet rigidly under their washers, and a body on several screws holds them rigidly together. With
  "backed" the support is a hard flat face behind the whole panel, which the sheet can press on and lift off; without
  it the sheet hangs on its screws alone. Buckling is read without the face, and no sheet rests on a carried body.
- Flat length of a bend: bend allowance (K factor, ALLOWANCE) unless the shop's own K is given.
- Bend radius and least flange: a shop's own tooling chart by gauge (STOCK), and dfm_process's cracking table.
- Bead height: the sheet stretches by phi/sin(phi) over a bead whose flanks reach the angle phi. A sheet stretched one
  way necks when its true strain reaches the hardening exponent n (Considere), and n follows from yield and ultimate.
  Practice stays a third below the necking strain (FORMING). Metal thins in proportion, and the mesh uses it thinned.
- The whole: a full solid model (118k and 170k unknowns, quadratic tetrahedra) of a folded motor bracket, bare and with
  lips, moves within 2% of the shells; the shells read the peak stress beside a washer 4 to 28% higher than it does.
Not modelled: springback, the strength cold work adds in a bend, fatigue, beads' effect on flatness."""
from __future__ import annotations

import functools
import math

import numpy as np

__all__ = ["design", "evaluate", "Blank", "METALS", "STOCK", "SOURCES"]

SOURCES = {
    "protocase": {"title": "Protocase: bend radii and minimum bend sizes by material",
                  "url": "https://www.protocase.com/resources/bend-radii/", "accessed": "2026-12-31"},
    "allowance": {"title": "The Fabricator: bend deduction charts (allowance = (0.017453 R + 0.0078 t) per degree)",
                  "url": "https://www.thefabricator.com/article/bending/bend-deduction-charts", "accessed": "2026-12-31"},
    "relief": {"title": "SendCutSend: guide to designing bend reliefs (depth t + R + 0.5 mm, width at least t/2)",
               "url": "https://sendcutsend.com/blog/guide-to-designing-bend-reliefs", "accessed": "2026-12-31"},
    "forming": {"title": "MetalForming, July 2019 (Schaeffler): necking at 30% strain, work held to 20%",
                "url": "https://metalformingmagazine.com/public/images/2019/07/digital/files/basic-html/page38.html",
                "accessed": "2026-12-31"},
    "5052": {"title": "Austral Wright: aluminium alloy 5052 (H32 minimum yield 160, tensile 215 MPa); typical "
                      "193/228 MPa and 2.68 g/cm3 Protolabs datasheet; modulus 69.3 GPa Wikipedia",
             "url": "https://www.australwright.com.au/technical-data/advice/aluminium/aluminium-alloy-5052/",
             "accessed": "2026-12-31"},
    "crs": {"title": "ASTM A1008 CS type B: typical yield 140 to 275 MPa, none guaranteed, so the low end is used; "
                     "a cutter's stock reads 310/372 MPa (oshcut.com), used for its hardening only",
            "url": "https://www.gneesteel.com/news/industry-news/268.html", "accessed": "2026-12-31"},
}

# E, nu, yield (MPa, the least to expect), density g/cm3, and a yield/ultimate pair off one sheet for the hardening
METALS = {
    "5052-h32": {"E": 69300.0, "nu": 0.33, "yield": 160.0, "density": 2.68, "pair": (193.0, 228.0), "source": "5052"},
    "crs": {"E": 200000.0, "nu": 0.29, "yield": 140.0, "density": 7.85, "pair": (310.0, 372.0), "source": "crs"},
}
_NAMES = {"5052": "5052-h32", "a1008": "crs", "mild steel": "crs", "cold rolled steel": "crs", "dc01": "crs"}

# thickness mm -> (least flange to the outside mould line, inside radius), protocase, inches as printed: of the radii on
# offer at the shortest flange, the largest, so long as it clears dfm_process.BEND_RADIUS (3.26 mm needs a longer flange).
STOCK = {m: {t: (round(a * 25.4, 2), round(r * 25.4, 3)) for t, (a, r) in rows.items()} for m, rows in {
    "5052-h32": {0.81: (.2, .04), 1.02: (.2, .045), 1.30: (.2, .045), 1.63: (.235, .04), 2.06: (.3, .062),
                 2.31: (.375, .062), 2.59: (.5, .07), 3.26: (1.04, .375), 4.78: (.75, .26)},
    "crs": {0.76: (.2, .05), 0.91: (.2, .05), 1.22: (.2, .045), 1.52: (.2, .045), 1.91: (.275, .062),
            2.29: (.375, .06), 2.67: (.5, .085), 3.05: (.46, .11)}}.items()}

ALLOWANCE = 0.0078 / 0.017453                                      # K: where in the thickness the length is kept
HOPE = 0.5                                                         # see _stiffen
FORMING = 20.0 / 30.0                                              # share of the necking strain practice works to


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def hardening(E, low, high):
    """Exponent n of stress = K strain^n through yield (0.2% offset) and ultimate (necking at strain n)."""
    from scipy.optimize import brentq
    s = low / E + 0.002
    return brentq(lambda n: n * math.log(n / math.e / s) - math.log(high / low), 1.5 * s * math.e, 0.9)


def bead_angle(metal):
    """Flank angle at which a bead has stretched the sheet as far as practice allows."""
    from scipy.optimize import brentq
    m = METALS[metal]
    e = math.exp(FORMING * hardening(m["E"], *m["pair"]))
    return brentq(lambda p: p / math.sin(p) - e, 1e-3, 1.5)


def inside_bend(R, t):
    """Curved-bar factor: stress at the inside of a bend over the flat sheet's 6M/t^2."""
    rn = t / math.log((R + t) / R)
    return (rn - R) / ((R + t / 2 - rn) * R) * t / 6


class Panel:
    """One flat. `V`: corners on the blank. A point o + x a + y b on the blank is O + x A + y B in space."""

    def __init__(self, name, V, o, a, b, O, A, B, N, lip=False):
        self.name, self.V, self.lip = name, np.asarray(V, float), lip
        self.o, self.a, self.b = (np.asarray(v, float) for v in (o, a, b))
        self.O, self.A, self.B, self.N = (np.asarray(v, float) for v in (O, A, B, N))
        self.beads, self.opens, self.poly, self.path = [], [], None, None

    def to3(self, p, z=0.0):
        d = np.asarray(p, float) - self.o
        return self.O + np.multiply.outer(d @ self.a, self.A) + np.multiply.outer(d @ self.b, self.B) \
            + np.multiply.outer(np.broadcast_to(z, d.shape[:-1]), self.N)

    def to2(self, X):
        d = np.asarray(X, float) - self.O
        return self.o + np.multiply.outer(d @ self.A, self.a) + np.multiply.outer(d @ self.B, self.b)

    def edge(self, i):
        return self.V[i], self.V[(i + 1) % len(self.V)]


class Bend:
    """`child` folded off edge `i` of `parent` by `angle` towards `side` (+1: the parent's normal)."""

    def __init__(self, parent, i, child, angle, side):
        self.parent, self.i, self.child, self.angle, self.side = parent, i, child, angle, side
        self.back = [0.0, 0.0]


class Blank:
    """A bent part: panels, bends, holes and beads."""

    def __init__(self, t, R, K=ALLOWANCE):
        self.t, self.R, self.K = float(t), float(R), float(K)
        self.panels, self.bends, self.holes, self.round = [], [], [], 0.0

    def root(self, name, P3, N):
        """First panel from its corners in space."""
        P3 = np.asarray(P3, float)
        A = _unit(P3[1] - P3[0])
        N = _unit(N)
        B = np.cross(N, A)
        p = Panel(name, np.column_stack([(P3 - P3[0]) @ A, (P3 - P3[0]) @ B]), (0, 0), (1, 0), (0, 1), P3[0], A, B, N)
        self.panels.append(p)
        return p

    def allowance(self, angle):
        return angle * (self.R + self.K * self.t)

    def fold(self, parent, i, angle, side, shape, name, lip=False):
        """Hang a panel on an edge. `shape`: its corners as (along the edge, away from the bend), base first."""
        p, q = parent.edge(i)
        L = np.linalg.norm(q - p)
        s = (q - p) / L
        m = np.array([s[1], -s[0]])
        if (parent.V.mean(0) - p) @ m > 0:
            m = -m
        turn3 = lambda v: (v @ parent.a) * parent.A + (v @ parent.b) * parent.B  # noqa: E731
        S, M, N, r = turn3(s), turn3(m), parent.N, self.R + self.t / 2
        c, h = math.cos(angle), math.sin(angle)
        o = p + self.allowance(angle) * m
        shape = np.asarray(shape, float)
        child = Panel(name, o + shape[:, :1] * s + shape[:, 1:] * m, o, s, m,
                      parent.to3(p) + r * h * M + side * r * (1 - c) * N, S, c * M + side * h * N,
                      c * N - side * h * M, lip)
        self.panels.append(child)
        b = Bend(parent, i, child, angle, side)
        b.p, b.s, b.m, b.L, b.S, b.M = p, s, m, L, S, M
        self.bends.append(b)
        return child

    def relief(self):
        """(depth past the end of the bend's curve, width) of the cut that lets a bend stop short."""
        t = self.t
        depth = t + self.R + 0.5 - self.allowance(math.pi / 2) / 2
        return max(depth, 0.5 * t, 1.016, t)

    def lip(self, parent, i, height, side):
        """Stiffening lip along edge i, mitred where the panel it stands on folds the same way."""
        p, q = parent.edge(i)
        L = float(np.linalg.norm(q - p))
        child = self.fold(parent, i, math.pi / 2, side, [(0, 0), (L, 0), (L, height), (0, height)],
                          f"{parent.name}{i}", True)
        gap, V = max(self.t, 1.016), child.V
        for b in self.bends[:-1]:
            if parent not in (b.parent, b.child) or b.parent.lip or b.child.lip:
                continue
            other = b.child if b.parent is parent else b.parent
            into = {id(b.parent): -b.M, id(b.child): b.child.B}    # each flat's own direction away from the bend
            dp, dq = into[id(parent)], into[id(other)]
            if dq @ parent.N * side <= 1e-9:
                continue
            corner = b.parent.to3(b.p) + (self.R + self.t / 2) * math.tan(b.angle / 2) * b.M
            n = _unit(dp - dq)
            V = _clip(V, (child.to3(V) - corner) @ n - gap / 2)
        child.V = V
        return child

    def finish(self, corner):
        """Cut the reliefs, round the free corners by up to `corner`, and check that the blank does not overlap itself."""
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        on = {(id(b.parent), b.i): b for b in self.bends}
        base = {id(b.child): b for b in self.bends if not b.child.lip}
        c = self.relief()

        def meets(panel, v, k):
            """Bend on the other edge at corner v of a panel, seen from edge k."""
            n = len(panel.V)
            j = (v - 1) % n if k == v else v
            hit = on.get((id(panel), j))
            if hit is None and id(panel) in base and j == 0:
                hit = base[id(panel)]
            return hit

        def sine(panel, v):
            n = len(panel.V)
            a, b = _unit(panel.V[(v + 1) % n] - panel.V[v]), _unit(panel.V[v - 1] - panel.V[v])
            return max(abs(_cross(a, b)), 0.2)

        for b in self.bends:
            n = len(b.parent.V)
            for e in (0, 1):
                vp = (b.i + e) % n
                hits = [sine(b.parent, vp)] if meets(b.parent, vp, b.i) else []
                if not b.child.lip and meets(b.child, e, 0):
                    hits.append(sine(b.child, e))
                b.back[e] = max((c / s for s in hits), default=0.0)
            if b.child.lip:                                        # a mitre may already have cut into the base
                along = (b.child.V - b.child.o) @ b.child.a
                foot = along[np.abs((b.child.V - b.child.o) @ b.child.b) < 1e-9]
                if len(foot) < 2:
                    raise ValueError(f"lip {b.child.name} is mitred away")
                b.back = [max(b.back[0], foot.min()), max(b.back[1], b.L - foot.max())]
            if b.L - sum(b.back) < max(2 * self.t, 3.2):
                raise ValueError(f"no length left for the bend at {b.child.name}")
        for panel in self.panels:
            poly = Polygon(panel.V)
            mine = [(b, b.i) for b in self.bends if b.parent is panel] + \
                ([(base[id(panel)], 0)] if id(panel) in base else [])
            for b, k in mine:
                n = len(panel.V)
                for e in (0, 1):
                    if b.back[e] <= 0:
                        continue
                    v = (k + e) % n
                    far = panel.V[(v + 1) % n if k != v else (v - 1) % n]
                    near = panel.V[(k + 1) % n if k == v else k]
                    other = meets(panel, v, k)
                    if other is None:
                        reach = c / sine(panel, v)
                    else:
                        end = 0 if np.allclose(_ends(other, panel)[0], panel.V[v]) else 1
                        reach = other.back[end]
                    x, d1, d2 = panel.V[v], _unit(near - panel.V[v]), _unit(far - panel.V[v])
                    u, w = b.back[e] * d1, reach * d2
                    out = 1e-3 * (_unit(-d1 - d2))
                    # square out the corner two bends share; where the other edge is free, a chamfer does
                    inner = [x + u + w] if other is not None else []
                    poly = poly.difference(Polygon([x + 5 * out, x + u - 1e-3 * d2, *inner, x + w - 1e-3 * d1]))
            if panel.lip:
                b = next(b for b in self.bends if b.child is panel)
                far = 1e4
                poly = poly.intersection(Polygon([b.child.o + x * b.s + y * b.m for x, y in
                                                  ((b.back[0], -1), (b.L - b.back[1], -1), (b.L - b.back[1], far),
                                                   (b.back[0], far))]))
            if poly.geom_type != "Polygon" or poly.is_empty:
                raise ValueError(f"the reliefs cut panel {panel.name} apart")
            panel.raw = poly
        for b in self.bends:
            o, w = b.p, self.allowance(b.angle)
            b.quad = np.array([o + b.back[0] * b.s, o + (b.L - b.back[1]) * b.s, o + (b.L - b.back[1]) * b.s + w * b.m,
                               o + b.back[0] * b.s + w * b.m])
        for panel in self.panels:
            lines = [b.quad[:2] for b in self.bends if b.parent is panel] + \
                [b.quad[2:] for b in self.bends if b.child is panel]
            V = _tidy(np.array(panel.raw.exterior.coords)[:-1])
            panel.path = _rounded(V, lines, corner, 0.5 * c)
            panel.poly = Polygon(_trace(panel.path))
        parts = [p.poly for p in self.panels] + [Polygon(b.quad) for b in self.bends]
        whole = unary_union([p.buffer(1e-6) for p in parts])
        if sum(p.area for p in parts) - whole.area > 1e-3 * whole.area:
            raise ValueError("the flat pattern overlaps itself")
        if whole.geom_type != "Polygon":
            raise ValueError("the flat pattern is in pieces")
        return self

    def open(self, panel, frame):
        """Cut away the middle of a flat, leaving `frame` of sheet along its edges and bends and round its washers."""
        from shapely.geometry import Polygon
        inner = Polygon(panel.V).buffer(-frame, join_style="mitre", mitre_limit=20)    # not following the reliefs
        for h in self.holes:
            if h["panel"] is panel:
                r = (max(h.get("pad", 0), h["d"]) / 2 + frame) / math.cos(math.pi / 8)
                a = (np.arange(8) + 0.5) * math.pi / 4
                inner = inner.difference(Polygon(h["at"] + r * np.column_stack([np.cos(a), np.sin(a)])))
        # what a cut `frame` wide cannot get round in is not worth the cutting
        inner = inner.buffer(-frame / 2, join_style="mitre").buffer(frame / 2, join_style="mitre")
        for g in getattr(inner, "geoms", [inner]):
            if g.is_empty or g.interiors:
                continue
            path = _rounded(_tidy(np.array(g.exterior.coords)[:-1]), [], frame, frame)
            panel.opens.append(path)
            panel.poly = panel.poly.difference(Polygon(_trace(path)))
        if not panel.opens:
            raise ValueError(f"no room to open panel {panel.name}")
        panel.frame = frame

    # -- what comes out

    @property
    def area(self):
        """Area of metal on the blank (beads are pressed, not cut, so they weigh nothing)."""
        from shapely.geometry import Polygon
        return sum(p.poly.area for p in self.panels) + sum(Polygon(b.quad).area for b in self.bends) \
            - sum(math.pi * h["d"] ** 2 / 4 for h in self.holes)

    def outline(self):
        """The blank's outer edge as one closed path of (point, bulge)."""
        segs = {}
        for p in self.panels:
            for (q, k), (r, _) in zip(p.path, p.path[1:] + p.path[:1]):
                segs[(_key(q), _key(r))] = (q, r, k)
        for b in self.bends:
            q = b.quad if _area(b.quad) > 0 else b.quad[::-1]
            for x, y in zip(q, np.roll(q, -1, 0)):
                segs[(_key(x), _key(y))] = (x, y, 0.0)
        for k in [k for k in segs if k[::-1] in segs]:             # an edge two pieces share is not cut
            segs.pop(k)
        start = {k[0]: v for k, v in segs.items()}
        if len(start) != len(segs):
            raise ValueError("the blank's outline touches itself")
        first = next(iter(start))
        at, path = first, []
        while start:
            q, r, k = start.pop(at)
            path.append((q, k))
            at = _key(r)
            if at == first:
                break
        if start:
            raise ValueError("the blank has more than one outline")
        P = np.array([q for q, _ in path])
        keep = []
        for i, (q, k) in enumerate(path):
            u, v = P[i] - P[i - 1], P[(i + 1) % len(P)] - P[i]
            straight = k == 0 and path[i - 1][1] == 0 and abs(_cross(u, v)) < 1e-6 * np.linalg.norm(u) * np.linalg.norm(v)
            if not straight:
                keep.append((q, k))
        return keep

    def dxf(self, path):
        """Flat pattern: layer CUT (closed outline, openings, holes), BEND_UP and BEND_DOWN (centre lines), FORM (bead
        outlines), NOTE."""
        import ezdxf
        doc = ezdxf.new("R2010", setup=True)
        doc.units = ezdxf.units.MM
        for name, color, line in (("CUT", 7, "CONTINUOUS"), ("BEND_UP", 5, "CENTER"), ("BEND_DOWN", 1, "DASHED"),
                                  ("FORM", 3, "PHANTOM"), ("NOTE", 8, "CONTINUOUS")):
            doc.layers.add(name, color=color, linetype=line)
        msp = doc.modelspace()
        msp.add_lwpolyline([(*q, k) for q, k in self.outline()], format="xyb", close=True, dxfattribs={"layer": "CUT"})
        for cut in (q for p in self.panels for q in p.opens):
            msp.add_lwpolyline([(*q, k) for q, k in cut], format="xyb", close=True, dxfattribs={"layer": "CUT"})
        for h in self.holes:
            msp.add_circle(h["at"], h["d"] / 2, {"layer": "CUT"})
        for b in self.bends:
            up = b.side * self._flip(b.parent) > 0
            p, q = 0.5 * (b.quad[0] + b.quad[3]), 0.5 * (b.quad[1] + b.quad[2])
            msp.add_line(p, q, {"layer": "BEND_UP" if up else "BEND_DOWN"})
            d = q - p if (q - p) @ (1, 1e-3) > 0 else p - q
            msp.add_text(f"{'UP' if up else 'DOWN'} {math.degrees(b.angle):.4g}%%d R{self.R:.3g}",
                         height=2.5, rotation=math.degrees(math.atan2(d[1], d[0])),
                         dxfattribs={"layer": "NOTE"}).set_placement(0.5 * (p + q) + 0.6 * _unit((-d[1], d[0])))
        for panel in self.panels:
            for d in panel.beads:
                r, u = d["w"] / 2, _unit(d["q"] - d["p"])
                n = np.array([-u[1], u[0]])
                msp.add_lwpolyline([(*(d["p"] - r * n), 0), (*(d["q"] - r * n), 1), (*(d["q"] + r * n), 0),
                                    (*(d["p"] + r * n), 1)], format="xyb", close=True, dxfattribs={"layer": "FORM"})
        doc.saveas(str(path))

    def _flip(self, panel):
        """+1 where the panel's normal points at whoever reads the blank (counter-clockwise a, b, normal)."""
        return np.sign(_cross(panel.a, panel.b) * (np.cross(panel.A, panel.B) @ panel.N))

    def solid(self):
        """The folded part as an exact OpenCascade solid."""
        from OCP.BOPAlgo import BOPAlgo_GlueShift
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
        from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
        from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
        try:
            from OCP.TopTools import TopTools_ListOfShape as Shapes
        except ImportError:                                        # cadquery-ocp 8
            from OCP.OCP.collections import List_TopoDS_Shape as Shapes
        t, parts, cuts, forms = self.t, [], [], []
        for p in self.panels:
            f = _occ_face([(p.to3(q, -t / 2), k) for q, k in p.path],
                          [None if m is None else p.to3(m, -t / 2) for m in _mids(p.path)])
            parts.append(BRepPrimAPI_MakePrism(f, gp_Vec(*(t * p.N))).Shape())
            for path in p.opens:
                f = _occ_face([(p.to3(q, -t), k) for q, k in path],
                              [None if m is None else p.to3(m, -t) for m in _mids(path)])
                cuts.append(BRepPrimAPI_MakePrism(f, gp_Vec(*(2 * t * p.N))).Shape())
            for d in p.beads:
                cut, form = _occ_bead(p, d, t)
                cuts.append(cut)
                forms += form                                 # goes in once its seat is cut
        for b in self.bends:
            P, N = b.parent, b.parent.N
            e = [P.to3(b.quad[i], z) for i, z in ((0, -t / 2), (1, -t / 2), (1, t / 2), (0, t / 2))]
            f = _occ_face([(q, 0.0) for q in e], [None] * 4)
            axis = b.S if np.cross(b.S, -b.side * N) @ b.M > 0 else -b.S
            c = P.to3(b.quad[0]) + b.side * (self.R + t / 2) * N
            parts.append(BRepPrimAPI_MakeRevol(f, gp_Ax1(gp_Pnt(*c), gp_Dir(*axis)), b.angle).Shape())
        for h in self.holes:
            p = h["panel"]
            cuts.append(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*p.to3(h["at"], -t)), gp_Dir(*p.N)), h["d"] / 2, 2 * t).Shape())

        def run(op, a, b, touching=False):
            la, lb = Shapes(), Shapes()
            for x in a:
                la.Append(x)
            for x in b:
                lb.Append(x)
            op.SetArguments(la)
            op.SetTools(lb)
            if touching:                                           # nothing overlaps, so no crossings to look for
                op.SetGlue(BOPAlgo_GlueShift)
            op.Build()
            if not op.IsDone():
                raise ValueError("the solid could not be joined")
            return op.Shape()
        shape = run(BRepAlgoAPI_Fuse(), parts[:1], parts[1:]) if len(parts) > 1 else parts[0]
        if cuts:
            shape = run(BRepAlgoAPI_Cut(), [shape], cuts)
        if forms:
            shape = run(BRepAlgoAPI_Fuse(), [shape], forms, True)
        u = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
        u.Build()
        return _one_solid(u.Shape())

    def volume(self):
        """Closed form for the solid as drawn, to check it by (a bead is drawn at full thickness, unthinned)."""
        t = self.t
        v = t * sum(p.poly.area for p in self.panels)
        for d in (d for p in self.panels for d in p.beads):
            a, r, Rc, W, L = d["angle"], d["r"], d["Rc"], d["w"] / 2, np.linalg.norm(d["q"] - d["p"])
            v += 2 * L * t * ((r + Rc) * a - W) - math.pi * W * W * t
            v += 2 * math.pi * (W * r * t * a + (Rc ** 2 - r ** 2) * t * (1 - math.cos(a)))
        for b in self.bends:
            v += b.angle * (self.R + self.t / 2) * self.t * np.linalg.norm(b.quad[1] - b.quad[0])
        return v - self.t * sum(math.pi * h["d"] ** 2 / 4 for h in self.holes)

    # -- the strength mesh

    def mesh(self, h, pads):
        """Nodes in space, facets, thickness and bend (index or -1) per facet, and the rim nodes of each pad.
        pads: [(panel, centre on the blank, radius)] left out of the mesh, their rims held by the screw."""
        rims = [(p, np.asarray(c, float), r, 16) for p, c, r in pads]
        rims += [(k["panel"], np.asarray(k["at"], float), k["d"] / 2, 12) for k in self.holes if not k.get("pad")]
        bends = {}                                                 # positions along each bend, shared by its two flats
        for b in self.bends:
            fs = [self._size(p, h, rims) for p in (b.parent, b.child)]
            q = b.quad
            f = lambda x, fs=fs, q=q: np.minimum(fs[0](q[0] + np.multiply.outer(x, q[1] - q[0])),   # noqa: E731
                                                 fs[1](q[3] + np.multiply.outer(x, q[2] - q[3])))
            bends[id(b)] = _divide(f, float(np.linalg.norm(q[1] - q[0])))
        X, F, T, tag, held = [], [], [], [], [None] * len(rims)
        count = 0
        place = {}
        for p in self.panels:
            fixed = []
            for b in self.bends:
                if p in (b.parent, b.child):
                    i, j = (0, 1) if b.parent is p else (3, 2)
                    fixed.append(b.quad[i] + np.multiply.outer(bends[id(b)], b.quad[j] - b.quad[i]))
            mine = [(k, r) for k, r in enumerate(rims) if r[0] is p]
            size = self._size(p, h, rims)
            P, f, rim = _triangulate(p.poly, _trace(p.path, 30), fixed, [(r[1], r[2], r[3]) for _, r in mine], size,
                                     p.beads, [_trace(q, 30) for q in p.opens])
            z = sum((d["side"] * _bead_height(d, P) for d in p.beads), np.zeros(len(P)))
            Y = p.to3(P, z)
            flat = np.abs(_cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])) / 2
            real = np.linalg.norm(np.cross(Y[f[:, 1]] - Y[f[:, 0]], Y[f[:, 2]] - Y[f[:, 0]]), axis=1) / 2
            for (k, _), r in zip(mine, rim):
                held[k] = r + count
            place[id(p)] = (P, count)
            X.append(Y), F.append(f + count), T.append(self.t * flat / real), tag.append(np.full(len(f), -1))
            count += len(P)
        for bi, b in enumerate(self.bends):
            s = bends[id(b)]
            rows = []
            for p, i, j in ((b.parent, 0, 1), (b.child, 3, 2)):
                P, at = place[id(p)]
                line = b.quad[i] + np.multiply.outer(s, b.quad[j] - b.quad[i])
                d = np.linalg.norm(P[None] - line[:, None], axis=2)
                assert d.min(1).max() < 1e-6
                rows.append(at + d.argmin(1))
            m = max(2, math.ceil(b.angle / math.radians(24)))
            r, P0 = self.R + self.t / 2, b.parent.to3(b.quad[0] + np.multiply.outer(s, b.quad[1] - b.quad[0]))
            ring = [rows[0]]
            for k in range(1, m):
                a = b.angle * k / m
                X.append(P0 + r * math.sin(a) * b.M + b.side * r * (1 - math.cos(a)) * b.parent.N)
                ring.append(count + np.arange(len(s)))
                count += len(s)
            ring.append(rows[1])
            for u, v in zip(ring, ring[1:]):
                f = np.concatenate([np.column_stack([u[:-1], u[1:], v[1:]]), np.column_stack([u[:-1], v[1:], v[:-1]])])
                F.append(f), T.append(np.full(len(f), self.t)), tag.append(np.full(len(f), bi))
        return np.vstack(X), np.vstack(F), np.concatenate(T), np.concatenate(tag), held

    def _size(self, panel, h, rims):
        """Wanted edge length over a panel: fine at a screw or a bead, a few to a lip's height, `h` at most."""
        V = np.asarray(panel.poly.exterior.coords)
        spread = V @ np.column_stack([panel.a, panel.b])
        top = min(h, 0.5 * np.ptp(spread, axis=0).min(), getattr(panel, "frame", np.inf) / 2)
        mine = [(c, r, 2 * math.pi * r / n) for q, c, r, n in rims if q is panel]

        def size(p):
            p = np.asarray(p, float)
            f = np.full(p.shape[:-1], top)
            for c, r, s in mine:
                f = np.minimum(f, s + 0.35 * np.maximum(np.linalg.norm(p - c, axis=-1) - r, 0))
            for d in panel.beads:
                f = np.minimum(f, d["w"] / 3 + 0.35 * np.maximum(_from_segment(p, d["p"], d["q"]) - d["w"] / 2, 0))
            return f
        return size


# -- outline helpers

def _key(p):
    return (round(float(p[0]), 5) + 0.0, round(float(p[1]), 5) + 0.0)


def _area(V):
    return 0.5 * float(_cross(V, np.roll(V, -1, 0)).sum())


def _ends(bend, panel):
    return (bend.p, bend.p + bend.L * bend.s) if bend.parent is panel else (bend.child.V[0], bend.child.V[1])


def _clip(V, f):
    """Keep the part of a convex polygon where the linear f (its value at each corner) is positive."""
    out = []
    for i in range(len(V)):
        j = (i + 1) % len(V)
        if f[i] >= 0:
            out.append(V[i])
        if f[i] * f[j] < 0:
            out.append(V[i] + f[i] / (f[i] - f[j]) * (V[j] - V[i]))
    if len(out) < 3:
        raise ValueError("nothing left of the lip")
    return np.array(out)


def _tidy(V):
    """Counter-clockwise, without repeated or idle corners."""
    V = V if _area(V) > 0 else V[::-1]
    V = V[np.linalg.norm(V - np.roll(V, 1, 0), axis=1) > 0.01]
    u, v = V - np.roll(V, 1, 0), np.roll(V, -1, 0) - V
    return V[np.abs(_cross(u, v)) > 1e-6 * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)]


def _rounded(V, lines, outer, inner):
    """Corners rounded by up to `outer` (`inner` at an inside corner) where no bend runs into them, as (point, bulge)."""
    n = len(V)
    path = []                                                      # bend ends inside an edge become corners too
    for i in range(n):
        p, q = V[i], V[(i + 1) % n]
        L, u = np.linalg.norm(q - p), _unit(q - p)
        path.append(p)
        on = [((e - p) @ u, e) for line in lines for e in line
              if abs(_cross(u, e - p)) < 1e-4 and 1e-4 < (e - p) @ u < L - 1e-4]
        path += [e for _, e in sorted(on, key=lambda x: x[0])]
    V = np.array(path)
    n = len(V)
    held = [any(np.linalg.norm(e - v) < 1e-3 for line in lines for e in line) for v in V]
    out = []
    for i in range(n):
        p, a, b = V[i], V[i - 1], V[(i + 1) % n]
        u, v = _unit(p - a), _unit(b - p)
        turn = math.atan2(_cross(u, v), u @ v)
        r = outer if turn > 0 else inner
        if held[i] or abs(turn) < 1e-6:
            out.append((p, 0.0))
            continue
        room = min(np.linalg.norm(p - a) * (1.0 if held[i - 1] else 0.5),
                   np.linalg.norm(b - p) * (1.0 if held[(i + 1) % n] else 0.5))
        c = min(r * math.tan(abs(turn) / 2), 0.98 * room)
        if c < 0.05:
            out.append((p, 0.0))
            continue
        out += [(p - c * u, math.tan(turn / 4)), (p + c * v, 0.0)]
    return out


def _mids(path):
    """Middle point of each arc in a path, None on a straight."""
    out = []
    for (p, k), (q, _) in zip(path, path[1:] + path[:1]):
        d = np.asarray(q) - p
        out.append(None if k == 0 else 0.5 * (np.asarray(p) + q) + 0.5 * k * np.array([d[1], -d[0]]))
    return out


def _trace(path, step=6.0):
    """Points along a path, an arc every `step` degrees."""
    out = []
    for (p, k), (q, _) in zip(path, path[1:] + path[:1]):
        p, q = np.asarray(p, float), np.asarray(q, float)
        out.append(p)
        if k:
            a = 4 * math.atan(k)
            n = max(1, math.ceil(math.degrees(abs(a)) / step - 1e-9))
            d = q - p
            c = 0.5 * (p + q) + 0.5 / math.tan(a / 2) * np.array([-d[1], d[0]])
            for i in range(1, n):
                s, z = math.sin(a * i / n), math.cos(a * i / n)
                w = p - c
                out.append(c + np.array([z * w[0] - s * w[1], s * w[0] + z * w[1]]))
    return np.array(out)


# -- beads: a rounded crown on two root fillets, the same section swept round both ends

def bead(p, q, width, angle, side, r):
    """Middle surface: crown radius Rc and root radius r meeting at the flank angle, so height follows from the width."""
    Rc = width / (2 * math.sin(angle)) - r
    if Rc < r * (1 - 1e-9):
        raise ValueError("bead too narrow for the bend radius")
    return {"p": np.asarray(p, float), "q": np.asarray(q, float), "w": float(width), "angle": float(angle), "side": side,
            "r": float(r), "Rc": Rc, "height": (Rc + r) * (1 - math.cos(angle))}


def _from_segment(P, a, b):
    d = b - a
    s = np.clip((P - a) @ d / max(d @ d, 1e-30), 0, 1)
    return np.linalg.norm(P - a - np.multiply.outer(s, d), axis=-1)


def _bead_height(d, P):
    x = _from_segment(P, d["p"], d["q"])
    knee = d["Rc"] * math.sin(d["angle"])
    crown = d["height"] - d["Rc"] + np.sqrt(np.maximum(d["Rc"] ** 2 - np.minimum(x, knee) ** 2, 0))
    root = d["r"] - np.sqrt(np.maximum(d["r"] ** 2 - np.clip(d["w"] / 2 - x, 0, d["w"] / 2 - knee) ** 2, 0))
    return np.where(x >= d["w"] / 2, 0.0, np.where(x <= knee, crown, root))


# -- triangles

def _divide(f, L):
    """Positions 0..1 along a length whose wanted spacing is f(position)."""
    x = np.linspace(0, 1, max(65, int(L) + 1))
    c = np.concatenate([[0], np.cumsum(np.diff(x) * L * 0.5 * (1 / f(x[1:]) + 1 / f(x[:-1])))])
    n = max(1, math.ceil(c[-1] - 0.2))
    return np.interp(np.linspace(0, c[-1], n + 1), c, x)


def _triangulate(poly, loop, fixed, rims, size, beads, opens=()):
    """Triangles over a flat: `loop` its outline, `fixed` rows of points already placed along bends, `rims` holes
    (centre, radius, sides). Returns points, triangles and the point numbers of each rim."""
    import shapely
    from scipy.spatial import Delaunay, cKDTree
    rows = {(_key(r[0]), _key(r[-1])): r for r in fixed}
    rows.update({(_key(r[-1]), _key(r[0])): r[::-1] for r in fixed})
    from shapely.geometry import Polygon

    def sampled(loop):
        edge = []
        for p, q in zip(loop, np.roll(loop, -1, 0)):
            r = rows.get((_key(p), _key(q)))
            if r is None:
                x = _divide(lambda x: size(p + np.multiply.outer(x, q - p)), np.linalg.norm(q - p))
                r = p + np.multiply.outer(x, q - p)
            edge.append(r[:-1])
        return np.vstack(edge)
    B, segs, hole, names, at = [], [], [], [], 0
    for k, path in enumerate((loop, *opens)):
        B.append(sampled(path))
        i = at + np.arange(len(B[-1]))
        segs.append(np.column_stack([i, np.roll(i, -1)]))
        at += len(i)
        if k:
            hole.append(B[-1])
    bound = B[0]
    for c, r, n in rims:
        a = (np.arange(n) + 0.5) * 2 * math.pi / n
        # the same area as the round washer, so the clamp is neither larger nor smaller than drawn
        k = r * math.sqrt(math.pi / (0.5 * n * math.sin(2 * math.pi / n)))
        B.append(c + k * np.column_stack([np.cos(a), np.sin(a)]))
        i = at + np.arange(n)
        names.append(i)
        segs.append(np.column_stack([i, np.roll(i, -1)]))
        hole.append(B[-1])
        at += n
    B, segs = np.vstack(B), np.vstack(segs)
    region = Polygon(bound, hole)
    if not region.is_valid:
        raise ValueError("a washer or hole runs off its flat")
    shapely.prepare(region)
    lo, hi = bound.min(0), bound.max(0)
    probe = size(np.vstack([bound, np.random.default_rng(0).uniform(lo, hi, (400, 2))]))
    small, big = float(min(probe.min(), *(size(h).min() for h in hole))) if hole else float(probe.min()), float(probe.max())
    pts = []
    mid, half = 0.5 * (B[segs[:, 0]] + B[segs[:, 1]]), 0.5 * np.linalg.norm(B[segs[:, 0]] - B[segs[:, 1]], axis=1)
    mtree = cKDTree(mid)
    for d in beads:                                                # rows along the bead at its crown, knee and foot
        u, L = _unit(d["q"] - d["p"]), np.linalg.norm(d["q"] - d["p"])
        n = np.array([-u[1], u[0]])
        knee = d["Rc"] * math.sin(d["angle"])
        s = np.linspace(0, L, max(2, math.ceil(L / (d["w"] / 3)) + 1))
        got = [d["p"] + np.multiply.outer(s, u)]
        for x in sorted({round(knee / 2, 6), round(knee, 6), round(d["w"] / 2, 6)}):
            got += [d["p"] + np.multiply.outer(s, u) + x * n, d["p"] + np.multiply.outer(s, u) - x * n]
            m = max(3, math.ceil(math.pi * x / (d["w"] / 3)))
            a = np.arange(1, m) * math.pi / m
            for c, g in ((d["p"], -1), (d["q"], 1)):
                got.append(c + x * (np.multiply.outer(np.cos(a), n) + g * np.multiply.outer(np.sin(a), u)))
        pts.append(np.vstack(got))
    level = small
    while level <= big * 1.0001:
        nx, ny = np.ceil((hi - lo) / (level * np.array([1, math.sqrt(3) / 2]))).astype(int) + 1
        i, j = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
        g = lo + level * np.column_stack([(i + 0.5 * (j % 2)).ravel() - 0.25, 0.866 * j.ravel()])
        f = size(g)
        g = g[(f >= level) & (f < level * 1.3)]
        for d in beads:
            g = g[_from_segment(g, d["p"], d["q"]) > d["w"] / 2 + d["w"] / 8]
        pts.append(g)
        level *= 1.3
    P = B
    for g in pts:
        g = g[shapely.contains_xy(region, g[:, 0], g[:, 1])] if len(g) else g
        if not len(g):
            continue
        # outside every outline segment's own circle, so each segment is sure to be an edge of the triangles
        near = mtree.query_ball_point(g, half.max())
        g = g[[all(np.linalg.norm(x - mid[k]) > 1.02 * half[k] for k in ks) for x, ks in zip(g, near)]]
        if not len(g):
            continue
        g = g[cKDTree(P).query(g)[0] > 0.6 * size(g)]
        if len(g):                                                 # and apart from each other
            t = cKDTree(g)
            drop = set()
            for a, b in t.query_pairs(0.5 * float(size(g).min())):
                drop.add(max(a, b))
            g = g[[i for i in range(len(g)) if i not in drop]]
            P = np.vstack([P, g])
    for _ in range(6):
        F = Delaunay(P).simplices
        c = P[F].mean(1)
        F = F[shapely.contains_xy(region, c[:, 0], c[:, 1])]
        a = _cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        F = F[np.abs(a) > 1e-9]
        a = a[np.abs(a) > 1e-9]
        F = np.where((a < 0)[:, None], F[:, ::-1], F)
        have = {tuple(sorted(e)) for e in np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).tolist()}
        lost = [k for k, e in enumerate(segs.tolist()) if tuple(sorted(e)) not in have]
        if not lost:
            break
        # a point sits inside that segment's circle: take it out
        bad = np.zeros(len(P), bool)
        for k in lost:
            bad |= np.linalg.norm(P - mid[k], axis=1) < 1.3 * half[k]
        bad[:len(B)] = False
        if not bad.any():
            break
        P = P[~bad]
    area = np.abs(_cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])).sum() / 2
    if abs(area - region.area) > 2e-3 * region.area:
        raise ValueError("the strength mesh does not cover its flat")
    used = np.zeros(len(P), bool)
    used[F] = True
    used[:len(B)] = True
    new = np.cumsum(used) - 1
    return P[used], new[F], [new[n] for n in names]


# -- OpenCascade

def _occ_face(path, mids):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Pnt
    w = BRepBuilderAPI_MakeWire()
    n = len(path)
    for i in range(n):
        p, q = gp_Pnt(*map(float, path[i][0])), gp_Pnt(*map(float, path[(i + 1) % n][0]))
        if mids[i] is None:
            w.Add(BRepBuilderAPI_MakeEdge(p, q).Edge())
        else:
            w.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(p, gp_Pnt(*map(float, mids[i])), q).Value()).Edge())
    return BRepBuilderAPI_MakeFace(w.Wire(), True).Face()


def _occ_bead(panel, d, t):
    """(the seat to cut out of the flat, the pieces of the formed shell) of one bead."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Vec
    g, a, W = d["side"], d["angle"], d["w"] / 2
    u2 = _unit(d["q"] - d["p"])
    n2 = np.array([-u2[1], u2[0]])
    turn = lambda v: (v @ panel.a) * panel.A + (v @ panel.b) * panel.B    # noqa: E731
    U, V, N, P = turn(u2), turn(n2), panel.N, panel.to3(d["p"])
    L = float(np.linalg.norm(d["q"] - d["p"]))
    at = lambda x, z: P + x * V + g * z * N                        # noqa: E731
    Rc, r, H = d["Rc"], d["r"], d["height"]

    def arcs(o):
        """Half section offset by o: the foot, a point on the root fillet, the knee, a point on the crown, the top."""
        c, f = (0.0, H - Rc), (W, r)
        ro, rc = r - o, Rc + o
        return [(W, o), (f[0] - ro * math.sin(a / 2), f[1] - ro * math.cos(a / 2)),
                (f[0] - ro * math.sin(a), f[1] - ro * math.cos(a)),
                (c[0] + rc * math.sin(a / 2), c[1] + rc * math.cos(a / 2)), (0.0, c[1] + rc)]
    lo, hi = arcs(-t / 2), arcs(t / 2)
    pts = [(lo[0], lo[1]), (lo[2], lo[3]), (lo[4], None), (hi[4], hi[3]), (hi[2], hi[1]), (hi[0], None)]
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    half = _occ_face([(at(*p), 0) for p, _ in pts], [None if m is None else at(*m) for _, m in pts])
    # the whole section for the straight run, half of it turned round each end
    flip = lambda p: (-p[0], p[1])                                 # noqa: E731
    ring = [(lo[0], lo[1]), (lo[2], lo[3]), (lo[4], flip(lo[3])), (flip(lo[2]), flip(lo[1])), (flip(lo[0]), None),
            (flip(hi[0]), flip(hi[1])), (flip(hi[2]), flip(hi[3])), (hi[4], hi[3]), (hi[2], hi[1]), (hi[0], None)]
    whole = _occ_face([(at(*p), 0) for p, _ in ring], [None if m is None else at(*m) for _, m in ring])
    sgn = math.pi if np.cross(N, V) @ -U > 0 else -math.pi
    axis, T = gp_Ax1(gp_Pnt(*P), gp_Dir(*N)), gp_Trsf()
    T.SetTranslation(gp_Vec(*(L * U)))
    form = [BRepPrimAPI_MakePrism(whole, gp_Vec(*(L * U))).Shape(), BRepPrimAPI_MakeRevol(half, axis, sgn).Shape(),
            BRepBuilderAPI_Transform(BRepPrimAPI_MakeRevol(half, axis, -sgn).Shape(), T, True).Shape()]
    # the seat: one stadium, so its rim meets the shell's edge for edge
    c = [P + x * V + y * U - t * N for x, y in ((-W, 0), (W, 0), (W, L), (-W, L))]
    seat = _occ_face([(q, 0) for q in c], [P - W * U - t * N, None, P + (L + W) * U - t * N, None])
    return BRepPrimAPI_MakePrism(seat, gp_Vec(*(2 * t * N))).Shape(), form


def _one_solid(shape):
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from .breptess import _as
    ex, got = TopExp_Explorer(shape, TopAbs_SOLID), []
    while ex.More():
        got.append(_as("Solid", ex.Current()))
        ex.Next()
    if len(got) != 1:
        raise ValueError(f"the folded part came out as {len(got)} solids")
    return got[0]


def solid_volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return g.Mass()


# -- from mounts to panels

EDGE = (0.914, 1.574, 3.175)                                       # hole to edge, dfm_process.LIMITS["sheet"]


def _read(spec):
    """The spec with defaults filled and its planes found."""
    s = dict(spec)
    name = str(s.get("material", "5052-h32")).lower()
    s["material"] = _NAMES.get(name, name)
    if s["material"] not in METALS:
        raise ValueError(f"material {name!r}: one of {', '.join(METALS)}")
    s.setdefault("safetyFactor", 1.5)
    mounts = [dict(m, at=np.asarray(m["at"], float), normal=_unit(m["normal"])) for m in s["mounts"]]
    for m in mounts:
        m.setdefault("washer", 2.0 * m["hole"])
        if not 0 < m["hole"] < m["washer"]:
            raise ValueError(f"mount {m['id']}: the washer must be wider than the hole")
    s["mounts"] = mounts
    ids = [m["id"] for m in mounts]
    if len(set(ids)) != len(ids):
        raise ValueError("two mounts share an id")
    planes = []
    for m in mounts:
        for p in planes:
            if p["n"] @ m["normal"] > 1 - 1e-6 and abs(p["n"] @ m["at"] - p["d"]) < 1e-3:
                p["mounts"].append(m)
                break
        else:
            planes.append({"n": m["normal"], "d": float(m["normal"] @ m["at"]), "mounts": [m], "cover": [], "cutouts": []})
    if len(planes) > 2:
        raise ValueError(f"the mounts lie in {len(planes)} planes: one or two can be designed for")
    for key in ("cover", "cutouts"):
        for c in s.get(key, ()):
            at = np.asarray(c["at"] if key == "cutouts" else c, float)
            hit = [p for p in planes if abs(p["n"] @ at - p["d"]) < 0.01]
            if not hit:
                raise ValueError(f"{key}: {at.tolist()} is on none of the mounting planes")
            hit[0][key].append((at, c["diameter"]) if key == "cutouts" else at)
    s["planes"] = planes
    bodies, taken = [], set(s.get("supports", ()))
    if not taken:
        raise ValueError("supports: name the mounts that are bolted to something fixed")
    for b in s.get("bodies", ()):
        at = b.get("at") if b.get("at") is not None else np.mean([m["at"] for m in mounts if m["id"] in b["mounts"]], 0)
        bodies.append({"id": b["id"], "mounts": list(b["mounts"]), "at": np.asarray(at, float)})
        taken |= set(b["mounts"])
    bodies += [{"id": m["id"], "mounts": [m["id"]], "at": m["at"]} for m in mounts if m["id"] not in taken]
    unknown = (taken | {i for b in bodies for i in b["mounts"]}) - set(ids)
    if unknown:
        raise ValueError(f"no such mount: {', '.join(sorted(unknown))}")
    s["bodies"] = bodies
    known = {b["id"] for b in bodies}
    for c in s["loadCases"]:
        for f in c.get("loads", ()):
            if f["on"] not in known:
                raise ValueError(f"load on {f['on']!r}: loads act on a body or an unsupported mount ({', '.join(sorted(known))})")
    return s


def _half(m, t):
    """Half side of the square of sheet a screw needs: its washer seated a thickness inside it, the hole clear of it."""
    return max(m["washer"] / 2 + t, m["hole"] / 2 + (EDGE[1] if t <= EDGE[0] else EDGE[2]))


def _least_frame(t):
    """Narrowest strip to leave beside an opening: clear of a bend, clear of an edge, no thin tab."""
    return max(4 * t, EDGE[1] if t <= EDGE[0] else EDGE[2], 3.2)


def _need(m, t, R, least):
    """Hole centre to where a square bend starts curving."""
    return max(m["washer"] / 2 + t, m["hole"] / 2 + 4 * t, m["hole"] / 2 + least - (R + t))


def _hull(P):
    from scipy.spatial import ConvexHull
    P = np.asarray(P, float)
    return P[ConvexHull(P).vertices]


def _squares(plane, t, X, Y, bent=None):
    """Corners of the sheet each screw and cut-out needs. `bent`: (R, least flange) where the edges carry lips."""
    out = [[(m["at"] @ X + i * e, m["at"] @ Y + j * e) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
           for m in plane["mounts"] for e in [max(_half(m, t), _need(m, t, *bent) if bent else 0)]]
    for at, d in plane["cutouts"]:
        e = d / 2 + (EDGE[1] if t <= EDGE[0] else EDGE[2])
        out.append([(at @ X + i * e, at @ Y + j * e) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    out += [[(at @ X, at @ Y)] for at in plane["cover"]]
    return np.vstack(out)


def _from_base(H, y0):
    """A hull's corners starting with its edge on y = y0."""
    H = _tidy(np.asarray(H))
    for i in range(len(H)):
        if abs(H[i, 1] - y0) < 1e-7 and abs(H[(i + 1) % len(H), 1] - y0) < 1e-7:
            return np.roll(H, -i, 0)
    raise ValueError("the panel has no edge at its bend")


def _panels(s, layout, blank, least):
    """Lay the panels that carry the mounts. Returns {name: panel}; each knows which side its mounts face (`out`)."""
    t, R, planes, kind = blank.t, blank.R, s["planes"], layout["type"]
    r = R + t / 2
    lipped = {q[0]: (R, least) for q in layout.get("lips", ())}
    if kind == "plate":
        if len(planes) != 1:
            raise ValueError("a flat plate needs every mount in one plane")
        p = planes[0]
        n = p["n"]
        X = _unit(np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))]))
        Y = np.cross(n, X)
        C = np.array([(m["at"] @ X, m["at"] @ Y) for m in p["mounts"]] + [(c @ X, c @ Y) for c in p["cover"]])
        best = (np.inf, 0.0)
        for a in ([0.0] if len(C) < 2 else {round(math.atan2(*(q - p0)[::-1]) % (math.pi / 2), 9) for p0 in C for q in C
                                            if np.linalg.norm(q - p0) > 1e-6} | {0.0}):
            z = C @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            best = min(best, (round(float(np.prod(np.ptp(z, axis=0) + 1)), 6), a))
        a = best[1]
        X, Y = math.cos(a) * X + math.sin(a) * Y, -math.sin(a) * X + math.cos(a) * Y
        S = _squares(p, t, X, Y, lipped.get("A"))
        V = _hull(S)
        if layout.get("box"):
            lo, hi = S.min(0), S.max(0)
            V = np.array([lo, (hi[0], lo[1]), hi, (lo[0], hi[1])])
        V = _tidy(V)
        # an edge along the main axes first, so the blank sits square
        d = np.roll(V, -1, 0) - V
        V = np.roll(V, -int(np.argmax(np.where(np.abs(d[:, 1]) < 1e-6 * np.abs(d[:, 0]), np.abs(d[:, 0]), 0))), 0)
        A = blank.root("A", np.multiply.outer(V[:, 0], X) + np.multiply.outer(V[:, 1], Y) + (p["d"] - t / 2) * n, n)
        A.out = 1
        return {"A": A}
    if len(planes) != 2:
        raise ValueError(f"a {kind} layout needs mounts in two planes")
    pa, pb = planes
    na, nb = pa["n"], pb["n"]
    mean = [np.mean([m["at"] for m in p["mounts"]], 0) for p in planes]
    cross = np.linalg.norm(np.cross(na, nb))
    if cross < 1e-6:
        gap = mean[1] - mean[0]
        gap = gap - (gap @ na) * na
        if kind == "fold" or np.linalg.norm(gap) < 1e-6:
            raise ValueError("parallel mounting planes do not meet in a fold")
        l = _unit(np.cross(na, gap))
        dirs = [np.cross(l, na), np.cross(l, nb)]
    else:
        l = np.cross(na, nb) / cross
        X0 = np.linalg.solve(np.array([na, nb, l]), [pa["d"] - t / 2, pb["d"] - t / 2, 0.0])
        dirs = [np.cross(l, n) * np.sign((c - X0) @ np.cross(l, n)) for n, c in zip((na, nb), mean)]
    if kind == "fold":
        angle = math.acos(float(np.clip(-dirs[0] @ dirs[1], -1, 1)))
        T, side = r * math.tan(angle / 2), float(np.sign(dirs[1] @ na))
        out = {}
        sets = []
        for name, p, d in zip("AB", planes, dirs):
            for m in p["mounts"]:
                if (m["at"] - X0) @ d - T < _need(m, t, R, least) - 1e-6:
                    raise ValueError(f"mount {m['id']} is too near the corner to clear a bend in {t:g} mm sheet")
            S = _squares(p, t, l, d, lipped.get(name))
            S[:, 1] = np.maximum(S[:, 1] - X0 @ d, T)
            sets.append(S)
        s0, s1 = min(S[:, 0].min() for S in sets), max(S[:, 0].max() for S in sets)
        for name, S, p, d in zip("AB", sets, planes, dirs):
            H = _from_base(_hull(np.vstack([S, [(s0, T), (s1, T)]])), T)
            if name == "A":
                P3 = np.multiply.outer(H[:, 0], l) + X0 + np.multiply.outer(H[:, 1], d)
                out["A"] = blank.root("A", P3, na)
            else:
                e = out["A"].A @ l                                 # the shared edge may run the other way
                H = np.column_stack([(H[:, 0] - s0) if e > 0 else (s1 - H[:, 0]), H[:, 1] - T])
                out["B"] = blank.fold(out["A"], 0, angle, side, _from_base(H, 0.0), "B")
            out[name].out = int(np.sign(out[name].N @ p["n"]))
        return out
    if kind != "web":
        raise ValueError(f"layout type {kind!r}: plate, fold or web")
    g = float(layout.get("web", 1))
    lim = max(g * (m["at"] @ l) + _need(m, t, R, least) for p in planes for m in p["mounts"])
    segs, shapes = [], []
    for name, p, d in zip("AB", planes, dirs):
        S = _squares(p, t, d, -g * l, lipped.get(name))           # along the web's edge, away from the web
        S[:, 1] = np.maximum(S[:, 1] + lim, 0.0)
        y0, y1 = S[:, 0].min(), S[:, 0].max()
        if layout.get("corner"):                                   # both bends run on to where they would meet
            if cross < 1e-6:
                raise ValueError("parallel mounting planes have no corner")
            y0 = min(y0, float(np.linalg.solve(np.array([na, nb, l]), [pa["d"] - t / 2 - r, pb["d"] - t / 2 - r, 0.0]) @ d))
        shapes.append(_hull(np.vstack([S, [(y0, 0), (y1, 0)]])))
        ends = []
        for y in (y0, y1):
            # the point of the web's middle plane a bend radius inside this mounting face
            M = np.array([p["n"], d, l])
            ends.append(np.linalg.solve(M, [p["d"] - t / 2 - r, y, g * (lim + r)]))
        segs.append(ends)
    P3 = np.array(segs[0] + segs[1])
    X = _unit(P3[1] - P3[0])
    Y = np.cross(l, X)
    H = _tidy(_hull(np.column_stack([P3 @ X, P3 @ Y])))
    root3 = np.multiply.outer(H[:, 0], X) + np.multiply.outer(H[:, 1], Y) + g * (lim + r) * l
    W = blank.root("W", root3, -g * l)
    W.out = 0
    out = {"W": W}
    for name, seg, shape, p, d in zip("AB", segs, shapes, planes, dirs):
        for i in range(len(root3)):
            a, b = root3[i], root3[(i + 1) % len(root3)]
            if min(np.abs(np.array([a, b]) - seg).max(), np.abs(np.array([b, a]) - seg).max()) < 1e-6:
                break
        else:
            raise ValueError(f"the web's outline does not reach the whole of flange {name}")
        if (root3.mean(0) - a) @ p["n"] > 0:
            raise ValueError(f"the web would stand on the wrong side of the face at {name}")
        y = shape[:, 0] - shape[:, 0].min()
        if (b - a) @ d < 0:
            y = np.ptp(shape[:, 0]) - y
        out[name] = blank.fold(W, i, math.pi / 2, 1.0, _from_base(np.column_stack([y, shape[:, 1]]), 0.0), name)
        out[name].out = int(np.sign(out[name].N @ p["n"]))
    return out


def build(s, layout):
    """The blank of one layout: {"type", "thickness", "web"? (which
    side the web stands), "corner"? (its two bends run on until they meet), "lips": [[panel, edge, height, side]], "beads":
    [{"panel", "along": 0|1, "width"}]}."""
    t = float(layout["thickness"])
    rows = STOCK[s["material"]]
    if t not in rows:
        raise ValueError(f"{t} mm is not a stock gauge of {s['material']}: {', '.join(f'{k:g}' for k in rows)}")
    least, R = rows[t]
    least = max(least, 4 * t)
    blank = Blank(t, layout.get("radius", R), s.get("kFactor", ALLOWANCE))
    named = _panels(s, layout, blank, least)
    for name, i, h, side in layout.get("lips", ()):
        if h + R + t < least - 1e-9:
            raise ValueError(f"a {h:g} mm lip is under the {least:g} mm the brake can hold")
        blank.lip(named[name], int(i), float(h), side)
    for p in s["planes"]:
        panel = min((named[k] for k in named if k != "W"),
                    key=lambda q: abs((p["mounts"][0]["at"] - q.O) @ q.N) + 1e3 * (1 - abs(q.N @ p["n"])))
        for m in p["mounts"]:
            blank.holes.append({"panel": panel, "at": panel.to2(m["at"]), "d": m["hole"], "pad": m["washer"], "id": m["id"]})
        for at, d in p["cutouts"]:
            blank.holes.append({"panel": panel, "at": panel.to2(at), "d": d})
    blank.finish(min(_half(m, t) for m in s["mounts"]))
    for name, frame in layout.get("openings", {}).items():
        blank.open(named[name], frame)
    for b in layout.get("beads", ()):
        named[b["panel"]].beads += _beads(s, blank, named[b["panel"]], b)
    blank.named = named
    return blank


def _beads(s, blank, panel, b):
    """Parallel beads filling a flat, four thicknesses clear of bends, edges, holes, washers and each other: the
    distance within which forming pulls its surroundings (dfm_process hole-bend)."""
    from shapely.geometry import LineString, Point
    w, t = b["width"], blank.t
    clear = 4 * t + w / 2
    region = panel.poly.buffer(-clear)
    for h in blank.holes:
        if h["panel"] is panel:
            region = region.difference(Point(h["at"]).buffer(max(h.get("pad", 0), h["d"]) / 2 + clear))
    if region.is_empty:
        raise ValueError(f"no room for beads {w:g} mm wide in panel {panel.name}")
    rect = panel.poly.minimum_rotated_rectangle.exterior.coords
    e = [np.subtract(rect[i + 1], rect[i]) for i in (0, 1)]
    e.sort(key=lambda v: -np.linalg.norm(v))
    u = _unit(e[int(b.get("along", 0))])
    n = np.array([-u[1], u[0]])
    c = np.array(panel.poly.centroid.coords[0])
    P = np.vstack([np.asarray(g.exterior.coords) for g in getattr(region, "geoms", [region])])
    lo, hi = (P @ n).min(), (P @ n).max()
    pitch, big = w + 4 * t, 10 * np.ptp(P, axis=0).max() + 10
    k = int((hi - lo) / pitch) + 1
    out = []
    for x in 0.5 * (lo + hi) + pitch * (np.arange(k) - 0.5 * (k - 1)):
        o = c + (x - c @ n) * n
        cut = LineString([o - big * u, o + big * u]).intersection(region)
        for g in getattr(cut, "geoms", [cut]):
            if g.length >= w:
                p, q = np.array(g.coords[0]), np.array(g.coords[-1])
                out.append(bead(p, q, w, bead_angle(s["material"]), -panel.out or 1, blank.R + t / 2))
    if not out:
        raise ValueError(f"no room for beads {w:g} mm wide in panel {panel.name}")
    return out


# -- judging

def _wall(s, blank, X, F, tag, clamped):
    """Nodes that would rest on the face the supports are bolted to, and the way into it."""
    into = next(m["normal"] for m in s["mounts"] if m["id"] == s["supports"][0])
    if not s.get("backed"):
        return np.zeros(0, int), into
    at = {m["id"]: m for m in s["mounts"]}
    d = np.array([at[i]["at"] @ into for i in s["supports"]])
    if any(at[i]["normal"] @ into < 1 - 1e-6 for i in s["supports"]) or np.ptp(d) > 1e-3:
        raise ValueError("backed: the supports must share one flat face")
    flat = np.unique(F[tag < 0])
    flat = flat[np.abs(X[flat] @ into - (d[0] - blank.t / 2)) < 1e-6]
    return np.setdiff1d(flat, clamped), into


def _strength(s, blank, h, buckle=True):
    from .shell import Rigid, Shell, von_mises
    m = METALS[s["material"]]
    pads = [(k["panel"], k["at"], k["pad"] / 2) for k in blank.holes if k.get("pad")]
    ids = [k["id"] for k in blank.holes if k.get("pad")]
    X, F, T, tag, held = blank.mesh(h, pads)
    rim = dict(zip(ids, held))
    for lo, hi in s.get("clear", ()):
        off = blank.t / 2
        if np.all((X > np.asarray(lo) - off) & (X < np.asarray(hi) + off), axis=1).any():
            raise ValueError("the sheet runs through a volume that must stay clear")
    at = {q["id"]: q["at"] for q in s["mounts"]}
    bodies = [Rigid(rim[i], at[i], True) for i in s["supports"]]
    who = [(i,) for i in s["supports"]]
    index = {}
    for b in s["bodies"]:
        index[b["id"]] = len(bodies)
        bodies.append(Rigid(np.concatenate([rim[i] for i in b["mounts"]]), b["at"]))
        who.append(tuple(b["mounts"]))
    shell = Shell(X, F, T, m["E"], m["nu"], bodies)
    sf = s["safetyFactor"]
    node = F.ravel()
    group = np.unique(np.column_stack([node, np.repeat(tag, 3)]), axis=0, return_inverse=True)[1].ravel()
    curved = np.where(tag >= 0, inside_bend(blank.R, blank.t), 1.0)
    wall, into = _wall(s, blank, X, F, tag, np.concatenate([rim[i] for i in s["supports"]]))
    rows, checks = [], []
    for case in s["loadCases"]:
        b, f = shell.load([(index[q["on"]], q.get("force", (0, 0, 0)),
                            np.add(q.get("moment", (0, 0, 0)),
                                   np.cross(np.subtract(q.get("at", bodies[index[q["on"]]].at), bodies[index[q["on"]]].at),
                                            q.get("force", (0, 0, 0))))) for q in case.get("loads", ())],
                          case.get("acceleration"), m["density"] * 1e-9)
        u, f = shell.lean(b, f, wall, into) if len(wall) else (shell.solve(b), f)
        sm, sb = shell.resultants(u)
        worst = 0.0
        for g in (1, -1):
            v = von_mises(sm + g * curved[:, None, None] * sb).ravel()
            mean = np.bincount(group, v) / np.bincount(group)
            i = int(np.argmax(mean))
            if mean[i] > worst:
                worst, where = float(mean[i]), node[np.flatnonzero(group == i)[0]]
        factor = shell.buckling(u)[0] if buckle else np.inf
        moved = {q["id"]: float(np.linalg.norm(u[bodies[index[q["id"]]].nodes, :3], axis=1).max()) for q in s["bodies"]}
        far = float(np.linalg.norm(u[:, :3], axis=1).max())
        row = {"case": case.get("name", f"case {len(rows) + 1}"), "stress": round(worst, 2),
               "at": [round(float(x), 1) for x in X[where]], "safetyFactor": round(m["yield"] / max(worst, 1e-9), 3),
               "deflection": round(far, 4), "moved": {k: round(v, 4) for k, v in moved.items()},
               "buckling": None if factor == np.inf else round(factor, 3)}
        checks.append((m["yield"] / max(worst, 1e-9) / sf, "strength", row["case"]))
        checks.append((factor / sf, "buckling", row["case"]))
        if s.get("maxDeflection"):
            checks.append((s["maxDeflection"] / max(far, 1e-12), "deflection", row["case"]))
        # at the screws, by hand: bearing on the hole, tearing out to the edge, pulling through under the washer
        shear = 0.577 * m["yield"]
        reach = {}
        for (force, _), names in zip(shell.reactions(u, f), who):
            if len(names) == 1:
                reach[names[0]] = force
        for q in s["mounts"]:
            if q["id"] not in reach:
                continue
            axial = abs(float(reach[q["id"]] @ q["normal"]))
            flat = float(np.linalg.norm(reach[q["id"]] - (reach[q["id"]] @ q["normal"]) * q["normal"]))
            use = max(flat / (q["hole"] * blank.t * m["yield"]),
                      flat / (2 * (_half(q, blank.t)) * blank.t * shear),
                      axial / (math.pi * q["washer"] * blank.t * shear), 1e-9)
            checks.append((1 / use / sf, "screw hole", f"{q['id']}, {row['case']}"))
        rows.append(row)
    shell.close()
    g, what, where = min(checks)
    return {"margin": float(g), "buckling": min((c[0] for c in checks if c[1] == "buckling"), default=np.inf),
            "governs": f"{what} ({where})", "cases": rows, "nodes": len(X), "mesh": (X, F, tag)}


def _size_of(s):
    P = np.array([m["at"] for m in s["mounts"]])
    return max(float(np.linalg.norm(np.ptp(P, axis=0))), 4 * max(m["washer"] for m in s["mounts"]))


def _judge(s, layout, fine=False):
    """(blank, strength) or raises ValueError where the layout cannot be made."""
    blank = build(s, layout)
    h = _size_of(s) / (40 if fine else 22)
    return blank, _strength(s, blank, h)


def evaluate(spec, layout, out=None, name="part") -> dict:
    """Judge one layout in full: strength, deflection and buckling on the fine mesh, the solid against dfm_process, the
    solid's volume against closed form. `out`: a folder for <name>.step and <name>.dxf (the flat pattern)."""
    s = _read(spec)
    blank, r = _judge(s, layout, True)
    return _report(s, layout, blank, r, out, name)


def _report(s, layout, blank, r, out, name):
    from . import dfm_process
    m = METALS[s["material"]]
    solid = blank.solid()
    v = solid_volume(solid)
    if abs(v / blank.volume() - 1) > 2e-3:
        raise ValueError(f"the folded solid is {v:.0f} mm3, its drawing {blank.volume():.0f}: it runs into itself")
    shop = dfm_process.check(solid, "sheet", s["material"])
    flat = np.array([q for q, _ in blank.outline()])
    d = {"material": s["material"], "layout": layout, "thickness": blank.t, "bendRadius": blank.R, "kFactor": round(blank.K, 4),
         "mass": round(blank.area * blank.t * m["density"] * 1e-3, 2),
         "blank": [round(float(x), 2) for x in np.ptp(flat, axis=0)],
         "bends": [{"panel": b.child.name, "angle": round(math.degrees(b.angle), 3), "length": round(b.L - sum(b.back), 2),
                    "allowance": round(blank.allowance(b.angle), 3)} for b in blank.bends],
         "openings": [{"panel": p.name, "frame": round(p.frame, 2)} for p in blank.panels if p.opens],
         "beads": [{"panel": p.name, "width": round(q["w"], 2), "height": round(q["height"], 2),
                    "length": round(float(np.linalg.norm(q["q"] - q["p"])) + q["w"], 1)} for p in blank.panels for q in p.beads],
         "passes": bool(r["margin"] >= 1 and shop["makeable"]), "margin": round(r["margin"], 3), "governs": r["governs"],
         "cases": r["cases"], "shop": {k: shop[k] for k in ("makeable", "findings", "notChecked")}}
    if out is not None:
        from pathlib import Path

        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        from .subd import _quiet_stdout
        Path(out).mkdir(parents=True, exist_ok=True)
        blank.dxf(Path(out) / f"{name}.dxf")
        with _quiet_stdout():
            w = STEPControl_Writer()
            w.Transfer(solid, STEPControl_AsIs)
            done = w.Write(str(Path(out) / f"{name}.step"))
        if done != IFSelect_RetDone:
            raise OSError("the STEP file could not be written")
        d["files"] = {"step": str(Path(out) / f"{name}.step"), "dxf": str(Path(out) / f"{name}.dxf")}
    return d


# -- the search

def design(spec, out=None, name="part", progress=None) -> dict:
    """The lightest layout found that passes, with what else was tried. Raises ValueError when nothing passes.

    For every way the panels can run and every stock gauge from the thinnest: start bare, then again and again take the
    lip (raised a step) or bead pattern that buys the most margin for its weight, until every check passes; then lower
    and drop lips while it still does. A gauge whose bare sheet already outweighs the best is not tried. The winner is
    judged again on a finer mesh; a shortfall there raises what the search asks of the coarse one."""
    s = _read(spec)
    say = progress or (lambda text: None)
    if len(s["planes"]) == 1:
        kinds = [{"type": "plate"}, {"type": "plate", "box": True}]
    else:
        kinds = [{"type": "fold"}, *({"type": "web", "web": g, "corner": c} for g in (1, -1) for c in (True, False))]
    gauges = sorted(g for g in STOCK[s["material"]] if g in s.get("gauges", STOCK[s["material"]]))
    found, tried, best = [], [], np.inf
    rho = METALS[s["material"]]["density"] * 1e-3
    bare = {}
    for kind in kinds:
        for t in gauges:
            lay = dict(kind, thickness=t, lips=[], beads=[])
            try:
                b = build(s, lay)
                b.outline()
            except ValueError as e:
                tried.append({"layout": lay, "why": str(e)})
                continue
            if kind.get("box") and bare.get(("hull", t)) and b.area < 1.0001 * bare[("hull", t)]:
                continue                                           # the hull is a box already
            if kind["type"] == "plate" and not kind.get("box"):
                bare[("hull", t)] = b.area
            if s.get("openings", True):
                for panel in b.named.values():                     # the most that could ever be cut out of it
                    try:
                        b.open(panel, _least_frame(t))
                    except ValueError:
                        pass
            bare[id(lay)] = b.area * t * rho
            found.append(lay)
    queue = sorted(found, key=lambda q: q["thickness"])
    results = []
    for lay in queue:
        if bare[id(lay)] >= best:
            tried.append({"layout": lay, "why": f"at its lightest it weighs {bare[id(lay)]:.1f} g"})
            continue
        ask = 1.0
        for _ in range(3):
            got, why = _stiffen(s, lay, best, ask, bare[id(lay)])
            if got is None:
                tried.append({"layout": lay, "why": why})
                break
            layout, mass, margin = got
            blank, r = _judge(s, layout, True)
            if r["margin"] >= 1:
                results.append((mass, layout, blank, r))
                best = min(best, mass)
                why = f"passes at {mass:.1f} g"
                break
            why = f"margin {r['margin']:.2f} on the fine mesh"
            ask = 1.01 * ask * margin / r["margin"] / max(margin / ask, 1.0)
        else:
            tried.append({"layout": lay, "why": why})
        say(f"{lay['type']}{lay.get('web', '')}{'c' if lay.get('corner') else ''} {lay['thickness']} mm: {why}")
    if not results:
        raise ValueError("no layout passes: " + "; ".join(f"{q['layout']['type']} {q['layout']['thickness']} mm {q['why']}"
                                                          for q in tried[-6:]))
    problems = []
    for mass, layout, blank, r in sorted(results, key=lambda q: q[0]):
        try:
            rep = _report(s, layout, blank, r, out, name)
        except ValueError as e:
            problems.append({"layout": layout, "why": str(e)})
            continue
        if rep["passes"]:
            rep["others"] = [{"mass": round(q[0], 2), "layout": q[1]} for q in sorted(results, key=lambda q: q[0]) if q[1] is not layout]
            rep["tried"] = tried + problems
            return rep
        problems.append({"layout": layout, "why": ", ".join(f["rule"] for f in rep["shop"]["findings"])})
    raise ValueError(f"nothing that is strong enough can be made: {problems}")


def _stiffen(s, start, best, ask, lightest):
    rho = METALS[s["material"]]["density"] * 1e-3
    t = start["thickness"]
    least, R = STOCK[s["material"]][t]
    low = max(least, 4 * t) - (R + t)
    memo = {}

    def look(lay, buckle=True, weigh=True):
        """(mass, margin, buckling margin), None where it cannot be made or outweighs the best."""
        key = repr((sorted(map(tuple, lay["lips"])), lay["beads"], sorted(lay.get("openings", {}).items()), buckle, weigh))
        if key not in memo:
            try:
                blank = build(s, lay)
                mass = blank.area * t * rho
                if weigh and mass * trim >= best:
                    memo[key] = None
                else:
                    r = _strength(s, blank, _size_of(s) / 22, buckle)
                    memo[key] = (mass, r["margin"], r["buckling"])
            except ValueError:
                memo[key] = None
        return memo[key]

    blank = build(s, start)
    trim = min(1.0, lightest / (blank.area * t * rho))             # what openings could at most bring a weight down to
    bent = {(b.parent.name, b.i) for b in blank.bends}
    spots = []                                                     # (panel, edge, side) a lip can stand on
    for name, p in blank.named.items():
        for i in range(len(p.V)):
            a, b = p.edge(i)
            if (name, i) in bent or (i == 0 and any(q.child is p for q in blank.bends)):
                continue
            if np.linalg.norm(b - a) < 2 * blank.relief() + max(2 * t, 3.2):
                continue
            for side in ((-p.out,) if p.out else (1, -1)):
                spots.append((name, i, side))
    groups = [[q] for q in spots]
    for name, p in blank.named.items():
        for side in (1, -1):
            mine = [q for q in spots if q[0] == name and q[2] == side]
            for i, a in enumerate(mine):
                for b in mine[i + 1:]:
                    ea, eb = (np.subtract(*p.edge(q[1])) for q in (a, b))
                    if abs(_cross(_unit(ea), _unit(eb))) < 0.35:
                        groups.append([a, b])
            if len(mine) > 2:
                groups.append(mine)
    phi = bead_angle(s["material"])
    narrow = 4 * (R + t / 2) * math.sin(phi) * 1.001
    now = dict(start)
    at = look(now)
    if at is None:
        return None, "outweighs the best" if best < np.inf else "cannot be laid out or meshed"
    # Is there any hope? With every lip up at once, at three heights, a gauge that is still far off is beaten by its
    # screws or its bends, which lips do not help. HOPE leaves room for what beads and a better choice add.
    if at[1] < HOPE * ask:
        tops = [at[1]]
        for side in (1, -1):
            free = [q for q in spots if q[2] == side or blank.named[q[0]].out]
            tops += [r[1] for k in (1, 3, 9) for r in [look(dict(start, lips=[[q[0], q[1], k * low, q[2]] for q in free]), False, False)]
                     if r is not None]
        if max(tops) < HOPE * ask:
            return None, f"margin {max(tops):.2f} with every lip up"
    unit = 0.01 * at[0]
    for _ in range(12):
        if at[1] >= ask:
            break
        moves = []
        have = {tuple(q[:2]): q for q in now["lips"]}
        for g in groups:
            lips = dict(have)
            if any(tuple(q[:2]) in have and have[tuple(q[:2])][3] != q[2] for q in g):
                continue
            for q in g:
                old = lips.get(q[:2])
                lips[q[:2]] = [q[0], q[1], round(low if old is None else 1.5 * old[2] + 1, 3), q[2]]
            moves.append(dict(now, lips=[lips[k] for k in sorted(lips)]))
        if s.get("beads", True):
            for name in blank.named:
                for along in (0, 1):
                    for k in (2, 4, 8, 16):
                        moves.append(dict(now, beads=[b for b in now["beads"] if b["panel"] != name] +
                                          [{"panel": name, "along": along, "width": round(k * narrow, 3)}]))
        far = at[2] > 4 * max(ask, at[1])                          # buckling is not near: read it only on what is taken
        seen = [(m, look(m, not far)) for m in moves]
        seen = [(m, r) for m, r in seen if r is not None and r[1] > 1.01 * at[1]]
        if not seen:
            return None, f"stuck at margin {at[1]:.2f}"
        done = [q for q in seen if q[1][1] >= ask]
        now, at = min(done, key=lambda q: q[1][0]) if done else \
            max(seen, key=lambda q: math.log(q[1][1] / at[1]) / (max(q[1][0] - at[0], 0) + unit))
        at = look(now)
    if at[1] < ask:
        return None, f"margin {at[1]:.2f} after every step"
    # Give back what is not needed: lips lowered or dropped, idle middles cut out. Then see whether a taller lip pays
    # for itself in a wider opening.
    def lower(now, at):
        for lip in sorted(now["lips"], key=lambda q: -q[2]):
            rest = [q for q in now["lips"] if q[:2] != lip[:2]]
            got = look(dict(now, lips=rest))
            if got and got[1] >= ask and got[0] < at[0]:
                now, at = dict(now, lips=rest), got
                continue
            lo, hi = low, lip[2]
            for _ in range(4):
                if hi - lo < 0.3:
                    break
                mid = round(0.5 * (lo + hi), 2)
                lay = dict(now, lips=rest + [[lip[0], lip[1], mid, lip[3]]])
                got = look(lay)
                if got and got[1] >= ask and got[0] < at[0]:
                    hi, now, at = mid, lay, got
                else:
                    lo = mid
        return now, at

    def carve(now, at):
        if not s.get("openings", True):
            return now, at
        for name, p in blank.named.items():
            beads = [b for b in now["beads"] if b["panel"] != name]   # an opening takes the place of a flat's beads
            opens = {k: v for k, v in now.get("openings", {}).items() if k != name}
            lo, hi = _least_frame(t), 0.5 * math.sqrt(p.poly.area)
            frame = lo                                             # as thin as can be cut, else halve towards what holds
            for _ in range(7):
                lay = dict(now, beads=beads, openings=dict(opens, **{name: round(frame, 2)}))
                got = look(lay)
                if got and got[1] < ask:
                    lo = frame
                else:                                              # holds, or leaves no room for an opening
                    hi = frame
                    if got and got[0] < at[0]:
                        now, at = lay, got
                if hi - lo < 0.3:
                    break
                frame = 0.5 * (lo + hi)
        return now, at
    now, at = lower(*carve(now, at))                               # first the opening, worth more than a lip's edge
    better = s.get("openings", True)                               # the steps above stop at just enough, with no margin to cut into
    for _ in range(3):
        if not better:
            break
        better = False
        for g in groups:
            have = {tuple(q[:2]): q for q in now["lips"]}
            if any(q[:2] in have and have[q[:2]][3] != q[2] for q in g):
                continue
            for q in g:
                old = have.get(q[:2])
                have[q[:2]] = [q[0], q[1], round(low if old is None else 1.5 * old[2] + 1, 3), q[2]]
            lay = dict(now, lips=[have[k] for k in sorted(have)])
            got = look(lay)
            if got is None or got[1] < at[1]:
                continue
            lay, got = carve(lay, got)
            if got[1] >= ask and got[0] < at[0]:
                now, at = lower(lay, got)
                better = True
    if at[0] >= best:
        return None, f"{at[0]:.1f} g at the least"
    return (now, *at[:2]), "passes"


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="python -m loadpath.sheetmetal", description="Design a bent sheet metal part "
                                 "(docs/SHEETMETAL.md): the lightest that holds, as STEP and a flat pattern DXF.")
    ap.add_argument("spec", help="JSON: material, mounts, supports, loadCases")
    ap.add_argument("--out", default=".", help="folder for <spec name>.step, .dxf and .json")
    ap.add_argument("--layout", help="JSON of one layout to judge instead of searching")
    a = ap.parse_args(argv)
    spec, name = json.loads(Path(a.spec).read_text()), Path(a.spec).stem
    try:
        r = evaluate(spec, json.loads(a.layout), a.out, name) if a.layout else \
            design(spec, a.out, name, lambda text: print("  " + text))
    except ValueError as e:
        print(f"error: {e}")
        return 2
    (Path(a.out) / f"{name}.json").write_text(json.dumps(r, indent=1))
    print(f"{'passes' if r['passes'] else 'FAILS'}: {r['mass']:g} g, {r['thickness']:g} mm {r['material']}, margin "
          f"{r['margin']:g}, governed by {r['governs']}")
    for f in r["shop"]["findings"]:
        print(f"  {f['severity']} {f['rule']}: {f['message']}")
    return 0 if r["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
