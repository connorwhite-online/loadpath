"""
Can this shape be machined, moulded or bent from sheet? The rules a shop
holds a part to when it is not printed (dfm_reference has the printed ones).

    from loadpath.dfm_process import check
    check("case.step", "machining", material="6061-t6")["findings"]
    python -m loadpath.dfm_process case.step --process sheet --material 5052-h32

Reads the exact solid (STEP, build123d, OpenCascade), not a mesh: a corner
radius, a draft of half a degree and a bend's inside radius are all below
what a tessellation carries. `manufacture` holds the other half, the
constraints that keep a design being *generated* millable or mouldable;
this module judges a finished shape, whoever drew it.

Every number compared against is a row of LIMITS or a table beside it, with
its source and the day it was read (SOURCES). A figure no source gives is
not checked, and the report's `notChecked` says which. Two severities:
"limit" is past what the source calls feasible (or a shape the process cannot
make at all); "advice" is past what it recommends.

**Machining** (end mills and drills, any fixed tilt of the part, "3+2"). A
point can be cut when some tool direction reaches it: the surface does not
face away from the tool and the straight line back along it is clear. The
directions tried are the part's own (its plane normals and bore axes) and
the axes. What no direction reaches is an undercut. A sharp inside edge can
be cut only where one of its two faces is a floor to a flat end mill, so it
has to see out along that face's normal, with the other face not leaning
over it. Inside corner radii, slot width against depth, bore depth against
diameter, and walls are then read off the surfaces.

**Moulding**. Straight pull along one axis (given, or the one that leaves the
least trapped, then the least undrafted). A point is trapped when the half
its normal belongs to cannot leave in a straight line. Draft is the exact
surface's angle to the pull, the needed draft grows with the wall's depth,
and ribs and bosses are read against the wall they stand on.

**Sheet**. The thickness is the one most of the surface measures. A solid that
is not one thickness is reported as not sheet and nothing else is judged.
Bends are inner cylinders; flanges, holes, notches and tabs are read in the
plane of the flat they lie in.

Assumed: walls are measured straight through, normal to the surface, and only
where the far side is within FACING of parallel (a wedge's tip is not a
wall). Reach is a line, not a cutter with a holder: the slot and corner rules
carry the cutter's size. Shop envelopes (bed, tonnage, tool length) are not
rules about the shape and are left out. No flat pattern is made.

Checked against (tests/test_dfm_process.py): closed-form solids for every
rule, one that breaks it and one that does not, and real parts pinned in
loadpath/evals/truth: each distinct solid of a sheet metal PC case comes out at the
thickness its maker lists; a drafted handheld housing's pull is found and its
3 degree walls pass; NIST's machined test parts have nothing out of reach.
Whether a shop would quote the same way has not been checked.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["check", "PROCESSES", "SOURCES", "LIMITS", "RESIN_WALLS", "BEND_RADIUS"]

SOURCES = {
    "hubs-cnc": {
        "title": "Protolabs Network (Hubs): How to design parts for CNC machining",
        "url": "https://www.hubs.com/knowledge-base/how-design-parts-cnc-machining/", "accessed": "2026-12-31"},
    "protolabs-milling": {
        "title": "Protolabs: Design guidelines, CNC milling",
        "url": "https://www.protolabs.com/services/cnc-machining/cnc-milling/design-guidelines/",
        "accessed": "2026-12-31"},
    "protolabs-draft": {
        "title": "Protolabs: Draft angle guidelines for injection molding",
        "url": "https://www.protolabs.com/injection-molding/fundamentals-of-molding/draft", "accessed": "2026-12-31"},
    "protolabs-walls": {
        "title": "Protolabs: Injection molding wall thickness guidelines",
        "url": "https://www.protolabs.com/resources/design-tips/improving-part-design-with-uniform-wall-thickness/",
        "accessed": "2026-12-31"},
    "protolabs-sheet": {
        "title": "Protolabs: Design guidelines for sheet metal fabrication",
        "url": "https://www.protolabs.com/services/sheet-metal-fabrication/design-guidelines/",
        "accessed": "2026-12-31"},
    "protolabs-bends": {
        "title": "Protolabs: Sheet metal bend radius guidelines",
        "url": "https://www.protolabs.com/resources/design-tips/the-basics-of-bend-radii-in-sheet-metal/",
        "accessed": "2026-12-31"},
    "aluminium-bends": {
        "title": "Aircraft Spruce catalogue p. 41: Approximate minimum radius for 90 degree cold bend",
        "url": "https://www.aircraftspruce.com/pdf/2026Individual/Cat26041.pdf", "accessed": "2026-12-31"},
    "geometry": {"title": "follows from the process, no figure", "url": "", "accessed": "2026-12-31"},
}

# rule -> (what it reads, "limit" figure or None, "advice" figure or None, source).
# Lengths mm, angles degrees, ratios plain; "t" is the sheet's thickness.
LIMITS = {
    "machining": {
        "undercut": ("surface no straight tool reaches", None, None, "geometry"),
        "sharp-corner": ("inside edge no end mill can leave sharp", None, None, "protolabs-milling"),
        "corner-radius": ("wall height / inside corner radius", 60.0, 3.0, "hubs-cnc"),
        "cavity-depth": ("cavity depth / width", 30.0, 4.0, "hubs-cnc"),
        "hole-depth": ("bore depth / diameter", 40.0, 4.0, "hubs-cnc"),
        "hole-diameter": ("bore diameter", 1.0, 2.5, "hubs-cnc"),
        "wall-metal": ("wall thickness", 0.5, 0.8, "hubs-cnc"),
        "wall-plastic": ("wall thickness", 1.0, 1.5, "hubs-cnc"),
    },
    "moulding": {
        "undercut": ("surface trapped in a straight-pull mould", None, None, "geometry"),
        "draft": ("draft", 0.5, 1.0, "protolabs-draft"),
        "draft-per-depth": ("degrees of draft per mm of wall depth", None, 1.0 / 25.4, "protolabs-draft"),
        "wall": ("wall thickness, by resin (RESIN_WALLS)", None, None, "protolabs-walls"),
        "rib": ("rib or boss wall / the wall it stands on", None, 0.6, "protolabs-walls"),
    },
    "sheet": {
        "not-sheet": ("one thickness throughout", None, None, "protolabs-sheet"),
        "thickness": ("sheet thickness", (0.609, 6.35), None, "protolabs-sheet"),
        "sharp-bend": ("fold with no inside radius", None, None, "protolabs-bends"),
        "bend-radius": ("inside bend radius", 0.25, None, "protolabs-bends"),
        "bend-cracking": ("inside bend radius / t, by alloy (BEND_RADIUS)", None, None, "aluminium-bends"),
        "bend-radii": ("different inside radii in one part", None, 1, "protolabs-sheet"),
        "flange": ("flange length / t", 4.0, None, "protolabs-sheet"),
        "hole-diameter": ("hole width / t", 1.0, None, "protolabs-sheet"),
        "hole-edge": ("hole to edge", None, (0.914, 1.574, 3.175), "protolabs-sheet"),
        "hole-bend": ("hole to bend / t", None, 4.0, "protolabs-sheet"),
        "notch": ("notch width", None, (1.0, 1.016), "protolabs-sheet"),
        "tab": ("tab width", None, (2.0, 3.2), "protolabs-sheet"),
    },
}
# sharp-corner: "Sharp inside corners on a part will be radiused (rounded) as a natural result": made, not as drawn.
# corner-radius: advice "1/3 times cavity depth (or larger)"; limit from "tool diameter-to-cavity depth ratio of
#   up to 30:1", a corner's cutter being twice its radius. hole-depth: 4 recommended, 10 typical, 40 feasible.
# draft: "0.5 degrees on all vertical faces is strongly advised; 1 to 2 works very well in most situations",
#   "1 degree of draft per 1 inch of cavity depth".
# hole-edge: (thickness up to which the first distance holds, that distance, the distance above it).
# notch, tab: the greater of (times t, mm).
TEXTURE_DRAFT = {"smooth": 0.5, "pm-t1": 3.0, "pm-t2": 5.0}     # protolabs-draft: light, heavy bead blast

# Recommended wall by resin, mm (protolabs-walls, the page's inches).
RESIN_WALLS = {k: (round(a * 25.4, 3), round(b * 25.4, 3)) for k, (a, b) in {
    "abs": (0.045, 0.140), "acetal": (0.030, 0.120), "acrylic": (0.025, 0.500), "lcp": (0.030, 0.120),
    "long-fibre": (0.075, 1.000), "nylon": (0.030, 0.115), "polycarbonate": (0.040, 0.150),
    "polyester": (0.025, 0.125), "polyethylene": (0.030, 0.200), "pps": (0.020, 0.180),
    "polypropylene": (0.035, 0.150), "polystyrene": (0.035, 0.150), "polyurethane": (0.080, 0.750)}.items()}
RESIN_NAMES = {"pom": "acetal", "pmma": "acrylic", "pa": "nylon", "pa6": "nylon", "pa66": "nylon", "pc": "polycarbonate",
               "pbt": "polyester", "pet": "polyester", "pe": "polyethylene", "hdpe": "polyethylene",
               "ldpe": "polyethylene", "pp": "polypropylene", "ps": "polystyrene", "pu": "polyurethane"}

# Least inside radius / t for a 90 degree cold bend (aluminium-bends): thickness in inches -> (least, "use smaller
# radius with extreme caution"). The 6061 row is printed -T6 with the table's note 2.
_GAUGE = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 3 / 16, 1 / 4)
BEND_RADIUS = {
    "5052-h32": ((0, 0), (0, 0), (0, 0), (0, 1), (0, 1), (0.5, 1.5)),
    "5052-h34": ((0, 0), (0, 0), (0, 1), (0.5, 1.5), (1, 2), (1.5, 3)),
    "3003-h14": ((0, 0), (0, 0), (0, 0), (0, 1), (0, 1), (0.5, 1.5)),
    "6061-t6": ((0, 1), (0.5, 1.5), (1, 2), (1.5, 3), (2, 4), (3, 4)),
}

PROCESSES = tuple(LIMITS)
_ALIAS = {"milling": "machining", "cnc": "machining", "machined": "machining", "molding": "moulding",
          "injection-moulding": "moulding", "injection-molding": "moulding", "sheet-metal": "sheet"}

# How the shape is read; none of these is a manufacturing limit.
SAMPLES = 24                 # points a face is judged on
FACING = math.cos(math.radians(20.0))    # a wall's two sides, a slot's two sides: within this of parallel
SMOOTH = math.sin(math.radians(3.0))     # faces meeting closer than this run into each other
LEVEL = math.sin(math.radians(0.05))     # a direction this close to in-plane is in-plane (STEP round-off)
EVEN = 1e-3                  # a figure met to a part in a thousand is met
SAME = 0.02                  # two lengths this near, relative, are one (a CAD thickness against its own offset)
SHEET_SHARE = 0.95           # volume its two skins must account for to call a solid sheet


# ---- the solid ---------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-300)


def _xyz(p):
    return np.array([p.X(), p.Y(), p.Z()])


class _Face:
    """One face: its surface, points spread over it with exact outward normals, and its edges."""

    def __init__(self, index, face):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
        from OCP.TopAbs import TopAbs_REVERSED

        self.index, self.face = index, face
        self.surf = a = BRepAdaptor_Surface(face)
        self.sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
        self.area, self.links = 0.0, []
        self.P = self.N = np.zeros((0, 3))
        self.flat = None
        kind = a.GetType()
        self.kind = {GeomAbs_Plane: "plane", GeomAbs_Cylinder: "cylinder"}.get(kind, "other")
        if self.kind == "cylinder":
            c = a.Cylinder()
            self.r, self.p, self.d = float(c.Radius()), _xyz(c.Axis().Location()), _xyz(c.Axis().Direction())
            self.span = abs(a.LastUParameter() - a.FirstUParameter())

    def at(self, u, v):
        """Point and outward unit normal, (None, None) where the surface has none (a cone's tip)."""
        from OCP.gp import gp_Pnt, gp_Vec
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        self.surf.D1(float(u), float(v), p, du, dv)
        n = du.Crossed(dv)
        if not n.Magnitude() > 1e-12 * max(1.0, du.Magnitude() * dv.Magnitude()):
            return None, None
        # an adaptor on a mirrored placement hands back a left-handed frame; D1 follows it, so the sign holds
        return _xyz(p), self.sign * _unit(_xyz(n))

    @property
    def hollow(self):
        """A cylinder whose material is outside it (a bore, an inside corner)."""
        x = self.P - self.p
        x -= np.outer(x @ self.d, self.d)
        return bool(np.median(np.einsum("ij,ij->i", x, self.N)) < 0)


class _Link:
    """An edge between two faces, read at its middle: the point, its tangent, both outward normals, and whether
    the material folds inwards there (+1 an inside edge, -1 an outside one, 0 smooth)."""

    def __init__(self, faces, p, t, n, turn, ends, straight):
        self.faces, self.p, self.t, self.n, self.turn = faces, p, t, n, turn
        self.ends, self.straight = ends, straight

    def other(self, i):
        return self.faces[1] if self.faces[0] == i else self.faces[0]


class _Solid:
    def __init__(self, src, part=None, tolerance=None):
        shape = self._read(src, part)
        from .breptess import tessellate
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        box = Bnd_Box()
        BRepBndLib.Add_s(shape, box)
        size = math.dist(_xyz(box.CornerMin()), _xyz(box.CornerMax()))
        self.size = size
        # chord error only places the far side of a wall; the surfaces themselves are read exactly
        self.tol = tolerance or max(0.005, 2e-5 * size)
        self.mesh, self.owner, faces = tessellate(shape, self.tol, 0.2)
        if len(self.mesh.faces) == 0:
            raise ValueError("the solid has no surfaces")
        self.volume = abs(float(self.mesh.volume))
        self.faces = [_Face(i, f) for i, f in enumerate(faces)]
        self.normals = np.array(self.mesh.face_normals)
        self._sample()
        self._edges()
        self._ray = self.mesh.ray

    @staticmethod
    def _read(src, part):
        import os

        from .exterior import _occ_shape
        from .stepparts import StepPart, choose, parts_in, solids_of
        if isinstance(src, StepPart):
            shape = src.shape
        elif isinstance(src, (str, os.PathLike)):
            if not str(src).lower().endswith((".step", ".stp")):
                raise ValueError(f"{src}: these checks read exact surfaces, so give a STEP file, not a mesh")
            found = parts_in(src)
            if isinstance(part, int) and len(found) > 1:
                raise ValueError(f"{src}: name a part of this assembly: " + ", ".join(p.name for p in found[:20]))
            chosen = choose(found, None if isinstance(part, int) else part, os.path.basename(str(src)))
            if len(chosen) != 1:
                raise ValueError(f"{src}: name one part, these rules are about one piece")
            shape = chosen[0].shape
        else:
            shape = _occ_shape(src)
            if shape is None:
                raise ValueError(f"{type(src).__name__} is not a STEP file or an exact solid")
        solids = solids_of(shape)
        if isinstance(part, int) and 0 <= part < len(solids):
            return solids[part]
        if len(solids) != 1:
            raise ValueError(f"expected one solid, found {len(solids)}: give part=0 to {len(solids) - 1}")
        return solids[0]

    def _sample(self):
        """Points over each face's own triangles, lifted onto its exact surface through the parameters."""
        from OCP.BRep import BRep_Tool
        from OCP.TopLoc import TopLoc_Location
        areas = self.mesh.area_faces
        for f in self.faces:
            f.area = float(areas[self.owner == f.index].sum())
            tri = BRep_Tool.Triangulation_s(f.face, TopLoc_Location())
            if tri is None or not tri.HasUVNodes() or tri.NbTriangles() == 0:
                continue
            uv = np.array([(q.X(), q.Y()) for q in map(tri.UVNode, range(1, tri.NbNodes() + 1))])
            T = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
            X = np.array([[q.X(), q.Y(), q.Z()] for q in map(tri.Node, range(1, tri.NbNodes() + 1))])[T]
            w = np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
            if w.sum() <= 0:
                continue
            rng = np.random.default_rng(f.index)
            pick = np.searchsorted(np.cumsum(w) / w.sum(), (np.arange(SAMPLES) + 0.5) / SAMPLES).clip(0, len(w) - 1)
            b = rng.dirichlet((2.0, 2.0, 2.0), SAMPLES)      # away from the triangle's rim
            Q = [f.at(*(bi @ uv[T[k]])) for k, bi in zip(pick, b)]
            good = [q[0] is not None for q in Q]
            Q = [q for q in Q if q[0] is not None]
            if Q:
                n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])[pick] / w[pick][:, None]
                n, on = n[good], np.einsum("ij,ijk->ik", b, X[pick])[good]
                n *= np.where(np.einsum("ij,ij->i", n, [q[1] for q in Q]) < 0, -1.0, 1.0)[:, None]
                f.flat = on, n
                f.P, f.N = np.array([q[0] for q in Q]), np.array([q[1] for q in Q])

    def _edges(self):
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GeomAbs import GeomAbs_Line
        from OCP.gp import gp_Pnt, gp_Vec
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
        from OCP.TopExp import TopExp_Explorer

        from .breptess import _as, _ShapeIndex
        number, uses = _ShapeIndex(), {}
        for f in self.faces:
            ex = TopExp_Explorer(f.face, TopAbs_EDGE)
            while ex.More():
                e = _as("Edge", ex.Current())
                ex.Next()
                if not BRep_Tool.Degenerated_s(e):
                    uses.setdefault(number(e), []).append((f, e))
        self.links = []
        for pair in uses.values():
            if len(pair) != 2 or pair[0][0] is pair[1][0]:
                continue
            (fa, ea), (fb, eb) = pair
            c = BRepAdaptor_Curve(ea)
            lo, hi = c.FirstParameter(), c.LastParameter()
            mid = 0.5 * (lo + hi)
            p, t = gp_Pnt(), gp_Vec()
            c.D1(mid, p, t)
            n = []
            for f, e in pair:
                pc = BRep_Tool.CurveOnSurface_s(e, f.face, 0.0, 0.0)
                if pc is None:
                    break
                q = pc.Value(mid)
                n.append(f.at(q.X(), q.Y())[1])
            if len(n) != 2 or n[0] is None or n[1] is None or t.Magnitude() < 1e-12:
                continue
            tangent = _unit(_xyz(t))
            # a face lies to the left of its boundary, seen from outside
            into = np.cross(n[0], tangent if ea.Orientation() != TopAbs_REVERSED else -tangent)
            s = float(into @ n[1])
            link = _Link((fa.index, fb.index), _xyz(p), tangent, n, 0 if abs(s) < SMOOTH else int(np.sign(s)),
                         (_xyz(c.Value(lo)), _xyz(c.Value(hi))), c.GetType() == GeomAbs_Line)
            self.links.append(link)
            fa.links.append(link)
            fb.links.append(link)

    # rays

    def cast(self, P, D):
        """First hit of each ray: distance (inf when it leaves) and the triangle it meets (-1)."""
        P, D = np.atleast_2d(P), np.broadcast_to(D, np.atleast_2d(P).shape)
        t = np.full(len(P), np.inf)
        if len(P) == 0:
            return t, np.zeros(0, int)
        hit = np.asarray(self._ray.intersects_first(P, D))
        ok = hit >= 0
        a, n = self.mesh.triangles[hit[ok], 0], self.normals[hit[ok]]
        t[ok] = np.einsum("ij,ij->i", a - P[ok], n) / np.where(np.abs(q := np.einsum("ij,ij->i", D[ok], n)) < 1e-12,
                                                             1e-12, q)
        return t, hit

    def gap(self, f, inward):
        """Per sample of a face, the distance to the facing surface through the material (a wall) or across the
        void (a slot), and that surface's face; nan and -1 where what is there does not face it, or where the
        space between is narrower some other way (from the end of a rib one looks down its length): a ball as wide
        as the distance has to fit between the two, tried with rays across its middle."""
        step = 4 * self.tol
        D = -f.N if inward else f.N
        t, hit = self.cast(f.P + step * D, D)
        ok = hit >= 0
        ok[ok] = np.abs(np.einsum("ij,ij->i", self.normals[hit[ok]], f.N[ok])) > FACING
        k = np.flatnonzero(ok)
        if len(k):
            mid, half = f.P[k] + 0.5 * (t[k] + step)[:, None] * D[k], 0.5 * (t[k] + step)
            x = np.cross(D[k], np.eye(3)[np.argmin(np.abs(D[k]), axis=1)])
            x /= np.linalg.norm(x, axis=1)[:, None]
            y = np.cross(D[k], x)
            for a in np.arange(8) * math.pi / 4:
                side, _ = self.cast(mid, math.cos(a) * x + math.sin(a) * y)
                ok[k[side < half * (1 - SAME) - 2 * self.tol]] = False
        return np.where(ok, t + step, np.nan), np.where(ok, self.owner[hit], -1)

    def sees(self, P, N, d, flat=None):
        """Whether a tool or a mould half leaves each point in a straight line along d. `flat`: the points on the
        mesh's facets that P was lifted from, and the facets' normals."""
        ok = N @ d >= -LEVEL
        t, _ = self.cast(P[ok] + 4 * self.tol * N[ok], d)
        if flat is not None:
            # a point of the exact surface can lie just inside the facets of a small fillet, whose own wall then stops
            # the ray at once: ask such a point again from the facet it was lifted off. Facets turn 0.2 rad at most
            # from one to the next, so one `tol` off the surface is met within about tol / 0.2^2
            again = np.flatnonzero(ok)[t < 25 * self.tol]
        ok[ok] = np.isinf(t)
        if flat is not None and len(again):
            Q, n = flat[0][again], flat[1][again]
            t, _ = self.cast(Q + 4 * self.tol * n, d)
            ok[again] = np.isinf(t) & (n @ d >= -LEVEL)
        return ok


def _spread(X, d):
    x = np.asarray(X) @ d
    return float(x.max() - x.min()) if len(x) else 0.0


def _ends(f):
    """Points round a face's boundary (its edges' ends and middles)."""
    return np.array([q for k in f.links for q in (*k.ends, k.p)]).reshape(-1, 3)


def _reach(f, d):
    """How far a face runs along d."""
    return _spread(np.vstack([_ends(f), f.P]), d)


class _Report:
    def __init__(self, process):
        self.process, self.rows, self.checked, self.skipped = process, [], [], {}

    def ran(self, *rules):
        self.checked += rules

    def skip(self, rule, why):
        self.skipped[rule] = why

    def add(self, rule, severity, value, limit, at, faces, message):
        self.rows.append({"rule": rule, "severity": severity, "value": None if value is None else round(float(value), 3),
                          "limit": limit, "at": [round(float(x), 2) for x in at],
                          "faces": sorted({int(i) for i in faces}),
                          "message": message, "source": LIMITS[self.process][rule][3]})

    def grade(self, rule, value, at, faces, message, low=False):
        """Against the rule's own figures: more is worse, or less is with `low`."""
        _, hard, soft, _ = LIMITS[self.process][rule]
        for severity, lim in (("limit", hard), ("advice", soft)):
            if lim is not None and ((value < lim * (1 - EVEN)) if low else (value > lim * (1 + EVEN))):
                self.add(rule, severity, value, lim, at, faces, message.format(lim=lim))
                return

    def done(self, **more):
        self.rows.sort(key=lambda r: (r["severity"] != "limit", r["rule"]))
        used = {r["source"] for r in self.rows} | {LIMITS[self.process][k][3] for k in self.checked}
        counts = {}
        for r in self.rows:
            counts.setdefault(r["rule"], {"limit": 0, "advice": 0})[r["severity"]] += 1
        return {"process": self.process, "makeable": not any(r["severity"] == "limit" for r in self.rows), **more,
                "counts": counts, "findings": self.rows, "checked": self.checked, "notChecked": self.skipped,
                "sources": {k: SOURCES[k] for k in sorted(used)}}


# ---- machining ---------------------------------------------------------------------

def _directions(solid):
    """Ways a tool could point at this part: the axes, its plane normals and its cylinders' axes, largest faces
    first, both ways round, no two within a degree."""
    out = [s * np.eye(3)[a] for a in range(3) for s in (1.0, -1.0)]
    for f in sorted(solid.faces, key=lambda f: -f.area):
        if f.kind == "other" or len(f.P) == 0:
            continue
        d = f.N[0] if f.kind == "plane" else f.d
        for s in (1.0, -1.0):
            if max(float(q @ d) * s for q in out) < math.cos(math.radians(1.0)):
                out.append(s * d)
    return np.array(out)


def _bores(solid):
    """Whole cylindrical holes: [(faces, radius, axis point, direction, low end, high end)]. Pieces of one bore
    split by CAD seams or slots are put back together; a bore is whole when its pieces go more than half way
    round, so a drill of its size is held by it."""
    rows = []
    for f in solid.faces:
        if f.kind != "cylinder" or len(f.P) == 0 or not f.hollow:
            continue
        X = np.vstack([_ends(f), f.P])
        for b in rows:
            off = f.p - b["p"]
            if (abs(f.r - b["r"]) < SAME * b["r"] and abs(f.d @ b["d"]) > 1 - 1e-6
                    and np.linalg.norm(off - (off @ b["d"]) * b["d"]) < SAME * b["r"]):
                x = (X - b["p"]) @ b["d"]
                if x.min() < b["hi"] + b["r"] and x.max() > b["lo"] - b["r"]:
                    b["faces"].append(f)
                    b["lo"], b["hi"] = min(b["lo"], x.min()), max(b["hi"], x.max())
                    break
        else:
            x = (X - f.p) @ f.d
            rows.append({"r": f.r, "p": f.p, "d": f.d, "lo": x.min(), "hi": x.max(), "faces": [f]})
    for b in rows:
        length = max(b["hi"] - b["lo"], 1e-9)
        b["turn"] = sum(f.area for f in b["faces"]) / (b["r"] * length)
    return [b for b in rows if b["turn"] > math.pi * (1 + SAME)], [b for b in rows if b["turn"] <= math.pi * (1 + SAME)]


def _machining(solid, material):
    rep = _Report("machining")
    faces = [f for f in solid.faces if len(f.P)]
    dirs = _directions(solid)
    P, N = np.vstack([f.P for f in faces]), np.vstack([f.N for f in faces])
    which = np.repeat(np.arange(len(faces)), [len(f.P) for f in faces])
    seen = np.array([solid.sees(P, N, d) for d in dirs])
    # a face is cut in one setup when the whole of it is
    whole = np.array([np.bincount(which, ~row, len(faces)) == 0 for row in seen])
    reached = seen.any(0)
    index = {f.index: i for i, f in enumerate(faces)}

    rep.ran("undercut")
    for i, f in enumerate(faces):
        miss = ~reached[which == i]
        if miss.any():
            rep.add("undercut", "limit", miss.mean() * f.area, 0.0, f.P[miss][0], [f.index],
                    f"about {miss.mean() * f.area:.3g} mm2 of this face cannot be reached by a straight tool from any "
                    f"of {len(dirs)} directions: open it up, or split the part")

    rep.ran("sharp-corner")
    for k in solid.links:
        if k.turn != 1:
            continue
        lean = float(k.n[0] @ k.n[1])
        p = k.p + 4 * solid.tol * (k.n[0] + k.n[1])
        ok = lean > -LEVEL and any(np.isinf(solid.cast(p, n)[0][0]) for n in k.n)
        if not ok:
            h = float(np.linalg.norm(k.ends[1] - k.ends[0])) if k.straight else 0.0
            rep.add("sharp-corner", "advice", 0.0, round(h / 3, 2) or None, k.p, k.faces,
                    "a sharp inside edge: the cutter will leave its own radius here" +
                    (f", R{h / 60:.2g} at the very least for {h:.3g} mm of height. Draw R{h / 3:.2g} or more, or relieve "
                     "the corner if something square sits in it" if h else ""))

    def height(f, d):
        """The depth a cutter pointing along d hangs down this face, halved when it can come from both ends."""
        both = seen[:, which == index[f.index]]
        up, down = (both[int(np.argmax(dirs @ (s * d)))].all() for s in (1, -1))
        return _reach(f, d) / (2 if up and down else 1), up or down

    bores, arcs = _bores(solid)
    rep.ran("corner-radius")
    for b in arcs:
        f = b["faces"][0]
        h, open_ = height(f, b["d"])
        # cut along its axis; a round that a tool sees from the side is a floor's, swept by a ball of its size
        if not open_ or any(whole[i, index[f.index]] for i in range(len(dirs)) if abs(dirs[i] @ b["d"]) < SMOOTH):
            continue
        if b["turn"] < SMOOTH:
            continue
        rep.grade("corner-radius", h / b["r"], f.P[0], [q.index for q in b["faces"]],
                  f"inside corner R{b['r']:.3g} is {h:.3g} mm deep, {h / b['r']:.1f} times its radius ({{lim:g}}): "
                  f"use R{h / 3:.2g} or more")

    rep.ran("cavity-depth")
    done = set()
    for f in faces:
        if f.kind != "plane":
            continue
        w, far = solid.gap(f, inward=False)
        ok = far >= 0
        if not ok.any():
            continue
        g = int(np.bincount(far[ok]).argmax())
        if (g, f.index) in done or g == f.index:
            continue
        done.add((f.index, g))
        mine = ok & (far == g)
        width = float(np.median(w[mine]))
        # depth: the way in along which both walls are open, over the stretch where they face each other
        best = None
        for i, d in enumerate(dirs):
            if abs(d @ f.N[0]) > SMOOTH or not seen[i, which == index[f.index]][mine].all():
                continue
            h, _ = height(f, d)
            best = h if best is None else min(best, h)
        if best is not None:
            rep.grade("cavity-depth", best / width, f.P[mine][0], [f.index, g],
                      f"a cavity {width:.3g} mm wide is cut {best:.3g} mm deep, {best / width:.1f} times its width "
                      "({lim:g}): widen it or make it shallower")

    rep.ran("hole-depth", "hole-diameter")
    for b in bores:
        dia, deep = 2 * b["r"], b["hi"] - b["lo"]
        at, ids = b["p"] + b["hi"] * b["d"], [f.index for f in b["faces"]]
        more = " (10 is typical, past it special drills)" if deep / dia > 10 else ""
        rep.grade("hole-depth", deep / dia, at, ids,
                  f"bore {dia:.3g} mm is {deep:.3g} mm deep, {deep / dia:.1f} diameters ({{lim:g}}){more}")
        rep.grade("hole-diameter", dia, at, ids, f"bore {dia:.3g} mm is under {{lim:g}} mm", low=True)

    kind = "wall-plastic" if material in RESIN_WALLS or material in RESIN_NAMES else "wall-metal"
    rep.ran(kind)
    for a, b, t, at in _thin(solid, faces):
        rep.grade(kind, t, at, [a, b], f"wall {t:.2g} mm, under {{lim:g}}: it will chatter and bend under the cutter",
                  low=True)

    # fewest directions that between them cut every face that can be cut
    left, setups = whole.any(0), []
    while left.any():
        i = int(np.argmax((whole & left).sum(1)))
        setups.append(dirs[i])
        left = left & ~whole[i]
    return rep.done(setups=[[round(float(x), 4) + 0.0 for x in d] for d in setups])


def _thin(solid, faces):
    """Each wall once: (face, face behind it, least thickness, where)."""
    out = {}
    for f in faces:
        t, far = solid.gap(f, inward=True)
        for g in np.unique(far[far >= 0]):
            i = int(np.nanargmin(np.where(far == g, t, np.nan)))
            key = (min(f.index, int(g)), max(f.index, int(g)))
            if key not in out or t[i] < out[key][0]:
                out[key] = float(t[i]), f.P[i]
    return [(a, b, t, at) for (a, b), (t, at) in out.items()]


# ---- moulding ----------------------------------------------------------------------

def _trapped(solid, f, pull):
    """Per sample: neither half of the mould can leave it in a straight line."""
    return ~(solid.sees(f.P, f.N, pull, f.flat) | solid.sees(f.P, f.N, -pull, f.flat))


def _moulding(solid, material, pull, finish):
    rep = _Report("moulding")
    faces = [f for f in solid.faces if len(f.P)]
    if finish not in TEXTURE_DRAFT:
        raise ValueError(f"finish {finish!r}: one of {', '.join(TEXTURE_DRAFT)}")

    def score(d):
        bad = [_trapped(solid, f, d).mean() * f.area for f in faces]
        upright = sum(f.area * (np.abs(f.N @ d) < math.sin(math.radians(0.5))).mean() for f in faces)
        # trapped area to a thousandth of the part's, so sampling noise does not outvote the draft
        return round(sum(bad) / solid.mesh.area, 3), upright
    if pull is None:
        dirs = _directions(solid)[::2][:12]
        pull = min(dirs, key=score)
    pull = _unit(pull)

    rep.ran("undercut", "draft", "draft-per-depth")
    side = [d for d in _directions(solid) if abs(d @ pull) < SMOOTH]
    per_mm = LIMITS["moulding"]["draft-per-depth"][2]
    least, usual = max(LIMITS["moulding"]["draft"][1], TEXTURE_DRAFT[finish]), LIMITS["moulding"]["draft"][2]
    for f in faces:
        stuck = _trapped(solid, f, pull)
        if stuck.any():
            slide = any(solid.sees(f.P[stuck], f.N[stuck], d).all() for d in side)
            area = stuck.mean() * f.area
            rep.add("undercut", "advice" if slide else "limit", area, 0.0, f.P[stuck][0], [f.index],
                    f"about {area:.3g} mm2 is trapped along the pull: " +
                    ("a side action can release it, at the cost of one" if slide else
                     "no side action straight across the pull releases it either"))
        free = ~stuck
        if not free.any():
            continue
        angle = np.degrees(np.arcsin(np.clip(np.abs(f.N[free] @ pull), 0, 1)))
        # a wall is a face the mould slides along; a curved face turns through upright at its parting line
        if f.kind != "plane" and np.percentile(angle, 90) > 10.0:
            continue
        a, deep = float(np.median(angle)), _reach(f, pull)
        if a > 45.0 or deep < 8 * solid.tol:
            continue
        at = f.P[free][int(np.argmin(angle))]
        want = max(usual, least, per_mm * deep)
        if a < least - 0.01:
            rep.add("draft", "limit", a, least, at, [f.index],
                    f"{a:.2f} degrees of draft on a wall {deep:.3g} mm deep: {least:g} is the least"
                    + (f" for a {finish} texture" if finish != "smooth" else ""))
        elif a < want - 0.01:
            rule = "draft-per-depth" if want > max(usual, least) else "draft"
            rep.add(rule, "advice", a, round(want, 2), at, [f.index],
                    f"{a:.2f} degrees of draft on a wall {deep:.3g} mm deep: {want:.2g} releases well")

    walls = {f.index: solid.gap(f, inward=True) for f in faces}
    thick = {i: float(np.nanmedian(t)) for i, (t, _) in walls.items() if np.isfinite(t).any()}
    resin = RESIN_NAMES.get(material, material)
    if resin in RESIN_WALLS:
        lo, hi = RESIN_WALLS[resin]
        rep.ran("wall")
        for f in faces:
            t, far = walls[f.index]
            if not np.isfinite(t).any():
                continue
            i, j = int(np.nanargmin(t)), int(np.nanargmax(t))
            if t[i] < lo * (1 - EVEN):
                rep.add("wall", "advice", t[i], lo, f.P[i], [f.index, far[i]],
                        f"wall {t[i]:.2f} mm, under the {lo:g} mm recommended for {resin}: it may not fill")
            if t[j] > hi * (1 + EVEN) and thick[f.index] > hi:
                rep.add("wall", "advice", t[j], hi, f.P[j], [f.index, far[j]],
                        f"{t[j]:.2f} mm thick, over the {hi:g} mm recommended for {resin}: it will sink or void; "
                        "core it out")
    else:
        rep.skip("wall", f"no sourced wall range for {material or 'an unnamed resin'}: give one of "
                         + ", ".join(sorted(RESIN_WALLS)))

    rep.ran("rib")
    for (a, b), base in _ribs(solid, walls).items():
        if a not in thick or base not in thick:
            continue
        rep.grade("rib", thick[a] / thick[base], solid.faces[a].P[0], [a, b, base],
                  f"a rib or boss {thick[a]:.2f} mm thick on a {thick[base]:.2f} mm wall is "
                  f"{thick[a] / thick[base]:.0%} of it ({{lim:.0%}}): it will sink on the far side")
    return rep.done(pull=[round(float(x), 4) + 0.0 for x in pull])


def _feet(solid, i):
    """Flat faces a wall stands on: across an inside edge, or across the fillet that softens it."""
    out = set()
    for k in solid.faces[i].links:
        j = k.other(i)
        g = solid.faces[j]
        if k.turn == 1 and g.kind == "plane":
            out.add(j)
        elif k.turn == 0 and len(g.P) and not (g.kind == "plane"):
            # over a fillet: the next face on, if the two turn inwards between them
            for m in g.links:
                q = m.other(j)
                if q != i and m.turn == 0 and solid.faces[q].kind == "plane":
                    n = m.n[m.faces.index(q)]
                    mine = k.n[k.faces.index(i)]
                    if abs(n @ mine) < 0.5 and (m.p - k.p) @ mine > 0:
                        out.add(q)
    return out


def _ribs(solid, walls):
    """{(side, other side): the flat it stands on} for walls that rise from one flat on both sides, taller than
    they are thick (a lower one is a pad: the wall rule reads it). The edge of a box is not one: outside, its wall
    runs on past the floor."""
    found = {}
    for i, (t, far) in walls.items():
        if not (far >= 0).any():
            continue
        j = int(np.bincount(far[far >= 0]).argmax())
        key = (min(i, j), max(i, j))
        if key in found:
            continue
        f, g = solid.faces[i], solid.faces[j]
        thick = float(np.nanmedian(t))
        # a boss stands on the wall all round, so its outside (facing itself, or the bore in it) is enough
        boss = f.kind == "cylinder" and not f.hollow and f.span > math.pi and (
            i == j or (g.kind == "cylinder" and g.hollow and abs(g.d @ f.d) > 1 - 1e-6))
        a = _feet(solid, i)
        b = a if boss else _feet(solid, j)
        for p in a:
            fp = solid.faces[p]
            n = fp.N[0]
            if np.abs(f.N @ n).max() > 0.5 or _reach(f, n) <= thick:
                continue
            for q in b:
                fq = solid.faces[q]
                if p == q or (n @ fq.N[0] > 1 - 1e-6 and abs((fp.P[0] - fq.P[0]) @ n) < 4 * solid.tol):
                    found.setdefault(key, []).append(p)
    # where two ribs cross, each also rises from the other's side: the wall they both stand on is the one that sinks
    ribs = {i for key in found for i in key}
    return {key: next(p for p in on if p not in ribs) for key, on in found.items() if any(p not in ribs for p in on)}


# ---- sheet -------------------------------------------------------------------------

class _Flat:
    """A planar skin face in its own plane: outline and cutouts as shapely polygons."""

    def __init__(self, f):
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
        from OCP.GCPnts import GCPnts_TangentialDeflection
        from OCP.TopAbs import TopAbs_REVERSED, TopAbs_WIRE
        from OCP.TopExp import TopExp_Explorer
        from shapely.geometry import Polygon

        from .breptess import _as
        self.f, self.n = f, f.N[0]
        self.x = _unit(np.cross(self.n, np.eye(3)[int(np.argmin(np.abs(self.n)))]))
        self.y, self.o = np.cross(self.n, self.x), f.P[0]
        outer, loops = BRepTools.OuterWire_s(f.face), []
        wx = TopExp_Explorer(f.face, TopAbs_WIRE)
        while wx.More():
            w = _as("Wire", wx.Current())
            wx.Next()
            pts = []
            ex = BRepTools_WireExplorer(w, f.face)
            while ex.More():
                e = ex.Current()
                ex.Next()
                if BRep_Tool.Degenerated_s(e):
                    continue
                cut = GCPnts_TangentialDeflection(BRepAdaptor_Curve(e), 0.03, 0.002)
                run = [_xyz(cut.Value(i)) for i in range(1, cut.NbPoints() + 1)]
                pts += (run[::-1] if e.Orientation() == TopAbs_REVERSED else run)[:-1]
            if len(pts) > 2:
                loops.append((w.IsSame(outer), Polygon(self.to(pts)).buffer(0)))
        self.outline = max((p for _, p in loops), key=lambda p: p.area)
        self.holes = [p for _, p in loops if p is not self.outline and p.area > 0]

    def to(self, X):
        X = np.atleast_2d(X) - self.o
        return np.column_stack([X @ self.x, X @ self.y])

    def back(self, q):
        return self.o + q[0] * self.x + q[1] * self.y


def _slim(poly):
    """The narrow side of a cutout's tightest rectangle."""
    r = np.array(poly.minimum_rotated_rectangle.exterior.coords)
    return float(np.linalg.norm(np.diff(r, axis=0), axis=1)[:2].min())


def _pieces(g):
    return [p for p in getattr(g, "geoms", [g]) if p.area > 0]


def _sheet(solid, material):
    from shapely.geometry import LineString, Point

    rep = _Report("sheet")
    faces = {f.index: f for f in solid.faces if len(f.P)}
    walls = {i: solid.gap(f, inward=True) for i, f in faces.items()}
    med = {i: float(np.nanmedian(t)) for i, (t, _) in walls.items() if np.isfinite(t).any()}
    # the thickness most of the surface measures, weighing a wall by its area
    if not med:
        raise ValueError("no part of this solid has two facing sides")
    order = sorted(med, key=med.get)
    best = max(order, key=lambda i: sum(faces[j].area for j in order if abs(med[j] - med[i]) < SAME * med[i]))
    best = max((i for i in med if abs(med[i] - med[best]) < SAME * med[best]),
               key=lambda i: (faces[i].kind == "plane", faces[i].area))    # a flat's is exact, not a chord's
    t = med[best]
    skin = {i for i in med if abs(med[i] - t) < SAME * t + 2 * solid.tol}
    share = 0.5 * t * sum(faces[i].area for i in skin) / solid.volume
    rep.ran("not-sheet")
    if abs(share - 1) > 1 - SHEET_SHARE:
        odd = max((i for i in faces if i not in skin), key=lambda i: faces[i].area, default=best)
        rep.add("not-sheet", "limit", share, SHEET_SHARE, faces[odd].P[0], [odd],
                f"only {min(share, 1 / share):.0%} of the solid is a sheet {t:.3g} mm thick: it cannot be cut and bent "
                "from one sheet as drawn")
        return rep.done(thickness=round(t, 3))

    rep.ran("thickness")
    lo, hi = LIMITS["sheet"]["thickness"][1]
    if not lo * (1 - EVEN) <= t <= hi * (1 + EVEN):
        rep.add("thickness", "limit", t, [lo, hi], faces[best].P[0], [best], f"{t:.3g} mm sheet is outside {lo:g} to {hi:g} mm")

    # folds
    rep.ran("sharp-bend", "bend-radius", "bend-radii", "flange")
    for k in solid.links:
        if k.turn == 1 and set(k.faces) <= skin:
            rep.add("sharp-bend", "limit", 0.0, LIMITS["sheet"]["bend-radius"][1], k.p, k.faces,
                    "a fold with a sharp inside: a press brake's punch has a radius, draw it")
    bends = []
    # A fold runs out at the sheet's edges. Where the curve carries on smoothly round its own end instead, the surface
    # is pressed (a bead, a dimple): a forming tool made it, and the brake's rules do not read it.
    pressed = {k: [q for q in faces[k].links if q.turn == 0 and not q.straight and q.other(k) in skin] for k in skin}
    for i in skin:
        f = faces[i]
        if f.kind == "cylinder" and f.hollow and f.span < 2 * math.pi - 1e-3 and not pressed[i]:
            sides = [(k, k.other(i)) for k in f.links if k.turn == 0 and k.other(i) in skin and k.straight]
            if len(sides) >= 1:
                bends.append((f, sides))
    row = BEND_RADIUS.get(material)
    if row is None:
        rep.skip("bend-cracking", f"no sourced least bend radius for {material or 'an unnamed material'}: have "
                                  + ", ".join(BEND_RADIUS) + "; ask the mill for its figure")
    else:
        rep.ran("bend-cracking")
        least, safe = (float(np.interp(t / 25.4, _GAUGE, [q[c] for q in row])) for c in (0, 1))
    for f, _ in bends:
        rep.grade("bend-radius", f.r, f.P[0], [f.index], f"inside bend R{f.r:.3g} is under the smallest punch, {{lim:g}} mm",
                  low=True)
        if row is not None and f.r / t < safe * (1 - SAME):
            hard = f.r / t < least * (1 - SAME)
            rep.add("bend-cracking", "limit" if hard else "advice", f.r / t, round(least if hard else safe, 2), f.P[0],
                    [f.index], f"inside bend R{f.r:.3g} is {f.r / t:.2f} t; {material} {t:.3g} mm thick wants "
                               f"{least:.2g} to {safe:.2g} t or it cracks")
    radii = sorted({round(f.r, 2) for f, _ in bends})
    if len(radii) > 1:
        rep.grade("bend-radii", len(radii), bends[0][0].P[0], [f.index for f, _ in bends],
                  f"inside radii {', '.join(f'{r:g}' for r in radii)} mm in one part: one radius means one tool")

    folds = {}                                   # flat -> its edges that run into a bend
    for f, _ in bends:
        outer = {int(j) for j in walls[f.index][1] if j >= 0}
        for i in [f.index, *outer]:
            for k in faces[i].links if i in faces else ():
                j = k.other(i)
                if k.straight and j in skin and faces[j].kind == "plane":
                    folds.setdefault(j, []).append((k, f))
    for i, rows in folds.items():
        k, f = rows[0]
        # a flange hangs on one bend; between two bends it is a web
        if len({tuple(np.round(np.append(np.cross(q.t, faces[i].N[0]), 0), 3)) for q, _ in rows}) > 1 or len(rows) > 1:
            continue
        if solid.faces[i].N[0] @ (f.p - k.p) < 0:
            continue                             # its inner side only, so once
        across = _unit(np.cross(k.t, faces[i].N[0]))
        # bend angle from the two flats it joins; the length a brake bears on runs to the outside mould line
        other = [q.other(f.index) for q in f.links if q.straight and q.other(f.index) != i and q.other(f.index) in skin]
        turn = math.acos(float(np.clip(faces[i].N[0] @ faces[other[0]].N[0], -1, 1))) if other else f.span
        length = _reach(faces[i], across) + (f.r + t) * math.tan(min(turn, math.pi / 2) / 2)
        rep.grade("flange", length / t, faces[i].P[0], [i],
                  f"flange {length:.3g} mm is {length / t:.1f} times the thickness ({{lim:g}}): the die cannot hold it",
                  low=True)

    rep.ran("hole-diameter", "hole-edge", "hole-bend", "notch", "tab")
    upto, near, far_ = LIMITS["sheet"]["hole-edge"][2]
    margin = near if t <= upto else far_
    done = set()
    for i in sorted(skin, key=lambda i: -faces[i].area):
        f = faces[i]
        if f.kind != "plane" or i in done:
            continue
        done |= {i, *(int(j) for j in np.unique(walls[i][1]) if j >= 0)}
        flat = _Flat(f)
        bent = [LineString(flat.to(np.array(k.ends))) for k, _ in folds.get(i, [])]
        rim = flat.outline.exterior
        for b in bent:
            rim = rim.difference(b.buffer(0.05))
        rims = [Point(flat.to(q.p)[0]) for q in pressed[i]]
        for h in flat.holes:
            if any(h.exterior.distance(q) < 0.05 for q in rims):
                continue                         # a bead's foot, not a hole
            at, w = flat.back(h.centroid.coords[0]), _slim(h)
            rep.grade("hole-diameter", w / t, at, [i], f"a hole {w:.3g} mm across in {t:.3g} mm sheet ({{lim:g}} t is the least)",
                      low=True)
            gap = h.distance(rim)
            if gap < margin * (1 - EVEN):
                rep.add("hole-edge", "advice", gap, margin, at, [i],
                        f"{gap:.3g} mm from the hole to the edge, under {margin:g} mm: the edge will bulge")
            if bent:
                d = min(h.distance(b) for b in bent)
                rep.grade("hole-bend", d / t, at, [i], f"a hole {d:.3g} mm from a bend, {d / t:.1f} t ({{lim:g}} t): "
                                                       "it will be pulled out of round", low=True)
        for rule, sign in (("notch", 1), ("tab", -1)):
            times, floor = LIMITS["sheet"][rule][2]
            w = max(times * t, floor)
            r = sign * 0.5 * w * (1 - EVEN)
            # square corners stay square, so only what is narrower than w comes and goes
            moved = flat.outline.buffer(r, join_style="mitre", mitre_limit=20).buffer(-r, join_style="mitre", mitre_limit=20)
            odd = moved.difference(flat.outline) if sign > 0 else flat.outline.difference(moved)
            for p in _pieces(odd.buffer(-0.01).buffer(0.01)):
                if p.area < 0.05 * w * w:
                    continue
                got = _slim(p)
                rep.add(rule, "advice", got, round(w, 3), flat.back(p.centroid.coords[0]), [i],
                        f"a {rule} about {got:.3g} mm wide, under {w:.3g} mm: " +
                        ("the punch or beam cannot open it cleanly" if sign > 0 else "it will bend or burn away"))
    return rep.done(thickness=round(t, 3), bends=[{"radius": round(f.r, 3), "face": f.index} for f, _ in bends])


def check(src, process, material=None, part=None, pull=None, finish="smooth") -> dict:
    """Judge a solid (a STEP path, build123d or OpenCascade shape) as a machined, moulded or sheet part.

    `material`: a resin (RESIN_WALLS) for moulding, an alloy (BEND_RADIUS) for sheet; it decides which figures
    apply, and `notChecked` says what needed one. `part` names a part of a STEP assembly, or
    is the number of a solid where one product holds several. `pull` (moulding) is the
    direction the mould opens, found when not given; `finish` is smooth, pm-t1 or pm-t2.

    Returns {process, makeable (no "limit" finding), findings: [{rule, severity, value, limit, at, faces, message,
    source}], counts, checked, notChecked, sources} and per process setups, pull, or thickness and bends."""
    kind = str(process).strip().lower()
    kind = _ALIAS.get(kind, kind)
    if kind not in PROCESSES:
        raise ValueError(f"process {process!r}: one of {', '.join(PROCESSES)} (printed parts: processcheck, printcheck)")
    solid = _Solid(src, part)
    material = str(material).strip().lower() if material else None
    if kind == "machining":
        return _machining(solid, material)
    if kind == "moulding":
        return _moulding(solid, material, pull, finish)
    return _sheet(solid, material)


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m loadpath.dfm_process", description=__doc__.strip().splitlines()[0])
    ap.add_argument("file", help="STEP file")
    ap.add_argument("--process", required=True, choices=sorted([*PROCESSES, *_ALIAS]))
    ap.add_argument("--material")
    ap.add_argument("--part", type=lambda s: int(s) if s.isdigit() else s,
                    help="part name in a STEP assembly, or the number of a solid")
    ap.add_argument("--pull", type=lambda s: [float(x) for x in s.split(",")], help="mould opening direction, x,y,z")
    ap.add_argument("--finish", default="smooth", choices=sorted(TEXTURE_DRAFT))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = check(a.file, a.process, a.material, a.part, a.pull, a.finish)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        print(f"{r['process']}: {'can be made' if r['makeable'] else 'cannot be made as drawn'}")
        for f in r["findings"]:
            print(f"  {f['severity']:6} {f['rule']:16} at {f['at']}: {f['message']} [{f['source']}]")
        for k, why in r["notChecked"].items():
            print(f"  not checked: {k}: {why}")
    return 0 if r["makeable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
