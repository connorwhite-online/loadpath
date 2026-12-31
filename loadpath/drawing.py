"""
A shop drawing from a STEP: three views, sections and an ordinate-dimensioned
sheet, as SVG and DXF (`loadpath drawing part.step --out drawing.svg`).

A shop quotes and sets up from a sheet, not from a solid. The numbers a
machinist reads are hole sizes, depths and positions from a datum face, the
levels of the flat faces, the radii that pick the cutter, and the overall
size of the stock; nothing here is measured off a mesh or a picture:

- holes are the concave cylinders and cones of the B-rep that wrap more than
  half a turn (an arc of more than 180 degrees is given as a diameter, ASME
  Y14.5). Coaxial ones that touch are one hole with its counterbores and
  countersinks; ones apart on the same axis are walls the same drill crosses.
  Whether an end is open is the kernel's own point-in-solid test;
- datums are flat faces: in each of the three directions, the level with the
  most flat area that nothing of the part stands in front of (what it can sit
  on or be clamped to). With no flat face
  in a direction the datum is the axis of the largest outside round there,
  then of the largest hole, then the end of the part; the sheet says which;
- outside rounds of more than half a turn are diameters too, with their axis
  placed, when they are at least 1% of the surface;
- positions and levels are ordinate dimensions from those datums. A level is
  dimensioned in the first view that draws an edge of it, and only when its
  flat faces are at least 1% of the part's surface (cadimport's rule for a
  mounting face). Everything else is governed by the STEP, which the notes
  name by its hash;
- sections go through the axes of holes with a depth or a step to show, as
  few planes as cut each kind of them once, then through floors and
  shoulders no view draws an edge of.

Lines are OpenCascade's exact hidden-line removal, so an edge is drawn as
the line or arc it is. In the DXF the geometry is 1:1 in mm (the sheet is
scaled round it) and the ordinates and overall sizes are DIMENSION entities.
Tolerances are not in a STEP's geometry, so none are invented: the title
block says so unless `tolerance` gives a class.

`grade` checks a written DXF against the STEP file's own text (a parser of
its CYLINDRICAL_SURFACE, PLANE and CIRCLE records that shares no code with
the drawing and does not use OpenCascade), as printed, rounding included.

Needs `pip install "loadpath[step]"` (cadquery-ocp, ezdxf).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

import numpy as np

__all__ = ["draw", "read_part", "grade"]

TEXT = 2.5                       # mm on paper: ISO 3098's smallest lettering for A4 to A1
LEVEL_SHARE = 0.01               # flat area (share of the surface) that earns a level its own dimension
RADIUS_SHARE = 0.001             # and the share a corner radius needs for a leader of its own; engraved lettering goes in a note
MIN_DRAWN = 1.4                  # mm on paper: the smallest hole is drawn this wide or a larger sheet is used (four line widths:
                                 # its two walls and as much white between)
SCALES = (10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)      # ISO 5455
SHEETS = (("A4", 297, 210), ("A3", 420, 297), ("A2", 594, 420), ("A1", 841, 594), ("A0", 1189, 841))
MARGIN = 10.0
SAME = 1e-3                      # mm: two levels, axes or ends closer than this are one
OFF_AXIS = 0.2                   # of a hole's radius: a section this far off its axis still shows it 98% wide
MAX_SECTIONS = 4
SQUARE = 1e-6                    # cosine under which two directions are square: 0.0001 mm over 100 mm
TAPER_MAX = 15.0                 # deg: a cone of a smaller half angle is a drafted hole, not a countersink


# ---- reading the part -----------------------------------------------------------------

def _v(p):
    return np.array([p.X(), p.Y(), p.Z()])


def _canon(p, d):
    """One name for a line however its faces wrote it: unit direction with
    its largest component positive, and the point nearest the origin."""
    d = d / np.linalg.norm(d)
    if d[int(np.argmax(np.abs(d) > np.abs(d).max() - 1e-6))] < 0:
        d = -d
    return p - (p @ d) * d, d


@dataclass
class Seg:
    """A cylinder or cone run on one axis: radius r0 at t0, r1 at t1 (mm along the axis)."""
    t0: float
    t1: float
    r0: float
    r1: float
    cover: float                 # radians of the turn its faces wrap
    thread: tuple | None = None  # modelled in the solid: (major diameter, pitch, left hand)

    @property
    def cone(self):
        return abs(self.r0 - self.r1) > 1e-6

    @property
    def half_angle(self):
        return math.degrees(math.atan2(abs(self.r1 - self.r0), self.t1 - self.t0))


@dataclass
class Hole:
    p: np.ndarray
    d: np.ndarray
    runs: list                   # [[Seg, ...], ...] low t to high t; the runs are walls with air between
    open_lo: list = field(default_factory=list)       # per run: is its low end open
    open_hi: list = field(default_factory=list)
    clear: tuple = (False, False)                      # nothing in front of the first / last opening
    flats: tuple = ()                                   # where along the axis flat faces square to it sit
    ref: tuple | None = None                            # (datum letter, its zero, which way it counts) along the axis
    floor: float | None = None                          # on a skew axis with a sloping mouth: where along it the floor is
    id: str = ""
    faces: set = field(default_factory=set)            # the B-rep faces of its walls
    spec: list = field(default_factory=list)           # what is asked of it beside its size (drawspec.py), as printed
    asked: list = field(default_factory=list)          # and as numbers

    @property
    def r(self):                                    # the drill's: its narrowest wall, not the point it leaves
        segs = [s for run in self.runs for s in run]
        return min([s.r0 for s in segs if not s.cone] or [max(s.r0, s.r1) for s in segs])

    @property
    def r_max(self):
        return max(max(s.r0, s.r1) for run in self.runs for s in run)

    def span(self):
        return self.runs[0][0].t0, self.runs[-1][-1].t1


def _union(iv):
    """Length of the union of angle intervals on the circle."""
    out, flat = 0.0, []
    for a, w in iv:
        if w >= 2 * math.pi - 1e-6:
            return 2 * math.pi
        a %= 2 * math.pi
        flat += [(a, a + w)] if a + w <= 2 * math.pi else [(a, 2 * math.pi), (0.0, a + w - 2 * math.pi)]
    end = 0.0
    for a, b in sorted(flat):
        out += max(0.0, b - max(a, end))
        end = max(end, b)
    return out


def _round_faces(faces):
    """Cylinder and cone faces: axis, radius range, axial range, the angles
    they wrap about one reference, and whether they are concave."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED

    out = []
    for i, f in enumerate(faces):
        a = BRepAdaptor_Surface(f)
        k = a.GetType()
        if k not in (GeomAbs_Cylinder, GeomAbs_Cone):
            continue
        u0, u1, v0, v1 = BRepTools.UVBounds_s(f)
        c = a.Cylinder() if k == GeomAbs_Cylinder else a.Cone()
        p, d = _canon(_v(c.Axis().Location()), _v(c.Axis().Direction()))
        P, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        a.D1(0.5 * (u0 + u1), 0.5 * (v0 + v1), P, du, dv)
        n = np.cross(_v(du), _v(dv)) * (-1 if f.Orientation() == TopAbs_REVERSED else 1)
        rad = _v(P) - p
        rad -= (rad @ d) * d
        e1 = np.eye(3)[int(np.argmin(np.abs(d)))]
        e1 = e1 - (e1 @ d) * d
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        ends = []
        for v in (v0, v1):
            q = _v(a.Value(u0, v)) - p
            t = float(q @ d)
            ends.append((t, float(np.linalg.norm(q - t * d))))
        ends.sort()
        q0, q1 = (_v(a.Value(u, 0.5 * (v0 + v1))) - p for u in (u0, u1))
        a0, a1 = (math.atan2(q @ e2, q @ e1) for q in (q0, q1))
        w = float(u1 - u0)
        # the parameter runs with or against the reference turn: start from the end it runs up from
        quarter = _v(a.Value(u0 + 0.25 * w, 0.5 * (v0 + v1))) - p
        up = ((math.atan2(quarter @ e2, quarter @ e1) - a0) % (2 * math.pi)) < math.pi
        out.append({"face": i, "p": p, "d": d, "t0": ends[0][0], "t1": ends[1][0], "r0": ends[0][1],
                    "r1": ends[1][1], "arc": (a0 if up else a1, w), "concave": bool(n @ rad < 0),
                    "mid": _v(P)})
    return out


def _segments(rounds):
    """Faces of one cylinder or cone, joined where they touch along the axis."""
    groups = []
    for f in rounds:
        for g in groups:
            o = g[0]
            slope = (f["r1"] - f["r0"]) / max(f["t1"] - f["t0"], 1e-9)
            slope_o = (o["r1"] - o["r0"]) / max(o["t1"] - o["t0"], 1e-9)
            if np.linalg.norm(np.cross(o["d"], f["d"])) < 1e-5 and np.linalg.norm(o["p"] - f["p"]) < SAME \
                    and abs(slope - slope_o) < 1e-4 \
                    and abs(o["r0"] + slope_o * (f["t0"] - o["t0"]) - f["r0"]) < SAME:
                g.append(f)
                break
        else:
            groups.append([f])
    out = []
    for g in groups:
        g.sort(key=lambda f: f["t0"])
        run = [g[0]]
        for f in g[1:] + [None]:
            if f is not None and f["t0"] <= max(q["t1"] for q in run) + SAME:
                run.append(f)
                continue
            lo, hi = min(run, key=lambda q: q["t0"]), max(run, key=lambda q: q["t1"])
            out.append((run, Seg(lo["t0"], hi["t1"], lo["r0"], hi["r1"], _union([q["arc"] for q in run]))))
            run = [f]
    return out


class _Solid:
    """Point in solid, by the kernel."""

    def __init__(self, shape):
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        self.c = BRepClass3d_SolidClassifier(shape)

    def __call__(self, p):
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_IN
        self.c.Perform(gp_Pnt(*map(float, p)), 1e-6)
        return self.c.State() == TopAbs_IN


def _samples(edge, n=401):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(edge)
    return np.array([_v(c.Value(float(q))) for q in np.linspace(c.FirstParameter(), c.LastParameter(), n)])


def _threaded(p, d, segs, flanks):
    """The runs on one axis with each modelled thread as one wall at its minor diameter. In the solid it is a
    stack of slivers of root and crest; its size and pitch are read off its flanks."""
    found = {}
    for path, edge in flanks:
        rad = np.linalg.norm(np.cross(path - p, d), axis=1)
        if np.ptp(rad) > 0.05 * rad.mean() or segs[0].r0 > 3 * rad.mean():
            continue
        x = path[0] - p - ((path[0] - p) @ d) * d
        x /= np.linalg.norm(x)
        t, turn = path @ d, np.unwrap(np.arctan2((path - p) @ np.cross(d, x), (path - p) @ x))
        lead = 2 * math.pi * np.polyfit(turn, t, 1)[0]
        R, T = np.linalg.norm(np.cross(edge - p, d), axis=1), edge @ d
        k = (round(float(R.min()), 2), round(float(R.max()), 2), round(lead, 2))
        a = found.setdefault(k, [math.inf, -math.inf, R.min(), R.max(), lead])
        a[0], a[1] = min(a[0], T.min()), max(a[1], T.max())
    for t0, t1, r0, r1, lead in found.values():
        # its own slivers of root and crest: in its length, no wider and no narrower than its flanks
        mine = [s for s in segs if not s.cone and r0 - 0.02 <= s.r0 <= r1 + 0.02 and s.t1 > t0 and s.t0 < t1]
        if not mine:
            continue
        lo, hi = min(mine, key=lambda s: s.r0).r0, max(mine, key=lambda s: s.r0).r0
        hi = hi if hi > lo + 0.02 else r1            # a sharp V has no wall at its root: the flanks end there
        rest = [s for s in segs if s not in mine]
        a, b = min(s.t0 for s in mine), max(s.t1 for s in mine)
        segs = rest + [Seg(a, b, lo, lo, 2 * math.pi, (2 * hi, abs(lead), lead < 0))]
    return segs


def _holes(rounds, shape, mesh):
    inside = _Solid(shape)
    flanks = _flanks_of(shape)
    others = _compound([f for f in _faces_of(shape) if _flank(f) is None]) if flanks else None

    def meets(q):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Pnt
        return BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, q))).Vertex(), others).Value() < SAME

    lines = []
    for faces, s in _segments([f for f in rounds if f["concave"]]):
        if s.cover <= math.pi + 1e-3 or s.t1 - s.t0 < SAME:
            continue
        p, d, walls = faces[0]["p"], faces[0]["d"], {f["face"] for f in faces}
        for ln in lines:
            if np.linalg.norm(np.cross(ln[1], d)) < 1e-5 and np.linalg.norm(ln[0] - p) < SAME:
                ln[2].append(s)
                ln[3].update(walls)
                break
        else:
            lines.append((p, d, [s], walls))
    out = []
    for p, d, segs, walls in lines:
        segs = _threaded(p, d, segs, flanks)
        segs.sort(key=lambda s: (s.t0, s.t1))
        runs = [[segs[0]]]
        for s in segs[1:]:
            end = max(q.t1 for q in runs[-1])
            # one hole while the bore goes on; also when a groove or an open notch parts two of its
            # cylinders but the axis between them never leaves the same opening is not assumed: air is air
            (runs[-1].append(s) if s.t0 <= end + SAME else runs.append([s]))
        h = Hole(p, d, runs, faces=walls)
        for run in runs:
            lo, hi = run[0].t0, max(s.t1 for s in run)
            e = 0.02
            if any(s.thread for s in run):           # the solid is often broken there: a floor is a face the axis meets
                h.open_lo.append(not meets(p + lo * d))
                h.open_hi.append(not meets(p + hi * d))
                continue
            h.open_lo.append(not inside(p + (lo - e) * d))
            h.open_hi.append(not inside(p + (hi + e) * d))
        # a "hole" with metal on its axis is a groove round a boss; both ends shut is a sealed void
        core = [not s.thread and inside(p + 0.5 * (s.t0 + s.t1) * d) for run in runs for s in run]
        if all(core):
            continue
        lo, hi = h.span()
        ends = np.array([p + (lo - 0.02) * d, p + (hi + 0.02) * d])
        hit = mesh.ray.intersects_any(ends, np.array([-d, d]))
        h.clear = (h.open_lo[0] and not hit[0], h.open_hi[-1] and not hit[1])
        out.append(h)
    out.sort(key=lambda h: (tuple(-np.abs(h.d).round(4)), -h.r_max, tuple(h.p.round(3))))
    for i, h in enumerate(out):
        h.id = f"hole-{i}"
    return out


def _bosses(rounds, area):
    """Outside cylinders of more than half a turn, big enough to earn a diameter."""
    out = []
    for faces, s in _segments([f for f in rounds if not f["concave"]]):
        a = s.cover * s.r0 * (s.t1 - s.t0)
        if not s.cone and s.cover > math.pi + 1e-3 and a >= LEVEL_SHARE * area:
            out.append({"p": faces[0]["p"], "d": faces[0]["d"], "seg": s, "area": a, "faces": {f["face"] for f in faces}})
    return out


def _flats(faces):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_REVERSED

    out = []
    for i, f in enumerate(faces):
        a = BRepAdaptor_Surface(f)
        if a.GetType() != GeomAbs_Plane:
            continue
        n = _v(a.Plane().Axis().Direction()) * (-1 if f.Orientation() == TopAbs_REVERSED else 1)
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        out.append({"face": i, "n": n, "o": _v(a.Plane().Location()), "area": float(g.Mass()), "c": _v(g.CentreOfMass())})
    return out


def _faces_of(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    out, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        out.append(TopoDS.Face(ex.Current()))
        ex.Next()
    return out


def _extent(shape, d):
    """Exact reach of the shape along the unit vector d: (low, high). A modelled thread's flank counts by its
    edges: it runs straight from root to crest, and the kernel takes seconds to bound the surface itself."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf

    t = gp_Trsf()
    t.SetTransformation(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(*map(float, d))))
    b = Bnd_Box()
    faces = _faces_of(shape)
    threads = [f for f in faces if _flank(f) is not None]
    if threads:
        shape = _compound([f for f in faces if not any(f.IsSame(q) for q in threads)] + [e for f in threads for e in _compound_edges(f)])
    BRepBndLib.AddOptimal_s(BRepBuilderAPI_Transform(shape, t, True).Shape(), b, False, False)
    b.SetGap(0.0)
    z = b.Get()
    z = (z.Zmin, z.Zmax) if hasattr(z, "Zmin") else (z[2], z[5])
    return float(z[0]), float(z[1])


def read_part(path, tolerance=0.05, part=None):
    """Everything the sheet dimensions, exact from the STEP: a dict with the
    shape, holes, flat faces, round faces, area and the drawing frame (rows:
    three square directions, taken from the part's own largest flat faces).
    `part` is one stepparts.StepPart of the file; None reads all of it as one."""
    from .cadimport import load_part

    if os.path.splitext(str(path))[1].lower() not in (".step", ".stp"):
        raise ValueError(f"{path}: a drawing needs a STEP file: a mesh has no exact holes or faces to dimension")
    one = part
    part = load_part(str(path), tolerance, "all" if one is None else one)
    faces = _faces_of(part.brep)
    rounds, flats = _round_faces(faces), _flats(faces)
    holes = _holes(rounds, part.brep, part.mesh)
    return {"path": str(path), "shape": part.brep, "mesh": part.mesh, "faces": len(faces), "area": float(part.mesh.area),
            "holes": holes, "flats": flats, "rounds": rounds,
            "bosses": _bosses(rounds, float(part.mesh.area)), "frame": _frame(flats, holes), "bodies": part.bodies,
            "placements": [np.eye(4)] + (list(getattr(one, "moves", None) or [_moved(o, one.shape) for o in one.others]) if one is not None else []),
            "points": lambda f: _on_flat(part.mesh, f)}


def _moved(a, b):
    """The 4 x 4 that takes the placed shape a to where b, the same shape, is placed."""
    t = b.Location().Multiplied(a.Location().Inverted()).Transformation()
    return np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)] + [[0.0, 0.0, 0.0, 1.0]])


def _on_flat(mesh, f, n=200):
    """Points spread over the mesh in the plane of a flat face, on its side."""
    tris = np.flatnonzero((mesh.face_normals @ f["n"] > 1 - 1e-6) & (np.abs((mesh.triangles_center - f["o"]) @ f["n"]) < 0.01))
    if not len(tris):
        return np.zeros((0, 3))
    rng = np.random.default_rng(0)
    a = mesh.area_faces[tris]
    u = np.sort(rng.random((n, 2)), axis=1)
    T = mesh.triangles[rng.choice(tris, n, p=a / a.sum())]
    return T[:, 0] * u[:, :1] + T[:, 1] * (u[:, 1:] - u[:, :1]) + T[:, 2] * (1 - u[:, 1:])


def _frame(flats, holes):
    """Three square directions a sheet can be laid along: the normal with the
    most flat area, then the most square to it. The file's own axes win
    where they line up (their signs and names are what the CAD shows)."""
    pool = []
    for n, w in [(f["n"], f["area"]) for f in flats] or [(h.d, h.r) for h in holes]:
        for q in pool:
            if abs(abs(q[0] @ n) - 1) < SQUARE:
                q[1] += w
                break
        else:
            pool.append([n / np.linalg.norm(n), w])
    pool.sort(key=lambda q: -q[1])
    a = pool[0][0] if pool else np.array([0.0, 0.0, 1.0])
    b = next((q[0] for q in pool[1:] if abs(q[0] @ a) < 1e-6), None)
    if b is None:
        b = np.eye(3)[int(np.argmin(np.abs(a)))]
        b = b - (b @ a) * a
        b /= np.linalg.norm(b)
    axes = [a, b, np.cross(a, b)]
    out = np.zeros((3, 3))
    left = [0, 1, 2]
    for v in axes:                                   # nearest file axis first, so X stays X
        k = max(left, key=lambda i: abs(v[i]))
        left.remove(k)
        out[k] = v if v[k] > 0 else -v
    if np.linalg.det(out) < 0:
        out[2] = -out[2]
    out[np.abs(out) < 1e-12] = 0.0
    return out


# ---- projection ------------------------------------------------------------------------

def _compound_edges(comp):
    from OCP.BRepLib import BRepLib
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    if comp is None or comp.IsNull():
        return
    BRepLib.BuildCurves3d_s(comp)
    ex = TopExp_Explorer(comp, TopAbs_EDGE)
    while ex.More():
        yield TopoDS.Edge(ex.Current())
        ex.Next()


def _curve(edge, chord=0.01):
    """An edge as ("line", 2x2) | ("arc", centre, r, a0, a1) | ("poly", nx2), in its own plane z = 0."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_TangentialDeflection
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line

    c = BRepAdaptor_Curve(edge)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    p, q = _v(c.Value(t0))[:2], _v(c.Value(t1))[:2]
    if c.GetType() == GeomAbs_Line:
        return ("line", np.array([p, q])) if np.linalg.norm(p - q) > 1e-6 else None
    if c.GetType() == GeomAbs_Circle:
        k = c.Circle()
        o, r, z = _v(k.Location())[:2], float(k.Radius()), k.Axis().Direction().Z()
        if abs(abs(z) - 1) < 1e-9:
            if z < 0:
                p, q = q, p
            a0 = math.atan2(*(p - o)[::-1])
            w = 2 * math.pi if t1 - t0 > 2 * math.pi - 1e-9 else (math.atan2(*(q - o)[::-1]) - a0) % (2 * math.pi)
            return ("arc", o, r, a0, a0 + w) if w * r > 1e-6 else None
    g = GCPnts_TangentialDeflection(c, 0.1, chord)
    P = np.array([_v(g.Value(i + 1))[:2] for i in range(g.NbPoints())])
    if len(P) < 2 or np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < 1e-6:
        return None
    a, b = P[0], P[-1]
    L = np.linalg.norm(b - a)
    if L > 1e-6:                                     # a straight edge the kernel kept as a spline
        nrm = np.array([a[1] - b[1], b[0] - a[0]]) / L
        if np.abs((P - a) @ nrm).max() < 1e-5:
            return ("line", np.array([a, b]))
    return ("poly", P)


def _flank(face):
    """Points along a face that is the flank of a modelled screw thread: a spline swept along a helix, so the curve along
    it bends and twists evenly, always the same way, for more than a turn. None if it is not one."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_BSplineSurface

    a = BRepAdaptor_Surface(face)
    if a.GetType() != GeomAbs_BSplineSurface:
        return None
    b = a.BSpline()
    if max(b.NbUPoles(), b.NbVPoles()) < 5 * min(b.NbUPoles(), b.NbVPoles()):
        return None
    c = b.UIso(0.5 * (a.FirstUParameter() + a.LastUParameter())) if b.NbVPoles() > b.NbUPoles() else \
        b.VIso(0.5 * (a.FirstVParameter() + a.LastVParameter()))
    t = np.linspace(c.FirstParameter(), c.LastParameter(), 201)
    P = np.array([_v(c.Value(float(q))) for q in t])
    d1 = np.array([_v(c.DN(float(q), 1)) for q in t[5:-5:10]])
    d2 = np.array([_v(c.DN(float(q), 2)) for q in t[5:-5:10]])
    d3 = np.array([_v(c.DN(float(q), 3)) for q in t[5:-5:10]])
    n = np.cross(d1, d2)
    k = np.linalg.norm(n, axis=1) / np.linalg.norm(d1, axis=1) ** 3
    w = (n * d3).sum(1) / np.maximum((n * n).sum(1), 1e-30)
    mk, mw = np.median(k), np.median(w)
    long = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    # a spline only comes near a helix: the ones read so far wander 13% in curvature and 15% in torsion
    even = np.abs(k - mk).max() < 0.2 * mk and np.abs(w - mw).max() < 0.3 * abs(mw)
    return P if even and abs(mw) > 1e-3 * mk and long * math.hypot(mk, mw) > 2 * math.pi else None


def _flanks_of(shape):
    """Each modelled thread's flank as (points along it, points along its edges)."""
    return [(q, np.concatenate([_samples(e) for e in _compound_edges(f)])) for f in _faces_of(shape) if (q := _flank(f)) is not None]


def _plain(shape):
    """(the shape with each modelled thread as a plain bore at its minor diameter, those threads as [(p, d, Seg)]).
    A drawing does not show a thread's flanks (ISO 6410-1), the kernel takes minutes a view to hide lines behind
    them, and CAD often writes them as faces it calls invalid itself."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Ax3, gp_Cylinder, gp_Dir, gp_Pnt

    flanks, faces = _flanks_of(shape), _faces_of(shape)
    if not flanks:
        return shape, []
    rounds = [f for f in _round_faces(faces) if f["concave"]]
    axes, drop, threads = [], {i for i, f in enumerate(faces) if _flank(f) is not None}, []
    for got, s in _segments(rounds):
        if s.cover > math.pi + 1e-3 and s.t1 - s.t0 >= SAME:
            p, d = got[0]["p"], got[0]["d"]
            ax = next((x for x in axes if np.linalg.norm(np.cross(x[1], d)) < 1e-5 and np.linalg.norm(x[0] - p) < SAME), None)
            ax[2].append(s) if ax else axes.append((p, d, [s]))
    for p, d, segs in axes:
        for s in _threaded(p, d, segs, flanks):
            if not s.thread:
                continue
            threads.append((p, d, s))
            drop |= {f["face"] for f in rounds if np.linalg.norm(np.cross(f["d"], d)) < 1e-5 and np.linalg.norm(f["p"] - p) < SAME
                     and abs(f["r0"] - f["r1"]) < 1e-6 and s.r0 - 0.02 <= f["r0"] <= s.thread[0] / 2 + 0.02
                     and f["t1"] > s.t0 and f["t0"] < s.t1}
    for i, f in enumerate(faces):                    # and any stray scrap of it: a face all of whose edges lie in the thread
        if i not in drop and threads:
            q = np.concatenate([_samples(e, 9) for e in _compound_edges(f)] or [np.full((1, 3), np.inf)])
            for p, d, s in threads:
                rad, t = np.linalg.norm(np.cross(q - p, d), axis=1), q @ d
                if rad.min() > s.r0 - 0.02 and rad.max() < s.thread[0] / 2 + 0.02 and t.min() > s.t0 - 0.02 and t.max() < s.t1 + 0.02 \
                        and np.ptp(t) > SAME:
                    drop.add(i)
    walls = [BRepBuilderAPI_MakeFace(gp_Cylinder(gp_Ax3(gp_Pnt(*map(float, p + s.t0 * d)), gp_Dir(*map(float, d))), s.r0),
                                     0.0, 2 * math.pi, 0.0, s.t1 - s.t0).Face() for p, d, s in threads]
    return _compound([f for i, f in enumerate(faces) if i not in drop] + walls), threads


def _compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for s in shapes:
        b.Add(c, s)
    return c


def _project(shape, x, z):
    """Hidden-line view of the shape from z with x to the right: sharp edges
    and outlines, then edges between faces that meet smoothly."""
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape

    a = HLRBRep_Algo()
    a.Add(_plain(shape)[0])
    a.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*map(float, z)), gp_Dir(*map(float, x)))))
    a.Update()
    a.Hide()
    s = HLRBRep_HLRToShape(a)
    edge = [c for m in (s.VCompound, s.OutLineVCompound) for e in _compound_edges(m()) if (c := _curve(e))]
    soft = [c for e in _compound_edges(s.Rg1LineVCompound()) if (c := _curve(e))]
    return edge, soft


def _cap(mesh, n, value, threads):
    """The faces a closed mesh shows where the plane n.x = value cuts it, for the kernel. Their area has to match
    what the rest of the cut mesh leaves open, but for the threads, which are cut as plain bores."""
    slack = sum(s.thread[0] * (s.t1 - s.t0) for _, d, s in threads if abs(d @ n) < SQUARE)
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
    from OCP.TopoDS import TopoDS
    from shapely import LineString, Polygon
    from shapely.ops import polygonize, unary_union

    rest = mesh.slice_plane(n * value, -n, cap=False)
    line = mesh.section(plane_origin=n * value, plane_normal=n)
    if line is None:
        raise RuntimeError("the plane does not cut the mesh")
    flat, back = line.to_2D(normal=n)
    # inside or out by counting crossings: where a thread meets a hole's end the outlines touch and do not nest
    segs = flat.vertices[np.concatenate([np.c_[e.points[:-1], e.points[1:]] for e in flat.entities])]
    polys = []
    for p in polygonize(unary_union([LineString(q) for q in segs if np.ptp(q, axis=0).max() > 1e-9])):
        c = p.representative_point()
        (x0, y0), (x1, y1) = segs[:, 0].T, segs[:, 1].T
        up = (y0 > c.y) != (y1 > c.y)
        if (x0[up] + (c.y - y0[up]) / (y1[up] - y0[up]) * (x1[up] - x0[up]) > c.x).sum() % 2 and (q := p.simplify(1e-3)).area > 1e-6:
            polys.append(q)
    area, want = sum(p.area for p in polys), -float((rest.face_normals * rest.area_faces[:, None]).sum(0) @ n)
    if abs(area - want) > 1e-3 * want + 0.05 + slack:
        raise RuntimeError("the cut faces do not close the mesh")
    whole, there = unary_union(polys), np.linalg.inv(back)
    for p, d, s in threads:
        off = abs(p @ n - value)
        if abs(d @ n) > SQUARE or off >= s.r0:
            continue
        across, minor, major = np.cross(n, d), math.sqrt(s.r0**2 - off**2), math.sqrt(s.thread[0] ** 2 / 4 - off**2)
        o = p - n * (p @ n - value)

        def box(a, b, t0=s.t0, t1=s.t1):
            q = np.array([o + a * across + t0 * d, o + b * across + t0 * d, o + b * across + t1 * d, o + a * across + t1 * d])
            return Polygon((np.c_[q, np.ones(4)] @ there.T)[:, :2])
        for side in (-1, 1):                         # the metal between two turns, where there is metal behind them
            behind = box(side * (major + 0.02), side * (major + 0.04))
            if behind.intersection(whole).area > 0.5 * behind.area:
                whole = whole.union(box(side * minor, side * (major + 0.03)))
        whole = whole.difference(box(-minor, minor))
    polys = [q for q in getattr(whole, "geoms", [whole]) if q.area > 1e-6]
    pln, out = gp_Pln(gp_Pnt(*map(float, n * value)), gp_Dir(*map(float, n))), []

    def wire(ring, ccw):
        q = np.array(ring.coords)[:-1]
        q = q if ring.is_ccw == ccw else q[::-1]
        m = BRepBuilderAPI_MakePolygon()
        for p in np.c_[q, np.zeros(len(q)), np.ones(len(q))] @ back.T:
            m.Add(gp_Pnt(*map(float, p[:3] - n * (p[:3] @ n - value))))
        m.Close()
        return m.Wire()

    for p in polys:
        ccw = float(np.linalg.det(back[:3, :3]) * (back[:3, 2] @ n)) > 0
        f = BRepBuilderAPI_MakeFace(pln, wire(p.exterior, ccw), True)
        for h in p.interiors:
            f.Add(wire(h, not ccw))
        out.append(TopoDS.Face(f.Shape()))
    return out


def _cut(shape, n, value, size, mesh=None):
    """The shape with everything in front of the plane n.x = value taken
    away, the cut faces as triangles in space, and the volume left. The kernel
    loses a part with modelled threads or takes minutes over it, so there its
    skin is cut without them and the cut face
    comes from the part's own closed mesh."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    e = np.eye(3)[int(np.argmin(np.abs(n)))]
    e = np.cross(n, e)
    e /= np.linalg.norm(e)
    o = n * value - size * (e + np.cross(n, e)) - 2 * size * n
    box = BRepPrimAPI_MakeBox(gp_Ax2(gp_Pnt(*map(float, o)), gp_Dir(*map(float, n)), gp_Dir(*map(float, e))),
                              2 * size, 2 * size, 2 * size).Shape()
    skin, threads = _plain(shape)
    cap = _cap(mesh, n, value, threads) if threads else []
    op = BRepAlgoAPI_Common(skin, box)
    if not op.IsDone():
        raise RuntimeError("the kernel could not cut the section")
    half = _compound([op.Shape()] + cap) if cap else op.Shape()
    polys = []
    for f in _faces_of(half):
        a = BRepAdaptor_Surface(f)
        if a.GetType() != GeomAbs_Plane:
            continue
        pl = a.Plane()
        m = _v(pl.Axis().Direction()) * (-1 if f.Orientation() == TopAbs_REVERSED else 1)
        if m @ n < 1 - 1e-9 or abs(_v(pl.Location()) @ n - value) > 1e-5:
            continue
        BRepMesh_IncrementalMesh(f, 0.01, False, 0.1, False)
        at = TopLoc_Location()
        t = BRep_Tool.Triangulation_s(f, at)
        if t is not None:
            P = np.array([_v(t.Node(i + 1).Transformed(at.Transformation())) for i in range(t.NbNodes())])
            polys += [P[[j - 1 for j in t.Triangle(i + 1).Get()]] for i in range(t.NbTriangles())]
    if cap:
        return half, polys, float(mesh.slice_plane(n * value, -n, cap=True).volume)
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(half, g)
    return half, polys, float(g.Mass())


# ---- what to say ------------------------------------------------------------------------

def _n(x):
    """A size as printed: two decimals, so rounding stays under 0.005 mm."""
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def _arc_note(s):
    return "" if s.cover > 2 * math.pi - 0.02 else " (ARC)"


def _angle(x):
    return f"{round(x, 2):g}\u00b0"


def _seg_text(s, flats, deep=""):
    """One wall in words. A taper gives the diameters of both ends, or, where one end is cut off by a curved
    face and so has no one diameter, the end that has one and the angle between its sides."""
    if not s.cone:
        return f"\u00d8{_n(2 * s.r0)}{deep}" + _arc_note(s)
    big, small = sorted((2 * s.r0, 2 * s.r1), reverse=True)
    if s.half_angle >= TAPER_MAX:
        return f"CSK \u00d8{_n(big)} x {_angle(2 * s.half_angle)}" + _arc_note(s)
    f0, f1 = (any(abs(t - q) < SAME for q in flats) for t in (s.t0, s.t1))
    if f0 and f1:
        return f"\u00d8{_n(big)} TO \u00d8{_n(small)} TAPER{deep}" + _arc_note(s)
    at = 2 * (s.r0 if f0 else s.r1 if f1 else min(s.r0, s.r1))
    return f"\u00d8{_n(at)} {'SMALL' if at < 0.5 * (big + small) else 'LARGE'} END, TAPER {_angle(2 * s.half_angle)}{deep}" + _arc_note(s)


def hole_text(h, from_high):
    """The callout of a hole as read from one end, near to far: a list of
    lines, and the numbers in them [(kind, value, seg)]."""
    runs = [list(r) for r in h.runs]
    ends = list(zip(h.open_lo, h.open_hi))
    if from_high:
        runs = [r[::-1] for r in runs[::-1]]
        ends = [(b, a) for a, b in ends[::-1]]
    texts, nums = [], []

    def deep(mouth, floor, seg):
        """A depth, from a flat mouth; where the mouth is curved or slopes there is no one depth, so the floor
        is placed from the datum instead (on an axis square to no datum, by the point it is centred on)."""
        if any(abs(mouth - t) < SAME for t in h.flats):
            nums.append(("depth", abs(floor - mouth), seg))
            return f" x {_n(abs(floor - mouth))} DEEP"
        if h.ref:
            nums.append(("floor", h.ref[2] * (floor - h.ref[1]), seg))
            return f", FLOOR AT {h.ref[0]} {_n(h.ref[2] * (floor - h.ref[1]))}"
        h.floor = floor
        return ""

    def where(mouth, a, b, seg):
        if any(abs(mouth - t) < SAME for t in h.flats):
            a, b, word = abs(a - mouth), abs(b - mouth), "DEPTH"
        elif h.ref:
            a, b, word = (h.ref[2] * (t - h.ref[1]) for t in (a, b)), None, h.ref[0]
            a, b = a
        else:
            return " AS DRAWN"
        nums.extend([("from", a, seg), ("to", b, seg)])
        return f" AT {word} {_n(a)} TO {_n(b)}"
    for run, (near, far) in zip(runs, ends):
        core = min(run, key=lambda s: (s.cone and s.half_angle >= TAPER_MAX, min(s.r0, s.r1)))
        mouth, last = min(s.t0 for s in run), max(s.t1 for s in run)
        mouth, last = (last, mouth) if from_high else (mouth, last)
        i = run.index(core)

        def ends_of(s):                              # near end, far end
            return (s.t1, s.t0) if from_high else (s.t0, s.t1)
        nums.append(("diameter", 2 * core.r0, core))
        if core.cone:
            nums.append(("diameter", 2 * core.r1, core))
        if near and far:
            head = _seg_text(core, h.flats) + (" THRU" if not core.cone or core.half_angle < TAPER_MAX else "")
        elif near:
            head = _seg_text(core, h.flats, deep(mouth, ends_of(core)[1], core))
        else:                                        # opens only on the far side of this wall
            head = _seg_text(core, h.flats, deep(last, ends_of(core)[0], core)) + " FROM FAR SIDE"
        extra = []
        for j, s in enumerate(run):
            if j == i:
                continue
            sink = s.cone and s.half_angle >= TAPER_MAX
            if sink:
                nums.append(("angle", 2 * s.half_angle, s))
                if max(s.r0, s.r1) <= min(core.r0, core.r1) + SAME:      # the drill's own point, past the full depth
                    extra.append((True, f"DRILL POINT {_angle(2 * s.half_angle)}"))
                    continue
            if j - i > 1 or (j > i and len(run) - i > 2):              # one of several past the drill: where it runs
                if s.cone or abs(s.r0 - core.r0) > SAME:
                    nums.append(("diameter", 2 * max(s.r0, s.r1), s))
                    extra.append((True, "THEN " + _seg_text(s, h.flats) + where(mouth, *ends_of(s), s)))
                continue
            nums.append(("diameter", 2 * max(s.r0, s.r1), s))
            d = "" if sink else deep(mouth, ends_of(s)[1], s) if j < i else deep(last, ends_of(s)[0], s)
            extra.append((j < i, ("" if sink else "CBORE ") + _seg_text(s, h.flats, d)))
        for s in run:
            if s.thread:
                extra.append((True, f"MODELLED THREAD \u00d8{_n(s.thread[0])} x {_n(s.thread[1])} PITCH" + (" LEFT HAND" if s.thread[2] else "")))
                nums.extend([("diameter", s.thread[0], s), ("pitch", s.thread[1], s)])
        texts.append((head, extra))
    heads = {t[0] for t in texts}
    lines = []
    if len(texts) == 1:
        head, extra = texts[0]
        lines = [head] + [("" if near else "FAR SIDE ") + t for near, t in extra]
    elif len(heads) == 1:
        lines = [f"{texts[0][0]} {len(texts)} WALLS"]
        for k, (_, extra) in enumerate(texts):
            for near, t in extra:
                side = "NEAR SIDE" if k == 0 and near else "FAR SIDE" if k == len(texts) - 1 and not near else \
                    f"WALL {k + 1} {'NEAR' if near else 'FAR'} FACE"
                lines.append(f"{side} {t}")
    else:
        for k, (head, extra) in enumerate(texts):
            lines.append(f"WALL {k + 1}: {head}")
            lines += [f"   {'NEAR' if near else 'FAR'} FACE {t}" for near, t in extra]
    return lines, nums


@dataclass
class View:
    name: str
    label: str
    x: np.ndarray                 # paper right, up and toward the reader, in the part's coordinates
    y: np.ndarray
    z: np.ndarray
    edge: list = field(default_factory=list)
    soft: list = field(default_factory=list)
    hatch: list = field(default_factory=list)          # section: the cut faces' triangles, 2D
    cut: float | None = None                            # section: the plane's coordinate along z
    ords: dict = field(default_factory=dict)            # ("x"|"y") -> [{value, at, other, axis, what}]
    calls: list = field(default_factory=list)           # [{lines, at, r}]
    tags: list = field(default_factory=list)            # [(text, at, r)]
    marks: list = field(default_factory=list)           # centre marks [(at, r, dashed)]
    axes: list = field(default_factory=list)            # centre lines [(p, q)]
    overall: dict = field(default_factory=dict)         # "x"|"y" -> (lo, hi, text)
    sets: list = field(default_factory=list)            # an assembly's section: [(item, its cut faces' triangles)]
    balloons: list = field(default_factory=list)        # [(item number, the point it shows)]
    links: list = field(default_factory=list)           # toleranced lengths [(side, lo, hi, text)]
    planes: list = field(default_factory=list)          # cutting planes [(vertical, value, letter, sign)]

    def to2(self, p):
        p = np.asarray(p)
        return np.stack([p @ self.x, p @ self.y], -1)

    def bounds(self):
        P = [c[1] if c[0] != "arc" else np.array([c[1] - c[2], c[1] + c[2]]) if c[4] - c[3] > 6.28
             else _arc_points(c) for c in self.edge + self.soft]
        P = np.concatenate(P)
        return P.min(0), P.max(0)


def _arc_points(c, step=0.1):
    n = max(2, int(math.ceil((c[4] - c[3]) / step)) + 1)
    a = np.linspace(c[3], c[4], n)
    return c[1] + c[2] * np.stack([np.cos(a), np.sin(a)], 1)


def _plan(part):
    """Views, sections and datums: which sides the part has to be looked at
    from for every hole to be seen end on, and where to cut it."""
    F, holes, shape = part["frame"], part["holes"], part["shape"]
    ext = np.array([_extent(shape, F[k]) for k in range(3)])
    size = ext[:, 1] - ext[:, 0]
    sees = {}
    for k in range(3):
        for s in (1, -1):
            z = s * F[k]
            sees[(k, s)] = {h.id for h in holes if (h.d @ z > 1 - 1e-8 and h.clear[1]) or (-h.d @ z > 1 - 1e-8 and h.clear[0])}

    def square(k):
        return size[(k + 1) % 3] * size[(k + 2) % 3]
    front = max(sees, key=lambda q: (len(sees[q]), round(square(q[0]), 6), q[1]))
    others = [k for k in range(3) if k != front[0]]
    kx, ky = sorted(others, key=lambda k: (-round(size[k], 6), k))
    z = front[1] * F[front[0]]
    x = F[kx].copy()
    y = np.cross(z, x)

    def signed(v):                                  # frame index and sign of a paper direction
        k = int(np.argmax(np.abs(F @ v)))
        return k, 1 if F[k] @ v > 0 else -1
    views = [View("front", "FRONT", x, y, z)]
    seen = set(sees[front])
    side = max((x, -x), key=lambda v: len(sees[signed(v)] - seen))
    views.append(View("right" if side is x else "left", "RIGHT" if side is x else "LEFT", np.cross(y, side), y, side))
    up = max((y, -y), key=lambda v: len(sees[signed(v)] - seen))
    views.append(View("top" if up is y else "bottom", "TOP" if up is y else "BOTTOM", x, np.cross(up, x), up))
    for v in views[1:]:
        seen |= sees[signed(v.z)]
    names = {"right": (-x, "LEFT", "left"), "left": (x, "RIGHT", "right"), "top": (-y, "BOTTOM", "bottom"),
             "bottom": (y, "TOP", "top"), "front": (-z, "REAR", "rear")}
    for v in list(views):
        w, label, name = names[v.name]
        if sees[signed(w)] - seen:
            seen |= sees[signed(w)]
            if name in ("left", "right"):
                views.append(View(name, label, np.cross(y, w), y, w))
            elif name in ("top", "bottom"):
                views.append(View(name, label, x, np.cross(w, x), w))
            else:
                views.append(View(name, label, -x, y, w))
    skew = [h for h in holes if np.abs(F @ h.d).max() < 1 - 1e-8]
    for h in skew:                                  # a hole square to no view gets one along its own axis
        w = h.d if h.clear[1] or not h.clear[0] else -h.d
        if any(v.z @ w > 1 - 1e-8 for v in views):
            continue
        a = x - (x @ w) * w
        a = a if np.linalg.norm(a) > 0.2 else y - (y @ w) * w
        a = a / np.linalg.norm(a)
        views.append(View(f"along-{h.id}", "VIEW ALONG HOLE AXIS", a, np.cross(w, a), w))
    return views, ext, size


def _sections(part, views):
    """Cutting planes through the axes of holes with something to show, as
    few as cut each kind of them once: [(frame direction, coordinate)]."""
    F, holes = part["frame"], part["holes"]
    todo, planes = {}, set()
    for h in holes:
        if len(h.runs) == 1 and len(h.runs[0]) == 1 and h.open_lo[0] and h.open_hi[0]:
            continue
        todo[h.id] = "|".join(hole_text(h, True)[0])
        planes |= {(k, float(h.p @ F[k])) for k in range(3) if abs(F[k] @ h.d) < SQUARE}
    cuts = {c: [(todo[h.id], abs(h.p @ F[c[0]] - c[1])) for h in holes if h.id in todo and abs(F[c[0]] @ h.d) < SQUARE
                and abs(h.p @ F[c[0]] - c[1]) <= OFF_AXIS * h.r] for c in planes}
    out, left = [], set(todo.values())
    while left:
        best = max(cuts, key=lambda c: (len({t for t, _ in cuts[c]} & left), len(cuts[c]), -round(sum(e for _, e in cuts[c]), 6), c),
                   default=None)
        if best is None or not {t for t, _ in cuts[best]} & left:
            break
        out.append(best)
        left -= {t for t, _ in cuts[best]}
    if not out:                                      # no stepped hole: across the middle of the longest way
        ext = np.array([_extent(part["shape"], F[k]) for k in range(3)])
        k = int(np.argmax(ext[:, 1] - ext[:, 0]))
        out = [(k, float(ext[k].mean()))]
    return out


def _section(part, views, i, k, value, size):
    """Section number i, square to frame direction k at `value`, laid out like the view it is seen in."""
    F = part["frame"]
    base = next((v for v in views if abs(v.z @ F[k]) > 1 - 1e-8), None)
    if base is None:
        raise ValueError("no view looks along the section's normal")
    s, letter = (1 if F[k] @ base.z > 0 else -1), "ABCDEFGH"[i]
    w = View(f"section-{letter}", f"SECTION {letter}-{letter}", base.x, base.y, base.z, cut=value * s)
    want = part["mesh"].slice_plane(w.z * w.cut, -w.z, cap=True).volume
    # a plane that runs exactly along a cylinder's seam can lose the kernel's whole result: step off it by
    # less than a printed digit, and hold the cut to the mesh's own
    for off in (0.0, 1e-3, -1e-3, 4e-3, -4e-3):
        try:
            half, polys, vol = _cut(part["shape"], w.z, w.cut + off, size, part["mesh"])
        except RuntimeError:
            continue
        if polys and abs(vol - want) < 0.01 * want + 1.0:
            w.edge, w.soft = _project(half, w.x, w.z)
            w.hatch = [w.to2(t) for t in polys]
            return w
    return None


def _edge_of(v, F, k, value):
    """Where view v draws a straight edge at `value` along frame direction k: (side, lowest end) or None."""
    for side, paper, j in (("x", v.x, 0), ("y", v.y, 1)):
        s = F[k] @ paper
        if abs(s) < 1 - 1e-8:
            continue
        at = (1 if s > 0 else -1) * value
        segs = [c[1] for c in v.edge if c[0] == "line" and np.abs(c[1][:, j] - at).max() < 2e-3
                and np.linalg.norm(c[1][0] - c[1][1]) > 0.5]
        if segs:
            return side, min(float(q[:, 1 - j].min()) for q in segs)
    return None


def _wanted(part, datums):
    """The flat levels that earn a dimension: [(datum, value, area)]."""
    return [(d, value, area) for d in datums for value, area in sorted(d["levels"].items())
            if area >= LEVEL_SHARE * part["area"] and abs(value - d["zero"]) > SAME]


def _show_levels(part, views, secs, datums, size):
    """Sections for the floors and shoulders nothing else draws an edge of, largest first."""
    F, tried = part["frame"], set()
    while len(secs) < MAX_SECTIONS:
        left = [(d, v, a) for d, v, a in _wanted(part, datums) if (d["k"], v) not in tried
                and not any(_edge_of(w, F, d["k"], v) for w in views + secs)]
        if not left:
            return
        d, value, _ = max(left, key=lambda q: q[2])
        tried.add((d["k"], value))
        f = max((f for f in part["flats"] if abs(f["n"] @ F[d["k"]]) > 1 - 1e-8 and abs(f["o"] @ F[d["k"]] - value) < SAME),
                key=lambda f: f["area"])
        for k in (q for q in range(3) if q != d["k"]):
            w = _section(part, views, len(secs), k, float(f["c"] @ F[k]), size)
            if w is not None and _edge_of(w, F, d["k"], value):
                secs.append(w)
                break


# ---- which numbers go where ------------------------------------------------------------

def _reachable(mesh, d, value, samples=24):
    """Whether the flat at `value` along d can be rested on something: most of it sees nothing of the part
    in front (cadimport's test of a mounting face)."""
    N, C = mesh.face_normals @ d, mesh.triangles_center
    tris = np.flatnonzero((np.abs(np.abs(N) - 1) < 1e-6) & (np.abs(C @ d - value) < 0.01))
    if not len(tris):
        return False
    a = mesh.area_faces[tris]
    pick = np.random.default_rng(0).choice(tris, samples, p=a / a.sum())
    way = np.sign(N[pick])[:, None] * d
    return bool(mesh.ray.intersects_any(C[pick] + 1e-3 * way, way).mean() <= 0.4)


def _datums(part, ext, mount=None):
    """Per frame direction: where zero is, what it is, and which way counts up. `mount` ({direction: (coordinate,
    words, is it a face)}, drawspec.Order.mount) sets the ones that how the part mounts fixes; its face is A."""
    F, out = part["frame"], []
    for k in range(3):
        lev = {}
        for f in part["flats"]:
            if abs(f["n"] @ F[k]) > 1 - 1e-8:
                v = float(f["o"] @ F[k])
                key = next((q for q in lev if abs(q - v) < SAME), v)
                lev[key] = lev.get(key, 0.0) + f["area"]
        mid = float(ext[k].mean())
        if mount and k in mount:
            z, what, face = mount[k]
            z = next((q for q in lev if abs(q - z) < SAME), z)
            out.append({"k": k, "zero": z, "what": what, "area": math.inf if face else 0.0, "sign": 1 if mid >= z - 1e-9 else -1, "levels": lev})
            continue
        seat = {q: a for q, a in lev.items() if a >= LEVEL_SHARE * part["area"] and _reachable(part["mesh"], F[k], q)}
        if seat:
            z = max(seat, key=lambda q: (round(seat[q], 3), abs(q - mid)))
            what, area = "FLAT FACE", seat[z]
        else:
            square = [h for h in part["holes"] if abs(h.d @ F[k]) < SQUARE]
            turned = [b for b in part["bosses"] if abs(b["d"] @ F[k]) < SQUARE and b["seg"].cover > 6.2]
            if turned:                               # a turned part is held and measured from its axis
                b = max(turned, key=lambda b: (round(b["seg"].r0, 3), round(b["area"], 3)))
                z, what, area = float(b["p"] @ F[k]), f"AXIS OF \u00d8{_n(2 * b['seg'].r0)} OUTSIDE", 0.0
            elif square:
                h = max(square, key=lambda h: (min(q.cover for run in h.runs for q in run) > 6.2, round(h.r, 3), h.clear, h.id))
                z, what, area = float(h.p @ F[k]), f"AXIS OF \u00d8{_n(2 * h.r)} HOLE", 0.0
            else:
                z, what, area = float(ext[k][0]), "END OF PART", 0.0
        out.append({"k": k, "zero": z, "what": what, "area": area, "sign": 1 if mid >= z - 1e-9 else -1, "levels": lev})
    for letter, d in zip("ABC", sorted(out, key=lambda d: -d["area"])):
        d["letter"] = letter
    return out


def _signed_axis(F, v):
    k = int(np.argmax(np.abs(F @ v)))
    return (k, 1 if F[k] @ v > 0 else -1) if abs(F[k] @ v) > 1 - 1e-8 else (None, 0)


def _dimension(part, views, secs, ext, datums):
    """Fill every view's ordinates, callouts, radii, marks and overall sizes.
    Returns the records of what was dimensioned and what was not."""
    F, dims, missed = part["frame"], [], []
    every = views + secs

    def ordinate(v, side, k, coord, other, what, ref):
        paper = v.x if side == "x" else v.y
        s = 1 if F[k] @ paper > 0 else -1
        lst = v.ords.setdefault(side, [])
        val = datums[k]["sign"] * (coord - datums[k]["zero"])
        for o in lst:
            if abs(o["value"] - val) < SAME:
                o["what"].append(ref)
                o["other"] = min(o["other"], other)
                return
        lst.append({"value": val, "at": s * coord, "coord": coord, "other": other, "k": k, "what": [ref], "kind": what})
        dims.append({"kind": what, "view": v.name, "axis": "XYZ"[k], "value": val, "printed": _n(val), "of": lst[-1]["what"]})

    # holes, each in the first view that looks down it
    placed, groups = set(), {}
    for h in part["holes"]:
        def looks(v, clear):
            if abs(v.z @ h.d) < 1 - 1e-8:
                return False
            return not clear or h.clear[1 if v.z @ h.d > 0 else 0]
        v = next((v for v in views if looks(v, True)), None) or next((v for v in views if looks(v, False)), None)
        if v is None:
            missed.append({"what": h.id, "why": "no view along its axis"})
            continue
        high = v.z @ h.d > 0
        lines, nums = hole_text(h, high)
        c = v.to2(h.p)
        hidden = not h.clear[1 if high else 0]
        if hidden:
            lines = lines + ["(INSIDE, SHOWN DASHED)"]
        kx, _ = _signed_axis(F, v.x)
        ky, _ = _signed_axis(F, v.y)
        if kx is None or ky is None or abs(F[kx] @ h.d) > SQUARE:
            at = h.p + (h.floor or 0.0) * h.d
            q = [datums[k]["sign"] * (float(at @ F[k]) - datums[k]["zero"]) for k in range(3)]
            dr = [datums[k]["sign"] * float(h.d @ F[k]) for k in range(3)]
            lines = lines + [("AXIS THROUGH " if h.floor is None else "FLOOR CENTRED AT ") + " ".join(f"{a}{_n(x)}" for a, x in zip("XYZ", q)),
                             "AXIS ALONG (" + ", ".join(f"{x:.4f}" for x in dr) + ")"]
        else:
            ordinate(v, "x", kx, float(h.p @ F[kx]), c[1], "position", h.id)
            ordinate(v, "y", ky, float(h.p @ F[ky]), c[0], "position", h.id)
        near = (h.runs[-1][-1] if high else h.runs[0][0])
        r = max(near.r0, near.r1)
        v.marks.append((c, r, hidden))
        groups.setdefault((id(v), tuple(lines + h.spec)), [v, lines + h.spec, []])[2].append((h, c, r))
        placed.add(h.id)
        dims.append({"kind": "hole", "view": v.name, "of": [h.id], "lines": lines, **({"spec": h.spec, "asked": h.asked} if h.spec else {}),
                     "values": [{"kind": q, "value": float(x), "printed": _angle(x)[:-1] if q == "angle" else _n(x)} for q, x, _ in nums],
                     "axis_point": h.p.tolist(), "axis_dir": h.d.tolist()})
    for b in part["bosses"]:                         # outside diameters, one callout per axis and size
        v = next((v for v in views if abs(v.z @ b["d"]) > 1 - 1e-8), None)
        kx, ky = (_signed_axis(F, v.x)[0], _signed_axis(F, v.y)[0]) if v else (None, None)
        if kx is None or ky is None:
            missed.append({"what": f"outside \u00d8{_n(2 * b['seg'].r0)}", "area": round(b["area"], 1), "why": "its axis is square to no view"})
            continue
        lines, c, value = [f"\u00d8{_n(2 * b['seg'].r0)}{_arc_note(b['seg'])} OUTSIDE"], v.to2(b["p"]), 2 * b["seg"].r0
        g = groups.setdefault((id(v), tuple(lines)), [v, lines, []])[2]
        if any(np.linalg.norm(q - c) < SAME for _, q, _ in g):
            continue
        g.append((None, c, b["seg"].r0))
        v.marks.append((c, b["seg"].r0, False))
        ordinate(v, "x", kx, float(b["p"] @ F[kx]), c[1], "position", "outside round")
        ordinate(v, "y", ky, float(b["p"] @ F[ky]), c[0], "position", "outside round")
        dims.append({"kind": "outside", "view": v.name, "value": value, "printed": _n(value), "lines": lines,
                     "axis_point": b["p"].tolist(), "axis_dir": b["d"].tolist(), "of": ["outside round"]})
    tag = 0
    for v, lines, hs in groups.values():
        name = ""
        if len(hs) > 1 and hs[0][0] is not None:
            tag += 1
            name = f"H{tag}"
            v.tags += [(name, c, r) for _, c, r in hs]
        _, c, r = max(hs, key=lambda q: (round(q[1][0], 3), q[1][1]))
        head = (f"{name}  " if name else "") + (f"{len(hs)}x " if len(hs) > 1 else "") + lines[0]
        v.calls.append({"lines": [head] + lines[1:], "at": c, "r": r})

    # flat levels, in the first view that draws an edge of them
    for d, value, area in _wanted(part, datums):
        k = d["k"]
        hit = next(((v, *e) for v in every if (e := _edge_of(v, F, k, value))), None)
        if hit:
            ordinate(hit[0], hit[1], k, value, hit[2], "level", f"{'XYZ'[k]} level, {area:.0f} mm2")
        else:
            missed.append({"what": f"{'XYZ'[k]} level at {_n(d['sign'] * (value - d['zero']))}", "area": round(area, 1),
                           "why": "no straight edge of it is drawn in a view or section"})
    # every direction dimensioned in a view shows its zero
    for v in every:
        lo, _ = v.bounds()
        for side in list(v.ords):
            k = v.ords[side][0]["k"]
            ordinate(v, side, k, datums[k]["zero"], lo[1 if side == "x" else 0], "datum", f"datum {datums[k]['letter']}")

    # radii of corners seen end on
    done, small, taken = set(), None, set().union(*(b["faces"] for b in part["bosses"]), *(h.faces for h in part["holes"]))
    for f in part["rounds"]:
        if f["concave"] and abs(f["r0"] - f["r1"]) < 1e-6 and f["arc"][1] <= math.pi + 1e-3 and f["arc"][1] > 0.2:
            small = min(small or 1e9, f["r0"])
    share, minor = {}, []
    for f in part["rounds"]:
        if abs(f["r0"] - f["r1"]) < 1e-6:
            k = round(f["r0"], 3)
            share[k] = share.get(k, 0.0) + f["arc"][1] * f["r0"] * (f["t1"] - f["t0"])
    for v in views[:3] + secs:
        found = {}
        for f in part["rounds"]:
            if f["face"] in taken or abs(f["r0"] - f["r1"]) > 1e-6 or f["arc"][1] > math.pi + 1e-3 or abs(f["d"] @ v.z) < 1 - 1e-8:
                continue
            r, c = f["r0"], v.to2(f["p"])
            for a in v.edge:
                if a[0] == "arc" and abs(a[2] - r) < SAME and np.linalg.norm(a[1] - c) < SAME:
                    m = 0.5 * (a[3] + a[4])
                    g = found.setdefault(round(r, 3), {"r": r, "arcs": {}})
                    g["arcs"][tuple(np.round(c, 2))] = (a, m, c)
                    break
        for key, g in sorted(found.items()):
            if key in done:
                continue
            done.add(key)
            if share.get(key, 0.0) < RADIUS_SHARE * part["area"]:
                minor.append(g["r"])
                dims.append({"kind": "radius", "view": v.name, "value": g["r"], "printed": _n(g["r"]), "count": len(g["arcs"]), "of": ["note"]})
                continue
            a, m, c = max(g["arcs"].values(), key=lambda q: (q[2][0], q[2][1]))
            n = len(g["arcs"])
            v.calls.append({"lines": [(f"{n}x " if n > 1 else "") + f"R{_n(g['r'])}"], "at": c, "r": g["r"], "angle": m})
            dims.append({"kind": "radius", "view": v.name, "value": g["r"], "printed": _n(g["r"]), "count": n, "of": ["corner"]})

    # the lengths a stack-up tolerances, face to face, where the most of both edges is drawn
    for q in part.get("lengths", []):
        k, best = q["k"], None
        for v in every:
            side = "x" if _signed_axis(F, v.x)[0] == k else "y" if _signed_axis(F, v.y)[0] == k else None
            if side is not None:
                n = sum(_edge_of(v, F, k, t) is not None for t in (q["a"], q["b"]))
                if best is None or n > best[0]:
                    best = (n, v, side)
        text = f"{_n(abs(q['b'] - q['a']))} \u00b1{_n(q['half'])} [{q['mark']}]"
        n, v, side = best
        s = 1 if F[k] @ (v.x if side == "x" else v.y) > 0 else -1
        v.links.append((side, *sorted((s * q["a"], s * q["b"])), text))
        dims.append({"kind": "chain", "view": v.name, "axis": "XYZ"[k], "value": abs(q["b"] - q["a"]), "printed": text, "chain": q["chain"],
                     "link": q["link"], "at": [q["a"], q["b"]], "of": [q["link"]]})
        # the length says it now: the ordinate of its far end is for reference
        far = max((q["a"], q["b"]), key=lambda t: abs(t - datums[k]["zero"]))
        for w in every:
            for os_ in w.ords.values():
                for o in os_:
                    if o["k"] == k and o["kind"] != "datum" and abs(o["coord"] - far) < SAME:
                        o["ref"] = True

    # overall sizes, one view each; in brackets where the ordinates already fix both ends
    for k in range(3):
        for v in views[:3]:
            side = "x" if _signed_axis(F, v.x)[0] == k else "y" if _signed_axis(F, v.y)[0] == k else None
            if side is None:
                continue
            s = 1 if F[k] @ (v.x if side == "x" else v.y) > 0 else -1
            a, b = sorted((s * ext[k][0], s * ext[k][1]))
            fixed = [any(o["k"] == k and abs(o["at"] - e) < 2e-3 for w in every for o in w.ords.get(side, [])
                         if w.x is v.x or w.y is v.y) for e in (a, b)]
            if any(q["k"] == k and abs(abs(q["b"] - q["a"]) - (b - a)) < SAME for q in part.get("lengths", [])):
                break                                # a toleranced length says it already
            text = f"({_n(b - a)})" if all(fixed) else _n(b - a)
            v.overall[side] = (a, b, text)
            dims.append({"kind": "overall", "view": v.name, "axis": "XYZ"[k], "value": b - a, "printed": _n(b - a), "of": ["overall"]})
            break
    # centre lines of the holes a section cuts, and where each section is cut
    for w in secs:
        for h in part["holes"]:
            if abs(h.d @ w.z) < SQUARE and abs(h.p @ w.z - w.cut) <= OFF_AXIS * h.r:
                lo, hi = h.span()
                w.axes.append((w.to2(h.p + (lo - 2) * h.d), w.to2(h.p + (hi + 2) * h.d)))
        for v in views[:3]:
            for vertical, paper in ((True, v.x), (False, v.y)):
                if abs(w.z @ paper) > 1 - 1e-8:
                    s = 1 if w.z @ paper > 0 else -1
                    v.planes.append((vertical, s * w.cut, w.label[-1], -s))
                    break
            else:
                continue
            break
    return dims, missed, small, sorted(minor)


# ---- the sheet -------------------------------------------------------------------------

def _wide(s, h=TEXT):
    return 0.64 * h * len(s)


def _spread(want, gap):
    """Positions as near `want` as they can be with `gap[i]` between i and i+1 (least squares, pooled)."""
    order = np.argsort(want, kind="stable")
    off = np.concatenate([[0.0], np.cumsum([0.5 * (gap[a] + gap[b]) for a, b in zip(order, order[1:])])])
    blocks = []
    for i, o in zip(order, off):
        blocks.append([want[i] - o, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m, n = blocks.pop()
            blocks[-1] = [(blocks[-1][0] * blocks[-1][1] + m * n) / (blocks[-1][1] + n), blocks[-1][1] + n]
    base = np.concatenate([[m] * n for m, n in blocks])
    out = np.zeros(len(want))
    out[order] = base + off
    return out


class _Scene:
    """Marks on paper, mm, y up."""

    def __init__(self):
        self.items = []

    def line(self, layer, a, b):
        self.items.append(("poly", layer, np.array([a, b], float)))

    def poly(self, layer, P):
        self.items.append(("poly", layer, np.asarray(P, float)))

    def arc(self, layer, c, r, a0, a1):
        self.items.append(("arc", layer, np.asarray(c, float), float(r), float(a0), float(a1)))

    def text(self, p, s, h=TEXT, anchor="start", turn=0, layer="TEXT"):
        self.items.append(("text", layer, np.asarray(p, float), str(s), h, anchor, turn))

    def arrow(self, tip, along, layer="DIM", size=2.5):
        d = np.asarray(along, float) / np.linalg.norm(along)
        s = np.array([-d[1], d[0]])
        tip = np.asarray(tip, float)
        self.items.append(("fill", layer, np.array([tip, tip - size * d + 0.17 * size * s, tip - size * d - 0.17 * size * s])))

    def dim(self, info, items):
        self.items.append(("dim", "DIM", info, items))

    def moved(self, d):
        out = _Scene()
        for it in self.items:
            out.items.append(_move(it, np.asarray(d, float)))
        return out

    def box(self):
        P = []
        for it in _flat(self.items):
            if it[0] in ("poly", "fill"):
                P.append(it[2])
            elif it[0] == "arc":
                P.append(_arc_points((None, it[2], it[3], it[4], it[5])))
            elif it[0] == "text":
                w, h = _wide(it[3], it[4]), it[4]
                x0 = {"start": 0.0, "middle": -0.5 * w, "end": -w}[it[5]]
                Q = np.array([[x0, 0.0], [x0 + w, h]])
                P.append(it[2] + (Q if not it[6] else np.stack([-Q[:, 1], Q[:, 0]], 1)))
        P = np.concatenate(P)
        return P.min(0), P.max(0)


def _flat(items):
    for it in items:
        if it[0] == "dim":
            yield from it[3]
        else:
            yield it


def _move(it, d):
    if it[0] in ("poly", "fill"):
        return (it[0], it[1], it[2] + d)
    if it[0] == "dim":
        info = {k: (v + d if isinstance(v, np.ndarray) else v) for k, v in it[2].items()}
        return ("dim", it[1], info, [_move(q, d) for q in it[3]])
    return (it[0], it[1], it[2] + d, *it[3:])


def _draw_view(v, s, letters):
    """One view with everything round it, its model origin at (0, 0) on paper."""
    S = _Scene()
    for layer, curves in (("SMOOTH", v.soft), ("VISIBLE", v.edge)):
        for c in curves:
            if c[0] == "arc":
                S.arc(layer, s * c[1], s * c[2], c[3], c[4])
            else:
                S.poly(layer, s * c[1])
    # neighbours in an assembly are hatched apart: the other way, then closer
    for tris, turn, step in [(v.hatch, 45, 2.0)] * bool(v.hatch) + [(t, 45 if i % 2 else -45, (2.0, 1.4, 2.8)[i // 2 % 3]) for i, t in v.sets]:
        from shapely import affinity
        from shapely.geometry import MultiLineString, Polygon
        from shapely.ops import unary_union
        whole = unary_union([Polygon(s * t).buffer(1e-4) for t in tris if abs(np.cross(*np.pad(t[1:] - t[0], ((0, 0), (0, 1))))[2]) > 1e-9])
        for p in getattr(whole, "geoms", [whole]):
            q = affinity.rotate(p, -turn, origin=(0, 0))
            x0, y0, x1, y1 = q.bounds
            ys = np.arange((math.floor(y0 / step) + 0.5) * step, y1, step)
            cut = q.intersection(MultiLineString([((x0 - 1, y), (x1 + 1, y)) for y in ys])) if len(ys) else None
            for g in getattr(affinity.rotate(cut, turn, origin=(0, 0)), "geoms", []) if cut is not None and not cut.is_empty else []:
                if g.geom_type == "LineString":
                    S.poly("HATCH", np.array(g.coords))
    lo, hi = v.bounds()
    lo, hi = s * lo, s * hi
    for c, r, dashed in v.marks:
        c, r = s * c, s * r
        if dashed:
            S.arc("HIDDEN", c, r, 0, 2 * math.pi)
        e = r + 1.5
        S.line("CENTER", c - [e, 0], c + [e, 0])
        S.line("CENTER", c - [0, e], c + [0, e])
    for a, b in v.axes:
        S.line("CENTER", s * a, s * b)
    pad, last = 0.0, {}
    for vertical, at, letter, sign in sorted(v.planes):
        at *= s
        at0, out0 = last.get(vertical, (-1e9, 5.0))
        reach0 = out0 + 6.0 if at - at0 < 9.0 else 5.0     # letters of planes close together step outwards
        last[vertical] = (at, reach0)
        pad = max(pad, reach0 + 4.0)
        ends = [np.array([at, lo[1] - reach0]), np.array([at, hi[1] + reach0])] if vertical else \
            [np.array([lo[0] - reach0, at]), np.array([hi[0] + reach0, at])]
        S.line("CUT", *ends)
        look = np.array([sign, 0.0]) if vertical else np.array([0.0, sign])
        out = np.array([0.0, 1.0]) if vertical else np.array([1.0, 0.0])
        for e, o in zip(ends, (-out, out)):
            S.line("VISIBLE", e, e + 5 * look)
            S.arrow(e + 5 * look, look, "VISIBLE", 3)
            S.text(e + 5 * look + 2.6 * look + [0, -1.75], letter, 3.5, "middle")
    # ordinates: x below, y to the left
    reach = {"x": 0.0, "y": 0.0}
    for side, os_ in v.ords.items():
        j = 0 if side == "x" else 1
        want = np.array([s * o["at"] for o in os_])
        put = _spread(want, [1.7 * TEXT] * len(os_))
        base = lo[1 - j] - pad - 2.0
        for o, w, q in zip(os_, want, put):
            txt = f"({_n(o['value'])})" if o.get("ref") else _n(o["value"])
            feat, a, b, c = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
            feat[j], feat[1 - j] = w, s * o["other"]
            a[j], a[1 - j] = w, base
            b[j], b[1 - j] = q, base - 4.0
            c[j], c[1 - j] = q, base - 6.0
            gap = feat.copy()
            gap[1 - j] -= 0.8
            t = c.copy()
            t[1 - j] -= 0.8
            t[j] += -0.5 * TEXT if side == "y" else 0.5 * TEXT
            its = [("poly", "DIM", np.array([gap, a, b, c])),
                   ("text", "TEXT", t, txt, TEXT, "end", 90 if side == "x" else 0)]
            zero = s * (o["at"] - o["paper"] * o["value"])
            org = np.zeros(2)
            org[j] = zero
            S.dim({"type": "ordinate", "side": side, "origin": org, "feature": feat, "end": c, "mid": t,
                   "text": txt, "measure": abs(o["value"])}, its)
            long = _wide(txt)
            if o["kind"] == "datum" or abs(o["value"]) < SAME:
                m = t.copy()
                m[1 - j] -= long + 3.6
                m[j] += 0.5 * TEXT if side == "y" else -0.5 * TEXT
                S.poly("DIM", m + 2.1 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]))
                S.text(m - [0, 0.5 * TEXT], letters[o["k"]], TEXT, "middle")
                long += 6.0
            reach[side] = max(reach[side], lo[1 - j] - c[1 - j] + 0.8 + long)
    rows = {"x": 0, "y": 0}
    for side, a, b, text in sorted(v.links, key=lambda q: q[2] - q[1]) + [(k, *q) for k, q in v.overall.items()]:
        j = 0 if side == "x" else 1
        at = lo[1 - j] - max(reach[side], pad + 2.0) - 6.0 - 6.0 * rows[side]
        rows[side] += 1
        A, B = np.zeros(2), np.zeros(2)
        A[j], B[j] = s * a, s * b
        A[1 - j] = B[1 - j] = at
        its, off = [], np.zeros(2)
        off[1 - j] = 1.0
        for e in (A, B):
            top = e.copy()
            crowded = any(abs(s * o["at"] - e[j]) < 2 * TEXT for o in v.ords.get(side, []))
            top[1 - j] = lo[1 - j] - (max(reach[side] + 0.5, pad + 2.0) if crowded else 1.0)
            its.append(("poly", "DIM", np.array([top, e - 1.5 * off])))
        tmp, u, room = _Scene(), (B - A) / np.linalg.norm(B - A), np.linalg.norm(B - A)
        if room > 7.0:
            its.append(("poly", "DIM", np.array([A, B])))
            tmp.arrow(A, -u)
            tmp.arrow(B, u)
        else:                                        # too short for its arrows: they point in from outside
            its.append(("poly", "DIM", np.array([A - 5 * u, B + 5 * u])))
            tmp.arrow(A, u)
            tmp.arrow(B, -u)
        beside = _wide(text) > room - 1.0 and v.links
        # past the end of every longer one too: their extension lines run through this row
        past = max([6.0] + [s * q[2] - B[j] + 1.0 for q in v.links if q[0] == side]
                   + [s * v.overall[side][1] - B[j] + 1.0 for _ in "1" if side in v.overall])
        if beside and past > 6.0:
            its.append(("poly", "DIM", np.array([B, B + (past - 0.5) * u])))
        m = (B + (past + 0.5 * _wide(text)) * u if beside else 0.5 * (A + B)) + (np.array([0, 0.9]) if side == "x" else np.array([-0.9, 0]))
        its += tmp.items + [("text", "TEXT", m, text, TEXT, "middle", 0 if side == "x" else 90)]
        fa, fb = A.copy(), B.copy()
        fa[1 - j] = fb[1 - j] = lo[1 - j]
        S.dim({"type": "linear", "side": side, "at": A, "p": fa, "q": fb, "mid": m, "text": text, "measure": b - a}, its)
    # callouts: a column to the right; the far left of a long view gets a row above it, so no leader crosses the part
    lead, wide = 1.45 * TEXT, hi[0] - lo[0]
    row = [c for c in v.calls if wide > 50.0 and s * c["at"][0] < lo[0] + 0.45 * wide]
    col = [c for c in v.calls if not any(c is q for q in row)]

    def place(c, elbow, start, x, top):
        o = s * np.asarray(c["at"])
        if "angle" in c:
            tip = o + s * c["r"] * np.array([math.cos(c["angle"]), math.sin(c["angle"])])
            along = tip - elbow
        else:
            along = o - elbow
            tip = o - s * c["r"] * along / np.linalg.norm(along)
        S.poly("DIM", [start, elbow, tip])
        S.arrow(tip, along)
        for i, t in enumerate(c["lines"]):
            S.text([x, top - i * lead], t)
    if row:
        gap = [max(_wide(t) for t in c["lines"]) + 7.0 for c in row]
        put = _spread(np.array([s * c["at"][0] + 0.5 * g for c, g in zip(row, gap)]), gap)
        base = hi[1] + pad + 5.0
        for c, m, g in zip(row, put, gap):
            x, n = m - 0.5 * g, len(c["lines"])
            place(c, np.array([x, base]), np.array([x, base + (n - 1) * lead + TEXT]), x + 1.0, base + (n - 1) * lead)
    if col:
        high = [lead * len(c["lines"]) + 1.6 for c in col]
        put = _spread(np.array([s * c["at"][1] for c in col]), high)
        x = hi[0] + pad + 8.0
        for c, y, h in zip(col, put, high):
            top = y + 0.5 * h - 0.8 - TEXT if len(c["lines"]) > 1 else y - 0.5 * TEXT
            place(c, np.array([x, y]), np.array([x + 3.0, y]), x + 4.0, top)
    if v.balloons:
        # item numbers: a row above for what sits high and left, a column to the right for the rest
        mid = 0.5 * (lo + hi)
        over = [b for b in v.balloons if s * b[1][0] < mid[0] and s * b[1][1] > mid[1]]
        for group, j in ((over, 0), ([b for b in v.balloons if not any(b is q for q in over)], 1)):
            put = _spread(np.array([s * b[1][j] for b in group]), [9.0] * len(group)) if group else []
            for (t, at), q in zip(group, put):
                c = np.array([q, hi[1] + pad + 10.0]) if j == 0 else np.array([hi[0] + pad + 12.0, q])
                p = s * np.asarray(at)
                u = (p - c) / np.linalg.norm(p - c)
                S.line("DIM", c + 3.6 * u, p)
                S.arc("TAG", c, 3.6, 0, 2 * math.pi)
                S.arc("TAG", p, 0.4, 0, 2 * math.pi)
                S.text(c - [0, 1.4], t, 2.8, "middle", layer="TAG")
    for t, c, r in v.tags:
        S.text(s * c + 0.71 * s * r + [0.8, 0.8], t, 2.0, layer="TAG")
    b0, b1 = S.box()
    label = v.label
    S.text([0.5 * (lo[0] + hi[0]), b0[1] - 6.5], label, 3.5, "middle")
    return S




def _title(info, w=170.0):
    S = _Scene()
    rows = [[("PART", info["name"], 0.62), ("SCALE", info["scale"], 0.19), ("SHEET", info["sheet"], 0.19)],
            [("MATERIAL", info["material"], 0.4), ("GENERAL TOLERANCE", info["tolerance"], 0.6)],
            [("PROCESS", info["process"], 0.4), ("FINISH", info["finish"], 0.6)],
            [("SOURCE", info["source"], 0.62), ("UNITS", "mm", 0.13), ("PROJECTION", "", 0.25)]]
    h, top = 10.0, len(rows) * 10.0
    S.poly("SHEET", [[0, 0], [w, 0], [w, top], [0, top], [0, 0]])
    for i, row in enumerate(rows):
        y, x = (len(rows) - 1 - i) * h, 0.0
        if i:
            S.line("DIM", [0, y + h], [w, y + h])
        for name, val, share in row:
            if x:
                S.line("DIM", [x, y], [x, y + h])
            S.text([x + 1.2, y + h - 2.8], name, 1.8)
            size = min(3.5, (share * w - 3) / max(_wide(val, 1.0), 1e-9)) if val else 3.5
            S.text([x + 1.2, y + 2.0], val, size)
            if name == "PROJECTION":                  # ISO 5456-2: the cone, and its two circles on the side it is seen from
                c = np.array([x + 0.5 * share * w + 2, y + 0.42 * h])
                a, b = (c + [-6, 0], c + [5, 0]) if info["third"] else (c + [5, 0], c + [-6, 0])
                S.arc("VISIBLE", a, 1.4, 0, 2 * math.pi)
                S.arc("VISIBLE", a, 2.8, 0, 2 * math.pi)
                l, r = b + [-3.5, 0], b + [3.5, 0]
                S.poly("VISIBLE", [l + [0, 1.4], r + [0, 2.8], r - [0, 2.8], l - [0, 1.4], l + [0, 1.4]])
                S.line("CENTER", c + [-10, 0], c + [10, 0])
            x += share * w
    return S


def _pack(blocks, sheet, taken):
    """Free blocks into the space left: each as high, then as far left, as it goes."""
    W, H = sheet
    out = []
    for lo, hi in blocks:
        w, h = hi - lo
        xs = sorted({MARGIN + 4} | {b[2] + 6 for b in taken})
        ys = sorted({H - MARGIN - 4} | {b[1] - 6 for b in taken}, reverse=True)
        spot = None
        for y in ys:
            for x in xs:
                r = (x, y - h, x + w, y)
                if r[2] > W - MARGIN - 4 or r[1] < MARGIN + 4:
                    continue
                if all(r[0] >= b[2] + 4 or r[2] <= b[0] - 4 or r[1] >= b[3] + 4 or r[3] <= b[1] - 4 for b in taken):
                    spot = r
                    break
            if spot:
                break
        if spot is None:
            return None
        taken.append(spot)
        out.append(np.array([spot[0], spot[1]]) - lo)
    return out


def _compose(views, secs, info, notes, letters, smallest, third=True, sheet=None, scale=None):
    """The smallest sheet and largest standard scale it all fits on, holes no smaller than MIN_DRAWN."""
    best = None
    for name, W, H in SHEETS:
        if sheet and name != sheet:
            continue
        for s in SCALES:
            if scale and abs(s - scale) > 1e-9:
                continue
            S = {v.name: _draw_view(v, s, letters) for v in views + secs}
            B = {k: q.box() for k, q in S.items()}
            at = {"front": np.zeros(2)}
            f0, f1 = B["front"]
            for v in views[1:3]:
                b0, b1 = B[v.name]
                far = v.name if third else {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}[v.name]
                at[v.name] = {"right": np.array([f1[0] - b0[0] + 8, 0.0]), "left": np.array([f0[0] - b1[0] - 8, 0.0]),
                              "top": np.array([0.0, f1[1] - b0[1] + 8]), "bottom": np.array([0.0, f0[1] - b1[1] - 8])}[far]
            rect = {k: np.concatenate([B[k][0] + d, B[k][1] + d]) for k, d in at.items()}
            R = np.array(list(rect.values()))
            shift = np.array([MARGIN + 4 - R[:, 0].min(), H - MARGIN - 4 - R[:, 3].max()])
            taken = [tuple(r + np.tile(shift, 2)) for r in R]
            if max(r[2] for r in taken) > W - MARGIN - 4 or min(r[1] for r in taken) < MARGIN + 4:
                continue
            title = _title({**info, "sheet": name, "scale": f"{s:g}:1" if s >= 1 else f"1:{1 / s:g}", "third": third})
            tw, th = title.box()[1]
            t_at = np.array([W - MARGIN - tw, MARGIN])
            corner = (t_at[0], t_at[1], t_at[0] + tw, t_at[1] + th)
            if any(r[2] > corner[0] - 3 and r[1] < corner[3] + 3 for r in taken):
                continue
            taken.append(corner)
            free = [v.name for v in views[3:] + secs]
            free.sort(key=lambda k: -float(np.prod(B[k][1] - B[k][0])))
            N = _Scene()
            for i, t in enumerate(notes):
                for x, q in [(0, t)] if isinstance(t, str) else t:     # a row of a table is [(x, text), ...]
                    N.text([x, -i * 1.6 * TEXT], q)
            put = _pack([B[k] for k in free] + [N.box()], (W, H), taken)
            if put is None:
                continue
            page = _Scene()
            page.poly("SHEET", [[MARGIN, MARGIN], [W - MARGIN, MARGIN], [W - MARGIN, H - MARGIN], [MARGIN, H - MARGIN], [MARGIN, MARGIN]])
            where = {k: d + shift for k, d in at.items()} | dict(zip(free, put))
            for k, d in where.items():
                page.items += S[k].moved(d).items
            page.items += N.moved(put[-1]).items + title.moved(t_at).items
            found = (page, name, W, H, s, where)
            if best is None or s > best[4]:
                best = found
            break
        if best is not None and best[4] * smallest >= MIN_DRAWN - 1e-6:
            break
    if best is None:
        raise ValueError("the views do not fit " + (f"sheet {sheet}" if sheet else "an A0 sheet") + (f" at scale {scale:g}" if scale else ""))
    return best


# ---- writing ---------------------------------------------------------------------------

LAYERS = {  # name: (mm wide, colour, dash pattern mm, DXF colour, DXF linetype)
    "HATCH": (0.13, "#666", None, 8, "CONTINUOUS"), "SMOOTH": (0.13, "#777", None, 8, "CONTINUOUS"),
    "HIDDEN": (0.25, "#000", "2 1", 7, "DASHED"), "CENTER": (0.13, "#000", "5 1 1 1", 1, "CENTER"),
    "CUT": (0.35, "#000", "7 1.5 1.5 1.5", 7, "PHANTOM"), "VISIBLE": (0.35, "#000", None, 7, "CONTINUOUS"),
    "DIM": (0.15, "#000", None, 3, "CONTINUOUS"), "SHEET": (0.5, "#000", None, 7, "CONTINUOUS"),
    "TEXT": (0.18, "#000", None, 7, "CONTINUOUS"), "TAG": (0.18, "#000", None, 7, "CONTINUOUS")}


def _svg(page, W, H, title):
    def xy(p):
        return f"{p[0]:.3f},{H - p[1]:.3f}"
    by = {k: [] for k in LAYERS}
    texts = []
    for it in _flat(page.items):
        if it[0] == "poly":
            by[it[1]].append("M" + "L".join(xy(p) for p in it[2]))
        elif it[0] == "arc":
            _, layer, c, r, a0, a1 = it
            n = 2 if a1 - a0 > math.pi - 1e-6 else 1
            pts = [c + r * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(a0, a1, n + 1)]
            by[layer].append("M" + xy(pts[0]) + "".join(f"A{r:.3f},{r:.3f} 0 0 0 {xy(p)}" for p in pts[1:]))
        elif it[0] == "fill":
            texts.append(f'<path d="M{"L".join(xy(p) for p in it[2])}Z"/>')
        else:
            _, layer, p, s, h, anchor, turn = it
            rot = f' transform="rotate(-90 {p[0]:.3f} {H - p[1]:.3f})"' if turn else ""
            fit = f' textLength="{0.94 * _wide(s, h):.2f}" lengthAdjust="spacingAndGlyphs"' if len(s) > 1 else ""
            a = f' text-anchor="{anchor}"' if anchor != "start" else ""
            body = escape(s).replace(" ", chr(160))
            texts.append(f'<text x="{p[0]:.3f}" y="{H - p[1]:.3f}" font-size="{1.38 * h:.2f}"{a}{fit}{rot}>{body}</text>')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}mm" height="{H}mm" viewBox="0 0 {W} {H}">',
           f"<title>{escape(title)}</title>", f'<rect width="{W}" height="{H}" fill="#fff"/>']
    for k, ds in by.items():
        w, col, dash, _, _ = LAYERS[k]
        if ds:
            d = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<path id="{k.lower()}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linecap="round" '
                       f'stroke-linejoin="round"{d} d="{"".join(ds)}"/>')
    out.append('<g font-family="Arial, Liberation Sans, DejaVu Sans, sans-serif" fill="#000" stroke="#fff" stroke-width="0.7" '
               'paint-order="stroke" stroke-linejoin="round">')
    return "\n".join(out + texts + ["</g>", "</svg>", ""])


def _dxf(page, scale, path):
    import ezdxf
    from ezdxf.enums import TextEntityAlignment as A
    from ezdxf.fonts.fonts import make_font

    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$LTSCALE"] = 0.25 / scale
    doc.header["$MEASUREMENT"] = 1
    for k, (w, _, _, col, lt) in LAYERS.items():
        doc.layers.add(k, color=col, linetype=lt, lineweight=min((13, 15, 18, 20, 25, 30, 35, 50), key=lambda x: abs(x - 100 * w)))
    msp, f = doc.modelspace(), 1.0 / scale
    font = make_font("arial.ttf", 1.0)

    def put(to, it):
        at = {"layer": it[1]}
        if it[0] == "poly":
            P = f * it[2]
            if len(P) == 2:
                to.add_line(P[0], P[1], at)
            else:
                to.add_lwpolyline(P.tolist(), dxfattribs=at)
        elif it[0] == "fill":
            to.add_solid([f * it[2][0], f * it[2][1], f * it[2][2]], at)
        elif it[0] == "arc":
            if it[5] - it[4] > 2 * math.pi - 1e-6:
                to.add_circle(f * it[2], f * it[3], at)
            else:
                to.add_arc(f * it[2], f * it[3], math.degrees(it[4]), math.degrees(it[5]), dxfattribs=at)
        else:
            _, layer, p, s, h, anchor, turn = it
            t = to.add_text(s.replace("\u00d8", "%%c").replace("\u00b0", "%%d"), height=f * h, rotation=turn,
                            dxfattribs={"layer": layer, "style": "LiberationSans",
                                        "width": min(1.0, 0.94 * _wide(s, 1.0) / max(font.text_width(s), 1e-6))})
            t.set_placement(f * p, align={"start": A.LEFT, "middle": A.CENTER, "end": A.RIGHT}[anchor])
    if "LiberationSans" not in doc.styles:
        doc.styles.add("LiberationSans", font="arial.ttf")
    for it in page.items:
        if it[0] != "dim":
            put(msp, it)
            continue
        info, b = it[2], doc.blocks.new_anonymous_block(type_char="D")
        for q in it[3]:
            put(b, q)

        def p3(p):
            return (*(f * p), 0.0)
        at = {"layer": "DIM", "geometry": b.name, "text": info["text"], "text_midpoint": p3(info["mid"]),
              "actual_measurement": info["measure"], "dimstyle": "EZDXF"}
        if info["type"] == "ordinate":
            at |= {"dimtype": 6 | 32 | 128 | (64 if info["side"] == "x" else 0), "defpoint": p3(info["origin"]),
                   "defpoint2": p3(info["feature"]), "defpoint3": p3(info["end"])}
        else:
            at |= {"dimtype": 0 | 32 | 128, "defpoint": p3(info["at"]), "defpoint2": p3(info["p"]), "defpoint3": p3(info["q"]),
                   "angle": 0 if info["side"] == "x" else 90}
        msp.new_entity("DIMENSION", at)
    doc.saveas(path)


def _fold(t, wide=74):
    """One item of a note on lines no longer than `wide`, indented."""
    import textwrap
    q = textwrap.wrap(t, wide)
    return [f"    {q[0]}"] + [f"          {x}" for x in q[1:]]


def draw(path, out="drawing.svg", *, name=None, material=None, tolerance=None, projection="third", sheet=None, scale=None,
         spec=None, study=None, part=None):
    """Draw the STEP at `path`: writes `out` as SVG, the same sheet as DXF
    and a JSON of every dimension beside it, and returns the report. `spec`
    and `study` (paths, dicts, or a drawspec.Order as `spec`) say what the
    part is for: its fits, screws, chains, process and finish. `part`, a
    stepparts.StepPart, draws that one part of the file."""
    from . import drawspec

    if projection not in ("third", "first"):
        raise ValueError("projection is 'third' or 'first'")
    if sheet and sheet not in {s[0] for s in SHEETS}:
        raise ValueError(f"sheet is one of {', '.join(s[0] for s in SHEETS)}")
    one, base = part, os.path.basename(str(path))
    order = spec if isinstance(spec, drawspec.Order) else drawspec.load(spec, study, material, tolerance)
    part = read_part(path, part=one)
    views, ext, size = _plan(part)
    general = order.general(float(size.max()))
    datums, F = _datums(part, ext, order.mount(part)), part["frame"]
    for h in part["holes"]:
        h.flats = tuple(float(f["o"] @ h.d) for f in part["flats"] if abs(f["n"] @ h.d) > 1 - 1e-8)
        k, way = _signed_axis(F, h.d)
        if k is not None:
            d = datums[k]
            h.ref = (d["letter"], way * d["zero"], way * d["sign"])
    order.holes(part)
    part["lengths"] = order.lengths(part, order.spec.get("part") or (one.name if one is not None else os.path.splitext(base)[0]))
    planes, uncut = _sections(part, views), []
    for v in views:
        v.edge, v.soft = _project(part["shape"], v.x, v.z)
    far = 2.0 * float(np.linalg.norm(size)) + float(np.abs(ext).max())
    secs = []

    def cut(planes):
        for k, value in planes:
            w = _section(part, views, len(secs), k, value, far) if len(secs) < MAX_SECTIONS else None
            if w is not None:
                secs.append(w)
            else:
                uncut.append({"plane": f"{'XYZ'[k]} = {value:.3f}", "why": "four sections drawn already" if len(secs) >= MAX_SECTIONS
                              else "the kernel's cut does not match the part's own volume"})
    cut(planes[:MAX_SECTIONS - 1])                   # the last place is kept for a floor no view shows
    _show_levels(part, views, secs, datums, far)
    cut(planes[MAX_SECTIONS - 1:])
    dims, missed, small, minor = _dimension(part, views, secs, ext, datums)
    for v in views + secs:
        for side, os_ in v.ords.items():
            for o in os_:
                o["paper"] = datums[o["k"]]["sign"] * (1 if F[o["k"]] @ (v.x if side == "x" else v.y) > 0 else -1)
    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    notes = ["NOTES", "1. DIMENSIONS IN MM. POSITIONS ARE ORDINATES FROM THE DATUMS:"]
    notes += [f"    {d['letter']}  {d['what']}, ZERO OF {'XYZ'[d['k']]}" for d in sorted(datums, key=lambda d: d["letter"])]
    more = ["SURFACES WITHOUT A DIMENSION: AS THE STEP FILE", f"    {base}, SHA-256 {sha[:16]}"]
    items = [more]
    if any(s.thread for h in part["holes"] for run in h.runs for s in run):
        items.append(["MODELLED THREADS: DRAWN AS PLAIN HOLES AT THE MINOR DIAMETER"])
    if small:
        items.append([f"SMALLEST INTERNAL CORNER RADIUS R{_n(small)}"])
    if part["bodies"] > 1:
        items.append([f"THE STEP HOLDS {part['bodies']} BODIES, DRAWN HERE AS ONE PART"])
    if minor:
        names = [f"R{_n(q)}" for q in minor]
        items.append(["SMALL CORNER RADII, AS DRAWN: " + ", ".join(names[:6])]
                     + ["    " + ", ".join(names[i:i + 10]) for i in range(6, len(names), 10)])
    if any("(ARC" in t for d in dims if d["kind"] == "hole" for t in d["lines"]):
        items.append(["(ARC): ROUND OVER MORE THAN HALF A TURN, THE REST OF THE WALL AS DRAWN"])
    if any(a["what"] == "bolt" for h in part["holes"] for a in h.asked):
        items.append(["A HOLE WITH A POSITION ZONE: ITS ORDINATES ARE EXACT, THE ZONE IS ITS TOLERANCE"])
    edges = order.edges()
    items += [[edges]] if edges else []
    items += [[str(t).upper()] for t in order.spec.get("notes") or []]
    finish = order.finish()
    if not order.material:
        order.open.insert(0, "MATERIAL")
    if order.kind is None:
        order.open.insert(0, "PROCESS")
    for title, q in (("TOLERANCE MARKS: C CALCULATED, G GIVEN, S SHOP DEFAULT", order.table()),
                     ("OPEN BEFORE ORDERING:", ["; ".join(order.open)] if order.open else []), ("CHECK BEFORE ORDERING:", order.conflicts)):
        if q:
            items.append([title] + [w for t in dict.fromkeys(q) for w in _fold(t)])
    for i, it in enumerate(items):
        notes += [f"{i + 2}. {it[0]}"] + it[1:]
    if any(q["kind"] == "floor" for d in dims if d["kind"] == "hole" for q in d["values"]):
        notes.append(f"{len(items) + 2}. FLOOR AT B 5.00: AT ORDINATE 5.00 FROM DATUM B, WHERE THE MOUTH IS NOT FLAT")
    process = {"milled": "MILLED", "cast": "CAST"}.get(order.kind, f"PRINTED, {order.kind.upper()}" if order.kind else "NOT GIVEN")
    info = {"name": name or (one.name if one is not None else os.path.splitext(base)[0]), "material": order.material or "NOT GIVEN",
            "source": f"{base}  {sha[:12]}", "process": process, "finish": finish or "NOT GIVEN",
            "tolerance": general or "NOT GIVEN IN THE STEP: AGREE BEFORE CUTTING"}
    letters = {d["k"]: d["letter"] for d in datums}
    smallest = min((2 * h.r for h in part["holes"]), default=float(size.max()) / 50.0)
    page, sname, W, H, s, where = _compose(views, secs, info, notes, letters, smallest, projection == "third", sheet, scale)
    root = os.path.splitext(str(out))[0]
    os.makedirs(os.path.dirname(os.path.abspath(root)), exist_ok=True)
    with open(root + ".svg", "w", encoding="utf-8") as fh:
        fh.write(_svg(page, W, H, info["name"]))
    _dxf(page, s, root + ".dxf")
    rep = {"svg": root + ".svg", "dxf": root + ".dxf", "json": root + ".json", "source": str(path), "sha256": sha,
           "sheet": sname, "scale": s, "projection": projection, "bodies": part["bodies"], "frame": F.tolist(),
           "datums": [{k: d[k] for k in ("letter", "k", "zero", "what", "sign")} for d in datums],
           "views": [{"name": v.name, "label": v.label, "x": v.x.tolist(), "y": v.y.tolist(), "z": v.z.tolist(),
                      "origin": (where[v.name] / s).tolist(), **({"cut": v.cut} if v.cut is not None else {})} for v in views + secs],
           "size": size.tolist(), "holes": len(part["holes"]), "dimensions": dims, "notDimensioned": missed,
           "notSectioned": uncut, "part": one.name if one is not None else None, "count": one.count if one is not None else 1,
           "marks": order.marks, "open": order.open, "conflicts": order.conflicts}
    with open(rep["json"], "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    return rep


# ---- grading against the file's own text -----------------------------------------------

class _Key:
    """The planes, cylinders, cones and circles of a STEP file, read from its
    text alone: the answer a drawing is held to."""

    def __init__(self, path):
        import re

        with open(path, encoding="latin-1") as fh:
            text = re.sub(r"\s+", " ", re.sub(r"/\*.*?\*/", "", fh.read(), flags=re.S))
        text = re.sub(r"'(?:[^']|'')*'", "''", text)
        self.rec = {int(i): b for i, b in re.findall(r"#(\d+) ?= ?(.*?) ?;", text)}
        self._ref = re.compile(r"#(\d+)")
        self._num = re.compile(r"[-+]?\d+\.?\d*(?:[Ee][-+]?\d+)?")
        units = [b for b in self.rec.values() if "LENGTH_UNIT" in b]
        self.mm = 25.4 if any("CONVERSION_BASED_UNIT" in b for b in units) else 1.0 if any(".MILLI." in b for b in units) \
            else 10.0 if any(".CENTI." in b for b in units) else 1000.0
        self.degrees = any("PLANE_ANGLE_UNIT" in b and "CONVERSION_BASED_UNIT" in b for b in self.rec.values())
        self.planes, self.cylinders, self.cones, self.circles, self.holes, self.sweeps, self._at = [], [], [], [], [], [], {}
        self.bodies = []
        up = self._links()
        for i, b in self.rec.items():
            if not b.startswith(("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS")):
                continue
            mine, todo = set(), [i]
            while todo:
                j = todo.pop()
                if j not in mine and j in self.rec:
                    mine.add(j)
                    todo += self.refs(self.rec[j])
            homes = [j for j, q in self.rec.items() if "SHAPE_REPRESENTATION" in q[:40] and "RELATIONSHIP" not in q and i in self.refs(q)]
            for T in [T for j in homes for T in self._places(j, up)] or [np.eye(4)]:
                self._T = T
                was = [len(q) for q in self._lists()]
                self._read(sorted(mine))
                pts = np.array([self.point(self.refs(self.rec[j])[0]) for j in mine if self.rec[j].startswith("VERTEX_POINT")])
                self.bodies.append((pts, [q[n:] for q, n in zip(self._lists(), was)]))

    def _lists(self):
        return self.planes, self.cylinders, self.cones, self.circles, self.holes, self.sweeps

    def only(self, mesh):
        """Keep the bodies whose every vertex is a corner of the mesh."""
        from scipy.spatial import cKDTree
        tree = cKDTree(mesh.vertices)
        kept = [q for pts, q in self.bodies if len(pts) and tree.query(pts)[0].max() < 1e-3]
        if not kept:
            raise ValueError("no body in the file's text has this part's corners")
        self.planes, self.cylinders, self.cones, self.circles, self.holes, self.sweeps = ([x for q in kept for x in q[i]] for i in range(6))
        self._at = {}

    def _links(self):
        """Which representation sits in which, and how it is moved there: {child: [(parent, 4 x 4)]}, and the plain
        equivalences both ways."""
        up = {}
        self._T = np.eye(4)
        for b in self.rec.values():
            if "REPRESENTATION_RELATIONSHIP" not in b:
                continue
            ids = self.refs(b)
            move = next((self.rec[j] for j in ids if self.rec[j].startswith("ITEM_DEFINED_TRANSFORMATION")), None)
            reps = [j for j in ids if "REPRESENTATION" in self.rec[j] and "RELATIONSHIP" not in self.rec[j]]
            if len(reps) < 2:
                continue
            if move is None:
                up.setdefault(reps[0], []).append((reps[1], None))
                up.setdefault(reps[1], []).append((reps[0], None))
                continue
            M = []
            for j in self.refs(move):
                o, z, x = self.axis(j)
                m = np.eye(4)
                m[:3] = np.stack([x, np.cross(z, x), z, o], 1)
                M.append(m)
            up.setdefault(reps[0], []).append((reps[1], M[1] @ np.linalg.inv(M[0])))
        return up

    def _places(self, j, up, seen=()):
        """Every placement of representation j in the whole file's frame."""
        out, seen = [], (*seen, j)
        same, todo = [], [j]                         # the representations equal to it, then the moves out of any of them
        while todo:
            q = todo.pop()
            same.append(q)
            todo += [k for k, T in up.get(q, []) if T is None and k not in same and k not in seen]
        for q in same:
            for k, T in up.get(q, []):
                if T is not None and k not in seen:
                    out += [P @ T for P in self._places(k, up, (*seen, *same))]
        return out or [np.eye(4)]

    def _read(self, ids):
        import re

        arcs = {}
        for i in ids:
            b = self.rec[i]
            if b.startswith(("PLANE(", "PLANE (")):
                p, d, _ = self.axis(self.refs(b)[0])
                self.planes.append((p, d))
            elif b.startswith("CYLINDRICAL_SURFACE"):
                p, d, _ = self.axis(self.refs(b)[0])
                self.cylinders.append((p, d, self.last(b) * self.mm))
            elif b.startswith("CONICAL_SURFACE"):
                p, d, _ = self.axis(self.refs(b)[0])
                self.cones.append((p, d, self.last(b) if self.degrees else math.degrees(self.last(b))))
            elif b.startswith(("CIRCLE(", "CIRCLE (")) and "_2D" not in self.rec[self.refs(b)[0]]:      # not one in a face's own plane
                p, d, _ = self.axis(self.refs(b)[0])
                self.circles.append((p, d, self.last(b) * self.mm))
            elif b.startswith("ADVANCED_FACE") and "B_SPLINE_SURFACE" in self.rec[self.refs(b)[-1]]:            # one far longer than it is wide may be a thread's flank
                rows = [[self.point(j) for j in self.refs(q)] for q in re.findall(r"\(((?: ?#\d+ ?,?)+)\)", self.rec[self.refs(b)[-1]])]
                if rows and len({len(q) for q in rows}) == 1:
                    G = np.array(rows)
                    G = G if G.shape[1] > G.shape[0] else G.transpose(1, 0, 2)
                    if G.shape[1] >= 5 * G.shape[0]:
                        edges = [self.rec[self.refs(self.rec[oe])[-1]] for q in self.refs(b)[:-1]
                                 for oe in self.refs(self.rec[self.refs(self.rec[q])[0]]) if self.rec[oe].startswith("ORIENTED_EDGE")]
                        self.sweeps.append((G, np.array([self.point(self.refs(self.rec[v])[0]) for e in edges for v in self.refs(e)[:2]])))
        # hole walls: faces on a cylinder or cone whose outward normal points at the axis, by how far round they go
        for b in (self.rec[i] for i in ids):
            if not b.startswith("ADVANCED_FACE") or not b.rstrip(" )").endswith(".F."):
                continue
            *bounds, surf = self.refs(b)
            sb = self.rec[surf]
            if not sb.startswith(("CYLINDRICAL_SURFACE", "CONICAL_SURFACE")):
                continue
            p, d, _ = self.axis(self.refs(sb)[0])
            p, d = _canon(p, d)
            turn, radii = {}, set()
            for q in bounds:
                for oe in self.refs(self.rec[self.refs(self.rec[q])[0]]):
                    if not self.rec[oe].startswith("ORIENTED_EDGE"):
                        continue                     # a cone's tip is a loop of one point
                    e = self.rec[self.refs(self.rec[oe])[-1]]
                    v0, v1, c = self.refs(e)[:3]
                    if self.rec[c].startswith(("SURFACE_CURVE", "SEAM_CURVE")):
                        c = self.refs(self.rec[c])[0]
                    if not self.rec[c].startswith("CIRCLE"):
                        continue
                    o, a, x = self.axis(self.refs(self.rec[c])[0])
                    if np.linalg.norm(np.cross(a, d)) > 1e-6:
                        continue
                    y = np.cross(a, x)
                    ang = []
                    for v in (v0, v1):
                        w = self.point(self.refs(self.rec[v])[0]) - o
                        ang.append(math.atan2(w @ y, w @ x))
                    w = (ang[1] - ang[0]) % (2 * math.pi) if v0 != v1 else 2 * math.pi
                    if e.rstrip(" )").endswith(".F.") and v0 != v1:
                        w = 2 * math.pi - w
                    radii.add(round(self.last(self.rec[c]) * self.mm, 4))
                    t = round(float(o @ d), 3)
                    turn[t] = turn.get(t, 0.0) + w
            if turn:
                arcs.setdefault((tuple(p.round(3) + 0.0), tuple(d.round(5) + 0.0), tuple(sorted(radii))), []).append(turn)
        for (p, d, radii), turns in arcs.items():
            at = {}
            for turn in turns:
                for t, w in turn.items():
                    at[t] = at.get(t, 0.0) + w
            if max(at.values()) > math.pi + 0.01:
                self.holes.append((np.array(p) + 0.5 * (min(at) + max(at)) * np.array(d), np.array(d), [2 * q for q in radii]))

    def refs(self, b):
        return [int(i) for i in self._ref.findall(b)]

    def last(self, b):
        return float(self._num.findall(self._ref.sub("", b))[-1])

    def point(self, i):
        return self._T[:3, :3] @ self._raw(i) + self._T[:3, 3]

    def _raw(self, i):
        return np.array([float(x) for x in self._num.findall(self.rec[i][self.rec[i].index("("):])]) * self.mm

    def axis(self, i):
        q = self.refs(self.rec[i])
        dirs = [self._T[:3, :3] @ np.array([float(x) for x in self._num.findall(self.rec[j][self.rec[j].index("("):])]) for j in q[1:]]
        d = dirs[0] / np.linalg.norm(dirs[0]) if dirs else np.array([0.0, 0.0, 1.0])
        x = dirs[1] if len(dirs) > 1 else np.eye(3)[int(np.argmin(np.abs(d)))]
        x = x - (x @ d) * d
        return self.point(q[0]), d, x / np.linalg.norm(x)

    def coords(self, n):
        """Every coordinate along n that a flat face or a round axis of the file sits at."""
        k = tuple(np.round(n, 9))
        if k in self._at:
            return self._at[k]
        out = [p @ n for p, d in self.planes if abs(abs(d @ n) - 1) < 1e-6]
        self._at[k] = np.array(sorted(out + [p @ n for p, d, _ in self.cylinders + self.cones + self.circles if abs(d @ n) < 1e-6]))
        return self._at[k]


def grade(report, step=None):
    """Hold a drawing to the STEP it was made from. `report` is what `draw`
    returned (or its JSON's path). The numbers come from the DXF as printed;
    the answers from the STEP's text (`_Key`), the overall sizes from a fine
    mesh of it. Returns {"pass", "worst", "checked", "missingHoles", "wrong"}."""
    import re

    import ezdxf

    from .cadimport import detect_features, load_part

    if not isinstance(report, dict):
        with open(report) as fh:
            report = json.load(fh)
    step = step or report["source"]
    key, doc = _Key(step), ezdxf.readfile(report["dxf"])
    F = np.array(report["frame"])
    part = load_part(step, 0.002, report.get("part") or "all")
    if report.get("part"):
        key.only(part.mesh)
    wrong, worst, checked = [], 0.0, 0

    ends = {q["k"]: float((part.mesh.vertices @ F[q["k"]]).min()) for q in report["datums"] if q["what"] == "END OF PART"}

    def hold(what, printed, answers):
        nonlocal worst, checked
        checked += 1
        err = float(np.min(np.abs(np.asarray(answers, float) - printed))) if len(answers) else math.inf
        worst = max(worst, err)
        if err >= 0.01:
            wrong.append({"what": what, "printed": printed, "error": err})

    views = {v["name"]: {k: np.array(v[k]) for k in ("x", "y", "z", "origin")} for v in report["views"]}
    printed_dims = list(doc.modelspace().query("DIMENSION"))
    ords, sizes = 0, []
    for e in printed_dims:
        text = float(re.match(r"-?\d+\.\d+", e.dxf.text.strip("()"))[0])
        if e.dimtype != 6:
            sizes.append(text)
            continue
        ords += 1
        side = "x" if e.dxf.dimtype & 64 else "y"
        j = 0 if side == "x" else 1
        feat, zero = np.array(e.dxf.defpoint2)[:2], np.array(e.dxf.defpoint)[:2]
        # the view this mark belongs to, by its printed place: the one whose datum the origin lands on
        best = math.inf
        for v in views.values():
            n = v[side]
            C = key.coords(n)
            if not len(C):
                continue
            a, z = feat[j] - v["origin"][j], zero[j] - v["origin"][j]
            k = int(np.argmax(np.abs(F @ n)))
            d = next(q for q in report["datums"] if q["k"] == k)
            if abs(z - d["zero"] * (F[k] @ n)) > 1e-3:
                continue
            if k in ends:                            # no face or axis there: the mesh's own end
                C = np.append(C, ends[k] * (F[k] @ n))
            ka, kz = C[np.argmin(np.abs(C - a))], C[np.argmin(np.abs(C - z))]
            if abs(ka - a) < 5e-3:
                best = min(best, abs(abs(text) - abs(ka - kz)))
        hold(f"ordinate {e.dxf.text}", text, [text + best])
    for k in range(3):
        P = part.mesh.vertices @ F[k]
        hold(f"overall {'XYZ'[k]}", min(sizes, key=lambda s: abs(s - np.ptp(P)), default=math.inf), [np.ptp(P)])
    if ords != sum(d["kind"] in ("position", "level", "datum") for d in report["dimensions"]):
        wrong.append({"what": "ordinates in the DXF", "printed": ords, "error": math.inf})

    page = "\n".join(t.dxf.text for t in doc.modelspace().query("TEXT")).replace("%%c", "\u00d8").replace("%%d", "\u00b0")
    page += "\n" + "\n".join(e.dxf.text for e in printed_dims)
    drawn = []
    for d in report["dimensions"]:
        if d["kind"] == "chain":                     # face to face, both faces in the file, and on the sheet
            n = F["XYZ".index(d["axis"])]
            C = np.array([p @ n for p, q in key.planes if abs(abs(q @ n) - 1) < 1e-6])
            a, b = (C[np.argmin(np.abs(C - t))] if len(C) else math.inf for t in d["at"])
            hold(f"length {d['link']}", float(d["printed"].split()[0]), [abs(b - a)])
            if d["printed"] not in page:
                wrong.append({"what": f"{d['link']}: not on the sheet", "printed": None, "error": math.inf})
        if d["kind"] == "radius":
            z = views[d["view"]]["z"]
            if f"R{d['printed']}" not in page:
                wrong.append({"what": f"R{d['printed']} is not on the sheet", "printed": None, "error": math.inf})
            hold(f"radius {d['printed']}", float(d["printed"]), [c[2] for c in key.cylinders if abs(abs(c[1] @ z) - 1) < 1e-6])
        if d["kind"] not in ("hole", "outside"):
            continue
        p, a = _canon(np.array(d["axis_point"]), np.array(d["axis_dir"]))

        def on(q):
            o, b = _canon(q[0], q[1])
            return abs(b @ a) > 1 - 1e-8 and np.linalg.norm(o - p) < 1e-3
        dia = [2 * q[2] for q in key.cylinders + key.circles if on(q)]
        t = np.array([q[0] @ a for q in key.circles if on(q)])
        lines = d["lines"]
        missing = [x for x in lines if x not in page]
        if missing:
            wrong.append({"what": f"{d['of'][0]}: not on the sheet: {missing[0]}", "printed": None, "error": math.inf})
        for x in lines:
            for q in re.findall(r"\u00d8(\d+\.\d\d)", x if "MODELLED THREAD" not in x else ""):
                hold(f"{d['of'][0]} diameter {q}", float(q), dia)
            for q in re.findall(r"x (\d+\.\d\d) DEEP", x):
                hold(f"{d['of'][0]} depth {q}", float(q), np.abs(t[:, None] - t[None]).ravel())
            for q in [q for m in re.findall(r"AT DEPTH (\d+\.\d\d) TO (\d+\.\d\d)", x) for q in m]:
                hold(f"{d['of'][0]} depth {q}", float(q), np.abs(t[:, None] - t[None]).ravel())
            for m, q in re.findall(r"MODELLED THREAD \u00d8(\d+\.\d\d) x (\d+\.\d\d) PITCH", x):
                leads, tops = [], []
                for rows, corners in key.sweeps:     # the poles of the file's own flanks, wound round this axis
                    for w in rows:
                        u = np.cross(w - p, a)
                        rad = np.linalg.norm(u, axis=1)
                        if np.ptp(rad) < 0.3 * rad.mean() and rad.mean() < float(m):
                            e = u[0] / rad[0]
                            turn = np.unwrap(np.arctan2(u @ np.cross(a, e), u @ e))
                            tops.append(2 * np.linalg.norm(np.cross(corners - p, a), axis=1).max())
                            leads.append(2 * math.pi * abs((w[-1] - w[0]) @ a / (turn[-1] - turn[0])))
                hold(f"{d['of'][0]} pitch {q}", float(q), leads)
                hold(f"{d['of'][0]} thread diameter {m}", float(m), [max(tops)] if tops else [])
            placed = re.findall(r"FLOOR AT ([ABC]) (-?\d+\.\d\d)", x)
            placed += [(m[0], q) for m in re.findall(r" AT ([ABC]) (-?\d+\.\d\d) TO (-?\d+\.\d\d)", x) for q in m[1:]]
            for letter, q in placed:
                dt = next(k for k in report["datums"] if k["letter"] == letter)
                n = dt["sign"] * F[dt["k"]]
                C = key.coords(n)
                zero = dt["sign"] * ends[dt["k"]] if dt["k"] in ends else C[np.argmin(np.abs(C - dt["sign"] * dt["zero"]))]
                hold(f"{d['of'][0]} floor {letter} {q}", float(q), np.array([k[0] @ n for k in key.circles if on(k)]) - zero)
            for q in re.findall(r"(\d+(?:\.\d+)?)\u00b0", x):
                hold(f"{d['of'][0]} angle {q}", float(q), [2 * c[2] for c in key.cones if on(c)])
            m = re.search(r"(AXIS THROUGH|FLOOR CENTRED AT) X(\S+) Y(\S+) Z(\S+)", x)
            if m:                                    # the printed point, back in the part, against the file's own axis or circle
                q = sum((dt["zero"] + dt["sign"] * float(m[2 + dt["k"]])) * F[dt["k"]] for dt in report["datums"])
                on_axis = [np.linalg.norm(np.cross(q - o, b)) for o, b, _ in key.cylinders if on((o, b))]
                at_floor = [np.linalg.norm(q - o) for o, b, _ in key.circles if on((o, b))]
                near = min(at_floor if m[1].startswith("FLOOR") else on_axis, default=math.inf)
                hold(f"{d['of'][0]} {m[0]}", near, [0.0])
        if d["kind"] == "outside":
            continue
        drawn.append((p, a, [float(q) for x in lines for q in re.findall(r"\u00d8(\d+\.\d\d)", x)]))

    def there(p, d, dias):
        p, d = _canon(np.asarray(p, float), np.asarray(d, float))
        return any(abs(b @ d) > 1 - 1e-6 and np.linalg.norm(o - p) < 0.01 and any(abs(x - dia) < 0.01 for x in xs for dia in dias) for o, b, xs in drawn)
    lost = [{"axis": p.tolist(), "along": d.tolist(), "diameter": dia, "found by": "the file's text"}
            for p, d, dia in key.holes if not there(p, d, dia) and not part.mesh.contains([p])[0]]     # metal on the
    # axis: a groove round a boss, not a hole
    def drawn_at(ends, dia):                         # both ends of the bore's wall on the axis of a hole called out at its size
        return any(all(np.linalg.norm(np.cross(np.asarray(q, float) - o, b)) < 0.01 for q in ends) and any(abs(x - dia) < 0.01 for x in xs)
                   for o, b, xs in drawn)
    from .drawspec import check
    said = check(report, page) if "marks" in report else []
    named = detect_features(part)["bores"]
    lost += [{"id": b["id"], "axis": b["center"], "along": b["axis"], "diameter": 2 * s["r"], "found by": "cadimport"}
             for b in named for s in b["segments"] if not drawn_at((s["p0"], s["p1"]), 2 * s["r"])]
    return {"pass": not wrong and not lost and not said, "tolerances": said, "worst": worst, "checked": checked, "holes": len(key.holes), "namedBores": len(named),
            "missingHoles": lost, "wrong": wrong}
