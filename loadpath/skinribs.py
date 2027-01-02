"""
The structure between a fixed exterior and what is mounted in it: an even
wall and ribs.

An enclosure is a thin wall carrying local pushes (a landing, a squeeze, a
part's weight at its mount). The general optimizer spends material in free
space on a grid that can barely resolve that wall, and its smallest member
is as thick as the wall itself: the sensor puck came out at 29.8 g with
lumps on one side, where its bare 1.2 mm skin weighs 13.9 g and nearly
carries the squeeze by itself. What a thin wall lacks is bending depth, and
the cheapest depth is a rib: stiffness goes with the cube of its height,
weight with the height.

So the design here is what an engineer draws, placed and sized by the loads:

- one wall thickness (a varying wall is where moulded parts sink and warp),
  from the process's minimum up, and on a printed part a swell of it round a
  mount whose load asks for more there, run out smoothly into the wall: a
  room sensor's front was 2 mm all over for one board stop, 12.1 g;
- ribs of one width, each in a plane that contains the direction the part
  leaves its mould or faces when it is made (`pull`), so no rib is an
  undercut. Each stands at one height off the wall, from nothing to the
  most a free edge can carry before it buckles. (Heights that varied along a
  rib by a spline hung between the mounts like cloth, with tails curling into the
  corners, and saved nothing: a 67 mm puck's base was 10.41 g so, 10.35 g with level ribs);
- webs, the same ribs, that run whole from the wall to a mount standing
  off it, with a gusset beside it as tall as the loads ask.

`Interior` holds the product on the wall model's grid (wallfem.py), `size`
finds the heights and the wall by the method of moving asymptotes: least
material with every load case under its stress limit, and no point of the
wall using more than `gap_share` of the room between it and the part beside
it (all of it: a wall can be strong enough and still press on a battery or a
board; inf sets no such limit). Rib height is its own penalty (half
the height is an eighth of the stiffness for half the weight), so ribs end
up tall or gone, with no density in between.

`baseline` is what the result is held against: the same wall, mounts and
webs with a regular grid of ribs of one height, its pitch, height and wall
chosen for least mass under the same limits by the same model.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_dilation, grey_erosion, label, uniform_filter

from .wallfem import SUB, WallModel

__all__ = ["Interior", "Ribs", "baseline", "covers", "design", "making", "mirrored", "size", "solid", "structure", "tallest_rib", "write"]

# A rib standing free along its inner edge is a plate held on one long side:
# it buckles at 0.43 pi^2 E / (12 (1 - nu^2)) (width / height)^2 (Timoshenko &
# Gere, Theory of Elastic Stability, table 9-3, the long-plate value).
_WORKERS = min(4, os.cpu_count() or 1)
_TILES = 48       # a hard floor's push on a face is solved for on about this many tiles
_SLIVER = 0.15                    # share of a cell under which it is not read (WallModel's cut cells)
_FREE_EDGE = 0.43 * np.pi ** 2 / 12.0


def tallest_rib(width: float, stress: float, E: float, nu: float) -> float:
    """The height at which a free-edged rib of `width` would buckle at `stress`."""
    return float(width * np.sqrt(_FREE_EDGE * E / ((1.0 - nu ** 2) * stress)))


def _standing(H, width):
    """A rib lower than about its own width stiffens nothing and prints as a ripple: its height is taken
    smoothly to nothing. (height, d height / d H)"""
    t = np.clip(H / (1.5 * width), 0.0, 1.0)
    s = t * t * (3 - 2 * t)
    return H * s, s + H * np.where(t < 1, 6 * t * (1 - t) / (1.5 * width), 0.0)


def _blend(a, b, r):
    """Union of two distances with a fillet of about radius r."""
    h = np.maximum(r - np.abs(a - b), 0.0) / r
    return np.minimum(a, b) - h * h * r * 0.25


def _corner(da, db):
    """How much of `_blend`'s fillet two faces get from the angle they meet at, 0 to 1, by the gradients of their distances
    (n, 3).

    A ball of radius R rolled along two faces whose normals stand t apart leaves R (1 / cos(t / 2) - 1) in their corner:
    0.41 R at a right angle, nothing where they run on into each other. `_blend` leaves the same at every angle, and a rib that
    came out flush with a boss's top, or with the side of a bar as wide, stood 0.15 mm proud of both in a lump."""
    c = (da * db).sum(-1) / np.maximum(np.linalg.norm(da, axis=-1) * np.linalg.norm(db, axis=-1), 1e-9)
    return (np.clip(0.5 * (1.0 + c), 0.5, 1.0) ** -0.5 - 1.0) / (2 ** 0.5 - 1.0)        # past a right angle as at one


def _exact(shape, width: float):
    """`shape`, its meshes read exactly within `width` mm of their faces. A mesh's distance comes off a voxel
    grid otherwise, good to half a cell: what was offset or blended from it had that grid's steps, 0.055 mm
    RMS on a pendant's inner wall (0.008 exact) and plain to see under its lip and seats."""
    if hasattr(shape, "exact_band"):
        shape.exact_band(float(width))
    for k in ("shapes", "parts"):
        for q in getattr(shape, k, None) or []:
            _exact(q, width)
    return shape


ZONES = ("wall -x", "wall +x", "wall -y", "wall +y", "wall -z", "wall +z", "ribs and webs", "mounts")


@dataclass
class Ribs:
    """One design: wall thickness, rib width, and for each plane (axis, at) the rib's height off the wall, mm."""
    wall: float
    width: float
    planes: list                        # [(axis, coordinate)]
    heights: list = field(default_factory=list)
    swells: list = field(default_factory=list)          # mm the wall is thicker by, one for each of Interior.swell


def _tied(C, w, A, b, on):
    """Forces q on the tiles `on` (none on the rest) that keep them on one plane under displacements w + C q,
    with A q = b."""
    i = np.nonzero(on)[0]
    n, k = len(i), len(A)
    s = np.trace(C) / len(C)
    K = np.block([[C[np.ix_(i, i)], s * A[:, i].T], [s * A[:, i], np.zeros((k, k))]])
    x = np.linalg.lstsq(K, np.concatenate([-w[i], s * b]), rcond=1e-12)[0]
    q = np.zeros(len(C))
    q[i] = x[:n]
    return q


def _hard(load) -> bool:
    """Whether a load is something hard and flat pushing (with a moment only on a shape of its own: it is about the middle of that)."""
    return load.distribution == "flat" and (not np.any(load.moment) or load.shape is not None)


def _rubs(load):
    """What of a stiff part's push on a wall runs along it: friction."""
    F = np.asarray(load.force, float)
    return F * (np.arange(3) != int(np.argmax(np.abs(F))))


def _push(C, w, A, b, even):
    """Least 1/2 p'Cp + p'w with A p = b and p >= 0, from the even push (primal active set): the push of a hard
    flat floor. Returns p and which tiles it pushes on."""
    p, on = even.copy(), np.ones(len(C), bool)
    for _ in range(6 * len(C)):
        q = _tied(C, w, A, b, on)
        if np.all(q[on] >= -1e-9 * even.sum()):
            p = np.maximum(q, 0.0)
            i = np.nonzero(on)[0]
            slope = C @ p + w
            mu = np.linalg.lstsq(A[:, i].T, slope[i], rcond=None)[0]
            lift = slope - A.T @ mu                              # < 0: the face has gone through the floor there
            lift[on] = 0.0
            if lift.min() >= -1e-9 * max(np.abs(slope).max(), 1e-30):
                break
            on[np.argmin(lift)] = True
        else:
            d = q - p
            down = on & (d < 0)
            t = np.full(len(p), np.inf)
            t[down] = p[down] / -d[down]
            k = int(np.argmin(t))
            p = np.maximum(p + min(t[k], 1.0) * d, 0.0)
            p[k] = 0.0
            on[k] = False
    return p, on


class Interior:
    """A product on the wall model's grid: its exterior's depth, the mounts,
    the room round the components, loads and supports."""

    def __init__(self, study, wall: float, width: float, cell: float | None = None, sub: int = SUB,
                 clearance: float = 0.3, pull: int | None = None, side: int = 1,
                 draft: float = 0.0, apart: float = 0.0, exit: float = 0.0, cutter: float | None = None):
        from .crosscheck import reading_radius
        from .shapes import shape_from_spec
        from .spec import skin_openings
        from .study import contact_band
        from .verify import STRESS_ALLOWANCE

        t0 = time.time()
        self.study, self.wall0, self.width, self.clearance = study, float(wall), float(width), float(clearance)
        self.apart = float(apart)              # clear room two ribs leave between them (`making`)
        # the radius of what comes in along the pull: a cutter's, 0 for a core, None where a side is no matter (printing)
        self.one_way, self.cutter = cutter is not None, float(cutter or 0.0)
        self.exit = float(exit)                # the mouth a pocket needs, or its powder stays
        mat = study.material
        self.material = mat
        self.limit = mat.strength / (study.goal.safety_factor * STRESS_ALLOWANCE)
        self.most = tallest_rib(width, self.limit, mat.E, mat.nu)
        self.h = float(cell or max(1.5 * wall, 1.8))
        self._sdfs, self._swell = {}, None
        self.sub, self.w = sub, self.h / sub
        raw = study.raw.get("skin") if isinstance(study.raw, dict) else None
        raw = raw if isinstance(raw, dict) else {"thickness": raw}
        # the half of a split product: its wall follows the whole product's surface (skin.of) and stops at the
        # parting face; read from the half's own surface, a wall grew across the open face as well
        half = study.design_space[0]
        ext = shape_from_spec(raw["of"], study.base_dir) if raw.get("of") else half
        _exact(ext, wall + 2.0)
        self.ext, self.half = ext, half
        lo, hi = (np.asarray(v, float) for v in half.bounds())
        self.pull = int(np.argmin(hi - lo)) if pull is None else pull
        # a drafted rib is `width` at its foot on the floor and narrows toward the side the core leaves by
        self.side, self.slope = side, float(np.tan(np.radians(draft)))
        self.floor = float(lo[self.pull] if side > 0 else hi[self.pull])
        self.box = (lo, hi)                    # planes hang on this, not on the grid's cells
        # what is drawn past the parting face (a lip, a rib pressing on the other half's parts) is part of it too
        drawn = [m.shape for m in study.preserve if m.id != "skin"] if ext is not half else []
        elo, ehi = (np.asarray(v, float) for v in ext.bounds())
        lo = np.maximum(np.minimum.reduce([lo] + [np.asarray(m.bounds()[0], float) for m in drawn]), elo)
        hi = np.minimum(np.maximum.reduce([hi] + [np.asarray(m.bounds()[1], float) for m in drawn]), ehi)
        n = np.ceil((hi - lo) / self.h + 0.2).astype(int)
        self.lo = 0.5 * (lo + hi) - 0.5 * n * self.h
        self.n = n
        ax = [self.lo[i] + self.w * (np.arange(n[i] * sub) + 0.5) for i in range(3)]
        self.ax = ax
        shape = tuple(len(a) for a in ax)
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        depth = -np.asarray(ext.sdf(P))
        inside = depth > -self.w
        self.depth = depth.reshape(shape).copy()

        ops = raw.get("openings")
        self.openings = skin_openings(ops, ext, study.base_dir) if ops else []
        # what stands at an opening's side and is no wall ("rim": "wall") ends where the wall does, however thick that comes out:
        # no cut at the study's own skin, but the opening's sides left out of what the wall is measured from
        # (one that goes round no opening whole, like a slot open at its end, is cut as it is drawn)
        pairs = list(zip(ops or [], self.openings))
        off = [o.get("rim") == "wall" and any(self._round(sh.bounds(), *q) for q in pairs if q[0].get("depth") is not None) for o, sh in pairs]
        bare = [sh.bounds() for (_, sh), b in zip(pairs, off) if b]
        ops, self.openings = ([q[i] for q, b in zip(pairs, off) if not b] for i in (0, 1))
        self.ops = ops
        self.outside = self._filled(ops, bare)
        for q in [self.outside] * (self.outside is not ext) + [whole for whole, *_ in self.lined]:
            _exact(q, wall + self.most + 2.0)
        for _, port, *_ in self.lined:
            port.exact_band(1.6 * wall, out=1.6 * wall)
        if self.outside is not ext or self.lined:
            self.depth.reshape(-1)[inside] = self.under(P[inside])

        def on(shape_, pad=2.0):
            """shape_'s sdf where it matters: at points inside the exterior and its padded bounds."""
            d = np.full(len(P), 1e3)
            slo, shi = shape_.bounds()
            q = np.nonzero(inside & np.all((P > np.asarray(slo) - pad) & (P < np.asarray(shi) + pad), 1))[0]
            if len(q):
                d[q] = shape_.sdf(P[q])
            return d.reshape(shape)

        self.region = np.full(shape, 1e3)                   # distance inside the half's own side of the parting face
        if ext is not half:
            q = np.nonzero(inside)[0]
            d = -half.sdf(P[q])
            # only the parting face counts here: where the surface is the nearer, the depth already says so
            self.region.reshape(-1)[q] = np.where(np.abs(d - depth[q]) < 0.02 * self.w, 1e3, d)
        self._on = on
        # an opening is drawn through the skin the study named: a thicker wall has to stay open there too, or
        # a film is left across the port. `cut` runs a wall further in than the cut itself
        cut, self.through = np.full(shape, 1e3), np.full(shape, 1e3)
        skin_ = min(float(raw.get("thickness") or wall), self.wall0)
        deeper = [dict(o, depth=float(o["depth"]) + self.wall0) if o.get("depth") is not None else o
                  for o in ops or []]
        beside = []
        for o, sh, drawn in zip(ops or [], skin_openings(deeper, ext, study.base_dir) if ops else [], self.openings):
            if o.get("depth") is None:
                # (it lies along the wall's inner face, 0.02 mm behind it: off a grid its face stood 0.2 mm in the wall, which then
                # stepped back 0.15 all round a Raspberry Pi computer's window)
                _exact(sh, 2.0 * self.w)
            d = on(sh)
            beside.append(o.get("depth") is not None and self._takes_skin(sh, drawn, skin_))
            if beside[-1]:
                d = np.minimum(on(drawn), np.maximum(d, skin_ - self.depth))
            if o.get("depth") is None:
                # what comes off the skin (below) is no deeper than the skin: drawn on into the room behind it, a bead's
                # kept every web 5 mm clear of a room sensor's slotted wall, and the hood they tie to it stood loose
                d = np.maximum(d, self.depth - skin_)
            cut = np.minimum(cut, d)
            if o.get("depth") is None:
                self.through = np.minimum(self.through, d)

        def sunk(wall):
            """The openings cut to a depth, as solids that go through a wall this thick, less the skin that stays."""
            deep = [(dict(o, depth=float(o["depth"]) + wall), drawn, by)
                    for o, drawn, by in zip(ops or [], self.openings, beside) if o.get("depth") is not None]
            shapes = skin_openings([o for o, _, _ in deep], ext, study.base_dir) if deep else []
            return [q for sh, (o, drawn, by) in zip(shapes, deep) for q in self._films(drawn, [drawn] + self._under(sh, skin_) if by else [sh], o, skin_)]
        self.sunk = sunk
        self.cut = cut
        # a rib stands off the skin that is there: measured from skin an opening takes away, ribs hung across a
        # tray's open top and a hub's door. `lift` is how much further off the skin that stays is
        raw_depth = self.depth
        there = (self.depth > -1e-6) & (self.depth < self.wall0 - 1e-6) & (cut > 1e-6)
        self.lift = np.zeros(shape)
        if there.any() and (cut < 0).any():
            far = distance_transform_edt(~there, sampling=self.w) + self.wall0 - self.w
            self.lift = np.where(self.depth > 1e-6, np.maximum(far - self.depth, 0.0), 0.0)
            self.depth = self.depth + self.lift
        if ext is not half:
            # the wall follows the half's own outside: over a groove just past the parting face, the other half's wall
            # reached 0.3 mm into a watch's front and left a wafer all along the joint. `own` is the depth off the
            # surface that is this half's; half a wall of grace, for a side that leans out over the parting face
            face = (raw_depth > -1e-6) & (raw_depth < self.w) & (self.region > 0)
            if face.any():
                own = distance_transform_edt(~face, sampling=self.w) + 0.5 * self.w
                more = np.where(raw_depth > 1e-6, np.maximum(own - 0.5 * self.wall0 - self.depth, 0.0), 0.0)
                self.lift, self.depth = self.lift + more, self.depth + more
        # an opening with no depth is no way through, only what comes off the skin itself (the bead round a port, where
        # a part needs its room): what is drawn beside it stays whole. Cut by it, a rib beside an air slot lost 2 mm of
        # its length, and its tip read 1.65 times its limit floating there
        self.skin_only = [(sh, self._under(sh, skin_)) for o, sh in zip(ops or [], self.openings) if o.get("depth") is None]
        # (one that a part closes lets nothing else through: a watch's board stands on ledges in its display's window, and cut by
        # it they lost their top 0.9 mm)
        self.ports = [sh for o, sh in zip(ops or [], self.openings) if o.get("depth") is not None and not self._filling(o, sh)[1]]
        self.port = np.full(shape, 1e3)
        for o in self.ports:
            self.port = np.minimum(self.port, on(o))
        # a part's room and its way in clear everything designed; what is drawn gives way to a cut (a way in, a
        # bore), and the study's own skin to a bore alone, as in `run` (spec.Region.cuts)
        keep, taken, bore = (np.full(shape, 1e3) for _ in range(3))
        for k in study.keep_out:
            if k.opening in ("cut", "air"):    # `cut` has the openings, a wall past the skin: twice what a rib needs there
                continue
            d = on(_exact(k.shape, 2.0), pad=6.0)
            keep = np.minimum(keep, d)
            if k.cuts:
                taken = np.minimum(taken, d)
            if k.cuts and k.bore:
                bore = np.minimum(bore, d)
        # between two rooms closer than a rib is wide there is no rib, only a sliver no process makes: what a rib's
        # width does not fit into is left empty (an opening by half of it, given a sub-cell's play)
        fits = keep >= self.clearance + 0.5 * self.width
        self.tight = np.full(shape, 9.0)
        if fits.any() and not fits.all():
            # (from where that boundary runs between cells, not from the cells' middles: a web beside a pendant's
            # magnets ended in steps of a cell)
            tight, near = distance_transform_edt(~fits, sampling=self.w, return_indices=True)
            tight = tight - np.minimum(keep[tuple(near)] - self.clearance - 0.5 * self.width, self.w) - 0.5 * self.width - 0.25 * self.w
            self.tight = np.where(keep > 0, np.minimum(9.0, np.maximum(self.clearance - tight, 0.0)), 0.0)
            keep = np.where(keep > 0, np.minimum(keep, self.tight), keep)
        self.keep, self.taken, self.bore = keep, taken, bore
        self.drawn = min(float(raw.get("thickness") or wall), self.wall0)
        self.spare = np.minimum(np.minimum(bore, np.maximum(keep, self.drawn - self.depth)), self.region)
        # a web falls away beside its mount over as much as it is high
        self.mounts = {r.id: on(_exact(r.shape, self.depth.max()), pad=float(self.depth.max())) for r in study.preserve if r.id != "skin"}
        if self.one_way:
            # what no core or cutter gets out from under is solid down to the wall
            open_ = (self.depth >= self.wall0) & (cut > 0) & (keep > self.clearance)
            for k, d in self.mounts.items():
                under = np.moveaxis(np.where(open_ | (d < 0), d, 1e3), self.pull, 0)[::-side]
                under = np.moveaxis(np.minimum.accumulate(under, axis=0)[::-side], 0, self.pull)
                self.mounts[k] = np.where(open_, np.minimum(d, under), d)
        self.mount = np.minimum.reduce(list(self.mounts.values())) if self.mounts else np.full(shape, 1e3)
        self.grad = np.stack(np.gradient(self.depth, self.w), -1)
        self.grad /= np.maximum(np.linalg.norm(self.grad, axis=-1, keepdims=True), 1e-9)
        self.caps = {}
        self._shadows()
        self.holding, self.laid = {}, None
        self.band = contact_band(study, study.pitch or 0.5 * self.w)
        self.radius = reading_radius(mat, 0.0, width)[0]
        self._bodies()
        self.names = [c.name for c in study.load_cases]
        self.seconds = time.time() - t0

    def _takes_skin(self, deep, drawn, skin: float) -> bool:
        """Whether an opening run on past its drawn depth would cut skin that stays: a socket's notch, open through
        the roof as well, took 1.5 mm more of the roof behind it (a Raspberry Pi case, #168)."""
        lo, hi = deep.bounds()
        P = np.stack(np.meshgrid(*(np.arange(a + 0.2, b, 0.4) for a, b in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 3)
        P = P[(np.asarray(deep.sdf(P)) < -0.1) & (np.asarray(drawn.sdf(P)) > 0.1)]
        D = -np.asarray(self.ext.sdf(P)) if len(P) else np.zeros(0)
        return bool(((D > 0.1) & (D < skin - 0.1)).any())

    def _filling(self, o, q):
        """(whether the parts that stand in an opening, where the exterior is drawn hollow, cover over half its mouth; whether one
        of them comes up to the outside, within a wall, and closes it: a display in its window, not a socket behind its port).
        Only the hollow counts for the first: a cut goes on through the wall, and a board's edge behind it, in the room, made
        a pocket of a dev board's port, whose sides got a wall of their own 0.65 mm into that board."""
        import trimesh

        from .shapes import shape_from_spec
        from .sharp import exact_manifold
        from .spec import _leg_direction
        lo, hi = (np.asarray(b, float) for b in q.bounds())
        # a part where it sits, not its way in: a socket's nose, swept down through a cover's half of its port, filled that
        sits = {str(k.get("id")): k["shape"] for k in self.study.raw.get("keepOut") or [] if k.get("body") and k.get("insertFrom")}
        near = [shape_from_spec(sits[str(k.id)], self.study.base_dir) if str(k.id) in sits else k.shape for k in self.study.keep_out
                if not k.bore and not k.opening and not str(k.id).startswith(("room-", "lip-")) and "-growth" not in str(k.id)]
        near = [b for b in near if (np.asarray(b.bounds()[0]) < hi).all() and (np.asarray(b.bounds()[1]) > lo).all()]
        if not near:
            return False, False
        d = np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float)
        turn = trimesh.geometry.align_vectors(d, [0, 0, 1])[:3]
        m = exact_manifold(q)
        got = [(exact_manifold(b) ^ m) for b in near]
        flat = [g.transform(turn).project() for g in got]
        full = 0.5 * m.transform(turn).project().area()
        ext = exact_manifold(self.ext)
        hollow = [(g - ext).transform(turn).project() for g in got]

        def out(b):
            return float(max(np.where(d < 0, b[1], b[0]) @ -d for b in [np.reshape(b, (2, 3))]))
        mouth = min(out([lo, hi]), out(self.ext.bounds()))
        return sum(hollow[1:], hollow[0]).area() > full, any(
            f.area() > full and out(g.bounding_box()) > mouth - self.wall0 for f, g in zip(flat, got))

    def _lined(self, o, q):
        """(axis, sign, where its floor lies) if the exterior is drawn hollow at an opening deeper than the skin, down to a floor,
        or None: its sides are then drawn faces and keep their wall, as the layout leaves them room (placement._Rim) and the surface check asks (surfaceread._depth, the same rule).
        A desk hub's port, drawn 2 mm deep in a 1.2 mm wall, was filled and lost the last 0.8 mm of its lining all round (#221)."""
        from shapely.geometry import Polygon

        from .rimcheck import _outline
        from .surfaceread import _tool
        way, raw = o.get("inward", "+z"), self.study.raw.get("skin")
        if not (isinstance(way, str) and len(way) == 2):
            return None
        skin = float((raw.get("thickness") if isinstance(raw, dict) else raw) or self.wall0)
        tool, ax, sign = _tool(q), "xyz".index(way[1]), 1.0 if way[0] == "+" else -1.0
        start, end = (float(np.asarray(b.bounds())[k, ax]) if b is self.ext else float(b.bounds[k, ax])
                      for b, k in ((self.ext, 0 if sign > 0 else 1), (tool, 1 if sign > 0 else 0)))
        t, flat = np.arange(-0.1, sign * (end - start) + 0.15, 0.05), [k for k in range(3) if k != ax]
        loops = _outline(tool, ax, float(tool.bounds[:, ax].mean()))
        if not loops or not len(t):
            return None

        def met(P):
            """How far on from `start` each of P, taken along the way in, first lies in the exterior (inf: nowhere)."""
            Q = np.repeat(P[:, None], len(t), 1)
            Q[:, :, ax] = start + sign * t
            d = np.asarray(self.ext.sdf(Q.reshape(-1, 3))).reshape(len(P), -1)
            k, i = (d < 0).argmax(1), np.arange(len(P))
            part = np.where(k > 0, d[i, k] / np.minimum(d[i, k] - d[i, k - 1], -1e-9), 0.0)
            return np.where((d < 0).any(1), t[k] - 0.05 * np.clip(part, 0.0, 1.0), np.inf)
        mouth = met(np.concatenate(loops)[::4])
        mid = np.zeros((len(loops), 3))
        mid[:, flat] = [Polygon(loop[:, flat]).representative_point().coords[0] for loop in loops]
        mid = met(mid)
        deep = mid.min() - np.median(mouth)
        return (ax, sign, start + sign * float(mid.max())) if np.isfinite(deep) and deep > skin + 0.5 else None

    @staticmethod
    def _round(bead, o, q) -> bool:
        """Whether what has these bounds goes all the way round an opening."""
        from .spec import _leg_direction
        (b0, b1), (lo, hi) = (np.asarray(b, float) for b in (bead, q.bounds()))
        way = np.argmax(np.abs(_leg_direction(o.get("inward", "+z"), "inward")))
        return bool((np.minimum(b1, hi) > np.maximum(b0, lo)).all() and (np.delete(np.maximum(b0 - lo, hi - b1), way) < 0.1).all())

    def _filled(self, ops, bare=()):
        """The exterior with the openings it is already drawn with filled up: what depth is measured from. A slat
        between two air slots is 0.5 mm from one of them at every depth, so it was given twice the wall, and the bead
        round the slots cut through it and the web on it (a room sensor's cover). One that a part stands in over half its
        mouth is no slot but a pocket, whose sides are the outside's and have their wall (round a watch's display they were
        left out, and the room broke into the pocket). The exterior itself where it is drawn whole. `lined` keeps, of each opening whose
        sides are drawn faces, the exterior with that one filled as well, the opening, and its floor (axis, sign, where): for `under`.
        `bare`: the bounds of what comes off round an opening whose sides have no wall, whatever stands in it."""
        from .shapes import MeshShape, main_piece, trimesh_from_manifold
        from .sharp import exact_manifold
        from .spec import _leg_direction
        import manifold3d as m3d
        cut, lined = [], []
        for o, q in zip(ops or [], self.openings):
            if o.get("depth") is None:
                continue
            floor = self._lined(o, q)
            if floor:
                lined.append((o, q, floor))
            elif any(self._round(b, o, q) for b in bare) or not self._filling(o, q)[0]:
                cut.append((o, q))
        self.lined = []
        if not cut and not lined:
            return self.ext
        whole = exact_manifold(self.ext)
        mesh = main_piece(whole)[0]
        T, C, N, A = mesh.triangles, mesh.triangles_center, mesh.face_normals, mesh.area_faces

        def plugs(o, q):
            lo, hi = (np.asarray(b, float) for b in q.bounds())
            by = np.nonzero(((T.max(1) > lo - 0.2) & (T.min(1) < hi + 0.2)).all(1))[0]
            side = by[np.abs(N[by] @ np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float)) < 0.5]
            # its walls are there: more of them than a wall's own square (its silhouette is read to a tenth of a millimetre)
            if not len(side) or A[side[np.abs(np.asarray(q.sdf(C[side]))) < 0.15]].sum() <= self.wall0 ** 2:
                return []
            out = []
            for b in exact_manifold(q).decompose():
                box = np.array(b.bounding_box()).reshape(2, 3)
                c, size = box.mean(0), np.maximum(np.ptp(box, axis=0), 1e-6)
                out.append(b.translate(tuple(-c)).scale(tuple((size + 0.2) / size)).translate(tuple(c)))
            return out

        def filled(fill):
            return MeshShape(main_piece(m3d.Manifold.batch_boolean([whole] + fill, m3d.OpType.Add))[0]) if fill else self.ext
        fill = [b for o, q in cut for b in plugs(o, q)]
        for o, q, floor in lined:
            more = plugs(o, q)
            if more:
                port = MeshShape(trimesh_from_manifold(exact_manifold(q)))
                self.lined.append((filled(fill + more), port, *floor))
        return filled(fill)

    def under(self, P, wall: float | None = None):
        """How deep points lie under the outside, mm. The lining of a port drawn hollow ends at the port's own floor, where a
        point is as deep as in a wall without the port: measured off the floor's edge, a desk hub's ran on a whole wall past it
        and hung in the room, rolled under."""
        D, wall = -np.asarray(self.outside.sdf(P)), self.wall0 if wall is None else wall
        for whole, port, ax, sign, floor in self.lined:
            lo, hi = (np.asarray(b, float) for b in port.bounds())
            q = np.nonzero(np.linalg.norm(np.maximum(np.maximum(lo - P, P - hi), 0.0), axis=1) < D + wall)[0]
            if len(q):
                # the lining is a wall thick round the port and ends flat at its floor, its edge rounded as a rib's top is;
                # the wall behind it is the wall without the port, and the two meet in the fillet ribs have
                past = sign * (P[q, ax] - floor) + wall
                lining = -_blend(-np.asarray(port.sdf(P[q])), -past, 0.35 * wall)
                D[q] = _blend(-np.asarray(whole.sdf(P[q])), lining, 0.5 * wall)
        return D

    def _under(self, shape, skin: float, step: float = 0.3) -> list:
        """What of `shape` lies deeper than the skin, as solids: its own faces, and the skin's inner face."""
        import trimesh

        from .narrowband import narrowband_mc
        from .shapes import MeshShape, trimesh_from_manifold, manifold_from_trimesh
        from .sharp import exact_manifold
        lo, hi = (np.asarray(b, float) for b in shape.bounds())
        lo = lo - 3 * step
        V, F, _ = narrowband_mc(lambda P: skin - self.under(P), lo,
                                np.ceil((hi - lo) / step).astype(int) + 4, step, lipschitz=1.5)
        if not len(F):
            return []
        core = trimesh.Trimesh(V, F, process=False)
        if core.volume < 0:
            core.invert()
        left = exact_manifold(shape) ^ manifold_from_trimesh(core)
        return [] if left.is_empty() else [MeshShape(trimesh_from_manifold(left))]

    def _films(self, drawn, cuts, o, skin: float) -> list:
        """`cuts`, and what an opening leaves standing ahead of it where that is under half a skin thick the way
        it goes in: a watch's port ended 0.02 mm short of its display's window and left a film across the gap."""
        from .shapes import MeshShape, trimesh_from_manifold
        from .sharp import exact_manifold
        from .spec import _leg_direction
        go = 0.5 * skin * np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float)
        drawn, ext = exact_manifold(drawn), exact_manifold(self.ext)
        for q, other in zip(self.openings, self.ops):
            ext = ext - exact_manifold(q) if other.get("depth") is not None else ext
        # in the way of the opening, and out in the open half a skin further on. What of it is air is cut too, so that no
        # face of the cut lies in the face it opens
        cut = drawn.translate(tuple(go)) - ext.translate(tuple(-go))
        if (cut ^ ext).volume() < 1e-3 * skin ** 3:
            return cuts
        return cuts + [MeshShape(trimesh_from_manifold(cut))]

    def _bodies(self):
        """The room between the wall and each part inside (its body where it
        sits, not its way in), and which mount carries it: a part moves with
        its mount, so what counts is how far the wall moves against it. A plug's socket is left out: a metal shell made
        to take a plug's pushes, which a rim bending over it does not match (3 N where a puck's lid is pressed shut with
        72, of the 20 its plug is pulled out with; kept off it, the lid took 2 g more on 4.5). Assumed of every socket."""
        from .shapes import shape_from_spec

        raw = self.study.raw if isinstance(self.study.raw, dict) else {}
        room = np.full(self.depth.shape, 1e3)
        self.owner = np.full(self.depth.shape, -1, np.int16)
        self.carriers = [k for k in self.mounts]
        for k in raw.get("keepOut") or []:
            if not (k.get("body") and k.get("insertFrom")) or k.get("connector"):
                continue
            d = self._on(shape_from_spec(k["shape"], self.study.base_dir), 12.0)
            mid = f"mount-{k['id']}"
            near = d < room
            room = np.where(near, d, room)
            self.owner[near] = self.carriers.index(mid) if mid in self.carriers else -1
        self.room = room

    def prepare(self, planes):
        """The wall model over every cell the skin, the mounts or a rib in one of `planes` can reach."""
        self.planes, self.laid = list(planes), None
        self._cells()
        self._loads()
        self.travels = self._travels()
        self.bases = self.basis(self.planes)
        self.planes = [p for p, b in zip(self.planes, self.bases) if len(b["idx"])]
        self.bases = [b for b in self.bases if len(b["idx"])]
        return self

    # ---- what the mounts stand off

    def _shadows(self):
        """`reach`: how high a rib may be at each point; its webs add theirs (`_cells`)."""
        self.reach = np.full(self.depth.shape, self.most)
        self.hung = {}                  # what a tie holds: a piece of a mount, by its distance
        self.tied, self.rooted = {}, set()
        for mid, d in self.mounts.items():
            # one that runs into the wall itself, every piece of it, needs a web only where a load says so (into it by
            # less than a cell counts: a lip's and its snaps' roots go 0.3 mm in, and each snap of a Raspberry Pi case
            # got a buttress no load asked for. One held by too little is found on the solid, `hanging`)
            lab, n = label(d < 0, np.ones((3, 3, 3)))
            meets = (np.maximum(d, self.depth - self.wall0) < 0.5 * self.w) & (self.depth > 0) & (self.region > 0)
            if n and len(np.setdiff1d(grey_dilation(lab, size=(3, 3, 3))[meets], [0])) == n:
                self.rooted.add(mid)

    def _way(self, on, axes, at=slice(None)):
        """The shortest way from what is `on` (lattice, or its slice `at`) straight to the wall along one of `axes`, as (length,
        axis, sign). One that does not get there for most of its face is none: out of the open parting face, say."""
        depth, keep, region = (q[at] for q in (self.depth, self.keep, self.region))
        best = None
        for k, a in enumerate(axes):
            for s in (-1, 1):
                back, flip = ((slice(None),) * k + (slice(None, None, q),) for q in (-s, s))
                past = np.maximum.accumulate(on[flip], axis=k)[flip] & (depth > 0) & (region > 0)
                sh = past & ~on
                # where the last of it stands, and on from there
                last = past & ~np.roll(np.maximum.accumulate(on[back], axis=k)[back], -s, axis=k)
                face = on.any(axis=k).sum()
                length = sh.sum() / face * self.w + 1e3 * ((sh & (keep < 0)).sum() > 0.5 * sh.sum())
                length += 1e3 * ((last & (depth < self.wall0)).any(axis=k).sum() < 0.5 * face)
                if best is None or length < best[0]:
                    best = (length, a, s)
        return best

    def _under_top(self, a, sign, top):
        """How high over the wall a web stands whose top is `top` (up from the wall `sign` along axis `a`), by point."""
        up = (-sign * self.ax[a]).reshape([-1 if i == a else 1 for i in range(3)])
        over = top - up
        return np.where(over > -2 * self.w, np.maximum(self.depth - self.wall0 + over, 0.0), 0.0).astype(np.float32)

    def lines(self, plane, ids=None):
        """The tops of the webs in `plane` (that hold `ids`): [(axis and way to the wall, the axis along it, places, how far
        up)]. Each piece of a mount the plane crosses gets its own: to the wall by the shortest way, as tall as that
        piece, and down to the wall at 45 degrees either side in straight lines (ended square, a web leaves a notch at its foot: the
        first puck broke there, 0.76 of 1.5 on tetrahedra; measured as depth under the outside, off the mount's tallest
        piece, it swooped round the outside's corners and stood 12 mm tall behind a 6 mm stop). Straight from one to the
        next where the dip between them is less than half the lower one's height (assumed: as deep as the mounts happen to
        stand apart, such dips looked like steps along a puck's ribs)."""
        a, c = plane
        ids = self.holding.get((a, round(c, 3)), ()) if ids is None else ids
        slab = np.nonzero(np.abs(self.ax[a] - c) <= max(0.5 * self.width, 0.51 * self.w))[0]
        at = (slice(None),) * a + (int(np.argmin(np.abs(self.ax[a] - c))),)
        axes = [i for i in range(3) if i != a]
        ways = {}
        for k in ids:
            d = np.take(self.hung[k] if k in self.hung else self.mounts[k], slab, a).min(a)
            # (a snap's arm past the parting line is none of this half's: webs as tall as it bound it to the floor)
            pieces, n = label((d < 0) & (self.region[at] > 0), np.ones((3, 3)))
            for q in range(1, n + 1):
                on = pieces == q
                _, b, sign = self._way(on, axes, at)
                u = axes[1 - axes.index(b)]
                up = (-sign * self.ax[b]).reshape((-1, 1) if b < u else (1, -1))
                t = np.where(on, up - d, -np.inf).max(axes.index(b))
                x = np.nonzero(np.isfinite(t))[0]
                ways.setdefault((b, sign), []).append((t[x, None] - np.abs(self.ax[u][x, None] - self.ax[u])).max(0))
        out = []
        for (b, sign), ts in ways.items():
            u = axes[1 - axes.index(b)]
            t = np.maximum.reduce(ts)
            D = self.depth[at]
            D = D if b > u else D.T                                     # along u, then to the wall
            wall = np.where(D > self.wall0, -sign * self.ax[b], np.inf).min(1)
            tall = t - wall
            peaks = np.nonzero((tall > 0) & (t >= np.r_[t[0], t[:-1]] - 1e-6) & (t >= np.r_[t[1:], t[-1]] - 1e-6))[0]
            filled = True
            while filled:                                               # until no dip is left: lines meet at a peak too
                filled = False
                for x, y in zip(peaks[:-1], peaks[1:]):
                    if y > x + 1 and tall[x:y + 1].min() > 0.5 * min(tall[x], tall[y]):
                        line = np.interp(np.arange(x, y + 1), [x, y], t[[x, y]])
                        t[x:y + 1] = np.maximum(t[x:y + 1], line)
                for k in range(1, len(peaks) - 1):
                    x, m, y = peaks[k - 1:k + 2]
                    if tall[x:y + 1].min() > 0.5 * min(tall[x], tall[y]) and t[m] < np.interp(m, [x, y], t[[x, y]]) - 1e-6:
                        peaks, filled = np.delete(peaks, k), True
                        break
                tall = t - wall
            out.append((b, sign, u, self.ax[u], t))
        return out

    def tie(self, loose):
        """A web of its own for each piece of a mount that hangs by too little (`hanging`'s rows): the two webs a mount
        gets run one way, and a watch front's board stops stand on all four sides of it."""
        P = np.meshgrid(*self.ax, indexing="ij", sparse=True)
        for k, q in enumerate(loose):
            lo, hi = np.array(q["box"])
            by = np.max(np.broadcast_arrays(*(np.maximum(lo[i] - P[i], P[i] - hi[i]) for i in range(3))), axis=0)
            d = np.maximum(self.mounts[q["id"]], by - self.w)
            if (d < 0).any():
                self.hung[key := f"{q['id']}@{k}"] = d
                across = [i for i in range(3) if i not in (self.pull, self._way(d < 0, range(3))[1])]
                a = max(across, key=lambda i: hi[i] - lo[i])
                self.tied[key] = (a, float(0.5 * (lo[a] + hi[a])))

    def _cells(self):
        s, n = self.sub, self.n
        near = -0.5 * self.w
        rib = np.zeros(self.depth.shape, bool)
        for a, c in self.planes:
            k = np.nonzero(np.abs(self.ax[a] - c) < 0.5 * (self.width + self.w))[0]
            at = [slice(None)] * 3
            at[a] = k
            rib[tuple(at)] = True
            web = self.web((a, c))
            if web is not None:
                self.reach[tuple(at)] = np.maximum(self.reach[tuple(at)], web[tuple(at)])
        rib &= (self.keep > self.clearance - self.w) & (self.depth < self.wall0 * 1.6 + self.reach)
        can = (self.depth > near) & \
            ((self.cut > near) & (((self.depth < self.wall0 * 1.6) & (self.spare > near)) |
                                  (rib & (self.keep > 0) & (self.region > near))) |
             ((self.port > near) & (self.mount < self.w) & (self.taken > 0)))
        block = can.reshape(n[0], s, n[1], s, n[2], s).any(axis=(1, 3, 5))
        self.cells = np.argwhere(block)
        self.model = WallModel(self.lo, self.h, self.cells, self.material.E, self.material.nu, s)
        # (m, s^3) flat indices of each cell's sub-cells in the lattice
        i = self.cells[:, None, :] * s + np.stack(np.meshgrid(*[np.arange(s)] * 3, indexing="ij"), -1).reshape(1, -1, 3)
        sh = self.depth.shape
        self.flat = (i[..., 0] * sh[1] + i[..., 1]) * sh[2] + i[..., 2]

    def at(self, a):
        """A lattice array on the active cells' sub-cells."""
        return a.reshape(-1, *a.shape[3:])[self.flat]

    # ---- loads

    def _loads(self):
        st, m = self.study, self.model
        skin = (self.depth > 0) & (self.depth < self.wall0) & (self.cut > 0) & (self.spare > 0)
        solid = self.at(skin | ((self.mount < 0) & (self.taken > 0)))
        P = m.points().reshape(-1, 3)
        memo, pad, on_skin = {}, self.band + self.h, self.at(skin)
        drawn = {id(q.shape) for q in list(st.preserve) + list(st.keep_out)}
        where = self.at(np.arange(self.depth.size).reshape(self.depth.shape)).ravel()

        def weight(shape):
            k = id(shape)
            if k not in memo:
                blo, bhi = shape.bounds()
                near = np.nonzero(solid.ravel() & np.all((P > np.asarray(blo) - pad) &
                                                         (P < np.asarray(bhi) + pad), 1))[0]
                d = np.full(len(P), 1e3)
                if len(near) and shape.kind == "box":
                    d[near] = shape.sdf(P[near])
                elif len(near):
                    # a layout asks for the same shapes at the same points as the last one did
                    # (kept by point, not on the whole grid: a thousand grids of a puck's patches held 3 GB)
                    _, ids, had = self._sdfs.get(k, (shape, np.zeros(0, np.int64), np.zeros(0, np.float32)))
                    new = near[~np.isin(where[near], ids)]
                    if len(new):
                        ids, had = np.r_[ids, where[new]], np.r_[had, np.asarray(shape.sdf(P[new]), np.float32)]
                        by = np.argsort(ids)
                        ids, had = ids[by], had[by]
                        self._sdfs[k] = shape, ids, had
                    d[near] = had[np.searchsorted(ids, where[near])]
                d = d.reshape(solid.shape)
                w = (d <= 0) & solid
                if not w.any():
                    w = (d <= d[solid].min() + self.w) & solid
                out = (d, w.astype(float))
                if k not in drawn:
                    return out                     # a load's own patch is asked for once: 542 of them held 5 GB
                memo[k] = out
            return memo[k]
        F = []
        self.flats = []
        held = np.full(solid.shape, np.inf)
        for case in st.load_cases:
            f = np.zeros(m.n)
            flats = []
            for ld in case.loads:
                sh = st.region_shape(ld.region)[0] if ld.region is not None else None
                if ld.region == "skin":
                    # the skin's own weight on a slice of it: a body force, not a contact
                    w = on_skin
                    if ld.shape is not None:
                        d = weight(ld.shape)[0]
                        w = on_skin & (d <= 0)
                        if not w.any():
                            # a slice thinner than a sub-cell (the 0.4 mm of a seam's rim) acts on the nearest of it;
                            # left out, a watch's back lost 20 N of the plug's push
                            w = on_skin & (d <= d[on_skin].min() + self.w)
                    w = w.astype(float)
                    if _hard(ld):                           # the edge of a part that leans on the wall
                        flats.append(self._tiles(w, ld.force, ld.shape, ld.moment, ld.body, ld.gap))
                        if ld.body:
                            f += m.load(w, _rubs(ld))
                        continue
                    f += m.load(w, ld.force, ld.moment)
                    continue
                if sh is None or ld.shape is not None:
                    sh = ld.shape
                d, w = weight(sh)
                if _hard(ld):
                    flats.append(self._tiles(w, ld.force, sh, ld.moment))
                    continue
                f += m.load(w, ld.force, ld.moment)
            F.append(f)
            self.flats.append(flats)
        self.F = np.stack(F, 1)
        springs = np.zeros(m.n)
        for sup in st.supports:
            d, w = weight(sup.shape if sup.shape is not None else st.region_shape(sup.region)[0])
            k = m.hold(w, self.material.E * 1e2)
            for a in range(3):
                if sup.fix[a]:
                    springs[a::3] += k[a::3]
            held = np.minimum(held, d)
        self.drift = None
        if st.balanced:                                     # nothing holds it, and nothing has to: three points stop the drift
            from .balance import at_rest, three_points
            from .fem import rigid_body_modes
            of = m.load(solid.astype(float), (1.0, 0.0, 0.0))[::3]
            self.drift = of, rigid_body_modes(m.nodes)
            for c, flats in enumerate(self.flats):
                f = self.F[:, c] + sum(q["unit"] @ q["even"] for q in flats)
                self.F[:, c] += at_rest(st.load_cases[c].name, f, m.nodes, of) - f
            springs[three_points(m.nodes, np.nonzero(of > 0.01 * of.max())[0]).ravel()] = self.material.E * 1e2 * m.dv
        self.springs = springs
        self.counted = held > self.band
        self.skin_solid = solid

    def _tiles(self, w, force, shape, moment=(0.0, 0.0, 0.0), body=None, gap=0.0):
        """The face a hard floor pushes on in about _TILES tiles: the nodal force of one newton on each,
        their centres, and the resultant (the even push's own, which keeps the case in balance; one with a `moment` about the
        middle of its box goes through the point that gives). With a `body` it is square to the wall, and read by sub-cells across it."""
        from .shapes import Box

        on, sub = np.nonzero(w)
        P = self.model.points_of(np.arange(len(w)))[on, sub]
        force = np.asarray(force, float)
        k = int(np.argmax(np.abs(force)))
        if body:
            force = force * (np.arange(3) == k)
        size = float(np.linalg.norm(force))
        n = force / size
        across = [a for a in range(3) if a != k]
        lo, hi = P.min(0) - 0.5 * self.w, P.max(0) + 0.5 * self.w
        side = max(np.sqrt(np.prod((hi - lo)[across]) / _TILES), self.h)
        fine = np.where((hi - lo)[across] < (hi - lo)[across].max(), self.w, side) if body else side
        cut = np.maximum(np.round((hi - lo)[across] / fine).astype(int), 1)
        ij = np.minimum(((P[:, across] - lo[across]) / (hi - lo)[across] * cut).astype(int), cut - 1)
        kind, tile = np.unique(ij[:, 0] * cut[1] + ij[:, 1], return_inverse=True)
        share = np.bincount(tile) / len(P)
        units, centres, boxes = [], [], []
        blo, bhi = (np.asarray(v, float) for v in shape.bounds())
        for t, key in enumerate(kind):
            q = tile == t
            v = np.zeros(w.shape)
            v[on[q], sub[q]] = 1.0
            units.append(sp.csc_matrix(self.model.load(v, n)[:, None]))
            centres.append(P[q][:, across].mean(0))
            a, b = blo.copy(), bhi.copy()
            at = np.array([key // cut[1], key % cut[1]])
            step = (hi - lo)[across] / cut
            a[across], b[across] = lo[across] + at * step, lo[across] + (at + 1) * step
            boxes.append(Box(a, b))
        # held to the even push's force and the point it goes through
        fit = np.vstack([np.ones(len(kind)), (np.array(centres) - lo[across]).T])
        total, even = size * (fit @ share), size * share
        if np.any(moment):
            from scipy.optimize import nnls
            through = 0.5 * (blo + bhi) + np.cross(n, np.asarray(moment, float)) / size
            total = size * np.append(1.0, (through - lo)[across])
            # the evenest push that goes through it, to start from
            tight = 1e4 * np.diag(1.0 / np.maximum(np.append(1.0, (hi - lo)[across]), 1e-9))
            even = nnls(np.vstack([tight @ fit, np.eye(len(share))]), np.concatenate([tight @ total, even]))[0]
            total = fit @ even                              # (to the last digit; a point past the outermost tiles comes back to them)
        return {"unit": sp.hstack(units, format="csc"), "fit": fit, "sum": total, "even": even, "n": n, "boxes": boxes,
                "body": body, "gap": gap, "at": np.array([P[tile == t].mean(0) for t in range(len(kind))]), "along": across[int(np.argmax((hi - lo)[across]))]}

    def landed(self, pushes):
        """The study with each hard floor's push written out tile by tile, for a reader that takes forces."""
        from dataclasses import replace

        from .spec import Load

        cases = []
        for case, ps, flats in zip(self.study.load_cases, pushes, self.flats):
            loads = [ld for ld in case.loads if not _hard(ld)]
            loads += [replace(ld, force=_rubs(ld), moment=np.zeros(3), distribution="uniform", body=None, gap=0.0)
                      for ld in case.loads if _hard(ld) and ld.body and np.any(_rubs(ld))]
            loads += [Load(None, box, q * f["n"]) for f, p in zip(flats, ps) for box, q in zip(f["boxes"], p) if q > 0]
            cases.append(replace(case, loads=loads))
        return replace(self.study, load_cases=cases) if any(self.flats) else self.study

    @staticmethod
    def _wrench(flats, n):
        """What the tiles of every wall one stiff part leans on have to add up to between them: its force each way they push, and its
        turn in its own plane. Which wall takes what, and where along it, is the contact's. (Not its turn about the edge itself: the
        edge bears at the height where the wall is stiff, half its 1.6 mm off at most, and what the part rests on, 50 mm apart, holds that.)"""
        f = max((f for _, f in flats), key=lambda f: np.ptp(f["at"][:, f["along"]]))
        up = np.cross(f["n"], np.eye(3)[f["along"]])
        at = np.concatenate([f["at"] for _, f in flats]).mean(0)
        rows = np.zeros((4, n))
        for on, f in flats:
            rows[:3, on] = f["n"][:, None]
            rows[3, on] = np.cross(f["at"] - at, f["n"]) @ up
        return rows[np.abs(rows).max(axis=1) > 1e-9]

    def _floor(self, again, u):
        """Displacements with every hard floor's push where the part meets it: tile forces p >= 0 with the
        given resultant, the face staying on one plane wherever it is pushed (least complementary energy).
        What one stiff part puts on several walls is solved together, each wall a gap away from it (`Load.body`).
        Returns them, `held(v)`, which puts the same contact into other right-hand sides' displacements (the
        adjoint's, two a case, then one for each case of `more`), and the push on each tile."""
        kept = {}
        u = u.copy()
        for c, flats in enumerate(self.flats):
            if not flats:
                continue
            T = sp.hstack([f["unit"] for f in flats], format="csc")
            U = again(T.toarray())
            ends = np.cumsum([0] + [f["unit"].shape[1] for f in flats])
            even = np.concatenate([f["even"] for f in flats])
            A, b = [], []
            for i, f in enumerate(flats):
                if not f["body"]:
                    rows = np.zeros((3, len(even)))
                    rows[:, ends[i]:ends[i + 1]] = f["fit"]
                    A.append(rows)
                    b.append(f["sum"])
            for body in dict.fromkeys(f["body"] for f in flats if f["body"]):
                rows = self._wrench([(slice(ends[i], ends[i + 1]), f) for i, f in enumerate(flats) if f["body"] == body], len(even))
                A.append(rows)
                b.append(rows @ even)
            A, b = np.concatenate(A), np.concatenate(b)
            C = T.T @ U
            C = 0.5 * (C + C.T)
            p, on = _push(C, T.T @ u[:, c] + np.repeat([f["gap"] for f in flats], np.diff(ends)), A, b, even)
            u[:, c] += U @ p
            kept[c] = (T, C, A, on, [p[ends[i]:ends[i + 1]] for i in range(len(flats))])

        def held(v, more=()):
            if not kept:
                return v
            f = np.zeros_like(v)
            for c, (T, C, A, on, _) in kept.items():
                for k in (2 * c, 2 * c + 1, *(2 * len(self.flats) + i for i, q in enumerate(more) if q == c)):
                    f[:, k] = T @ _tied(C, T.T @ v[:, k], A, np.zeros(len(A)), on)
            return v + again(f)
        return u, held, [kept[c][4] if c in kept else [] for c in range(len(self.flats))]

    # ---- the design on the grid

    def breadth(self, P):
        """The rib's width at points (..., 3)."""
        up = np.maximum(self.side * (P[..., self.pull] - self.floor) - self.wall0, 0.0)
        return np.maximum(self.width - 2 * self.slope * up, 0.0)

    @staticmethod
    def leaning(n, web):
        """> 0 (about mm) where a rib across an axis would run along the wall and not stand on it: the wall's
        normal there is `n` along that axis. Such a rib is a second wall with a pocket shut in behind it,
        so past 45 degrees there is none, but for the webs under a mount."""
        return np.where(web > 0, -9.0, 6.0 * (np.abs(n) - np.sqrt(0.5)))

    def layout(self, axes=None, pitch: float = 6.0):
        """Candidate rib planes across `axes` (the two that contain the pull), `pitch` apart, centred. None
        stands nearer a side wall than `apart`."""
        axes = [a for a in range(3) if a != self.pull] if axes is None else axes
        out = []
        for a in axes:
            lo, hi = self.box[0][a], self.box[1][a]
            mid = 0.5 * (lo + hi)
            clear = self.apart + 0.5 * self.width if self.apart else 0.0
            k = int((0.5 * (hi - lo) - self.wall0 - clear) / pitch)
            out += [(a, mid + i * pitch) for i in range(-k, k + 1)]
        return out

    def crossed(self, planes, every: bool | None = False):
        """`planes`, with two near the ends of each mount's longer side picked (or added) to be webs that
        always reach it: a mount on one web tips, and one no rib need reach floats. `every`: all the planes
        that cross a mount do; None: only the mounts that do not stand on the wall by themselves get theirs.

        Two planes stand `apart` or more clear of each other, as ribs should (and a cutter gets
        in): the smallest mounts, which leave least choice, place their webs first, the larger use
        those where they can, and a plane that holds nothing gives way to a web beside it. Then `opened`."""
        out = [(a, self.beside(a, c)) for a, c in planes]
        self.holding = {}
        step = self.apart + self.width if self.apart else 0.0
        spans = []
        for mid in self.mounts:
            if not (self.mounts[mid] < 0).any() or every is None and mid in self.rooted:
                continue
            idx = np.argwhere(self.mounts[mid] < 0)
            lo, hi = self.lo + self.w * idx.min(0), self.lo + self.w * (idx.max(0) + 1)
            a = max((i for i in range(3) if i != self.pull), key=lambda i: hi[i] - lo[i])
            # where a web's whole width stands in the mount, or the middle of what is thinner: half off a puck's post, its
            # edge ran in saw teeth down the post's side
            k = np.unique(idx[:, a])
            runs = np.split(k, np.nonzero(np.diff(k) > 1)[0] + 1)
            trim = int(round(0.5 * self.width / self.w))
            there = np.concatenate([q[trim:-trim] if len(q) > 2 * trim else q[(len(q) - 1) // 2:len(q) // 2 + 1] for q in runs])
            spans.append((hi[a] - lo[a], mid, a, lo, hi, self.ax[a][there]))
        for size, mid, a, lo, hi, there in sorted(spans, key=lambda s: s[0]) if step else spans:
            ends = (0.2, 0.8) if size > 4 * self.width else (0.5,)
            if len(ends) == 2 and 0.6 * size < step:
                # its two webs go out to its ends, or become one where even those are too near each other
                in_ = 0.5 * self.width / size
                ends = (in_, 1.0 - in_) if size - self.width >= step else (0.5,)
            for f in ends:
                # where a piece of it stands: 0.2 in from the end of a puck's battery stops there was none to hold
                at = there[np.argmin(np.abs(there - lo[a] - f * size))]
                met = [c for b, c in out if b == a and np.abs(there - c).min() < self.w]
                held = [c for c in met if (a, round(c, 3)) in self.holding]
                near = min(met, key=lambda c: abs(c - at), default=np.inf)
                web = min(held, key=lambda c: abs(c - at), default=np.inf)
                if abs(web - at) <= 0.2 * size or (abs(web - at) < step and lo[a] < web < hi[a]):
                    near = web
                elif abs(near - at) > 0.2 * size:
                    near = self.beside(a, float(at), self.web((a, float(at)), [mid]))
                    if np.abs(there - near).min() >= self.w or any(abs(c - near) < step for c in held):
                        near = float(at)                  # room beside it comes before a clean face
                    out.append((a, near))
                self.holding.setdefault((a, round(near, 3)), set()).add(mid)
                out = [(b, c) for b, c in out if b != a or abs(c - near) >= step or c == near
                       or (b, round(c, 3)) in self.holding]
        for key, (a, c) in self.tied.items():
            self.holding.setdefault((a, round(c, 3)), set()).add(key)
            out = [(b, q) for b, q in out if b != a or abs(q - c) >= step or (b, round(q, 3)) in self.holding and q != c] + [(a, c)]
        out = self.opened(out)
        if every:
            for _, mid, _, lo, hi, _ in spans:
                for b, c in out:
                    if b != self.pull and lo[b] < c < hi[b]:
                        self.holding.setdefault((b, round(c, 3)), set()).add(mid)
        return out

    def beside(self, a, c, web=None):
        """The place nearest c, within a rib's width, where a plane across `a` is least shaved: a part's room that
        runs along it and takes one of its faces but not the other leaves a sliver too thin to make. For a `web` (how high it
        stands, a grid) an opening it crosses counts too: behind a row of slots it stands on a slat."""
        from scipy.ndimage import map_coordinates
        P = np.stack(np.meshgrid(*[self.ax[i] if i != a else [0.0] for i in range(3)], indexing="ij"), -1).reshape(-1, 3)

        def shaved(c):
            on = []
            high = self.most
            for f in (-0.5, 0.5):
                P[:, a] = c + f * self.width
                at = ((P - self.lo) / self.w - 0.5).T
                k, d, m, o = (map_coordinates(np.minimum(v, 9.0), at, order=1, mode="nearest") for v in (self.keep, self.depth, self.mount, self.cut))
                if web is not None:
                    high = map_coordinates(web, at, order=1, mode="nearest")
                on.append((k, (d > 0) & (d < self.wall0 + high) & (m > 0), web is not None and (o < 0) & (high > 0)))
            (k0, r0, o0), (k1, r1, o1) = on
            return int((r0 & r1 & (((k0 > self.clearance) != (k1 > self.clearance)) | o0 | o1)).sum())
        reach = self.width + self.clearance
        shift = sorted(np.linspace(-reach, reach, 21), key=abs)
        n = [shaved(c + d) for d in shift]
        # a round part shaves every plane somewhere: a plane moves only for a place that spares it most of that
        # (a web's slots are in its way wherever it stands on them, and any it can miss is worth the step)
        return c if min(n) > (0.5 if web is None else 0.9) * n[0] else float(c + shift[int(np.argmin(n))])

    def opened(self, planes):
        """`planes`, with every pocket its ribs would shut opened: a ball of the exit's size has to get out of
        wherever it fits, or powder stays. The ribs round such a pocket stand no higher than lets it out (`caps`,
        mm by plane), and one that could then hardly stand is left out unless it holds a mount. What the wall, the
        mounts and their webs shut by themselves is not a rib's doing."""
        from scipy.ndimage import label
        self.caps = {}
        if not self.exit:
            return planes
        pad, r = int(np.ceil(self.exit / self.w)) + 2, 0.5 * self.exit
        ball = 4.0 / 3.0 * np.pi * r ** 3 / self.w ** 3
        part = (((self.depth < self.wall0) & (self.spare > 0)) | (self.mount < 0)) & (self.cut > 0) & (self.depth > 0)
        can = (self.keep > self.clearance) & (self.region > 0) & (self.cut > 0)
        slab, webs = [], [self.web(p) for p in planes]
        for (a, c), web in zip(planes, webs):
            slab.append(can & (np.abs(self.ax[a] - c) < 0.5 * self.width).reshape([-1 if i == a else 1 for i in range(3)]))
            if web is not None:
                part = part | (slab[-1] & (self.depth < self.wall0 + web))

        def held(high):
            """Where such a ball's middle can be but not get out from, with the ribs `high`."""
            solid = part.copy()
            for q, h in zip(slab, high):
                solid |= q & (self.depth < self.wall0 + h)
            # (a face lies half a sub-cell before the middle of the first solid one)
            lab, _ = label(distance_transform_edt(~np.pad(solid, pad)) * self.w >= r + 0.5 * self.w)
            return ((lab > 0) & (lab != lab[0, 0, 0]))[(slice(pad, -pad),) * 3]
        own = held([0.0] * len(planes))

        def shut(high):
            """... in a pocket where two balls of powder or more stay (processcheck._escapes draws the same line)."""
            q = held(high) & ~own
            if q.any():
                d, near = distance_transform_edt(~q, return_indices=True)
                lab = label(q)[0]
                n = np.bincount(lab[tuple(i[d * self.w <= r] for i in near)], minlength=lab.max() + 1)
                n[0] = 0
                q = (n >= 2 * ball)[lab]
            return q
        high = [self.most] * len(planes)
        while (q := shut(high)).any():
            by = distance_transform_edt(~q) * self.w <= r + 1.5 * self.w
            near = [i for i, s in enumerate(slab) if high[i] and (s & by & (self.depth < self.wall0 + high[i])).any()]
            if not near:
                break
            lo, hi = 0.0, max(high[i] for i in near)
            while hi - lo > self.w:
                mid = 0.5 * (lo + hi)
                still = (shut([min(h, mid) if i in near else h for i, h in enumerate(high)]) & by).any()
                lo, hi = (lo, mid) if still else (mid, hi)
            high = [(min(h, lo) if lo > self.w else 0.0) if i in near else h for i, h in enumerate(high)]
        self.caps = {(a, round(c, 3)): h for (a, c), h in zip(planes, high)}
        return [p for p, h, web in zip(planes, high, webs) if h or web is not None]

    def cap(self, plane):
        """The most the rib in `plane` may stand off the wall, its webs apart (`opened`)."""
        return self.caps.get((plane[0], round(plane[1], 3)), self.most)

    def web(self, plane, ids=None):
        """How high the webs in `plane` stand, on the lattice; None where it holds no mount."""
        tops = self.lines(plane, ids)
        return np.maximum.reduce([self._under_top(b, sign, t.reshape([-1 if i == u else 1 for i in range(3)]))
                                  for b, sign, u, _, t in tops]) if tops else None

    def basis(self, planes):
        """Per plane, the sub-cells its rib can fill."""
        D, R, K = self.at(self.depth), self.at(self.reach), self.at(self.keep)
        M, C = self.at(self.mount), self.at(np.minimum(self.cut, self.region))
        P = self.model.points()
        wide, G = self.breadth(P), self.at(self.grad)
        out = []
        for a, c in planes:
            share = np.clip(0.5 + (0.5 * wide - np.abs(P[..., a] - c)) / self.w, 0.0, 1.0)
            share = np.minimum(share, wide / self.w)
            W = self.web((a, c))
            W = np.zeros(D.shape) if W is None else self.at(W)
            share = share * np.clip(0.5 - self.leaning(G[..., a], W) / self.w, 0.0, 1.0)
            share = share * np.clip(0.5 + (np.minimum(K - self.clearance, C)) / self.w, 0, 1) * (D > 0) * (D < self.wall0 * 1.6 + R)
            share = np.where(M < 0, 0.0, share)
            idx = np.nonzero(share.ravel() > 0)[0]
            out.append({"idx": idx, "share": share.ravel()[idx], "depth": D.ravel()[idx],
                        "reach": self.cap((a, c)),               # mm at a height share of 1
                        "web": W.ravel()[idx],
                        "n": 1})
        return out

    def high(self, z, basis):
        """The ribs' heights, mm, at the shares `z` of the most each may have."""
        high = [float(_standing(float(q) * b["reach"], self.width)[0]) for q, b in zip(z, basis)]
        return [h if h >= self.width else 0.0 for h in high]                # lower than it is wide it is a ripple on the floor

    def fill(self, wall, z, basis, soft: float = 1.0, swells=None):
        """Material share on every sub-cell, the offset of its centroid, and the
        derivatives: (phi, offset, dphi/dwall, dphi/dswell, [(idx, dphi/dheight share)]). A rib's top stands off
        the wall as it is without its swells: riding over them, low ribs in a puck's round corners had a wavy edge."""
        D, C, K, M = self.at(self.depth), self.at(self.cut), self.at(self.taken), self.at(self.mount)
        w = self.w
        opened = np.clip(0.5 + np.minimum(C, self.at(self.spare)) / w, 0, 1)
        outer = np.clip(0.5 + D / w, 0, 1)
        thick = wall + self.at(self.swollen(swells))
        inner = np.clip(0.5 + (thick - D) / w, 0, 1)
        skin = np.maximum(outer + inner - 1.0, 0.0) * opened
        off = 0.5 * w * ((1 - outer) - (1 - inner))[..., None] * self.at(self.grad) * (skin > 0)[..., None]
        mount = np.clip(0.5 - M / w, 0, 1) * np.clip(0.5 + K / w, 0, 1) * np.clip(0.5 + D / w, 0, 1)
        empty = (1 - skin) * (1 - mount)
        ribs = np.zeros(D.size)
        dr = []
        rest = np.ones(D.size)
        parts = []
        for b, zi in zip(basis, z):
            if np.ndim(zi) == 0:            # one height everywhere
                H, dH = float(zi), 0.0
            else:
                H, dH = _standing(float(zi[0]) * b["reach"], self.width)
            H, dH = np.maximum(H, b["web"]), dH * (H > b["web"])
            x = (wall + H - b["depth"]) / soft
            s = np.clip(0.5 + x, 0, 1)
            ds = ((x > -0.5) & (x < 0.5)) / soft
            v = b["share"] * s
            parts.append((v, b["share"] * ds, dH))
            rest[b["idx"]] *= 1 - v
        ribs = 1 - rest
        e = empty.ravel()
        phi = 1 - e * rest
        off = off * (1.0 - ribs.reshape(D.shape))[..., None]
        off = np.where((mount > 0)[..., None], 0.0, off)
        d_wall = ((inner > 0) & (inner < 1) & (outer >= 1)) / w * opened * (1 - mount)
        d_wall = d_wall.ravel() * rest
        d_swell = d_wall.reshape(D.shape).copy()
        for b, (v, dv, dH) in zip(basis, parts):
            others = rest[b["idx"]] / np.maximum(1 - v, 1e-9)
            g = e[b["idx"]] * others * dv
            dr.append((b["idx"], g * dH * b["reach"]))
            d_wall[b["idx"]] += g
        return phi.reshape(D.shape), off, d_wall.reshape(D.shape), d_swell, dr

    @property
    def swell(self):
        """(grids, one a swell) the share of itself each local thickening of the wall has at a point: 1 at the foot of one piece of a
        mount on the wall, run out to nothing with no corner at either end over 4 or 10 walls. (A plate's bending under a small load
        dies out over several times its thickness; of the two lengths the sizing chooses.) None where the process wants an even wall."""
        if self._swell is None:
            out = []
            if not self.one_way:
                lab, n = label((self.mount < 0) & (self.depth > 0) & (self.depth < 1.5 * self.wall0) & (self.region > 0), np.ones((3, 3, 3)))
                for i in range(1, n + 1):
                    d = distance_transform_edt(lab != i, sampling=self.w)
                    for far in (4.0, 10.0):
                        t = np.clip(1.0 - d / (far * self.wall0), 0.0, 1.0)
                        out.append(gaussian_filter((t * t * (3.0 - 2.0 * t)).astype(np.float32), 1.0))
            self._swell = np.stack(out) if out else np.zeros((0,) + self.depth.shape, np.float32)
        return self._swell

    def swollen(self, swells):
        """How much thicker than `wall` the wall is, on the grid."""
        if swells is None or not len(swells) or not np.any(swells):
            return np.zeros(self.depth.shape, np.float32)
        return np.tensordot(np.asarray(swells, np.float32), self.swell, 1)

    # ---- reading a design

    def averaged(self, sig, phi):
        """Stress tensors (m, s, 6) averaged over the material within the reading radius, as crosscheck reads
        them on tetrahedra: a kernel of the same spread as its ball (r^2 / 5 along each axis)."""
        from scipy.ndimage import convolve1d

        # what a sub-cell's own width leaves to spread, in passes of [q, 1 - 2q, q]
        spread = (self.radius / self.w) ** 2 / 5.0 - 1.0 / 12.0
        if spread <= 0.02:
            return sig
        passes = int(np.ceil(spread / 0.5))
        q = 0.5 * spread / passes
        sh = self.depth.shape

        def smooth(values):
            g = np.zeros(self.depth.size, np.float32)
            g[self.flat.ravel()] = values.ravel()
            g = g.reshape(sh)
            for _ in range(passes):
                for a in range(3):
                    g = convolve1d(g, [q, 1 - 2 * q, q], axis=a, mode="constant")
            return g.ravel()[self.flat]
        den = np.maximum(smooth(phi), 1e-6)
        return np.stack([smooth(sig[..., c] * phi) / den for c in range(6)], -1)

    def _carried(self):
        """(k, 20 nodes...) the mean displacement of each mount as weights on the nodes."""
        m, out = self.model, []
        for mid in self.carriers:
            w = self.at((self.mounts[mid] < 0) & (self.taken > 0)).astype(float)
            v = np.zeros(m.n // 3)
            if w.any():
                np.add.at(v, m.conn, w @ m.N)
                v /= w.sum()
            out.append(v)
        return np.array(out).reshape(len(out), m.n // 3)            # (a lid may have none)

    def _travels(self) -> dict:
        """{case: [(G, directed)]}: G @ u is how far points of a region that may not move far (`goal.clearances`) go, over how
        far they may, counted against the best-fit rigid motion of what it is relative to, as the tetrahedra's reading is
        (crosscheck._clearance_rows); three numbers a point where it may go no way. Of a region at most 40 points are read, and
        400 of what it is relative to. A keep-out's lining is not read here, only there."""
        from scipy.sparse import coo_matrix, vstack

        m, out = self.model, {}
        X = m.points().reshape(-1, 3)

        def lies(region, shape):
            on = np.ones(len(X), bool)
            if region == "skin":
                on &= ((self.at(self.depth) > 0) & (self.at(self.depth) < self.wall0) & (self.at(self.cut) > 0)).ravel()
            elif region is not None:
                on &= (self.at((self.mounts[region] < 0) & (self.taken > 0))).ravel() if region in self.mounts else False
            if shape is not None:
                on &= shape.sdf(X) <= 0
            return np.nonzero(on)[0]

        def moves(k):
            """(3 len(k), all the model's displacements): where the points k go."""
            e, q = np.divmod(k, len(m.N))
            row = 3 * np.arange(len(k))[:, None, None] + np.arange(3)
            col = 3 * m.conn[e][:, :, None] + np.arange(3)
            w = np.broadcast_to(m.N[q][:, :, None], col.shape)
            return coo_matrix((w.ravel(), (np.broadcast_to(row, col.shape).ravel(), col.ravel())), shape=(3 * len(k), m.n)).tocsr()

        def turns(P, c):
            """A small rigid motion (slide, turn about c) as it moves the points P."""
            A = np.tile(np.eye(3, 6), (len(P), 1))
            for i, d in enumerate(np.eye(3)):
                A[:, 3 + i] = np.cross(d, P - c).ravel()
            return A
        for c in getattr(self.study.goal, "clearances", None) or []:
            if c.region is None and c.shape is None:
                continue
            k = lies(c.region, c.shape)
            to = lies(c.relative_region, c.relative_shape) if c.relative_region is not None or c.relative_shape is not None else None
            if not len(k) or to is not None and len(to) < 3:
                continue
            k = k[np.linspace(0, len(k) - 1, min(len(k), 40)).astype(int)]
            G = moves(k)
            if to is not None:
                to = to[np.linspace(0, len(to) - 1, min(len(to), 400)).astype(int)]
                at = X[to].mean(axis=0)
                G = G - coo_matrix(turns(X[k], at) @ np.linalg.pinv(turns(X[to], at))).tocsr() @ moves(to)
            if c.direction is not None:
                G = coo_matrix(np.kron(np.eye(len(k)), np.asarray(c.direction, float)[None])).tocsr() @ G
            for i, name in enumerate(self.names):
                if not c.cases or name in c.cases:
                    out.setdefault(i, []).append((G / c.max_travel, c.direction is not None))
        return {i: [(vstack([G for G, d in rows if d is way]).tocsr(), way) for way in (True, False) if any(d is way for _G, d in rows)]
                for i, rows in out.items()}

    def zone(self, wall):
        """Which of ZONES each of the model's points lies in: the wall by the face it runs along, or what stands on it."""
        g = self.at(self.grad)
        a = np.abs(g).argmax(-1)
        face = 2 * a + (np.take_along_axis(g, a[..., None], -1)[..., 0] < 0)          # the normal points inward
        return np.where(self.at(self.mount) < 0, 7, np.where(self.at(self.depth) < wall, face, 6))

    def read(self, wall, z, basis, power: float = 10.0, grads: bool = True, swells=None):
        """Volume (mm^3), and per case the worst averaged stress over the limit
        and the largest share of its gap any wall point uses; with their
        derivatives by wall, swells and heights when `grads`."""
        from .failure import compression_ratio, equivalent_stress

        m = self.model
        phi, off, dw, ds, dr = self.fill(wall, z, basis, swells=swells)
        here = self.at(self.swollen(swells)) + wall
        share = [self.at(q).ravel() for q in self.swell] if grads and swells is not None else []
        u, again = m.solve(phi, self.F, self.springs, off)
        u, held, pushes = self._floor(again, u)
        if self.drift:                                      # how far the wall goes is read without where the whole part drifted to
            from .domain import inertia_balance, rigid_free
            u = rigid_free(u, *self.drift)
        ratio = compression_ratio(self.material)[0]
        nz = sum(b["n"] for b in basis)
        vol = float(phi.sum() * m.dv)

        def chain(g, full=1.0):
            """d/dphi (m, s) to d/d(wall, swells, heights); the wall's own over the cells `full` only."""
            gf = g.ravel()
            by = (g * full * ds).ravel()
            out = [float((g * full * dw).sum())] + [float(by @ q) for q in share]
            for b, (idx, d) in zip(basis, dr):
                out.append(float((gf[idx] * d).sum()))
            return np.concatenate([np.atleast_1d(o) for o in out])
        res = {"volume": vol, "u": None, "floor": pushes}
        dvol = chain(np.full(phi.shape, m.dv)) if grads else None
        # a cell holding only a sliver of the wall is all but free, and its stress is noise (a flat 1.44 mm wall
        # reaching 0.24 mm into its next cell read 16 times its limit); the wall is read in the cell beside it
        heavy = (phi.mean(1) > _SLIVER)[:, None]
        counted = self.counted & heavy
        solid = phi > 0.45
        room, inward, owner = self.at(self.room), self.at(self.grad), self.at(self.owner)
        wallpt = solid & (self.at(self.depth) < here) & (room < 900) & (self.at(self.mount) > self.h)
        carried = self._carried()
        from concurrent.futures import ThreadPoolExecutor

        pts = m.points().reshape(-1, 3)
        level = np.maximum(room, self.clearance)
        zone = self.zone(here)
        zones = np.zeros((self.F.shape[1], len(ZONES)))

        def state(c):
            uc = u[:, c]
            eps = m.strain(uc)
            sig = m.stress(eps)
            energy = 0.5e-3 * m.dv * float((phi * np.einsum("esk,esk->es", sig, eps)).sum())             # J
            vm = equivalent_stress(self.averaged(sig, phi).reshape(-1, 6), ratio).reshape(phi.shape)
            r = np.where(counted & solid, vm, 0.0) / self.limit
            k = int(np.argmax(r))
            np.maximum.at(zones[c], zone.ravel(), r.ravel())
            # the wall into its neighbour: displacement along the inward normal over the room there
            rides = np.vstack([carried @ uc.reshape(-1, 3), np.zeros(3)])[owner]
            into = np.einsum("esk,esk->es", m.N @ uc.reshape(-1, 3)[m.conn] - rides, inward)
            use = np.where(wallpt, into / level, 0.0)
            g = int(np.argmax(use))
            return (float(r.ravel()[k]), pts[k].round(1).tolist(), float(use.max()), sig if grads else None, use, energy,
                    [pts[g].round(1).tolist(), round(float(into.ravel()[g]), 3), round(float(level.ravel()[g]), 3)])
        with ThreadPoolExecutor(_WORKERS) as pool:
            adj = list(pool.map(state, range(self.F.shape[1])))
        res["stress"], res["at"], res["gap"] = [a[0] for a in adj], [a[1] for a in adj], [a[2] for a in adj]
        res["gapAt"] = [a[6] for a in adj]                  # where, mm the wall moves against the part, mm of room there
        res["u"], res["energy"], res["zones"] = u, [a[5] for a in adj], zones

        def travel(c, power=power):
            """The furthest a point that may not go far goes in case c, over how far it may, and what of u that answers to."""
            went, pull = [], []
            for G, way in self.travels[c]:
                d = G @ u[:, c]
                if way:
                    went.append(np.maximum(d, 0.0))
                    pull.append(lambda w, G=G: G.T @ w)
                else:
                    d = d.reshape(-1, 3)
                    n = np.linalg.norm(d, axis=1)
                    went.append(n)
                    pull.append(lambda w, G=G, d=d, n=n: G.T @ (w[:, None] * d / np.maximum(n, 1e-12)[:, None]).ravel())
            top = max(max(float(w.max()) for w in went), 1e-9)
            tot = sum(float(((w / top) ** power).sum()) for w in went)
            return top, sum(f((w / top) ** (power - 1) / tot) for f, w in zip(pull, went))
        # (the slope is the smooth norm's, scaled to the furthest point as the gap's is)
        gone = {c: travel(c) for c in self.travels}
        res["travel"] = [gone[c][0] if c in gone else 0.0 for c in range(self.F.shape[1])]
        if not grads:
            return res
        # p-norm of the point stress, scaled to the averaged peak
        wt = (phi * counted).ravel()

        def norms(c):
            peak, _, _, sig, use, _, _ = adj[c]
            s = sig.reshape(-1, 6)
            dev = s.copy()
            dev[:, :3] -= s[:, :3].mean(1, keepdims=True)
            vm = np.sqrt(np.maximum(1.5 * ((dev[:, :3] ** 2).sum(1) + 2 * (dev[:, 3:] ** 2).sum(1)), 1e-12))
            x = vm / self.limit
            top = max(x[wt > 0.45].max(), 1e-9)
            y = (x / top) ** (power - 1)
            tot = float((wt * y * x / top).sum())
            pn = top * tot ** (1 / power)
            scale = peak / pn
            dx = scale * pn * wt * y / top / tot                                # d value / d x
            dsig = (dx / (self.limit * vm))[:, None] * 1.5 * dev
            dsig[:, 3:] *= 2.0
            fe = (dsig @ m.C).reshape(len(phi), -1) @ m.B.reshape(-1, 60)
            fs = np.bincount(m.edof.ravel(), weights=fe.ravel(), minlength=m.n)
            direct = scale * pn / tot / power * y * x / top * counted.ravel()
            tu = max(float(use.max()), 1e-9)
            yu = np.where(wallpt, np.maximum(use, 0) / tu, 0.0)
            tot_u = max(float((yu ** power).sum()), 1e-12)
            du = yu ** (power - 1) / tot_u / level
            fu = np.einsum("es,esk->esk", du, inward).transpose(0, 2, 1) @ m.N                    # (e, 3, 20)
            fn = np.stack([np.bincount(m.conn.ravel(), weights=fu[:, k].ravel(), minlength=m.n // 3)
                           for k in range(3)], 1)
            for q in range(len(carried)):
                fn -= np.outer(carried[q], np.einsum("es,esk->k", du * (owner == q), inward))
            return fs, fn.ravel(), direct.reshape(phi.shape), (pn, scale, tu * tot_u ** (1 / power)), tu
        with ThreadPoolExecutor(_WORKERS) as pool:
            ends = list(pool.map(norms, range(len(adj))))
            rhs = [f if not self.drift else inertia_balance(f, *self.drift)[0] for e in ends for f in e[:2]]     # (rigid_free's transpose)
            rhs += [f if not self.drift else inertia_balance(f, *self.drift)[0] for _t, f in gone.values()]
            lam = held(again(np.stack(rhs, 1)), list(gone))

            def slopes(c):
                work = m.energy(u[:, c], lam[:, 2 * c:2 * c + 2])
                # slivers flap: with them a wall's slope of -14 read -1249
                return chain(ends[c][2] - work[0], heavy), chain(-work[1], heavy)
            rows = [g for pair in pool.map(slopes, range(len(adj))) for g in pair]
            far = [chain(-m.energy(u[:, c], lam[:, 2 * len(adj) + i:2 * len(adj) + i + 1])[0], heavy) for i, c in enumerate(gone)]
        vals = [v for a, e in zip(adj, ends) for v in (a[0], e[4])]
        res["pnorm"] = [e[3] for e in ends]
        res.update(dvolume=dvol, values=np.array(vals), jac=np.stack(rows), nz=nz, jacTravel={c: g for c, g in zip(gone, far)})
        return res


def mirrored(it: Interior, tol: float = 0.15) -> list:
    """The axes the exterior and its openings are symmetric about their middle on (within tol mm)."""
    near = np.abs(it.depth) < 3.0
    out = []
    for a in range(3):
        same = all(np.abs(np.clip(f, -2, 2) - np.clip(np.flip(f, a), -2, 2))[near].max(initial=0.0) < tol + it.w * 0.5
                   for f in (it.depth, it.cut, it.region))
        if same:
            out.append(a)
    return out


def ties(it: Interior, axes) -> np.ndarray:
    """Which ribs share a height, so they are the same on both sides of each axis in `axes`."""
    start = np.concatenate([[0], np.cumsum([b["n"] for b in it.bases])]).astype(int)          # (floats, where there is no rib)
    ids = [np.arange(b["n"]) + s for b, s in zip(it.bases, start)]
    mate = np.arange(start[-1])
    where = {(a, round(c, 3)): i for i, (a, c) in enumerate(it.planes)}
    for m in axes:
        mid = it.lo[m] + 0.5 * it.n[m] * it.h
        for i, (a, c) in enumerate(it.planes):
            j = where.get((a, round(2 * mid - c, 3))) if a == m else None
            other = ids[i if j is None else j]
            pair = np.minimum(mate[ids[i]], mate[other])
            mate[ids[i]] = pair
            mate[other] = pair
    while (mate != mate[mate]).any():
        mate = mate[mate]
    return np.unique(mate, return_inverse=True)[1]


def size(it: Interior, wall: float | None = None, wall_max: float | None = None, start: float = 1.0,
         iterations: int = 40, move: float = 0.15, gap_share: float = 1.0, on_progress=None, z0=None, further=None,
         factor=None, symmetry=()):
    """Least material with every case's stress under the limit and no wall point using more than
    `gap_share` of the room between it and the part beside it (inf: no such limit)."""
    from .mma import MMA

    planes, basis = it.planes, it.bases
    lo = wall or it.wall0
    hi = max(wall_max or 1.6 * lo, lo + 1e-6)
    sizes = [b["n"] for b in basis]
    cuts = np.cumsum(sizes)[:-1]
    tie = np.concatenate([[0], 1 + ties(it, symmetry)])
    nt = int(tie.max()) + 1
    ns = len(it.swell)
    tie = np.concatenate([np.arange(ns + 1), ns + tie[1:]])
    nt += ns
    full = np.concatenate([[0.0], np.full(ns, start), np.full(sum(sizes), start) if z0 is None else z0])
    x = np.bincount(tie, weights=full, minlength=nt) / np.bincount(tie, minlength=nt)
    factor = np.ones(len(it.names)) if factor is None else np.asarray(factor, float)
    further = np.ones(len(it.names)) if further is None else np.asarray(further, float)
    mma = MMA(len(x), 2 * len(it.names) + len(it.travels) + (ns > 0), move=0.25, c=50.0)
    hist = []
    v0 = scale = None
    best = near = None
    for k in range(iterations):
        wall_k = lo + x[0] * (hi - lo)
        full = x[tie]
        z = np.split(full[1 + ns:], cuts)
        r = it.read(wall_k, z, basis, swells=full[1:1 + ns] * (hi - lo))
        v0 = v0 or r["volume"]
        true = np.concatenate([[s * q - 1.0, g / gap_share - 1.0]
                               for s, g, q in zip(r["stress"], r["gap"], factor)])
        # the peak hops from point to point between steps; the optimizer is given the smooth norm of the
        # stress field, scaled by the running ratio of peak to norm
        pn = np.array([q[0] for q in r["pnorm"]])
        ratio = np.array(r["stress"]) / pn
        scale = ratio if scale is None else np.maximum(ratio, 0.7 * scale + 0.3 * ratio)
        cons = true.copy()
        cons[0::2] = scale * pn * factor - 1.0
        jac = r["jac"].copy()
        jac[0::2] *= (factor * scale / ratio)[:, None]
        jac[1::2] /= gap_share
        for c, g in r["jacTravel"].items():                 # what may not move far
            true = np.append(true, r["travel"][c] * further[c] - 1.0)
            cons, jac = np.append(cons, true[-1]), np.vstack([jac, g * further[c]])
        if ns:
            # where swells run into each other the wall is still no thicker than the thickest it may be
            at = np.unravel_index(int((over := it.swollen(full[1:1 + ns])).argmax()), over.shape)
            full_wall = np.concatenate([[1.0], it.swell[(slice(None),) + at], np.zeros(len(full) - 1 - ns)]) / hi
            true = np.append(true, (wall_k + over[at] * (hi - lo)) / hi - 1.0)
            cons, jac = np.append(cons, true[-1]), np.vstack([jac, full_wall])
        jac[:, :1 + ns] *= hi - lo
        dv = r["dvolume"].copy()
        dv[:1 + ns] *= hi - lo
        jac = np.stack([np.bincount(tie, weights=j, minlength=nt) for j in jac])
        dv = np.bincount(tie, weights=dv, minlength=nt)
        worst = float(true.max())
        hist.append((r["volume"], worst))
        if on_progress:
            on_progress({"iteration": k, "volume": r["volume"], "stress": max(r["stress"]), "gap": max(r["gap"]),
                         "wall": wall_k,
                         "case": it.names[int(np.argmax(r["stress"]))], "at": r["at"][int(np.argmax(r["stress"]))]})
        if worst < 0.02 and (best is None or r["volume"] < best[0]):
            best = (r["volume"], x.copy(), r)
        if near is None or worst < near[0]:
            near = (worst, (r["volume"], x.copy(), r))
        if k > 12 and best is not None:
            before = [v for v, w in hist[:-4] if w < 0.02]
            if before and best[0] > 0.99 * min(before):       # four steps without a hundredth less
                break
        # a height nothing answers to (the rib's top is already past the room there) drifts down until it shows
        dv[1:] += 0.02 * v0 / len(x)
        mma.move = max(0.05, move * 0.93 ** k)               # early steps cross the design, late ones settle it
        x = mma.update(x, r["volume"] / v0 * 10, dv / v0 * 10, cons, jac)
    # where nothing holds, the one that came nearest: the last of a room sensor's front had a wall 3.9 mm thick where 2 was the most
    v, x, r = best or near[1]
    x = x[tie]
    wall_k, high = lo + x[0] * (hi - lo), it.high(x[1 + ns:], basis)
    swells = x[1:1 + ns] * (hi - lo)
    swells = np.where(swells < 0.1 * lo, 0.0, swells)
    r = it.read(wall_k, high, basis, grads=False, swells=swells)      # as it is built, less the ripples
    v = r["volume"]
    return {"ribs": Ribs(wall_k, it.width, planes, high, swells.tolist()),
            "volume": v, "mass": v * it.material.density * 1e-3, "stress": r["stress"], "gap": r["gap"], "gapAt": r["gapAt"], "travel": r["travel"], "floor": r["floor"],
            "zones": r["zones"], "energy": r["energy"],
            "worst": float(max(np.max(np.array(r["stress"]) * factor), np.max(r["gap"]) / gap_share, np.max(r["travel"] * further))), "history": hist, "basis": basis, "x": x}


def _near(shape, P, reach: float, faces: bool = False):
    """`shape`'s distance at P, read only within `reach` of its box; at least `reach` elsewhere. With `faces` a mesh is read off
    its own faces, not its voxel grid."""
    lo, hi = (np.asarray(q, float) for q in shape.bounds())
    q = np.nonzero(np.all((P > lo - reach) & (P < hi + reach), 1))[0]
    out = np.full(len(P), float(reach))
    if len(q):
        read = getattr(shape, "exact_sdf", shape.sdf) if faces else shape.sdf
        out[q] = np.minimum(reach, read(P[q]))
    return out


def between(shapes, rooms, b: float) -> list:
    """What fills each slot between two drawn shapes narrower than a rib (`b`): [trimesh]. Where a flat of one looks at a flat of another
    the prism between the two, where it holds over half a cube of that width and no room is in it.

    Read off the grid (`joined_up`) such a fill thinned out 0.07 mm short of the edges of the shapes it joins: a film thinner than a step is
    not on a grid. Drawn, it ends flush with them (a desk hub's press rib under its snap hook, #270)."""
    import manifold3d as m3d

    from .shapes import trimesh_from_manifold
    from .sharp import exact_manifold
    flats = []
    for i, sh in enumerate(shapes):
        m = trimesh_from_manifold(exact_manifold(sh))
        n = np.asarray(m.face_normals)
        key = np.round(np.c_[n, (n * np.asarray(m.triangles_center)).sum(1)], 4) + 0.0
        _, which = np.unique(key, axis=0, return_inverse=True)
        which = which.ravel()
        area = np.bincount(which, weights=m.area_faces)
        for k in np.flatnonzero(area * b > 0.5 * b ** 3):
            f = np.flatnonzero(which == k)
            flats.append((i, np.asarray(m.triangles)[f], n[f[0]], float(area[k])))

    def prism(T, n, far):
        """The triangles of one flat, carried `far` along its normal."""
        a = int(np.argmax(np.abs(n)))
        x = np.roll(np.eye(3)[a], 1)
        x = x - (x @ n) * n
        x /= np.linalg.norm(x)
        R = np.array([x, np.cross(n, x), n])
        q = T @ R.T
        return m3d.Manifold.extrude(m3d.CrossSection(list(q[:, :, :2]), m3d.FillRule.NonZero), far).translate(
            (0.0, 0.0, float(q[..., 2].mean()))).transform(np.hstack([R.T, np.zeros((3, 1))]))
    out = []
    for k, (i, S, n, area) in enumerate(flats):
        for j, T, m, other in flats[k + 1:]:
            gap = float((T[0, 0] - S[0, 0]) @ n)
            if i == j or n @ m > -1 + 1e-6 or not 1e-3 < gap < b or min(area, other) * gap < 0.5 * b ** 3:
                continue
            for q in (prism(S, n, gap) ^ prism(T, m, gap)).decompose():
                if q.volume() > 0.5 * b ** 3 and all((q ^ exact_manifold(r)).volume() < 1e-3 for r in rooms):
                    out.append(trimesh_from_manifold(q))
    return out


def solid(it: Interior, ribs: Ribs, pitch: float = 0.3, fillet: float | None = None):
    """The part (trimesh): the exterior itself, less its openings, less the room inside.

    Only the room inside is meshed (marching cubes over the wall, ribs and
    mounts joined with fillets), then cut from the exterior's own exact
    solid, so no outside facet is ever touched; the components' ways in are
    cut last."""
    import manifold3d as m3d
    import trimesh

    from .narrowband import narrowband_mc, straightened
    from .shapes import MeshShape, Sweep, closed_in_file, main_piece, manifold_from_trimesh, trimesh_from_manifold
    from .sharp import exact_manifold

    st, wall, b = it.study, ribs.wall, ribs.width
    swollen = it.swollen(ribs.swells)
    r = 0.25 * wall if fillet is None else fillet
    ext = it.ext
    most = wall + float(swollen.max(initial=0.0))
    _exact(ext, most + it.reach.max() + 2.0)
    for q in [it.outside] + [whole for whole, *_ in it.lined]:
        _exact(q, most + it.reach.max() + 2.0)
    for _, port, *_ in it.lined:
        port.exact_band(1.6 * wall, out=1.6 * wall)
    mounts = [m.shape for m in st.preserve if m.id != "skin"]
    # (`_blend` over a width of 2 r leaves the corner a ball of 1.7 r does, so one asked for by its radius is that much less)
    feet = {id(m.shape): max(m.blend / 1.7, r) for m in st.preserve if m.id != "skin" and m.blend}
    rm = max([r, *feet.values()])
    from scipy.ndimage import map_coordinates, spline_filter

    def lattice(a, P, order=1):
        c = ((P - it.lo) / it.w - 0.5).T
        return map_coordinates(a, c, order=order, mode="nearest")
    bends = spline_filter(swollen, output=np.float32) if swollen.any() else None

    def swells(P):
        """How much thicker the wall is at P: on a spline, or the grid's cells show in it."""
        if bends is None:
            return 0.0
        return np.maximum(map_coordinates(bends, ((P - it.lo) / it.w - 0.5).T, order=3, mode="nearest", prefilter=False), 0.0)
    active = [(a, c, float(z), it.lines((a, c))) for (a, c), z in zip(ribs.planes, ribs.heights)]

    def tops(P, f, a, z, held):
        """How far points P, `f` off the wall without its swells, stand over the top of the rib in one plane (> 0: over it)."""
        H = np.full(len(P), z)
        web = np.zeros(len(P))
        if held:
            # its top as it is drawn, not off the cells: read there, it wavered where the outside turns a corner
            up = np.array([f - (-sign * P[:, k] - np.interp(P[:, u], x, t)) for k, sign, u, x, t in held])
            i, web = up.argmax(0), np.maximum(up.max(0), 0.0)
            # where it runs on into the rib's own top at one height there is no corner to fillet (0.12 mm proud of a puck's lip)
            over = np.zeros((len(held),) + P.shape)
            for q, (k, sign, u, x, t) in zip(over, held):
                q[:, k], q[:, u] = -sign, -(np.interp(P[:, u] + 0.05, x, t) - np.interp(P[:, u] - 0.05, x, t)) / 0.1
            wall_up = np.stack([lattice(it.grad[..., j], P) for j in range(3)], -1)
            H = -_blend(-H, -web, np.clip(np.maximum(H, web), 1e-6, np.maximum(2 * r * _corner(wall_up, over[i, np.arange(len(P))]), 1e-3)))
        top = f - H
        # where a rib runs out it leaves the fillet's reach by more than a step of the grid, and not at once: just at that reach
        # the field bends at the wall's own face, and marching cubes put the face 0.015 mm off in a stripe under every rib of no
        # height (a desk hub's four walls, #221); dropped at once under 0.05 mm, a rib ended in a step of 0.18
        t = np.clip(H / max(r, 0.3), 0.0, 1.0)
        top = top + (2 * r + 2 * pitch) * (1.0 - t * t * (3.0 - 2.0 * t))
        return np.maximum(top, it.leaning(lattice(it.grad[..., a], P), web))

    def leaf(a, c, z, held):
        """How deep a point lies (> 0) in what of this rib its own width does not fit into: the leaf left standing
        past a room that cuts it off from the wall, 0.4 mm by 8 beside the puck's hooks; or in what hangs free of the
        wall, back down over such a room from where the rib still stands (stubs beside the puck cover's arms, over the
        base's lip). None is drawn."""
        from scipy.ndimage import binary_dilation, binary_opening, label
        o, t = [i for i in range(3) if i != a], 0.25 * b
        ax = [np.arange(it.box[0][i] - 1.0, it.box[1][i] + 1.0 + t, t) for i in o]
        P = np.zeros((len(ax[0]) * len(ax[1]), 3))
        P[:, a], P[:, o[0]], P[:, o[1]] = c, *(q.ravel() for q in np.meshgrid(*ax, indexing="ij"))
        f = it.under(P, wall) + lattice(it.lift, P) - wall - swells(P)
        rib = (tops(P, f + swells(P), a, z, held) < 0) & (f > 0) & \
            (lattice(np.minimum(it.keep, 9.0), P) > it.clearance) & (lattice(np.minimum(it.cut, 9.0), P) > 0)
        foot = (f <= 0) | (lattice(np.minimum(it.mount, 9.0), P) < 0)
        past = lattice(np.minimum(it.region, 9.0), P) < 0
        foot, rest, rib, f = (q.reshape(len(ax[0]), len(ax[1])) for q in (foot & ~past, foot | past, rib & ~foot & ~past, f))
        # what stands is reached from the wall or a mount going up, a step sideways for each step of height at most
        stands, near = foot, np.ones((3, 3))
        for h in np.arange(t, float(f[rib].max(initial=0.0)) + 2 * t, t):
            stands = binary_dilation(stands, near) & (foot | (rib & (f <= h))) | stands
        all_, rib = rib, rib & stands
        k = np.arange(-2, 3)                                       # a disc as wide as the rib, less a step
        disc = np.hypot(*np.meshgrid(k, k)) * t <= 0.5 * b - 0.25 * t
        lab, n = label(all_ & ~binary_opening(np.pad(rib | rest, 3, mode="edge"), disc)[3:-3, 3:-3], np.ones((3, 3)))
        big = np.bincount(lab.ravel(), minlength=n + 1) * t * t > 0.25 * b * b       # not a corner's rounding
        big[0] = False
        gone = big[lab]
        if not gone.any():
            return lambda P: np.full(len(P), -9.0)
        d = np.where(gone, distance_transform_edt(gone) - 0.5, 0.5 - distance_transform_edt(~gone)) * t
        at = RegularGridInterpolator(ax, d + 0.5 * t, bounds_error=False, fill_value=-9.0)
        return lambda P: at(P[:, o])
    leaves = {(a, c): leaf(a, c, z, held) for a, c, z, held in active}

    # what stands in a room's way ends on the room as drawn, not on the cells the model reads it by: a rib met a lip's
    # room in a ragged edge, and a snap's pocket came out torn in a wall sized thicker than the study's skin. A pocket
    # that lies behind that skin keeps its corners too: it is cut as a solid, below (0.05 mm into it is behind it: no process here
    # holds a wall closer, and beside a puck's round corner a pocket drawn straight dips 0.04 mm in)
    def behind(k):
        return not k.bore and not isinstance(k.shape, (MeshShape, Sweep)) and bool(
            (-np.asarray(ext.sdf(np.asarray(trimesh_from_manifold(exact_manifold(k.shape)).vertices))) > it.drawn - 0.05).all())
    kept_out = [k for k in st.keep_out if k.opening not in ("cut", "air")]   # (`opened` has the openings)
    mounts += [MeshShape(q) for q in between(mounts, [k.shape for k in kept_out if not k.bore], b)]
    exact = [k for k in kept_out if behind(k)]
    rooms = [k.shape for k in kept_out if k not in exact]
    # and what ends beside one (a lip, 0.3 mm short of a snap's pocket) meets the wall square: the fillet there was cut through
    # by the pocket and left a torn fin at each of a puck's
    pockets = [k.shape for k in kept_out if not k.bore and not isinstance(k.shape, (MeshShape, Sweep))]

    # what stands in such a pocket (a snap's ledge) keeps its own edges: a fillet round it was cut off at the pocket's
    # sides and left spurs there
    def inside(sh):
        lo, hi = sh.bounds()
        P = np.array(np.meshgrid(*np.c_[lo, hi])).reshape(3, -1).T
        P = P[-np.asarray(ext.sdf(P)) > it.drawn]
        return len(P) and any((_near(k.shape, P, 9.0) < 0.1).all() for k in exact)

    # nor does one that lies whole within the wall: nothing of it meets the wall's inner face, and blended into it from 0.08 mm
    # behind, a pendant's pads for its charging contact raised a ridge 0.05 mm high on that face all round
    def buried(sh):
        return bool((-np.asarray(ext.sdf(np.asarray(trimesh_from_manifold(exact_manifold(sh)).vertices))) < wall).all())
    filleted = [sh for sh in mounts if not inside(sh) and not buried(sh)]

    def nearest(shapes, P, reach, faces=False):
        return np.minimum.reduce([np.full(len(P), reach)] + [_near(sh, P, reach, faces) for sh in shapes])

    def opened(P):
        """> 0 where a port keeps the wall and the ribs open. One cut to a depth is cut as a solid, below, and this
        stops a cell of each grid inside it: traced on the grid, the wall's edge round a pendant's opening came out ragged."""
        return np.maximum(-lattice(np.minimum(it.through, 9.0), P), -lattice(np.minimum(it.cut, 9.0), P) - it.w - pitch)

    def faces(P):
        """The distances `field` joins at P: the wall, the ribs, what is drawn; how deep P lies, and how far from a room."""
        D = it.under(P, wall)
        f = D + lattice(it.lift, P) - wall - swells(P)
        if it.slope:
            # the core slides off the walls beside the pull as well: they thicken by the draft toward the floor,
            # which the wall model leaves out (0.19 mm at the foot of an 11 mm wall at 1 degree)
            up = it.side * ((it.box[1] if it.side > 0 else it.box[0])[it.pull] - P[:, it.pull])
            f = f - it.slope * np.maximum(up, 0.0) * (1.0 - np.abs(lattice(it.grad[..., it.pull], P)))
        reach = lattice(it.reach, P)
        # a thicker wall stays open at the ports, and is as thick beside one as anywhere: `lift`, read off cells as wide
        # as the wall is thick, thinned it over the last of them. It counts from inside the port
        hung = lattice(it.lift, P)
        skin = np.maximum(f - hung * (1.0 - np.clip((-lattice(np.minimum(it.cut, 9.0), P) - pitch) / it.w, 0.0, 1.0)), opened(P))
        # what comes off the skin alone is read as drawn, and on into the room behind it: off the cells, which stop where
        # the skin does, a ridge 0.2 mm high stood along the foot of the bead a pendant's contact takes off. Off its faces: it
        # lies along the wall's own inner face, and its grid's error fluted a Raspberry Pi computer's round corner (1.3 mm of 1.6)
        if it.skin_only:
            # what a load has the wall thicker by is no bead and stays, as the wall model has it: cut, a room sensor's wall was 1 mm
            # again right where its board pushed it, beside the air slots, and held 1.40 of 1.5 at any thickness asked of it
            kept = np.maximum(np.maximum(skin, it.drawn - D), pitch - swells(P))
            skin = np.minimum(np.maximum(skin, -nearest([sh for sh, _ in it.skin_only], P, 1.0, faces=True)), kept)
        f = np.maximum(f + swells(P), opened(P))            # (the ribs' tops stand off the wall without its swells)
        g = np.full(len(P), 1e3)
        for a, c, z, held in active:
            near = np.nonzero((np.abs(P[:, a] - c) < 0.5 * b + 2 * r + 0.5) & (f < reach + 2 * r + 0.5))[0]
            if not len(near):
                continue
            side = np.abs(P[near, a] - c) - 0.5 * it.breadth(P[near])
            top = tops(P[near], f[near], a, z, held)
            top = np.maximum(top, leaves[a, c](P[near]))
            if exact:
                # a rib that such a room takes part of the width of ends there: what it left was a fin beside the pocket
                on = P[near].copy()
                on[:, a] = c
                top = np.maximum(top, 0.5 * b - nearest([k.shape for k in exact], on, 0.5 * b + 2 * r + 0.5))
            g[near] = np.minimum(g[near], -_blend(-side, -top, 0.35 * b))
        room = nearest(rooms, P, it.clearance + 2 * rm + 0.5)
        g = np.maximum(g, np.maximum(it.clearance - np.minimum(room, lattice(it.tight, P)), opened(P)))
        m, beside, foot, both = np.full(len(P), 1e3), np.full(len(P), 1e3), np.full(len(P), r), np.full(len(P), r)
        for sh in filleted:
            lo, hi = sh.bounds()
            q = np.nonzero(np.all((P > np.asarray(lo) - 3) & (P < np.asarray(hi) + 3), 1))[0]
            if len(q):
                d = sh.sdf(P[q])
                own = feet.get(id(sh), r)
                # (where two meet, the rounder foot of the two, as both sides of their corner have to agree on it)
                both[q] = np.where(d < m[q], np.maximum(own, foot[q]), np.where(d < beside[q], np.maximum(own, foot[q]), both[q]))
                foot[q] = np.where(d < m[q], own, foot[q])
                beside[q] = np.minimum(beside[q], np.maximum(m[q], d))
                m[q] = np.minimum(m[q], d)
        return skin, g, m, beside, D, room, foot, both

    def field(P, whole=False):
        """> 0 in the part, < 0 in the room. What is drawn is left out where it gets no fillet, unless `whole`."""
        skin, g, m, beside, D, room, foot, pair = faces(P)
        # the fillet in a corner is as large as the two faces' angle there leaves room for (read where a face can come of it). What
        # is drawn meets the wall and the rib as they are joined: by the nearer of the two alone, which changes at once in the
        # middle of their own fillet, the foot of a puck's post came out scalloped
        k = 2.0 * np.stack([np.full(len(P), r), foot, pair])
        low = np.minimum(np.minimum(skin, g), m)
        q = np.nonzero(((np.abs(skin - g) < 2 * r) | (np.abs(np.minimum(skin, g) - m) < 2.5 * foot) | (beside - m < 2 * pair)) & (low > -2 * pitch) & (low < 2 * rm))[0]
        if len(q):
            by = [faces(P[q] + 0.05 * e)[:4] for e in np.eye(3)]
            k[0, q] *= _corner(np.stack([s for s, *_ in by], -1) - skin[q, None], np.stack([h for _, h, *_ in by], -1) - g[q, None])
            k = np.maximum(k, 1e-3)
            one = np.stack([_blend(s, h, k[0, q]) for s, h, *_ in by], -1) - _blend(skin[q], g[q], k[0, q])[:, None]
            own = np.stack([h for _, _, h, _ in by], -1) - m[q, None]
            k[1, q] *= _corner(one, own)
            k[2, q] *= _corner(own, np.stack([h for *_, h in by], -1) - beside[q, None])
        # the drawn shapes go in themselves, below; here they stop 0.01 mm short, or their faces and the field's lie
        # a rounding apart and leave films between them that an STL cannot hold
        # (the fillet round what is drawn fades out toward a room, or the room cuts it off in sharp tips. At the parting face it is
        # cut off flat, as the wall is: faded there over a step of the grid, it ended in an ear beside every rib of a desk hub)
        def clear(P, room, far):
            """How far P is from a room, or a pocket (by 2 r), that ends a fillet."""
            return np.minimum.reduce([room, nearest(pockets, P, far + 2 * r) - 2 * r, nearest([k.shape for k in exact], P, max(far, r + 0.5))])
        free, m = clear(P, room, rm), m + 0.01
        fade = np.clip(2.0 * free, 1e-3, 2 * foot)
        # and where one drawn thing stands on another (a puck's board post on its cell's rib) there is a corner too
        swell = np.minimum(m, beside) - _blend(m, beside, np.maximum(np.clip(free / pair, 0.0, 1.0) * k[2], 1e-3))
        if not whole:
            # with no fillet the corner between the two is sharp, and marching cubes cut it off by up to a step of the grid: a
            # desk hub's four snap ledges each had a strip of torn facets down both sides (#223). The drawn shape goes in as a solid,
            # which makes that corner exactly: as the fillet fades beside a room the field lets go of the shape, and as deep into it
            # as the grid reaches from there (a point inside is as far from the room outside as it is deep)
            t, q = np.clip(free, 0.0, r) / r, np.nonzero(m < 0)[0]
            if len(q):
                deep = np.minimum(-m[q], 3 * pitch)
                t[q] = np.clip(clear(P[q], nearest(rooms, P[q], 3 * pitch + r), 3 * pitch + r) - deep, 0.0, r) / r
            m = m + (2 * pitch - np.minimum(m, 0.0)) * (1.0 - t * t * (3.0 - 2.0 * t))
        m = m - swell
        out = _blend(_blend(skin, g, k[0]), m, np.maximum(fade * k[1] / (2 * foot), 1e-3))
        # the parts' rooms and ways in clear what is designed, behind the study's own skin
        out = np.maximum(out, np.minimum(-room, D - it.drawn))
        return np.maximum(-out, 0.4 * wall - D)              # the room: outside the part, inside the skin

    def reached(P0, dims, step):
        """`field` less what the tool that comes in along the pull cannot take: what it cannot get past, or into with
        its radius, stays solid (the opening of each layer's room by the cutter's disc, with nothing over it)."""
        ax = [P0[i] + step * np.arange(dims[i]) for i in range(3)]
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        q = np.concatenate([-field(P[i:i + 200000], whole=True) for i in range(0, len(P), 200000)])
        over = it.side * (P[:, it.pull] - (it.box[1] if it.side > 0 else it.box[0])[it.pull]) > 0
        over |= (np.asarray(ext.sdf(P)) > 0) | (lattice(np.minimum(it.port, 9.0), P) < 0)
        q = np.moveaxis(np.where(over, 9.0, np.clip(q, -9.0, 9.0)).reshape(dims), it.pull, 0)[::-it.side]
        k = np.arange(-int(it.cutter / step) - 1, int(it.cutter / step) + 2)
        out = np.hypot(*np.meshgrid(k, k)) * step - it.cutter     # a step past the disc's edge counts for the less
        disc = dict(footprint=(out < step)[None], structure=-np.maximum(out, 0.0)[None], mode="nearest")
        q = np.minimum.accumulate(grey_erosion(q, **disc), axis=0)
        q = np.moveaxis(grey_dilation(q, **disc)[::-it.side], 0, it.pull)
        at = RegularGridInterpolator(ax, -q, bounds_error=False, fill_value=9.0)
        return lambda P: np.maximum(field(P), at(P))

    def joined_up(P0, dims, step):
        """`field` less every slot a ball as wide as a rib does not go into: two of a part's own walls stand a rib's
        width apart or are one (a web 0.6 mm beside a puck's stop kept powder between them, #214). A component's room
        stays clear."""
        ax = [P0[i] + step * np.arange(dims[i]) for i in range(3)]
        rad, n = 0.5 * b, 4

        def read(ix):
            P = np.stack([ax[i][ix[i]] for i in range(3)], -1)
            q = np.concatenate([-field(P[i:i + 200000], whole=True) for i in range(0, len(P), 200000)])
            if it.skin_only:
                # cut as a solid, below: the field stops 0.4 of a wall short of the outside, and the film it left beside a
                # port, which the part does not have, made a slot of the room behind it
                q = np.maximum(q, np.minimum(-nearest([sh for sh, _ in it.skin_only], P, 1.0), it.drawn - it.under(P)))
            q = np.where(lattice(np.minimum(it.region, 9.0), P) < 0, 9.5, np.clip(q, -9.0, 9.0))
            return np.where(np.asarray(ext.sdf(P)) > 0, 9.0, q)
        # by blocks of 4 steps: only one with a face near enough to matter is read in full
        mid = [np.minimum(np.arange(0, d, n) + n // 2, d - 1) for d in dims]
        rough = read([q.ravel() for q in np.meshgrid(*mid, indexing="ij")]).reshape([len(q) for q in mid])
        near = np.abs(rough) < 2.5 * n * step * 3 ** 0.5 / 2 + 2 * rad
        spread = np.ix_(*[np.arange(d) // n for d in dims])
        q, near = rough[spread], near[spread]
        ix = np.nonzero(near)
        q[ix] = read(ix)
        if (over := q == 9.5).any():
            # past the parting face it goes on as it is there: taken for open room, the ball came in from beyond, and a notch
            # 0.3 mm wide and 1 deep stayed in the face of a dock's cover
            q = q[tuple(distance_transform_edt(over, return_distances=False, return_indices=True))]
        k = np.arange(-int(rad / step) - 1, int(rad / step) + 2)
        off = np.sqrt(sum(g ** 2 for g in np.meshgrid(k, k, k))) * step - rad
        ball = dict(footprint=off < step, structure=-np.maximum(off, 0.0), mode="nearest")
        fill = -grey_dilation(grey_erosion(q, **ball), **ball)
        # what the ball leaves along a corner is 0.21 of its radius squared across, 0.05 b^2, and keeps the fillet it
        # has (rounded so everywhere, a ribbed tray took 5 % more than it was weighed at); a slot is where it leaves
        # half a cube of the rib's width within the width about
        # (and the ball goes by the nodes: up to half a step off the middle of a gap it fitted it did not go into, and the 1.4 mm behind a
        # desk hub's post came out half shut, in torn webs)
        sure = fill - 0.5 * step
        left = np.clip(np.minimum(sure, q) / step + 0.5, 0.0, 1.0) * ((sure > 0) & (q > 0))
        slot = (left > 0) & (uniform_filter(left, wide := 2 * int(round(b / step)) + 1, mode="constant") * (wide * step) ** 3 > 0.5 * b ** 3)
        if not slot.any():
            return field
        fill = np.minimum(fill, 2 * rad - distance_transform_edt(~slot) * step)
        at = RegularGridInterpolator(ax, fill, bounds_error=False, fill_value=-9.0)
        return lambda P: np.maximum(field(P), np.minimum(at(P), nearest(rooms, P, 1.0)))

    # the room runs a few steps out past the half's own faces, so the parting face is the half's exact one: a
    # room that ended on it left hundreds of flakes of no thickness there
    lo, hi = it.box

    def meshed():
        for tries in range(5):
            # marching cubes now and then pinches two sheets together at a node; the grid is moved a little
            step = pitch * (1.0 - 0.037 * tries)
            dims = np.ceil((hi - lo) / step).astype(int) + 7
            V, F, _ = narrowband_mc((reached if it.one_way else joined_up)(lo - 3 * step, dims, step), lo - 3 * step, dims, step, lipschitz=2.5)
            room = trimesh.Trimesh(V, straightened(np.asarray(V, float), F), process=False)
            if room.volume < 0:
                room.invert()
            try:
                return manifold_from_trimesh(room)
            except ValueError:
                if tries == 4:
                    raise

    def joined(shapes):
        return m3d.Manifold.batch_boolean([exact_manifold(q) for q in shapes], m3d.OpType.Add) if shapes else m3d.Manifold()
    half = exact_manifold(it.half)
    skin_only = joined([sh for sh, _ in it.skin_only]) - joined([q for _, deep in it.skin_only for q in deep])
    part = half - meshed() - skin_only - joined([k.shape for k in exact]) - joined(it.sunk(max(most, it.wall0)))
    # what is drawn goes in as drawn, less what cuts it: flats and edges the field rounds to its own grid, and the
    # lip or press rib that stands out past the parting face
    if mounts:
        cuts = joined([k.shape for k in st.keep_out if k.cuts and not k.bore]).simplify(1e-3)
        part = part + ((joined(mounts) ^ exact_manifold(ext)) - cuts)
    part = part - joined(it.ports) - joined([k.shape for k in st.keep_out if k.cuts and k.bore])
    # the part is solid where a pocket would be shut inside, as it should be: powder or a core could not leave
    mesh, lost = main_piece(part)
    # needles where drawn shapes graze a curved wall close up in an STL's single precision: they are taken out
    mesh = closed_in_file(mesh) or mesh
    # what a cut and a simplifying leave along a straight side is joined end to end with no care for its slope: on a puck's side a
    # triangle 48 mm long and 0.01 high stood 40 degrees to the face it lies in, and drew a dotted line across it in every picture.
    # No corner moves, and the face no further than 0.05 mm: no process here holds a wall closer
    even = trimesh.Trimesh(mesh.vertices, straightened(np.asarray(mesh.vertices, float), mesh.faces, move=0.05), process=False)
    return even if closed_in_file(even) is even else mesh, lost


def baseline(it: Interior, factor=None, pitches=(8.0, 12.0, 18.0, 27.0), walls=(1.0, 1.2, 1.4, 1.7, 2.0), steps: int = 4,
             gap_share: float = 1.0, apart: float = 0.0, known: dict | None = None, on_progress=None, further=None) -> dict:
    """The plain design an engineer starts from: one wall, a square grid of ribs of one height, the mounts on
    their own feet or with webs under them; the lightest over pitch, height and wall that meets the limits `size` meets, read
    by the same model; where none does, the strongest, with `short` how far over it is. `known` keeps what
    has been read, so asking
    again with another `factor` solves only what is new."""
    factor = np.ones(len(it.names)) if factor is None else np.asarray(factor, float)
    further = np.ones(len(it.names)) if further is None else np.asarray(further, float)
    known = {} if known is None else known
    best = strongest = None
    tried = []

    def read(wall, height):
        key = (pitch, every, round(wall, 6), round(height, 6))
        if key not in known:
            if it.laid != key[:2]:
                it.prepare(it.crossed(it.layout(pitch=pitch), every))
                it.laid = key[:2]
            r = it.read(wall, [min(height, it.cap(p)) for p in it.planes], it.bases, grads=False)
            known[key] = {k: r[k] for k in ("volume", "stress", "gap", "gapAt", "travel", "floor", "energy", "zones")} | {
                "planes": it.planes, "holding": it.holding,
                "caps": [it.cap(p) for p in it.planes]}
        r = known[key]
        worst = float(max(max(np.array(r["stress"]) * factor), max(r["gap"]) / gap_share, max(r["travel"] * further)))
        mass = r["volume"] * it.material.density * 1e-3
        tried.append({"wall": wall, "pitch": pitch, "webs": {None: "none", False: "two", True: "all"}[every], "height": height,
                      "mass": mass, "worst": worst})
        nonlocal strongest
        if strongest is None or worst < strongest[0]:
            strongest = (worst, r, wall, height, pitch)
        if on_progress:
            c, g = int(np.argmax(r["stress"])), int(np.argmax(r["gap"]))
            by = {"case": it.names[c], "by": "stress"} if r["stress"][c] >= r["gap"][g] else {
                "case": it.names[g], "by": "room", "at": r["gapAt"][g][0], "moves": r["gapAt"][g][1], "room": r["gapAt"][g][2]}
            on_progress({**tried[-1], **by})
        return worst, mass, r

    def weighs(wall, height=0.0):
        """The mass, g, without solving for it."""
        if (pitch, every, round(wall, 6), round(height, 6)) in known:
            return known[pitch, every, round(wall, 6), round(height, 6)]["volume"] * it.material.density * 1e-3
        if it.laid != (pitch, every):
            it.prepare(it.crossed(it.layout(pitch=pitch), every))
            it.laid = (pitch, every)
        return float(it.fill(wall, [min(height, it.cap(p)) for p in it.planes], it.bases)[0].sum()) * it.model.dv * it.material.density * 1e-3
    grids = sorted({max(p, apart) for p in pitches})
    for pitch, every in [(p, e) for p in grids for e in (None, False, True)]:
        if best is not None and best["pitch"] < grids[max(grids.index(pitch) - 1, 0)]:
            break                                           # the last step apart gained nothing: nor will the next
        if best is None:
            if pitch > grids[0]:
                break                                       # the closest ribs did not hold: fewer will not
            # where the thickest wall with the tallest ribs does not hold, what is short is a mount's own, and
            # nothing between will (a room sensor's cover: 1.33 of its limit bare at 1 mm, 1.15 at 2 mm and ribbed)
            if read(it.wall0 * walls[0], 0.0)[0] > 1.0 and read(it.wall0 * walls[-1], it.most)[0] > 1.0:
                continue
        for f in walls:
            wall = it.wall0 * f
            if best is not None and weighs(wall) >= 0.99 * best["mass"]:
                break                                   # thicker is heavier still, and under 1 % is not worth a solve
            top = it.most
            if best is not None and weighs(wall, top) > best["mass"]:
                # ribs as high as what is already found leaves mass for: where those do not hold, nothing here is
                # lighter, and one solve says so (a puck's half went through ten combinations at six each)
                a, top = 0.0, it.most
                for _ in range(steps):
                    m_ = 0.5 * (a + top)
                    a, top = (a, m_) if weighs(wall, m_) > best["mass"] else (m_, top)
                top = a
                if read(wall, top)[0] > 1.0:
                    continue
            worst, mass, r = read(wall, 0.0)
            lo, hi = 0.0, None
            if worst > 1.0:
                worst, mass, r = read(wall, top)
                if worst > 1.0:
                    continue
                hi = top
                for _ in range(steps):
                    mid = 0.5 * (lo + hi)
                    w2, m2, r2 = read(wall, mid)
                    if w2 > 1.0:
                        lo = mid
                    else:
                        hi, worst, mass, r = mid, w2, m2, r2
            if best is None or mass < best["mass"]:
                best = {"mass": mass, "volume": r["volume"], "pitch": pitch, "height": hi or 0.0, "holding": r["holding"],
                        "stress": r["stress"], "gap": r["gap"], "gapAt": r["gapAt"], "travel": r["travel"], "floor": r["floor"],
            "zones": r["zones"], "energy": r["energy"],
                        "ribs": Ribs(wall, it.width, list(r["planes"]), [min(float(hi or 0.0), h) for h in r["caps"]])}
    if best is None:
        # none holds by the model, which errs by a third either way at a mount's corner: the strongest, for the
        # solid itself to say
        worst, r, wall, height, pitch = strongest
        best = {"mass": r["volume"] * it.material.density * 1e-3, "volume": r["volume"], "pitch": pitch, "height": height,
                "holding": r["holding"], "stress": r["stress"], "gap": r["gap"], "gapAt": r["gapAt"], "travel": r["travel"], "floor": r["floor"],
                "zones": r["zones"], "energy": r["energy"], "short": worst,
                "ribs": Ribs(wall, it.width, list(r["planes"]), [min(height, h) for h in r["caps"]])}
    return best | {"tried": tried}


def making(study, wall: float | None = None) -> dict:
    """What the way the part is made asks of the structure: least and most wall, rib width, draft, the
    side the inside opens to, the fillet at a rib's foot, and why. The figures are dfm_process.LIMITS and
    RESIN_WALLS (moulding, machining), dfm_reference (printing) and processcheck's exits (what two ribs leave clear); `minMember` is a floor on both."""
    from .dfm_process import LIMITS, RESIN_NAMES, RESIN_WALLS
    from .dfm_reference import limits

    # the study's own figure: study.min_member is raised to what the search's grid can print well
    raw = study.raw if isinstance(study.raw, dict) else {}
    access, least = study.access, float(raw.get("minMember") or study.min_member or 0.0)
    skin = wall
    if skin is None:
        skin = raw.get("skin")
        skin = float(skin["thickness"] if isinstance(skin, dict) else skin or least or 1.2)
    out = {"wall": max(skin, least), "wallMax": None, "width": None, "draft": 0.0, "pull": None, "side": 1,
           "fillet": None, "apart": 0.0, "exit": 0.0, "cutter": None}
    if access is not None and access.kind == "casting":
        k = RESIN_NAMES.get(study.material.name, study.material.name)
        lo, hi = RESIN_WALLS.get("nylon" if k.startswith("pa") else k, (skin, 2 * skin))
        thin = lo
        w = max(skin, lo)
        a, sign = access.draw
        out.update(process="moulding", wall=w, wallMax=hi, width=LIMITS["moulding"]["rib"][2] * w,
                   draft=max(access.draft, LIMITS["moulding"]["draft"][1]), pull=a, side=1 if sign > 0 else -1,
                   fillet=0.25 * w, cutter=0.0)
    elif access is not None:
        a, sign = access.directions[0]
        metal = study.material.E > 20000.0
        thin = LIMITS["machining"]["wall-metal" if metal else "wall-plastic"][2]
        tool = 2.0 * float(access.tool_radius or 1.5)
        out.update(process="milling", wall=max(skin, thin), width=max(least, thin), pull=a, side=1 if sign > 0 else -1,
                   apart=2 * tool, cutter=0.5 * tool)       # the cutter leaves its own radius in the corners
    else:
        kind = study.process.kind if hasattr(study.process, "kind") else str(study.process)
        try:
            thin = float(limits(kind, study.material.name)["minWall"])
        except (KeyError, TypeError, ValueError):
            thin = None
        # ribs stand two walls apart (interiorstandard.SOURCES "ribs"); a slot open along its length lets loose
        # powder or resin go at that, and a pocket only through a mouth as wide as an exit has to be
        from .processcheck import RULES as CARDS
        from .processcheck import rules_for
        room = float(rules_for(study.process, study.material).get("escapeHole") or 0.0) if kind in CARDS else 0.0
        out.update(process=kind, wall=max(skin, thin or 0.8, least), width=max(least, thin or 0.8), exit=room)
        out["apart"] = 2.0 * out["wall"]
    # what the least wall comes from: with nothing but that against it, a load decides nothing
    floor = max(out["wall"] - 1e-9, 0.0)
    out["wallFrom"] = f"the thinnest wall {out['process']} makes" if thin and thin >= floor else "the brief's skin" if skin >= floor \
        else "the brief's minMember" if least >= floor and "minMember" in raw else "0.8 mm: no least wall is known for the process"
    out["thin"] = float(thin or out["wall"])                # the least the process makes, whatever the brief asks for
    out["wallMax"] = max(out["wallMax"] or 2.0 * out["wall"], out["wall"])
    return out


def hanging(study, mesh, least: float) -> list:
    """The mounts (`preserve`, but for the skin) that join the rest of a solid only through less than `least`, the
    thinnest wall the process makes: [{id, at, box, volume}]. The solid is read on a grid of 0.15 `least` and everything
    within 0.35 `least` of its faces taken off (its half, less the grid's own error); a piece that then stands apart from
    the main one, bigger than a cube of the wall and part of a mount, hung by less (`box`: what is left of it). Two seconds a part, before a
    strength check that takes minutes and hardly settles on such a part (#203). Checked on a block on a neck of 0.5
    and of 1 (tests), and by its silence on the sensor puck's and the watch's halves."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import center_of_mass, find_objects, label

    from .edtops import edt
    from .shapes import manifold_from_trimesh
    man, s = manifold_from_trimesh(mesh), 0.15 * least
    box = np.array(man.bounding_box())
    lo = box[:3] - 2 * s
    n = np.ceil((box[3:] - lo) / s).astype(int) + 2
    full = np.zeros(n, bool)
    for k in range(n[2]):
        for ring in man.slice(lo[2] + (k + 0.5) * s).to_polygons():
            im = Image.new("1", (int(n[1]), int(n[0])))
            q = (np.asarray(ring) - lo[:2]) / s - 0.5
            ImageDraw.Draw(im).polygon([(y, x) for x, y in q], fill=1)
            full[:, :, k] ^= np.asarray(im)
    # (a few layers at a time, each with the three past it that a cell's answer can hang on: read whole, a desktop computer's
    # base of 0.8 mm walls took over 12 GB, and the run died of a figure for its report)
    core = np.zeros(n, bool)
    for k in range(0, n[2], 24):
        a = max(k - 4, 0)
        core[:, :, k:k + 24] = (edt(full[:, :, a:k + 28]) * s - 0.5 * s >= 0.35 * least)[:, :, k - a:k - a + 24]
    del full
    tag, count = label(core, np.ones((3, 3, 3)))
    del core
    many = sum(np.bincount(layer.ravel(), minlength=count + 1) for layer in tag)
    many[0] = 0
    out = []
    boxes = find_objects(tag)
    for i in np.flatnonzero(many * s ** 3 > least ** 3):
        if i == many.argmax():
            continue
        sl = boxes[i - 1]
        here = lo + (np.argwhere(tag[sl] == i) + [q.start for q in sl] + 0.5) * s
        at = lo + (np.array(center_of_mass(tag[sl] == i)) + [q.start for q in sl] + 0.5) * s
        for m in study.preserve:
            if m.id != "skin" and (m.shape.sdf(here) < 0.0).any():
                out.append({"id": m.id, "box": [here.min(0).tolist(), here.max(0).tolist()], "at": np.round(at, 1).tolist(), "volume": round(float(many[i]) * s ** 3, 1)})
    return out


class TooBig(ValueError):
    """A solid whose tetrahedra, as fine as its walls ask, this machine has no memory to read."""


# read on a 105 g speaker: 667k elements of 1.2 mm in its 82.3 cm3, 6.7 GB
_ELEMENTS, _ELEMENT_BYTES = 14.0, 10_100


def _fits(volume: float, size: float) -> None:
    """Raises TooBig where a solid of `volume` mm3 on elements of `size` takes more than 85% of the machine's memory. Coarser
    elements are no way out: that speaker's 1 mm clip fingers came apart on 1.14 mm, and a wall of 88 g read 0.01 of the 1.5
    asked (#291)."""
    import os

    from .study import _machine_bytes
    need = _ELEMENTS * abs(volume) / size ** 3 * _ELEMENT_BYTES
    given = os.environ.get("LOADPATH_TET_MEMORY")
    room = float(given) * 1e9 if given else 0.85 * (_machine_bytes() or np.inf)
    if need > room:
        raise TooBig(f"its walls take {need / 1e9:.0f} GB to read on elements of {size:.2g} mm, and this machine has room for {room / 1e9:.0f}")


def _confirm(study, mesh, size: float) -> dict:
    """Each case's load over what the delivered solid may carry, read on tetrahedra (crosscheck). Elements
    as long as the wall is thick leave holes in it: at 1.2 mm on a 1.2 mm wall the sensor puck moved 12 mm
    in a side drop and read 0.35; at 0.9 mm, 1.8 mm and 2.24."""
    from .crosscheck import crosscheck

    _fits(float(mesh.volume), size)
    r = crosscheck(study, mesh, size=size)
    goal = study.goal.safety_factor
    use = [goal / max(min(c["safetyFactor"], c.get("interlayerSafetyFactor") or 1e9), 1e-6) for c in r["cases"]]
    # how far things move, where the study limits it: a share of its limit as the stress is of its own
    moved = [max([c["deflection"] / study.goal.max_deflection if study.goal.max_deflection else 0.0] +
                 [q["travel"] / q["maxTravel"] for q in c.get("clearances") or [] if q["travel"] is not None])
             for c in r["cases"]]
    return {"use": np.array(use), "safetyFactor": goal / max(use), "moved": max(moved), "travel": np.array(moved), "elements": r["elements"],
            "cases": [{k: c[k] for k in ("name", "safetyFactor", "interlayerSafetyFactor", "peakStress", "peakAt", "interlayerAt", "maxDisplacement",
                                         "clearances") if c.get(k) is not None} for c in r["cases"]]}


def reasons(it: Interior, make: dict, r: dict, use) -> list:
    """What sets the thickness of each zone of the wall, the ribs and the mounts: the case that asks most of it there
    and the share of its limit it takes (the model's, corrected by what the tetrahedra read of that case), or the least
    the process or the brief allows where no case comes near. The wall is one thickness but for
    its swells, so a face no load needs is as thick as the one that does."""
    z = np.asarray(r["zones"]) * (np.asarray(use) / np.maximum(r["stress"], 1e-6))[:, None]
    least = r["ribs"].wall < 1.001 * make["wall"]
    top = float(z[:, :6].max())
    rows = []
    for i, name in enumerate(ZONES):
        if not z[:, i].any():
            continue
        c = int(z[:, i].argmax())
        by = it.names[c] if name.startswith("wall") and not least and z[c, i] > 0.9 * top else None
        if by is None and name.startswith("wall"):
            by = make["wallFrom"] if least else "the wall is one thickness: " + it.names[int(z[:, :6].max(1).argmax())] + " sets it"
        rows.append({"zone": name, "setBy": by or ("the mounts as drawn" if name == "mounts" else it.names[c]),
                     "worstCase": it.names[c], "used": round(float(z[c, i]), 3)})
    c = int(np.argmax(r["gap"]))
    if r["gap"][c] > 0:
        rows.append({"zone": "room to the parts", "setBy": "what the wall may bend before it meets one", "worstCase": it.names[c],
                     "used": round(float(r["gap"][c]), 3), "at": r["gapAt"][c][0], "moves": r["gapAt"][c][1], "room": r["gapAt"][c][2]})
    return rows


def structure(study, design: str = "sized", pitch: float | None = None, rounds: int = 5, cell: float | None = None,
              iterations: int = 30, first: float = 1.3, on_progress=None) -> dict:
    """Size a study's structure (`design` "sized", or "baseline" for the plain shell and rib grid), build the
    solid, read it on tetrahedra and size again with each case's error taken out, until the solid itself
    carries every case at the study's safety factor. The lightest solid that passes is returned; `ok` is
    False where none did and the strongest is returned instead. `rounds`: how many to take once one carries them; until
    then it goes on as long as each solid comes nearer than the last, in strength and in how far things move, whichever is further off, five at least (a quick look's two gave a room
    sensor's cover up at 1.49 of 1.5, and nothing was delivered). `first`: what the first round takes the
    model to miss (on the sensor puck, cells of two walls read 0.75 of the tetrahedra's peak)."""
    from .reconstruct import _release_memory
    from .sharp import exact_manifold

    say = on_progress or (lambda e: None)
    t0 = time.time()
    make = making(study)
    wall, width = make["wall"], make["width"]
    _fits(sum(float(exact_manifold(r.shape).volume()) for r in study.preserve), 0.75 * min(wall, width))      # (no lighter than what is drawn)
    it = Interior(study, wall, width, cell=cell or 2.0 * wall, pull=make["pull"], side=make["side"], draft=make["draft"],
                  apart=make["apart"], exit=make["exit"], cutter=make["cutter"])
    pitch = max(pitch or 8.0 * width, make["apart"] + width)
    every = None                                            # no web on a mount that stands by itself, unless it takes one
    if design != "baseline":
        it.prepare(it.crossed(it.layout(pitch=pitch), every))
        axes = mirrored(it)
    factor, further = np.full(len(it.names), first), np.ones(len(it.names))
    best, known, last, sound, slim = None, {}, None, False, None
    log, most = [], max(rounds, 5)
    read = {}                                               # {a plain shell's numbers: the solid of them and its reading}
    for k in range(most):
        key = None
        if design == "baseline":
            walls = [f for f in (1.0, 1.2, 1.4, 1.7, 2.0) if f * wall <= make["wallMax"]]
            r = baseline(it, factor=factor, further=further, known=known, walls=walls, apart=make["apart"] + width,
                         on_progress=lambda e, k=k: say(dict(e, round=k)))
            if k == 0 and r.get("short") and first > 1.0:
                # with the model's error only assumed, nothing holds: not a reason to pay for the strongest there is.
                # The lightest that holds by the model as it reads goes to the tetrahedra, which measure the error
                r = baseline(it, factor=np.ones(len(it.names)), known=known, walls=walls, apart=make["apart"] + width,
                             on_progress=lambda e, k=k: say(dict(e, round=k)))
            same = (r["ribs"].wall, r.get("height"), r["pitch"], sorted(r["holding"]))
            if same == last:
                break                                       # the same solid again reads the same
            last, key = same, repr(same)
            slim = thinner(it, make, r, factor, lambda e, k=k: say(dict(e, round=k)))
        else:
            if it.model is None:
                it.prepare(it.planes)
            go = dict(wall=wall, wall_max=make["wallMax"], factor=factor, further=further, symmetry=axes, iterations=iterations,
                      on_progress=lambda e, k=k: say(dict(e, round=k)))
            r = size(it, **go)
            if r["worst"] > 1.05 and every is None and not (best and best["ok"]):
                every = False
                it.prepare(it.crossed(it.layout(pitch=pitch), every))
                r = size(it, **go)
        it.holding = r.get("holding", it.holding)
        # two shells may take turns, each asked for by what the other read: a watch's back was solved five times for two solids
        mesh, lost, tets = read.get(key) or (*solid(it, r["ribs"], fillet=make["fillet"], pitch=0.3 * width), None)
        loose = [] if sound else hanging(study, mesh, wall)
        sound = not loose
        if loose and not it.tied and k + 1 < most:
            say({"message": "tying to the wall: " + ", ".join(f"{q['id']} at {q['at']}" for q in loose), "round": k})
            it.tie(loose)
            known, last, it.laid = {}, None, None
            if design != "baseline":
                it.prepare(it.crossed(it.layout(pitch=pitch), every))
                axes = mirrored(it)
            continue
        if loose:
            raise ValueError("the thinnest wall this process makes is %g mm, and less than that holds: " % wall
                             + "; ".join(f"{q['id']} at {q['at']}" for q in loose))
        if tets is None:
            study_ = it.landed(r["floor"])
            it.model = it.bases = it.laid = None            # the tetrahedra take most of a machine: the model makes room
            _release_memory()
            tets = _confirm(study_, mesh, size=0.75 * min(wall, width))
            if key:
                read[key] = mesh, lost, tets
        mass = float(mesh.volume) * study.material.density * 1e-3
        row = {"round": k, "mass": mass, "modelMass": r["mass"], "safetyFactor": tets["safetyFactor"], "wall": r["ribs"].wall,
               "use": np.round(np.maximum(tets["use"], tets["travel"]), 3).tolist(), "moved": round(float(tets["moved"]), 3), "model": np.round(np.array(r["stress"]), 3).tolist(),
               "at": [np.round(c["peakAt"], 1).tolist() for c in tets["cases"]],
               "seconds": round(time.time() - t0, 1)}
        log.append(row)
        say(row)
        ok = tets["safetyFactor"] >= study.goal.safety_factor and tets["moved"] <= 1.0
        # how near it is to holding: a wall may be strong enough and still move into the part behind it
        row["reach"] = reach = min(tets["safetyFactor"] / study.goal.safety_factor, 1.0 / max(float(tets["moved"]), 1e-9))
        if best is None or (ok, -mass if ok else reach) > (best["ok"], -best["mass"] if best["ok"] else best["reach"]):
            best = {"ok": ok, "reach": reach, "moved": float(tets["moved"]), "mass": mass, "safetyFactor": tets["safetyFactor"], "cases": tets["cases"], "mesh": mesh,
                    "ribs": r["ribs"], "lost": lost, "sets": reasons(it, make, r, np.maximum(tets["use"], tets["travel"])), "gap": r["gap"], "pitch": r.get("pitch", pitch),
                    "height": r.get("height"), "thinner": thinner_said(slim, make, mass, np.maximum(tets["use"], tets["travel"]), r["stress"], tets["moved"]) if ok else None}
        if ok and design == "baseline" and not r.get("height") and r["ribs"].wall < 1.001 * wall:
            break                                           # the thinnest wall there is, bare, holds
        if k + 1 >= rounds and (best["ok"] or (len(log) > 1 and reach <= log[-2]["reach"])):
            break
        # what the model missed on this solid, case by case; a case far from its limit keeps the factor it had
        # halfway there each time, so it does not swing; but a case the solid fails is corrected in full and a little
        # more: damped, the same solid came out again and a watch's back was given up at 1.44, and at 1.4999, of 1.5
        gone, still = np.array(r["travel"]), True
        for real, said, was in ((np.where(gone > 0, tets["use"], np.maximum(tets["use"], tets["travel"])), np.array(r["stress"]), factor),
                                (np.where(gone > 0, tets["travel"], 0.0), gone, further)):
            matters = np.maximum(real, said * was) > 0.5
            step = np.where(matters, real / np.maximum(said, 1e-6), was)
            still &= bool(np.all(np.abs(step - was)[matters] < 0.07 * was[matters]))
            damped = step if k == 0 else np.sqrt(step * was)
            was[:] = np.where(real > 1.0, np.maximum(damped, 1.02 * step), damped)
        if ok and still:
            break
    return best | {"make": make, "rounds": log, "seconds": round(time.time() - t0, 1), "interior": it}


def thinner(it: Interior, make: dict, r: dict, factor, on_progress=None) -> dict | None:
    """The same part at the thinnest wall the process makes, where the brief asks for a thicker one that holds with no rib: the lightest
    that holds by the wall model, drawn and weighed while it is laid out ({wall, height, mass: g, stress: per case}); None where
    none holds, or a mount would hang by less than that wall. The brief's wall is built whatever this says."""
    wall = r["ribs"].wall
    if r.get("height") or r.get("short") or wall > 1.001 * make["wall"] or make["thin"] > 0.95 * wall:
        return None
    t = baseline(it, factor=factor, walls=(make["thin"] / it.wall0,), apart=make["apart"] + it.width, on_progress=on_progress)
    if t.get("short"):
        return None
    # drawn, not taken from the model: its cells are half a wall, and it weighed 0.4 mm of a tray's wall 1.4 times over
    was, it.holding = it.holding, t["holding"]
    try:
        mesh = solid(it, t["ribs"], fillet=make["fillet"], pitch=0.3 * it.width)[0]
    except ValueError:                                      # no solid of it: nothing to say, and the part asked for is built all the same
        return None
    finally:
        it.holding = was
    return None if hanging(it.study, mesh, make["thin"]) else {
        "wall": make["thin"], "height": t["height"], "mass": float(mesh.volume) * it.material.density * 1e-3, "stress": t["stress"]}


def thinner_said(slim: dict | None, make: dict, mass: float, use, stress, moved: float = 0.0) -> dict | None:
    """`thinner`'s answer corrected by what the tetrahedra read of the solid that was built, in one line; None where that says
    it would not hold, or where it is not 1% lighter. `moved`: how far a part that may not shift did, over how far it may: a
    wall bends by the cube of its thickness, which the wall model does not read."""
    if slim is None or slim["mass"] > 0.99 * mass:
        return None
    worst = float(np.max(np.asarray(slim["stress"]) * np.asarray(use) / np.maximum(stress, 1e-6)))
    worst = max(worst, moved * (make["wall"] / slim["wall"]) ** 3)
    if worst > 1.0:
        return None
    ribs = f" with ribs {slim['height']:.1f} mm high" if slim["height"] else ""
    return {"wall": slim["wall"], "ribHeight": slim["height"], "mass": slim["mass"], "used": worst,
            "says": f"no load needs the {make['wall']:g} mm wall, {make['wallFrom']} sets it: at {slim['wall']:g} mm, the thinnest "
                    f"{make['process']} makes,{ribs} this part would weigh {slim['mass']:.2f} g, {mass - slim['mass']:.2f} g less, its worst "
                    f"load at {100 * worst:.0f}% of its limit (drawn, and read by the wall model only; its lip and snaps stay as they are)"}


FILES = {"baseline": "conventional", "sized": "structure"}


GRAIN = 0.1 ** 3           # mm^3: a cube as high as the thinnest layer any process here prints


def _undusted(mesh):
    """The mesh without closed flakes too small to be printed, which cuts through nearly the same surface leave beside it: seven of
    0.0003 mm^3 and less beside a 39780 mm^3 half had it refused as several bodies. Any larger piece stays, and fails the part."""
    from trimesh.graph import connected_component_labels
    lab = connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    t = mesh.triangles - mesh.triangles[0, 0]
    v = np.abs(np.bincount(lab, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6))
    if (v > GRAIN).all():
        return mesh
    mesh = mesh.copy()
    mesh.update_faces((v > GRAIN)[lab])
    mesh.remove_unreferenced_vertices()
    return mesh


def write(study_path: str, out_dir: str, design: str = "baseline", on_progress=None, **kw) -> dict:
    """`structure` for a study file. Writes <out>/conventional.stl and .json for the baseline
    (structure.stl and .json for the sized design) and returns what the .json holds:

    {"format": "loadpath.structure/1", "design", "study": its name, "ok": the solid meets the goal,
     "mass": g, "volume": mm^3, "wall", "swell": the most it is thicker by round a mount, "ribWidth", "ribPitch": mm, "ribHeight": mm (baseline; null when
     sized), "ribPlanes": [[axis, mm along it, its height]], "atLeastWall": no load made the wall thicker than `wallFrom` has it, "safetyFactor": read on tetrahedra, "goal", "includes", "cases", "rounds", "roomUsed", "wallFrom", "sets", "stl", "seconds",
     "thinner" (only where the brief's wall is thicker than any load needs): {"wall", "ribHeight", "mass", "used", "says"}}

    The solid is the whole printed part: skin, ribs, the study's mounts as they are drawn and, where a load needs
    them or a mount does not reach the wall, webs to it. A lip, a boss or a snap is in it where the study preserves one."""
    import json

    from .spec import study_from_dict

    with open(study_path) as fh:
        raw = json.load(fh)
    study = study_from_dict(raw, base_dir=os.path.dirname(os.path.abspath(study_path)))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, FILES[design])
    try:
        r = structure(study, design, on_progress=on_progress, **kw)
    except ValueError as exc:
        with open(stem + ".json", "w") as fh:
            json.dump({"format": "loadpath.structure/1", "design": design, "study": raw.get("name"), "ok": False,
                       "goal": study.goal.safety_factor, "error": str(exc)}, fh, indent=1)
        raise
    r["mesh"] = _undusted(r["mesh"])
    r["mesh"].export(stem + ".stl")
    out = {"format": "loadpath.structure/1", "design": design, "study": raw.get("name"), "ok": bool(r["ok"]),
           "mass": r["mass"], "volume": float(r["mesh"].volume), "wall": float(r["ribs"].wall),
           # the most the wall is thicker by round a mount (Interior.swell)
           "swell": float(r["interior"].swollen(r["ribs"].swells).max(initial=0.0)),
           "ribWidth": float(r["ribs"].width), "ribPitch": r["pitch"], "ribHeight": r["height"],
           # each rib's plane (axis, where on it) and the tallest it stands: the STEP's faces are these (halfstep)
           "ribPlanes": [[int(a), float(c), float(np.max(z))] for (a, c), z in zip(r["ribs"].planes, r["ribs"].heights)],
           "atLeastWall": bool(r["ribs"].wall < 1.001 * r["make"]["wall"]),
           "safetyFactor": r["safetyFactor"], "moved": r["moved"], "goal": study.goal.safety_factor,
           "includes": ["skin", "ribs", "webs"] + [p.id for p in study.preserve if p.id != "skin"],
           # the most of the room between wall and component any case takes up; past 1 they touch
           "roomUsed": float(max(r["gap"])), "cases": r["cases"], "rounds": r["rounds"],
           # what sets each zone's thickness (`reasons`); "used": the share of its limit its worst case takes there
           "wallFrom": r["make"]["wallFrom"], **({"thinner": r["thinner"]} if r.get("thinner") else {}), "sets": r["sets"], "stl": FILES[design] + ".stl", "seconds": r["seconds"]}
    with open(stem + ".json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


# a load as a force and a moment on what it names; a mass under gravity and a drop's factor is one too
_PLAIN = ("region", "shape", "force", "moment", "mass", "gravity", "dynamic", "at", "id", "name", "description")


def covers(raw: dict) -> str | None:
    """Why a study is not one for ribs on an even wall, or None where it is: a skin loaded by plain forces and
    moments. What the wall model does not read (pressure, a load of unknown direction, an impact, a case's own
    safety factor) is left to the general optimizer rather than left out. A `cooling` block is read on the part that
    comes out (enclosure.heat_read), and one too hot goes to the optimizer."""
    skin, goal = raw.get("skin"), raw.get("goal") or {}
    if raw.get("structure") == "search":
        return "the study asks for the search"
    if not skin or not raw.get("loadCases"):
        return "no skin, or no load cases"
    if not goal.get("safetyFactor") or goal.get("volumeFraction") or goal.get("outcomes"):
        return "the goal is not a safety factor"
    more = [k for k in ("feel", "switch", "thermal", "gravity", "durability", "lattice") if raw.get(k)]
    if more:
        return f"it has a {more[0]} block"
    for c in raw["loadCases"]:
        odd = [k for k in ("impact", "safetyFactor", "cycles", "hours", "temperature") if c.get(k) is not None]
        for ld in c.get("loads") or []:
            odd += [k for k in ld if k not in _PLAIN and not (k == "distribution" and ld[k] in ("uniform", "flat"))]
        if odd:
            return f"load case {c.get('name')} has {odd[0]}"
    return None


def design(study_path: str, out_dir: str, plain_dir: str, rounds: int = 5, on_progress=None) -> dict:
    """An enclosure half's interior: the plain shell with a rib grid and the sized ribs, each confirmed on
    tetrahedra; the lighter that holds is written as <out>/<study name>.stl with report.json (format
    "loadpath.structure/1"), the plain one kept in `plain_dir` as what it is held against. Raises
    ValueError where neither holds."""
    import json
    import shutil

    def say(e):
        if on_progress is None:
            return
        worst = e["at"][int(np.argmax(e["use"]))] if e.get("use") else ""
        done = (f"round {e['round'] + 1}: {e['mass']:.2f} g, safety factor {e['safetyFactor']:.2f} on tetrahedra at {worst}"
                + (f", moves {e['moved']:.2f} times what it may" if e.get("moved", 0.0) > 1.0 else "")
                if "safetyFactor" in e else e["message"] if "message" in e else "sizing ribs: " + ", ".join(
                    f"{k} {v:.3g}" for k, v in e.items() if isinstance(v, (int, float)) and k != "round")
                + (f" ({e['case']}, {'the wall against the part inside' if e['by'] == 'room' else 'stress'})" if "by" in e else ""))
        on_progress(dict(e, stage="design", message=done), None)

    made, why = {}, []
    for kind, folder in (("baseline", plain_dir), ("sized", out_dir)):
        if "baseline" in made and not made["baseline"][0]["ribHeight"] and made["baseline"][0]["atLeastWall"]:
            break                       # the thinnest wall the process makes holds with no rib: nothing to take off
        try:
            r = write(study_path, folder, kind, rounds=rounds, on_progress=say)
        except ValueError as exc:
            why.append(f"{kind}: {exc}")
            continue
        if r["ok"]:
            made[kind] = (r, os.path.join(folder, r["stl"]))
        else:
            from .enclosure import worst_case
            c = worst_case(r.get("cases"))
            why.append(f"{kind}: safety factor {r['safetyFactor']:.2f} of {r['goal']:g} on tetrahedra at {r['mass']:.2f} g"
                       + (f", and what may move goes {r['moved']:.2f} times as far as it may" if r.get("moved", 0.0) > 1.0 else "")
                       + (f" ({c['name']}{' across the layers' * c['acrossLayers']}, at {c['peakAt']})" if c else ""))
    if not made:
        raise ValueError("ribs on an even wall do not hold these loads: " + "; ".join(why))
    kind = min(made, key=lambda k: made[k][0]["mass"])
    rep, stl = made[kind]
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(stl, os.path.join(out_dir, rep["study"] + ".stl"))
    text = (f"{rep['mass']:.2f} g: {rep['wall']:.2f} mm wall, ribs {rep['ribWidth']:.2f} mm wide, safety factor "
            f"{rep['safetyFactor']:.2f} of {rep['goal']:g} on tetrahedra")
    if "baseline" in made:
        text += f"; the plain shell with a rib grid takes {made['baseline'][0]['mass']:.2f} g"
    rep = dict(rep, stl=rep["study"] + ".stl", passes=True, summary=text, notes=why)
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    return {"passes": True, "design": kind, "mass": rep["mass"], "summary": text}


def strongest(out_dir: str, plain_dir: str) -> str | None:
    """Where neither design holds and nothing else made a part: the stronger of the two written as <out>/<study name>.stl
    with its report.json, `passes` False, so what was drawn is looked at and read. None where none was drawn."""
    import json
    import shutil

    got = []
    for kind, folder in (("sized", out_dir), ("baseline", plain_dir)):
        stem = os.path.join(folder, FILES[kind])
        if os.path.exists(stem + ".json") and os.path.exists(stem + ".stl"):
            with open(stem + ".json") as fh:
                rep = json.load(fh)
            if rep.get("safetyFactor") is not None:
                got.append((rep["safetyFactor"], stem, rep))
    if not got:
        return None
    sf, stem, rep = max(got, key=lambda q: q[0])
    part = os.path.join(out_dir, rep["study"] + ".stl")
    shutil.copyfile(stem + ".stl", part)
    rep = dict(rep, stl=rep["study"] + ".stl", passes=False,
               summary=f"DOES NOT HOLD: {rep['mass']:.2f} g, safety factor {sf:.2f} of {rep['goal']:g} on tetrahedra; the strongest of the ribs tried")
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    return part


def main(argv=None) -> int:
    """python -m loadpath.skinribs study.json --out DIR [--design baseline|sized]"""
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="python -m loadpath.skinribs", description=main.__doc__)
    ap.add_argument("study")
    ap.add_argument("--out", required=True)
    ap.add_argument("--design", choices=sorted(FILES), default="baseline")
    a = ap.parse_args(argv)
    r = write(a.study, a.out, a.design, on_progress=lambda e: print(
        {k: round(v, 3) if isinstance(v, float) else v for k, v in e.items()}, file=sys.stderr, flush=True))
    print(f"{r['design']}: {r['mass']:.2f} g, wall {r['wall']:.2f} mm, safety factor {r['safetyFactor']:.2f} "
          f"of {r['goal']:g}: {'holds' if r['ok'] else 'does not hold'}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
