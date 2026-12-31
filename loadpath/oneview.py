"""One product picture to a closed, curvature-continuous exterior, with what the picture cannot show said out loud.

A designer hands over one three-quarter render. `viewfit` needs two level views and `outlinefit` a level silhouette with
the depth typed in; neither can read a perspective picture. Here a parametric form, a camera and a light are fitted to the
picture together, so depth, width and height are all read off it.

    from loadpath.oneview import fit_picture
    fit = fit_picture("render.png", scale={"size": 84})
    fit.write_step("exterior.step"); fit.report()

The form (`Slab`) is what most handheld and desktop products are: a rounded plan drawn up a side profile with a rim at the
top and the bottom, whose corners may differ front to back and whose rims may differ on the two pairs of sides, round or chamfered. Every blend is a quintic whose curvature starts and ends at zero, and corner and rim are one tensor
product, so its faces are exact polynomials that meet with continuous curvature (`_blend`). Crown, bowed sides and taper are smooth maps
of the whole body, which keep that continuity. A body of revolution (a pendant, a knob) is fitted beside it with a true circle, and is
taken when it explains the picture about as well with fewer numbers. Forms outside the family show as a miss (`outlinePx`, `shadeMiss`), never silently.

What is read from the picture:

- the outline, as signed distances in px to the form's own outline through the camera;
- the shading: a matt surface under any distant light is a quadratic in its normal to within a percent or so (Ramamoorthi and Hanrahan 2001,
  "On the relationship between radiance and irradiance", nine numbers). They are solved for, so no light is assumed.
  Gloss and contact shadow are not matt: they are down-weighted by a robust loss. A lens, a button or a screen of another colour gets
  a level of its own (`tell_apart`), and slots and lettering are left out.

What a single picture never holds:

- **the size.** `scale` is one known length: the product's own (`size`, along its length) or that of a marked feature.
- **the far side.** The form mirrors left-right and front-back; the underside is flat, its rim like the top's (`MIRROR`). `unseen` is the share of
  the skin no pixel shows, and those faces are listed as assumed.

`sigma` is one standard deviation in mm from the fit's curvature, with neighbouring pixels counted as one reading over the
length their misses stay alike. It says how well the picture pins the form *if the family is right*; it says nothing of
a feature on the hidden side. Measured with no known lens or view: a
rounded block 84 x 56 x 24 within 0.1 mm, round pendants within 0.7 mm of a 12 mm height. On makers' real boxes, which are not quite in the
family (`loadpath.evals.oneshot`, 2026-12-31): width within 2 to 6%, height 13% low to 32% high and up to four times further off than
`sigma` says, because a taller body on a fuller lower rim draws nearly the same outline. Give `height`, and `width`, when they are known.

Checked against renders of known bodies from `fastrender`, whose light (sky, soft key, highlight, shadows) is not the one
fitted here: tests/test_oneview.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np

__all__ = ["Slab", "PictureFit", "fit_picture"]

RIMS = ("topx", "topy", "footx", "footy")
FORM = ("b", "h", "corner", "top", "bottom", "draft", "crownx", "crowny", "bowx", "bowy", "taper", "planease", "rimease", "cornerx", "cornery", *RIMS)
CAMERA = ("az", "el", "roll", "cx", "cy", "size", "fov")
# No dished top or hollow side: the outline is read as a hull, which shows neither.
# start, lower, upper, prior sd (None: the picture alone decides). Lengths are in half lengths of the product; crown, bow and taper are shares
# of a half size that a smooth map adds, cornerx and cornery how much rounder the corners at +x and +y are than their mean
# (a speaker with a square back), topx to footy
# the doublings of a rim's width over its height on the +-x and the +-y sides (a chamfered foot, a watch's softer ends), and an ease of 0.26 is all but a circular arc. Priors are wide (a tenth of the size) and only hold what the picture leaves open.
RANGE = {"b": (.7, .05, 1., None), "h": (.5, .03, 4., None), "corner": (.6, .02, 1., .5), "top": (.6, .02, 2.5, .5), "bottom": (.6, .02, 2.5, .5),
         "draft": (0., -.3, .3, .1), "crownx": (0., 0., .5, .1), "crowny": (0., 0., .5, .1), "bowx": (0., 0., .3, .05),
         "bowy": (0., 0., .3, .05), "taper": (0., -.4, .4, .1),
         "planease": (.33, .26, .4, .05), "rimease": (.33, .04, .4, .15),
         "cornerx": (0., -.9, .9, .3), "cornery": (0., -.9, .9, .3), **{k: (0., -6., 1.5, .7) for k in RIMS},
         "az": (0., -np.inf, np.inf, None), "el": (.5, -.2, 1.5, None), "roll": (0., -.3, .3, .02), "cx": (0., -2, 2, None), "cy": (0., -2, 2, None),
         "size": (.8, .05, 5, None), "fov": (.4, .02, 1.4, .3)}


# A picture from above does not show the lower rim, and a taller body on a full round draws the outline of a shorter one on a sharp edge.
# So the underside is assumed to be the top's mirror, like the far side, to within this share; the outline can still overrule it.
MIRROR = 0.2
UNSEEN = 0.06                                                        # of the usual grey: twice what the light model is trusted to (`floor`)
ROUND = {"b": 1.0, "corner": 1.0, "bowx": 0.0, "bowy": 0.0, "taper": 0.0, "planease": 0.33, "cornerx": 0.0, "cornery": 0.0, **dict.fromkeys(RIMS, 0.0)}       # what a turned body has no say in


CHAMFER = 0.2                                                        # an ease below this is a chamfer with soft ends, not a near arc


def _blend(s=0.36):
    """Control points of a quarter blend as (along the first leg, along the second), distances from the sharp corner in
    units of its extent. Three points on each leg: no curvature at either end."""
    return np.array([[1, 0], [1 - s, 0], [1 - 2 * s, 0], [0, 1 - 2 * s], [0, 1 - s], [0, 1.0]])


def _bernstein(t):
    t = np.asarray(t, float)[:, None]
    i = np.arange(6)
    return np.array([comb(5, k) for k in i]) * t ** i * (1 - t) ** (5 - i)


class Slab:
    """The form, by its numbers `q` (FORM, in half lengths; `half` mm each)."""

    def __init__(self, q, half=1.0, turned=False):
        """`turned`: a body of revolution, its plan a true circle instead of four blends."""
        self.q = {"cornerx": 0.0, "cornery": 0.0, **dict.fromkeys(RIMS, 0.0), **(q if isinstance(q, dict) else dict(zip(FORM, map(float, q))))}
        self.half, self.turned = float(half), turned
        if turned:
            self.q.update(ROUND, crowny=self.q["crownx"])

    def _legs(self):
        """Extents of the four plan corners (+x+y, -x+y, -x-y, +x-y), heights of the top and bottom rims, and how wide a rim may be."""
        q = self.q
        room = min(1.0, q["b"])
        corner = np.full(4, q["corner"] * room)
        if not self.turned:                                       # two corners that meet leave no face between
            corner = np.clip(q["corner"] * (1 + q["cornerx"] * np.array([1, -1, -1, 1]) + q["cornery"] * np.array([1, 1, -1, -1])), 0.01, 0.985) * room
        lean = abs(q["draft"]) * q["h"]
        cap = max(0.97 * corner.min() - lean, 1e-3)               # a rim wider than the corner would fold it
        top, bottom = q["top"] * cap, q["bottom"] * cap
        k = min(1.0, 0.96 * q["h"] / (top + bottom))
        return corner, top * k, bottom * k, cap

    def profile(self):
        """Side profile as (inset on the +-x sides, height, inset on the +-y sides) Bezier pieces, bottom to top: rim, wall, rim."""
        q, B = self.q, _blend(self.q["rimease"])
        _, top, bottom, cap = self._legs()
        h, d = q["h"], q["draft"]                     # wall inset is d per unit height, outward at the bottom for d > 0
        lo, hi = np.empty((6, 3)), np.empty((6, 3))
        lo[:, 1], hi[:, 1] = B[:, 1] * bottom, h - B[:, 0] * top
        for k, foot, head in ((0, "footx", "topx"), (2, "footy", "topy")):
            lo[:, k] = B[:, 0] * min(bottom * 2 ** q[foot], cap) + d * lo[:, 1]
            hi[:, k] = d * hi[:, 1] + B[:, 1] * min(top * 2 ** q[head], cap)
        wall = lo[-1] + np.linspace(0, 1, 6)[:, None] * (hi[0] - lo[-1])
        if q["rimease"] > CHAMFER:
            return [lo, wall, hi]
        # a chamfer bends at each of its two edges: a face for each, met at its middle, where it is flattest
        half = np.array([np.r_[[comb(i, j) / 2 ** i for j in range(i + 1)], np.zeros(5 - i)] for i in range(6)])
        return [half @ lo, half[::-1, ::-1] @ lo, wall, half @ hi, half[::-1, ::-1] @ hi]

    def plan(self, ix, iy):
        """Plan outline inset by ix on the +-x sides and iy on the +-y ones, linear in both: eight Bezier pieces (corner, side, ...), (8, 6, 2), starting at the +x side's top end."""
        a, b, corner = 1.0, self.q["b"], self._legs()[0]
        B, out = _blend(self.q["planease"]), []
        A, C = a - ix, b - iy
        for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
            P = np.column_stack([sx * (A - (corner[k] - ix) * B[:, 1]), sy * (C - (corner[k] - iy) * B[:, 0])])
            out.append(P if k % 2 == 0 else P[::-1])
        pieces = []
        for k in range(4):
            pieces += [out[k], out[k][-1] + np.linspace(0, 1, 6)[:, None] * (out[(k + 1) % 4][0] - out[k][-1])]
        return np.array(pieces)

    def warp(self, X):
        """Taper, bowed sides and crown: smooth maps of the whole body."""
        q = self.q
        x, y, z = np.moveaxis(np.asarray(X, float), -1, 0)
        b, h = q["b"], q["h"]
        zz = z - z / h * (q["crownx"] * x ** 2 + q["crowny"] * (y / b) ** 2) * min(1, b)
        return np.stack([x * (1 - q["bowx"] * (y / b) ** 2), y * (1 - q["bowy"] * x ** 2 + q["taper"] * x), zz], -1) * self.half

    def grid(self, nu=7, nv=7):
        """(V, F): one closed mesh, rings of the plan up the profile and in over both caps."""
        tu, tv = np.linspace(0, 1, nu + 1)[:-1], np.linspace(0, 1, nv + 1)
        ez = np.vstack([_bernstein(tv)[(1 if i else 0):] @ P for i, P in enumerate(self.profile())])
        Bu = _bernstein(tu)
        R0, Rx, Ry = ((Bu @ self.plan(*i)).reshape(-1, 2) for i in ((0, 0), (1, 0), (0, 1)))       # linear in the insets
        rings = R0[None] + ez[:, 0, None, None] * (Rx - R0)[None] + ez[:, 2, None, None] * (Ry - R0)[None]
        z = ez[:, 1]
        if self.turned:
            a = 2 * np.pi * np.arange(8 * nu) / (8 * nu)
            rings = (1 - ez[:, 0])[:, None, None] * np.column_stack([np.cos(a), np.sin(a)])[None]
        fill = np.linspace(1, 0, nv + 1)[1:-1]
        rings = np.concatenate([rings[0] * fill[::-1, None, None], rings, rings[-1] * fill[:, None, None]])
        z = np.r_[np.full(len(fill), z[0]), z, np.full(len(fill), z[-1])]
        n = rings.shape[1]
        V = np.concatenate([rings, np.broadcast_to(z[:, None, None], (*rings.shape[:2], 1))], -1).reshape(-1, 3)
        V = np.vstack([V, [0, 0, z[0]], [0, 0, z[-1]]])
        i, j = np.meshgrid(np.arange(len(z) - 1), np.arange(n), indexing="ij")
        a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
        m, last, r = len(V) - 2, (len(z) - 1) * n, np.arange(n)
        F = np.vstack([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3),
                       np.column_stack([(r + 1) % n, r, np.full(n, m)]), np.column_stack([last + r, last + (r + 1) % n, np.full(n, m + 1)])])
        return self.warp(V), F

    def mesh(self, fine=24):
        import trimesh
        V, F = self.grid(fine, fine)
        return trimesh.Trimesh(V, F, process=False)


    def faired(self, ease=0.33):
        """The same form with blends whose curvature rises and falls once. Under an ease of 0.33 it has two humps (a near arc: 3 extrema on
        `classa`'s count), so those are drawn longer and pass through the same middle."""
        q, (corner, top, bottom, _) = dict(self.q), self._legs()
        mid = lambda s: (16 - 25 * s) / 32                                   # of the extent, from the sharp corner, at half way
        room = min(1.0, q["b"])
        p, r = max(q["planease"], ease), max(q["rimease"], ease) if q["rimease"] > CHAMFER else q["rimease"]
        longer = 1.0 if self.turned else mid(q["planease"]) / mid(p)
        top, bottom = (k * mid(q["rimease"]) / mid(r) for k in (top, bottom))
        cap = max(0.97 * min(corner.min() * longer, room) - abs(q["draft"]) * q["h"], 1e-3)
        q.update(planease=p, rimease=r, corner=min(q["corner"] * longer, 1.0), top=top / cap, bottom=bottom / cap)
        return Slab(q, self.half, self.turned)

    def faces(self):
        """Exact Bezier faces of the blends and walls, (24 or 40, 6, 6, 3) before the warps: `[k, i, j]` runs round the plan by i, up the
        profile by j."""
        out, P0, Px, Py = [], self.plan(0, 0), self.plan(1, 0), self.plan(0, 1)
        for prof in self.profile():
            for k in range(8):
                xy = P0[k][:, None] + prof[None, :, :1] * (Px[k] - P0[k])[:, None] + prof[None, :, 2:] * (Py[k] - P0[k])[:, None]
                out.append(np.concatenate([xy, np.broadcast_to(prof[None, :, 1:2], (6, 6, 1))], -1))
        return np.array(out)

    def warped(self):
        return any(abs(self.q[k]) > 0 for k in ("crownx", "crowny", "bowx", "bowy", "taper"))

    def solid(self):
        """The closed OpenCascade solid: 24 faces round the body (40 with chamfers) and one over each end. Plain bodies are exact; a warped one is laid
        through the warped points on a finer net, shared along every edge."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
        from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
        from OCP.ShapeFix import ShapeFix_Face
        from scipy.interpolate import make_interp_spline

        from .surfacing import Curve, Surface, sew_solid

        if self.turned:
            return self._turned_solid()
        nets, caps = self.faces(), []
        spans = 4 if self.warped() else 1
        kv = np.r_[[0.] * 5, np.linspace(0, 1, spans + 1), [1.] * 5]
        at = np.array([kv[i + 1:i + 6].mean() for i in range(len(kv) - 6)])

        def through(X):
            """Quintic poles through X on `at` in each direction."""
            for ax in range(X.ndim - 1):
                X = np.moveaxis(make_interp_spline(at, np.moveaxis(X, ax, 0), k=5, t=kv).c, 0, ax)
            return X

        if self.warped():
            B = _bernstein(at)
            nets = np.array([through(self.warp(np.einsum("ai,bj,ijk->abk", B, B, P))) for P in nets])
        else:
            nets = nets * self.half
        faces = [Surface(P, 5, 5, uknots=kv, vknots=kv) for P in nets]
        for ring, j, z in ((range(8), 0, 0.0), (range(len(nets) - 8, len(nets)), -1, self.q["h"])):
            wire = BRepBuilderAPI_MakeWire()
            for k in ring:
                wire.Add(Curve(nets[k][:, j], 5, knots=kv).edge())
            if self.warped() and j:
                e, _, ey = self.profile()[-1][-1]
                x, y = np.meshgrid((1 - e) * (2 * at - 1) * 1.02, (self.q["b"] - ey) * (2 * at - 1) * 1.02, indexing="ij")
                top = Surface(through(self.warp(np.stack([x, y, np.full_like(x, z)], -1))), 5, 5, uknots=kv, vknots=kv)
                f = BRepBuilderAPI_MakeFace(top.geom, wire.Wire(), True).Face()
                fix = ShapeFix_Face(f)
                fix.Perform()
                f = fix.Face()
            else:
                f = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, z * self.half), gp_Dir(0, 0, 1)), wire.Wire(), True).Face()
            caps.append(f)
        return sew_solid(faces + caps)


    def _turned_solid(self):
        """The profile, crown included, turned about z: exact circles round the body, one face a rim, wall and cap."""
        from scipy.interpolate import make_interp_spline

        from .surfacing import Curve, revolve, sew_solid

        q = self.q
        rises = [np.column_stack([1 - P[:, 0], P[:, 1]]) for P in self.profile()]
        r1, r0 = rises[-1][-1, 0], rises[0][0, 0]
        line = np.linspace(0, 1, 6)
        rises = [np.column_stack([line * r0, 0 * line]), *rises, np.column_stack([r1 * (1 - line), q["h"] + 0 * line])]
        spans = 4 if q["crownx"] else 1
        kv = np.r_[[0.] * 5, np.linspace(0, 1, spans + 1), [1.] * 5]
        at = np.array([kv[i + 1:i + 6].mean() for i in range(len(kv) - 6)])
        faces = []
        for P in rises:
            X = _bernstein(at) @ P
            X = self.warp(np.column_stack([X[:, 0], 0 * X[:, 0], X[:, 1]]))
            # the profile is a graph over the radius, so x^2 in the crown is the radius squared all round
            faces.append(revolve(Curve(make_interp_spline(at, X, k=5, t=kv).c, 5, knots=kv)))
        return sew_solid(faces)


def _normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        np.add.at(out, F[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-300)[:, None]


def _camera(c, height, half=1.0):
    """Eye and axes (right, up, back) of a camera round the body's middle. `size` is the share of the half frame that a half
    length at the middle spans, so distance is not mixed up with the lens."""
    az, el = c["az"], c["el"]
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    r = np.array([-np.sin(az), np.cos(az), 0.0])
    u = np.cross(d, r)
    r, u = np.cos(c["roll"]) * r + np.sin(c["roll"]) * u, np.cos(c["roll"]) * u - np.sin(c["roll"]) * r
    t = np.tan(c["fov"] / 2)                                   # half the frame's longer side at unit distance
    dist = 1.0 / (c["size"] * t)
    return (np.array([0, 0, height / 2]) + dist * d) * half, r, u, d, t


@dataclass
class PictureFit:
    slab: Slab
    camera: dict                      # the numbers of CAMERA
    size_px: tuple                    # width, height
    outline_px: np.ndarray            # signed miss at the picture's outline
    shade_miss: float
    sigma: dict
    cov: np.ndarray = field(repr=False)
    x: np.ndarray = field(repr=False)
    starts: list = field(repr=False, default_factory=list)
    scale: dict = field(default_factory=dict)
    scene: object = field(repr=False, default=None)

    def view(self):
        """The camera as `raster.Camera` keywords, in mm: score any part through it."""
        _, eye, r, u, f, t = self.scene.frame(self.x)
        eye = eye * self.slab.half
        return {"position": eye.tolist(), "look_at": (eye + f * np.linalg.norm(eye)).tolist(), "up": u.tolist(),
                "fov": float(np.degrees(2 * np.arctan(t))), "width": self.size_px[0], "height": self.size_px[1]}

    def on_skin(self, uv):
        """Skin points and normals under pixels, mm."""
        ok, P, n = self.scene.hit(self.scene.frame(self.x), np.asarray(uv, float), 24)
        if not ok.all():
            raise ValueError(f"{(~ok).sum()} of {len(ok)} marked points are off the product")
        return P * self.slab.half, n

    def face(self, corners, name):
        """Turn the body's frame about z so that the marked face is the one called `name` ("+x"). A block looks the same from behind and
        a round body from anywhere, so the picture cannot say which side is the front: only this can."""
        if name[1] == "z":
            return
        _, n = self.on_skin(np.asarray(corners, float).mean(0)[None])
        off = np.arctan2(n[0, 1], n[0, 0]) - {"+x": 0, "+y": .5, "-x": 1, "-y": 1.5}[name] * np.pi
        if not self.slab.turned:
            if abs(np.sin(off)) > 0.71:
                raise ValueError(f"the mark is on the {'long' if name[1] == 'x' else 'short'} side of the product, not on {name}")
            off = np.pi * (np.cos(off) < 0)
            if off:
                self.x[[FORM.index(k) for k in ("taper", "cornerx", "cornery")]] *= -1
                self.slab = Slab(self.x[:len(FORM)], self.slab.half, self.slab.turned)
        self.x[len(FORM) + CAMERA.index("az")] -= off
        self.camera["az"] = float(self.x[len(FORM) + CAMERA.index("az")])

    def patch(self, corners, square=20.0):
        """A marked outline on one face as a rectangle in mm: {"face": "-y", "centre", "size", "sigma"}. The face is the body axis its
        normal is within `square` degrees of; `size` is along the other two axes, in x, y, z order. The face is read inside the mark, and
        the corners are laid on its plane: the corners of a round window's box, or of one that fills its face, hang over the edge."""
        uv = np.asarray(corners, float)
        c = uv.mean(0)
        P, n = self.on_skin(c + np.vstack([[0, 0], 0.5 * (uv - c)]))
        m = n.mean(0) / np.linalg.norm(n.mean(0))
        ax = int(np.argmax(np.abs(m)))
        if np.degrees(np.arccos(min(1, abs(m[ax])))) > square:
            raise ValueError(f"the mark lies on a slanted part of the skin (normal {np.round(m, 2).tolist()}): mark a face")
        flat = [k for k in range(3) if k != ax]
        _, eye, r, u, f, t = self.scene.frame(self.x)
        D = f + ((uv[:, :1] - self.scene.W / 2) * r - (uv[:, 1:] - self.scene.H / 2) * u) / self.scene.half * t
        eye = eye * self.slab.half
        P = eye + D * ((P[0, ax] - eye[ax]) / D[:, ax])[:, None]
        # opposite sides averaged, so a hand-placed corner counts a quarter. Their lengths, not their spans along the axes: a round body
        # is read at any turn about its axis, and a window's box turned by 29 degrees read 12% small
        a, b = (P[1] - P[0] + P[2] - P[3]) / 2, (P[2] - P[1] + P[3] - P[0]) / 2
        if abs(a[flat[0]]) * np.linalg.norm(b) < abs(b[flat[0]]) * np.linalg.norm(a):
            a, b = b, a
        size = [float(np.linalg.norm(a)), float(np.linalg.norm(b))]
        eye = np.array(self.view()["position"])
        pixel = float(np.linalg.norm(P.mean(0) - eye) * np.tan(np.radians(self.view()["fov"] / 2)) / self.scene.half)
        return {"face": "+-"[int(m[ax] < 0)] + "xyz"[ax], "centre": P.mean(0).tolist(), "size": size, "sigma": 2 * pixel / max(abs(m @ (P.mean(0) - eye)) / np.linalg.norm(P.mean(0) - eye), .1)}

    def skin(self, fine=9):
        """Skin points with what the picture knows of each: (V, F, seen, sd mm)."""
        from embreex import mesh_construction as mc
        from embreex import rtcore_scene as rs

        V, F = self.slab.grid(fine, fine)
        N, n = _normals(V, F), len(FORM)
        J = np.zeros((len(V), n))
        for k in range(n):                                       # only what moves the skin along its normal can be seen as a miss
            e = 1e-3 * (1 if self.x[k] < RANGE[FORM[k]][2] - 1e-3 else -1)
            q = self.x[:n].copy()
            q[k] += e
            J[:, k] = ((Slab(q, self.slab.half, self.slab.turned).grid(fine, fine)[0] - V) * N).sum(1) / e
        sd = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, self.cov[:n, :n], J), 0))
        eye = np.array(self.view()["position"])
        sc = rs.EmbreeScene()
        mc.TriangleMesh(sc, V.astype(np.float32), F.astype(np.int32))
        D = eye - V
        facing = (D * N).sum(1) > 0
        clear = sc.run((V + N * 1e-3 * self.slab.half).astype(np.float32), D.astype(np.float32), query="OCCLUDED") < 0
        return V, F, facing & clear, sd

    def report(self):
        import trimesh
        V, F, seen, sd = self.skin()
        area = trimesh.triangles.area(V[F])
        fs, fd = seen[F].mean(1) > 0.5, sd[F].mean(1)

        def p95(m):
            o = np.argsort(fd[m])
            return float(fd[m][o][np.searchsorted(np.cumsum(area[m][o]), .95 * area[m].sum())]) if m.any() else None

        px = np.abs(self.outline_px)
        return {"sizeMm": np.ptp(V, axis=0).tolist(), "scale": self.scale, "seenShare": float(area[fs].sum() / area.sum()),
                "sigmaMm": {"seen95": p95(fs), "hidden95": p95(~fs)},
                "outlinePx": {"median": float(np.median(px)), "p95": float(np.percentile(px, 95)), "max": float(px.max())}, "shadeMiss": self.shade_miss,
                "kind": "turned" if self.slab.turned else "block",
                "form": {k: [self.slab.q[k], float(self.sigma[k])] for k in FORM},
                "camera": self.view(), "assumed": ["the far side mirrors the near one, left-right and front-back",
                                                   "a flat underside whose rim is like the top's", "one rounded block: no part of the outline outside the family"]}

    def write_step(self, path):
        from .surfacing import write_step
        return write_step(self.slab.faired().solid(), path)


def _shift(c, r, u, d, t):
    """Off-centre bodies turn the camera, they do not shear the picture: aim the axis so the body's middle lands at cx, cy."""
    f = -d - c["cx"] * t * r - c["cy"] * t * u                  # aim
    f = f / np.linalg.norm(f)
    r2 = np.cross(f, u)
    r2 /= np.linalg.norm(r2)
    return r2, np.cross(r2, f), f


class _Scene:
    """The picture, sampled, and the misses of a candidate against it."""

    def __init__(self, rgb, mask, n_outline=360, n_shade=2500, skip=None, seed=0):
        from scipy import ndimage as ndi
        from skimage.measure import find_contours

        self.turned = False
        self.known = {}                                              # numbers of the form somebody gave
        self.H, self.W = mask.shape
        self.half = max(self.W, self.H) / 2
        P = max(find_contours(np.pad(mask, 1).astype(float), 0.5), key=len)[:, ::-1] - 1 + 0.5       # pixel edges, not centres
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        at = np.linspace(0, s[-1], n_outline, endpoint=False)
        self.outline = np.column_stack([np.interp(at, s, P[:, k]) for k in range(2)])
        self.round = s[-1]
        inner = ndi.binary_erosion(mask, iterations=max(2, int(self.half // 200)))
        if skip is not None:
            inner &= ~skip
        grey = ndi.gaussian_filter(np.asarray(rgb, float).mean(-1) / 255, max(1.0, self.half / 400))
        # Where the picture steps, the material or the face may change: each unbroken patch may have its own colour (`tell_apart`).
        # Patches too small to hold a reading of their own (slots, lettering) say nothing about the body.
        from skimage.feature import canny
        steps = ndi.binary_dilation(canny(grey, sigma=max(1.0, self.half / 300), mask=inner), iterations=max(1, int(self.half // 300)))
        patch, n = ndi.label(inner & ~steps)
        size = np.bincount(patch.ravel(), minlength=n + 1)
        big = size >= np.pi * (self.half / 25) ** 2
        big[0] = False
        if big.any():
            inner &= big[patch]
        ij = np.argwhere(inner)
        ij = ij[np.random.default_rng(seed).permutation(len(ij))[:n_shade]]
        self.at, self.grey = ij[:, ::-1] + 0.5, grey[ij[:, 0], ij[:, 1]]
        self.level = float(np.median(self.grey))
        self.patch = np.unique(patch[ij[:, 0], ij[:, 1]], return_inverse=True)[1]
        self.colour = np.ones(self.patch.max() + 1)                  # how bright each patch's material is beside the main one
        self.area = len(ij)

    def frame(self, x):
        q, c = dict(zip(FORM, x[:len(FORM)])), dict(zip(CAMERA, x[len(FORM):]))
        eye, r, u, d, t = _camera(c, q["h"])
        r, u, f = _shift(c, r, u, d, t)
        return Slab(q, turned=self.turned), eye, r, u, f, t

    def project(self, V, fr):
        _, eye, r, u, f, t = fr
        D = V - eye
        z = D @ f
        return np.column_stack([self.W / 2 + self.half * (D @ r) / (z * t), self.H / 2 - self.half * (D @ u) / (z * t)])

    def outline_miss(self, x, fine=5, fr=None):
        """Signed px from the picture's outline to the form's, + where the form is too big. The family is convex to
        within its small bows, so its outline is the hull of its points."""
        fr = fr or self.frame(x)
        V, _ = fr[0].grid(fine, fine)
        from scipy.spatial import ConvexHull
        P = self.project(V, fr)
        if not np.isfinite(P).all():
            return np.full(len(self.outline), 1e3)
        h = P[ConvexHull(P).vertices]
        a, b = h, np.roll(h, -1, 0)
        e = b - a
        L2 = np.maximum((e ** 2).sum(1), 1e-12)
        w = self.outline[:, None] - a[None]
        s = np.clip((w * e).sum(-1) / L2, 0, 1)
        dist = np.linalg.norm(w - s[..., None] * e, axis=-1).min(1)
        inside = (e[None, :, 0] * w[..., 1] - e[None, :, 1] * w[..., 0] > 0).all(1)
        return np.where(inside, dist, -dist)

    def hit(self, fr, uv, fine=9):
        """Where the rays through pixels `uv` meet the form: (hit, points, normals)."""
        from embreex import mesh_construction as mc
        from embreex import rtcore_scene as rs

        slab, eye, r, u, f, t = fr
        V, F = slab.grid(fine, fine)
        N = _normals(V, F)
        sc = rs.EmbreeScene()
        mc.TriangleMesh(sc, V.astype(np.float32), F.astype(np.int32))
        D = f + (uv[:, :1] - self.W / 2) / self.half * t * r - (uv[:, 1:] - self.H / 2) / self.half * t * u
        o = sc.run(np.ascontiguousarray(np.broadcast_to(eye, D.shape), dtype=np.float32), D.astype(np.float32), output=1)
        ok, tri = o["primID"] >= 0, F[np.maximum(o["primID"], 0)]
        U, W = o["u"][:, None].astype(float), o["v"][:, None].astype(float)
        n = (1 - U - W) * N[tri[:, 0]] + U * N[tri[:, 1]] + W * N[tri[:, 2]]
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        return ok, eye + D * o["tfar"][:, None], n

    def _light(self, x, fr=None):
        """(which samples count, light on each for a unit colour, spread of what is left), the light by a robust fit."""
        ok, _, n = self.hit(fr or self.frame(x), self.at)
        a, b, c = n.T
        ok = ok & (c > -0.1)
        if ok.sum() < 50:
            return ok, None, None
        A = np.column_stack([np.ones(len(n)), a, b, c, a * b, b * c, a * c, a * a - b * b, 3 * c * c - 1])
        k = self.colour[self.patch]
        w = ok.astype(float)
        for _ in range(4):                                           # gloss and shadow are outliers
            B = A * (k * w)[:, None]
            co = np.linalg.lstsq(B.T @ B, B.T @ (self.grey * w), rcond=1e-10)[0]
            r = self.grey - k * (A @ co)
            s = 1.4826 * np.median(np.abs(r[ok])) + 1e-4
            w = np.where(ok, 1 / np.sqrt(1 + (r / (2 * s)) ** 2), 0)
        return ok, A @ co, s

    def shade_miss(self, x, fr=None):
        """Grey left over once the best distant light is taken out, for every sampled pixel. One the body misses, or turns to the ground,
        is unexplained and is charged for (`UNSEEN`): at no cost, a wrong body wins by leaning its sides out of the evidence."""
        ok, lit, _ = self._light(x, fr)
        return np.full(len(ok), 0.5) if lit is None else np.where(ok, self.grey - self.colour[self.patch] * lit, UNSEEN * self.level)

    def tell_apart(self, x):
        """Give a patch its own colour where the light on the rest of the body leaves it off by more than three spreads: a lens, a button, a label."""
        self.colour[:] = 1
        main = np.bincount(self.patch).argmax()
        for _ in range(3):
            ok, lit, s = self._light(x)
            if lit is None:
                return
            for p in range(len(self.colour)):
                at = ok & (self.patch == p) & (lit > 0.02)
                if p != main and at.sum() > 5:
                    level = float(np.median(self.grey[at] / lit[at]))
                    off = np.median(self.grey[at] - lit[at])
                    self.colour[p] = level if abs(off) > 3 * s and level > 0 else 1.0


def product_mask(rgb, mask=None):
    """The product without its cast shadow. A shadow on a plain ground fades and an edge of the product steps, so the border
    is laid where the picture steps most between what is surely ground and what is surely product (a watershed on the
    gradient, summed over the colours)."""
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed
    from .viewlines import segment_image

    a = np.asarray(rgb)
    loose = segment_image(a) if mask is None else np.asarray(mask, bool)
    if a.shape[-1] == 4 and a[..., 3].min() < 128:
        return loose                                             # cut out already
    f = a[..., :3].astype(float)
    px = max(1.0, max(loose.shape) / 1600)
    g = sum(ndi.gaussian_gradient_magnitude(f[..., k], px) for k in range(3))
    deep = ndi.distance_transform_edt(loose)
    seeds = np.zeros(loose.shape, int)
    seeds[deep > 0.35 * deep.max()] = 2
    seeds[~ndi.binary_dilation(loose, iterations=int(2 * px))] = 1
    out = watershed(np.log1p(g), seeds) == 2
    lab, n = ndi.label(ndi.binary_opening(out, iterations=max(1, int(px))))
    if n > 1:
        out = lab == 1 + np.argmax(ndi.sum_labels(out, lab, np.arange(1, n + 1)))
    return ndi.binary_fill_holes(out)


def _priors():
    v = [RANGE[k] for k in FORM + CAMERA]
    return (np.array([a[0] for a in v]), np.array([a[1] for a in v], float), np.array([a[2] for a in v], float),
            np.array([0.0 if a[3] is None else 1 / a[3] for a in v]))


def _solve(scene, x0, sil, shade, hold=None, nfev=40, fine=5):
    """Least squares over the outline (px / sil) and the shading (grey / shade; None leaves it out)."""
    from scipy.optimize import least_squares

    mid, lo, hi, w = _priors()
    top, bottom = FORM.index("top"), FORM.index("bottom")
    free = np.ones(len(mid), bool)
    for k in tuple(hold or ()) + ((*ROUND, "crowny", "az") if scene.turned else ()):
        free[(FORM + CAMERA).index(k)] = False
    if scene.known:
        x0 = x0.copy()
        for k, v in scene.known.items():
            x0[(FORM + CAMERA).index(k)], free[(FORM + CAMERA).index(k)] = v, False

    def full(p):
        x = x0.copy()
        x[free] = p
        return x

    def soft(e):
        """Pseudo-Huber beyond 2 sigma: a button that stands out of the outline or a dark label does not pull the body to it."""
        return 2 * np.sign(e) * np.sqrt(np.sqrt(1 + (e / 2) ** 2) - 1) * np.sqrt(2)

    def miss(p):
        x = full(p)
        fr = scene.frame(x)
        out = [soft(scene.outline_miss(x, fine, fr) / sil[0]) * sil[1], (w * (x - mid))[free]]
        if free[top] or free[bottom]:
            out.append([(x[bottom] - x[top]) / MIRROR])
        if shade:
            out.append(soft(scene.shade_miss(x, fr) / shade[0]) * shade[1])
        return np.concatenate(out)

    p0 = np.clip(x0[free], np.where(np.isfinite(lo), lo + 1e-4, lo)[free], np.where(np.isfinite(hi), hi - 1e-4, hi)[free])
    got = least_squares(miss, p0, bounds=(lo[free], hi[free]), x_scale=np.where(np.isin(FORM + CAMERA, ("fov", "size", "b", "h")), .3, .1)[free],
                        diff_step=1e-4, max_nfev=nfev)
    return full(got.x), got, free


def _alike(r, order=None):
    """How many neighbours a miss is shared with: the sum of its correlation along the outline, up to its first zero."""
    r = r - r.mean()
    F = np.fft.rfft(r)
    c = np.fft.irfft(np.abs(F) ** 2, len(r))
    c /= max(c[0], 1e-300)
    stop = np.argmax(c <= 0) if (c <= 0).any() else len(c) // 2
    return float(1 + 2 * c[1:stop].sum())


def _patches(r, at):
    """The same over an area: how many readings each shading miss is shared with, by its correlation with distance up to the first zero."""
    r = r - r.mean()
    ring = np.sqrt(np.ptp(at[:, 0]) * np.ptp(at[:, 1])) / 40
    k = (np.linalg.norm(at[:, None] - at[None], axis=-1) / ring).astype(int)
    pairs = np.bincount(k.ravel())
    c = np.bincount(k.ravel(), (r[:, None] * r[None]).ravel()) / np.maximum(pairs, 1)
    stop = np.argmax(c <= 0) if (c <= 0).any() else len(c)
    return float(max(1.0, (c[:stop] * pairs[:stop]).sum() / (len(r) * max((r ** 2).mean(), 1e-300))))


def fit_picture(image, scale=None, mask=None, skip=None, view=None, form=None, log=None, flat=False):
    """Fit a Slab, a camera and a light to one picture (path or array).

    `scale`: {"size": mm} the product's longest horizontal length, with "width" and "height" when those are known too (worth
    giving: a picture from above holds the height worst, see the module's note), or {"mark": [[u, v], [u, v]], "length": mm}, two
    points on one face and the true distance between them. Without it the form has its proportions only.
    `mask`: where the product is, when the background is not plain. `skip`: pixels to leave out of the shading (labels, screens, ports).
    `view`: (elevation, azimuth) in degrees when somebody knows it; it saves the search over directions.
    `form`: "block" or "turned" (a body of revolution); both are tried otherwise. `flat`: the top is known to be flat (a glass is let into it)."""
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        from PIL import Image
        image = np.asarray(Image.open(image).convert("RGBA"))
    rgb = np.asarray(image)
    mask = product_mask(rgb) if mask is None else np.asarray(mask, bool)
    if not mask.any() or mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise ValueError("the product must lie wholly inside the picture, on a plain background (or give `mask`)")
    coarse = _Scene(rgb[..., :3], mask, 90, 400, skip)
    scene = _Scene(rgb[..., :3], mask, 360, 2500, skip)
    if scale and "size" in scale:
        coarse.known = scene.known = {k: n * float(scale[name]) / float(scale["size"]) for k, name, n in (("b", "width", 1), ("h", "height", 2)) if scale.get(name)}
        if scale.get("width"):
            coarse.known["taper"] = 0.0                              # a taper would make the wide end wider than the width that was given
    if flat:
        for sc in (coarse, scene):
            sc.known = {**(sc.known or {}), "crownx": 0.0, "crowny": 0.0}
    mid, *_ = _priors()
    c = (np.argwhere(mask).min(0) + np.argwhere(mask).max(0))[::-1] / 2
    mid[len(FORM) + 3:len(FORM) + 5] = (c - [scene.W / 2, scene.H / 2]) / scene.half * [1, -1]
    unit = scene.half / 200                                          # a rough px while searching

    def search(turned):
        """The best body of one kind: (x, cost, starts)."""
        coarse.turned = scene.turned = turned
        around = [0] if turned else range(-75, 90, 30)
        views = [(np.radians(0 if turned else view[1]), np.radians(view[0]))] if view else [(np.radians(a), e) for a in around for e in (.3, .8)]
        tried = []
        for az, el in views:
            x = mid.copy()
            x[len(FORM)], x[len(FORM) + 1] = az, el
            x, got, _ = _solve(coarse, x, (2 * unit, 1), None, ("crownx", "crowny", "bowx", "bowy", "taper", "draft", "roll", "planease", "rimease", "cornerx", "cornery", *RIMS), 25, 4)
            coarse.tell_apart(x)
            x, got, _ = _solve(coarse, x, (2 * unit, 1), (0.02, .3), ("bowx", "bowy", "taper", "planease", "rimease", "cornerx", "cornery", *RIMS), 15, 4)
            tried.append((float(got.cost), x))
            log and log(f"start {'turned ' * turned}az {np.degrees(az):.0f} el {np.degrees(el):.0f}: cost {got.cost:.1f}")
        tried.sort(key=lambda t: t[0])
        ends = []
        for _, x in tried[:3]:
            scene.tell_apart(x)
            ends.append(_solve(scene, x, (unit, 1), (0.01, .2), (), 25, 6)[:2])
        x, got = min(ends, key=lambda e: e[1].cost)
        # a long soft rim and a short round one draw nearly the same outline from different heights, with a ridge between them:
        # each is tried, and the better kept
        for share in (0.3, 0.7):
            y = x.copy()
            for k, v in dict(top=share, bottom=share, rimease=0.29, draft=0, crownx=0, crowny=0).items():
                y[FORM.index(k)] = v
            y, _, _ = _solve(scene, y, (unit, 1), (0.01, .2), ("top", "bottom", "rimease", "draft", "crownx", "crowny"), 15, 6)
            y, new, _ = _solve(scene, y, (unit, 1), (0.01, .2), (), 25, 6)
            if new.cost < got.cost:
                x, got = y, new
        scene.tell_apart(x)
        return x, float(got.cost), tried

    kinds = {k: search(k) for k in (False, True)} if form is None else {form == "turned": search(form == "turned")}
    # nine numbers hold a distant light to about 3% at worst over lights (Ramamoorthi and Hanrahan 2001), so no pixel is trusted beyond that
    floor = 0.03 * float(np.median(scene.grey))

    def weights(x):
        """How much outline and shading miss, and how many readings each holds: ((px, weight), (grey, weight))."""
        o, s = scene.outline_miss(x, 9), scene.shade_miss(x)
        ok = np.flatnonzero(scene._light(x)[0])[:1200]
        n = len(ok) / _patches(np.clip(s[ok], *(np.array([-3, 3]) * 1.4826 * np.median(np.abs(s[ok])))), scene.at[ok]) if len(ok) > 50 else 1.0
        w = np.sqrt(max(n, 1.0) / len(s))                            # the misses of all samples together weigh as many readings as differ
        return (max(1.4826 * np.median(np.abs(o)), 0.3), _alike(o) ** -.5), (max(1.4826 * np.median(np.abs(s)), floor), w)

    turned = next(iter(kinds))
    if len(kinds) == 2:
        # two stories, one picture: both are read with the block's own noise, and the circle, which has fewer numbers, wins unless the block
        # explains more than its extra numbers would by chance (Schwarz's criterion on the readings that are independent)
        scene.turned = False
        w = weights(kinds[False][0])
        cost = {}
        for k, (x, *_) in kinds.items():
            scene.turned = k
            scene.tell_apart(x)
            # by the outline alone: grooves and seams throw shade that neither draws, and an ellipse is hard to come by without a circle
            y = _solve(scene, x, *w, (), 15, 7)[0]
            miss = scene.outline_miss(y, 9) / w[0][0]
            cost[k] = float(w[0][1] ** 2 * (4 * (np.sqrt(1 + (miss / 2) ** 2) - 1)).sum())
        readings = len(scene.outline) * w[0][1] ** 2
        y = kinds[False][0]
        near = y[FORM.index("b")] > 0.97 and y[FORM.index("corner")] > 0.9       # the block came out a circle to within the sampling: it is one
        turned = near or cost[True] <= cost[False] + 0.5 * (len(ROUND) + 2) * np.log(readings)
        log and log(f"block {cost[False]:.1f}, turned {cost[True]:.1f}, {readings:.0f} readings: {'turned' if turned else 'block'}")
    coarse.turned = scene.turned = turned
    x, _, tried = kinds[turned]
    scene.tell_apart(x)
    # weigh both by how much they miss and by how many readings they are, then once more
    for _ in range(2):
        w = weights(x)
        x, got, free = _solve(scene, x, *w, (), 25, 7)
    # a crown, bow, taper or draft the picture cannot tell from none is none: a flat face stays a plane
    sd = np.zeros(len(x))
    sd[free] = np.sqrt(np.diag(np.linalg.pinv(got.jac.T @ got.jac)))
    extra = ("draft", "crownx", "crowny", "bowx", "bowy", "taper", "cornerx", "cornery", *RIMS)
    none = [k for k in extra if free[(FORM + CAMERA).index(k)] and abs(x[FORM.index(k)]) < max(3 * sd[FORM.index(k)], 0.004)]
    if none:
        x = x.copy()
        x[[FORM.index(k) for k in none]] = 0
        x, got, free = _solve(scene, x, *w, none, 25, 7)
    o, s = scene.outline_miss(x, 12), scene.shade_miss(x)
    jac = np.zeros((got.jac.shape[0] + len(x), len(x)))
    jac[:len(got.jac), free] = got.jac
    for k in none:                                               # still as unsure as it was
        jac[len(got.jac) + FORM.index(k), FORM.index(k)] = 1 / sd[FORM.index(k)]
    got.jac = jac
    # what the family cannot draw is not noise: the scatter over the noise scales every sigma (Birge's ratio)
    C = np.linalg.pinv(got.jac.T @ got.jac) * max(1.0, float(np.mean((o / w[0][0]) ** 2)))
    q, cam = dict(zip(FORM, x[:len(FORM)])), dict(zip(CAMERA, x[len(FORM):]))
    fit = PictureFit(Slab(q, turned=turned), {k: float(v) for k, v in cam.items()}, (scene.W, scene.H), o, float(np.sqrt(np.mean(np.minimum(np.abs(s), .1) ** 2))),
                     dict(zip(FORM + CAMERA, np.sqrt(np.clip(np.diag(C), 0, None)))), C, x, tried)
    fit.scene = scene
    if scale:
        fit.scale = dict(scale)
        if "size" in scale:
            fit.slab.half = float(scale["size"]) / np.ptp(fit.slab.grid(12, 12)[0][:, 0])
        else:
            P, _ = fit.on_skin(scale["mark"])
            seen = float(np.linalg.norm(P[1] - P[0]))
            fit.slab.half = float(scale["length"]) / seen
            fit.scale["sigmaShare"] = float(np.sqrt(2) / np.linalg.norm(np.subtract(*np.asarray(scale["mark"], float))))
    return fit
