"""
Is the fastening a product says it has really there?

`held: "screw"` in a product file (docs/INTERIOR.md) is a claim. This reads the
meshes for the screw it speaks of and answers from them:

    from loadpath.fastened import fastenings
    fastenings(reading)          # {id: {"by", "verdict", "why", ...}}, one per part or component with `held`

**Screws.** A screw is a line along which something can be driven home: a hole
it passes in the first part, room for it in any part between, a hole its thread
bites in the last, a face under its head, thread enough, and room past its tip.
Where the product file gives `screws` the line is taken from there; where it
does not, every round hole of the held part is tried with the holes of every
other body that meet it, for each metric size from M1 to M10, driven either
way; a larger or an inch one (`size`: "M12", "#4-40", "1/4-20") has to be said, and an inch one its length too. A part whose holes make no such line is not screwed, whatever it says.
Holes are read by boardscrews.round_holes along x, y, z and the directions the
part's own faces curve about; depths and faces from columns 0.05 mm apart
(interior.Columns) round the screw's own line.

What is asked, and where each limit comes from (SOURCES):

- *It passes.* Each hole before the thread takes the screw as drawn, as far out
  of line as drawn, or it fails. If it does, but not at the size its process
  leaves it (fits.HOLES) with the scatter in size and place on top (root sum
  square), it warns with the share that binds: such a hole can be drilled out.
- *It bites.* The hole is under the thread's outside: 0.9 of it or less, as
  made; up to 1.0 warns; over that nothing holds. In a bought part a hole of
  about the nominal size, closed at one end or deeper than a bare board, is a
  soldered nut, which component models draw so (boardscrews.py); a bare
  board's own hole of that size could be either, and is not decided.
- *A loose nut* lies in a pocket of the last part, where the screw's hole lets it pass: the nut of its size (ISO 4032, or the
  file's own `nut`: {"flats", "height"}) goes in from behind or from a side, lies against a face toward the head, has its height, and
  cannot turn, because the pocket is narrower than the nut is over its corners. As drawn, the least nut has to fit; as the process leaves the
  pocket, the largest, or it warns. A nut is looked for where the file says one (`nut`, `into`: "nut"), draws one, or where a pocket
  fits one. Said, with no wall round it, it is not decided: a spanner may hold it.
- *Enough thread.* 2 d in plastic, 0.8 d in metal; less warns; under 1 d and
  0.5 d it fails (the lower pair a choice: half of what is advised, and a thin
  nut). A loose nut's whole height is enough.
- *It ends.* The tip stops short of the hole's end by more than the length
  tolerance of the screw and of the two parts, root sum square; less warns,
  none fails. Where no length is given, the longest stock length that does so
  is named and read.
- *The head lands.* At least half of the ring under the head is there.
  A countersunk head (`headShape`, or where a cone leaves a flat one under half its face) is its own cone let down into the part's:
  half of it lies within 0.1 mm, or it fails; it must not reach into the next part first; standing proud by more than a face is out
  warns. Its length runs from its flat end. A flat head on a cone bears on an edge, and fails.
- *It can be driven* (`driver_room`): the head's own circle, from its seat
  straight out of the product, touches nothing that is there when it is
  driven. A bit is no wider than the head of its screw, so this is its room too.

- *It holds the edges down* (`edges`, for a made part): a pull of 90 N (`held.pull` for another) on the edge farthest from what holds it
  tips the part about the far side of what it lies on, against the screws by their distance from there, or bends it past its strength over the line it
  hinges on. Less than that fails where the screws all stand in one line and nothing else stands over the part; with three or more holds not in a
  line it is a weak corner, and warns. Pulled straight off, the threads and the rings under the heads have to hold it in their own material
  (0.6 of its strength on half of pi d by the length engaged): a diameter of thread is enough in nylon and not in a soft rubber.

**Glue and tape** need a face to stick to: the area of the part that lies
within a layer's thickness of another body. **A press fit** needs
interference across it at the sizes the process leaves. **A foam strip** needs a wall on
all four sides that squeezes it at the worst sizes, and friction that carries the part (`_foamed`). Anything else that can be
declared (a magnet, a clamp, a weld) is not something geometry can show, and
is `unmeasured`; a snap's hook is read by its own check.

Assumed: the parts stand where they are drawn, and the place of a hole is out by
the same band as its size (a lid's free play lets it settle on a larger error
that all its holes share). Not read: whether so many screws are enough for the
load (jointcap.py), a pull taken up along the layers of a print or on a board, how far an edge bends before it breaks, a
slot or any hole under 200 degrees round, the underside of a raised or an undercut head, a nut with no flats six round (square, press-in, tee), whether the
part is strong enough round its nut. Checked in tests/test_fastened.py on posts and
holes of known sizes, and on five makers' screwed products
(docs/FIT.md).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["SOURCES", "fastenings", "driver_room", "edges", "refuted", "rows"]

SOURCES = {
    "thread": {"what": "a thread-forming screw in plastic: hole 0.8 of its diameter (0.70 to 0.88 by material), engaged at "
                       "least 2 diameters",
               "from": "https://www.trfastenings.com/Knowledge-Base/Fasteners-for-Plastic/Plas-Fix-45-installation; "
                       "https://trfastenings.com/knowledge-base/fasteners-for-plastic/plas-tech-30-20-technical-information; "
                       "holes by material: https://cdn.shopify.com/s/files/1/0056/7856/3437/files/MetPTholesize.pdf",
               "read": "2026-12-31"},
    "nut": {"what": "a full nut is about 0.8 of its screw's diameter high, a thin one about 0.5", "from": "ISO 4032, ISO 4035"},
    "trap": {"what": "hexagon nuts: width across flats, across corners and height, most and least",
             "from": "metric: ISO 4032:1999 tables 1 and 2, https://cdn.standards.iteh.ai/samples/26382/0f8d850e82f741f5b13e5ed78b236426/ISO-4032-1999.pdf, "
                     "the same in BS EN ISO 4032 at https://ns1.engineersedge.com/hardware/bs_en_iso_4032_hexagon_nuts__14571.htm",
             "read": "2026-12-31"},
    "heads": {"what": "head diameters, most: socket, button and pan heads; countersunk ones with the sharp edge they are measured to, 90 degrees",
              "from": "ISO 4762:1997 https://cdn.standards.iteh.ai/samples/24643/ff479778e7af4f3eb742ad5ca38881f2/ISO-4762-1997.pdf; "
                      "ISO 7380:1997 https://cdn.standards.iteh.ai/samples/14081/24316d2d94e14b74884f5612cc2207b5/ISO-7380-1997.pdf; "
                      "ISO 7045:2011 https://cdn.standards.iteh.ai/samples/57372/fafe91d8504049fc8953281401736c79/ISO-7045-2011.pdf; "
                      "ISO 7046-1:2011 https://cdn.standards.iteh.ai/samples/57373/eec1f81ca47845038a18aa4c66b91e22/ISO-7046-1-2011.pdf; "
                      "ISO 10642:1997 https://cdn.standards.iteh.ai/samples/18737/b9949b6e0b564fe4b10fb4f8f7334fb9/ISO-10642-1997.pdf",
              "read": "2026-12-31"},
    "holes": {"what": "how far a hole comes out from its drawn size, by process", "from": "loadpath.fits.HOLES"},
    "inch": {"what": "unified screws: diameter, socket and flat (82 degrees) heads, machine screw nuts, inches",
             "from": "ASME B1.1 https://www.engineeringtoolbox.com/unified-screw-threads-unc-unf-d_1809.html; "
                     "ASME B18.3 https://cdn2.shopify.com/s/files/1/0056/7856/3437/files/SocketscapSS.pdf and .../Socketsflat.pdf; "
                     "nuts https://www.engineersedge.com/hardware/hexagon_machine_screw_nuts_14062.htm", "read": "2026-12-31"},
    "pull": {"what": "90 N for 10 s: what a child of up to three pulls with, hung on a part of a toy to see whether it comes off (EN 71-1, 8.4)",
             "from": "https://www.centexbel.be/en/problem-solving/testing/tension-test-according-en71-1-ss84", "read": "2026-12-31"},
    "length": {"what": "a screw's length is js15 of its nominal", "from": "ISO 4759-1, ISO 286 (640 i)"},
    "layer": {"what": "the thickest layer of tape taken: a 1.1 mm foam tape (VHB 5952)", "from": "3M VHB data sheet"},
}

PITCH = {1.0: 0.25, 1.2: 0.25, 1.4: 0.3, 1.6: 0.35, 2.0: 0.4, 2.5: 0.45, 3.0: 0.5, 4.0: 0.7, 5.0: 0.8, 6.0: 1.0, 8.0: 1.25, 10.0: 1.5}
STOCK = (2, 2.5, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80)      # ISO 888 and the short ones
BITE = (0.60, 0.90, 1.0)         # of d, as made: tighter splits the boss, looser holds little, then nothing
ENGAGE = {"plastic": (2.0, 1.0), "metal": (0.8, 0.5)}      # of d: asked, least
# d: across flats most and least, across corners least, height most and least (SOURCES "trap"). Thinner than M1.6 the standard has none
NUTS = {1.6: (3.20, 3.02, 3.41, 1.30, 1.05), 2.0: (4.00, 3.82, 4.32, 1.60, 1.35), 2.5: (5.00, 4.82, 5.45, 2.00, 1.75), 3.0: (5.50, 5.32, 6.01, 2.40, 2.15),
        3.5: (6.00, 5.82, 6.58, 2.80, 2.55), 4.0: (7.00, 6.78, 7.66, 3.20, 2.90), 5.0: (8.00, 7.78, 8.79, 4.70, 4.40), 6.0: (10.00, 9.78, 11.05, 5.20, 4.90),
        8.0: (13.00, 12.73, 14.38, 6.80, 6.44), 10.0: (16.00, 15.73, 17.77, 8.40, 8.04), 12.0: (18.00, 17.73, 20.03, 10.80, 10.37),
        14.0: (21.00, 20.67, 23.36, 12.80, 12.10), 16.0: (24.00, 23.67, 26.75, 14.80, 14.10), 20.0: (30.00, 29.16, 32.95, 18.00, 16.90)}
# head diameter by `headShape` (SOURCES "heads"); a size the standard leaves out has to be given with `headDiameter`
HEADS = {"socket": {1.6: 3.0, 2.0: 3.8, 2.5: 4.5, 3.0: 5.5, 4.0: 7.0, 5.0: 8.5, 6.0: 10.0, 8.0: 13.0, 10.0: 16.0, 12.0: 18.0, 14.0: 21.0, 16.0: 24.0, 20.0: 30.0},
         "button": {3.0: 5.7, 4.0: 7.6, 5.0: 9.5, 6.0: 10.5, 8.0: 14.0, 10.0: 17.5, 12.0: 21.0, 16.0: 28.0},
         "pan": {1.6: 3.2, 2.0: 4.0, 2.5: 5.0, 3.0: 5.6, 3.5: 7.0, 4.0: 8.0, 5.0: 9.5, 6.0: 12.0, 8.0: 16.0, 10.0: 20.0}}
# (the sharp edge its cone is measured to, its own edge): ISO 7046 gives the edge's most, ISO 10642 its least
SUNK = {"countersunk": {1.6: (3.6, 3.0), 2.0: (4.4, 3.8), 2.5: (5.5, 4.7), 3.0: (6.3, 5.5), 3.5: (8.2, 7.3), 4.0: (9.4, 8.4), 5.0: (10.4, 9.3),
                        6.0: (12.6, 11.3), 8.0: (17.3, 15.8), 10.0: (20.0, 18.3)},
        "countersunk socket": {3.0: (6.72, 5.34), 4.0: (8.96, 7.53), 5.0: (11.20, 9.43), 6.0: (13.44, 11.34), 8.0: (17.92, 15.24), 10.0: (22.40, 19.22),
                               12.0: (26.88, 23.12), 14.0: (30.80, 26.52), 16.0: (33.60, 29.01), 20.0: (40.32, 36.05)}}
# size: diameter, threads an inch (coarse, fine), socket head most, flat head's sharp edge most and own edge least, nut across flats most and
# least, corners least, height most and least, in inches (SOURCES "inch"); None where what was read leaves the size out
INCH = {"#0": (.060, (None, 80), .096, None, (.156, .150, .171, .050, .043)), "#1": (.073, (64, 72), .118, None, (.156, .150, .171, .050, .043)),
        "#2": (.086, (56, 64), .140, None, (.188, .180, .205, .066, .057)), "#3": (.099, (48, 56), .161, None, (.188, .180, .205, .066, .057)),
        "#4": (.112, (40, 48), .183, (.255, .218), (.250, .241, .275, .098, .087)), "#5": (.125, (40, 44), .205, (.281, .240), (.312, .302, .344, .114, .102)),
        "#6": (.138, (32, 40), .226, (.307, .263), (.312, .302, .344, .114, .102)), "#8": (.164, (32, 36), .270, (.359, .311), (.344, .332, .378, .130, .117)),
        "#10": (.190, (24, 32), .312, (.411, .359), (.375, .362, .413, .130, .117)), "#12": (.216, (24, 28), None, None, (.438, .423, .482, .161, .148)),
        "1/4": (.250, (20, 28), .375, (.531, .480), (.438, .423, .482, .193, .178)), "5/16": (.3125, (18, 24), .469, (.656, .600), (.562, .545, .621, .225, .208)),
        "3/8": (.375, (16, 24), .562, (.781, .720), (.625, .607, .692, .257, .239)), "7/16": (.4375, (14, 20), .656, (.844, .781), None),
        "1/2": (.500, (13, 20), .750, (.938, .872), None), "5/8": (.625, (11, 18), .938, (1.188, 1.112), None), "3/4": (.750, (10, 16), 1.125, (1.438, 1.355), None)}
_INCH = {round(25.4 * v[0], 2): k for k, v in INCH.items()}
for _d, _k in _INCH.items():                                # the same tables, in mm
    _, _, _a, _b, _c = INCH[_k]
    if _a:
        HEADS["socket"][_d] = round(25.4 * _a, 2)
    if _b:
        SUNK["countersunk"][_d] = SUNK["countersunk socket"][_d] = tuple(round(25.4 * v, 2) for v in _b)
    if _c:
        NUTS[_d] = tuple(round(25.4 * v, 3) for v in _c)
PULL = 90.0                      # N on a part's edge: SOURCES "pull"
LAYER = 1.1                      # mm: SOURCES "layer"
BARE_BOARD = 2.4                 # mm: thicker than this a component's hole is in more than a board (interiorfits)
DRILL = 0.1                      # +- mm of a bought part's hole, in size and place (JLCPCB: +0.13, -0.08)
DZ = 0.05                        # mm between levels along the screw
TOUCH = 0.05                     # mm: a mesh's own error, as interior.py
_SCREWS, _STUCK = ("screw", "screws", "bolt"), ("glue", "tape")
_RANK = {"pass": 0, "warn": 1, "unmeasured": 2, "fail": 3}


def _named(h):
    return h.get("by") if isinstance(h, dict) else h


def _by(d: dict):
    """What a part or component is said to be held by."""
    if d.get("held"):
        return _named(d["held"])
    m = d.get("mount")
    return "screw" if m == "holes" or (isinstance(m, dict) and m.get("type") == "holes") else None


def _js15(length: float) -> float:
    """+- mm on a screw's length."""
    from .fits import _it
    i, _ = _it(7, length)
    return 0.5 * i * 640 / 16


# ------------------------------------------------------------------ along one line
class _Line:
    """The bodies round a line, as columns along it: `z` grows the way the
    screw goes; levels are measured from the plane through the origin."""

    def __init__(self, read, at, a, radius):
        self.a, self.read, self.R = np.asarray(a, float), read, radius
        self.T = read.turn(self.a)
        self.c = self.T @ np.asarray(at, float)
        self.h = max(0.05, radius / 60)
        self.n = 2 * int(radius / self.h) + 3
        g = -radius - 0.71 * self.h + self.h * np.arange(self.n)          # off the axis, so no column runs down a drawn edge
        self.g0 = g[0]
        self.grid = np.hypot(*np.meshgrid(g, g + 0.013 * self.h, indexing="ij"))
        self._c = {}

    def cols(self, b):
        """(rho, lo, hi) of the stretches of body `b` within the radius."""
        if b not in self._c:
            from .interior import Columns, _Tri
            t, least, most = self.read.turned(b, self.a)
            near = (least <= self.c[:2] + self.R + self.h).all(axis=1) & (most >= self.c[:2] - self.R - self.h).all(axis=1)
            q = Columns.of(_Tri(t[near] - np.array([self.c[0], self.c[1], 0.0])), 2, {2: (self.g0, self.g0 + 0.013 * self.h, self.h, self.n, self.n)})
            rho = self.grid.ravel()[q.cell]
            k = rho <= self.R
            self._c[b] = rho[k], q.lo[k], q.hi[k]
        return self._c[b]

    def share(self, b, r0, r1):
        """(levels, the share of the ring r0..r1 that `b` fills at each)."""
        rho, lo, hi = self.cols(b)
        k = (rho >= r0) & (rho <= r1)
        z0, z1 = self.read.span(self.a)
        n = int((z1 - z0) / DZ) + 4
        z = z0 - DZ + DZ * np.arange(n)
        d = np.zeros(n + 1)
        np.add.at(d, np.clip(np.ceil((lo[k] - z[0]) / DZ - 1e-6).astype(int), 0, n), 1.0)
        np.add.at(d, np.clip(np.ceil((hi[k] - z[0]) / DZ - 1e-6).astype(int), 0, n), -1.0)
        return z, np.cumsum(d)[:-1] / max(int(((self.grid >= r0) & (self.grid <= r1)).sum()), 1)

    def run(self, b, r0, r1, at, least):
        """(from, to) of the run of levels round `at` where the ring is filled to `least`, or None."""
        z, s = self.share(b, r0, r1)
        ok = s >= least
        i = int(np.clip(round((at - z[0]) / DZ), 0, len(z) - 1))
        near = [j for j in range(max(i - 4, 0), min(i + 5, len(z))) if ok[j]]
        if not near:
            return None
        i = min(near, key=lambda j: abs(j - i))
        j = k = i
        while j > 0 and ok[j - 1]:
            j -= 1
        while k < len(z) - 1 and ok[k + 1]:
            k += 1
        return float(z[j] - DZ / 2), float(z[k] + DZ / 2)         # a face lies within half a step of these

    def first(self, b, radius, z0, z1):
        """The first level between z0 and z1 where `b` stands within `radius` of the line, or None."""
        rho, lo, hi = self.cols(b)
        k = (rho < radius) & (hi > z0 + 1e-6) & (lo < z1 - 1e-6) & (hi - lo > 1e-6)
        return float(np.maximum(lo[k], z0).min()) if k.any() else None

    def last(self, b, radius, z1):
        """The last level before z1 where `b` stands within `radius`, or None."""
        rho, lo, hi = self.cols(b)
        k = (rho < radius) & (lo < z1 - 1e-6) & (hi - lo > 1e-6)
        return float(np.minimum(hi[k], z1).max()) if k.any() else None


class _Read:
    """The product's bodies, one by one, for reading holes."""

    def __init__(self, r):
        self.r, self._h, self._t, self._s, self._p, self._o = r, {}, {}, {}, {}, {}
        self.body = {b.id: b for b in r.bodies()}

    def turn(self, a):
        import trimesh
        return trimesh.geometry.align_vectors(a, [0, 0, 1])[:3, :3]

    def turned(self, b, a):
        """(triangles with `a` along z, their least and most x and y)."""
        k = (b, tuple(np.round(a, 5)))
        if k not in self._t:
            t = np.asarray(self.body[b].mesh.triangles, float) @ self.turn(a).T
            self._t[k] = t, t[:, :, :2].min(axis=1), t[:, :, :2].max(axis=1)
        return self._t[k]

    def port(self, b, a, at, reach):
        """A round hole open along one side (an extrusion's screw port), as `holes` gives them: an arc of over 200 degrees
        round a centre near the line through `at`, read each millimetre."""
        s = 1.0 if a[int(np.argmax(np.abs(a)))] > 0 else -1.0
        line = _Line(self, at, a * s, 3.0)
        k = (b, tuple(np.round(a * s, 5)), tuple(np.round(line.c[:2], 2)))
        if k not in self._p:
            self._p[k] = self._port(b, line)
        got = [h for h in self._p[k] if _off(line, h["at"]) <= reach]
        return got if s > 0 else [{**h, "lo": -h["hi"], "hi": -h["lo"]} for h in got]

    def outlines(self, b, line):
        """[(level, points 0.1 mm apart on the outlines there)] of `b`, each millimetre."""
        from trimesh.intersections import mesh_plane
        k = (b, tuple(np.round(line.a, 5)))
        if k not in self._o:
            m = self.body[b].mesh
            v = m.vertices @ line.a
            self._o[k] = []
            for z in np.arange(v.min() + 0.25, v.max(), 1.0):
                q = np.asarray(mesh_plane(m, line.a, line.a * z)).reshape(-1, 2, 3) @ line.T.T
                n = np.ceil(np.linalg.norm(q[:, 1] - q[:, 0], axis=1) / 0.1).astype(int) + 1
                i = np.repeat(np.arange(len(q)), n)
                t = ((np.arange(len(i)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)) / np.repeat(n, n))[:, None]
                self._o[k].append((z, (q[i, 0] * (1 - t) + q[i, 1] * t)[:, :2]))
        return self._o[k]

    def _port(self, b, line):
        rho, lo, hi = line.cols(b)
        if not len(rho) or not 0.15 < rho.min() < 2.5:        # nothing here, or no hole on the line
            return []
        rows = []
        for z, o in self.outlines(b, line):
            if not lo.min() <= z <= hi.max():
                continue
            p = o - line.c[:2]
            p = p[np.abs(p).max(axis=1) < 4.0]
            if len(p) < 12:
                continue
            c, r = np.zeros(2), float(np.hypot(*p.T).min())
            for _ in range(12):                              # the circle through the nearest of the outline, grown outwards
                on = p[np.abs(np.hypot(*(p - c).T) - r) < 0.12 * r + 0.03]
                if len(on) < 8:
                    break
                A = np.c_[2 * on, np.ones(len(on))]
                q = np.linalg.lstsq(A, (on ** 2).sum(axis=1), rcond=None)[0]
                c, r = q[:2], float(math.sqrt(max(q[2] + q[0] ** 2 + q[1] ** 2, 1e-9)))
            on = p[np.abs(np.hypot(*(p - c).T) - r) < 0.04]
            turn = np.unique((np.degrees(np.arctan2(*(on - c).T[::-1])) // 10).astype(int))
            if len(turn) >= 20 and r < 3.5:
                rows.append((z, c, r))
        out = []
        for z, c, r in rows:
            if out and z - out[-1]["hi"] < 1.1 and abs(out[-1]["r"] - r) < 0.05:
                out[-1]["hi"] = min(z + 0.5, float(hi.max()))
            else:
                out.append({"at": line.T.T @ np.array([*(line.c[:2] + c), 0.0]), "r": r, "lo": max(z - 0.5, float(lo.min())),
                            "hi": min(z + 0.5, float(hi.max())), "openLow": True, "openHigh": True})
        return out

    def span(self, a):
        """The product's extent along `a`."""
        k = tuple(np.round(a, 6))
        if k not in self._s:
            v = [b.mesh.bounds for b in self.body.values()]
            c = np.array([[x[i, 0], x[j, 1], x[m, 2]] for x in v for i in (0, 1) for j in (0, 1) for m in (0, 1)]) @ np.asarray(a, float)
            self._s[k] = float(c.min()), float(c.max())
        return self._s[k]

    def holes(self, b, a, d=0.0):
        """The steps of each round hole of `b` along `a`: {at, r, lo, hi, openLow, openHigh}, levels along `a`. Up to 12 mm across, or to twice
        the screw's `d` where that is said to be more."""
        from .boardscrews import round_holes
        a = np.asarray(a, float)
        s = 1.0 if a[int(np.argmax(np.abs(a)))] > 0 else -1.0
        most = max(6.0, d)
        k = (b, tuple(np.round(a * s, 5)), most)
        if k not in self._h:
            self._h[k] = round_holes(self.body[b].mesh, a * s, steps=True, r_max=most)
        if s > 0:
            return self._h[k]
        return [{**h, "lo": -h["hi"], "hi": -h["lo"], "openLow": h["openHigh"], "openHigh": h["openLow"]} for h in self._h[k]]

    def axes(self, b):
        """x, y, z and up to three more directions the part's faces curve about, inwards."""
        m, out = self.body[b].mesh, [np.eye(3)[k] for k in range(3)]
        try:
            ang, cav = m.face_adjacency_angles, ~m.face_adjacency_convex
            e = m.vertices[m.face_adjacency_edges]
        except Exception:  # noqa: BLE001  (an open mesh has no such edges)
            return out
        d = e[:, 1] - e[:, 0]
        long = np.linalg.norm(d, axis=1)
        k = cav & (ang > 0.05) & (ang < 1.1) & (long > 0.5)
        if not k.any():
            return out
        d, long = d[k] / long[k, None], long[k]
        d *= np.sign(d[np.arange(len(d)), np.abs(d).argmax(axis=1)])[:, None]
        q, inv = np.unique(np.round(d / 0.02).astype(int), axis=0, return_inverse=True)
        w = np.bincount(inv.ravel(), weights=long)
        for i in np.argsort(-w)[:12]:
            v = d[inv.ravel() == i].mean(axis=0)
            v /= np.linalg.norm(v)
            if len(out) < 6 and w[i] > 5.0 and all(abs(float(v @ o)) < 0.9994 for o in out):
                out.append(v)
        return out

    def process(self, b):
        x = self.body[b]
        p = x.d.get("process")                               # a component may be a printed one
        if x.role != "part" and not p:
            return None
        return str((p.get("type") if isinstance(p, dict) else p) or "").lower()

    def band(self, b, a):
        """(what the process adds to a hole's diameter, +- of it, +- of a face) of `b` for a hole along `a`."""
        from .fits import HOLES, _bias
        kind = self.process(b)
        if kind is None:
            t = float(self.body[b].d.get("tolerance", 0.2))
            return 0.0, DRILL, t
        kind = "milled" if kind.startswith("mill") or kind == "cnc" else kind
        d = self.body[b].d
        face = float(d["accuracy"]) if d.get("accuracy") is not None else self.r.accuracy()[0]
        if kind not in HOLES:
            return 0.0, face, face
        up = d.get("build")
        if isinstance(up, str):
            up = np.eye(3)["xyz".index(up[-1])]
        bias, tol, _ = _bias(HOLES[kind], np.asarray(a, float), up, 2.0)
        return bias, max(tol, float(d.get("accuracy") or 0.0)), face

    def metal(self, b):
        from .fits import _family
        m = self.body[b].d.get("material")
        m = m.get("name") if isinstance(m, dict) else m
        kind = self.process(b) or ""
        if m and "6061" in str(m) or kind in ("lpbf",):
            return True
        return bool(m) and _family({"material": m}) == "metal"


# ------------------------------------------------------------------ one screw
def _off(line, at):
    q = line.T @ np.asarray(at, float) - line.c
    return float(math.hypot(q[0], q[1]))


def _near(read, line, b, reach, d=0.0):
    """The steps of `b`'s hole nearest the line (centres within `reach`), in order along it."""
    hs = [(_off(line, h["at"]), h) for h in read.holes(b, line.a, d)]
    hs = [q for q in hs if q[0] <= reach]
    if not hs:
        return []
    c = min(hs, key=lambda q: q[0])[1]["at"]
    return sorted([{**h, "off": o} for o, h in hs if np.linalg.norm(np.cross(h["at"] - c, line.a)) < 0.2], key=lambda h: h["lo"])


def _bad(verdict, code, why, **more):
    return {"verdict": verdict, "code": code, "why": why, **more}


def _nut(d, said=None):
    """(across flats most and least, across corners least, height most and least) of the nut: as the file gives it (`flats`, `height`: the
    maker's own, each a size or [least, most]), else ISO 4032's; None where neither says."""
    said = said if isinstance(said, dict) else {}
    if said.get("flats") and said.get("height"):
        (s0, s1), (m0, m1) = (sorted(v) if isinstance(v, (list, tuple)) else (v, v) for v in (said["flats"], said["height"]))
        return float(s1), float(s0), float(said.get("corners") or 1.13 * s0), float(m1), float(m0)
    return NUTS.get(round(float(d), 2))


def _is_nut(read, line, b, nut) -> bool:
    """Is bought part `b` a loose nut of that size on the line, by its own height and width across flats?"""
    if read.body[b].role != "component" or nut is None:
        return False
    v = read.turned(b, line.a)[0].reshape(-1, 3)
    a = np.radians(np.arange(0, 180, 3.0))
    wide, mid = np.ptp(v[:, :2] @ np.array([np.cos(a), np.sin(a)]), axis=0), 0.5 * (v.min(axis=0) + v.max(axis=0))[:2]
    return bool(nut[4] - 0.1 <= np.ptp(v[:, 2]) <= nut[3] + 0.1 and nut[1] - 0.1 <= wide.min() <= nut[0] + 0.1
                and np.hypot(*(mid - line.c[:2])) < 0.15 * nut[1])


def _mouth(line, b, r, mid):
    """The countersink of `b` round a hole of radius `r`, from how deep its face lies at each radius: {"slope": mm down for each mm in, "edge": the
    radius of its mouth, "face": the level there} or None. `mid`: a level within the hole."""
    rho, lo, hi = line.cols(b)
    k = (lo < mid) & (hi > mid) & (rho > r + 0.03)
    at = np.arange(r + 0.05, line.R, 0.1)
    top = np.array([np.median(lo[k & (rho >= q) & (rho < q + 0.1)]) if (k & (rho >= q) & (rho < q + 0.1)).any() else np.nan for q in at])
    step = -np.diff(top) / 0.1
    steep = (step > 0.5) & (step < 2.0)                     # a cone of 53 to 127 degrees: every countersink, and no face or bore
    n = int(np.argmin(np.r_[steep, False]))
    if n < 2:
        return None
    slope = -float(np.polyfit(at[:n], top[:n], 1)[0])
    flat = top[n + 1:n + 4]
    face = float(np.nanmedian(flat)) if np.isfinite(flat).any() else float(top[n])
    return {"slope": slope, "edge": float(at[0] + 0.05 + (top[0] - face) / slope), "face": face}


def _sunk(line, chain, mid, r, d, sharp, edge, half) -> dict:
    """Where a countersunk head comes to rest in the first body of `chain`, and on what: {"top": the level of its flat end, "bears": the share of
    its cone that lies on the part, "into": (mm, body) it stands into what comes after before it does, or None}. Lengths run from that end."""
    steep = 1 / math.tan(math.radians(half))
    first = chain[0][0]
    rho, lo, hi = line.cols(first)
    k = (lo < mid) & (hi > mid) & (rho > r) & (rho < 0.5 * edge)
    if not k.any():
        return {"top": None, "bears": 0.0, "into": None}
    under = (0.5 * sharp - rho) * steep                     # how far its cone lies below its flat end at each radius
    top = float((lo[k] - under[k]).min())
    ring = (line.grid > r) & (line.grid < 0.5 * edge)
    bears = float((lo[k] - under[k] - top <= 2 * DZ).sum()) / max(int(ring.sum()), 1)
    worst = None
    for b, _ in chain[1:]:
        rho, lo, hi = line.cols(b)
        under = (0.5 * sharp - rho) * steep
        k = (hi > mid) & (rho < 0.5 * edge) & (rho > 0.5 * d)
        deep = float((top + under[k] - lo[k]).max()) if k.any() else 0.0
        if deep > (worst or (TOUCH,))[0]:
            worst = deep, b
    return {"top": top, "bears": bears, "into": worst}


def _outline(read, line, b, level):
    """(points 0.1 mm apart on the outline of `b` there, from the line; the way each straight piece of it runs, degrees; its length)."""
    from trimesh.intersections import mesh_plane
    q = (np.asarray(mesh_plane(read.body[b].mesh, line.a, line.a * level)).reshape(-1, 2, 3) @ line.T.T)[:, :, :2] - line.c[:2]
    if not len(q):
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    d = q[:, 1] - q[:, 0]
    long = np.linalg.norm(d, axis=1)
    n = np.maximum(np.ceil(long / 0.1).astype(int), 1) + 1
    i = np.repeat(np.arange(len(q)), n)
    t = ((np.arange(len(i)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)) / np.repeat(n - 1, n))[:, None]
    return q[i, 0] * (1 - t) + q[i, 1] * t, np.degrees(np.arctan2(d[:, 1], d[:, 0])), long


def _trap(read, line, b, r, play, nut) -> dict | None:
    """The pocket of `b` that holds a loose nut on the line, or None where no wall goes over half way round one. `seat`: the level of the face
    the screw pulls the nut against, `wrong` if that face is on its far side; `turns`: does the least nut turn in it, as made and at the worst;
    `tight`: does no nut go in as drawn, and not the largest at the worst; `way`: in from "behind", from the "side" or None; `deep`: from the
    seat to what stands behind it. `r`: the hole's radius; `play`: how far the screw can stand off its middle."""
    s1, s0, e0, m1, m0 = nut
    z, full = _Line(read, line.T.T @ line.c, line.a, 0.5 * s1).share(b, r + 0.04, 0.47 * s1)
    on = np.r_[False, full >= 0.5, False]
    starts, ends = np.flatnonzero(on[1:] & ~on[:-1]), np.flatnonzero(~on[1:] & on[:-1]) - 1
    far_end = float((read.body[b].mesh.vertices @ line.a).max())
    bias, tol, _ = read.band(b, line.a)
    q = np.radians(np.arange(0, 360, 45.0))
    shifts = np.vstack([[0.0, 0.0], *(k * play * np.c_[np.cos(q), np.sin(q)] for k in (0.5, 1.0))])
    bevel = 0.5 * (1.155 - 0.8) * s1 * math.tan(math.radians(30))           # its corners start this far up: 30 degrees from a face 0.8 s across

    def level(*heights):
        """(the outline's points at all these heights, the ways a flat of it can face)."""
        p, a, long = (np.concatenate(v) for v in zip(*(_outline(read, line, b, h) for h in heights)))
        return p, a[long > 0.2 * s1] + 90

    def stands(p, faces, s, out=False):
        """Does a hexagon `s` across flats stand there with no outline in it (and with `out`, slide sideways out of the part)?"""
        p = p if out else p[np.hypot(*p.T) < 0.6 * s + play]
        for a in np.unique(np.round(np.r_[faces % 60, np.arange(0, 60, 5.0)], 1)):
            n = np.radians(a + np.array([0.0, 60.0, 120.0]))
            n, u = np.c_[np.cos(n), np.sin(n)], np.c_[-np.sin(n), np.cos(n)]
            for c in shifts:
                over = np.abs((p - c) @ n.T) < 0.5 * s - 0.02
                if over.all(axis=1).any():
                    continue
                if not out or any(not (over[:, k] & (sign * ((p - c) @ u[k]) > 0)).any() for k in range(3) for sign in (-1, 1)):
                    return True
        return False

    first = None
    for to, seats in ((1.0, ends), (-1.0, starts)):                         # the seat on the head's side; then a pocket open that way
        for j in seats:
            seat = float(z[j] + to * DZ / 2)
            p, faces = level(*(seat + to * v for v in np.linspace(bevel, max(m0 - bevel, bevel), 3)))
            near = p[np.hypot(*p.T) < s1]
            if len(np.unique((np.degrees(np.arctan2(near[:, 1], near[:, 0])) // 20).astype(int))) <= 9:
                continue                                                    # open half way round: a face, not a pocket
            wide = 2 * max(float(np.hypot(*(p - c).T).min()) for c in shifts)
            got = {"seat": seat, "wrong": to < 0, "wide": round(wide, 2), "turns": (wide + bias >= e0, wide + bias + tol >= e0),
                   "tight": (not stands(p, faces, s0), not stands(p, faces, s1 - bias + tol)), "way": None, "deep": math.inf}
            first = first or got
            if got["tight"][0]:
                continue
            past = np.flatnonzero((to * (z - seat) > 2 * DZ) & (full > 0.02))
            if len(past):
                got["deep"] = float(to * (z[past[0 if to > 0 else -1]] - seat))
            elif to < 0 or stands(*level(*np.arange(seat + 0.1, max(far_end - 0.02, seat + 0.11), 0.5)), s0):
                got["way"] = "behind"
            if got["way"] is None and got["deep"] >= m0 and stands(p, faces, s0, out=True):
                got["way"] = "side"
            return got
    return first


def _drive(read, a, at, d, chain, *, head=None, length=None, insert=None, seat=None, into=None, loose=None, shape=None):
    """One screw of diameter `d` driven along `a`, its line through `at` (the thread's hole): `chain` is [(body, its steps)] in
    order along it, the last taking the thread. Returns the verdict, why, and what was measured."""
    from .fasteners import METRIC
    size = _call(d)
    given_head = head is not None
    if not given_head and shape is None and round(d, 2) in _INCH and round(d, 2) not in HEADS["socket"]:
        shape = "socket"                                    # which it has no size for: undecided below
    hr = 0.5 * float(head if given_head else HEADS["socket"].get(round(d, 2)) or METRIC.get(size, (0, 1.9 * d))[1])
    if shape is not None:
        shape = str(shape).lower()
        if shape not in HEADS and shape not in SUNK:
            raise ValueError(f"headShape is one of {', '.join([*HEADS, *SUNK])}, got {shape!r}")
        known = {**HEADS, **SUNK}[shape].get(round(d, 2))
        if given_head:
            known = (2 * hr, 2 * hr) if shape in SUNK else 2 * hr
        elif known is None:
            return {"size": size, "from": chain[0][0], "into": chain[-1][0], "through": [b for b, _ in chain[1:-1]],
                    **_bad("unmeasured", "head?", f"no {shape} head of {size} in the standard read: give its `headDiameter`")}
        hr = 0.5 * (known[0] if shape in SUNK else known)
    line = _Line(read, at, a, hr + 0.3)
    drawn = None                                            # a nut the file draws is read as one: what holds it is the part it lies in
    if len(chain) > 2 and _is_nut(read, line, chain[-1][0], _nut(d, loose)) and read.process(chain[-2][0]) is not None:
        drawn, chain, loose = chain[-1][0], chain[:-1], loose or True
    last, bites = chain[-1]
    first, passes = chain[0]
    info = {"size": size, "from": first, "into": last, "through": [b for b, _ in chain[1:-1]], "_line": line}

    def no(verdict, code, why, **k):
        return {**info, **_bad(verdict, code, why, **k)}
    bias, tol, face_t = read.band(last, a)
    # the thread's hole
    held_d = float(insert) if insert else d
    bite = [h for h in bites if 2 * h["r"] + bias < held_d and 2 * h["r"] > 0.4 * d]
    nut, trap, through = False, None, 2 * min(h["r"] for h in bites)
    if into != "thread" and not insert and through >= d - TOUCH and read.process(last) is not None:
        said, sizes = loose is not None or into == "nut", _nut(d, loose)
        if sizes is None and said:
            return no("unmeasured", "nut?", f"no size known for an {size} nut: give `nut`: {{\"flats\": mm, \"height\": mm}}")
        trap = _trap(read, line, last, 0.5 * through, 0.5 * max(through - d, 0.0), sizes) if sizes else None
        if said and trap is None:
            return no("unmeasured", "nut?", f"no wall of {last} goes round its nut to keep it from turning: draw a pocket, or say what holds it")
        why = None if trap is None else \
            f"no {size} nut goes into its pocket in {last}: the least is {sizes[1]:g} mm across flats" if trap["tight"][0] else \
            f"its pocket in {last} is open toward the head: the screw pulls the nut out of it and holds nothing" if trap["wrong"] else \
            f"its nut turns in its pocket in {last}: {trap['wide']:.2f} mm across, and the nut is {sizes[2]:g} over its corners" if trap["turns"][0] else None
        if why and said:
            return no("fail", "nut", why)
        trap = None if why else trap                        # not said, and no nut's pocket: read on
    if not trap and (read.body[last].role == "component" or into == "nut") and not insert and into != "thread":
        close = [h for h in bites if 0.95 * d <= 2 * h["r"] < 1.08 * d]
        if close and not [h for h in bite if 2 * h["r"] < 0.95 * d]:
            h = close[0]
            if into is None and h["openLow"] and h["openHigh"] and close[-1]["hi"] - h["lo"] <= BARE_BOARD:
                return no("unmeasured", "nut?", f"the hole in {last} is {2 * h['r']:.2f} mm, the size of the screw: a nut there or a bare "
                                                "hole; say which with `into`: \"nut\"")
            bite, nut = close, True
    if not bite and not trap:
        r_ = min((h["r"] for h in bites), default=None)
        return no("fail", "loose", f"the hole in {last} comes out {2 * r_ + bias:.2f} mm: {'its insert' if insert else 'the thread'} of "
                                   f"{held_d:g} mm holds nothing there")
    if trap:                                                # the thread is the nut's own, from its seat on
        bite, nut = [{"r": 0.5 * d, "lo": trap["seat"], "hi": trap["seat"] + sizes[4]}], True
    h = min(bite, key=lambda q: q["r"])
    hole = 2 * h["r"] + (0.0 if nut else bias)
    wide = max(q["r"] for q in bite)                        # over every step of the hole that the thread bites
    got = None if trap else line.run(last, wide + 0.04, wide + 0.16, 0.5 * (h["lo"] + h["hi"]), 0.5)
    lo, hi = got if got else (h["lo"], h["hi"])
    if not trap:
        lo, hi = max(lo, bite[0]["lo"] - 0.3), min(hi, bite[-1]["hi"] + 0.3)
    notes, worst = [], "pass"

    def mark(v, code, say):
        nonlocal worst
        if _RANK[v] > _RANK[worst]:
            worst, info["code"] = v, code
        notes.append(say)
    if trap:
        s1, s0, e0, m1, m0 = sizes
        deep = trap["deep"]
        info["trap"] = {"wide": trap["wide"], "nut": [s0, s1], "in": trap["way"], "deep": None if math.isinf(deep) else round(deep, 2)}
        if deep < m0:
            return no("fail", "nut", f"{deep:.2f} mm of height for its nut in {last}: the least nut is {m0:g} high")
        if trap["way"] is None:
            say = f"its nut is shut inside {last}: no way in from behind or from a side"
            if read.process(last) != "fdm":
                return no("fail", "nut", say)
            mark("warn", "nut", say + ", so the print has to stop for it")
        if deep < m1 + face_t:
            mark("warn", "nut", f"{deep:.2f} mm of height for its nut, which is up to {m1:g}")
        if trap["tight"][1]:
            mark("warn", "nut", f"its nut's pocket can come out tighter than the largest nut, {s1:g} mm across flats: pressed in, or not in at all")
        elif trap["turns"][1]:
            mark("warn", "nut", f"its nut's pocket can come out as wide as the nut is over its corners, {e0:g} mm, and let it turn")
    # every hole before it lets the screw by, out of line as drawn
    for b, steps in chain if trap else chain[:-1]:
        bb, tt, _ = read.band(b, a)
        s = min(steps, key=lambda q: q["r"])
        play = 0.5 * (2 * s["r"] + bb - d)
        room = play - s["off"]
        need = math.sqrt((0.5 * tt) ** 2 + tt ** 2 + tol ** 2)
        info.setdefault("holes", {})[b] = {"diameter": round(2 * s["r"], 3), "asMade": round(2 * s["r"] + bb, 3),
                                           "outOfLine": round(s["off"], 3), "room": round(room, 3)}
        if s["r"] < 0.5 * d - TOUCH:
            return no("fail", "tight", f"{size} does not pass the {2 * s['r']:.2f} mm hole in {b}", room=room)
        if s["r"] - 0.5 * d - s["off"] < -TOUCH:
            return no("fail", "line", f"the holes in {b} and {last} are {s['off']:.2f} mm out of line, and {size} has "
                                      f"{s['r'] - 0.5 * d:.2f} mm to give in {b}'s", room=room)
        if room < need:
            mark("warn", "line", f"{max(room, 0):.2f} mm of room round it in {b} as made, against {need:.2f} of scatter: about "
                                 f"{100 * 0.5 * math.erfc(3 * room / need / math.sqrt(2)):.0f}% bind")
    # the face under the head
    s = min(passes, key=lambda q: q["r"])
    mid = 0.5 * (s["lo"] + s["hi"])
    cone = _mouth(line, first, s["r"], mid)
    flat = cone is None or hr ** 2 - cone["edge"] ** 2 >= 0.5 * (hr ** 2 - s["r"] ** 2)             # a broken edge leaves a flat head its face
    if shape is None and not flat:
        known = (2 * hr, 2 * hr) if given_head else SUNK["countersunk"].get(round(d, 2)) or SUNK["countersunk socket"].get(round(d, 2))
        if known is None:
            return no("unmeasured", "head?", f"a countersink in {first}, and no countersunk head of {size} in the standards read: give its `headDiameter`")
        shape = "countersunk"
    sunk = shape in SUNK
    if sunk:
        sharp, edge = known
        hr = 0.5 * edge
        line = info["_line"] = _Line(read, at, a, 0.5 * sharp + 0.3)
        cone = _mouth(line, first, s["r"], mid) or cone
    if hr <= s["r"] + 0.5 * bias + 0.05:
        return no("fail", "head", f"its {2 * hr:g} mm head goes through the {2 * s['r']:.2f} mm hole in {first}")

    def under(radius):
        return line.run(first, s["r"] + s["off"] + 0.05, radius, mid, 0.5)
    if sunk:
        if cone is None:
            return no("fail", "head", f"its countersunk head has no countersink in {first}: it bears on the edge of the hole alone")
        angle = 82 if round(d, 2) in _INCH else 90
        rest = _sunk(line, chain, mid, s["r"] + s["off"], d, sharp, edge, angle / 2)
        cone_deg = 2 * math.degrees(math.atan(1 / cone["slope"]))
        info["countersink"] = {"across": round(2 * cone["edge"], 2), "angle": round(cone_deg), "bears": round(rest["bears"], 2)}
        if rest["bears"] < 0.5:
            say = (f"{100 * rest['bears']:.0f}% of its countersunk head, {edge:g} mm across at {angle} degrees, lies on the countersink in {first}: "
                   f"{2 * cone['edge']:.2f} mm across at {cone_deg:.0f}")
            if cone["edge"] < hr - TOUCH or not 80 < cone_deg < 102:             # the other standards' countersinks, 82 and 100, leave a ring of it on
                return no("fail", "head", say)
            mark("warn", "head", say)
        if rest["into"]:
            return no("fail", "head", f"its head goes through {first} and stands {rest['into'][0]:.2f} mm into {rest['into'][1]} before it bears: {first} stays loose")
        proud = cone["face"] - rest["top"]
        if proud > read.band(first, a)[2]:
            mark("warn", "proud", f"its head stands {proud:.2f} mm proud of {first}")
        land = (rest["top"], mid)
    elif shape and not flat:
        return no("fail", "head", f"a {shape} head, {2 * hr:g} mm across, bears on the edge alone of the countersink in {first}, {2 * cone['edge']:.2f} mm across")
    else:
        land = under(hr)
    if not given_head and not shape and land:
        # a pocket drawn for a smaller head: the widest it takes, down to 1.6 d
        rho, clo, chi = line.cols(first)
        k = (chi > land[0] - 0.6 * d) & (clo < land[0] - 0.1) & (rho > s["r"])
        if k.any() and 0.8 * d <= rho[k].min() < hr:
            hr = float(rho[k].min()) - 0.02
            land = under(hr)
            notes.append(f"a head of {2 * hr:.1f} mm at most")
    if land is None:
        return no("fail", "head", f"nothing under its {2 * hr:g} mm head round the hole in {first}")
    z0 = land[0]
    if seat is not None and abs(seat - z0) > d + 0.3:
        return no("fail", "head", f"no face under its head where it is given: the nearest in {first} is {abs(seat - z0):.1f} mm off")
    info.update(headRadius=round(hr, 3), _z0=z0, _web=mid, seat=[round(float(v), 2) for v in line.T.T @ np.array([line.c[0], line.c[1], z0])])
    # nothing but these on its way to the thread
    names = [b for b, _ in chain]
    for b in read.body:
        if b not in names and b != drawn and (z := line.first(b, 0.45 * d, z0, lo)) is not None:
            return no("fail", "way", f"{b} is in its way {z - z0:.1f} mm under the head, with no hole for it")
    # where it must stop: material on its own line past the start of the thread
    ends = [(z, b) for b in read.body if b != drawn and (z := line.first(b, 0.3 * d, lo + 0.05, math.inf)) is not None]
    end, who = min(ends) if ends else (math.inf, None)
    _, _, face_h = read.band(first, a)
    kind = "metal" if nut or insert or read.metal(last) else "plastic"
    full, least = (min(k * d, sizes[4] if trap else math.inf) for k in ENGAGE[kind])           # a whole nut is enough

    def slack(n):
        return math.sqrt(_js15(n) ** 2 + face_h ** 2 + face_t ** 2)
    if length is None and round(d, 2) in _INCH:
        return no("unmeasured", "length?", f"give the `length`, mm, of its {size} screw: only metric stock lengths are known")
    if length is None:
        fit = [n for n in STOCK if z0 + n > lo and end - (z0 + n) >= slack(n) and n <= hi - z0 + 2 * d]
        if not fit:
            fit = [n for n in STOCK if z0 + n > lo and z0 + n <= end][-1:]
        # the shortest that engages in full, else the longest that fits
        good = [n for n in fit if min(z0 + n, hi) - lo - slack(n) >= full]
        length = float(good[0] if good else fit[-1]) if fit else None
        info["lengthChosen"] = length
        if length is None:
            return no("fail", "length", f"no stock length reaches the thread in {last} and stops before its end")
    length = float(length)
    tip, off = z0 + length, slack(length)
    engaged = max(min(tip, hi) - lo, 0.0)
    info.update(length=length, engaged=round(engaged, 2), needs=round(full, 2), hole=round(hole, 2), past=None if who is None else round(end - tip, 2),
                grip=round(lo - z0, 2))
    if tip > end + 0.02:
        return no("fail", "bottoms", f"its tip runs {tip - end:.2f} mm into {who}" + (" at the bottom of its hole" if who == last else ""))
    if engaged < least - 0.03:
        return no("fail", "short", f"{engaged:.1f} mm of thread in {last}; {least:.1f} at the least, {full:.1f} asked")
    if end - tip < off:
        mark("warn", "bottoms", f"{end - tip:.2f} mm past its tip, where lengths vary by {off:.2f}")
    if engaged < full - 0.03:
        mark("warn", "short", f"{engaged:.1f} mm of thread in {last}, {full:.1f} asked")
    elif min(tip - off, hi) - lo < least:
        mark("warn", "short", f"{engaged:.1f} mm of thread in {last}, and lengths vary by {off:.2f}")
    if not nut and not insert and hole / d > BITE[1]:
        mark("warn", "loose", f"its hole in {last} comes out {hole:.2f} mm, so the thread bites little")
    elif not nut and not insert and hole / d < BITE[0]:
        mark("warn", "splits", f"its hole in {last} comes out {hole:.2f} mm, small enough to split the post")
    return {**info, "verdict": worst, "nut": nut,
            "why": f"{size} x {length:g} from {first} into {last}" + (", a nut in its pocket" if trap else " (a nut there, by its size)" if nut else "")
                   + f": {engaged:.1f} mm of thread" + (f"; {'; '.join(notes)}" if notes else "")}


def _chains(read, a, at, r0, x, d, head):
    """The ways bodies with a hole on this line can be screwed together with `x` among them."""
    hr = 0.5 * float(head or 1.9 * d)
    line, reach = _Line(read, at, a, 0.3), max(r0, 0.5 * d) + 0.5 * d
    stack = [(b, hs) for b in read.body if (hs := _near(read, line, b, reach, d))]
    if [b for b, _ in stack] == [x]:
        stack += [(b, hs) for b in read.body if b != x and (hs := read.port(b, line.a, at, 0.5 * d))]
    stack.sort(key=lambda q: min(q[1], key=lambda h: h["r"])["lo"])
    names = [b for b, _ in stack]
    if x not in names:
        return []
    i, out = names.index(x), []
    for j in range(max(i, 1), len(stack)):
        ch = [q for q in stack[:j] if min(h["r"] for h in q[1]) < hr] + [stack[j]]         # a hole the head goes through is a way in
        if len(ch) > 1 and x in [b for b, _ in ch]:
            out.append(ch)
    return out


def _aligned(chain, a):
    """The chain with each hole's distance from the thread's own axis."""
    c = min(chain[-1][1], key=lambda h: h["r"])["at"]
    return c, [(b, [{**h, "off": float(np.linalg.norm(np.cross(h["at"] - c, a)))} for h in hs]) for b, hs in chain]


def _found(read, x, said=None) -> list:
    """Every line of holes `x` could be screwed along, with each screw tried there: of the size `said`, if it is."""
    said = said or {}
    big = _size(said) or 0.0
    sizes = [big] if big else PITCH
    more = {"head": said.get("headDiameter"), "loose": said.get("nut"), "shape": said.get("headShape"), **{k: said.get(k) for k in ("length", "insert", "into")}}
    out = []
    for i, a0 in enumerate(read.axes(x)):
        if i > 2 and any(t["verdict"] in ("pass", "warn") for c in out for t in c["tries"]):
            break                                            # aslant only where nothing square to the product holds
        seen = []
        for h in sorted(read.holes(x, a0, big), key=lambda q: q["r"]):
            if h["r"] < 0.4 or any(np.linalg.norm(np.cross(h["at"] - s, a0)) < 0.2 for s in seen):
                continue
            seen.append(h["at"])
            tries = []
            for a in (a0, -a0):
                for d in sizes:
                    if not 0.8 * d <= 2 * h["r"] + 0.3 or 2 * h["r"] > 2.0 * d:
                        continue
                    for ch in _chains(read, a, h["at"], h["r"], x, d, None):
                        t = min(ch[-1][1], key=lambda q: q["r"])["r"]
                        if not 0.6 * d <= 2 * t <= 1.3 * d and not said.get("insert"):
                            continue
                        at, ch = _aligned(ch, a)
                        tries.append({**_drive(read, a, at, d, ch, **more), "own": h["r"], "_at": at, "_a": a, "_d": d})
            if tries:
                out.append({"at": h["at"], "own": h["r"], "tries": tries, "mid": h["at"] + 0.5 * (h["lo"] + h["hi"]) * a0})
    return out


# how near a try came to a screw, for saying the most useful thing when none is one
_CLOSE = ("line", "short", "bottoms", "head", "way", "length", "tight", "loose")


def _score(t):
    # among sound screws the one with the most room; a hole that is a nut by its size before one read as a pilot
    room = min((h["room"] for h in (t.get("holes") or {}).values()), default=0.0)
    return (_RANK[t["verdict"]], _CLOSE.index(t["code"]) if t.get("code") in _CLOSE else 0, -bool(t.get("nut")), -round(room, 2))


def _pick(cands) -> list:
    """One size for the part: the one most lines take, then the best try of each. A line none of whose tries works is
    left out unless its hole in the part is of the size of those that do."""
    # one hole read along two directions a few degrees apart is one hole: the reading that makes the better screw
    kept = []
    for c in sorted(cands, key=lambda c: min(_score(t) for t in c["tries"])):
        if all(np.linalg.norm(c["mid"] - k["mid"]) > max(c["own"], 0.5) for k in kept):
            kept.append(c)
    cands, sizes = kept, {}
    for c in cands:
        for t in c["tries"]:
            if t["verdict"] in ("pass", "warn"):
                sizes.setdefault(t["_d"], {})[id(c)] = min(sizes.get(t["_d"], {}).get(id(c), 9), _RANK[t["verdict"]])
    if not sizes:
        und = [t for c in cands for t in c["tries"] if t["verdict"] == "unmeasured"]
        if und:
            return und[:1]
        return [min((t for c in cands for t in c["tries"]), key=_score)] if cands else []
    room = {d: max(_worst_room(t) for c in cands for t in c["tries"] if t["_d"] == d and t["verdict"] in ("pass", "warn")) for d in sizes}
    d = min(sizes, key=lambda q: (-len(sizes[q]), sum(sizes[q].values()), -min(room[q], 0.3), -q))
    good = [c for c in cands if id(c) in sizes[d]]
    own = [c["own"] for c in good]
    rows = [min((t for t in c["tries"] if t["_d"] == d), key=_score) for c in good]
    for c in cands:
        if id(c) not in sizes[d] and min(abs(c["own"] - o) for o in own) < 0.06:
            t = [q for q in c["tries"] if q["_d"] == d]
            if t:
                rows.append(min(t, key=_score))
    return rows


def _worst_room(t):
    return min((h["room"] for h in (t.get("holes") or {}).values()), default=0.0)


def _size(s):
    """The nominal diameter a `screws` entry gives, mm, or None: "M3", "M3x0.5", "#4-40", "10-32", "1/4-20"."""
    if s.get("diameter"):
        return float(s["diameter"])
    if not s.get("size"):
        return None
    said = str(s["size"]).upper().replace("NO.", "#").replace(" ", "").replace("UNC", "").replace("UNF", "").strip("-")
    if said.startswith("M"):
        return float(said[1:].split("X")[0])
    name, _, pitch = said.partition("-")
    name = name.rstrip('"')
    name = name if "/" in name or name.startswith("#") else "#" + name if pitch else name
    if name in INCH:
        if pitch and float(pitch) not in INCH[name][1]:
            raise ValueError(f"{s['size']!r}: a {name} screw has {' or '.join(str(p) for p in INCH[name][1] if p)} threads to the inch")
        return round(25.4 * INCH[name][0], 2)
    return float(name)


def _call(d) -> str:
    """What a screw of that diameter is called."""
    return _INCH.get(round(d, 2)) or f"M{d:g}"


def _given(read, x, s) -> dict:
    """The screw the product file describes."""
    from .fasteners import _direction
    d = _size(s)
    if d is None or s.get("head") is None or s.get("toward") is None:
        return _bad("unmeasured", "said", "a screw needs `size`, `head` (the middle of the face its head bears on) and `toward`")
    a, p = _direction(s["toward"], f"{x}.held.screws"), np.asarray(s["head"], float)
    head, z = s.get("headDiameter"), float(p @ a)
    tries = []
    for ch in _chains(read, a, p, 0.5 * d, x, d, head):
        ch = [q for q in ch if max(h["hi"] for h in q[1]) > z - d - 0.3]
        if len(ch) < 2 or x not in [b for b, _ in ch]:
            continue
        at, ch = _aligned(ch, a)
        t = _drive(read, a, at, d, ch, head=head, length=s.get("length"), seat=z, insert=s.get("insert"), into=s.get("into"), loose=s.get("nut"),
                   shape=s.get("headShape"))
        tries.append({**t, "_at": at, "_a": a, "_d": d})
    # the last body in the line that the thread bites is the one it is for
    if tries:
        return min(tries, key=_score)
    line = _Line(read, p, a, 0.3)
    has = [b for b in read.body if _near(read, line, b, d, d)]
    on = [b for b in read.body if b not in has and _Line(read, p, a, d).first(b, 0.45 * d, z - 0.1, z + float(s.get("length") or 5 * d)) is not None]
    return _bad("fail", "none", f"no hole for an {_call(d)} at {[round(float(v), 1) for v in p]} toward {s['toward']}"
                + (f" in {', '.join(on)}" if on else "") + (f"; only {', '.join(has)} has one" if has else ""), _at=p, _a=a, _d=d)


def _screwed(read, x, said) -> dict:
    ss = (said.get("screws") if isinstance(said, dict) else None) or []
    if any(s.get("head") is not None for s in ss):
        rows = [_given(read, x, s) for s in ss]
        how = "given"
    else:
        cands = _found(read, x, ss[0] if ss else None)           # with no place given, the first entry says what they are
        rows = _pick(cands)
        how = "found"
        if not rows:
            n = sum(len(read.holes(x, a)) for a in read.axes(x))
            why = (f"none of its {n} round holes meets one in another part" if n else "it has no round hole") + ": no screw can hold it"
            return {"verdict": "fail", "why": why, "screws": [], "how": how}
    v = max((q["verdict"] for q in rows), key=_RANK.get)
    ok = [q for q in rows if q["verdict"] in ("pass", "warn")]
    say = f"{len(ok)} of {len(rows)} screws {'given' if how == 'given' else 'found by their holes'} hold"
    same = [q for q in rows if q["verdict"] == v]
    txt = say + ": " + same[0]["why"] + (f" (and {len(same) - 1} more like it)" if len(same) > 1 and v != "pass" else "")
    return {"verdict": v, "why": txt, "screws": rows, "how": how}


# ------------------------------------------------------------------ the rest
def _stuck(r, read, x, by) -> dict:
    """Area of `x` within a layer's thickness of what it could be stuck to."""
    from .interior import Columns, _gaps, _overlap
    said = read.body[x].d.get("held")
    layer = float(said.get("layer", LAYER)) if isinstance(said, dict) else LAYER
    acc, best = r.accuracy()[0], (0.0, 0.0, None, math.inf)
    mine = _group(r, x)
    # a component alone, not what travels with it: four magnets that touched nothing passed on the face of the contact they were said to be on
    crew = [i for i in r.groups.get(mine, []) if i != x]
    alone = lambda i, k: Columns.of(r.comps[i].mesh, k, r.frame) if i in r.comps else r.cols(i, k)
    body = {k: alone(x, k).inner() for k in range(3)}
    for o in [*r.solids(but=(mine,)), *crew]:
        near = sure = 0.0
        gap = math.inf
        for k in range(3):
            c, q = body[k], alone(o, k) if o in crew else r.cols(o, k)
            deep = _overlap(c, q)[0]
            for side in (-1, 1):
                g = _gaps(c, q, side)
                if len(g):
                    gap = min(gap, float(g.min()))
                    near = max(near, float((g <= layer).sum()) * c.h ** 2)
                    sure = max(sure, float((g <= layer - acc).sum()) * c.h ** 2)
            if deep > 0:
                gap = 0.0
        best = max(best, (near, sure, o, gap), key=lambda q: (q[0], -q[3]))
    near, sure, o, gap = best
    if near <= 0:
        return {"verdict": "fail", "why": f"no face within {layer:g} mm of it for the {by} to stick to"
                + (f": the nearest is {gap:.1f} mm off, on {o}" if math.isfinite(gap) and o else ""), "area": 0.0}
    v = "pass" if sure > 0 else "warn"
    return {"verdict": v, "area": round(near, 1), "why": f"{near:.0f} mm^2 of it within {layer:g} mm of {o}, to {by} it to"
            + ("" if sure > 0 else f"; none once the parts are {acc:g} mm out")}


def _pressed(r, read, x) -> dict:
    """Interference across `x`, between the two sides of its seat."""
    from .interior import _gaps, _shared
    mine, best = _group(r, x), None
    tol = max(float(read.body[i].d.get("tolerance", 0.2)) for i in r.members(mine) if i in r.comps) if mine in r.groups else r.accuracy()[0]
    for k in range(3):
        c = r.cols(mine, k).inner()
        if not len(c.cell):
            continue
        side, who = {}, {}
        for o in r.solids(but=(mine,)):
            q = r.cols(o, k)
            # how far it stands into the other at each end, else the gap to it
            deep, _ = _shared(c, q)
            for s in (-1, 1):
                g = _gaps(c, q, s)
                on = np.isfinite(g)
                if not on.any():
                    continue
                v = float(np.median(np.where(g[on] <= 0, -deep[on], g[on]))) if (g[on] <= TOUCH).mean() < 0.3 else \
                    -float(np.median(deep[on & (g <= TOUCH)]))
                if v < side.get(s, math.inf):
                    side[s], who[s] = v, o
        if len(side) == 2:
            t = side[-1] + side[1]
            if best is None or t < best[0]:
                best = (t, "xyz"[k], sorted(set(who.values())))
    if best is None:
        return {"verdict": "fail", "why": "nothing on both sides of it to press on"}
    play, k, who = best
    shut = max((-read.band(b, np.eye(3)["xyz".index(k)])[0] for b in who if b in read.body), default=0.0)
    made, band = play - shut, math.hypot(r.accuracy()[0], tol)
    v = "pass" if made + band < 0 else "warn" if made < band else "fail"
    return {"verdict": v, "play": round(play, 3), "why": f"{'interference' if made < 0 else 'play'} of {abs(made):.2f} mm across {k} against "
            f"{', '.join(who)} as made, +-{band:.2f}" + ("" if v == "pass" else ": some pairs grip" if v == "warn" else ": nothing grips")}


def _foamed(r, x) -> dict:
    """A foam strip round `x`: on the two axes across the way it goes in, squeezed on both sides at the worst sizes, and friction enough on it to
    carry the part in a knock (mounts.foam_strip, mounts._KNOCK_G)."""
    from .interior import _gaps
    from .mounts import _KNOCK_G, FRICTION, foam_strip
    mine = _group(r, x)
    tol = max(float(r.comps[i].d.get("tolerance", 0.2)) for i in r.members(mine) if i in r.comps) if mine in r.groups else r.accuracy()[0]
    d = next(b for b in r.bodies() if b.id == x).d
    strip = foam_strip(d.get("held"), r.accuracy()[0], tol)
    T, sides = strip["thickness"], {}
    for k in range(3):
        c = r.cols(mine, k).inner()
        for s in (-1, 1):
            best = None
            for o in r.solids(but=(mine,)):
                g = _gaps(c, r.cols(o, k), s)
                # what a strip lies on: a wall as far off as it was drawn for, not the lip of the hole the part stands in
                g = g[np.isfinite(g) & (g < T) & (g > 0.25 * T)]
                if len(g) * c.h ** 2 >= 2 * T * T and (best is None or len(g) > best[1]):
                    best = float(np.median(g)), len(g), o
            if best:
                sides[k, s] = best
    axes = [k for k in range(3) if (k, -1) in sides and (k, 1) in sides]
    if len(axes) < 2:
        return {"verdict": "fail", "why": f"no wall within the {T:g} mm of its foam strip on two sides each way, so nothing squeezes it"}
    e = 0.5 * math.hypot(r.accuracy()[0], tol)
    sq = [(T - (sides[k, -1][0] + sides[k, 1][0]) / 2) / T for k in axes]
    least, most = min(sq) - e / T, max(sq) + e / T
    area = sum(sides[k, s][1] * r.cols(mine, k).h ** 2 for k in axes for s in (-1, 1))
    held = FRICTION * strip["cfd"] * max(least, 0.0) / 0.25 * 0.9 * area
    mass = sum(float(r.comps[i].d.get("mass") or 0.0) for i in r.members(mine) if i in r.comps) if mine in r.groups else 0.0
    need = mass * 9.81 * _KNOCK_G
    who = ", ".join(sorted({str(q[2]) for q in sides.values()}))
    txt = (f"a {T:g} mm foam strip against {who} is squeezed {100 * least:.0f} to {100 * most:.0f}% at the worst sizes over {area:.0f} mm^2, which holds "
           f"{held:.1f} N by friction; {need:.1f} N throws it out in a knock of {_KNOCK_G:g} g")
    v = "fail" if least <= 0 else "pass" if held >= need and most <= 0.6 else "warn"
    return {"verdict": v, "holds": round(held, 2), "needs": round(need, 2), "why": txt}


def _group(r, x):
    return next((g for g, ids in r.groups.items() if x in ids), x)


def fastenings(r) -> dict:
    """{id: {"by", "verdict", "why", ...}} for every body with `held`; read once per reading. A snap is not read here."""
    if getattr(r, "_fast", None) is None:
        r._fast, read = {}, _Read(r)
        for b in r.bodies():
            by = _by(b.d)
            if not by or by == "snap":
                continue
            if by in _SCREWS:
                got = _screwed(read, b.id, b.d.get("held"))
            elif by in _STUCK:
                got = _stuck(r, read, b.id, by)
            elif by == "press-fit":
                got = _pressed(r, read, b.id)
            elif by == "foam":
                got = _foamed(r, b.id)
            else:
                got = {"verdict": "unmeasured", "why": f"held by {by}, as declared: nothing in the geometry shows it"}
            r._fast[b.id] = {"by": by, **got}
        r._fast_read = read
    return r._fast


def refuted(r, x) -> bool:
    """Is what `x` says holds it not there?"""
    return (fastenings(r).get(x) or {}).get("verdict") == "fail"


def driver_room(r, x, gone_at: dict, frees=None) -> dict | None:
    """Can each screw of `x` be put in and turned? `gone_at`: {body: when it comes off, taking the product apart}; what
    comes off before the first of a screw's own parts is not there when it is driven. `frees(body, there)`: could that body
    come off first after all? None where `x` has no sound screw."""
    f = fastenings(r).get(x) or {}
    rows = [s for s in f.get("screws") or [] if s["verdict"] in ("pass", "warn")]
    if not rows:
        return None
    out = []
    for s in rows:
        line, hr, z0 = s["_line"], s["headRadius"], s["_z0"]
        own = [s["from"], *s["through"], s["into"]]
        t = min(gone_at.get(b, math.inf) for b in own)
        there = [b for b in r._fast_read.body if gone_at.get(b, math.inf) >= t]
        while True:
            hit = [(z, b) for b in there if (z := line.last(b, hr - 0.1, z0 - 0.1)) is not None]
            if not hit:
                out.append((True, None, 0.0))
                break
            z, b = max(hit)
            if b not in own and frees is not None and frees(b, there):
                there = [q for q in there if _group(r, q) != _group(r, b)]
                continue
            out.append((False, b, z0 - z))
            break
    bad = [q for q in out if not q[0]]
    if bad:
        _, b, how = bad[0]
        return {"verdict": "fail", "blocked": len(bad), "of": len(out), "by": b,
                "why": f"{len(bad)} of {len(out)} screws cannot be driven: {b} stands {how:.1f} mm over the head's seat, in the way of the head and driver"}
    return {"verdict": "pass", "blocked": 0, "of": len(out), "why": f"a clear way straight in for the head and driver of each of its {len(out)} screws"}


def _holds(read, s) -> float:
    """N one screw holds along itself: the least of its thread's strip in plastic, the ring under its head sheared through its part, and its own
    proof load (property class 4.8, what a screw is when nobody says; an inch one at the nearest metric pitch)."""
    from .boardscrews import head_shear, screw_area
    from .fasteners import GRADES
    from .jointcap import _SHEAR_OF_TENSILE, _STRIP_AREA
    d, line = s["_d"], s["_line"]
    best = [GRADES["4.8"][1] * screw_area(d)]
    hold = _strength(read, s["into"])
    if hold and not s.get("nut") and not s.get("insert"):
        best.append(_SHEAR_OF_TENSILE * hold * _STRIP_AREA * math.pi * d * s["engaged"])
    under, r = _strength(read, s["from"]), s["holes"][s["from"]]["diameter"] / 2
    web = line.run(s["from"], r + 0.05, s["headRadius"], s["_web"], 0.5)
    if under and web:
        best.append(head_shear(2 * s["headRadius"], web[1] - web[0], _SHEAR_OF_TENSILE * under))
    return min(best)


def _strength(read, b):
    """MPa of `b`'s material, or None."""
    from .materials import material_from_spec
    try:
        return float(material_from_spec(read.body[b].d["material"]).strength)
    except (KeyError, ValueError, TypeError):
        return None


def edges(r, x) -> dict | None:
    """Do the screws of part `x` hold its edges, or does one come up when it is pulled? For each way it can hinge (`_ways`) the pull is on its farthest
    edge, away from what it is screwed to. It tips about the far side of what it lies on, which pulls on the screws by their distance from there; and
    it bends over the last screw, or the last place another body stands over it, by its own section there. It fails where the screws stand in one line and nothing else
    holds it, so that it swings about them, and warns where a corner past three or more holds is weak. {"verdict", "pull": N it takes, "toward"};
    None where it is no part, or its sound screws do not all run one way."""
    import trimesh
    from .interior import Columns, _gaps, _Tri
    f = fastenings(r).get(x) or {}
    read = getattr(r, "_fast_read", None)
    ss = [s for s in f.get("screws") or [] if s["verdict"] in ("pass", "warn")]
    if not ss or read is None or read.body[x].role != "part":
        return None
    a = np.asarray(ss[0]["_a"], float)
    out = -1 if all(s["from"] == x for s in ss) else 1 if all(s["into"] == x for s in ss) else 0                    # the way it would come off
    if not out or any(abs(float(a @ s["_a"])) < 0.99 for s in ss):
        return None
    said = read.body[x].d.get("held")
    pull = float(said.get("pull", PULL)) if isinstance(said, dict) else PULL
    strong = _strength(read, x)
    if strong is None:
        return {"verdict": "unmeasured", "why": "give its `material`: whether its edges stay down when pulled depends on it", "needs": pull}
    T = read.turn(a)
    tri = {b: read.turned(b, a)[0] for b in read.body}
    lo, hi = tri[x][:, :, :2].min(axis=(0, 1)), tri[x][:, :, :2].max(axis=(0, 1))
    h = max(0.2, float((hi - lo).max()) / 150)
    n = ((hi - lo) / h).astype(int) + 3
    frame = {2: (lo[0] - 1.013 * h, lo[1] - 1.029 * h, h, int(n[0]) + 1, int(n[1]) + 1)}
    mine = Columns.of(_Tri(tri[x]), 2, frame)
    at = np.c_[frame[2][0] + h * (mine.cell % frame[2][3]), frame[2][1] + h * (mine.cell // frame[2][3])]
    off = [b for b in read.body if b != x and x not in (read.body[b].d.get("installedOn"), _group(r, b))]
    under = over = np.full(len(mine.cell), np.inf)
    for b in off:
        c = Columns.of(_Tri(tri[b]), 2, frame)
        if len(c.cell):
            under, over = np.minimum(under, _gaps(mine, c, -out)), np.minimum(over, _gaps(mine, c, out))
    face = math.hypot(read.band(x, a)[2], max(read.band(b, a)[2] for b in off))
    rest = at[under <= under.min() + TOUCH]                 # where it lies once the screws are tight
    caught = at[over <= face]                               # where something stands over it, no farther off than two faces are out
    pts, each = np.array([(T @ s["_at"])[:2] for s in ss]), np.array([_holds(read, s) for s in ss])
    flat, worst = tri[x].reshape(-1, 3), None
    mesh = trimesh.Trimesh(flat, np.arange(len(flat)).reshape(-1, 3))
    for u in _ways(np.vstack([pts, caught]), flat[:, :2]):
        end, foot, p = float((flat[:, :2] @ u).max()), float((rest @ u).min()), pts @ u
        last = max(p.max(), float((caught @ u).max()) if len(caught) else -math.inf)
        arm = np.maximum(p - foot, 0.0)
        # a stiff part: the screws share by their distance from the foot, and the farthest gives first
        tips = math.inf if last > p.max() + TOUCH else each.min() * float((arm ** 2).sum()) / max(arm.max() * (end - foot), 1e-9)
        bends = _bends(mesh, u, last, strong) / max(end - last, 1e-9)
        if worst is None or min(tips, bends) < worst[0]:
            worst = min(tips, bends), "tips" if tips < bends else "bends", u, end - last
    # one line of screws and nothing else: the part swings about it, and only the width of the heads is against that
    inline = np.vstack([pts, caught])
    inline = float(np.linalg.svd(inline - inline.mean(axis=0), compute_uv=False, full_matrices=False)[-1]) if len(inline) > 1 else 0.0
    one_line = not len(caught) and inline <= max(s["headRadius"] for s in ss)
    got, how, u, reach = float(worst[0]), worst[1], worst[2], float(worst[3])
    toward = T.T @ np.array([*u, 0.0])
    say = (f"its edge toward {[round(float(v), 2) for v in toward]}, {reach:.0f} mm past " + ("its one screw" if len(ss) == 1 else "the line its screws stand in")
           if one_line else f"its weakest edge, {reach:.0f} mm past the last thing that holds it,")
    why = f"{say} takes {got:.0f} N of pull" + ("" if got >= pull else f" and {pull:g} is asked: " + ("its screws give" if how == "tips" else "it breaks there"))
    all_in = float(each.sum())
    if all_in < pull and not len(caught):                   # pulled straight off: soft plastic and little thread
        return {"verdict": "fail", "pull": round(all_in, 1), "needs": pull, "reach": 0.0, "oneLine": one_line, "toward": None,
                "why": f"pulled straight off it takes {all_in:.0f} N and {pull:g} is asked: {min(s['engaged'] for s in ss):.1f} mm of thread in "
                       f"{ss[0]['into']}, and the weakest screw holds {each.min():.0f} N"}
    return {"verdict": "pass" if got >= pull else "fail" if one_line else "warn", "pull": round(got, 1), "needs": pull, "reach": round(reach, 1),
            "oneLine": one_line, "toward": [round(float(v), 3) for v in toward], "why": why}


def _ways(held, out) -> np.ndarray:
    """The ways a part held at the points `held` comes up: square to each side of their hull, over which it hinges; both ways where they stand in
    one line; square to the sides of the least box round its own outline `out` where there is one alone."""
    from shapely.geometry import MultiPoint
    hull = MultiPoint(held).convex_hull
    if hull.geom_type == "Point" or hull.length < 1.0:
        hull = MultiPoint(out).minimum_rotated_rectangle
    ring = np.asarray((hull.exterior if hull.geom_type == "Polygon" else hull).coords)
    d = np.diff(ring, axis=0)
    u = np.c_[d[:, 1], -d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    mid = ring[:-1].mean(axis=0)
    return u * np.where(((ring[:-1] - mid) * u).sum(axis=1) < 0, -1, 1)[:, None] if hull.geom_type == "Polygon" else np.vstack([u, -u])


def _bends(mesh, u, last, strong) -> float:
    """N mm that bend the part to its strength, up along z, across its section at `last` along `u`."""
    cut = mesh.section([u[0], u[1], 0.0], [u[0] * last, u[1] * last, 0.0])
    if cut is None:
        return math.inf
    to = np.eye(4)
    to[0, :3], to[1, :3], to[2, :3] = (-u[1], u[0], 0.0), (0.0, 0.0, 1.0), (u[0], u[1], 0.0)
    to[2, 3] = -last
    area = first = second = 0.0
    low, high = math.inf, -math.inf
    for g in cut.to_2D(to_2D=to)[0].polygons_full:
        for ring, sign in ((g.exterior, 1.0), *((i, -1.0) for i in g.interiors)):
            p = np.asarray(ring.coords)
            x0, y0, x1, y1 = p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]
            c = x0 * y1 - x1 * y0
            k = sign * math.copysign(1.0, c.sum())
            area, first, second = area + k * c.sum() / 2, first + k * ((y0 + y1) * c).sum() / 6, second + k * ((y0 ** 2 + y0 * y1 + y1 ** 2) * c).sum() / 12
            low, high = min(low, p[:, 1].min()), max(high, p[:, 1].max())
    if area <= 0:
        return math.inf
    mid = first / area
    return strong * (second - area * mid ** 2) / max(high - mid, mid - low)


def rows(r, steps, keep, closed, row, way_out) -> list:
    """The rows of `assembly` for what holds each component, and for the driver of each screw. `steps`: how the product was
    taken apart; `closed`: what already has a row for staying shut."""
    out, gone = [], {}
    for i, s in enumerate(steps):
        for b in r.members(s["take"]):
            gone[b] = i
    for x, q in fastenings(r).items():
        by = q["by"]
        if x not in closed and not (x == keep and closed):
            out.append(row(f"{x}: held by {by}", None, q["verdict"], q["why"], fix="draw what holds it, or say what else does with `held`",
                           fit="held", part=x, case="worst"))
        if by not in _SCREWS:
            continue

        def frees(b, there):
            g = _group(r, b)
            return bool(way_out(r, g, [o for o in r.solids(but=(g,)) if any(m in there for m in r.members(o))]))
        w = driver_room(r, x, gone, frees)
        if w:
            out.append(row(f"{x}: driver", w["of"] - w["blocked"], w["verdict"], w["why"], unit="screws", limit={"min": w["of"]},
                           fix="open the way over the head, or drive it from the other side", fit="room", part=x, case="worst"))
            e = edges(r, x)
            if e:
                out.append(row(f"{x}: edges", e.get("pull"), e["verdict"], e["why"], unit="N", limit={"min": e["needs"]}, fix="a screw, a hook or a tongue "
                               "near that edge", fit="closes", part=x, case="worst"))
        elif q["verdict"] == "unmeasured":
            out.append(row(f"{x}: driver", None, "unmeasured", "no screw found to drive", fit="room", part=x, case="worst"))
    return out
