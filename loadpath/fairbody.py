"""
A generated exterior whose design variables are a smooth body, not a grid
(study `shroud.form: "fair"`; docs/SHROUD.md, "A Class-A exterior").

The default shroud moves a distance field node by node and is surfaced
afterwards, so the waves its steps leave are in the form and no fit removes
them (docs/SURFACE.md). Here every shape the search can reach is smooth:

    X(direction) = sum over l, m of c_lm Y_lm(direction),   l <= DEGREE

each coordinate a series of real spherical harmonics, one closed skin with
every derivative continuous. The coefficients are moved by quadratic
programs with the requirements as linear inequalities at SAMPLES points,
linearised at the last body and repeated until it settles:

- a point of the skin stays `clear` mm from what is concealed, outside the
  interfaces, and round the middle of every loaded region (a load needs
  skin to land on);
- it stays inside the design space. Where an interface sits on a wall of a
  design-space box, that wall is a mounting face: the body runs past it and
  is cut flat there.

The cost is the third derivative on the sphere, ((l - 1)(l + 2))^3 |c|^2:
an ellipsoid is free, so the first body is the one nearest an ellipsoid
that holds everything. The loads then move it as shroud.py's shape steps
do, out where the skin works hardest and in where it idles, through the
same analysis and the same score. A step is taken only if the score falls
AND the body still grades Class A (classa.check), and no step may hollow a
surface that what it holds leaves full (`Mover.keep_full`). So Class A is a limit the
loads work within, and the report's `history` says what the load bought.

Checked against: the sphere's harmonics (orthonormal), and the drone canopy
(tests/test_fairbody.py). Assumed: the outside is one closed body without
holes through it, and any part it must stay clear of can be seen from the room's middle.
What cannot be held that way is refused, never approximated.
"""
from __future__ import annotations

import numpy as np

DEGREE = 9
SAMPLES = (72, 49)               # round the axis, end to end: where a move is read
HOLD = (180, 121)                # and where the requirements are held
ARC = 0.3                        # radians: a hollow is measured as its depth over this much of the body
STRIDE = 0.25                    # of the room's smallest side: the most a body moves between linearisations
EASE = 1.0, 0.1                  # how far the fairness gives way to a load step (0.01 never graded on the canopy)


def harmonics(theta, phi, degree=DEGREE):
    """Real orthonormal spherical harmonics, (n, (degree + 1)^2)."""
    x, s = np.cos(phi), np.sin(phi)
    P = {(0, 0): np.full_like(x, np.sqrt(1 / (4 * np.pi)))}
    for m in range(1, degree + 1):
        P[m, m] = np.sqrt((2 * m + 1) / (2 * m)) * s * P[m - 1, m - 1]
    for m in range(degree):
        P[m + 1, m] = np.sqrt(2 * m + 3) * x * P[m, m]
    for m in range(degree + 1):
        for k in range(m + 2, degree + 1):
            a, b = (4 * k * k - 1) / (k * k - m * m), ((k - 1) ** 2 - m * m) / (4 * (k - 1) ** 2 - 1)
            P[k, m] = np.sqrt(a) * (x * P[k - 1, m] - np.sqrt(b) * P[k - 2, m])
    turn = [np.ones_like(x)] + [np.sqrt(2) * f(m * theta) for m in range(1, degree + 1) for f in (np.cos, np.sin)]
    return np.stack([P[k, abs(m)] * turn[2 * m - 1 if m > 0 else -2 * m]
                     for k in range(degree + 1) for m in range(-k, k + 1)], -1)


def _orders(degree):
    return np.array([k for k in range(degree + 1) for _ in range(2 * k + 1)], float)


class Body:
    """The closed form above: `c` is ((degree + 1)^2, 3) mm, `axis` the
    coordinate its two parameter poles lie on."""

    def __init__(self, c, axis):
        self.c, self.axis = np.asarray(c, float), int(axis)

    @classmethod
    def ellipsoid(cls, centre, half, axis, degree=DEGREE):
        c = np.zeros(((degree + 1) ** 2, 3))
        c[0] = np.asarray(centre) * np.sqrt(4 * np.pi)
        for row, i in ((2, axis), (3, (axis + 1) % 3), (1, (axis + 2) % 3)):
            c[row, i] = half[i] * np.sqrt(4 * np.pi / 3)
        return cls(c, axis)

    def __call__(self, theta, phi):
        """(nt, np, 3) points in mm on a grid (as viewfit.Body)."""
        T, P = np.meshgrid(theta, phi, indexing="ij")
        B = harmonics(T.ravel(), P.ravel(), int(round(len(self.c) ** 0.5)) - 1)
        return (B @ self.c).reshape(len(theta), len(phi), 3)

    def mesh(self, n=(192, 128)):
        """(vertices, faces), outward, closed."""
        X = self(2 * np.pi * np.arange(n[0]) / n[0], np.linspace(0, np.pi, n[1] + 1))
        V = np.vstack([X[:, 1:-1].reshape(-1, 3), X[0, 0], X[0, -1]])
        i, j = np.meshgrid(np.arange(n[0]), np.arange(n[1] - 2), indexing="ij")
        a, b = i * (n[1] - 1) + j, (i + 1) % n[0] * (n[1] - 1) + j
        r = np.arange(n[0]) * (n[1] - 1)
        r1, top, end = np.roll(r, -1), len(V) - 2, n[1] - 2
        F = np.vstack([np.stack([a, a + 1, b + 1], -1).reshape(-1, 3), np.stack([a, b + 1, b], -1).reshape(-1, 3),
                       np.stack([np.full(n[0], top), r, r1], -1), np.stack([np.full(n[0], top + 1), r1 + end, r + end], -1)])
        return V, F

    def sdf(self, points):
        """Signed distance in mm, negative inside, to a mesh of the body."""
        from .closestjit import Grid

        V, F = self.mesh()
        tri = V[F]
        cell = float(np.median(np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1))) * 2
        got = Grid(tri, cell).closest(np.asarray(points, float))
        q, t = got[0], got[1]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        d = np.asarray(points) - q
        return np.linalg.norm(d, axis=1) * np.where((d * n[t]).sum(1) > 0, 1.0, -1.0)

    def solid(self, walls=(), bores=()):
        """The exact body (viewfit.body_faces), cut flat at `walls` and
        through by `bores` (exact OCCT shapes). Every cut has to be made."""
        from .surfacing import sew_solid
        from .viewfit import body_faces

        faces, miss = body_faces(self)
        shape = sew_solid(faces)
        tools = list(bores)
        X = self(np.linspace(0, 2 * np.pi, 49), np.linspace(0, np.pi, 33)).reshape(-1, 3)
        for i, sign, at in walls:
            from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
            from OCP.gp import gp_Pnt
            lo, hi = X.min(0) - 10, X.max(0) + 10
            (hi if sign < 0 else lo)[i] = at
            tools.append(BRepPrimAPI_MakeBox(gp_Pnt(*lo.tolist()), gp_Pnt(*hi.tolist())).Shape())
        if tools:
            from .booleans import cut_together
            shape, rep = cut_together(shape, tools)
            if not rep["ok"] or rep.get("skipped"):
                raise RuntimeError(f"the exterior's openings could not all be cut: {rep}")
        return shape, miss


def _least(H, g, G, h):
    """min x'Hx/2 - g'x with G x >= h (H positive definite), by its dual
    (Lawson and Hanson's least-distance problem). None if nothing fits."""
    from scipy.linalg import cholesky, solve_triangular
    from scipy.optimize import nnls

    U = cholesky(H)
    y0 = solve_triangular(U, g, trans=1)
    A = solve_triangular(U, G.T, trans=1).T
    gap = h - A @ y0
    if gap.max() <= 0:
        return solve_triangular(U, y0)
    f = np.zeros(len(g) + 1)
    f[-1] = 1
    E = np.vstack([A.T, gap / gap.max()])
    u, _ = nnls(E, f, maxiter=50 * E.shape[1])
    r = E @ u - f
    if -r[-1] < 1e-10:
        return None
    return solve_triangular(U, y0 - gap.max() * r[:-1] / r[-1])


class _Point:
    def __init__(self, at):
        self.at = np.asarray(at, float)

    def sdf(self, p):
        return np.linalg.norm(p - self.at, axis=1)


class Holder:
    """What the body must hold (`inside`: (id, shape, clearance mm; `seat`
    round an interface), and the room it has. `walls`: (axis, sign, at) mounting faces it is cut at."""

    def __init__(self, study, conceal, clear, seat=0.0):
        from .shapes import Box, Union

        named = {r.id: r.shape for r in list(study.preserve) + list(study.keep_out)}
        self.lo, self.hi = (np.asarray(v, float) for v in study.bounds())
        room = study.design_space[0] if len(study.design_space) == 1 else Union(study.design_space)
        self.walls = []
        if isinstance(room, Box):
            for r in study.preserve:
                a, b = r.shape.bounds()
                for i in range(3):
                    for sign, at, end in ((-1, self.lo[i], a[i]), (1, self.hi[i], b[i])):
                        if abs(at - end) < 1e-6 and (i, sign, float(at)) not in self.walls:
                            self.walls.append((i, sign, float(at)))
            self.sides = [(i, sign, float(at)) for i in range(3) for sign, at in ((-1, self.lo[i]), (1, self.hi[i]))
                          if (i, sign, float(at)) not in self.walls]
            self.room = None
        else:
            self.room, self.sides = room, []
        self.inside = [(c, named[c], clear) for c in conceal] + [(r.id, r.shape, seat) for r in study.preserve]
        for case in study.load_cases:
            for load in case.loads:
                shape = load.shape if load.shape is not None else named.get(load.region)
                if shape is not None:
                    at = np.mean(shape.bounds(), axis=0)
                    if float(room.sdf(at[None])[0]) < 0:
                        self.inside.append((f"the middle of {case.name}'s load", _Point(at), 0.0))
        def beyond(shape):                                       # wholly past a mounting face: cut away anyway
            a, b = shape.bounds()
            return any((a[i] if sign > 0 else -b[i]) >= sign * at - 1e-6 for i, sign, at in self.walls)

        self.outside = [(r.id, r.shape) for r in study.keep_out
                        if r.id not in conceal and not getattr(r, "bore", True) and not beyond(r.shape)]
        self.axis = int(np.argmax(self.hi - self.lo))

    def past(self, X):
        """Points beyond a mounting face: cut away, so free."""
        out = np.zeros(len(X), bool)
        for i, sign, at in self.walls:
            out |= sign * (X[:, i] - at) > 0
        return out

    def _entry(self, shape, X):
        """Where rays from the room's middle to X go into a shape (sphere
        traced), and which do."""
        c = (self.lo + self.hi) / 2
        far = np.linalg.norm(X - c, axis=1)
        d, t = (X - c) / far[:, None], np.zeros(len(X))
        for _ in range(60):
            t += np.maximum(shape.sdf(c + t[:, None] * d), 0.0)
        on = (t < far) & (shape.sdf(c + t[:, None] * d) < 1e-2)
        return (c + t[:, None] * d)[on], on

    def slack(self, X):
        """(name, slack mm (negative: broken), unit direction that adds to
        it) for every requirement, at the points X."""
        def away(shape, h=1e-4):
            g = np.stack([shape.sdf(X + h * e) - shape.sdf(X - h * e) for e in np.eye(3)], -1)
            return g / np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]

        for name, shape, clear in self.inside:
            yield name, shape.sdf(X) - clear, away(shape)
        cut = self.past(X)
        for name, shape in self.outside:
            s, d = shape.sdf(X), away(shape)
            # seen from the body's middle, a point behind it has swallowed it: that point has to
            # come back over the face its ray went in by
            at, on = self._entry(shape, X)
            if on.any():
                n = np.stack([shape.sdf(at + 1e-4 * e) - shape.sdf(at - 1e-4 * e) for e in np.eye(3)], -1)
                n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
                s[on], d[on] = ((X[on] - at) * n).sum(1), n
            yield name, np.where(cut, np.inf, s), d
        for i, sign, at in self.sides:
            yield "the design space", sign * (at - X[:, i]), np.tile(-sign * np.eye(3)[i], (len(X), 1))
        if self.room is not None:
            yield "the design space", -self.room.sdf(X), -away(self.room)


class Mover:
    def __init__(self, holder, degree=DEGREE):
        self.holder = holder
        nt, nph = SAMPLES
        T, P = np.meshgrid(2 * np.pi * np.arange(nt) / nt, np.pi * (np.arange(nph) + 0.5) / nph, indexing="ij")
        self.theta, self.phi, self.shape = T.ravel(), P.ravel(), T.shape
        self.B = harmonics(self.theta, self.phi, degree)
        T, P = np.meshgrid(2 * np.pi * np.arange(HOLD[0]) / HOLD[0], np.linspace(0, np.pi, HOLD[1]), indexing="ij")
        self.A = harmonics(T.ravel(), P.ravel(), degree)
        self.full = None                                         # where the outside must not be hollowed (`keep_full`)
        # second derivatives along four parameter directions, over ARC radians
        e = 1e-3 * ARC
        self.bends = [(harmonics(self.theta + e * a, self.phi + e * b, degree) + harmonics(self.theta - e * a, self.phi - e * b, degree)
                       - 2 * self.B) * 0.5e6 for a, b in ((1, 0), (0, 1), (1, 1), (1, -1))]
        k = _orders(degree)
        self.rough = np.where(k < 2, 1e-3, ((k - 1).clip(0) * (k + 2)) ** 3)   # (1e-3: only keeps the program definite)

    def frame(self, body):
        """Points, outward unit normals and each sample's share of the area."""
        X, h = self.B @ body.c, 1e-4
        degree = int(round(len(body.c) ** 0.5)) - 1
        dt = (harmonics(self.theta + h, self.phi, degree) - harmonics(self.theta - h, self.phi, degree)) @ body.c / (2 * h)
        dp = (harmonics(self.theta, self.phi + h, degree) - harmonics(self.theta, self.phi - h, degree)) @ body.c / (2 * h)
        N = np.cross(dp, dt)
        a = np.linalg.norm(N, axis=1)
        return X, N / a[:, None], a / a.sum()

    def _hollow(self, body):
        """How far each sample's surface rises over its tangent plane ARC
        away in four directions (the second fundamental form, so linear in
        the coefficients once the normal is held), mm: positive is hollow."""
        N = self.frame(body)[1]
        return N, np.stack([(N * (D @ body.c)).sum(1) for D in self.bends])

    def keep_full(self, body):
        """From here on the surface stays full wherever `body`, shaped by
        what it holds alone, is. Pulling the skin in to save area otherwise
        lets a roof sag between the corners that hold it up: 1.2 mm on the
        drone canopy, which the zebra showed and the grade allows."""
        self.full = self._hollow(body)[1] <= 0

    def energy(self, body):
        return float((self.rough[:, None] * body.c ** 2).sum())

    def settle(self, body, move=None, ease=1.0, rounds=60, tolerance=2e-3):
        """The fairest body that meets every requirement or, with `move`
        (mm along the normal at each sample), the best trade of that move
        against fairness. It ends on a body that holds everything to
        `tolerance` mm at every sample; None if `rounds` were not enough."""
        n = len(self.rough)
        H, g = np.diag(np.tile(self.rough, 3)), np.zeros(3 * n)
        if move is not None:
            X0, N, share = self.frame(body)
            size = max(float((share * move ** 2).sum()), 1e-12)
            H *= ease * size / max(self.energy(body), 1e-12)
            J = (N[:, :, None] * self.B[:, None, :]).reshape(len(X0), -1)
            H += J.T @ (share[:, None] * J)
            g += J.T @ (share * ((N * X0).sum(1) + move))
            # sliding along itself changes no shape: only enough to keep it from drifting
            slide = 1e-2 * self.B.T @ (share[:, None] * self.B)
            for i in range(3):
                H[i * n:(i + 1) * n, i * n:(i + 1) * n] += slide
            g += (slide @ body.c).T.ravel()
        c = body.c
        reach = STRIDE * float((self.holder.hi - self.holder.lo).min())
        moved = np.inf
        for _ in range(rounds + 1):
            X = self.A @ c
            rows, need, worst = [], [], (np.inf, "")
            for name, s, d in self.holder.slack(X):
                worst = min(worst, (float(s.min()), name))
                near = np.argsort(s)[:400]
                near = near[np.isfinite(s[near])]
                rows.append((d[near][:, :, None] * self.A[near][:, None, :]).reshape(len(near), -1))
                need.append((d[near] * X[near]).sum(1) - s[near])
            if self.full is not None:
                at = Body(c, body.axis)
                N, rise = self._hollow(at)
                free = self.holder.past(self.B @ c)
                for D, r, full in zip(self.bends, rise, self.full):
                    ask = np.flatnonzero(full & ~free)
                    near = ask[np.argsort(-r[ask])[:200]]
                    worst = min(worst, (float(-r[near[0]]), "a full surface"))
                    rows.append((-N[near][:, :, None] * D[near][:, None, :]).reshape(len(near), -1))
                    need.append(np.zeros(len(near)))
            if worst[0] >= -tolerance and moved < 50 * tolerance:
                return Body(c, body.axis)
            x = _least(H, g, np.vstack(rows), np.concatenate(need))
            if x is None:
                raise ValueError(f"shroud.form fair: no smooth closed body holds everything in the design space "
                                 f"(at {worst[1]}, {-worst[0]:.2f} mm short): give it room, or drop `form`")
            new = x.reshape(3, n).T
            moved = float(np.linalg.norm(self.A @ (new - c), axis=1).max())
            # the requirements were straightened at the last body: no further than they can be trusted
            c = c + min(1.0, reach / max(moved, 1e-12)) * (new - c)
        return None

    def first(self):
        """The fairest body that holds everything. What must stay outside is
        brought in second: the start swallows the whole room, neighbours too,
        and from there no straight line leads out of one."""
        h = self.holder
        half = (h.hi - h.lo) * np.sqrt(3) / 2                    # an ellipsoid round the whole room
        out, h.outside = h.outside, []
        body = self.settle(Body.ellipsoid((h.lo + h.hi) / 2, half, h.axis, int(round(len(self.rough) ** 0.5)) - 1))
        h.outside = out
        if body is not None and out:
            body = self.settle(body)
        if body is None:
            raise ValueError("shroud.form fair: the smooth body did not settle: give it room, or drop `form`")
        return body


def grade(body):
    from . import classa
    from .surfacing import sew_solid
    from .viewfit import body_faces

    r = classa.check(sew_solid(body_faces(body)[0]))
    return r["class"], r["counts"]


def grow(study, conceal, clear, seat, read, rounds, step, emit=None):
    """The body and its report. `read`: shroud._SkinRead, the analysis the
    grid form's shape steps use."""
    holder = Holder(study, conceal, clear, seat)
    mover = Mover(holder)
    body = mover.first()
    mover.keep_full(body)
    cls, counts = grade(body)
    if cls == "none":
        raise ValueError(f"shroud.form fair: the smoothest body that holds everything is not Class A "
                         f"({counts['wiggleFaces']} of {counts['faces']} faces wave): give it room, or drop `form`")
    room_at = read.room

    def evaluate(b):
        ev = read.evaluate(np.maximum(b.sdf(read.centres), room_at))
        ev["J"] = read.score(ev)
        return ev

    cur = evaluate(body)
    keep = ("J", "compliance", "skinVolume")
    history = [{"round": 0, "class": cls, "energy": mover.energy(body), **{k: cur[k] for k in keep}}]
    refused, h, eases = 0, step, EASE
    for r in range(1, rounds + 1):
        X, N, _ = mover.frame(body)
        V, cells = read.share(cur, X)
        tried = []
        for q in (0.3, 0.6, 0.9, 1.0):          # (1: in everywhere, least where the skin works hardest)
            move = h * np.clip(V - np.quantile(cells, q), -1.0, 1.0)
            move[holder.past(X)] = 0.0
            for ease in eases:
                b = mover.settle(body, move, ease, rounds=12)
                if b is None:
                    continue
                ev = evaluate(b)
                if ev["J"] < cur["J"] * (1 - 2e-3):
                    tried.append((ev["J"], q, ease, b, ev))
        took = None
        for J, q, ease, b, ev in sorted(tried, key=lambda t: t[0]):
            got, _ = grade(b)
            if got != "none":
                took = b, ev, q, ease, got
                break
            refused += 1
        if emit:
            emit({"stage": "shroud-fair", "round": r, "taken": took is not None})
        if took is None:
            if h <= 0.3 * step:
                break
            h *= 0.5
            continue
        body, cur, q, ease, cls = took
        history.append({"round": r, "quantile": q, "ease": float(ease), "step": h, "class": cls,
                        "energy": mover.energy(body), **{k: cur[k] for k in keep}})
    X = body.mesh()[0]
    X = X[~holder.past(X)]
    short = {}
    for name, s, _ in holder.slack(X):
        short[name] = min(short.get(name, np.inf), float(s.min()))
    return body, holder, {"class": cls, "faces": counts["faces"], "history": history, "refusedForSurface": refused,
                          "slack": {k: v for k, v in short.items() if np.isfinite(v)},
                          "mountingFaces": [list(w) for w in holder.walls],
                          "targetCompliance": read.target}


def of(study):
    """The Body and mounting faces a study's design space was sampled from
    (shroud form "fair"), or None."""
    from .shapes import GridSDF

    room = study.design_space[0] if len(study.design_space) == 1 else None
    if not isinstance(room, GridSDF) or room.body is None:
        return None
    return room.body


def skin_of(study, skin):
    """The skin's thickness in mm: how far its inner side is off the body."""
    V = of(study)[0].mesh((48, 32))[0]
    return float(np.median(skin.inner.sdf(V[np.abs(skin.outer.sdf(V)) < 0.25])))


BAND = 0.5                       # of the skin: what of it the exact outside replaces


def _man(V, F):
    import manifold3d as m3d

    return m3d.Manifold(m3d.Mesh(np.asarray(V, np.float32), np.asarray(F, np.uint32)))


def finished_solid(study, part, faces, thickness):
    """A finished part (its mesh) as a solid whose outside is the exact
    body: the body cut at its mounting faces, the mesh's own inside surface
    as one inner shell for each cavity (planar facets, about `faces` in
    all), then every bore and opening of the skin, whatever its shape, cut
    through both. Returns (solid, report).

    Outside and inside are told apart by depth: the outer BAND of the skin
    is the body's, where the mesh is the same surface sampled on the grid,
    and what the mesh leaves empty below it is cavity. An opening the mesh
    has and neither makes would come out closed by that
    band: found by the mesh's empty area half way down it, and refused."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from . import booleans
    from .step import _exact

    body, walls = of(study)
    band = BAND * thickness
    V, F = body.mesh((384, 256))
    n = _normals(V, F)

    def shrunk(depth, off=None, of=(V, F, n)):
        """The body `depth` in from its skin and `off` from its mounting faces."""
        off = depth if off is None else off
        m = _man(of[0] - depth * of[2], of[1])
        for i, sign, at in walls:
            normal = np.zeros(3)
            normal[i] = -sign
            m = m.trim_by_plane(tuple(normal), -sign * at + off)
        return m

    P = _man(part.vertices, part.faces)
    bores = [r.shape for r in study.keep_out if getattr(r, "bore", True) and getattr(r, "cuts", True)]
    skin = next(r.shape for r in study.preserve if r.id == "skin")
    # the design may cross an opening in the skin; only one it left clear is cut
    outer = shrunk(0.0) - shrunk(band)
    for x in _openings(skin):
        if (x.to_manifold() ^ outer ^ P).volume() / band < 1.0:              # mm^2
            bores.append(x)
    cut = [b.to_manifold() for b in bores]
    empty = shrunk(band) - P
    # the skin and the mounting faces each looked at clear of the edge they
    # share: it is sharp on the body and the grid rounds it off by a cell
    a, b = 0.45 * band, 0.55 * band
    layers = [shrunk(a, thickness) - shrunk(b, thickness)] + ([shrunk(thickness, a) - shrunk(thickness, b)] if walls else [])
    holes = []
    for layer in layers:
        layer -= P
        for c in cut:
            layer -= c
        holes += layer.decompose()
    holes = [h for h in holes if h.volume() / (0.1 * band) > 1.0]        # mm^2
    if holes:
        at = np.mean(np.reshape(holes[0].bounding_box(), (2, 3)), axis=0).round(1).tolist()
        raise RuntimeError(f"{len(holes)} opening(s) through the skin that no bore makes (one at {at})")
    light = body.mesh((96, 64))               # (what it bounds is out of sight, and each facet is a face to cut)
    cavities = _cavities(empty, bores, shrunk(SKIN * thickness, of=(*light, _normals(*light))), faces, thickness ** 3)
    solid, miss = body.solid(walls)
    shells, kept = [], 0.0
    for m in cavities:
        kept += float(m.volume)
        shells.append(_shell(m))
    outer = TopExp_Explorer(solid, TopAbs_SHELL)
    make = BRepBuilderAPI_MakeSolid(TopoDS.Shell(outer.Current()))
    for s in shells:
        make.Add(TopoDS.Shell(s.Reversed()))
    solid = make.Solid()
    before = booleans.volume(solid)
    if bores:
        solid, rep = booleans.cut_together(solid, [_exact(x, faces) for x in bores])
        if not rep["ok"] or rep.get("skipped"):
            raise RuntimeError(f"a bore could not be cut: {rep}")
    return solid, {"cavities": len(cavities), "splineMissMm": miss, "cavityVolume": kept, "uncutVolume": before}


SKIN = 0.85                      # of the skin: how deep a cut's walls are the exact shape's (the grid's own skin is this thick)
SIMPLER = 0.01                   # mm: what a cavity's facets may move to be fewer (the grid that made them is 0.6)
APART = 0.05                     # mm: how far a cavity's facets are kept off a bore's exact wall


def _wider(shape, by=None):
    """A shape grown by `by` (APART) all round, facetted (what the exact cut is kept clear by)."""
    import manifold3d as m3d

    from .shapes import Cylinder, Union

    by = APART if by is None else by
    if isinstance(shape, Union):
        return m3d.Manifold.batch_boolean([_wider(s, by) for s in shape.shapes], m3d.OpType.Add)
    if isinstance(shape, Cylinder) and shape.r_inner == 0:
        a = by * shape.axis
        return Cylinder(shape.p0 - a, shape.p1 + a, shape.r + by).to_manifold()
    return shape.to_manifold().minkowski_sum(m3d.Manifold.cube((2 * by,) * 3, True))


def _open_below(shape, wide, under, empty):
    """The part of a cut's hole that has air beside it: what of `wide` lies
    under the skin (`under`), less every stretch along the cut with material
    all round it (a screw down a boss), which is left for the exact cut. A
    shape with no axis of its own is taken along the one that leaves most."""
    # (a little wider again, to overlap that air: two walls that only touch keep a film between them)
    hole = _wider(shape, APART + 2 * SIMPLER) ^ under
    if hole.is_empty():
        return hole
    ring = (_wider(shape, 0.3) - wide) ^ under
    beside = (ring ^ empty).decompose()
    own = getattr(shape, "axis", None)
    best = None
    for axis in np.eye(3) if own is None else [np.asarray(own, float)]:
        spans = [np.asarray(c.to_mesh().vert_properties)[:, :3] @ axis for c in beside if c.volume() > 1e-3]
        air, at = [], -np.inf                # stretches with air beside them, joined where they overlap
        for lo, hi in sorted((float(v.min()), float(v.max())) for v in spans):
            if lo > at:
                air.append([lo, hi])
            air[-1][1] = at = max(at, hi)
        parts = [hole.trim_by_plane(tuple(axis), lo - APART).trim_by_plane(tuple(-axis), -hi - APART) for lo, hi in air]
        if best is None or sum(p.volume() for p in parts) < sum(p.volume() for p in best):
            best = parts
    return _joined(best)


def _joined(parts):
    import manifold3d as m3d

    return m3d.Manifold.batch_boolean(list(parts), m3d.OpType.Add) if len(parts) else m3d.Manifold()


def _cavities(empty, shapes, under, faces, least):
    """What the mesh leaves empty, as closed meshes of about `faces` facets
    in all, none of which lies in a wall of the `shapes` to be cut through
    them afterwards (the mesh's facetted copy of the same wall left
    OpenCascade with none, two or three solids). Each cut's own hole is
    filled APART wider, and opened again that wide where it runs through air
    below the skin, so its walls through the skin are the exact cut's.
    Bodies under `least` mm^3 are dropped."""
    from .step import _decimate, _mesh_of

    wide = [_wider(x) for x in shapes]
    empty = empty - _joined(wide)
    empty = empty + _joined([_open_below(x, w, under, empty) for x, w in zip(shapes, wide)])
    bodies = [c.simplify(SIMPLER) for c in empty.decompose() if c.volume() > least]
    total = sum(c.num_tri() for c in bodies)
    return [_decimate(_mesh_of(c), max(int(faces * c.num_tri() / total), 200)) for c in bodies]


def _openings(skin):
    """What the skin is left open by (skin.openings), as shapes."""
    from .shapes import Union

    inner = skin.inner
    return list(inner.shapes[1:]) if isinstance(inner, Union) else []


def _normals(V, F):
    n = np.zeros_like(V)
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3):
        np.add.at(n, F[:, i], f)
    return n / np.linalg.norm(n, axis=1)[:, None]


def _shell(mesh):
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer

    from .step import _faceted1

    return TopExp_Explorer(_faceted1(mesh), TopAbs_SHELL).Current()
