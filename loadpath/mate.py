"""
Loads that come through a stiff body: the part meets the body where the load
wants material, and nowhere it does not (`loads[].mate`).

A force written on a region is a uniform traction on all of it, so every bit
of the region has to be part: the optimizer pins the face solid, or the study
draws a pad there, and the plate is delivered whether or not anything behind
it carries load. That is right for a pressure or a shelf's goods. It is wrong
for a bought body on the face (a bike light under its mount, a motor on a
flange): the body is stiff, and hands its force to the part wherever the two
touch. The handlebar mount's light pad came out as a 2 mm plate with bare
corners past the body for this reason alone.

With `"mate": [x, y, z]` (the way from the part into the body) the region is
room for contact:

- in the optimizer no cell of the region is pinned. Its nodes sit on the body
  (`body_springs`): square to the face they move as a stiff plate, free to
  shift and tip as one, and along it as a soft skin (a pad, a tape, friction)
  a hundredth of the print's stiffness. The load is on all of them, so the
  body hands it to wherever the design has material, and the size and place
  of the contact are traded against the rest of the part by the same strain
  energy. A small foot tips under the plate, a wide one weighs;
- the checks put the load's force and moment on the part of the region the
  delivered part fills, by area: along the face an even push and a turn,
  square to it a pressure that falls off linearly across the contact, as
  under a rigid footing. When the force's line crosses the region the body
  sits there by itself, so it only presses (or, hung, only pulls): there is
  no pressure where it would lift (`pushes_only`).

The delivered part ends flat on the face: no design cell reaches into the
body, so the last one stops up to a cell short of it, and the surface is run
on along the normal and cut there (`carry_to_face`).

How much contact is enough is the joint's to say, not the part's: the checks
leave stress at a contact out, and a bike light passed at a safety factor of
45 on two slivers. `contacts` reads the face the delivered mesh gives the body
(within CONTACT_FLAT of flat), the pull and shear the joint takes there as
under a rigid footing, and its safety factor on `mateStrength` (MPa: glue, a
tape; TAPE is a structural foam tape's). Without one the joint is taken to be
as strong as the part. The goal's safety factor holds for it too.

The optimizer that holds limits and minimizes mass (constrained.py) holds
that joint as one of them (`Joint`, constrained.Limits.joint): the same rigid
footing, on the design's own last cells under the face. Stress is left out at
a contact, so with no such limit it took the contact for free: a hung body on
a 60 x 36 mm face was held by 6 cells of 240, 3.2 times over what its tape
takes; with it, by 34, inside the limit. The search has no limits and prices
contact by stiffness alone, so it does not see a resting body tip, and
goal.method auto always tries the limits there (a shelf bracket: 32 g from the
search, 19.6 g from the limits). Where the joint holds the body auto keeps the
search's part: the limits get a lighter one (the handlebar mount's 52 g to
some 38 g on a coarse grid), but a part this far from its strength comes out
of them with stray prongs that carry nothing. goal.method "constrained" still
asks for it.

A body that only rests there (no `mateStrength`) has to stay put on what the
part gives it: where the load's line passes beside the contact it tips, and
the joint's safety factor is 0. A shelf bracket passed at 16 g on four tips
inboard of its load, held by a pull nothing there could give.

Assumed: a body pulled off the face is held to the contact evenly (bonded or
strapped), and one whose load would tip it off the whole face, or points along
it or any way, is held both ways (screwed). The checks give the part none of
the body's stiffness, the safe side of the two.

Tried and dropped (2026-12-31). The body as a block of stiff cells: feet apart
on it used it as a chord of their truss, and a shelf bracket that was fine
with it read SF 0.6 without. The checks' footing pressure as the optimizer's
load, moving with the design: contact costs nothing there, so it shrank to
points, and the handlebar mount held its light on two bare tips.
"""
from __future__ import annotations

import dataclasses

import numpy as np

__all__ = ["FACE_FILM", "TAPE", "Mated", "body_kept_out", "body_springs", "carry_to_face", "contact_report", "contacts",
           "expand_mates", "joint_holds", "joints", "mate_centre", "mated_faces", "mated_loads", "parse_mate", "pushes_only", "rolled_rim"]

# the body as a plate: PLATE_CELLS thick, PLATE times the print's modulus (metal on plastic: steel on PA12 is 120,
# aluminium 40); along the face, its skin's share of the print's
PLATE, PLATE_CELLS, SKIN = 50.0, 2, 0.01
# MPa: 3M VHB 5952 (1.1 mm acrylic foam tape), typical normal tensile strength, data sheet of October 2022
# (its overlap shear is 0.55); short loads at room temperature
TAPE = 0.48
# mm: how flat a contact is read (what a tape's foam or a glue line fills)
CONTACT_FLAT = 0.2
# mm: a loaded face is a film this thick, a face and not a plate
FACE_FILM = 0.1


def expand_mates(d: dict, base_dir=None) -> dict:
    """A mated load on a preserved pad: the pad becomes design space (room
    for contact) and the load acts on its face toward the body, a film
    FACE_FILM thick. Bosses and rings a bolt needs are preserved on their own
    and stay."""
    import copy

    from .shapes import shape_from_spec

    pads = {r.get("id"): r for r in d.get("preserve") or [] if isinstance(r, dict)}
    on = [(ci, li, ld) for ci, c in enumerate(d.get("loadCases") or []) if isinstance(c, dict)
          for li, ld in enumerate(c.get("loads") or []) if isinstance(ld, dict)]
    trim = {ld["region"] for _, _, ld in on if ld.get("mate") is not None and ld.get("region") in pads}
    if not trim:
        return d
    for rid in sorted(trim):
        other = [f"loadCases[{ci}].loads[{li}]" for ci, li, ld in on if ld.get("region") == rid and ld.get("mate") is None]
        other += [f"supports[{i}]" for i, s in enumerate(d.get("supports") or [])
                  if isinstance(s, dict) and s.get("region") == rid]
        if other:
            raise ValueError(f"preserve {rid!r}: a load with `mate` makes it room for contact, not a drawn shape, and "
                             f"{other[0]} still acts on all of it: give that one a mate or a shape of its own")
    d = copy.deepcopy(d)
    ds = d.get("designSpace")
    d["designSpace"] = (list(ds) if isinstance(ds, list) else [ds]) + [pads[r]["shape"] for r in sorted(trim)]
    d["preserve"] = [r for r in d["preserve"] if r.get("id") not in trim]
    for ci, c in enumerate(d["loadCases"]):
        for li, ld in enumerate(c.get("loads") or []):
            if ld.get("region") not in trim:
                continue
            spec = pads[ld.pop("region")]["shape"]
            n = parse_mate(ld, f"loadCases[{ci}].loads[{li}]", False, str(ld.get("distribution", "uniform")), None)
            ld["shape"] = {"type": "intersect", "shapes": [spec, _film(shape_from_spec(spec, base_dir), n)]}
    return d


def _film(shape, n) -> dict:
    """A box spec holding the last FACE_FILM mm of `shape` the way of `n`."""
    lo, hi = (np.asarray(v, float) for v in shape.bounds())
    c, size = 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    # how far the shape reaches that way: its own surface, met from outside
    # (the bounds' corner overshoots a turned box)
    grid = np.stack(np.meshgrid(*[np.linspace(a, b, 25) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    p = grid + ((c - grid) @ n + size)[:, None] * n
    for _ in range(60):
        p = p - np.maximum(shape.sdf(p), 0.0)[:, None] * n
    s = (p - c) @ n
    near = shape.sdf(p) < 1e-3
    if not near.any():
        raise ValueError("mate: no face of the pad looks that way")
    top = c + (float(s[near].max()) - 0.5 * FACE_FILM) * n
    return {"type": "box", "center": top.tolist(), "size": [2 * size, 2 * size, FACE_FILM],
            "axes": [e1.tolist(), np.cross(n, e1).tolist()]}


def parse_mate(ld: dict, label: str, in_keepout: bool, distribution: str, spread) -> np.ndarray:
    v = ld["mate"]
    if isinstance(v, str):
        s = v.strip().lower()
        if s.lstrip("+-") not in ("x", "y", "z") or len(s) > 2:
            raise ValueError(f"{label}.mate is the way from the part into the body: '-z' or a vector [x, y, z]")
        out = np.zeros(3)
        out["xyz".index(s[-1])] = -1.0 if s[0] == "-" else 1.0
    else:
        out = np.asarray(v, float).reshape(-1)
        if out.shape != (3,) or not np.all(np.isfinite(out)) or not np.any(out):
            raise ValueError(f"{label}.mate is the way from the part into the body: '-z' or a vector [x, y, z]")
    if in_keepout or distribution != "uniform":
        raise ValueError(f"{label}: mate is for a body on a face; in a bore use distribution 'bearing'")
    s = ld.get("mateStrength")
    if s is not None and not (isinstance(s, (int, float)) and s > 0):
        raise ValueError(f"{label}.mateStrength is what the joint to the body takes, MPa")
    return out / np.linalg.norm(out)


def mated_loads(study) -> dict:
    """{(case, load): Load} of the loads that come through a body."""
    return {(ci, li): ld for ci, c in enumerate(study.load_cases) for li, ld in enumerate(c.loads)
            if getattr(ld, "mate", None) is not None}


def joint_holds(study) -> bool:
    """Whether some body is held by its joint (a tape, glue, screws) rather than resting where its load presses it."""
    return any(ld.mate_strength is not None or ld.direction is not None or not pushes_only(study, ld)
               or float(ld.force @ ld.mate) >= 0 for ld in mated_loads(study).values())


def _shape(study, ld):
    return ld.shape if ld.shape is not None else study.region_shape(ld.region)[0]


def mate_centre(study, ld) -> np.ndarray:
    """Where the force acts: the middle of the region as drawn (spec's `at` measures from the same point)."""
    lo, hi = _shape(study, ld).bounds()
    return 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))


def body_kept_out(study, mates, centers, pitch, taken) -> None:
    """Refuse a body whose place the part can grow into: the load would land
    inside the part. `taken`: the grid's cells that can be part."""
    for key, ld in mates.items():
        sh = _shape(study, ld)
        d = 1.5 * pitch * ld.mate
        lo, hi = (np.asarray(v, float) + d for v in sh.bounds())
        idx = np.flatnonzero(np.all((centers >= lo - pitch) & (centers <= hi + pitch), axis=1))
        idx = idx[sh.sdf(centers[idx] - d) <= 0.5 * pitch]
        if len(idx) and taken[idx].mean() > 0.5:
            raise ValueError(f"loadCases[{key[0]}].loads[{key[1]}].mate points where the part may still be: it is the "
                             "way out of the part, into the body the load comes through. Keep that body out (keepOut)")


def mated_faces(study) -> list:
    """[(shape, the point of the face over the shape's middle, the way into
    the body)], each once. Assumed flat: the face is where the shape ends on
    the body's side."""
    out, seen = [], set()
    for ld in mated_loads(study).values():
        sh, top, way = _face_of(study, ld)
        key = tuple(np.round(np.r_[top, way, np.ravel(sh.bounds())], 6))
        if key not in seen:
            seen.add(key)
            out.append((sh, top, way))
    return out


def _face_of(study, ld):
    sh, way, mid = _shape(study, ld), np.asarray(ld.mate, float), mate_centre(study, ld)
    lo, hi = (np.asarray(v, float) for v in sh.bounds())
    t = np.linspace(0.0, 0.5 * np.linalg.norm(hi - lo), 400)
    inside = sh.sdf(mid + t[:, None] * way) <= 0
    return sh, mid + (t[inside].max() if inside.any() else 0.0) * way, way


def carry_to_face(grid, active, origin, pitch, faces):
    """The density field with what the design has just under each mated face
    run on to it and one cell past. `active`: the grid's design cells. A cell
    that is none of them takes the first one behind it, if that is the layer
    the face cuts (a hole under the face stays open)."""
    out = grid.copy()
    idx = np.argwhere(~active)
    centers = origin + (idx + 0.5) * pitch
    for sh, top, way in faces:
        h = (centers - top) @ way
        near = np.flatnonzero((h > -1.5 * pitch) & (h < pitch))
        foot = centers[near] - (h[near, None] + 1e-3) * way
        near = near[sh.sdf(foot) < 0.5 * pitch]
        todo = np.ones(len(near), bool)
        for s in np.arange(0.5, 3.0, 0.25):
            at = centers[near] - s * pitch * way
            ijk = np.floor((at - origin) / pitch).astype(int)
            ok = todo & np.all((ijk >= 0) & (ijk < grid.shape), axis=1) & (h[near] - s * pitch > -2.0 * pitch)
            ok[ok] = active[tuple(ijk[ok].T)]
            to = tuple(idx[near[ok]].T)
            out[to] = np.maximum(out[to], grid[tuple(ijk[ok].T)])
            todo &= ~ok
    return out


def carry_to_bore(grid, active, drawn, origin, pitch, bores):
    """The density field with what the design has beside a held or loaded keep-out (a bore, a pin,
    a screw) that no drawn boss lines run on into it, for the exact cut to end it on the keep-out's own surface. A cell a
    keep-out touches at all is air on the grid, so a member that carries into a bore nobody drew a
    boss round stopped up to a cell short of it, and nothing touched the pin. The
    value is the cell's straight out from the keep-out."""
    out = grid.copy()
    idx = np.argwhere(~active)
    centers = origin + (idx + 0.5) * pitch
    boss = origin + (np.argwhere(drawn) + 0.5) * pitch
    for sh in bores:
        d = sh.sdf(centers)
        near = np.flatnonzero((d > -pitch) & (d < pitch))
        if not len(near) or (len(boss) and sh.sdf(boss).min() < pitch):
            continue        # (lined by a drawn boss: that is what bears, domain._region_nodes)
        p, e = centers[near], 0.25 * pitch
        g = np.stack([sh.sdf(p + e * u) - sh.sdf(p - e * u) for u in np.eye(3)], axis=1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        todo = np.ones(len(near), bool)
        # (a cell is clear of the keep-out when its centre is half a cell's diagonal off it)
        for s in np.arange(0.5, 3.0, 0.25):
            ijk = np.floor((p + s * pitch * g - origin) / pitch).astype(int)
            ok = todo & np.all((ijk >= 0) & (ijk < grid.shape), axis=1) & (d[near] + s * pitch < 2.0 * pitch)
            ok[ok] = active[tuple(ijk[ok].T)]
            src = tuple(ijk[ok].T)
            to = tuple(idx[near[ok]].T)
            out[to] = np.maximum(out[to], grid[src])
            todo &= ~ok
    return out


def rolled_rim(pts, shape, step, faces, r, dk, solid, pitch):
    """How far each point of a fine grid stands past the surface the contact
    may have (-inf away from the faces): over a face up to a step past it
    (the exact cut ends it there), at the face's edge on its plane, and over
    the next `r` mm round it rolled off with that radius. Past that the bound
    rises again at 45 degrees and lets go. Only at a face a keep-out ends
    (`dk`: the signed distance to them): one the design space ends is flat
    already, and may run on flat beside the body. And not round material the
    design itself has beside the body, a cell (`pitch`) or more past the
    face's plane (`solid`: the points the field fills): the round cuts up to
    `r` under that plane, so it lets go that far from there. Without this a
    robot arm's struts, rising past its motor, were cut off in mid-air."""
    from .edtops import edt

    reach = 4.0 * r
    past = np.full(len(pts), -np.inf)
    for sh, top, way in faces:
        h = (pts - top) @ way
        lo, hi = (np.asarray(v, float) for v in sh.bounds())
        near = np.flatnonzero((np.abs(h) < reach) & np.all((pts > lo - 2.0 * reach) & (pts < hi + 2.0 * reach), axis=1))
        out = np.clip(sh.sdf(pts[near] - (h[near, None] + 1e-3) * way), 0.0, None)
        over = np.zeros(len(pts), bool)
        over[near[out <= 0]] = True
        if not over.any() or not np.median(dk[over & (np.abs(h - step) < step)]) < 0:
            continue
        room = np.minimum(edt(over.reshape(shape)).ravel()[near] * step, step)
        k = out < reach
        near, out, room = near[k], out[k], room[k]
        cut = h[near] + r - np.sqrt(np.clip(r * r - out * out, 0.0, None)) - room - np.clip(out - r, 0.0, None)
        beside = np.zeros(len(pts), bool)
        beside[near] = (h[near] > pitch) & (out > 0) & (dk[near] > 0) & solid[near]
        if beside.any():
            cut = np.minimum(cut, edt(~beside.reshape(shape)).ravel()[near] * step - (r + pitch))
        past[near] = np.maximum(past[near], cut)
    return past


class HeldFace:
    """A face a body sits on, for the surface's later smoothing to leave alone
    (fairform.fair_iso): `sdf` is 0 on the face and in the `past` mm the
    surface runs on through it for the exact cut to finish, and the distance
    from there elsewhere. Smoothed like the rest, a shelf bracket's face drew
    back from its far edge until the load stood on the rim of what was left:
    the joint's safety factor went from 4.7 to 0.9."""

    def __init__(self, face, past):
        (self.sh, self.top, self.way), self.past = face, float(past)

    def sdf(self, pts):
        pts = np.asarray(pts, float)
        h = (pts - self.top) @ self.way
        out = np.clip(self.sh.sdf(pts - (h[:, None] + 1e-3) * self.way), 0.0, None)
        return np.hypot(out, np.maximum(-h, 0.0) + np.maximum(h - self.past, 0.0))


def _frame(n) -> np.ndarray:
    """Two unit vectors in the plane square to n."""
    e = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e /= np.linalg.norm(e)
    return np.stack([e, np.cross(n, e)])


def body_springs(mesh, faces):
    """What the bodies do for the nodes they sit on, as springs at unit
    modulus (scipy CSR on the mesh's dofs), or None. `faces`: [(node indices,
    the way into the body)]."""
    out, seen = None, set()
    for nodes, way in faces:
        key = (nodes.tobytes(), tuple(np.round(way, 6)))
        if key in seen:
            continue
        seen.add(key)
        k = _plate(mesh, nodes, np.asarray(way, float))
        if k is not None:
            out = k if out is None else (out + k).tocsr()
    return out


def _along(nodes, axis, n_dof):
    """(nodes x dofs) the displacement of each node along `axis`."""
    import scipy.sparse as sp

    return sp.csr_matrix((np.tile(axis, len(nodes)), (np.repeat(np.arange(len(nodes)), 3),
                                                      (3 * nodes[:, None] + np.arange(3)).ravel())),
                         shape=(len(nodes), n_dof))


def _plate(mesh, nodes, way):
    """One body: square to the face a thin plate on the nodes' triangles, a
    hinge on every inner edge (Grinspun et al. 2003, Discrete Shells: energy
    ~ D |e|^2 / A * angle^2, its factor 1/2 here, right for a grid's
    triangles), so a shift or a tip costs nothing; along it springs between
    neighbours."""
    import scipy.sparse as sp
    from scipy.spatial import Delaunay, QhullError, cKDTree

    p, e = mesh.pitch, _frame(way)
    y = mesh.node_xyz[nodes] @ e.T
    # nodes behind one another (the steps of a tilted face) are one point of the plate
    _, first, point = np.unique(np.round(y / (0.25 * p)).astype(int), axis=0, return_index=True, return_inverse=True)
    point = point.ravel()
    try:
        tri = Delaunay(y[first])
    except (QhullError, ValueError):          # fewer than three points, or all on a line
        return None
    q, t = y[first], tri.simplices
    m = np.concatenate([np.ones((len(t), 3, 1)), q[t]], axis=2)
    area = 0.5 * np.abs(np.linalg.det(m))
    good = area > 1e-6 * p * p
    slope = np.zeros((len(t), 2, 3))          # each triangle's slope from its corners' heights
    slope[good] = np.linalg.inv(m[good])[:, 1:, :]
    i, s = np.nonzero((tri.neighbors > np.arange(len(t))[:, None]) & good[:, None])
    j = tri.neighbors[i, s]
    i, s, j = i[good[j]], s[good[j]], j[good[j]]
    edge = q[t[i, (s + 1) % 3]] - q[t[i, (s + 2) % 3]]
    length = np.linalg.norm(edge, axis=1)
    across = np.column_stack([-edge[:, 1], edge[:, 0]]) / length[:, None]
    w = np.sqrt(PLATE * (PLATE_CELLS * p) ** 3 / 12.0 * length ** 2 / (area[i] + area[j]))[:, None]
    row = np.repeat(np.arange(len(i)), 3)
    turn = [w * np.einsum("ka,kac->kc", across, slope[k]) for k in (i, j)]
    hinge = sp.csr_matrix((np.r_[turn[0].ravel(), -turn[1].ravel()], (np.r_[row, row], np.r_[t[i].ravel(), t[j].ravel()])),
                          shape=(len(i), len(q)))
    lift = _along(nodes, way, mesh.n_dof)
    bend = hinge @ lift[first]
    k = bend.T @ bend
    behind = np.flatnonzero(first[point] != np.arange(len(nodes)))
    if len(behind):
        off = lift[behind] - lift[first[point[behind]]]
        k = k + PLATE * p * (off.T @ off)
    near = cKDTree(mesh.node_xyz[nodes]).query_pairs(1.01 * p, output_type="ndarray")
    for axis in e:
        a = _along(nodes, axis, mesh.n_dof)
        d = a[near[:, 0]] - a[near[:, 1]]
        k = k + SKIN * p * (d.T @ d)
    return k.tocsr()


def _surrounds(y, y0) -> bool:
    """Whether the point y0 is inside the hull of the points y (both in the face's plane)."""
    t = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
    d = np.stack([np.cos(t), np.sin(t)])
    return bool(np.all((y @ d).max(axis=0) > y0 @ d + 1e-9))


class _Contact:
    """A rigid body on the points `pts` of a face, each worth `share` of its
    area: along the face an even push and a turn; square to it a pressure
    that falls off linearly from side to side (a plane, as a rigid footing
    on even ground has), and with `one_way` none where the body lifts."""

    def __init__(self, pts, share, n, one_way):
        self.r = pts - pts.mean(axis=0)
        self.o = pts.mean(axis=0)
        self.n = np.asarray(n, float)
        self.size = max(float(np.linalg.norm(self.r, axis=1).max()), 1e-9)
        self.e = _frame(self.n)
        y = self.r @ self.e.T / self.size
        turn = np.cross(self.n, self.r) / self.size
        # motions of the body: along the face (2) and about its normal; off it (1) and tipping (2)
        self.along = np.stack([np.broadcast_to(self.e[0], pts.shape), np.broadcast_to(self.e[1], pts.shape), turn], 2)
        self.off = np.column_stack([np.ones(len(pts)), y])
        self.s = np.asarray(share, float)
        self.one_way = one_way

    def solve(self, force, moment, at):
        """Tractions (n, 3) per unit share."""
        along, q, _ = self._parts(force, moment, at)
        return along + q[:, None] * self.n

    def _parts(self, force, moment, at):
        """(along the face, square to it, the points it bears on)."""
        force = np.asarray(force, float)
        m = np.asarray(moment, float) + np.cross(np.asarray(at, float) - self.o, force)
        flat = self.along.transpose(0, 2, 1)                      # (points, 3 motions, xyz)
        k = np.einsum("i,ijx,ikx->jk", self.s, flat, flat)
        ct = np.linalg.pinv(k, rcond=1e-12) @ np.r_[self.e @ force, m @ self.n / self.size]
        along = np.einsum("ijx,j->ix", flat, ct)
        m = m - np.cross(self.r, self.s[:, None] * along).sum(axis=0)     # (points off the plane)
        # tipping about e: q = (c0 + c1 y1 + c2 y2) n, moment about e2 = -size y1 q, about e1 = size y2 q
        w = np.r_[force @ self.n, -(m @ self.e[1]) / self.size, (m @ self.e[0]) / self.size]
        c = np.linalg.lstsq(np.einsum("i,ij,ik->jk", self.s, self.off, self.off), w, rcond=1e-12)[0]
        q, on = self.off @ c, np.ones(len(self.s), bool)
        if self.one_way and abs(w[0]) > 0 and _surrounds(self.off[self.s > 0, 1:], w[1:] / w[0]):
            sign = np.sign(w[0])
            q = sign * np.maximum(self.off @ self._press(sign * w, sign * c), 0.0)
            on = q != 0
        return along, q, on

    def pull_back(self, along, q, on, g):
        """d(sum g . traction) / d(share), for points in one plane. The
        wrench is fixed, so more share anywhere lowers every traction:
        K c = w, dc = -K^-1 dK c."""
        flat = self.along.transpose(0, 2, 1)
        k = np.einsum("i,ijx,ikx->jk", self.s, flat, flat)
        lam = np.linalg.pinv(k, rcond=1e-12) @ np.einsum("ijx,ix->j", flat, g)
        out = -np.einsum("ijx,j,ix->i", flat, lam, along)
        off = self.off * on[:, None]
        lam = np.linalg.lstsq(np.einsum("i,ij,ik->jk", self.s, off, off), off.T @ (g @ self.n), rcond=1e-12)[0]
        return out - (off @ lam) * q

    def _press(self, w, c):
        """c of the pressures max(0, off . c) that carry w: Newton on the convex energy they minimize."""
        def energy(c):
            return 0.5 * float(self.s @ np.maximum(self.off @ c, 0.0) ** 2) - float(w @ c)
        now = energy(c)
        for _ in range(200):
            q = np.maximum(self.off @ c, 0.0)
            g = self.off.T @ (self.s * q) - w
            if np.abs(g).max() <= 1e-11 * np.abs(w).max():
                break
            on = self.s * (q > 0)
            k = np.einsum("i,ij,ik->jk", on, self.off, self.off)
            k += 1e-13 * np.trace(k) * np.eye(3) + 1e-300 * np.eye(3)
            step, t = np.linalg.solve(k, -g), 1.0
            while t > 1e-10 and energy(c + t * step) > now + 1e-4 * t * float(g @ step) + 1e-15 * abs(now):
                t *= 0.5
            c = c + t * step
            now = energy(c)
        return c


def contacts(study, mesh, strength: float) -> list:
    """Per load through a body: the contact the finished part gives it, mm^2,
    the joint's peak stresses (MPa) and its safety factor. `strength`: the
    part's own, MPa, for a joint none is given for."""
    from trimesh.remesh import subdivide_to_size

    rows, tri, n = [], mesh.triangles, mesh.face_normals
    for (ci, li), ld in mated_loads(study).items():
        case = study.load_cases[ci].name
        row = {"case": case, "load": li, "area": 0.0, "safetyFactor": 0.0,
               "strength": float(ld.mate_strength or strength), "assumed": ld.mate_strength is None}
        rows.append(row)
        sh, top, way = _face_of(study, ld)
        on = (n @ way > 0.99) & (np.abs((tri - top) @ way).max(axis=1) <= CONTACT_FLAT)
        if not on.any():
            continue
        size = max(0.02 * float(np.linalg.norm(np.ptp(np.asarray(sh.bounds(), float), axis=0))), 0.2)
        v, f = subdivide_to_size(tri[on].reshape(-1, 3), np.arange(3 * on.sum()).reshape(-1, 3), size, max_iter=20)
        area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        c = v[f].mean(axis=1)
        k = (sh.sdf(c - ((c - top) @ way + 1e-3)[:, None] * way) <= CONTACT_FLAT) & (area > 0)
        if k.sum() < 3:
            continue
        c, area = c[k], area[k]
        m = Mated.of(study, ld)
        part, basis = m.forces(c, area)
        q = part / area[:, None]
        pull = np.maximum(q @ way, 0.0)
        # square to the face a body that sits there by itself presses: the joint is not what holds it
        rests = m.one_way and float(m.force @ way) < 0
        shear = np.linalg.norm(q - (q @ way)[:, None] * way, axis=1)
        joint = np.zeros(len(q)) if rests and ld.mate_strength is None else np.hypot(pull, shear)
        if basis is not None:      # any direction: the worst one at each point
            joint = joint + np.linalg.norm(np.stack(basis, 2) / area[:, None, None], ord=2, axis=(1, 2))
        press = np.maximum(-(q @ way), 0.0)
        use = max(float(joint.max()) / row["strength"], float(press.max()) / strength)
        row.update(area=round(float(area.sum()), 1), pull=float(pull.max()), shear=float(shear.max()),
                   press=float(press.max()), safetyFactor=min(1.0 / use, 1e3) if use > 0 else 1e3)
        if rests and ld.mate_strength is None and m.tips(c, area):
            row.update(tips=True, safetyFactor=0.0)      # it would take a pull, and nothing there is said to pull
    return rows


@dataclasses.dataclass
class Joint:
    """One body's contact as the limit-driven optimizer sees it
    (constrained.py): the last design cell under each point of the face, and
    how far the joint there is used under the rigid footing `contacts` reads.
    A cell bears as it is stiff (density^PENALTY) and its use fades with its
    density, as stress does there: grey spread over the face is no contact."""
    name: str
    mated: "Mated"
    cells: np.ndarray
    pts: np.ndarray         # each cell's foot on the face
    area: float             # mm^2 of face under one cell
    glued: bool             # the joint holds pull and shear, against `joint` MPa
    joint: float
    part: float             # MPa the part takes, pressed on

    def use(self, rho, back=None):
        """(uses, 2 n: the joint's and the pressed part's, d(back . uses) / d rho)."""
        from .simp import PENALTY

        rho = np.maximum(rho, 1e-3)
        way = self.mated.way
        foot = _Contact(self.pts, self.area * rho ** PENALTY, way, self.mated.one_way)
        along, q, on = foot._parts(self.mated.force, self.mated.moment, self.mated.at)
        held = np.hypot(np.linalg.norm(along, axis=1), np.maximum(q, 0.0)) if self.glued else np.zeros(len(q))
        press = np.maximum(-q, 0.0)
        out = np.r_[rho * held / self.joint, rho * press / self.part]
        if back is None:
            return out, None
        a, b = back(out).reshape(2, -1)
        g = (a * rho / (np.maximum(held, 1e-30) * self.joint))[:, None] * (along + np.maximum(q, 0.0)[:, None] * way) \
            * self.glued - (b * rho / self.part * (press > 0))[:, None] * way
        d_share = foot.pull_back(along, q, on, g)
        return out, a * held / self.joint + b * press / self.part + d_share * self.area * PENALTY * rho ** (PENALTY - 1)


def joints(study, centers, pitch) -> list:
    """The Joints of a study's bodies on the design's cells. Not for a force
    from any direction (the limits do not take one)."""
    out = []
    for (ci, li), ld in mated_loads(study).items():
        if ld.direction is not None:
            continue
        sh, top, way = _face_of(study, ld)
        ax = int(np.argmax(np.abs(way)))
        h = (centers - top) @ way
        foot = centers - h[:, None] * way
        near = np.flatnonzero((h > -2.0 * pitch) & (h < 0.5 * pitch))
        near = near[sh.sdf(foot[near] - 1e-3 * way) <= 0]
        if not len(near):
            continue
        # the last cell of each column of the grid
        col = np.round(np.delete(centers[near], ax, axis=1) / pitch * 2).astype(int)
        order = np.lexsort((-h[near], col[:, 1], col[:, 0]))
        first = np.r_[True, np.any(np.diff(col[order], axis=0) != 0, axis=1)]
        cells = near[order[first]]
        m = Mated.of(study, ld)
        rests = m.one_way and float(m.force @ way) < 0
        strength = float(study.material.strength)
        out.append(Joint(f"{study.load_cases[ci].name}.{li}", m, cells, foot[cells], pitch ** 2 / abs(way[ax]),
                         not (rests and ld.mate_strength is None), float(ld.mate_strength or strength), strength))
    return out


def contact_report(study, mesh, strength: float, goal_sf) -> tuple:
    """(rows for report["contacts"], warnings)."""
    rows = contacts(study, mesh, strength)
    warn = [f"{r['case']}: the body its load comes through would tip off the {r['area']:.0f} mm2 of flat contact the "
            "part gives it: the load's line passes beside it. It needs contact round that line (a larger "
            "volumeFraction), or a joint that holds it down (loads[].mateStrength)"
            if r.get("tips") else f"{r['case']}: the part gives the body its load comes through {r['area']:.0f} mm2 of flat contact, and the "
            f"joint there holds at a safety factor of {r['safetyFactor']:.2g}, under {goal_sf:g}: it needs more contact "
            "(a larger volumeFraction) or a stronger joint (loads[].mateStrength)"
            for r in rows if goal_sf and r["safetyFactor"] < goal_sf]
    return rows, warn


def pushes_only(study, ld) -> bool:
    """Whether the body can sit on the face under this load by itself: the
    force's line crosses the region. Then it does, and only presses (or, hung,
    only pulls) on the part; a design cannot hold it by one edge. A load that
    would tip it off the whole face, one along the face, or one from any
    direction needs it held both ways, by whatever holds it."""
    if ld.direction is not None or abs(ld.force @ ld.mate) < 1e-6 * max(np.linalg.norm(ld.force), 1e-300):
        return False
    sh, at = _shape(study, ld), mate_centre(study, ld)
    lo, hi = (np.asarray(v, float) for v in sh.bounds())
    p = np.stack(np.meshgrid(*[np.linspace(a, b, 21) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    p = p - ((p - at) @ ld.mate)[:, None] * ld.mate
    p = p[sh.sdf(p) <= 1e-6]
    if len(p) < 3:
        return False
    c = _Contact(p, np.full(len(p), 1.0 / len(p)), ld.mate, True)
    square = c.solve(ld.force, ld.moment, at) @ ld.mate
    return bool((square * np.sign(ld.force @ ld.mate)).min() >= -1e-9 * np.abs(square).max())


@dataclasses.dataclass
class Mated:
    """One load through a body: `spread` when its force's direction is
    uncertain (directions.py) and only its size is known; `one_way` when the body only presses (pushes_only)."""
    force: np.ndarray
    moment: np.ndarray
    at: np.ndarray
    way: np.ndarray
    spread: bool = False
    one_way: bool = False

    @classmethod
    def of(cls, study, ld):
        return cls(np.asarray(ld.force, float), np.asarray(ld.moment, float), mate_centre(study, ld), ld.mate,
                   ld.direction is not None, pushes_only(study, ld))

    def tips(self, pts, share) -> bool:
        """Whether a body that sits on the face by itself would tip off this much of it: no push alone carries the
        load, so the forces below pull somewhere."""
        q = self.forces(pts, share)[0] @ self.way if self.one_way else np.zeros(1)
        return bool((q * np.sign(self.force @ self.way)).min() < -1e-9 * np.abs(q).max())

    def forces(self, pts, share):
        """(the fixed part, the basis along x, y, z or None), each (n, 3)."""
        share = np.asarray(share, float)
        c, zero = _Contact(pts, share, self.way, self.one_way), np.zeros(3)
        if not self.spread:
            return share[:, None] * c.solve(self.force, self.moment, self.at), None
        size = float(np.linalg.norm(self.force))
        return (share[:, None] * c.solve(zero, self.moment, self.at),
                [share[:, None] * c.solve(size * e, zero, self.at) for e in np.eye(3)])
