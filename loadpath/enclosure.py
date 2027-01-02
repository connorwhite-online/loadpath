"""
A product from its outside in: the designer's exterior is fixed, and
everything inside it is engineering.

An industrial designer draws the shape and the surfaces people see and
touch. What goes inside (a battery, a board and its connector, a motor, a
switch) and how it is held, how it survives a drop, how it feels in the
hand, is invisible, and it is what turns a rendering into a product that
can be built. `loadpath enclosure` does that part from one brief:

1. **placement** (placement.py): where each component sits inside the
   shell, unless the designer gave it: orientations and positions searched
   on the cavity, rules such as a connector out through its port, a
   battery on the floor, a switch under the spot a finger presses, a motor
   near the board, the centre of mass where it should be;
2. **assembly** (handoff.assembly_paths): the way each component goes in, in
   assembly order, through the openings the exterior has, with nothing in
   the way: each becomes a keep-out swept along that path, so no generated
   material blocks it;
3. **mounts**: a cradle under each component with a mass, preserved, so its
   inertia has somewhere to go;
4. **loads**: any mix of drops (each component's mass at the design
   deceleration, toward each face the product can land on, held off by the
   floor on that face), squeezes, presses and the study's own load cases;
   watts per component as heat; a `switch` block (a push pad's click force,
   via handoff) and a `feel` block (grip squeeze, drop cushioning, noise)
   pass through;
5. **the study**: an ordinary loadpath study, with the exterior kept as its
   `skin` (preserved, never edited) and the whole interior as design space.

`--run` then designs it (`run` for strength and stiffness; `switch` or
`feel` when those blocks are present, with the drop and handling cases
checked on the delivered part) and checks what matters for the designer
on the part as delivered, not the optimizer's grid:

- **the exterior is untouched**: the delivered surface sampled against the
  exterior (nothing proud of it, every bit of it still there, openings
  aside);
- the strength checks of `verify` (body-fitted cut cells or tets) per load
  case, and that no component's keep-out or path is intruded on;
- **every component is held** (retention.py): with the product closed,
  each component nudged 2 mm every way and turned, and it must be blocked
  every way or have its fastening declared (`held` on the component:
  screw, glue, snap, press-fit, ...). A way in says a part gets there;
  this says it stays.

Nothing here edits the exterior, but for a port the brief asks to open for its plug (an opening's `plug: "enters"`) or a hole widened round
the part in it (`part: "clears"`). A component with no place, or no way in,
is reported, with where it came closest, for the designer to resolve.
"""
from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np

from .handoff import _axis_name, _axis_vec, _fine_mesh_shape, _shape_spec

__all__ = ["enclosure", "run_enclosure", "exterior_check", "check_delivered", "design_and_check"]

_FACES = ["-z", "+z", "-x", "+x", "-y", "+y"]
# mm of skin around a port its socket's shift is counted against (a USB-C
# opening's surround: enough skin to fix the opening's own frame, local
# enough that the shell bending on the hand is left out)
SURROUND_MM = 10.0
# mm an aligned part may sit off its asked recess before the report says so
RECESS_TOL = 0.5
# mm an aligned part's face may sit off its opening's middle before the
# report says so (half the +-0.2 mm of a routed board)
OPENING_OFF = 0.1
# mm: a landing patch narrower than twice this across an axis is left the
# face's whole width there (a part landing on an edge)
LANDING_MIN_HALF = 2.0
# mm a socket's legs may give against its board, and the shift allowed in the port where the plug's gap in it is not
# known (assumed)
SOCKET_SHIFT = 0.1


def _inner_centre(exterior, lo, hi, n: int = 28):
    """The middle of the exterior's box, or where that is outside the
    exterior (a tool's barrel over its handle: the box's middle is in the
    air in front of the handle), the point inside nearest to it among the
    deeper half of the interior. Supports and squeezes are found from here
    by rays."""
    c = 0.5 * (lo + hi)
    if exterior.sdf(c[None])[0] < 0:
        return c
    ax = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    d = -exterior.sdf(g)
    if not (d > 0).any():
        return c
    deep = g[d >= 0.5 * d.max()]
    return deep[int(np.argmin(np.linalg.norm(deep - c, axis=1)))]


def _check_cavity_reachable(exterior, skin_shape, lo, hi, needing, split, pitch: float = 0.7):
    """Raise when the skin closes the cavity all round (no opening, no
    split) and a component still has to be assembled into it. Read on a
    grid: the cells that are not skin, joined face to face; the cavity is
    reachable when one such region holds both cavity cells and cells outside
    the exterior's box. A gap narrower than the grid admits no part.
    `needing` may give each part the radius of the largest ball inside it:
    however the part is turned that ball has to come in too, so a USB port
    is no way in for a battery."""
    if not needing or split:
        return
    from scipy import ndimage
    ball = needing if isinstance(needing, dict) else dict.fromkeys(needing, 0.0)
    room = 2 * pitch + max(ball.values())            # outside, the largest ball stands clear of the skin
    lo, hi = np.asarray(lo, float) - room, np.asarray(hi, float) + room
    n = np.ceil((hi - lo) / pitch).astype(int) + 1
    ax = [lo[i] + pitch * np.arange(n[i]) for i in range(3)]
    free = np.empty(tuple(n), bool)
    inside = np.empty(tuple(n), bool)
    for i, x in enumerate(ax[0]):
        P = np.stack(np.meshgrid([x], ax[1], ax[2], indexing="ij"), -1).reshape(-1, 3)
        free[i] = (skin_shape.sdf(P) > 0).reshape(n[1], n[2])
        inside[i] = (exterior.sdf(P) < -pitch).reshape(n[1], n[2])
    # from the cells, not the field: a skin with openings cut from it reads the cutter's own ends as walls
    gap = ndimage.distance_transform_edt(free) * pitch
    border = np.ones(gap.shape, bool)
    border[1:-1, 1:-1, 1:-1] = False

    def shut(r):
        """No region with r of clearance joins the cavity to the outside (a cell's half diagonal is given away)."""
        free = gap > max(0.0, r - 0.87 * pitch)
        lab, _ = ndimage.label(free)
        cavity = np.unique(lab[free & inside])
        cavity = cavity[cavity > 0]
        # no cavity at this grid: the placement step reports it
        return len(cavity) > 0 and not np.isin(cavity, np.unique(lab[border & free])).any()

    stuck = [k for k, r in ball.items() if shut(r)]
    if not stuck:
        return
    if shut(0.0):
        raise ValueError(
            f"the exterior's skin closes the cavity all round, so {', '.join(stuck)} cannot be assembled into it: "
            "add an `openings` entry (a back plate, a door, a port), a `split`, or mark the part `external`.")
    raise ValueError(
        f"no opening is wide enough for {', '.join(f'{k} (a ball of {2 * ball[k]:.1f} mm fits inside it)' for k in stuck)}: "
        "add an `openings` entry it can pass (a back plate, a door), a `split`, or mark the part `external`.")


def _inner_ball(shape) -> float:
    """Radius of the largest ball inside a shape, read low on a grid of a 24th of its thinnest side."""
    lo, hi = (np.asarray(v, float) for v in shape.bounds())
    n = [int(np.clip(np.ceil(e / (min(hi - lo) / 24)), 24, 60)) for e in hi - lo]
    P = np.stack(np.meshgrid(*[lo[i] + (hi[i] - lo[i]) * (np.arange(n[i]) + 0.5) / n[i] for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    return max(0.0, -float(shape.sdf(P).min()))


def _surface_point(exterior, centre, d, reach=None):
    """Where a ray from `centre` along d leaves the exterior."""
    lo, hi = exterior.bounds()
    reach = reach or float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
    t = np.arange(0.0, reach, 0.05)
    pts = centre[None, :] + t[:, None] * d[None, :]
    out = exterior.sdf(pts) > 0
    if not out.any():
        return centre + reach * d
    return pts[int(np.argmax(out))]



def _touches(material, pts, tol: float) -> np.ndarray:
    """Which points lie within `tol` of any of the material shapes."""
    pts = np.atleast_2d(np.asarray(pts, float))
    d = np.full(len(pts), np.inf)
    for m in material:
        d = np.minimum(d, m.sdf(pts))
    return d <= tol


def _support_points(exterior, centre, rest, r: float, material, lo, hi, n_ang: int = 24):
    """Where the part stands for its load cases: the middle of its rest face,
    or, when that point has no fixed material under it (a window cut in the
    floor), three points around it on the fixed material, as far apart as
    the face allows. Returns (points, moved)."""
    centre = np.asarray(centre, float)
    rest = np.asarray(rest, float)
    sp = _surface_point(exterior, centre, rest)
    k = int(np.argmax(np.abs(rest)))
    u, v = [np.eye(3)[i] for i in range(3) if i != k]
    ring = [np.zeros(3)] + [0.5 * r * w for w in (u, -u, v, -v)]

    def solid_under(q):
        # material just inside the face there and half a support radius
        # round it (not a rib a little above it, nor the edge of a window)
        q = np.atleast_2d(q) - 0.3 * rest[None, :]
        ok = np.ones(len(q), bool)
        for o in ring:
            ok &= _touches(material, q + o[None, :], 0.05)
        return ok

    if not material or solid_under(sp)[0]:
        return [sp], False
    reach = 0.5 * float(np.max(np.delete(np.asarray(hi) - np.asarray(lo), k)))
    ang = np.linspace(0.0, 2 * np.pi, n_ang, endpoint=False)
    fallback = (None, -1.0)
    for rad in np.arange(0.5 * r, reach, 0.5 * r):
        cand = [_surface_point(exterior, centre + rad * (np.cos(a) * u + np.sin(a) * v), rest) for a in ang]
        ok = solid_under(np.array(cand))
        if ok.sum() < 3:
            continue
        # three of them, as near 120 degrees apart as the material allows
        idx = np.flatnonzero(ok)
        best, spread = None, -1.0
        for i in idx:
            pick = [i]
            for t in (n_ang // 3, 2 * n_ang // 3):
                j = idx[np.argmin(np.abs(((idx - (i + t)) + n_ang // 2) % n_ang - n_ang // 2))]
                pick.append(j)
            if len(set(pick)) < 3:
                continue
            gaps = np.diff(sorted(ang[pick].tolist()) + [ang[min(pick)] + 2 * np.pi])
            if gaps.min() > spread:
                best, spread = pick, float(gaps.min())
        if best is not None and spread >= np.radians(100):
            return [cand[i] for i in best], True
        if best is not None and spread > fallback[1]:
            fallback = ([cand[i] for i in best], spread)
    if fallback[0] is not None:                 # the widest three found
        return fallback[0], True
    return [sp], False


def _mounts_on_material(mounts, material, lay, base_dir, warnings):
    """A mount whose cradle has no fixed material under it (it sits over a
    window, or on another part) cannot carry its mass into the fixed part
    in verify: give that mass to the nearest mount that does touch it."""
    from .handoff import _samples
    from .shapes import shape_from_spec
    on, off = {}, {}
    for k, v in mounts.items():
        try:
            try:                           # absolute paths before the study is localized
                sh = shape_from_spec(v["shape"], None)
            except ValueError:
                sh = shape_from_spec(v["shape"], base_dir)
            pts = _samples(sh, step=0.5, cap=4000)
            # a cradle bears on the part where it overlaps it, not where it
            # passes a rib a fraction of a millimetre away
            hit = int(_touches(material, pts, 0.0).sum()) >= max(10, len(pts) // 100)
        except Exception as e:             # a shape we cannot sample: leave it be
            warnings.append(f"mount-{k}: could not check it against the fixed parts ({e})")
            hit = True
        (on if hit else off)[k] = v
    if not off or not on:
        return mounts
    centre = {k: np.asarray(lay["components"][k]["centre"], float) for k in mounts if k in lay["components"]}
    out = {k: dict(v) for k, v in on.items()}
    for k, v in off.items():
        if v.get("mass", 0) <= 0:
            continue
        near = min(out, key=lambda m: float(np.linalg.norm(centre.get(m, 0) - centre.get(k, 0))))
        out[near]["mass"] = out[near].get("mass", 0.0) + v["mass"]
        warnings.append(f"mount-{k}: its cradle has no fixed material under it, so its {v['mass'] * 1000:.1f} g "
                        f"is carried by mount-{near} in the drop cases")
    return out

def _r(v, n=4):
    return np.round(np.asarray(v, float), n).tolist()


def _as_surface(exterior):
    """An exterior written as solids added and cut, as the surface it is: what stands round an opening and is no wall is told by the
    faces the opening cuts (placement._Rim), and a box less its port had none to ask. Its board was held, by the plan, by a lining
    round the port that it stood 0.85 mm inside of."""
    from .shapes import Boolean, MeshShape, trimesh_from_manifold
    return MeshShape(trimesh_from_manifold(exterior.to_manifold())) if isinstance(exterior, Boolean) else exterior


def _rim_relief(lay, byid, cad, rim=None, exterior=None) -> list:
    """skin.openings that take the skin's bead round an opening off where a
    part needs that room (placement._Rim): the part there, grown by its
    clearance, or by no more than its fit if it is the part that reaches
    into the opening. The wall itself is a clearance away from it or more,
    so the exterior and the wall behind it keep their shape.

    rim (a split product): every bead comes off whole. The way each half
    comes off is not known yet, and a bead cut back only where the part sits
    catches it on the way there: the room sensor's board, on the next slot
    of a row of air slots, 0.3 mm deep."""
    import manifold3d as m3d

    from .placement import _OPENING_FIT
    from .shapes import MeshShape, grow, manifold_from_trimesh, trimesh_from_manifold
    out = []
    if rim is not None and any(rec.get("intoRim") for rec in lay["components"].values()):
        for i, m in enumerate(rim.bead(exterior)):
            p = _write_mesh(m, os.path.join(cad, f"bead-{i}.stl"))
            out.append({"shape": {"type": "mesh", "path": os.path.abspath(p)}, "rim": "wall"})
        return out
    for cid, rec in lay["components"].items():
        r = rec.get("intoRim")
        if not r:
            continue
        c = float(r["clearance"])
        if byid[cid].get("alignTo"):
            c = min(c, _OPENING_FIT)
        lo, hi = (np.asarray(v, float) + s * (c + 1.0) for v, s in zip(r["box"], (-1.0, 1.0)))
        m = manifold_from_trimesh(lay["meshes"][cid]) ^ m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
        if m.volume() <= 1e-6:
            continue
        if c > 0:
            m = grow(MeshShape(trimesh_from_manifold(m)), c)
            m._CELLS = 100
            # without the slivers a level set leaves, which an STL's single
            # precision would weld into holes
            m = m.to_manifold().simplify(0.2 * c)
        p = _write_mesh(trimesh_from_manifold(m), os.path.join(cad, f"{cid}-relief.stl"))
        out.append({"shape": {"type": "mesh", "path": os.path.abspath(p)}, "rim": True})
    return out


def _write_mesh(mesh, path):
    """Returns the file written: an OBJ in place of the STL asked for when a closed solid touches itself along an edge, which an STL
    opens (a room sensor's relief under its board, refused as not closed)."""
    from .cadimport import _write_mesh as closed
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if mesh.is_watertight:
        return os.path.join(os.path.dirname(path), closed(mesh, path))
    mesh.export(path)
    return path


def _cradle(bounds, side: np.ndarray, thickness: float, ext_spec) -> dict:
    """A slab under a component's face on `side`, clipped to the exterior."""
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    k = int(np.argmax(np.abs(side)))
    blo, bhi = lo.copy(), hi.copy()
    if side[k] < 0:
        blo[k], bhi[k] = lo[k] - thickness, lo[k] + 0.05
    else:
        blo[k], bhi[k] = hi[k] - 0.05, hi[k] + thickness
    return {"type": "intersect", "shapes": [{"type": "box", "min": _r(blo), "max": _r(bhi)}, ext_spec]}


def _conforming_cradle(meshes, bounds, side: np.ndarray, thickness: float, ext_spec, path: str,
                       step: float = 0.5):
    """A cradle that follows the part: a layer `thickness` mm deep under the
    part's own underside on `side` (its lowest surface there, read by rays
    every `step` mm), over the part's own footprint, clipped to the
    exterior. A board gets the slab under its outline; a cylinder cell on
    its side a saddle that meets it along its curve. The bounding box's
    slab touched a round part along one line and stood off it everywhere
    else, and ran out past an L-shaped board's outline. The spec, or None
    when it cannot be built (the slab then stands)."""
    import manifold3d as m3d
    import trimesh

    from .shapes import closed_in_file, manifold_from_trimesh, trimesh_from_manifold
    from .spec import _frame
    try:
        if not meshes:
            return None
        body = trimesh.util.concatenate(list(meshes))
        d = np.asarray(side, float) / np.linalg.norm(side)
        n = -d                                            # up, from the cradle into the part
        R = _frame(n)                                     # rows e1, e2, n
        e1, e2 = R[0], R[1]
        V = np.asarray(body.vertices, float)
        uv = V @ R[:2].T
        lo, hi = uv.min(0), uv.max(0)
        nu = max(int(np.ceil((hi[0] - lo[0]) / step)) + 1, 2)
        nv = max(int(np.ceil((hi[1] - lo[1]) / step)) + 1, 2)
        U = lo[0] + np.arange(nu) * step
        W = lo[1] + np.arange(nv) * step
        uu, ww = np.meshgrid(U, W, indexing="ij")
        z0 = float((V @ n).min()) - 1.0
        org = uu.reshape(-1, 1) * e1 + ww.reshape(-1, 1) * e2 + z0 * n
        loc, ray, _ = body.ray.intersects_location(org, np.tile(n, (len(org), 1)), multiple_hits=False)
        if len(ray) == 0:
            return None
        H = np.full(len(org), np.nan)
        H[ray] = loc @ n
        H = H.reshape(nu, nv)
        if np.isnan(H).all():
            return None
        # past the footprint (no hit) the nearest hit's height: the footprint
        # prism below clips the layer to the part's own outline
        from scipy import ndimage
        miss = np.isnan(H)
        if miss.any():
            idx = ndimage.distance_transform_edt(miss, return_distances=False, return_indices=True)
            H = H[tuple(idx)]
        # the part's footprint along n, exact: its shadow, extruded
        T = np.hstack([R, np.zeros((3, 1))])
        man = manifold_from_trimesh(body) if body.is_watertight else m3d.Manifold.batch_boolean(
            [manifold_from_trimesh(m) for m in meshes], m3d.OpType.Add)
        shadow = man.transform(T).project()
        hz0, hz1 = float(H.min()) - thickness - 1.0, float(H.max()) + 1.0
        prism = m3d.Manifold.extrude(shadow, hz1 - hz0).translate((0.0, 0.0, hz0))
        levels = _levels(man.transform(T), H, miss, step, float(thickness))
        if levels is not None:
            prism = levels
        prism = prism.transform(np.hstack([R.T, np.zeros((3, 1))]))
        if prism.volume() <= 1e-6:
            return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        drawn = closed_in_file(trimesh_from_manifold(prism))
        if drawn is None:
            return None
        drawn.export(path)
        if not trimesh.load(path, force="mesh").is_watertight:
            return None
    except Exception:  # noqa: BLE001 - the bounding slab stands in
        return None
    if levels is not None:
        return {"type": "intersect", "shapes": [{"type": "mesh", "path": os.path.abspath(path)}, ext_spec]}
    hf = {"type": "heightfield", "normal": _r(n, 6), "axes": [_r(e1, 6), _r(e2, 6)],
          "origin": _r(lo, 4), "step": step}
    low = _offset_below(H, step, float(thickness))
    return {"type": "intersect", "shapes": [
        {"type": "mesh", "path": os.path.abspath(path)},
        {**hf, "heights": np.round(H, 4).tolist(), "side": "below", "depth": round(float(thickness) + 1.0, 4)},
        {**hf, "heights": np.round(low, 4).tolist(), "side": "above", "depth": round(float(thickness) + 1.0, 4)},
        ext_spec]}


def _levels(man, H, miss, step: float, t: float):
    """The layer under a part whose underside is flats at several heights, drawn exactly: under each flat a plate `t` deep with that
    flat's own outline, in the part's (u, v, n). None where the underside is one surface, or curved: the height field follows that.
    Across a step the field's 0.5 mm squares left a stair of chips, 14 pieces of them under a coin cell whose upper tab stands out
    3.85 mm over the face it lies on, and the delivered seat was torn there.

    No plate is drawn narrower than it is thick, nor under metal too thin to rest on: a cell's solder tab is 0.25 mm. (Assumed: no
    thicker than 0.5 mm is a tab or a lead, where the part rests on something thicker beside it.)"""
    import manifold3d as m3d
    from scipy import ndimage
    steep = np.hypot(*np.gradient(H, step)) > np.sqrt(3.0)
    tag, count = ndimage.label(~steep)
    if count < 2:
        return None

    def grown(f, by):
        return f.offset(by, m3d.JoinType.Round, circular_segments=48)
    flats = []
    for k in range(1, count + 1):
        on = (tag == k) & ~miss
        if not on.any():
            continue
        z = float(np.median(H[on]))
        if float(np.ptp(H[on])) > 0.05:
            if on.sum() * step ** 2 < t * t:
                continue                    # (a place or two on the edge of a step)
            return None
        if any(abs(z - q[0]) < 0.05 for q in flats):
            continue
        # what the part is just over that height less what hangs lower: this flat to its own edge. Notches and slits in it are filled
        face = grown(grown(man.slice(z + 0.05), 2.0 * t), -2.0 * t) - man.trim_by_plane((0.0, 0.0, -1.0), 0.05 - z).project()
        face = (grown(grown(face, -0.5 * t), 0.5 * t) ^ face).simplify(0.01)
        above = man.trim_by_plane((0.0, 0.0, 1.0), z - 0.01) ^ m3d.Manifold.extrude(face, 1e3).translate((0.0, 0.0, z - 0.05))
        if face.area() < t * t or above.is_empty():
            continue
        flats.append((z, face, above.volume() / face.area()))
    thickest = max((q[2] for q in flats), default=0.0)
    flats = [q for q in flats if q[2] > 0.5 or thickest <= 0.5]
    if not flats:
        return None
    return m3d.Manifold.batch_boolean([m3d.Manifold.extrude(f, t).translate((0.0, 0.0, z - t)) for z, f, _deep in flats], m3d.OpType.Add)


def _offset_below(H, step: float, t: float):
    """The cradle layer's lower surface: `t` mm below the part's underside
    h(u, v) along n, except where the underside tilts past 60 degrees
    (a layer t deep along n is t * cos(tilt) thick there, under half of
    t), where the layer stops. Along n alone the
    speaker's driver cradle came out a 0.05 mm film down the driver's
    flange step, carrying the driver's whole drop load (its part read SF
    0.03 against 1.5). Thickening it square to the step instead (an
    envelope of balls) moved the cradle into the desk hub's board's tilted
    way in."""
    H = np.asarray(H, float)
    gy, gx = np.gradient(H, step)
    steep = np.hypot(gx, gy) > np.sqrt(3.0)     # tilt over 60 degrees
    # (past the surface there, not on it: a layer of no thickness over a
    # stretch put the two heightfields face to face, and the delivered
    # speaker came out not watertight; between samples the layer now
    # closes across a clean line)
    return np.where(steep, H + t, H - t)


def _abs_paths(v, base_dir):
    """A copy of a brief block with its shapes' file paths made absolute:
    a relative path is the brief's (its folder), while the study written
    out resolves against its own folder (_localize copies them there)."""
    import copy
    v = copy.deepcopy(v)
    if base_dir is None:
        return v

    def walk(x):
        if isinstance(x, dict):
            if x.get("type") in ("mesh", "sdf", "brep") and isinstance(x.get("path"), str) \
                    and not os.path.isabs(x["path"]):
                x["path"] = os.path.abspath(os.path.join(base_dir, x["path"]))
            for y in x.values():
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk(v)
    return v


def _cup_milling(brief):
    """Check the process before opening any CAD. Each cup gets one setup at the split."""
    from .spec import PROCESSES, _no_process, _process

    process = brief.get("process")
    if process is not None and not isinstance(process, (str, dict)):
        raise ValueError("process must be a name or an object with a type")
    opts = dict(process) if isinstance(process, dict) else {"type": process}
    kind = str(opts.pop("type", "")).lower()
    if kind != "milling":
        if not _no_process(process) and kind not in PROCESSES:
            choices = sorted([*PROCESSES, "milling"])
            raise ValueError(f"process.type must be one of {choices}, got {kind!r}")
        _process(process)
        return None

    from .interiormill import PLAIN
    from .manufacture import parse_milling
    from .shells import _axis

    split = brief.get("split")
    if not split or split.get("seam") or split.get("steps") or split.get("search", "flat") != "flat":
        raise ValueError("milling needs a flat split across x, y or z, one setup per cup")
    if split.get("normal") not in (None, "auto"):
        _axis(split["normal"])
    if brief.get("printDirection") is not None:
        raise ValueError("milling cannot use printDirection")
    if opts.keys() - {"toolDiameter", "rates"}:
        raise ValueError("milling takes toolDiameter and rates. The split sets the 3-axis cutter directions")
    # with no cutter named, the smallest most shops have: without one every inside corner came out sharp, and nothing read it
    milling = {"axes": 3, "toolDiameter": PLAIN, **opts}
    parse_milling(milling)
    return milling


def enclosure(brief: dict, base_dir: str | None, out_dir: str, on_progress=None, layout_only: bool = False) -> dict:
    """Brief in; a study, a placement and a report out (files under
    out_dir: cad/<component>.stl in product coordinates, the study). See the
    module docstring and `loadpath schema enclosure`. layout_only: stop once
    the parts are laid out, and give `place`'s own answer with what it was
    asked (evals/shrink.py reads the rules off the solids with it)."""
    from .placement import _Rim, _root, place
    from .shapes import MeshShape, shape_from_spec, trimesh_from_manifold
    from .spec import _skin

    t0 = time.time()
    # a malformed brief fails here, by the schema's words, not minutes in
    # (a keep-out without its shape got as far as placement)
    from .schema import lint
    bad = [x for x in lint(brief, "enclosure") if x["level"] == "error"]
    if bad:
        raise ValueError("enclosure brief: " + "; ".join(
            f"{x.get('path', '')}: {x.get('message', '')}".strip(": ") for x in bad))
    split = brief.get("split") or {}
    screws = split.get("screws")
    if isinstance(split.get("normal"), str) and split["normal"] != "auto" and isinstance(screws, dict) and screws.get("from"):
        from .shells import _axis, _name
        k, sg = _axis(split["normal"])
        if _axis(screws["from"]) != (k, -sg):
            raise ValueError(f"split.normal {_name(k, sg)} is the way the cover comes off, so split.screws.from is the other "
                             f"half's face, {_name(k, -sg)}, not {screws['from']}; or leave split.normal out")
    milling = _cup_milling(brief)
    # a connector load that can't say which way its plug comes out used to
    # fail only after placement and assembly (half an hour on a product)
    comp_ids = {c.get("id"): c for c in brief.get("components") or []}
    for cn in _listify((brief.get("loads") or {}).get("connector")):
        cid = cn.get("component")
        if cid not in comp_ids:
            raise ValueError(f"loads.connector.component {cid!r}: not a component of the brief")
        if not cn.get("out") and not (comp_ids[cid].get("alignTo") or {}).get("opening"):
            raise ValueError(f"loads.connector {cid}: give `out` (the way the plug comes out), or align the "
                             "component to an opening")
    os.makedirs(out_dir, exist_ok=True)
    # a KiCad board stands for several components: the board with the
    # parts that stay on it, and its connectors and hot parts on it
    from .kicad import expand_brief
    b, boards = expand_brief(brief, base_dir, out_dir)
    cad = os.path.join(out_dir, "cad")
    ext_spec = _shape_spec(b["exterior"], base_dir, one=True)
    exterior = _as_surface(_fine_mesh_shape(ext_spec, None))
    lo, hi = exterior.bounds()
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    centre = _inner_centre(exterior, lo, hi)
    skin_v = b.get("skin", 1.0)
    sk = dict(skin_v) if isinstance(skin_v, dict) else {"thickness": float(skin_v)}
    t_skin = float(sk["thickness"])
    min_member = float(b.get("minMember", max(t_skin, 1.0)))

    # openings: where the exterior opens into the interior (a port, an
    # underside a flap closes). No skin across their inner ends; a part may
    # reach into one (a connector's mouth).
    ops, op_place, named = [], [], []
    for j, o in enumerate(b.get("openings") or []):
        o = {"shape": o} if not isinstance(o, dict) else dict(o)
        oid = o.pop("id", None) or f"opening-{j}"
        o["shape"] = _shape_spec(o["shape"], base_dir)
        osh = shape_from_spec(o["shape"])
        olo, ohi = osh.bounds()
        if not o.get("inward"):
            v = centre - 0.5 * (np.asarray(olo) + np.asarray(ohi))
            o["inward"] = _axis_name(v)
        o.setdefault("depth", round(t_skin + 0.2, 3))
        named.append({**o, "id": oid})
        o.pop("plug", None)
        o.pop("part", None)
        ops.append(o)
        op_place.append({"id": oid, "inward": o["inward"], "depth": float(o["depth"])})

    fixed, preserve = [], []
    for i, f in enumerate(b.get("fixed") or []):
        fid = f.get("id") or f"fixed-{i}"
        spec = _shape_spec(f["shape"], base_dir)
        fixed.append((fid, _fine_mesh_shape(spec, None)))
        preserve.append({"id": fid, "shape": spec})

    # a brief keep-out with partsOut: space nothing may stand in, a part no
    # more than the designed material (a camera's light path to its
    # window). Placement keeps every part out of it; the study keeps the
    # material out as any keep-out. Without it a keep-out only holds the
    # material out (a board's bay, which the board sits in).
    parts_out = []
    for i, k in enumerate(b.get("keepOut") or []):
        if isinstance(k, dict) and k.get("partsOut"):
            from .shapes import shape_from_spec
            parts_out.append((k.get("id") or f"keepOut-{i}",
                              shape_from_spec(_abs_paths(k["shape"], base_dir), None)))

    comps = []
    for i, c in enumerate(b.get("components") or []):
        c = dict(c)
        c["id"] = c.get("id") or f"component-{i}"
        if isinstance(c.get("shape"), str):
            c["shape"] = _shape_spec(c["shape"], base_dir)
        if c.get("antenna") and c.get("shape") is None and c.get("size") is None:
            # a board described by its antenna brief is a box that size
            ab = c["antenna"]["board"]
            c["size"] = [*(ab.get("size") or np.ptp(np.asarray(ab["outline"], float), axis=0).tolist()),
                         float(ab.get("thickness", 1.6))]
        comps.append(c)
    byid = {c["id"]: c for c in comps}

    # an opening the exterior does not draw is the shape of the part in it (portshape.py)
    from .portshape import follow_parts, let_parts_in, let_plugs_in
    from .spec import _leg_direction, drawn_aperture
    plugs = {q.get("component"): q.get("type", "usb-c") for q in _listify((b.get("loads") or {}).get("connector"))}
    said = [{"connector": plugs.get(c["id"]), **c} for c in comps]
    opened, let_in = let_plugs_in(named, said, exterior, t_skin, min_member, cad, material=b.get("material", "pa12"), process=b.get("process"))
    wider, room = let_parts_in(named, said, exterior if opened is None else opened, cad, material=b.get("material", "pa12"), process=b.get("process"))
    opened, let_in = opened if wider is None else wider, {**let_in, **room}
    if opened is not None:                          # the only changes to the exterior, and only where the brief asks for them
        exterior, path = opened, os.path.join(cad, "exterior.stl")
        os.makedirs(cad, exist_ok=True)
        exterior.mesh.export(path)
        ext_spec = {"type": "mesh", "path": os.path.abspath(path)}
        b = {**b, "exterior": ext_spec}
    open_rows, open_warn = follow_parts(named, said, exterior, t_skin, cad,
                                        fixed=fixed, split=b.get("split"), material=b.get("material", "pa12"), process=b.get("process"))
    open_rows = [{**q, **let_in.get(q["id"], {})} for q in open_rows]
    b = {**b, "openings": named} if named else b
    for j, (o, p, n) in enumerate(zip(ops, op_place, named)):
        o["shape"], osh = n["shape"], shape_from_spec(n["shape"])
        # a part aligned to the opening is centred on the port the exterior
        # draws there, not on the opening's box (spec.drawn_aperture)
        ap = drawn_aperture(exterior, osh, _leg_direction(o["inward"], f"openings[{j}].inward"), float(o["depth"]))
        p["shape"] = ap if ap is not None else osh
    if ops:
        sk["openings"] = list(sk.get("openings") or []) + ops
    _, skin_shape = _skin(sk, [exterior])

    # 1. placement
    pl_opts = dict(b.get("placement") or {})
    order = list(b.get("assembly") or [c["id"] for c in comps if not c.get("installedOn")])
    order += [c["id"] for c in comps if not c.get("installedOn") and c["id"] not in order]
    unknown = [i for i in order if i not in byid]
    if unknown:
        raise ValueError(f"enclosure.assembly names {unknown}, which are not components ({list(byid)})")
    # no part can be assembled into a cavity the skin closes all round: say so
    # now, not after the way-in search has flooded every position for hours
    needing = [i for i in order if not (byid[i].get("external") or (byid[i].get("fixed") and byid[i].get("insertFrom")))]
    _check_cavity_reachable(exterior, skin_shape, lo, hi, {} if b.get("split") else {
        i: min(byid[i]["size"]) / 2 if byid[i].get("size") else _inner_ball(_fine_mesh_shape(byid[i]["shape"], None))
        if byid[i].get("shape") is not None else 0.0 for i in needing}, b.get("split"))
    skin_grid = _GridShape(skin_shape)
    fixed_grids = [(f, _GridShape(sh)) for f, sh in fixed]
    tol = float(b.get("pathTolerance", 0.25))

    def tilt_of(cid, quick=False):
        """How far this part may be turned on its way in (degrees; the
        brief's `tilt`, or the component's own): None for slides only."""
        v = byid[cid].get("tilt", b.get("tilt", 45.0))
        v = 0.0 if v is False else 45.0 if v is True else float(v)
        if v <= 0:
            return None
        # placement asks for every candidate position: a coarser grid there
        return {"max": v, **({"cells": 600_000, "minStep": 2.0, "tries": ((False, 0.0), (True, 0.0))} if quick else {})}
    rank = {gid: i for i, gid in enumerate(order)}

    def in_the_way(gid, sdf, bounds, placed, grown=None):
        earlier = [v for k, v in placed.items() if rank.get(k, 1e9) < rank.get(gid, 1e9)]
        walls = [skin_grid.sdf] + [sh.sdf for _, sh in fixed_grids]
        if grown is not None:
            walls = [lambda p, f=f: f(grown.back(p)) for f in walls]
        return _Obstacles(walls, [(sdf, bounds), *placed.values()], earlier)

    def access(gid, sdf, bounds, placed, turning=False, grown=None):
        """The way this part still gets to this position, past the skin, the
        fixed geometry and the parts that go in before it, or None. (grown:
        in the form lengthened so, formgrowth.Grown)"""
        if byid[gid].get("external") or (byid[gid].get("fixed") and byid[gid].get("insertFrom")):
            return True
        obstacles = in_the_way(gid, sdf, bounds, placed, grown)
        hint = byid[gid].get("insertFrom") if isinstance(byid[gid].get("insertFrom"), str) else None
        return _way_in(sdf, bounds, None, obstacles, (lo, hi if grown is None else hi + grown.far(hi)),
                       float(byid[gid].get("pathTolerance", tol)), hint, tilt_of(gid, quick=True) if turning else None)["insertFrom"]

    def straight(gid, pts, sdf, bounds, placed, d, need):
        """Whether the part's points keep `need` mm of room straight out along d."""
        from .handoff import _path_check
        room = in_the_way(gid, sdf, bounds, placed).solid
        return _path_check(pts, _Pen(lambda p: room(p) - need), [(d, None)], lo, hi, 0.0)[0]

    # a split exterior (shells.py) is assembled with its cover off: its own
    # pass finds the paths into the base and sets insertFrom
    split = b.get("split")
    judge = None
    if b.get("wires"):
        # what joins the parts decides the layout too: every candidate
        # position's cables are routed and laid (wires.py)
        from .wires import placement_judge
        wo = pl_opts.pop("wires", None) or {}
        judge = placement_judge(b["wires"], comps, weight=float(wo.get("weight", 0.15)),
                                physics=bool(wo.get("physics", True)))
    # an antenna on a board: the bare board's fields are solved once, and
    # every candidate layout is priced by what the wall and the other parts
    # would do to its port (antenna.py)
    antennas = []
    if any(c.get("antenna") for c in comps):
        from .antenna import both_judges, enclosure_antennas
        if on_progress:
            on_progress({"stage": "antenna", "message": "solving the bare board's fields"}, None)
        antennas, aj = enclosure_antennas(comps, skin_shape, t_skin, b.get("material"), pl_opts, base_dir,
                                          log=(lambda m: on_progress({"stage": "antenna", "message": m}, None))
                                          if on_progress else None)
        judge = both_judges(judge, aj)
    aware = pl_opts.get("assemblyAware", True) and not split

    # the screws that close the case go in through the boards' own holes: the parts placed after a board keep off their way
    sc = split.get("screws") if isinstance(split, dict) else None
    ways = {}
    if isinstance(sc, dict) and sc.get("from"):
        from .mounts import part_kind
        from .placement import component_mesh
        from .shells import screw_ways
        ways = {c["id"]: w for c in comps if part_kind(c) == "board" and not c.get("external")
                for w in [screw_ways(component_mesh(c, base_dir), sc, exterior, t_skin)] if w}

    def lay_out(turning, seats="worst", ways=ways):
        def reach(*a):
            return access(*a, turning=turning)
        reach.straight = straight
        return place(exterior, comps, skin=t_skin, openings=op_place, fixed=fixed + parts_out, rules=pl_opts,
                     judge=judge,
                     pitch=pl_opts.get("pitch"), beam=int(pl_opts.get("beam", 3)),
                     margin=pl_opts.get("margin"), on_progress=on_progress,
                     material=b.get("material", "pa12"), process=b.get("process"), seats=seats,
                     access=reach if aware else None, screws=(ways, float(split.get("margin", 0.5))) if ways else None)

    # straight ways in first: a layout every part slides into is the one
    # to have. Only when some part has no place it can slide into are
    # positions it must be turned to reach let in
    pr = lay_out(False)
    seats = "worst"
    if pr["best"] is None or pr["blocked"]:
        # no room for seats that fit at the worst sizes: by root sum square before a part is left out
        again = lay_out(False, "rss")
        if again["best"] is not None and (pr["best"] is None or len(again["blocked"]) < len(pr["blocked"])):
            pr, seats = again, "rss"
    unscrewed = None
    if ways and (pr["best"] is None or pr["blocked"]):
        # no room beside the screws: a layout without some of them before one without a part
        for how in ("worst", "rss"):
            again = lay_out(False, how, None)
            if again["best"] is not None and (pr["best"] is None or len(again["blocked"]) < len(pr["blocked"])):
                unscrewed = ", ".join(pr["blocked"]) or "every part"
                pr, seats = again, how
            if pr["best"] is not None and not pr["blocked"]:
                break
    retry = any(not failure.get("orientationConflict") for failure in pr["blocked"].values())
    if aware and (pr["best"] is None or retry) and any(tilt_of(c["id"]) for c in comps):
        if on_progress:
            on_progress({"stage": "placement", "message": "no layout by straight slides: letting parts turn"})
        again = lay_out(True, seats)
        if seats == "worst" and (again["best"] is None or again["blocked"]):
            last = lay_out(True, "rss")
            if last["best"] is not None and (again["best"] is None or len(last["blocked"]) < len(again["blocked"])):
                again = last
        if again["best"] is not None and (pr["best"] is None or len(again["blocked"]) < len(pr["blocked"])):
            pr = again
    growth = {}
    if pr["blocked"] and pl_opts.get("growth", True):
        from .formgrowth import enclosure_growth
        growth = enclosure_growth(pr, exterior, comps, pl_opts, b, op_place, fixed + parts_out, t_skin,
                                  (lambda g: lambda *a: access(*a, turning=True, grown=g)) if aware else None, on_progress)
    if layout_only:
        return {"placement": pr, "growth": growth, "seats": seats, "exterior": exterior, "skin": t_skin, "skinShape": skin_shape,
                "openings": op_place, "fixed": fixed + parts_out, "components": comps,
                "waysIn": lambda lay: _paths(
                    [o for o in order if not byid[o].get("external")], byid, lambda i: _root(i, byid),
                    {i: _GridShape(MeshShape(m)) for i, m in lay["meshes"].items()}, lay, [("skin", skin_grid)] + fixed_grids, [],
                    (lo, hi), tol, None, tilt_of)}
    if pr["best"] is None:
        raise ValueError(f"enclosure: no layout fits every component; blocked: {pr['blocked']}")

    def root(cid):
        c = byid[cid]
        while c.get("installedOn"):
            c = byid[c["installedOn"]]
        return c["id"]

    # A load on an unplaced board cannot be applied. Preserve the
    # placement diagnosis before building paths and mounts for other parts.
    for cn in _listify((b.get("loads") or {}).get("connector")):
        cid = cn["component"]
        if cid in byid and root(cid) in pr["blocked"]:
            why = pr["blocked"][root(cid)]["reason"]
            raise ValueError(f"loads.connector {cid}: group {root(cid)} could not be placed ({why})"
                             + (f". {growth['say']}" if growth else ""))

    # what only keeps its place beside another part is not carried by it: from here on it is held by the housing
    for cid, on in _apart(byid, pr["best"]["meshes"]).items():
        byid[cid].pop("installedOn")
        order.insert(order.index(root(on)), cid)
        for lay in pr["layouts"]:
            lay["components"][cid]["group"] = cid
    b = {**b, "components": [{k: v for k, v in c.items() if k != "installedOn" or byid.get(c.get("id"), c).get("installedOn")}
                             for c in b.get("components") or []]}

    rest = _axis_vec(b.get("rest", "-z"))

    # 2-3. per layout (best first): assembly paths, then mounts where they
    # block no path; the first layout every component can go into wins
    tried = []
    chosen = None
    sk0 = sk
    # mounts.py draws to the exterior's own wall: with the designer's own
    # inside parts, or a push pad's seat, the cradles hang on those instead
    # (a split push pad has no such seat: its base is drawn like any other's)
    ribs = not fixed and (bool(split) or not b.get("switch"))
    a_order = [o for o in order if not byid[o].get("external")]
    for li, lay in enumerate(pr["layouts"][:2]):
        comp_shapes = {cid: _GridShape(MeshShape(m)) for cid, m in lay["meshes"].items()}
        relief = _rim_relief(lay, byid, os.path.join(cad, f"layout{li}"),
                             _Rim(exterior, t_skin, {o["id"]: o for o in op_place}) if split and op_place else None, exterior)
        if relief:
            sk = {**sk0, "openings": list(sk0.get("openings") or []) + relief}
            _, skin_shape = _skin(sk, [exterior])
            skin_grid = _GridShape(skin_shape)
        elif sk is not sk0:
            sk, (_, skin_shape) = sk0, _skin(sk0, [exterior])
            skin_grid = _GridShape(skin_shape)
        if split:
            paths = {o: {"insertFrom": None, "how": "split: set by shells.apply_split"} for o in a_order
                     if not byid[o].get("installedOn")}
            mounts, mwarn = _mounts(comps, byid, root, lay, {}, comp_shapes, exterior, ext_spec, min_member, t_skin,
                                    cad=os.path.join(cad, f"layout{li}"), ribs=ribs)
            chosen = (lay, mounts, paths, [], mwarn, sk, skin_shape)
            break
        paths = _paths(a_order, byid, root, comp_shapes, lay, [("skin", skin_grid)] + fixed_grids, [], (lo, hi),
                       tol, on_progress, tilt_of)
        mounts, mwarn = _mounts(comps, byid, root, lay, paths, comp_shapes, exterior, ext_spec, min_member, t_skin,
                                cad=os.path.join(cad, f"layout{li}"), ribs=ribs)
        if any(v["shape"] for v in mounts.values()):
            # the cradles are printed: every path is checked again with them in
            mount_grids = [(f"mount-{k}", _GridShape(shape_from_spec(v["shape"]))) for k, v in mounts.items() if v["shape"]]
            paths = _paths(a_order, byid, root, comp_shapes, lay,
                           [("skin", skin_grid)] + fixed_grids + mount_grids, [], (lo, hi), tol, on_progress,
                           tilt_of)
        blocked = [k for k, v in paths.items() if v.get("insertFrom") is None]
        tried.append({"layout": li, "cost": lay["cost"], "blocked": blocked})
        if chosen is None or len(blocked) < len(chosen[3]):
            chosen = (lay, mounts, paths, blocked, mwarn, sk, skin_shape)
        if not blocked:
            break
    lay, mounts, paths, blocked, mwarn, sk, skin_shape = chosen
    warnings = open_warn + list(mwarn)
    if unscrewed:
        warnings.append(f"split.screws: with every screw's way through {', '.join(ways)} kept free there was no place for {unscrewed}, so "
                        "a part may stand under a hole, which then takes no screw: move the holes, or make the exterior bigger")
    for k in blocked:
        warnings.append(f"{k}: no clear way in, in up to four straight legs"
                        + (f" or turning up to {tilt_of(k)['max']:g}°" if tilt_of(k) else "")
                        + "; its keep-out covers where it sits "
                        "only. The exterior needs an opening (or a split), or the part moves")
    for k, v in pr["blocked"].items():
        warnings.append(f"{k}: no place found inside the exterior ({v['reason']})")
    warnings += [growth["say"]] if growth else []

    # what the layout reserved for a cell to grow is the brief's from here
    # on: kept clear of plastic, and what the interior report grades by
    grows = {k: v["growth"] for k, v in lay["components"].items() if v.get("growth")}
    b = {**b, "components": [{**c, "growth": grows[c["id"]]} if c.get("id") in grows else c
                             for c in b.get("components") or []]}

    # write the placed components
    comp_specs = {}
    for cid, m in lay["meshes"].items():
        p = _write_mesh(m, os.path.join(cad, f"{cid}.stl"))
        comp_specs[cid] = {"type": "mesh", "path": os.path.abspath(p)}

    def path_of(cid):
        return paths.get(root(cid), {}).get("insertFrom")

    keep = []
    for c in [c for c in comps if c["id"] in comp_specs]:
        # the part's own solid: nothing printed, drawn or designed, inside it
        k = {"id": c["id"], "bore": False, "body": True, "shape": comp_specs[c["id"]]}
        ins = path_of(c["id"])
        if ins is not None and not c.get("external"):
            k["insertFrom"] = ins
        keep.append(k)
    for cid in grows:
        # the room a pouch cell swells into: no designed material there
        for j, sh_ in enumerate(lay["components"][cid]["growthShifts"]):
            m = lay["meshes"][cid].copy()
            m.apply_translation(sh_)
            p = _write_mesh(m, os.path.join(cad, f"{cid}-grown-{j}.stl"))
            keep.append({"id": f"{cid}-growth" + (f"-{j}" if j else ""), "bore": False,
                         "shape": {"type": "mesh", "path": os.path.abspath(p)}})
    keep += [{k_: v_ for k_, v_ in k.items() if k_ != "partsOut"} if isinstance(k, dict) else k
             for k in _abs_paths(list(b.get("keepOut") or []), base_dir)]
    for k, v in mounts.items():
        if v["shape"] is None:
            continue                       # drawn below, once the loads are known (mounts.draw)
        preserve.append({"id": f"mount-{k}", "shape": v["shape"]})
        # a board on screws: the taps, shanks, heads and drivers kept clear
        keep += v.get("keepOut") or []
    # the cables: laid in this layout, followed along each part's way in,
    # and their channels kept clear of the interior
    wires_report = None
    if b.get("wires"):
        from .wires import enclosure_wires
        wb = {"skin": (skin_shape, None)}
        wb.update({f: (sh, None) for f, sh in fixed})
        wb.update({cid: (comp_shapes[cid], lay["meshes"][cid]) for cid in comp_specs})
        wb.update({f"mount-{k}": (shape_from_spec(v["shape"]), None) for k, v in mounts.items() if v["shape"]})
        try:
            wb["skin"] = (skin_shape, trimesh_from_manifold(skin_shape.to_manifold()))
        except Exception:
            pass
        wr = enclosure_wires(b, comps, lay, paths, root, wb, order, (lo, hi), out_dir, on_progress=(
            (lambda ev: on_progress(ev)) if on_progress else None))
        keep += wr["keepOut"]
        warnings += wr["warnings"]
        wires_report = wr["report"]

    # the antenna as installed: the chosen layout solved in full
    antenna_report = None
    if antennas:
        if on_progress:
            on_progress({"stage": "antenna", "message": "solving the antenna in the chosen layout"}, None)
        skin_mesh = trimesh_from_manifold(skin_shape.to_manifold())
        antenna_report = {}
        for a in antennas:
            r = a.check(lay, skin_mesh, out_dir, base_dir)
            antenna_report[a.id] = r
            if not r["ok"]:
                warnings.append(
                    f"{a.id}: the antenna's reflection inside the band is {r['installed']['inBand']['worstS11']} dB "
                    f"as installed (limit {r['limit']} dB; {r['bare']['inBand']['worstS11']} dB on the bare "
                    f"board): its resonance moved {r['change']['resonanceShift']} MHz. Retune its copper in place "
                    f"(antenna.tune on {r.get('brief', 'the installed brief')}), or move what is near it "
                    "(antenna.firstOrder says which part or wall costs most)")
            if r["takenAsMetal"]:
                warnings.append(f"{a.id}: {', '.join(r['takenAsMetal'])} taken as metal for the antenna (give "
                                "each an `rf` material, or \"ignore\", if it is not)")

    # 4. supports and loads
    r_sup = float(b.get("supportRadius", max(3.0, 2.0 * t_skin)))
    # what verify will find under a support or a mount: the fixed parts
    # when the brief has them (they are what gets checked), else the skin
    material = [sh for _, sh in fixed]
    supports = _abs_paths(b.get("supports"), base_dir)
    if not supports:
        # with no fixed parts the part stands on its skin, less the
        # openings cut through it: a rest point over an opening (a back
        # plate, a battery door) has nothing under it for verify to hold
        pts, moved = _support_points(exterior, centre, rest, r_sup, material or [skin_shape], lo, hi)
        supports = [{"shape": {"type": "sphere", "center": _r(q), "r": round(r_sup, 3)}} for q in pts]
        if moved:
            warnings.append(f"supports: the middle of the {_axis_name(rest)} face has no "
                            f"{'fixed material' if material else 'skin'} under it "
                            f"(a window or opening), so the part stands on {len(pts)} points of the "
                            f"{'fixed part' if material else 'skin'} around it instead")
    if material:
        kept = _mounts_on_material(mounts, material, lay, out_dir, warnings)
        # a cradle that carries nothing now is not material verify should
        # expect to find on the fixed part
        gone = {f"mount-{k}" for k in mounts if k not in kept}
        preserve[:] = [p for p in preserve if p["id"] not in gone]
        mounts = kept
    cases = _abs_paths(list(b.get("loadCases") or []), base_dir)
    loads = b.get("loads") or {}

    def face_slab(f, depth):
        d = _axis_vec(f)
        k = int(np.argmax(np.abs(d)))
        slo, shi = lo - 1.0, hi + 1.0
        if d[k] < 0:
            slo[k], shi[k] = lo[k] - 0.5, lo[k] + depth
        else:
            slo[k], shi[k] = hi[k] - depth, hi[k] + 0.5
        return {"type": "box", "min": _r(slo), "max": _r(shi)}

    use, use_why, pull = loads.get("use"), [], 0.0
    if use:
        from .useloads import loads_of_use
        held = sum(v["mass"] for v in mounts.values())
        kg = held + sum(q[0] for q in _shell_slices(exterior, t_skin, b.get("material", "pa12")))
        ports = [int(np.argmax(np.abs(d))) for d in (_plug_out(cn, byid, ops, op_place) for cn in _listify(loads.get("connector"))) if d is not None]
        loads, use_why, pull = loads_of_use(use, loads, kg, hi - lo, int(np.argmax(np.abs(_axis_vec(rest)))), ports)
    falls = [("rest", {"g": 1.0, "faces": [_axis_name(_axis_vec(rest))]})] if use else []
    for nm, drop in falls + ([(None, loads["drop"])] if loads.get("drop") else []):
        g = float(drop.get("g", 50.0))
        shell_slices = _shell_slices(exterior, t_skin, b.get("material", "pa12"))
        # A slice's mass is the skin's, so its inertia acts on the skin in
        # the slice, not on every node of the slice's box: on the box, the
        # load ran through the open interior, the domain pinned every cell
        # under a loaded node solid (a force acts on material), and the desk
        # hub, the remote and the tool grip had nothing left to design
        # ("every cell is preserved"). (A skin mesh intersected with the box
        # did it too, but a fine skin's mesh is a million faces, and the
        # speaker's runner died reading it.)
        faces = drop.get("faces") or _FACES
        massed = {k: v for k, v in mounts.items() if v["mass"] > 0}
        if not massed and nm is None:
            warnings.append("loads.drop: no component has a mass with a mount; no drop cases written")
        # the floor stops the part over the crush its deceleration allows:
        # from a height h at G g that is h / G, and the floor touches the
        # exterior wherever it is that close to the face (a curved side
        # meets the floor over more than its very tip)
        h = drop.get("height")
        crush = 1000.0 * float(h) / g if h else float(drop.get("contactDepth", 0.5))
        for f in faces if massed else []:
            d = _axis_vec(f)
            pts = []
            for k, v in massed.items():
                gm = [m for m in byid if root(m) == k]
                w = np.array([float(byid[m].get("mass") or 0.0) for m in gm])
                cs = np.array([lay["components"][m]["centre"] for m in gm])
                at = (w[:, None] * cs).sum(axis=0) / max(w.sum(), 1e-12)
                pts.append((k, float(v["mass"]), np.asarray(at, float), {"region": f"mount-{k}"}))
            # the shell's own mass lands too: its weight goes into the
            # floor's push and its inertia into the spin, slice by slice
            pts += [(f"shell-{j}", sm, sc, {"region": "skin", "shape": box}) for j, (sm, sc, box) in enumerate(shell_slices)]
            slab = _slab_on_material(face_slab(f, t_skin + crush), skin_shape, d, t_skin + crush)
            slab = _landing_patch(exterior, slab, pts, d, skin_shape)
            at_floor = _contact_centre(exterior, slab)
            # G is how hard the floor stops the point it hits. Off the
            # centre of mass, part of the landing goes into spin and the
            # floor's push is the effective mass's, not the whole mass's
            # (standing still, the floor carries all of it: the pendant's 1 g read 0.98 and its study was refused)
            ge = g if nm == "rest" else g * _landing_share(pts, at_floor, d)
            ls, total = [], 0.0
            for k, mi, at, tgt in pts:
                if "region" in tgt and "shape" not in tgt:
                    ls.append({**tgt, "mass": round(mi, 6), "dynamic": round(ge, 4), "gravity": f, "at": _r(at, 3)})
                else:
                    ls.append({**tgt, "force": _r(mi * 9.81 * ge * d, 3)})
                total += mi * 9.81 * ge
            # the floor holds the shell back on that face
            ls.append({"shape": slab, "force": _r(-total * d, 3), "distribution": "flat"})
            ls += _drop_spin(pts, -total * d, at_floor, 9.81 * ge * d)
            shell_kg = sum(q[0] for q in shell_slices)
            cases.append({"name": nm or f"drop{f}", "loads": ls,
                          **({"falls": {"parts": round(sum(v["mass"] for v in massed.values()), 6), "shell": round(shell_kg, 6)}}
                             if shell_kg > 0 else {})})
    for i, sq in enumerate(_listify(loads.get("squeeze"))):
        a = str(sq.get("axis", "x")).lstrip("+-")
        d = _axis_vec("+" + a)
        F = float(sq["force"])
        r = float(sq.get("radius", 8.0))
        c0 = np.asarray(sq.get("at", centre), float)
        p1, p2 = _surface_point(exterior, c0, d), _surface_point(exterior, c0, -d)
        cases.append({"name": sq.get("name", f"squeeze-{a}" + (f"-{i}" if i else "")), "loads": [
            {"shape": {"type": "sphere", "center": _r(p1), "r": r}, "force": _r(-F * d, 3)},
            {"shape": {"type": "sphere", "center": _r(p2), "r": r}, "force": _r(F * d, 3)}],
            # a grip against the product's own weight (useloads.py) goes up with the shell, as a landing does
            **({"falls": {"parts": round(held, 6), "shell": round(kg - held, 6)}} if use and sq.get("name") == "lift" and kg > held else {})})
    for i, pz in enumerate(_listify(loads.get("press"))):
        f = pz.get("face", "+z")
        n = _axis_vec(f)
        F = float(pz["force"])
        at = np.asarray(pz["at"], float)
        if at.size == 2:
            # a point on the face, given in the face's two other axes
            k = int(np.argmax(np.abs(n)))
            full = centre.copy()
            full[[j for j in range(3) if j != k]] = at
            at = full
        p = _surface_point(exterior, at, n) if exterior.sdf(at[None])[0] <= 0 else at
        cases.append({"name": pz.get("name", f"press-{i}"), "loads": [
            {"shape": {"type": "sphere", "center": _r(p), "r": float(pz.get("radius", 5.0))},
             "force": _r(-F * n, 3)},
            {"shape": face_slab(_axis_name(-n), t_skin + 0.5), "force": _r(F * n, 3)}]})
    # connectors: a plug pushed in, pulled out and levered sideways
    # (connectors.py), into the mount the socket's board sits on, the hand
    # holding the face across from the port
    shift_limits = []
    ops_by_id = {p["id"]: p for p in op_place}
    for cn in _listify(loads.get("connector")):
        from .connectors import connector_cases
        cid = cn["component"]
        if cid not in byid or cid not in lay["components"]:
            raise ValueError(f"loads.connector.component {cid!r}: not a placed component")
        if root(cid) not in mounts:
            warnings.append(f"loads.connector {cid}: its board ({root(cid)}) has no mount; the plug loads go "
                            "into the socket's own body, which the interior does not hold")
        region = f"mount-{root(cid)}" if root(cid) in mounts else None
        if region is None:
            continue
        out = _plug_out(cn, byid, ops, op_place)
        if out is None:
            raise ValueError(f"loads.connector {cid}: give `out` (the way the plug comes out), or align the "
                             "component to an opening")
        blo, bhi = (np.asarray(v, float) for v in lay["components"][cid]["bounds"])
        c0 = 0.5 * (blo + bhi)
        k = int(np.argmax(np.abs(out)))
        mouth = c0.copy()
        mouth[k] = bhi[k] if out[k] > 0 else blo[k]
        ext = bhi - blo
        across = [j for j in range(3) if j != k]
        wide = np.eye(3)[max(across, key=lambda j: ext[j])]
        # the socket's shift is what its opening sees: counted against the
        # skin around the port (its best-fit rigid motion), not the far
        # face the hand holds, so the whole shell bending on the hand does
        # not read as the plug binding in its opening
        max_shift = cn.get("maxShift")
        if max_shift is None:
            max_shift = _socket_shift_limit(cn, cid, root, byid, ops_by_id, out, wide, mouth)
        R = max(SURROUND_MM, float(np.max(ext)))
        surround = {"region": "skin", "shape": {"type": "box", "min": _r(blo - R), "max": _r(bhi + R)}}
        cc, clear = connector_cases(
            cn.get("type", "usb-c"), region=region, mouth=mouth, out=out, wide=wide,
            hold={"shape": face_slab(_axis_name(-out), t_skin + 0.5)}, name=cn.get("name", cid),
            insert=cn.get("insert"), withdraw=cn.get("withdraw"), side=cn.get("side"), lever=cn.get("lever"),
            abuse=bool(cn.get("abuse", False)), wrench=cn.get("wrench"), max_shift=max_shift,
            relative=surround)
        cases += cc
        if clear:
            shift_limits.append(clear)
        # the socket's keep-out says it is one, so a split can choose the cut
        # and the faces that hold it against these forces (capture.py)
        for k_ in keep:
            if k_.get("id") == cid:
                k_["connector"] = {"type": cn.get("type", "usb-c"), "out": _r(out), "wide": _r(wide),
                                   "surround": surround,
                                   # what its legs give before a face has to take the force for them: the socket
                                   # against its board, not the board against the shell
                                   "maxShift": float(max_shift if cn.get("maxShift") is not None or root(cid) == cid else SOCKET_SHIFT),
                                   **{f: cn[f] for f in ("insert", "withdraw", "side", "abuse", "retention")
                                      if cn.get(f) is not None}}
    # rattle: every mounted component held still in the hand (feel.py
    # isolate with upTo): its resonance above the handling band, and a knock
    # at `g` moving it under maxTravel on its mount
    rattle = loads.get("rattle")
    rattle_targets = []
    if rattle is not None:
        want = rattle.get("components")
        hold = rattle.get("hold") or {"region": "skin"}
        for k, v in mounts.items():
            if v["mass"] <= 0 or (want and k not in want):
                continue
            rattle_targets.append({
                "kind": "isolate", "name": f"rattle-{k}", "hold": hold, "mount": {"region": f"mount-{k}"},
                "rigid": True, "kg": round(v["mass"], 6), "upTo": float(rattle.get("band", 150.0)),
                "maxAmplification": float(rattle.get("maxAmplification", 1.25)),
                "maxTravel": float(rattle.get("maxTravel", 0.1)), "shockG": float(rattle.get("g", 5.0))})
        if not rattle_targets:
            warnings.append("loads.rattle: no component has a mass with a mount; nothing to hold still")
    if not cases and not b.get("switch") and not b.get("feel") and not rattle_targets:
        raise ValueError("enclosure: nothing to design for; give loads (use, drop, squeeze, press, connector), loadCases, a "
                         "switch or a feel block")

    study = {"name": b.get("name", "enclosure"),
             "description": b.get("description", "the inside of a fixed exterior (loadpath enclosure)"),
             "designSpace": ext_spec, "skin": sk, "preserve": preserve, "keepOut": keep,
             "material": b.get("material", "pa12"), "minMember": min_member}
    if cases:
        study["supports"] = supports
        study["loadCases"] = cases
        study["goal"] = dict(b.get("goal") or {"safetyFactor": 2.0})
        if shift_limits:
            study["goal"]["clearances"] = list(study["goal"].get("clearances") or []) + shift_limits
    # heat: watts per component into the study's thermal block when the
    # brief has one (verify reports the temperatures); a cooling block
    # passes through untouched
    # (only with a thermal block: a coupled thermal solve costs several
    # times a structural one, for heat that rarely sizes a printed part)
    heat = [{"region": c["id"], "watts": float(c["watts"])} for c in comps if c.get("watts") and c["id"] in comp_specs]
    if b.get("thermal"):
        th = dict(b.get("thermal") or {})
        th["heat"] = list(th.get("heat") or []) + heat
        study["thermal"] = th
    if milling is not None:
        study["milling"] = milling
    elif b.get("process") is not None:
        study["process"] = b["process"]
    for k in ("resolution", "maxIterations", "printDirection", "drains", "cooling", "feel", "structure"):
        if b.get(k) is not None:
            study[k] = b[k]
    if rattle_targets:
        fb = dict(study.get("feel") or {})
        fb["targets"] = list(fb.get("targets") or []) + rattle_targets
        study["feel"] = fb
    if b.get("cooling") is not None:
        # the cooling block's components from the parts list: each part's
        # watts and maxTemp (and conductivity) on its own keep-out, unless
        # the block names that part itself
        co = dict(b["cooling"])
        named = {c.get("region") for c in co.get("components") or []}
        co["components"] = list(co.get("components") or []) + [
            {"region": c["id"], **{k: c[k] for k in ("watts", "maxTemp", "conductivity") if c.get(k) is not None}}
            for c in comps if c["id"] in comp_specs and c["id"] not in named and not c.get("external")
            and any(c.get(k) is not None for k in ("watts", "maxTemp", "conductivity"))]
        if not co["components"]:
            warnings.append("cooling: no component has watts or maxTemp; the cooling block has nothing to do")
        study["cooling"] = co

    # a push pad: handoff reads the plunger and its seat off the placed parts
    handoff_report = None
    if b.get("switch"):
        from .handoff import handoff as _handoff
        hb = {"name": study["name"], "exterior": ext_spec, "skin": sk, "material": study["material"],
              "minMember": min_member,
              "components": [{"id": c["id"], "shape": comp_specs[c["id"]],
                              **{k: c[k] for k in ("role", "installedOn", "external", "clearance") if k in c},
                              # (a split product's ways in are found with the cover off, shells.py)
                              **({"insertFrom": path_of(c["id"]) or _axis_name(-rest), "fixed": True}
                                 if (split or path_of(c["id"]) is not None) and not c.get("installedOn") else {})}
                             for c in comps if c["id"] in comp_specs],
              "assembly": order, "switch": b["switch"], "rest": _axis_name(rest),
              "fixed": [{"id": p["id"], "shape": p["shape"]} for p in preserve]}
        h = _handoff(hb, None)
        hs = h["study"]
        handoff_report = h["report"]
        study["switch"] = hs["switch"]
        have = {p["id"] for p in study["preserve"]}
        study["preserve"] += [p for p in hs["preserve"] if p["id"] not in have]
        have = {k["id"] for k in study["keepOut"]}
        study["keepOut"] += [k for k in hs["keepOut"] if k["id"] not in have]
        if not cases:
            study["supports"], study["loadCases"] = hs["supports"], hs["loadCases"]
        warnings += handoff_report.get("warnings", [])

    # what holds each part, drawn to the loads now on it (mounts.py). A
    # split product's is drawn once the cut and its joints are chosen
    # (shells.apply_split), from the same list
    from .feel import falls_onto
    mounting = None
    todo = [k for k, v in mounts.items() if v["shape"] is None]
    if todo:
        from . import mounts as _mt
        items, others = _mounting_items(todo, comps, byid, root, lay, paths, mounts, b.get("material", "pa12"), _process_kind(study),
                                        {root(cn["component"]) for cn in _listify(loads.get("connector")) if cn["component"] in byid})

        def cradles(ids):
            got, w_ = _mounts(comps, byid, root, lay, {} if split else paths, comp_shapes, exterior, ext_spec,
                              min_member, t_skin, cad=os.path.join(cad, "cradles"), only=ids)
            made = {"preserve": [{"id": k, "shape": v["shape"]} for k, v in got.items()]}
            _localize(made, out_dir)
            return {r_["id"]: r_["shape"] for r_ in made["preserve"]}, w_
        mounting = {"items": items, "others": others, "cradles": cradles,
                    "switch": ((b.get("switch") or {}).get("component") or next((c["id"] for c in comps if c.get("role") == "switch"), None))
                    if b.get("switch") else None}
        study["keepOut"] += [{k: v for k, v in r_.items() if k != "gap"} for r_ in _mt.rooms(
            items, b.get("material", "pa12"), _process_kind(study), None, out_dir,
            {k["id"]: k.get("insertFrom") for k in study["keepOut"]
             if not any(_turns(x) for x in _legs_of(k.get("insertFrom")) or [])},
            {pid: (d, deep) for pid, d, deep, _t in falls_onto(study)})]
        if not split:
            ups = [np.asarray(it["legs"][-1][0], float) for it in items if it["legs"] and not _turns(it["legs"][-1])]
            up = ups[0] if ups else -_axis_vec("-z")
            # a wire's channel was just written beside the study, not beside the brief
            avoid = [shape_from_spec(k["shape"], out_dir if k["id"].startswith("wire-") else base_dir) for k in study["keepOut"]
                     if k["id"] not in byid and not _mt.is_room(k["id"], byid)]
            r_ = _mt.draw(study, items, exterior, [_mt.Shell("whole", up, skin_shape.sdf, avoid, set(todo))],
                          out_dir, extra=others)
            mounting = {**r_["report"], "warnings": r_["warnings"]}
            warnings += r_["warnings"]
            if r_["empty"]:
                got, w_ = cradles(r_["empty"])
                study["preserve"] += [{"id": f"mount-{k}", "shape": v} for k, v in got.items()]
                warnings += w_ + [f"{k}: no rib fits round it; a cradle instead" for k in got]

    from .schema import lint
    issues = [x for x in lint(study, "study") if x["level"] == "error"]
    placement = {k: {kk: vv for kk, vv in v.items()} for k, v in lay["components"].items()}
    from .interiorfits import too_tight
    tight_parts = too_tight(comps, placement, b.get("material", "pa12"), _process_kind(study))
    warnings += [x.pop("say") for x in tight_parts]
    for k, v in placement.items():
        # a part aligned to an opening that did not get to its asked depth:
        # a plug may not reach a socket set back in the wall
        if v.get("recess") is not None and v.get("recessAsked") is not None \
                and abs(v["recess"] - v["recessAsked"]) > RECESS_TOL:
            warnings.append(f"{k}: sits {v['recess']:.2f} mm behind its opening, {v['recessAsked']:g} asked: it "
                            "could not get further in (the opening narrower than the part, or something in the "
                            "way). Check the part's shape against the opening's")
        port = v.get("port") or {}
        for a_, d_ in (port.get("offset") or {}).items():
            if abs(d_) > OPENING_OFF:
                warnings.append(f"{k}: sits {abs(d_):.2f} mm off the middle of opening {port['opening']} in {a_}: "
                                "something in the way holds it off")
        if v.get("askew") and v["group"] == k:
            q, how = v["askew"], (mounts.get(k) or {}).get("type")
            say = f"{k}: it fits only turned {q['degrees']:g} degrees about {q['about']}"
            if how == "ribs":
                # mounts.py stands every seat and press square to the way the shell opens
                say += (f". A shell that opens along {q['about']} meets its faces square; opened any other way"
                        if isinstance(q["about"], str) else ". Whichever way the shell opens") + \
                    ", its ribs meet its faces on a slant, bear on an edge, and are sized as if those faces were level: " \
                    "give it a mount of its own"
            elif how != "holes":
                say += ". What holds it was drawn for a part square to the product: check that it bears on its faces"
            warnings.append(say)
        if v.get("growthAsked", 0.0) > v.get("growth", 0.0) + 1e-3:
            warnings.append(f"{k}: {v.get('growth', 0.0):.2f} mm left for the cell to swell, {v['growthAsked']:.2f} "
                            "wanted: the exterior has no more. Ask the cell's maker how far it grows, or give it "
                            "a thinner cell")
        tight = {a_: g_ for a_, g_ in (port.get("gapEachSide") or {}).items() if g_ < 0}
        if tight:
            warnings.append(f"{k}: wider than its opening {port['opening']} by "
                            + ", ".join(f"{-2 * g_:.1f} mm in {a_}" for a_, g_ in tight.items())
                            + ", so it can only look out through it, not reach into it")
    report = {"placement": {"components": placement, "order": pr["order"], "given": pr["given"],
                            "centerOfMass": lay["centerOfMass"], "mass": lay["mass"], "pitch": pr["pitch"],
                            **{k_: lay[k_] for k_ in ("balance", "spare") if lay.get(k_)},
                            **({"tooTight": tight_parts} if tight_parts else {}),
                            "layoutsTried": tried, "blocked": pr["blocked"],
                            **({"growth": growth} if growth else {}), "seconds": pr["seconds"]},
              "assembly": {"order": order, "components": {k: {kk: vv for kk, vv in v.items() if kk != "legs"}
                                                          for k, v in paths.items()},
                           "steps": _steps(order, byid, root, paths, lay)},
              "mounts": {k: {"side": v["side"], "massKg": round(v["mass"], 6),
                             **({kk: v[kk] for kk in ("type", "screws") if kk in v})} for k, v in mounts.items()},
              **({"holding": {k: mounting[k] for k in ("parts", "features")}} if mounting and "parts" in mounting else {}),
              **({"boards": boards} if boards else {}),
              **({"openings": open_rows} if open_rows else {}),
              "loadCases": [c["name"] for c in cases], "supports": supports, **({"use": use_why} if use else {}),
              **({"handoff": handoff_report} if handoff_report else {}),
              **({"wires": wires_report} if wires_report is not None else {}),
              **({"antenna": antenna_report} if antenna_report is not None else {}),
              "warnings": warnings, "lint": issues, "seconds": round(time.time() - t0, 1)}
    if boards:
        warnings += [f"{r['id']} (KiCad): {w}" for r in boards for w in r["warnings"]]
    return {"study": study, "report": report, "layout": lay, "brief": b,
            "mounting": ({**mounting, "pull": pull} if mounting and pull else mounting) if split else None}


def _turns(leg) -> bool:
    from .motion import _is_turn
    return _is_turn(leg)


def _process_kind(study):
    from .fits import _process_of
    return _process_of(study)[0]


def _apart(byid: dict, meshes: dict) -> dict:
    """{component: what it was said to be installed on} where the two do not meet, within the thickest layer that could stick them
    together (fastened.LAYER), and no `joint` says what else does. Four magnets that find a pendant's charger were placed with its
    contact, 1.5 mm off it, so nothing was drawn to hold them."""
    from .fastened import LAYER
    from .shapes import manifold_from_trimesh
    out = {}
    solid = {i: manifold_from_trimesh(m) for i, m in meshes.items()}
    for i, c in byid.items():
        on = c.get("installedOn")
        if on in solid and i in solid and not c.get("joint") and not c.get("external") and solid[i].min_gap(solid[on], 2 * LAYER) > LAYER:
            out[i] = on
    return out


def _mounting_items(todo, comps, byid, root, lay, paths, mounts, material=None, process=None, plugged=()):
    """What mounts.py needs to know of each part it holds, and of the parts
    it only has to keep clear of. plugged: the parts a plug pushes on."""
    from .interiorfits import seat_play
    from .mounts import PART_TOL, part_kind
    if isinstance(material, list):
        material = material[0]
    out, others = [], []
    for c in comps:
        cid = c["id"]
        if c.get("installedOn") or cid not in lay["meshes"]:
            continue
        # what the layout left between what stands each side of it caps the play of its seat
        ends = [[((lay["components"][cid].get("why") or {}).get(a) or {}).get(q) or {} for q in "-+"] for a in "xyz"]
        room = [None if any(e.get("gap") is None for e in ee) else sum(float(e["gap"]) for e in ee) for ee in ends]
        mem = [cid] + [m for m in byid if m != cid and root(m) == cid and m in lay["meshes"]]
        w = np.array([float(byid[m].get("mass") or 0.0) for m in mem])
        cs = np.array([lay["components"][m]["centre"] for m in mem], float)
        com = (w[:, None] * cs).sum(axis=0) / w.sum() if w.sum() > 0 else cs[0]
        held = c.get("held")
        it = {"id": cid, "members": mem, "meshes": [lay["meshes"][m] for m in mem],
              "mass": float((mounts.get(cid) or {}).get("mass", w.sum())), "com": com, "kind": part_kind(c),
              "tol": float(c.get("tolerance") or PART_TOL), "growth": c.get("growth"),
              "held": held.get("by") if isinstance(held, dict) else held, "heldAs": held,
              "legs": _legs_of((paths.get(cid) or {}).get("insertFrom")) or None,
              "fit": seat_play(c, np.ptp(lay["meshes"][cid].vertices, axis=0), material, process, room=room),
              "external": bool(c.get("external")), "holds": cid in todo,
              # may move in its opening, and be stopped by it: a button, a light pipe. Not a board, whose pins through a lid are
              # soldered to it, nor what a plug pushes on
              "through": bool(c.get("through")) and part_kind(c) != "board" and cid not in plugged}
        (out if cid in todo else others).append(it)
    return out, others


class _GridShape:
    """A shape read off a precomputed distance grid (trilinear): the same
    answer as the shape to a fraction of the pitch, at one interpolation per
    point, for the many thousand points an assembly path is checked at."""

    kind = "grid"

    # Past this many nodes the pitch grows: a 220 x 190 x 95 mm handheld at
    # 0.3 mm is 150M nodes, and evaluating them in one call asked for tens of
    # GB (the Imprint Pro scanner was killed at 15 GB before placement began).
    MAX_NODES = 24_000_000
    CHUNK = 2_000_000

    def __init__(self, shape, pitch: float = 0.3, pad: float = 2.0, max_nodes: int | None = None):
        from .shapes import Box
        lo, hi = shape.bounds()
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.o = self.lo - pad
        span = self.hi + pad - self.o
        cap = int(max_nodes or self.MAX_NODES)
        if np.prod(np.ceil(span / pitch) + 1) > cap:
            pitch = float((np.prod(span) / cap) ** (1.0 / 3.0)) * 1.02
        n = np.ceil(span / pitch).astype(int) + 1
        axes = [self.o[i] + np.arange(n[i]) * pitch for i in range(3)]
        # evaluate a slab of x at a time, so memory stays at the grid itself
        g = np.empty(tuple(n), np.float32)
        per = max(1, self.CHUNK // int(n[1] * n[2]))
        yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), -1).reshape(-1, 2)
        for i0 in range(0, n[0], per):
            xs = axes[0][i0:i0 + per]
            P = np.column_stack([np.repeat(xs, len(yz)), np.tile(yz, (len(xs), 1))])
            g[i0:i0 + len(xs)] = shape.sdf(P).reshape(len(xs), n[1], n[2])
        self.g = g
        self.h = pitch
        self.box = Box(self.o, self.o + (n - 1) * pitch)
        self.shape = shape

    def sdf(self, p):
        from . import trilerp
        p = np.asarray(p, float).reshape(-1, 3)
        if trilerp.many(p, self.g, 1):
            return trilerp.grid_sdf(self.g, p, self.o, self.h, 0.0, self.lo, self.hi, 1.0)
        c = ((p - self.o) / self.h).T
        inside = np.all((c >= 0) & (c <= (np.asarray(self.g.shape)[:, None] - 1)), axis=0)
        out = np.empty(len(p))
        if inside.any():
            out[inside] = trilerp.sample(self.g, c[:, inside])
        if (~inside).any():
            q = np.maximum(np.maximum(self.lo - p[~inside], p[~inside] - self.hi), 0.0)
            out[~inside] = np.maximum(np.linalg.norm(q, axis=1), 1.0)
        return out

    def bounds(self):
        return self.lo.copy(), self.hi.copy()


def _surface_points(mesh, spacing: float = 0.5, cap: int = 2500):
    """What stands for a part on its way in: its surface, every `spacing` mm
    or so (a part cannot pass through a skin without its surface doing so),
    and its corners."""
    import trimesh
    n = int(min(cap, max(300, mesh.area / spacing ** 2)))
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    return np.vstack([pts, np.asarray(mesh.vertices)[:2000]])


def _group_sdf(ids, shapes):
    def f(p):
        out = None
        for i in ids:
            d = shapes[i].sdf(p)
            out = d if out is None else np.minimum(out, d)
        return out
    return f


class _Obstacles:
    """What a part on its way in may not enter, as one distance: the fixed
    bodies less every part's own place, and the parts already in. fixed:
    distance functions; cuts, placed: [(distance function, bounds)].

    `solid` is the same wherever it is inside something and only somewhere
    positive elsewhere: each part is read in its own box, and the cuts only
    where something fixed is. The path search asks nothing else of its
    millions of cells."""

    def __init__(self, fixed, cuts, placed):
        self.fixed, self.cuts, self.placed = fixed, cuts, placed

    def __call__(self, p):
        c = np.min([fn(p) for fn, _ in self.cuts], axis=0)
        o = np.full(len(p), np.inf)
        for fn in self.fixed:
            o = np.minimum(o, np.maximum(fn(p), -c))
        for fn, _ in self.placed:
            o = np.minimum(o, fn(p))
        return o

    @staticmethod
    def _within(parts, p):
        out = np.full(len(p), np.inf)
        for fn, (lo, hi) in parts:
            i = np.nonzero(np.all((p >= np.asarray(lo)) & (p <= np.asarray(hi)), axis=1))[0]
            if len(i):
                out[i] = np.minimum(out[i], fn(p[i]))
        return out

    def solid(self, p):
        o = np.full(len(p), np.inf)
        for fn in self.fixed:
            o = np.minimum(o, fn(p))
        i = np.nonzero(o < 0)[0]
        if len(i):
            o[i] = np.maximum(o[i], -self._within(self.cuts, p[i]))
        return np.minimum(o, self._within(self.placed, p))


def _paths(order, byid, root, comp_shapes, lay, fixed, placed0, exit_bounds, tol, on_progress=None,
           tilt_of=None) -> dict:
    """Each component's way in, in assembly order (placement.insertion_path
    on a grid, then checked exactly along its legs with
    handoff._path_check). A component travels with what is installed on
    it; the fixed geometry is there less every component's place; the parts
    already in are in the way."""

    groups = {}
    for cid in byid:
        if cid in comp_shapes:
            groups.setdefault(root(cid), []).append(cid)

    def box(ids):
        b = [lay["components"][i]["bounds"] for i in ids]
        return np.min([x[0] for x in b], axis=0), np.max([x[1] for x in b], axis=0)
    cuts = [(comp_shapes[i].sdf, box([i])) for i in comp_shapes]
    out, placed = {}, list(placed0)
    for cid in order:
        if byid[cid].get("installedOn") or cid not in groups:
            continue
        grp = groups[cid]
        if on_progress:
            on_progress({"stage": "assembly", "message": f"a way in for {cid}"}, None)
        obstacles = _Obstacles([s.sdf for _, s in fixed], cuts,
                               [(_group_sdf(groups[g], comp_shapes), box(groups[g])) for g in placed])
        b = [lay["components"][g]["bounds"] for g in grp]
        blo, bhi = np.min([x[0] for x in b], axis=0), np.max([x[1] for x in b], axis=0)
        c = byid[cid]
        ctol = float(c.get("pathTolerance", tol))
        rec = {"travelsWith": grp[1:]}
        if c.get("fixed") and c.get("insertFrom") is not None:
            rec.update({"insertFrom": c["insertFrom"], "how": "as given"})
        else:
            hint = c.get("insertFrom") if isinstance(c.get("insertFrom"), str) else None
            pts = np.vstack([_surface_points(lay["meshes"][g]) for g in grp])
            rec.update(_way_in(_group_sdf(grp, comp_shapes), (blo, bhi), pts, obstacles, exit_bounds, ctol, hint,
                               tilt_of(cid) if tilt_of else None))
        out[cid] = rec
        placed.append(cid)
    return out


class _Pen:
    """handoff._Obstacles' interface over one obstacle distance function."""

    names = ["the skin, fixed geometry or a part already in"]

    def __init__(self, fn):
        self.fn = getattr(fn, "solid", fn)          # only depths are asked for

    def penetration(self, p):
        return -self.fn(p), np.zeros(len(p), int)


def _way_in(part_sdf, bounds, pts, obstacles, exit_bounds, tol, hint=None, tilt=None) -> dict:
    """A part's way in: the fewest straight legs on the grid
    (placement.insertion_path), then checked exactly along those legs at
    the part's surface points (handoff._path_check). The grid can be half a
    cell out, so a path the exact check refuses is searched again with the
    grid's tolerance tightened. A part with no straight way in is tried
    turning (`tilt`: {max, cells, minStep}; _tilt_in)."""
    from .handoff import _path_check
    from .placement import insertion_path

    fine = pts
    if pts is None:
        lo_, hi_ = bounds

        def inner(n):
            """Points just under the part's surface, n[i] across its box."""
            g = np.stack(np.meshgrid(*[np.linspace(lo_[i], hi_[i], n[i]) for i in range(3)], indexing="ij"),
                         -1).reshape(-1, 3)
            d = part_sdf(g)
            q = g[(d <= 0) & (d > -1.5)]
            return q if len(q) else g[d <= 0]
        pts = inner((12, 12, 12))
        # no more than 0.8 mm apart: a thin wall is not stepped between
        fine = inner([int(np.clip(np.ceil((hi_[i] - lo_[i]) / 0.8) + 1, 3, 80)) for i in range(3)])
    # straight out in one leg needs no search: the same directions in the
    # same order as the grid would try them, checked exactly
    from .placement import _DIRS
    hv = _axis_vec(hint) if isinstance(hint, str) else np.zeros(3)
    for d in sorted(_DIRS, key=lambda v: -float(v @ hv)):
        ok, pen, _, _, _ = _path_check(fine, _Pen(obstacles), [(d, None)], *exit_bounds, tol)
        if ok:
            return {"insertFrom": _axis_name(d), "legs": 1, "worstPenetration": round(float(pen), 3)}
    pitch = 0.4
    last = None
    for k, gtol in enumerate((tol, tol - 0.3 * pitch, tol - 0.6 * pitch, tol - 0.9 * pitch)):
        r = insertion_path(part_sdf, bounds, obstacles, exit_bounds, pitch=pitch, tol=gtol, hint=hint)
        if r is None:
            break
        legs = [(d, n * r["pitch"]) for d, n in r["legs"] if n > 0]
        if not legs:
            legs = [(r["legs"][-1][0], None)]
        lg = [(d, L) for d, L in legs[:-1]] + [(legs[-1][0], None)]
        lg = _settle_legs(pts, obstacles, lg, exit_bounds, r["pitch"])
        ok, pen, _, where, dist = _path_check(pts, _Pen(obstacles), lg, exit_bounds[0], exit_bounds[1], tol)
        if len(lg) == 1:
            ins = _axis_name(lg[0][0])
        else:
            ins = [{"toward": _axis_name(d), "length": round(float(L), 2)} for d, L in lg[:-1]] + \
                [_axis_name(lg[-1][0])]
        rec = {"insertFrom": ins, "legs": len(lg), "worstPenetration": round(float(pen), 3)}
        if ok:
            return rec
        last = {"insertFrom": None, "closest": ins, "worstPenetration": round(float(pen), 3),
                "at": _r(where, 2), "after": round(dist, 2)}
    # a big part in a snug place: past placement._PATH_CELLS the grid's
    # pitch grows to a millimetre or more, every contact reads as blocked
    # and the grid search finds nothing, or only a route that is blocked
    # when checked exactly. Try each straight way out exactly at the part's
    # surface points, then each two-leg way (a short move along an axis,
    # then out along an axis: a board pressed down out of a cup, then back)
    if last is None or last.get("insertFrom") is None:
        from .placement import _DIRS
        _an = _axis_name
        hv = _axis_vec(hint) if isinstance(hint, str) else np.zeros(3)
        order = sorted(_DIRS, key=lambda v: -float(v @ hv))
        best = last if last is not None and last.get("closest") is not None else None
        pen_ = _Pen(obstacles)
        lo_, hi_ = exit_bounds
        for d in order:
            ok, pen, _, where, dist = _path_check(pts, pen_, [(d, None)], lo_, hi_, tol)
            if ok:
                return {"insertFrom": _an(d), "legs": 1, "worstPenetration": round(float(pen), 3),
                        "search": "straight, exact (the grid was too coarse)"}
            if best is None or dist > best["after"]:
                best = {"insertFrom": None, "closest": _an(d), "worstPenetration": round(float(pen), 3),
                        "at": _r(where, 2), "after": round(dist, 2)}
        axes = [v for v in order if np.count_nonzero(np.abs(v) > 1e-9) == 1]
        span = float(np.max(np.asarray(hi_, float) - np.asarray(lo_, float)))
        for d2 in axes:
            for d1 in axes:
                if abs(float(d1 @ d2)) > 0.5:
                    continue
                for L in (2.0, 5.0, 10.0, 20.0, 40.0):
                    if L > span:
                        break
                    lg = [(d1, L), (d2, None)]
                    ok, pen, _, where, dist = _path_check(pts, pen_, lg, lo_, hi_, tol)
                    if ok:
                        return {"insertFrom": [{"toward": _an(d1), "length": L}, _an(d2)], "legs": 2,
                                "worstPenetration": round(float(pen), 3),
                                "search": "two legs, exact (the grid was too coarse)"}
        last = best
    if tilt and float(tilt.get("max", 0)) > 0:
        rec = _tilt_in(part_sdf, bounds, pts, obstacles, exit_bounds, tol, tilt)
        if rec is not None:
            return rec
    return last or {"insertFrom": None}


def _tilt_in(part_sdf, bounds, pts, obstacles, exit_bounds, tol, tilt) -> dict | None:
    """A way in for a part that has to turn (a board longer than its
    opening: one end in first at a tilt, then laid flat). The route comes
    off a grid of positions and tilts (placement.insertion_motion) as a
    staircase a cell or a tilt step at a time; it is reduced to a few
    slides and pivots, each walked exactly at the part's surface points
    (motion.simplify). tilt: {max (degrees), cells, minStep, pitch, tries
    ((snug, room) per grid search)}."""
    from .placement import insertion_motion

    pen = _Pen(obstacles).penetration
    lo, hi = np.asarray(exit_bounds[0], float), np.asarray(exit_bounds[1], float)
    # with room first (every cell the part touches counts as the part,
    # grown 0.3 mm: the least tilt that is comfortable, on a route no thin
    # wall slips through and that cuts nothing as a keep-out), then with
    # half a cell, then snug (only the cells whose centres are in the part:
    # gaps under half a cell open up, and the exact check sorts out the rest)
    few = pts[::max(1, len(pts) // 500)]
    for snug, room in tilt.get("tries", ((False, 0.3), (False, 0.0), (True, 0.0))):
        r = insertion_motion(part_sdf, bounds, obstacles, exit_bounds, pitch=float(tilt.get("pitch", 0.5)),
                             tol=tol, max_tilt=float(tilt["max"]), cells=int(tilt.get("cells", 1_500_000)),
                             min_step=float(tilt.get("minStep", 1.5)), snug=snug, room=room)
        if r is None:
            continue
        rec = _tilt_legs(r, pts, few, pen, bounds, lo, hi, tol)
        if rec is not None:
            return rec
    return None


def _tilt_legs(r, pts, few, pen, bounds, lo, hi, tol) -> dict | None:
    """A grid route (placement.insertion_motion) as checked legs, or None."""
    from .motion import end_pose, legs_to_spec, max_tilt, path_check, rotation, settler, simplify

    c = r["centre"]
    way = []
    for deg, t in r["way"]:
        R = rotation(r["axis"], deg)
        way.append((R, c - R @ c + t))
    # the grid's poses are a cell out either way: each one a move ends on
    # is first walked to where the part is clear (a share of the points
    # finds the way, all of them decide)
    reach = float(np.linalg.norm(0.5 * (np.asarray(bounds[1], float) - np.asarray(bounds[0], float))))

    def depth(pose, P=few):
        return float(pen(P @ pose[0].T + pose[1])[0].max())

    # the obstacles are read off distance grids, good to a tenth of a
    # millimetre at a sharp rim: a path that clears them by that much cuts
    # nothing as a keep-out (the desk hub's connector, let within 0.03 mm
    # of the door's rim, took 0.1 mm^3 of it). Asked for first; then no
    # touch; then the path tolerance. The part may sit closer than that
    # where it is (in a cradle), so the move away from there is let be as
    # close as it starts
    home = depth(way[0], pts)
    for strict in dict.fromkeys((-0.1, min(tol, 0.05), tol)):
        nudge = settler(depth, r["axis"], c, reach, r["pitch"], strict)
        first = max(strict, min(tol, home + 0.05))

        def settle(pose, nudge=nudge, strict=strict):
            q = nudge(pose)
            return q if q is not None and depth(q, pts) <= strict else None

        def clear(leg, start, strict=strict, first=first):
            lim = first if start is way[0] else strict
            ok, worst = path_check(pts, pen, [leg], lo, hi, max(lim, 0.0), start=start)[:2]
            return ok and (lim >= 0 or _leg_depth(pts, pen, leg, lo, hi, start) <= lim)

        legs = simplify(way, clear, settle, centre=c, reach=reach)
        if not legs:
            continue
        if len(legs[-1]) == 2:
            # the last slide goes on out, if on out is clear
            before = end_pose(legs[:-1])
            if path_check(pts, pen, [(legs[-1][0], None)], lo, hi, max(strict, 0.0), start=before)[0]:
                legs[-1] = (legs[-1][0], None)
        ins = legs_to_spec(legs)
        ok, worst, _, where, dist = path_check(pts, pen, _legs_of(ins), lo, hi, tol)
        if ok:
            return {"insertFrom": ins, "legs": len(legs), "worstPenetration": round(float(worst), 3),
                    "tilt": round(max_tilt(legs), 1), "how": "tilt"}
    return None


def _settle_legs(pts, obstacles, lg, exit_bounds, pitch):
    """The grid's legs come in whole cells; each turning leg is slid within
    a cell either way to where the whole path keeps the most room (the
    least penetration, checked exactly). The path is written as the part's
    keep-out, which is cut from everything, the skin included: a leg that
    stops a hair short of an opening's rim would notch the rim on the way
    out."""
    from .handoff import _path_check

    if len(lg) < 2:
        return lg

    from .motion import end_pose

    def worst(legs, limit=np.inf, keep=0):
        # stops at the first pose deeper than `limit`: every use below only
        # asks whether the path stays within a limit, so what it returns
        # past the limit is never read for its value. The first `keep`
        # legs are the ones the best path already has: their poses are
        # evaluated once (prefix) and only the rest is walked again.
        if keep:
            key = tuple((tuple(np.round(np.asarray(d, float), 9)), round(float(L), 9)) for d, L in legs[:keep])
            if key not in prefix:
                head = legs[:keep]
                prefix[key] = (end_pose(head), _path_check(pts, _Pen(obstacles), head, exit_bounds[0],
                                                           exit_bounds[1], np.inf, step=0.2)[1])
            start, head_worst = prefix[key]
            if head_worst > limit:
                return head_worst
            tail = _path_check(pts, _Pen(obstacles), legs[keep:], exit_bounds[0], exit_bounds[1], limit,
                               step=0.2, start=start)[1]
            return max(head_worst, tail)
        return _path_check(pts, _Pen(obstacles), legs, exit_bounds[0], exit_bounds[1], limit, step=0.2)[1]

    prefix = {}
    best = list(lg)
    w = worst(best)
    deltas = np.linspace(-pitch, pitch, 9)
    for _ in range(2):
        for i in range(len(best) - 1):
            d, L = best[i]
            for dl in deltas:
                if dl == 0 or L + dl <= 0:
                    continue
                trial = best[:i] + [(d, L + dl)] + best[i + 1:]
                wt = worst(trial, w - 1e-6, i)
                if wt < w - 1e-6:
                    best, w = trial, wt
            # keep the turn mid-way between the lengths that stay this clear
            d, L = best[i]
            ok = [L + dl for dl in np.linspace(-pitch, pitch, 17)
                  if L + dl > 0 and worst(best[:i] + [(d, L + dl)] + best[i + 1:], w + 1e-6, i) <= w + 1e-6]
            if ok:
                mid = best[:i] + [(d, 0.5 * (min(ok) + max(ok)))] + best[i + 1:]
                if worst(mid, w + 1e-6, i) <= w + 1e-6:
                    best = mid
    return best


def _leg_depth(pts, pen, leg, lo, hi, start) -> float:
    """The deepest the points get along one leg (negative: the least room)."""
    from .motion import poses
    return max(float(pen(pts @ R.T + t)[0].max()) for R, t, _ in poses([leg], pts, lo, hi, 0.25, start))


class _GroupShape:
    def __init__(self, ids, shapes):
        self.f = _group_sdf(ids, shapes)

    def sdf(self, p):
        return self.f(p)


def _swept_hits(pts, grp_sdf, legs, step: float = 0.5, reach: float = 30.0) -> bool:
    """Whether any point lies in the volume a part sweeps on its way out."""
    from .motion import poses
    legs = [(leg[0], 60.0) if len(leg) == 2 and leg[1] is None else leg for leg in legs]
    for R, t, _ in poses(legs, step=step, reach=reach):
        if (grp_sdf((pts - t) @ R) <= 0).any():
            return True
    return False


def _contact_centre(exterior, slab: dict):
    """Where the floor meets the part: the middle of the exterior's material
    inside a drop's floor slab."""
    lo, hi = np.asarray(slab["min"], float), np.asarray(slab["max"], float)
    n = np.clip(np.ceil((hi - lo) / 1.0).astype(int) + 1, 2, 160)
    P = np.stack(np.meshgrid(*[np.linspace(lo[i], hi[i], n[i]) for i in range(3)], indexing="ij"),
                 -1).reshape(-1, 3)
    P = P[exterior.sdf(P) <= 0]
    return P.mean(axis=0) if len(P) else 0.5 * (lo + hi)


def _slab_on_material(slab: dict, skin, d, depth: float) -> dict:
    """The landing slab where the skin actually is. An opening cut through a
    face (a back plate, a battery door) leaves no skin in the slab laid on
    the exterior's outermost point: the floor's push would act on air and
    the study has nothing there to hold it. The product lands on the
    outermost skin it has, so the slab moves in along the landing to that
    skin (never out: a face with skin in its slab keeps it)."""
    lo, hi = np.asarray(slab["min"], float), np.asarray(slab["max"], float)
    d = np.asarray(d, float)
    k = int(np.argmax(np.abs(d)))
    n = np.clip(np.ceil((hi - lo) / 1.0).astype(int) + 1, 2, 160)
    ax = [np.linspace(lo[i], hi[i], n[i]) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    if (skin.sdf(P) <= 0).any():
        return slab
    # the face's whole extent along the landing, not just the slab
    a, b = skin.bounds()
    a, b = np.asarray(a, float), np.asarray(b, float)
    ln = np.arange(a[k], b[k] + 0.5, 0.5)
    sel = [i for i in range(3) if i != k]
    G = np.stack(np.meshgrid(np.linspace(lo[sel[0]], hi[sel[0]], n[sel[0]]),
                             np.linspace(lo[sel[1]], hi[sel[1]], n[sel[1]]), ln, indexing="ij"), -1).reshape(-1, 3)
    Q = np.empty_like(G)
    Q[:, sel[0]], Q[:, sel[1]], Q[:, k] = G[:, 0], G[:, 1], G[:, 2]
    on = Q[skin.sdf(Q) <= 0]
    if not len(on):
        return slab
    out_most = on[:, k].min() if d[k] < 0 else on[:, k].max()
    nlo, nhi = lo.copy(), hi.copy()
    if d[k] < 0:
        nlo[k], nhi[k] = out_most - 0.5, out_most + depth
    else:
        nlo[k], nhi[k] = out_most - depth, out_most + 0.5
    return {"type": "box", "min": _r(nlo), "max": _r(nhi)}


def _landing_patch(exterior, slab: dict, pts, d, skin=None) -> dict:
    """The floor's push in a flat landing on a face: where the face rests
    on the floor round the point under the parts' centre of mass. A part
    that lands flat with its centre of mass over the face it lands on does
    not spin: the floor's pressure shifts until its resultant is under the
    centre of mass. Spread evenly over the whole face instead, it acted at
    the face's middle and the spin that balanced it put 619 N on a 30 g
    camera's mount (a long scanner landing on its side, the centre of mass
    8 mm off the side's middle). The patch is the face's slab cut to the
    widest window centred under the centre of mass that stays within the
    face's material along each axis across the landing; what is left off
    centre (the centre of mass past an end of the face) still spins it
    (_drop_spin)."""
    if not pts:
        return slab
    m = np.array([p[1] for p in pts])
    cm = (m[:, None] * np.array([p[2] for p in pts])).sum(axis=0) / m.sum()
    lo, hi = np.asarray(slab["min"], float), np.asarray(slab["max"], float)
    n = np.clip(np.ceil((hi - lo) / 1.0).astype(int) + 1, 2, 160)
    P = np.stack(np.meshgrid(*[np.linspace(lo[i], hi[i], n[i]) for i in range(3)], indexing="ij"),
                 -1).reshape(-1, 3)
    P = P[exterior.sdf(P) <= 0]
    if skin is not None and len(P):
        # the face's material is its skin: not what an opening cut away
        P = P[skin.sdf(P) <= 0]
    if not len(P):
        return slab
    k = int(np.argmax(np.abs(np.asarray(d, float))))
    nlo, nhi = lo.copy(), hi.copy()
    # trim the face from its heavier end along each axis across the landing
    # until its material's centroid is under the centre of mass (the
    # patch's even pressure then pushes through it); twice round, as
    # trimming one axis moves the other's centroid
    for _ in range(2):
        for j in range(3):
            if j == k:
                continue
            inside = np.all((P >= nlo) & (P <= nhi), axis=1)
            v = np.sort(P[inside, j])
            if len(v) < 8:
                continue
            a, b = 0, len(v)
            cs = np.concatenate([[0.0], np.cumsum(v)])
            while b - a > max(8, len(v) // 10):
                mean = (cs[b] - cs[a]) / (b - a)
                if abs(mean - cm[j]) <= 0.25:
                    break
                if mean < cm[j]:
                    a += 1
                else:
                    b -= 1
            if v[b - 1] - v[a] >= 2 * LANDING_MIN_HALF:
                nlo[j], nhi[j] = v[a] - 0.5, v[b - 1] + 0.5
    return {"type": "box", "min": _r(nlo), "max": _r(nhi)}


def _socket_shift_limit(cn, cid, root, byid, ops_by_id, out, wide, mouth=None) -> float:
    """How far a socket may move under its plug's loads. A socket soldered to
    its board moves with the board, so its legs feel nothing of how far the
    board shifts in the shell; what binds, for it as for one the shell holds
    on its own, is the plug in the opening: the plug's shell may move as far
    as its gap to the opening's edge across each way it is pushed (a USB-C
    plug, 8.25 x 2.40 mm, in a 9.2 x 3.6 mm port: 0.475). The opening is the
    one the brief names for it, else the one its `mouth` looks out of: a board
    put in place by hand names none, and no wall held it to 0.1 mm behind a
    12.4 x 6.7 mm port. SOCKET_SHIFT where the opening or the plug is not
    known, or leaves less."""
    from .connectors import CONNECTORS
    plug = (CONNECTORS.get(cn.get("type", "usb-c")) or {}).get("plug")
    ids = [o for c in (cid, root(cid)) for al in [byid[c].get("alignTo") or {}]
           for o in [al.get("opening"), *(byid[c].get("through") or [])] if o]
    op = next((ops_by_id[o] for o in ids if o in ops_by_id), None)
    if op is None and mouth is not None:
        side = np.abs(np.asarray(out, float)) < 0.5
        for o in ops_by_id.values():
            a, b = (np.asarray(v, float)[side] for v in o["shape"].bounds())
            if abs(_axis_vec(o["inward"]) @ out) > 0.9 and np.all((a < mouth[side]) & (mouth[side] < b)):
                op = o
    if not plug or op is None:
        return SOCKET_SHIFT
    lo, hi = (np.asarray(v, float) for v in op["shape"].bounds())
    thin = np.cross(out, wide)
    gaps = []
    for ax, key in ((wide, "wide"), (thin, "thin")):
        span = float(np.abs(np.asarray(ax, float)) @ (hi - lo))
        gaps.append(0.5 * (span - float(plug[key])))
    g = min(gaps)
    return round(g, 3) if g > SOCKET_SHIFT else SOCKET_SHIFT


def _landing_share(pts, at_floor, d) -> float:
    """The share of a landing's deceleration the centre of mass takes: a
    rigid body hit at c (r from its centre of mass) along d has the
    effective mass 1 / (1/M + (r x d) . I^-1 (r x d)) there, so a part
    landing on a bulge well off its centre of mass is pushed less hard
    than one landing square, the rest going into its spin."""
    m = np.array([p[1] for p in pts])
    r = np.array([p[2] for p in pts])
    M = m.sum()
    if M <= 0:
        return 1.0
    cm = (m[:, None] * r).sum(axis=0) / M
    q = r - cm
    inertia = sum(m[i] * (np.dot(q[i], q[i]) * np.eye(3) - np.outer(q[i], q[i])) for i in range(len(m)))
    a = np.cross(np.asarray(at_floor, float) - cm, np.asarray(d, float))
    k = 1.0 / M + float(a @ np.linalg.pinv(inertia, rcond=1e-9) @ a)
    return float(np.clip(1.0 / (M * k), 0.0, 1.0))


def _drop_spin(pts, floor_force, at_floor, accel) -> list:
    """Inertia relief for a drop: the floor's push on one face and the
    components' weight elsewhere balance as forces but not as moments (a
    tool landing on its handle's foot with its motor out front), and the
    part's one support then carries the whole twist as a load it does not
    see (the tool grip's base read 0.27 at its 3 mm support). The landing
    also spins the part: each component gets m (alpha x r) about their
    centre of mass, with alpha from the components' inertia, so the case
    balances in moment too and the support carries nothing. With a single
    massed component (or all on one line) the part cannot spin about that
    line; the least-squares alpha leaves that much to the support."""
    if not pts:
        return []
    m = np.array([p[1] for p in pts])
    r = np.array([p[2] for p in pts])
    cm = (m[:, None] * r).sum(axis=0) / m.sum()
    q = r - cm
    M = np.cross(np.asarray(at_floor, float) - cm, floor_force) + sum(
        np.cross(q[i], m[i] * accel) for i in range(len(m)))
    inertia = sum(m[i] * (np.dot(q[i], q[i]) * np.eye(3) - np.outer(q[i], q[i])) for i in range(len(m)))
    # the extra forces m (alpha x q) make a moment I alpha; it must cancel M.
    # Point masses alone may leave inertia singular (a single component):
    # the shell's own mass is not in it, so cap the spin at what the
    # components can take and say nothing more
    alpha = -np.linalg.lstsq(inertia, M, rcond=1e-9)[0]
    out = []
    for i, p in enumerate(pts):
        k, mi, at = p[:3]
        target = p[3] if len(p) > 3 else {"region": f"mount-{k}"}
        e = mi * np.cross(alpha, q[i])
        if np.linalg.norm(e) > 1e-6:
            out.append({**target, "force": _r(e, 3)} if "shape" in target
                       else {**target, "force": _r(e, 3), "at": _r(at, 3)})
    return out


def _shell_slices(exterior, t_skin: float, material, n: int = 8) -> list:
    """The skin's mass as n slices across the exterior's longest axis:
    (mass kg, centre, box). A drop's floor stops the shell as well as the
    parts inside it, and the shell's mass is most of what resists the
    landing's spin: with only the components' point masses the inertia was
    a few grams at a few spots, and the spin that balanced an off-centre
    landing put 619 N couples on a 30 g camera's mount. The designed
    interior adds more mass still; the skin is the part known before the
    run."""
    from .materials import material_from_spec
    try:
        rho = material_from_spec(material).density * 1e-6   # kg/mm^3
    except (ValueError, TypeError, KeyError):
        return []
    from .shells import skin_cells
    lo, hi = (np.asarray(v, float) for v in exterior.bounds())
    P, V = skin_cells(exterior, t_skin)
    if not len(P):
        return []
    k = int(np.argmax(hi - lo))
    edges = np.linspace(lo[k], hi[k], n + 1)
    out = []
    for a, c in zip(edges[:-1], edges[1:]):
        # (a cell whose middle lies just outside counts with the end it is at)
        on = (P[:, k] >= (a if a > lo[k] else -np.inf)) & (P[:, k] < (c if c < hi[k] else np.inf))
        if not on.any():
            continue
        blo, bhi = lo - 1.0, hi + 1.0
        blo[k], bhi[k] = a, c
        out.append((float(V[on].sum() * rho), V[on] @ P[on] / V[on].sum(),
                    {"type": "box", "min": _r(blo), "max": _r(bhi)}))
    return out


def _halves_order(report: dict, brief: dict, study: dict, base_dir: str) -> None:
    """How a split product goes together and comes apart again, from what
    was placed: each half filled in the assembly order, the halves closed on
    their joints, then what goes on from outside. `service` says whether the
    halves open again and what is in the way of each part once they have."""
    from .motion import steps
    from .shapes import shape_from_spec
    sp, asm = report["split"], report["assembly"]
    where, paths = sp["assembly"]["componentsIn"], sp["assembly"]["paths"]
    comps = {c["id"]: c for c in brief.get("components") or [] if c.get("id")}
    at = {k["id"]: k["shape"] for k in study["keepOut"] if k["id"] in comps}
    inside = [c for c in asm["order"] if c in paths and not comps[c].get("external")]
    out, fitted = [], {"base": [], "cover": []}
    held = {"glue": "glued", "tape": "held by its tape", "foam": "pushed in against its foam strip", "screw": "screwed down"}
    tapes = {b: v["tape"] for b, v in ((sp.get("holding") or {}).get("parts") or {}).items() if v.get("tape")}
    for half in ("base", "cover"):
        mine = [c for c in inside if where.get(c) == half]
        bounds = {c: shape_from_spec(at[c], base_dir).bounds() for c in mine if c in at}
        for st in steps([c for c in mine if c in bounds], paths, bounds):
            tp = tapes.pop(st.get("component"), None)
            if tp:
                # (before the part: nobody reaches under it once it is in)
                what = "epoxy, " if tp.get("by") == "glue" else "double-sided tape, "
                out.append({"component": st["component"], "half": half, "text": f"In the {half}: Put {what}"
                            f"{tp['thickness']:g} mm thick and {tp['area']:.0f} mm², where {st['component']} will sit on its {tp['on']} side."})
            out.append({**st, "half": half, "text": f"In the {half}: " + st["text"]})
        for c in mine:
            fitted[half].append(c)
            by = comps[c].get("held")
            by = by.get("by") if isinstance(by, dict) else by
            if by in held and out:
                out.append({"component": c, "half": half, "text": f"In the {half}: {c} is {held[by]}."})
    snaps, screws = sp.get("snaps") or {}, sp.get("screws") or []
    n_snap = int(snaps.get("count") or 0)
    way = str(sp["cut"].get("normal"))
    ring = snaps.get("form") == "ring"
    how = ["one edge first and then the other, until the ring clicks all round"] * ring + [f"until its {n_snap} hooks click"] * bool(n_snap and not ring) + [f"and drive {len(screws)} screws"] * bool(screws)
    out.append({"component": "cover", "half": "cover",
                "text": f"Lower the cover onto the base against {way}" + (", " + " ".join(how) if how else "; nothing holds "
                                                                          "it there") + "."})
    out += [{"component": c, "text": f"Fit {c} from outside."} for c in asm["order"] if comps.get(c, {}).get("external")]
    asm["steps"] = [{"n": i + 1, **{k: v for k, v in st.items() if k != "n"}} for i, st in enumerate(out)]
    # a hook with a square return holds until it breaks: that is its strength in a drop, and the price of it
    op = snaps.get("opening") or {}
    once = n_snap > 0 and (snaps.get("pull") is None or op.get("ok") is False)
    asm["service"] = {
        "opens": bool((n_snap or screws) and not once),
        "how": (("the hooks may break before they let go" if op else "the hooks have square backs: the halves stay shut until a hook breaks")
                + ". For a product that is opened again, " + ("" if snaps.get("form") in ("lip", "wall") else
                                                             "slope them (split.snaps.returnAngle 30 to 45, which takes a deeper half) or ")
                + "close it with screws (split.screws.from)") if once
        else "undo the screws and lift the cover off" if screws
        else f"prise the cover up at one edge, at the seam ({snaps.get('pull')} N on a usual pair)" if ring
        else f"pull the halves apart, one end first ({op['least']:g} to {op['most']:g} N a hook)" if op
        else f"pull the halves apart ({snaps.get('pull')} N a hook)" if n_snap else "nothing holds the halves",
        "takeOutFirst": {c: fitted[half][i + 1:][::-1] for half in fitted for i, c in enumerate(fitted[half])}}


def _steps(order, byid, root, paths, lay) -> list:
    """The product's assembly as numbered steps a person can follow
    (motion.steps): each part's way in, in the assembly order."""
    from .motion import steps
    bounds = {}
    for cid in paths:
        grp = [k for k in lay["components"] if root(k) == cid]
        b = [lay["components"][g]["bounds"] for g in grp]
        if b:
            bounds[cid] = (np.min([x[0] for x in b], axis=0), np.max([x[1] for x in b], axis=0))
    ext = [c for c in order if byid[c].get("external")]
    # a split shell's parts go in with the cover off: shells.apply_split
    # finds those ways in, after this
    known = {k: v for k, v in paths.items() if not str(v.get("how", "")).startswith("split")}
    return steps([c for c in order if not byid[c].get("installedOn")], known, bounds, ext)


def _legs_of(ins):
    from .motion import legs_from_spec
    return legs_from_spec(ins)


def _first_way(legs, centre):
    """The side a part first moves toward as it leaves: its first slide's
    direction, or the way its centre swings in a first turn."""
    from .motion import Turn
    if not legs:
        return None
    leg = legs[0]
    if isinstance(leg, Turn):
        v = np.cross(np.radians(leg.angle) * np.asarray(leg.axis, float), np.asarray(centre, float) - leg.at)
        if np.linalg.norm(v) < 1e-6:
            return _first_way(legs[1:], centre)
        k = int(np.argmax(np.abs(v)))
        return ("+" if v[k] > 0 else "-") + "xyz"[k]
    d = leg[0]
    k = int(np.argmax(np.abs(d)))
    return ("+" if d[k] > 0 else "-") + "xyz"[k]


def _plug_out(cn, byid, ops, op_place):
    """The way a connector's plug comes out (unit vector): as said, else out of the opening it is aligned to, else None."""
    if cn.get("out"):
        return _axis_vec(cn["out"])
    al = (byid.get(cn.get("component")) or {}).get("alignTo") or {}
    o = next((o for o, p in zip(ops, op_place) if p["id"] == al.get("opening")), None)
    return None if o is None else -_axis_vec(o["inward"])


def _mounts(comps, byid, root, lay, paths, comp_shapes, exterior, ext_spec, min_member, skin=1.0, cad=None,
            ribs=False, only=None):
    """With `ribs`, a component whose mount the brief leaves open is left to
    mounts.py (ribs, clips and presses drawn to its loads), and entered here
    without a shape. Else a cradle under each component with a mass: on the side given, else
    the side it is pushed against (`against`, unless it leaves that way),
    else the side it comes to rest on as it goes in (opposite its first
    leg out), else its nearest wall; never in another part's way in. A
    board with mounting holes (`mount.type: holes`, as a KiCad board gets)
    is held on screws through them instead (_hole_mount)."""
    from .shapes import shape_from_spec
    groups = {}
    for cid in byid:
        if cid in comp_shapes:
            groups.setdefault(root(cid), []).append(cid)
    mounts, warn, unmounted = {}, [], []
    for c in comps:
        if c.get("installedOn") or c["id"] not in groups or (only is not None and c["id"] not in only):
            continue
        gmass = sum(float(byid[m].get("mass") or 0.0) for m in groups[c["id"]])
        mt = c.get("mount", "cradle" if gmass > 0 else None)
        if not mt:
            continue
        if mt is True:                     # the schema allows `mount: true`: the default cradle
            mt = "cradle"
        if ribs and c.get("mount") in (None, True, "ribs") or mt == "ribs":
            mounts[c["id"]] = {"side": None, "mass": gmass, "shape": None, "type": "ribs"}
            continue
        mt = {"type": mt} if isinstance(mt, str) else dict(mt)
        if mt.get("type") == "holes":
            hm, why = _hole_mount(c, mt, lay, groups, paths, comp_shapes, exterior, skin)
            if hm is not None:
                mounts[c["id"]] = {**hm, "mass": gmass}
                continue
            warn.append(f"{c['id']}: not held on its mounting holes ({why}); a cradle instead")
            mt = {k: v for k, v in mt.items() if k in ("side",)}
        elif mt.get("type", "cradle") != "cradle":
            raise ValueError(f"{c['id']}.mount.type: 'cradle' or 'holes' here (bosses and snaps between halves "
                             "come with a split block)")
        rb = lay["components"][c["id"]]["bounds"]
        legs = _legs_of(paths.get(c["id"], {}).get("insertFrom"))
        first = _first_way(legs, lay["components"][c["id"]]["centre"])
        prefs = []
        if mt.get("side"):
            prefs.append(mt["side"])
        if c.get("against") and c["against"] != first:
            prefs.append(c["against"])
        if first:
            prefs.append(_axis_name(-_axis_vec(first)))
        gaps = []
        for f in _FACES:
            d = _axis_vec(f)
            k = int(np.argmax(np.abs(d)))
            c3 = np.asarray(lay["components"][c["id"]]["centre"], float)
            c3[k] = rb[1][k] if d[k] > 0 else rb[0][k]
            gaps.append((float(np.linalg.norm(_surface_point(exterior, c3, d) - c3)), f))
        prefs += [f for _, f in sorted(gaps)]
        th = float(mt.get("thickness", min_member))
        chosen = None
        for side in dict.fromkeys(prefs):
            if side == first and not mt.get("side"):
                continue
            spec = None
            if cad is not None:
                spec = _conforming_cradle([lay["meshes"][m] for m in groups[c["id"]] if m in lay["meshes"]],
                                          rb, _axis_vec(side), th, ext_spec,
                                          os.path.join(cad, f"cradle-{c['id']}-{side.replace('+', 'p').replace('-', 'm')}.stl"))
            if spec is None:
                spec = _cradle(rb, _axis_vec(side), th, ext_spec)
            try:
                sh = shape_from_spec(spec)
                lo_, hi_ = sh.bounds()
            except ValueError:
                continue
            ax = [np.linspace(lo_[i], hi_[i], 7) for i in range(3)]
            P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
            P = P[sh.sdf(P) <= 0]
            if spec["shapes"][0].get("type") == "mesh":
                # a conforming cradle is thin and curved: its own surface,
                # not a 7-point grid across its bounds, is what may be hit
                import trimesh

                from .sharp import exact_manifold
                from .shapes import trimesh_from_manifold
                try:
                    tm = trimesh_from_manifold(exact_manifold(sh))
                    P = np.vstack([tm.vertices, trimesh.sample.sample_surface(tm, 2000, seed=0)[0]]) \
                        if len(tm.faces) else np.zeros((0, 3))
                except Exception:  # noqa: BLE001 - the grid's points stand
                    pass
            if len(P) == 0:
                continue
            clash = None
            for o, rec in paths.items():
                if o == c["id"]:
                    continue
                lg = _legs_of(rec.get("insertFrom"))
                if lg and _swept_hits(P, _group_sdf(groups[o], comp_shapes), lg):
                    clash = o
                    break
            if clash is None:
                chosen = (side, spec)
                break
        if chosen is None:
            unmounted.append((c["id"], gmass))
            continue
        mounts[c["id"]] = {"side": chosen[0], "mass": gmass, "shape": chosen[1]}
    # a part with no room for a cradle stands on another part (a board on a
    # shield on a magnet ring): its mass goes to the mounted part it is
    # nearest to, which is what carries it into the shell in a drop
    for cid, gmass in unmounted:
        near = _resting_on(cid, groups, mounts, comp_shapes, lay)
        if near is None or gmass <= 0:
            warn.append(f"{cid}: every side for its cradle is in another part's way in; no mount, so its mass "
                        "is not carried in the drop cases")
            continue
        mounts[near]["mass"] = mounts[near]["mass"] + gmass
        warn.append(f"{cid}: no room for a cradle (every side is in another part's way in); it rests on {near}, "
                    f"so its {gmass * 1000:.1f} g is carried by mount-{near} in the drop cases (say so with "
                    f"`installedOn: {near}` to silence this)")
    return mounts, warn


def _resting_on(cid, groups, mounts, comp_shapes, lay):
    """The mounted part an unmounted one is closest to: the one whose
    surface comes nearest the unmounted part's surface."""
    if not mounts:
        return None
    mesh = (lay.get("meshes") or {}).get(cid)
    if mesh is not None:
        pts = _surface_points(mesh, spacing=1.0, cap=1500)
    else:
        pts = np.atleast_2d(np.asarray(lay["components"][cid]["centre"], float))
    best, dist = None, np.inf
    for m in mounts:
        d = float(np.min(_group_sdf(groups.get(m, [m]), comp_shapes)(pts)))
        if d < dist:
            best, dist = m, d
    return best if dist < 2.0 else None


def _hole_mount(c, mt, lay, groups, paths, comp_shapes, exterior, skin):
    """A board held by screws through its mounting holes: under each hole
    a threaded sleeve the board's pad bears on (as fasteners.py draws a
    thread: tap drill 0.84 d, wall max(1.5, 0.35 d), engagement 2 d unless
    `threadLength`), and kept clear of material the screw's shank through
    the board, its head (ISO 4762 head, d high) and the driver's line from
    the head to the skin. The sleeves go on the board's underside unless
    `side` (a product axis) is nearer its top, or the underside's sleeves
    would land in another part or its way in. The optimizer grows what
    carries them to the skin. Returns (mount, None) or (None, why)."""
    from .fasteners import METRIC

    rec = lay["components"][c["id"]]
    M = np.asarray(rec["matrix"], float)
    R, T = M[:3, :3], M[:3, 3]
    t = float(mt.get("thickness", 1.6))
    holes = [h for h in mt.get("holes") or [] if h.get("screw") in METRIC or h.get("diameter")]
    if not holes:
        return None, "no hole with a screw size"
    normals = [np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])]
    if mt.get("side") is not None:
        want = _axis_vec(mt["side"])
        normals.sort(key=lambda n: -float((R @ n) @ want))
    others = [g for g in groups if g != c["id"]]
    why = "every side"
    for nl in normals:
        d = R @ nl
        tubes, keep, clash = [], [], None
        for i, h in enumerate(holes):
            nom = float(h.get("diameter") or h["screw"][1:])
            _, head = METRIC.get(h.get("screw"), (1.1 * nom, 1.8 * nom))
            x, y = (list(h["at"]) + [0.0])[:2]
            P = R @ np.array([x, y, 0.0 if nl[2] < 0 else t]) + T           # the face the sleeve meets
            F = P - d * t                                                    # the face the head is on
            room = float(np.linalg.norm(_surface_point(exterior, P, d) - P))
            tl = min(float(mt.get("threadLength", 2.0 * nom)), max(room, 0.5))
            r_tap = 0.42 * nom
            r_sl = max(0.5 * nom + max(1.5, 0.35 * nom), 0.5 * float(h.get("pad") or 0.0))
            tubes.append({"type": "cylinder", "p0": _r(P), "p1": _r(P + d * tl), "r": round(r_sl, 4),
                          "rInner": round(r_tap, 4)})
            hid = h.get("ref") or str(i + 1)
            keep.append({"id": f"mount-{c['id']}-{hid}-screw", "bore": False, "shape": {
                "type": "cylinder", "p0": _r(F - d * 0.2), "p1": _r(P + d * (tl + 1.0)), "r": round(r_tap, 4)}})
            k_head = nom
            r_head = 0.5 * head + 0.5
            keep.append({"id": f"mount-{c['id']}-{hid}-head", "bore": False, "shape": {
                "type": "cylinder", "p0": _r(F + d * 0.05), "p1": _r(F - d * k_head), "r": round(r_head, 4)}})
            reach = float(np.linalg.norm(_surface_point(exterior, F, -d) - F)) - skin - k_head - 0.2
            if mt.get("driver", True) and reach > 0.5:
                keep.append({"id": f"mount-{c['id']}-{hid}-driver", "bore": False, "shape": {
                    "type": "cylinder", "p0": _r(F - d * k_head), "p1": _r(F - d * (k_head + reach)),
                    "r": round(r_head, 4)}})
        # the sleeves must not land in another part or in its way in
        spec = {"type": "union", "shapes": tubes}
        Pq = []
        for tb in tubes:
            p0, p1 = np.asarray(tb["p0"]), np.asarray(tb["p1"])
            u = np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            v = np.cross(d, u)
            for s_ in np.linspace(0.05, 0.95, 5):
                for rr in (0.5 * (tb["r"] + tb["rInner"]), 0.95 * tb["r"]):
                    for a_ in np.linspace(0.0, 2 * np.pi, 8, endpoint=False):
                        Pq.append(p0 + s_ * (p1 - p0) + rr * (np.cos(a_) * u + np.sin(a_) * v))
        Pq = np.asarray(Pq)
        for o in others:
            if any(comp_shapes[m].sdf(Pq).min() < -0.05 for m in groups[o] if m in comp_shapes):
                clash = f"its sleeves {'under' if nl[2] < 0 else 'over'} it land in {o}"
                break
            lg = _legs_of((paths.get(o) or {}).get("insertFrom"))
            if lg and _swept_hits(Pq, _group_sdf(groups[o], comp_shapes), lg):
                clash = f"its sleeves {'under' if nl[2] < 0 else 'over'} it are in {o}'s way in"
                break
        if clash is None:
            return {"type": "holes", "side": _axis_name(d), "shape": spec, "keepOut": keep,
                    "screws": [h.get("screw") or f"{h.get('diameter')} mm" for h in holes]}, None
        why = clash
    return None, why


def _listify(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def exterior_check(mesh, exterior, openings=(), tol: float = 0.05, samples: int = 40_000, region=None,
                   drawn=()) -> dict:
    """The delivered part against the designer's exterior: nothing proud of
    it, and all of it still there (bar the openings). Read on the meshes
    themselves: points sampled on each surface, distances exact (closest
    point on the triangles), not a grid. With `region` (a split shell's
    half), only the exterior inside it is expected, a skin clear of the
    cut. `drawn`: shapes the designer drew into the part (preserved), not
    read as proud where they stand past the exterior (the touch
    microphone's rail lips hang down into its underside opening)."""
    import trimesh

    from .shapes import shape_from_spec
    ext_mesh = exterior.mesh if hasattr(exterior, "mesh") else None
    if ext_mesh is None:
        raise ValueError("exterior_check needs the exterior as a mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, samples, seed=1)
    if drawn:
        mine = np.zeros(len(pts), bool)
        for d in drawn:
            mine |= d.sdf(pts) < max(tol, 0.3)     # a mesh shape's sdf is read on a grid
        pts = pts[~mine]
    proud = _signed_distance(ext_mesh, pts) if len(pts) else np.zeros(1)
    q, _ = trimesh.sample.sample_surface(ext_mesh, samples, seed=2)
    keep = np.ones(len(q), bool)
    for o in openings:
        sh = shape_from_spec(o["shape"]) if isinstance(o, dict) else o
        keep &= sh.sdf(q) > tol
    if region is not None:
        keep &= region.sdf(q) < -max(tol, 0.5)
    q = q[keep]
    try:
        import igl
    except ImportError:
        igl = None
    _, dist, _ = _closest(mesh, q, igl)
    missing = dist > tol
    return {"maxProud": round(float(max(proud.max(), 0.0)), 4), "proudShare": round(float((proud > tol).mean()), 5),
            "coverage": round(float(1.0 - missing.mean()), 5), "maxGap": round(float(dist.max()), 4),
            "tolerance": tol, "samples": int(len(q)),
            "untouched": bool(proud.max() <= tol and missing.mean() <= 1e-3)}


def _closest(mesh, q, igl=None):
    """(closest points, distances, face ids) on a mesh: libigl's AABB tree
    when installed, else trimesh's closest_point a few thousand points at a
    time (it holds every candidate triangle of every point at once: past
    12 GB for 40k points on a speaker's 340k-face wrap)."""
    if igl is not None:
        sq, fid, c = igl.point_mesh_squared_distance(q, np.asarray(mesh.vertices, float),
                                                     np.asarray(mesh.faces, np.int64))
        return np.asarray(c), np.sqrt(np.maximum(sq, 0.0)), np.asarray(fid, np.int64)
    from trimesh.proximity import closest_point
    parts = [closest_point(mesh, q[i:i + 2000]) for i in range(0, len(q), 2000)]
    return (np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]))


def _signed_distance(mesh, pts, chunk: int = 20_000) -> np.ndarray:
    """Exact distance from each point to the mesh, positive outside. The
    side from the closest face's normal where the point is clearly off it,
    from the winding number (libigl) or ray parity, a few points at a time,
    where it sits beside an edge. trimesh.proximity.signed_distance casts
    rays for every point at once and, without embree, held 12 GB for 40k
    points on a smart button's dome."""
    pts = np.asarray(pts, float)
    out = np.empty(len(pts))
    normals = mesh.face_normals
    try:
        import igl
    except ImportError:
        igl = None
    for s in range(0, len(pts), chunk):
        q = pts[s:s + chunk]
        c, d, tid = _closest(mesh, q, igl)
        off = q - c
        dot = np.einsum("ij,ij->i", off, normals[tid])
        sign = np.where(dot > 0, 1.0, -1.0)
        unclear = (np.abs(dot) < 0.7 * np.linalg.norm(off, axis=1)) & (d > 1e-9)
        if unclear.any():
            qu = q[unclear]
            if igl is not None:
                w = igl.fast_winding_number(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64), qu)
                inside = np.abs(w) > 0.5
            else:
                inside = np.concatenate([mesh.contains(qu[i:i + 50]) for i in range(0, len(qu), 50)])
            sign[unclear] = np.where(inside, -1.0, 1.0)
        out[s:s + chunk] = sign * d
    return out


def _localize(study: dict, out_dir: str) -> None:
    """Mesh paths relative to the study's folder: the placed parts are in
    cad/ already; anything else is copied there."""
    import filecmp
    import shutil
    root = os.path.realpath(out_dir)
    cad = os.path.join(root, "cad")

    def walk(v):
        if isinstance(v, dict):
            if v.get("type") == "mesh" and isinstance(v.get("path"), str):
                # a relative path is the study's own (relative to its folder)
                src = os.path.realpath(os.path.join(root, v["path"]))
                if os.path.commonpath([root, src]) != root:
                    os.makedirs(cad, exist_ok=True)
                    # a file of that name may be a placed part, or the same outside as an earlier run in this folder had it:
                    # designed on again, a pendant kept its old groove
                    stem, ext_ = os.path.splitext(os.path.basename(src))
                    dst, k = os.path.join(cad, stem + ext_), 1
                    while os.path.exists(dst) and not filecmp.cmp(src, dst, shallow=False):
                        dst, k = os.path.join(cad, f"{stem}-{k}{ext_}"), k + 1
                    if not os.path.exists(dst):
                        shutil.copyfile(src, dst)
                    src = dst
                v["path"] = os.path.relpath(src, root)
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(study)


def _held_by_hand(study: dict, out_dir: str) -> dict:
    """{case: (N, N mm)} what each case leaves unbalanced, now carried by the whole skin (written into the study).

    Nothing holds a loose product at one spot: a hand, or its own inertia, takes what a load does not balance itself,
    and takes it over the whole outside. The study's one support is there to keep the solve still; a cable pulled
    sideways twisted a watch about it (8 N at 50 mm), and its 1.2 mm back read 0.75 of 1.5 on that 6 mm spot at any
    wall thickness. For studies whose supports are ours: what a brief says holds the product is left to hold it.

    With every case in balance the support has nothing left to carry, and a patch still clamps the wall it is on: a 6 mm
    disc that cannot bend, in the middle of a floor that has to. A dev board case's base read 0.89 of 1.5 at the disc's
    edge and 4.14 without it, the same 4.1 g (#234). So nothing holds it (`inertiaRelief.balanced`, balance.py). A half that
    sits on the other one's rim stays on it: that is a part that is there, and near-DAP's cover, 2.04 in a hand on it, read 1.06 on
    nothing. So does a study that is more than plain loads on a shell (a feel target, a pressure) keep its support;
    heat asks nothing of what holds the part, and a warm shell goes free as a cold one does."""
    from .spec import study_from_dict
    st = study_from_dict(study, base_dir=out_dir)
    lo, hi = (np.asarray(v, float) for v in st.bounds())
    h = max(0.4, float(np.max(hi - lo)) / 160.0)
    skin = st.region_shape("skin")[0]
    P = _grid(lo, hi, h)
    P = P[skin.sdf(P) <= 0]
    P = P[np.max([s.sdf(P) for s in st.design_space], axis=0) <= 0] if len(P) else P
    if not len(P):
        return {}
    c, seen, out, even = P.mean(axis=0), {}, {}, True

    def middle(ld):
        """Where a load acts: the middle of the material it is on."""
        if ld.region == "skin":
            on = P[ld.shape.sdf(P) <= 0] if ld.shape is not None else P
            return on.mean(axis=0) if len(on) else None
        s = ld.shape if ld.shape is not None else st.region_shape(ld.region)[0]
        if id(s) not in seen:
            a, b = (np.asarray(v, float) for v in s.bounds())
            a, b = np.maximum(a, lo), np.minimum(b, hi)
            Q = _grid(a, b, max(0.2, float(np.max(b - a)) / 60.0)) if (b > a).all() else np.zeros((0, 3))
            # (a stop cut back after its load was worked out leaves the load's patch empty: the solve puts it on the nearest
            # material, so it is balanced from there. Left out, the whole case went unheld: a watch's plug pushed
            # sideways twisted its back about the one support, 0.91 of 1.5)
            d = s.sdf(Q) if len(Q) else np.zeros(0)
            Q = Q[d <= max(0.0, float(d.min()) + 1e-6)] if len(Q) else Q
            wall = Q[skin.sdf(Q) <= 0] if ld.region is None and len(Q) else Q
            Q = wall if len(wall) else Q
            seen[id(s)] = Q.mean(axis=0) if len(Q) else None
        return seen[id(s)]

    for raw, case in zip(study.get("loadCases") or [], st.load_cases):
        F, M, size, turn = np.zeros(3), np.zeros(3), 0.0, 0.0
        for ld in case.loads:
            at = middle(ld) if np.any(ld.force) else c
            if at is None or ld.pressure or ld.direction:
                even = False
                break
            m = np.cross(at - c, ld.force) + ld.moment
            F, M = F + ld.force, M + m
            size, turn = size + float(np.linalg.norm(ld.force)), turn + float(np.linalg.norm(m))
        else:
            if np.linalg.norm(F) > 1e-3 or np.linalg.norm(M) > 1e-2:
                raw["loads"].append({"region": "skin", "force": _r(-F, 4), "moment": _r(-M, 3)})
            if np.linalg.norm(F) > 0.02 * size or np.linalg.norm(M) > 0.02 * max(turn, size * h):
                out[case.name] = (round(float(np.linalg.norm(F)), 2), round(float(np.linalg.norm(M)), 1))
    from .skinribs import covers
    spot = [(q.get("shape") or {}).get("type") == "sphere" and not q.get("region") for q in study.get("supports") or []]
    if even and spot and all(spot) and not study.get("inertiaRelief") and covers(study) is None:
        study.pop("supports", None)
        study["inertiaRelief"] = {"balanced": True}
    return out


def _grid(lo, hi, h: float) -> np.ndarray:
    ax = [np.linspace(a + 0.5 * (b - a) / n, b - 0.5 * (b - a) / n, n)
          for a, b, n in ((a, b, max(int(np.ceil((b - a) / h)), 1)) for a, b in zip(lo, hi))]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def run_enclosure(brief_path: str, out_dir: str, base_dir: str | None = None, on_progress=None) -> dict:
    """Read a brief, write <out>/<name>.study.json, enclosure.json and the
    placed components (cad/)."""
    brief = json.load(open(brief_path))
    base = base_dir or os.path.dirname(os.path.abspath(brief_path))
    # absolute: the placed parts' paths come back absolute, and a relative
    # path in a written study is relative to the study's own folder
    out_dir = os.path.abspath(out_dir)
    if on_progress:
        import importlib.util
        if importlib.util.find_spec("igl") is None:
            # without it a mesh's exact distances are trimesh's: searching one flat cut of a Raspberry Pi case had not
            # ended in 5 minutes; with it that took about 3
            on_progress({"stage": "setup", "message": "libigl is not installed: exact distances to a mesh exterior take "
                                                      "many times as long (pip install libigl)"})
    r = enclosure(brief, base, out_dir, on_progress=on_progress)
    study = json.loads(json.dumps(r["study"]))
    _localize(study, out_dir)
    if not brief.get("supports") and not brief.get("split"):
        r["report"]["heldByHand"] = _held_by_hand(study, out_dir)
    sp = os.path.join(out_dir, f"{study['name']}.study.json")
    json.dump(study, open(sp, "w"), indent=1)
    # what the brief said of each part (what holds it, what it sits on), for whoever reads the folder (interior.py)
    json.dump(r.get("brief", brief), open(os.path.join(out_dir, "brief.json"), "w"), indent=1, default=float)
    if brief.get("split"):
        # one study per half, the paths into the base with the cover off,
        # lips, bosses and snaps: shells.py
        try:
            from .shells import apply_split
        except ImportError:
            r["report"]["warnings"].append("split: this loadpath has no shells.py; the study is written whole")
        else:
            cids = {c.get("id"): c for c in r.get("brief", brief).get("components") or []}
            parts = [{"id": k["id"], "shape": k["shape"],
                      **({"installedOn": cids[k["id"]]["installedOn"]} if cids[k["id"]].get("installedOn") else {}),
                      **({"connector": k["connector"]} if k.get("connector") else {})}
                     for k in study["keepOut"] if k["id"] in cids and not cids[k["id"]].get("external")]
            # an order the brief gives is held to; the order parts are merely listed in is not one, and each cut finds its own
            split = brief["split"]
            if brief.get("assembly") and not split.get("assembly"):
                split = {**split, "assembly": brief["assembly"]}
            if "milling" in study:
                split = {**split, "search": "flat"}
            sr = _split_that_holds(apply_split, study, split, parts, out_dir, r["mounting"])
            r["split"] = {}
            if r["mounting"]:
                study = sr["whole"]                # with what holds the parts in it, as the halves have it
                _localize(study, out_dir)
                json.dump(study, open(sp, "w"), indent=1)
            for half, hs in sr["studies"].items():
                if "milling" in study:
                    from .shells import _axis, _name
                    axis, sign = _axis(sr["report"]["cut"]["normal"])
                    hs["milling"]["directions"] = [_name(axis, sign if half == "base" else -sign)]
                _localize(hs, out_dir)
                if not brief.get("supports"):
                    r["report"].setdefault("heldByHand", {})[half] = _held_by_hand(hs, out_dir)
                hp = os.path.join(out_dir, f"{study['name']}-{half}.study.json")
                json.dump(hs, open(hp, "w"), indent=1)
                r["split"][half] = hp
            r["report"]["split"] = sr["report"]
            seam = sr["report"].get("seam") or {}
            if seam.get("ok") is False:
                # a case that falls open is not a design, whatever its halves pass
                r["report"]["warnings"].insert(0, "the halves come apart in a drop: " + seam["why"])
            _halves_order(r["report"], r.get("brief", brief), study, out_dir)
    loose = [c["id"] for c in r.get("brief", brief).get("components") or [] if c.get("external") and not c.get("held")
             and not c.get("installedOn") and c.get("shape") is not None]
    if loose:
        r["report"]["warnings"].append(
            f"{', '.join(loose)}: put on from outside, with nothing given that fastens it. loadpath designs no latch in "
            "a designer's own door; say what holds it (held: screw, snap, glue, ...), or split the exterior instead")
    r["report"]["pathsIntoSkin"] = paths_into_skin(study, out_dir)
    bad = {k: v for k, v in r["report"]["pathsIntoSkin"].items() if v > 0.05}
    if bad:
        r["report"]["warnings"].append(
            f"ways in cut into the skin (mm^3, the keep-out wins): {bad}")
    made = [json.load(open(p)) for p in r["split"].values()] if r.get("split") else [study]
    r["report"]["pathsIntoMounts"] = {k: v for s in made for k, v in paths_into_skin(s, out_dir, mounts=True).items()}
    bad = {k: v for k, v in r["report"]["pathsIntoMounts"].items() if v >= 0.5}            # (mounts.into_study draws nothing smaller)
    if bad:
        r["report"]["warnings"].append(
            f"what is drawn to hold these loses this much to the bores and ways in cut from it (mm^3): {bad}")
    r["report"]["holds"] = _holds(r["report"])
    json.dump(r["report"], open(os.path.join(out_dir, "enclosure.json"), "w"), indent=1, default=float)
    r["study"] = study
    r["studyPath"] = sp
    return r


def _split_that_holds(apply_split, study: dict, split: dict, parts: list, out_dir: str, mounting: dict | None) -> dict:
    """apply_split, and where nothing drawn stops a part in the half it was put in, once more with that part (and what is mounted on
    it) carried in the other half of the same flat cut, kept if nothing is loose then and the halves still hold. The search picks a
    part's half from where most of it lies, before any stop is drawn: a board whose own components faced the cover had no bare spot
    for the cover to press, while the cover's roof could seat it and the base press its bare back. So too where a stop of its own is
    weaker than asked, kept if none is then: a puck's board had its cell under one half of it in the base, so its side ribs stood
    6 mm apart in slabs 12 mm deep, and the plug pulled sideways put 56 N on one; in the cover they span all of it."""
    def run(sp):
        # (it notes on each item what holds it: every run gets its own)
        own = {**mounting, "items": [dict(it) for it in mounting["items"]]} if mounting and "items" in mounting else mounting
        return apply_split(study, sp, parts, out_dir=out_dir, base_dir=out_dir, mounting=own)

    def loose(rep):
        return {b for b, v in ((rep.get("holding") or {}).get("parts") or {}).items() if v.get("open")}

    def weak(rep):
        return {f["part"] for f in (rep.get("holding") or {}).get("features") or [] if not all(c["pass"] for c in f.get("checks") or [])}
    first = run(split)
    rep = first["report"]
    cut, where = rep.get("cut") or {}, (rep.get("assembly") or {}).get("componentsIn") or {}
    swap = loose(rep) or weak(rep)
    frail = not loose(rep)
    if not swap or cut.get("kind") != "plane" or cut.get("at") is None or (rep.get("seam") or {}).get("ok") is False:
        return first
    on = {p["id"]: p.get("installedOn") for p in parts}
    while more := {b for b, a in on.items() if a in swap} - swap:
        swap |= more
    if swap & set(split.get("componentsIn") or {}) or not swap <= set(where):
        return first                               # the brief says which half
    other = {b: ("cover" if h == "base" else "base") if b in swap else h for b, h in where.items()}
    cad, keep = os.path.join(out_dir, "cad"), os.path.join(out_dir, "cad.first")
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(cad, keep)
    try:
        second = run({**split, "normal": cut["normal"], "at": cut["at"], "componentsIn": other})
    except ValueError as e:                        # no way in from that side
        second, why = None, str(e)
    if second is not None:
        r2 = second["report"]
        if (r2.get("cut") or {}).get("ok") is not False and (r2.get("seam") or {}).get("ok") is not False and not loose(r2) and not (frail and weak(r2)):
            shutil.rmtree(keep)
            r2.setdefault("warnings", []).append(f"{', '.join(sorted(swap))}: carried in the other half than the cut search chose, "
                                                 f"where {'a stop was under its margin' if frail else 'nothing could stop it'}")
            return second
        why = "a stop is under its margin there too" if frail and not loose(r2) else "it does not hold there either"
    shutil.rmtree(cad)
    os.replace(keep, cad)
    rep.setdefault("warnings", []).append(f"{', '.join(sorted(swap))}: tried in the other half too: {why}")
    return first


def _holds(report: dict) -> dict:
    """Whether the plan's own arithmetic says every part is in, can go in, and holds with the seam in a drop: {"ok", "why"}. (The study can
    be sound to run while a rib in it is not; the finished halves are what is solved, by check_delivered.)"""
    split = report.get("split") or {}
    holding, seam = report.get("holding") or split.get("holding") or {}, split.get("seam") or {}
    cut = split.get("cut") or {}
    why = [f"{b}: {v.get('reason', 'not placed')}" for b, v in ((report.get("placement") or {}).get("blocked") or {}).items()]
    why += [f"the cut does not work: {cut.get('why')}"] if cut.get("ok") is False else []
    why += ["the halves come apart in a drop"] if seam.get("ok") is False else []
    why += [f"{b}: nothing stops it going {', '.join(v['open'])}" for b, v in (holding.get("parts") or {}).items() if v.get("open")]
    # (a computer's 126 g on one rib at its corner: every way had its stop, and the plan said no more than that the rib was weak, #166)
    why += [f"{b}: what holds it stands on one side of its middle, so it tips in {(w := max(v['unbalanced'], key=v['unbalanced'].get))} "
            f"({100 * v['unbalanced'][w]:.0f}% of the load finds no stop)"
            for b, v in (holding.get("parts") or {}).items() if v.get("unbalanced") and not v.get("open")]
    why += [f"{f['part']}: {f['id']} is under its margin, {c['id']} {c['sf']}" for f in holding.get("features") or []
            for c in f.get("checks") or [] if not c.get("pass", True)]
    return {"ok": not why, "why": why}


def paths_into_skin(study: dict, base_dir: str, mounts: bool = False) -> dict:
    """Volume (mm^3) each keep-out with a way in shares with the skin. A
    keep-out is cut from everything, so any overlap is a notch in the
    exterior's skin; the way in is chosen to leave none. With `mounts`, what
    each drawn mount loses to them instead: a holder the finished part is without."""
    from .sharp import exact_manifold
    from .spec import study_from_dict

    study = json.loads(json.dumps(study))
    _localize(study, base_dir)
    st = study_from_dict(study, base_dir=base_dir)
    if mounts:
        from .verify import drawn_kept
        own = [r for r in st.preserve if r.id.startswith("mount-")]
        return {r.id: round(float(exact_manifold(r.shape).volume() - drawn_kept(st, [r]).volume()), 3) for r in own}
    skin = [exact_manifold(r.shape) for r in st.preserve if r.id == "skin"]
    if not skin:
        return {}
    # (a part's fit room follows its way in, and cuts nothing drawn)
    ins = {k["id"] for k in study.get("keepOut") or [] if k.get("insertFrom") is not None
           and not str(k["id"]).startswith("room-")}
    return {r.id: round(float((exact_manifold(r.shape) ^ skin[0]).volume()), 3)
            for r in st.keep_out if r.id in ins}


def _retention_check(r: dict, halves: dict, out_dir: str) -> dict:
    """retention.nudge_check on the product as delivered: each half's part
    (declared held by `split.screws`, or, whole, fixed as the reference) and
    every component placed inside, nudged against everything else. A
    component's `held` in the brief declares its fastening (retention.
    FASTENINGS); one installed on another is carried by it; one that is
    neither and moves freely fails the product."""
    import trimesh

    from .retention import body_from_mesh, nudge_check
    bodies, held, ways = [], {}, {}
    for half, sp in halves.items():
        raw = json.load(open(sp))
        design = os.path.join(out_dir, "design" if half == "whole" else f"design-{half}")
        part, _ = _delivered(design, raw["name"])
        if part is None or not os.path.exists(part):
            raise ValueError(f"no delivered part for the {half}")
        bodies.append(body_from_mesh(f"shell-{half}", trimesh.load(part, force="mesh")))
        held[f"shell-{half}"] = "screw"                  # the halves' own joint is checked by shells.py
    study = r["study"]
    base = os.path.dirname(os.path.abspath(r["studyPath"]))
    brief = {c.get("id"): c for c in (r.get("brief") or {}).get("components") or []}
    for k in study.get("keepOut") or []:
        c = brief.get(k.get("id"))
        if c is None or c.get("external"):
            continue
        sh = _fine_mesh_shape(k["shape"], base)
        mesh = getattr(sh, "mesh", None)
        if mesh is None:
            from .retention import body_from_sdf
            lo, hi = sh.bounds()
            bodies.append(body_from_sdf(k["id"], sh.sdf, np.asarray(lo) - 1, np.asarray(hi) + 1))
        else:
            bodies.append(body_from_mesh(k["id"], mesh, sdf=sh.sdf))
        if c.get("held"):
            held[k["id"]] = c["held"]
        elif c.get("installedOn"):
            held[k["id"]] = "installed-on"
        elif c.get("mount") == "holes" or (isinstance(c.get("mount"), dict) and c["mount"].get("type") == "holes"):
            held[k["id"]] = "screw"
        ins = k.get("insertFrom")
        if isinstance(ins, str):
            ways[k["id"]] = [-_axis_vec(ins)]
    holding = (r["report"].get("holding") or (r["report"].get("split") or {}).get("holding") or {}).get("parts") or {}
    held.update({b: v["tape"].get("by", "tape") for b, v in holding.items() if v.get("tape")})
    got = nudge_check(bodies, held=held, ways=ways)
    # a foam pad fills the gap to what is behind it (mounts.py lists it with
    # the parts to buy): no body here, so the way it stops is taken as held
    for b, row in got["bodies"].items():
        pads = {w: q["by"][4:] for w, v in (holding.get(b) or {}).get("stops", {}).items() for q in v
                if str(q.get("by")).startswith("pad:")}
        if row["ok"] or not pads or row.get("freeRotationAxes"):
            continue
        if all(any(float(np.asarray(d) @ _axis_vec(w)) > 0.7 for w in pads) for d in row["freeDirections"]):
            row.update(ok=True, held="foam pad", why=f"stopped {', '.join(pads)} by a foam pad against "
                                                     f"{', '.join(sorted(set(pads.values())))}")
    got["failed"] = [b for b in got["failed"] if not got["bodies"][b]["ok"]]
    got["ok"] = not got["failed"]
    return got


def _delivered(design_dir: str, name: str):
    """The delivered STL of a design folder: `run`'s best outcome, or the
    switch/feel part (<name>.stl)."""
    rp = os.path.join(design_dir, "report.json")
    if os.path.exists(rp):
        r = json.load(open(rp))
        if r.get("best") is not None and r.get("outcomes"):
            return os.path.join(design_dir, os.path.basename(r["outcomes"][r["best"]]["stl"])), r
        # no passing outcome: `run` still delivers its closest part, and
        # that is what gets checked (and fails, with numbers) rather than
        # reporting nothing at all
        d = (r.get("deliver") or {}).get("stl")
        if d and os.path.exists(os.path.join(design_dir, os.path.basename(d))):
            return os.path.join(design_dir, os.path.basename(d)), r
    p = os.path.join(design_dir, f"{name}.stl")
    return (p if os.path.exists(p) else None), (json.load(open(rp)) if os.path.exists(rp) else None)


def worst_case(cases) -> dict | None:
    """{name, safetyFactor, peakAt, acrossLayers} of the load case nearest its limit, in the material or between its layers."""
    rows = [(float(c[k]), i, k, c) for i, c in enumerate(cases or []) if isinstance(c, dict)
            for k in ("safetyFactor", "interlayerSafetyFactor") if c.get(k) is not None]
    if not rows:
        return None
    sf, _, k, c = min(rows, key=lambda q: q[:2])
    at = c.get("peakAt") if k == "safetyFactor" else c.get("interlayerAt")
    return {"name": c.get("name"), "safetyFactor": sf, "peakAt": None if at is None else [round(float(x), 1) for x in at],
            "acrossLayers": k != "safetyFactor"}


def check_delivered(study_path: str, design_dir: str, quick: bool = False, on_progress=None) -> dict:
    """The delivered part read as a designer and an engineer would: the
    exterior untouched (exterior_check, on the meshes), and every load case
    verified on the part itself (`verify`: cut cells, or tets where
    installed), with the components' keep-outs and paths clear."""
    import trimesh

    from . import quick as q
    from .spec import study_from_dict
    from .verify import verify_part

    raw = json.load(open(study_path))
    base = os.path.dirname(os.path.abspath(study_path))
    part, rep = _delivered(design_dir, raw["name"])
    if part is None or not os.path.exists(part):
        return {"ok": False, "error": f"no delivered part in {design_dir}"}
    mesh = trimesh.load(part, force="mesh")
    study = study_from_dict(raw, base_dir=base)
    from .shapes import shape_from_spec
    ds = raw.get("designSpace")
    region = None
    if isinstance(ds, dict) and ds.get("type") == "intersect" and len(ds.get("shapes") or []) == 2:
        # a split shell's half (shells.py): the exterior cut by the half's
        # region; the exterior is checked inside that region
        from .handoff import _fine_mesh_shape
        ext = _fine_mesh_shape(ds["shapes"][0], base)
        region = shape_from_spec(ds["shapes"][1], base)
    else:
        ext = study.design_space[0]
    openings = [o for o in ((raw.get("skin") or {}).get("openings") or []) if isinstance(raw.get("skin"), dict)]
    # the cuts the openings made, not their whole shapes: an opening drawn
    # as a box round a drawn port only opens the port (spec.skin_openings)
    from .spec import skin_openings
    ops = skin_openings(openings, ext, base)
    if on_progress:
        on_progress({"stage": "check", "message": "exterior against the delivered surface"}, None)
    ex = exterior_check(mesh, ext, ops, region=region)
    out = {"part": part, "exterior": ex, "volumeCm3": round(float(abs(mesh.volume)) / 1000.0, 3),
           "massKg": round(float(abs(mesh.volume)) * study.material.density * 1e-6, 6),
           "watertight": bool(mesh.is_watertight)}
    ok = ex["untouched"] and mesh.is_watertight
    # every part's body against the delivered mesh, whatever the design was
    # for (a switch or feel design has no load cases, and was not read here)
    from .reconstruct import manifold_from_trimesh
    from .verify import body_intrusion
    try:
        out["bodyIntrusion"] = body_intrusion(study, manifold_from_trimesh(mesh))
    except ValueError as exc:
        out["bodyIntrusion"] = {"ok": False, "error": f"the delivered mesh is not a solid: {exc}"}
    ok = ok and out["bodyIntrusion"]["ok"]
    # what falls onto foam falls onto nothing harder first
    bodies = {k.id: k.body for k in study.keep_out if getattr(k, "body", None) is not None}
    from .feel import falls_onto, foam_room
    for pid, d, deep, t in falls_onto(raw):
        if pid in bodies and "error" not in out["bodyIntrusion"]:
            from .sharp import exact_manifold
            r = foam_room(exact_manifold(bodies[pid]), manifold_from_trimesh(mesh), d, deep)
            out.setdefault("foamRoom", []).append({"id": pid, "target": t.get("name"), **r})
            ok = ok and r["ok"]
    if study.load_cases:
        if on_progress:
            on_progress({"stage": "check", "message": "load cases on the delivered part"}, None)
        cells = q.verify_cells(60_000) if quick else 120_000
        from .domain import choose_pitch
        # stress within a design cell of a load or support is left out of
        # the peak, as `run` and `loadpath verify` read it: the drop's
        # floor patch and a cradle's mass load are applied on a few cells,
        # and their edge stress grows without bound as the grid refines
        # (the tool grip's cover read 0.09 here and 5.5 in run's own check
        # of the same file, on the same solution)
        # (the run's own band, study.contact_band at the run's pitch: at one
        # pitch here the desk hub read SF 1.30 at the board cradle's edge,
        # 0.8 mm from its load, and 3.2 at the run's 1.6 mm, as its design
        # was judged; every check of a part judges the same material)
        from .study import contact_band
        # ribs on an even wall were read on tetrahedra of this very solid, elements under the wall's thickness, every load case; a
        # grid has a cell or two through such a wall and reads about half (issue 171). It took minutes a half and more memory than a 16 GB
        # machine has, for a number nothing used
        tets = rep is not None and rep.get("format") == "loadpath.structure/1" and rep.get("safetyFactor") is not None
        vr = verify_part(study, mesh, max_cells=cells, contact_band=contact_band(study, choose_pitch(study)), geometry_only=tets)
        sf = study.goal.safety_factor if study.goal is not None else None
        out["verify"] = {k: vr[k] for k in ("safetyFactor", "keepOutIntrusion", "outsideDesignSpace",
                                            "preserveMissing", "bodies", "bucklingFactor", "thermal", "cases",
                                            "cutCells", "analysisPitch") if k in vr}
        smin, read = vr.get("safetyFactor"), vr.get("cases")
        if tets:
            out["verify"].update(safetyFactor=rep["safetyFactor"], cases=rep.get("cases"), reading="tetrahedra", buckling="not read")
            smin, read = rep["safetyFactor"], rep.get("cases")
        elif smin is not None:
            # a part `run` read on tetrahedra is judged on them here too: they average the stress over the material's
            # own length, a cut cell gives the peak on the surface (a lid's snap root read 1.47 there and 1.29 here)
            own = next((o for o in (rep or {}).get("outcomes") or []
                        if os.path.basename(str(o.get("stl"))) == os.path.basename(part)), {})
            conf = own.get("confirm") or {}
            if conf.get("method") == "tet" and conf.get("safetyFactor") is not None:
                out["verify"].update(gridSafetyFactor=smin, safetyFactor=conf["safetyFactor"], reading="tetrahedra")
                smin, read = conf["safetyFactor"], conf.get("cases")
        # which load, and where: a bare number left a dev board's base at 1.33 of 1.5 to be run again to find out
        if (c := worst_case(read)) is not None:
            out["verify"]["worst"] = c
        if sf is not None and smin is not None:
            ok = ok and float(smin) >= 0.98 * float(sf)
        if vr.get("keepOutIntrusion", 0.0) > 1.0:
            ok = False
    if rep is not None:
        out["designReport"] = {k: rep[k] for k in ("passes", "best", "summary", "thinner") if k in rep}
        if "passes" in rep and any(rep.get(k) for k in ("feel", "presses", "cooling")):
            # a switch, feel or cooling design: its own targets on the
            # delivered part (press forces, feel windows, temperatures)
            ok = ok and bool(rep.get("passes"))
    out["ok"] = bool(ok)
    bi = out["bodyIntrusion"]
    out["summary"] = (f"exterior {'untouched' if ex['untouched'] else 'CHANGED'} (max proud {ex['maxProud']} mm, "
                      f"coverage {100 * ex['coverage']:.2f}%)"
                      + (f"; parts clear (deepest {bi.get('maxDepth', 0):.3f} mm)" if bi.get("ok")
                         else f"; IN PARTS: {bi.get('error') or bi['bodies'][0]}")
                      + "".join(f"; {r['id']} MEETS {r['volume']:g} mm3 OF HARD PART BEFORE ITS FOAM" for r in out.get("foamRoom", []) if not r["ok"])
                      + (f"; min safety factor {out['verify'].get('safetyFactor')}"
                         if out.get("verify") else ""))
    return out


def delivered_surface(halves: dict, whole: str, out_dir: str, steps: dict | None = None) -> dict:
    """The surface of a product as delivered (surfaceread.product): each half's joints, and the rims of the brief's openings and
    of the snaps' pockets. `halves`: {half: study path}, designed in <out_dir>/design[-half]; `whole`: the product's own study;
    `steps`: {half: what halfstep.write said of its STEP}."""
    import trimesh

    from .spec import skin_openings, study_from_dict
    from .surfaceread import _tool, product

    def read(name):
        p = os.path.join(out_dir, name)
        return json.load(open(p)) if os.path.exists(p) else {}

    made = {}
    for half, sp in halves.items():
        raw = json.load(open(sp))
        part, _ = _delivered(os.path.join(out_dir, "design" if half == "whole" else f"design-{half}"), raw["name"])
        made[half] = None if part is None or not os.path.exists(part) else (
            study_from_dict(raw, base_dir=os.path.dirname(os.path.abspath(sp))), trimesh.load(part, force="mesh"))
    if not any(made.values()):
        raise ValueError("nothing was delivered to read")
    raw, base, brief = json.load(open(whole)), os.path.dirname(os.path.abspath(whole)), read("brief.json")
    skin = raw.get("skin") if isinstance(raw.get("skin"), dict) else {}
    # the brief's openings, after any its own `skin` block had and before the reliefs cut round them (see `enclosure`)
    first = len((brief.get("skin") or {}).get("openings") or []) if isinstance(brief.get("skin"), dict) else 0
    drawn, tools, ds = brief.get("openings") or [], [], raw["designSpace"]
    some = (skin.get("openings") or [])[first:first + len(drawn)]
    ext = _fine_mesh_shape(ds[0] if isinstance(ds, list) else ds, base)
    for j, (o, d, cut) in enumerate(zip(some, drawn, skin_openings(some, ext, base) if some else ())):
        tools.append({"id": (isinstance(d, dict) and d.get("id")) or f"opening-{j}", "inward": o["inward"], "tool": _tool(cut)})
    ext = getattr(ext, "mesh", None) or _tool(ext)
    return product(made, ext, tools, read("enclosure.json"), float(skin.get("thickness") or 1.6), base_dir=out_dir, steps=steps)


def _designed(sp, design, pitches=None, iterations=None, nonlinear=None, on_progress=None):
    """A switch, feel or cooling study designed and its report written."""
    from .__main__ import _write_report
    from .spec import study_from_dict

    raw = json.load(open(sp))
    st = study_from_dict(raw, os.path.dirname(os.path.abspath(sp)))
    if raw.get("cooling"):
        from .cooling import run_cooling
        rep = run_cooling(st, design, pitches=pitches, iterations=iterations, on_progress=on_progress)
    elif raw.get("feel"):
        from .feel import run_feel
        rep = run_feel(st, design, pitches=pitches, iterations=iterations, on_progress=on_progress,
                       nonlinear=nonlinear)
    else:
        from .switch import run_switch
        rep = run_switch(st, design, pitches=pitches, iterations=iterations, nonlinear=nonlinear,
                         on_progress=on_progress)
    _write_report(design, {"ok": rep["passes"], **rep})
    return {"passes": bool(rep["passes"])}


def heat_read(sp: str, design: str, pitches=None, on_progress=None) -> str | None:
    """A ribbed wall's temperatures against its study's `cooling` block, on the delivered mesh and the two grids a cooling
    design is itself read on (cooling.delivered_readings), put in its report. None where each holds, or which do not."""
    import trimesh

    from .cooling import _grid_change, delivered_readings
    from .domain import build_domain
    from .spec import study_from_dict

    raw = json.load(open(sp))
    study = study_from_dict(raw, os.path.dirname(os.path.abspath(sp)))
    part, rep = _delivered(design, raw["name"])
    cb = study.raw["cooling"]
    at = (pitches or cb.get("pitches") or [study.pitch or build_domain(study, None).pitch])[-1]
    grids = cb.get("verifyPitches") or [0.7 * float(at), 0.5 * float(at)]
    if on_progress is not None:
        on_progress({"stage": "verify", "check": f"temperatures of the ribbed wall at {[round(p, 3) for p in grids]} mm"})
    got = delivered_readings(study, trimesh.load(part, force="mesh"), grids)
    last, heat = got[-1], {"delivered": got, "deliveredOk": bool(got[-1]["ok"]), "ok": bool(got[-1]["ok"])}
    if len(got) > 1:
        heat["gridChange"] = _grid_change(got[-2], last)
    with open(os.path.join(design, "report.json"), "w") as fh:
        from .__main__ import _jsonable
        json.dump(_jsonable({**rep, "cooling": heat, "passes": bool(rep.get("passes", True) and heat["ok"])}), fh, indent=1, default=float)
    if heat["ok"]:
        return None
    hot = [(c["component"], c) for c in last["components"] if not c["ok"]]
    hot += [("the skin", last["skin"])] if not (last.get("skin") or {}).get("ok", True) else []
    return "the ribbed wall runs too hot: " + ", ".join(f"{k} {c['temperature']:.1f} C of {c['maxTemp']:g}" for k, c in hot)


_PROGRESS = "@loadpath-progress "


def _progress_line(ev, _x=None):
    import sys
    from .__main__ import _jsonable
    print(_PROGRESS + json.dumps(_jsonable(ev), default=float), file=sys.stderr, flush=True)


class _Killed(RuntimeError):
    """A design or check process that ended without a result: the machine stopped it, mostly for memory, or it raised."""


def _fresh(what: str, *args, on_progress=None, **kw):
    """_designed, skinribs.design or check_delivered run in a fresh Python process, its
    progress events passed on to on_progress; returns its result. A
    ValueError there is raised here."""
    import subprocess
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        job, res = os.path.join(tmp, "job.json"), os.path.join(tmp, "result.json")
        with open(job, "w") as fh:
            json.dump({"what": what, "args": args, "kw": kw, "progress": on_progress is not None, "result": res}, fh)
        cmd = [sys.executable, "-c", "import sys; from loadpath.enclosure import _child; _child(sys.argv[1])", job]
        last = ""
        with subprocess.Popen(cmd, stdout=sys.stderr, stderr=subprocess.PIPE, text=True) as proc:
            for line in proc.stderr:
                if line.startswith(_PROGRESS) and on_progress is not None:
                    try:
                        on_progress(json.loads(line[len(_PROGRESS):]), None)
                        continue
                    except Exception:  # noqa: BLE001 - a progress line is only a note
                        pass
                sys.stderr.write(line)
                last = line.strip() or last
            code = proc.wait()
        if not os.path.exists(res):
            # a process the system stops has a negative code and says nothing; one that raised says why in its last line
            raise _Killed(f"{what} process ended with code {code} and no result ({'out of memory?' if code < 0 else last})")
        out = json.load(open(res))
    if "valueError" in out:
        raise ValueError(out["valueError"])
    return out["result"]


def _child(job_path: str):
    from .__main__ import _jsonable

    job = json.load(open(job_path))
    from .halfstep import deliver as _step
    from .skinribs import design as _ribbed

    fn = {"design": _designed, "ribs": _ribbed, "heat": heat_read, "check": check_delivered, "surface": delivered_surface, "step": _step,
          "closed feel": _closed_feel}[job["what"]]
    kw = dict(job["kw"])
    if job["progress"]:
        kw["on_progress"] = _progress_line
    from .integrity import IntegrityError

    try:
        out = {"result": fn(*job["args"], **kw)}
    except (ValueError, IntegrityError) as exc:
        # (a part in pieces said as such, not as a process that died)
        out = {"valueError": str(exc)}
    with open(job["result"], "w") as fh:
        json.dump(_jsonable(out), fh, default=float)


def _closed_feel(study_path: str, parts: dict, apart: dict) -> list:
    """What a hand squeezes, read on the delivered halves together (splittargets.read_closed)."""
    import trimesh

    from .spec import study_from_dict
    from .splittargets import read_closed
    st = study_from_dict(json.load(open(study_path)), os.path.dirname(os.path.abspath(study_path)))
    return read_closed(st, {k: trimesh.load(v, force="mesh") for k, v in parts.items()}, apart)


def _squeezed_apart(parts: dict, out_dir: str) -> dict:
    """{squeeze: [N/mm of each delivered half by itself]}, from the halves' own reports."""
    out = {}
    for half in parts:
        with open(os.path.join(out_dir, f"design-{half}", "report.json")) as fh:
            for row in json.load(fh).get("feel") or []:
                if row["kind"] == "squeeze":
                    out.setdefault(row["name"], []).append(float((row.get("delivered") or row["directions"])[0]["stiffness"]))
    return out


def _headline(out: dict) -> tuple[bool, str]:
    """(ok, one sentence) of checks.json: what failed, the interior included."""
    bad = [f"{k}: {v.get('error') or v.get('summary') or 'failed'}" for k, v in out["parts"].items() if not v.get("ok")]
    # a half the ribs gave up on can be delivered as good as solid and read 57 of 60 on the interior: said, whatever it scored
    bad += [f"{k} was not designed as ribs on an even wall: {v['notRibs']}" for k, v in out["parts"].items()
            if "touches no surface node" in (v.get("notRibs") or "")]
    if not out["retention"]["ok"]:
        bad.append(f"not every part is held once closed{': ' + out['retention']['error'] if out['retention'].get('error') else ''}")
    if not out.get("closure", {"ok": True})["ok"]:
        bad.append(f"the closure, read on the finished halves: {out['closure']['why']}")
    for q in out.get("closedFeel") or []:
        if not q["ok"]:
            bad.append(f"{q['name']} on the closed product: " + (q.get("why") or f"{q['apart']:.3g} N/mm where the joint slides, "
                       f"{q['joined']:.3g} where it does not, of {q['window']} asked"))
    if not (q := out.get("seam", {"ok": True}))["ok"]:
        bad.append(f"the halves part in a drop: the shell came out heavier than its joints and lip were sized for, {q['force']:.0f} N where "
                   f"they were sized for {q['sizedFor']:.0f} (safety {q['safetyFactor']:.2f} of {q['target']:g})")
    i = out["interior"]
    if not i["ok"]:
        bad.append(f"INTERIOR FAILS the standard: {i.get('error') or i['summary']}")
    from .surfaceread import sentences
    s = sentences(out.get("surface"))
    said = "passes, the interior standard included: " + i["summary"] if not bad else "not done. " + "; ".join(bad)
    if out.get("surface", {}).get("ok") is False:
        said = said.replace("passes, ", "NOT FINISHED, its surface has faults; it passes, ", 1)
    # a wall the brief made thicker than any load does (skinribs.thinner): built as asked, and what that costs is said
    s = list(s) + [f"{k}: {q['says']}" for k, v in out["parts"].items() if (q := (v.get("designReport") or {}).get("thinner"))]
    return not bad, said + "".join(f"; {x}" for x in s)


def _ribs(sp, raw, out_dir, design, half, quick, on_progress, pitches=None, gives: bool = False) -> str | None:
    """The half designed as ribs on an even wall (skinribs.design), or why not. `gives`: a snap bends this half's wall open,
    at the thickness the plan drew it. It is kept at that where ribs can carry the loads: made 1.9 mm for a 1.0, a pocket
    case's wall took 82 N a tooth to open in place of 12, and strained past its plastic."""
    from .skinribs import covers

    def say(text):
        if on_progress is not None:
            on_progress({"stage": "design", "message": f"{raw['name']}: {text}"}, None)

    def ribs(**kw):
        try:
            _fresh("ribs", sp, design, plain, rounds=2 if quick else 5, on_progress=on_progress, **kw)
        except _Killed as exc:
            # says nothing about ribs: once more, and if the machine cannot do it that is the answer. The optimizer needs more
            # memory still, and it filled a puck's base that ribs hold, with torn snap pockets
            say(f"once more, because the {exc}")
            _fresh("ribs", sp, design, plain, rounds=2 if quick else 5, on_progress=on_progress, **kw)

    why = covers(raw)
    if why is None:
        plain = os.path.join(out_dir, "conventional" if half == "whole" else f"conventional-{half}")
        try:
            try:
                ribs(**({"even": True} if gives else {}))
            except ValueError as exc:
                if not gives:
                    raise
                say(f"a thicker wall than its snaps were sized on, because {exc}")
                ribs()
            if not raw.get("cooling"):
                return None
            if (why := _fresh("heat", sp, design, pitches=pitches, on_progress=on_progress)) is None:
                return None
        except _Killed as exc:
            if not raw.get("cooling"):
                raise
            why = f"the {exc}"                        # (a cooling design's own grid is coarse: a speaker's took 4 GB of the 14 that stopped its ribs)
        except (ValueError, RuntimeError) as exc:
            why = str(exc)
    if on_progress is not None:
        on_progress({"stage": "design", "message": f"{raw['name']}: the general optimizer, because {why}"}, None)
    return why


def _seam_as_built(seam: dict | None, parts: dict, lip: dict | None = None) -> dict | None:
    """The joints, and the lip where it is read, against the half that came out: they were sized for its bare skin and what it
    holds (shells._seam_load), before it had ribs and mounts. None where a drop does not pull them, or nothing was delivered."""
    kg = (parts.get((seam or {}).get("half")) or {}).get("massKg")
    if not kg or "parts" not in seam or not seam.get("joints"):
        return None
    force = (kg + seam["parts"]) * 9.81 * seam["g"]
    # (a lip that fell short of its own load is the plan's own finding, and its warning)
    sf = min(seam["safetyFactor"], lip["safetyFactor"] if (lip or {}).get("ok") else float("inf")) * seam["force"] / max(force, seam["force"])
    return {"force": round(max(force, seam["force"]), 1), "sizedFor": seam["force"], "safetyFactor": round(sf, 2), "target": seam["target"],
            "ok": bool(sf >= seam["target"])}


def _drops_as_built(halves: dict, parts: dict):
    """Each half's drops with both halves as they came out. A half is read before the other is there, which is then taken to
    have grown over its bare skin by the share this one did (shells.landed_share): a bare cover on a ribbed base lands with
    more than that. The part is linear, so a case's safety factor goes down as its load goes up, and what it moves goes up;
    where either does, the half's own reading and `ok` are put right in place (again from its own, if it is called again)."""
    from .shells import landed_share
    from .spec import study_from_dict
    kg = sum((q.get("massKg") or 0.0) for q in parts.values())
    if len(halves) < 2 or not all(q.get("massKg") for q in parts.values()):
        return
    for half, sp in halves.items():
        v = parts[half].get("verify") or {}
        raw = json.load(open(sp))
        falls = {c["name"]: c["falls"] for c in raw.get("loadCases") or [] if c.get("falls")}
        goal = (raw.get("goal") or {}).get("safetyFactor")
        if not falls or v.get("safetyFactor") is None or goal is None:
            continue
        v["safetyFactor"] = (v.pop("landed", None) or {"alone": v["safetyFactor"]})["alone"]
        said = (parts[half].get("summary") or "").split("; with both halves as they came out")[0]
        had = landed_share(study_from_dict(raw, base_dir=os.path.dirname(os.path.abspath(sp))), 1000.0 * parts[half]["massKg"])
        more = {n: (q["parts"] + kg) / (q["parts"] + q["shell"]) / had[n] for n, q in falls.items()}
        # each drop's own reading, in the layers and between them, where the half was judged on its cases as they stand here;
        # a part the search made is judged on tetrahedra and its cases were read on cells: its one reading stands for each
        rows = {c["name"]: c for c in v.get("cases") or []}
        own = v.get("reading") == "tetrahedra" and "gridSafetyFactor" not in v
        read = {n: own and worst_case([rows.get(n)]) or {"name": n, "safetyFactor": v["safetyFactor"]} for n in more}
        sf, at = min((read[n]["safetyFactor"] / f, n) for n, f in more.items())
        if sf < v["safetyFactor"]:
            v["landed"] = {"case": at, "share": round(more[at], 4), "alone": v["safetyFactor"]}
            v["worst"] = {**read[at], "safetyFactor": sf}
            v["safetyFactor"] = round(float(sf), 4)
            parts[half]["summary"] = f"{said}; with both halves as they came out {sf:.2f} in {at}"
            parts[half]["ok"] = bool(parts[half].get("ok") and sf >= 0.98 * goal)
        for n, f in more.items():
            for q in rows.get(n, {}).get("clearances") or []:
                if q.get("travel") is not None and q["travel"] <= q["maxTravel"] < f * q["travel"]:
                    parts[half]["summary"] = f"{said}; with both halves as they came out {q['name']} moves {f * q['travel']:.2f} mm of {q['maxTravel']:g} in {n}"
                    parts[half]["ok"] = False


def _in_turn(halves: dict, parts: dict):
    """The halves to design, one after another: (half, its study's path). Each one's study is told what the other came out at
    where that is known, so its drops weigh the product there will be. The first is designed before there is a second; one
    that held alone and does not with the second as it came out is designed once more."""
    def told(half):
        kg = round(sum(q.get("massKg") or 0.0 for h, q in parts.items() if h != half), 6)
        raw = json.load(open(halves[half]))
        falls = [c["falls"] for c in raw.get("loadCases") or [] if c.get("falls")]
        if any(q.get("other") != (kg or None) for q in falls):
            for q in falls:
                q.pop("other", None)
                q.update({"other": kg} if kg else {})
            with open(halves[half], "w") as fh:
                json.dump(raw, fh, indent=1)
        return half, halves[half]
    for half in halves:
        yield told(half)
    held = [h for h in halves if parts[h].get("ok")]
    _drops_as_built(halves, parts)
    short = [h for h in held if not parts[h]["ok"]]
    for half in short:
        yield told(half)
    if short:
        _drops_as_built(halves, parts)


def design_and_check(r: dict, out_dir: str, pitches=None, iterations=None, time_limit: float | None = None,
                     quick: bool = False, nonlinear: bool | None = None, on_progress=None) -> dict:
    """Design what run_enclosure wrote and check it as delivered. `r` is
    run_enclosure's result. The design follows the study's blocks: `switch`
    (switch.py), `feel` (feel.py), each with any `cooling` block, else
    ribs on an even wall (skinribs.py: the lighter of a plain rib grid and
    ribs sized to the loads, both confirmed on tetrahedra; `cooling` read on
    what comes out, heat_read), and where those do not hold, run too hot, do
    not cover the loads, or the study says `structure: "search"`, the search:
    cooling.py with a `cooling` block, `run` for strength and stiffness. A split exterior is two studies, base
    and cover, each designed and checked on its own. Writes
    <out>/design[-half]/ and <out>/checks.json; returns {parts: {half:
    checks}, retention, interior, summary, ok}: `ok` needs the interior
    standard (docs/INTERIOR.md) as well as every part's own checks; `finished` needs a clean surface too (`surface`).
    A plan with a component that found no place is not designed: an empty Raspberry Pi case took 18 minutes, and every
    number on it passed."""
    from .__main__ import _jsonable

    halves = dict(r.get("split") or {}) or {"whole": r["studyPath"]}
    if lost := (r["report"].get("placement") or {}).get("blocked"):
        why = "not designed, a component has no place inside: " + "; ".join(
            f"{k}: {v.get('reason', 'not placed')}" for k, v in lost.items())
        out = {"ok": False, "finished": False, "summary": why, "parts": {h: {"ok": False, "error": why} for h in halves},
               "retention": {"ok": False, "error": why}, "interior": {"ok": False, "error": why},
               "surface": {"ok": None, "checks": {"surface": "not read: nothing designed"}, "findings": [], "notRead": [], "seconds": 0.0}}
        with open(os.path.join(out_dir, "checks.json"), "w") as fh:
            json.dump(_jsonable(out), fh, indent=1, default=float)
        return out
    # the plan's grids and solids are done with, and every design runs in a process beside this one: a Raspberry Pi computer's kept
    # 3.5 GB here, 0.5 once let go, and its cover's check on tetrahedra (9.4 GB) was killed for want of them
    from .reconstruct import _release_memory
    for k in ("layout", "mounting"):
        r.pop(k, None)
    _release_memory()
    opens = (((r["report"].get("split") or {}).get("snaps") or {}).get("gives") or {}).get("half")
    parts = {}
    for half, sp in _in_turn(halves, parts):
        raw = json.load(open(sp))
        design = os.path.join(out_dir, "design" if half == "whole" else f"design-{half}")
        t0 = time.time()
        code, why = 0, None
        try:
            if (feels := bool(raw.get("feel") or raw.get("switch"))) or \
                    (why := _ribs(sp, raw, out_dir, design, half, quick, on_progress, pitches, gives=half == opens)) is not None and raw.get("cooling"):
                # in a process of its own, as the check after it: what the
                # design leaves allocated (factor pools, meshes) stayed in
                # the process, and the speaker's delivered check (11.9 GB
                # alone) was killed beside it
                _fresh("design", sp, design, pitches=pitches, iterations=iterations, nonlinear=nonlinear,
                       on_progress=on_progress)
            elif not feels and why is not None:
                argv = ["run", sp, "--out", design, "--viewer", "none"] + \
                    (["--time-limit", str(time_limit)] if time_limit else []) + (["--quick"] if quick else [])
                # each design in a process of its own, a single part as well as each half: what a run leaves
                # allocated (solver caches, factor pools, the placement's grids) stayed in this process, the
                # cover's check went over 15 GB on the tool grip, and the Dream Recorder's check was killed
                # beside the whole part's design on a 16 GB box
                import subprocess
                import sys
                code = subprocess.run([sys.executable, "-m", "loadpath"] + argv,
                                      stdout=sys.stderr, check=False).returncode
                if _delivered(design, raw["name"])[0] is None:
                    from .skinribs import strongest
                    strongest(design, os.path.join(out_dir, "conventional" if half == "whole" else f"conventional-{half}"))
        except ValueError as exc:
            parts[half] = {"ok": False, "error": str(exc), "designSeconds": round(time.time() - t0, 1)}
            continue
        chk = _fresh("check", sp, design, quick=quick, on_progress=on_progress)
        chk["designSeconds"] = round(time.time() - t0, 1)
        if why:
            chk["notRibs"] = why                      # why the general optimizer designed it
        chk["ok"] = bool(chk["ok"] and code in (0, None))
        # the same half as a STEP solid (halfstep.py), or why there is none: it decides nothing
        try:
            chk["step"] = {"ok": False, "path": None, "why": "a quick run writes none"} if quick else _fresh("step", sp, design)
        except Exception as exc:                          # noqa: BLE001 - the STL is the deliverable
            chk["step"] = {"ok": False, "path": None, "why": f"{type(exc).__name__}: {exc}"}
        parts[half] = chk
    out = {"ok": all(p.get("ok") for p in parts.values()), "parts": parts}
    snaps = (r["report"].get("split") or {}).get("snaps") or {}
    if snaps.get("gives"):
        # a wall that gives over the lip (wallsnap.py) was sized on the bare skin: read again with the ribs that stiffen it
        try:
            import trimesh

            from .wallsnap import check_delivered_half
            out["closure"] = check_delivered_half(trimesh.load(parts[snaps["gives"]["half"]]["part"], force="mesh"), snaps)
        except Exception as exc:                      # a check that cannot run has not passed
            out["closure"] = {"ok": False, "why": f"{type(exc).__name__}: {exc}"}
        out["ok"] = bool(out["ok"] and out["closure"]["ok"])
    elif snaps.get("ring"):
        # so was a ring all round the seam (ringsnap.py)
        try:
            import trimesh

            from .ringsnap import check_delivered
            out["closure"] = check_delivered(*(trimesh.load(parts[h]["part"], force="mesh") for h in ("base", "cover")), snaps,
                                             r["report"]["split"]["seam"])
        except Exception as exc:                      # a check that cannot run has not passed
            out["closure"] = {"ok": False, "why": f"{type(exc).__name__}: {exc}"}
        out["ok"] = bool(out["ok"] and out["closure"]["ok"])
    if (r["report"].get("split") or {}).get("targets") and len(parts) == 2:
        # a grip is shared between the halves to design them: read on the two together, as the hand finds them
        try:
            apart = _squeezed_apart(parts, out_dir)
            if apart:
                out["closedFeel"] = _fresh("closed feel", r["studyPath"], {h: p["part"] for h, p in parts.items()}, apart)
        except Exception as exc:                      # noqa: BLE001 - a check that cannot run has not passed
            out["closedFeel"] = [{"name": "grip", "ok": False, "why": f"not read: {type(exc).__name__}: {exc}"}]
        out["ok"] = bool(out["ok"] and all(q["ok"] for q in out.get("closedFeel") or []))
    cut = (r.get("report") or {}).get("split") or {}
    seam = _seam_as_built(cut.get("seam"), parts, cut.get("lip"))
    if seam is not None:
        out["seam"] = seam
        out["ok"] = bool(out["ok"] and seam["ok"])
    # every component held once the product is closed (retention.py): always
    # run, on the delivered parts together, and part of `ok`
    try:
        out["retention"] = _retention_check(r, halves, out_dir)
    except Exception as exc:                          # a check that cannot run has not passed
        out["retention"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    out["ok"] = bool(out["ok"] and out["retention"]["ok"])
    # the delivered surface, every bad spot named (surfaceread.py): it does not decide `ok`, and `finished` needs it
    try:
        out["surface"] = _fresh("surface", halves, r["studyPath"], out_dir, steps={h: p.get("step") for h, p in parts.items()})
    except Exception as exc:                          # noqa: BLE001 - a reading that cannot run is unread, and says so
        out["surface"] = {"ok": None, "checks": {"surface": f"not read: {type(exc).__name__}: {exc}"}, "findings": [], "notRead": [], "seconds": 0.0}
    # the interior standard (interior.py, docs/INTERIOR.md): strong and untouched outside is not done until the inside
    # passes too, and what fails is said first
    try:
        from .interior import run_interior
        rep = run_interior(out_dir, on_progress=on_progress)
        out["interior"] = {k: rep[k] for k in ("ok", "summary", "passed", "judged", "mustPass")}
        out["interior"]["fails"] = {m["id"]: n for m in rep["measures"] if (n := m["judged"] - m["passed"])}
        out["interior"]["report"] = os.path.join(out_dir, "interior.json")
    except Exception as exc:                          # noqa: BLE001 - a report that cannot be read says so
        out["interior"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    from .surfaceread import finished
    out["ok"], out["summary"] = _headline(out)
    out["finished"] = finished(out["ok"], out["surface"])
    with open(os.path.join(out_dir, "checks.json"), "w") as fh:
        json.dump(_jsonable(out), fh, indent=1, default=float)
    return out
