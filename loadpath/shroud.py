"""
Generated exteriors: a smooth skin the optimizer grows round its own load
paths (study block `shroud`).

`skin`, `loadpath enclosure` and `loadpath handoff` start from an exterior
someone drew: the skin lines it and only what is behind it is designed.
`shroud` is the other way round. There is no drawn exterior, only a design
space (the room the part may take up), the interfaces and what has to be
hidden inside: a cable or tendon channel, a board, a motor, a heat
exchanger's passages. The part's outside is designed with its inside:

1. **Seed.** The study without the shroud is optimized on a coarse grid at
   a low volume fraction (`seedFraction`, 0.15): the load paths between the
   interfaces, no skin.
2. **Envelope.** The seed's members, the preserved interfaces and every
   region in `conceal` (grown by the skin and `gap`, so the skin clears
   them) are wrapped in one smooth closed surface: a morphological closing
   of radius `reach` (gaps and notches narrower than about twice it are
   bridged; holes through the part wider than that stay open), cavities
   filled, then the signed distance smoothed over `smooth` mm, so the
   surface sweeps instead of following every member. What must be inside
   is blended back in with a smooth union, what must stay outside (a
   keep-out that is not concealed: a neighbour's swept volume) is blended
   out, and the result is clipped to the design space with a rounded edge.
3. **Skin and interior together.** The envelope becomes the study's design
   space, and `skin` (thickness `thickness`) lines it: the skin is
   preserved solid and is in every analysis, so it carries load as a
   monocoque, and the optimizer then designs the interior (ribs, posts,
   the members the skin still needs) with the skin there. The study's goal
   search sets how much interior is left: often little, because a closed
   skin round the load path is a stiff tube.

Keep-outs keep their meaning. A bore (`bore`: true, the default) cuts
through the skin wherever it crosses it: a bearing seat, a bolt, a cable
channel's exit. A keep-out with `bore: false` that is listed in `conceal`
(a board, a motor) ends up inside the skin, sealed from view, with the
skin `gap` clear of it. One that is not concealed stays outside the
envelope. A cable channel is a bore keep-out listed in `conceal`: it runs
inside the part and opens only where it leaves the design space or meets
an exit port (another bore keep-out).

Printability: the interior behind a closed skin is a sealed cavity. On
SLS, MJF, resin and LPBF the study's `drains` (on by default there) add
drain holes through the skin where it carries least (escape.skin_holes), as
bores of the expanded study named `shroud-drain-1`, ..., and processcheck
reads the delivered part for trapped powder. A cavity that opens through a
channel exit or bore needs none, and a study with a `split` gets none.

A unibody is the default. A part that has to come apart (to put the
components in) goes through `loadpath split` on the expanded study
(`loadpath shroud study.json --out d` writes it): the generated exterior is
then an ordinary skinned exterior and the split search and joints apply.

The envelope is cached by the study's content (LOADPATH_CACHE, default
~/.cache/loadpath/shroud), so a re-parse does not re-run the seed.

Units are millimetres.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

__all__ = ["expand_shroud", "envelope_sdf", "write_shroud", "DEFAULTS"]

VERSION = 6
FAIR_VERSION = 2         # of form "fair" alone (fairbody.py): 2, never hollowed by the loads
DEFAULTS = {
    "thickness": 2.0,        # mm of skin
    "reach": 12.0,           # mm, closing radius
    "smooth": 8.0,           # mm, Gaussian smoothing of the envelope's distance
    "gap": 1.0,              # mm the skin keeps off a concealed region
    "seedFraction": 0.15,
    "seedCells": 25_000,
    "seedIterations": 70,
    "rounds": 10,            # shape steps on the envelope from the skin's load share (0: the seed's hull)
    "step": 1.5,             # mm, the largest move of a shape step
    # form "fair" (fairbody.py) replaces steps 2 and 3 by one smooth closed body
    "soft": 0.0,             # mm: inflate and round the wrap by this much (a soft, full form; 0: as tight as the load allows)
}


def _cache_dir() -> Path:
    root = os.environ.get("LOADPATH_CACHE") or (Path.home() / ".cache" / "loadpath")
    p = Path(root) / "shroud"
    p.mkdir(parents=True, exist_ok=True)
    return p


def envelope_path(key: str) -> str:
    """The cached envelope a shroud key names (refuses anything but a key)."""
    import re
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{20}", key):
        raise ValueError("sdf shroud is a generated envelope's key (20 hex digits)")
    p = _cache_dir() / f"envelope-{key}.npz"
    if not p.exists():
        raise ValueError(f"generated envelope {key} is not in {_cache_dir()}: expand the study's shroud again "
                         "(`loadpath shroud`), or point designSpace at the envelope.npz it wrote")
    return str(p)


def _options(v) -> dict:
    if v is True:
        v = {}
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = {"thickness": v}
    if not isinstance(v, dict):
        raise ValueError("shroud is true, a skin thickness in mm, or {thickness, reach, smooth, conceal, ...}")
    o = {**DEFAULTS, **{k: v[k] for k in v if k in DEFAULTS}}
    for k in ("thickness", "reach", "smooth", "seedFraction"):
        if not isinstance(o[k], (int, float)) or o[k] <= 0:
            raise ValueError(f"shroud.{k} must be a positive number")
    if not 0 < o["seedFraction"] < 1:
        raise ValueError("shroud.seedFraction is a volume fraction between 0 and 1")
    if o["gap"] < 0:
        raise ValueError("shroud.gap is mm (>= 0)")
    if not isinstance(o["soft"], (int, float)) or o["soft"] < 0:
        raise ValueError("shroud.soft is mm (>= 0)")
    if float(o["soft"]) > 0 and "rounds" not in v:
        # a soft form is the designer's choice of fullness: shape steps
        # would pull it back in to the load paths
        o["rounds"] = 0
    o["conceal"] = list(v.get("conceal") or [])
    o["openings"] = list(v.get("openings") or [])
    o["pitch"] = v.get("pitch")
    if v.get("form", "wrap") not in ("wrap", "fair"):
        raise ValueError('shroud.form is "wrap" or "fair"')
    if v.get("form") == "fair":
        # (only then: every other study keeps its cache key)
        o["form"] = "fair"
        o["rounds"] = int(v.get("rounds", DEFAULTS["rounds"]))
    return o


def _sdf_from_mask(mask: np.ndarray, pitch: float) -> np.ndarray:
    """Signed distance (mm, negative inside) of a boolean node mask, the
    surface half a pitch out from the last inside node."""
    if not mask.any():
        return np.full(mask.shape, 1e3, np.float32)
    if mask.all():
        return np.full(mask.shape, -1e3, np.float32)
    out = ndimage.distance_transform_edt(~mask) * pitch
    ins = ndimage.distance_transform_edt(mask) * pitch
    return (np.where(mask, -ins, out) + np.where(mask, 0.5, -0.5) * pitch).astype(np.float32)


def _redistance(F, pitch):
    """The signed distance to F's own zero surface, read inside the cells it
    crosses. Through a node mask instead (`_sdf_from_mask`) every shape step
    put the surface back on the grid's staircase, half a cell out, and what
    the smoothing left of it showed as waves across the skin."""
    from .reconstruct import _surface_distance
    if not (F <= 0).any() or (F <= 0).all():
        return _sdf_from_mask(F <= 0, pitch)
    return _surface_distance(np.clip(0.5 - F / (4.0 * pitch), 0.0, 1.0), pitch).astype(np.float32)


def _smin(a, b, k):
    """Smooth minimum (union) that leaves both surfaces with their own
    curvature (reconstruct's G2 union, no tighter than the quadratic blend of
    radius k it replaces: that one was tangent only, and every zebra stripe
    kinked along both its edges)."""
    from .reconstruct import G2_SCALE, _g2_union
    return np.minimum(a, b) if k <= 0 else _g2_union(a, b, k * G2_SCALE)


# A boss's root fillet sized by its stress concentration: a shoulder of
# radius r on a member of diameter d holds Kt near 1.2 at r/d = 0.3 and
# gains little past it (Peterson's charts, stepped bar in bending)
_FILLET_RATIO = 0.3
# how far the envelope is faired after its shape steps, times `smooth`, and
# then how much wider than that the interfaces' root fillets are: each is
# tried while the last one scored better
FAIRINGS = (0.25, 0.5, 1.0, 1.5)
ROOTS = (1.0, 1.5, 2.0, 3.0)
# the G2 union's tightest radius at a right angle is 0.2526 k (reconstruct,
# G2_SCALE): a root fillet nowhere tighter than r takes k = r / 0.2526, and
# runs out 1.16 r along each surface where a circular one runs r
_G2_RADIUS = 0.2526


def _round_union(a, b, r):
    """Union with a curvature-continuous fillet, nowhere tighter than r,
    where the two surfaces meet (both near-distances)."""
    from .reconstruct import _g2_union
    return np.minimum(a, b) if r <= 0 else _g2_union(a, b, r / _G2_RADIUS).astype(np.float32)


def _mesh(F, origin, pitch):
    """The envelope's surface as (vertices, faces, outward). A node within a
    thousandth of a cell of the surface puts marching cubes' corners closer
    together than an STL's 32-bit floats tell apart, and the welded mesh has
    open and doubled edges (the drone canopy: 242): such nodes are moved to
    a thousandth of a cell off it, outside."""
    from skimage import measure
    eps = 1e-3 * pitch
    F = np.where(np.abs(F) < eps, eps, F).astype(np.float64)
    v, f, _, _ = measure.marching_cubes(F, 0.0, spacing=(float(pitch),) * 3)
    return v + origin, f


def _join_parts(F, parts):
    """The envelope joined to every interface by its own root fillet, and to
    what it conceals by the envelope's blend."""
    for g, r in parts.get("fillets") or ():
        F = _round_union(F, g, r)
    if parts.get("conceal") is not None:
        F = _smin(F, parts["conceal"], parts["k"])
    return F


def _smax(a, b, k):
    return -_smin(-a, -b, k)


def _nodes(lo, hi, pitch):
    dims = np.maximum(np.ceil((hi - lo) / pitch).astype(int) + 1, 2)
    axes = [lo[i] + pitch * np.arange(dims[i]) for i in range(3)]
    return dims, axes


def _contains(shapes, pts, dims):
    m = np.zeros(len(pts), bool)
    for s in shapes:
        m |= s.contains(pts)
    return m.reshape(dims)


def envelope_sdf(solid_fn, study, opts: dict, pitch: float, refine=None):
    """The envelope's signed distance on a node grid over the design space.

    solid_fn(points) -> bool: the seed's members. Returns (distance grid,
    origin, pitch, info)."""
    from .shapes import Union

    t, gap, R, sm = float(opts["thickness"]), float(opts["gap"]), float(opts["reach"]), float(opts["smooth"])
    lo, hi = study.bounds()
    pad = 2 * pitch
    lo, hi = lo - pad, hi + pad
    dims, axes = _nodes(lo, hi, pitch)
    P = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    ds = study.design_space[0] if len(study.design_space) == 1 else Union(study.design_space)
    in_ds = ds.contains(P).reshape(dims)
    seed = solid_fn(P).reshape(dims) & in_ds
    pres = _contains([r.shape for r in study.preserve], P, dims)

    ids = {r.id: r for r in list(study.preserve) + list(study.keep_out)}
    for cid in opts["conceal"]:
        if cid not in ids:
            raise ValueError(f"shroud.conceal: unknown region {cid!r}; known: {sorted(ids)}")
    concealed = [ids[c].shape for c in opts["conceal"]]
    hidden = _contains(concealed, P, dims)
    # what the skin must stay clear of: concealed regions grown by skin + gap,
    # measured from the shapes themselves (an EDT of their nodes reads up to
    # a pitch short at a corner: a board's corner kept 0.3 mm of its 1 mm
    # gap on a 1.1 mm grid)
    need = pres.copy()
    need_d = None
    if concealed:
        dh = np.min([np.asarray(sh.sdf(P), float) for sh in concealed], axis=0).reshape(dims)
        # (half a pitch more: the skin's inner offset reads up to that short)
        need_d = (dh - (t + gap + 0.5 * pitch)).astype(np.float32)
        need |= need_d <= 0
    # keep-outs neither concealed nor bores stay outside the envelope
    outside = [r.shape for r in study.keep_out
               if r.id not in opts["conceal"] and not getattr(r, "bore", True)]
    excl = _contains(outside, P, dims)
    # both by the shapes' own distance: a node mask's is a staircase wherever
    # the wall is not along the grid
    ds_sdf = np.asarray(ds.sdf(P), np.float32).reshape(dims)
    ex_sdf = np.min([np.asarray(sh.sdf(P), np.float32) for sh in outside], axis=0).reshape(dims) if excl.any() else None

    core = seed | need
    # closing: grow by the reach, then shrink back
    grown = ndimage.distance_transform_edt(~core) * pitch <= R
    closed = ndimage.distance_transform_edt(grown) * pitch > R
    closed |= core
    closed = ndimage.binary_fill_holes(closed)
    # keep the piece(s) holding the interfaces; drop seed crumbs
    lab, n = ndimage.label(closed)
    if n > 1:
        keep = np.unique(lab[need & closed])
        keep = keep[keep > 0]
        if keep.size:
            closed = np.isin(lab, keep)
    F = _sdf_from_mask(closed, pitch)
    soft = float(opts.get("soft") or 0.0)
    if soft > 0:
        # a soft form: the wrap grown by `soft` and smoothed over it as well,
        # so it swells round the parts like a drawn volume smoothed hard
        F = F - np.float32(soft)
    if sm + soft > 0:
        F = ndimage.gaussian_filter(F, sigma=(sm + soft) / pitch / 2.0, mode="nearest").astype(np.float32)
    k = 0.5 * sm
    # (the interfaces by their own distance too: from their grid nodes they
    # came out faceted, and every post read as a lumpy cylinder stuck on)
    # Each joins the skin with a root fillet of 0.3 x its own size (twice its
    # inscribed radius): a smooth-min of the envelope's blend moved the
    # surface k/4, and the posts read as stubs stuck on.
    fillets = []
    for r in study.preserve:
        g = np.asarray(r.shape.sdf(P), np.float32).reshape(dims)
        fillets.append((g, _FILLET_RATIO * 2.0 * max(-float(g.min()), pitch)))
    need_sdf = np.min([g for g, _ in fillets], axis=0) if fillets else None
    if need_d is not None:
        need_sdf = need_d if need_sdf is None else np.minimum(need_sdf, need_d)
    F = _join_parts(F, {"fillets": fillets, "conceal": need_d, "k": k})
    if ex_sdf is not None:
        F = _smax(F, -ex_sdf, min(k, 1.0))
    # inside the design space, its edges rounded off a little
    F = _smax(F, ds_sdf, k)
    parts = {"need": need_sdf, "fillets": fillets, "conceal": need_d,
             "excl": None if ex_sdf is None else -ex_sdf, "ds": ds_sdf, "k": k}
    F = _hold_need(F, parts).astype(np.float32)
    if refine is not None and int(opts.get("rounds", 0)) > 0:
        F, rinfo = refine(F, lo, pitch, parts)
    else:
        rinfo = None
    inside = F <= 0
    info = {"pitch": pitch, "nodes": [int(x) for x in dims],
            "volume": float(inside.sum() * pitch ** 3),
            "designSpaceVolume": float(in_ds.sum() * pitch ** 3),
            "concealed": list(opts["conceal"])}
    if rinfo is not None:
        info["refine"] = rinfo
    # what the envelope failed to hold: a concealed region the design space
    # leaves no room to wrap
    miss = hidden & ~inside
    if miss.any():
        info["warnings"] = [f"part of a concealed region ({miss.sum() * pitch ** 3:.0f} mm^3) lies outside the "
                            "design space; the skin cannot wrap it there"]
    # skin area (marching cubes on the level set) for a mass estimate
    try:
        from skimage import measure
        v, f, _, _ = measure.marching_cubes(F, 0.0, spacing=(pitch,) * 3)
        a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        info["area"] = float(0.5 * np.linalg.norm(a, axis=1).sum())
    except Exception:                                     # noqa: BLE001 (skimage optional)
        g = np.array(np.gradient(F, pitch))
        band = np.abs(F) < 0.5 * pitch
        info["area"] = float(band.sum() * pitch ** 2)
    return F, lo, pitch, info


def _seed(study, opts, cache_file=None):
    """The coarse free design: (solid_fn, info). Cached in `cache_file`
    (the seed depends on the study and the seed options only, so the
    envelope's options can be tuned without re-running it)."""
    if cache_file is not None and Path(cache_file).exists():
        z = np.load(cache_file, allow_pickle=False)
        grid, origin, pitch = z["grid"], z["origin"], float(z["pitch"])
        info = json.loads(str(z["info"]))
        return _solid_fn(grid, origin, pitch), info
    from .domain import build_domain
    from .simp import SimpOptions, filter_radius, optimize
    from .study import _making

    d0 = build_domain(study)
    cells = d0.n_elem
    p = d0.pitch
    if cells > opts["seedCells"]:
        p *= (cells / opts["seedCells"]) ** (1 / 3)
    dom = build_domain(study, pitch=p) if p != d0.pitch else d0
    radius = filter_radius(dom, study.min_member, study.min_hole)
    t0 = time.time()
    making = {**_making(study), "escape": None}
    res = optimize(dom, study.elastic(design=True),
                   SimpOptions(volume_fraction=float(opts["seedFraction"]), filter_radius=radius,
                               max_iterations=int(opts["seedIterations"]), **making))
    grid = dom.full_grid(res.xphys).astype(np.float32)
    rho = study.material.density
    info = {"pitch": float(dom.pitch), "cells": int(dom.n_elem), "iterations": int(res.iterations),
            "seconds": round(time.time() - t0, 1), "volumeFraction": float(opts["seedFraction"]),
            "mass": float(res.xphys.sum() * dom.pitch ** 3 * rho / 1000.0)}
    if cache_file is not None:
        np.savez_compressed(cache_file, grid=grid, origin=np.asarray(dom.origin, float), pitch=float(dom.pitch),
                            info=json.dumps(info))
    return _solid_fn(grid, dom.origin, dom.pitch), info


def _solid_fn(grid, origin, pitch):
    def solid(pts):
        c = (pts - origin) / pitch - 0.5
        return ndimage.map_coordinates(grid, c.T, order=1, mode="constant", cval=0.0) > 0.5
    return solid


def _blend(F, parts, k_small):
    """Put back what the envelope must hold and keep out, and the design
    space's rounded edge, after a shape step."""
    F = _join_parts(F, parts)
    if parts["excl"] is not None:
        F = _smax(F, parts["excl"], k_small)
    return _hold_need(_smax(F, parts["ds"], parts["k"]), parts).astype(np.float32)


def _hold_need(F, parts):
    """What the envelope must hold, held exactly: the rounded edge where the
    envelope meets the design space's wall otherwise pulls in by up to a
    quarter of its blend, and a concealed board near that wall lost half a
    millimetre of its skin's gap. Clipped to the design space, which stays
    the harder limit."""
    if parts["need"] is None:
        return F
    return np.minimum(F, np.maximum(parts["need"], parts["ds"]))


def _refiner(study, opts, seed_pitch, seed_solid=None):
    """A shape step on the envelope from the skin's own load share, `rounds`
    times: the skin (and the preserved interfaces) alone is analysed, every
    skin cell's strain energy density w is read (each case normalized by
    its compliance, so cases weigh alike), and the envelope moves along its
    normal by step x clip(log4(w) - log4(w_q), -1, 1): out where the skin
    is working hardest, in where it idles. That is the boundary velocity of
    level-set shape optimization (compliance's shape derivative is the
    strain energy density on the boundary) against a skin-area price w_q, a
    quantile of the skin's share. Each round tries four prices and keeps
    the step that lowers compliance x skin volume most (stiffness per mass,
    independent of the skin's thickness); a round that lowers it at no
    price halves the step, and the refinement stops when a short step
    fails too. So the envelope only moves where the skin is better for it:
    a link tapers toward its lightly loaded end. Each step is smoothed and
    re-blended (interfaces and concealed regions stay inside, the design
    space outside)."""
    rounds = int(opts.get("rounds", 0))
    step = float(opts.get("step") or 1.5)

    def run(F, lo, pe, parts):
        read = _SkinRead(study, opts, seed_pitch, seed_solid)

        def sample(G, pts):
            c = ((pts - lo) / pe).T
            return ndimage.map_coordinates(G, c, order=1, mode="nearest")

        nodes_shape = F.shape
        axes = [lo[i] + pe * np.arange(nodes_shape[i]) for i in range(3)]
        P = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        sig_v = max(float(opts["smooth"]) / pe / 2.0, 1.0)
        sig_f = max(float(opts["smooth"]) / pe / 4.0, 1.0)

        def evaluate(G):
            ev = read.evaluate(sample(G, read.centres))
            ev["J"] = read.score(ev)
            return ev

        def velocity(ev):
            V, v_cell = read.share(ev, P)
            return ndimage.gaussian_filter(V.reshape(nodes_shape), sigma=sig_v, mode="nearest"), v_cell

        def stepped(G, V, v_cell, q, h):
            # out where the skin's load share is over the q quantile, in under it
            lam = float(np.quantile(v_cell, q))
            G = G - h * np.clip(V - lam, -1.0, 1.0)
            G = _redistance(G, pe)
            G = ndimage.gaussian_filter(G, sigma=sig_f, mode="nearest")
            return _blend(G, parts, min(parts["k"], 1.0))

        cur = evaluate(F)
        hist = [{"round": 0, **{k: cur[k] for k in ("J", "compliance", "skinVolume")}}]
        h = step
        for r in range(1, rounds + 1):
            V, v_cell = velocity(cur)
            best = None
            for q in (0.1, 0.3, 0.5, 0.7, 0.9):
                G = stepped(F, V, v_cell, q, h)
                ev = evaluate(G)
                if best is None or ev["J"] < best[1]["J"]:
                    best = (G, ev, q)
            if best[1]["J"] >= cur["J"] * (1 - 2e-3):
                if h > 0.3 * step:
                    h *= 0.5            # nothing helped at this step: try a shorter one
                    continue
                break
            F, cur = best[0], best[1]
            hist.append({"round": r, "quantile": best[2], "step": h,
                         **{k: cur[k] for k in ("J", "compliance", "skinVolume")}})
        # faired after the steps: each moved the surface by a velocity read on
        # the coarse analysis grid, and together they leave waves a few cells
        # long (the arm link's top read as rippled close up). How far is the
        # skin's own call, by the score the steps go by: a skin carries load
        # by lying smooth, so fairing by more than the least that takes the
        # grid's waves out went on making the drone canopy's skin stiffer and
        # its surface smaller, up to four times that width.
        # Fairing that far also takes away the flare the steps gave the skin
        # round each mount, and the canopy's posts read as stubs stuck on: so
        # their root fillets are then widened by the same score.
        def judged(G, width, root):
            p = {**parts, "fillets": [(g, r * root) for g, r in parts["fillets"] or ()]}
            G = _blend(G, p, min(parts["k"], 1.0))
            ev = evaluate(G)
            tried.append({"width": width, "root": _FILLET_RATIO * root,
                          **{k: ev[k] for k in ("J", "compliance", "skinVolume")}})
            return G, tried[-1]

        tried, best = [], None
        for w in FAIRINGS:
            w *= float(opts["smooth"])
            G = ndimage.gaussian_filter(F, sigma=max(w, pe) / pe, mode="nearest")
            new = judged(G, w, 1.0)
            if best is not None and new[1]["J"] >= best[1]["J"] * (1 - 2e-3):
                break
            best, faired = new, G
        for root in ROOTS[1:] if parts["fillets"] else ():
            new = judged(faired, best[1]["width"], root)
            if new[1]["J"] >= best[1]["J"] * (1 - 2e-3):
                break
            best = new
        return best[0], {"rounds": rounds, "pitch": read.pitch, "step": step, "history": hist, "fairing": tried,
                         "fairedBy": best[1]["width"], "rootFillet": best[1]["root"],
                         "seedCompliance": read.seed, "targetCompliance": read.target}

    return run


class _SkinRead:
    """The analysis both forms' shape steps read: the skin and the preserved
    interfaces alone on a coarse grid."""

    def __init__(self, study, opts, seed_pitch, seed_solid=None):
        from .domain import build_domain
        from .shapes import Union
        from .simp import _Analysis

        self.pitch = float(opts.get("refinePitch") or min(max(0.75 * seed_pitch, 0.8), 1.6))
        self.dom = dom = build_domain(study, pitch=self.pitch)
        self.pitch = float(dom.pitch)
        self.centres = dom.mesh.elem_centers()
        ds = study.design_space[0] if len(study.design_space) == 1 else Union(study.design_space)
        self.room = np.asarray(ds.sdf(self.centres), float)
        self.fe = _Analysis(dom, study.elastic(design=True), 1e-4)
        self.spreads = dom.spreads or [None] * len(dom.loads)
        self.weights = np.asarray(dom.case_weights, float)
        self.wall = max(float(opts["thickness"]), 1.5 * dom.pitch)
        # the stiffness to keep: the free seed's own (the skin replaces it),
        # times `stiffness` (1: as stiff as the seed)
        self.seed = self.target = None
        if seed_solid is not None:
            self.seed = self._solve(np.where(seed_solid(self.centres) | dom.preserve, 1.0, 0.0))[0]
            self.target = self.seed / float(opts.get("stiffness") or 1.0) if self.seed else None

    def _solve(self, xe):
        from .directions import collapse, expand
        from .simp import E_MIN, PENALTY

        e = E_MIN + xe ** PENALTY * (1 - E_MIN)
        rhs, layout = expand(self.dom.loads, self.spreads, None)
        us = self.fe.solve(e, xe, [None] * len(rhs), rtol=1e-4, loads=rhs)
        w, comp = np.zeros(len(xe)), 0.0
        for ci, wc in enumerate(collapse(rhs, layout, us, self.spreads)):
            ce = sum(m * self.fe.strain_energy(v) for m, v in wc.energy)
            comp += self.weights[ci] * wc.compliance
            w += self.weights[ci] * ce / max(wc.compliance, 1e-30)
        return float(comp), w

    def evaluate(self, distance):
        """The skin of an envelope given by its signed distance at `centres`."""
        skin = (distance <= 0) & (distance > -self.wall)
        comp, w = self._solve(np.where(skin | self.dom.preserve, 1.0, 0.0))
        return {"compliance": comp, "skinVolume": float(skin.sum() * self.dom.pitch ** 3), "w": w, "skin": skin}

    def share(self, ev, points):
        """log4 of the skin's load share at any points (from the nearest skin
        cell), and at the skin's own cells."""
        dom, skin = self.dom, ev["skin"]
        cells = np.log(np.maximum(ev["w"][skin], 1e-30)) / np.log(4.0)
        g = np.full(dom.dims, np.nan, np.float32)
        g[tuple(dom.mesh.elem_ijk[skin].T)] = cells
        idx = ndimage.distance_transform_edt(np.isnan(g), return_distances=False, return_indices=True)
        at = ((np.asarray(points) - dom.origin) / dom.pitch - 0.5).T
        return ndimage.map_coordinates(g[tuple(idx)], at, order=1, mode="nearest"), cells

    def score(self, ev):
        """Skin volume, priced up steeply once it is less stiff than the
        target (without a target: compliance x volume)."""
        if self.target is None:
            return ev["compliance"] * ev["skinVolume"]
        return ev["skinVolume"] * max(ev["compliance"] / self.target, 1.0) ** 4


def _fair_envelope(solid, study, opts, pitch, seed_pitch, emit=None):
    """shroud.form "fair": the envelope is a smooth body whose coefficients
    the loads move (fairbody.py), sampled on the grid for the interior's
    design. The body itself is kept beside it, for the exact STEP."""
    from .fairbody import grow
    from .shapes import Union

    ids = {r.id for r in list(study.preserve) + list(study.keep_out)}
    for cid in opts["conceal"]:
        if cid not in ids:
            raise ValueError(f"shroud.conceal: unknown region {cid!r}; known: {sorted(ids)}")
    # (half a pitch more, as envelope_sdf: the skin's inner offset reads up to that short)
    clear = float(opts["thickness"]) + float(opts["gap"]) + 0.5 * pitch
    body, holder, rep = grow(study, opts["conceal"], clear, 0.5 * pitch, _SkinRead(study, opts, seed_pitch, solid),
                             int(opts["rounds"]), float(opts["step"]), emit)
    lo, hi = study.bounds()
    lo, hi = lo - 2 * pitch, hi + 2 * pitch
    dims, axes = _nodes(lo, hi, pitch)
    P = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    ds = study.design_space[0] if len(study.design_space) == 1 else Union(study.design_space)
    room = np.asarray(ds.sdf(P), float)
    F = np.maximum(body.sdf(P), room).reshape(dims).astype(np.float32)
    v, f = _mesh(F, lo, pitch)
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
    info = {"pitch": pitch, "nodes": [int(x) for x in dims], "volume": float((F <= 0).sum() * pitch ** 3),
            "designSpaceVolume": float((room <= 0).sum() * pitch ** 3), "concealed": list(opts["conceal"]),
            "area": float(area), "fair": rep}
    return F, lo, info, {"body": body.c, "bodyAxis": body.axis, "walls": np.array(holder.walls, float).reshape(-1, 3)}


def _key(d: dict) -> str:
    blob = json.dumps({"v": VERSION, "d": d}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def _place_parts(d, opts, base_dir, emit=None):
    """shroud.place: the parts have no drawn outside to go in, only the room
    the product may take (the design space). placement.place lays them out
    in it as it would inside an exterior: heat (a hot part kept off a cool
    one), the centre of mass, `near`, `against`, wires when given; each
    kept off the room's walls by the skin and its gap, since the skin will
    wrap them there. The placed parts become concealed keep-outs, so the
    envelope is grown round them and the skin holds them, and a part with
    `watts` or `maxTemp` joins the cooling block. Returns the study with
    them, the options and the placement report."""
    import base64
    import io

    from .placement import place
    from .shapes import shape_from_spec

    sp = d["shroud"]["place"]
    sp = {"components": sp} if isinstance(sp, list) else dict(sp)
    comps = []
    for i, c in enumerate(sp.get("components") or []):
        c = dict(c)
        c["id"] = c.get("id") or f"part-{i}"
        c.setdefault("place", "auto")
        comps.append(c)
    if not comps:
        raise ValueError("shroud.place: give the parts to place (a list of {id, size | shape, mass, watts, ...})")
    ids = {c["id"] for c in comps}
    taken = {r.get("id") for r in (d.get("preserve") or []) + (d.get("keepOut") or [])}
    if ids & taken:
        raise ValueError(f"shroud.place: {sorted(ids & taken)} already name a preserve or keep-out")
    ds = d["designSpace"]
    room = shape_from_spec({"type": "union", "shapes": ds} if isinstance(ds, list) else ds, base_dir)
    fixed = [(r.get("id") or f"fixed-{i}", shape_from_spec(r["shape"], base_dir))
             for i, r in enumerate((d.get("preserve") or []) + (d.get("keepOut") or []))
             if isinstance(r.get("shape"), dict)]
    rules = dict(sp.get("rules") or {})
    judge = None
    if sp.get("wires"):
        from .wires import placement_judge
        judge = placement_judge(sp["wires"], comps)
    if emit:
        emit({"stage": "shroud-place", "components": len(comps)})
    pr = place(room, comps, skin=float(opts["thickness"]) + float(opts["gap"]), fixed=fixed, rules=rules,
               judge=judge, base_dir=base_dir, pitch=sp.get("pitch"), beam=int(sp.get("beam", 3)),
               margin=float(sp.get("margin", 0.5)))
    if pr["best"] is None or pr["blocked"]:
        raise ValueError(f"shroud.place: no room for {sorted(pr['blocked']) or 'the parts'} in the design space "
                         f"with the skin and its gap ({opts['thickness'] + opts['gap']:g} mm) off its walls")
    lay = pr["best"]
    out = copy.deepcopy(d)
    keep = list(out.get("keepOut") or [])
    for cid, m in lay["meshes"].items():
        buf = io.BytesIO()
        m.export(buf, file_type="stl")
        keep.append({"id": cid, "bore": False,
                     "shape": {"type": "mesh", "stlBase64": base64.b64encode(buf.getvalue()).decode()}})
    out["keepOut"] = keep
    hot = [c for c in comps if c.get("watts") or c.get("maxTemp") is not None]
    if hot:
        cool = dict(out.get("cooling") or {})
        have = {c.get("region") for c in cool.get("components") or []}
        cool["components"] = list(cool.get("components") or []) + [
            {"region": c["id"], **({"watts": float(c["watts"])} if c.get("watts") else {}),
             **({"maxTemp": float(c["maxTemp"])} if c.get("maxTemp") is not None else {})}
            for c in hot if c["id"] not in have]
        out["cooling"] = cool
    sh = dict(out["shroud"])
    sh.pop("place")
    sh["conceal"] = list(sh.get("conceal") or []) + [c for c in lay["meshes"] if c not in (sh.get("conceal") or [])]
    out["shroud"] = sh
    opts = {**opts, "conceal": sh["conceal"]}
    report = {"components": {k: {kk: v[kk] for kk in ("centre", "bounds", "roomToSkin", "roomToParts", "matrix")
                                 if kk in v} for k, v in lay["components"].items()},
              "centerOfMass": lay.get("centerOfMass"), "cost": lay.get("cost"), "seconds": pr.get("seconds")}
    return out, opts, report


def expand_shroud(d: dict, base_dir: str | None = None, emit=None) -> dict:
    """The study with its `shroud` replaced by the generated exterior: the
    envelope (an .npz signed distance) as the design space and a `skin` of
    the shroud's thickness lining it. The original design space and the
    seed are recorded in d["_shroud"]. Returns d unchanged without a
    shroud (or when already expanded)."""
    v = d.get("shroud")
    if v in (None, False) or d.get("_shroud") is not None:
        return d
    if d.get("skin") is not None:
        raise ValueError("shroud generates the skin itself: drop `skin` (set shroud.thickness instead)")
    opts = _options(v)
    from .spec import study_from_dict

    placed = None
    if isinstance(v, dict) and v.get("place"):
        d, opts, placed = _place_parts(d, opts, base_dir, emit)
    seed_d = copy.deepcopy(d)
    seed_d.pop("shroud")
    seed_d.pop("lattice", None)
    seed_d.pop("split", None)
    # the seed is the load paths alone: blocks that design round a skin
    # (cooling, feel, switch) come back on the expanded study
    for k in ("cooling", "feel", "switch"):
        seed_d.pop(k, None)
    key = {"study": seed_d, "shroud": {**opts, "openings": None}, "base": str(base_dir or "")}
    if opts.get("form") == "fair":
        key["fair"] = FAIR_VERSION
    key = _key(key)
    cache = _cache_dir()
    npz = cache / f"envelope-{key}.npz"
    meta = cache / f"envelope-{key}.json"
    info = None
    if npz.exists() and meta.exists():
        info = json.loads(meta.read_text())
    else:
        study = study_from_dict(copy.deepcopy(seed_d), base_dir)
        if emit:
            emit({"stage": "shroud-seed"})
        skey = _key({"study": seed_d, "seed": [opts["seedFraction"], opts["seedCells"], opts["seedIterations"]],
                     "base": str(base_dir or "")})
        solid, seed_info = _seed(study, opts, cache / f"seed-{skey}.npz")
        pitch = float(opts["pitch"] or min(max(0.5 * seed_info["pitch"], 0.4), 0.5 * opts["thickness"] + 0.25))
        if emit:
            emit({"stage": "shroud-envelope", "pitch": pitch})
        more = {}
        if opts.get("form") == "fair":
            F, origin, env, more = _fair_envelope(solid, study, opts, pitch, seed_info["pitch"], emit)
        else:
            refine = _refiner(study, opts, seed_info["pitch"], solid) if int(opts["rounds"]) > 0 else None
            F, origin, pitch, env = envelope_sdf(solid, study, opts, pitch, refine)
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, distance=F, origin=np.asarray(origin, float), pitch=float(pitch), units="mm", **more)
        rho = study.material.density
        info = {"seed": seed_info, "envelope": env,
                "skinMassEstimate": float(env["area"] * opts["thickness"] * rho / 1000.0)}
        meta.write_text(json.dumps(info, indent=1))
    out = copy.deepcopy(d)
    shroud = out.pop("shroud")
    if placed is not None:
        info = {**info, "placement": placed}
    out["_shroud"] = {**info, "key": key, "path": str(npz), "options": {k: opts[k] for k in (*DEFAULTS, "form") if k in opts},
                      "conceal": opts["conceal"], "designSpace": d["designSpace"], "spec": shroud}
    out["designSpace"] = {"type": "sdf", "shroud": key}
    skin = {"thickness": float(opts["thickness"])}
    if opts["openings"]:
        skin["openings"] = opts["openings"]
    out["skin"] = skin
    _drained(out, npz, info, opts, base_dir)
    return out


def _drained(out, npz, info, opts, base_dir):
    """The drain holes of a skin that seals its inside, added to the expanded
    study as bores (`shroud-drain-1`, ...), where its `drains` asks for them
    and it is not to be split (a part that comes apart is emptied there).
    They are cut, analysed and written like any bore; the envelope is grown
    without them, so it is the same with them off."""
    if out.get("split") or out.get("drains") is False:
        return
    from .escape import skin_holes
    from .spec import study_from_dict

    study = study_from_dict({k: v for k, v in copy.deepcopy(out).items() if k != "_shroud"}, base_dir)
    if study.drains is None:
        return
    z = np.load(npz)
    F, origin, pitch = z["distance"], z["origin"], float(z["pitch"])

    def share(points):
        read = _SkinRead(study, opts, info["seed"]["pitch"])
        from .shapes import GridSDF
        grid = next(s for s in study.design_space if isinstance(s, GridSDF))
        return read.share(read.evaluate(np.asarray(grid.sdf(read.centres), float)), points)[0]

    from .fairbody import _openings
    skin = next(r.shape for r in study.preserve if r.id == "skin")
    study.preserve = [r for r in study.preserve if r.id != "skin"]
    rep = skin_holes(F, origin, pitch, study, set(opts["conceal"]), float(opts["thickness"]), study.drains,
                     share, _openings(skin))
    lo, hi = study.bounds()
    for i in ("xyz".index(a) for a in study.symmetry):       # (as escape.drill: the same on both sides of a plane)
        def across(v, about=lo[i] + hi[i], i=i):
            return [round(float(about - c), 4) if k == i else c for k, c in enumerate(v)]
        rep["holes"] += [q for h in rep["holes"] for q in [{**h, "p0": across(h["p0"]), "p1": across(h["p1"]),
                                                            "axis": across(h["axis"], 0.0)}]
                         if np.linalg.norm(np.subtract(q["p1"], h["p1"])) > 0.5 * h["diameter"]]
    out["_shroud"]["drains"] = rep
    out["keepOut"] = list(out.get("keepOut") or []) + [
        {"id": f"shroud-drain-{i + 1}", "shape": {"type": "cylinder", "p0": h["p0"], "p1": h["p1"], "r": 0.5 * h["diameter"]}}
        for i, h in enumerate(rep["holes"])]


def _exterior_step(z, x, base_dir, path):
    """A fair form's outside as an exact solid: the body's own few faces, cut
    at its mounting faces and by every bore (drains too) that is not hidden
    inside and every opening of the skin (`x`: the expanded study). Read
    back from the file and graded there, the cuts' own edges as creases."""
    from . import classa
    from .fairbody import Body, _openings
    from .spec import study_from_dict
    from .step import _exact, read_step
    from .surfacing import write_step

    study = study_from_dict(copy.deepcopy(x), base_dir)
    skin = next(r.shape for r in study.preserve if r.id == "skin")
    bores = [_exact(s, 2000) for s in [r.shape for r in study.keep_out if r.bore and r.id not in x["_shroud"]["conceal"]]
             + _openings(skin)]
    walls = [(int(i), int(sign), float(at)) for i, sign, at in z["walls"]]
    solid, miss = Body(z["body"], z["bodyAxis"]).solid(walls, bores)
    write_step(solid, str(path))
    grade = classa.check(read_step(str(path)))
    return {"step": str(path), "class": grade["class"], "counts": grade["counts"], "splineMissMm": miss}


def write_shroud(study_path: str, out_dir: str, base_dir: str | None = None, emit=None) -> dict:
    """`loadpath shroud`: the study with its generated exterior, written to
    out_dir/<name>.study.json, with out_dir/envelope.npz (the envelope's
    signed distance, for SDF tools) and out_dir/envelope.stl (to look at,
    or to hand a designer). The written study names the envelope by its key
    ({"type": "sdf", "shroud": key}, in the cache) and keeps the original's
    relative paths, so run it with --base-dir at the original's folder; to
    move it, point designSpace at envelope.npz instead. It is an ordinary
    skinned study: run it, or give it a `split` block and `loadpath split`
    it into a base and a cover."""
    import shutil

    d = json.loads(Path(study_path).read_text())
    base = base_dir or str(Path(study_path).resolve().parent)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = expand_shroud(d, base, emit=emit)
    if x is d:
        raise ValueError("the study has no shroud block")
    src = Path(x["_shroud"]["path"])
    dst = out / "envelope.npz"
    shutil.copyfile(src, dst)
    z = np.load(dst)
    import trimesh
    trimesh.Trimesh(*_mesh(z["distance"], z["origin"], float(z["pitch"]))).export(out / "envelope.stl")
    more = {}
    if "body" in z:
        more["exterior"] = _exterior_step(z, x, base, out / "exterior.step")
    name = d.get("name", Path(study_path).stem)
    sp = out / f"{name}.study.json"
    sp.write_text(json.dumps(x, indent=1))
    return {"study": str(sp), "envelope": str(dst), "envelopeMesh": str(out / "envelope.stl"),
            **more, "baseDir": base, "shroud": {k: v for k, v in x["_shroud"].items() if k not in ("designSpace", "spec")}}
