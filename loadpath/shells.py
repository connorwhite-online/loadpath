"""
Split shells: a fixed exterior cut into a base and a cover that go together
round the components, with the joints that hold them, all inside the skin.

A product's exterior is drawn whole; it is built in two parts. Where the
cut goes is a designer's call as much as an engineer's: the seam shows, so
it is short and away from the surfaces the designer cares about; each half
has to pull off the other without hooking it (no undercut across the seam);
every component has to go into its half with the other half off, and the
cover has to come down over the components already in place. `apply_split`
checks all of that for a given cut, or searches: cuts across each axis,
then the non-flat ones parting.py proposes from the best of them (tilted
planes, steps over a part, the silhouette, a crease in the exterior),
ranked by the seam that shows, how far parts travel in, parts cut
through, printability and the joints that fit. A cut need not be a flat
axis plane:
it can be tilted (`normal` a vector), step up over part of the product
(`steps`), or follow a parting line the designer drew on the exterior
(`seam`). Any surface that is a height over the plane across the lift
direction parts cleanly along it, so that is the general cut: the seam
line is kept where it was drawn, and inside, where nobody sees it, the
surface runs smoothly between.

Then the joints, every one inside the skin (the exterior is never changed;
a screw needs a hole, so screws come in only through a face the designer
names, `screws.from`, and each hole is reported):

- **an alignment lip**: a tongue on the base, standing up inside the
  cover's wall, a clearance off it on both sides. It locates the halves
  across the seam and hides the light gap. Broken where a screw post or a
  snap sits;
- **screw posts** (`screws`): a clearance bore up through the base from the
  named face, the head in a counterbore inside the exterior, and a thread
  (tapped, or a heat-set insert) in the cover. Each is a fasteners.py entry
  in each half, so the optimizer grows the compression cone between the
  rings instead of inheriting a solid boss, and the bore's fit is drawn for
  the process (fits.py). A board's own holes or nuts are tried before the wall
  (boardscrews.py): the same screws then close the halves and hold the board;
- **cantilever snaps** (`snaps`): a beam hanging from the cover with a barb
  (lead-in face, square return) that springs under a ledge on the base's
  inner wall. The beam is sized so the strain while the barb passes the
  ledge stays within the material's allowance (`snap_allowable`), and the
  room it bends into is kept clear in the base. `verify_snap` solves the
  hook as drawn on cut cells and reads its root strain.

Out: a study per half (ordinary studies: the half's exterior with its skin
open on the cut face, the joints as preserve and keep-out regions, the
components as keep-outs whose assembly path leaves through the cut), and a
report: the cut and why, the paths, each joint with its numbers, and the
holes the exterior gets (only where the designer allowed them).

    "split": {
      "normal": "+z",                  # the cover comes off toward +z; "auto" (or no normal) tries x, y, z
      "at": 14.0,                      # the cut's level along that axis; omitted: searched
      "steps": [{"at": 18, "where": shape}],  # or: the cut climbs to 18 over `where` (needs normal and at)
      "seam": {"points": [[x, y, z], ...]},   # or: through a line drawn on the exterior (normal: its plane)
      "avoid": [shape, ...],           # surfaces the seam must not cross (the designer's A surfaces)
      "componentsIn": {"battery": "base"},   # which half holds a component (default: where most of it is)
      "clearance": 0.2,                # mm between mating faces (lip, snaps)
      "lip": {"height": 2.0, "width": 1.2} | false,
      "screws": {"from": "-z", "size": "M2", "count": 4, "insert": 3.2, "fit": "normal"} | false,
      "snaps": {"count": "auto", "width": 6, "thickness": 1.2, "undercut": 0.8, "leadAngle": 30,
                "repeated": false, "pull": 10} | false,
      "margin": 0.5                    # mm from components to any joint
    }
"""
from __future__ import annotations

import copy
import functools
import json
import itertools
import math
import os
import time

import numpy as np

from .snaproot import ROOT, rise

__all__ = [
    "apply_split",
    "check_closed",
    "run_split",
    "seam_length",
    "snap_allowable",
    "snap_cantilever",
    "verify_snap",
]

_AX = {"x": 0, "y": 1, "z": 2}
# mm a component may slide before it drops in, while the search checks
# cuts (a cut given is checked to handoff's 12 mm): a part with no way in
# costs a full slide-and-drop search, minutes on a mesh product
SEARCH_SLIDE = 4.0


def _axis(side):
    s = str(side).strip().lower()
    key = s.lstrip("+-")
    if key not in _AX:
        raise ValueError(f"split.normal is an axis like '+z' or 'auto', got {side!r}")
    return _AX[key], (-1 if s.startswith("-") else 1)


def _name(a: int, sg: int) -> str:
    return ("+" if sg > 0 else "-") + "xyz"[a]


def _unit(a: int, sg: int) -> np.ndarray:
    v = np.zeros(3)
    v[a] = float(sg)
    return v


def _r(v, k=4):
    return np.round(np.asarray(v, float), k).tolist()


# ---------------------------------------------------------------------------
# materials: how far a snap beam may bend


def snap_allowable(material, process: str | None = None, across_layers: bool = False,
                   repeated: bool = False) -> dict:
    """The strain a snap beam may reach as its barb passes the ledge.

    House rule, not a measured value: 60% of the published strain at
    yield, or 30% of the strain at break where only that is published (a
    polymer's break strain is far past where it stops springing back),
    capped at 5% (unfilled nylon's permissible short-term strain in the
    resin makers' snap-fit guides; printed parts are not better than
    moulded). Metals: 60% of yield strain. Across FDM layers (a beam whose
    length runs along the build direction) the strain scales by the
    process's interlayer factor, or the card's own Z elongation where it
    gives one. A snap opened and closed again and again: 60% of that.

    Returns {strain, basis}."""
    from .material_library import LIBRARY
    from .materials import material_from_spec
    from .spec import PROCESSES

    mat = material_from_spec(material[0] if isinstance(material, list) else material)
    name = str(getattr(mat, "name", "")).lower()
    try:
        from .calibration import load_card
        cal = load_card(name) if name else None
    except Exception:  # noqa: BLE001
        cal = None
    same = cal and (not process or (cal.get("process") or {}).get("type") in (None, process))
    measured = _measured_snap(cal, across_layers, repeated) if same else None
    if measured is not None:
        return {**measured, "material": name, "E": float(mat.E), "strength": float(mat.strength)}
    if cal and cal.get("basedOn"):
        name = str(cal["basedOn"]).lower()
    card = LIBRARY.get(name) or {}
    el = (card.get("values") or {}).get("elongation")
    metal = float(mat.density) > 2.0
    basis = []
    if metal or el is None:
        eps = 0.6 * float(mat.strength) / float(mat.E)
        basis.append(f"60% of strength/E ({100 * mat.strength / mat.E:.2f}%)")
    else:
        val, _src, note = float(el[0]), el[1], str(el[2])
        z = None
        if across_layers and "Z:" in note:
            try:
                z = float(note.split("Z:")[1].split(")")[0].strip().split()[0])
            except ValueError:
                z = None
        if z is not None:
            val = z
            basis.append(f"across layers: the card's Z elongation {z:g}%")
        frac = 0.6 if "yield" in note else 0.3
        eps = frac * val / 100.0
        basis.append(f"{int(frac * 100)}% of the card's elongation ({val:g}% {'at yield' if frac == 0.6 else 'at break'})")
        cap = 0.05
        if eps > cap:
            eps = cap
            basis.append("capped at 5%")
        if across_layers and z is None and process in PROCESSES:
            f = float(PROCESSES[process]["interlayer"])
            if f < 1.0:
                eps *= f
                basis.append(f"x{f:g} across layers ({process})")
    if repeated:
        eps *= 0.6
        basis.append("x0.6: opened and closed repeatedly")
    return {"strain": float(eps), "basis": "; ".join(basis), "material": name, "E": float(mat.E),
            "strength": float(mat.strength)}


def _measured_snap(card: dict, across_layers: bool, repeated: bool) -> dict | None:
    """The allowance a calibration card measured on its S-XY / S-Z snap
    ladders (calibration.fit_snaps), or None when it has none for this
    case. Across layers without an S-Z reading, S-XY's scales by the
    card's interlayer factor; repeated without a ten-closing reading,
    x0.6 as in the house rule."""
    sn = card.get("snaps") or {}
    key = "Across" if across_layers else ""
    eps = sn.get(f"strain{key}")
    basis = [f"measured on the {'S-Z' if across_layers else 'S-XY'} snap ladder ({card.get('name')})"]
    if eps is None and across_layers and sn.get("strain") is not None:
        f = float((card.get("process") or {}).get("interlayer", 1.0))
        eps = float(sn["strain"]) * f
        basis = [f"measured on the S-XY snap ladder ({card.get('name')}), x{f:g} across layers (card interlayer)"]
    if eps is None:
        return None
    eps = float(eps)
    if repeated:
        r = sn.get(f"strainRepeated{key}")
        if r is not None:
            eps = min(eps, float(r))
            basis.append("over ten closings")
        else:
            eps *= 0.6
            basis.append("x0.6: opened and closed repeatedly (no ten-closing reading)")
    out = {"strain": eps, "basis": "; ".join(basis), "measured": True}
    if sn.get("pushFactor"):
        out["pushFactor"] = float(sn["pushFactor"])
    return out


def joint_tolerance(holes: dict | None, build, n, size: float) -> dict:
    """How far a printed joint face may sit from where it is drawn, for a
    process (fits.HOLES, or a calibrated card's numbers through
    fits._process_of): `face` (+- mm, half the process's size band at the
    part's size: what each face of a lip or snap may be off by), `bias`
    (how much a drawn gap closes: printed walls grow into gaps as they do
    into holes) and `repeat` (the share of the band a tuned printer
    holds). A gap's faces run along n, so the hole bias that applies is
    the one for holes along n: along the build or across it."""
    if not holes:
        return {"face": 0.0, "bias": 0.0, "repeat": 1.0, "basis": "no process: tolerances not checked"}
    n = np.asarray(n, float)
    across = build is not None and abs(float(np.asarray(build, float) @ n)) < 0.7
    bias = float(holes["biasAcross"] if across else holes["bias"])
    e = 0.5 * (float(holes["tol"]) + float(holes.get("tolPerMm", 0.0)) * float(size))
    return {"face": e, "bias": abs(bias), "repeat": float(holes.get("repeat", 1.0)),
            "across": bool(across), "calibrated": bool(holes.get("calibrated")),
            "basis": (f"+-{e:.3f} mm a face (half the process band at {size:.0f} mm), gaps drawn "
                      f"{abs(bias):.2f} mm wider for the {'across-layer' if across else 'along-build'} bias"
                      + (" (calibrated)" if holes.get("calibrated") else " (design-guide numbers, fits.HOLES)"))}


def _stack(nominal: float, parts: dict) -> dict:
    """A gap or an overlap and what moves it: worst case (every
    contributor at its limit) and root sum square."""
    vals = [abs(float(v)) for v in parts.values()]
    worst, rss = float(sum(vals)), float(math.sqrt(sum(v * v for v in vals)))
    return {"nominal": round(nominal, 3), "worst": round(nominal - worst, 3), "rss": round(nominal - rss, 3),
            "contributors": {k: round(abs(float(v)), 3) for k, v in parts.items()}}


def _verdict(st: dict, repeat: float) -> str:
    if st["worst"] >= 0:
        return "holds at worst case"
    if st["rss"] >= 0:
        tuned = st["nominal"] - repeat * (st["nominal"] - st["worst"])
        return ("holds by RSS; at worst case it needs a tuned printer" if tuned >= 0
                else "holds by RSS only: worst case closes it even on a tuned printer")
    return "fails by RSS: widen it"


def snap_cantilever(L: float, t: float, b: float, y: float, E: float, lead_deg: float = 30.0,
                    return_deg: float = 90.0, mu: float = 0.3) -> dict:
    """A constant-section rectangular cantilever snap (the resin makers'
    snap-fit guides): the strain at its root when its tip moves y, the
    force that takes, and the push to assemble it and pull to part it.

        strain     e = 1.5 t y / L^2
        deflection P = b t^2 E e / (6 L)
        push       W = P (mu + tan a) / (1 - mu tan a)

    A return face at 90 degrees does not let go: W runs to infinity and
    `pull` is None (it holds until the ledge or the hook breaks)."""
    eps = 1.5 * t * y / L ** 2
    P = b * t ** 2 * E * eps / (6.0 * L)

    def mating(a_deg):
        ta = math.tan(math.radians(a_deg))
        den = 1.0 - mu * ta
        return None if den <= 1e-6 or a_deg >= 89.0 else P * (mu + ta) / den

    return {"strain": eps, "deflectionForce": P, "push": mating(lead_deg), "pull": mating(return_deg)}


# ---------------------------------------------------------------------------
# geometry helpers


def _exterior(study: dict, base_dir):
    from .shapes import MeshShape, Union, shape_from_spec

    ds = study.get("designSpace")
    specs = ds if isinstance(ds, list) else [ds]
    shapes = []
    for s in specs:
        sh = shape_from_spec(s, base_dir)
        if isinstance(sh, MeshShape):
            # joints fit to a clearance of 0.2 mm: a finer distance grid than
            # the study default (1/160 of the part, ~0.5 mm on a remote)
            sh._GRID_CELLS = 480
        shapes.append(sh)
    return (shapes[0] if len(shapes) == 1 else Union(shapes)), specs


class _Cut:
    """The parting surface. The cover is where n.x > h(u, v), h a height
    over the plane (u, v) = (e1.x, e2.x) across the lift direction n: the
    cover lifts off along n, and any surface that is a height over that
    plane parts along it. A plane has one height (an axis cut, or an
    angled one); a stepped parting line and one that follows a seam the
    designer drew carry h on a grid."""

    def __init__(self, n, h0=0.0, grid=None, e1=None, kind="plane", axis=None, at=None):
        n = np.asarray(n, float)
        self.n = n / np.linalg.norm(n)
        self.axis = axis
        if axis is not None:
            b, c = [i for i in range(3) if i != axis[0]]
            self.e1, self.e2 = _unit(b, 1), _unit(c, 1)
        else:
            if e1 is None:
                k = int(np.argmin(np.abs(self.n)))
                e1 = np.cross(self.n, _unit(k, 1))
            e1 = np.asarray(e1, float) - (np.asarray(e1, float) @ self.n) * self.n
            self.e1 = e1 / np.linalg.norm(e1)
            self.e2 = np.cross(self.n, self.e1)
        self.h0 = float(h0)
        self.grid = grid                   # (origin (u0, v0), step, H) or None
        self.kind = kind
        self.at = at

    @classmethod
    def plane_axis(cls, a, sg, at):
        return cls(_unit(a, sg), sg * float(at), axis=(a, sg), at=round(float(at), 3))

    @classmethod
    def plane(cls, n, at):
        n = np.asarray(n, float)
        n = n / np.linalg.norm(n)
        k = int(np.argmax(np.abs(n)))
        if abs(n[k]) > 1 - 1e-9:
            sg = 1 if n[k] > 0 else -1
            return cls.plane_axis(k, sg, sg * float(at))
        return cls(n, float(at), at=round(float(at), 3))

    @property
    def planar(self):
        return self.grid is None

    def flipped(self):
        g = None
        if self.grid is not None:
            o, st, H = self.grid
            g = (o, st, -H)
        c = _Cut(-self.n, -self.h0, g, e1=self.e1, kind=self.kind,
                 axis=None if self.axis is None else (self.axis[0], -self.axis[1]), at=self.at)
        c.e1, c.e2 = self.e1, self.e2
        for k in ("steps", "tilt", "seam_points"):
            if hasattr(self, k):
                setattr(c, k, getattr(self, k))
        return c

    def uv(self, P):
        P = np.asarray(P, float)
        return P @ self.e1, P @ self.e2

    def h(self, P):
        P = np.asarray(P, float)
        if self.grid is None:
            return np.full(P.shape[:-1], self.h0)
        o, st, H = self.grid
        u, v = self.uv(P)
        fi = np.clip((u - o[0]) / st, 0.0, H.shape[0] - 1.000001)
        fj = np.clip((v - o[1]) / st, 0.0, H.shape[1] - 1.000001)
        i, j = np.floor(fi).astype(int), np.floor(fj).astype(int)
        a, b = fi - i, fj - j
        return ((1 - a) * (1 - b) * H[i, j] + a * (1 - b) * H[i + 1, j] + (1 - a) * b * H[i, j + 1]
                + a * b * H[i + 1, j + 1])

    def phi(self, P):
        """Height above the surface along n: > 0 on the cover's side."""
        P = np.asarray(P, float)
        return P @ self.n - self.h(P)

    def point(self, u, v, S=0.0):
        """The world point at (u, v), S below the surface along -n."""
        u, v, S = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(S, float))
        base = u[..., None] * self.e1 + v[..., None] * self.e2
        return base + (self.h(base) - S)[..., None] * self.n

    def name(self, sign=1):
        """The direction sign * n: '+z' for an axis, else a vector."""
        if self.axis is not None:
            return _name(self.axis[0], sign * self.axis[1])
        return _r(sign * self.n, 6)

    def label(self):
        if self.axis is not None and self.planar:
            return f"{'xyz'[self.axis[0]]} = {self.at:g}"
        if self.planar:
            return f"the plane n.x = {self.at:g}, n = {_r(self.n, 3)}"
        return {"steps": "a stepped parting line", "silhouette": "the silhouette (the widest line round the part)",
                "crease": "a crease in the exterior"}.get(self.kind, "the seam line drawn on the exterior")

    def footprint(self, ext, pad=1.0):
        lo, hi = ext.bounds()
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        u, v = C @ self.e1, C @ self.e2
        w = C @ self.n
        return (u.min() - pad, u.max() + pad), (v.min() - pad, v.max() + pad), (w.min(), w.max())

    def half_spec(self, ext, side, offset=0.0, pad=5.0):
        """The half's region as a shape spec: below the surface (base) or
        above it (cover), `offset` mm along n."""
        lo, hi = ext.bounds()
        lo, hi = lo - pad, hi + pad
        if self.axis is not None and self.planar:
            a, sg = self.axis
            at = self.at + sg * offset
            if (side == "cover") == (sg > 0):
                lo[a] = at
            else:
                hi[a] = at
            return {"type": "box", "min": _r(lo), "max": _r(hi)}
        (u0, u1), (v0, v1), (w0, w1) = self.footprint(ext, pad)
        R = float(np.linalg.norm(hi - lo)) + pad
        if self.planar:
            c = 0.5 * (u0 + u1) * self.e1 + 0.5 * (v0 + v1) * self.e2 + (self.h0 + offset) * self.n
            c = c + (0.5 * R if side == "cover" else -0.5 * R) * self.n
            return {"type": "box", "center": _r(c), "size": _r([u1 - u0, v1 - v0, R]),
                    "axes": [_r(self.e1, 9), _r(self.e2, 9)]}
        o, st, H = self.grid
        return {"type": "heightfield", "normal": _r(self.n, 9), "axes": [_r(self.e1, 9), _r(self.e2, 9)],
                "origin": _r(o), "step": st, "heights": np.round(H, 4).tolist(),
                "side": "above" if side == "cover" else "below", "offset": float(offset), "depth": round(R, 2)}

    def band_spec(self, ext, side, width):
        """A slice `width` mm thick against the surface on one side: where
        a cover sits on the base's rim."""
        if side == "cover":
            return {"type": "intersect", "shapes": [self.half_spec(ext, "cover"),
                                                    self.half_spec(ext, "base", offset=width)]}
        return {"type": "intersect", "shapes": [self.half_spec(ext, "base"),
                                                self.half_spec(ext, "cover", offset=-width)]}

    def report(self):
        out = {"normal": self.name(), "kind": self.kind}
        if self.planar:
            out["at"] = self.at
        else:
            o, st, H = self.grid
            out["levels"] = [round(float(H.min()), 3), round(float(H.max()), 3)]
        if getattr(self, "tilt", None):
            out["tilt"] = self.tilt
        if getattr(self, "steps", None):
            out["steps"] = [{k: v for k, v in s.items() if k != "where"} for s in self.steps]
        return out


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _grid_for(cut, ext, step=None):
    (u0, u1), (v0, v1), _ = cut.footprint(ext, pad=2.0)
    st = float(step or max(0.5, max(u1 - u0, v1 - v0) / 400.0))
    nu, nv = int(np.ceil((u1 - u0) / st)) + 1, int(np.ceil((v1 - v0) / st)) + 1
    return np.array([u0, v0]), st, nu, nv


def _stepped_cut(ext, n_spec, at, steps, width, base_dir):
    """A plane at `at` that climbs to each step's level over its `where`."""
    from scipy import ndimage

    from .shapes import shape_from_spec

    base = _cut_plane(n_spec, at)
    o, st, nu, nv = _grid_for(base, ext)
    U = o[0] + np.arange(nu) * st
    V = o[1] + np.arange(nv) * st
    H = np.full((nu, nv), base.h0)
    _, _, (w0, w1) = base.footprint(ext, 0.0)
    S = np.arange(w0, w1 + 0.5, 0.5)
    uu, vv = np.meshgrid(U, V, indexing="ij")
    for k, stp in enumerate(steps):
        sh = shape_from_spec(stp["where"], base_dir)
        lvl = _cut_plane(n_spec, float(stp["at"])).h0
        mask = np.zeros((nu, nv), bool)
        for s in S:
            P = uu[..., None] * base.e1 + vv[..., None] * base.e2 + s * base.n
            mask |= (sh.sdf(P.reshape(-1, 3)) <= 0).reshape(nu, nv)
        if not mask.any():
            raise ValueError(f"split.steps[{k}].where does not cross the part along the normal")
        d = (ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)) * st
        wgt = _smoothstep(d / max(width, st) + 0.5)
        H = H + wgt * (lvl - H)
    return _Cut(base.n, base.h0, (o, st, H), kind="steps", axis=base.axis, at=base.at)


def _seam_cut(ext, n_spec, points):
    """The surface through a parting line drawn on the exterior: h at the
    line's points, smooth (harmonic) in between and past it."""
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import spsolve

    P = np.asarray(points, float)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 3:
        raise ValueError("split.seam.points is a list of [x, y, z] round the part, at least 3")
    if n_spec in (None, "auto"):
        c = P - P.mean(axis=0)
        n = np.linalg.svd(c, full_matrices=False)[2][-1]
        n = n if n[int(np.argmax(np.abs(n)))] > 0 else -n
        k0 = int(np.argmax(np.abs(n)))
        if abs(n[k0]) > math.cos(math.radians(15.0)):
            # within 15 degrees of an axis: lift straight along it (a line
            # that rises toward one end is not a reason to tilt the tool)
            n = _unit(k0, 1)
    else:
        n = _vec_of(n_spec)
    k = int(np.argmax(np.abs(n)))
    axis = (k, 1 if n[k] > 0 else -1) if abs(n[k]) > 1 - 1e-9 else None
    cut = _Cut(n, 0.0, axis=axis)
    if np.ptp(P @ n) < 0.01:
        # a line all at one height is a flat cut, and gets the joints only a flat one takes: a pendant's lid had none,
        # its joint being given as the points round its groove
        c = _Cut.plane(n, float((P @ n).mean()))
        c.kind, c.seam_points = "seam", P
        return c
    o, st, nu, nv = _grid_for(cut, ext)
    # the line, closed, every quarter cell
    Q = np.vstack([P, P[:1]])
    q, _, _ = _resample(Q, 0.25 * st)
    u, v = cut.uv(q)
    i = np.clip(np.rint((u - o[0]) / st).astype(int), 0, nu - 1)
    j = np.clip(np.rint((v - o[1]) / st).astype(int), 0, nv - 1)
    fix = {}
    for ii, jj, hh in zip(i, j, q @ cut.n):
        fix.setdefault((ii, jj), []).append(hh)
    N = nu * nv
    idx = np.arange(N).reshape(nu, nv)
    rows, cols, vals = [], [], []
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a = idx[max(0, -di):nu - max(0, di), max(0, -dj):nv - max(0, dj)].ravel()
        b = idx[max(0, di):nu + min(0, di), max(0, dj):nv + min(0, dj)].ravel()
        rows += [a, a]
        cols += [b, a]
        vals += [-np.ones(len(a)), np.ones(len(a))]
    L = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
    rhs = np.zeros(N)
    fixed = np.zeros(N, bool)
    for (ii, jj), hs in fix.items():
        fixed[idx[ii, jj]] = True
        rhs[idx[ii, jj]] = float(np.mean(hs))
    D = identity(N, format="csr").multiply(fixed[:, None]).tocsr()
    A = L.multiply((~fixed)[:, None]).tocsr() + D
    H = spsolve(A.tocsc(), rhs).reshape(nu, nv)
    c = _Cut(n, 0.0, (o, st, H), kind="seam", axis=axis)
    c.e1, c.e2 = cut.e1, cut.e2
    c.seam_points = P
    return c


def _vec_of(spec):
    if isinstance(spec, str):
        a, sg = _axis(spec)
        return _unit(a, sg)
    v = np.asarray(spec, float)
    if v.shape != (3,) or not np.linalg.norm(v) > 0:
        raise ValueError(f"split.normal is an axis like '+z', a vector or 'auto', got {spec!r}")
    return v / np.linalg.norm(v)


def _cut_plane(n_spec, at):
    if isinstance(n_spec, str):
        a, sg = _axis(n_spec)
        return _Cut.plane_axis(a, sg, at)
    return _Cut.plane(_vec_of(n_spec), at)


def _inside(ext, step=1.5):
    """Points inside the exterior on a grid (cached on it): how deep each
    half runs along a cut's normal."""
    got = getattr(ext, "_lp_inside", None)
    if got is not None:
        return got
    lo, hi = ext.bounds()
    st = max(step, float(np.max(hi - lo)) / 80.0)
    ax = [np.arange(lo[i] + 0.5 * st, hi[i], st) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    P = G[ext.sdf(G) < 0]
    try:
        ext._lp_inside = P
    except AttributeError:
        pass
    return P


def skin_cells(ext, t: float) -> tuple:
    """The exterior's skin, `t` thick, on a grid as coarse as it is thick: (middles (n, 3), the volume of skin in each cell, mm^3). A cell
    counts by how much of its depth the skin fills, so a flat wall comes out exact however it falls on the grid;
    counted in or out by its middle on a 2 mm grid it came to 1.2 to 1.5 times what it is, and every drop carried that
    (#234). Checked against 30,000 random points measured exactly: 1.01 of it on a pocket case, 1.04 on the sensor
    puck, 1.00 on a Raspberry Pi's case."""
    got = getattr(ext, "_lp_skin", {})
    if t in got:
        return got[t]
    lo, hi = (np.asarray(v, float) for v in ext.bounds())
    h = max(t, float(np.max(hi - lo)) / 120.0)
    ax = [np.arange(lo[i] - 0.5 * h, hi[i] + h, h) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    d = -np.asarray(ext.sdf(P), float)
    share = np.clip(0.5 + d / h, 0.0, 1.0) - np.clip(0.5 + (d - t) / h, 0.0, 1.0)
    on = share > 0
    out = (P[on], share[on] * h ** 3)
    try:
        ext._lp_skin = got | {t: out}
    except AttributeError:
        pass
    return out


def landed_share(study, mass: float) -> dict:
    """{case: what lands over what its loads count}, for the drops of an enclosure (a case's `falls`). Its loads are
    written before there is a shell, with the parts inside and the bare skin; ribs, mounts and a lip weigh as well, and the
    floor stops them too. A half that came out at `mass` (g) lands with the other as that one came out, or, before it is
    there, grown by the same share (`enclosure._drops_as_built` reads both once both are). Never under what the loads count."""
    rows = {c.name: c.falls for c in study.load_cases if getattr(c, "falls", None)}
    if not rows:
        return {}
    from .shapes import shape_from_spec

    raw = study.raw if isinstance(study.raw, dict) else {}
    skin = raw["skin"] if isinstance(raw.get("skin"), dict) else {"thickness": raw.get("skin")}
    half = study.design_space[0]
    ext = shape_from_spec(skin["of"], study.base_dir) if skin.get("of") else half
    P, v = skin_cells(ext, float(skin["thickness"]))
    mine = np.asarray(half.sdf(P)) <= np.maximum(np.asarray(ext.sdf(P)), 0.0) + 0.05
    grown = max(mass / max(float(v[mine].sum()) * study.material.density * 1e-3, 1e-9), 1.0)
    return {n: max(parts + (grown * shell if other is None else 1e-3 * mass + other), parts + shell) / (parts + shell)
            for n, (parts, shell, other) in rows.items()}


def as_landed(study, mesh):
    """The study with each drop as heavy as the shell that came out (`landed_share`), its loads up together so they stay in
    balance (the floor's push is then the finished product's; what came on is put in where the rest of what lands is, in the
    mounts as well as the skin). Every reader of a finished solid's strength comes through here (verify_part, crosscheck, fe_export)."""
    if not any(getattr(c, "falls", None) for c in study.load_cases):
        return study
    share = landed_share(study, abs(float(mesh.volume)) * study.material.density * 1e-3)
    import copy
    from dataclasses import replace

    out = copy.copy(study)
    out.load_cases = [replace(c, falls=None, loads=[replace(ld, force=f * ld.force, moment=f * ld.moment) for ld in c.loads])
                      if (f := share.get(c.name)) else c for c in study.load_cases]
    return out


def _depths(ext, cut):
    if cut.axis is not None and cut.planar:
        lo, hi = ext.bounds()
        a, sg = cut.axis
        lo_n, hi_n = (lo[a], hi[a]) if sg > 0 else (-hi[a], -lo[a])
        atn = sg * cut.at
        return atn - lo_n, hi_n - atn
    f = cut.phi(_inside(ext))
    return float(max(0.0, -f.min())), float(max(0.0, f.max()))


def _contours(ext, cut, level: float, step: float = 0.2) -> list[np.ndarray]:
    """Closed curves where the exterior's signed distance is `level` on the
    cut surface, as (n, 3) arrays."""
    from skimage import measure

    (u0, u1), (v0, v1), _ = cut.footprint(ext, pad=1.0)
    ub = np.arange(u0, u1 + step, step)
    uc = np.arange(v0, v1 + step, step)
    UU, VV = np.meshgrid(ub, uc, indexing="ij")
    G = cut.point(UU, VV)
    F = ext.sdf(G.reshape(-1, 3)).reshape(len(ub), len(uc))
    out = []
    for cnt in measure.find_contours(F, level):
        if len(cnt) < 8:
            continue
        out.append(cut.point(ub[0] + cnt[:, 0] * step, uc[0] + cnt[:, 1] * step))
    return out


def _length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def seam_length(ext, a, at=None) -> float:
    """mm of seam: the exterior's outline on the cut (an axis and a level,
    or a cut surface)."""
    cut = a if isinstance(a, _Cut) else _Cut.plane_axis(int(a), 1, float(at))
    return float(sum(_length(c) for c in _contours(ext, cut, 0.0)))


def _resample(p: np.ndarray, ds: float):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(s[-1] / ds), 8)
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    q = np.stack([np.interp(t, s, p[:, i]) for i in range(3)], axis=1)
    return q, t, float(s[-1])


def _grad(ext, p, h=0.1):
    g = np.zeros_like(p)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        g[:, i] = (ext.sdf(p + e) - ext.sdf(p - e)) / (2 * h)
    return g


def _half_skin(ext, skin: dict, cut, side, base_dir=None):
    """(half design space, the half's skin shape, the skin dict, the half
    region): the skin lines the whole exterior and stops at the cut."""
    from .shapes import Boolean, shape_from_spec
    from .spec import _skin

    region = shape_from_spec(cut.half_spec(ext, side))
    ds = Boolean("intersect", [ext, region])
    sk = dict(skin)
    sk.pop("of", None)
    _t, shape = _skin(sk, [ext], base_dir)
    shape = Boolean("intersect", [shape, region])
    return ds, shape, sk, region


def _samples(shape, step, cap=6000):
    from .handoff import _samples as hs
    return hs(shape, step=step, cap=cap)


# ---------------------------------------------------------------------------
# the cut


def _assign(comps, cut, given):
    """Which half holds each component: given, or where most of it is."""
    out = {}
    for c in comps:
        if c["id"] in given:
            out[c["id"]] = given[c["id"]]
            continue
        P = _samples(c["shape"], 0.6, 3000)
        up = float(np.mean(cut.phi(P) > 0))
        out[c["id"]] = "cover" if up > 0.5 else "base"
    for c in comps:      # a part installed on another goes with it
        p = c.get("installedOn")
        if p and p in out and c["id"] not in given:
            out[c["id"]] = out[p]
    return out


def _capture_prep(comps, ext, split, base_dir):
    """What does not change from cut to cut for each connector's socket
    (a keep-out with `connector`): its plug forces, its carrier board, and
    the room round it for a bearing face (capture.SocketRoom: inside the
    exterior, out of the plug's way and every other component)."""
    if split.get("capture") is False:
        return {}
    from .capture import SocketRoom, connector_frame, service_loads
    from .shapes import shape_from_spec, sweep
    byid = {c["id"]: c for c in comps}
    lo, hi = ext.bounds()
    reach = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
    out = {}
    for c in comps:
        cn = c.get("connector")
        if not cn:
            continue
        out_d, wide, thin = connector_frame(cn["out"], cn.get("wide"))
        loads = service_loads(cn.get("type", "usb-c"), out_d, wide, insert=cn.get("insert"),
                              withdraw=cn.get("withdraw"), side=cn.get("side"), abuse=bool(cn.get("abuse")))
        root = c
        while root.get("installedOn") in byid:
            root = byid[root["installedOn"]]
        carrier = byid.get(c.get("installedOn")) if c.get("installedOn") else None
        # the plug's way: given, or the socket's own outline swept out of
        # its mouth (no plug overmold is smaller than the socket it fits)
        plug = shape_from_spec(cn["plug"], base_dir) if cn.get("plug") else sweep(c["shape"], out_d, reach)
        others = [o["shape"] for o in comps if o["id"] != c["id"]]
        room = SocketRoom(c["shape"], loads, within=ext, avoid=[plug] + others,
                          carrier=carrier["shape"] if carrier is not None else None)
        slo, shi = c["shape"].bounds()
        out[c["id"]] = {"loads": loads, "room": room, "root": root["id"],
                        "carrier": carrier["id"] if carrier is not None else None, "connector": cn,
                        "plug": plug, "centre": 0.5 * (np.asarray(slo) + np.asarray(shi)),
                        "out": out_d, "wide": wide, "thin": thin}
    return out


def _split_joints(split) -> tuple[str, float]:
    """How the cover is held on the base against lifting off, and the play
    that leaves: screws pull it down with none; snaps hold with their
    clearance; nothing at all is 'none'."""
    c = float(split["clearance"]) if split.get("clearance") is not None else 0.2
    if split.get("screws"):
        return "screws", 0.0
    if split.get("snaps", {}) is not False:
        return "snaps", c
    return "none", c


def _ways_in(paths, comps, where) -> dict:
    """{part: its way in}. What is soldered or screwed to another part goes in with it: a watch's board goes into the front from the
    display's side, and its socket, swept the other way, took the front's faces beside it."""
    byid, out = {c["id"]: c for c in comps}, {}
    for c in comps:
        root, seen = c, set()
        while root["id"] not in paths and root.get("installedOn") in byid and where.get(root["installedOn"]) == where.get(c["id"]) and root["id"] not in seen:
            seen.add(root["id"])
            root = byid[root["installedOn"]]
        out[c["id"]] = (paths.get(root["id"]) or {}).get("insertFrom")
    return out


def _capture_for_cut(prep, cut, where, paths, split, joints=None) -> dict:
    """capture.plan for each connector's socket with this cut: the half it
    goes into holds it as its way in allows, the other half closes over it
    (held on by the joints, sideways by the lip with its play), and the
    board it stands on bears where it touches."""
    from .capture import leave_direction, plan
    if not prep:
        return {}
    joints, play = joints if joints is not None else _split_joints(split)
    cap = split.get("capture") if isinstance(split.get("capture"), dict) else {}
    out = {}
    for cid, P in prep.items():
        side = where.get(cid)
        path = (paths or {}).get(P["root"], {}).get("insertFrom")
        if side is None or path is None:
            continue
        v = leave_direction(path, at=P["centre"])
        other = "cover" if side == "base" else "base"
        n = cut.n

        def member(s_):
            return (lambda X: cut.phi(X) > 0) if s_ == "cover" else (lambda X: cut.phi(X) <= 0)

        parts = [{"id": side, "room": P["room"].areas(member(side))},
                 {"id": other, "after": True, "leave": n if side == "base" else -n, "joints": joints,
                  "clearance": play, "pressGap": play, "room": P["room"].areas(member(other))}]
        if P["carrier"] is not None and P["room"].touch is not None:
            parts.append({"id": P["carrier"], "carrier": True, "leave": v, "joints": "none",
                          "room": P["room"].touch})
        cn = P["connector"]
        pl = plan(P["loads"], v, parts, side, float(cn.get("maxShift", 0.1)), cn.get("retention"),
                  float(cap.get("pressPlay", 0.0)))
        out[cid] = pl
    return out


def _going_in(comps, ids, out, lo, hi, tol):
    """The order one half's components go in through its open face, when nobody gave one: the last to go in is one that lifts
    straight `out` past everything else still there, and so on down (assembly by taking apart). The listed order holds wherever
    it can; where every one left is under another, it is kept and the path search says what is in the way."""
    from .handoff import _Obstacles, _path_check

    byid = {c["id"]: c for c in comps}
    top = [i for i in ids if byid[i].get("installedOn") not in ids]

    def group(i):
        return [i] + [g for k in ids if byid[k].get("installedOn") == i for g in group(k)]

    P = {i: np.vstack([_samples(byid[g]["shape"], 0.8, 1500) for g in group(i)]) for i in top}
    over = {}

    def clear(i, j):
        """i lifts past j."""
        if (i, j) not in over:
            g = group(j)
            over[i, j] = _path_check(P[i], _Obstacles([byid[k]["shape"] for k in g], g), [(out, None)], lo, hi, tol, step=0.5)[0]
        return over[i, j]

    left, last = list(top), []
    while left:
        i = next((i for i in reversed(left) if all(clear(i, j) for j in left if j != i)), left[-1])
        left.remove(i)
        last.append(i)
    return last[::-1]


def _thin_strip(cut, curves, openings, need):
    """(opening id, mm, where) of the narrowest strip of wall the cut leaves
    beside an opening that it does not run through, where that is under
    `need`, the thinnest wall the process makes; None where there is none. A
    cut along the opening's own edge leaves no strip. Read along the cut's
    normal from the seam line on the outside, 0.05 mm at a time."""
    P, worst = np.vstack(curves), None
    for oid, shape in openings:
        d0 = shape.sdf(P)
        near = P[d0 < need]
        if not len(near) or (d0 <= 0.02).any():
            continue
        for s_ in np.arange(0.05, need - 0.02, 0.05):
            at = [near[k] for q in (near + s_ * cut.n, near - s_ * cut.n) for k in np.flatnonzero(shape.sdf(q) < 0)]
            if at:
                if worst is None or s_ < worst[1]:
                    worst = (oid, float(s_) - 0.025, at[len(at) // 2])
                break
    return worst


def _check_cut(ext, skin, t, comps, cut, given, tol, avoid, order, base_dir=None, max_slide=12.0,
               capture=None, split=None, openings=(), need=0.0):
    """Everything about one cut: seam, separation, assembly in each half."""
    from .handoff import _Obstacles, _path_check, assembly_paths

    n = cut.n
    lo, hi = ext.bounds()
    rec = {**cut.report(), "_cut": cut}
    curves = _contours(ext, cut, 0.0)
    rec["seam"] = round(float(sum(_length(c) for c in curves)), 1)
    if not curves:
        rec.update(ok=False, why="the cut misses the exterior")
        return rec
    if avoid:
        P = np.vstack(curves)
        hit = [i for i, s in enumerate(avoid) if (s.sdf(P) <= 0.3).any()]
        if hit:
            rec.update(ok=False, why=f"the seam crosses avoid[{hit}]")
            return rec
    for rid, P in (split or {}).get("_onePiece") or []:
        d = cut.phi(P)
        if d.min() < -0.05 and d.max() > 0.05:
            rec.update(ok=False, why=f"it cuts through {rid!r}, which has to move in one piece")
            return rec
    where = _assign(comps, cut, given)
    rec["componentsIn"] = where
    halves = {}
    for side in ("base", "cover"):
        halves[side] = _half_skin(ext, skin, cut, side, base_dir)
    # Two halves of one solid cut by a surface that is a height over the
    # plane across n always part along n; what can hook is a component. The
    # cover lifts off along +n with its components: they must not catch on
    # the base's components, and the cover's skin must not catch on a base
    # component standing up past the cut (a connector tucked under the
    # cover's wall).
    base_c = [c for c in comps if where[c["id"]] == "base"]
    cov_c = [c for c in comps if where[c["id"]] == "cover"]
    mov = [_samples(c["shape"], 0.5, 3000) for c in cov_c]
    tall = []
    for c in base_c:
        if (cut.phi(_samples(c["shape"], 0.8, 1500)) > 0).any():
            tall.append(c)
    if tall:
        sk_pts = _samples(halves["cover"][1], min(0.5, 0.6 * t), 20000)
        su, sv = cut.uv(sk_pts)
        keep = np.zeros(len(sk_pts), bool)
        for c in tall:
            cu, cv = cut.uv(_samples(c["shape"], 0.8, 1500))
            keep |= ((su > cu.min() - 1.0) & (su < cu.max() + 1.0) & (sv > cv.min() - 1.0) & (sv < cv.max() + 1.0))
        if keep.any():
            mov.append(sk_pts[keep])
    ok = True
    if mov and base_c:
        obs = _Obstacles([c["shape"] for c in base_c], [c["id"] for c in base_c])
        ok, pen, who, at_pt, dist = _path_check(np.vstack(mov), obs, [(n, None)], lo - 1, hi + 1, tol, step=0.5)
    rec["separates"] = bool(ok)
    if not ok:
        rec.update(ok=False, why=f"the cover catches on {who} lifting off along {cut.name()} "
                                 f"({pen:.2f} mm deep at {_r(at_pt, 2)}, after {dist:.1f} mm)")
        return rec
    rec["paths"] = {}
    for side in ("base", "cover"):
        mine = [c for c in comps if where[c["id"]] == side]
        if not mine:
            continue
        hint = cut.name(1 if side == "base" else -1)       # in through the cut
        cl = [{**c, "insertFrom": c.get("insertFrom") or hint} for c in mine]
        ids = [c["id"] for c in mine]
        if order is None:
            od = _going_in(mine, ids, n if side == "base" else -n, lo - 1, hi + 1, tol)
            # (one that goes in from the cover's front was checked against the bare skin: it goes first)
            od = [i for i in od if any(c["id"] == i and c.get("fixed") for c in mine)] + \
                 [i for i in od if not any(c["id"] == i and c.get("fixed") for c in mine)]
        else:
            od = [i for i in order if i in ids] + [i for i in ids if i not in order]
        rec.setdefault("order", {})[side] = od
        paths = assembly_paths(cl, od, [(f"{side} skin", halves[side][1])], (lo, hi), tol=tol,
                               max_slide=max_slide, hint_exit=max_slide < 12.0)
        for k, v in paths.items():
            rec["paths"][k] = {"half": side, "insertFrom": v.get("insertFrom"), "how": v.get("how"),
                               **({"blocked": v["blocked"]} if v.get("insertFrom") is None else {})}
    blocked = [k for k, v in rec["paths"].items() if v["insertFrom"] is None]
    if blocked:
        rec.update(ok=False, why=f"no way in for {blocked} with the other half off"
                   + (f" (in the search, a slide of up to {max_slide:g} mm, then out through the cut, is "
                      "tried; give the cut to check every path)" if max_slide < 12.0 else ""))
        return rec
    db, dc = _depths(ext, cut)
    rec["depth"] = {"base": round(db, 2), "cover": round(dc, 2)}
    if capture:
        cap = _capture_for_cut(capture, cut, where, rec["paths"], split or {})
        rec["capture"] = cap
        rec["captureOk"] = False if any(v["ok"] is False for v in cap.values()) else True
    strip = _thin_strip(cut, curves, openings, need)
    if strip:
        rec.update(ok=False, why=f"it leaves a {strip[1]:.1f} mm strip of wall between the seam and the opening "
                                 f"{strip[0]!r} at {_r(strip[2], 1)}, and the process makes no wall under {need:g} mm: "
                                 "run the cut along the opening's edge, or that far from it")
        return rec
    rec["ok"] = True
    return rec


def _search(ext, skin, t, comps, given, tol, avoid, order, normal=None, levels=None, min_depth=6.0,
            curved=True, pkind=None, hidden=None, avoid_specs=(), base_dir=None, max_checks=12, capture=None,
            split=None, openings=(), need=0.0):
    """Cuts across x, y and z at a spread of levels, and (curved) the
    non-flat ones parting.py proposes from the best of them: tilted planes,
    stepped lines, the silhouette and creases. Each is scored (`score`),
    the best are checked (_check_cut) until four pass, and the passing ones
    come back ranked; apply_split then places the joints on the best four
    and takes the one that holds best."""
    lo, hi = ext.bounds()
    if normal in (None, "auto"):
        dirs = [_unit(a, 1) for a in range(3)]
    else:
        dirs = [_vec_of(normal)]
    cands = []
    for d in dirs:
        base = _Cut.plane(d, 0.0)
        _, _, (w0, w1) = base.footprint(ext, 0.0)
        span = w1 - w0
        if levels is not None:
            lv = list(levels)
        else:
            m = min(min_depth, 0.3 * span)
            k = int(np.clip(round(span / 3.0), 5, 12))
            lv = [base.h0 + x for x in np.linspace(w0 + m, w1 - m, k)]
            if base.axis is not None:
                lv = [base.axis[1] * x for x in lv]          # levels are coordinates on an axis
        for at in lv:
            c = _cut_plane(base.name() if base.axis is not None else d, round(float(at), 3))
            cands.append(c)
    # a cut through each connector's socket along its plug axis (a
    # clamshell): the socket drops into one half, which can then stand
    # right behind and in front of it, and the other half closes on top
    # (capture.py). Always checked, whatever its score.
    clam = []
    if capture and (split or {}).get("capture", {}) is not False and \
            ((split or {}).get("capture") or {}).get("clamshell", True) is not False:
        for cid, P in capture.items():
            for sg in (1.0, -1.0):
                nv = sg * P["thin"]
                if normal not in (None, "auto") and abs(float(_vec_of(normal) @ nv)) < 0.95:
                    continue
                if normal not in (None, "auto"):
                    nv = _vec_of(normal)
                c = _Cut.plane(nv, float(nv @ P["centre"]))
                if any(np.allclose(c.n, x.n) and abs(c.h0 - x.h0) < 0.05 for x in clam):
                    continue
                c.clamshell = cid
                clam.append(c)
        cands += clam
    samples = {c["id"]: _samples(c["shape"], 0.8, 600) for c in comps}
    socket_axes = {cid: P["thin"] for cid, P in (capture or {}).items()}

    def score(cut):
        """mm, lower is better: the seam's length where it shows (a quarter
        of it where it runs in a crease or a `hidden` region), plus four
        times how far each component travels to go in (a battery dropped
        8 mm into a tray beats one slid 60 mm down a tube), plus 20 for each
        component standing across the cut, 10 per mm a half is too shallow
        for a joint, and for FDM half the seam that does not lie on one
        plane (the half cannot stand on its rim to print). A rule of thumb;
        give `at` to overrule it."""
        from .parting import HIDDEN_WEIGHT, rim_flat, seam_visibility
        curves = _contours(ext, cut, 0.0)
        seam = float(sum(_length(c) for c in curves))
        if not curves:
            return None
        where = _assign(comps, cut, given)
        travel, cross = 0.0, 0
        for c in comps:
            sd = cut.phi(samples[c["id"]])
            if c["id"] in socket_axes and cut.planar and abs(float(cut.n @ socket_axes[c["id"]])) > 0.95:
                # a socket cut along its plug axis is clamshelled, not
                # threaded in: capture decides whether that is good
                continue
            cross += int((sd > 0).any() and (sd < 0).any())
            travel += max(0.0, float(-sd.min())) if where[c["id"]] == "base" else max(0.0, float(sd.max()))
        depth = _depths(ext, cut)
        shallow = sum(max(0.0, min_depth - d) for d in depth)
        if cut.planar and cut.kind == "plane":
            seen, hid = seam, 0.0                # an axis plane: kept as before
            if hidden:
                seen, hid = seam_visibility(ext, curves, hidden, deg=1e9)
        else:
            seen, hid = seam_visibility(ext, curves, hidden)
        flat = 1.0 if cut.planar else rim_flat(curves, cut)
        fdm = 0.5 * seam * (1.0 - flat) if pkind == "fdm" else 0.0
        sc = seen + HIDDEN_WEIGHT * hid + 4.0 * travel + 20.0 * cross + 10.0 * shallow + fdm
        return {"score": round(sc, 1), "travel": round(travel, 1), "seam": round(seam, 1),
                "seamSeen": round(seen, 1), "seamHidden": round(hid, 1), "crossing": cross,
                "rimFlat": round(flat, 3)}

    scored = []
    for c in cands:
        s_ = score(c)
        if s_ is not None:
            scored.append((s_, c))
    if curved and levels is None:
        from .parting import propose
        # the two lift directions whose best flat cut scores best, and their
        # two best levels: the non-flat cuts start from there
        best_dir = {}
        for s_, c in scored:
            key = tuple(np.round(c.n, 6))
            best_dir.setdefault(key, []).append((s_["score"], c))
        ranked_dirs = sorted(best_dir.values(), key=lambda L: min(x[0] for x in L))[:2]
        for L in ranked_dirs:
            L.sort(key=lambda x: x[0])
            c0 = L[0][1]
            lv_n = []
            for _sc, c in L:
                if all(abs(c.h0 - x) > 1.0 for x in lv_n):
                    lv_n.append(c.h0)
                if len(lv_n) == 2:
                    break
            base = _Cut.plane(c0.n, 0.0)
            for c in propose(ext, base, lv_n, comps, samples, avoid_specs, min_depth=min_depth):
                s_ = score(c)
                if s_ is not None:
                    scored.append((s_, c))
    # level cuts first: a tilted plane is looked at where fewer than four of them work (_no_better_tilted)
    pre = sorted(((s_["score"], i, s_, c) for i, (s_, c) in enumerate(scored)), key=lambda x: (x[3].kind == "tilted", *x[:2]))
    rows, best, n_ok, n_checked = [], np.inf, 0, 0
    for sc_, _i, s_, c in pre:
        # the best four that work are all checked: apply_split places joints
        # on each and takes the one that holds best. A cut that fails costs
        # a full path search for the part with no way in, so at most
        # max_checks are checked once one works.
        if not getattr(c, "clamshell", None) and \
                (((sc_ >= best or c.kind == "tilted") and n_ok >= 4) or (n_ok >= 1 and n_checked >= max_checks)):
            rows.append({**c.report(), **s_, "ok": None,
                         "why": "not checked: level cuts work" if c.kind == "tilted" and n_ok >= 4
                         else "not checked: scores worse than a cut that works" if sc_ >= best and n_ok >= 4
                         else f"not checked: {max_checks} cuts checked already", "_cut": c})
            continue
        t_c = time.time()
        n_checked += 1
        r = _check_cut(ext, skin, t, comps, c, given, tol, avoid, order, base_dir, SEARCH_SLIDE, capture, split,
                       openings, need)
        if getattr(c, "clamshell", None):
            r["clamshell"] = c.clamshell
        if normal in (None, "auto") and r.get("ok"):
            # the half with the components is the base (the cover is the
            # lid that comes off): flip the normal if they sit in the other
            w = r.get("componentsIn") or {}
            if sum(v == "cover" for v in w.values()) > sum(v == "base" for v in w.values()):
                r2 = _check_cut(ext, skin, t, comps, c.flipped(), given, tol, avoid, order, base_dir, SEARCH_SLIDE,
                                capture, split, openings, need)
                if r2.get("ok"):
                    r = r2
        r.update({k: v for k, v in s_.items() if k != "seam"})
        r["seconds"] = round(time.time() - t_c, 1)
        if r.get("ok"):
            best = min(best, sc_)
            n_ok += 1
        rows.append(r)
    ok = [r for r in rows if r.get("ok")]
    if not ok:
        return None, rows
    _no_better_tilted(ok)
    # a cut that leaves a plug force on a socket's solder joints ranks
    # behind every cut that does not, whatever its seam
    ok.sort(key=_rank)
    return ok[0], rows


def _rank(r):
    return r.get("captureOk") is False, r["score"], r.get("kind") == "tilted"


def _no_better_tilted(ok) -> None:
    """A tilted plane is not taken for a shorter seam, or a shorter way in, than the best level cut that works as well: 15 degrees over, a cut runs
    out through a flat tray's floor, and the 149 mm line across it \"beat\" the 200 mm one round its walls. It scores as that level cut does, and
    wins where no level one works, or by what it holds: a plug's force kept off the solder, its joints (apply_split's `held`)."""
    for bad in (False, True):
        level = [r["score"] for r in ok if r.get("kind") == "plane" and (r.get("captureOk") is False) == bad]
        for r in ok:
            if level and r.get("kind") == "tilted" and (r.get("captureOk") is False) == bad and r["score"] < min(level):
                r.update(score=min(level), levelOff=round(min(level) - r["score"], 1))


# ---------------------------------------------------------------------------
# joints


def _site_frames(ext, cut, t):
    """Points on the inner wall at the cut (o), inward (u) and along the
    wall (w), every 0.5 mm along the longest inner outline; arc length s and
    the outline's length."""
    curves = _contours(ext, cut, -t, step=0.15)
    if not curves:
        raise ValueError("the skin fills the cut: nothing inside the wall at this level")
    c = max(curves, key=_length)
    o, s, total = _resample(c, 0.5)
    n = cut.n
    g = _grad(ext, o)
    g -= np.outer(g @ n, n)
    u = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    w = np.cross(n, u)
    return o, u, w, s, total


class _Frame:
    """World points from local (U inward, W along the wall, S down into the
    base) at a site."""

    def __init__(self, o, u, w, n):
        self.o, self.u, self.w, self.n = o, u, w, n

    def p(self, U, W, S):
        return self.o + np.multiply.outer(U, self.u) + np.multiply.outer(W, self.w) - np.multiply.outer(S, self.n)

    def box(self, U, W, S) -> dict:
        (u0, u1), (w0, w1), (s0, s1) = U, W, S
        c = self.p(0.5 * (u0 + u1), 0.5 * (w0 + w1), 0.5 * (s0 + s1))
        return {"type": "box", "center": _r(c), "size": _r([u1 - u0, w1 - w0, s1 - s0]),
                "axes": [_r(self.u, 6), _r(self.w, 6)]}

    def box_points(self, U, W, S, k=4):
        g = np.stack(np.meshgrid(np.linspace(*U, k), np.linspace(*W, k), np.linspace(*S, k), indexing="ij"),
                     -1).reshape(-1, 3)
        return self.p(g[:, 0], g[:, 1], g[:, 2])


def _comp_clear(comps, pts, margin) -> bool:
    for c in comps:
        if (c["shape"].sdf(pts) < margin).any():
            return False
    return True


def _snap_geometry(S: dict, wall: dict | None = None):
    """The hook, ledge and rooms of one snap in local coordinates. `wall`:
    where the inner wall is (U) over each part's depth, when it curves in
    below the cut: the hook moves in by `shift` and the ledge and root
    reach out to the wall. A `returnAngle` under 90 slopes the barb's back and the ledge's face under it alike, so they bear flat
    on each other and the play between them stays."""
    t, b, y, c, L = S["thickness"], S["width"], S["undercut"], S["clearance"], S["length"]
    back = _lets_go(S)
    w = wall or {}
    sh = float(w.get("shift", 0.0))
    a = math.radians(S["leadAngle"])
    hb = y / math.tan(a) + 0.4 + back * y  # barb: lead-in, then a 0.4 mm land, then its back where that slopes
    hl = S["ledge"]
    root = S["root"]
    m = S["room"]
    an = S["anchor"]
    reach = y + c + t + y + m + sh         # as deep inward as the beam bent in, plus room
    side = (-b / 2 - c - S.get("mouth", 0.0), b / 2 + c + S.get("mouth", 0.0))       # one width all the way down, out to where the lip ends
    g = {"hb": hb, "shift": sh,
         "root": ((w.get("root", 0.0) - an, y + c + t + sh), (-b / 2, b / 2), (-root, 0.0)),
         # into the root and the barb a little: solids that only touch stay
         # two pieces in a mesh boolean
         "beam": ((y + c + sh, y + c + t + sh), (-b / 2, b / 2), (-0.5 * root, L + 0.3)),
         "barb": ((c + sh, y + c + t + sh), (-b / 2, b / 2), (L, L + hb)),
         "ledge": ((w.get("ledge", 0.0) - an, y + sh), side,
                   (L - hl - S["play"], L - S["play"] + back * (y + c + sh - min(w.get("ledge", 0.0), y + sh)))),
         # the other half keeps clear: above the ledge, beside it (where the
         # barb passes, bent in), and the barb's landing under it
         "roomAbove": ((w.get("above", 0.0) + 0.05, reach), side, (-0.2, L - hl - S["play"])),
         "roomBeside": ((y + sh, reach), side, (L - hl - S["play"], L)),
         "roomBelow": ((w.get("below", 0.0) + 0.05, reach), side, (L - S["play"], L + hb + m))}
    # the lead-in: a plane through the barb's tip corner and the land
    A = np.array([y + c + sh, L + hb])
    B = np.array([c + sh, L + hb - y / math.tan(a)])
    T = (B - A) / np.linalg.norm(B - A)
    N = np.array([T[1], -T[0]])            # (U, S), pointing at the wall and down: off the barb
    g["lead"] = (A, N)
    if back:
        N = np.array([-back, -1.0]) / math.hypot(back, 1.0)        # off the barb's back: at the wall and up
        g["back"] = (np.array([y + c + sh, L]), N)
        g["under"] = (np.array([y + c + sh, L - S["play"]]), -N)
    return g


def _lets_go(S: dict) -> float:
    """What a hook's back rises for each mm across it, 0 where it is square (holds until something breaks)."""
    a = float(S.get("returnAngle", 90.0))
    return 0.0 if a >= 89.0 else 1.0 / math.tan(math.radians(a))


def _seam_load(mounting, where, ext, t, study, C) -> dict | None:
    """What pulls the halves apart in a drop. The floor stops one half and
    the other is thrown off it on the rebound; it can be thrown no harder
    than it was stopped (a rebound that loses nothing), so the joints carry
    at most the lighter half, its shell and what sits in it, at the drop's
    G. None without the parts' masses."""
    if not mounting:
        return None
    from .materials import material_from_spec
    g = [_load_force(r) / (9.81 * float(r["mass"])) for lc in study.get("loadCases") or []
         for r in lc.get("loads") or [] if r.get("mass") and str(r.get("region", "")).startswith("mount-")]
    if not g:
        return None
    G = float(max(np.abs(v).max() for v in g))
    mat = study.get("material", "pa12")
    rho = float(getattr(material_from_spec(mat[0] if isinstance(mat, list) else mat), "density", 1.0) or 1.0)
    # each half's share of the skin. (Its surface times the thickness counted the parting face as wall: a dev board
    # case's cover at 6.7 g, where its skin weighs 4.1 and its maker's lid 3.8, #207)
    P, v = skin_cells(ext, t)
    up = C.phi(P) > 0
    wall = {sd: float(v[on].sum()) * _KG_MM3(rho) for sd, on in (("base", ~up), ("cover", up))}
    parts = {sd: sum(it["mass"] for it in mounting["items"] if where.get(it["id"], "base") == sd) for sd in wall}
    sd = min(wall, key=lambda q: wall[q] + parts[q])
    M = wall[sd] + parts[sd]
    mine = up if sd == "cover" else ~up
    com = wall[sd] * (v[mine] @ P[mine]) / max(v[mine].sum(), 1e-12) + sum(
        (it["mass"] * np.asarray(it["com"], float) for it in mounting["items"] if where.get(it["id"], "base") == sd), np.zeros(3))
    pull = float(mounting.get("pull") or 0.0)
    if pull > M * 9.81 * G:                      # held by one half, its plug pulled out of the other (useloads.py)
        return {"force": round(pull, 1), "half": sd, "at": _r(com / M, 2), "kg": round(M, 4), "g": round(G, 1), "parts": round(parts[sd], 5),
                "basis": f"held by the {sd} while {pull:.1f} N pulls on the other half"}
    return {"force": round(M * 9.81 * G, 1), "half": sd, "at": _r(com / M, 2), "kg": round(M, 4), "g": round(G, 1), "parts": round(parts[sd], 5),
            "basis": f"the {sd} ({1000 * wall[sd]:.0f} g of shell, {1000 * parts[sd]:.0f} g of parts) at {G:.0f} G, a rebound "
                     "that loses nothing"}


def _KG_MM3(rho: float) -> float:
    """A density in kg/m^3 or g/cm^3 as kg/mm^3."""
    return rho * (1e-9 if rho > 50 else 1e-6)


def _seam_row(seam, pts, holds, n, rim, study) -> dict:
    """The joints against what pulls the halves apart at its centre of mass:
    joints pull, the rim pushes, nothing else holds (mounts.reactions). One
    joint, or joints at one end, leave a half that opens like a lid."""
    from .mounts import reactions
    goal = float((study.get("goal") or {}).get("safetyFactor") or 2.0)
    out = {"force": seam["force"], "at": seam.get("at"), "basis": seam["basis"], "joints": len(pts), "target": goal,
           **{k: seam[k] for k in ("half", "g", "parts") if "parts" in seam}}
    if not pts:
        return {**out, "ok": False, "safetyFactor": 0.0, "why": "nothing holds the halves together: allow screws "
                                                                "(split.screws.from), or a cut where the wall runs deeper"}
    n = np.asarray(n, float)
    rim = np.asarray(rim, float)[:: max(1, len(rim) // 40)]
    cs = [{"p": p, "d": n} for p in pts] + [{"p": p, "d": -n} for p in rim]
    r = reactions(cs, seam["force"] * n, seam["at"])
    f = r["f"][:len(pts)]
    if r["left"] > 0.05:
        return {**out, "ok": False, "safetyFactor": 0.0, "why": f"{len(pts)} joint(s) at one end: the other end opens like "
                "a lid. Allow screws (split.screws.from), or a cut where the wall runs deeper"}
    sf = float(min(h / max(x, 1e-6) for h, x in zip(holds, f)))
    out.update({"most": round(float(f.max()), 1), "safetyFactor": round(min(sf, 999.0), 2), "ok": bool(sf >= goal)})
    if not out["ok"]:
        out["why"] = (f"a drop throws the halves apart with {seam['force']:.0f} N, {f.max():.0f} N on one joint that breaks at "
                      f"{holds[int(np.argmax(f))]:.0f} N (safety {sf:.2f}, {goal:g} asked): wider snaps (split.snaps.width), "
                      "or screws")
    return out


def _thread_holds(sc, tl, nominal, study, pkind) -> dict:
    """What a screw's thread, or its insert, holds in the plastic: the
    insert's rating when given, else the plastic sheared on the thread's
    pitch cylinder, pi D L x strength / sqrt 3 (Malloy, Plastic Part Design
    for Injection Molding, 1994, ch. 6)."""
    from .joints import _material, _strengths
    mat = study.get("material", "pa12")
    st = _strengths(_material(mat[0] if isinstance(mat, list) else mat), pkind)
    d = float(sc.get("insert") or 0.9 * nominal)
    return {"strength": math.pi * d * tl * min(st["inPlane"], st["across"]) / math.sqrt(3.0)}


def _snap_holds(S: dict, g0: dict, study: dict, pkind, across: bool = False) -> dict:
    """What one hook holds before it breaks, pulled along the beam by its
    barb: the beam in tension with the pull's lever (from the middle of the
    catch to the beam's middle), and the barb sheared off its root. `across`:
    the beam stands along the build direction, so that pull opens its layers.
    Less the finished part's stress allowance, which its check takes too. A hook whose back slopes holds no more than what slides it off:
    `slides`, at the least its plastic rubs and the least it catches."""
    from .joints import _material, _strengths
    from .verify import STRESS_ALLOWANCE
    mat = study.get("material", "pa12")
    st = _strengths(_material(mat[0] if isinstance(mat, list) else mat), pkind)
    tb, b = S["thickness"], S["width"]
    arm = 0.5 * (S["undercut"] - S["clearance"]) + S["clearance"] + 0.5 * tb
    pull = st["across" if across else "inPlane"] / STRESS_ALLOWANCE / (1.0 / (b * tb) + 6.0 * arm / (b * tb ** 2))
    shear = st["inPlane"] / STRESS_ALLOWANCE / math.sqrt(3.0) * b * g0["hb"] / 1.5
    goal = float((study.get("goal") or {}).get("safetyFactor") or 2.0)
    by, F = min((("the beam bent by the catch", pull), ("the barb's root in shear", shear)), key=lambda q: q[1])
    out = {"breaks": F, "breaksBy": by}
    if _lets_go(S):
        out["slides"] = _slides_off(S, S["least"], mat)[0]
        if out["slides"] is not None and out["slides"] < F:
            by, F = "its sloped back sliding off the ledge", out["slides"]
    return {**out, "strength": F, "by": by, "each": F / goal, "target": goal}


def _cell_inside(mounting) -> bool:
    """Whether a battery is shut in between the halves."""
    from .mounts import CELLS
    return any(it.get("kind") in CELLS and not it.get("external") for k in ("items", "others") for it in (mounting or {}).get(k) or [])


def _slides_off(S: dict, catch: float, mat) -> tuple:
    """(N at the least, N at the most its plastic rubs on itself) along the beam to slide a hook with a sloped back off its ledge, bent
    by `catch` mm: the handbook's W = P (mu + tan a) / (1 - mu tan a). None: friction locks it."""
    from .closing import ANY, rubbing
    d = {"material": mat[0] if isinstance(mat, list) else mat}
    mus = (rubbing(d, d) or ANY)[:2]
    got = [snap_cantilever(S["length"], S["thickness"], S["width"], catch, S["E"], return_deg=S["returnAngle"], mu=m)["pull"] for m in mus]
    return tuple(None if q is None else q * S.get("pushFactor", 1.0) for q in got)


def _wall_profile(ext, f, t, S_levels, reach=4.0, step=0.05):
    """U of the inner wall (sdf = -t) at each depth S, from the frame's
    origin along u: > 0 where the wall has curved in."""
    U = np.arange(-reach, reach + step, step)
    S_levels = np.asarray(S_levels, float)
    UU, SS = np.meshgrid(U, S_levels)
    d = ext.sdf(f.p(UU.ravel(), np.zeros(UU.size), SS.ravel())).reshape(UU.shape)
    inside = d < -t
    first = np.argmax(inside, axis=1)
    return np.where(inside.any(axis=1), U[first], np.inf)


def _foot(f: _Frame, root, ext, t, clear) -> list:
    """A foot as wide as the hook over its root, sloping at 45 degrees from
    the beam's inner face to the middle of the skin, which it follows where
    the wall curves in: the root's flat top alone left the arm's join to
    whatever ribs grew beside it (a puck's six arms ended in splinters).
    Lower where a part is in its way (`clear`: points -> bool)."""
    (_u0, u1), ws, (s0, _s1) = root
    up = np.arange(0.0, 12.0, 0.2)
    mids = [_wall_profile(ext, _Frame(f.p(0.0, w, 0.0), f.u, f.w, f.n), 0.5 * t, s0 - up) for w in ws]
    for most in np.arange(u1 + t, 0.4, -0.4):
        pts = []
        for w, mid in zip(ws, mids):
            on = (up <= most) & (mid <= u1 - up)             # under the slope, on the skin
            if not on[0]:
                return []
            k = int(np.argmin(on)) if not on.all() else len(up)
            pts += [f.p(np.append(mid[:k], [mid[0], u1, u1, max(u1 - up[k - 1], mid[k - 1])]), w,
                        np.append(s0 - up[:k], [s0 + 0.1, s0 + 0.1, s0, s0 - up[k - 1]]))]    # (0.1 mm into the root: touching stays two)
        pts = np.vstack(pts)
        if clear is None or clear(pts):
            return [{"type": "hull", "points": [_r(q, 4) for q in pts]}]
    return []


def _snap_shapes(f: _Frame, S: dict, wall: dict | None = None, ext=None, t: float = 0.0, clear=None) -> dict:
    """The hook, the ledge and the room of one snap as study shapes. Over
    its root the hook has a foot (`_foot`). The room and the ledge in it are one
    width, out to the lip's own end: a room narrower than the gap in the lip
    left chips of the lip's fillet at its corners."""
    g = _snap_geometry(S, wall)

    def behind(A, N):
        """All that lies behind the plane through A, its normal N."""
        nw, big = N[0] * f.u - N[1] * f.n, 40.0                     # (U, S) -> world (S runs along -n)
        return {"type": "box", "center": _r(f.p(A[0], 0.0, A[1]) - 0.5 * big * nw), "size": [big, big, big], "axes": [_r(nw, 6), _r(f.w, 6)]}
    barb = {"type": "intersect", "shapes": [f.box(*g["barb"]), behind(*g["lead"])] + ([behind(*g["back"])] if "back" in g else [])}
    hook = {"type": "union", "shapes": [f.box(*g["root"]), f.box(*g["beam"]), barb]}
    if S.get("round"):
        # a fillet where its stretched face meets the rim
        r, (u, _), (w0, w1) = S["round"], g["beam"][0], g["beam"][1]
        hook["shapes"].append({"type": "subtract", "shapes": [
            f.box((u - r, u + 0.05), (w0, w1), (-0.05, r)),
            {"type": "cylinder", "p0": _r(f.p(u - r, w0 - 1.0, r)), "p1": _r(f.p(u - r, w1 + 1.0, r)), "r": round(r, 4)}]})
    if ext is not None:
        hook["shapes"] += _foot(f, g["root"], ext, t, clear)
    rooms = {"type": "union", "shapes": [f.box(*g[k]) for k in ("roomAbove", "roomBeside", "roomBelow")]}
    ledge = f.box(*g["ledge"])
    if "under" in g:
        ledge = {"type": "intersect", "shapes": [ledge, behind(*g["under"])]}
        rooms = {"type": "subtract", "shapes": [rooms, ledge]}
    return {"hook": hook, "ledge": ledge, "room": rooms, "geom": g}


def _spread(feasible: np.ndarray, s: np.ndarray, total: float, k: int, taken: list, keep: float):
    """k sites spread evenly round the outline among the feasible ones, at
    least `keep` mm (arc) from the sites in `taken`. Returns indices."""
    if k <= 0:
        return []
    ok = feasible.copy()
    for j in taken:
        d = np.abs(s - s[j])
        d = np.minimum(d, total - d)
        ok &= d >= keep
    idx = np.flatnonzero(ok)
    if len(idx) < k:
        return None
    best, best_cost = None, np.inf
    for off in np.arange(0.0, total / k, 1.0):
        pick, cost = [], 0.0
        for i in range(k):
            target = (off + i * total / k) % total
            d = np.abs(s[idx] - target)
            d = np.minimum(d, total - d)
            j = int(np.argmin(d))
            if d[j] > 0.3 * total / k or idx[j] in pick:
                pick = None
                break
            pick.append(int(idx[j]))
            cost += float(d[j])
        if pick is not None and cost < best_cost:
            best, best_cost = pick, cost
    return best


def _ray_exit(ext, p, d, reach, step=0.1):
    """mm from p (inside) along d to where the exterior ends."""
    ts = np.arange(0.0, reach, step)
    v = ext.sdf(p[None, :] + ts[:, None] * d[None, :])
    out = np.flatnonzero(v > 0)
    return float(ts[out[0]]) if len(out) else None


class _Bare:
    """The exterior as the lip and its snaps meet it where the beads inside its openings come off (skin.openings[].rim): inside,
    the distance to its outer faces alone. Drawn against the bead round a dev board's pin slots, 0.16 mm of it in the way, its
    four straps came out 0.23 mm thick of the 0.8 they were sized at."""

    def __init__(self, ext, skin, base_dir):
        from .placement import _Rim
        from .shapes import shape_from_spec
        cuts = [shape_from_spec(q["shape"], base_dir) for q in skin.get("openings") or [] if not q.get("rim")]
        self.ext, self.rim = ext, _Rim(ext, float(skin["thickness"]), {i: {"shape": q, "region": q} for i, q in enumerate(cuts)})

    def __getattr__(self, k):
        return getattr(self.ext, k)

    def _off(self, p, d):
        i = np.flatnonzero(d < 0)
        if len(i) and self.rim.mesh is not None:
            d[i] = np.minimum(d[i], -self.rim.walls(np.asarray(p, float).reshape(-1, 3)[i]))
        return d

    def sdf(self, p):
        return self._off(p, np.array(self.ext.sdf(p), float))

    def exact_sdf(self, p, **kw):
        return self._off(p, np.array(self.ext.exact_sdf(p, **kw), float))


def _seam_film(ext, cut, t, least, side, step=0.1):
    """What one half's skin would be over the other half's wall: a sheet thinner than `least` on the cut, its far side inside,
    as a closed mesh to cut away, or None. Where a groove in the outside runs just past the cut, the wall round it stands
    a little proud of the cut: a watch's front had two flaps 38 x 2.7 mm and 0.3 thick of the back's strap channel.
    side: "base" or "cover". The thin edge of a wall that leans is narrower than `least` and stays."""
    import manifold3d as m3d
    from scipy.ndimage import binary_dilation, distance_transform_edt
    from skimage import measure

    from .shapes import trimesh_from_manifold
    if not cut.planar:
        return None
    (u0, u1), (v0, v1), _ = cut.footprint(ext, pad=4 * step)
    U, V = np.arange(u0, u1 + step, step), np.arange(v0, v1 + step, step)
    uu, vv = (q.ravel() for q in np.meshgrid(U, V, indexing="ij"))
    way = 1.0 if side == "base" else -1.0
    d = ext.sdf(cut.point(uu, vv, np.full(len(uu), 0.02 * way)))
    wall, film, high = (d < 0) & (d > -t), np.zeros(len(uu), bool), np.zeros(len(uu))
    on = np.flatnonzero(wall)
    for S in np.arange(0.05, least, 0.05):
        q = ext.sdf(cut.point(uu[on], vv[on], np.full(len(on), S * way)))
        film[on[q <= -t]], high[on[q <= -t]] = True, S   # into the hollow
        on = on[(q > -t) & (q < 0)]                      # (and what comes out at the outside is the product's own edge)
    film, wall = film.reshape(len(U), len(V)), wall.reshape(len(U), len(V))
    deep = distance_transform_edt(film) * step > 0.5 * least
    if not deep.any():
        return None
    film &= distance_transform_edt(~deep) * step < 0.5 * least + step
    top = float(high.reshape(film.shape)[deep].max()) + 0.1     # (no higher: a stop may stand there)
    # out over the hollow beside it, so that its own edge leaves nothing; not into the wall that stays
    film = binary_dilation(film, iterations=3) & ~(wall & ~film)
    off = (distance_transform_edt(~film) - distance_transform_edt(film)) * step
    rings = [np.asarray(measure.approximate_polygon(q, 1.0))[:-1] * step + [u0, v0] for q in measure.find_contours(off, 0.0)]
    plan = m3d.CrossSection([q for q in rings if len(q) > 2], m3d.FillRule.EvenOdd)
    if plan.is_empty():
        return None
    at = cut.point(0.0, 0.0)                             # (from under the cut, where there is nothing of this half)
    frame = np.column_stack([cut.point(1.0, 0.0) - at, cut.point(0.0, 1.0) - at, cut.point(0.0, 0.0, way) - at, at])
    m = plan.extrude(top + 0.1).translate((0.0, 0.0, -0.1)).transform(frame)
    return trimesh_from_manifold(m)


def _across(ext, cut, t, c, h, U, V):
    """mm across the cut from the lip's outer face at each (U, V), inside
    negative: the narrowest outline the cover's wall has over the height h,
    less the clearance."""
    from scipy.spatial import cKDTree
    from skimage import measure

    step = float(U[1] - U[0])
    uu, vv = np.meshgrid(U, V, indexing="ij")

    def in_plane(F):
        """mm from F's zero line in the plane of the cut, inside negative; None where F has none."""
        rings = measure.find_contours(F, 0.0) if F.min() < 0 < F.max() else []
        if not rings:
            return None
        dense = []
        for q_ in rings:
            a_, b_ = q_[:-1], q_[1:]
            dense += [a_ + k_ * (b_ - a_) for k_ in (0.0, 0.25, 0.5, 0.75)]
        away = cKDTree(np.vstack(dense) * step).query(np.column_stack([uu.ravel() - U[0], vv.ravel() - V[0]]))[0]
        return np.where(F.ravel() < 0, -away, away).reshape(uu.shape)

    D = None
    for q_ in np.linspace(-h, 0.0, 6):
        F = ext.sdf(cut.point(uu, vv, np.full(uu.shape, q_)).reshape(-1, 3)).reshape(uu.shape)
        if F.min() < 0 <= F.min() + t + c:
            # under a flat lid or over a floor the nearest skin is that face, all over: the wall is what is asked for
            F = in_plane(F)
        if F is not None:
            D = F + t + c if D is None else np.maximum(D, F + t + c)
    return None if D is None else in_plane(D)


WALL_FACE = 0.02      # mm a room stops short of the wall it lies against: a meshed inner face is that true (skinribs.solid)


def _side_room(item, ext, t, n, holes, build) -> list:
    """How far a held part (an item of the mounting) may stand to each side of its place, as vectors across `n`: half the
    play its seat takes at the worst sizes (interiorfits.seat_play), and what the wall behind it leaves too little for. []
    where the material has no published accuracy."""
    import trimesh
    out, step = [], 0.05
    mesh = trimesh.util.concatenate([trimesh.Trimesh(m.vertices, m.faces, process=False) for m in item["meshes"]])
    for k, row in enumerate(item.get("fit") or []):
        if row.get("worst") is None or abs(float(n[k])) > 0.7:
            continue
        play = row["play"] - row["growth"] + joint_tolerance(holes, build, np.array([0.0, 0.0, 1.0]), float(np.ptp(mesh.vertices[:, k])))["bias"]
        for sg in (-1.0, 1.0):
            d, behind = sg * np.eye(3)[k], 0.5 * play
            f = np.flatnonzero(mesh.face_normals @ -d > 0.7)
            if len(f):
                P, _ = trimesh.sample.sample_surface(mesh.submesh([f], append=True), 600, seed=0)
                P = np.asarray(P)[ext.sdf(np.asarray(P)) < -t]             # (a socket in its opening has no wall behind it)
                for r in np.arange(step, behind, step):
                    if len(P) and (ext.sdf(P - r * d) > -t).any():
                        behind = r - step
                        break
            out.append((play - behind) * d)
    return out


def _lip_grid(ext, cut, t, c, h, step=0.15) -> tuple:
    """(U, V, `_across` over them): the grid a lip `h` tall is drawn on. Most of the lip's time: one serves the lip, its room and what is read of it."""
    (u0, u1), (v0, v1), _ = cut.footprint(ext, pad=2 * step)
    U, V = np.arange(u0, u1 + step, step), np.arange(v0, v1 + step, step)
    return U, V, _across(ext, cut, t, c, h, U, V)


def _lip_mesh(ext, cut, t, c, w, h, root, gaps: list, room: bool, step=0.15, tall: float = 0.0,
              bodies=(), least: float | None = None, grid: tuple | None = None, roof: float | None = None):
    """The lip (room=False: base preserve) or the room the cover keeps
    clear round it (room=True), as a closed mesh: a wall `w` thick that
    stands straight up along the lift just inside the cover's inner wall,
    marching cubes on a fine grid in the cut's own (u, v, S) coordinates (S
    down from the cut surface along -n), the gaps (local boxes) cut out.

    Its thickness is measured across the cut, from the narrowest outline
    the cover has over the lip's height. Measured from the nearest face
    instead, as it once was, it followed a flat back lying just beyond the
    cut and became a 5 mm shelf (a 12.5 mm thick watch, #174).

    roof: mm it keeps from the cover otherwise, where its gap to the wall is wider than it needs over its top (a ring's).
    bodies: (shape, whether it goes in past the lip, how far it may stand to
    each side: `_side_room`) of each part. Where one leaves less than `least`
    of the thickness there is no lip: a cell's way in had shaved a puck's to
    0.3 mm along one side, and a Raspberry Pi's board went in flush along
    one, with no play at all."""
    from scipy.ndimage import distance_transform_edt

    from .shapes import shape_from_spec

    # the wall's distance off its faces: counted in cells it was 0.06 mm off, up to 0.1, of the 0.25 the lip has to the
    # cover, and round a corner the lip came out faceted
    from .capture import _exact
    _exact(ext, t + c + w + 3 * step)
    s0, s1 = (-(h + c), 0.05) if room else (-h, root)      # S: down into the base (S < 0 is the cover side)
    pad = 2 * step
    over = step if cut.planar else 0.0
    U, V, across = grid or _lip_grid(ext, cut, t, c, max(h, tall), step)
    # two rows at the cut itself, where the lip widens into the base's wall: traced between rows a cell apart its foot sloped out
    # over the gap (a pendant's halves had 0.11 mm of room of the 0.6 drawn), and begun a row down it left a groove in the wall's top
    Sx = np.r_[np.arange(s0 - pad, -0.25 * step, step), 0.0, np.arange(NEXT, s1 + pad + step, step)]
    dims = (len(U), len(V), len(Sx))
    F = np.empty(dims)
    gap_shapes = [shape_from_spec(g) for g in gaps]
    if across is None:
        return None
    thin = np.zeros(across.shape, bool)
    band = np.argwhere((across < 0) & (across > -(least or w)))
    P = cut.point(U[band[:, 0]], V[band[:, 1]], np.zeros(len(band)))
    for sh, goes_in, *aside in bodies:
        corners = np.array(np.meshgrid(*zip(*sh.bounds()))).reshape(3, -1).T
        deep = float(np.max((P[:1] - corners) @ np.asarray(cut.n, float))) + 1.0 if goes_in and len(P) else root
        for S in np.arange(-h, max(deep, root), 0.3):
            q = cut.point(U[band[:, 0]], V[band[:, 1]], np.full(len(band), S))
            for by in [np.zeros(3), *(aside[0] if aside else ())]:
                thin[tuple(band[sh.sdf(q - by) < 0].T)] = True
    off = distance_transform_edt(~thin) * step if thin.any() else np.full(across.shape, 1e3)
    rows = max(1, 2_000_000 // (len(V) * len(Sx)))
    for i0 in range(0, len(U), rows):
        uu, vv, ss = np.meshgrid(U[i0:i0 + rows], V, Sx, indexing="ij")
        q = cut.point(uu, vv, ss).reshape(-1, 3)
        S = ss.ravel()
        d = ext.sdf(q)
        e = np.repeat(across[i0:i0 + rows].ravel(), len(Sx))
        if room:
            # (up to the wall and not into it, less what a meshed wall is off by: 0.05 mm in, the wall's own face
            # counted as material in the room, 0.01 mm over 100 mm^2 of it, and failed a tray, #179)
            f = np.maximum(d + t + WALL_FACE, -(e + w + c))
        else:
            # below the cut the lip runs into the base's skin, so it is one
            # piece with it
            f = np.maximum(np.where(S > 0, d + (t - 0.3), np.maximum(e, d + t + (c if roof is None else roof))), -(e + w))
        # its two ends a cell long, and cut flat below: traced on the grid their edges came out ragged, 0.1 mm in and out
        # (a curved cut's ends follow it, and stay traced)
        f = np.maximum(f, np.maximum(s0 - over - S, S - s1 - over))
        f = np.maximum(f, w + (0.0 if room else c) - np.repeat(off[i0:i0 + rows].ravel(), len(Sx)))
        near = np.flatnonzero(f < 2 * step)     # the lip and what is by it: a gap only ever takes away
        qn = q[near]
        for gs in gap_shapes:
            glo_, ghi_ = gs.bounds()
            m_ = np.all((qn >= glo_ - 2 * step) & (qn <= ghi_ + 2 * step), axis=1)
            if m_.any():
                f[near[m_]] = np.maximum(f[near[m_]], -gs.sdf(qn[m_]))
        F[i0:i0 + rows] = f.reshape(uu.shape)
    from scipy.ndimage import grey_dilation, grey_erosion, label
    if thin.any() and not room:
        # nor is what a part's corner leaves beside its clearance: 1.3 mm of lip 0.6 thick at the end of a Raspberry Pi case's
        # (the opening of its plan by a disc nearly as wide as the lip is thick; what that rounds off a corner stays)
        rad = 0.5 * (least or w) - 0.5 * step
        k_ = np.arange(-int(rad / step), int(rad / step) + 1)
        disc = np.hypot(*np.meshgrid(k_, k_)) * step <= rad + 1e-9
        plan = F[:, :, int(np.argmin(np.abs(Sx + 0.5 * h)))]
        opened = grey_erosion(grey_dilation(plan, footprint=disc), footprint=disc)
        lost, n_ = label((plan < 0) & (opened >= 0))
        big = np.bincount(lost.ravel(), minlength=n_ + 1) * step ** 2 > 0.25 * rad ** 2
        # (beside a part only: a gap's own corner, sharper than square where the lip curves, was bitten off and its foot with it)
        big &= np.isin(np.arange(n_ + 1), lost[off < w + (least or w) + c])
        big[0] = False
        if big.any():
            near = distance_transform_edt(~big[lost]) * step < rad
            F = np.where(near[:, :, None], np.maximum(F, opened[:, :, None]), F)
    # a stub between two gaps shorter along the wall than the lip is thick guides nothing and is too thin to make
    lab, n_ = label(F < 0)
    size = np.bincount(lab[:, :, (Sx > s0) & (Sx < s1)].ravel(), minlength=n_ + 1) * step ** 3
    stub = size < w * w * (s1 - s0)
    stub[0] = False
    F[stub[lab]] = step
    return _field_mesh(F, cut, U, V, Sx, (s0, s1) if over else None, straight=not room)


_SIMPLE = 0.02      # mm a drawn mesh's faces may move for fewer triangles


NEXT = 0.002        # mm below the cut: the row after the cut's own, where a lip widens into the wall


def _field_mesh(F, cut, U, V, Sx, between: tuple | None = None, shape=None, straight: bool = False):
    """The closed mesh of F < 0 on a grid in the cut's own coordinates, cut flat at the two S of `between`; `shape` takes its solid, for
    flat sides the grid would leave ragged. straight: it is a wall that stands along the lift, and is drawn as one where that is what came
    out (`lipruns.straight`)."""
    import trimesh
    from skimage import measure

    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    step = float(U[1] - U[0])
    F[[0, -1], :, :] = F[:, [0, -1], :] = F[:, :, [0, -1]] = step
    if F.min() >= 0:
        return None
    # a surface through a grid point gives several corners in one place, which are welded into an edge of four faces: a hundredth of a
    # step outward, 0.0015 mm (the distance to a part that shaves the lip is in whole steps, and the puck's lip came out torn)
    F[np.abs(F) < 0.01 * step] = 0.01 * step
    verts, faces, _, _ = measure.marching_cubes(F, 0.0, spacing=(step, step, step))
    world = cut.point(U[0] + verts[:, 0], V[0] + verts[:, 1], np.interp(verts[:, 2] / step, np.arange(len(Sx)), Sx))
    mesh = trimesh.Trimesh(world, faces[:, ::-1], process=True)
    if mesh.volume < 0:
        mesh.invert()
    # through manifold: marching cubes leaves pinched vertices where the band
    # thins out; a manifold mesh is what the study's mesh shapes need
    man = manifold_from_trimesh(mesh)
    n, top = np.asarray(cut.n, float), float(cut.point(0.0, 0.0) @ cut.n)
    if cut.planar and NEXT in Sx:
        # the two rows at the cut are one level: where the lip widens there its foot is flat, no slope of 0.002 mm
        def level(V):
            off = V @ n - top
            return V - np.where((off < 0) & (off > -1.5 * NEXT), off, 0.0)[:, None] * n
        man = man.warp_batch(level)
    if between is not None:
        man = man.trim_by_plane(tuple(n), top - between[1]).trim_by_plane(tuple(-n), between[0] - top)
    if straight and not man.is_empty():
        from . import lipruns
        pieces, drawn = lipruns.straight(man.decompose(), cut)
        straight = drawn
        man = sum(pieces[1:], pieces[0])
    # (flat faces need no 0.15 mm triangles, 500k -> ~6k faces; then the exact cuts. Thinned after its window was cut, a strap lost the
    # first point of each of its round corners, and its faces came out tilted by up to this much)
    man = man.simplify(0.05 * _SIMPLE if straight else _SIMPLE)
    if shape is not None:
        man = shape(man).simplify(0.05 * _SIMPLE)
    return None if man.is_empty() else trimesh_from_manifold(man)


# ---------------------------------------------------------------------------
# a snap in the lip, where the wall is too shallow for a hook


def _bar(S: dict, k: float, force: float, goal: float, st: dict, strain: float, w: float, min_member: float,
         ends: int, h: float | None = None, foot: float | None = None, stiff: bool = False) -> dict:
    """A snap that bends along the wall instead of into the depth: a stretch
    of the lip stands free over a slit, and a tooth on the cover's wall
    snaps into the slit under it. Closing pushes the bar inward by the
    hook's own undercut.

    ends 1: one end free, a cantilever `a` long: strain 1.5 w y / a^2;
    ends 2: held at both, each side a beam whose far end moves without
    turning: 3 w y / a^2. A drop lifts the tooth against the bar's underside,
    which bends the bar in its own plane: F (a + b / 2), or F a / 4 held at
    both, and twists it, the load lying on its outer edge; the root carries
    the two together. The post it hangs from carries the same bending over a
    longer arm, to its own middle, the twist as bending across the wall, and
    the pull itself: it is as long along the wall as that asks (as long as
    the bar is high, it read 30.7 MPa on tetrahedra beside a bar at 28).
    foot: how thick through the wall the post is, the bar's own by default.
    stiff: the bar stays put and the other half's wall gives (wallsnap.py): a
    strap over a window as wide as the tooth and its clearance.
    h: the bar's height, by default what `force` shared by k asks. The
    strength is what the checks allow (their STRESS_ALLOWANCE): without it a bar sized to a lid's 1.5 read 1.30 on its own snap load.
    Against that lid: 33.3 MPa here, 33.8 on cut cells, 29.5 on tetrahedra
    averaged over the nylon's own 0.7 mm."""
    from .verify import STRESS_ALLOWANCE
    y, catch, c = S["deflection"], S["undercut"] - S["target"], S["clearance"]
    # a window's corners are round, half as much as the strap is thin, and past the tooth: square ones read half as much again
    corner = 0.5 * min_member
    a = c + corner if stiff else math.sqrt((1.5 if ends == 1 else 3.0) * w * y / strain) * 1.1
    b = max(2.0 * min_member, STRESS_ALLOWANCE * force * goal / k / (max(S["least"], 0.1) * st["inPlane"]))    # its bearing on what is left to catch
    ht = max(catch / math.tan(math.radians(S["leadAngle"])) + 0.4, min_member)
    allow = st["inPlane"] / STRESS_ALLOWANCE
    tau = allow / math.sqrt(3.0)
    tooth = min(tau * b * ht / 1.5, allow * b * ht ** 2 / 6.0 / (c + 0.5 * catch))

    part = {"ends": ends, "a": a, "width": w, "tooth": b, "foot": max(foot or w, w), "stiff": stiff,
            **({"corner": corner} if stiff else {})}

    def holds(h_):
        return min(float(_bar_carries({**part, "height": h_}, st, 0.5 * w)[0]), tooth)
    if h is None:
        h = min_member
        while holds(h) < force * goal / k and h < 6.0:
            h += 0.1
    post = max(h, w)
    while _bar_carries({**part, "height": h, "post": post}, st, 0.5 * w)[1] < holds(h):
        post += 0.1
    lift = c + ht + S["play"]
    return {**part, "toothHeight": ht, "height": h, "post": post, "from": c, "under": lift,
            "top": lift + h, "catch": catch, "strength": holds(h), "strain": 0.0 if stiff else strain / 1.21, "flex": 0.0 if stiff else y,
            "by": "the tooth's root" if holds(h) >= tooth - 1e-9 else "the bar bent by the catch"}


_BOND_READ = 14.2 / 13.7 * 1.51 / 1.485                     # tetrahedra over `_bar_carries`, a lip bar's layers sliding
_POST_READ = 1.50 / 1.455                                   # and its post, parting at the end of the slit


def _bar_carries(B: dict, st: dict, beside) -> tuple:
    """The pull (N) on its tooth a lip bar's root carries, and its post,
    where the pull passes `beside` (mm) the line of the root: half the bar's
    width, or what a bend in the wall makes it. st["post"]: what the material
    takes across the slit the post stands over, less than in its plane where
    the half prints flat, for it stands across the layers. (A room sensor's
    2.9 mm post, 2 mm beside the pull: 1.7 N here, 2.4 on tetrahedra.)
    st["bond"], where the layers lie flat under the bar: the twist and the
    pull slide them over each other, and a third of the bending turns to
    lift them where the slit's end is round. The twist's shear runs from one
    face to the other, so it is read as the checks do, over st["length"] (a
    half ball that deep has its middle 3/8 of it down). At 5 N the room
    sensor's rounded bar: 13.7 MPa here, 14.7 on 0.2 mm cells, 14.2 on
    tetrahedra, against a bond of 18. Its bar again, 3.9 mm high: 1.54 here
    against 1.49 read of 1.5, which no wall could mend. Tetrahedra are what
    the half is judged on, so the larger of those two errors, 1.036, was taken out, and then
    the 1.7% by which the lowest of four drawings of the sensor still fell short (1.49 to 1.54 for 1.50 and 1.51; _BOND_READ). So is the post's, 1.031
    (_POST_READ, with what two decimals may hide): that sensor's, 7.9 mm long and drawn to 1.50 and 1.53 here, read 1.46 and
    1.49, and 7 g more wall and ribs left it at 1.49."""
    from .verify import STRESS_ALLOWANCE
    allow, w, ends, h = st["inPlane"] / STRESS_ALLOWANCE, B["width"], B["ends"], B["height"]
    arm = B["a"] + 0.5 * B["tooth"] if ends == 1 else 0.25 * B["a"]
    if B.get("stiff"):
        # a strap held at both ends under a tooth nearly as wide as its window: an even load over the tooth
        over = B["tooth"] + 2.0 * B["a"]
        arm = (3.0 * over ** 2 - B["tooth"] ** 2) / (24.0 * over)
    p, beside = B.get("post") or max(h, w), np.asarray(beside, float)
    # bent in its own plane and twisted, together (von Mises)
    bend, twist = 6.0 * arm / (w * h ** 2), beside / ends / (0.25 * h * w ** 2)
    # the post: bent in the wall's plane and across it, and pulled
    q = B.get("foot") or w
    post = 6.0 * (arm + 0.5 * p / ends) / (q * p ** 2) + 6.0 * (beside + 0.5 * (q - w)) / ends / (p * q ** 2) + 1.0 / (ends * q * p)
    bar = allow / np.sqrt(bend ** 2 + 3.0 * twist ** 2)
    if st.get("bond"):
        slide = twist * max(1.0 - 0.75 * st.get("length", 0.0) / w, 0.25) + 1.5 / ends / (w * h)
        bar = np.minimum(bar, st["bond"] / STRESS_ALLOWANCE / _BOND_READ / np.sqrt((bend / 3.0) ** 2 + 3.0 * slide ** 2))
    return bar, st.get("post", st["inPlane"]) / STRESS_ALLOWANCE / _POST_READ / post


def _lip_snaps(ext, C, t, frames, s, total, comps, S, defl, allow, seam, o, study, pkind, build, min_member, margin,
               split, base_dir, wanted, gives: dict | None = None, seen: dict | None = None) -> dict | None:
    """The fewest, lowest lip snaps (`_bar`) that hold the seam in a drop:
    {"bar", "sides", "sites", "row"}, or None where none fits. Where a post as
    thin as its bar takes more of the seam than a crowded product has free, a
    stouter one: it does not bend out of the tooth's way as the bar does, so
    it may be as thick as the room the bar needs for that. (A thicker bar did not help the room sensor: it is longer
    too, 1.17 at 1.25 mm against 1.28.) gives: the bars
    stay stiff and the other half's wall rides over them (`_wall_snaps`). seen: kept by the caller for one cut, the inner wall
    along it: the same for every bar tried, and read each time it was over half of a watch's search."""
    seen = {} if seen is None else seen
    lip = split.get("lip") if isinstance(split.get("lip"), dict) else {}
    w, best = max(min_member, float(lip.get("width") or 0.0)), None
    S = {**S, "lipRoot": float(lip.get("root", 1.5))}
    if gives:
        return _lip_snaps_of(w, w, ext, C, t, frames, s, total, comps, S, 0.0, allow, seam, o, study, pkind, build,
                             min_member, margin, base_dir, wanted, gives, seen=seen)
    for more in (0.0, 0.5, 1.0):
        got = _lip_snaps_of(w, w + more * defl, ext, C, t, frames, s, total, comps, S, defl, allow, seam, o, study, pkind, build,
                            min_member, margin, base_dir, wanted, seen=seen)
        if got and (best is None or got["key"] < best["key"]):
            best = got
        if best and best["row"]["ok"]:
            break
    return best


def _wall_holes(skin, ext, base_dir) -> list:
    """The holes in the wall as it is cut, each run in to its depth: where the outside is drawn with its openings sunk in it, a
    hole's own shape ends where the wall begins, and a case's open front read as a wall. A rim's bead taken off leaves it whole."""
    from .spec import skin_openings
    return skin_openings([q if "shape" in q else {"shape": q} for q in (skin.get("openings") or [] if isinstance(skin, dict) else []) if not q.get("rim")], ext, base_dir)


def _lip_snaps_of(w, foot, ext, C, t, frames, s, total, comps, S, defl, allow, seam, o, study, pkind, build, min_member, margin,
                  base_dir, wanted, gives: dict | None = None, seen: dict | None = None) -> dict | None:
    """`_lip_snaps` with bars `w` thick on posts `foot` thick. Where no bar
    that holds finds its sites, the strongest that does is given with what
    it holds."""
    from .failure import material_length
    from .joints import FRICTION, _material, _strengths
    from .verify import STRESS_ALLOWANCE
    from .printcheck import BRIDGE_SPAN
    from .shapes import shape_from_spec
    if not C.planar:
        return None
    mat = study.get("material", "pa12")
    st = _strengths(_material(mat[0] if isinstance(mat, list) else mat), pkind)
    goal = float((study.get("goal") or {}).get("safetyFactor") or 2.0)
    c, m = S["clearance"], len(frames)
    ds = total / m
    skin = study.get("skin") if isinstance(study.get("skin"), dict) else {}
    holes = _wall_holes(skin, ext, base_dir)
    run = np.arange(1.5, float(np.ptp(np.array(ext.bounds()) @ np.abs(np.asarray(C.n, float)))), 1.5)
    # printed flat in filament, a bar held at both ends is a bridge; a long one, or one with a free end, needs a prop
    layered = build is None or abs(float(np.asarray(build) @ np.asarray(C.n, float))) > 0.7
    flat, st = pkind == "fdm" and layered, {**st, "post": min(st["inPlane"], st["across"] if layered else math.inf)}
    if layered and st["across"] < st["inPlane"]:
        st.update(bond=st["across"], length=material_length(_material(mat[0] if isinstance(mat, list) else mat))[0])
    levels = np.arange(0.0, 8.01, 0.25)
    normals, O = np.array([f.u for f in frames]), np.array([f.o for f in frames])
    # the bar may stand on either half; for the cover's the cut is looked at from the other side
    halves, walls = {}, {} if seen is None else seen
    for on in ("base", "cover"):
        nn = np.asarray(C.n, float) * (1.0 if on == "base" else -1.0)
        fr = [_Frame(f.o, f.u, np.cross(nn, f.u), nn) for f in frames]
        up = [_Frame(f.o, f.u, f.w, -nn) for f in fr]                            # S up into the half it goes into
        halves[on] = (nn, up, fr, 1 if (fr[1 % m].o - fr[0].o) @ fr[0].w > 0 else -1,      # which way s runs along w
                      walls[on] if on in walls else walls.setdefault(on, np.array([_wall_profile(ext, f, t, levels) for f in up])))
    S = {**S, "deflection": defl}
    line = _BarLine(O, normals, c, w)

    def twisted(B, side, on):
        """What the bar holds at every site: past a corner the tooth pulls
        beside the line of the bar's root, and twists it."""
        return np.minimum(B["strength"], np.minimum(*_bar_carries(B, st, np.maximum(line.arm(B, halves[on][3] * side), 0.5 * w))))

    def sites(B, side, on):
        n, _up, _fr, way, prof = halves[on]
        tab, _slit = _bar_span(B, c, side)
        every = line.station(np.arange(m), way * np.arange(tab[0] - c, tab[1] + c + 0.5, 0.5))
        far = 0.5 * B["tooth"] + B["a"]
        along_ = np.arange(tab[0] - c, tab[1] + c + 0.5, 0.5)
        feet = every[:, ((np.abs(along_) if B["ends"] == 2 else side * along_) > far) & (along_ > tab[0]) & (along_ < tab[1])]
        teeth = line.station(np.arange(m), np.linspace(-0.5, 0.5, 3) * (B["tooth"] + 1.0))
        low = levels <= B["top"] + c + 0.25
        lean = np.maximum(np.max(prof[:, low], axis=1), 0.0)
        ok = np.zeros(m, bool)
        if B["top"] + c > levels[-1]:
            return ok
        at, u0s = [], []
        root, own = S.get("lipRoot", 1.5), prof[:, 0]
        for i in range(m):
            js = every[i]
            if not np.isfinite(lean[js]).all() or float((normals[js] @ normals[i]).min()) < 0.7:
                continue                        # past 45 degrees of a corner a bar no longer bends along the wall
            if B["ends"] == 2:
                # an arch pushed in at its crown shortens: 2/3 y / r on top of the bending
                turn = float(np.arccos(np.clip(normals[js[0]] @ normals[js[-1]], -1, 1)))
                if 2.0 / 3.0 * defl * turn / (len(js) * 0.5) > allow["strain"] - B["strain"]:
                    continue
            # where the other half leans in over it, it stands in from its own wall on the lip's root: a ledge that its pull
            # bends. (Behind the rims of a roof's slots a board box's stood 5 mm in, among the pins)
            out = float(lean[js].max() - own[i])
            if out > 0 and 6.0 * STRESS_ALLOWANCE * B["strength"] * (out + c + 0.5 * w) > st["inPlane"] * (tab[1] - tab[0]) * root ** 2:
                continue
            at.append(i)
            u0s.append(float(lean[js].max()) + c)
        # every site that is left read at once, the cheapest question first
        for few in np.array_split(np.arange(len(at)), max(1, len(at) // 64)) if at else []:
            i, u0 = np.array(at, int)[few], np.array(u0s)[few]

            def pts(along, U, H):
                """(sites, points, 3): the frames `along` each site, at every pair of U (per site) and H."""
                j = along[i]
                g = O[j][:, :, None, None] + U[:, None, :, None, None] * normals[j][:, :, None, None] \
                    + np.asarray(H, float)[:, None] * n
                return g.reshape(len(i), -1, 3)

            def clear(shapes, P, least, count=None):
                """Which sites keep every point `least` from every shape. count: the points that matter."""
                good = np.ones(len(P), bool)
                for sh in shapes:
                    k = np.flatnonzero(good)
                    if not len(k):
                        break
                    near = np.asarray(sh.sdf(P[k].reshape(-1, 3))).reshape(len(k), -1) < least
                    good[k] = ~(near if count is None else near & count[k]).any(axis=1)
                return good

            def keep(good):
                return i[good], u0[good]
            sub = every[:, ::2]
            # (it bends in only over its slit; below that it is the lip)
            grid = lambda: np.linspace(u0, u0 + w, 3, axis=1)
            shape_ = [q["shape"] for q in comps]
            P = np.concatenate([pts(sub, grid(), np.linspace(0.0, B["top"], 5)),
                                pts(sub, (u0 + w + defl)[:, None], np.linspace(B["under"], B["top"], 3)),
                                pts(feet, (u0 + B["foot"])[:, None], np.linspace(0.0, B["top"], 4))], axis=1)
            good = ~(np.asarray(ext.sdf(P.reshape(-1, 3))).reshape(len(P), -1) > -t).any(axis=1)
            i, u0 = keep(good)
            if not len(i):
                continue
            P = P[good]
            good = clear(shape_, P, margin)
            i, u0 = keep(good)
            if not len(i):
                continue
            P = P[good]
            # nor does a part stand in that root, and cut the bar from its wall
            under = pts(sub, np.linspace(own[i], u0 + w, 4, axis=1), [-0.5 * root])
            good = clear(shape_, under, 0.0)
            i, u0 = keep(good)
            if not len(i):
                continue
            P = P[good]
            T = pts(teeth, np.linspace(-0.3 * np.ones(len(u0)), u0, 3, axis=1), [B["from"], B["from"] + B["toothHeight"]])
            # the wall it hangs from is whole, its root's stretch past the cut too: with a window there the wall's inner face was
            # read behind the hole, and the bar stood in with its post cut off by the hole's edge (a remote's, under its IR window:
            # 91 of 155 mm3, hung by 0.1 mm2)
            wall = pts(sub, np.linspace(np.full(len(u0), -t), u0, 4, axis=1), np.linspace(-root, B["top"] + c, 6))
            good = clear(holes, np.concatenate([T, P], axis=1), 0.5) & clear(holes, wall, max(0.5, t - root))
            i, u0 = keep(good)
            if not len(i):
                continue
            T = T[good]
            # past what goes in after it, it stands unbent
            still = np.concatenate([pts(sub, grid(), np.linspace(0.0, B["top"], 5)),
                                    pts(feet, (u0 + B["foot"])[:, None], np.linspace(0.0, B["top"], 4))], axis=1)
            tabs = (still - O[i][:, None]) @ n > -1e-6
            up_, by = np.ones(T.shape[:2], bool), run[:, None, None, None] * n
            sweep = np.concatenate([still - by, T + by], axis=2).transpose(1, 0, 2, 3).reshape(len(i), -1, 3)
            count = np.tile(np.concatenate([tabs, up_], axis=1), (1, len(run)))
            ok[i[clear(shape_, sweep, 0.5 * S["target"], count)]] = True       # (in passing: half the gap as built)
        return ok

    if gives:
        return _wall_snaps(gives, ext, C, t, frames, S, allow, seam, o, study, st, goal, w, min_member, holes, halves, sites, twisted,
                           total, s, wanted, line)
    seen = {}

    def room(B, side, on):
        """`sites`, once for a bar (a share of the pull and the bars that may point either way ask for the same ones again)."""
        key = (on, side, B["ends"], *(round(B[q], 6) for q in ("tooth", "height", "post", "a")))
        if key not in seen:
            seen[key] = sites(B, side, on)
        return seen[key]

    def chosen(B, side, on, k):
        """k of the sites with room for this bar, evenly round the seam, of those the ones that twist it least; and what it
        holds at every site."""
        if side:
            ok, holds, sides = room(B, side, on), twisted(B, side, on), np.full(m, side)
        else:                                                                          # each to the side with room
            two = [(room(B, q, on), twisted(B, q, on)) for q in (1, -1)]
            sides = np.where(np.where(two[0][0], two[0][1], -1.0) >= np.where(two[1][0], two[1][1], -1.0), 1, -1)
            ok, holds = two[0][0] | two[1][0], np.where(sides > 0, two[0][1], two[1][1])
        pick = None
        for least in (0.999, 0.9, 0.8, 0.7, 0.6, 0.0):
            pick = pick or _spread(ok & (holds >= least * B["strength"]), s, total, k, [], 0.0)
        if pick is None and ok.any():
            # not evenly, but as far apart as they come
            pick = [int(np.flatnonzero(ok)[0])]
            while len(pick) < k:
                away = np.min([np.minimum(np.abs(s - s[j]), total - np.abs(s - s[j])) for j in pick], axis=0)
                away[~ok] = -1.0
                pick.append(int(np.argmax(away)))
        if pick:
            pick = sorted(pick, key=lambda i: s[i])
            run_ = [sorted(halves[on][3] * q for q in _bar_span(B, c, int(sides[i]))[0]) for i in pick]
            if len(pick) > 1 and any((s[j] - s[i]) % total < a_[1] - b_[0] + 2 * c
                                     for i, j, a_, b_ in zip(pick, pick[1:] + pick[:1], run_, run_[1:] + run_[:1])):
                pick = None
        return pick, holds, sides

    best = None
    for on, (ends, side) in ((q, e) for q in halves for e in ((2, 1), (1, 1), (1, -1), (1, 0))):
        for k in range(max(2, wanted), max(2, wanted) + 7):
            for share in (1.0, 0.85, 0.7, 0.55):
                B = _bar(S, k, share * seam["force"], goal, st, allow["strain"], w, min_member, ends, foot=foot)
                tab, pick = _bar_span(B, c, 1)[0], None
                if k * (tab[1] - tab[0] + 2 * c) > total:
                    continue
                pick, holds, sides = chosen(B, side, on, k)
                if pick:
                    break
            if not pick:
                continue
            row = _seam_row(seam, [frames[i].o for i in pick], [float(holds[i]) for i in pick], C.n, o, study)
            for _again in range(3):
                if row["ok"] or not row["safetyFactor"] > 0:
                    break
                # uneven sites: the one with the most of the load sets the bar's height. It carries strength / safety
                # factor (read off the bar as made, whose height is a round step over what was asked: scaled from the
                # force asked, twelve bars on a box stopped at 1.498 of 1.5), less what the row's two decimals may hide;
                # again where a bend's twist, which a higher bar carries less well, is what gives
                B2 = _bar(S, k, k * B["strength"] / max(row["safetyFactor"] - 0.005, 0.01), goal, st, allow["strain"], w, min_member, ends, foot=foot)
                pick2, more, sides2 = chosen(B2, side, on, k)       # (a higher bar may fit a millimetre along from the lower one)
                if not pick2:
                    break
                row2 = _seam_row(seam, [frames[i].o for i in pick2], [float(more[i]) for i in pick2], C.n, o, study)
                if row2["safetyFactor"] <= row["safetyFactor"]:
                    break
                B, row, pick, sides = B2, row2, pick2, sides2
            slit = _bar_span(B, c, 1)[1]
            prop = flat and (ends == 1 or slit[1] - slit[0] > BRIDGE_SPAN["fdm"])
            key = (not row["ok"], -min(row["safetyFactor"], goal), prop, k, B["top"], foot)
            if best is None or key < best[0]:
                best = (key, {"bar": B, "sides": [int(sides[i]) for i in pick], "sites": [int(i) for i in pick], "row": row, "allow": allow,
                              "support": prop, "on": on,
                              "frames": [halves[on][2][i] for i in pick],
                              "spans": [line.span(_bar_span(B, c, int(sides[i])), i, halves[on][3], halves[on][2][i].w) for i in pick]})
            if row["ok"]:
                break
    if best is None:
        return None
    got = {**best[1], "key": best[0]}
    B = got["bar"]
    # the push that rides the tooth past one bar
    a, h = B["a"], B["height"]
    P = allow["E"] * h * w ** 3 / 12.0 * defl * (3.0 / a ** 3 if B["ends"] == 1 else 24.0 / a ** 3)
    ta = math.tan(math.radians(S["leadAngle"]))
    got["push"] = P * (FRICTION + ta) / (1.0 - FRICTION * ta)
    got["row"].update(snapBreaksAt=round(B["strength"], 1), snapBreaksBy=B["by"])
    return got


def _wall_snaps(gives, ext, C, t, frames, S, allow, seam, o, study, st, goal, w, min_member, holes, halves, sites, twisted, total, s,
                wanted, line) -> dict | None:
    """The fewest places where the outer wall can ride over a stiff lip and
    hold: for each half as the outer one, the sites that take a tooth, the
    sets of them that spread it with the least push, and of those the first
    that holds the seam. The wall's strain and what a drop leaves of the
    catch are solved on that half (wallsnap.py). gives: {"by": how far the
    wall goes out, "across": the allowance across the layers}."""
    from .joints import FRICTION, _material
    from .wallsnap import Give, bare_half, can_open, easiest, judged
    mat = study.get("material", "pa12")
    nu = float(getattr(_material(mat[0] if isinstance(mat, list) else mat), "nu", 0.35) or 0.35)
    c, m, best, n = S["clearance"], len(frames), None, np.asarray(C.n, float)
    tried = gives.setdefault("tried", [])
    for on in halves:
        up, way = halves[on][0], halves[on][3]
        outer = "cover" if on == "base" else "base"
        give = read_at = None
        try:
            for k in range(max(2, wanted), max(2, wanted) + 3):
                row, need = None, None
                for more in (None, 1.0, 1.15, 1.4):
                    # (first the lowest strap there could be, to see where one goes and what the best sets of those ask of a tooth)
                    force = 1.0 if more is None else more * need
                    if more == 1.0 and force <= 1.0:
                        continue
                    B = _bar(S, k, force * seam["force"], goal, st, allow["strain"], w, min_member, 2, stiff=True)
                    tab = _bar_span(B, c, 1)[0]
                    ok = np.flatnonzero(sites(B, 1, on))
                    if len(ok) < k:
                        tried.append(f"{outer}: the lip has room for {len(ok)} of {k} teeth")
                        break
                    holds = twisted(B, 1, on)

                    def tooth(i):
                        return frames[i].o + (B["from"] + 0.5 * B["toothHeight"]) * up, frames[i].u, B["tooth"], B["toothHeight"]
                    if read_at is None:
                        # how the half gives is read once, at sites all along what is free: 16 rank them well enough
                        read_at = ok[np.unique(np.linspace(0, len(ok) - 1, min(len(ok), 16)).round().astype(int))]
                    if need is None:
                        # every set that may open the half evenly, with what a drop asks of each tooth: neither turns on the strap
                        sets = []
                        for q in itertools.combinations(np.flatnonzero(np.isin(read_at, ok)).tolist(), k):
                            some = read_at[list(q)]
                            if can_open([frames[x].u for x in some]):
                                got = _seam_row(seam, [frames[x].o for x in some], [float(holds[x]) for x in some], C.n, o, study)
                                if "most" in got:
                                    sets.append((list(q), got["most"]))
                        if not sets:
                            tried.append(f"{outer}: no {k} teeth where the lip has room would hold the seam and open it evenly")
                            break
                        need = k * min(x for _q, x in sets) / seam["force"]
                    fit = {}
                    for q, _most in sets:
                        some = read_at[q]
                        at = np.sort(s[some])
                        if not np.isin(some, ok).all() or float(np.min(np.diff(np.r_[at, at[0] + total]))) < tab[1] - tab[0] + 2 * c:
                            continue
                        got = _seam_row(seam, [frames[x].o for x in some], [float(holds[x]) for x in some], C.n, o, study)
                        if got["ok"]:
                            fit[tuple(q)] = got
                    if not fit:
                        # (the half is solved only for a set that holds: it takes half a minute)
                        tried.append(f"{outer}: {k} teeth, none of the sets on a {B['top']:.1f} mm strap holds the seam")
                        continue
                    if give is None:
                        try:
                            give = Give(bare_half(ext, C, outer, t, holes), n, t, allow["E"], nu)
                        except ValueError as e:                    # (a room sensor's slotted back: the other half, or screws)
                            tried.append(f"{outer}: {e}")
                            break
                        A = give.spread([tooth(i) for i in read_at])
                        if A is None:
                            break
                    best_sets = easiest(A, [frames[i].u for i in read_at], k, among=list(fit))
                    if best_sets:
                        chosen, some = best_sets[0], read_at
                        row = fit[tuple(chosen)]
                        break
                    tried.append(f"{outer}: {k} teeth, none of the sets that hold the seam opens the half evenly")
                if not row or not row["ok"]:
                    continue
                mine = [tooth(some[j]) for j in chosen]
                ride = give.ride(mine, gives["by"])
                spec = {"allowable": allow["strain"], "allowableAcross": gives["across"], "least": S["least"], "pull": row["most"] * goal,
                        "by": gives["by"], "arm": 0.5 * (c + S["undercut"]), "way": -float(up @ n), "E": allow["E"], "nu": nu, "wall": t,
                        "n": _r(n, 9), "toothHeight": B["toothHeight"]}
                read = judged(ride, give.let_go(mine, spec["arm"], spec["way"]), spec)
                if not read["ok"]:
                    tried.append(f"{outer}, {k} teeth: {read['why']}")
                    continue
                key = (max(read["strain"] / allow["strain"], read["strainAcross"] / gives["across"]) > 0.8, k, read["pushOut"])
                if best is None or key < best[0]:
                    at = [int(some[j]) for j in chosen]
                    ta = math.tan(math.radians(S["leadAngle"]))
                    best = (key, {"bar": B, "sides": [1] * len(at), "sites": at, "row": {**row, "snapBreaksAt": round(B["strength"], 1), "snapBreaksBy": B["by"]},
                                  "allow": allow, "support": False, "on": on, "frames": [halves[on][2][i] for i in at],
                                  "spans": [line.span(_bar_span(B, c, 1), i, way, halves[on][2][i].w) for i in at],
                                  "push": read["pushOut"] * (FRICTION + ta) / (1.0 - FRICTION * ta),
                                  "gives": {**spec, **read, "half": outer,
                                            "teeth": [{"at": _r(q[0], 3), "inward": _r(q[1], 4)} for q in mine]}})
                break
        finally:
            if give is not None:
                give.close()
        if best and not best[0][0]:
            break                                   # (well inside what it may strain: the other half need not be solved)
    return best[1] if best else None


def _bar_span(B: dict, c: float, side: int) -> tuple:
    """Along the wall from the tooth's middle: the whole tab, and its slit."""
    far = 0.5 * B["tooth"] + B["a"]
    post = B.get("post") or max(B["height"], B["width"])
    if B["ends"] == 2:
        return (-far - post, far + post), (-far, far)
    lo, hi = -0.5 * B["tooth"] - c, far
    tab, slit = (lo, hi + post), (lo - 5.0, hi)
    return (tab, slit) if side > 0 else ((-tab[1], -tab[0]), (-slit[1], -slit[0]))


class _BarLine:
    """The middle line of a bar round the seam, whose frames stand on the
    wall's inner face. It lies inside them, so
    round a corner it is shorter than the wall outside it, and a tangent
    from the tooth is shorter still: lengths are counted along the line."""

    def __init__(self, O, normals, c, w):
        self.O, self.normals, self.m = O, normals, len(O)
        self.edge = O + c * normals                        # the bar's outer edge, where the tooth bears
        self.mid = O + (c + 0.5 * w) * normals
        ahead = np.roll(O, -1, axis=0) - O
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
        step = np.einsum("ij,ij->i", np.roll(self.mid, -1, axis=0) - self.mid, ahead)
        self.s = np.r_[0.0, np.cumsum(np.maximum(step, 1e-6))]

    def station(self, i, q):
        """Which frame stands `q` along the line from each site i: (sites, stations)."""
        at = (self.s[np.asarray(i, int)][:, None] + np.asarray(q, float)) % self.s[-1]
        return np.searchsorted(0.5 * (self.s[1:] + self.s[:-1]), at) % self.m

    def arm(self, B, way):
        """How far the pull on the tooth passes from the line of the bar's
        root (held at both ends: from the chord between them), at every site."""
        far, every = 0.5 * B["tooth"] + B["a"], np.arange(self.m)
        roots = [self.station(every, [e * far])[:, 0] for e in ((way,) if B["ends"] == 1 else (-1, 1))]
        side = self.normals[roots[0]] if B["ends"] == 1 else self.normals
        return np.abs(np.einsum("ij,ij->i", self.edge - np.mean([self.mid[r] for r in roots], axis=0), side))

    def span(self, spans, i, way, w):
        """Lengths along the line from site i, as they lie on the tangent w there."""
        out = []
        for two in spans:
            j = self.station([i], way * np.array(two))[0]
            along = way * ((self.s[j] - self.s[i] + 0.5 * self.s[-1]) % self.s[-1] - 0.5 * self.s[-1])
            out.append(tuple(float(q) for q in np.array(two) - along + (self.mid[j] - self.O[i]) @ w))
        return tuple(out)


def _bar_meshes(ext, cut, t, c, f, B, side, root, step=0.15, span=None) -> dict | None:
    """The tab (the base's), the tooth (the cover's) and the room the cover
    keeps clear round the tab, following the wall as the lip does.
    span: the tab and its slit along f.w, where the wall turns under them."""
    tab, slit = span or _bar_span(B, c, side)
    r = max(abs(tab[0]), abs(tab[1])) + c + 1.0
    (u0, u1), (v0, v1), _ = cut.footprint(ext, pad=2 * step)
    U, V = np.arange(u0, u1 + step, step), np.arange(v0, v1 + step, step)
    across = _across(ext, cut, t, c, B["top"], U, V)
    if across is None:
        return None
    uu, vv = np.meshgrid(U, V, indexing="ij")
    d0 = np.linalg.norm(cut.point(uu, vv, np.zeros(uu.shape)) - f.o, axis=-1)
    # a bar runs where the wall turns up to 45 degrees from its middle
    # (`_lip_snaps`), so its far post may lie as deep as it is far along
    i, j = np.where(d0 < math.sqrt(2.0) * r + t + B["width"] + 1.0)
    U, V, across = U[i.min():i.max() + 1], V[j.min():j.max() + 1], across[i.min():i.max() + 1, j.min():j.max() + 1]
    from .shapes import manifold_from_trimesh
    top = B["top"]
    # two rows at the cut itself, as `_lip_mesh` has: traced between rows a cell apart a desk hub's strap sloped out over the wall, and
    # its slope stood 0.015 mm out of the parting face
    Sx = np.r_[np.arange(-(top + c) - 2 * step, -0.25 * step, step), 0.0, np.arange(NEXT, root + 3 * step, step)]
    # (and one at each bend of the tooth's face, the nearest moved there: traced between two rows each bend was cut off, 0.15 mm wide)
    for z in (-B["from"], -B["from"] - max(B["toothHeight"] - 0.4, 1e-6)):
        k = int(np.argmin(np.abs(Sx - z)))
        if Sx[k] < 0 and z < -0.25 * step:
            Sx[k] = z
    uu, vv, ss = np.meshgrid(U, V, Sx, indexing="ij")
    q = cut.point(uu, vv, ss)
    d = ext.sdf(q.reshape(-1, 3)).reshape(uu.shape)
    al, up, e, w = (q - f.o) @ f.w, -ss, np.repeat(across[:, :, None], len(Sx), 2), B["width"] + 2.0 * _SIMPLE
    # (what `_field_mesh` may take off either face: a bar as thin as the process forms came out thinner than that)

    near = (q - f.o) @ f.u - (r + t + B["width"])      # this side of the product only
    # nor does it go on along the next wall, one that faces more than 45 degrees away (a little over, for the grid):
    # beside a tray's square corner the free end went on 13 mm under the other half's lip
    gu, gv = np.gradient(across, step)
    o_ = cut.point(np.zeros(1), np.zeros(1), np.zeros(1))[0]
    eu, ev = (cut.point(np.array([a]), np.array([b]), np.zeros(1))[0] - o_ for a, b in ((1.0, 0.0), (0.0, 1.0)))
    faces = -(gu * float(eu @ f.u) + gv * float(ev @ f.u)) / np.maximum(np.hypot(gu, gv), 1e-6)
    near = np.where((faces < 0.6)[:, :, None], np.maximum(near, step), near)
    if B.get("foot", 0.0) > B["width"]:
        # (its post, past the slit's end)
        feet = np.maximum(slit[0] - al, al - slit[1])
        if B["ends"] == 1:
            feet = al - slit[1] if side > 0 else slit[0] - al
        thick = w + np.clip(feet, 0.0, B["foot"] - B["width"])
    else:
        thick = w
    # what follows the wall is read off the grid; the outline seen square to the wall is cut with it exactly (`through`): a pendant's
    # straps came out with a scalloped top, 0.05 mm deep, where the grid traced its corners
    tab_f = np.maximum.reduce([np.where(ss > 0, d + (t - 0.3), np.maximum(e, d + t + c)), -(e + thick), near])
    # The slit ends round, as far as it is high: at a square end the bar's
    # root took 38.7 MPa where the bending and twist it is sized for are 24
    # (a room sensor's, 5 N on 0.2 mm cells), and tetrahedra read the same.
    round_ = B.get("corner") or 0.9 * B["under"]
    arc = np.linspace(0.0, 0.5 * math.pi, 13)
    window = [(slit[0], 0.0), (slit[1], 0.0)]
    for x, way, there in ((slit[1], 1.0, B["ends"] == 2 or side > 0), (slit[0], -1.0, B["ends"] == 2 or side < 0)):
        bend = [(x + way * round_ * (math.cos(a) - 1.0), B["under"] + round_ * (math.sin(a) - 1.0)) for a in arc] if there else [(x, B["under"])]
        window += bend if way > 0 else bend[::-1]
    out = np.clip((up - B["from"]) * B["catch"] / max(B["toothHeight"] - 0.4, 1e-6), 0.0, B["catch"])
    tooth_f = np.maximum.reduce([-(e + out), d + t - 0.3, near])
    room_f = np.maximum.reduce([d + t + WALL_FACE, -(e + w + B["flex"] + c), near])
    import manifold3d as m3d
    wide = 2.0 * (r + t + B["width"] + float(np.ptp(U) + np.ptp(V)))

    def through(*outline):
        """The outline (along the wall, up from the cut), square through the wall."""
        x, y = np.asarray(f.w, float), np.asarray(cut.n, float)
        o = np.asarray(f.o, float) - ((np.asarray(f.o, float) - o_) @ y) * y
        z = np.cross(x, y)
        m = m3d.CrossSection([outline], m3d.FillRule.NonZero).extrude(wide)
        return m.transform(np.column_stack([x, y, z, o - 0.5 * wide * z]))

    def box(a, b):
        return through((a[0], b[0]), (a[1], b[0]), (a[1], b[1]), (a[0], b[1]))
    half, foot_, crest = 0.5 * B["tooth"], B["from"], B["from"] + B["toothHeight"]
    # below the window's round corners the tooth is as much wider, so its sides stand one clearance off the window's: a board
    # box whose lip is broken at one end slid 0.8 mm along it, and the lid showed a step there
    k = B.get("corner") or 0.0
    tooth = through((-half - k, foot_), (half + k, foot_), (half + k, crest - k), (half, crest), (-half, crest), (-half - k, crest - k))
    ledge = _field_mesh(tooth_f.copy(), cut, U, V, Sx, shape=lambda m: m ^ tooth)
    got = {"hook": _field_mesh(tab_f, cut, U, V, Sx, shape=lambda m: (m ^ box(tab, (-root, top))) - through(*window),
                               straight=True), "ledge": ledge,
           "room": _field_mesh(np.maximum(room_f, -tooth_f) if ledge is None else room_f, cut, U, V, Sx,
                               shape=lambda m: (m ^ box((tab[0] - c, tab[1] + c), (-0.05, top + c)))
                               - (tooth ^ manifold_from_trimesh(ledge) if ledge is not None else m3d.Manifold()))}
    if got["hook"] is not None:
        # across a narrow product the far wall's lip is as near: its piece is no part of this bar
        got["hook"] = min(got["hook"].split(only_watertight=False),
                          key=lambda b: float(np.linalg.norm(b.vertices - f.o, axis=1).min()))
    return got if all(v is not None for v in got.values()) else None


SHARP = 0.7     # of r^2: what a circle of radius r leaves in a corner of 60 degrees, cot(30) - pi/3; 0.215 in a square one


def _no_slivers(m, whole, n, w, over):
    """A lip (manifold) without what a cut has left thinner than itself, `w`, where it stands free: over = (from, to) along n,
    past a flat cut. whole: the lip before the cut, whose own corners stay."""
    import manifold3d as m3d
    import trimesh
    if m.is_empty():
        return m
    T = trimesh.geometry.align_vectors(np.asarray(n, float), [0, 0, 1])
    r = 0.45 * w                                # (a tenth under w: the grid draws a round wall's that much thinner)
    up, was = m.transform(T[:3]), whole.transform(T[:3])

    def opened(c):                              # (round: a square join grows a wedge's sharp tip back)
        return c.offset(-r, m3d.JoinType.Miter, 4.0).offset(r + 0.02, m3d.JoinType.Round, 2.0, 48)

    def corners(c0):                            # its own, to 60 degrees (a gap cut square across a lip that curves): a circle in one leaves
        return sum((q for q in (c0 - opened(c0)).decompose() if q.area() < SHARP * r * r), m3d.CrossSection())

    def thin(a, b):                             # what is thinner anywhere from a to b
        out = m3d.CrossSection()
        for z in np.linspace(a, b, 5)[1:-1]:
            c, c0 = up.slice(float(z)), was.slice(float(z))
            out = out + (c - opened(c) - corners(c0).offset(0.02, m3d.JoinType.Miter, 2.0))
        return out
    keep = up.slice(0.5 * sum(over)) - thin(*over)
    # (a corner stays on the lip it is the corner of: a watch's 3.5 mm lip left two blades 0.4 mm thick standing, each once a
    # sharp end of it, and a drop's push on one met nothing on tetrahedra, which mesh no such blade)
    keep = sum((q for q in keep.decompose() if not q.offset(-r, m3d.JoinType.Miter, 4.0).is_empty()), m3d.CrossSection())
    if keep.is_empty():
        return m3d.Manifold()
    lo, hi = up.bounding_box()[2] - 1.0, up.bounding_box()[5] + 1.0
    # (its root below the cut reaches out into the wall, by less than the lip is thick; a cut that runs on down into it
    # leaves no wedge there either: the same pendant's was 0.48 mm)
    low = max(lo + 1.0, over[0] - w)
    # It ends where the lip does: what stands nearer to lip taken away than to lip left goes (a ledge 0.3 mm thick stayed)
    gone = (was.slice(0.5 * sum(over)) - keep).offset(-0.1, m3d.JoinType.Miter).offset(0.1, m3d.JoinType.Miter)
    near = keep
    for d in np.linspace(0.1 * w, w, 10):
        near = near + (keep.offset(d, m3d.JoinType.Round) - gone.offset(d, m3d.JoinType.Round))
    root = (near - thin(low, over[0]))
    for d in (0.15 * w, -0.3 * w, 0.15 * w):    # (no steps, no hairs)
        root = root.offset(d, m3d.JoinType.Round, 2.0, 48)
    # (the two meet in one plane, which the turn back and the file round each its own way: a desk hub's lip came apart there, and the
    # two stretches that stood only on their root were left out of its base. What is in both runs through it)
    # (a hair past the lip's own faces: cut to where they are, the two came out as sheets touching all along them)
    keep, root = (q.offset(0.02, m3d.JoinType.Miter, 2.0) for q in (keep, root))
    return ((up ^ keep.extrude(hi - over[0]).translate((0.0, 0.0, over[0])))
            + (up ^ root.extrude(over[0] - lo).translate((0.0, 0.0, lo)))
            + (up ^ (keep ^ root).extrude(0.2).translate((0.0, 0.0, over[0] - 0.1)))).transform(np.linalg.inv(T)[:3])


def _free_lip(C, lip_height):
    """Where a lip stands free of its half, along the cut's normal (`_no_slivers`); None past a cut that is not flat."""
    at = float(C.point(0.0, 0.0) @ C.n) if C.planar else None
    return None if at is None else (at, at + lip_height)


def _off_parts(lip, rooms, n, w, over=None):
    """The lip less each part's room, (shape, whether the part goes in past it, along n); None where nothing is left.
    over: (from, to) along n where it stands free, past a flat cut: what a room shaves thinner than the lip itself there is
    left out (a pendant's ended in a 0.1 mm sliver beside its motor, torn down to its foot)."""
    import trimesh

    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    m = whole = manifold_from_trimesh(lip)
    T = trimesh.geometry.align_vectors(np.asarray(n, float), [0, 0, 1])
    back = np.linalg.inv(T)[:3]
    top = whole.transform(T[:3]).bounding_box()[5]
    for sh, goes_in in rooms:
        q = sh.to_manifold()
        if goes_in:
            up = q.transform(T[:3]).trim_by_plane((0.0, 0.0, -1.0), -top)        # (what stands over the lip never passes it)
            if up.is_empty():
                continue
            lo, hi = up.bounding_box()[2], up.bounding_box()[5]
            q = up.project().extrude(hi - lo + 200.0).translate((0.0, 0.0, lo)).transform(back)
        m = m - q
    if over is not None:
        m = _no_slivers(m, whole, n, w, over)
    # (a crumb no longer than it is thick guides nothing, as in _lip_mesh)
    left = [q for q in m.decompose() if q.volume() > w ** 3]
    if not left:
        return None
    return trimesh_from_manifold(sum(left[1:], left[0]))


def _write_closed(mesh, path, what):
    """Write a mesh the halves need, once it is sure to read back closed:
    an open one stops `run` later with a message that names no part."""
    from .shapes import closed_in_file
    mesh = closed_in_file(mesh)
    if mesh is None:
        raise ValueError(f"split: {what} came out as an open mesh ({os.path.basename(path)}), so nothing can be cut or "
                         "designed round it. Move the cut (split.at) away from where it touches an opening or a "
                         "thin edge, or leave that feature out")
    mesh.export(path)


def _lip_size(lv, drawn, min_member, c, by) -> tuple:
    """The lip's width and height and why, and the lip so drawn. It keeps the halves from sliding on each other: in a drop on an
    edge the lighter half (the seam's own load, `_seam_load`) leans on what stands of it, a cantilever as tall as it is. So it is
    as thin as the process prints unless that bends it past the goal (`lipruns.read`, on the lip with its breaks: a wider one may
    find less room beside the parts, and the one that carries most is kept); and it stands up its own thickness past what the
    joints' play and the clearance let the halves part. Returns ({width, height, basis}, lip, its room, breaks, volume before the parts)."""
    told, play = lv.get("width"), c + 0.05
    w, best = float(told or min_member), None
    for _ in range(4):
        h = round(float(lv.get("height") or w + play), 2)
        m, gaps, full = drawn(w, h)
        got, goal = _lip_read(m, None, w, h, **by)[1] if m is not None else {}, by["goal"]
        sf = got.get("safetyFactor", 0.0)
        if best is None or sf > 1.02 * best[0]:
            best = (sf, ({"width": w, "height": h, "basis": "the thinnest wall the process makes" if w <= min_member + 1e-9 else
                          "bending under the lighter half in a drop on its edge"}, m, gaps, full))
        elif sf:
            break
        if told or not sf or sf >= goal:
            break
        for more in np.arange(w + 0.05, 3.0 * w, 0.05):
            if sf * (more / w) ** 2 * h / float(lv.get("height") or more + play) >= 1.02 * goal:
                break
        w = round(float(more), 2)
    if told:
        best[1][0]["basis"] = "as given"
    size, m, gaps, full = best[1]
    return size, m, drawn(size["width"], size["height"], room=True)[0] if m is not None else None, gaps, full


def _lip_read(m, room, w, h, C, t, c, grid, seam, study, pkind, bars, goal, mouths=(), straps=()) -> tuple:
    """((lip, room) with every end square and no stub left, what it comes to) (lipruns.py); the lip None where nothing is left."""
    from . import lipruns
    from .joints import _material, _strengths
    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    U, V, across = grid(h)
    rows = lipruns.lines(across, U, V, w) if across is not None else []
    if not rows:
        return (m, room), {}
    joined = None
    for b in bars:
        joined = b.to_manifold() if joined is None else joined + b.to_manifold()
    got, others, stands = lipruns.finish(manifold_from_trimesh(m), [] if room is None else [manifold_from_trimesh(room)], rows, C, w, h, t + c, joined, mouths)
    mat = study.get("material", "pa12")
    st = _strengths(_material(mat[0] if isinstance(mat, list) else mat), pkind)
    seam = seam or {}
    read = lipruns.read(rows, stands, C, w, h, seam.get("force"), seam.get("at"), min(st["inPlane"], st["across"]), straps)
    read["ends"] = lipruns.ends(rows, stands, C, w, c)
    return (None if got is None else trimesh_from_manifold(got), *(trimesh_from_manifold(q) for q in others)), read


# ---------------------------------------------------------------------------
# the halves


def _components_from(study, components, base_dir):
    from .handoff import _fine_mesh_shape

    if components is None:
        components = [k for k in study.get("keepOut") or [] if k.get("insertFrom") is not None
                      or k.get("component") or k.get("connector") or k.get("installedOn")]
    out = []
    for i, c in enumerate(components):
        cid = c.get("id") or f"component-{i}"
        spec = c.get("shape") or c.get("spec")
        if isinstance(spec, str):
            spec = {"type": "mesh", "path": spec}
        spec = copy.deepcopy(spec)
        if spec.get("type") == "mesh" and base_dir and not os.path.isabs(spec["path"]):
            spec["path"] = os.path.join(base_dir, spec["path"])
        out.append({"id": cid, "spec": spec, "shape": _fine_mesh_shape(spec, None),
                    "installedOn": c.get("installedOn"), "insertFrom": None,
                    **({"connector": copy.deepcopy(c["connector"])} if c.get("connector") else {})})
    return out


def _desk(ext, cut):
    """A thin slab under the base's far face, across the lift direction."""
    lo, hi = ext.bounds()
    if cut.axis is not None:
        a, sg = cut.axis
        slo, shi = lo - 1.0, hi + 1.0
        if sg > 0:
            slo[a], shi[a] = lo[a] - 0.5, lo[a] + 0.3
        else:
            slo[a], shi[a] = hi[a] - 0.3, hi[a] + 0.5
        return {"type": "box", "min": _r(slo), "max": _r(shi)}
    (u0, u1), (v0, v1), _ = cut.footprint(ext, 1.0)
    low = float((_inside(ext) @ cut.n).min()) - 0.75
    c = 0.5 * (u0 + u1) * cut.e1 + 0.5 * (v0 + v1) * cut.e2 + (low + 0.1) * cut.n
    return {"type": "box", "center": _r(c), "size": _r([u1 - u0, v1 - v0, 0.8]),
            "axes": [_r(cut.e1, 9), _r(cut.e2, 9)]}


def _rim(ext, cut, side, width=0.4):
    """The half's slice against the cut, `width` thick: where the cover
    sits on the base."""
    if cut.axis is not None and cut.planar:
        lo, hi = ext.bounds()
        a, sg = cut.axis
        at = cut.at
        rlo, rhi = lo - 1.0, hi + 1.0
        if side == "cover":
            rlo[a], rhi[a] = (at, at + width) if sg > 0 else (at - width, at)
        else:
            rlo[a], rhi[a] = (at - width, at) if sg > 0 else (at, at + width)
        return {"type": "box", "min": _r(rlo), "max": _r(rhi)}
    return cut.band_spec(ext, side, width)


def _cut_away(h, pads, cases, min_member, base_dir) -> dict:
    """{pad id: why} for the stops (capture.py) this half's keep-outs, ways in included, leave too little of
    to push on: a face that carries its force at the goal's safety factor, and one member square at least."""
    from .spec import study_from_dict

    st = study_from_dict({**copy.deepcopy(h), "supports": [{"region": "skin"}],
                          "loadCases": [{"name": "any", "loads": [{"region": "skin", "force": [0, 0, -1.0]}]}],
                          "goal": {"safetyFactor": 1.0}}, base_dir=base_dir)
    sf = float((h.get("goal") or {}).get("safetyFactor") or 1.0)
    out = {}
    for p, case in zip(pads, cases):
        shape = next(r.shape for r in st.preserve if r.id == p["id"])
        lo, hi = (np.asarray(v, float) for v in shape.bounds())
        F = np.abs(np.asarray(case["loads"][0]["force"], float))
        n = np.maximum(np.ceil((hi - lo) / (0.1 * min_member)), 4).astype(int)
        g = np.stack(np.meshgrid(*[lo[i] + (np.arange(n[i]) + 0.5) * (hi[i] - lo[i]) / n[i] for i in range(3)],
                                 indexing="ij"), -1).reshape(-1, 3)
        left = shape.sdf(g) < 0
        by = {}
        for k in st.keep_out:
            if k.opening:                              # room the search keeps clear: it cuts nothing that is drawn
                continue
            cut_ = k.shape.sdf(g) < 0
            by[k.id] = int((cut_ & left).sum())
            left = left & ~cut_
        a = int(np.argmax(F))
        face = left.reshape(n).any(axis=a).sum() * np.prod(np.delete((hi - lo) / n, a))
        need = max(float(F.max()) * sf / st.material.strength, min_member ** 2)
        if face < need:
            out[p["id"]] = f"{max(by, key=by.get)} needs that room ({face:.1f} of {need:.1f} mm^2 left)"
    return out


def _through_mount(case, cid, comps, ids, lcs, h):
    """A plug force with no stop goes where the socket's others go: into the mount of the board it is soldered
    to, reacted by the skin it is measured against. Appends the case to `lcs`; the mount's id, or None."""
    host = next((c.get("installedOn") for c in comps if c["id"] == cid), None)
    mount = f"mount-{host}"
    like = next((lc for lc in lcs if str(lc.get("name", "")).startswith(cid + "-")
                 and any(ld.get("region") == mount for ld in lc["loads"])), None)
    if mount not in ids or like is None:
        return None
    F = np.asarray(case["loads"][0]["force"], float)
    back = [{**copy.deepcopy(ld), "force": _r(-F, 6)} for ld in like["loads"] if ld.get("region") != mount]
    lcs.append({"name": case["name"], "loads": [{"region": mount, "force": _r(F, 6)}] + back[:1]})
    for q in (h.get("goal") or {}).get("clearances") or []:
        if q.get("cases") and like["name"] in q["cases"]:
            q["cases"] = list(q["cases"]) + [case["name"]]
    return mount


def _on_wall(spec, half):
    """What passes between the halves passes where their walls meet: the skin within the slice at the cut.
    The slice alone spans the open middle too, and every cell a load touches is kept solid: a watch's back
    was a 2.4 mm slab across its whole parting plane before anything was designed (issue 173)."""
    return {"region": "skin", "shape": spec} if half.get("skin") is not None else {"shape": spec}


def _pressed_at(ext, skin, at, out, step: float = 1.0) -> np.ndarray | None:
    """Where a hand closing the halves presses for the joint at `at`: the nearest point of the outside, looked at along
    `out`, that is wall and faces the push within the friction of a fingertip (useloads), so it does not slide off. Who
    closes a case presses over each hook, where it resists: with the push spread over the whole outside, a computer's open
    frame bent 3.7 mm into its board and was made twice as heavy for it. None where nothing faces the push."""
    from .useloads import SKIN_FRICTION
    at, out = np.asarray(at, float), np.asarray(out, float) / np.linalg.norm(out)
    u = np.cross(out, np.eye(3)[int(np.argmin(np.abs(out)))])
    u /= np.linalg.norm(u)
    v = np.cross(out, u)
    lo, hi = (np.asarray(q, float) for q in ext.bounds())
    R = float(np.linalg.norm(hi - lo))
    g = np.arange(-R, R + step, step)
    A, B = (q.ravel() for q in np.meshgrid(g, g))
    near = np.argsort(np.hypot(A, B), kind="stable")
    top = float(max((np.array([x, y, z]) - at) @ out for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])))
    T = np.arange(top + 0.5, -0.5, -0.25)                     # from outside the product in, no further than the joint
    for i in range(0, len(near), 400):
        k = near[i:i + 400]
        Q = at + A[k, None] * u + B[k, None] * v
        inside = np.all((Q + top * out > lo - R) & (Q + top * out < hi + R), 1)
        P = Q[:, None] + T[None, :, None] * out
        d = ext.sdf(P.reshape(-1, 3)).reshape(P.shape[:2]) <= 0
        hit = inside & d.any(1)
        if not hit.any():
            continue
        S = P[hit, np.argmax(d[hit], 1)]
        e = 0.3
        N = np.stack([ext.sdf(S + e * a) - ext.sdf(S - e * a) for a in np.eye(3)], 1)
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        ok = (N @ out >= 1.0 / math.hypot(1.0, SKIN_FRICTION)) & (skin.sdf(S - 0.3 * out) <= 0.0)
        if ok.any():
            return S[int(np.argmax(ok))]
    return None


def _acts_at(ld: dict, study: dict, ext, base_dir) -> np.ndarray | None:
    """The point a load's force goes through: `at` where it is given, else the middle of what it acts on (the
    skin within its shape, a drawn region, or its shape)."""
    from .shapes import shape_from_spec
    if ld.get("at") is not None:
        return np.asarray(ld["at"], float)
    spec, skin = ld.get("shape"), ld.get("region") == "skin"
    if spec is None:
        spec = next((p.get("shape") for p in list(study.get("preserve") or []) + list(study.get("keepOut") or [])
                     if p.get("id") == ld.get("region")), None)
    if spec is None:
        return None
    try:
        P = _samples(shape_from_spec(spec, base_dir), 0.5, 20000)
    except Exception:  # noqa: BLE001
        return None
    if skin or ld.get("region") is None:
        sk = study.get("skin")
        t = float(sk["thickness"] if isinstance(sk, dict) else sk or 1.0)
        e = ext.sdf(P)
        on = (e <= 0) & (e >= -t)
        P = P[on] if on.any() else P
    return P.mean(axis=0) if len(P) else None


def _region_side(spec, cut, base_dir):
    from .shapes import shape_from_spec
    try:
        P = _samples(shape_from_spec(spec, base_dir), 0.6, 2000)
    except Exception:  # noqa: BLE001
        return "both"
    up = float(np.mean(cut.phi(P) > 0))
    return "cover" if up > 0.95 else "base" if up < 0.05 else "both"


def _share(ld: dict, side: str, halves: dict, study: dict, ext, base_dir) -> tuple:
    """How much of a load bearing on both halves is this one's: the part of the skin it covers that is this
    half's (an even pressure). Returns (share, where this half's acts, where the rest does)."""
    from .shapes import shape_from_spec
    at = _acts_at(ld, study, ext, base_dir)
    if ld.get("shape") is None or ld.get("region") not in (None, "skin"):
        return 1.0, at, at
    try:
        P = _samples(shape_from_spec(ld["shape"], base_dir), 0.5, 20000)
    except Exception:  # noqa: BLE001
        return 1.0, at, at
    sk = study.get("skin")
    t = float(sk["thickness"] if isinstance(sk, dict) else sk or 1.0)
    e = ext.sdf(P)
    P = P[(e <= 0) & (e >= -t)]
    here = halves[side].sdf(P) <= 0 if len(P) else np.zeros(0, bool)
    there = halves["cover" if side == "base" else "base"].sdf(P) <= 0 if len(P) else here
    n, m = int(here.sum()), int((there & ~here).sum())
    if not n or not m:
        return 1.0, at, at
    if ld.get("at") is not None:
        return n / (n + m), at, at
    return n / (n + m), P[here].mean(0), P[there & ~here].mean(0)


def _load_force(ld) -> np.ndarray:
    """The net force of one load entry, N: a force, or a carried mass's
    weight x dynamic factor along its gravity."""
    if ld.get("force") is not None:
        f = np.asarray(ld["force"], float)
        return f if f.shape == (3,) else np.zeros(3)
    if ld.get("mass") is not None:
        g = ld.get("gravity", "-z")
        if isinstance(g, str):
            k = g.strip().lower()
            k = k if k[:1] in "+-" else "+" + k
            v = np.zeros(3)
            v["xyz".index(k[1])] = 1.0 if k[0] == "+" else -1.0
        else:
            v = np.asarray(g, float)
            v = v / max(np.linalg.norm(v), 1e-12)
        return 9.81 * float(ld["mass"]) * float(ld.get("dynamic", 1.0)) * v
    return np.zeros(3)


def _halves_under(P, halves: dict, ext, reach: float) -> set:
    """The halves a load or support at sample points P bears on: those with
    material under it at least `reach` deep (half a cell). Being on a
    half's side of the cut is not enough: a press on the top skin near a
    tilted seam can reach the base only in a sliver thinner than a cell, or
    in the air above it, and a load there touches no cell of the base. With
    no half that deep, the one it reaches furthest into."""
    e = ext.sdf(P)
    depth = {k: float(np.maximum(h.sdf(P), e).min()) for k, h in halves.items()}
    deep = {k for k, d in depth.items() if d <= -reach}
    return deep or {min(depth, key=depth.get)}


def apply_split(study: dict, split: dict | None = None, components: list | None = None,
                out_dir: str = "loadpath-split", base_dir: str | None = None, mounting: dict | None = None) -> dict:
    """Cut a study's exterior into a base and a cover, with the lip, screw
    posts and snaps between them. See the module docstring and `loadpath
    schema split`.

    study: an ordinary study whose designSpace is the exterior, with a
    `skin` (the exterior that is kept). split: the split block (default
    study["split"]). components: [{id, shape, installedOn?}] (default: the
    study's keep-outs that carry an insertFrom). Writes the lip meshes to
    <out_dir>/cad/ and returns {"studies": {"base", "cover"}, "report"}."""
    t0 = time.time()
    study = copy.deepcopy(study)
    split = copy.deepcopy(split if split is not None else study.get("split") or {})
    study.pop("split", None)
    if study.get("skin") is None:
        raise ValueError("a split shell keeps the exterior: the study needs a skin (its wall, mm)")
    skin = study["skin"] if isinstance(study["skin"], dict) else {"thickness": float(study["skin"])}
    t = float(skin["thickness"])
    ext, ext_specs = _exterior(study, base_dir)
    bare = _Bare(ext, skin, base_dir) if any(isinstance(q, dict) and q.get("rim") for q in skin.get("openings") or []) else ext
    comps = _components_from(study, components, base_dir)
    comp_ids = {c["id"] for c in comps}
    given = dict(split.get("componentsIn") or {})
    bad = [k for k in given if k not in comp_ids]
    if bad:
        raise ValueError(f"split.componentsIn names {bad}, which are not components ({sorted(comp_ids)})")
    tol = float(split.get("pathTolerance", 0.25))
    from .shapes import shape_from_spec
    avoid = [shape_from_spec(s, base_dir) for s in split.get("avoid") or []]
    # a push pad's plunger hangs from the face that is pressed: the cut goes past its tip
    moved = ((study.get("switch") or {}).get("output") or {}).get("region")
    split["_onePiece"] = [(p["id"], _samples(shape_from_spec(p["shape"], base_dir), 0.5, 3000))
                          for p in study.get("preserve") or [] if moved and p.get("id") == moved]
    order = list(split["assembly"]) if split.get("assembly") else None          # none given: each cut finds its own
    capture = _capture_prep(comps, ext, split, base_dir)
    from .fits import _process_of
    pkind, build, _holes = _process_of(study)
    from .spec import PROCESSES
    min_member = float(study.get("minMember") or (PROCESSES.get(pkind, {}).get("minFeature") or 0.8))
    warnings = []
    from .processcheck import RULES, rules_for
    from .spec import skin_openings
    mat_ = study.get("material", "pa12")
    strips = {"need": rules_for(pkind, mat_[0] if isinstance(mat_, list) else mat_)["minWall"] if pkind in RULES else min_member,
              "openings": [(o_.get("id") or f"openings[{k}]", c_) for k, o_ in enumerate(
                  (study["skin"].get("openings") or []) if isinstance(study.get("skin"), dict) else [])
                           if not o_.get("rim") for c_ in skin_openings([o_], ext, base_dir)]}
    # (a brief may ask for thinner members than the process forms as walls: the lip is one, a bar in it too)
    from .dfm_reference import limits
    lip_wall = max(min_member, strips["need"], (limits(pkind) or {}).get("minWall", 0.0))

    # the cut
    normal = split.get("normal", "auto")
    sv_ = split.get("screws")
    if isinstance(sv_, dict) and sv_.get("from") and normal in (None, "auto"):
        # screws go in through the base's far face: the cut is across that axis
        fa_, fs_ = _axis(sv_["from"])
        normal = _name(fa_, -fs_)
    drilled = {}
    if isinstance(sv_, dict) and sv_.get("from") and mounting:
        drilled = _drilled(comps, mounting, sv_)
        for cid, way in _from_the_front(drilled, comps, ext, skin, sv_, tol, base_dir).items():
            if given.get(cid, "cover") == "cover":
                given[cid] = "cover"
                next(c for c in comps if c["id"] == cid).update(insertFrom=way, fixed=True)
    given_cut = None
    if split.get("seam"):
        seam = split["seam"]
        given_cut = _seam_cut(ext, normal, seam.get("points") if isinstance(seam, dict) else seam)
    elif split.get("steps"):
        if normal in (None, "auto") or split.get("at") is None:
            raise ValueError("split.steps needs normal and at: the cut's level away from the steps")
        given_cut = _stepped_cut(ext, normal, float(split["at"]), split["steps"],
                                 float(split.get("stepWidth", 0.5)), base_dir)
    elif split.get("at") is not None and normal not in (None, "auto"):
        given_cut = _cut_plane(normal, float(split["at"]))
    if given_cut is not None:
        cut = _check_cut(ext, skin, t, comps, given_cut, given, tol, avoid, order, base_dir, capture=capture,
                         split=split, **strips)
        if normal in (None, "auto") and cut.get("ok"):
            # a seam's own plane: the half holding the components is the base
            w_ = cut.get("componentsIn") or {}
            if sum(v == "cover" for v in w_.values()) > sum(v == "base" for v in w_.values()):
                c2 = _check_cut(ext, skin, t, comps, given_cut.flipped(), given, tol, avoid, order, base_dir,
                                capture=capture, split=split, **strips)
                if c2.get("ok"):
                    cut = c2
        rows = [cut]
        how = "as given"
        if not cut.get("ok"):
            warnings.append(f"the given cut does not work: {cut.get('why')}")
    else:
        levels = [float(split["at"])] if split.get("at") is not None else None
        mode = split.get("search", "all")
        if mode not in ("all", "flat"):
            raise ValueError("split.search is 'all' (default: flat, tilted, stepped, silhouette and crease cuts) "
                             "or 'flat' (axis planes only)")
        hidden = [shape_from_spec(s_, base_dir) for s_ in split.get("hidden") or []]
        cut, rows = _search(ext, skin, t, comps, given, tol, avoid, order, normal, levels,
                            curved=mode == "all", pkind=pkind, hidden=hidden,
                            avoid_specs=list(zip(split.get("avoid") or [], avoid)), base_dir=base_dir,
                            capture=capture, split=split, **strips)
        how = "searched"
        if cut is None:
            raise ValueError("no cut (flat, tilted, stepped or curved) separates the halves with every component able to go in: "
                             + "; ".join(sorted({str(r.get('why')) for r in rows})[:6]))
    def _joints(cut, square=False):
        """Place the screws and snaps for a cut; returns what the rest needs. square: hooks that hold a cell in keep square backs all
        the same, where sloped ones did not hold the seam."""
        warnings = []
        wanted = 0
        r_ring = r_sleeve = 0.0
        C = cut["_cut"]
        n = C.n
        where = cut.get("componentsIn") or _assign(comps, C, given)

        # the sites round the inner wall
        o, u, w, s, total = _site_frames(ext, C, t)
        frames = [_Frame(o[i], u[i], w[i], n) for i in range(len(o))]
        # clearances: wide enough that two faces, each off by the process's
        # band, still clear by RSS; drawn wider by the gap bias
        size = float(np.max(np.subtract(*ext.bounds()[::-1])))
        tolj = joint_tolerance(_holes, build, n, size)
        c_base = 0.25 if pkind == "fdm" else 0.2
        worst_case = split.get("stackup", "rss") == "worst"
        if split.get("stackup", "rss") not in ("rss", "worst"):
            raise ValueError("split.stackup is 'rss' (default) or 'worst'")
        k2 = 2.0 if worst_case else math.sqrt(2)
        c_target = float(split["clearance"]) if split.get("clearance") is not None else \
            max(c_base, round(k2 * tolj["face"] + 0.05, 2))
        c_fit = c_target + tolj["bias"]
        gap_stack = _stack(c_target, {"thisFace": tolj["face"], "otherFace": tolj["face"]})
        gap_stack["drawn"] = round(c_fit, 3)
        gap_stack["holds"] = _verdict(gap_stack, tolj["repeat"])
        if gap_stack["rss"] < 0:
            warnings.append(f"split.clearance {c_target:g} mm is under the process's RSS band "
                            f"({math.sqrt(2) * tolj['face']:.2f} mm): the lip and snaps may bind")
        margin = float(split.get("margin", 0.5))

        # screws
        screws_v = split.get("screws", False)
        screws = []
        exterior_changes = []
        taken = []
        if screws_v:
            from .fasteners import METRIC
            sc = dict(screws_v) if isinstance(screws_v, dict) else {}
            if not sc.get("from"):
                raise ValueError("split.screws.from names the face the screws go in through (e.g. '-z'): a screw "
                                 "needs a hole in the exterior, and only the designer can say where one may go")
            if float(_vec_of(sc["from"]) @ -n) < 0.7:
                raise ValueError(f"split.screws.from must be the base's far face, toward {C.name(-1)}, for a cut "
                                 f"lifting off toward {C.name()}")
            size = sc.get("size", "M2")
            if size not in METRIC:
                raise ValueError(f"split.screws.size must be one of {sorted(METRIC)}")
            hole, head = METRIC[size]
            nominal = hole / 1.1
            r_ring = 0.5 * head + max(1.0, 0.15 * nominal)
            insert = sc.get("insert")
            r_hole_c = 0.5 * float(insert) if insert else 0.42 * nominal
            r_sleeve = (0.5 * float(insert) if insert else 0.5 * nominal) + max(1.5, 0.35 * nominal)
            tl = float(sc.get("threadLength", 2.5 * nominal if not insert else max(4.0, 1.5 * float(insert))))
            head_h = float(sc.get("headHeight", nominal))
            inset = max(r_ring, r_sleeve) + 0.2
            # room for the head and a print's shrinkage (4.8 mm for M2; DIN 974-1 bores about 4.4), not the seat's width:
            # at 5.8 a watch's screw holes left 0.5 mm of wall, torn, to the groove its strap sits in
            r_pocket = 0.5 * head + 0.5
            feas = np.zeros(len(o), bool)
            info = [None] * len(o)
            ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            max_in = float(sc.get("maxInset", 12.0))

            def screw_site(f, ins):
                cpt = f.p(ins, 0.0, 0.0)
                down = _ray_exit(ext, cpt, -n, 200.0)
                if down is None or down < head_h + 3.0:
                    return None
                up = _ray_exit(ext, cpt, n, 200.0)
                if up is None or up < tl + t + 0.5:
                    return None
                ring = np.outer(np.cos(ang), f.u) + np.outer(np.sin(ang), f.w)
                levels = np.linspace(-tl, down - head_h - 0.3, 12)      # along -n from the cut (S), to the seat
                bore = np.vstack([cpt + (0.5 * hole + 0.8) * ring - lv * n for lv in levels])
                if (ext.sdf(bore) > -0.6).any():
                    return None
                # the head's counterbore is walled round for the lower half of
                # the head at least; a round side may fall away above that
                pocket = np.vstack([cpt + (r_pocket + 0.8) * ring - lv * n
                                    for lv in np.linspace(down - head_h - 0.3, down - 0.5 * head_h - 0.3, 3)])
                if (ext.sdf(pocket) > -0.2).any():
                    return None
                col = np.vstack([cpt + r * ring - lv * n for r in (0.0, 0.5 * r_ring, r_ring) for lv in levels])
                if not _comp_clear(comps, col, margin):
                    return None
                return cpt, down, up, ins

            for i, f in enumerate(frames):
                if i % 2:
                    continue
                # against the wall if it can be; further in where the face
                # curves up to the wall (a rounded bottom edge)
                for ins in np.arange(inset, inset + max_in + 1e-9, 1.0):
                    got = screw_site(f, float(ins))
                    if got is not None:
                        feas[i] = True
                        info[i] = got
                        break
            count = sc.get("count", "auto")
            k = max(2, int(round(total / 90.0))) if count == "auto" else int(count)
            fit = sc.get("fit", "normal")
            # through the board's own holes first: they need no wall
            for cid, found in drilled.items():
                got_, why_ = _board_sites(cid, found, comps, where, cut.get("paths") or {}, ext, n, t, c_target, margin,
                                          _thread_holds, sc, study, pkind)
                for g in got_:
                    sid = f"screw-{len(screws) + 1}"
                    i = int(np.argmin(np.linalg.norm((o - g["at"]) - ((o - g["at"]) @ n)[:, None] * n, axis=1)))
                    screws.append({"id": sid, "site": i, "at": _r(g["at"], 3), "size": size,
                                   "inset": round(float((g["at"] - o[i]) @ u[i]), 2), "through": cid, "threadIn": g["threadIn"],
                                   "holds": g["holds"],
                                   "base": {"id": sid, "size": size, "seat": _r(g["seat"]), "direction": C.name(),
                                            "grip": round(g["grip"], 3), "end": "face", "headOn": "this",
                                            "counterbore": round(2 * r_pocket, 3), "fit": fit},
                                   "cover": None if g["threadIn"] != "cover" else {
                                       "id": sid, "size": size, "seat": _r(g["top"]), "direction": C.name(), "grip": 0.0,
                                       "end": "thread", "headOn": "mating", "threadLength": round(g["thread"], 3),
                                       **({"insert": float(insert)} if insert else {})},
                                   "hole": {"face": sc["from"], "at": _r(g["bottom"], 3), "diameter": round(2 * r_pocket, 2),
                                            "depth": round(head_h + 0.3, 2)}})
                    exterior_changes.append({"what": f"{sid} counterbore", "face": sc["from"], "at": _r(g["bottom"], 2),
                                             "diameter": round(2 * r_pocket, 2), "depth": round(head_h + 0.3, 2),
                                             "allowedBy": "split.screws.from"})
                    taken.append(i)
                if why_:
                    warnings.append(f"{cid}'s holes: " + why_)
            if screws:
                now_ = _seam_load(mounting, where, ext, t, study, C)
                row_ = _seam_row(now_, [q["at"] for q in screws], [q["holds"]["strength"] for q in screws], n, o, study) if now_ else None
                done = (row_["ok"] if row_ else len(screws) >= 2) if count == "auto" else len(screws) >= k
                k = 0 if done else max(k - len(screws), 1)
            wanted += k + len(screws)
            pick = _spread(feas, s, total, k, taken, 2 * r_pocket if taken else 0.0) if k else []
            kk = k
            while pick is None and kk > 1:
                kk -= 1
                pick = _spread(feas, s, total, kk, taken, 2 * r_pocket if taken else 0.0)
            pick = pick or []
            if len(pick) < k:
                warnings.append(f"room for {len(pick)} of {k} screws along the wall (feasible sites: {int(feas.sum())}): "
                                "a smaller size, or a cut where the wall runs deeper, fits more")
            for i in pick:
                cpt, down, _up, ins_used = info[i]
                sid = f"screw-{len(screws) + 1}"
                bottom = cpt - down * n
                seat = bottom + (head_h + 0.3) * n
                grip = float((cpt - seat) @ n)
                screws.append({"id": sid, "site": int(i), "at": _r(cpt, 3), "size": size, "inset": round(ins_used, 2),
                               "base": {"id": sid, "size": size, "seat": _r(seat), "direction": C.name(),
                                        "grip": round(grip, 3), "end": "face", "headOn": "this",
                                        "counterbore": round(2 * r_pocket, 3), "fit": fit},
                               "cover": {"id": sid, "size": size, "seat": _r(cpt), "direction": C.name(),
                                         "grip": 0.0, "end": "thread", "headOn": "mating",
                                         "threadLength": round(tl, 3),
                                         **({"insert": float(insert)} if insert else {})},
                               "hole": {"face": sc["from"], "at": _r(bottom, 3), "diameter": round(2 * r_pocket, 2),
                                        "depth": round(head_h + 0.3, 2)}})
                exterior_changes.append({"what": f"{sid} counterbore", "face": sc["from"], "at": _r(bottom, 2),
                                         "diameter": round(2 * r_pocket, 2), "depth": round(head_h + 0.3, 2),
                                         "allowedBy": "split.screws.from"})
                taken.append(i)
            _ = r_hole_c

        # snaps
        snaps_v = split.get("snaps", {} if not screws else False)
        snaps, ring = [], None
        if snaps_v is not False and snaps_v is not None:
            sv = dict(snaps_v) if isinstance(snaps_v, dict) else {}
            across = bool(pkind == "fdm" and build is not None and abs(float(np.asarray(build) @ n)) > 0.7)
            allow = snap_allowable(study.get("material", "pla"), pkind, across_layers=across,
                                   repeated=bool(sv.get("repeated", False)))
            E = allow["E"]

            def allow_in_plane():
                # a lip snap bends along the wall, within the layers
                return snap_allowable(study.get("material", "pla"), pkind, repeated=bool(sv.get("repeated", False)))
            # the barb's catch on the ledge (undercut less the gap) moves with
            # the hook's and the ledge's faces, the barb's own size, and how
            # far the lip lets the halves shift: size the beam for the most
            # it bends (RSS) and the undercut for the least it catches
            # the lip locates the halves to its clearance (without one the
            # snaps' own side gaps do, which are the same)
            band = {"hookFace": tolj["face"], "ledgeFace": tolj["face"], "lipPlay": c_target,
                    "barbSize": 0.5 * (float((_holes or {}).get("tol", 0.0))
                                       + float((_holes or {}).get("tolPerMm", 0.0)) * 1.0)}
            rss_u = sum(band.values()) if worst_case else math.sqrt(sum(v * v for v in band.values()))
            y_min = c_target + rss_u + 0.35
            y = float(sv.get("undercut", max(0.8, round(y_min, 2))))
            band["barbSize"] = 0.5 * (float((_holes or {}).get("tol", 0.0)) + float((_holes or {}).get("tolPerMm", 0.0)) * y)
            catch = _stack(y - c_target, band)
            catch["holds"] = ("catches at worst case" if catch["worst"] > 0.1 else
                              "catches by RSS; at worst case it may slip: a larger undercut, or a tuned printer"
                              if catch["rss"] > 0.1 else "may not catch: increase the undercut")
            if catch["rss"] <= 0.1:
                warnings.append(f"snap undercut {y:g} mm leaves {catch['rss']:.2f} mm of catch by RSS after the "
                                "process band and the lip's play: increase split.snaps.undercut")
            defl = (y - c_target) + (catch["nominal"] - catch["worst" if worst_case else "rss"])
            defl_worst = (y - c_target) + (catch["nominal"] - catch["worst"])
            tb = float(sv.get("thickness", max(min_member, 1.2)))
            b = float(sv.get("width", 6.0))
            lead, back = float(sv.get("leadAngle", 30.0)), float(sv.get("returnAngle", 90.0))
            # the corner at its root, on the side that stretches, is round: what is left of its notch counts in the strain
            # (snaproot.py). No rounder than the hook stands off the other half's wall, which comes up beside it
            round_ = lambda t_: min(float(sv.get("rootRadius", ROOT * t_)), y)
            L_req = math.sqrt(1.5 * tb * defl * rise(round_(tb) / tb) / allow["strain"]) * 1.1
            L = float(sv.get("length", max(L_req, 4.0)))
            S = {"target": c_target, "least": max(catch["rss"], 0.0), "thickness": tb, "width": b, "undercut": y, "clearance": c_fit, "length": L, "leadAngle": lead, "round": round_(tb),
                 "ledge": float(sv.get("ledge", max(1.5, min_member))), "root": float(sv.get("root", 2.0)),
                 "anchor": max(0.3, min(1.0, t - 0.3)), "play": 0.05, "room": float(sv.get("room", 0.5)),
                 "returnAngle": back, "E": E, "pushFactor": float(allow.get("pushFactor") or 1.0)}
            own_back = "returnAngle" not in sv and sv.get("form", "auto") in ("auto", "hook") and not square and not screws \
                and _cell_inside(mounting) and _seam_load(mounting, where, ext, t, study, C) is not None
            if own_back:
                # the cell wears out before the case: the steepest back that slides off before the hook breaks, if the seam holds on it
                for a_ in range(60, 29, -5):
                    S_ = {**S, "returnAngle": float(a_)}
                    most_ = _slides_off(S_, defl, study.get("material", "pa12"))[1]
                    if most_ is not None and most_ <= _snap_holds(S_, _snap_geometry(S_), study, pkind, across)["breaks"]:
                        S, back = S_, float(a_)
                        break
            g0 = _snap_geometry(S)
            holes_ = _wall_holes(skin, ext, base_dir)

            def feasible(fr, max_shift):
                feas = np.zeros(len(fr), bool)
                walls = [None] * len(fr)
                depth_need = L + g0["hb"] + S["room"]
                hl = S["ledge"] + S["play"]
                run = np.arange(1.5, float(np.ptp(np.array(ext.bounds()) @ np.abs(n))), 1.5)
                Sl = np.linspace(-S["root"], depth_need, 28)
                for i, f in enumerate(fr):
                    # (as deep as it can be with the hook moved in as far as allowed)
                    dn = max((v for v in (_ray_exit(ext, f.p(y + c_fit + tb + q, 0.0, 0.0), -f.n, 200.0)
                                          for q in (0.0, max_shift)) if v is not None), default=None)
                    upn = _ray_exit(ext, f.p(y + c_fit + tb, 0.0, 0.0), f.n, 200.0)
                    if dn is None or dn < depth_need + t + 0.3 or upn is None or upn < S["root"] + t:
                        continue
                    if not C.planar:
                        # the seam runs level across the hook (not on a step's climb)
                        hw_ = 0.5 * b + 1.0 + c_fit
                        span = C.h(np.stack([f.o + k_ * hw_ * f.w for k_ in (-1.0, 0.0, 1.0)]))
                        if float(np.ptp(span)) > 0.25:
                            continue
                    prof = _wall_profile(ext, f, t, Sl)
                    if not np.isfinite(prof).all():
                        continue

                    def rng(s0, s1, fn):
                        m_ = (Sl >= s0 - 0.3) & (Sl <= s1 + 0.3)
                        return float(fn(prof[m_]))
                    shift = max(0.0, rng(0.0, L + g0["hb"], np.max))
                    if shift > max_shift:
                        continue
                    low = L + _lets_go(S) * (y + c_fit)              # (a sloped ledge reaches further down at the wall)
                    wall = {"shift": shift, "root": rng(-S["root"], 0.0, np.min), "ledge": rng(L - hl, low, np.min),
                            "above": rng(0.0, L - hl, np.max), "below": rng(L, depth_need, np.max)}
                    g = _snap_geometry(S, wall)
                    barb = f.box_points(*g["barb"], k=3)
                    if (ext.sdf(barb) > -(t + 0.5 * c_fit)).any():
                        continue
                    # the ledge and the root reach into the skin, not through it
                    def anchored(g, nm, share):
                        bx = g[nm]
                        u0 = bx[0][0] + 0.1
                        d = ext.sdf(f.box_points((u0, u0), bx[1], bx[2], k=5))
                        return not (d > -0.15).any() and float((d >= -t - 0.05).mean()) >= share
                    if not all(anchored(g, nm, 1.0) for nm in ("ledge", "root")):
                        # on a wall that leans (a round grip) a block that
                        # starts in the skin at one end comes out of the
                        # exterior at the other: start it where it stays
                        # inside, standing on the wall over half its height
                        wall = {**wall, "root": rng(-S["root"], 0.0, np.max), "ledge": rng(L - hl, low, np.max)}
                        g = _snap_geometry(S, wall)
                        if not all(anchored(g, nm, 0.5) for nm in ("ledge", "root")):
                            continue
                    # and on a wall that is there: behind an open front the outside alone said yes, and a desktop case had two
                    # ledges in the air, 1 mm behind its front (2027-01-02)
                    foot = np.vstack([f.box_points((-0.5 * t, -0.5 * t), *g[nm][1:3], k=5) for nm in ("ledge", "root")])
                    if any((np.asarray(h_.sdf(foot)) < 0.5).any() for h_ in holes_):
                        continue
                    pts = np.vstack([f.box_points(*g[k], k=4) for k in ("beam", "barb", "roomAbove", "roomBeside",
                                                                      "roomBelow")])
                    # and out of every part's way: the hook meets what lies
                    # further along its half's own direction as the parts go
                    # in and the halves close, the ledge what lies the other
                    # way (the remote's cover had its hooks in the board's
                    # way in, and the board's keep-out cut them off)
                    hook = np.vstack([f.box_points(*g[k], k=3) for k in ("beam", "barb", "root")])
                    way = np.vstack([hook + q * f.n for q in run] + [f.box_points(*g["ledge"], k=3) - q * f.n for q in run])
                    if _comp_clear(comps, pts, margin) and (ext.sdf(pts) < -t + 0.05).all() \
                            and _comp_clear(comps, way, 0.5 * c_fit):
                        feas[i] = True
                        walls[i] = wall
                return feas, walls

            # the hook hangs from the cover into the base, or stands up from the
            # base into the cover: whichever half has straight wall enough
            on = sv.get("on", "auto")
            if on not in ("auto", "cover", "base"):
                raise ValueError("split.snaps.on is 'cover', 'base' or 'auto'")
            sides = ["cover", "base"] if on == "auto" else [on]
            best_side, feas, snap_frames, snap_walls = None, None, None, None
            # a hook stands further in where the wall curves in below the cut
            # (a round grip): only as far as it has to
            for far in ([float(sv["maxShift"])] if sv.get("maxShift") is not None else [3.0, 5.0, 7.0]):
                for sd in sides:
                    fr = frames if sd == "cover" else [_Frame(f.o, f.u, np.cross(-n, f.u), -n) for f in frames]
                    fs, wl = feasible(fr, far)
                    if best_side is None or fs.sum() > feas.sum():
                        best_side, feas, snap_frames, snap_walls = sd, fs, fr, wl
                if _spread(feas, s, total, 2, taken, 0.5 * b + 3.0):
                    break
            count = sv.get("count", "auto")
            keep = 0.5 * b + (max(r_ring, r_sleeve) if screws else 0.0) + 3.0
            seam = _seam_load(mounting, where, ext, t, study, C)
            if count == "auto":
                k = 2 * max(1, int(round(total / (180.0 if screws else 100.0))))
                if seam and not screws:
                    # and enough of them for what pulls the halves apart
                    k = max(k, int(math.ceil(seam["force"] / _snap_holds(S, g0, study, pkind, across)["each"])))
            else:
                k = int(count)
            wanted += k

            def most(feas_, k_, b_):
                kp = 0.5 * b_ + (max(r_ring, r_sleeve) if screws else 0.0) + 3.0
                got = _spread(feas_, s, total, k_, taken, kp)
                while got is None and k_ > 1:
                    k_ -= 1
                    got = _spread(feas_, s, total, k_, taken, kp)
                return got
            pick = most(feas, k, b)
            if seam and not screws and pick and sv.get("width") is None:
                # room for fewer than the load asks: wider hooks (the strain
                # does not change with width, the strength does), then thicker
                # ones, longer to keep their strain; each step only if the
                # seam is stronger for it, sites lost included
                def strength(sites, S_, g_):
                    if not sites:
                        return -1.0
                    h_ = [_snap_holds(S_, g_, study, pkind, across)["strength"]] * len(sites)
                    return _seam_row(seam, [frames[i].o for i in sites], h_, n, o, study)["safetyFactor"]
                goal_ = float((study.get("goal") or {}).get("safetyFactor") or 2.0)
                now = strength(pick, S, g0)
                free = sv.get("thickness") is None and sv.get("length") is None
                stepped = True
                while now < goal_ and stepped:
                    stepped = False
                    for b1, tb1 in ((b + 1.0, tb), (b, round(tb + 0.2, 3)), (b + 1.0, round(tb + 0.2, 3))):
                        if b1 > 14.0 or tb1 > 2.4 or (tb1 != tb and not free):
                            continue
                        was = (b, tb, L, S, g0, feas, snap_walls, pick)
                        if tb1 != tb:
                            L = max(math.sqrt(1.5 * tb1 * defl * rise(round_(tb1) / tb1) / allow["strain"]) * 1.1, 4.0)
                        b, tb = b1, tb1                # feasible() reads the hook it is checking
                        S = {**S, "width": b, "thickness": tb, "length": L, "round": round_(tb)}
                        g0 = _snap_geometry(S)
                        feas, snap_walls = feasible(snap_frames, far)
                        pick = most(feas, k, b)
                        then = strength(pick, S, g0)
                        if then > now + 1e-6:
                            now, stepped = then, True
                            break
                        b, tb, L, S, g0, feas, snap_walls, pick = was
            if not pick:
                warnings.append("no room for a snap along the inner wall at this cut (depth, a curving wall, or "
                                "components in the way)")
                pick = []
            calc = snap_cantilever(L, tb, b, defl, E, lead, back)
            notch = rise(S["round"] / tb)
            calc = {**calc, "strain": calc["strain"] * notch}
            worst_strain = 1.5 * tb * defl_worst / L ** 2 * notch
            if allow.get("pushFactor"):
                # the card's snap ladder pushed this much of the formula's force
                calc = {**calc, **{k: None if calc[k] is None else calc[k] * allow["pushFactor"]
                                   for k in ("push", "pull")}}
            for j, i in enumerate(pick):
                # the lip stands off 0.5 mm further (below): the pocket is as wide as that where the wall runs straight enough
                f_, wide = snap_frames[i], {**S, "mouth": 0.5 if split.get("lip", {}) not in (False, None) else 0.0}
                g_ = _snap_geometry(wide, snap_walls[i])
                q_ = np.vstack([f_.box_points(*g_[k], k=4) for k in ("roomAbove", "roomBeside", "roomBelow", "ledge")])
                fits_ = (ext.sdf(q_[:-64]) < -t + 0.05).all() and (ext.sdf(q_[-64:]) < -0.15).all() and _comp_clear(comps, q_, margin)
                sh = _snap_shapes(f_, wide if fits_ else S, snap_walls[i],
                                  ext, t, lambda q: _comp_clear(comps, q, margin))
                snaps.append({"id": f"snap-{j + 1}", "site": int(i), "at": _r(frames[i].o, 3), "hookOn": best_side,
                              "inward": _r(frames[i].u, 4), "shapes": sh, "n": snap_frames[i].n,
                              "shift": round(snap_walls[i]["shift"], 3)})
                taken.append(i)
            snap_summary = {"count": len(pick), "hookOn": best_side, "length": round(L, 2), "thickness": tb, "width": b, "undercut": y,
                            "deflection": round(defl, 3), "deflectionWorst": round(defl_worst, 3),
                            "strainWorst": round(worst_strain, 5), "rootRadius": round(S["round"], 3), "rootRise": round(notch, 3),
                            "catch": catch, "leadAngle": lead, "returnAngle": back,
                            "barbHeight": round(g0["hb"], 2), "strain": round(calc["strain"], 5),
                            "allowable": round(allow["strain"], 5), "allowableBasis": allow["basis"],
                            "acrossLayers": across, "ok": calc["strain"] <= allow["strain"] * 1.0001,
                            "deflectionForce": round(calc["deflectionForce"], 2),
                            "push": None if calc["push"] is None else round(calc["push"], 2),
                            "pull": None if calc["pull"] is None else round(calc["pull"], 2),
                            "holds": "until the ledge or hook breaks (square return)" if calc["pull"] is None
                            else f"{calc['pull']:.1f} N each"}
            if _lets_go(S) and snap_summary["count"]:
                # what opening it takes, at the most it rubs and the most it catches, and whether the hook is still whole then
                most, breaks = _slides_off(S, defl, study.get("material", "pa12"))[1], _snap_holds(S, g0, study, pkind, across)["breaks"]
                snap_summary["opening"] = {"least": round(_slides_off(S, S["least"], study.get("material", "pa12"))[0] or breaks, 1),
                                           "most": None if most is None else round(most, 1), "breaksAt": round(breaks, 1),
                                           "ok": bool(most is not None and most <= breaks)}
                if not snap_summary["opening"]["ok"]:
                    warnings.append(f"hooks with a {back:g} degree back may break before they let go: one breaks at {breaks:.0f} N, and sliding it "
                                    + ("off is locked by friction" if most is None else f"off takes up to {most:.0f} N")
                                    + " at the most its plastic may rub. A lower split.snaps.returnAngle opens more easily and holds less")
            if across:
                warnings.append("the snap beams run along the FDM build direction: they bend across layers. Print the "
                                "halves on their sides, or use SLS/MJF, for full strength")
            if not snap_summary["ok"]:
                warnings.append(f"snap strain {100 * calc['strain']:.2f}% is over the allowance "
                                f"{100 * allow['strain']:.2f}%: lengthen, thin or reduce the undercut")
        else:
            snap_summary = None
        seam_row = None
        seam = _seam_load(mounting, where, ext, t, study, C)
        if seam:
            pts, holds = [], []
            if snaps:
                h1 = _snap_holds(S, g0, study, pkind, across)
                pts += [sn["at"] for sn in snaps]
                holds += [h1["strength"]] * len(snaps)
            if screws:
                h2 = _thread_holds(sc, tl, nominal, study, pkind)
                pts += [q["at"] for q in screws]
                holds += [(q.get("holds") or h2)["strength"] for q in screws]
            seam_row = _seam_row(seam, pts, holds, n, o, study)
            if snap_summary and own_back and back < 89.0 and not (snaps and seam_row["ok"] and snap_summary["opening"]["ok"]):
                return _joints(cut, square=True)
            if screws_v and not pts:
                seam_row["why"] = (f"nothing holds the halves together: no {size} screw from {sc['from']} found room (a column "
                                   f"{2 * r_ring:.1f} mm wide and {head_h + 3.0 + tl + t + 0.5:.0f} mm tall along the wall, or a hole through a board), "
                                   "and no snap did: a smaller size, or a cut where the wall runs deeper")
            if snaps:
                seam_row["snapBreaksAt"], seam_row["snapBreaksBy"] = round(h1["breaks"], 1), h1["breaksBy"]
                if "slides" in h1:
                    seam_row["snapSlidesAt"] = None if h1["slides"] is None else round(h1["slides"], 1)
            if screws:
                seam_row["screwPullsOutAt"] = round(min((q.get("holds") or h2)["strength"] for q in screws), 1)
            form = (dict(snaps_v) if isinstance(snaps_v, dict) else {}).get("form", "auto") if snap_summary else None
            if form in ("lip", "wall") or (form == "auto" and not screws and not seam_row["ok"]):
                # the lip's own clearance from what it stands beside: a pendant's board leaves 1.4 mm to the wall
                gives = {"by": (y - c_target) + math.sqrt(sum(v * v for k_, v in band.items() if k_ != "lipPlay")),
                         "across": allow["strain"]}

                seen = {}

                def lip_snaps(w_, *wall):
                    return _lip_snaps(bare, C, t, frames, s, total, comps, S, defl, allow_in_plane(), seam, o, study, pkind, build, w_,
                                      margin if split.get("margin") is not None else min(margin, c_target), split, base_dir, wanted, *wall, seen=seen)
                got = None
                # as thick as the process forms a wall; only where nothing holds at that, as thin as the brief lets a member be
                told = isinstance(split.get("lip"), dict) and split["lip"].get("width")
                for w_ in (min_member,) if told else dict.fromkeys((lip_wall, min_member)):
                    now = None if form == "wall" else lip_snaps(w_)
                    if form == "wall" or (form == "auto" and not (now and now["row"]["ok"])):
                        # no room to bend in, or not enough: the lip stays stiff and the outer wall gives (each side by what
                        # the lid catches there; a lid pushed aside takes from one side what it gives the other)
                        now = lip_snaps(w_, gives) or now
                    if now and (got is None or now["row"]["safetyFactor"] > got["row"]["safetyFactor"]):
                        got = now
                    if got and got["row"]["ok"]:
                        break
                if form == "wall" and not (got and got.get("gives")):
                    warnings.append("no snap over the outer wall fits (split.snaps.form \"wall\"): " + "; ".join(dict.fromkeys(gives.get("tried") or ["the cut is not flat"])))
                if not got and form == "lip":
                    warnings.append("no lip snap fits round this seam (split.snaps.form \"lip\"): hooks are drawn instead")
                if got and (form in ("lip", "wall") or got["row"]["safetyFactor"] > seam_row["safetyFactor"]):
                    B, seam_row = got["bar"], got["row"]
                    if float(sv.get("returnAngle", 90.0)) < 89.0:
                        warnings.append(f"split.snaps.returnAngle {back:g}: only hooks and the ring are drawn with a sloped back. These snaps are in the "
                                        "lip, square, and stay shut until one breaks; close it with screws (split.screws.from) if it has to open")
                    if got["support"]:
                        warnings.append(f"lip snaps: print the {got['on']} with support in the {B['under']:.1f} mm slit under each bar "
                                        "(it is open on both sides), or use SLS or MJF")
                    if B["width"] < lip_wall - 1e-6 and not told:
                        warnings.append(f"the lip and its snaps are {B['width']:g} mm thick and {pkind} forms walls from {lip_wall:g}: no snap "
                                        f"that thick finds room beside the parts. Make the outside {2 * (lip_wall - B['width']):.1f} mm bigger "
                                        "across, or the wall that much thinner in all")
                    taken = [i for i in taken if i not in {sn["site"] for sn in snaps}]
                    snaps = [{"id": f"snap-{j + 1}", "site": int(i), "at": _r(frames[i].o, 3), "hookOn": got["on"],
                              "inward": _r(frames[i].u, 4), "n": -got["frames"][j].n, "bar": B, "side": got["sides"][j],
                              "frame": got["frames"][j], "span": got["spans"][j], "shapes": None}
                             for j, i in enumerate(got["sites"])]
                    taken += got["sites"]
                    wanted = max(len(screws), len(snaps))
                    warnings = [w_ for w_ in warnings if not w_.startswith(("no room for a snap", "the snap beams run"))]
                    snap_summary = {"form": "lip", "count": len(snaps), "hookOn": got["on"], "length": round(B["a"], 2),
                                    "ends": B["ends"], "thickness": round(B["width"], 2), "width": round(B["tooth"], 2),
                                    "height": round(B["height"], 2), "reach": round(B["top"], 2), "undercut": y,
                                    "deflection": round(defl, 3), "deflectionWorst": round(defl_worst, 3), "catch": catch,
                                    "strain": round(B["strain"], 5), "strainWorst": round(B["strain"] * defl_worst / defl, 5),
                                    "allowable": round(got["allow"]["strain"], 5), "allowableBasis": got["allow"]["basis"],
                                    "acrossLayers": False, "ok": True, "leadAngle": lead, "returnAngle": 90.0,
                                    "push": round(got["push"], 2), "pull": None,
                                    "holds": "until the lip's bar or the tooth breaks (square return)"}
                    if got.get("gives"):
                        g_ = got["gives"]
                        snap_summary.update(gives=g_, strain=g_["strain"], strainWorst=g_["strain"], deflection=round(g_["by"], 3),
                                            deflectionWorst=round(g_["by"], 3), acrossLayers=across,
                                            holds="until the lip's strap or the tooth breaks (square return); the outer wall gives")
            if form == "ring" or (form == "auto" and not screws and not seam_row["ok"] and split.get("lip", {}) is not False):
                # a bead all round that clicks past another (ringsnap.py)
                from . import ringsnap
                # (and the room each part's own stops leave it, which the lip is cut by too)
                rooms = [{"id": str(k["id"])[5:], "shape": shape_from_spec(k["shape"], base_dir), "room": True} for k in study.get("keepOut") or []
                         if str(k.get("id")).startswith("room-")]
                got = ringsnap.for_split(bare, C, t, comps + rooms, study, seam, split, strips["openings"], clearance=c_fit, target=c_target, bias=tolj["bias"],
                                         face=tolj["face"], worst=worst_case, widths=(lip_wall, min_member), margin=margin, process=pkind, build=build)
                if got.get("row", {}).get("ok") or (got.get("row") and form == "ring"):
                    ring, seam_row, snap_summary = got["ring"], got["row"], got["summary"]
                    taken, snaps, wanted = [i for i in taken if i not in {sn["site"] for sn in snaps}], [], max(len(screws), 1)
                    warnings = [w_ for w_ in warnings if not w_.startswith(("no room for a snap", "the snap beams run", "no snap over the outer", "the lip and its snaps", "lip snaps:"))]
                else:
                    warnings.append("no ring round the seam (split.snaps.form \"ring\"): " + (got.get("why") or got["row"]["why"]))
            if not seam_row["ok"]:
                warnings.append("the seam: " + seam_row["why"])
        elif snap_summary and isinstance(snaps_v, dict) and snaps_v.get("form") in ("lip", "wall", "ring"):
            warnings.append(f"split.snaps.form \"{snaps_v['form']}\" is sized from a drop on parts of known mass, and this study has none: "
                            "hooks are drawn instead")

        return {"tolerance": {**tolj, "clearance": gap_stack,
                              "snapCatch": snap_summary.get("catch") if snap_summary else None},
                "cut": C, "n": n, "where": where, "frames": frames, "c_fit": c_fit,
                "seam": seam_row, "screws": screws, "snaps": snaps, "ring": ring, "snap_summary": snap_summary,
                "exterior_changes": exterior_changes, "r_ring": r_ring, "r_sleeve": r_sleeve,
                "warnings": warnings, "placed": len(screws) + len(snaps) + bool(ring), "wanted": wanted}

    J = _joints(cut)
    if how == "searched":
        # the best four cuts by score, each with its joints placed: a cut
        # where the wall curves away leaves no room for a snap, and one
        # whose snaps bend past the allowance does not hold. Each joint
        # short of the count asked for adds 15, a snap over its strain
        # allowance 50, a seam a drop would open 50, each warning 10.
        # Where a drop opens all four, the rest are tried until one holds:
        # a wall too shallow at the middle may be deep enough lower down.
        ranked = sorted([r for r in rows if r.get("ok")], key=_rank)

        def held(r, J_):
            want = J_.get("wanted") or 0
            sn = J_["snap_summary"]
            pen = 15.0 * max(0, want - J_["placed"]) + (50.0 if sn and not sn["ok"] else 0.0) \
                + (50.0 if J_.get("seam") and not J_["seam"]["ok"] else 0.0) + 10.0 * len(J_["warnings"])
            r["joints"] = {"placed": J_["placed"], "wanted": want,
                           "snaps": len(J_["snaps"]), "screws": len(J_["screws"]),
                           **({"strain": sn["strain"], "strainWorst": sn["strainWorst"],
                               "allowable": sn["allowable"]} if sn else {}),
                           "warnings": len(J_["warnings"])}
            r["final"] = round(r["score"] + pen, 1)
            return r["final"]

        best_f = held(cut, J)
        for i_, r in enumerate(ranked[1:], 1):
            if i_ > 3 and not (J.get("seam") and not J["seam"]["ok"]):
                break
            if r.get("captureOk") is False and cut.get("captureOk") is not False:
                continue
            J2 = _joints(r)
            f2 = held(r, J2)
            if f2 < best_f:
                J, cut, best_f = J2, r, f2
        # and then those the search left unchecked for their score, flat ones first (every wall is as deep all round): a tray
        # took a tilted cut that a drop opens at 0.14 of what was asked, with one that holds never looked at
        for r in sorted((r for r in rows if r.get("ok") is None), key=lambda r: (not r["_cut"].planar or r["_cut"].kind != "plane", r["score"])):
            if J.get("seam") is None or J["seam"]["ok"]:
                break
            r.update(_check_cut(ext, skin, t, comps, r["_cut"], given, tol, avoid, order, base_dir, SEARCH_SLIDE, capture, split,
                                **strips))
            if r["ok"]:
                r.pop("why", None)
                J2 = _joints(r)
                held(r, J2)
                if J2["seam"]["ok"] and (r.get("captureOk") is not False or cut.get("captureOk") is False):
                    J, cut = J2, r
        cut["chosenFor"] = "joints placed" if cut is not ranked[0] else "score"
    C, where, frames = J["cut"], J["where"], J["frames"]
    c_fit, screws, snaps, snap_summary = J["c_fit"], J["screws"], J["snaps"], J["snap_summary"]
    seam_row, ring = J["seam"], J["ring"]
    if capture and cut.get("ok"):
        # the joints as placed hold the cover on: screws with no play,
        # snaps with their clearance, nothing at all if none fitted
        held_by = ("screws", 0.0) if screws else (("snaps", float(c_fit)) if snaps or ring else ("none", float(c_fit)))
        cut["capture"] = _capture_for_cut(capture, C, where, cut.get("paths"), split, held_by)
        cut["captureOk"] = False if any(v["ok"] is False for v in cut["capture"].values()) else True
    exterior_changes, r_ring = J["exterior_changes"], J["r_ring"]
    warnings += J["warnings"]

    # the lip
    lip_v = split.get("lip", {})
    cad = os.path.join(out_dir, "cad")
    os.makedirs(cad, exist_ok=True)
    bar = snaps[0].get("bar") if snaps else None
    if bar:
        for sn in snaps:
            f = sn["frame"]
            got = _bar_meshes(bare, C if sn["hookOn"] == "base" else C.flipped(), t, c_fit, f, bar, sn["side"], 1.5, span=sn.get("span"))
            if got is None:
                raise ValueError(f"split: {sn['id']} came out empty; leave the lip snaps out (split.snaps.form \"hook\") or move the cut")
            sn["shapes"] = {}
            for k_, m_ in got.items():
                _write_closed(m_, os.path.join(cad, f"{sn['id']}-{k_}.stl"), f"{sn['id']}'s {k_}")
                sn["shapes"][k_] = {"type": "mesh", "path": f"cad/{sn['id']}-{k_}.stl"}
            sn["deep"] = float(((got["room"].vertices - f.o) @ f.u).max())
            half = 0.5 * bar["tooth"]
            sn["pulls"] = f.box((-t, 3.0 + bar["width"] + c_fit), (-half, half), (-bar["top"] - 0.1, -bar["under"] + 0.05))
    lip, lip_by, skinned = None, None, bare
    if lip_v is not False and lip_v is not None:
        lv = dict(lip_v) if isinstance(lip_v, dict) else {}
        # it does not stand across an opening, where nothing goes in and the light or the air is shut out
        def mouths(s0, s1):
            """The sites where an opening is cut through the wall between the levels s0 and s1 of the cut."""
            P = [f.p(-0.5 * t, 0.0, h_) for f in frames for h_ in np.linspace(s0, s1, 7)]
            hit = np.zeros(len(P), bool)
            for _id, cut_ in strips["openings"]:
                hit |= cut_.sdf(np.array(P)) < 0.0
            return np.flatnonzero(hit.reshape(len(frames), -1).any(1))
        ds_ = float(np.median(np.linalg.norm(np.diff([f.o for f in frames], axis=0), axis=1)))
        c_lip = ring["profile"]["gap"] if ring else c_fit
        if ring:
            lv = {**lv, "width": ring["width"], "height": ring["tall"]}
        thin = bar["width"] if bar else lip_wall
        lroot = float(lv.get("root", 1.5))
        # each part with the play its stops leave it: cut to the part itself, a dev board's lip touched it all round
        own = {str(k["id"])[5:]: shape_from_spec(k["shape"], base_dir) for k in study.get("keepOut") or []
               if str(k.get("id")).startswith("room-")}
        # and stood over to each side by what its seat takes at the worst sizes: with a wall 0.1 mm behind it a part needs
        # more of the lip than its stops' half (a Raspberry Pi's board)
        aside = {m_: _side_room(it, ext, t, C.n, _holes, build) for it in (mounting or {}).get("items") or [] if it.get("holds", True)
                 for m_ in it.get("members") or [it["id"]]}
        # one the cover carries goes past it too, when the halves close: a Raspberry Pi's panel reached down into the base and
        # had 11 mm of the lip shaved to 0.4 mm
        bodies = [(q["shape"], True, aside.get(q["id"], [])) for q in comps] + [(own[q["id"]], True) for q in comps if q["id"] in own]
        tall = bar["top"] if bar and snaps[0]["hookOn"] == "base" else 0.0

        @functools.lru_cache(maxsize=None)
        def grid(lh):
            return _lip_grid(bare, C, t, c_lip, max(lh, tall))

        def drawn(lw, lh, room=False):
            """The lip `lw` thick and `lh` tall, or its room, with the breaks for the joints, the openings and the parts:
            (it, how many breaks, its volume before the parts)."""
            gaps = []
            mouth_ = [frames[i].box((-0.5 * t, c_fit + 2 * lw), (-0.6 * ds_ - c_fit, 0.6 * ds_ + c_fit), (-lh - 2, lroot + 2))
                      for i in mouths(-lh, lroot)]
            for sc in screws:
                f = frames[sc["site"]]
                if sc["inset"] - r_ring > c_fit + lw + c_fit + 0.3:
                    continue                   # stands clear of the lip
                gaps.append(f.box((-2.0, 12.0), (-(r_ring + c_fit + 0.5), r_ring + c_fit + 0.5), (-lh - 2, lroot + 2)))
            for sn in snaps:
                f = frames[sn["site"]]
                half = 0.5 * snap_summary["width"] + c_fit + 0.5
                along_ = (-half, half)
                if bar:
                    # (the tab runs into the lip at its posts, by a little)
                    tab_, _slit = sn.get("span") or _bar_span(bar, c_fit, sn["side"])
                    post = -0.3 if sn["hookOn"] == "base" else c_fit
                    free = c_fit if bar["ends"] == 1 else post
                    f = sn["frame"]
                    along_ = (tab_[0] - free, tab_[1] + post) if sn["side"] > 0 else (tab_[0] - post, tab_[1] + free)
                deep = sn["deep"] if bar else 12.0
                gaps.append(f.box((-2.0, deep), along_, (-lh - 2, lroot + 2) if not bar else (-lh - 3, lh + 3)))
            lip_ = _lip_mesh(bare, C, t, c_lip, lw, lh, lroot, gaps + mouth_, room, tall=tall, bodies=bodies, least=min(lw, thin), grid=grid(lh),
                             roof=c_fit if ring else None)
            full = float(lip_.volume) if lip_ is not None else 0.0
            if lip_ is not None and not room:
                lip_ = _off_parts(lip_, [(own[q["id"]], True) for q in comps if q["id"] in own], C.n, lw, _free_lip(C, lh))
            return lip_, len(gaps), full
        bars_ = [shape_from_spec(sn["shapes"]["hook"], out_dir) for sn in snaps if bar and sn["hookOn"] == "base"]
        lip_by = dict(C=C, t=t, c=c_lip, grid=grid, mouths=[q for _i, q in strips["openings"]], seam=J.get("seam"), study=study, pkind=pkind, bars=bars_,
                      goal=float((study.get("goal") or {}).get("safetyFactor") or 2.0),
                      straps=[([sn["frame"].p(0.0, e, 0.0) for e in (sn.get("span") or _bar_span(bar, c_fit, sn["side"]))[0]], sn["frame"].u)
                              for sn in snaps if bar and sn["hookOn"] == "cover"])
        size_, m_lip, m_room, gaps_, full = _lip_size(lv, drawn, thin, c_fit, lip_by)
        if m_lip is None or m_room is None:
            warnings.append("the lip does not fit inside the wall at this cut; left off")
        else:
            _write_closed(m_lip, os.path.join(cad, "lip.stl"), "the lip")
            _write_closed(m_room, os.path.join(cad, "lip-room.stl"), "the room the cover keeps round the lip")
            lip = {**size_, "clearance": round(c_lip, 3), "gaps": gaps_, "volume": round(float(m_lip.volume), 1)}
            if m_lip.volume < 0.99 * full:
                lip["left"] = round(float(m_lip.volume) / full, 2)         # (by the parts beside it; what that carries is read last, `_lip_ends`)

    # the two studies
    studies = {}
    transferred = []
    halves = {sd: shape_from_spec(C.half_spec(ext, sd)) for sd in ("base", "cover")}
    # what holds each part, drawn in the half it goes into and in the other
    # one that closes on it, clear of the joints just placed (mounts.py)
    held_in, holding, before = {}, None, None
    gives_ = (snap_summary or {}).get("gives") or {}
    if lip and mounting and gives_.get("half") == "base":
        # cut back from the teeth before a stop is joined to it: one joined first kept its bridge, a hook 1 mm long, where the lip
        # had been. (Read again below, with the stops on it)
        got = _lip_lets_go(out_dir, lip, screws, snaps, gives_, skinned, C, c_fit, strips["openings"], [], lip_by)[0]
        lip, before = got or (None, None)
    if mounting:
        _seam_on_boards(study, mounting, screws, J.get("seam"), C.n)
        held_in, holding, w_ = _draw_mounts(study, mounting, C, where, cut.get("paths") or {}, halves, ext, t, c_fit,
                                            lip, snaps, screws, r_ring, J["r_sleeve"], out_dir, base_dir, lip_by, gives_ or None)
        warnings += w_

    # the faces that hold each connector's socket (capture.py): a slab on
    # the socket's side the force pushes, in the half the plan gives it to,
    # preserved there with the plug's force on it and its travel held to
    # the socket's maxShift, so the optimizer ties it into the shell
    pads = {"base": [], "cover": []}
    gates = {"base": [], "cover": []}
    pad_cases = {"base": [], "cover": []}
    pad_limits = {"base": [], "cover": []}
    cap_report = {}
    crushed = {"base": {}, "cover": {}}                     # {socket: the ribs it presses flat on its way in}
    ways = _ways_in(cut.get("paths") or {}, comps, where)
    cap_v = split.get("capture") if isinstance(split.get("capture"), dict) else {}
    for cid, pl in (cut.get("capture") or {}).items():
        from .capture import bearing_pad, crush_ribs
        P = capture[cid]
        sock = next(c_["shape"] for c_ in comps if c_["id"] == cid)
        # (the room round each other part, not the part itself: a face drawn against the board under the socket took
        # all of the board's play on that side)
        rooms = {k.get("id"): k["shape"] for k in study.get("keepOut") or [] if str(k.get("id")).startswith("room-")}
        others = [shape_from_spec(rooms[f"room-{c_['id']}"], base_dir) if f"room-{c_['id']}" in rooms else c_["shape"]
                  for c_ in comps if c_["id"] != cid]
        pad_t = float(cap_v.get("padThickness", max(min_member, 1.0)))
        from .spec import _assembly_path, _leg_direction, skin_openings
        # (how much wider than the socket its room is, read off the two: a study's keep-outs carry no such key, enclosure.py takes it
        # off, and with none read every face under or beside a socket stood that far from it, 0.15 to 0.35 mm, and held nothing)
        gap = _play_drawn(shape_from_spec(rooms[f"room-{cid}"], base_dir), sock) if f"room-{cid}" in rooms else 0.0

        def room_of(c):
            return shape_from_spec(rooms[f"room-{c}"], base_dir) if f"room-{c}" in rooms else next(c_["shape"] for c_ in comps if c_["id"] == c)

        def way_of(c, sd):
            return (ways.get(c) if where.get(c) == sd else None) or C.name(1 if sd == "base" else -1)
        rib_by = _rib_sizes(study, sock, rooms, comps, cid, mounting, base_dir)

        def ways_in(sd):
            """The room of every part swept along its way into this half: what stands there is met on the way in."""
            out = []
            for c_ in comps:
                way = way_of(c_["id"], sd)
                room = room_of(c_["id"])
                if c_["id"] == cid and gap:
                    # the socket's own faces bear on it: its room only across the way it goes
                    last = way[-1] if isinstance(way, list) and not isinstance(way[-1], (int, float)) else way
                    up = np.asarray(_leg_direction(last.get("toward", way) if isinstance(last, dict) else last, "insertFrom"), float)
                    room = shape_from_spec({"type": "mesh", "path": _moved(room, gap * up, cad, f"way-{cid}-{sd}")}, out_dir)
                out.append(_assembly_path(room, way, np.asarray(ext.bounds(), float), f"{c_['id']}: its way in"))
            return out
        clear = {sd: ways_in(sd) for sd in {r.get("by") for r in pl["loads"] if r["ok"]} & {"base", "cover"}}
        deep = [dict(q, depth=float(q["depth"]) + pad_t) for q in skin.get("openings") or []
                if isinstance(q, dict) and q.get("depth") is not None]
        ports = skin_openings(deep, ext, base_dir)
        # the hole its plug comes in by; a watch's window over the socket is none
        own_port = []
        for o, q in zip(deep, ports):
            a = np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float)
            if a @ np.asarray(P["out"], float) < -0.5 and _meets(sock, q, a):
                own_port.append((o, q))
        # (only that one is kept clear deeper than it is cut: a watch's window, a pad deeper, left the socket under it faces
        # 0.13 mm high)
        as_cut = skin_openings([q for q in skin.get("openings") or [] if isinstance(q, dict) and q.get("depth") is not None], ext, base_dir)
        cuts = [q if any(q is q_ for _o, q_ in own_port) else q0 for q, q0 in zip(ports, as_cut)]
        # the hole itself: a seam past its middle leaves it closing in over the socket's widest part on its way
        # (0.18 mm a side on the sensor puck), so the wall gives way there as the faces do
        mine = [(np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float), q) for o, q in own_port]
        for sd in ("base", "cover") if mine else ():
            own = (clear[sd] if sd in clear else ways_in(sd))[[c_["id"] for c_ in comps].index(cid)]
            thick = float(skin.get("thickness") or min_member)
            bare = _assembly_path(sock, way_of(cid, sd), np.asarray(ext.bounds(), float), f"{cid}: its way in")
            others_ = [(np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float), shape_from_spec(o["shape"], base_dir), q)
                       for o, q in zip(deep, as_cut) if not any(o is o_ for o_, _q in own_port)]
            left = _through_wall(own, halves[sd], ext, mine, thick, _cleared(bare, room_of(cid), ext, others_))
            if left is not None:
                _write_closed(left, os.path.join(cad, f"gate-{cid}-{sd}.stl"), f"{cid}'s way through the wall")
                gates[sd].append({"shape": {"type": "mesh", "path": f"cad/gate-{cid}-{sd}.stl"}})
        made, across = [], []
        for r in pl["loads"]:
            if not r["ok"] or r.get("abuse") or r.get("by") not in ("base", "cover"):
                continue
            sd = r["by"]
            d = np.asarray(_vec_of(r["d"]) if isinstance(r["d"], str) else r["d"], float)
            # beside the port the opening is cut out of this face too: thick enough that a whole pad is left outside
            # it (0.5 of 1.2 mm was, on the sensor puck), and clear of its silhouette until that far past the
            # opening's end, where a film was left between two cuts
            beside = [e for e in (np.asarray(_vec_of(q["d"]) if isinstance(q["d"], str) else q["d"], float) for q in pl["loads"]
                                  if q["ok"] and not q.get("abuse") and q.get("by") == sd)
                      if max(abs(e @ d), abs(e @ P["out"]), abs(d @ P["out"])) < 0.5]
            past = _overhang(sock, d, [q for o, q in zip(deep, ports) if abs(np.asarray(_leg_direction(
                o.get("inward", "+z"), "inward"), float) @ d) < 0.5], pad_t)
            shift = float(P["connector"].get("maxShift", 0.1))

            def slab(within):
                return bearing_pad(sock, d, 0.0, pad_t + past, within=within, avoid=[P["plug"]] + others + cuts + clear[sd], corners=beside)  # noqa: B023
            whole = slab(_Within(ext, halves[sd]))
            m = _touching(whole, sock, shift, d)
            end = _free_end(m, d, [o for o, _q in own_port], [q for _o, q in own_port], float(r["force"]),
                            float(P["connector"].get("maxShift", 0.1)), study)
            if end is not None:
                m = _touching(slab(_Within(_Within(ext, halves[sd]), end)), sock, shift, d)
            if m is None and whole is not None and r.get("face") == "press":
                # a side it slides past: the face stands off by the play it goes in with, and ribs on it take that up
                got = crush_ribs(sock, d, _going_way(ways.get(cid) if where.get(cid) == sd else None, C.name(1 if sd == "base" else -1), P["centre"]),
                                 whole if end is None else slab(_Within(_Within(ext, halves[sd]), end)), float(r["force"]), **rib_by,
                                 # (not its own port or plug: both end at the socket's mouth, and a rib stands beside the socket, behind it)
                                 avoid=[q0 for q, q0 in zip(ports, as_cut) if not any(q is q_ for _o, q_ in own_port)] + [q for q, c_ in zip(clear[sd], comps) if c_["id"] != cid],
                                 pair=any(q is not r and q["ok"] and q.get("by") == sd and q.get("face") == "press"
                                          and np.dot(_vec_of(q["d"]) if isinstance(q["d"], str) else q["d"], d) < -0.9 for q in pl["loads"]))
                m = got.pop("mesh", None)
                if m is not None:
                    crushed[sd].setdefault(cid, []).append(got.pop("_ribs"))
                if m is not None:
                    r.update(crush=got, why=f"{sd} bears on the socket over {got['ribs']} crush rib{'s' * (got['ribs'] > 1)}; once its board is stopped the "
                             f"legs take {100 * got['legsShare']['drawn']:.0f}% of the push as drawn, {100 * got['legsShare']['worst']:.0f}% with every size at its limit")
                else:
                    r["noRib"] = got["why"]
            if m is None:
                # (the plan took it for drawn: without it the push is the legs', and the report says so)
                off_, why = _stands_off(whole, sock, d) if whole is not None else math.inf, r.pop("noRib", None)
                r.update(ok=False, by="legs", planned=sd, face=None, why=f"the {sd}'s face on the {r['d']} side is not drawn: " + (
                    "no room is left for it" if off_ == math.inf else f"the socket needs room to go in, so it would stand {off_:.2f} mm off, and the socket's "
                    f"legs may move {shift:g}" + (f" ({why})" if why else "") if off_ > shift else "what is left of it past its port carries nothing") + ", so its solder joints take the push")
                pl["ok"] = cut["captureOk"] = False
                pl["captured"] = round(sum(q["force"] for q in pl["loads"] if q["ok"] and q["by"] != "legs"), 3)
                pl["legs"] = round(sum(q["force"] for q in pl["loads"] if q["ok"] is False and q["by"] == "legs"), 3)
                continue
            across.append((sd, d))
            pid = f"capture-{cid}-{r['name']}"
            _write_closed(m, os.path.join(cad, f"{pid}.stl"), f"the face that holds {cid}'s socket")
            pads[sd].append({"id": pid, "shape": {"type": "mesh", "path": f"cad/{pid}.stl"}})
            case = {"name": f"{cid}-{r['name']}", "loads": [{"region": pid, "force": _r(float(r["force"]) * d, 4)}]}
            pad_cases[sd].append(case)
            pad_limits[sd].append({"name": f"{pid}-travel", "region": pid,
                                   "maxTravel": float(P["connector"].get("maxShift", 0.1)), "cases": [case["name"]],
                                   **({"relativeTo": copy.deepcopy(P["connector"]["surround"])}
                                      if P["connector"].get("surround") else {})})
            made.append({"id": pid, "half": sd, "load": r["name"], "face": r["face"],
                         "volume": round(float(abs(m.volume)), 2)})
        # the faces that take a push across the port stand on the wall at the edge of its hole: the ring round it joins
        # them, clear of every part on its way in and of the other half's lip
        from .capture import port_collar
        for sd in ("base", "cover"):
            for k, (o, q) in enumerate(own_port):
                a = np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float)
                push = [d for s_, d in across if s_ == sd and abs(d @ a) < 0.5]
                if not push:
                    continue
                off = list(clear[sd])
                if lip:
                    off.append(shape_from_spec({"type": "mesh", "path": "cad/lip-room.stl"}, out_dir))
                m = port_collar(q, push, a, pad_t, within=_Within(ext, halves[sd]), avoid=off)
                if m is None:
                    continue
                pid = f"capture-{cid}-collar" + (f"-{k}" if k else "")
                _write_closed(m, os.path.join(cad, f"{pid}.stl"), f"the ring that joins the faces of {cid}'s socket")
                pads[sd].append({"id": pid, "shape": {"type": "mesh", "path": f"cad/{pid}.stl"}})
        cap_report[cid] = {**{k: v for k, v in pl.items()}, "faces": made}
        if pl["ok"] is False:
            bad = [f"{r['name']} ({r['force']:g} N): {r['why']}" for r in pl["loads"] if r["ok"] is False]
            warnings.append(f"capture {cid}: plug forces on the socket's solder joints with this cut: "
                            + "; ".join(bad))
        elif pl["ok"] is None:
            und = [r["name"] for r in pl["loads"] if r["ok"] is None]
            warnings.append(f"capture {cid}: {', '.join(und)} can have no face in any assembly (the plug's way): "
                            "check the socket's datasheet and give connector.retention")
    for sd, by in crushed.items():
        for cid, ms in by.items():
            _write_closed(_joined(ms), os.path.join(cad, f"crush-{cid}-{sd}.stl"),
                          f"the ribs {cid} presses flat")
            by[cid] = {"type": "mesh", "path": f"cad/crush-{cid}-{sd}.stl"}
    if lip and pads["cover"]:
        lip["gapsForCapture"] = _break_lip(out_dir, _pad_breaks(
            [shape_from_spec(q["shape"], out_dir).to_manifold() for q in pads["cover"]], C.n, c_fit), "a socket's faces",
            (C.n, lip["width"], over) if (over := _free_lip(C, lip["height"])) else None)
    if lip:
        if gives_.get("half") == "base":
            # the lip stands on the very wall the teeth bend open
            on_base = [q["shape"] for q in study.get("preserve") or [] if held_in.get(q.get("id")) == "base"] + [q["shape"] for q in pads["base"]]
            got, w_ = _lip_lets_go(out_dir, lip, screws, snaps, gives_, skinned, C, c_fit, strips["openings"],
                                   [shape_from_spec(q, out_dir) for q in on_base], lip_by, off=(before or {}).get("lipOff", 0.0))
            lip, read = got if got else (None, None)
            if read and "pushOut" in read:
                # (what a hand shuts it with goes up with the wall it has to spread)
                snap_summary.update(push=round(snap_summary["push"] * read["pushOut"] / gives_["pushOut"], 2), strain=read["strain"], strainWorst=read["strain"])
                gives_["withLip"] = read
        else:
            lip, w_ = _lip_ends(out_dir, lip, screws, **lip_by)
        warnings += w_
    if ring:
        # its beads last, on the lip that ribs, stops and sockets have left
        from . import ringsnap
        got = ringsnap.drawn(ring, out_dir) if lip else {"why": "there is no lip to carry it"}
        if got.get("summary"):
            snap_summary, seam_row = got["summary"], got["row"]
        if not got.get("row", {}).get("ok"):
            seam_row = {**seam_row, "ok": False, "why": got.get("why") or got["row"]["why"]}
            warnings.append("the ring round the seam: " + seam_row["why"])
        ring, snap_summary = (None, None) if "why" in got else (got["ring"], snap_summary)
    res = study.get("resolution") or {}
    reach = 0.5 * float(res.get("pitch") or study.get("minMember") or 1.0)
    # what a hand asks of the closed product, on the half that carries it (splittargets.py)
    asked, seat_load, targets = {"base": {}, "cover": {}}, None, []
    if study.get("feel") or study.get("switch"):
        from . import splittargets

        def side_of(spec):
            return _region_side(spec, C, base_dir)
        if study.get("feel"):
            rims = {sd: _on_wall(_rim(ext, C, sd), {"skin": skin}) for sd in halves}
            got, targets = splittargets.feel_of_halves(study, halves, ext, held_in, side_of, rims, base_dir)
            sk_t = skin.get("thickness") if isinstance(skin, dict) else skin
            if isinstance(sk_t, (int, float)) and sk_t > 0:
                warnings += [r["say"] for r in splittargets.wall_alone(study, ext, float(sk_t), base_dir)]
            for sd, b_ in got.items():
                asked[sd]["feel"] = b_
        if study.get("switch"):
            host = (mounting or {}).get("switch")
            seat = next((f"mount-{it['id']}" for it in (mounting or {}).get("items") or [] if host in (it.get("members") or [it["id"]])), None)
            got, seat_load, rows_ = splittargets.switch_of_halves(study, halves, ext, held_in, side_of, seat)
            targets += rows_
            for sd, b_ in got.items():
                asked[sd]["switch"] = b_
    for side in ("base", "cover"):
        region_spec = C.half_spec(ext, side)
        region = shape_from_spec(region_spec)
        ext_spec = copy.deepcopy(ext_specs[0]) if len(ext_specs) == 1 else {"type": "union", "shapes": ext_specs}
        sk = dict(skin)
        # the skin lines the whole exterior and stops at the cut
        sk["of"] = copy.deepcopy(ext_spec)
        if gates[side]:
            sk["openings"] = list(sk.get("openings") or []) + gates[side]
        h = {k: copy.deepcopy(v) for k, v in study.items()
             if k not in ("designSpace", "skin", "preserve", "keepOut", "supports", "loadCases", "fasteners",
                          "name", "description", "feel", "switch")}
        h.update(asked[side])
        if (study.get("feel") or study.get("switch")) and not asked[side]:
            # nobody feels this half: it is sized by its loads, not by the plastic its targets may use
            goal_ = {k: v for k, v in (h.get("goal") or {}).items() if k != "volumeFraction"}
            goal_.setdefault("safetyFactor", 2.0)          # (enclosure.py's own, where a brief gives none)
            h["goal"] = goal_
        h["name"] = f"{study.get('name', 'part')}-{side}"
        h["description"] = (f"{side} of {study.get('name', 'the part')}, split along {C.label()} "
                            f"(loadpath split); the cover comes off toward {C.name()}")
        h["designSpace"] = {"type": "intersect", "shapes": [ext_spec, region_spec]}
        h["skin"] = sk
        pres, keep, sup, fast = [], [], [], []
        ids = set()
        for p in study.get("preserve") or []:
            side_p = held_in.get(p.get("id")) or _region_side(p["shape"], C, base_dir)
            if side_p in (side, "both"):
                pres.append(copy.deepcopy(p))
                ids.add(p.get("id"))
        for k in study.get("keepOut") or []:
            k2 = copy.deepcopy(k)
            cid = k2.get("id")
            through = C.name(1 if side == "base" else -1)      # out through this half's cut face
            if str(cid).startswith("room-") and cid[5:] in comp_ids:
                cid = cid[5:]              # a part's fit room goes the way the part does
            if cid in comp_ids:
                mine = where.get(cid) == side
                path = ways.get(cid) if mine else None
                # the other half's component: this half comes down over it,
                # so it sweeps out through the cut too
                k2["insertFrom"] = path if path is not None else through
                if cid in crushed[side]:
                    k2["crushes"] = crushed[side][cid]
            keep.append(k2)
            ids.add(k2.get("id"))
        for c in comps:
            if c["id"] not in ids:
                mine = where.get(c["id"]) == side
                path = ways.get(c["id"]) if mine else None
                keep.append({"id": c["id"], "shape": c["spec"], "bore": False, "body": True,
                             "insertFrom": path or C.name(1 if side == "base" else -1),
                             **({"crushes": crushed[side][c["id"]]} if c["id"] in crushed[side] else {})})
        pres += copy.deepcopy(pads[side])
        film = _seam_film(ext, C, t, min_member, side)
        if film is not None:
            _write_closed(film, os.path.join(cad, f"seam-film-{side}.stl"), "the sheet of skin left on the cut")
            keep.append({"id": "lip-film", "shape": {"type": "mesh", "path": f"cad/seam-film-{side}.stl"}, "bore": True,
                         "cutsPreserve": True})     # (a bore: it comes off the skin too)
        if lip is not None:
            if side == "base":
                pres.append({"id": "lip", "shape": {"type": "mesh", "path": "cad/lip.stl"}})
            else:
                # the base's lip stands in this room when the two are closed,
                # so what this half draws (cradles, bosses) is cut by the
                # whole room, its fit clearance included (the remote cover's
                # board cradle ran 1 mm into it); the skin is not, as the
                # room overlaps it by design
                keep.append({"id": "lip-room", "shape": {"type": "mesh", "path": "cad/lip-room.stl"},
                             "bore": False, "cutsPreserve": True})
                # and the lip itself is a solid the delivered half is checked
                # against
                keep.append({"id": "mating-lip", "shape": {"type": "mesh", "path": "cad/lip.stl"},
                             "bore": False, "body": True})
        joint_loads = []
        # what the most loaded joint carries when something pulls the halves apart; 10 N where nothing says
        own = split.get("snaps") if isinstance(split.get("snaps"), dict) else {}
        pull = float(own.get("pull") or (seam_row or {}).get("most") or 10.0)
        shut = float((snap_summary or {}).get("push") or 0.0)
        close_loads = []
        for sn in snaps:
            fn = sn["n"]
            if side == sn["hookOn"]:
                pres.append({"id": f"{sn['id']}-hook", "shape": sn["shapes"]["hook"]})
                # pulled apart, the ledge pushes the barb away from its root
                joint_loads.append({"shape": None if bar else copy.deepcopy(sn["shapes"]["hook"]["shapes"][2]),
                                    "force": _r(-pull * fn, 6)} if not bar else {"shape": sn["pulls"], "force": _r(-pull * fn, 6)})
            else:
                pres.append({"id": f"{sn['id']}-ledge", "shape": sn["shapes"]["ledge"]})
                keep.append({"id": f"{sn['id']}-room", "shape": sn["shapes"]["room"], "bore": False})
                joint_loads.append({"region": f"{sn['id']}-ledge", "force": _r(pull * fn, 6)})
            # pressed shut, each hook rides over its ledge, and a fingertip (8 mm, as a squeeze's) presses over it;
            # what the two leave over goes on the whole outside (_held_by_hand)
            if shut and not bar:
                close_loads.append(dict(joint_loads[-1], force=_r((shut if side == sn["hookOn"] else -shut) * fn, 6)))
                out = (1.0 if side == "cover" else -1.0) * C.n
                p = _pressed_at(ext, _half_skin(ext, skin, C, side, base_dir)[1], sn["at"], out)
                if p is not None:
                    close_loads.append({"shape": {"type": "sphere", "center": _r(p, 3), "r": 8.0}, "force": _r(-shut * out, 6)})
        if ring:
            bead = "ring-hook" if side == "base" else "ring-ledge"
            pres.append({"id": bead, "shape": {"type": "mesh", "path": f"cad/{bead}.stl"}})
            joint_loads.append({"region": bead, "force": _r((pull if side == "base" else -pull) * C.n, 6)})
        for sc in screws:
            if sc[side]:
                fast.append(copy.deepcopy(sc[side]))
                tube = _head_tube(sc, C.n, ext, t, min_member) if side == "base" else None
                if tube:
                    pres.append({"id": f"{sc['id']}-tube", "shape": tube})
        h["preserve"] = pres
        h["keepOut"] = keep
        if fast:
            h["fasteners"] = list(study.get("fasteners") or []) + fast
        elif study.get("fasteners"):
            h["fasteners"] = copy.deepcopy(study["fasteners"])
        region_ids = {p.get("id") for p in pres} | {k.get("id") for k in keep} | {"skin"}
        for f in fast:
            region_ids |= {f"{f['id']}-seat", f"{f['id']}-face", f"{f['id']}-thread", f"{f['id']}-bore",
                           f"{f['id']}-head", f"{f['id']}-tap"}

        def mine_target(it):
            if "region" in it and ("shape" not in it or it["region"] in held_in):
                return it["region"] in region_ids
            # (a region within a shape, a drop's skin slice: by the shape)
            try:
                P_ = _samples(shape_from_spec(it["shape"], base_dir), 0.8, 800)
            except Exception:  # noqa: BLE001
                return True
            return side in _halves_under(P_, halves, ext, reach)

        for su in study.get("supports") or []:
            if mine_target(su):
                sup.append(copy.deepcopy(su))
        lcs = []
        rim_here = None
        for lc in study.get("loadCases") or []:
            all_loads = lc.get("loads") or []
            mine = [mine_target(ld) for ld in all_loads]
            shares = [_share(ld, side, halves, study, ext, base_dir) if m else (0.0, None, _acts_at(ld, study, ext, base_dir))
                      for ld, m in zip(all_loads, mine)]
            loads = []
            for ld, (part, _, _) in zip(all_loads, shares):
                if part > 0:
                    loads.append(copy.deepcopy(ld))
                    if part < 1:
                        loads[-1]["force"] = _r(part * _load_force(ld), 6)
            if loads:
                # what the case leaves unbalanced on the other half comes into this one through the seam, force and
                # moment, all round the wall: a drop onto the cover's face pushes the base's components' weight back
                # through the rim, where it had only the support to react on (the tool grip's base read 0.21 on a
                # 3 mm support sphere carrying 300 N), and a push off the middle twists it (283 N mm on a watch's
                # back). What the other half balances by itself stays there: a pinch across the seam is each half's
                # own share of it, so both halves together carry the case once. Assumed: the other half is stiff
                # enough to spread it; one half is never read as a spring under the other.
                rim_here = rim_here if rim_here is not None else _rim(ext, C, side)
                on = _acts_at(_on_wall(rim_here, h), study, ext, base_dir)
                net, couple = np.zeros(3), np.zeros(3)
                for ld, (part, _, at) in zip(all_loads, shares):
                    F = (1.0 - part) * _load_force(ld)
                    net += F
                    if at is not None and on is not None:
                        couple += np.cross(at - on, F)
                    couple += (1.0 - part) * np.asarray(ld.get("moment") or [0.0] * 3, float)
                through = {k: _r(v, 6) for k, v in (("force", net), ("moment", couple)) if np.linalg.norm(v) > 1e-6}
                if through:
                    loads.append({**_on_wall(rim_here, h), **through})
                lcs.append({**copy.deepcopy(lc), "loads": loads})
        if not sup:
            if side == "base":
                # stands on its far face (a desk)
                sup = [{"shape": _desk(ext, C)}]
            else:
                # sits on the base along its rim
                sup = [_on_wall(_rim(ext, C, "cover"), h)]
        if side == "base":
            # what the cover carries comes into the base along the seam: each
            # case acting only on the cover, its resultant on the base's rim
            rim = _rim(ext, C, "base")
            have = {lc.get("name") for lc in lcs}
            for lc in study.get("loadCases") or []:
                if lc.get("name") in have:
                    continue
                F, M = np.zeros(3), np.zeros(3)
                on = _acts_at(_on_wall(rim, h), study, ext, base_dir)
                for ld in lc.get("loads") or []:
                    f, at = _load_force(ld), _acts_at(ld, study, ext, base_dir)
                    F += f
                    M += np.asarray(ld.get("moment") or [0.0] * 3, float)
                    if at is not None and on is not None:
                        M += np.cross(at - on, f)
                if np.linalg.norm(F) > 0:
                    lcs.append({"name": f"{lc.get('name', 'case')}-through-seam",
                                "loads": [{**_on_wall(rim, h), "force": _r(F, 6), "moment": _r(M, 6)}]})
                    transferred.append(lc.get("name"))
        if joint_loads:
            lcs.append({"name": "snap-pull", "loads": joint_loads})
            most = ((snap_summary or {}).get("opening") or {}).get("most")
            if most and snap_summary["opening"]["ok"]:
                # the same hooks slid off by hand: once in a while, at the most it takes, so whole is enough
                lcs.append({"name": "snap-open", "safetyFactor": 1.0,
                            "loads": [{**copy.deepcopy(q), "force": _r(np.asarray(q["force"], float) * most / pull, 6)} for q in joint_loads]})
        if close_loads:
            lcs.append({"name": "snap-shut", "loads": close_loads})
        if pads[side]:
            # (a stop in the way in of this half's own parts is cut away again by their keep-outs, and its
            # force would act on nothing: a watch cover's three stops beside its USB socket all stood where
            # its board comes in)
            for pid, why in _cut_away(h, pads[side], pad_cases[side], min_member, base_dir).items():
                cid, case = next((c_, m_) for c_, v in cap_report.items() for m_ in v["faces"] if m_["id"] == pid)
                name = f"{cid}-{case['load']}"
                pads[side] = [p for p in pads[side] if p["id"] != pid]
                pres[:] = [p for p in pres if p["id"] != pid]
                pad_limits[side] = [q for q in pad_limits[side] if q["region"] != pid]
                lost = next(c_ for c_ in pad_cases[side] if c_["name"] == name)
                pad_cases[side] = [c_ for c_ in pad_cases[side] if c_["name"] != name]
                cap_report[cid]["faces"] = [m_ for m_ in cap_report[cid]["faces"] if m_["id"] != pid]
                on = _through_mount(lost, cid, comps, ids, lcs, h)
                warnings.append(f"capture {cid}: no stop on the {side} for {case['load']}: {why}; the plug's force goes "
                                + (f"through the solder joints to {on}" if on else "to the other half's mounts"))
        if seat_load and seat_load["half"] == side:
            lcs.append(copy.deepcopy(seat_load["case"]))
            if seat_load["limit"] and isinstance(h.get("goal"), dict) and h["goal"].get("safetyFactor") is not None:
                h["goal"]["clearances"] = list(h["goal"].get("clearances") or []) + [copy.deepcopy(seat_load["limit"])]
        lcs += copy.deepcopy(pad_cases[side])
        if pad_limits[side] and isinstance(h.get("goal"), dict) and \
                (h["goal"].get("safetyFactor") is not None or h["goal"].get("maxDeflection") is not None):
            h["goal"]["clearances"] = list(h["goal"].get("clearances") or []) + copy.deepcopy(pad_limits[side])
        if not lcs and not fast:
            raise ValueError(f"the {side} has no load case: give the study loads on it, snaps or screws")
        h["supports"] = sup
        if lcs:
            h["loadCases"] = lcs
        else:
            h.pop("loadCases", None)
        # a clearance limit names the cases it holds in; a case that stayed
        # with the other half (a socket's plug cases, when the socket sits in
        # the base) is not this half's, and naming it made the half's study
        # invalid (a handheld's cover kept the base's usbc-shift)
        if isinstance(h.get("goal"), dict) and h["goal"].get("clearances"):
            names = {lc.get("name") for lc in lcs}
            # ...and a limit on a region that went to the other half (a
            # socket's mount, whose plug cases the base still carries
            # through the seam) holds nothing here
            regions = {r.get("id") for k in ("preserve", "keepOut") for r in h.get(k) or []} | {"skin"}
            kept = []
            for c_ in h["goal"]["clearances"]:
                if c_.get("region") is not None and c_["region"] not in regions:
                    continue
                cs = c_.get("cases")
                if cs is None:
                    kept.append(c_)
                    continue
                mine = [n for n in cs if n in names]
                if mine:
                    kept.append({**c_, "cases": mine})
            h["goal"]["clearances"] = kept
            if not kept:
                h["goal"].pop("clearances")
        studies[side] = h

    from .schema import lint
    lint_rows = {side: [x for x in lint(st, "study") if x["level"] == "error"] for side, st in studies.items()}
    report = {"cut": {**{k: v for k, v in cut.items() if k != "paths" and not k.startswith("_")}, "how": how,
                      "label": C.label(),
                      # (halves that part cleanly and that nothing then holds shut are no case)
                      **({"ok": False, "why": seam_row["why"]} if seam_row and not seam_row["ok"] else {}),
                      **({"surface": C.half_spec(ext, "base")} if not C.planar else {})},
              "candidates": [{k: v for k, v in r.items() if k in ("normal", "at", "kind", "levels", "tilt", "steps",
                                                                  "seam", "seamSeen", "seamHidden", "rimFlat",
                                                                  "crossing", "travel", "score", "joints", "final",
                                                                  "ok", "why", "depth", "seconds", "captureOk",
                                                                  "clamshell")}
                             for r in rows],
              "assembly": {"componentsIn": where, "paths": cut.get("paths") or {}, "goIn": cut.get("order") or {},
                           "order": "the base's components in order with the cover off; then the cover comes "
                                    f"down along {C.name(-1)}"},
              "lip": lip, "screws": [{k: v for k, v in sc.items() if k not in ("base", "cover", "site")}
                                     for sc in screws],
              "snaps": None if snap_summary is None else {**snap_summary,
                                                          "sites": [{"id": sn["id"], "at": sn["at"],
                                                                     "inward": sn["inward"], "hookOn": sn["hookOn"]}
                                                                    for sn in snaps]},
              **({"holding": holding} if holding else {}),
              **({"seam": seam_row} if seam_row else {}),
              **({"targets": targets} if targets else {}),
              "exteriorChanges": exterior_changes, "clearance": round(c_fit, 3), "tolerance": J["tolerance"],
              "loadsThroughSeam": transferred, "capture": cap_report, "warnings": warnings, "lint": lint_rows,
              "seconds": round(time.time() - t0, 1)}
    report["snapsGeometry"] = [{"id": sn["id"], **{k: v for k, v in sn["shapes"].items() if k != "geom"}}
                               for sn in snaps]
    return {"studies": studies, "report": report, **({"whole": study} if mounting else {})}


class _Half:
    """One half's own wall."""

    def __init__(self, half, skin):
        self.half, self.skin = half, skin

    def sdf(self, p):
        return np.maximum(self.half.sdf(p), self.skin.sdf(p))


def _drilled(comps, mounting, sc) -> dict:
    """{board: [(hole, use)]}: the holes along the screws' way that take one."""
    from .boardscrews import round_holes, uses
    from .fasteners import METRIC
    size = sc.get("size", "M2") if sc.get("size", "M2") in METRIC else "M2"
    head = METRIC[size][1]
    into = -_vec_of(sc["from"])
    out = {}
    for it in mounting["items"]:
        if it["kind"] == "board" and it["id"] in {c["id"] for c in comps}:
            got = [(h, u) for h in round_holes(it["meshes"][0], into) for u in [uses(h, float(size[1:]), head)] if u]
            if got:
                out[it["id"]] = got
    return out


def _out_the_front(legs, n) -> bool:
    """Whether a part leaves its half along the way the cover lifts off."""
    if not legs or not isinstance(legs[-1], tuple):
        return False
    return float(np.dot(np.asarray(legs[-1][0], float), n)) > 0.7


def _from_the_front(drilled, comps, ext, skin, sc, tol, base_dir) -> dict:
    """{board: its way in}. Boards with nuts that can go in through the far side of the product
    (a watch's display opening): the only way a screw into the board itself
    also holds the cover, which the board then bears on. Clear of the opening's edge, which is seen and does not give: let go in
    with the quarter millimetre of overlap the other ways are searched with, a watch's socket cut 0.46 x 9.6 mm out of its face
    beside the glass. Where no slide is, it is turned as it goes: that board, its socket first into the port at 4 degrees."""
    from .capture import _exact
    from .handoff import GRAZE, assembly_paths
    from .motion import legs_from_spec
    from .spec import _skin
    n = -_vec_of(sc["from"])
    out = {}
    sk = {k: v for k, v in skin.items() if k != "of"}
    for cid, found in drilled.items():
        if any(u == "through" for _h, u in found):
            continue
        grp = [{**c, "insertFrom": _name(*(lambda a, g: (a, -g))(*_axis(sc["from"])))} for c in comps
               if c["id"] == cid or c.get("installedOn") == cid]
        got = assembly_paths(grp, [cid], [("skin", _skin(dict(sk), [ext], base_dir)[1])], ext.bounds(), tol=min(tol, GRAZE),
                             max_slide=SEARCH_SLIDE, hint_exit=True)[cid]
        way = got.get("insertFrom")
        if way is None or not _out_the_front(legs_from_spec(way), n):
            walls = _skin(dict(sk), [copy.copy(ext)], base_dir)[1]
            for q in (walls.outer, walls.inner):
                _exact(q, 1.0)
            way = _turned_out([c["shape"] for c in grp], walls, ext.bounds(), n)
        if way is not None and _out_the_front(legs_from_spec(way), n):
            out[cid] = way
    return out


def _turned_out(shapes, skin, bounds, n, most=20.0):
    """A way out along `n` for a part that turns as it goes, as it is done by hand through a window a few tenths wider than the
    part: lifted at one side, slid over, out; or None. enclosure._tilt_in looks on a grid of 0.3 to 0.5 mm with room to spare;
    here a part has 0.03 to 0.1 mm beside it, so its points are read on `skin` itself (exact distances) at tilts half a degree
    apart and slides 0.1, and of the ways out the one with most room (up to 0.1 mm) is taken, its legs then each walked (enclosure._tilt_legs)."""
    import heapq

    from .enclosure import _Pen, _surface_points, _tilt_legs
    from .handoff import GRAZE, _samples
    from .motion import rotation
    from .shapes import MeshShape
    pts = np.vstack([np.vstack([q.mesh.vertices, _surface_points(q.mesh)]) if isinstance(q, MeshShape) else _samples(q) for q in shapes])
    few, (lo, hi) = pts[::max(1, len(pts) // 5000)], (pts.min(axis=0), pts.max(axis=0))
    k = int(np.argmax(np.abs(n)))
    up, c, best = np.sign(n[k]) * np.eye(3)[k], 0.5 * (lo + hi), None
    top = float(np.max(np.asarray(bounds, float) @ up))
    for a in np.delete(np.eye(3), k, axis=0):
        side, read = np.cross(a, up), {}

        def pose(q):
            return 0.5 * q[0], 0.1 * q[1] * side + 0.2 * q[2] * up  # noqa: B023

        def deep(q):
            if q not in read:  # noqa: B023
                deg, t = pose(q)  # noqa: B023
                P = (few - c) @ rotation(a, deg).T + c + t  # noqa: B023
                read[q] = float(-skin.sdf(P).min()), float((P @ up).min())  # noqa: B023
            return read[q][0]  # noqa: B023
        home = (0, 0, 0)
        came, heap, end = {home: None}, [(max(deep(home), -0.1), 0, home)], None
        while heap and len(read) < 6000:
            w, _h, q = heapq.heappop(heap)
            if w > GRAZE or best is not None and w >= best[0]:
                break
            if read[q][1] > top:
                end = q
                break
            for m in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                v = tuple(x + y for x, y in zip(q, m))
                if v not in came and abs(0.5 * v[0]) <= most and abs(v[1]) <= 20:
                    came[v] = q
                    heapq.heappush(heap, (max(w, deep(v), -0.1), -v[2], v))
        if end is not None:
            way = [end]
            while came[way[-1]] is not None:
                way.append(came[way[-1]])
            best = (w, {"axis": a, "centre": c, "pitch": 0.1, "way": [pose(q) for q in way[::-1]]})
    got = best and _tilt_legs(best[1], pts, few, _Pen(skin.sdf).penetration, (lo, hi), *bounds, GRAZE)
    if not got:
        return None
    legs = got["insertFrom"] if isinstance(got["insertFrom"], list) else [got["insertFrom"]]
    return [*legs, _name(k, up[k])] if isinstance(legs[-1], dict) and "turn" in legs[-1] else got["insertFrom"]      # (out already)


def _head_tube(sc, n, ext, t, min_member) -> dict | None:
    """The wall round a screw head's bore, one wall `t` thick, from the skin
    to the top of the seat it carries: without it the seat is a disc over an
    open bore, on whatever webs the loads leave (a watch's back, #202).
    Thinner beside a wall that curves in, down to `min_member`; None where
    the skin itself is nearer than that."""
    f, n = sc["base"], np.asarray(n, float)
    seat, r0 = np.asarray(f["seat"], float), 0.5 * float(f["counterbore"])
    top = min(max(2.0, 0.4 * float(f["size"][1:])), float(f["grip"]))          # (the seat ring's depth, fasteners.py)
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.outer(np.cos(ang), e1) + np.outer(np.sin(ang), np.cross(n, e1))
    levels = np.arange(top, -float((seat - np.asarray(sc["hole"]["at"], float)) @ n), -0.1)
    for w in np.arange(t, min_member - 1e-6, -0.1):
        inside = [float(ext.sdf(seat + (r0 + w) * ring + q * n).max()) < -0.05 for q in levels]
        k = inside.index(False) if False in inside else len(inside)
        if k and levels[k - 1] < 0:                  # it reaches below the seat, into the skin that closes the rest
            return {"type": "cylinder", "p0": _r(seat + levels[k - 1] * n, 4), "p1": _r(seat + top * n, 4),
                    "r": round(r0 + float(w), 4), "rInner": round(r0, 4)}
    return None


def _board_sites(cid, found, comps, where, paths, ext, n, t, gap, margin, thread_holds, sc, study, pkind):
    """Screws through one board's holes: ([{at, seat, bottom, grip, top,
    thread, threadIn, holds}], why not). The head's post in the base stops
    `gap` short of a nut, and the cover's `gap` short of the board, so the
    halves meet at the rim before anything else does."""
    from .boardscrews import head_shear, screw_area
    from .fasteners import GRADES, METRIC
    from .joints import _material, _strengths
    from .motion import legs_from_spec
    head = METRIC[sc.get("size", "M2")][1]
    nominal = float(sc.get("size", "M2")[1:])
    insert = sc.get("insert")
    r_ring, r_sleeve = _post_radii(sc)
    mat = study.get("material", "pa12")
    st = _strengths(_material(mat[0] if isinstance(mat, list) else mat), pkind)
    tau = min(st["inPlane"], st["across"]) / math.sqrt(3.0)
    leg = (paths.get(cid) or {}).get("insertFrom")
    front = _out_the_front(legs_from_spec(leg) if leg is not None else None, n) and where.get(cid) == "cover"
    ring = _ring(n)
    host = next(c["shape"] for c in comps if c["id"] == cid)
    rest = [c for c in comps if c["id"] != cid]
    out, why = [], []

    def column(c, r, a, b):
        return _column(c, r, a, b, n, ring)
    for h, use in found:
        lo, hi = h["faceLow"], h["faceHigh"]
        face = h["at"] + lo * n
        if use == "nut" and not front:
            why.append("a nut on the board holds the base to the board only, and the board has no way in from the cover's front")
            continue
        end = lo - (gap if use == "nut" else 0.0)
        bottom, seat, no = _head_under(ext, h["at"], lo, end, n, t, sc)
        if no:
            why.append(no)
            continue
        grip, s0 = end - float(seat @ n), float(seat @ n)
        if not _comp_clear(rest, column(h["at"], r_ring, s0, end), margin) \
                or (host.sdf(column(h["at"], r_ring, s0, end - 0.2)) < 0.1).any():
            why.append("a part is under it")
            continue
        g = {"at": face, "bottom": bottom, "seat": seat, "grip": grip,
             "holds": {"head": round(head_shear(head, grip, tau), 1)}}
        if use == "nut":
            g.update(threadIn=cid, top=None, thread=round(h["hi"] - h["lo"], 2))
            g["holds"]["screw"] = round(GRADES["4.8"][1] * screw_area(nominal), 1)
        else:
            top = h["at"] + (hi + gap) * n
            up = _ray_exit(ext, top, n, 200.0)
            tl = min(float(sc.get("threadLength", 2.5 * nominal if not insert else max(4.0, 1.5 * float(insert)))),
                     (up or 0.0) - t - 0.5)
            if tl < nominal:
                why.append(f"no room for {nominal:g} mm of thread over it")
                continue
            col = column(h["at"], r_sleeve, float(top @ n), float(top @ n) + tl)
            if (ext.sdf(col) > -0.2).any() or not _comp_clear(rest, col, margin) or (host.sdf(col) < 0.05).any():
                why.append("a part or the wall is over it")
                continue
            g.update(threadIn="cover", top=top, thread=tl)
            g["holds"]["thread"] = round(thread_holds(sc, tl, nominal, study, pkind)["strength"], 1)
        g["holds"]["strength"] = min(g["holds"].values())
        out.append(g)
    return out, "; ".join(sorted(set(why)))


def _ring(n):
    """16 points round n, a unit from it."""
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    a1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    a1 /= np.linalg.norm(a1)
    return np.outer(np.cos(ang), a1) + np.outer(np.sin(ang), np.cross(n, a1))


def _column(c, r, a, b, n, ring):
    """Points on and half way out to the side of the cylinder of radius r along n at c, from level a to b."""
    lv = np.linspace(a, b, max(3, int((b - a) / 0.4) + 1))
    return np.vstack([c + q * r * ring + z * n for q in (0.5, 1.0) for z in lv])


def _head_under(ext, at, lo, end, n, t, sc):
    """Where a screw's head sits under a board's hole at `at` whose low face is at level `lo`: (the outside under it, the
    head's seat, None), or (None, None, why not)."""
    from .fasteners import METRIC
    hole, head = METRIC[sc.get("size", "M2")]
    head_h, ring = float(sc.get("headHeight", float(sc.get("size", "M2")[1:]))), _ring(n)
    face = at + lo * n
    down = _ray_exit(ext, face, -n, 200.0)
    if down is None:
        return None, None, "outside the exterior"
    bottom = face - down * n
    seat = bottom + (head_h + 0.3) * n
    b0, s0 = float(bottom @ n), float(seat @ n)
    if end - s0 < t:
        return None, None, f"no room for the head under it ({down:.1f} mm to the outside)"
    if (ext.sdf(at + (0.5 * hole + 0.8) * ring + s0 * n) > -0.2).any() \
            or (ext.sdf(_column(at, 0.5 * head + 1.3, b0 + 0.5 * head_h + 0.3, s0, n, ring)) > -0.2).any():
        return None, None, "its head would break out of the exterior"
    return bottom, seat, None


def _post_radii(sc) -> tuple[float, float]:
    """(round the screw under a board, round its thread over it), mm."""
    from .fasteners import METRIC
    nominal, insert = float(sc.get("size", "M2")[1:]), sc.get("insert")
    return (0.5 * METRIC[sc.get("size", "M2")][1] + max(1.0, 0.15 * nominal),
            (0.5 * float(insert) if insert else 0.5 * nominal) + max(1.5, 0.35 * nominal))


def screw_ways(mesh, sc, ext, t):
    """What the screws that close a case (split.screws) need round a board's own holes, before the other parts have a place:
    a function of the board's place (R, T: a point x of its mesh is at R x + T) giving, for each hole a screw can use there,
    [(from, to, radius), ...]: the post from the outside up to the board, and for a hole it goes through the post over it that
    its thread bites. None where the board has no such hole. The halves' clearance, not known yet, is left out: the post is
    read up to the board's face."""
    from .boardscrews import round_holes, uses
    from .fasteners import METRIC
    size = sc.get("size", "M2")
    if size not in METRIC:
        return None
    n, nominal, known = -_vec_of(sc["from"]), float(size[1:]), {}
    r_ring, r_sleeve = _post_radii(sc)
    thread = float(sc.get("threadLength", max(4.0, 1.5 * float(sc["insert"])) if sc.get("insert") else 2.5 * nominal))

    def holes(R):
        m = np.round(R.T @ n, 6)
        if tuple(m) not in known:
            known[tuple(m)] = [(h, u) for h in round_holes(mesh, m) for u in [uses(h, nominal, METRIC[size][1])] if u]
        return known[tuple(m)], m

    def ways(R, T):
        out = []
        found, m = holes(np.asarray(R, float))
        for h, use in found:
            at = R @ (h["at"] - (h["at"] @ m) * m) + T
            up = float(T @ n)
            at, lo, hi = at - (at @ n) * n, h["faceLow"] + up, h["faceHigh"] + up
            bottom, _seat, no = _head_under(ext, at, lo, lo, n, t, sc)
            if no:
                continue
            posts = [(bottom, at + lo * n, r_ring)]
            if use == "through":
                over = _ray_exit(ext, at + hi * n, n, 200.0)
                long = min(thread, (over or 0.0) - t - 0.5)
                if long < nominal:
                    continue
                posts.append((at + hi * n, at + (hi + long) * n, r_sleeve))
            out.append(posts)
        return out
    return ways if any(holes(R)[0] for R in _quarter_turns()) else None


def _quarter_turns() -> list:
    """A turn that brings each axis, each way, to +z."""
    out = []
    for k in range(3):
        for s in (1.0, -1.0):
            z = s * np.eye(3)[k]
            x = np.eye(3)[(k + 1) % 3]
            out.append(np.array([x, np.cross(z, x), z]))
    return out


def _seam_on_boards(study, mounting, screws, seam, n) -> None:
    """Where the screws end in a board's nuts, what throws the halves apart
    comes into the cover through the board: a load on its ledges, and a case
    of the study."""
    if not seam:
        return
    on = {}
    for sc in screws:
        if sc.get("threadIn") == sc.get("through") and sc.get("through"):
            on.setdefault(sc["through"], []).append(sc)
    share = len(screws)
    for cid, mine in on.items():
        it = next(q for q in mounting["items"] if q["id"] == cid)
        F = -float(seam["force"]) * len(mine) / share * np.asarray(n, float)
        at = np.mean([sc["at"] for sc in mine], axis=0)
        it["loads"] = list(it.get("loads") or []) + [{"name": "seam", "force": _r(F, 3), "at": _r(at, 3)}]
        study["loadCases"] = list(study.get("loadCases") or []) + [
            {"name": f"seam-{cid}", "loads": [{"region": f"mount-{cid}", "force": _r(F, 3), "at": _r(at, 3)}]}]


def _swept_out(items, where, paths, n, ext_m) -> dict:
    """{half: shapes} where the other half can have no wall: what lies
    between a part that sits in it and the cut the part comes out through,
    straight along the lift."""
    import trimesh

    from .shapes import MeshShape, manifold_from_trimesh, trimesh_from_manifold
    out = {"base": [], "cover": []}
    for it in items:
        home = where.get(it["id"], "base")
        away = np.asarray(n, float) * (1.0 if home == "base" else -1.0)
        legs = it.get("legs") or []
        if len(legs) != 1 or not isinstance(legs[0], tuple) or abs(float(np.dot(np.asarray(legs[0][0], float), away))) < 0.999:
            continue
        T = trimesh.geometry.align_vectors(away, [0, 0, 1])
        m = manifold_from_trimesh(it["meshes"][0].copy().apply_transform(T))
        lo, hi = m.bounding_box()[2], m.bounding_box()[5]
        col = m.project().extrude(hi - lo + 200.0).translate((0.0, 0.0, 0.5 * (lo + hi)))
        back = np.linalg.inv(T)
        man = col.transform(back[:3]) ^ ext_m
        if man.volume() > 1.0:
            out["cover" if home == "base" else "base"].append(MeshShape(trimesh_from_manifold(man)))
    return out


def _open_ports(study, solids, ext, t, base_dir) -> tuple:
    """(ports, cuts, shut): the product's openings a rib would shut, `t` mm past the skin: air
    slots, a lens's window (a room sensor's press ribs stood across its
    slots). One that a part stands in over more than half its mouth (a
    watch's display, a plug's socket, a button) is that part's, whose own
    clearance and way in keep it free: the board's ledges stand round it. Of
    that one only what is cut out of the half (`cuts`) is closed to them: a
    post on a dev board's corner was drawn in its plug's slot, and cut away.
    Where the part comes up to the outside and closes it (`shut`; skinribs.
    _filling's rule, which leaves what is drawn there), that is free and has no
    wall of the other half's in it: a watch's window is cut 1.4 mm on behind its
    display, and no stop could reach its board's edge."""
    import trimesh

    from .shapes import manifold_from_trimesh
    from .spec import _leg_direction, skin_openings
    out, cuts, shut = [], [], []
    for o in (study["skin"].get("openings") or []) if isinstance(study.get("skin"), dict) else []:
        if o.get("depth") is None:
            continue
        way = np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float)
        turn = trimesh.geometry.align_vectors(way, [0, 0, 1])[:3]

        def out_at(b):
            return float(np.where(way < 0, b[1], b[0]) @ -way)  # noqa: B023
        for cut, deep in zip(skin_openings([o], ext, base_dir), skin_openings([{**o, "depth": float(o["depth"]) + t}], ext, base_dir)):
            m = cut.to_manifold()
            lo, hi = np.array(m.bounding_box()[:3]), np.array(m.bounding_box()[3:])
            full, mouth = 0.5 * m.transform(turn).project().area(), min(out_at((lo, hi)), out_at(ext.bounds()))
            inside = [manifold_from_trimesh(q) ^ m for q in solids if (q.bounds[0] < hi).all() and (q.bounds[1] > lo).all()]
            seen = sum((q.transform(turn).project() for q in inside[1:]), inside[0].transform(turn).project()).area() if inside else 0.0
            if seen < full:
                out.append(deep)
            elif any(q.transform(turn).project().area() > full and out_at(np.reshape(q.bounding_box(), (2, 3))) > mouth - t for q in inside):
                shut.append(deep)                        # (to past the skin, or a sliver of "wall" is left behind the cut)
            else:
                cuts.append(cut)
    return out, cuts, shut


def _break_lip(out_dir, cuts_of, what: str, free=None) -> int:
    """Take breaks out of the lip and its room, in their files: `cuts_of(solid, more)` gives the solids to take out of
    one, `more` mm wider than asked. How many there were. free: (n, w, over) for `_no_slivers`: a rib that crosses the lip
    at a slant leaves no wedge of it standing (a pendant's motor rib left two)."""
    from .shapes import closed_in_file, shape_from_spec, trimesh_from_manifold
    gaps, kept = 0, None
    for name in ("lip", "lip-room"):
        path = os.path.join(out_dir, "cad", f"{name}.stl")
        m = shape_from_spec({"type": "mesh", "path": path}).to_manifold()
        # (a box's face can fall on the lip's own edges and leave slivers that close
        # up in the file: a few hundredths wider and it does not)
        for wider in (0.0, 0.03, 0.07, 0.13, 0.2):
            cuts = cuts_of(m, wider)
            left = m
            for b in cuts:
                left = left - b
            if free and cuts and name == "lip":
                clean = [q for q in _no_slivers(left, m, *free).decompose() if q.volume() > free[1] ** 3]
                left = sum(clean[1:], clean[0]) if clean else left
            if cuts and name == "lip-room" and kept is not None:
                # (and no room where the breaks left no lip: a hair of it notched the ribs a pendant's motor stands on)
                with_lip = [q for q in left.decompose() if (q ^ kept).volume() > 1e-3]
                left = sum(with_lip[1:], with_lip[0]) if with_lip else left
            whole = closed_in_file(trimesh_from_manifold(left)) if cuts else None
            if whole is not None or not cuts:
                break
        kept = left if name == "lip" else None
        gaps = max(gaps, len(cuts))
        if cuts:
            _write_closed(whole if whole is not None else trimesh_from_manifold(left), path,
                          "the " + name.replace("-", " ") + f" with its breaks for {what}")
    return gaps


def _past_ends(room, ends, w: float, c: float):
    """The lip's room run on by its clearance past every end of the lip: it is cut where the lip is, and a room sensor's front wall, thicker
    than its skin, stood against the ends and jammed four pairs in five."""
    import manifold3d as m3d

    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    more = []
    for e in ends:
        at, x, y, z = (np.asarray(e[k], float) for k in ("at", "along", "inward", "into"))
        V = np.asarray(room.vertices, float) - at
        V = V[np.linalg.norm(V - np.outer(V @ z, z), axis=1) < w + 2 * c]
        if len(V):
            lo, hi = (V @ z).min(), min((V @ z).max(), 0.0)
            y = y if np.cross(z, x) @ y > 0 else -y                          # a right-handed frame; the box is as wide either way
            a = 0.0 if y @ np.asarray(e["inward"], float) > 0 else -(w + 2 * c)
            if hi - lo > 1e-3:
                more.append(m3d.Manifold.cube([c + 0.2, w + 2 * c, hi - lo]).translate([-c, a, lo])
                            .transform(np.column_stack([x, np.cross(z, x), z, at])))
    if not more:
        return room
    return trimesh_from_manifold(m3d.Manifold.batch_boolean([manifold_from_trimesh(room), *more], m3d.OpType.Add))


def _lip_ends(out_dir, lip, screws, **by) -> tuple:
    """The lip with all its breaks made, in its files and its room's: its ends square and no stub left, and `lip` with what it
    came to (`_lip_read`). Returns (lip or None, warnings)."""
    import trimesh

    from . import lipruns
    w, h, files = lip["width"], lip["height"], [os.path.join(out_dir, "cad", f"{k}.stl") for k in ("lip", "lip-room")]
    (got, room), read = _lip_read(*(trimesh.load(p) for p in files), w, h, **by)
    if got is None:
        return None, [f"the lip: the joints, ribs and parts beside it leave no stretch of {lipruns.shortest(h, w):.1f} mm, the shortest "
                      "that carries a push at one place; left off"]
    _write_closed(got, files[0], "the lip")
    _write_closed(_past_ends(room, read.get("ends") or [], w, by["c"]), files[1], "the room the cover keeps round the lip")
    out, warn = {**lip, **read, "volume": round(float(got.volume), 1)}, []
    if by["seam"] and read.get("safetyFactor") is not None:
        out.update(load=by["seam"]["force"], ok=bool(read["safetyFactor"] >= 0.999 * by["goal"]))
        if not out["ok"]:
            warn.append(f"the lip: {w:g} mm thick, {h:g} mm tall and round {100 * read['cover']:.0f}% of the seam, it bends past its margin in a "
                        f"drop on its edge (safety {read['safetyFactor']:g} toward {read['toward']}); " + ("its screws have to take that push"
                        if screws else "make split.lip.width larger, or give the parts beside it more room"))
    if by["seam"] and read.get("open") and not screws:
        out["ok"] = False
        warn.append(f"the lip: nothing of it stands in the way of a push toward {read['open'][:4]}; only the snaps stop the halves sliding")
    return out, warn


def _lip_lets_go(out_dir, lip, screws, snaps, gives, ext, C, c, openings, drawn, by, off: float = 0.0) -> tuple:
    """The lip kept off the wall that its own half's teeth have to bend: ((lip, how it opens), warnings), or (None, warnings) where
    no lip is left. gives: the plan's reading of that half's bare skin, its teeth and what they may ask (`_wall_snaps`). off: mm
    the breaks are already grown by.

    A lip is as thick as the wall it stands on, and the wall bends short and hard at each of its ends: a pocket case's base read 1.6%
    strain bare, 3.2% with the lip up to 5.7 mm from each tooth (3.1 allowed), 4.1% with its board's stops as well. So the half is read
    as it is drawn, lip and stops on it, and the breaks beside the teeth grow until it opens within what it may, or until more of a
    break helps no further. A lip that no longer carries its own push is not taken."""
    import shutil

    from .shapes import shape_from_spec
    from .wallsnap import Give, bare_half, judged
    files = [os.path.join(out_dir, "cad", f"{k}.stl") for k in ("lip", "lip-room")]
    saved = [f"{p}.whole" for p in files]
    for a, b in zip(files, saved):
        shutil.copy(a, b)
    wall = bare_half(ext, C, "base", gives["wall"], [q for _i, q in openings])
    for m in [shape_from_spec(sn["shapes"]["ledge"], out_dir) for sn in snaps] + list(drawn):
        wall = wall + m.to_manifold()
    teeth = [(np.array(q["at"]), np.array(q["inward"]), snaps[0]["bar"]["tooth"], gives["toothHeight"]) for q in gives["teeth"]]
    best, lh = None, lip["height"]
    try:
        for more in [q for q in (0.0, 3.0, 6.0, 9.0) if q >= off]:
            if more > off:
                for a, b in zip(saved, files):
                    shutil.copy(a, b)

                def beside(_m, wider, more=more):
                    out = []
                    for sn in snaps:
                        tab, _slit = sn.get("span") or _bar_span(sn["bar"], c, sn["side"])
                        lo, hi = sorted(tab)
                        out.append(shape_from_spec(sn["frame"].box((-2.0 - wider, sn["deep"] + wider), (lo - c - more - wider, hi + c + more + wider),
                                                                   (-lh - 3, lh + 3))).to_manifold())
                    return out
                _break_lip(out_dir, beside, "the wall its snaps bend open")
            now, warn = _lip_ends(out_dir, lip, screws, **by)
            if best and (now is None or now.get("ok") is False and (best[1] or {}).get("ok") is not False):
                break
            try:
                m = max((wall + shape_from_spec({"type": "mesh", "path": files[0]}).to_manifold() if now else wall).decompose(), key=lambda q: q.volume())
                give = Give(m, gives["n"], gives["wall"], gives["E"], gives["nu"])
            except ValueError as exc:
                if best is None:
                    return ((now, None) if now else None), warn + [f"the wall its snaps bend was not read with the lip on it: {exc}"]
                break
            try:
                ride = give.ride(teeth, gives["by"])
                read = judged(ride, give.let_go(teeth, gives["arm"], gives["way"]), gives) if ride else {"ok": False, "why": "a tooth is not on it"}
            finally:
                give.close()
            read["lipOff"] = more
            use = max(read["strain"] / gives["allowable"], read["strainAcross"] / gives["allowableAcross"]) if "strain" in read else math.inf
            # the wall at the lip's ends comes first: a stop's own foot, a sharp corner here and rounded as it is made, no break
            # of the lip mends
            bends = read.get("strain", math.inf) > gives["allowable"]
            falls = best is None or read.get("strain", math.inf) < 0.97 * best[2].get("strain", math.inf)
            if best is None or read["ok"] or falls and (bends, use) < best[0]:
                best = (bends, use), now, read, warn, [open(p, "rb").read() for p in files]
            if read["ok"] or not (bends and falls) or now is None:
                break
        for p, b in zip(files, best[4]):
            with open(p, "wb") as fh:
                fh.write(b)
    finally:
        for p in saved:
            os.remove(p)
    _use, now, read, warn, _files = best
    if not read["ok"]:
        warn = warn + [f"snaps: with its lip and stops on it, the wall the teeth bend does not open freely: {read['why']}"]
    return ((now, read) if now else None), warn


def _meets(sock, port, a) -> bool:
    """Whether a plug comes to the socket through this opening: they overlap, and the line down the socket's middle along
    `a` runs through its cut. A box alone took a room sensor's air slots, 1 mm above its port, for the port, and drew
    a ring 39 x 17 x 3.3 mm round them."""
    (la, ha), (lb, hb) = (np.asarray(q.bounds(), float) for q in (sock, port))
    if not (np.minimum(ha, hb) > np.maximum(la, lb)).all():
        return False
    c, far = 0.5 * (la + ha), float(np.linalg.norm(hb - lb) + np.linalg.norm(ha - la))
    return bool((port.sdf(c - np.arange(0.0, far, 0.1)[:, None] * a) < 0).any())


class _Within:
    """Inside both shapes."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def sdf(self, X):
        return np.maximum(self.a.sdf(X), self.b.sdf(X))


def _moved(shape, v, cad: str, name: str) -> str:
    """The path of `shape`'s mesh, moved by v."""
    from .shapes import trimesh_from_manifold
    path = os.path.join(cad, f"{name}.stl")
    _write_closed(trimesh_from_manifold(shape.to_manifold().translate(tuple(float(q) for q in v))), path, name)
    return path


def _cleared(way, seat, ext, openings) -> list:
    """[(inward, depth)]: the `openings`, (inward, hole as it was given, hole as cut) each, that a part's `way` in goes past without touching the wall round
    them, past its own place, `seat`. None of that wall is in its way, and the room to spare drawn round the part is no
    reason to cut it: a watch's socket goes by 0.1 mm inside its window and the room round it took 0.46 mm off the rim."""
    out = []
    m = (way.to_manifold() - seat.to_manifold()) ^ ext.to_manifold()
    for a, q, cut in openings:
        depth = float(np.max(np.asarray(q.bounds(), float) @ a))
        if (m - cut.to_manifold()).trim_by_plane(tuple(-a), -depth).volume() <= 0.01:
            out.append((a, depth))
    return out


def _through_wall(way, half, ext, ports, thick: float, cleared=()):
    """What a part's `way` in takes off this half's wall, `thick`, beside the `ports` it stands in, (inward, hole) each;
    None for nothing. A sliver of less than a hundredth of a cubic millimetre is no wall. cleared: `_cleared`'s."""
    import manifold3d as m3d

    from .shapes import trimesh_from_manifold
    if not ports:
        return None
    m, out = way.to_manifold() ^ half.to_manifold(), []
    for a, depth in cleared:
        m = m.trim_by_plane(tuple(a), depth)
    for a, q in ports:
        # no deeper than the hole is
        out.append(m.trim_by_plane(tuple(-a), -float(np.max(np.asarray(q.bounds(), float) @ a))))
    m = m3d.Manifold.batch_boolean(out, m3d.OpType.Add)
    wall = m ^ ext.to_manifold()
    for _a, q in ports:
        wall = wall - q.to_manifold()
    if wall.volume() <= 0.01:
        return None
    # (what of it is inside the shell takes nothing off)
    P = np.vstack([trimesh_from_manifold(wall).triangles_center, trimesh_from_manifold(wall).sample(4000, seed=0)])
    if not (ext.sdf(P) > -thick + 0.05).any():
        return None
    # (a turn's sweep leaves crumbs of no volume, and slivers the file's single precision tears open)
    left = [q for q in m.simplify(0.002).decompose() if q.volume() > 0.01]
    return trimesh_from_manifold(m3d.Manifold.batch_boolean(left, m3d.OpType.Add))


class _Before:
    """What lies short of `end` along `a`."""

    def __init__(self, a, end):
        self.a, self.end = a, end

    def sdf(self, X):
        return X @ self.a - self.end


def _free_end(face, d, openings, ports, force: float, travel: float, study) -> _Before | None:
    """Where a socket's face that takes a push `d` across its port has to
    end: past the ring round the port nothing need stand behind it, so it is a
    cantilever with the force spread along it. Of its section there, each piece
    bending about its own middle (I in all, the furthest c from it), the root
    carries s = F L c / (2 I) and the end moves F L^3 / (8 E I): L is the lesser
    of what gives the strength over the goal and what gives the `travel` it may
    have. On a watch front faces 5 mm long read 0.61 of a goal of 1.5, and one
    of two legs a millimetre square moved 0.5 mm under 8 N where 0.1 is let.
    None for a push along the port, or a face that ends sooner."""
    from .joints import _material, _strengths
    from .spec import _leg_direction
    if face is None:
        return None
    mat, pr = study.get("material"), study.get("process")
    mat = _material(mat[0] if isinstance(mat, list) else mat)
    st = _strengths(mat, pr.get("type") if isinstance(pr, dict) else pr)
    s = min(st["inPlane"], st["across"]) / float((study.get("goal") or {}).get("safetyFactor") or 2.0)
    for o, q in zip(openings, ports):
        a = np.asarray(_leg_direction(o.get("inward", "+z"), "inward"), float)
        if abs(d @ a) > 0.5:
            continue
        root = float(np.max(np.asarray(q.bounds(), float) @ a))
        if float((np.asarray(face.vertices) @ a).max()) <= root:
            continue
        cut = face.section(plane_origin=(root + 1e-3) * a, plane_normal=a)
        inertia, c = 0.0, 0.0
        for loop in cut.discrete if cut is not None else ():
            # (Green's theorem: the loop's area, centroid and second moment along d)
            u, v = np.asarray(loop) @ d, np.asarray(loop) @ np.cross(a, d)
            k = u[:-1] * v[1:] - u[1:] * v[:-1]
            area = 0.5 * k.sum()
            if abs(area) < 1e-6:
                continue
            mid = ((u[:-1] + u[1:]) * k).sum() / (6.0 * area)
            inertia += abs(((u[:-1] ** 2 + u[:-1] * u[1:] + u[1:] ** 2) * k).sum() / 12.0 - area * mid ** 2)
            c = max(c, float(np.abs(u - mid).max()))
        if inertia <= 0.0:
            continue
        L = min(2.0 * inertia * s / (force * c), (8.0 * float(mat.E) * inertia * travel / force) ** (1.0 / 3.0))
        if float((np.asarray(face.vertices) @ a).max()) > root + L:
            return _Before(a, root + L)
    return None


def _touching(face, sock, shift: float, d=None):
    """The pieces of a socket's face that it meets before its legs have given `shift` mm (pushed along `d`), or None. What the room of a
    board leaves past it is none: a room sensor's cover had a hood 0.5 mm over the board its socket hangs under, tied
    to the wall with webs, that nothing ever reached."""
    import trimesh
    if face is None:
        return None
    near = [q for q in face.split(only_watertight=False) if _stands_off(q, sock, d) <= shift]
    return trimesh.util.concatenate(near) if near else None


def _going_way(path, straight, at):
    """The way a socket moves last as it goes in: `path` (its board's) or straight through the cut, seen from it."""
    from .capture import leave_direction
    return -leave_direction(path if path is not None else straight, at=at)


def _rib_sizes(study, sock, rooms, comps, cid, mounting, base_dir) -> dict:
    """What capture.crush_ribs needs of the process, the material and the board the socket is soldered to. band: one dimension of the half (the
    board's stop to the rib) at the process's band, and where the socket sits on its board, mounts.PART_TOL; float_: the play the board's own room
    leaves it, none where tape, glue or screws hold it."""
    from .dfm_reference import limits
    from .fits import _process_of
    from .joints import _material, _strengths
    from .mounts import PART_TOL
    from .spec import PROCESSES
    from .shapes import shape_from_spec
    mat, pr = study.get("material"), study.get("process")
    mat = _material(mat[0] if isinstance(mat, list) else mat)
    st = _strengths(mat, pr.get("type") if isinstance(pr, dict) else pr)
    kind, _build, holes = _process_of(study)
    got = joint_tolerance(holes, None, [0.0, 0.0, 1.0], float(np.ptp(np.asarray(sock.bounds()), axis=0).max()))
    c = next(c_ for c_ in comps if c_["id"] == cid)
    by = {c_["id"]: c_ for c_ in comps}
    root = by.get(c.get("installedOn"), c)
    held = next((it.get("held") for it in (mounting or {}).get("items") or [] if root["id"] in (it.get("members") or [it["id"]])), None)
    free = _play_drawn(shape_from_spec(rooms[f"room-{root['id']}"], base_dir), root["shape"]) if root is not c and f"room-{root['id']}" in rooms and not held else 0.0
    detail = (limits(kind) or {}).get("minDetail") or (PROCESSES.get(kind) or {}).get("minFeature") or 0.8
    # (pressed, not pulled: the bond between layers does not set it)
    return {"strength": st["inPlane"], "width": detail, "band": math.hypot(2.0 * got["face"], PART_TOL),
            "worst": 2.0 * got["face"] + PART_TOL, "bias": got["bias"], "float_": free}


def _joined(meshes):
    import manifold3d as m3d

    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    return trimesh_from_manifold(m3d.Manifold.batch_boolean([manifold_from_trimesh(m) for m in meshes], m3d.OpType.Add))


def _play_drawn(room, part) -> float:
    """mm a part's room is wider than it, all round (mounts.rooms grows it evenly)."""
    (a, b), (c, d) = room.bounds(), part.bounds()
    return max(float(np.min(np.r_[np.subtract(c, a), np.subtract(b, d)])), 0.0)


def _stands_off(face, sock, d=None) -> float:
    """mm between a socket and the nearest of a face, all over it: a flat face has corners alone in its mesh, and under a watch's
    socket, which is round there, they read 0.11 mm where the face stands 0.04 off it. `d`: how far the socket goes along it until
    it meets the face with a side that looks that way, within 18 degrees, what friction of 0.3 holds: under the round of its corner it lifts."""
    import trimesh
    P = np.vstack([np.asarray(face.vertices), np.asarray(trimesh.sample.sample_surface(face, 3000, seed=0)[0])])
    if d is None:
        return float(np.min(sock.sdf(P)))
    d, e = np.asarray(d, float), 0.05
    for s_ in np.arange(0.0, 2.0, 0.01):
        q = P - s_ * d
        q = q[sock.sdf(q) <= 0.0]
        if len(q):
            looks = np.stack([sock.sdf(q + e * u) - sock.sdf(q - e * u) for u in np.eye(3)], axis=1)
            if (looks @ d > 0.95 * np.linalg.norm(looks, axis=1)).any():
                return float(s_)
    return math.inf


def _overhang(sock, d, ports, most: float) -> float:
    """How far past the socket's face toward d its opening runs, mm; 0 where that is over `most`: a face that thick
    stands wholly inside the opening there, and is no thicker for it."""
    lo, hi = np.asarray(sock.bounds(), float)
    k = int(np.argmax(np.abs(d)))
    ax = [np.linspace(lo[i], hi[i], 25) for i in range(3)]
    ax[k] = np.array([hi[k] if d[k] > 0 else lo[k]])
    F = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    far = 0.0
    for q in ports:
        inside = [s for s in np.arange(0.0, most + 0.05, 0.05) if (q.sdf(F + s * d) < 0).any()]
        if inside and inside[-1] < most:
            far = max(far, float(inside[-1]) + 0.05)
    return far


def _pad_breaks(pads, n, clear):
    """`_break_lip`'s cuts for the cover's socket faces (manifolds): where one meets the lip, a box round what meets
    it, right through along the lift. The lip ran between a watch's wall and its plug's stops, and its room cut them
    back to a bridge 0.6 mm thick (#203)."""
    import manifold3d as m3d

    def cuts(m, more):
        out = []
        for q in pads:
            both = q ^ m
            if both.volume() > 1e-3:
                b = np.array(both.bounding_box()).reshape(2, 3)
                far = clear + more + 20.0 * np.abs(np.asarray(n, float))
                out.append(m3d.Manifold.cube(tuple(np.ptp(b, axis=0) + 2 * far)).translate(tuple(b[0] - far)))
        return out
    return cuts


def _bent(gives, ext, up) -> list:
    """What of a half its teeth bend open: [(point, mm along the wall and in over the floor)]. Pushed at one point of its free edge a
    wall bends at its foot over about twice its height to either side: there a tenth of what it is under the push (a cantilever plate's,
    Jaramillo 1950). Its height is taken from the outside of the floor, which folds with it."""
    lo, hi = np.asarray(ext.bounds(), float)
    foot = float(np.where(up > 0, lo * up, hi * up).sum())
    return [(np.asarray(q["at"], float), 2.0 * (float(np.asarray(q["at"], float) @ up) - foot)) for q in gives["teeth"]]


def _draw_mounts(study, mounting, C, where, paths, halves, ext, t, c_fit, lip, snaps, screws, r_ring, r_sleeve,
                 out_dir, base_dir, lip_by=None, gives=None):
    """mounts.draw for the two halves: ({region: half}, report, warnings).
    Neither half's features stand where a joint is, or past the cut into
    where the other half's wall comes down; nor, where there is another
    place, on the wall a tooth bends open (`gives`, `_wall_snaps`')."""
    import trimesh

    from . import mounts as mt
    from .motion import legs_from_spec
    from .shapes import (
        MeshShape,
        Offset,
        closed_in_file,
        manifold_from_trimesh,
        shape_from_spec,
        trimesh_from_manifold,
    )
    from .spec import study_from_dict

    probe = {k: v for k, v in study.items() if k in ("name", "designSpace", "skin", "material", "minMember")}
    st = study_from_dict({**probe, "supports": [{"shape": {"type": "sphere", "center": [0, 0, 0], "r": 1.0}}],
                          "loadCases": [{"name": "x", "loads": [{"region": "skin", "force": [0, 0, -1.0]}]}]},
                         base_dir=base_dir)
    skin = next(r.shape for r in st.preserve if r.id == "skin")
    n = np.asarray(C.n, float)
    sites = []
    for sn in snaps:
        sites += [shape_from_spec(sn["shapes"][k], out_dir) for k in ("hook", "ledge", "room")]
    for sc in screws:
        a = np.asarray(sc["at"], float)
        # (one that ends in a board's nut has nothing past it)
        over = 0.0 if sc.get("threadIn") == sc.get("through") and sc.get("through") else 60.0
        sites.append(shape_from_spec({"type": "cylinder", "p0": _r(a - 60.0 * n), "p1": _r(a + over * n),
                                      "r": round(max(r_ring, r_sleeve) + c_fit, 3)}))
    for it in mounting["items"]:
        leg = (paths.get(it["id"]) or {}).get("insertFrom")
        it["legs"] = legs_from_spec(leg) if leg is not None else None
    ids = [it["id"] for it in mounting["items"]]
    front = set()
    for sc in screws:
        it = next((q for q in mounting["items"] if q["id"] == sc.get("through")), None)
        if it is not None:
            it["held"] = it.get("held") or "screws"
            if _out_the_front(it["legs"], n) and where.get(it["id"]) == "cover":
                front.add(it["id"])
                it.setdefault("pulls", []).append(np.asarray(sc["at"], float))
    others = [shape_from_spec(k["shape"], base_dir) for k in study.get("keepOut") or []
              if k.get("id") not in {m for it in mounting["items"] + mounting["others"] for m in it["members"]}
              and not mt.is_room(k.get("id"), {it["id"] for it in mounting["items"]})]
    ext_m = ext.to_manifold()
    under = _swept_out(mounting["items"], where, paths, n, ext_m)
    ports, cuts, shut = _open_ports(study, [m for it in mounting["items"] + mounting["others"] for m in it["meshes"]], ext, t, base_dir)
    for man in (q.to_manifold() ^ ext_m for q in shut):
        if man.volume() > 1.0:
            for sd in under:
                under[sd].append(MeshShape(trimesh_from_manifold(man)))

    def kept(sd):
        # as `trim` below: its own side of the cut, clear of the other half's
        # wall, or where the other half's parts come out, so it has no wall
        def sdf(p):
            d = ext.sdf(p)
            past = np.minimum(halves[sd].sdf(p), d + t + c_fit)
            for m in under[sd]:
                past = np.minimum(past, m.sdf(p))
            return np.maximum(d, past)
        return sdf
    shells = [mt.Shell(sd, sg * n, _Half(halves[sd], skin).sdf, sites + others,
                       {i for i in ids if where.get(i, "base") == sd} - front, kept(sd), ports=ports, cuts=cuts, shut=shut) for sd, sg in (("base", 1.0), ("cover", -1.0))]
    for sh in shells if gives else ():
        if sh.id == gives["half"]:
            sh.bends = _bent(gives, ext, sh.up)
    if front:
        # a part that goes into the cover from its front sits the other way up in it, on ledges off the side wall
        legs = {it["id"]: it["legs"] for it in mounting["items"] if it["id"] in front}
        shells[1].ways = legs
        shells.append(mt.Shell("cover^", n, shells[1].solid, sites + others, front, shells[1].keep, front=True, ports=ports, cuts=cuts, shut=shut, ways={
            **{i: next(it["legs"] for it in mounting["items"] if it["id"] == i) or [(-n, None)] for i in ids
               if where.get(i, "base") == "cover"}, **{i: [(-n, None)] for i in ids if where.get(i, "base") == "base"}}))
    if lip:
        files = [os.path.join(out_dir, "cad", f"{k}.stl") for k in ("lip", "lip-room")]
        shells[0].lip = shape_from_spec({"type": "mesh", "path": files[0]}).to_manifold()
        made = _lip_read(*(trimesh.load(p) for p in files), lip["width"], lip["height"], **lip_by)[0][0]
        shells[0].lip_ends = manifold_from_trimesh(made) if made is not None else shells[0].lip - shells[0].lip
    inner = Offset(ext, -(t + c_fit)).to_manifold()
    trim = {sd: (halves[sd].to_manifold() ^ ext_m) + inner for sd in halves}
    for sd in trim:
        for m in under[sd]:
            trim[sd] = trim[sd] + m.to_manifold()
    r = mt.draw(study, mounting["items"], ext, shells, out_dir, trim=trim, extra=mounting["others"])
    half, warn = dict(r["half"]), list(r["warnings"])
    if lip:
        # the lip breaks where one of the cover's ribs comes down through it,
        # as it does at a snap
        lip["gapsForMounts"] = _break_lip(out_dir, lambda m, more: [
            b for f, b in mt.clear_boxes(r["result"], "cover", c_fit + more) if (f["solid"] ^ m).volume() > 1e-3], "ribs",
            (C.n, lip["width"], over) if (over := _free_lip(C, lip["height"])) else None)
    if r["empty"]:
        got, w_ = mounting["cradles"](r["empty"])
        study["preserve"] += [{"id": f"mount-{k}", "shape": v} for k, v in got.items()]
        half.update({f"mount-{k}": where.get(k, "base") for k in got})
        warn += w_ + [f"{k}: no rib fits round it; a cradle instead" for k in got]
    return half, r["report"], warn


# ---------------------------------------------------------------------------
# checks on the parts as built


def verify_snap(snap: dict, material, pitch: float | None = None, deflection: float | None = None) -> dict:
    """The hook as drawn (report snapsGeometry[i]["hook"]), solved on cut
    cells: its root held, the barb pushed in by the undercut. Reads the
    largest surface strain (max principal stress / E, in the beam) and the
    force it takes. Compare with snap_cantilever's numbers."""
    import trimesh
    from scipy.sparse.linalg import spsolve

    from .cutcell import cut_from_mesh
    from .fem import Stiffness
    from .materials import material_from_spec
    from .shapes import shape_from_spec

    t0 = time.time()
    mat = material_from_spec(material[0] if isinstance(material, list) else material)
    hook = snap["hook"]
    root_box, beam_box = hook["shapes"][0], hook["shapes"][1]
    sh = shape_from_spec(hook)
    man = sh.to_manifold().to_mesh()
    tm = trimesh.Trimesh(np.asarray(man.vert_properties)[:, :3], np.asarray(man.tri_verts), process=True)
    R = np.asarray(beam_box["axes"], float)
    u, w = R[0], R[1]
    tb = float(beam_box["size"][0])
    pitch = float(pitch or tb / 4.0)
    nu = mat.nu
    cg = cut_from_mesh(tm, pitch, nu)
    root = shape_from_spec(root_box)
    rc = np.asarray(root_box["center"], float)
    bc = np.asarray(beam_box["center"], float)
    down = (bc - rc) / np.linalg.norm(bc - rc)      # root -> beam: along the beam (the -n of the frame)

    def held_nodes(mesh):
        xyz_ = mesh.node_xyz
        return (root.sdf(xyz_) <= 0.5 * pitch) & ((xyz_ - rc) @ down <= 0.0)

    # only the cells joined to the root (a corner cell touching nothing
    # else would leave the system singular)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m0 = cg.mesh
    ne, nn = m0.n_elem, m0.n_nodes
    rows = np.repeat(np.arange(ne), 8)
    A = coo_matrix((np.ones(ne * 8), (rows, ne + m0.enode.ravel())), shape=(ne + nn, ne + nn))
    _k, lab = connected_components(A, directed=False)
    good = np.unique(lab[ne + np.flatnonzero(held_nodes(m0))])
    cg = cg.restrict(np.isin(lab[:ne], good))
    m = cg.mesh
    xyz = m.node_xyz
    # held where the root meets its half (the root block's far half)
    ext_r = np.asarray(root_box["size"], float)
    held = held_nodes(m)
    barb = shape_from_spec(hook["shapes"][2])
    tip = barb.sdf(xyz) <= 0.5 * pitch
    if not held.any() or not tip.any():
        raise ValueError("verify_snap: no nodes at the root or the barb")
    ndof = m.n_dof
    fixed = np.zeros(ndof, bool)
    fixed[(3 * np.flatnonzero(held)[:, None] + np.arange(3)).ravel()] = True
    K = cg.assemble(Stiffness(m, nu, fixed), float(mat.E)).tocsr()
    f = np.zeros(ndof)
    tipn = np.flatnonzero(tip)
    for k in range(3):
        f[3 * tipn + k] = u[k] / len(tipn)           # 1 N on the barb, inward
    free = np.flatnonzero(~fixed)
    x = np.zeros(ndof)
    x[free] = spsolve(K[free][:, free], f[free])
    disp = float(np.mean(x.reshape(-1, 3)[tipn] @ u))
    y = float(deflection) if deflection is not None else float(snap.get("deflection") or 0.8)
    scale = y / disp
    sig = cg.nodal_stress(x * scale, float(mat.E))
    # max principal stress along the beam
    along_b = (xyz - rc) @ down
    in_beam = (along_b > 0.5 * ext_r[2] + pitch) & (along_b < along_b.max() - 1.0)
    sxx = np.zeros(len(xyz))
    S = np.zeros((len(xyz), 3, 3))
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = sig[:, 0], sig[:, 1], sig[:, 2]
    S[:, 0, 1] = S[:, 1, 0] = sig[:, 3]
    S[:, 1, 2] = S[:, 2, 1] = sig[:, 4]
    S[:, 0, 2] = S[:, 2, 0] = sig[:, 5]
    sxx = np.einsum("i,nij,j->n", down, S, down)
    peak = float(np.abs(sxx[in_beam]).max()) if in_beam.any() else float("nan")
    _ = w
    return {"strain": peak / float(mat.E), "force": scale, "deflection": y, "pitch": pitch,
            "cells": int(m.n_elem), "seconds": round(time.time() - t0, 1),
            "held": "the root block's cover side; the cover itself taken as rigid (reads the beam a little stiff)"}


def check_closed(base_mesh, cover_mesh, normal, hooks: list | None = None, step: float = 0.5,
                 travel: float | None = None) -> dict:
    """The built halves together: overlap where they sit closed (should be
    nothing), and the cover lifting off along `normal` with its snap hooks
    taken out (they bend past the ledges; verify_snap checks that), the
    most they overlap on the way."""
    import manifold3d as m3d

    from .shapes import manifold_from_trimesh, shape_from_spec

    n = _vec_of(normal)
    B = manifold_from_trimesh(base_mesh)
    C = manifold_from_trimesh(cover_mesh)
    closed = float((B ^ C).volume())
    if hooks:
        H = m3d.Manifold.batch_boolean([shape_from_spec(h).to_manifold() for h in hooks], m3d.OpType.Add)
        C = C - H
    lo, hi = np.asarray(cover_mesh.bounds)
    blo, bhi = np.asarray(base_mesh.bounds)
    ext_n = lambda a_, b_: float(np.abs(n) @ (np.asarray(b_) - np.asarray(a_)))  # noqa: E731
    travel = float(travel or ext_n(blo, bhi) + ext_n(lo, hi))
    worst, at = 0.0, 0.0
    for d in np.arange(step, travel + step, step):
        v = float((B ^ C.translate(tuple(d * n))).volume())
        if v > worst:
            worst, at = v, float(d)
    return {"closedOverlap": round(closed, 4), "liftOverlap": round(worst, 4), "liftOverlapAt": at,
            "ok": closed < 1.0 and worst < 0.5}


def run_split(study_path: str, out_dir: str, split: dict | None = None, base_dir: str | None = None) -> dict:
    """Read a study (with a `split` block, or give one), write
    <out>/<name>-base.study.json, <name>-cover.study.json and split.json;
    every mesh either names is copied into <out>/cad/."""
    study = json.load(open(study_path))
    base = base_dir or os.path.dirname(os.path.abspath(study_path))
    os.makedirs(out_dir, exist_ok=True)
    r = apply_split(study, split, out_dir=out_dir, base_dir=base)
    paths = {}
    for side, st in r["studies"].items():
        st = json.loads(json.dumps(st))
        _localize(st, out_dir, base)
        p = os.path.join(out_dir, f"{st['name']}.study.json")
        json.dump(st, open(p, "w"), indent=1)
        paths[side] = p
        r["studies"][side] = st
    json.dump(r["report"], open(os.path.join(out_dir, "split.json"), "w"), indent=1, default=float)
    r["studyPaths"] = paths
    return r


def _localize(study, out_dir, base_dir):
    """Point every mesh at a copy in <out>/cad/ (the lip meshes are there
    already), so each half's study is self-contained."""
    import shutil
    cad = os.path.join(out_dir, "cad")
    os.makedirs(cad, exist_ok=True)
    done = {}

    def walk(v):
        if isinstance(v, dict):
            if v.get("type") == "mesh" and isinstance(v.get("path"), str) and not v["path"].startswith("cad/"):
                src = v["path"] if os.path.isabs(v["path"]) else os.path.join(base_dir or ".", v["path"])
                src = os.path.abspath(src)
                if src not in done:
                    stem, ext = os.path.splitext(os.path.basename(src))
                    name, k = stem + ext, 1
                    while os.path.exists(os.path.join(cad, name)) and \
                            os.path.abspath(os.path.join(cad, name)) != src:
                        name = f"{stem}-{k}{ext}"
                        k += 1
                    if os.path.abspath(os.path.join(cad, name)) != src:
                        shutil.copyfile(src, os.path.join(cad, name))
                    done[src] = name
                v["path"] = f"cad/{done[src]}"
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(study)
