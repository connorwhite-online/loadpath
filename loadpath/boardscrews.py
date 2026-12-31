"""
Screws through a board's own holes, closing the halves and holding the board.

A small product seldom has wall deep enough for a snap or a screw post, and
it does not need one: its board already has round holes. This reads them off
the component's mesh and says what a screw does in each (shells.py places
it):

- **through**: the screw passes (the bore is at least 1.08 of its diameter,
  ISO 273's fine series less a printed-model's rounding, and open at both
  ends). A post on the base carries the head, a post on the cover takes the
  thread, the board sits between.
- **nut**: the bore is about the screw's own diameter and faces the base: a
  soldered nut or standoff, which component models draw at nominal size. The
  screw stops in it, so it joins the base to the *board*; the halves stay
  shut only if the board bears on the cover, from the far side: the board
  goes in through the cover's front and sits on ledges there (mounts.py), as
  in the watch this was read from (docs/images/interiors/watch-maker-screws.png).

What each holds is the least of its thread (pi D L tau in plastic, Malloy
1994; or the steel screw's proof load on its ISO 898-1 stress area when it
runs in a metal nut) and the ring under its head sheared through the base.
Assumed: the nut's own solder joint is stronger than an M2 screw's thread in
plastic would be; give `split.screws` false if it is not.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["round_holes", "uses", "screw_area", "head_shear"]

_PITCH = {1.6: 0.35, 2.0: 0.4, 2.5: 0.45, 3.0: 0.5, 4.0: 0.7, 5.0: 0.8, 6.0: 1.0, 8.0: 1.25, 10.0: 1.5}
_PASSES = 1.08          # of the nominal diameter: the least bore a screw goes through


def screw_area(nominal: float) -> float:
    """The tensile stress area (mm^2) of a coarse ISO thread, ISO 898-1."""
    p = _PITCH[min(_PITCH, key=lambda d: abs(d - nominal))]
    return math.pi / 4 * (nominal - 0.9382 * p) ** 2


def head_shear(head: float, grip: float, tau: float) -> float:
    """N to shear the ring under a head through `grip` mm of plastic."""
    return math.pi * head * grip * tau


def round_holes(mesh, n, step: float = 0.25, r_max: float = 6.0, steps: bool = False) -> list:
    """[{at, r, lo, hi, openLow, openHigh}] of the round holes along unit
    vector n: `at` a point on the axis, lo and hi its ends' levels along n.
    `steps`: each step of a stepped bore on its own, not as one hole."""
    import trimesh
    n = np.asarray(n, float)
    T = trimesh.geometry.align_vectors(n, [0, 0, 1])
    m = mesh.copy()
    m.apply_transform(T)
    z0, z1 = m.bounds[:, 2]
    levels = np.arange(z0 + 0.5 * step, z1, step)
    found, cuts = [], []
    from shapely.geometry import Point
    for z in levels:
        s = m.section([0, 0, 1], [0, 0, z])
        polys = []
        if s is not None:
            p2, back = s.to_2D(to_2D=np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -z], [0, 0, 0, 1]]))
            polys = list(p2.polygons_full)
        cuts.append(polys)
        for p in polys:
            for ring in p.interiors:
                c = np.asarray(ring.coords)
                q = 0.5 * (c.min(axis=0) + c.max(axis=0))
                d = np.linalg.norm(c - q, axis=1)
                if len(c) < 7 or d.max() > r_max or d.max() < 0.4 or np.ptp(d) > 0.08 * d.max() + 0.02:
                    continue
                for f in found:
                    if np.linalg.norm(f["c"] - q) < 0.15 and abs(f["r"] - d.max()) < 0.1 and z - f["hi"] < 1.6 * step:
                        f["hi"] = z
                        break
                else:
                    found.append({"c": q, "r": float(d.max()), "lo": z, "hi": z})
    out = []
    back = np.linalg.inv(T)[:3, :3]
    for f in found:
        lo, hi = f["lo"] - 0.5 * step, f["hi"] + 0.5 * step
        pt = Point(*f["c"])

        def shut(sel):
            return any(p.covers(pt) for z, polys in zip(levels, cuts) if sel(z) for p in polys)
        at = back @ np.array([f["c"][0], f["c"][1], 0.0])
        out.append({"at": at, "r": f["r"], "lo": float(lo), "hi": float(hi),
                    "openLow": not shut(lambda z: z < f["lo"]), "openHigh": not shut(lambda z: z > f["hi"])})
    if steps:
        return out
    # one bore drawn in steps (a countersink, a nut on a board) is one hole: its narrowest part
    out.sort(key=lambda h: h["r"])
    kept = []
    for h in out:
        same = next((k for k in kept if np.linalg.norm(k["at"] - h["at"]) < 0.2), None)
        if same is None:
            kept.append({**h, "faceLow": h["lo"], "faceHigh": h["hi"]})
        else:
            same["faceLow"], same["faceHigh"] = min(same["faceLow"], h["lo"]), max(same["faceHigh"], h["hi"])
    return kept


def uses(hole: dict, nominal: float, head: float) -> str | None:
    """What a screw of this size does in a hole: 'through', 'nut' or None."""
    d = 2.0 * hole["r"]
    if d >= _PASSES * nominal:
        return "through" if hole["openLow"] and hole["openHigh"] and d <= head - 0.4 else None
    if d >= 0.8 * nominal and hole["openLow"] and hole["hi"] - hole["lo"] >= 0.8 * nominal:
        return "nut"
    return None
