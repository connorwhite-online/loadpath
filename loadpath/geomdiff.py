"""
What changed between two delivered parts of one study family (an edited
interface, a moved hole, a re-run with another load): both meshes are
voxelized on one shared grid and the difference is reported as volumes and as
connected pieces of added and removed material, each named after the study
region it sits against.

Pitch: the smallest length the studies ask the part to hold (minMember, the
process's minimum feature, minHole, a pinned shell's wall; DEFAULT_MIN_MEMBER
when none is given), over two, so the smallest member the study allows spans
two voxels. A grid over `budget` voxels is coarsened (voxels.choose_pitch) and
the pitch used is reported. Both meshes go through voxels.mesh_solid with the
same bounds, so a surface the two share voxelizes identically and cancels:
the only voxels in the diff are ones the geometry really moved.

Names: ids from the studies (preserve, keepOut, the regions loads and
supports name, and a load case's name for a load drawn as a shape), never
indices. Material added in B is void in A, so it sits where A had a hole or a
gap: it is named against study A's regions. Material removed from A is void in
B and is named against study B's. `regionOwn` gives the nearest region in the
study the material belongs to. Distance is the smallest |sdf| of the piece's
voxels to a region's shape (0 when it touches or lies in it).

Checked against: a box with a drilled hole whose hole moves (tests/test_geomdiff.py):
the diff is the two crescents of the swept hole, each named after the hole's id.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .voxels import choose_pitch, grid_for, mesh_solid

__all__ = ["geometry_diff", "diff_pitch", "named_regions"]

# voxels a smallest member spans; a one-voxel member is a staircase, not a shape
_VOXELS_PER_MEMBER = 2.0
# voxels in the shared grid before the pitch is coarsened
_BUDGET = 60_000_000
# points of a piece tested against each region's sdf (an even subsample)
_SAMPLE = 4000


def diff_pitch(study_a, study_b=None) -> float:
    """Pitch (mm) for a diff of these studies: the smallest minMember, process
    minimum feature, minHole or pinned shell wall in either, over two."""
    lens = []
    for st in (study_a, study_b):
        if st is None:
            continue
        lens.append(float(st.length_scale))
        proc = getattr(st, "process", None)
        if proc is not None and getattr(proc, "min_feature", None):
            lens.append(float(proc.min_feature))
        if getattr(st, "min_hole", None):
            lens.append(float(st.min_hole))
        lens += [float(t) for _, t in (getattr(st, "shells", None) or []) if t]
    return min(lens) / _VOXELS_PER_MEMBER


def named_regions(study) -> list[tuple[str, str, object]]:
    """[(id, kind, shape)] of everything the study names that has a place:
    preserve and keepOut regions, the regions its loads and supports use
    (resolved to those shapes), and loads/supports drawn as a bare shape (the
    load case's name, or "support" with the id of none)."""
    out, seen = [], set()
    by_id = {}
    for kind, rs in (("preserve", study.preserve), ("keepOut", study.keep_out)):
        for r in rs:
            if r.id:
                out.append((r.id, kind, r.shape))
                by_id[r.id] = r.shape
                seen.add((r.id, kind))
    for sp in study.supports:
        if sp.region is None and sp.shape is not None:
            continue  # no study id to name it by
        if sp.region in by_id:
            out.append((sp.region, "support", by_id[sp.region]))
    for case in study.load_cases:
        for ld in case.loads:
            if ld.region in by_id:
                out.append((ld.region, "load", by_id[ld.region]))
            elif ld.region is None and ld.shape is not None:
                out.append((case.name, "load", ld.shape))
    return out


def _sdf_abs(shape, pts) -> float:
    try:
        return float(np.min(np.abs(shape.sdf(pts))))
    except Exception:  # noqa: BLE001 - a shape with no distance is skipped
        return float("inf")


def _nearest(regions, pts) -> tuple | None:
    """(id, kind, distance) of the region nearest the points, or None."""
    best = None
    for rid, kind, shape in regions:
        d = _sdf_abs(shape, pts)
        # on a tie the drawn region (preserve, keepOut) outranks the role
        # (load, support) that points at the same shape
        if np.isfinite(d) and (best is None or d < best[2] - 1e-9):
            best = (rid, kind, d)
    return best


def _pieces(mask, origin, pitch, regions_far, regions_own, sign) -> list[dict]:
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return []
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    objs = ndimage.find_objects(lab)
    out = []
    for i in range(1, n + 1):
        sl = objs[i - 1]
        idx = np.argwhere(lab[sl] == i) + np.array([s.start for s in sl])
        pts = origin + idx * pitch
        samp = pts if len(pts) <= _SAMPLE else pts[np.linspace(0, len(pts) - 1, _SAMPLE).astype(int)]
        far = _nearest(regions_far, samp)
        own = _nearest(regions_own, samp)
        out.append({
            "region": far[0] if far else None,
            "kind": far[1] if far else None,
            "distance": round(far[2], 3) if far else None,
            "regionOwn": own[0] if own else None,
            "distanceOwn": round(own[2], 3) if own else None,
            "centroid": [round(float(v), 3) for v in pts.mean(0)],
            "volume": round(float(counts[i]) * pitch ** 3, 3),
            "voxels": int(counts[i]),
            "sign": sign,
        })
    out.sort(key=lambda p: -p["volume"])
    return out


def geometry_diff(mesh_a, mesh_b, study_a, study_b=None, pitch: float | None = None,
                  budget: int = _BUDGET) -> dict:
    """Compare two delivered meshes (trimesh) of one study family.

    Returns {"pitch", "pitchFrom", "volumeA", "volumeB", "added", "removed",
    "iou", "unchanged", "addedPieces", "removedPieces"} (volumes in mm3).
    `iou` = |A and B| / |A or B|; each piece carries region (the study id it
    sits against), kind, distance, regionOwn, distanceOwn, centroid, volume.
    `pitch` overrides the study-derived one (see diff_pitch)."""
    study_b = study_b if study_b is not None else study_a
    derived = diff_pitch(study_a, study_b)
    p = float(pitch) if pitch else derived
    lo = np.minimum(mesh_a.bounds[0], mesh_b.bounds[0])
    hi = np.maximum(mesh_a.bounds[1], mesh_b.bounds[1])
    used = choose_pitch(hi - lo, p, budget)
    ga, oa, _ = mesh_solid(mesh_a, used, bounds=(lo, hi))
    gb, ob, _ = mesh_solid(mesh_b, used, bounds=(lo, hi))
    if ga.shape != gb.shape or not np.allclose(oa, ob):
        raise ValueError("the two meshes did not voxelize on one grid")
    v = used ** 3
    both, either = int((ga & gb).sum()), int((ga | gb).sum())
    added, removed = gb & ~ga, ga & ~gb
    ra, rb = named_regions(study_a), named_regions(study_b)
    # added material is void in A: it sits where A had a hole; removed is void in B
    ap = _pieces(added, oa, used, ra, rb, "added")
    rp = _pieces(removed, oa, used, rb, ra, "removed")
    return {
        "pitch": round(used, 4),
        "pitchFrom": "study" if not pitch else "caller",
        "pitchWanted": round(p, 4),
        "coarsened": used > p * (1 + 1e-9),
        "volumeA": round(float(ga.sum()) * v, 3),
        "volumeB": round(float(gb.sum()) * v, 3),
        "added": round(float(added.sum()) * v, 3),
        "removed": round(float(removed.sum()) * v, 3),
        "iou": round(both / either, 6) if either else 1.0,
        "unchanged": round(float(both) * v, 3),
        "addedPieces": ap,
        "removedPieces": rp,
    }
