"""Is the plate behind a seat whole? A face that a body sits on (`loads[].mate`) is no kept region, so `transitions` does not read it.

Two readings of each such face on a finished part (`seats`):

- ragged edge: walk the face's own edges (its outline, and the bores through it) and measure how far in from each the plate starts. Flush is
  drawn, and so is a land that stays the same (a rounded corner); further in than the thinnest member is a face the part does not use there.
  Where the land wanders by over DETAIL within SPAN, the plate's edge is torn, by a grid that could not place it or a cut that grazed it;
- dimples: the plate's back, read through the plate. Where most of it lies at one depth, a smooth quadric is taken out (a plate may be drawn
  crowned or tapered) and what is left is hollows and lumps.

And one of each drawn mounting plate the body carries (`rims`, seatband.carried): how much of its rim stands bare. A plate the body stops
short of all round is a flange, drawn so; one it runs past here and stops short of there is a disc sticking out of the skin.

The limits are `transitions`': DETAIL, what three layers hide, and RAGGED, twice the worst designer's part. Read 2027-01-02 on one robot arm's
elbow seat (629 mm of edge): made before seatband.py 13% of the edge ragged and 65% of the back dimpled, drawn by hand 1.5% and 0%,
made with seatband.py 0% and 3%. Its shoulder hub: 45% of the rim bare before seatband.wrap, 0% after. Assumed: a back that wanders by over DETAIL on more
than RAGGED of its area shows; no designer's part was read for that number.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .transitions import DETAIL, LEAST, RAGGED, SPAN, _Rays

GRID = 0.125    # mm between readings on the face
ROUND = 2.0     # mm in from the plate's edge its back may be rounded


def _maps(study, face, rays, member):
    from .mate import _frame

    sh, top, way = face
    lo, hi = (np.asarray(v, float) for v in sh.bounds())
    a, b = _frame(way)
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - top
    u, v = (np.arange((box @ e).min() - 1.0, (box @ e).max() + 1.0, GRID) for e in (a, b))
    flat = (top + u[:, None, None] * a + v[None, :, None] * b).reshape(-1, 3)
    use = np.asarray(sh.sdf(flat - 1e-3 * way)) < 0
    for k in study.keep_out:
        use &= np.asarray(k.shape.sdf(flat - DETAIL * way)) > 0
    d, inside = np.full(len(flat), np.inf), np.zeros(len(flat), bool)
    d[use], inside[use] = rays(flat[use] - DETAIL * way, np.tile(-way, (int(use.sum()), 1)))
    n = (len(u), len(v))
    return flat.reshape(*n, 3), use.reshape(n), inside.reshape(n), np.where(inside, d + DETAIL, 0.0).reshape(n)


def seats(study, mesh) -> list[dict]:
    """[{"at", "edge", "ragged", "raggedShare", "back", "dimpled", "dimpledShare", "ok", "why"}], one for each mated face."""
    from .mate import mated_faces

    faces = mated_faces(study)
    if not faces:
        return []
    rays, member, out = _Rays(mesh), float(study.min_member or 2.0), []
    for face in faces:
        P, use, on, depth = _maps(study, face, rays, member)
        row = {"at": None, "edge": 0.0, "ragged": 0.0, "raggedShare": 0.0, "back": None, "dimpledShare": 0.0}
        why = []
        rim = use & ~ndimage.binary_erosion(use)
        # how far in from each bit of the edge the plate starts, and how much that wanders along it
        land, size = ndimage.distance_transform_edt(~on) * GRID, 2 * int(round(SPAN / GRID)) + 1
        high = ndimage.maximum_filter(np.where(rim & (land < member), land, -np.inf), size)
        low = ndimage.minimum_filter(np.where(rim, land, np.inf), size)
        torn = (rim & (land > 0) & (land < member) & (high - low > DETAIL + GRID))[rim]
        # (cells of a slanted edge are one each way: its length is their count times 4 / pi, over the axes' average)
        edge, bad = rim.sum() * GRID * 4.0 / np.pi, torn.sum() * GRID * 4.0 / np.pi
        row.update(edge=round(float(edge), 1), ragged=round(float(bad), 1), raggedShare=round(float(bad / max(edge, 1e-9)), 3))
        where = P[rim][torn]
        if row["raggedShare"] > RAGGED and bad > LEAST:
            why.append(f"ragged edge: {bad:.0f} of {edge:.0f} mm where the plate stops short of the face's edge and wanders by over {DETAIL} mm")
        deep = float(np.median(depth[on])) if on.any() else 0.0
        plate = on & (np.abs(depth - deep) < 0.5 * member)
        if on.any() and plate.sum() > 0.5 * on.sum():
            far = ndimage.distance_transform_edt(ndimage.binary_erosion(np.pad(plate, 1)))[1:-1, 1:-1] * GRID
            q = far > ROUND
            if q.sum() * GRID ** 2 > member ** 2:
                x = (P[q] - P[q].mean(0)) @ np.linalg.svd(P[q][::7] - P[q].mean(0), full_matrices=False)[2][:2].T
                A = np.column_stack([np.ones(len(x)), x, x ** 2, x[:, 0] * x[:, 1]])
                left = depth[q] - A @ np.linalg.lstsq(A, depth[q], rcond=None)[0]
                off = np.abs(left) > DETAIL
                row.update(back=round(deep, 2), dimpledShare=round(float(off.mean()), 3), wander=round(float(np.ptp(np.percentile(left, [5, 95]))), 3))
                if off.mean() > RAGGED:
                    why.append(f"dimples: {off.mean():.0%} of the back of the {deep:.1f} mm plate is over {DETAIL} mm off one smooth surface")
                    where = P[q][off] if not len(where) else where
        if len(where):
            row["at"] = where[len(where) // 2].round(1).tolist()
        row["ok"], row["why"] = not why, why
        out.append(row)
    return out


def rims(study, mesh) -> list[dict]:
    """[{"region", "rim", "bare", "bareShare", "at", "ok", "why"}], one for each drawn mounting plate the body carries."""
    from .reconstruct import _flat_faces
    from .seatband import carried

    rays, out = _Rays(mesh), []

    def solid(p):
        return rays(p, np.tile([0.0, 0.0, 1.0], (len(p), 1)))[1]

    member = float(study.min_member or 2.0)
    for i, sh, at, n, thick in carried([r.shape for r in study.preserve], study.design_space, [k.shape for k in study.keep_out], member,
                                       0.5, solid):
        lateral = next(f for a, m, f in _flat_faces(sh) if np.asarray(m) @ n > 0.999)
        lo, hi = (np.asarray(v, float) for v in sh.bounds())
        ax = [np.arange(a - 1.0, b + 1.0, GRID) for a, b in zip(lo - at, hi - at)]
        p = np.stack(np.meshgrid(*[x if abs(n[j]) < 0.9 else np.zeros(1) for j, x in enumerate(ax)], indexing="ij"), -1).reshape(-1, 3) + at
        p = p - ((p - at) @ n + 0.5 * thick)[:, None] * n
        lat = lateral(p)
        p = p[(lat > DETAIL) & (lat <= DETAIL + GRID)]
        # a bore's own edge is no rim: what lies nearer the middle than the plate does
        p = p[np.asarray(sh.sdf(p + 2.0 * (DETAIL + GRID) * _toward(at, p, n))) < 0]
        ok = np.min([q.sdf(p) for q in study.design_space], axis=0) < 0
        for k in study.keep_out:
            ok &= np.asarray(k.shape.sdf(p)) > 0
        p = p[ok]
        bare = ~solid(p)
        share = float(bare.mean()) if len(p) else 0.0
        bad = RAGGED < share < 1.0 - RAGGED
        out.append({"region": study.preserve[i].id, "bareShare": round(share, 3), "ok": not bad,
                    "at": p[bare][bare.sum() // 2].round(1).tolist() if bare.any() else None,
                    "why": [f"bare rim: the body runs past {1 - share:.0%} of this {thick:g} mm plate's rim and leaves {share:.0%} sticking out"]
                    if bad else []})
    return out


def _toward(at, p, n):
    d = at - p
    d -= (d @ n)[:, None] * n
    return d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
