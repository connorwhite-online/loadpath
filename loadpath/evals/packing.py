"""
How often placement misses a layout that exists.

Two sets, laid out by `placement.place` alone (no walls, ribs or strength):

- **made**: a form and a parts list cut to fit it. A layout is drawn first, parts and the gaps between them, and the
  parts are then handed over turned and in no place. So a layout exists, and a part left out is a miss, not a full box.
  `blocks` are boxes cut from the cavity; `nested` is a board with tall parts on both faces and cells lying in the
  room beside them; `round` is a puck with a square board and cells in the segments round it; `turned` is a form
  whose only layout has a part between quarter turns; `stacked` is parts lying on each other in a tall form.
- **products**: evals/products.py and evals/interiors, their own briefs and rules.

    python -m loadpath.evals.packing [--only blocks,nested] [--jobs 2] [--json out.json]

A row says what was placed, the least clearance measured on exact distances against the clearance asked, whether the
parts kept their outline (a rigid motion of the mesh handed in, to 0.001 mm), and the seconds. A made case is only
counted when its own layout passes that same reading, so the answer key is checked by the ruler it is used with.
The seeds are fixed: do not pick them by result.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

__all__ = ["CASES", "made", "score", "run"]

SKIN, MARGIN = 1.2, 0.3
PLAY = 0.15             # mm more than the clearance in every gap of the drawn layout: under a grid cell on purpose


def _round_box(size, r, at=(0, 0, 0), seg=32):
    import manifold3d as m3
    s = np.asarray(size, float)
    ball = m3.Manifold.sphere(r, seg)
    c = [ball.translate(tuple(np.asarray(v) * (0.5 * s - r))) for v in np.ndindex(2, 2, 2) for v in [2.0 * np.array(v) - 1.0]]
    return m3.Manifold.batch_hull(c).translate(tuple(at))


def _box(lo, hi):
    import manifold3d as m3
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m3.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))


def _tm(k):
    import trimesh
    m = k.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))


def _cut(rng, lo, hi, n, gap):
    """n boxes from the box lo..hi by guillotine cuts, `gap` between them."""
    out = [(np.asarray(lo, float), np.asarray(hi, float))]
    while len(out) < n:
        i = int(np.argmax([np.prod(b - a) for a, b in out]))
        a, b = out.pop(i)
        k = int(np.argmax((b - a) * rng.uniform(0.7, 1.0, 3)))
        x = a[k] + (b[k] - a[k]) * rng.uniform(0.35, 0.65)
        p, q = b.copy(), a.copy()
        p[k], q[k] = x - 0.5 * gap, x + 0.5 * gap
        out += [(a, p), (q, b)]
    return out


def made(kind: str, seed: int) -> dict:
    """{exterior (Manifold), parts: [(id, Manifold where the drawn layout has it, rule dict)]} of one case."""
    import manifold3d as m3
    rng = np.random.default_rng([seed, sum(map(ord, kind))])
    gap = MARGIN + PLAY
    wall = SKIN + gap
    parts, rule = [], {"rotate": "any"}
    if kind in ("blocks", "stacked"):
        size = rng.uniform([60, 34, 16], [90, 50, 24]) if kind == "blocks" else rng.uniform([34, 34, 60], [46, 46, 80])
        r = 5.0
        ext = _round_box(size, r)
        # the largest box inside the rounded cavity: in from each side by what its corner needs
        rc = r - wall
        inset = wall + rc * (1 - 1 / np.sqrt(3))
        h = 0.5 * size - inset
        for i, (a, b) in enumerate(_cut(rng, -h, h, int(rng.integers(4, 7)), gap)):
            parts.append((f"part-{i}", _box(a, b), rule))
    elif kind == "nested":
        size = rng.uniform([64, 36, 17], [84, 48, 21])
        r = 4.0
        ext = _round_box(size, r)
        h = 0.5 * size - wall - (r - wall) * (1 - 1 / np.sqrt(3))
        z = rng.uniform(-1.5, 1.5)
        pcb = _box((-h[0], -h[1], z), (h[0], h[1], z + 1.6))
        x1, x2 = -h[0] + rng.uniform(0.25, 0.4) * 2 * h[0], h[0] - rng.uniform(0.25, 0.4) * 2 * h[0]
        board = pcb + _box((-h[0], -h[1], z + 1.5), (x1, h[1], h[2])) + _box((x2, -h[1], -h[2]), (h[0], h[1], z + 0.1))
        parts = [("board", board, rule),
                 ("cell-top", _box((x1 + gap, -h[1], z + 1.6 + gap), (h[0], h[1], h[2])), rule),
                 ("cell-under", _box((-h[0], -h[1], -h[2]), (x2 - gap, h[1], z - gap)), rule)]
    elif kind == "round":
        R, H = rng.uniform(24, 32), rng.uniform(14, 18)
        ext = m3.Manifold.cylinder(H, R, R, 96).translate((0, 0, -0.5 * H))
        ri, hz = R - wall - 0.05, 0.5 * H - wall
        a = 0.60 * ri
        parts = [("board", _box((-a, -a, -hz), (a, a, hz)), rule)]
        for i in range(4):
            x0 = a + gap
            y = np.sqrt((0.985 * ri) ** 2 - (0.90 * ri) ** 2)
            c = _box((x0, -y, -hz), (0.90 * ri, y, hz)).rotate((0, 0, 90.0 * i))
            parts.append((f"cell-{i}", c, rule))
    elif kind == "turned":
        # a wedge-shaped form (a doorstop, a stand): the slab lies along its slope
        L, H, W = rng.uniform(70, 90), rng.uniform(36, 46), rng.uniform(30, 38)
        tri = m3.CrossSection([[(0, 0), (L, 0), (0, H)]])
        ext = m3.Manifold.extrude(tri, W).rotate((90, 0, 0)).translate((0, 0.5 * W, 0))
        s = np.hypot(L, H)
        ang = np.degrees(np.arctan2(H, L))
        t = rng.uniform(5.0, 7.0)
        n = np.array([H, 0, L]) / s
        u = np.array([L, 0, -H]) / s
        d0 = wall + 0.05

        def room(p, H=H, L=L, s=s):
            return min(p[0], p[2], (L * H - H * p[0] - L * p[2]) / s) - wall
        top = np.array([0, 0, H], float)
        xs = np.linspace(0, s, 4001)
        ok = [x for x in xs if min(room(top + x * u - d0 * n), room(top + x * u - (d0 + t) * n)) >= 0]
        x0, x1 = ok[0], ok[-1]
        slab = _box((x0, -0.5 * W + wall, -d0 - t), (x1, 0.5 * W - wall, -d0)).rotate((0, ang, 0)).translate((0, 0, H))
        parts = [("cell", slab, {"rotate": "any"})]
    else:
        raise ValueError(kind)
    return {"exterior": ext, "parts": parts}


CASES = [f"{k}-{i}" for k in ("blocks", "stacked", "nested", "round", "turned") for i in range(4)]


def _handed(name, body, rng):
    """The part as a parts list gives it: square to its own sides, centred, at a random quarter turn."""
    from ..placement import _R24
    m = _tm(body)
    T = np.eye(4)
    if name == "cell" and not np.allclose(np.ptp(m.bounds, axis=0).prod(), m.volume, rtol=1e-3):
        T = np.linalg.inv(m.bounding_box_oriented.primitive.transform)
    R = np.eye(4)
    R[:3, :3] = _R24[int(rng.integers(24))]
    M = R @ T
    m.apply_transform(M)
    c = np.eye(4)
    c[:3, 3] = -m.bounds.mean(axis=0)
    m.apply_transform(c)
    return m, c @ M


def _solid(m):
    from ..shapes import MeshShape
    return MeshShape(m)


def least_room(exterior, bodies: dict) -> dict:
    """{id: mm of clearance, the least of to the skin and to every other part}, by closest points between the solids."""
    import igl
    import trimesh
    from ..placement import _dense
    pts = {k: np.vstack([_dense(m, 0.6), m.vertices]) for k, m in bodies.items()}
    out = {}

    def sd(q, m):
        return igl.signed_distance(np.asarray(q, float), np.asarray(m.vertices, float), np.asarray(m.faces, np.int64),
                                   sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]
    for k, q in pts.items():
        r = float((-sd(q, exterior)).min()) - SKIN
        for j, m in bodies.items():
            if j != k:
                r = min(r, float(sd(q, m).min()), float(sd(pts[j], bodies[k]).min()))
        out[k] = round(r, 3)
    return out


def score(case: str, **kw) -> dict:
    """One made case, placed and read."""
    from .. import placement
    kind, seed = case.rsplit("-", 1)
    c = made(kind, int(seed))
    rng = np.random.default_rng(int(seed) + 99)
    ext = _tm(c["exterior"])
    key = least_room(ext, {n: _tm(b) for n, b, _ in c["parts"]})
    if min(key.values()) < MARGIN - 1e-3:
        return {"case": case, "error": f"the drawn layout is not sound: {key}"}
    comps, mine = [], {}
    for n, b, rule in c["parts"]:
        m, _ = _handed(n, b, rng)
        mine[n] = m
        comps.append({"id": n, "shape": _solid(m), "mass": abs(m.volume) * 2e-6, "place": "auto", **rule})
    t0 = time.time()
    r = placement.place(_solid(ext), comps, skin=SKIN, margin=MARGIN, **kw)
    sec = time.time() - t0
    lay = r["best"]
    bodies = {k: v for k, v in (lay or {}).get("meshes", {}).items() if k not in r["blocked"]}
    rigid = True
    for k, m in bodies.items():
        # the report's matrix is rounded to 1e-6 (turn) and 1e-4 mm: over a 100 mm part that is 2e-4 mm
        M = np.asarray(lay["components"][k]["matrix"])
        q = mine[k].vertices @ M[:3, :3].T + M[:3, 3]
        rigid = rigid and q.shape == m.vertices.shape and bool(np.abs(q - m.vertices).max() < 1e-3)
    room = least_room(ext, bodies) if bodies else {}
    vol = {n: abs(m.volume) for n, m in mine.items()}
    return {"case": case, "parts": len(comps), "placed": len(bodies), "ok": not r["blocked"],
            "volumePlaced": round(sum(vol[k] for k in bodies) / sum(vol.values()), 3),
            "fill": round(sum(vol.values()) / abs(ext.volume), 3), "least": min(room.values(), default=None),
            "asked": MARGIN, "outline": rigid, "seconds": round(sec, 1), "pitch": round(r["pitch"], 3),
            "blocked": {k: str(v.get("reason"))[:200] for k, v in r["blocked"].items()}}


def _one(a):
    try:
        return score(a)
    except Exception as e:              # noqa: BLE001  a case that stops is a row, not the end of the table
        return {"case": a, "error": f"{type(e).__name__}: {e}"}


def run(cases, jobs=1) -> list:
    if jobs <= 1:
        return [_one(c) for c in cases]
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    out = []
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
        from concurrent.futures import as_completed
        for f in as_completed([ex.submit(_one, c) for c in cases]):
            out.append(f.result())
            print(json.dumps(out[-1]), flush=True)
    return sorted(out, key=lambda r: cases.index(r["case"]))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="loadpath.evals.packing")
    ap.add_argument("--only", help="kinds or cases, comma separated")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    want = (a.only or "").split(",") if a.only else None
    cases = [c for c in CASES if not want or c in want or c.rsplit("-", 1)[0] in want]
    rows = run(cases, a.jobs)
    good = [r for r in rows if "error" not in r]
    for r in rows:
        print(f"{r['case']:<12} " + (r["error"] if "error" in r else
              f"{r['placed']}/{r['parts']} parts  {100 * r['volumePlaced']:.0f}% of their volume  fill {100 * r['fill']:.0f}%  "
              f"least {r['least']} of {r['asked']}  outline {'kept' if r['outline'] else 'CHANGED'}  {r['seconds']} s"))
    print(f"{sum(r['ok'] for r in good)} of {len(good)} layouts found; {sum(r['placed'] for r in good)} of "
          f"{sum(r['parts'] for r in good)} parts placed; {sum(r['seconds'] for r in good):.0f} s")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
