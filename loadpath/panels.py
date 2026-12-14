"""Panel mode of `loadpath resurface` (`--panels`): a car exterior surfaced
the way automotive Class A is done. Not one closed body: a continuous theme
surface trimmed into open panels at the shut lines, with wheels, glass,
lamps and mirrors left as parts of their own.

1. Pieces. A mesh file's pieces: each primitive of a glTF scene (with its
   material) or the file's one mesh, welded by position
   (exterior.load_mesh's weld) and split into parts joined through shared
   edges (two sheets touching at a point are two pieces).
2. Classified by measurement (`classify`). A closed piece is a part (a
   wheel, a lamp, a mirror body). A transparent material is glass. An open
   piece is a panel when most of its area is seen from outside by an
   observer standing on the ground (rays cast from samples of every piece
   towards directions of the upper hemisphere, the ground blocking every
   ray that goes down, each piece an occluder), it is one sheet (no edge on
   three faces, no sheets meeting at a point, no two faces turned against
   each other: `sheet_defects`) and its chart lays it flat (LSCM runs,
   turns no triangle over and lays no two parts of it on each other:
   `chart_or_why`, `_overlapped`; where a tessellation's fold turns a few
   over, the panel is charted again around them and they are relaxed flat,
   `_unfold`; where that does not lay them flat, or the chart overlaps, it
   is given a chart that cannot fold, `_embed`, before it is given up).
   Seen but not one sheet (a
   vent's louvres on their plate) is "nonmanifold"; a sheet no chart lays
   flat is "unchartable"; a panel no surface fits is "unfitted": each a
   part, with its reason (`why`), so no one piece stops the run. Neither a
   panel's size (a fuel door is a panel) nor its holes (trimmed) decide.
   A sheet seen only in part (a grille behind its opening) is a recessed
   part; one never seen (a cabin) is hidden. Then whether a sheet is skin
   (`mounted`, over the panels and the seen parts that are not one sheet
   or have no chart): one that turns onto itself by 1/n of a turn, n >= 3,
   about a principal axis within the shape gate is "turned" (a rim:
   `turned`); one inside the cylinder a turned piece sweeps (a closed
   tyre's too), or going round its axis (`_round_about`: an open tyre), is
   "wheel" (a caliper behind the spokes); then a panel lying on a larger
   seen sheet (nearer its normal than its tangent plane, inside it, no
   further off it than the car's shut-line gap: `gap_width`) on most of
   its area is "attached" (a badge, a trim bit). Parts are reported and
   passed through to a mesh file beside the STEP, never sealed into the
   body. A run whose seen sheets (a wheel's parts left out) are not
   mostly panels, or whose largest seen sheet is not one, stops (`skin`):
   no rule drops a car's body silently.
3. Shut lines (`shut_lines`). For every panel boundary vertex, the nearest
   point on another panel's boundary. A pair is a gap when the gap vector
   is square to both boundaries and lies in both tangent planes (each
   within 45 degrees: nearer square than parallel, nearer tangent than
   normal), the two edges run alongside each other (within 45 degrees) and
   the match is mutual (the edge across has this panel across it too); an
   opening across the underside, or between a free edge and a neighbour's
   corner, is not. Among those, a run of gap widths a decade
   wider than the rest (a window opening without its glass) is cut off at
   the widest jump in sorted widths when that jump exceeds the narrow
   class's own spread. Each pair's width is the median of its runs. Where
   two panels' edges lie within the tolerance of each other there is no
   gap: a seam (pieces of one sheet a modeller's export cut apart, each
   tessellated on its own; or a crease). Seams are left out of the
   widest-jump cut. A boundary's normals are the plane through the
   panel's vertices within two mean edges, and its tangents the chord
   between the points one edge either side (`_boundary`): a noisy mesh's
   slivers turned single triangles' normals and segments past the 45
   degree tests and broke its lines into runs.
4. One theme surface across the gaps (`theme`). Class A trims panels from
   theme surfaces that run across the shut lines, so two panels' highlights
   are one highlight; here panels joined by shut lines are put on one
   cubic B-spline whenever one carries them: their meshes merged with a
   strip of triangles across every gap between them (`_merge`), charted
   as one (libigl LSCM, scaled to mm), and fitted to all their vertices
   within the tolerance (`_carry`). Groups are judged before any is
   solved: a shut line joins its panels when one smooth surface carries
   both sides of it within the tolerance where it is (`_carries`: a
   quadric through both panels' vertices around each centreline point,
   median of its RMS along the line; the panels' own fits read a noisy
   car's lines as 10-30 degree creases); a panel leaves its set while the
   set's surface would need over
   REFINE^2 the poles its panels need alone (`_by_span`: a trim bit does
   not set a body's knots). Each group is fitted once; one whose chart
   turns a panel's triangles over, or whose fit misses some panels, loses
   them and the rest are fitted again. With a deadline each fit is priced
   before it is solved (`_Rate`, from the run's own timed solves) against
   its share of the time left (by area, of 1 / (1 + AFTER_FIT) of it),
   and a group over its share loses its finest panels until it fits.
   Knot span: the coarsest that meets the tolerance on each panel alone,
   the finest of those taken for the group, refined by at most one step;
   fairness (thin plate) the largest that keeps the RMS to the vertices
   within the noise where the tolerance is the noise's (twice its scatter)
   and within the tolerance where it was given (Morozov's discrepancy
   principle: as fair as the measurement allows, through the middle of the
   scatter). Poles no vertex reaches are set to the control net's
   membrane over the rest (`_harmonic_free`). A gap is bridged only where its two
   edges are a shut line: up to its measured width. A seam is stitched,
   not bridged (`_stitch`: each side's edges split at the other side's
   vertices), so its pieces chart as one sheet; whether one surface
   carries them is the fit's to say (a crease does not fit, and its
   pieces keep their own surfaces). A panel left on a
   surface of its own is fitted with its neighbours' vertices within two
   knot spans of each shut line (a cubic's reach), charted with it across
   the bridged gaps (`_patch`), so its surface carries on into theirs
   (when its share of a deadline affords it); never across a seam (a
   crease stays sharp).
5. Trimmed at the shut lines: at the gap's centreline (the midpoint of each
   gap pair) where a neighbour is, at the panel's own edge where none is
   (an arch, the sill, the glass opening), drawn every gap width along it
   and projected onto the surface from its own place in the chart, half a
   gap past the edge's, and from the edge's, the nearer kept (`trim_loops`,
   `_chart_map`: from a wrong place on a wrapped piece, a projection
   settles on the far side; at its chart places where the projection
   crosses itself). One open face per panel, one
   shell each, all in one STEP; ShapeFix only on a face not valid as
   built. Each loop is checked before a face is built from it
   (`_loop_problem`: not run to the surface's domain edge, not crossing
   itself), OpenCascade failing to build or fix the face is a why, not the
   run's end (`_trimmed`), and each face is checked before it is meshed,
   both ways: its edges (`trim_problem`: each pcurve in its surface's
   domain, each 3D curve on its loop, the surface reaching its loops), and
   its surface (`_extra_surface`: its area the panel's and the gap's band,
   and its points on the panel's source within the shape gate; the gate
   measures the source to the result and passed faces 100-200 times their
   panel's area). A face that fails or is not valid is tried once more on
   a surface of the panel's own fitted to hold its loops (`_held`, each
   loop point capped at the reach check's allowance, `_fit`'s `cap`; the
   row says `held`, why). Each face is meshed on its own, watched (`_tessellate`: a face not
   done in `FACE_SECONDS` is given up); a face that still fails either
   makes its panel an "unmeshable" part. The skin is checked again after
   these demotions (`skin`: a car whose faces held 6% of its skin passed).
   `deadline` bounds the whole run.
6. Graded like a design review. Per shut line, at its centreline points:
   the gap between the two panels' surfaces (G0), the angle between their
   normals (G1), the zebra stripe's offset across it (2 G1 of reflected
   direction, also in stripes of `classa.STRIPE_PITCH`) and the angle
   between the stripes on either side, worst over every light direction
   (`classa.stripe_kink`, the same closed form as a shared edge), with a
   zebra close-up of each line (`surfacequality._closeups`). A line is
   continuous when the offset is within Class A's tangent limit (2 x 0.1
   degrees) and the stripes bend less than 1 degree and gain or lose under
   one stripe (classa's thresholds and sources). A line whose surfaces turn
   by more than a design crease (classa.CREASE_DEG; median G1 along it) is
   a join (trim against a lamp lens, a bumper's lip), reported as one and
   not graded for continuity. Per panel the Class-A
   face checks (wiggle; one face has no inner edge for G0/G1/kink), and
   the shape gate (`resurface._distance_gate`) on the panel's own area,
   not a filled volume: samples of the source panel to their closest
   point on the panel's surface, or to its triangulated face where that
   point falls off the trimmed face (`offFace`: a trim that cut into the
   panel). The whole car's gate is over the skin as classified: a panel
   dropped since is sampled to the surface delivered (`dropped`), so
   dropping a panel does not pass the gate.

Not built: a fused mesh (one closed skin) has no panels to trim and is
refused; cutting one at grooves found in the mesh or at a caller's
`lines`/`view_lines` is the next step (docs/RESURFACE.md, Panels).

Assumed: the input is in mm once scaled and turned up (`size`, `scale`,
`up`, as `loadpath resurface`); a gap's two edges are flush to well under
its width; no body panel turns onto itself (a round or square flap on a
flat stretch would read as turned) or lies on another seen sheet. Checked
against
the code-generated panel car (benchmarks/panelcar.py, theme known): see
docs/RESURFACE.md, "Panels".
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

SAMPLES = 20000          # exposure samples over all pieces, by area
DIRECTIONS = 64          # upper-hemisphere directions each sample is tried in
SQUARE = np.cos(np.radians(45.0))   # nearer square than parallel, nearer tangent than normal
WHEEL_KINDS = ("turned", "wheel")   # a wheel's parts: not body, in or out of the skin's share


@dataclass
class Piece:
    name: str
    V: np.ndarray
    F: np.ndarray
    transparent: bool = False
    closed: bool = False
    kind: str = ""
    exposure: float = 0.0
    depth: float | None = None
    area: float = 0.0
    extra: dict = field(default_factory=dict)

    def mesh(self):
        import trimesh
        return trimesh.Trimesh(self.V, self.F, process=False)


# ---- reading --------------------------------------------------------------------

def _edges(F):
    """Each face's three edges as ids into the unique undirected edges:
    (ids (len(F), 3), unique edges (E, 2))."""
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), axis=1)
    u, inv = np.unique(e, axis=0, return_inverse=True)
    return inv.reshape(-1, 3), u


def _components(V, F):
    """(V, F) of each connected part, compact. Faces are joined through
    shared edges, not lone vertices: two sheets that touch at a point (a
    louvre's corner on its plate, a node's separate pieces welded where
    they meet) are two sheets."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    if not len(F):
        return []
    ids, u = _edges(F)
    M = coo_matrix((np.ones(ids.size), (np.repeat(np.arange(len(F)), 3), ids.ravel())), shape=(len(F), len(u))).tocsr()
    _, flab = connected_components(M @ M.T, directed=False)
    order = np.argsort(flab, kind="stable")
    cuts = np.cumsum(np.bincount(flab))[:-1]
    remap = -np.ones(n, np.int64)
    out = []
    for fi in np.split(order, cuts):
        fs = F[fi]
        used = np.unique(fs)
        remap[used] = np.arange(len(used))
        out.append((V[used], remap[fs]))
        remap[used] = -1
    return out


def sheet_defects(F):
    """What keeps a piece from being one surface sheet, counted: edges on
    three or more faces, vertices where sheets meet at a point (a fan that
    is not one), and edges whose two faces run it the same way (turned
    against each other). All zero for a sheet a chart can lay flat."""
    import igl
    F = np.asarray(F, np.int64)
    ids, u = _edges(F)
    per_edge = np.bincount(ids.ravel(), minlength=len(u))
    d = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2)
    _, dc = np.unique(d, axis=0, return_counts=True)
    vm = np.asarray(igl.is_vertex_manifold(F), bool)
    used = np.unique(F)
    return {"edges on three or more faces": int((per_edge > 2).sum()),
            "vertices where sheets meet at a point": int((~vm[used]).sum()),
            "edges turned against their neighbours": int((dc > 1).sum())}


def _transparent(material):
    if material is None:
        return False
    c = getattr(material, "baseColorFactor", None)
    mode = str(getattr(material, "alphaMode", None) or "").upper()
    alpha = 1.0 if c is None else float(np.asarray(c, float).ravel()[3]) / (255.0 if np.asarray(c).dtype.kind in "ui" else 1.0)
    return mode == "BLEND" and alpha < 1.0


def read_pieces(source, size=None, scale=None, up=None):
    """The pieces of a mesh file (or trimesh / Scene), scaled and turned up
    as `loadpath resurface` does (`size`: the longest extent in mm; `up`:
    the source's up axis, default +y for glTF, +z otherwise). Returns
    ([Piece], 4x4 transform)."""
    import trimesh

    from . import exterior as ex

    glb = isinstance(source, (str, os.PathLike)) and str(source).lower().endswith((".glb", ".gltf"))
    if isinstance(source, (str, os.PathLike)):
        loaded = trimesh.load(source, process=False)
    else:
        loaded = source
    if isinstance(loaded, trimesh.Scene):
        geoms = [(g.metadata.get("name") or f"piece{i}", g) for i, g in enumerate(loaded.dump(concatenate=False))]
    else:
        geoms = [(os.path.splitext(os.path.basename(str(source)))[0] if isinstance(source, (str, os.PathLike)) else "mesh",
                  loaded)]
    raw = []
    for name, g in geoms:
        if not isinstance(g, trimesh.Trimesh) or not len(g.faces):
            continue
        g = trimesh.Trimesh(np.asarray(g.vertices, float), np.asarray(g.faces, np.int64), process=False,
                            visual=g.visual)
        g.remove_infinite_values()
        ex._weld(g)
        mat = getattr(g.visual, "material", None)
        parts = _components(np.asarray(g.vertices, float), np.asarray(g.faces, np.int64))
        for j, (V, F) in enumerate(parts):
            raw.append(Piece(name if len(parts) == 1 else f"{name}.{j}", V, F, transparent=_transparent(mat)))
    if not raw:
        raise ValueError("panels: no triangles in the source")
    T = ex._up_matrix(up or ("+y" if glb else "+z"))
    allV = np.vstack([p.V for p in raw])
    s = float(scale) if scale else (float(size) / float(np.ptp(allV, axis=0).max()) if size else 1.0)
    T = T.copy()
    T[:3, :3] *= s
    for p in raw:
        p.V = p.V @ T[:3, :3].T + T[:3, 3]
        m = p.mesh()
        p.closed = bool(m.is_watertight)
        p.area = float(m.area)
    raw = __import__("loadpath.cut", fromlist=["fused"]).fused(raw)   # one closed skin: cut at its grooves (cut.py)
    return raw, T


# ---- classifying ----------------------------------------------------------------

def _hemisphere(k):
    """About `k` unit directions spread evenly over z >= 0 (a Fibonacci sphere's upper half)."""
    n = 2 * int(k)
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    a = np.pi * (1.0 + 5 ** 0.5) * i
    D = np.column_stack([r * np.cos(a), r * np.sin(a), z])
    return D[D[:, 2] >= 0.0]


def exposure(pieces, n=SAMPLES, k=DIRECTIONS, seed=0):
    """Per piece, the share of its area seen from outside by an observer on
    the ground: samples (by area) from which a ray towards at least one of
    `k` upper-hemisphere directions, on either side of the sheet, leaves
    every piece behind. Returns (shares, {piece: (samples, seen)})."""
    import trimesh

    allV, allF, off = [], [], 0
    for p in pieces:
        allV.append(p.V)
        allF.append(p.F + off)
        off += len(p.V)
    scene = trimesh.Trimesh(np.vstack(allV), np.vstack(allF), process=False)
    diag = float(np.linalg.norm(np.ptp(scene.vertices, axis=0)))
    eps = 1e-4 * diag
    D = _hemisphere(k)
    total = sum(p.area for p in pieces) or 1.0
    rng = np.random.default_rng(seed)
    shares, seen_by = [], {}
    for p in pieces:
        m = p.mesh()
        cnt = int(max(16, round(n * p.area / total)))
        X, fi = trimesh.sample.sample_surface(m, cnt, seed=int(rng.integers(1 << 30)))
        N = m.face_normals[fi]
        side = np.sign(N @ D.T)                                   # (cnt, k): which side of the sheet each ray leaves from
        O = (X[:, None, :] + eps * side[..., None] * N[:, None, :]).reshape(-1, 3)
        R = np.broadcast_to(D[None], (cnt, len(D), 3)).reshape(-1, 3)
        ok = side.ravel() != 0
        hit = np.ones(len(O), bool)
        hit[ok] = scene.ray.intersects_any(O[ok], R[ok])
        seen = (~hit).reshape(cnt, len(D)).any(1)
        shares.append(float(seen.mean()))
        seen_by[p.name] = (X, seen)
    return shares, seen_by


def chart_or_why(p):
    """A panel's chart (`_chart`), or why it has none: LSCM failed, the
    chart is not finite, or it folds (a triangle turned over: one surface
    over that chart would cover the panel twice) where charting it again
    around the folded triangles (`_unfold`) does not lay them flat and
    neither does a chart that cannot fold (`_embed`, marked
    `p.extra["embedded"]`), or it lays two parts of the panel on each
    other (`_overlapped`: a ramp past a full turn) and so does `_embed`. A chart relaxed counts the triangles it
    unfolded in `p.extra["relaxed"]` and marks the vertices it placed
    rather than charted in `p.extra["made"]` (for `_embed`, the folded
    triangles' vertices: a chart that cannot fold cannot put a vertex
    pushed past its neighbour where its 3D point lies either). Returns
    (uv, None) or (None, why)."""
    try:
        uv = _chart(p.V, p.F, relax=False)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
        return None, f"no chart: {e}"
    if not np.isfinite(uv).all():
        return None, "no chart: LSCM left vertices unplaced"
    turned = _turned(uv, p.F, p.V)
    if not turned and _overlapped(uv, p.F).any():     # no triangle over, but parts of it laid on each other
        emb = _embed(p.V, p.F)
        if emb is None or _overlapped(emb, p.F).any():
            return None, "the chart lays parts of it over each other, and a chart that cannot fold does too"
        p.extra["embedded"] = True
        return emb, None
    if turned:
        fixed = _unfold(p.V, p.F, uv)
        if fixed is None:
            folded = _folded(uv, p.F, p.V)
            emb = _embed(p.V, p.F)
            if emb is None:
                return None, (f"the chart folds: {turned} of {len(p.F)} triangles turned over or flat, and neither "
                              "relaxing them nor a chart that cannot fold (Tutte, then SLIM) lays them flat")
            made = np.zeros(len(p.V), bool)
            made[np.unique(p.F[folded])] = True
            fixed = (emb, made)
            p.extra["embedded"] = True
        p.extra["relaxed"] = turned
        uv, p.extra["made"] = fixed
    return uv, None


def _folded(uv, F, V=None):
    """Per triangle of F, whether a chart turns it over (the minority
    orientation) or flattens it. With V, a triangle with no area in 3D (to
    float precision: a sliver a tessellator left) is not counted: no chart
    can give it one."""
    e1, e2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
    a = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    live = np.ones(len(F), bool)
    if V is not None:
        d1, d2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        a3 = np.linalg.norm(np.cross(d1, d2), axis=1)
        L2 = np.maximum.reduce([(d1 * d1).sum(1), (d2 * d2).sum(1), ((d2 - d1) ** 2).sum(1)])
        live = a3 > 64.0 * np.finfo(float).eps * L2
    s = 1.0 if (a[live] > 0).sum() >= (a[live] < 0).sum() else -1.0
    return live & (a * s <= 0)


def _turned(uv, F, V=None):
    """How many triangles of F a chart turns over or flattens (`_folded`)."""
    return int(_folded(uv, F, V).sum())


def _overlapped(uv, F):
    """Per triangle of F, whether another triangle of the chart (sharing
    none of its vertices) covers its centroid: the chart lays two parts of
    the sheet on the same place without turning any triangle over (LSCM on
    a set that wraps round a car can), and one surface over it would have to
    pass through both. Triangles are bucketed on a grid twice their median
    size; one over 64 cells is tested against every centroid."""
    T = uv[F]
    ok = np.isfinite(T).all((1, 2))
    n = len(F)
    out = np.zeros(n, bool)
    if ok.sum() < 2:
        return out
    c = T.mean(1)
    lo, hi = T.min(1), T.max(1)
    h = max(2.0 * float(np.median((hi - lo)[ok].max(1))), 1e-12)
    base = np.nanmin(lo[ok], axis=0)
    i0 = np.floor((lo - base) / h).astype(np.int64)
    i1 = np.floor((hi - base) / h).astype(np.int64)
    ny = int(np.nanmax(i1[ok][:, 1])) + 2
    span = (i1 - i0 + 1).prod(1)
    small = ok & (span <= 64)
    tri, key = [], []
    for j in np.nonzero(small)[0]:
        for a in range(i0[j, 0], i1[j, 0] + 1):
            for b in range(i0[j, 1], i1[j, 1] + 1):
                tri.append(j)
                key.append(a * ny + b)
    tri, key = np.array(tri, np.int64), np.array(key, np.int64)
    o = np.argsort(key, kind="stable")
    tri, key = tri[o], key[o]
    ci = np.floor((c - base) / h).astype(np.int64)
    ck = ci[:, 0] * ny + ci[:, 1]
    l, r = np.searchsorted(key, ck, "left"), np.searchsorted(key, ck, "right")
    l, r = np.where(ok, l, 0), np.where(ok, r, 0)
    cnt = r - l
    I = np.repeat(np.arange(n), cnt)
    J = tri[np.repeat(l - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())] if cnt.sum() else np.zeros(0, np.int64)
    big = np.nonzero(ok & ~small)[0]
    if len(big):
        I = np.r_[I, np.repeat(np.nonzero(ok)[0], len(big))]
        J = np.r_[J, np.tile(big, int(ok.sum()))]
    share = (F[I][:, :, None] == F[J][:, None, :]).any((1, 2))
    I, J = I[~share], J[~share]
    a, b, d = T[J, 0], T[J, 1], T[J, 2]
    p = c[I]
    o2 = lambda q, r_, s: (r_[:, 0] - q[:, 0]) * (s[:, 1] - q[:, 1]) - (r_[:, 1] - q[:, 1]) * (s[:, 0] - q[:, 0])  # noqa: E731
    w1, w2, w3 = o2(a, b, p), o2(b, d, p), o2(d, a, p)
    inside = ((w1 > 0) & (w2 > 0) & (w3 > 0)) | ((w1 < 0) & (w2 < 0) & (w3 < 0))
    out[np.unique(I[inside])] = True
    out[np.unique(J[inside])] = True
    return out


def _weights(F, n):
    """Who each vertex averages when it is freed in a chart: its neighbours
    inside the sheet, its two neighbours along the edge on the sheet's edge
    (sparse rows); the adjacency; which vertices are on the edge."""
    import scipy.sparse as sp
    ids, u = _edges(F)
    be = u[np.bincount(ids.ravel(), minlength=len(u)) == 1]
    edge = np.zeros(n, bool)
    edge[be.ravel()] = True
    A = sp.csr_matrix((np.ones(2 * len(u)), (np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]])), shape=(n, n))
    Bm = sp.csr_matrix((np.ones(2 * len(be)), (np.r_[be[:, 0], be[:, 1]], np.r_[be[:, 1], be[:, 0]])), shape=(n, n))
    W = (sp.diags((~edge).astype(float)) @ A + sp.diags(edge.astype(float)) @ Bm).tocsr()
    return W, A, edge


def _free_mean(x, free, W):
    """x with its `free` rows each the mean of its neighbours (`_weights`),
    the rest held: one sparse solve. None if it has no answer."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    fi, fx = np.nonzero(free)[0], np.nonzero(~free)[0]
    Wf = W[fi]
    L = (sp.diags(np.asarray(Wf.sum(1)).ravel()) - Wf[:, fi]).tocsc()
    try:
        y = np.asarray(spsolve(L, np.asarray(Wf[:, fx] @ x[fx]))).reshape(len(fi), 2)
    except (RuntimeError, ValueError):
        return None
    if not np.isfinite(y).all():
        return None
    x = np.array(x, float)
    x[fi] = y
    return x


def _relax(V, F, uv):
    """The chart with its few folded triangles laid flat, or None. The
    folded triangles' inner vertices are freed and each put at the mean of
    its neighbours, the rest held (Tutte's convex-combination map, which
    cannot fold inside a convex hold); while a fold remains, the next ring
    of inner vertices is freed. If one remains with every inner vertex
    free, the same again with the folded triangles' vertices on the
    panel's edge freed too, each at the mean of its two neighbours along
    the edge. Returns (chart, the vertices it placed), or None if that
    leaves a fold."""
    F = np.asarray(F, np.int64)
    n = len(uv)
    bad = _folded(uv, F, V)
    if not bad.any():
        return uv, np.zeros(n, bool)
    W, A, edge = _weights(F, n)
    seed = np.zeros(n, bool)
    seed[np.unique(F[bad])] = True
    for free in (seed & ~edge, seed):
        while free.any():
            x = _free_mean(uv, free, W)
            if x is None:
                break
            if not _folded(x, F, V).any():
                return x, free
            grow = free | ((A @ free.astype(float)) > 0) & ~edge
            if (grow == free).all():
                break
            free = grow
    return None


def _unfold(V, F, uv):
    """A chart of a sheet whose tessellation folds (a vertex pushed past its
    neighbour turns its triangles over in 3D). LSCM gives the turned
    triangles turned images, and their pull bends the whole chart: on the
    panel car's hood two such vertices take its scale from 1.00 to
    0.04-2.2 of the surface's. Charted again without the folded triangles
    and the ring sharing a vertex with them (the largest piece left joined
    through edges), the vertices left out put at the mean of their
    neighbours, and any fold left relaxed (`_relax`). Returns (chart, the
    vertices it placed rather than charted), or None. A placed vertex's
    chart point is the mean of its neighbours', not where its own 3D point
    lies, so it is no evidence of the surface: the fits leave it out."""
    F = np.asarray(F, np.int64)
    bad = _folded(uv, F, V)
    if not bad.any():
        return uv, np.zeros(len(V), bool)
    ring = np.isin(F, np.unique(F[bad])).any(1)
    parts = _components(np.arange(len(V), dtype=float)[:, None], F[~ring]) if (~ring).any() else []
    if parts:
        idx, sub = max(parts, key=lambda c: len(c[1]))
        idx = idx[:, 0].astype(np.int64)
        try:
            inner = _chart(V[idx], sub, relax=False)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            inner = None
        if inner is not None and np.isfinite(inner).all() and not _turned(inner, sub, V[idx]):
            x = np.array(uv, float)
            x[idx] = inner
            free = np.ones(len(V), bool)
            free[idx] = False
            W, _, _ = _weights(F, len(V))
            x = _free_mean(x, free, W)
            if x is not None:
                if not _folded(x, F, V).any():
                    return x, free
                r = _relax(V, F, x)
                return None if r is None else (r[0], free | r[1])
    return _relax(V, F, uv)


def _dirichlet(V, F, uv):
    """A chart's area-weighted mean symmetric Dirichlet energy, sum of
    s^2 + 1/s^2 over each triangle's two singular values s of its map:
    4 where the chart is an isometry, unbounded as a triangle flattens."""
    d1, d2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    a3 = 0.5 * np.linalg.norm(np.cross(d1, d2), axis=1)
    e = np.maximum(np.linalg.norm(d1, axis=1), 1e-300)
    x2, y2 = (d1 * d2).sum(1) / e, np.maximum(2.0 * a3 / e, 1e-300)
    inv = np.zeros((len(F), 2, 2))
    inv[:, 0, 0], inv[:, 0, 1], inv[:, 1, 1] = 1.0 / e, -x2 / (e * y2), 1.0 / y2
    J = np.stack([uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]], -1) @ inv
    sv = np.maximum(np.linalg.svd(J, compute_uv=False), 1e-300)
    return float((a3 * (sv ** 2 + sv ** -2).sum(1)).sum() / max(a3.sum(), 1e-300))


def _embed(V, F, rounds=100):
    """A chart that cannot fold, for a sheet whose LSCM chart folds where
    `_unfold` cannot lay it flat (a real car's wrapped body piece, a hem
    folded back over its panel). Its holes are filled, each with a fan
    to a vertex at its centroid; its longest loop is put on a circle by
    arc length and every other vertex at the mean of its neighbours
    (Tutte's embedding: a disk on a convex boundary cannot fold); then
    SLIM (libigl) lowers its symmetric Dirichlet energy without letting a
    triangle turn over, while an iteration still takes 1% off its excess
    over an isometry's (at most `rounds`). On the panel car's panels it
    ends at 4.00-4.03 against LSCM's 4.00-4.05. Turned to its principal
    axes, scaled to the panel's area. Returns the chart, or None."""
    import igl
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    loops = [np.asarray(L, np.int64) for L in igl.boundary_loop_all(F)]
    if not loops:
        return None
    o = int(np.argmax([np.linalg.norm(V[np.roll(L, -1)] - V[L], axis=1).sum() for L in loops]))
    directed = set(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).tolist()))
    Vx, Fx, n = [V], [F], len(V)
    for k, L in enumerate(loops):
        if k == o:
            continue
        a, b, c = L, np.roll(L, -1), np.full(len(L), n)
        Fx.append(np.column_stack([b, a, c] if (int(a[0]), int(b[0])) in directed else [a, b, c]))
        Vx.append(V[L].mean(0)[None])
        n += 1
    Vx, Fx = np.vstack(Vx), np.vstack(Fx)
    W, _, edge = _weights(Fx, n)
    if edge.sum() != len(loops[o]):           # not a disk once filled
        return None
    x = np.zeros((n, 2))
    x[loops[o]] = np.asarray(igl.map_vertices_to_circle(Vx, loops[o].astype(np.int32)))
    x = _free_mean(x, ~edge, W)
    if x is None or _folded(x, Fx, Vx).any():
        return None
    try:
        data = igl.slim_precompute(Vx, Fx.astype(np.int32), x, igl.SYMMETRIC_DIRICHLET, np.empty(0, np.int32),
                                   np.empty((0, 2)), 0.0)
        e = _dirichlet(Vx, Fx, x)
        for _ in range(rounds):
            y = np.asarray(igl.slim_solve(data, 1), float)[:, :2]
            if not np.isfinite(y).all() or _folded(y, Fx, Vx).any():
                break
            ey = _dirichlet(Vx, Fx, y)
            x, step, e = y, e - ey, ey
            if step < 0.01 * (e + step - 4.0):
                break
    except (RuntimeError, ValueError):
        pass
    uv = x[:len(V)]
    a3 = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    e1, e2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
    a2 = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
    uv = (uv - uv.mean(0)) * np.sqrt(a3 / max(a2, 1e-300))
    _, _, Wt = np.linalg.svd(uv, full_matrices=False)
    uv = uv @ Wt.T
    return None if _turned(uv, F, V) else uv


def demote(p, kind, why):
    p.kind = kind
    p.extra["why"] = why
    p.extra.pop("uv", None)
    p.extra.pop("made", None)


def scenery(pieces):
    """The pieces that are the scene, not the car: an open sheet with all
    the rest on one side of its plane and off it (all but the shape gate's
    share of their vertices, `resurface.SHAPE_SHARE`, beyond its own
    thickness on that side; a sheet beside another in its plane is not
    the scene) that
    reaches past their bounds in its plane on two sides or more: a ground
    under every wheel, a backdrop behind it (read again without the
    ground, which reaches past it). Read from where it lies, not its name
    or its flatness (a backdrop may curve). A body panel has the rest of
    the car on one side at most where it is outermost (a roof), and never
    reaches past the car's footprint; a floor pan has the tyres below it.
    Seen from the ground's observer (`exposure`), a ground plane is all
    seen and was a real car's largest panel (11 m2, skin share 0.90 on
    another). Returns {index: why}."""
    from .resurface import SHAPE_SHARE
    out = {}
    if len(pieces) < 2:
        return out
    allV = np.vstack([p.V for p in pieces])
    owner = np.repeat(np.arange(len(pieces)), [len(p.V) for p in pieces])
    every = max(1, len(allV) // SAMPLES)            # a screen on SAMPLES of the vertices first: a share of 1% has a
    sub, sub_owner = allV[::every], owner[::every]  # standard error of 0.07% there, so twice it rejects none of them
    frames = {}
    while True:
        live = np.array([i not in out for i in range(len(pieces))])
        found = {}
        for i, p in enumerate(pieces):
            if p.closed or not live[i] or live.sum() < 2:
                continue
            if i not in frames:
                c = p.V.mean(0)
                W = np.linalg.svd(p.V - c, full_matrices=False)[2]
                frames[i] = (c, W, float(np.abs((p.V - c) @ W[2]).max()))
            c, W, thick = frames[i]
            a, b = (p.V - c) @ W[:2].T, (sub[(sub_owner != i) & live[sub_owner]] - c) @ W.T
            if (a.min(0) < b[:, :2].min(0)).sum() + (a.max(0) > b[:, :2].max(0)).sum() < 2:
                continue                            # not past even these bounds: not past all of them
            side = 1.0 if np.median(b[:, 2]) >= 0.0 else -1.0
            if (side * b[:, 2] <= thick).mean() > 2.0 * SHAPE_SHARE:
                continue
            rest = (owner != i) & live[owner]
            Q = allV[rest] @ W.T - c @ W.T          # the rest in the piece's frame: in plane, in plane, normal
            far = float((side * Q[:, 2] <= thick).mean())
            past = int((a.min(0) < Q[:, :2].min(0)).sum() + (a.max(0) > Q[:, :2].max(0)).sum())
            if far <= SHAPE_SHARE and past >= 2:
                found[i] = (f"the scene, not the car: all the rest lies on one side of its plane ({far:.1%} of their "
                            f"vertices in or past it) and it reaches past their bounds on {past} sides")
        if not found:
            return out
        out.update(found)


def classify(pieces, n=SAMPLES, k=DIRECTIONS, tolerance=None):
    """Each piece's kind, in place: "panel" (an open sheet seen from outside
    over most of its area that a chart lays flat), "glass" (a transparent
    material), "closed" (a closed solid: a wheel, a lamp, a mirror),
    "recessed" (an open sheet seen over less than half its area: a grille
    behind an opening), "hidden" (never seen: a cabin), "nonmanifold" (seen,
    but not one sheet: `sheet_defects`, a vent's louvres on their plate) or
    "unchartable" (a sheet `chart_or_why` cannot lay flat). The last two
    carry `extra["why"]`; a panel carries its chart in `extra["uv"]`. Then
    the sheets that pass are read against the rest (`mounted`): "turned"
    (a wheel's rim), "wheel" (inside a turned piece: a caliper) and
    "attached" (lying on a larger sheet: a badge, a trim bit) are parts,
    with `why`; `tolerance` (mm) is the run's, or the one the panels'
    own noise sets (`subd.pick_tolerance`).
    `depth`: median distance of a non-panel's samples to the nearest panel,
    mm. A panel is not judged by its size (a fuel door is a panel) nor by
    its holes (`trim_face` trims them): by whether one surface can carry it
    and whether it is skin rather than something on it. The scene's pieces
    (`scenery`: a ground, a backdrop) are "scene", with `why`, and are not
    read at all."""
    scene = scenery(pieces)
    for i, why in scene.items():
        demote(pieces[i], "scene", why)
    car = [p for i, p in enumerate(pieces) if i not in scene]
    shares, seen = exposure(car, n, k)
    for p, s in zip(car, shares):
        p.exposure = round(s, 4)
        if p.closed:
            p.kind = "closed"
        elif p.transparent:
            p.kind = "glass"
        elif s >= 0.5:
            p.kind = "panel"
            bad = sheet_defects(p.F)
            if any(bad.values()):
                demote(p, "nonmanifold", "not one sheet: " + "; ".join(f"{v} {k_}" for k_, v in bad.items() if v))
                continue
            uv, why = chart_or_why(p)
            if why:
                demote(p, "unchartable", why)
            else:
                p.extra["uv"] = uv
        elif s > 0.0:
            p.kind = "recessed"
        else:
            p.kind = "hidden"
    for p in car:
        p.extra["samples"] = seen[p.name][0]
    mounted(car, tolerance)
    depths(car)
    return pieces


def skin(pieces):
    """Whether the body came out as panels. A car's skin is most of what
    is seen of it, and its largest seen sheet is skin: over the seen sheets
    (open, not glass, seen over most of their area, not a wheel's part:
    `WHEEL_KINDS`), the share of their seen area (area x exposure) that is
    panels, and the largest one's kind.
    `pass` when the share is most of it and the largest is a panel, so a
    rule that takes the body for parts fails the run instead of passing
    it silently; `lost`: the five largest seen sheets that are not
    panels, with why."""
    sheets = [p for p in pieces if not p.closed and not p.transparent and p.exposure >= 0.5
              and p.kind not in WHEEL_KINDS]
    if not sheets:
        return {"share": 0.0, "largest": None, "largestKind": None, "lost": [], "pass": False}
    seen = np.array([p.area * p.exposure for p in sheets])
    on = np.array([p.kind == "panel" for p in sheets])
    big = sheets[int(np.argmax(seen))]
    share = float(seen[on].sum() / max(seen.sum(), 1e-300))
    lost = sorted((k for k in range(len(sheets)) if not on[k]), key=lambda k: -seen[k])[:5]
    return {"share": round(share, 3), "largest": big.name, "largestKind": big.kind,
            "lost": [{"name": sheets[k].name, "kind": sheets[k].kind, "area": round(sheets[k].area, 1),
                      "exposure": sheets[k].exposure, "why": sheets[k].extra.get("why")} for k in lost],
            "pass": bool(share > 0.5 and big.kind == "panel")}


def _skin_error(sk):
    lost = "; ".join(f"{x['name']} ({x['kind']}, {x['area'] / 1e6:.2f} m2: {x['why']})" for x in sk["lost"])
    return (f"panels: the body came out as parts: panels hold {sk['share']:.0%} of the seen sheets' seen area and the "
            f"largest seen sheet, {sk['largest']}, is {sk['largestKind']}. Largest lost: {lost}")


def depths(pieces):
    """Each non-panel's `depth`: median distance of its exposure samples to
    the nearest panel, mm."""
    panels = [p for p in pieces if p.kind == "panel"]
    if not panels:
        return
    import trimesh

    from .resurface import _nearest
    body = trimesh.util.concatenate([p.mesh() for p in panels])
    rest = [p for p in pieces if p.kind != "panel"]
    if not rest:
        return
    X = [p.extra["samples"] for p in rest]           # one query: the search tree over the body is built once
    d = np.split(_nearest(body, np.vstack(X))[1], np.cumsum([len(x) for x in X])[:-1])
    for p, dp in zip(rest, d):
        p.depth = round(float(np.median(dp)), 3)


# ---- skin or not: turned, inside a wheel, attached ------------------------------

def _moments(V, F):
    """A surface's area, centroid and principal axes (columns, ascending
    variance) and variances, exact over its triangles
    (integral of x x^T over a triangle = A/12 (a a^T + b b^T + c c^T + s s^T), s = a + b + c)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    A = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tot = float(A.sum())
    if tot <= 0.0:
        return 0.0, V.mean(0), np.eye(3), np.zeros(3)
    s = a + b + c
    g = (A[:, None] * s).sum(0) / (3.0 * tot)
    M = sum(np.einsum("i,ij,ik->jk", A, x, x) for x in (a, b, c, s)) / (12.0 * tot)
    w, Q = np.linalg.eigh(M - np.outer(g, g))
    return tot, g, Q, np.maximum(w, 0.0)


def _harmonic_orders(phi, top):
    """The divisors >= 3 of the strongest angular harmonic m in [3, top] of
    angles `phi`: an n-fold pattern puts its energy only in multiples of n."""
    best, arg = -1.0, 0
    for lo in range(3, top + 1, 256):
        m = np.arange(lo, min(top, lo + 255) + 1)
        c = np.abs(np.exp(1j * np.outer(m, phi)).mean(1))
        if c.max() > best:
            best, arg = float(c.max()), int(m[np.argmax(c)])
    return {d for d in range(3, arg + 1) if arg % d == 0} if arg else set()


def turned(V, F, tol, seed=0):
    """How a piece turns onto itself, or None: {"order": n, "centre",
    "axis", "p99"} for the first n >= 3 such that the piece turned by
    2 pi / n about one of its principal axes through its centroid lies on
    itself within the shape gate (`resurface._distance_gate` at `tol`): a
    wheel's rim (its spokes), a brake disc, a tyre (its sections), a nut.
    Only an axis about which the piece's second moment is round is tried
    (an n >= 3 fold piece's is, exactly; a tessellation that lies within
    d of it moves each in-plane variance by at most 2 d sqrt(trace) + d^2,
    d the gate's bound). The orders tried: the divisors of the strongest
    angular harmonic of the piece's vertices and of samples of its area,
    up to the order whose turn moves its mean radius by the gate's bound
    (any finer turn every piece passes)."""
    import trimesh

    from .resurface import _distance_gate, _nearest, shape_limit
    T, g, Q, w = _moments(V, F)
    if T <= 0.0:
        return None
    lim = shape_limit() * tol
    m = trimesh.Trimesh(V, F, process=False)
    X = None
    rng = np.random.default_rng(seed)
    Vs = V if len(V) <= 2000 else V[rng.choice(len(V), 2000, replace=False)]
    for k in range(3):
        i, j = [x for x in range(3) if x != k]
        if abs(w[i] - w[j]) > 2.0 * lim * np.sqrt(w[i] + w[j]) + lim * lim:
            continue
        if X is None:
            X = trimesh.sample.sample_surface(m, 1000, seed=seed)[0]
        a, b1, b2 = Q[:, k], Q[:, i], Q[:, j]
        Rx, Rv = X - g, Vs - g
        rbar = float(np.hypot(Rx @ b1, Rx @ b2).mean())
        top = int(np.pi * rbar / lim) if lim > 0 else 0
        if top < 3:
            continue
        orders = set()
        for R in (Rv, Rx):
            orders |= _harmonic_orders(np.arctan2(R @ b2, R @ b1), top)
        for n in sorted(orders):
            t = 2.0 * np.pi / n
            Xr = g + (Rx @ a)[:, None] * a + np.outer(np.cos(t) * (Rx @ b1) - np.sin(t) * (Rx @ b2), b1) \
                + np.outer(np.sin(t) * (Rx @ b1) + np.cos(t) * (Rx @ b2), b2)
            gate = _distance_gate(_nearest(m, Xr)[1], None, tol, 0.0)
            if gate["pass"]:
                return dict(order=int(n), centre=g, axis=a, p99=gate["lostP99"])
    return None


def _host_boundary(F):
    """Per face, which of its three edges (opposite vertex 0, 1, 2) is on
    the sheet's boundary (on one face only)."""
    ids, u = _edges(F)
    once = np.bincount(ids.ravel(), minlength=len(u)) == 1
    return once[ids][:, [1, 2, 0]]                # edge k runs (k, k+1): opposite vertex k + 2


def _over(pieces, cands, bound):
    """Per candidate, which of its samples lie on a larger seen sheet
    (a panel candidate, a seen part that is not one sheet, or glass): the
    nearest point on that sheet is inside it (not on its edge: a neighbour
    across a gap or a seam is beside it, not under it, and a piece outside
    the sheet's outline seen along its normal is not on it), the way there
    is nearer the sheet's normal than its tangent plane (`SQUARE`), and it
    is no further than `bound` mm (`gap_width`: two pieces nearer than the
    car's own shut-line gaps are not two panels of its skin; one is on the
    other). Returns ({piece: bool per sample}, {piece: (host, distance) per sample})."""
    import igl
    hosts = [h for h in pieces if h.transparent or (not h.closed and h.exposure >= 0.5)]
    box, over, near = {}, {}, {}
    for p in cands:
        box[p.name] = (p.V.min(0) - bound, p.V.max(0) + bound)
        X = p.extra["samples"]
        over[p.name] = np.zeros(len(X), bool)
        near[p.name] = [None] * len(X)
    for h in hosts:
        lo, hi = h.V.min(0), h.V.max(0)
        qs = [p for p in cands if p is not h and p.area < h.area
              and np.all(box[p.name][0] <= hi) and np.all(box[p.name][1] >= lo)]
        if not qs:
            continue
        P = np.vstack([p.extra["samples"] for p in qs])
        F = np.asarray(h.F, np.int64)
        sq, fi, q = igl.point_mesh_squared_distance(np.ascontiguousarray(P, float), np.ascontiguousarray(h.V, float), F)
        fi = np.asarray(fi).ravel()
        d = np.sqrt(np.maximum(np.asarray(sq).ravel(), 0.0))
        tri = h.V[F[fi]]
        nrm = _unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        u = (P - q) / np.maximum(d, 1e-12)[:, None]
        square = (np.abs(np.einsum("ij,ij->i", u, nrm)) >= SQUARE) | (d <= 1e-9)
        import trimesh
        bc = trimesh.triangles.points_to_barycentric(tri, q)
        edge = _host_boundary(F)[fi]
        on_edge = ((bc < 1e-6) & edge).any(1)
        cut = np.cumsum([len(p.extra["samples"]) for p in qs])[:-1]
        for p, ok, dp in zip(qs, np.split(square & ~on_edge, cut), np.split(d, cut)):
            ok = ok & (dp <= bound)
            over[p.name] |= ok
            for s in np.nonzero(ok)[0]:
                if near[p.name][s] is None or dp[s] < near[p.name][s][1]:
                    near[p.name][s] = (h.name, float(dp[s]))
    return over, near


def _round_about(p, w):
    """Whether a piece goes round a turned piece's axis: its area centroid
    lies within the turned piece's radius of the axis, and its vertices
    take every one of `DIRECTIONS` turns of angle about it (a tyre round
    its rim, whatever its tread or lettering)."""
    a = np.asarray(w["axis"], float)
    _, g, _, _ = _moments(p.V, p.F)
    r = g - w["centre"]
    if np.linalg.norm(r - (r @ a) * a) > w["radius"]:
        return False
    b1 = _unit(np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]))
    b2 = np.cross(a, b1)
    R = p.V - w["centre"]
    phi = np.arctan2(R @ b2, R @ b1)
    return bool(len(np.unique(np.floor((phi + np.pi) / (2 * np.pi) * DIRECTIONS).astype(int) % DIRECTIONS)) == DIRECTIONS)


def mounted(pieces, tolerance=None):
    """The sheets that pass as panels, and the seen parts that are not one
    sheet or have no chart, read against the rest, in place. Skin is what
    the body's surface is made of; a wheel's parts and what is fixed on
    the skin are not:
    - "turned": the piece turns onto itself (`turned`): a rim, a disc;
      a rim that is not one sheet too.
    - "wheel": it goes round a turned piece's axis (`_round_about`: a
      tyre whose tread or lettering does not turn onto itself), or most
      of its samples lie in the cylinder a turned piece (any kind: a
      closed tyre too) or such a tyre sweeps about that axis (a caliper
      seen through the spokes).
    - "attached" (panels only, after the wheels): most of its samples lie
      on a larger seen sheet, no further off it than the car's shut-line
      gap (`_over`, `gap_width` over the panels left): a badge, a trim
      bit, a cover plate. Skin a few cm or more over another piece (an
      upper body panel over a lower one) is not on it.
    `tolerance`: the gate's for `turned`, and the width under which an edge
    pair is a seam, not a gap; by default the one the panel candidates' own
    noise sets (`subd.pick_tolerance`)."""
    import trimesh

    from . import subd
    cands = [p for p in pieces if p.kind == "panel"]
    if not cands:
        return pieces
    seen = [p for p in pieces if p.kind in ("panel", "nonmanifold", "unchartable")]
    tol = float(tolerance) if tolerance else subd.pick_tolerance(
        noise=subd.noise(trimesh.util.concatenate([p.mesh() for p in cands])))[0]
    turns = {}
    for p in pieces:
        if p.kind in ("glass",) or len(p.F) < 2:
            continue
        t = turned(np.asarray(p.V, float), np.asarray(p.F, np.int64), tol)
        if t is not None:
            R = p.V - t["centre"]
            z = R @ t["axis"]
            t["radius"] = float(np.linalg.norm(R - np.outer(z, t["axis"]), axis=1).max())
            t["span"] = (float(z.min()), float(z.max()))
            turns[p.name] = t
    sweeps = dict(turns)
    for p in seen:                           # a tyre round a rim's axis sweeps a cylinder of its own about it
        if p.name in turns:
            continue
        g = _moments(p.V, p.F)[1]
        for name, w in sorted(turns.items(), key=lambda kv: float(np.linalg.norm(g - kv[1]["centre"]))):
            if _round_about(p, w):
                demote(p, "wheel", f"goes round the axis {name} turns about, centred within its radius "
                                   f"({w['radius']:.0f} mm): a wheel's part (a tyre), not skin")
                R = p.V - w["centre"]
                z = R @ w["axis"]
                sweeps[p.name] = dict(w, radius=float(np.linalg.norm(R - np.outer(z, w["axis"]), axis=1).max()),
                                      span=(float(z.min()), float(z.max())))
                break
    for p in seen:
        if p.name in turns or p.kind == "wheel":
            continue
        X = p.extra["samples"]
        for name, w in sweeps.items():
            R = X - w["centre"]
            z = R @ w["axis"]
            r = np.linalg.norm(R - np.outer(z, w["axis"]), axis=1)
            share = float(((r <= w["radius"]) & (z >= w["span"][0]) & (z <= w["span"][1])).mean())
            if share > 0.5:
                demote(p, "wheel", f"inside the cylinder {name} sweeps turning (r {w['radius']:.0f} mm) on "
                                   f"{share:.0%} of its area: a wheel's part, not skin")
                break
    for p in seen:
        if p.kind in ("nonmanifold", "unchartable") and p.name in turns:
            t = turns[p.name]
            demote(p, "turned", f"turns onto itself by 1/{t['order']} of a turn about an axis (p99 {t['p99']:.2f} mm): "
                                f"a turned part (a rim, a disc), not skin; and {p.extra.get('why')}")
    rest = [p for p in cands if p.kind == "panel"]
    bound = gap_width([p for p in rest if p.name not in turns], seam=tol)
    over, near = _over(pieces, rest, bound) if bound > 0.0 else ({}, {})
    for p in rest:
        share = float(over[p.name].mean()) if p.name in over else 0.0
        if share > 0.5:                     # lying on a sheet (a round badge, a square cover) says more than turning
            hits = [x for x in near[p.name] if x is not None]
            names = [h for h, _ in hits]
            host = max(set(names), key=names.count)
            d = float(np.median([dd for h, dd in hits if h == host]))
            demote(p, "attached", f"lies {d:.1f} mm on {host} on {share:.0%} of its area, within the car's shut-line "
                                  f"gap ({bound:.1f} mm): fixed on the skin, not skin")
        elif p.name in turns:
            t = turns[p.name]
            demote(p, "turned", f"turns onto itself by 1/{t['order']} of a turn about an axis (p99 {t['p99']:.2f} mm): "
                                "a turned part (a rim, a disc), not skin")
    for p in pieces:
        if p.kind == "turned" and p.name in turns:
            t = turns[p.name]
            p.extra["turn"] = dict(order=t["order"], centre=[round(float(x), 2) for x in t["centre"]],
                                   axis=[round(float(x), 4) for x in t["axis"]])
    return pieces


# ---- shut lines -----------------------------------------------------------------

def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-300)


def _boundary_loops(F):
    """A sheet's boundary loops (vertex ids, along its triangles' winding,
    each from its lowest id and in that order, as igl's boundary_loop_all
    gives them: with a ring's two loops the other way round, an oval and
    its ring came out on two theme surfaces, not one),
    walked through its triangles: from each boundary edge on to the next
    round its end vertex through the triangles on that side. Where the
    boundary touches itself at a vertex (one triangle's corner on a hole:
    four boundary edges there), each side stays its own loop; igl's walk
    took the wrong one there and closed a hole's loop across it, 362 mm on
    a 250 x 300 mm opening cut from a grid, and on a real car's rim merged
    and dropped three of its ten bolt holes. None where its triangles are
    not wound one way (a boundary edge shared, or a vertex's triangles not
    closing round it)."""
    F = np.asarray(F, np.int64)
    nf = len(F)
    he = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    nxt = (np.arange(3 * nf) + nf) % (3 * nf)        # the half-edge leaving this one's end in its own triangle
    row = {(int(a), int(b)): k for k, (a, b) in enumerate(he.tolist())}
    twin = np.array([row.get((int(b), int(a)), -1) for a, b in he.tolist()])
    bnd = np.nonzero(twin < 0)[0]
    succ = {}
    for h in bnd.tolist():
        c = int(nxt[h])
        for _ in range(nf):
            if twin[c] < 0:
                break
            c = int(nxt[twin[c]])
        else:
            return None
        succ[h] = c
    if len(set(succ.values())) != len(succ) or len(row) != len(he):
        return None
    loops, seen = [], set()
    for h in bnd.tolist():
        if h in seen:
            continue
        L = []
        while h not in seen:
            seen.add(h)
            L.append(int(he[h, 1]))
            h = succ[h]
        k = int(np.argmin(L))
        loops.append(np.array(L[k:] + L[:k], np.int64))
    return sorted(loops, key=lambda L: int(L[0]))


def _boundary(p):
    """Boundary loops of a panel: [{"v": vertex ids, "x": points, "t":
    tangents, "n": normals}]. A tangent is the chord between the loop's
    points one edge length either way along it, in the plane of the
    normal; a normal is the panel's, not the vertex's:
    the plane through the panel's vertices within two edge lengths (the
    neighbourhood `subd.noise` reads), turned to the vertex normal's side.
    An edge vertex's own normal averages the two or three triangles there,
    and a cut leaves slivers along an edge: with 0.5 mm of scatter on the
    panel car, 43 of the hood's 324 gap vertices had normals tilted past
    45 degrees and failed the shut-line test."""
    import igl
    from scipy.spatial import cKDTree
    vn = p.mesh().vertex_normals
    edge = float(np.mean(np.linalg.norm(p.V[p.F[:, 1]] - p.V[p.F[:, 0]], axis=1)))
    tree = cKDTree(p.V)
    out = []
    walked = _boundary_loops(p.F)
    for L in (igl.boundary_loop_all(np.asarray(p.F, np.int64)) if walked is None else walked):
        L = np.asarray(L, np.int64)
        if len(L) < 3:
            continue
        x = p.V[L]
        n = _unit(vn[L])
        for k, near in enumerate(tree.query_ball_point(x, 2.0 * edge)):
            if len(near) >= 3:
                Y = p.V[near] - p.V[near].mean(0)
                m = np.linalg.svd(Y, full_matrices=False)[2][-1]
                n[k] = m if m @ n[k] >= 0 else -m
        s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.vstack([x, x[:1]]), axis=0), axis=1))]
        ring = np.vstack([x, x[:1]])

        def at(q, ring=ring, s_=s_):
            q = np.mod(q, s_[-1])
            return np.column_stack([np.interp(q, s_, ring[:, c]) for c in range(3)])
        t = at(s_[:-1] + edge) - at(s_[:-1] - edge)
        t = _unit(t - (t * n).sum(1, keepdims=True) * n)
        out.append({"v": L, "x": x, "t": t, "n": n})
    return out


def _natural_break(w):
    """The widths of the narrow class: everything below the widest jump in
    sorted log width when that jump exceeds the narrow class's own spread
    (log), else all of them. The narrow class holds at least half of them
    (the gaps along the body's shut lines are most of its boundary): a
    jump among a few near-seam pairs at the bottom does not cut the gaps
    off."""
    if len(w) < 2:
        return np.inf
    lw = np.sort(np.log(np.maximum(w, 1e-12)))
    jump = np.diff(lw)
    jump[:(len(lw) - 1) // 2] = -np.inf
    i = int(np.argmax(jump))
    if jump[i] > lw[i] - lw[0]:
        return float(np.exp(0.5 * (lw[i] + lw[i + 1])))
    return np.inf


def shut_lines(panels, seam=0.0):
    """The gaps between panels. Per panel, per boundary loop, per vertex:
    the neighbour across a gap (-1: none), the foot of the gap on the
    neighbour's edge, the gap's width and whether it is a seam (`seam`: the
    edges lie within `seam` mm of each other, no gap: two pieces of one
    sheet, or a crease); and the pairs, {(i, j): width} (median, mm). The
    widest-jump cut is read over the gaps alone. See the module docstring
    for the rule."""
    B, allw = _gap_candidates(panels, seam)
    cut = _natural_break(allw)
    pairs = {}
    for i, loops in enumerate(B):
        for L in loops:
            far = (L["w"] > cut) & ~L["seam"]
            L["q"] = np.where(far, -1, L["q"])
            for j in np.unique(L["q"][L["q"] >= 0]):
                pairs.setdefault(tuple(sorted((i, int(j)))), []).append(L["w"][L["q"] == j])
    pairs = {k: np.concatenate(v) for k, v in pairs.items()}
    for (i, j), w in list(pairs.items()):
        if len(w) < 2:                  # sheets that meet at a point: no line
            del pairs[(i, j)]
            for k, other in ((i, j), (j, i)):
                for L in B[k]:
                    L["q"] = np.where(L["q"] == other, -1, L["q"])
    widths = {k: float(np.median(v)) for k, v in pairs.items()}
    return B, widths


def gap_width(panels, seam=0.0):
    """The car's shut-line gap between `panels`, mm: the median of the gap
    widths at their matched boundary vertices (`_gap_candidates`), each
    vertex one count, so the long lines between the body's panels outweigh
    a few pieces' edges, and edges matched across something that is not a
    gap (a window opening, a tyre and its arch) move it only while they
    are under half of them. The top of the widths' narrow class
    (`_natural_break`) read 324 mm on a real car, and a few near-seam
    pairs can put the class's cut under the gaps themselves. 0 when there
    is no gap."""
    _, w = _gap_candidates(panels, seam)
    return float(np.median(w)) if len(w) else 0.0


def _gap_candidates(panels, seam=0.0):
    """Every panel boundary vertex's neighbour across a gap or a seam: (B,
    the gaps' widths). Across a gap the two edges face each other: the
    way across is square to both edges and in both tangent planes, the
    edges run alongside each other (nearer parallel than square), and the
    match is mutual (the edge across has the vertex's panel across it
    too, at one end of the segment found), as two panels' edges along a
    shut line are; a tyre's edge and its wheel arch's, a lamp's and the
    body panel over it, are not matched that way along their length."""
    from scipy.spatial import cKDTree
    B = [_boundary(p) for p in panels]
    seg_a, seg_b, seg_ta, seg_tb, seg_na, seg_nb, owner = [], [], [], [], [], [], []
    for j, loops in enumerate(B):
        for L in loops:
            seg_a.append(L["x"])
            seg_b.append(np.roll(L["x"], -1, 0))
            seg_ta.append(L["t"])
            seg_tb.append(np.roll(L["t"], -1, 0))
            seg_na.append(L["n"])
            seg_nb.append(np.roll(L["n"], -1, 0))
            owner.append(np.full(len(L["x"]), j))
    if not seg_a:
        return B, np.empty(0)
    A, Bb, TA, TB, NA, NB, own = (np.vstack(seg_a), np.vstack(seg_b), np.vstack(seg_ta), np.vstack(seg_tb),
                                  np.vstack(seg_na), np.vstack(seg_nb), np.concatenate(owner))
    tree = cKDTree(0.5 * (A + Bb))
    kq = min(16, len(A))
    nxt, o = [], 0
    for loops in B:
        for L in loops:
            nxt.append(o + (np.arange(len(L["x"])) + 1) % len(L["x"]))
            o += len(L["x"])
    nxt = np.concatenate(nxt)
    for i, loops in enumerate(B):
        for L in loops:
            x = L["x"]
            _, nb = tree.query(x, k=kq)
            nb = np.atleast_2d(nb)
            a, b = A[nb], Bb[nb]
            ab = b - a
            t = np.clip(np.einsum("kmj,kmj->km", x[:, None] - a, ab) / np.maximum((ab * ab).sum(-1), 1e-300), 0, 1)
            f = a + t[..., None] * ab
            d = np.linalg.norm(f - x[:, None], axis=-1)
            d = np.where(own[nb] == i, np.inf, d)
            best = np.argmin(d, axis=1)
            r = np.arange(len(x))
            w = d[r, best]
            sid = nb[r, best]
            foot = f[r, best]
            tf = t[r, best][:, None]
            nf = _unit((1 - tf) * NA[sid] + tf * NB[sid])
            tq = _unit((1 - tf) * TA[sid] + tf * TB[sid])      # the edge across: its tangent there (`_boundary`)
            g = _unit(foot - x)
            ok = np.isfinite(w) & (w > seam)
            square = (np.abs((L["t"] * g).sum(1)) < SQUARE) & (np.abs((tq * g).sum(1)) < SQUARE)
            tangent = (np.abs((L["n"] * g).sum(1)) < SQUARE) & (np.abs((nf * g).sum(1)) < SQUARE)
            along = np.abs((L["t"] * tq).sum(1)) >= SQUARE
            on = np.isfinite(w) & (w <= seam)
            cand = (ok & square & tangent & along) | on
            L.update(q=np.where(cand, own[sid], -1), foot=foot, w=np.where(cand, w, np.inf), seam=on, sid=sid)
    q = np.concatenate([L["q"] for loops in B for L in loops])
    cand_w = []
    for i, loops in enumerate(B):
        for L in loops:
            gap = (L["q"] >= 0) & ~L["seam"]
            back = (q[L["sid"]] == i) | (q[nxt[L["sid"]]] == i)
            drop = gap & ~back
            L["q"] = np.where(drop, -1, L["q"])
            L["w"] = np.where(drop, np.inf, L["w"])
            del L["sid"]
            cand_w.append(L["w"][gap & back])
    return B, (np.concatenate(cand_w) if cand_w else np.empty(0))


# ---- fitting ----------------------------------------------------------------------

def _chart(V, F, relax=True, made=False):
    """A conformal chart (libigl LSCM) of a panel, turned to its principal
    axes and scaled to mm (its area equals the panel's); with `relax`, the
    few triangles it folds laid flat where `_unfold` can. With `made`,
    (chart, the vertices `_unfold` placed rather than charted)."""
    import igl
    loops = igl.boundary_loop_all(np.asarray(F, np.int64))
    L = np.asarray(max(loops, key=len), np.int64)
    P = V[L]
    i = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
    j = int(np.argmax(np.linalg.norm(P - P[i], axis=1)))
    b = np.array([L[i], L[j]], np.int64)
    bc = np.array([[0.0, 0.0], [1.0, 0.0]])
    res = igl.lscm(np.asarray(V, float), np.asarray(F, np.int64), b, bc)
    uv = np.asarray(res[0] if isinstance(res, tuple) else res, float)
    a3 = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
    e1, e2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
    a2 = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
    uv = (uv - uv.mean(0)) * np.sqrt(a3 / max(a2, 1e-300))
    _, _, W = np.linalg.svd(uv - uv.mean(0), full_matrices=False)
    uv = uv @ W.T
    placed = np.zeros(len(V), bool)
    if relax and np.isfinite(uv).all() and _turned(uv, F, V):
        fixed = _unfold(V, F, uv)
        if fixed is not None:
            uv, placed = fixed
    return (uv, placed) if made else uv


class _Fit:
    """One panel's B-spline: the surfacing.Surface on (0, 1)^2 and the
    chart box (lo, size) that maps chart mm to its parameters; `knots`
    (u, v), full and clamped, where refined along its edge (`_refine`),
    else uniform."""

    def __init__(self, poles, lo, size, knots=None):
        from .surfacing import Surface
        self.knots = knots
        self.S = Surface(poles) if knots is None else Surface(poles, uknots=knots[0], vknots=knots[1])
        self.lo, self.size = np.asarray(lo, float), np.asarray(size, float)

    def t(self, uv):
        return (np.asarray(uv, float) - self.lo) / self.size

    def eval(self, t, d=0):
        """Points (d=0), or (points, d/du, d/dv) at parameters t (K, 2)."""
        P = self.S.poles
        nu, nv, _ = P.shape
        flat = P.reshape(nu * nv, 3)
        t = np.clip(np.asarray(t, float), 0.0, 1.0)
        X = _rows(nu, nv, self.knots, t) @ flat
        if not d:
            return X
        return X, _rows(nu, nv, self.knots, t, du=1) @ flat, _rows(nu, nv, self.knots, t, dv=1) @ flat

    def project(self, X, t0, steps=10, halvings=4):
        """Parameters of the closest points to X (Gauss-Newton from t0). A
        step that would leave a point farther from its surface point is
        halved (up to `halvings` times, then not taken): a full step on a
        surface curving away can land on another part of it, and a trim
        loop through such a point crosses itself."""
        t = np.clip(np.array(t0, float), 0.0, 1.0)
        X = np.asarray(X, float)
        d = ((X - self.eval(t)) ** 2).sum(1)
        for _ in range(steps):
            S, Su, Sv = self.eval(t, 1)
            r = X - S
            a, b, c = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
            p, q = (Su * r).sum(1), (Sv * r).sum(1)
            det = np.maximum(a * c - b * b, 1e-300)
            step = np.column_stack([(c * p - b * q) / det, (a * q - b * p) / det])
            move = np.abs(step).max(1) > 1e-12          # converged points are left as they are
            if not move.any():
                break
            tn = np.clip(t + step, 0.0, 1.0)
            dn = d.copy()
            dn[move] = ((X[move] - self.eval(tn[move])) ** 2).sum(1)
            worse = move & (dn > d * (1.0 + 1e-9) + 1e-24)  # farther, past rounding
            for _ in range(halvings):
                if not worse.any():
                    break
                step[worse] *= 0.5
                tn[worse] = np.clip(t[worse] + step[worse], 0.0, 1.0)
                dn[worse] = ((X[worse] - self.eval(tn[worse])) ** 2).sum(1)
                worse = worse & (dn > d * (1.0 + 1e-9) + 1e-24)
            ok = move & ~worse
            t = np.where(ok[:, None], tn, t)
            d = np.where(ok, dn, d)
        return t


REFINE = 1.5            # a knot span refined is divided by this (`_fit`)
FAIR_STEPS = 8          # bisections of the fairness weight's decade (-6 to 3): to 0.04 of a decade (`_fit`)
AFTER_FIT = 1.6         # the stages after the theme surfaces (trim, mesh, gates, grades, write) took 1.6 x their
                        # time on the panel car (17.0 against 10.95 s at 0fb90ef): of a deadline's time left, the
                        # theme surfaces get 1 / (1 + AFTER_FIT)


def _rows(nu, nv, knots, t, du=0, dv=0):
    """Sparse (len(t), nu*nv): each pole's weight (du, dv: of that
    derivative) at parameters t (K, 2) of a cubic, its knots uniform
    (`knots` None) or given (u, v)."""
    from scipy import sparse

    from .surfacing import _axis_basis, _rowbasis, _rowkron
    t = np.asarray(t, float)
    if knots is None:
        return _rowbasis(nu, nv, 3, t[:, 0], t[:, 1], du=du, dv=dv)
    return _rowkron(sparse.csr_matrix(_axis_basis(knots[0], 3, False, t[:, 0], du)),
                    sparse.csr_matrix(_axis_basis(knots[1], 3, False, t[:, 1], dv)))


def _refine(mesh, U, T, size, knots, bad):
    """Knots (u, v) with each interval that holds a missed capped point
    (`bad`; places U in the chart, parameters T) halved, on the axis the
    panel bends along there (at its nearest vertex, its normals' turn per
    chart mm along its edges, summed into the chart's axes), while the
    halves are no finer than half the panel's own vertex spacing along that
    axis there (that vertex's shortest edge running nearer that axis than
    the other; its shortest, where none does): a panel's edge bends over
    10-30 mm (an arch lip, a sill, a door's turn-under) where its span is
    40-100 mm, and one knot line costs a row of poles, not the square.
    Across its edge is not the axis: on a 25 mm lip turned under along an
    800 mm edge, the misses lay where its ends cross the lip, which bends
    along the ends. Returns (knots, [added u, added v]), or (None, [0, 0])
    where none may be halved."""
    from scipy.spatial import cKDTree
    V, F, chart = mesh[0], np.asarray(mesh[1], np.int64), mesh[2]
    F = F[np.isfinite(chart[F]).all((1, 2))]
    if not len(F) or not np.any(bad):
        return None, [0, 0]
    N = _normals(V, F)
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    d = chart[E[:, 1]] - chart[E[:, 0]]
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-300)
    turn = (np.linalg.norm(N[E[:, 1]] - N[E[:, 0]], axis=1) / L) ** 2
    du = np.abs(d[:, 0]) >= np.abs(d[:, 1])
    spacing = np.full((len(V), 3), np.inf)          # shortest edge at each vertex: running nearer u, nearer v, any
    bend = np.zeros((len(V), 2))
    for c in (0, 1):
        np.minimum.at(spacing[:, 0], E[du, c], L[du])
        np.minimum.at(spacing[:, 1], E[~du, c], L[~du])
        np.minimum.at(spacing[:, 2], E[:, c], L)
        np.add.at(bend, E[:, c], turn[:, None] * (d / L[:, None]) ** 2)
    used = np.unique(E)
    vid = used[cKDTree(chart[used]).query(np.asarray(U)[bad])[1]]
    on_u = bend[vid, 0] >= bend[vid, 1]
    new = []
    for a in (0, 1):
        br = np.unique(knots[a])
        sel = on_u if a == 0 else ~on_u
        sp = spacing[vid[sel]]
        lb = np.where(np.isfinite(sp[:, a]), sp[:, a], sp[:, 2])
        j = np.clip(np.searchsorted(br, np.asarray(T)[bad][sel, a], side="right") - 1, 0, len(br) - 2)
        new.append(np.array([0.5 * (br[q] + br[q + 1]) for q in np.unique(j)
                             if (br[q + 1] - br[q]) * size[a] >= lb[j == q].min()]))
    if not len(new[0]) and not len(new[1]):
        return None, [0, 0]
    return (np.sort(np.r_[knots[0], new[0]]), np.sort(np.r_[knots[1], new[1]])), [len(new[0]), len(new[1])]


def _poles(box, span):
    """(nu, nv) of a cubic B-spline over a chart box (lo, hi) at a knot span."""
    return tuple(int(np.ceil(s / span)) + 3 for s in np.maximum(np.asarray(box[1]) - np.asarray(box[0]), 1e-9))


class _Rate:
    """Seconds one spline solve (`surfacing._solve_sparse`) takes by its
    pole count, from the solves this run has timed: the largest so far,
    scaled by the square of the pole ratio above it (SuperLU's fill on a
    grid of poles is at most the band, three times the grid's shorter
    side, per row: P x band^2, P^2 on a square grid; 1.7 was measured
    between 6,400 and 78,400 poles, so the square errs long) and in
    proportion below it."""

    def __init__(self):
        self.P, self.t = 0, 0.0

    def record(self, P, seconds):
        if P > self.P or (P == self.P and seconds > self.t):
            self.P, self.t = int(P), float(seconds)

    def predict(self, P, solves=1):
        if not self.P:
            return 0.0
        r = P / self.P
        return solves * self.t * (r * r if r > 1.0 else r)


def _affords(rate, until, P, solves=1):
    """Whether `solves` solves of P poles end before `until` (no deadline: always)."""
    return until is None or rate is None or time.time() + rate.predict(P, solves) <= until


def _harmonic_free(C, nu, nv, su, sv, free, knots=None):
    """The poles no point reaches (`free`, (nu*nv,) bool) set to the control
    net's membrane over the others: each the aspect-weighted mean of its
    four neighbours on the net (the discrete Laplace equation on a cubic's
    uniform knots, `su` x `sv` mm, the net taken as even; with `knots`, on
    the net's Greville places), so, harmonic, none lies outside the poles
    around the free region (the maximum principle). No point lies in such
    a pole's support, so the fit to the points is the same. C (nu*nv, 3),
    changed in place and returned."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    idx = np.arange(nu * nv).reshape(nu, nv)
    if knots is None:
        hu, hv = np.full(nu - 1, su / max(nu - 3, 1)), np.full(nv - 1, sv / max(nv - 3, 1))
    else:
        hu, hv = [np.maximum(np.diff(np.lib.stride_tricks.sliding_window_view(k[1:-1], 3).mean(1)) * s, 1e-300)
                  for k, s in zip(knots, (su, sv))]
    cu, cv = [np.r_[h[0], 0.5 * (h[1:] + h[:-1]), h[-1]] for h in (hu, hv)]     # each pole's share of the net, mm
    a, b = np.r_[idx[:-1, :].ravel(), idx[:, :-1].ravel()], np.r_[idx[1:, :].ravel(), idx[:, 1:].ravel()]
    w = np.r_[(cv[None, :] / hu[:, None]).ravel(), (cu[:, None] / hv[None, :]).ravel()]
    W = sparse.csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (nu * nv, nu * nv))
    L = (sparse.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
    f, k = np.nonzero(free)[0], np.nonzero(~free)[0]
    if not len(f) or not len(k):
        return C
    C[f] = splu(L[f][:, f].tocsc()).solve(-(L[f][:, k] @ C[k]))
    return C


def _fit(uv, X, own, tol, box, span0, span_min, rate=None, until=None, weight=None, cap=None, mesh=None):
    """Least squares B-spline over the chart box with the thin-plate
    energy: span divided by `REFINE` from `span0` until the panel's own
    points (`own`) can be met to `tol` (RMS) or the span reaches
    `span_min`, then the largest fairness weight that keeps them within
    `tol`; where even the finest span's least fair fit misses `tol`
    (info["floor"], its RMS), within that RMS and the share of the noise
    such a fit takes up, sqrt(floor^2 + tol^2 min(1, poles / points)) (a
    least squares fit of p poles to n points leaves the noise's variance
    times 1 - p/n: the rest is what no fit at that span follows). Held to
    `tol` instead, a panel with 0.5 mm of noise against 0.05 was faired at
    the floor for 0.008 mm less RMS (-1.82 with this). The weight runs
    from 1e-6 of the data's own scale (trace of R'R
    over trace of the energy): four decades above the 1e-10 ridge
    surfacing._solve_sparse adds, so the thin plate, not the ridge, sets
    the poles where no data is (with 1e-9 the margin's poles ran to 30 m on
    a door). That scale is read on the uniform knots and kept when knots
    are added (`_refine`): the energy is the sheet's, an integral no knot
    changes, but its trace is not (20 times on four halvings of one
    interval of 25), and read again, the weight fell with it everywhere
    and a real car's panel ran 20 m off its loop. Where no point reaches (a pole whose support holds none: 69% of
    a wrapped 4 m piece's poles, its chart a ring in its box) the thin plate
    carries the surface's slope on, and those poles ran 384-491 mm outside
    the points' box (100-169 mm after); they are set to the net's membrane
    over the rest once the fit is done (`_harmonic_free`), which keeps them
    within the poles around them. In the energy instead, the membrane
    changed the plate's pull at the data's edge and cost the fit its
    fairness (-0.38 to -1.3 on the panel car's body, whose doors then
    failed their gates). `weight`: each point's weight (rows scaled by its
    root), None for all one. Each solve is timed into `rate` (a `_Rate`);
    with `until` (a time.time()), a finer span or a fairness step `rate`
    says would end past it is not started: the fit returns as it stands
    (info["short"]). With `cap` (per row, inf where none), the capped
    rows' misses must also be within their caps on all but the gate's
    share of them (`resurface.SHAPE_SHARE`, as the gate and the reach
    check judge; surfacing.fit_panel's `max_deviation` is a maximum, and
    on the panel car one rim vertex a surface cannot follow held a theme
    set's fit at the fairness floor): fairing backs off, then the span
    refines, until they are, and where the finest span's least fair fit
    leaves them over, fairing may not leave them further over (left at
    its floor, a fit swung 44 mm off a coarse rim between its caps);
    info["capMiss"], mm over at that share, and
    where it is still over at the finest span or when the time ran out,
    info["why"]. `mesh` (V, F, chart, keep, rim cap): the panel's mesh
    between its vertices (`_mesh_rows`) as rows of weight one, inside it
    every half span where no own row lies within half a span in the
    chart, along a boundary edge over half a span long every quarter
    span, those capped at `rim cap` plus the point's own error. Fitted to its vertices alone, a
    span finer than their spacing was left to the thin plate between
    them, and where the RMS was out of reach the fairness ended at its
    floor: on a real car's mesh (the public Carrera, 0.23 mm tolerance)
    surfaces held their loop vertices to 0.03-4 mm and swung 208-2762 mm
    off the edges between them (now 0.09-7.7 mm; a 28-triangle underbody
    whose boundary edges cross 66 deg folds, 31 mm: no fairness holds it,
    and its caps say so). Inside, only where no vertex is: with every
    point a row, tight bumpers' fits refined to a third of their span to
    reach the noise and left their theme set. Along a sparse boundary,
    every quarter span: at half, a 9 by 8 pole fit met its caps at the
    two rows on each 300 mm edge and swung 100 mm between them (a cubic
    turns within half a span); along every edge, the eval car's doors and
    quarters read 8-18% higher on their shape gates (a quarter past its
    limit). The RMS stays over the own rows.
    Returns (_Fit, info)."""
    from scipy import sparse
    from scipy.spatial import cKDTree

    from .resurface import SHAPE_SHARE
    from .surfacing import _energy, _flat_knots, _solve_sparse
    lo, hi = box
    size = np.maximum(hi - lo, 1e-9)
    base = (np.asarray(uv, float), np.asarray(X, float), np.asarray(own, bool),
            np.ones(len(uv)) if weight is None else np.asarray(weight, float),
            np.full(len(uv), np.inf) if cap is None else np.asarray(cap, float))
    span = float(span0)
    short = False

    def setup(nu, nv, knots, t, X, own, weight, cap, capped, lam=None):
        R = _rows(nu, nv, knots, t)
        Ro, Rc = R[np.nonzero(own)[0]], None if capped is None else R[capped]
        E = _energy(nu, nv, 3, 3, False, False, "bending", float(size[0]), float(size[1]),
                    knots=knots or (None, None))
        Rw = sparse.diags(np.sqrt(weight)) @ R
        Xw = X * np.sqrt(weight)[:, None]
        lam0 = float((Rw.multiply(Rw)).sum() / max(E.diagonal().sum(), 1e-300)) if lam is None else lam

        def solve(lg):
            t0 = time.time()
            C = _solve_sparse(Rw, Xw, (lam0 * 10.0 ** lg) * E)
            if rate is not None:
                rate.record(nu * nv, time.time() - t0)
            rms = float(np.sqrt(((Ro @ C - X[own]) ** 2).sum(1).mean()))
            over = -np.inf if Rc is None else \
                float(np.percentile(np.linalg.norm(Rc @ C - X[capped], axis=1) - cap[capped], 100.0 * (1.0 - SHAPE_SHARE)))
            return C, rms, over
        return R, lam0, solve

    while True:
        uv, X, own, weight, cap = base
        nu, nv = _poles(box, span)
        if mesh is not None:
            Um, Xm, rim, err = _mesh_rows(mesh[0], mesh[1], mesh[2], 0.5 * span, mesh[3], 0.25 * span)
            if len(Um):                 # on the rim all; inside, where no own row is within half a span
                k = rim | (cKDTree(uv[own]).query(Um)[0] > 0.5 * span)
                Um, Xm, rim, err = Um[k], Xm[k], rim[k], err[k]
            uv, X, own = np.vstack([uv, Um]), np.vstack([X, Xm]), np.r_[own, np.zeros(len(Um), bool)]
            weight = np.r_[weight, np.ones(len(Um))]
            cap = np.r_[cap, np.where(rim, mesh[4] + err, np.inf)]
        capped = np.nonzero(np.isfinite(cap))[0]
        capped = capped if len(capped) else None
        t = (uv - lo) / size
        knots = None
        R, lam0, solve = setup(nu, nv, None, t, X, own, weight, cap, capped)
        C, rms, over = solve(-6.0)
        if (rms > tol or over > 0) and span / REFINE >= span_min:
            if _affords(rate, until, int(np.prod(_poles(box, span / REFINE)))):
                span /= REFINE
                continue
            short = True
        break
    stop, inserted = "time" if short else "span", [0, 0]
    if over > 0 and not short and mesh is not None and capped is not None:
        knots = (_flat_knots(nu, 3, False), _flat_knots(nv, 3, False))
        rows = (uv, X, own, weight, cap)
        state = (knots, nu, nv, uv, X, own, weight, cap, t, capped, R, solve, C, rms, over, [0, 0])
        while over > 0:             # the knot intervals that hold its misses, on the axis it bends along there
            miss = np.linalg.norm(R[capped] @ C - X[capped], axis=1) - cap[capped]
            nxt, more = _refine(mesh, uv[capped], t[capped], size, knots, miss > 0)
            if nxt is None:
                stop = "edge"
                break
            if not _affords(rate, until, (len(nxt[0]) - 4) * (len(nxt[1]) - 4)):
                stop, short = "time", True
                break
            Uc, Xc, rc, ec, hc = _cell_rows(mesh[0], mesh[1], mesh[2], mesh[3], nxt, lo, size, 0.75 * span)
            k = rc | (cKDTree(rows[0][rows[2]]).query(Uc)[0] > 0.5 * hc)    # inside, where no vertex is (as above)
            Uc, Xc, rc, ec = Uc[k], Xc[k], rc[k], ec[k]
            uv, X, own, weight, cap = (np.vstack([rows[0], Uc]), np.vstack([rows[1], Xc]),
                                       np.r_[rows[2], np.zeros(len(Uc), bool)], np.r_[rows[3], np.ones(len(Uc))],
                                       np.r_[rows[4], np.where(rc, mesh[4] + ec, np.inf)])
            t, capped = (uv - lo) / size, np.nonzero(np.isfinite(cap))[0]
            knots, inserted = nxt, [inserted[0] + more[0], inserted[1] + more[1]]
            nu, nv = len(knots[0]) - 4, len(knots[1]) - 4
            R, _, solve = setup(nu, nv, knots, t, X, own, weight, cap, capped, lam0)
            C, rms, over = solve(-6.0)
            tp, Xp, cp = state[8][state[9]], state[4][state[9]], state[7][state[9]]   # judged on the rows it was halved for:
            was = float(np.percentile(np.linalg.norm(_rows(nu, nv, knots, tp) @ C - Xp, axis=1) - cp,  # the new cells'
                                      100.0 * (1.0 - SHAPE_SHARE)))                 # rows are more to meet, not a stall
            if was >= state[14]:    # halving brought its misses in no further: they are not its knots' to meet
                (knots, nu, nv, uv, X, own, weight, cap, t, capped, R, solve, C, rms, over, inserted) = state
                stop = "still"
                break
            state = (knots, nu, nv, uv, X, own, weight, cap, t, capped, R, solve, C, rms, over, inserted)
        if not any(inserted):
            knots = None
    lo_g, hi_g = -6.0, 3.0
    bound = max(over, 0.0)          # caps out of reach: fairing may not leave them further past than this
    floor = rms
    aim = tol if rms <= tol else float(np.sqrt(rms * rms + tol * tol * min(1.0, nu * nv / max(int(own.sum()), 1))))
    if _affords(rate, until, nu * nv):
        Ch, rh, oh = solve(hi_g)
        if rh <= aim and oh <= bound:
            C, rms, over, lo_g = Ch, rh, oh, hi_g
        else:
            for _ in range(FAIR_STEPS):
                if not _affords(rate, until, nu * nv):
                    short = True
                    break
                mid = 0.5 * (lo_g + hi_g)
                Cm, rm, om = solve(mid)
                if rm <= aim and om <= bound:
                    lo_g, C, rms, over = mid, Cm, rm, om
                else:
                    hi_g = mid
    else:
        short = True
    free = np.asarray(abs(R).sum(0)).ravel() == 0
    C = _harmonic_free(np.array(C, float), nu, nv, float(size[0]), float(size[1]), free, knots)
    fit = _Fit(C.reshape(nu, nv, 3), lo, size, knots)
    info = dict(poles=[nu, nv], span=round(span, 3), fair=round(lo_g, 2), rms=rms, lam=lam0 * 10.0 ** lo_g)
    if knots is not None:
        info["knots"] = inserted
        info["finest"] = round(float(min(np.diff(np.unique(k)).min() * s for k, s in zip(knots, size))), 3)
    if floor > tol:
        info["floor"] = round(floor, 4)
    if capped is not None:
        info["capMiss"] = round(max(over, 0.0), 4)
        if over > 0:
            miss = np.linalg.norm(fit.eval(t[capped]) - X[capped], axis=1) - cap[capped]
            limit = {"time": "when the time ran out (the deadline)",
                     "span": f"at its finest span, {span:.3f} mm (the floor its vertices set)",
                     "edge": f"at its finest span, {span:.3f} mm, and its knots where it bends and misses at "
                             f"{info.get('finest', span):.3f} mm at the finest (the floor: half its own vertex spacing "
                             "there)",
                     "still": f"at its finest span, {span:.3f} mm, and its knots where it bends and misses at "
                              f"{info.get('finest', span):.3f} mm at the finest, where halving them brought its "
                              "misses in no further"}[stop]
            info["why"] = (f"{int((miss > 0).sum())} of its {len(capped)} capped points (on its edge or its loops) lie "
                           f"past their cap, more than the gate's share, {over:.2f} mm at that share and "
                           f"{float(miss.max()):.2f} at most, " + limit)
    if short:
        info["short"] = True
    return fit, info


def _runs(mask):
    """Index arrays of the cyclic runs of True in a loop's mask, in order."""
    n = len(mask)
    if not mask.any():
        return []
    if mask.all():
        return [np.arange(n)]
    order = (np.arange(n) + int(np.nonzero(~mask)[0][0])) % n
    runs, cur = [], []
    for o in order:
        if mask[o]:
            cur.append(o)
        elif cur:
            runs.append(np.array(cur))
            cur = []
    if cur:
        runs.append(np.array(cur))
    return runs


def _zip(a, b, Xa, Xb):
    """Triangles across a gap between two edge runs in order (ids a, b,
    points Xa, Xb), each step taking the shorter diagonal."""
    tris, i, j = [], 0, 0
    while i < len(a) - 1 or j < len(b) - 1:
        if j == len(b) - 1 or (i < len(a) - 1 and
                                np.linalg.norm(Xa[i + 1] - Xb[j]) <= np.linalg.norm(Xa[i] - Xb[j + 1])):
            tris.append((a[i], a[i + 1], b[j]))
            i += 1
        else:
            tris.append((a[i], b[j + 1], b[j]))
            j += 1
    return tris


def _patch(panels, B, i, band):
    """Panel i with its neighbours' vertices within `band` mm of each shut
    line (and the triangles among them), joined across every gap by a strip
    of triangles between the two edges. Returns (V, F, {j: the neighbour's
    vertex ids}, {j: their rows in V})."""
    from scipy.spatial import cKDTree
    p = panels[i]
    V, F = [p.V], [p.F]
    n = len(p.V)
    vn = p.mesh().vertex_normals
    ids, rows = {}, {}
    for j in sorted({int(j) for L in B[i] for j in L["q"][(L["q"] >= 0) & ~L["seam"]]}):    # across gaps, not seams
        Q = panels[j]
        cl = np.vstack([0.5 * (L["x"][L["q"] == j] + L["foot"][L["q"] == j]) for L in B[i] if (L["q"] == j).any()])
        d, _ = cKDTree(cl).query(Q.V, distance_upper_bound=band)
        keep = np.isfinite(d)
        other = [0.5 * (M["x"][(M["q"] >= 0) & (M["q"] != i)] + M["foot"][(M["q"] >= 0) & (M["q"] != i)]) for M in B[j]]
        other = np.vstack(other) if other else np.empty((0, 3))
        if len(other):          # at a corner of three panels, a vertex goes to the shut line it is nearest
            keep &= d <= cKDTree(other).query(Q.V)[0]
        brun = [M["v"][r] for M in B[j] for r in _runs((M["q"] == i) & ~M["seam"])]
        for r in brun:
            keep[r] = True
        fq = Q.F[keep[Q.F].all(1)]
        sel = np.nonzero(keep)[0]
        remap = -np.ones(len(Q.V), np.int64)
        remap[sel] = n + np.arange(len(sel))
        V.append(Q.V[sel])
        F.append(remap[fq])
        ids[j], rows[j] = sel, n + np.arange(len(sel))
        for L in B[i]:
            for r in _runs((L["q"] == j) & ~L["seam"]):
                a = L["v"][r]
                if len(a) < 2 or not brun:
                    continue
                Xa = p.V[a]
                bb = min(brun, key=lambda r_: float(cKDTree(Q.V[r_]).query(Xa)[0].mean()))
                # order the neighbour's run along ours
                s_a = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Xa, axis=0), axis=1))]
                _, k = cKDTree(Xa).query(Q.V[bb])
                if len(bb) > 1 and np.corrcoef(np.arange(len(bb)), s_a[k])[0, 1] < 0:
                    bb = bb[::-1]
                tris = np.array(_zip(a, remap[bb], Xa, Q.V[bb]), np.int64).reshape(-1, 3)
                if len(tris):
                    allV = np.vstack(V)
                    nrm = np.cross(allV[tris[:, 1]] - allV[tris[:, 0]], allV[tris[:, 2]] - allV[tris[:, 0]])
                    flip = (nrm * vn[tris[:, 0]]).sum(1) < 0
                    tris[flip] = tris[flip][:, ::-1]
                    F.append(tris)
        n += len(sel)
    return np.vstack(V), np.vstack(F), ids, rows


def _stitch(V, F, a, b, eps):
    """Two boundary runs on one curve (a seam: rows `a`, `b` of V, each in
    order along it) made one: each side's edges split at the other side's
    vertices that fall inside them (a fan to the edge's triangle), and a
    vertex of `b` within `eps` of one of `a` taken as that one. Pieces of
    one sheet cut apart by a modeller (each tessellated on its own, so one
    side's vertices sit part way along the other's edges) chart as one
    sheet then. Returns (F, {row of b: row of a it is one with})."""
    P = V[a]
    seg = np.diff(P, axis=0)
    s_a = np.r_[0.0, np.cumsum(np.linalg.norm(seg, axis=1))]
    Q = V[b]
    t = np.clip(np.einsum("kmj,mj->km", Q[:, None] - P[None, :-1], seg) / np.maximum((seg * seg).sum(1), 1e-300), 0, 1)
    foot = P[None, :-1] + t[..., None] * seg[None]
    d = np.linalg.norm(foot - Q[:, None], axis=-1)
    k = np.argmin(d, axis=1)
    on = d[np.arange(len(b)), k] <= eps
    s_b = s_a[k] + t[np.arange(len(b)), k] * np.linalg.norm(seg[k], axis=1)
    alias = {}
    for r, sb, ok in zip(b, s_b, on):
        if not ok:
            continue
        m = int(np.argmin(np.abs(s_a - sb)))
        if np.linalg.norm(V[r] - P[m]) <= eps:
            alias[int(r)] = int(a[m])
    pts = sorted([(float(s), int(r)) for s, r in zip(s_a, a)]
                 + [(float(s), int(r)) for s, r, ok in zip(s_b, b, on) if ok and int(r) not in alias])
    order = [r for _, r in pts]
    where = {r: n for n, r in enumerate(order)}
    for r, m in alias.items():
        where[r] = where[m]
    E = {}
    for f, tri in enumerate(F):
        for e in range(3):
            E.setdefault(frozenset((int(tri[e]), int(tri[(e + 1) % 3]))), []).append(f)
    new, gone = [], set()
    for run in (a, b):
        for x, y in zip(run[:-1], run[1:]):
            x, y = int(x), int(y)
            if x not in where or y not in where:
                continue
            lo, hi = sorted((where[x], where[y]))
            inner = [r for r in order[lo + 1:hi] if r not in (x, y) and alias.get(r, r) not in (alias.get(x, x), alias.get(y, y))]
            fs = E.get(frozenset((x, y)), [])
            if not inner or len(fs) != 1:
                continue
            f = fs[0]
            tri = [int(v) for v in F[f]]
            e = next(e for e in range(3) if {tri[e], tri[(e + 1) % 3]} == {x, y})
            u, w_, r3 = tri[e], tri[(e + 1) % 3], tri[(e + 2) % 3]
            chain = [u] + (inner if where[u] < where[w_] else inner[::-1]) + [w_]
            new += [[c0, c1, r3] for c0, c1 in zip(chain[:-1], chain[1:])]
            gone.add(f)
    F = np.vstack([F[[f for f in range(len(F)) if f not in gone]]] + ([np.array(new, np.int64)] if new else []))
    if alias:
        look = np.arange(len(V))
        look[list(alias)] = list(alias.values())
        F = look[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return F, alias


def _pair_runs(panels, B, i, j):
    """The runs of panel i's boundary facing panel j, each with j's run it
    faces in the same order: [(a, b, seam)] (vertex ids in each panel)."""
    from scipy.spatial import cKDTree
    brun = [M["v"][r] for M in B[j] for r in _runs(M["q"] == i)]
    out = []
    for L in B[i]:
        for r in _runs(L["q"] == j):
            a = L["v"][r]
            if len(a) < 2 or not brun:
                continue
            Xa = panels[i].V[a]
            bb = min(brun, key=lambda r_: float(cKDTree(panels[j].V[r_]).query(Xa)[0].mean()))
            s_a = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Xa, axis=0), axis=1))]
            _, k = cKDTree(Xa).query(panels[j].V[bb])
            if len(bb) > 1 and np.corrcoef(np.arange(len(bb)), s_a[k])[0, 1] < 0:
                bb = bb[::-1]
            out.append((a, bb, bool(L["seam"][r].mean() > 0.5)))
    return out


def _merge(panels, B, members, eps=0.0):
    """Several panels as one mesh: their triangles, stitched along every
    seam between two of them (`_stitch`, within `eps`), and across every
    shut line a strip of triangles between the two edges. Returns (V, F,
    row offsets of each member, how many of F are the members' own, {row:
    row it is one with})."""
    members = list(members)
    off = np.r_[0, np.cumsum([len(panels[m].V) for m in members])]
    at = {m: int(o) for m, o in zip(members, off[:-1])}
    V = np.vstack([panels[m].V for m in members])
    own = np.vstack([panels[m].F + at[m] for m in members])
    vn = np.vstack([panels[m].mesh().vertex_normals for m in members])
    strips, alias = [], {}
    for i in members:
        for j in sorted({int(j) for L in B[i] for j in L["q"][L["q"] >= 0]}):
            if j not in at or j < i:
                continue
            for a, bb, seam in _pair_runs(panels, B, i, j):
                if seam:
                    own, al = _stitch(V, own, a + at[i], bb + at[j], eps)
                    alias.update(al)
                    continue
                tris = np.array(_zip(a + at[i], bb + at[j], V[a + at[i]], V[bb + at[j]]), np.int64).reshape(-1, 3)
                if len(tris):
                    nrm = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
                    flip = (nrm * vn[tris[:, 0]]).sum(1) < 0
                    tris[flip] = tris[flip][:, ::-1]
                    strips.append(tris)
    if alias and strips:
        look = np.arange(len(V))
        look[list(alias)] = list(alias.values())
        strips = [look[t] for t in strips]
    return V, np.vstack([own] + strips), off, len(own), alias


def _patch_chart(V, F, own):
    """The chart of a patch (`_chart`; `own`: how many of F are the panel's
    own triangles, first), kept to the triangles joined to the
    panel's own through shared edges (a neighbour's triangle that touches
    the rest at a corner only would pinch the chart); rows of V outside it
    get NaN. Returns (chart, the vertices placed rather than charted:
    `_unfold`)."""
    import igl
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    for _ in range(16):         # a neighbour's or a bridge's triangle that folds or pinches: drop it
        D = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        _, inv, cnt = np.unique(D, axis=0, return_inverse=True, return_counts=True)
        _, uinv, ucnt = np.unique(np.sort(D, axis=1), axis=0, return_inverse=True, return_counts=True)
        badf = ((cnt[inv.ravel()] > 1) | (ucnt[uinv.ravel()] > 2)).reshape(3, -1).any(0)
        r = igl.is_vertex_manifold(np.asarray(F, np.int64))
        bad = np.nonzero(~np.asarray(r[0] if isinstance(r, tuple) else r).astype(bool).ravel())[0]
        drop = (badf | np.isin(F, bad).any(1)) & (np.arange(len(F)) >= own)
        if not drop.any():
            break
        F = F[~drop]
    adj = trimesh.Trimesh(V, F, process=False).face_adjacency
    nf = len(F)
    _, lab = connected_components(coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(nf, nf)),
                                  directed=False)
    Fm = F[lab == lab[0]]
    used = np.unique(Fm)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    uv = np.full((len(V), 2), np.nan)
    placed = np.zeros(len(V), bool)
    uv[used], placed[used] = _chart(V[used], remap[Fm], made=True)
    return uv, placed


def _band_fit(p, uv, Yuv, Y, tol, span, span_min, keep=None, rate=None, until=None, reach=None):
    """A panel's B-spline through its own vertices (those in `keep`: not
    placed by `_unfold`) and the mesh between them (`_fit`'s `mesh`), its
    edge held within `reach` (default the gate's limit at `tol`), and its
    neighbours' points across the gaps (`Y`
    at chart places `Yuv`), on a box a span past all of them; the span
    made finer (to `span_min`) where the panel's own vertices ask for it
    on this box. None if the time left (`until`, by `rate`) does not
    afford the fit at `span` (`_fit`'s first solve and fairness search)."""
    from .resurface import shape_limit
    reach = shape_limit() * tol if reach is None else reach
    box = (np.vstack([uv, Yuv]).min(0) - span, np.vstack([uv, Yuv]).max(0) + span) if len(Y) else \
        (uv.min(0) - span, uv.max(0) + span)
    if not _affords(rate, until, int(np.prod(_poles(box, span))), 2 + FAIR_STEPS):
        return None
    keep = np.ones(len(uv), bool) if keep is None else keep
    rim = _rim(p.F, len(p.V))[keep]
    U = np.vstack([uv[keep], Yuv]) if len(Y) else uv[keep]
    X = np.vstack([p.V[keep], Y]) if len(Y) else p.V[keep]
    own = np.r_[np.ones(int(keep.sum()), bool), np.zeros(len(Y), bool)]
    cap = np.r_[np.where(rim, reach, np.inf), np.full(len(Y), np.inf)]
    return _fit(U, X, own, tol, box, span, span_min, rate=rate, until=until, cap=cap, mesh=(p.V, p.F, uv, keep, reach))


def _rim(F, n):
    """Which of n vertices lie on the boundary of F (an edge with one triangle)."""
    F = np.asarray(F, np.int64)
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    E, c = np.unique(E, axis=0, return_counts=True)
    out = np.zeros(n, bool)
    out[E[c == 1].ravel()] = True
    return out


def _phong(P, N, b):
    """Points of Phong tessellation (Boubekeur and Alexa 2008) at shape
    factor 1/2: barycentric `b` (n, k) of the corners P (n, k, 3) with unit
    normals N, the flat point less half the weighted offsets to its
    projections on the corners' tangent planes. Along a chord of a circle
    of radius R through half angle a the flat point lies 2 R a^2 s (1 - s)
    inside (its sag), and this point on the circle to second order: at the
    chord's middle 3/8 R a^4 inside, 3/16 of its lift times the corners'
    widest normal angle squared, each point's own error estimate (within
    10% to a 51 deg chord, 24% at 80 deg). Returns (points, errors)."""
    p = np.einsum("nk,nkd->nd", b, P)
    off = np.einsum("nkd,nkd->nk", p[:, None] - P, N)
    lift = 0.5 * np.einsum("nk,nk,nkd->nd", b, off, N)
    k = N.shape[1]
    cos = np.min([np.einsum("nd,nd->n", N[:, i], N[:, j]) for i in range(k) for j in range(i + 1, k)], axis=0)
    th = np.arccos(np.clip(cos, -1.0, 1.0))
    return p - lift, 3.0 / 16.0 * np.linalg.norm(lift, axis=1) * th * th


def _normals(V, F):
    """Unit vertex normals of a mesh: its facets' weighted by their angles
    at the vertex (Thuermer and Wuethrich 1998), so long slivers along a
    coarse boundary do not set them (see `_mesh_rows`)."""
    F = np.asarray(F, np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    N = np.zeros((len(V), 3))
    for c in range(3):
        a, b = V[F[:, (c + 1) % 3]] - V[F[:, c]], V[F[:, (c + 2) % 3]] - V[F[:, c]]
        ang = np.arccos(np.clip(np.einsum("nd,nd->n", a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300), -1, 1))
        np.add.at(N, F[:, c], ang[:, None] * n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)


def _locate(P, F, Q):
    """The triangle of a flat mesh (places P (n, 2), faces F) holding each
    point Q (k, 2) and its barycentrics there: (k,) index, -1 where none
    holds it, and (k, 3)."""
    from scipy.spatial import cKDTree
    A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]

    def bary(t, q):
        a, b, c = A[t], B[t], C[t]
        d = (b[..., 1] - c[..., 1]) * (a[..., 0] - c[..., 0]) + (c[..., 0] - b[..., 0]) * (a[..., 1] - c[..., 1])
        d = np.where(np.abs(d) > 1e-300, d, 1e-300)
        l1 = ((b[..., 1] - c[..., 1]) * (q[..., 0] - c[..., 0]) + (c[..., 0] - b[..., 0]) * (q[..., 1] - c[..., 1])) / d
        l2 = ((c[..., 1] - a[..., 1]) * (q[..., 0] - c[..., 0]) + (a[..., 0] - c[..., 0]) * (q[..., 1] - c[..., 1])) / d
        return np.stack([l1, l2, 1.0 - l1 - l2], -1)

    tri, out = np.full(len(Q), -1), np.zeros((len(Q), 3))
    if not len(Q) or not len(F):
        return tri, out
    k = min(12, len(F))
    _, cand = cKDTree((A + B + C) / 3.0).query(Q, k=k)
    cand = cand.reshape(len(Q), k)
    w = bary(cand, Q[:, None, :])
    inside = (w >= -1e-9).all(-1)
    hit = inside.any(1)
    first = np.argmax(inside, 1)
    tri[hit] = cand[hit, first[hit]]
    out[hit] = w[hit, first[hit]]
    lo, hi = np.minimum(np.minimum(A, B), C), np.maximum(np.maximum(A, B), C)
    for i in np.nonzero(~hit)[0]:           # a long sliver's centre can lie far off: every triangle whose box holds it
        t = np.nonzero((lo <= Q[i]).all(1) & (hi >= Q[i]).all(1))[0]
        if len(t):
            wi = bary(t, np.broadcast_to(Q[i], (len(t), 2)))
            ok = np.nonzero((wi >= -1e-9).all(1))[0]
            if len(ok):
                tri[i], out[i] = t[ok[0]], wi[ok[0]]
    return tri, out


def _cell_rows(V, F, uv, keep, knots, lo, size, coarse):
    """Points of the mesh in each knot cell finer than `coarse` mm (a cell
    `_refine` made): inside, at a quarter and three quarters of the cell
    each way (two a span, as `_mesh_rows` puts them every half span); on
    the boundary, at a quarter and three quarters of each piece of a
    boundary edge between the knot lines it crosses. Lifted as `_mesh_rows`
    lifts them. A knot line runs across the whole surface, so a cell made
    for one place's miss is thin everywhere along it, and where the rows
    were placed for the uniform span it held none: a 2.4 m panel's fit,
    refined to 7-15 mm intervals for a lip, ran 13.9 mm off its own side
    edge between two vertices 40 mm apart, every capped row held. Returns
    (places (n, 2), points (n, 3), on the boundary (n,), errors (n,), the
    smaller side of each one's cell (n,), mm)."""
    F = np.asarray(F, np.int64)
    N = _normals(V, F)
    E, c = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
    E = E[c == 1]
    if keep is not None:
        k = np.asarray(keep, bool)
        F, E = F[k[F].all(1)], E[k[E].all(1)]
    F, E = F[np.isfinite(uv[F]).all((1, 2))], E[np.isfinite(uv[E]).all((1, 2))]
    br = [np.unique(k) for k in knots]
    h = [np.diff(b) * s for b, s in zip(br, size)]
    U, X, B, S, H = [np.empty((0, 2))], [np.empty((0, 3))], [np.empty(0, bool)], [np.empty(0)], [np.empty(0)]
    iu, iv = np.meshgrid(np.arange(len(h[0])), np.arange(len(h[1])), indexing="ij")
    fine = np.minimum(h[0][iu], h[1][iv]) < coarse
    if fine.any() and len(F):
        a, b = iu[fine], iv[fine]
        q = np.array([0.25, 0.75])
        su, sv = np.meshgrid(q, q, indexing="ij")
        tu = (br[0][a][:, None] + np.diff(br[0])[a][:, None] * su.ravel()[None]).ravel()
        tv = (br[1][b][:, None] + np.diff(br[1])[b][:, None] * sv.ravel()[None]).ravel()
        Q = lo + np.column_stack([tu, tv]) * size
        tri, w = _locate(uv, F, Q)
        ok = tri >= 0
        if ok.any():
            x, err = _phong(V[F[tri[ok]]], N[F[tri[ok]]], w[ok])
            U.append(Q[ok])
            X.append(x)
            S.append(err)
            B.append(np.zeros(int(ok.sum()), bool))
            H.append(np.repeat(np.minimum(h[0][a], h[1][b]), 4)[ok])
    if len(E):
        ta, tb = (uv[E[:, 0]] - lo) / size, (uv[E[:, 1]] - lo) / size
        for e in range(len(E)):
            cut = [0.0, 1.0]
            for ax in (0, 1):
                d = tb[e, ax] - ta[e, ax]
                if abs(d) > 1e-15:
                    r = (br[ax] - ta[e, ax]) / d
                    cut.extend(r[(r > 0.0) & (r < 1.0)].tolist())
            cut = np.unique(cut)
            mid = 0.5 * (cut[1:] + cut[:-1])
            tm = ta[e] + mid[:, None] * (tb[e] - ta[e])
            j = [np.clip(np.searchsorted(br[ax], tm[:, ax], side="right") - 1, 0, len(h[ax]) - 1) for ax in (0, 1)]
            thin = np.minimum(h[0][j[0]], h[1][j[1]]) < coarse
            if not thin.any():
                continue
            s_ = np.concatenate([[c0 + 0.25 * (c1 - c0), c0 + 0.75 * (c1 - c0)]
                                 for c0, c1 in zip(cut[:-1][thin], cut[1:][thin])])[:, None]
            x, err = _phong(np.broadcast_to(V[E[e]], (len(s_), 2, 3)), np.broadcast_to(N[E[e]], (len(s_), 2, 3)),
                            np.hstack([1 - s_, s_]))
            U.append((1 - s_) * uv[E[e, 0]] + s_ * uv[E[e, 1]])
            X.append(x)
            S.append(err)
            B.append(np.ones(len(s_), bool))
            H.append(np.repeat(np.minimum(h[0][j[0]], h[1][j[1]])[thin], 2))
    return np.vstack(U), np.vstack(X), np.concatenate(B), np.concatenate(S), np.concatenate(H)


def _mesh_rows(V, F, uv, h, keep=None, hr=None):
    """Points of the mesh between its vertices, where its chart is coarser
    than `h` (chart mm): every `h` along each edge longer than that in the
    chart (every `hr` along such a boundary edge), and inside each triangle of more
    than h^2 there, as many as cells of h it holds (a Fibonacci lattice).
    The chart is linear on a triangle, so each point's place in it is
    exact. `_fit` asks for them at half its knot span, so every span the
    panel covers holds a point. Triangles with a vertex not in `keep`
    (placed, not charted) give none. Each point is lifted off its flat
    facet onto the surface the facet's corners and their normals describe
    (`_phong`): a chord lies its sag inside a curved sheet (0.27 mm at an
    edge's midpoint on a sheet bent to 420 mm, 1.1 mm on a 60 mm boundary
    step), and unlifted, those rows held the vertices off the noise and
    theme sets missed. The normals are the facets' weighted by their
    angles at the vertex (Thuermer and Wuethrich 1998): weighted by area,
    the long slivers along a coarse boundary set them, and lifted points
    lay up to 39 mm off a 700 mm cylinder (4.4 by angle). Returns (places
    (n, 2), points (n, 3), on the boundary of F (n,), each point's own
    error estimate (n,))."""
    F = np.asarray(F, np.int64)
    N = _normals(V, F)
    Eall = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    Eu, cnt = np.unique(Eall, axis=0, return_counts=True)
    rim = {tuple(e) for e in Eu[cnt == 1].tolist()}
    if keep is not None:
        F = F[np.asarray(keep, bool)[F].all(1)]
    F = F[np.isfinite(uv[F]).all((1, 2))]
    U, X, B, S = [np.empty((0, 2))], [np.empty((0, 3))], [np.empty(0, bool)], [np.empty(0)]
    if not len(F) or not h > 0:
        return U[0], X[0], B[0], S[0]
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    L = np.linalg.norm(uv[E[:, 1]] - uv[E[:, 0]], axis=1)
    onrim = np.array([tuple(x) in rim for x in E.tolist()], bool)
    m = np.where(L > h, np.ceil(L / np.where(onrim, h if hr is None else hr, h)) - 1, 0).astype(np.int64)
    if (m > 0).any():
        e = np.repeat(np.nonzero(m > 0)[0], m[m > 0])
        j = np.arange(len(e)) - np.repeat(np.cumsum(m[m > 0]) - m[m > 0], m[m > 0]) + 1
        s = (j / np.repeat(m[m > 0] + 1, m[m > 0]))[:, None]
        x, err = _phong(V[E[e]], N[E[e]], np.hstack([1 - s, s]))
        X.append(x)
        S.append(err)
        U.append((1 - s) * uv[E[e, 0]] + s * uv[E[e, 1]])
        B.append(onrim[e])
    e1, e2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
    A = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    c = np.floor(A / h ** 2).astype(np.int64)
    if (c > 0).any():
        t = np.repeat(np.nonzero(c > 0)[0], c[c > 0])
        k = np.arange(len(t)) - np.repeat(np.cumsum(c[c > 0]) - c[c > 0], c[c > 0])
        n = np.repeat(c[c > 0], c[c > 0])
        r1, r2 = np.mod((k + 0.5) * 0.6180339887498949, 1.0), (k + 0.5) / n
        flip = r1 + r2 > 1.0
        r1, r2 = np.where(flip, 1.0 - r1, r1), np.where(flip, 1.0 - r2, r2)
        b = np.column_stack([1.0 - r1 - r2, r1, r2])
        x, err = _phong(V[F[t]], N[F[t]], b)
        X.append(x)
        S.append(err)
        U.append(np.einsum("nk,nkd->nd", b, uv[F[t]]))
        B.append(np.zeros(len(t), bool))
    return np.vstack(U), np.vstack(X), np.concatenate(B), np.concatenate(S)


def _alone_span(p, tol, rate=None, reach=None):
    """The knot span a panel's own vertices need (`_fit` on its own chart,
    `extra["uv"]`, with the mesh between them and its edge held within
    `reach`, default the gate's limit at `tol`; solves timed into `rate`),
    its mean edge length, and the fit itself with its info: (span, edge,
    _Fit, info)."""
    from .resurface import shape_limit
    reach = shape_limit() * tol if reach is None else reach
    edge = float(np.mean(np.linalg.norm(p.V[p.F[:, 1]] - p.V[p.F[:, 0]], axis=1)))
    uv = p.extra["uv"]
    ext = np.ptp(uv, axis=0)
    span0 = float(min(ext.max() / 4.0, max(ext.min() / 2.0, 4 * edge)))
    k = ~p.extra.get("made", np.zeros(len(uv), bool))
    cap = np.where(_rim(p.F, len(p.V))[k], reach, np.inf)
    f, info = _fit(uv[k], p.V[k], np.ones(int(k.sum()), bool), tol, (uv.min(0) - span0, uv.max(0) + span0), span0, edge,
                   rate=rate, cap=cap, mesh=(p.V, p.F, uv, k, reach))
    info.pop("lam", None)
    return float(info["span"]), edge, f, info


def _carry(panels, B, members, tol, span, span_min, rate=None, until=None, rms=None):
    """One surface for several panels, if it carries them: their merged mesh
    (`_merge`) charted as one (no triangle of theirs lost, turned over, or
    laid over another's place: `_overlapped`) and fitted within `tol` by
    one B-spline at `span` (finer to `span_min` if needed; to `rms`,
    default `tol`, which also stitches seams). A fit the time left
    (`until`, by `rate`) does not afford at `span` is not started. Returns
    (group dict, None), or (None, why), its members' edges held within the
    gate's limit at `tol` (`_fit`'s `cap`): ("chart", [the members the chart
    lost, turned or overlapped a triangle of]: all if it failed), ("time", the poles the fit would have), or {member:
    RMS of its own vertices} when the fit missed."""
    from .resurface import shape_limit
    V, F, off, nown, alias = _merge(panels, B, members, eps=tol)
    try:
        uv, placed = _patch_chart(V, F, nown)
        for r, m in alias.items():          # a seam's vertex made one with its twin: its chart point too
            uv[r], placed[r] = uv[m], placed[m]
    except (RuntimeError, ValueError):         # igl::lscm on a mesh it cannot chart
        return None, ("chart", list(members))
    own = F[:nown]
    bad = ~np.isfinite(uv[own]).all((1, 2)) | _folded(np.nan_to_num(uv), own, V) | _overlapped(uv, own)
    if bad.any():
        first = np.r_[0, np.cumsum([len(panels[m].F) for m in members])]
        return None, ("chart", [m for n, m in enumerate(members) if bad[first[n]:first[n + 1]].any()])
    box = (uv.min(0) - span, uv.max(0) + span)
    P = int(np.prod(_poles(box, span)))
    if not _affords(rate, until, P, 2 + FAIR_STEPS):
        return None, ("time", P)
    k = ~placed                                # a vertex `_unfold` placed is no evidence of the surface
    rms = tol if rms is None else rms
    reach = shape_limit() * tol
    cap = np.where(_rim(own, len(V))[k], reach, np.inf)
    f, info = _fit(uv[k], V[k], np.ones(int(k.sum()), bool), rms, box, span, span_min, rate=rate, until=until, cap=cap,
                   mesh=(V, own, uv, k, reach))
    if info["rms"] > rms:
        miss = {}
        for n, m in enumerate(members):
            r = np.arange(off[n], off[n + 1])
            r = r[k[r]]
            miss[m] = float(np.sqrt(((f.eval(f.t(uv[r])) - V[r]) ** 2).sum(1).mean())) if len(r) else 0.0
        return None, miss
    info.pop("lam", None)
    return dict(members=list(members), fit=f, info=info,
                chart={m: uv[off[n]:off[n + 1]] for n, m in enumerate(members)}), None


def _components_of(n, pairs, members=None):
    """Connected sets of `members` (default: all n) joined by `pairs`, each sorted."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    members = list(range(n)) if members is None else sorted(int(m) for m in members)
    inside = set(members)
    pairs = [(i, j) for i, j in pairs if i in inside and j in inside]
    a = np.array([i for i, _ in pairs] + [0], np.int64)
    b = np.array([j for _, j in pairs] + [0], np.int64)
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    out = {}
    for m in members:
        out.setdefault(int(lab[m]), []).append(m)
    return list(out.values())


def _carries(panels, B, i, j, w):
    """How closely one smooth surface could carry both panels across the
    shut line from panel i to panel j, judged where the line is, without a
    solve: at each of the line's centreline points, the quadric height
    field (over the plane of the points) through both panels' vertices
    within half the gap plus two of their edge lengths (two rings: the
    neighbourhood `subd.noise` reads the scatter in), and its RMS miss;
    the median along the line, mm. A crease, a step or a lens set into
    trim misses by its own size; noise by about its RMS (the scatter the
    tolerance is twice). NaN where the line has no point with three
    vertices of each panel near it."""
    from scipy.spatial import cKDTree
    P, Q = panels[i], panels[j]
    edge = max(float(np.mean(np.linalg.norm(X.V[X.F[:, 1]] - X.V[X.F[:, 0]], axis=1))) for X in (P, Q))
    r = 0.5 * w + 2.0 * edge
    tP, tQ = cKDTree(P.V), cKDTree(Q.V)
    miss = []
    for L in B[i]:
        sel = L["q"] == j
        for c in 0.5 * (L["x"][sel] + L["foot"][sel]):
            a, b = tP.query_ball_point(c, r), tQ.query_ball_point(c, r)
            if len(a) < 3 or len(b) < 3:
                continue
            X = np.vstack([P.V[a], Q.V[b]])
            X = X - X.mean(0)
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            x, y, z = X @ Vt[0], X @ Vt[1], X @ Vt[2]
            A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
            res = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
            miss.append(float(np.sqrt((res ** 2).mean())))
    return float(np.median(miss)) if miss else float("nan")


def _by_span(members, joined, spans, area, why=None):
    """Panels joined by shut lines (`joined`) put in groups whose one knot
    span costs about what their panels need: one surface over a set takes
    the finest of its panels' own spans (`spans`), so it has area / span^2
    poles where its panels alone need the sum of theirs (each one's area
    over its own span^2); while that is more than one refinement step's
    worth over (REFINE^2), the finest panel leaves the set. A trim bit
    much finer than the body it sits in costs the body most of its poles
    and leaves; a body panel a little finer than the rest is most of what
    they need and stays. The sets left, and the panels that left, are
    grouped again the same way, each among themselves. `why` (a dict) gets
    "finer" for each panel that left a set. Returns [[member]]."""
    out = []
    for comp in _components_of(len(spans), joined, members):
        keep = sorted(comp, key=lambda m: (spans[m], area[m]))
        fine = []
        while len(keep) > 1 and area[keep].sum() / spans[keep[0]] ** 2 > REFINE ** 2 * (area[keep] / spans[keep] ** 2).sum():
            fine.append(keep.pop(0))
        if not fine:
            out.append(sorted(comp))
            continue
        if why is not None:
            why.update({m: "finer" for m in fine})
        out += _by_span(keep, joined, spans, area, why) + _by_span(fine, joined, spans, area, why)
    return out


def theme(panels, B, widths, tol, progress=None, spans=None, clock=None, rate=None, rms=None):
    """The theme surfaces: panels joined by shut lines grouped onto one
    B-spline each, so a shut line inside a group is continuous by
    construction (both panels are trimmed from the same surface).

    Groups are judged before any is solved. Each shut line is judged
    where it is (`_carries`): a line no smooth surface carries across
    within the tolerance `tol`, from both panels' vertices beside it,
    does not join its panels (a crease, a step, a lens set into trim).
    The joined sets are split by knot span (`_by_span`):
    a panel much finer than its set's body leaves it. Each group is then
    fitted once (`_carry`) at the finest of its panels' own spans, refined
    by at most one `REFINE` step. With a deadline (`clock`), the theme
    surfaces get 1 / (1 + AFTER_FIT) of the time left, each group its share
    of that by area, and a group whose fit `rate` (the run's timed solves,
    `_Rate`) says would not end within its share is split before it is
    solved: its finest panel leaves. A group whose chart fails leaves its
    panels each on its own; one the fit misses loses the panels it misses
    and the rest are tried again, within the first one's share. A panel on
    its own keeps its own fit (`_alone_span`), and with neighbours is
    fitted again with their vertices within two of its spans of each line
    (a cubic's reach), charted with it across the bridged gaps (`_patch`),
    so its surface carries on into theirs, when its share affords it.

    Every fit aims at an RMS of `rms` (default `tol`): the input's noise
    when the tolerance was set by it (discrepancy principle: through the
    middle of the scatter). `spans`: each panel's `_alone_span` (computed
    if not given). Returns
    ([group dict], {panel: group index}); each group's info says, for a
    panel on its own, why ("alone": "finer", "crease", "chart", "missed",
    "time", or "none" for a panel with no shut line) and `judged`: {"a |
    b": each of its lines' `_carries` miss, mm}."""
    from .resurface import shape_limit
    n = len(panels)
    rms = tol if rms is None else float(rms)
    rate = rate if rate is not None else _Rate()
    alone = spans or [_alone_span(p, rms, rate, reach=shape_limit() * tol) for p in panels]
    spans = np.array([a[0] for a in alone], float)
    edge = [a[1] for a in alone]
    own = [a[2] for a in alone]
    area = np.array([p.area for p in panels], float)
    charts = [p.extra["uv"] for p in panels]
    clock = clock or _Clock()
    end = time.time() + clock.left() / (1.0 + AFTER_FIT)
    turn = {}
    for (i, j), w in sorted(widths.items()):
        clock.check("the theme surfaces")
        t = _carries(panels, B, i, j, w)
        turn[(i, j)] = t if np.isfinite(t) else _carries(panels, B, j, i, w)
    joined = [k for k, t in turn.items() if t <= tol]
    why = {m: "crease" for k in turn for m in k}
    for k in joined:
        why.pop(k[0], None), why.pop(k[1], None)
    todo = [(g, None) for g in _by_span(range(n), joined, spans, area, why)]
    for g, _ in todo:               # a panel its set's spans left on its own
        if len(g) == 1 and g[0] not in why and any(g[0] in k for k in joined):
            why[g[0]] = "span"
    groups = []

    def on_its_own(m):
        info = dict(alone[m][3])
        return dict(members=[m], fit=own[m], info=info, chart={m: charts[m]}, span=float(spans[m]),
                    smin=0.5 * edge[m])

    def share(members, rest):
        left = end - time.time()
        return None if not np.isfinite(left) else \
            time.time() + left * area[members].sum() / max(area[members].sum() + sum(area[g].sum() for g in rest), 1e-300)

    while todo:
        todo.sort(key=lambda x: -area[x[0]].sum())
        members, until = todo.pop(0)
        clock.check("the theme surfaces")
        if len(members) == 1:
            groups.append(on_its_own(members[0]))
            continue
        until = until if until is not None else share(members, [g for g, _ in todo])
        if until is not None and time.time() >= until:      # its share is spent: its panels keep their own fits
            why.update({m: "time" for m in members})
            todo += [([m], None) for m in members]
            continue
        span = float(spans[members].min())
        g, miss = _carry(panels, B, members, tol, span, span / REFINE, rate=rate, until=until, rms=rms)
        if g is not None:
            groups.append(dict(g, span=span, smin=span / REFINE))
            continue
        if isinstance(miss, tuple) and miss[0] == "chart":
            drop, reason = miss[1] or list(members), "chart"
        elif isinstance(miss, tuple):       # over its share: its finest panels leave until, by this chart's
            rest = sorted(members, key=lambda m: (spans[m], area[m]))      # poles per area and span, it fits
            drop = []
            while len(rest) > 1:
                drop.append(rest.pop(0))
                P = miss[1] * area[rest].sum() / area[members].sum() * (span / spans[rest].min()) ** 2
                if _affords(rate, until, P, 2 + FAIR_STEPS):
                    break
            drop += rest if len(rest) == 1 else []
            reason = "time"
        else:
            drop = [m for m in members if miss[m] > rms] or [max(members, key=lambda m: miss[m])]
            reason = "missed"
        why.update({m: reason for m in drop})
        rest = [m for m in members if m not in drop]
        todo += [([m], None) for m in drop] + [(c, until) for c in _by_span(rest, joined, spans, area, why)]
    of = {m: k for k, g in enumerate(groups) for m in g["members"]}
    # between groups: refit a panel on its own with its neighbours' vertices across the gaps
    band = [k for k, g in enumerate(groups) if len(g["members"]) == 1]
    for k, g in enumerate(groups):
        g["neighbours"] = sorted({of[int(j)] for m in g["members"] for L in B[m] for j in L["q"][L["q"] >= 0]} - {k})
        if len(g["members"]) == 1:
            g["info"]["alone"] = why.get(g["members"][0], "none")
    band = [k for k in band if groups[k]["neighbours"]]
    for b, k in enumerate(band):
        clock.check("the theme surfaces")
        g = groups[k]
        i = g["members"][0]
        span, smin = g["span"], g["smin"]
        until = share([i], [groups[x]["members"] for x in band[b + 1:]])
        Vp, Fp, ids, rows = _patch(panels, B, i, 2.0 * span)
        if not ids:                     # its neighbours are across seams only: a crease is not carried across
            continue
        try:
            uvp, placed = _patch_chart(Vp, Fp, len(panels[i].F))
        except (RuntimeError, ValueError):
            continue
        m = len(panels[i].V)
        if not np.isfinite(uvp[:m]).all() or _turned(uvp, panels[i].F, panels[i].V):
            continue
        Y, Yuv = [], []
        for j in sorted(ids):
            ok = np.isfinite(uvp[rows[j]]).all(1) & ~placed[rows[j]]
            Y.append(panels[j].V[ids[j][ok]])
            Yuv.append(uvp[rows[j]][ok])
        Y, Yuv = np.vstack(Y), np.vstack(Yuv)
        r = _band_fit(panels[i], uvp[:m], Yuv, Y, rms, span, smin, keep=~placed[:m], rate=rate, until=until,
                      reach=shape_limit() * tol)
        if r is None or (r[1].get("short") and r[1]["rms"] > rms):     # cut short missing: its own fit stays
            g["info"]["noBand"] = "time"
            continue
        f, info = r
        info.pop("lam", None)
        g.update(fit=f, info=dict(info, band=len(Y), alone=g["info"]["alone"]), chart={i: uvp[:m]})
    for k, g in enumerate(groups):
        g["info"].update(rms=round(float(g["info"]["rms"]), 4), aloneSpans=[round(spans[m], 3) for m in g["members"]])
        if progress:
            progress(f"theme surface {k}: {', '.join(panels[m].name for m in g['members'])}: "
                     f"{g['info']['poles']} poles, RMS {g['info']['rms']} mm"
                     + (f" (alone: {g['info']['alone']})" if "alone" in g["info"] else ""))
    for g in groups:
        g["info"]["judged"] = {f"{panels[i].name} | {panels[j].name}": round(t, 4) for (i, j), t in turn.items()
                               if i in g["members"] or j in g["members"]}
    return groups, of


# ---- trimming -----------------------------------------------------------------------

def _resample_closed(P, n):
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    tot = s[-1]
    q = np.linspace(0.0, tot, n, endpoint=False)
    Pc = np.vstack([P, P[:1]])
    return np.column_stack([np.interp(q, s, Pc[:, k]) for k in range(P.shape[1])])


LOOP_MIN = 48           # the fewest points a trim loop is drawn through (the old floor; a periodic cubic through 48 on a
                        # circle holds it to 8e-7 of its radius)


def _chart_map(V, F, uv):
    """Per vertex, the chart's linear map from steps in 3D to steps in the
    chart (n, 2, 3): over its triangles, area-weighted, W (E'E)^-1 E' (E
    the triangle's edges in 3D, W in the chart; a step along the normal
    maps to none), and the largest stretch the chart shows round it (n,):
    its edges' chart over 3D lengths, the most a step there can grow (a
    triangle with next to no area has a map that does not bound it).
    Carries a point just off the mesh, a shut line's centreline half a gap
    past the edge, to its own place in the chart: past the edge, not on
    it."""
    F = np.asarray(F, np.int64)
    uv = np.nan_to_num(np.asarray(uv, float))
    E = np.stack([V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]], -1)             # (m, 3, 2)
    W = np.stack([uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]], -1)         # (m, 2, 2)
    G = np.einsum("mki,mkj->mij", E, E)
    det = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] ** 2
    ok = det > 1e-24 * np.einsum("mii->m", G) ** 2
    Gi = np.stack([np.stack([G[:, 1, 1], -G[:, 0, 1]], -1), np.stack([-G[:, 1, 0], G[:, 0, 0]], -1)], -2)
    Gi /= np.where(ok, det, 1.0)[:, None, None]
    a = np.where(ok, 0.5 * np.sqrt(np.maximum(det, 0.0)), 0.0)
    J = np.einsum("mij,mjk,mlk->mil", W, Gi, E) * a[:, None, None]
    out, w = np.zeros((len(V), 2, 3)), np.zeros(len(V))
    s = np.zeros(len(V))
    for k in range(3):
        np.add.at(out, F[:, k], J)
        np.add.at(w, F[:, k], a)
        i, j = F[:, k], F[:, (k + 1) % 3]
        L3 = np.linalg.norm(V[j] - V[i], axis=1)
        r = np.where(L3 > 0, np.linalg.norm(uv[j] - uv[i], axis=1) / np.maximum(L3, 1e-300), 0.0)
        np.maximum.at(s, i, r)
        np.maximum.at(s, j, r)
    return out / np.maximum(w, 1e-300)[:, None, None], s


def _loop_points(L, chart, step, M=None):
    """One boundary loop as points on its shut line: the gap's centreline
    where a neighbour is across, the panel's own edge where none is, drawn
    every `step` mm along it. (points (K, 3), places in `chart` (K, 2),
    slack (K,): how far each lies off the panel's own edge, half the gap,
    the edge's own places (K, 2) and points (K, 3)). With the chart's map
    `M` (`_chart_map`) a centreline point's place is its own, half a gap
    past the edge's (no further than the chart stretches there); without
    it, the edge's."""
    V = L["x"]
    x = V.copy()
    g = L["q"] >= 0
    x[g] = 0.5 * (L["x"][g] + L["foot"][g])
    slack = np.linalg.norm(x - V, axis=1)
    edge = chart[L["v"]]
    place = edge
    if M is not None:
        off = np.einsum("kij,kj->ki", M[0][L["v"]], x - V)
        n = np.linalg.norm(off, axis=1)
        cap = M[1][L["v"]] * slack
        place = edge + off * np.where(n > cap, cap / np.maximum(n, 1e-300), 1.0)[:, None]
    n = max(LOOP_MIN, int(np.ceil(float(np.linalg.norm(np.roll(x, -1, 0) - x, axis=1).sum()) / step)))
    rs = _resample_closed(np.column_stack([x, place, slack, edge, V]), n)
    return rs[:, :3], rs[:, 3:5], rs[:, 5], rs[:, 6:8], rs[:, 8:11]


def trim_loops(p, loops, fit, chart, step):
    """Each boundary loop as points on the shut line (`_loop_points`), drawn
    every `step` mm along it (the run's gap width: a shut line's centreline
    is not known closer than its gap) and each projected onto the panel's
    surface from its own place in the chart and from its edge's, the
    closer kept (from the edge's alone, as before the own place, it is no
    farther than the edge's own miss and the half gap). A mesh's own
    boundary can step 200 mm at a time; a trim curve through those points
    alone cut across a wrapped piece's surface 116 mm off its loop, and
    OpenCascade's 3D curve over so long a span left its own surface by 32
    mm. Where the projected loop crosses itself in the surface's parameters
    (two parts of it nearer than the gap, each pulled across), the loop is
    drawn at its places in the chart instead, past the edge or else at it
    (a chart that neither turns nor overlaps a triangle has an edge that
    does not cross); the trim checks (`trim_problem`) still judge it.
    [(points (K, 3), t (K, 2), slack (K,), chart (K, 2), the edge's t (K,
    2), the edge's points (K, 3))]."""
    M = _chart_map(p.V, p.F, chart)
    out = []
    for L in loops:
        xs, uv, sl, edge, ex = _loop_points(L, chart, step, M)
        te = np.clip(fit.t(edge), 0.0, 1.0)
        t = fit.project(xs, fit.t(uv))
        t2 = fit.project(xs, te)
        nearer = np.linalg.norm(fit.eval(t2) - xs, axis=1) < np.linalg.norm(fit.eval(t) - xs, axis=1)
        t = np.where(nearer[:, None], t2, t)
        for alt in (uv, edge):
            if not _crosses(t):
                break
            t = np.clip(fit.t(alt), 0.0, 1.0)
        out.append((xs, t, sl, uv, te, ex))
    return out


def _held(p, loops, tol, span, edge, step, rate=None, reach=None):
    """A panel's own surface refitted to hold its trim loops, for a panel
    whose trimmed face failed `trim_problem`: its own vertices, the mesh
    between them (`_fit`'s `mesh`) and its loops' points (`_loop_points`,
    each at its own place in the chart,
    half a gap past the edge's: at the edge's, the vertex there and the
    centreline asked for two places at one parameter, and where the half
    gap was over a knot span the centreline lay past the domain), each
    held there within the reach check's allowance (`_fit`'s `cap`: half
    the gap and `reach`, the gate's limit, default at `tol`: the run's
    tolerance, which `_loop_miss` judges by; an RMS over the vertices
    alone let the loop drift), its own edge within `reach`, the
    loops weighted to count as much as all its vertices together (the rim
    and the area have an equal say), from its own knot span. (_Fit, chart,
    info)."""
    from .resurface import shape_limit
    reach = shape_limit() * tol if reach is None else reach
    uv = p.extra["uv"]
    k = ~p.extra.get("made", np.zeros(len(uv), bool))
    M = _chart_map(p.V, p.F, uv)
    pts = [_loop_points(L, uv, step, M) for L in loops]
    Xl, Ul = np.vstack([q[0] for q in pts]), np.vstack([q[1] for q in pts])
    Sl = np.concatenate([q[2] for q in pts])
    nk, nl = int(k.sum()), len(Xl)
    U, X = np.vstack([uv[k], Ul]), np.vstack([p.V[k], Xl])
    cap = np.r_[np.where(_rim(p.F, len(p.V))[k], reach, np.inf), Sl + reach]
    f, info = _fit(U, X, np.r_[np.ones(nk, bool), np.zeros(nl, bool)], tol, (U.min(0) - span, U.max(0) + span), span,
                   edge, rate=rate, weight=np.r_[np.ones(nk), np.full(nl, nk / nl)], cap=cap,
                   mesh=(p.V, p.F, uv, k, reach))
    info.pop("lam", None)
    return f, uv, info


def _crosses(P):
    """Whether a closed polyline (n, 2) crosses or touches itself: its
    segments (zero-length steps dropped) bucketed on a grid four median
    segments wide, each pair sharing a cell (not neighbours along the loop)
    tested; a segment over eight cells long against every other."""
    P = np.asarray(P, float)
    P = P[np.linalg.norm(np.roll(P, -1, 0) - P, axis=1) > 1e-12]
    n = len(P)
    if n < 4:
        return False
    A, B = P, np.roll(P, -1, 0)

    def cross(a, b, c, d):          # segments a-b against c-d (arrays) crossing or touching, not lying along each other
        o = lambda p, q, r: (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])  # noqa: E731
        o1, o2, o3, o4 = o(a, b, c), o(a, b, d), o(c, d, a), o(c, d, b)
        return (o1 * o2 <= 0) & (o3 * o4 <= 0) & ~((o1 == 0) & (o2 == 0))

    h = max(4.0 * float(np.median(np.linalg.norm(B - A, axis=1))), 1e-15)
    i0, i1 = np.floor(np.minimum(A, B) / h).astype(np.int64), np.floor(np.maximum(A, B) / h).astype(np.int64)
    far = lambda k, m: np.minimum(np.abs(k - m), n - np.abs(k - m)) > 1  # noqa: E731
    cells = {}
    for k in range(n):
        if (i1[k] - i0[k]).max() > 8:
            m = np.arange(n)[far(k, np.arange(n))]
            if cross(A[k], B[k], A[m], B[m]).any():
                return True
            continue
        for a in range(i0[k, 0], i1[k, 0] + 1):
            for b in range(i0[k, 1], i1[k, 1] + 1):
                cells.setdefault((a, b), []).append(k)
    for ks in cells.values():
        if len(ks) < 2:
            continue
        k = np.array(ks)
        p, q = np.triu_indices(len(k), 1)
        p, q = k[p], k[q]
        keep = far(p, q)
        if cross(A[p[keep]], B[p[keep]], A[q[keep]], B[q[keep]]).any():
            return True
    return False


def _loop_problem(loops):
    """Why a panel's trim loops are no trim of its surface, before a face is
    built from them, or None: a loop whose points' closest points run to the
    surface's domain edge (the surface does not reach it there: clamping it
    to the edge only hides that), or one that crosses itself in the
    surface's parameters (a point projected onto another part of it)."""
    for L in loops:
        t = np.asarray(L[1], float)
        edge = int(((t <= 0.0) | (t >= 1.0)).any(1).sum())
        if edge:
            return f"a trim loop runs to its surface's domain edge at {edge} of its {len(t)} points"
        if _crosses(t):
            return "a trim loop crosses itself in its surface's parameters"
    return None


def _extra_surface(face, fit, p, loops, tol, grid=32):
    """Why a trimmed face carries surface its panel does not (the shape
    gate's other side: it measures the source to the result, so a face
    trimmed to more than its loop passes it), or None:

    - its area (BRepGProp, to 1e-3) is off the panel's own plus the band
      its trim adds (each loop's length x its slack, the half gap) by more
      than that band's give (the loops' length x the shape gate's limit x
      tol);
    - its points (a grid over its loops' parameter box and one over the
      whole domain, those on the face) lie off the panel's source by more
      than the half gap plus the gate's limit, on more than the gate's
      share.

    The why says what the face is: its area against the panel's, its
    wires, and how much of the domain it covers."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer

    from .classa import _inside
    from .resurface import SHAPE_SHARE, _nearest, shape_limit
    k = shape_limit() * tol
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g, 1e-3)    # relative: 1e-10 off 1e-6's on the eval car, at half
    area = float(g.Mass())                          # the time; without it the integral is up to 20% off
    length = sum(float(np.linalg.norm(np.roll(L[0], -1, 0) - L[0], axis=1).sum()) for L in loops)
    band = sum(float((np.linalg.norm(np.roll(L[0], -1, 0) - L[0], axis=1) * np.asarray(L[2], float)).sum()) for L in loops)
    want, give = p.area + band, length * k
    T = np.vstack([np.asarray(L[1], float) for L in loops])
    lo, hi = T.min(0), T.max(0)
    s = np.linspace(0.0, 1.0, grid)
    G = np.vstack([np.column_stack([a.ravel(), b.ravel()]) for a, b in
                   (np.meshgrid(lo[0] + s * (hi[0] - lo[0]), lo[1] + s * (hi[1] - lo[1])), np.meshgrid(s, s))])
    on = _inside(face, G)
    wires, ex = 0, TopExp_Explorer(face, TopAbs_WIRE)
    while ex.More():
        wires, _ = wires + 1, ex.Next()
    what = (f"(face {area / 1e6:.4g} m2 for a {p.area / 1e6:.4g} m2 panel, {wires} wire(s) for {len(loops)} loop(s), "
            f"on {on[grid * grid:].mean():.0%} of its surface's domain)")
    if abs(area - want) > give:
        return f"the trimmed face's area is {area / max(want, 1e-300):.3g} x its panel's with the gap's band {what}"
    if on.any():
        d = _nearest(p.mesh(), fit.eval(G[on]))[1]
        slack = max(float(np.max(L[2])) for L in loops)
        q = float(np.percentile(d, 100.0 * (1.0 - SHAPE_SHARE)))
        if q > slack + k:
            return f"the trimmed face runs {q:.1f} mm off its panel's source (the half gap and the gate allow {slack + k:.1f}) {what}"
    return None


def _occ_failure(e):
    """Whether an exception is OpenCascade failing on the data (Standard_Failure and the rest of OCP's), not a bug."""
    return type(e).__module__.startswith("OCP") or isinstance(e, (RuntimeError, ValueError, np.linalg.LinAlgError))


def _trimmed(fit, loops, tol, p=None):
    """The panel's trimmed face, whether it is valid, and why it should not
    be meshed (None if it may): its loops checked first (`_loop_problem`),
    then built (`trim_face`) and checked (`trim_problem`, and with the
    panel `p`, `_extra_surface`). OpenCascade
    failing to build or fix it (a real car's carbon piece raised
    Geom_TrimmedCurve's "parameters out of range" in ShapeFix_Face) is a
    why, never the run's end. (face or None, valid, why)."""
    why = _loop_problem(loops)
    if why:
        return None, False, why
    try:
        face, valid = trim_face(fit, loops)
        why = trim_problem(face, loops, tol)
        if not why and p is not None:
            why = _extra_surface(face, fit, p, loops, tol)
        return face, valid, why
    except Exception as e:      # noqa: BLE001
        if not _occ_failure(e):
            raise
        return None, False, f"OpenCascade failed trimming it: {type(e).__name__}: {e}"


def trim_face(fit, loops):
    """The panel's open face: its surface trimmed by the loops (the
    longest outer, the rest holes), each a periodic cubic through the
    loop's parameters. Returns (TopoDS_Face, valid)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Face

    from .surfacing import _edge_on

    wires = []
    for L in loops:
        tt = np.asarray(L[1], float)
        tt = tt[np.linalg.norm(np.roll(tt, -1, 0) - tt, axis=1) > 1e-12]    # no zero-length step: a pcurve stops dead there
        if len(tt) < LOOP_MIN:
            tt = _resample_closed(tt, LOOP_MIN)
        area = 0.5 * float(np.sum(tt[:, 0] * np.roll(tt[:, 1], -1) - np.roll(tt[:, 0], -1) * tt[:, 1]))
        wires.append((abs(area), area, tt))
    wires.sort(key=lambda w: -w[0])
    mf = None
    for k, (_, area, tt) in enumerate(wires):
        if (k == 0) != (area > 0):
            tt = tt[::-1]
        e = _edge_on(fit.S.geom, tt, True)
        w = BRepBuilderAPI_MakeWire(e).Wire()
        if mf is None:
            mf = BRepBuilderAPI_MakeFace(fit.S.geom, w, True)
        else:
            mf.Add(w)
    face = mf.Face()
    if BRepCheck_Analyzer(face).IsValid():      # ShapeFix only where needed: it can turn a wire round, drop
        return face, True                       # one or add the surface's natural bounds (`_extra_surface`)
    fx = ShapeFix_Face(face)
    fx.Perform()
    face = fx.Face()
    return face, bool(BRepCheck_Analyzer(face).IsValid())


# ---- grading ---------------------------------------------------------------------------

def _derivs(fit, t):
    from .classa import _BSplineFace
    return _BSplineFace(fit.S.geom).derivs(np.clip(t, 0.0, 1.0))


def shut_line_metrics(pts, tP, tQ, fitP, fitQ, size):
    """Across one shut line, at its centreline points: G0 (mm, the two
    surfaces apart), G1 (deg), the stripe's offset (deg of reflected
    direction and in stripes) and kink (deg, worst light), and the stripes
    gained or lost (classa's measures of a shared edge, taken across the
    gap). Arrays, one per point."""
    from .classa import STRIPE_PITCH, _dot, local, stripe_kink
    DA, DB = _derivs(fitP, tP), _derivs(fitQ, tQ)
    nA = _unit(np.cross(DA[(1, 0)], DA[(0, 1)]))
    nB = _unit(np.cross(DB[(1, 0)], DB[(0, 1)]))
    nB = np.where((_dot(nA, nB) < 0)[:, None], -nB, nB)
    T = _unit(np.gradient(pts, axis=0)) if len(pts) > 1 else np.tile([1.0, 0, 0], (len(pts), 1))
    a, b = local(DA, nA, T), local(DB, nB, T)
    g0 = np.linalg.norm(DA[(0, 0)] - DB[(0, 0)], axis=1)
    g1 = np.degrees(np.arctan2(np.linalg.norm(np.cross(nA, nB), axis=1), np.abs(_dot(nA, nB))))
    WA = np.stack([a["TT"], a["Td"], a["dd"]], -1)
    WB = np.stack([b["TT"], b["Td"], b["dd"]], -1)
    kink = stripe_kink(WA, WB, STRIPE_PITCH / size)
    jump = np.abs(a["dd"] - b["dd"]) * size / STRIPE_PITCH
    return dict(G0=g0, G1=g1, offset=2.0 * g1, stripes=np.radians(2.0 * g1) / STRIPE_PITCH, kink=kink, jump=jump,
                points=DA[(0, 0)], normal=nA)


def _params(fit, chart, V, X):
    """Parameters on a surface of points X near a panel: from the nearest
    vertex's place in the panel's chart, then the closest point."""
    from scipy.spatial import cKDTree
    _, k = cKDTree(V).query(X)
    return fit.project(X, fit.t(chart[k]))


def _loop_miss(S, loops, tol):
    """How far a surface misses its trim loops, or None if it reaches them:
    at the loops' parameters (its points there, `S`, stacked) it lies off
    the loops' points by more than their slack (half the gap) plus what the
    shape gate lets a source point lie off its surface
    (`resurface.shape_limit` x tol) on more than the gate's share of them.
    The rim is a sliver of a panel's area, so the area's gate does not see a
    surface that flares off there. Returns (mm at that share, limit)."""
    from .resurface import SHAPE_SHARE, shape_limit
    X = np.vstack([L[0] for L in loops])
    slack = np.concatenate([np.asarray(L[2], float) for L in loops])
    d = np.linalg.norm(S - X, axis=1) - slack
    p, lim = float(np.percentile(d, 100.0 * (1.0 - SHAPE_SHARE))), shape_limit() * tol
    return (p, lim) if p > lim else None


def trim_problem(face, loops, tol):
    """Why a trimmed face's edges should not be meshed, or None:

    - each edge's pcurve stays in its surface's domain;
    - each edge's 3D curve follows its loop: no sample of it farther from
      the surface's points at the loops' parameters than the loops' longest
      step plus `tol` (a point between two neighbours is never farther from
      both). A curve that runs off is what BRepMesh's tangential deflection
      subdivides without end (a real car's run sat in
      GCPnts_TangentialDeflection for 2 h 20 min). The why says where (the
      worst sample's parameters) and which part left: the 3D curve its own
      surface (OpenCascade's approximation of it), or the pcurve the loops'
      parameters;
    - the surface reaches its loops (`_loop_miss`); the why also says how
      far the panel's own edge lies off it at the edge's own parameters
      (a surface that misses its rim, or a loop off the panel)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from scipy.spatial import cKDTree

    surf = BRep_Tool.Surface_s(face)
    on = lambda Q: np.array([[q.X(), q.Y(), q.Z()] for q in (surf.Value(float(u), float(v)) for u, v in Q)])  # noqa: E731
    T = np.vstack([np.clip(np.asarray(L[1], float), 0.0, 1.0) for L in loops])
    S = on(T)
    step = max(float(np.linalg.norm(np.roll(s, -1, 0) - s, axis=1).max())
               for s in np.split(S, np.cumsum([len(L[1]) for L in loops])[:-1]))
    tree, tree_t = cKDTree(S), cKDTree(T)
    n = max(257, 2 * len(T))
    ex = TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge(ex.Current())
        ex.Next()
        c2 = BRepAdaptor_Curve2d(e, face)
        us = np.linspace(c2.FirstParameter(), c2.LastParameter(), n)
        Q = np.array([[q.X(), q.Y()] for q in (c2.Value(u) for u in us)])
        if not np.isfinite(Q).all() or Q.min() < -1e-6 or Q.max() > 1.0 + 1e-6:
            return "a trim edge leaves its surface's domain"
        c = BRepAdaptor_Curve(e)
        P = np.array([[q.X(), q.Y(), q.Z()] for q in (c.Value(u) for u in np.linspace(c.FirstParameter(), c.LastParameter(), n))])
        if not np.isfinite(P).all():
            return "a trim edge is not finite"
        d = tree.query(P)[0]
        k = int(np.argmax(d))
        if d[k] > step + tol:
            own = float(np.linalg.norm(P - on(Q), axis=1).max())
            return (f"a trim edge runs {d[k]:.1f} mm off its loop (longest step {step:.1f} mm) at ({Q[k, 0]:.3f}, "
                    f"{Q[k, 1]:.3f}): its 3D curve {own:.2f} mm off its surface, its pcurve "
                    f"{float(tree_t.query(Q)[0].max()):.3g} off the loop's parameters")
    miss = _loop_miss(S, loops, tol)
    if miss:
        rim = ""
        if all(len(L) >= 6 for L in loops):      # the panel's own edge at its own parameters: the surface or the loop?
            te = np.vstack([np.asarray(L[4], float) for L in loops])
            d = np.linalg.norm(on(te) - np.vstack([L[5] for L in loops]), axis=1)
            rim = (f"; the panel's own edge lies {float(np.percentile(d, 99)):.1f} mm off it at the edge's own "
                   f"parameters (max {float(d.max()):.1f})")
        return (f"the surface runs {miss[0]:.1f} mm off its loop at the loop's own parameters (past the half gap, on all "
                f"but the shape gate's share; the gate allows {miss[1]:.1f} mm){rim}")
    return None


FACE_SECONDS = 60.0     # a face that takes longer to mesh than this is taken as hung (the panel car's mesh in well under one)


class _Clock:
    """The run's deadline: `check` raises TimeoutError once `seconds` have passed."""

    def __init__(self, seconds=None):
        self.end = None if not seconds else time.time() + float(seconds)
        self.seconds = seconds

    def left(self):
        return float("inf") if self.end is None else self.end - time.time()

    def check(self, where):
        if self.left() <= 0:
            raise TimeoutError(f"panels: the {self.seconds} s deadline passed in {where}")


def _mesh_worker(argv):
    """Child process of `_tessellate`: mesh the faces of a BRep compound
    whose indices are listed (comma separated), one at a time, saving each
    as <out>/<k>.npz and saying "start k" / "done k" on stdout. `stall`: a
    face index to sleep on (the test of the watchdog)."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Iterator, TopoDS_Shape

    from .subd import tessellate
    path, tol, out, todo, stall = argv[0], float(argv[1]), argv[2], {int(k) for k in argv[3].split(",")}, int(argv[4])
    shape = TopoDS_Shape()
    BRepTools.Read_s(shape, path, BRep_Builder())
    it, k = TopoDS_Iterator(shape), 0
    while it.More():
        f = it.Value()
        it.Next()
        if k in todo:
            print("start", k, flush=True)
            if k == stall:
                time.sleep(1e6)
            m, _ = tessellate(f, deflection=tol)
            np.savez(os.path.join(out, f"{k}.npz"), V=np.asarray(m.vertices), F=np.asarray(m.faces))
            print("done", k, flush=True)
        k += 1


def _watch(todo, path, tol, out, face_seconds, clock, stall, failed):
    """Mesh the faces `todo` (indices) in a child process, watched: a face
    not done within `face_seconds` (or before the deadline), or one the
    child dies on, goes into `failed` and the child is started again on the
    rest."""
    import selectors
    import subprocess
    import sys
    todo = list(todo)
    while todo:
        cmd = [sys.executable, "-c", "import sys; from loadpath.panels import _mesh_worker; _mesh_worker(sys.argv[1:])",
               path, repr(float(tol)), out, ",".join(map(str, todo)), str(stall)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        current, since = None, time.time()
        while True:
            if current is None:                     # between faces (or the child's imports): not a face's time
                wait = face_seconds - (time.time() - since)
            else:
                wait = min(face_seconds - (time.time() - since), clock.left())
            if wait <= 0 or not sel.select(timeout=wait):
                proc.kill()
                proc.wait()
                k = todo[0] if current is None else current
                failed[k] = (f"meshing it took over {face_seconds:g} s" if clock.left() > 0
                             else "the run's deadline passed while meshing it")
                todo = todo[todo.index(k) + 1:]
                break
            line = proc.stdout.readline()
            if not line:                            # the child ended
                proc.wait()
                if todo:                            # ... before it was through: it died on this face
                    k = todo[0] if current is None else current
                    failed[k] = f"meshing it stopped the mesher (exit {proc.returncode})"
                    todo = todo[todo.index(k) + 1:]
                break
            word, k = line.split()
            k = int(k)
            if word == "start":
                current, since = k, time.time()
            else:
                current, since = None, time.time()
                todo = todo[todo.index(k) + 1:]
        sel.close()
        if clock.left() <= 0:
            failed.update({k: "the run's deadline passed before it was meshed" for k in todo})
            return


def _loop_shape(loops):
    """What a face's trim loops give the mesher: each loop's points (one
    periodic cubic through them, `trim_face`), the narrowest a loop folds
    back on itself (two of its points four times farther apart along it
    than across, among each point's 64 nearest: a neck the mesher must
    fill; a convex loop's farthest is pi/2) and the nearest two loops come,
    in mm."""
    from scipy.spatial import cKDTree
    neck, near = np.inf, np.inf
    for a, L in enumerate(loops):
        X = np.asarray(L[0], float)
        seg = np.linalg.norm(np.roll(X, -1, 0) - X, axis=1)
        s, tot = np.r_[0.0, np.cumsum(seg)[:-1]], float(seg.sum())
        d, j = cKDTree(X).query(X, k=min(64, len(X)))
        arc = np.abs(s[j] - s[:, None])
        fold = np.minimum(arc, tot - arc) > 4.0 * d
        neck = min(neck, float(d[fold].min())) if fold.any() else neck
        for b in range(a + 1, len(loops)):
            near = min(near, float(cKDTree(np.asarray(loops[b][0], float)).query(X)[0].min()))
    n = [str(len(L[0])) for L in loops]
    out = "its loops " + (", ".join(n[:-1]) + " and " + n[-1] if len(n) > 1 else n[0]) + " points, one cubic each"
    out += f"; one folds back on itself to {neck:.2f} mm" if np.isfinite(neck) else "; none folds back on itself"
    return out + (f"; two come within {near:.2f} mm" if np.isfinite(near) else "")


def _mesh_why(why, info, tol, loops=None):
    """A face the mesher gave up (`why`), with what it was given: its
    surface's poles, the knots added where it bends and the finest
    interval (`_fit`'s `info`), the chord, and its loops (`_loop_shape`).
    On a 2 x 1.5 m sheet at a 0.01 mm chord the mesher's time followed the
    surface's knots (47 s on uniform knots, 103 s with 16 and 93 added),
    not its loops' points (as built, 3509 on the outline, 68 s; every 16th,
    59 s); a real car's 40 by 34 pole surface still took over 60 s."""
    knots = (f", {info['knots'][0]} and {info['knots'][1]} knots added where it bends, the finest interval "
             f"{info['finest']} mm" if info.get("knots") else "")
    surface = f"its surface: {info['poles'][0]} by {info['poles'][1]} poles{knots}; " if "poles" in info else ""
    return f"{why} ({surface}chord {tol:.4g} mm, the gate's tolerance" + (f"; {loops})" if loops else ")")


def _tessellate(faces, tol, face_seconds=FACE_SECONDS, clock=None, _stall=-1, workers=None):
    """The trimmed faces triangulated (chord `tol`, the shape gate's own
    unit), each face on its own in child processes watched by this one
    (`_watch`; faces dealt out in turn to `workers`, default the cores up
    to 8): a face not done within `face_seconds` (or the run's deadline) is
    given up. Returns (trimesh, face index of each triangle, {face index:
    why})."""
    import tempfile
    import threading

    import trimesh
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Compound

    clock = clock or _Clock()
    failed = {}
    n = max(1, min(int(workers or min(os.cpu_count() or 1, 8)), len(faces)))
    with tempfile.TemporaryDirectory() as tmp:
        c = TopoDS_Compound()
        b = BRep_Builder()
        b.MakeCompound(c)
        for f in faces:
            b.Add(c, f)
        path = os.path.join(tmp, "faces.brep")
        BRepTools.Write_s(c, path)
        threads = [threading.Thread(target=_watch, args=(range(w, len(faces), n), path, tol, tmp, face_seconds, clock,
                                                         _stall, failed)) for w in range(n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        clock.check("meshing")
        V, F, I, off = [], [], [], 0
        for k in range(len(faces)):
            f = os.path.join(tmp, f"{k}.npz")
            if k in failed or not os.path.exists(f):
                failed.setdefault(k, "the mesher left it without triangles")
                continue
            z = np.load(f)
            V.append(z["V"])
            F.append(z["F"] + off)
            I.append(np.full(len(z["F"]), k))
            off += len(z["V"])
    if not V:
        return trimesh.Trimesh(), np.zeros(0, np.int64), failed
    return trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False), np.concatenate(I), failed


# ---- the run ------------------------------------------------------------------------------

def _drop(keep, panels, faces, rows, fits, charts, B, widths, groups, of):
    """Everything per panel kept only for the panels `keep` (indices), the
    shut lines and surfaces renumbered; a line to a dropped panel is now an
    edge with no neighbour."""
    new = -np.ones(len(panels), np.int64)
    new[keep] = np.arange(len(keep))
    B2 = []
    for i in keep:
        loops = []
        for L in B[i]:
            L = dict(L)
            q = np.asarray(L["q"])
            L["q"] = np.where(q >= 0, new[np.maximum(q, 0)], -1)
            loops.append(L)
        B2.append(loops)
    widths2 = {(int(new[i]), int(new[j])): w for (i, j), w in widths.items() if new[i] >= 0 and new[j] >= 0}
    gmap, groups2 = {}, []
    for k, g in enumerate(groups):
        members = [int(new[m]) for m in g["members"] if new[m] >= 0]
        if members:
            gmap[k] = len(groups2)
            groups2.append(dict(g, members=members, chart={int(new[m]): c for m, c in g["chart"].items() if new[m] >= 0}))
    for g in groups2:
        g["neighbours"] = sorted(gmap[n] for n in g.get("neighbours", []) if n in gmap)
    of2 = {int(new[i]): gmap[of[i]] for i in keep}
    for i in keep:
        rows[i]["surface"] = of2[int(new[i])]
    pick = [faces, rows, fits, charts]
    return ([panels[i] for i in keep], *([x[i] for i in keep] for x in pick), B2, widths2, groups2, of2)


def _write_parts(pieces, path):
    import trimesh
    scene = trimesh.Scene()
    for p in pieces:
        scene.add_geometry(p.mesh(), node_name=p.name, geom_name=p.name)
    scene.export(path)
    return path


def resurface_panels(source, out=None, size=None, scale=None, up=None, tolerance=None, zebra=True, progress=None,
                     samples=30000, deadline=None, face_seconds=FACE_SECONDS):
    """`loadpath resurface --panels`: see the module docstring. Writes `out`
    (a STEP of one open shell per panel), a .json report and, with `zebra`,
    a zebra sheet of every shut line beside it, and the parts (glass,
    wheels, ...) as a mesh file `<stem>.parts.glb`. Returns the report.
    `deadline`: seconds for the whole run, checked between steps (a step
    in native code runs to its end; meshing is watched: `_tessellate`);
    past it, TimeoutError. A trimmed face whose edges run off
    (`trim_problem`) or that does not mesh within `face_seconds` makes its
    panel a part ("unmeshable", with `why`), and the run goes on."""
    import trimesh

    from . import classa, subd
    from .classa import CLASSES, CREASE_DEG, KINK_DEG
    from .resurface import _distance_gate, _nearest, shape_limit

    t0 = time.time()
    stages = {}

    def stage(name, t):
        stages[name] = round(time.time() - t, 2)
        if progress:
            progress(f"{name}: {stages[name]} s")

    clock = _Clock(deadline)
    t = time.time()
    pieces, T = read_pieces(source, size=size, scale=scale, up=up)
    stage("read", t)
    clock.check("reading")
    t = time.time()
    classify(pieces, tolerance=tolerance)
    panels = [p for p in pieces if p.kind == "panel"]
    stage("classify", t)
    clock.check("classifying")
    if not panels:
        kinds = sorted({p.kind for p in pieces})
        raise ValueError(f"panels: no open panel seen from outside among {len(pieces)} pieces ({', '.join(kinds)}); a fused "
                         "closed body has no panels to trim: resurface it without --panels")
    sk = skin(pieces)
    if not sk["pass"]:
        raise ValueError(_skin_error(sk))
    classified = list(panels)                   # the skin as classified: the whole car's gate is measured on it
    body = trimesh.util.concatenate([p.mesh() for p in panels])
    noise = subd.noise(body)
    floor = subd.pick_tolerance(noise=noise)[0]
    tol = float(tolerance) if tolerance else floor
    # what the fits aim at: the tolerance, or where the tolerance is the noise's (twice its scatter), the scatter
    # itself, so the surface runs through the middle of it (on the panel car with 0.5 mm noise added, aiming at
    # 2 x noise left the surfaces 0.74-0.82 mm RMS off the true theme, at the noise 0.11-0.19 mm)
    rms = noise if not tolerance and 2.0 * noise >= floor else tol
    t = time.time()
    spans, rate = [], _Rate()
    for p in panels:                    # no one panel stops the run: one no surface fits is passed through
        clock.check("the panels' own fits")
        try:
            spans.append(_alone_span(p, rms, rate, reach=shape_limit() * tol))
        except (RuntimeError, ValueError, np.linalg.LinAlgError, MemoryError) as e:
            demote(p, "unfitted", f"no surface fits it: {type(e).__name__}: {e}")
            spans.append(None)
    if any(x is None for x in spans):
        spans = [x for x in spans if x is not None]
        panels = [p for p in panels if p.kind == "panel"]
        depths(pieces)
        if not panels:
            raise ValueError("panels: no panel a surface fits; see the pieces' `why`")
    stage("alone fits", t)
    t = time.time()
    B, widths = shut_lines(panels, seam=tol)
    stage("shut lines", t)
    clock.check("finding the shut lines")
    t = time.time()
    groups, of = theme(panels, B, widths, tol, progress, spans=spans, clock=clock, rate=rate, rms=rms)
    fits = [groups[of[i]]["fit"] for i in range(len(panels))]
    charts = [groups[of[i]]["chart"][i] for i in range(len(panels))]
    stage("fit", t)
    t = time.time()
    # the trim loops are drawn at the car's gap (the median shut-line width; the tolerance where there is none)
    gaps = [w for w in widths.values() if w > tol]
    step = max(tol, float(np.median(gaps))) if gaps else tol
    faces, rows, bad, shapes = [], [], {}, []
    for i, p in enumerate(panels):
        clock.check("trimming")
        loops = trim_loops(p, B[i], fits[i], charts[i], step)
        face, valid, why = _trimmed(fits[i], loops, tol, p)
        held, used = None, loops
        if why or not valid:            # a surface of its own that holds the loops, before giving the panel up
            fw = groups[of[i]]["info"].get("why")       # its surface missed its caps at the finest span
            why = f"{why} (its surface: {fw})" if why and fw else why
            try:
                f, chart, info = _held(p, B[i], rms, spans[i][0], spans[i][1], step, rate, reach=shape_limit() * tol)
                loops2 = trim_loops(p, B[i], f, chart, step)
                face2, valid2, why2 = _trimmed(f, loops2, tol, p)
                why2 = f"{why2} (its surface: {info['why']})" if why2 and info.get("why") else why2
            except (RuntimeError, ValueError, np.linalg.LinAlgError, MemoryError) as e:
                f, face2, valid2, why2 = None, None, False, f"no surface holds them: {type(e).__name__}: {e}"
            if why2 or not valid2:
                if why:                 # an invalid face that builds stays, reported not valid
                    bad[i] = f"{why}; held to its loops: {why2 or 'the face is not valid'}"
            else:
                held, face, valid, used = why or "the face is not valid", face2, valid2, loops2
                g = groups[of[i]]
                if g["members"] == [i]:
                    groups[of[i]] = dict(g, fit=f, chart={i: chart}, info=dict(info, held=why))
                else:
                    g["members"] = [m for m in g["members"] if m != i]
                    g["chart"] = {m: c for m, c in g["chart"].items() if m != i}
                    groups.append(dict(members=[i], fit=f, chart={i: chart}, info=dict(info, held=why), neighbours=[]))
                    of[i] = len(groups) - 1
                fits[i], charts[i] = f, chart
        faces.append(face)
        shapes.append(_loop_shape(used) if used else "")
        rows.append(dict(name=p.name, area=round(p.area, 1), valid=valid, exposure=p.exposure, surface=of[i],
                         **({"held": held} if held else {}),
                         **({"fitWhy": groups[of[i]]["info"]["why"]} if "why" in groups[of[i]]["info"] else {}),
                         **({"relaxed": p.extra["relaxed"]} if p.extra.get("relaxed") else {}),
                         **({"chart": "embedded"} if p.extra.get("embedded") else {})))
    stage("trim", t)
    size_mm = float(np.linalg.norm(np.ptp(body.vertices, axis=0)))

    # the result's surfaces (each face meshed on its own, watched), the shape gate on each panel's own area, the
    # Class-A face checks
    t = time.time()
    good = [i for i in range(len(panels)) if i not in bad]
    surface, face_ids, failed = _tessellate([faces[i] for i in good], tol, face_seconds=face_seconds, clock=clock)
    bad.update({good[k]: _mesh_why(why, groups[of[good[k]]]["info"], tol, shapes[good[k]]) for k, why in failed.items()})
    stage("mesh", t)
    if bad:
        for i, why in bad.items():
            demote(panels[i], "unmeshable", why)
        keep = [i for i in range(len(panels)) if i not in bad]
        new = {i: k for k, i in enumerate(keep)}
        face_ids = np.array([new[good[k]] for k in face_ids], np.int64)
        meshed = [k for k in range(len(good)) if k not in failed]
        surface = surface.submesh([np.nonzero(np.isin(face_ids, [new[good[k]] for k in meshed]))[0]], append=True) \
            if len(face_ids) else surface
        panels, faces, rows, fits, charts, B, widths, groups, of = _drop(keep, panels, faces, rows, fits, charts, B, widths,
                                                                         groups, of)
        depths(pieces)
        if not panels:
            raise ValueError("panels: no panel's face meshed; see the pieces' `why`")
    sk = skin(pieces)                           # again, after the fits', trims' and meshes' demotions: a car whose
    if not sk["pass"]:                          # faces held a few % of its skin passed
        raise ValueError(_skin_error(sk))
    t = time.time()
    total = sum(p.area for p in panels)
    gates = []
    for i, p in enumerate(panels):
        clock.check("the gates")
        k = int(max(200, samples * p.area / total))
        X, _ = trimesh.sample.sample_surface(p.mesh(), k, seed=i)
        tt = _params(fits[i], charts[i], p.V, X)
        d = np.linalg.norm(fits[i].eval(tt) - X, axis=1)          # to the panel's surface: its closest point
        out_ = ~classa._inside(faces[i], tt)                        # ... unless that falls off the trimmed face
        mine = surface.submesh([np.nonzero(face_ids == i)[0]], append=True)
        if out_.any():
            d[out_] = _nearest(mine, X[out_])[1]
        g = _distance_gate(d, None, tol, 0.0)
        gates.append(d)
        q = classa.check(faces[i], target="A")
        rows[i].update(shapeGate=dict({k_: g[k_] for k_ in ("lostP99", "lostRms", "ratio", "limit", "pass")},
                                      offFace=round(float(out_.mean()), 4)),
                       quality=dict(passed=q["pass"], cls=q["class"], wiggleFaces=q["counts"]["wiggleFaces"],
                                    worstWiggle=q["worst"].get("wiggle", {}).get("value")))
    gone = [p for p in classified if p.kind != "panel"]     # dropped since: to the surface delivered, lost where far
    for k_, p in enumerate(gone):
        X, _ = trimesh.sample.sample_surface(p.mesh(), int(max(200, samples * p.area / total)), seed=len(panels) + k_)
        gates.append(_nearest(surface, X)[1])
    gate = _distance_gate(np.concatenate(gates), None, tol, 0.0)
    gate["dropped"] = len(gone)
    stage("gates", t)

    # every shut line: stripes across the gap
    t = time.time()
    lines = []
    items, titles = [], []
    lim_off = 2.0 * CLASSES["A"]["G1"]
    for i, p in enumerate(panels):
        clock.check("grading the shut lines")
        for L in B[i]:
            for j in np.unique(L["q"][L["q"] >= 0]):
                j = int(j)
                if j < i:
                    continue        # each line once, from the lower panel's side
                sel = np.nonzero(L["q"] == j)[0]
                if len(sel) < 2:
                    continue
                c = 0.5 * (L["x"][sel] + L["foot"][sel])
                tP = fits[i].project(c, fits[i].t(charts[i][L["v"][sel]]))
                tQ = _params(fits[j], charts[j], panels[j].V, c)
                m = shut_line_metrics(c, tP, tQ, fits[i], fits[j], size_mm)
                offset, kink, jump = float(m["offset"].max()), float(m["kink"].max()), float(m["jump"].max())
                cont = bool(offset <= lim_off and kink <= KINK_DEG and jump <= 1.0)
                turn = float(np.median(m["G1"]))
                join = turn > CREASE_DEG    # a design crease (a lens in trim): listed, not graded (classa's convention)
                worst = int(np.argmax(np.maximum(m["offset"] / lim_off, m["kink"] / KINK_DEG)))
                length = float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
                lines.append(dict(panels=[p.name, panels[j].name], width=round(widths.get((i, j), float("nan")), 3),
                                  seam=bool(widths.get((i, j), float("inf")) <= tol), sameSurface=bool(of[i] == of[j]),
                                  length=round(length, 1), samples=len(c), G0=round(float(m["G0"].max()), 4),
                                  G1=round(float(m["G1"].max()), 4), stripeOffset=round(offset, 4),
                                  stripeOffsetStripes=round(float(m["stripes"].max()), 4), stripeKink=round(kink, 3),
                                  stripeJump=round(jump, 3), continuous=cont, join=join, turn=round(turn, 3),
                                  point=np.round(m["points"][worst], 2).tolist()))
                mid = len(c) // 2
                items.append(dict(centre=m["points"][mid], normal=m["normal"][mid],
                                  radius=float(np.clip(0.2 * length, 6.0 * max(widths.get((i, j), 1.0), 1.0), 0.5 * length))))
                titles.append(f"{p.name} | {panels[j].name}: gap {widths.get((i, j), 0):.1f} mm\n"
                              f"stripe offset {offset:.3f} deg ({float(m['stripes'].max()):.3f} stripe), "
                              f"kink {kink:.2f} deg{'' if cont else ('  a join: turns %.0f deg' % turn) if join else '  NOT CONTINUOUS'}")
    stage("shut line grades", t)

    parts = [dict(name=p.name, kind=p.kind, area=round(p.area, 1), closed=p.closed, transparent=p.transparent,
                  exposure=p.exposure, depth=p.depth, lo=np.round(p.V.min(0), 2).tolist(), hi=np.round(p.V.max(0), 2).tolist(),
                  **({"why": p.extra["why"]} if "why" in p.extra else {}))
             for p in pieces if p.kind != "panel"]
    surfaces = [dict(panels=[panels[m].name for m in g["members"]], neighbours=g.get("neighbours", []), **g["info"])
                for g in groups]
    rep = dict(mode="panels", valid=bool(all(r["valid"] for r in rows)), faces=len(faces), panels=rows, surfaces=surfaces,
               shutLines=lines, parts=parts, shapeGate=gate, tolerance=round(tol, 4), fitRms=round(rms, 4), sigma=None,
               transform=np.round(T, 8).tolist(),
               gaps=dict(count=sum(w > tol for w in widths.values()),
                         widths=sorted(round(w, 3) for w in widths.values() if w > tol),
                         seams=sum(w <= tol for w in widths.values())),
               quality={"pass": bool(gate["pass"] and all(r["quality"]["passed"] for r in rows)
                                     and all(x["continuous"] or x["join"] for x in lines)),
                        "shutLines": len(lines), "joins": sum(x["join"] for x in lines),
                        "continuous": sum(x["continuous"] for x in lines if not x["join"]),
                        "panelsClassA": sum(r["quality"]["passed"] for r in rows)},
               step=None, zebra=None, partsFile=None, skin=skin(pieces))
    rep["surface"] = surface
    rep["surfacePanel"] = face_ids             # each tessellation triangle's panel (index into `panels`)
    rep["shape"] = faces
    if out:
        t = time.time()
        os.makedirs(os.path.dirname(os.path.abspath(str(out))), exist_ok=True)
        _write_step(faces, [p.name for p in panels], out)
        rep["step"] = str(out)
        stem = os.path.splitext(str(out))[0]
        others = [p for p in pieces if p.kind != "panel"]
        if others:
            rep["partsFile"] = _write_parts(others, stem + ".parts.glb")
        if zebra and items:
            from .surfacequality import _closeups
            order = np.argsort([-(x["stripeOffset"] / lim_off + x["stripeKink"] / KINK_DEG) for x in lines])
            sel = order[:12]
            rep["zebra"] = stem + "-zebra.png"
            _closeups(rep["surface"], [items[k] for k in sel], [titles[k] for k in sel], rep["zebra"], 16, 520,
                      overview=True)
        stage("write", t)
    rep["stages"] = stages
    rep["seconds"] = round(time.time() - t0, 2)
    return rep


def resurface_panels_file(source, out, size=None, scale=None, up=None, tolerance=None, progress=None, **kw):
    """`loadpath resurface --panels`: `resurface_panels`, with its report
    also written as .json beside the STEP. Returns the report (without the
    shapes)."""
    r = resurface_panels(source, out=out, size=size, scale=scale, up=up, tolerance=tolerance, progress=progress, **kw)
    return write_report(r, out)


def write_report(r, out):
    """The report of `resurface_panels` without its shapes, written as .json
    beside the STEP `out`; returns it."""
    import json
    rep = {k: v for k, v in r.items() if k not in ("surface", "shape", "surfacePanel")}
    with open(os.path.splitext(str(out))[0] + ".json", "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return rep


def _write_step(faces, names, path):
    """One open shell per panel, named, in one STEP."""
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shell

    from .surfacing import write_step
    shells = []
    b = BRep_Builder()
    for f in faces:
        s = TopoDS_Shell()
        b.MakeShell(s)
        b.Add(s, f)
        shells.append(s)
    return write_step(shells, path, names=names)
