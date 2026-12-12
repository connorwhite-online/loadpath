"""Bench for `loadpath resurface` (generated mesh in, few faired patches out):
one harness, one registry of methods, the same metrics for all of them.

A method is `f(mesh: trimesh.Trimesh) -> dict` with "surface" (a trimesh
tessellation of the result, required), "faces" (number of NURBS patches or
None), "step" (path or None; or "shape", an OCP shape), "seconds" (float;
filled in by the harness if absent). `mesh.metadata` carries the bench's
`info` (form, level, seed, mirrors, axis), so an oracle method can look at
the form. Register with `METHODS[name] = f` or `@method("name")`.

SEAM with the pipeline: method "resurface" imports `loadpath.resurface`
lazily (a missing module = status "skipped") and calls
`resurface(mesh, **kw)` with the input trimesh. It must return a dict with
  "surface": trimesh tessellation of the result (required)
  "faces":   number of patches (int or None)
  "step":    path of the written STEP (or None; "shape" may carry an OCP shape)
  "seconds": end-to-end wall time (the harness times the call if absent).
The harness scores the surface; the STEP is read for continuity.

Time gate: `seconds` against TIME_GATE_S (60 s, end to end on 4 cores); the
table shows the share of runs inside it. Deviation to input: the pass gate a
user sees is the distance from the result to the mesh they gave: `dev_in_rms/
p99/max` (surface samples to the input, mm) and `dev_in_signed` (mean signed
distance, + = outside the input); `heatmap(surface, mesh, path)` draws it.

Metrics (every number against the CLEAN truth of `generated.py`, mm):
- to_truth rms/p99/max: `generated.to_truth`, both ways (the number that
  counts). `s2t_rms`: surface to truth only, so a partial chart is not
  charged for what it does not cover (`cover` = truth to surface within
  1 mm, share of samples, says how much it does cover).
- to_input rms: surface vs the noisy input, both ways, for context. A good
  result is NOT close to it.
- curvVar: integral over area of |grad H|^2 (H mean curvature, 1/mm; face
  gradient of the vertex-linear interpolant of `mesh_curvature`'s H), 1/mm^2.
  wobbleRMS: `surfacequality.fairness` (1/mm). Both read curvature at the
  tessellation they are given (neighbourhood radius = 3 mean edges), so a
  method should hand over a surface tessellated finely enough to read
  (the harness does not resample: that would hide a coarse result).
- G1max (deg), G2share (0 = curvature continuous), G0 (mm): `surfacequality.
  edge_continuity` on the STEP, when the method wrote one (`joins` counts
  the creases/tangent/curvature joins between patch pairs).
- sym rms: the surface against its own mirror image about each plane of
  `info["mirrors"]` (for an axis form: rotated 90 deg about the axis), by
  samples both ways. The warp of the generator moves the plane by < `warp`
  mm, so a perfect result still reads a little (the truth row shows it).
- faces, seconds.

Checked against: the "truth" oracle row (the clean form itself) must read
0 to truth and the noisy input must read about the lump size (see
tests/test_resurface_bench.py). The curvature metrics are comparable only
between rows of similar tessellation density; the truth row at its own
density is the reference. Gates written elsewhere (zebra, G2 at star
points) plug in through `GATES[name] = f(surface, ctx) -> dict`, ctx
holding form/info/noisy/truth/shape; they are merged into the row.

CLI: python -m loadpath.benchmarks.resurface_bench --methods input,taubin
     --forms mouse --levels typical --seeds 0,1 --pitch 1.0 --out DIR
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import signal
import tempfile
import time

import numpy as np

METHODS: dict = {}
GATES: dict = {}
TIME_GATE_S = 60.0


class Skip(Exception):
    """A method that cannot run here (package missing, not written yet)."""


def method(name):
    def deco(f):
        METHODS[name] = f
        return f
    return deco


def _cache_truth():
    from . import generated as g
    if not hasattr(g.truth, "cache_info"):
        g.truth = functools.lru_cache(maxsize=8)(g.truth)     # to_truth re-marches it on every call otherwise


# ---------------------------------------------------------------- metrics

def _samples(m, n, seed=0):
    import trimesh
    return trimesh.sample.sample_surface(m, n, seed=seed)[0]


def _dist(m, P):
    import trimesh
    return np.concatenate([np.abs(trimesh.proximity.closest_point(m, P[i:i + 5000])[1])
                           for i in range(0, len(P), 5000)])


def _stats(d):
    return dict(rms=float(np.sqrt((d ** 2).mean())), p99=float(np.percentile(d, 99)), max=float(d.max()))


def curvature_variation(mesh, mean=None):
    """Integral of |grad H|^2 dA, 1/mm^2: H the mean curvature at the
    vertices, its gradient per triangle from the linear interpolant."""
    if mean is None:
        from ..surfacequality import mesh_curvature
        mean = mesh_curvature(mesh)["mean"]
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    A2 = np.linalg.norm(n, axis=1)
    ok = A2 > 1e-12
    n = n / np.maximum(A2, 1e-12)[:, None]
    # grad = sum_i H_i (n x e_i) / (2 A), e_i the edge opposite vertex i
    g = (mean[F[:, 0]][:, None] * np.cross(n, c - b) + mean[F[:, 1]][:, None] * np.cross(n, a - c)
         + mean[F[:, 2]][:, None] * np.cross(n, b - a)) / np.maximum(A2, 1e-12)[:, None]
    return float(((g ** 2).sum(1) * 0.5 * A2)[ok].sum())


def symmetry_error(surface, info, n=20000):
    """RMS distance, mm, of the surface's samples reflected in each of the
    form's mirror planes (an axis form: turned 90 deg about its axis) to the
    surface; None for a form with neither."""
    P = _samples(surface, n)
    ds = []
    for point, normal in info.get("mirrors") or []:
        p, nn = np.asarray(point, float), np.asarray(normal, float)
        nn = nn / np.linalg.norm(nn)
        ds.append(_dist(surface, P - 2 * ((P - p) @ nn)[:, None] * nn))
    if info.get("axis") is not None:
        p, d = (np.asarray(x, float) for x in info["axis"])
        d = d / np.linalg.norm(d)
        K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
        R = np.eye(3) + K + K @ K                              # Rodrigues, 90 deg: sin=1, 1-cos=1
        ds.append(_dist(surface, (P - p) @ R.T + p))
    return float(np.sqrt((np.concatenate(ds) ** 2).mean())) if ds else None


def signed_deviation(surface, mesh, points=None):
    """Signed distance (mm) from points on `surface` (default: area samples) to the INPUT `mesh`: positive when the
    point lies outside it (along the normal of the nearest input face)."""
    import trimesh
    P = _samples(surface, 20000) if points is None else np.asarray(points, float)
    cp, dist, tri = trimesh.proximity.closest_point(mesh, P)
    sgn = np.sign(((P - cp) * mesh.face_normals[tri]).sum(1))
    sgn[sgn == 0] = 1.0
    return dist * sgn


def heatmap(surface, mesh, path, limit=None, dpi=110, max_faces=25000):
    """Write a PNG strip of six views (+x, -x, +y, -y, +z, -z) of `surface`, each vertex coloured by its signed
    distance to the input `mesh` (blue inside, white 0, red outside), one colourbar, symmetric about 0. `limit`
    (mm) defaults to the 99th percentile of |deviation|. Returns dict(limit, rms, p99, max) of the vertex values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    d = signed_deviation(surface, mesh, surface.vertices)
    lim = float(limit or max(np.percentile(np.abs(d), 99), 1e-6))
    cmap = plt.get_cmap("coolwarm")
    F = surface.faces
    if len(F) > max_faces:
        F = F[np.random.default_rng(0).choice(len(F), max_faces, replace=False)]
    V = np.asarray(surface.vertices, float)
    c = V.mean(0)
    r = 0.5 * np.ptp(V, axis=0).max() * 1.05
    fcol = cmap(np.clip(d[F].mean(1) / lim * 0.5 + 0.5, 0, 1))
    views = [("+x", (1, 0, 0), (0, 0, 1)), ("-x", (-1, 0, 0), (0, 0, 1)), ("+y", (0, 1, 0), (0, 0, 1)),
             ("-y", (0, -1, 0), (0, 0, 1)), ("+z", (0, 0, 1), (0, 1, 0)), ("-z", (0, 0, -1), (0, 1, 0))]
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.6))
    for ax, (nm, vd, up) in zip(axes, views):
        w = np.array(vd, float)                       # toward the viewer
        u = np.cross(up, w)
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        Q = (V - c) @ np.stack([u, v, w], 1)           # columns: screen x, screen y, depth
        tri = Q[F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        keep = nrm[:, 2] > -1e-12 * np.abs(nrm).max()  # front-facing (a closed surface shows only these)
        order = np.argsort(tri[keep][:, :, 2].mean(1))
        poly = tri[keep][order][:, :, :2]
        shade = 0.55 + 0.45 * np.abs(nrm[keep][order][:, 2]) / (np.linalg.norm(nrm[keep][order], axis=1) + 1e-12)
        fc = fcol[keep][order].copy()
        fc[:, :3] *= shade[:, None]
        ax.add_collection(PolyCollection(poly, facecolors=fc, edgecolors="none"))
        ax.set_xlim(-r, r), ax.set_ylim(-r, r), ax.set_aspect("equal"), ax.axis("off"), ax.set_title(nm, fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-lim, lim))
    fig.colorbar(sm, ax=axes, shrink=0.8, pad=0.01, label="signed distance to input mesh (mm)")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return dict(limit=lim, rms=float(np.sqrt((d ** 2).mean())), p99=float(np.percentile(np.abs(d), 99)),
                max=float(np.abs(d).max()))


def metrics(surface, noisy, info, step=None, shape=None, n=20000):
    """All metrics of one result (see the module docstring)."""
    from . import generated as g
    from ..surfacequality import fairness

    _cache_truth()
    name = info["form"]
    out = {}
    t = g.to_truth(surface, name, n=n)
    out.update({f"to_truth_{k}": v for k, v in t.items()})
    T = g.truth(name)
    S = _samples(surface, n)
    s2t = _dist(T, S)
    out["s2t_rms"] = float(np.sqrt((s2t ** 2).mean()))
    t2s = _dist(surface, _samples(T, n))
    out["cover"] = float((t2s < 1.0).mean())
    a = _stats(np.concatenate([_dist(noisy, S[: n // 2]), _dist(surface, _samples(noisy, n // 2))]))
    out["to_input_rms"] = a["rms"]
    d = signed_deviation(surface, noisy, S)
    out.update(dev_in_rms=float(np.sqrt((d ** 2).mean())), dev_in_p99=float(np.percentile(np.abs(d), 99)),
               dev_in_max=float(np.abs(d).max()), dev_in_signed=float(d.mean()))
    fr = fairness(surface)
    out["wobbleRMS"] = fr["score"]["wobbleRMS"]
    out["curvVar"] = curvature_variation(surface, fr["curvature"]["mean"])
    out["sym_rms"] = symmetry_error(surface, info)
    if step or shape is not None:
        try:
            from ..step import read_step
            from ..surfacequality import edge_continuity, joins
            sh = shape if shape is not None else read_step(step)
            _, s = edge_continuity(sh)
            js = joins(sh)
            out.update(G0=s["worstG0"], G1max=s["worstG1"], G2share=s["worstG2share"],
                       creases=sum(j["grade"] == "crease" for j in js),
                       tangent=sum(j["grade"] == "tangent" for j in js))
        except Exception as e:                                   # a STEP that does not read is itself a result
            out["continuity_error"] = f"{type(e).__name__}: {e}"[:200]
    ctx = dict(form=name, info=info, noisy=noisy, truth=T, shape=shape, step=step)
    for gname, gate in GATES.items():
        try:
            out.update(gate(surface, ctx))
        except Exception as e:
            out[f"{gname}_error"] = f"{type(e).__name__}: {e}"[:200]
    return out


# ---------------------------------------------------------------- running

class _Timeout(Exception):
    pass


def _alarm(sec):
    def h(*_):
        raise _Timeout()
    signal.signal(signal.SIGALRM, h)
    signal.alarm(int(sec))


def run(methods, forms=("mouse", "bottle", "remote"), levels=("typical",), seeds=(0, 1), pitch=1.0,
        timeout=300, progress=print, on_row=None, heatmap_dir=None):
    """Every method on every (form, level, seed). Returns rows (dicts):
    method, form, level, seed, pitch, status ("ok" | "skipped" | "error" |
    "timeout"), message, seconds, faces, and the metrics."""
    from . import generated as g

    _cache_truth()
    rows = []
    for form in forms:
        for level in levels:
            for seed in seeds:
                mesh, info = g.generate(form, level, seed, pitch)
                for name in methods:
                    row = dict(method=name, form=form, level=level, seed=seed, pitch=pitch, status="ok", message="")
                    f = METHODS.get(name)
                    if f is None:
                        row.update(status="skipped", message="unknown method")
                        rows.append(row)
                        continue
                    m = mesh.copy()
                    m.metadata.update(info)
                    t0 = time.time()
                    try:
                        _alarm(timeout)
                        r = f(m)
                        signal.alarm(0)
                        row["seconds"] = float(r.get("seconds", time.time() - t0))
                        row["time_gate"] = float(row["seconds"] <= TIME_GATE_S)
                        row["faces"] = r.get("faces")
                        row["verts"] = int(len(r["surface"].vertices))
                        row.update(metrics(r["surface"], mesh, info, r.get("step"), r.get("shape")))
                        for k, v in r.items():
                            if k not in ("surface", "shape", "step", "seconds", "faces") and np.isscalar(v):
                                row.setdefault(k, v)
                        if heatmap_dir:
                            os.makedirs(heatmap_dir, exist_ok=True)
                            hp = os.path.join(heatmap_dir, f"{form}_{level}_s{seed}_{name}.png")
                            heatmap(r["surface"], mesh, hp)
                            row["heatmap"] = hp
                        if r.get("step"):
                            row["step"] = str(r["step"])
                    except Skip as e:
                        row.update(status="skipped", message=str(e))
                    except _Timeout:
                        row.update(status="timeout", message=f"over {timeout} s", seconds=float(timeout))
                    except Exception as e:
                        row.update(status="error", message=f"{type(e).__name__}: {e}"[:300])
                    finally:
                        signal.alarm(0)
                    if progress:
                        progress(f"{form}/{level}/{seed} {name}: {row['status']} {row.get('to_truth_rms', '')} "
                                 f"{row.get('seconds', '')} {row['message']}")
                    rows.append(row)
                    if on_row:
                        on_row(row)
    return rows


COLS = [("faces", "patches", "{:.0f}"), ("seconds", "s", "{:.1f}"), ("to_truth_rms", "truth rms", "{:.3f}"),
        ("to_truth_p99", "p99", "{:.3f}"), ("to_truth_max", "max", "{:.3f}"), ("s2t_rms", "s->t rms", "{:.3f}"),
        ("to_input_rms", "input rms", "{:.3f}"),
        ("dev_in_rms", "dev-in rms", "{:.3f}"), ("dev_in_p99", "dev-in p99", "{:.3f}"), ("curvVar", "curvVar", "{:.2e}"),
        ("wobbleRMS", "wobble", "{:.4f}"), ("G1max", "G1 deg", "{:.2f}"), ("G2share", "G2 share", "{:.2f}"),
        ("sym_rms", "sym rms", "{:.3f}"), ("time_gate", f"<{TIME_GATE_S:.0f} s", "{:.0%}")]


def table(rows):
    """Markdown: one table per (form, level), a row per method, numbers the
    mean over seeds; skipped/failed methods listed under the table."""
    out = []
    keys = sorted({(r["form"], r["level"]) for r in rows})
    for form, level in keys:
        sub = [r for r in rows if r["form"] == form and r["level"] == level]
        seeds = sorted({r["seed"] for r in sub})
        out.append(f"### {form} / {level} (pitch {sub[0]['pitch']}, seeds {seeds}, mean over seeds)\n")
        out.append("| method | " + " | ".join(c[1] for c in COLS) + " |")
        out.append("|---|" + "---|" * len(COLS))
        notes = []
        for name in dict.fromkeys(r["method"] for r in sub):
            rs = [r for r in sub if r["method"] == name]
            ok = [r for r in rs if r["status"] == "ok"]
            for r in rs:
                if r["status"] != "ok":
                    notes.append(f"{name} (seed {r['seed']}): {r['status']}: {r['message']}")
            if not ok:
                continue
            cells = []
            for key, _, fmt in COLS:
                v = [r[key] for r in ok if r.get(key) is not None]
                cells.append(fmt.format(float(np.mean(v))) if v else "-")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
        out.append("")
        out += [f"- {n}" for n in dict.fromkeys(notes)]
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------- methods

def _tm(V, F):
    import trimesh
    return trimesh.Trimesh(np.asarray(V, float), np.asarray(F, np.int64), process=False)


@method("input")
def m_input(mesh):
    return dict(surface=mesh, faces=None, step=None)


@method("truth")
def m_truth(mesh):
    """The oracle: the clean form at its own fine tessellation."""
    from . import generated as g
    return dict(surface=g.truth(mesh.metadata["form"]), faces=None, step=None)


def _adjacency(mesh):
    import scipy.sparse as sp
    n = len(mesh.vertices)
    E = mesh.edges_unique
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    return (A + A.T).tocsr()


@method("taubin")
def m_taubin(mesh, iterations=60):
    """Taubin lambda|mu smoothing (trimesh): lambda 0.5, pass-band 0.1 as in
    the paper (mu from kpb = 1/lambda + 1/mu)."""
    import trimesh
    m = mesh.copy()
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=0.53, iterations=iterations)
    return dict(surface=m, faces=None, step=None, iterations=iterations)


@method("taubin-strong")
def m_taubin_strong(mesh):
    return m_taubin(mesh, iterations=400)


def bilateral(mesh, iterations=5):
    """Fleishman, Drori, Cohen-Or 2003 bilateral mesh denoising: each vertex
    moves along its normal by the weighted mean of its 1-ring's heights,
    spatial weight exp(-d^2/2 sc^2) with sc = the vertex's mean edge, range
    weight exp(-h^2/2 ss^2) with ss the std of the ring's heights (their
    choice; no free constant)."""
    m = _tm(mesh.vertices, mesh.faces)
    for _ in range(iterations):
        A = _adjacency(m).tocoo()
        V, N = m.vertices, m.vertex_normals
        i, j = A.row, A.col
        d = V[j] - V[i]
        dist = np.linalg.norm(d, axis=1)
        h = np.einsum("ij,ij->i", d, N[i])
        n = len(V)
        cnt = np.bincount(i, minlength=n).astype(float)
        sc = np.bincount(i, dist, n) / np.maximum(cnt, 1)
        mu = np.bincount(i, h, n) / np.maximum(cnt, 1)
        ss = np.sqrt(np.bincount(i, (h - mu[i]) ** 2, n) / np.maximum(cnt, 1)) + 1e-9
        w = np.exp(-dist ** 2 / (2 * sc[i] ** 2)) * np.exp(-h ** 2 / (2 * ss[i] ** 2))
        step = np.bincount(i, w * h, n) / np.maximum(np.bincount(i, w, n), 1e-12)
        m = _tm(V + N * step[:, None], m.faces)
    return m


@method("bilateral")
def m_bilateral(mesh):
    return dict(surface=bilateral(mesh), faces=None, step=None)


@method("laplacian-hc")
def m_hc(mesh):
    import trimesh
    m = mesh.copy()
    trimesh.smoothing.filter_humphrey(m, alpha=0.1, beta=0.5, iterations=30)
    return dict(surface=m, faces=None, step=None)


DENOISER = "bilateral"          # what "denoise+subd" runs first; set after reading the baseline table


@method("subd-today")
def m_subd_today(mesh, max_faces=None, source=None):
    """Today's `loadpath surface`: export_surface (cage fit to the mesh as it
    is, patches, STEP). Slow; the tessellation of its B-rep is the surface."""
    from .. import subd
    d = tempfile.mkdtemp(prefix="rsb_")
    p = os.path.join(d, "out.step")
    kw = {} if max_faces is None else dict(max_faces=max_faces)
    t0 = time.time()
    rep = subd.export_surface(mesh, p, **kw)
    sec = time.time() - t0
    shape = rep["shape"]
    surf = subd.tessellate(shape, deflection=0.05)[0]
    return dict(surface=surf, faces=rep.get("stepFaces"), step=p, shape=shape, seconds=sec,
                valid=bool(rep.get("valid")), freeEdges=rep.get("freeEdges"))


@method("denoise+subd")
def m_denoise_subd(mesh):
    t0 = time.time()
    den = METHODS[DENOISER](mesh)["surface"]
    r = m_subd_today(den)
    r["seconds"] = time.time() - t0
    return r


@method("instant-quad")
def m_instant(mesh, faces=400):
    """Instant Meshes' pure-quad remesh (Jakob et al. 2015) with no fitting
    after: the quad layout loadpath's own cage starts from, as a surface."""
    try:
        import pyinstantmeshes
    except ImportError:
        raise Skip("pyinstantmeshes not installed")
    V, Q = pyinstantmeshes.remesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32),
                                  target_face_count=faces, pure_quad=True, deterministic=True)
    Q = np.asarray(Q)
    T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]) if Q.shape[1] == 4 else Q
    return dict(surface=_tm(V, T), faces=None, step=None, quads=int(len(Q)))


def _height_chart(mesh, n=40):
    """The top of the mesh as a height field over an n x n grid of its
    footprint along the shortest axis: rays from above, first hit. The one
    chart a point-grid fitter (OCCT, geomdl) can take; a closed lumpy body is
    not a height field, so the chart covers its upper skin only."""
    ext = mesh.extents
    k = int(np.argmin(ext))
    ij = [a for a in range(3) if a != k]
    lo, hi = mesh.bounds
    u = np.linspace(lo[ij[0]], hi[ij[0]], n)
    v = np.linspace(lo[ij[1]], hi[ij[1]], n)
    U, W = np.meshgrid(u, v, indexing="ij")
    O = np.zeros((n * n, 3))
    O[:, ij[0]], O[:, ij[1]], O[:, k] = U.ravel(), W.ravel(), hi[k] + 1.0
    D = np.zeros((n * n, 3))
    D[:, k] = -1.0
    loc, ray, tri = mesh.ray.intersects_location(O, D, multiple_hits=False)
    # a fitter that treats z as a function of (x, y) overshoots where the skin
    # stands steep: keep hits whose face turns up by less than 60 deg
    up = np.abs(mesh.face_normals[tri][:, k]) > 0.5
    P = np.full((n * n, 3), np.nan)
    P[ray[up]] = loc[up]
    P = P.reshape(n, n, 3)
    return P, k


def _chart_complete(P):
    """The largest sub-grid without a miss (a point-grid fitter needs a full grid)."""
    ok = ~np.isnan(P[..., 0])
    best = (0, 0, 0, 0, 0)
    n, m = ok.shape
    for i0 in range(n):
        for j0 in range(m):
            if not ok[i0, j0]:
                continue
            i1, j1 = i0, j0
            while i1 + 1 < n and ok[i1 + 1, j0]:
                i1 += 1
            while j1 + 1 < m and ok[i0:i1 + 1, j1 + 1].all():
                j1 += 1
            a = (i1 - i0 + 1) * (j1 - j0 + 1)
            if a > best[0]:
                best = (a, i0, i1 + 1, j0, j1 + 1)
    return P[best[1]:best[2], best[3]:best[4]]


@method("occt-approx")
def m_occt(mesh, n=40, degree=3):
    from ..subd import noise
    tol = max(float(noise(mesh)), 1e-3)          # what today's code reads as the scatter
    """OpenCascade GeomAPI_PointsToBSplineSurface on the height-field chart of
    the top skin. CAN: one smooth bicubic patch over a chart, minimising its
    own least squares (its smoothing is the point spacing and degree, not a
    noise estimate). CANNOT: a closed body (one chart only covers one side;
    no seam, no crease, no patch layout), so `cover` reads the share of the
    truth it reaches and `s2t_rms` is its honest error."""
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.gp import gp_Pnt
    try:
        from OCP.TColgp import TColgp_Array2OfPnt
    except ImportError:                                  # OCP 8 moved the collections
        from OCP.OCP.collections import Array2_gp_Pnt as TColgp_Array2OfPnt

    P, _ = _height_chart(mesh, n)
    P = _chart_complete(P)
    r, c = P.shape[:2]
    if r < 4 or c < 4:
        raise Skip("no complete height-field chart")
    A = TColgp_Array2OfPnt(1, r, 1, c)
    for i in range(r):
        for j in range(c):
            A.SetValue(i + 1, j + 1, gp_Pnt(*P[i, j]))
    t0 = time.time()
    ap = GeomAPI_PointsToBSplineSurface(A, degree, degree, GeomAbs_C2, tol)
    surf = ap.Surface()
    sec = time.time() - t0
    u0, u1, v0, v1 = surf.Bounds()
    nu = nv = 60
    G = np.zeros((nu, nv, 3))
    for i, uu in enumerate(np.linspace(u0, u1, nu)):
        for j, vv in enumerate(np.linspace(v0, v1, nv)):
            p = surf.Value(uu, vv)
            G[i, j] = (p.X(), p.Y(), p.Z())
    idx = np.arange(nu * nv).reshape(nu, nv)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    return dict(surface=_tm(G.reshape(-1, 3), np.concatenate([np.c_[a, b, cc], np.c_[a, cc, d]])), faces=1,
                step=None, seconds=sec, chartPoints=int(r * c))


@method("geomdl-approx")
def m_geomdl(mesh, n=40, size=12):
    """geomdl (NURBS-Python, MIT) approximate_surface on the same chart:
    least-squares bicubic with `size` x `size` control points."""
    try:
        from geomdl import fitting
    except ImportError:
        raise Skip("geomdl not installed")
    P, _ = _height_chart(mesh, n)
    P = _chart_complete(P)
    r, c = P.shape[:2]
    if r < 8 or c < 8:
        raise Skip("no complete height-field chart")
    t0 = time.time()
    s = fitting.approximate_surface(P.reshape(-1, 3).tolist(), r, c, 3, 3, ctrlpts_size_u=min(size, r - 1),
                                    ctrlpts_size_v=min(size, c - 1))
    sec = time.time() - t0
    s.sample_size = 60
    pts = np.asarray(s.evalpts)
    nu = nv = 60
    idx = np.arange(nu * nv).reshape(nu, nv)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    return dict(surface=_tm(pts, np.concatenate([np.c_[a, b, cc], np.c_[a, cc, d]])), faces=1, step=None,
                seconds=sec)


@method("resurface")
def m_resurface(mesh, **kw):
    """The pipeline under test, imported lazily (see the module docstring for the return dict)."""
    try:
        from .. import resurface as R
        f = R.resurface
    except (ImportError, AttributeError) as e:
        raise Skip(f"loadpath.resurface.resurface does not exist yet ({e})")
    t0 = time.time()
    r = f(mesh, **kw)
    sec = time.time() - t0
    if not isinstance(r, dict) or "surface" not in r:
        raise TypeError("resurface() must return a dict with 'surface', 'faces', 'step', 'seconds'")
    return dict(r, seconds=float(r.get("seconds") or sec))


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", default="input,taubin,bilateral")
    ap.add_argument("--forms", default="mouse,bottle,remote")
    ap.add_argument("--levels", default="typical")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--pitch", type=float, default=1.0)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--heatmaps", action="store_true", help="write a deviation-to-input PNG per run into OUT/heatmaps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "rows.jsonl"), "a")            # a row at a time: a killed run keeps what it measured

    def keep(row):
        log.write(json.dumps(row, default=float) + "\n")
        log.flush()
    rows = run(a.methods.split(","), a.forms.split(","), a.levels.split(","),
               [int(s) for s in a.seeds.split(",")], a.pitch, a.timeout, on_row=keep,
               heatmap_dir=os.path.join(a.out, "heatmaps") if a.heatmaps else None)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(rows, f, indent=1, default=float)
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write(table(rows))
    print(table(rows))


if __name__ == "__main__":
    main()
