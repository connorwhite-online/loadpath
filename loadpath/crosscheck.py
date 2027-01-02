"""
A second opinion on a delivered part, from an independent solver.

verify.py analyses the part on the same kind of voxel grid the optimizer
uses. That is fast and consistent, and it shares the optimizer's blind
spots: a staircase boundary, stress that depends on where the grid falls on
a fillet (the robot arm's turret read SF 2.41 at 150k cells and 1.92 at 120k). This
module re-meshes the delivered surface into curved-edge (quadratic)
tetrahedra that follow it exactly, applies the study's supports and loads,
and solves linear elasticity with a separate code path:

- mesh: gmsh (optional dependency; GPL, called as a tool, not linked into
  loadpath's own code), 10-node tetrahedra sized from the part's thinnest
  member;
- solve: quadratic (P2) tetrahedra assembled here, vectorized, solved by CG
  with a p-multigrid preconditioner (pyamg on the linear problem);
- or, with `backend="ccx"` and CalculiX's `ccx` on PATH, the same mesh and
  boundary conditions written as an Abaqus-style deck and solved by
  CalculiX, the open-source reference for this kind of check.

The two analyses agreeing is the evidence; disagreeing is a finding.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

from . import domain
from .meshops import unique_rows
from .spec import Study
from .verify import STRESS_ALLOWANCE

__all__ = ["crosscheck", "element_size", "unsupported"]


def _tet_mesh(mesh, size, order=1, mesher=None):
    """Tetrahedra filling a closed triangle mesh: (points, tets), 4 or 10
    nodes.

    Isosurface stuffing (stuffing.py) by default: a body-centred cubic
    lattice of edge `size` warped onto the surface, every surface vertex on
    the given triangles, in about a second where fTetWild took 30-130 s on
    one core, and the same mesh for the same surface every time (fTetWild's
    differed run to run and moved the peak 3-8%). LOADPATH_TET_MESHER (or
    `mesher`) "tetwild" or "gmsh" picks the others.

    fTetWild (pytetwild) meshes within a small envelope of the surface
    (0.1% of the part's diagonal). Delivered parts come out of the booleans
    with needle triangles and near-touching facets (4k of 60k triangles on
    the motor-mount eval). Constrained meshers must keep those triangles,
    so they leave flat slivers along the surface: gmsh's Delaunay ground
    for 20 minutes on that part and failed, HXT met it in 2 s with 11k
    interior slivers that CG could not converge on. Stuffing never keeps a
    triangle: it only asks where lattice edges cross them.

    gmsh otherwise (second order): on failure the
    surface is cleaned with manifold's simplify at growing tolerances (0.05
    mm moved nothing visible on the robot-arm wrist yoke) and tried
    again."""
    if mesher is None and order == 1:
        mesher = os.environ.get("LOADPATH_TET_MESHER") or "stuff"
    mesher = mesher or "gmsh"
    if mesher == "stuff":
        from .stuffing import stuff

        return _drop_crumbs(*stuff(mesh, size * STUFF_EDGE), size)
    if mesher == "tetwild":
        return _tetwild(mesh, size)
    from .shapes import manifold_from_trimesh, trimesh_from_manifold

    # (Decimating a fine STL to the element size first halved the time and
    # under-read the yoke's peak by a third: the surface resolution is part
    # of the answer. Keep it.)
    last = None
    for eps in (0.0, 0.03, 0.05, 0.08, 0.12):
        m = mesh if eps == 0.0 else trimesh_from_manifold(manifold_from_trimesh(mesh).simplify(eps))
        for algo in (1, 10):
            try:
                return _tet_mesh_once(m, size, order, algo)
            except Exception as ex:  # noqa: BLE001 - gmsh raises bare Exception
                last = ex
    raise RuntimeError(f"could not tetrahedralize the part: {last}")


def _pieces(pts, tets):
    """How many pieces the tetrahedra are in, joined through shared faces (an edge or a corner is a hinge), and each one's."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    corners = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]
    f = np.sort(tets[:, corners].reshape(-1, 3), axis=1).astype(np.int64)
    key = (f[:, 0] * len(pts) + f[:, 1]) * len(pts) + f[:, 2]
    o = np.argsort(key, kind="stable")
    i = np.flatnonzero(key[o][1:] == key[o][:-1])
    return connected_components(sp.coo_matrix((np.ones(len(i), np.int8), (o[i] // 4, o[i + 1] // 4)), shape=(len(tets),) * 2), False)


def _drop_crumbs(pts, tets, size):
    """The mesh without bits that hang on it by a corner or an edge and are smaller than two elements across: what is left of a
    sliver thinner than the lattice sees. Such a bit turns freely about where it hangs, so the stiffness is singular: a pendant's
    half with two of them (24 tets each, 0.3 mm3) was unsolved after 900 iterations and 20 minutes, and solved in 22 and 6 s without them. A bigger one
    is the part's, not the mesh's, and stays."""
    n, piece = _pieces(pts, tets)
    if n == 1:
        return pts, tets
    x = pts[tets]
    vol = np.bincount(piece, np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6)
    keep = (vol >= (2 * size) ** 3) | (vol == vol.max())
    if keep.all():
        return pts, tets
    tets = tets[keep[piece]]
    used, tets = np.unique(tets, return_inverse=True)
    return pts[used], tets.reshape(-1, 4)


def _all_held(pts, tets, held, loads, size):
    """Raises ValueError where a load stands on a piece of the mesh that shares no node with one a support or a seat
    holds: the solid joins there by less than an element sees. Its stiffness is singular, and the solve ran on for
    20 minutes without an answer (a web on a 0.2 mm hood of a room sensor's cover)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n, piece = connected_components(sp.coo_matrix(
        (np.ones(3 * len(tets), np.int8), (np.repeat(tets[:, 0], 3), tets[:, 1:].ravel())), shape=(len(pts),) * 2), False)
    if n == 1:
        return
    loose = np.setdiff1d(np.arange(n), piece[held])
    for name, f, *_ in loads:
        on = np.zeros(n)
        np.maximum.at(on, piece[: len(f)], np.abs(f).max(axis=1))
        for k in loose[on[loose] > 1e-9 * max(on.max(), 1e-300)]:
            q = pts[piece == k]
            raise ValueError(f"a piece {' x '.join(f'{x:.1f}' for x in np.ptp(q, axis=0))} mm at {np.round(q.mean(0), 1).tolist()} joins "
                             f"the rest by less than a {size:g} mm element sees, and nothing holds it under {name}")


# The stuffing lattice's edge, as a multiple of the element size asked for.
# At 1 it makes ~1.25x fTetWild's tets at the same size, and reads the eval
# parts as close to their converged (0.6x) meshes as fTetWild does (stuffing.py).
STUFF_EDGE = float(os.environ.get("LOADPATH_STUFF_SCALE", "1.0"))


def element_size(study: Study) -> float:
    """The default tetrahedron edge, mm: half the thinnest member."""
    return max(0.75, 0.5 * (study.min_member or 3.0))


# Memory of a native P2 solve, measured on the robot arm's upper arm (180 cm3):
# about 10 V / h^3 tetrahedra at edge h, and 7 kB each with the matrix
# assembled in place (520k tets at 1.5 mm: 3.8 GB peak, all three cases).
# It was 20 kB a tet while assembly summed chunk matrices, held a second
# free-dof copy and formed P^T K whole: the upper arm was coarsened to
# 1.8 mm to fit a 15 GB box. Stuffed meshes measure 12.3 (the upper arm) to
# 13.8 V / h^3 tets, and the whole process 7.9 kB a tet above 0.2 GB on the
# motor mount (643k at 0.75 mm: 5.3 GB), 9.1 on the smaller wrist yoke
# (2026-12-27); at 10 and 7.5 kB the printed hook's finer read took down a
# 16 GB machine.
_TETS_PER_VOLUME = 12.5
_BYTES_PER_TET = 8_500
# What the CG holds beside the coarse factor, a tet: the matrix's numbers
# and node graph (its CSR indices dropped, tetsolve.Blocked), the vectors,
# the prolongation. Upper arm (658k stuffed tets): 4.18 GB in the CG
# without the factor (5.04 with the indices); the peak, 5.41 GB, is the
# stress read after the factor is released.
_CG_BYTES_PER_TET = 6_000
_CG_COLUMNS = 3          # (the cases whose vectors that counts)
# the matrix's numbers again in single precision, for the smoother: 312 a
# tet (the wall bracket); kept only where the coarse factor leaves room
_SINGLE_BYTES_PER_TET = 1_250


# A check over this many bytes takes its turn (_turn); under it, it is what a search counts for one (study._search_bytes).
SMALL_BYTES = 1.0e9
# What a seated check's factor (_seated_factor) holds, a tet: the shelf bracket's 24, 31 and 40 kB at 14k, 49k and 114k
# tets, the middle one near where SMALL_BYTES falls. Counted without it, the bracket's checks at 114k tets and 4.6 GB
# went side by side.
_SEATED_FACTOR_BYTES_PER_TET = 31_000


def share_turns() -> None:
    """Called before this process starts others that check parts: they and this one take turns with their large checks
    (_turn), by a lock file named in LOADPATH_TET_TURN, gone with this process."""
    if os.environ.get("LOADPATH_TET_TURN"):
        return
    import atexit

    fd, path = tempfile.mkstemp(prefix="loadpath-tets-", suffix=".lock")
    os.close(fd)
    os.environ["LOADPATH_TET_TURN"] = path
    me = os.getpid()

    def gone():
        if os.getpid() == me:
            with contextlib.suppress(OSError):
                os.remove(path)
    atexit.register(gone)


@contextlib.contextmanager
def _turn(n_tets: int, seated: bool = False):
    """One large check at a time among a run's processes. Each check plans on the whole machine's share
    (memory_budget), and a run has several at once: three searches side by side, a check in the background. The shelf
    bracket's three, each settling on finer elements at up to 6 GB, were killed on a 15 GB box (2026-12-31). The
    lock goes with its process, however that ends. What a check in the background holds is asked back first
    (direct.make_room): it may never be needed."""
    path = os.environ.get("LOADPATH_TET_TURN")
    try:
        import fcntl
    except ImportError:                 # Windows
        path = None
    if not path or n_tets * (_BYTES_PER_TET + (_SEATED_FACTOR_BYTES_PER_TET if seated else 0)) <= SMALL_BYTES:
        yield
        return
    try:
        fh = open(path, "r+")  # noqa: SIM115 - closed below
    except OSError:
        yield
        return
    with fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            from .direct import make_room

            make_room()
            fcntl.flock(fh, fcntl.LOCK_EX)
        with _turn_threads():
            yield


@contextlib.contextmanager
def _turn_threads():
    """The cores of a turn: the process's own and those the run's shares leave over (study._share_cores: three searches
    on four cores have one each). The same number every turn, so a check repeats. The shelf bracket at 162k tets: 199 s
    on one core, 153 on two, the same safety factor to the last digit."""
    from . import meshops

    had, turn = os.environ.get("LOADPATH_THREADS"), os.environ.get("LOADPATH_TURN_THREADS")
    if not had or not turn or had == turn:
        yield
        return
    os.environ["LOADPATH_THREADS"] = turn
    meshops._cap_threads()
    try:
        yield
    finally:
        os.environ["LOADPATH_THREADS"] = had
        meshops._cap_threads()


def memory_budget(volume: float | None = None, size: float | None = None) -> float:
    """Bytes a tet solve may use: LOADPATH_TET_MEMORY (GB), else 40% of
    the machine's memory (a container's limit), at most 8 GB. The machine's,
    not what is free this minute (study._plan_bytes): the element size it
    sets is then the same every run, and so is the mesh."""
    env = os.environ.get("LOADPATH_TET_MEMORY")
    if env:
        return float(env) * 1e9
    from .study import _PLAN_SHARE, _plan_bytes

    def budget(plan):
        return min(8e9, 0.4 * plan / _PLAN_SHARE)

    def need(plan):
        # what the solve would take at the size this budget allows
        if volume is None or size is None:
            return budget(plan)
        h = fit_size(volume, size, budget(plan))
        return _TETS_PER_VOLUME * abs(volume) / h ** 3 * _BYTES_PER_TET

    plan = _plan_bytes(need)
    return budget(plan) if plan else 8e9


def fit_size(volume: float, size: float, budget: float | None = None) -> float:
    """`size`, coarsened just enough that the solve fits `budget` bytes."""
    budget = memory_budget(volume, size) if budget is None else budget
    need = (_TETS_PER_VOLUME * abs(volume) * _BYTES_PER_TET / max(budget, 1e8)) ** (1.0 / 3.0)
    return max(size, need)


def unsupported(study: Study) -> str | None:
    """Why the cross-check cannot stand in for verify.py on this study, or
    None when it can: it solves linear elasticity under the study's
    supports, forces, moments, bearing loads and the part's own weight, and nothing else. A layered
    process is covered: the stiffness is the voxel verify's (study.elastic:
    transversely isotropic about the build direction) and the safety factor
    takes the same across-layer bond check (process.interlayer).

    Every load a study can carry is either solved here or named here. Heat and impacts were neither: the cross-check
    solved such a study without them, and its reading took the place of the voxel one that had them."""
    if not study.supports and not study.balanced:
        return "no supports (a self-equilibrated part)"
    if study.thermal is not None:
        return "heat (the part's temperature, its expansion and its softening)"
    if any(c.impact is not None for c in study.load_cases):
        return "impact cases (the force comes from the part's own give, which the voxel check solves)"
    if getattr(study, "stock", None):
        return "bought stock members (the tet mesh is the printed part alone)"
    if study.multi_material is not None:
        return "several materials in one part"
    if any(ld.pressure for c in study.load_cases for ld in c.loads):
        return "pressure loads"
    return mesher_missing()


def _weight(study, pts, tets) -> np.ndarray | None:
    """The part's own weight as forces on the vertices, N (n, 3), or None without gravity: a quarter of each
    tetrahedron's on each of its corners, which keeps its resultant and its centre. (The mid-edge nodes take none, as
    with every load here: what that leaves out balances itself within one element.) Held against the closed form of a
    beam sagging under its own weight, tests/test_crosscheck_loads.py."""
    if study.gravity is None:
        return None
    from .balance import tet_mass

    # g/cm^3 -> kg/mm^3 is 1e-6; times m/s^2 gives N per mm^3 (domain.boundary_conditions)
    return tet_mass(pts, tets)[:, None] * (study.material.density * 1e-6 * np.asarray(study.gravity, float))[None]


def mesher_missing() -> str | None:
    """Why no tetrahedral mesh can be made here, or None when one can: the
    default mesher (stuffing.py) needs numba alone, which loadpath needs."""
    return None


def _has_tetwild():
    try:
        import pytetwild  # noqa: F401  (availability check)
    except ImportError:
        return False
    return True


# fTetWild's surface envelope, as a fraction of the bounding-box diagonal
TETWILD_EPSILON = 1e-3


def _tet_cache_dir():
    """Where volume meshes are kept, by surface: LOADPATH_TET_CACHE (a
    directory, or "0" for none), else ~/.cache/loadpath/tets."""
    env = os.environ.get("LOADPATH_TET_CACHE")
    if env == "0":
        return None
    return env or os.path.join(os.path.expanduser("~"), ".cache", "loadpath", "tets")


# fTetWild meshes the part's whole bounding box at the target edge and keeps
# the inside: on the robot arm's upper arm (13% of its box) it optimized ~2M tets to
# keep 237k, 250 s of a 260 s mesh. Its global edge is set this many times
# coarser, and a sizing field asks for `size` inside the part and within
# 1.5 grid steps of its surface: the same mesh in the part (228k tets, mean
# edge 1.94 vs 1.91 mm, worst-element energy 17 vs 19) in 87 s.
#
# The sizing grid's spacing (times `size`), how many of its steps from the
# surface stay at `size` (sqrt(3) covers every corner of a grid cube the
# surface passes through), and how fast the edge grows beyond that (mm per
# mm). At 4 steps, 1.5 of them and 0.5 mm/mm, a band 9 mm thick round the
# robot-arm wrist yoke stayed fine, and in its open frame that was most of
# the box: fTetWild's last pass refined to 908k tets to keep 55k. At 2
# steps, 1.75 and 1.0 the band is 5 mm and the mesh takes 47 s, not 64 s,
# with the same tets inside the part (55k).
_COARSE_OUTSIDE = 8.0
_BG_SPACING = 2.0
_BG_NEAR = 1.75
_BG_GROWTH = 1.0


def _inside_grid(tri, axes):
    """Which points of the grid axes[0] x axes[1] x axes[2] are inside the
    closed triangle soup `tri` (n, 3, 3): one ray along +x per (y, z)
    column, its crossings found in 2D, parity counted per grid x. (trimesh's
    mesh.contains, without embree, ran past 14 GB on 7k points of the robot-arm
    wrist link and took the box down; this is a few seconds.) Columns are
    nudged off the grid by a fraction of a micron, so a ray never grazes an
    edge exactly."""
    ax, ay, az = (np.asarray(a, float) for a in axes)
    out = np.zeros((len(ax), len(ay), len(az)), bool)
    ylo, yhi = tri[:, :, 1].min(1), tri[:, :, 1].max(1)
    zlo, zhi = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    for j, y in enumerate(ay + 1.37e-4):
        rows = np.flatnonzero((ylo <= y) & (yhi >= y))
        if not len(rows):
            continue
        for k, z in enumerate(az + 2.91e-4):
            t = rows[(zlo[rows] <= z) & (zhi[rows] >= z)]
            if not len(t):
                continue
            # barycentrics of (y, z) in each triangle's y-z projection
            ab, ac = b[t] - a[t], c[t] - a[t]
            det = ab[:, 1] * ac[:, 2] - ab[:, 2] * ac[:, 1]
            ok = np.abs(det) > 1e-15
            det = np.where(ok, det, 1.0)
            py, pz = y - a[t, 1], z - a[t, 2]
            u = (py * ac[:, 2] - pz * ac[:, 1]) / det
            w = (ab[:, 1] * pz - ab[:, 2] * py) / det
            hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1)
            if not hit.any():
                continue
            xs = np.sort((a[t, 0] + u * ab[:, 0] + w * ac[:, 0])[hit])
            # crossings beyond each grid x: odd = inside
            out[:, j, k] = (len(xs) - np.searchsorted(xs, ax, side="right")) % 2 == 1
    return out


def _outside_coarse(mesh, v, size):
    """fTetWild's background sizing field: (points, tets, edge lengths) on
    a grid 4 elements apart, `size` inside the part and near it, growing
    with distance outside (to _COARSE_OUTSIDE times). Beyond the grid,
    fTetWild uses its (coarse) global edge. None if the part's inside test
    fails (a mesh that is not watertight)."""
    from scipy.spatial import cKDTree

    h = _BG_SPACING * size
    lo, hi = v.min(0) - 2.0 * h, v.max(0) + 2.0 * h
    axes = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    n = [len(a) for a in axes]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    if not getattr(mesh, "is_watertight", True):
        return None
    inside = _inside_grid(np.asarray(mesh.triangles, float), axes).ravel()
    surf = np.vstack([v, np.asarray(mesh.triangles_center)])
    d = np.where(inside, 0.0, cKDTree(surf).query(G)[0])
    # every grid cell the surface passes through, and its neighbours, stays
    # at `size` at all 8 corners, so no element at the surface is coarser
    near = _BG_NEAR * h
    val = np.minimum(size + _BG_GROWTH * np.maximum(d - near, 0.0), _COARSE_OUTSIDE * size)
    # each grid cube as six tetrahedra around its main diagonal (Kuhn)
    i, j, k = np.meshgrid(*(np.arange(m - 1) for m in n), indexing="ij")
    base = (i * n[1] + j) * n[2] + k
    base = base.ravel()
    off = np.array([[a * n[1] * n[2] + b * n[2] + c for a, b, c in corner] for corner in (
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)), ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)))])
    tets = (base[:, None, None] + off[None]).reshape(-1, 4).astype(np.int32)
    x = G[tets]
    neg = np.linalg.det(x[:, 1:] - x[:, :1]) < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    return np.ascontiguousarray(G, np.float64), tets, np.ascontiguousarray(val, np.float64)


def _tetwild(mesh, size):
    """fTetWild's mesh of `mesh`, the same one every time for the same
    surface and settings.

    fTetWild is not reproducible: the same surface comes back with a
    different mesh on every call (4,904 vs 4,920 vertices on a small lug with
    one thread, optimization and simplification off, address randomization
    off; its triangle insertion already differs), and the cross-check's
    peak stress moved 3-8% with it. None of that is reachable from Python,
    so the mesh is kept by a hash of the surface and the settings, and the
    same part is analysed on the same mesh, and reads the same, every time
    after the first."""
    import hashlib

    import pytetwild

    # copies: the binding refuses a read-only array ("incompatible function
    # arguments"), and ascontiguousarray hands a read-only mesh's own back,
    # which failed every tet confirm, the study falling back to voxels
    v = np.array(mesh.vertices, np.float64, order="C", copy=True)
    f = np.array(mesh.faces, np.int32, order="C", copy=True)
    opts = dict(edge_length_abs=float(size), epsilon=TETWILD_EPSILON,
                # its defaults (energy 10, 80 passes) took twice as long for
                # a handful fewer elements under a tenth of regular quality
                stop_energy=50.0, num_opt_iter=20)
    sizing = _outside_coarse(mesh, v, size) if os.environ.get("LOADPATH_TET_SIZING", "1") != "0" else None
    if sizing is not None:
        opts["edge_length_abs"] = float(size) * _COARSE_OUTSIDE
    key = hashlib.sha256(v.tobytes() + f.tobytes() + repr(sorted(opts.items())).encode()
                         + (b"sizing-v1" if sizing is not None else b"")
                         + str(getattr(pytetwild, "__version__", "")).encode()).hexdigest()[:24]
    cache = _tet_cache_dir()
    path = os.path.join(cache, key + ".npz") if cache else None
    if path and os.path.exists(path):
        try:
            with np.load(path) as z:
                return z["pts"].astype(float), z["tets"].astype(np.int64)
        except (OSError, ValueError, KeyError):
            pass
    bg = dict(zip(("bg_vertices", "bg_tets", "bg_values"), sizing)) if sizing is not None else {}
    got = _tetwild_guarded(v, f, opts, bg)
    if got is None and bg:
        # fTetWild went past its memory limit with the sizing field: mesh
        # at the plain edge everywhere (0.55 GB on the robot-arm wrist link, 0.94
        # GB on the upper arm). The result is kept under this key, so the
        # surface goes straight to it next time.
        opts["edge_length_abs"] = float(size)
        got = _tetwild_guarded(v, f, opts, {})
    if got is None:
        raise MemoryError(f"fTetWild needed more than {_mesher_budget() / 1e9:.1f} GB "
                          "(LOADPATH_TET_MESH_MEMORY sets the limit, in GB)")
    pts, tets = got
    pts, tets = np.asarray(pts, float), np.asarray(tets, np.int64)
    x = pts[tets]
    neg = np.linalg.det(x[:, 1:] - x[:, :1]) < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    if path:
        from .shapes import _oldest_out
        try:
            os.makedirs(cache, exist_ok=True)
            tmp_path = path + f".{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp_path, pts=pts, tets=tets.astype(np.int32))
            os.replace(tmp_path, path)
            _oldest_out(cache, 2e9)
        except OSError:
            pass
    return pts, tets


def _mesher_budget() -> float:
    """Bytes fTetWild may use before it is stopped: LOADPATH_TET_MESH_MEMORY
    (GB), else 60% of the machine's memory (study._plan_bytes: past the
    limit the surface is meshed again without the sizing field, a
    different mesh, so the limit must not move run to run), at least 2 GB."""
    env = os.environ.get("LOADPATH_TET_MESH_MEMORY")
    if env:
        return float(env) * 1e9
    from .study import _PLAN_SHARE, _plan_bytes

    plan = _plan_bytes(lambda b: 2e9)   # (what fTetWild usually takes: under 1 GB on the robot arm's parts)
    return max(2e9, 0.6 * plan / _PLAN_SHARE) if plan else 8e9


def _rss(pid: int) -> float | None:
    """Resident bytes of process `pid` (Linux /proc, else ps), or None."""
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) * 1024.0
    except OSError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5, check=False)
        return float(out.stdout.strip()) * 1024.0 if out.stdout.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _tetwild_main(work: str) -> None:
    """Child process entry: mesh `work`/in.npz (v, f, bg_*) with the
    options in `work`/opts.json, write `work`/out.npz (pts, tets)."""
    import json

    import pytetwild

    with np.load(os.path.join(work, "in.npz")) as z:
        arrays = {k: z[k] for k in z.files}
    with open(os.path.join(work, "opts.json")) as fh:
        opts = json.load(fh)
    v, f = arrays.pop("v"), arrays.pop("f")
    # fTetWild leaves files (__tracked_surface.stl, _skipped.*) in the
    # working directory: run it in the scratch one
    os.chdir(work)
    pts, tets = pytetwild.tetrahedralize(v, f, num_threads=os.cpu_count() or 1, **opts, **arrays)
    np.savez(os.path.join(work, "out.tmp.npz"), pts=np.asarray(pts, float), tets=np.asarray(tets, np.int64))
    os.replace(os.path.join(work, "out.tmp.npz"), os.path.join(work, "out.npz"))


def _tetwild_guarded(v, f, opts, bg):
    """fTetWild in a child process under a memory limit (_mesher_budget):
    (pts, tets), or None when it went past the limit and was stopped. A
    mesher that runs away in-process takes the whole study (and on a
    shared box, everything else) down with it; in a child it costs one
    retry. (A plain subprocess, not
    multiprocessing: spawning re-runs the caller's script without a
    __main__ guard.)"""
    import json
    import sys

    budget = _mesher_budget()
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([pkg_parent] + [x for x in [os.environ.get("PYTHONPATH")] if x]))
    with tempfile.TemporaryDirectory() as work:
        np.savez(os.path.join(work, "in.npz"), v=v, f=f, **bg)
        with open(os.path.join(work, "opts.json"), "w") as fh:
            json.dump(opts, fh)
        code = ("import sys; from loadpath.crosscheck import _tetwild_main; "
                "_tetwild_main(sys.argv[1])")
        with open(os.path.join(work, "log.txt"), "wb") as log:
            proc = subprocess.Popen([sys.executable, "-c", code, work], env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        proc.wait(0.5)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    r = _rss(proc.pid)
                    if r is not None and r > budget:
                        return None
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        out = os.path.join(work, "out.npz")
        if proc.returncode != 0 or not os.path.exists(out):
            with open(os.path.join(work, "log.txt"), "rb") as fh:
                err = fh.read().decode(errors="replace").strip().splitlines()[-3:]
            raise RuntimeError(f"fTetWild exited with code {proc.returncode}: {' '.join(err)}")
        with np.load(out) as z:
            return z["pts"], z["tets"]


def _tet_mesh_once(mesh, size, order, algo):
    import gmsh

    with tempfile.TemporaryDirectory() as tmp:
        stl = os.path.join(tmp, "part.stl")
        mesh.export(stl)
        gmsh.initialize(["-noenv"])
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.merge(stl)
            gmsh.model.mesh.removeDuplicateNodes()   # STL repeats every vertex per triangle
            # keep the triangles as given: they already are the exact surface,
            # and the volume mesh grows inward from them
            surfs = gmsh.model.getEntities(2)
            loop = gmsh.model.geo.addSurfaceLoop([s[1] for s in surfs])
            gmsh.model.geo.addVolume([loop])
            gmsh.model.geo.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
            gmsh.option.setNumber("Mesh.MeshSizeMin", size * 0.25)
            gmsh.option.setNumber("Mesh.Algorithm3D", algo)        # 1 Delaunay, 10 HXT
            gmsh.option.setNumber("Mesh.ElementOrder", order)
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)     # mid-nodes on the straight edge: the surface is facets
            gmsh.model.mesh.generate(3)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            pts = coords.reshape(-1, 3)
            index = {int(t): i for i, t in enumerate(tags)}
            types, _, nodes = gmsh.model.mesh.getElements(3)
            n_per, code = (4, 4) if order == 1 else (10, 11)
            k = list(types).index(code)
            tets = np.array([index[int(t)] for t in nodes[k]]).reshape(-1, n_per)
            used = np.unique(tets)
            remap = -np.ones(len(pts), int)
            remap[used] = np.arange(len(used))
            pts, tets = pts[used], remap[tets]
        finally:
            gmsh.finalize()
    return pts, tets


def _supports_on(study, pts, nodes, edges, surf, tol):
    """The study's supports on a quadratic tet mesh: (fixed dof mask,
    [(held nodes, fix, pin or None)], pin spring blocks, held vertices per
    support). A free part (balance.free) is held at three vertices, which its balanced loads leave alone: they are no
    contact, so they come back as no held vertices."""
    if study.balanced:
        from .balance import three_points

        fixed = three_points(pts, surf)
        at = np.nonzero(fixed.any(axis=1))[0]
        whole = np.zeros(3 * len(nodes), bool)
        whole[:fixed.size] = fixed.ravel()
        return whole, [(np.array([i]), tuple(bool(v) for v in fixed[i]), None) for i in at], [], [np.zeros(0, int)]
    # on the quadratic mesh: an edge node is held when both its
    # ends are; per axis as the study says (a sliding support holds one)
    fixed_dof = np.zeros(3 * len(nodes), bool)
    supports, pin_blocks, fixed_nodes = [], [], []
    for i, sup in enumerate(study.supports):
        sh = sup.shape if sup.shape is not None else study.region_shape(sup.region)[0]
        vn = _region_nodes(study, sh, pts, tol, surf)
        if len(vn) == 0:
            raise ValueError(f"supports[{i}] touches no surface node of the part")
        on = np.zeros(len(pts), bool)
        on[vn] = True
        held = np.concatenate([vn, len(pts) + np.nonzero(on[edges[:, 0]] & on[edges[:, 1]])[0]])
        fixed_nodes.append(vn)
        for a in range(3):
            if sup.fix[a]:
                fixed_dof[3 * held + a] = True
        pin = None
        if sup.pin:
            # held radially and along the axis, free to turn about it
            pin = (np.asarray(sh.p0, float), np.asarray(sh.axis, float) / np.linalg.norm(sh.axis))
            d = nodes[held] - pin[0]
            rad = d - (d @ pin[1])[:, None] * pin[1]
            rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-12)
            pin_blocks.append((held, rad[:, :, None] * rad[:, None, :] + np.outer(pin[1], pin[1])[None]))
        supports.append((held, sup.fix, pin))
    return fixed_dof, supports, pin_blocks, fixed_nodes


def _boundary_faces(tets):
    """The mesh's boundary triangles: the faces only one tet owns."""
    f = np.sort(tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3), axis=1)
    uniq, count = unique_rows(f, return_counts=True)
    return uniq[count == 1]


def _boundary_nodes(tets):
    """Vertices on the mesh's boundary: of the faces only one tet owns.
    (A distance to the input surface took 7 s on the motor-mount and misses
    nodes fTetWild leaves inside its envelope.)"""
    return np.unique(_boundary_faces(tets))


def _area_shares(pts, faces, nodes):
    """Each loaded vertex's share of the loaded surface: a third of the
    area of every boundary triangle whose three corners are loaded, so a
    force over a region is a uniform traction whatever the mesh density
    (equal shares per vertex put more force where the mesh is finer).
    Falls back to equal shares where the region holds no whole triangle."""
    w = np.zeros(len(pts))
    if faces is not None and len(faces):
        inside = np.zeros(len(pts), bool)
        inside[nodes] = True
        tri = faces[inside[faces].all(axis=1)]
        if len(tri):
            area = 0.5 * np.linalg.norm(np.cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]]),
                                        axis=1)
            np.add.at(w, tri.ravel(), np.repeat(area / 3.0, 3))
    w = w[nodes]
    if not np.all(w > 0):
        # vertices of the region on no fully loaded triangle (its rim): the
        # smallest share present, so they carry something
        w = np.where(w > 0, w, w[w > 0].min() if np.any(w > 0) else 1.0)
    return w / w.sum()


def _where(shape) -> str:
    """Where a load's region is, for the message that nothing was there: which of 40 loads of a drop it was took an hour to find."""
    try:
        lo, hi = shape.bounds()
        return f", at [{', '.join(f'{0.5 * (a + b):.1f}' for a, b in zip(lo, hi))}]"
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return ""


def _face_shares(pts, faces, shape, tol, most=60):
    """(vertices, shares) of a force spread evenly over the part of the
    surface within `tol` of `shape`, where no vertex is: every triangle is
    sampled and each sample's share goes to its corners by where it lies, so
    force and moment are the traction's own. (The strap of a snap, 1.6 mm of
    it loaded, lay between the vertices of a long flat triangle.)"""
    tri = pts[faces]
    mid, far = tri.mean(axis=1), np.linalg.norm(tri - tri.mean(axis=1)[:, None], axis=2).max(axis=1)
    w = np.zeros(len(pts))
    for k in np.flatnonzero(shape.sdf(mid) <= far + tol):
        n = int(np.clip(np.ceil(2.0 * far[k] / max(tol, 1e-6)), 3, most))
        i, j = (g.ravel() for g in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        i, j = i[i + j < n], j[i + j < n]
        b = np.column_stack([i, j, n - 1 - i - j]) / n + 1.0 / (3 * n)
        on = shape.sdf(b @ tri[k]) <= tol
        area = 0.5 * np.linalg.norm(np.cross(tri[k][1] - tri[k][0], tri[k][2] - tri[k][0]))
        np.add.at(w, faces[k], area / len(b) * b[on].sum(axis=0))
    nodes = np.flatnonzero(w)
    return nodes, w[nodes] / max(w.sum(), 1e-300)


def _region_nodes(study, shape, pts, tol, among=None, drawn_bears=True):
    """The points within `tol` of `shape` (indices). With `among` (the
    surface's nodes), the ones of those; and when a region drawn a little
    off the surface catches none of them at `tol`, at up to three times it
    (_CAPTURE_WIDE elements: what every region was given before).

    Of a keep-out hole's wall, only what the study draws material round (a
    boss) bears, as on the grid (domain._region_nodes, `drawn_bears`): the
    hole running on past it is clearance. Held there too, the SO-ARM101
    forearm's screw-head recesses were clamped and it read SF 4.17 and
    2.00 mm against 2.91 and 2.69 (voxels 2.06 and 2.53)."""
    d = shape.sdf(pts)
    if among is None:
        return np.nonzero(d <= tol)[0]
    for wide in (1.0, 2.0, _CAPTURE_WIDE / _CAPTURE):
        got = among[d[among] <= wide * tol]
        if len(got):
            break
    if len(got) and domain.DRAWN_BEARS and drawn_bears and study is not None and study.preserve \
            and any(shape is r.shape for r in study.keep_out):
        on = got[np.min([r.shape.sdf(pts[got]) for r in study.preserve], axis=0) <= wide * tol]
        if len(on) >= 4:
            return on
    return got


def _clearance_nodes(study, pts, tol):
    """Per goal.clearances entry, the mesh points it covers: every point
    for goal.maxDisplacement (no region), else the points within `tol` of
    its region (a keep-out region: the points lining it), as verify reads
    them on voxels. An entry that reaches no point gets none."""
    def near(region, shape):
        if shape is not None:
            shape, kind = shape, "inline"
        else:
            shape, kind = study.region_shape(region)
        d = shape.sdf(pts)
        return np.nonzero(d <= (2.0 * tol if kind == "keepOut" else tol))[0]

    out = []
    for c in getattr(study.goal, "clearances", None) or []:
        if c.region is None and c.shape is None:
            out.append((np.arange(len(pts)), None))
            continue
        ref = None
        if c.relative_region is not None and c.relative_shape is not None:
            ref = np.intersect1d(near(c.relative_region, None), near(None, c.relative_shape))
        elif c.relative_region is not None or c.relative_shape is not None:
            ref = near(c.relative_region, c.relative_shape)
        out.append((near(c.region, c.shape), ref))
    return out


def _clearance_rows(study, name, pts, u, nodes_per):
    """cases[].clearances on the tets: per entry that applies to case
    `name`, the most any of its points travels (along its direction, when
    it has one), in verify's row shape."""
    rows = []
    from .verify import rigid_relative

    for c, (nodes, ref) in zip(getattr(study.goal, "clearances", None) or [], nodes_per):
        if c.cases and name not in c.cases:
            continue
        if not len(nodes) or (ref is not None and not len(ref)):
            rows.append({"name": c.name, "travel": None, "maxTravel": c.max_travel})
            continue
        d = rigid_relative(pts, u, nodes, ref)
        t = d @ c.direction if c.direction is not None else np.linalg.norm(d, axis=1)
        k = int(np.argmax(t))
        rows.append({"name": c.name, "travel": max(float(t[k]), 0.0), "maxTravel": c.max_travel,
                     "at": [round(float(v), 3) for v in pts[nodes[k]]]})
    return rows


def _load_vectors(study, pts, surf, tol, faces=None, spreads=None, inserts=None, ring_reach=None, ringed=None,
                  banded=None):
    """Per load case: nodal force array (n, 3), and the load node indices.
    `faces`: the boundary triangles, for each vertex's share of a loaded
    surface (equal shares without).

    `spreads` (a list, filled here, one entry per case): None, or for a
    force whose direction is not known (load.direction "any" or "cone") its
    three nodal force arrays along x, y and z, its direction as written and
    the cosine of the cone's half-angle (-1: any direction), as domain.py
    builds them for the grid. The case's own array carries that force as
    written; _worst_directions solves the three and takes the worst.

    `inserts` (a list, filled here): each bearing load's rigid ring
    (insert.py), when the material is soft against steel, on the bore's
    surface nodes within `ring_reach` (mm; the element size) of the bore.

    `ringed` (a set, filled here): (case, load) of each load a ring carries
    whole (no thrust, no moment): its bore is read, not banded
    (domain.BoundaryConditions.case_ring_nodes). `banded` (a list, filled
    here): per case, the nodes of its other loads."""
    from .insert import applies as insert_applies, plan as plan_insert

    rings = inserts is not None and insert_applies(study.material)
    cases = []
    for ci, case in enumerate(study.load_cases):
        f = np.zeros((len(pts), 3))
        nodes_all = []
        spread = None
        for li, ld in enumerate(case.loads):
            if ld.pressure:
                raise ValueError("the tetrahedral cross-check does not apply pressure loads yet")
            shape = ld.shape if ld.shape is not None else study.region_shape(ld.region)[0]
            nodes = _region_nodes(study, shape, pts, tol, surf)
            share = _area_shares(pts, faces, nodes) if len(nodes) else None
            if share is None and faces is not None:
                nodes, share = _face_shares(pts, faces, shape, tol)
            if len(nodes) == 0:
                raise ValueError(f"load in case {case.name!r} touches no surface node of the part"
                                 + (f" (on {ld.region!r})" if ld.region else "") + _where(shape))
            nodes_all.append(nodes)
            if getattr(ld, "mate", None) is not None:
                # through a stiff body: the whole wrench on whatever the part put there (mate.py)
                from .mate import Mated

                part, along = Mated.of(study, ld).forces(pts[nodes], share)
                f[nodes] += part
                if along is not None:
                    basis = [np.zeros((len(pts), 3)) for _ in range(3)]
                    for b, one in zip(basis, along):
                        b[nodes] = one
                    spread = (basis, ld.force / np.linalg.norm(ld.force),
                              -1.0 if ld.direction == "any" else float(np.cos(np.radians(ld.cone))))
                continue
            force = np.asarray(ld.force, float)
            if getattr(ld, "direction", None) is not None and np.any(force):
                # as domain.py: the uncertain force spread evenly, one array per axis
                mag = float(np.linalg.norm(force))
                basis = []
                for a in range(3):
                    b = np.zeros((len(pts), 3))
                    b[nodes, a] = mag * share
                    basis.append(b)
                spread = (basis, force / mag,
                          -1.0 if ld.direction == "any" else float(np.cos(np.radians(ld.cone))))
                f[nodes] += force[None] * share[:, None]
                if rings and ld.distribution == "bearing":
                    # through the ring, solved per direction (insert.RingedSpread)
                    from .domain import _cylinder_of
                    from .insert import plan_spread

                    _cylinder_of(study, ld.region, ld.shape, f"load in case {case.name!r}")
                    wide = _region_nodes(study, shape, pts, max(tol, ring_reach or 0.0), surf)
                    ring = plan_spread(ci, shape, pts[wide], wide, _area_shares(pts, faces, wide), mag, force / mag)
                    if ring is not None:
                        inserts.append(ring)
                force = np.zeros(3)
            if ld.distribution == "bearing":
                # as domain.py: the shaft pushes on the half of the bore facing
                # the force, as a cosine over it
                from .domain import _cylinder_of, bearing_forces

                _cylinder_of(study, ld.region, ld.shape, f"load in case {case.name!r}")
                if np.any(force):
                    fb = bearing_forces(shape, pts[nodes], share, force)
                    if fb is not None:
                        f[nodes] += fb
                        radial = force - (force @ shape.axis) * shape.axis
                        if rings:
                            # the ring bears on the bore the mesh has, which a part or block
                            # made from the grid puts up to an element off the drawn keep-out
                            wide = _region_nodes(study, shape, pts, max(tol, ring_reach or 0.0), surf)
                            ring = plan_insert(ci, shape, pts[wide], wide, _area_shares(pts, faces, wide), force,
                                               bearing_forces(shape, pts[nodes], share, radial)
                                               if np.any(radial) else 0 * pts[nodes])
                            if ring is not None:
                                ring.at = nodes
                                inserts.append(ring)
                                if ringed is not None and abs(force @ shape.axis) <= 1e-9 * np.linalg.norm(force) \
                                        and not np.any(ld.moment):
                                    ringed.add((ci, li))
                        force = np.zeros(3)
            if np.any(force):
                f[nodes] += force[None] * share[:, None]
            if ld.moment is not None and np.any(ld.moment):
                # a couple as a rigid rotation's tractions about the region's centroid
                r = pts[nodes] - share @ pts[nodes]
                m = np.asarray(ld.moment, float)
                j = (share * np.einsum("ij,ij->i", r, r)).sum() * np.eye(3) - (r * share[:, None]).T @ r
                w = np.linalg.solve(j + 1e-9 * np.trace(j) * np.eye(3), m)
                f[nodes] += share[:, None] * np.cross(w, r)
        cases.append((case.name, f, np.unique(np.concatenate(nodes_all))))
        if ringed is not None and spread is not None:
            # a force of unknown direction keeps the fixed pressure (_ringed)
            ringed -= {k for k in ringed if k[0] == ci}
        if banded is not None:
            banded.append(np.unique(np.concatenate(
                [n for li, n in enumerate(nodes_all) if ringed is None or (ci, li) not in ringed]
                or [np.zeros(0, int)])))
        if spreads is not None:
            spreads.append(spread)
    return cases


def _worst_directions(loads, spreads, solve, stress, counted, ringed=None, judge=None):
    """The displacement of every case, a force of unknown direction taken
    in the direction that stresses the part most: (displacements, the loads
    as judged, the directions or None).

    The grid's check judges such a case in its worst direction
    (verify.py, directions.py), and so does the optimizer. This check
    solved it as written only: a drawer pull whose 150 N may come from any
    side read 15 MPa and 0.15 mm here, pulled straight, against 45 MPa and
    0.9 mm on the grid, pulled sideways, and its confirmed safety factor of
    2.7 for 2 was 0.64. Solved here along each axis (and for the rest of
    the case), then combined: the stress is linear in the direction, so the
    worst one is found on the stresses themselves
    (directions.worst_stress_direction, over `counted` vertices).
    `solve(loads)` gives a displacement per load, `stress(us)` the stress
    tensor at the vertices for each. `ringed(ext, us, layout)`: the cases
    whose bearing force goes through a ring ({case: insert.RingedSpread}),
    judged with the contact solved per direction (pushseat.worst_stress,
    read by `judge` where given)."""
    if not any(sp is not None for sp in spreads):
        return solve(loads), loads, [None] * len(loads)
    from .directions import Spread, worst_stress_direction

    ext, layout = [], []
    for (name, f, ln), sp in zip(loads, spreads):
        if sp is None:
            layout.append((len(ext),))
            ext.append((name, f, ln))
            continue
        basis, nominal, _ = sp
        base = f - sum(nominal[a] * basis[a] for a in range(3))
        i0 = None
        if np.abs(base).max() > 1e-9 * max(float(np.abs(f).max()), 1e-300):
            i0 = len(ext)
            ext.append((name, base, ln))
        layout.append((i0, len(ext), len(ext) + 1, len(ext) + 2))
        ext.extend((name, b, ln) for b in basis)
    us = solve(ext)
    rs = ringed(ext, us, layout) if ringed is not None else {}
    need = sorted({i for ci, idx in enumerate(layout) if len(idx) > 1 and ci not in rs for i in idx if i is not None})
    sig = dict(zip(need, stress([us[i] for i in need])))
    out_u, out_l, dirs = [], [], []
    for ci, ((name, f, ln), sp, idx) in enumerate(zip(loads, spreads, layout)):
        if sp is None:
            out_u.append(us[idx[0]])
            out_l.append((name, f, ln))
            dirs.append(None)
            continue
        if ci in rs:
            from .pushseat import worst_stress

            sc = rs[ci]
            n = len(us[idx[1]])
            d, mu, _ = worst_stress(sc, lambda v: stress([np.asarray(v).reshape(n, 3)])[0], counted, judge=judge)
            out_u.append(sc.u(d, mu).reshape(n, 3))
            out_l.append((name, sc.f(d).reshape(n, 3)[: len(f)], ln))
            dirs.append(np.asarray(d, float))
            continue
        basis, nominal, cos_half = sp
        d, _ = worst_stress_direction(Spread(None, None, np.asarray(nominal, float), cos_half),
                                      sig[idx[0]] if idx[0] is not None else None,
                                      [sig[i] for i in idx[1:]], counted)
        u = sum(d[j] * us[i] for j, i in enumerate(idx[1:]))
        g = sum(d[j] * ext[i][1] for j, i in enumerate(idx[1:]))
        if idx[0] is not None:
            u, g = u + us[idx[0]], g + ext[idx[0]][1]
        out_u.append(u)
        out_l.append((name, g, ln))
        dirs.append(np.asarray(d, float))
    return out_u, out_l, dirs


def _seats_on(study, pts, surf, tol, faces):
    """The study's seats (supports[].push) on the tet mesh's vertices:
    [(vertex indices, unit push, area shares)], as domain.py builds them on
    the grid. (Loads go on the vertices too, _load_vectors.)"""
    out = []
    for i, sup in enumerate(study.supports):
        if getattr(sup, "push", None) is None:
            continue
        sh = sup.shape if sup.shape is not None else study.region_shape(sup.region)[0]
        vn = _region_nodes(study, sh, pts, tol, surf, drawn_bears=sup.push != "normal")
        if len(vn) == 0:
            raise ValueError(f"supports[{i}] touches no surface node of the part")
        shares = _area_shares(pts, faces, vn)
        if isinstance(sup.push, str):
            from .domain import seat_groups

            for sub, n in seat_groups(sup.push, pts[vn], sh, f"supports[{i}]"):
                out.append((vn[sub], n, shares[sub] / max(shares[sub].sum(), 1e-300), getattr(sup, "friction", None),
                            None))
            continue
        out.append((vn, np.asarray(sup.push, float), shares, getattr(sup, "friction", None),
                    getattr(sup, "preload", None)))
    return out


def _ringed(loads, spreads, inserts, nodes, solver):
    """`loads` with each bearing load's fixed pressure replaced by its
    rigid ring's (insert.py), solved on `solver`."""
    from .insert import redistribute

    n = len(nodes)
    rhs = []
    for _, f, _ in loads:
        v = np.zeros(3 * n)
        v[: f.size] = np.asarray(f, float).ravel()
        rhs.append(v)
    rhs = redistribute(lambda r: [u.ravel() for u in solver.solve([("", v.reshape(-1, 3), None) for v in r])], rhs,
                       inserts, lambda ci: None if spreads[ci] is not None else ci, 3 * n, nodes)
    return [(name, r.reshape(n, 3)[: len(f)], ln) for (name, f, ln), r in zip(loads, rhs)]


def _spread_rings(spreads, inserts, nodes, solver):
    """_worst_directions' `ringed`: the cases whose bearing force of
    unknown direction goes through a ring (insert.RingedSpread), on
    `solver`."""
    if not any(ins.thrust is not None for ins in inserts):
        return None
    from .directions import Spread
    from .insert import Rings, ringed_spreads

    n = len(nodes)

    def flat(f):
        v = np.zeros(3 * n)
        v[: np.asarray(f).size] = np.asarray(f, float).ravel()
        return v

    def inner(r):
        return [u.ravel() for u in solver.solve([("", v.reshape(-1, 3), None) for v in r])]

    def ringed(ext, us, layout):
        sps = [None if sp is None else Spread(None, None, np.asarray(sp[1], float), sp[2]) for sp in spreads]
        return ringed_spreads(inner, ([flat(e[1]) for e in ext], [flat(u) for u in us]), layout, sps,
                              Rings(inserts, nodes, 3 * n))
    return ringed


def _seated(seats, loads, spreads, nodes, size, E, solver_for, stress, counted, judge=None, inserts=None):
    """The cases solved with the seats pushing (pushseat.py), as the grid's
    check solves them: the seat's force an unknown on patches of the face,
    the patches held by springs for the solves (in the CG's operator,
    _solver's `lowrank`) and the springs taken out again exactly, the
    patches that bear cut finer; a force of unknown direction judged in the
    direction that stresses the part most with the contact solved in each
    (pushseat.worst_stress). Returns (displacements (n, 3) per case, the
    directions or None)."""
    from . import pushseat
    from .directions import Spread

    n = len(nodes)
    # sparse pushes, single-precision answers (pushseat._nz): a seat with
    # friction on a large face is ~300 rows of the mesh's dofs
    ps = pushseat.sparse_pushes(pushseat.patches(seats, nodes, 3 * n))
    ks, _ = pushseat.hold(ps, nodes, size)
    ks = E * ks
    solver = solver_for((ps, ks))
    try:
        rhs, layout, sps = [], [], []
        for (name, f, ln), sp in zip(loads, spreads):
            if sp is None:
                layout.append((len(rhs),))
                rhs.append(f)
                sps.append(None)
                continue
            basis, nominal, cos_half = sp
            base = f - sum(nominal[a] * basis[a] for a in range(3))
            i0 = None
            if np.abs(base).max() > 1e-9 * max(float(np.abs(f).max()), 1e-300):
                i0 = len(rhs)
                rhs.append(base)
            layout.append((i0, len(rhs), len(rhs) + 1, len(rhs) + 2))
            rhs.extend(basis)
            sps.append(Spread(None, None, np.asarray(nominal, float), cos_half))

        def flat(f):
            if hasattr(f, "tocsr"):
                return pushseat._dense(f)
            v = np.zeros(3 * n)
            v[: f.size] = np.asarray(f, float).ravel()
            return v

        def inner(r):
            # a batch at a time, kept in single precision: the pushes' answers are
            # the bulk of the memory, and the CG reads them to 1e-7 anyway
            out = []
            for b0 in range(0, len(r), _BATCH):
                for u in solver.solve([("", flat(v).reshape(-1, 3), None) for v in r[b0:b0 + _BATCH]]):
                    out.append(u.ravel().astype(np.float32))
            return None, out

        # bearing loads through a rigid ring (insert.py), solved with the
        # seats as one contact (insert.SeatedRings), per direction for a
        # force of unknown direction
        rings = None
        if inserts:
            from .insert import Rings

            rings = Rings(inserts, nodes, 3 * n)
        _, us, _, cases = pushseat.solve_cases(inner, [flat(f) for f in rhs], ps, ks, strict=True, xyz=nodes,
                                               layout=layout, spreads=sps, rings=rings)
    finally:
        solver.close()
    out_u, dirs = [], []
    for ci, idx in enumerate(layout):
        if len(idx) == 1:
            out_u.append(np.asarray(us[idx[0]], float).reshape(n, 3))
            dirs.append(None)
            continue
        sc = cases[ci]
        d, mu, _ = pushseat.worst_stress(sc, lambda v: stress([v.reshape(n, 3)])[0], counted, strict=True,
                                          judge=judge)
        out_u.append(sc.u(d, mu).reshape(n, 3))
        dirs.append(np.asarray(d, float))
    return out_u, dirs


# 4-point Gauss rule on a tetrahedron (exact for degree 2: a P2 stiffness
# integrand is degree 2), in barycentric coordinates.
_QA, _QB = 0.5854101966249685, 0.1381966011250105
_QUAD = np.array([[_QA, _QB, _QB, _QB], [_QB, _QA, _QB, _QB], [_QB, _QB, _QA, _QB], [_QB, _QB, _QB, _QA]])
_EDGES = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]])


def _p2_mesh(pts, tets):
    """Quadratic tets on the linear mesh: edge mid-nodes appended after the
    vertices. Returns (nodes, conn10) with conn10 = 4 vertices + 6 edges in
    _EDGES order."""
    e = np.sort(tets[:, _EDGES].reshape(-1, 2), axis=1)
    uniq, inv = unique_rows(e, return_inverse=True)
    mids = 0.5 * (pts[uniq[:, 0]] + pts[uniq[:, 1]])
    conn = np.hstack([tets, len(pts) + inv.reshape(-1, 6)])
    return np.vstack([pts, mids]), conn, uniq


def _grads(nodes, conn):
    """Per element: volume and the constant gradients of the 4 barycentrics."""
    x = nodes[conn[:, :4]]                         # (ne, 4, 3)
    j = (x[:, 1:] - x[:, :1]).transpose(0, 2, 1)   # columns = edge vectors
    jinv = np.linalg.inv(j)                        # rows: grad L1..L3
    g = np.empty((len(conn), 4, 3))
    g[:, 1:] = jinv
    g[:, 0] = -jinv.sum(axis=1)
    vol = np.abs(np.linalg.det(j)) / 6.0
    return vol, g


def _shape_grads(g, lam):
    """Gradients of the 10 P2 shape functions at barycentric point `lam`."""
    ne = len(g)
    d = np.empty((ne, 10, 3))
    for i in range(4):
        d[:, i] = (4.0 * lam[i] - 1.0) * g[:, i]
    for k, (a, b) in enumerate(_EDGES):
        d[:, 4 + k] = 4.0 * (lam[b] * g[:, a] + lam[a] * g[:, b])
    return d


def _b_matrices(d):
    """Strain-displacement matrices (ne, 6, 30) from shape gradients (ne, 10, 3);
    dofs are node-interleaved (u0x, u0y, u0z, u1x, ...)."""
    ne = len(d)
    b = np.zeros((ne, 6, 30))
    for n in range(10):
        dx, dy, dz = d[:, n, 0], d[:, n, 1], d[:, n, 2]
        c = 3 * n
        b[:, 0, c], b[:, 1, c + 1], b[:, 2, c + 2] = dx, dy, dz
        b[:, 3, c], b[:, 3, c + 1] = dy, dx
        b[:, 4, c + 1], b[:, 4, c + 2] = dz, dy
        b[:, 5, c], b[:, 5, c + 2] = dz, dx
    return b


def _elastic(E, nu):
    """6x6 elasticity (engineering shear, the order of fem._VOIGT, which
    _b_matrices shares): isotropic for a Poisson's ratio, transversely
    isotropic about the build direction for a fem.Layered, exactly the
    matrix the voxel verify solves with."""
    from .fem import elastic_c

    return elastic_c(E, nu)


def _node_pattern(conn, n, chunk=200_000):
    """Which nodes share an element: (indptr, indices) of the node graph,
    each row sorted: the pattern of E^T E for the element-node incidence E,
    summed over chunks of elements (a sort of every element's 100 node
    pairs took 73 s on the upper arm; this, a few)."""
    import scipy.sparse as sp

    g = None
    m = conn.shape[1]
    for s0 in range(0, len(conn), chunk):
        cc = conn[s0:s0 + chunk]
        e = sp.csr_matrix((np.ones(cc.size, np.float32), cc.ravel(), np.arange(0, cc.size + 1, m)),
                          shape=(len(cc), n))
        part = (e.T.tocsr() @ e).tocsr()
        part.data[:] = 1.0
        g = part if g is None else ((g + part).tocsr())
        if g is not part:
            g.data[:] = 1.0
    g.sort_indices()
    return g.indptr.astype(np.int64), g.indices.astype(np.int32)


def _scatter(cc, ke, nptr, nind, data):
    """Add element matrices `ke` (ne, 3m, 3m) on nodes `cc` (ne, m) into
    `data` of the dof CSR expanded from the node graph (nptr, nind): row
    3i+c starts at 9 nptr[i] + 3 deg(i) c, and holds node i's deg(i)
    neighbours x 3 components."""
    ne, m = cc.shape
    for e in range(ne):
        for a in range(m):
            i = cc[e, a]
            lo, hi = nptr[i], nptr[i + 1]
            deg = hi - lo
            for b in range(m):
                j = cc[e, b]
                l, h = lo, hi
                while l < h:            # nind[lo:hi] is sorted
                    mid = (l + h) >> 1
                    if nind[mid] < j:
                        l = mid + 1
                    else:
                        h = mid
                off = 3 * (l - lo)
                for ci in range(3):
                    base = 9 * lo + 3 * deg * ci + off
                    for cj in range(3):
                        data[base + cj] += ke[e, 3 * a + ci, 3 * b + cj]


def _eliminate(indptr, indices, data, fixed):
    """Zero the rows and columns of held dofs in a CSR, unit diagonal on
    theirs (in place, without a row index per entry)."""
    for i in range(len(indptr) - 1):
        fi = fixed[i]
        for jj in range(indptr[i], indptr[i + 1]):
            j = indices[jj]
            if fi or fixed[j]:
                data[jj] = 1.0 if (fi and j == i) else 0.0


try:
    import numba as _nb

    _scatter = _nb.njit(cache=True, nogil=True)(_scatter)
    _eliminate = _nb.njit(cache=True, nogil=True)(_eliminate)
except ImportError:  # pragma: no cover - numba is a dependency
    pass


def _threads() -> int:
    """Threads for the confirm's numpy work: LOADPATH_THREADS, else the
    cores this process may use."""
    env = os.environ.get("LOADPATH_THREADS", "").strip()
    try:
        if env:
            return max(1, int(env))
    except ValueError:
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _element_matrices(nodes, cc, c):
    """P2 stiffness matrices (ne, 30, 30) of elements `cc`, elasticity `c`."""
    vol, g = _grads(nodes, cc)
    ke = np.zeros((len(cc), 30, 30))
    for q in _QUAD:
        b = _b_matrices(_shape_grads(g, q))
        ke += np.einsum("eki,kl,elj->eij", b, c, b, optimize=True) * (vol / 4.0)[:, None, None]
    return ke


def _assemble(nodes, conn, E, nu, chunk=20_000, extra=()):
    """Global stiffness, vectorized over elements in chunks (skfem's
    assembly took 117 of 644 s on the wrist yoke), added straight into the
    final CSR: its pattern comes first from the node graph, and each
    chunk's element matrices are scattered into it. (Summing per-chunk COO
    matrices held three to four copies of the matrix at once: 2.07 GB to
    assemble a 0.48 GB matrix on the wrist link, past 15 GB on the upper
    arm.) `extra`: (nodes (k,), blocks (k, 3, 3)) added on the diagonal
    node blocks (pins)."""
    import scipy.sparse as sp

    c = _elastic(E, nu)
    n = len(nodes)
    nptr, nind = _node_pattern(conn, n)
    deg = np.diff(nptr)
    # dof rows: node i's three rows, each 3 deg(i) long
    row_len = np.repeat(3 * deg, 3)
    indptr = np.zeros(3 * n + 1, np.int64)
    np.cumsum(row_len, out=indptr[1:])
    cols3 = (3 * nind[:, None].astype(np.int64) + np.arange(3)).ravel()       # per node row, 3 deg long
    indices = np.empty(indptr[-1], np.int64 if indptr[-1] > np.iinfo(np.int32).max else np.int32)
    for ci in range(3):
        # row 3i+ci = node i's expanded columns; written per node in one go
        pos = (9 * nptr[:-1] + 3 * deg * ci)
        src = 3 * nptr[:-1]
        idx = np.repeat(pos - src, 3 * deg) + np.arange(len(cols3))
        indices[idx] = cols3
    del cols3
    data = np.zeros(len(indices))
    # element matrices on threads (numpy's loops release the GIL), a
    # quarter chunk each; the scatter on every core, rows split among them
    # (tetsolve.scatter). Each entry is summed in element order either way:
    # the same bits as one thread. (The turret's 325k tets: 22.3 s, 15.1.)
    from . import tetsolve
    from .pools import pool

    parts = _threads()
    sub = max(1, -(-chunk // parts))
    with pool(parts) as ex:
        for s0 in range(0, len(conn), chunk):
            cc = np.ascontiguousarray(conn[s0:s0 + chunk], np.int64)
            kes = list(ex.map(lambda a, cc=cc: _element_matrices(nodes, cc[a:a + sub], c), range(0, len(cc), sub)))
            ke = kes[0] if len(kes) == 1 else np.concatenate(kes)
            del kes
            if tetsolve.available():
                tetsolve.scatter(cc, ke, nptr, nind, data)
            else:  # pragma: no cover - numba is a dependency
                _scatter(cc, ke, nptr, nind, data)
    for idx, blocks in extra:
        idx = np.asarray(idx, np.int64)
        _scatter(idx[:, None], np.ascontiguousarray(blocks, np.float64), nptr, nind, data)
    if indices.dtype == np.int32 and indptr[-1] <= np.iinfo(np.int32).max:
        indptr = indptr.astype(np.int32)
    k = sp.csr_matrix((data, indices, indptr), shape=(3 * n, 3 * n))
    k.has_sorted_indices = True
    k.node_graph = (nptr, nind)       # (tetsolve.Blocked: the indices without storing them)
    return k


def _solve(nodes, conn, E, nu, fixed_dof, springs, loads, n_vertices, edges):
    """_solver's answer for `loads`, the solver closed after."""
    solver = _solver(nodes, conn, E, nu, fixed_dof, springs, n_vertices, edges)
    try:
        return solver.solve(loads)
    finally:
        solver.close()


def _solver(nodes, conn, E, nu, fixed_dof, springs, n_vertices, edges, lowrank=None):
    """P2 elasticity by CG with a two-level preconditioner: symmetric
    Gauss-Seidel on the quadratic system, and a coarse correction on the
    linear (vertex-only) problem, Galerkin-projected. (Aggregation AMG on
    the quadratic system itself coarsens its edge nodes badly: on the
    wrist yoke it took 166 iterations directly and 82 this way.) The
    coarse problem is factored once (PARDISO) when the factor fits
    (_coarse_factor), else solved by one V-cycle of node-blocked smoothed
    aggregation AMG with the six rigid-body modes: on the robot-arm upper
    arm 19-21 iterations factored against 65-71. Every load case runs in
    the same CG loop (tetsolve.cg: each its own CG), so one coarse solve
    and one pass over the matrix serve them all, and the Gauss-Seidel goes
    by node colours on every core (tetsolve). The whole native check
    (assembly, solve, stress read) of the upper arm (2.25M dofs, 3 cases):
    126 s against 337; the turret (1.44M dofs): 72 s against 116; the motor
    mount 15 s against 23; the same safety factors to 9 digits.
    `fixed_dof` marks held dofs; `springs` (or None; _pin_springs) is
    added to the stiffness (pins). `lowrank`: (rows (m x 3n), k (m,)), the
    springs sum_j k_j r_j r_j' that hold a seat's patches (pushseat.hold):
    in the operator exactly, and in the smoother as each patch's spring
    spread over its nodes by their shares (the same stiffness against a
    translation; a patch's spring couples nodes of one colour, which the
    coloured sweep cannot take).

    Returns an object with solve(loads) -> displacements (n, 3) per load,
    in batches of BATCH (the CG keeps five copies of every column), and
    close()."""
    import scipy.sparse as sp

    from . import tetsolve

    n = len(nodes)
    fixed_dof = np.asarray(fixed_dof, bool)
    # nodes renumbered by colour (tetsolve.color_order) before assembly, so
    # each colour is a run of rows and the matrix is made once, in order
    q, bounds = tetsolve.color_order(*_node_pattern(conn, n))
    inv = np.empty(n, np.int64)
    inv[q] = np.arange(n)
    qd = (3 * q[:, None] + np.arange(3)).ravel()          # new dof -> old dof
    extra = [(inv[np.asarray(idx, np.int64)], b) for idx, b in (springs or ())]
    lump = []
    if lowrank is not None:
        rows_, kk = lowrank
        from .pushseat import _nz

        for r_, k_ in zip(rows_, kk):
            dof, val = _nz(r_)
            nz = np.unique(dof // 3)
            v = np.zeros((len(nz), 3))
            v[np.searchsorted(nz, dof // 3), dof % 3] = val
            sh = np.linalg.norm(v, axis=1)
            nn = v / np.maximum(sh, 1e-300)[:, None]
            lump.append((inv[nz], k_ * sh[:, None, None] * nn[:, :, None] * nn[:, None, :]))
        extra = extra + lump
    k = _assemble(nodes[q], inv[conn], E, nu, extra=extra)
    # held dofs eliminated in place, not by slicing out the free block (a
    # second copy of the matrix): their rows and columns zeroed and a unit
    # diagonal. With zero load there, CG and the smoother keep them at zero,
    # and every other dof sees exactly the free block.
    _eliminate(k.indptr, k.indices, k.data, fixed_dof[qd])
    free_mask = ~fixed_dof
    exact = _exact_springs(lump, lowrank, fixed_dof[qd], qd, n) if lowrank is not None else None
    direct = _seated_factor(k, exact, len(conn)) if exact is not None else None
    if direct is not None:
        return _direct_solver(direct, n, qd, free_mask, fixed_dof)
    # P1 -> P2 prolongation: vertices copy, edge nodes average their ends
    nv = n_vertices
    rows, cols, vals = [], [], []
    for c in range(3):
        rows.append(3 * np.arange(nv) + c)
        cols.append(3 * np.arange(nv) + c)
        vals.append(np.ones(nv))
        for e in range(2):
            rows.append(3 * (nv + np.arange(len(edges))) + c)
            cols.append(3 * edges[:, e] + c)
            vals.append(np.full(len(edges), 0.5))
    p = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * nv))
    p = (sp.diags(free_mask.astype(float)) @ p).tocsr()
    p.eliminate_zeros()
    used = np.asarray(p.sum(axis=0)).ravel() > 0
    p = p[:, used][qd].tocsr()
    pt = p.T.tocsr()
    # the Galerkin product by blocks of rows: P^T K whole is about as big as
    # K itself (2.5 GB more on the upper arm, the solve's peak)
    a1 = None
    step = max(1, -(-k.shape[0] // 16))
    for r0 in range(0, k.shape[0], step):
        part = (p[r0:r0 + step].T @ (k[r0:r0 + step] @ p)).tocsr()
        a1 = part if a1 is None else a1 + part
    a1 = a1.tocsr()
    # the solve's operators on the node graph, and the matrix's column
    # indices dropped before the coarse factor is made (a third of the
    # matrix: 0.95 GB on the upper arm, room for its factor)
    graph = getattr(k, "node_graph", None)
    op = tetsolve.Blocked((k.data, *graph) if graph is not None else k, bounds)
    del k
    coarse = _coarse_factor(a1, len(conn))
    held = _CG_BYTES_PER_TET * len(conn) + (getattr(getattr(coarse, "factor", None), "bytes", None) or 0.0)
    if coarse is None:
        cn = np.nonzero(used)[0]
        blocked = a1.shape[0] % 3 == 0 and np.all(np.bincount(cn // 3, minlength=nv)[np.unique(cn // 3)] == 3)
        # seeded (fem.amg_solver): pyamg draws its setup from np.random
        from .fem import amg_solver

        ml = amg_solver(a1.tobsr(blocksize=(3, 3)) if blocked else a1,
                        B=_rigid_modes(nodes[cn // 3], cn % 3), coarse_solver="splu", max_coarse=3000)

        def coarse(c1):
            out = np.empty_like(c1)
            for j in range(c1.shape[1]):
                out[:, j] = ml.solve(np.ascontiguousarray(c1[:, j]), maxiter=1, cycle="V", tol=1e-12)
            return out
    del a1
    mv = op.mv
    from .study import _available_bytes
    if lowrank is not None:
        # the operator is the stiffness with the patches' springs exactly:
        # the matrix's lumped ones out, the rank-one ones in (rows on held
        # dofs left out, as the elimination leaves them)
        lumped, rows, lr_k = exact

        def mv(x):
            return op.mv(x) - lumped @ x + rows.T @ (lr_k[:, None] * (rows @ x))
    # the smoother in single precision (half the bytes to read, and the
    # sweeps go at the memory's pace); the CG's own product, the coarse
    # solve, what it leaves, the sums and the stopping test in double: the
    # same iterations, 21, on the fastened wall bracket's 539k dofs and 16
    # patch loads, 22.7 s before and 13.1 after (4-core cloud box)
    op1 = op.single() if getattr(coarse, "spare", False) else op
    dt = op1.data.dtype

    def precond(r):
        # one symmetric sweep each side: 106 iterations at 0.17 s beat two
        # sweeps' 82 at 0.28 s (wrist yoke)
        r1 = r.astype(dt)
        x = np.zeros_like(r1)
        op1.sgs(x, r1, zero=True)
        x = x + p @ coarse(pt @ (r1 - op1.mv(x)))
        # in double: on a slender part the coarse correction is nearly all
        # of x and K x cancels; in single a 1000:2:1 bar took 52 iterations
        # for 32
        r1 = (r - op.mv(x)).astype(dt)
        d = np.zeros_like(r1)
        op1.sgs(d, r1, zero=True)
        x += d
        return x

    def solve(loads):
        out, b0 = [], 0
        while b0 < len(loads):
            # as many columns at once as the check's own budget has left, and half of what is free now: each comes out
            # as a CG of its own would give it. (Free memory alone is no bound: another search's check reads the same
            # free bytes, and a shelf bracket's 390k tets held 8.6 GB of a budget of 6.0.)
            free = _available_bytes()
            column = _VECTORS * 8 * len(qd)
            wide = _CG_COLUMNS + max(0.0, memory_budget() - held) / column
            wide = int(np.clip(min(wide, 0.5 * free / column) if free else wide, 1, _BATCH))
            some = loads[b0:b0 + wide]
            b0 += len(some)
            b = np.empty((len(qd), len(some)))
            for j, (_n, f, _) in enumerate(some):
                fn = np.zeros((n, 3))
                fn[: len(f)] = f
                b[:, j] = np.where(free_mask, fn.ravel(), 0.0)[qd]
            # 1e-7 is six digits of stress; 1e-9 cost a third more iterations
            x, _its = tetsolve.cg(b, precond, mv, rtol=1e-7, maxiter=2000)
            for j in range(x.shape[1]):
                u = np.empty(3 * n)
                u[qd] = x[:, j]
                u[fixed_dof] = 0.0
                out.append(u.reshape(n, 3))
        return out

    def close():
        fac = getattr(coarse, "factor", None)
        if fac is not None:
            fac.close()           # its gigabyte back before the stress read

    from types import SimpleNamespace

    return SimpleNamespace(solve=solve, close=close)


# load columns the CG takes at once, at most, and the vectors of the mesh's dofs each one holds there with its
# preconditioner (measured: a puck half of 0.8 mm walls, 2.3M dofs, went from 5.2 to 9.2 GB on 16)
_BATCH = 16
_VECTORS = 14


def _exact_springs(lump, lowrank, held_q, qd, n):
    """(lumped, rows, k) on the colour-ordered dofs: the seats' springs as
    _solver lumps them into the matrix (a sparse matrix) and exactly (rows
    r_j, springs k_j: sum_j k_j r_j r_j'), held dofs left out of both."""
    import scipy.sparse as sp

    free_q = (~held_q).astype(float)
    rr, cc_, vv = [], [], []
    for idx, blk in lump:
        dof = (3 * idx[:, None] + np.arange(3)).ravel()
        rr.append(np.repeat(dof, 3))
        cc_.append((3 * idx[:, None, None] + np.zeros((1, 3, 1), np.int64) + np.arange(3)[None, None, :]).ravel())
        vv.append(blk.ravel())
    lumped = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc_))), shape=(3 * n, 3 * n))
    lumped = (sp.diags(free_q) @ lumped @ sp.diags(free_q)).tocsr()
    from .pushseat import _rows

    rows = (sp.csr_matrix(_rows(lowrank[0]))[:, qd] @ sp.diags(free_q)).tocsr()
    return lumped, rows, np.asarray(lowrank[1], float)


def _seated_factor(k, exact, n_tets):
    """One PARDISO factor of a seated part's stiffness with its patches'
    springs exactly (k - lumped + R' diag(k) R), or None where PARDISO is
    missing or the factor does not fit (_coarse_factor's budget). A seated
    check solves a column per seat patch, twice more as the bearing patches
    are cut finer (pushseat.solve_cases): ~100 right-hand sides on the
    pegboard hammer holder's 478k dofs, 16 CG iterations each, 160 s; one
    factor is 10 s and the hundred solves 30 s."""
    import scipy.sparse as sp

    from . import macfactor
    from .nonlinear import _have_pardiso, _Pardiso
    from .study import _available_bytes

    def declined(why):
        # said once, where the next reader looks: a seated check that goes to CG runs a solve per seat patch
        # (1,050 s on the syringe carriage's guide-rod seats)
        import sys

        print(f"seated tet check: no factor ({why}); CG, one solve per seat patch ({exact[1].shape[0]} patch rows, "
              f"{k.shape[0]} dofs)", file=sys.stderr, flush=True)

    if not (_have_pardiso() or macfactor.usable()) or os.environ.get("LOADPATH_TET_SEATED", "") == "cg":
        declined("no PARDISO" if not (_have_pardiso() or macfactor.usable()) else "LOADPATH_TET_SEATED=cg")
        return None
    lumped, rows, lr_k = exact
    room = memory_budget() - _BYTES_PER_TET * n_tets
    free = _available_bytes()
    if free:
        room = min(room, 0.85 * free)
    if room <= 0:
        declined(f"room {room / 1e9:.1f} GB: budget {memory_budget() / 1e9:.1f} GB less the mesh, free {(free or 0) / 1e9:.1f} GB")
        return None
    if _have_pardiso() and _Pardiso.least_bytes(k) > room:
        # said before the matrix with the springs in is made: a second copy (1.6 GB at 1.7M dofs)
        declined(f"the factor does not fit {room / 1e9:.1f} GB: {_Pardiso.least_bytes(k) / 1e9:.1f} GB at the least")
        return None
    a = (k - lumped + rows.T @ sp.diags(lr_k) @ rows).tocsr()
    try:
        return _Pardiso(a, budget=room) if _have_pardiso() else macfactor.factor(a, budget=room)
    except (MemoryError, RuntimeError) as exc:
        declined(f"the factor does not fit {room / 1e9:.1f} GB: {type(exc).__name__}")
        return None


def _direct_solver(fac, n, qd, free_mask, fixed_dof):
    """_solver's solve/close on a factor (_seated_factor)."""
    from types import SimpleNamespace

    def solve(loads):
        out = []
        for b0 in range(0, len(loads), _BATCH):
            fs = []
            for _n, f, _ in loads[b0:b0 + _BATCH]:
                fn = np.zeros((n, 3))
                fn[: len(f)] = f
                fs.append(np.where(free_mask, fn.ravel(), 0.0)[qd])
            x = np.asarray(fac.solve(np.ascontiguousarray(np.stack(fs, axis=1)))).reshape(len(qd), -1)
            for j in range(x.shape[1]):
                u = np.empty(3 * n)
                u[qd] = x[:, j]
                u[fixed_dof] = 0.0
                out.append(u.reshape(n, 3))
        return out

    return SimpleNamespace(solve=solve, close=fac.close)


def _coarse_factor(a1, n_tets):
    """The coarse problem's solve (block of right-hand sides -> block) by
    one PARDISO factor, or None when PARDISO is not installed or cannot
    factor it, or when the factor does not fit beside the rest of the solve
    in the tet solve's memory_budget (the machine's, so the choice, and the
    answer's last digits, are the same run to run) or in what is free now.
    Upper arm: 311k dofs, 1.3 GB, 3 s; AMG's setup took 16 s."""
    from . import macfactor
    from .nonlinear import _have_pardiso, _Pardiso
    from .study import _available_bytes

    if not (_have_pardiso() or macfactor.usable()) or os.environ.get("LOADPATH_TET_COARSE", "") == "amg":
        return None
    room = memory_budget() - _CG_BYTES_PER_TET * n_tets
    free = _available_bytes()
    if free:
        room = min(room, 0.85 * free)
    if room <= 0:
        return None
    fac = None
    for single in (False, True):
        # single precision where double does not fit: half the factor's
        # numbers. Not by choice: on a slender part the coarse system's
        # conditioning takes its digits (a 200:6:3 bar: 54 iterations for
        # 17). No refinement either way: a preconditioner's solve is good
        # to 1e-12 without, in under half the time
        try:
            fac = (_Pardiso(a1, budget=room, single=single, refine=False) if _have_pardiso()
                   else macfactor.factor(a1, budget=room))
            break
        except MemoryError:
            continue
        except RuntimeError:
            return None
    if fac is None:
        return None

    def solve(c1):
        return np.asarray(fac.solve(c1)).reshape(c1.shape)
    solve.factor = fac
    solve.spare = (getattr(fac, "bytes", None) or 0.0) <= room - _SINGLE_BYTES_PER_TET * n_tets
    return solve


# a pin's stiffness per node, per unit modulus times element size, radially
# and along the axis: stiff against the elements' own (about E h), not so
# stiff that CG notices
_PIN_STIFFNESS = 1e3


def _pin_springs(blocks, e_h, n):
    """Pin stiffness as (nodes, 3x3 blocks) for _assemble's `extra`, or None."""
    if not blocks:
        return None
    return [(idx, b * (_PIN_STIFFNESS * e_h)) for idx, b in blocks]


def _rigid_modes(xyz, comp):
    """The six rigid-body modes of the free dofs, the near-null space AMG
    needs to coarsen elasticity well."""
    n = len(comp)
    b = np.zeros((n, 6))
    for c in range(3):
        b[comp == c, c] = 1.0
    x, y, z = xyz.T
    # rotations about x, y, z: (0,-z,y), (z,0,-x), (-y,x,0)
    b[comp == 1, 3], b[comp == 2, 3] = -z[comp == 1], y[comp == 2]
    b[comp == 0, 4], b[comp == 2, 4] = z[comp == 0], -x[comp == 2]
    b[comp == 0, 5], b[comp == 1, 5] = -y[comp == 0], x[comp == 1]
    return b


# Where an element's stress is sampled for the average: the centroids of the
# eight tetrahedra its edge midpoints cut it into (barycentric), an eighth
# of its volume each. A quadratic element's stress is linear inside it, so
# these carry it exactly; eight of them put samples about half an element
# apart, enough for a ball one element across to hold a few dozen.
def _subtet_centroids():
    v = np.eye(4)
    m = {(i, j): 0.5 * (v[i] + v[j]) for i in range(4) for j in range(i + 1, 4)}
    sub = [[v[0], m[0, 1], m[0, 2], m[0, 3]], [v[1], m[0, 1], m[1, 2], m[1, 3]],
           [v[2], m[0, 2], m[1, 2], m[2, 3]], [v[3], m[0, 3], m[1, 3], m[2, 3]],
           [m[0, 1], m[0, 2], m[0, 3], m[1, 3]], [m[0, 1], m[0, 2], m[1, 2], m[1, 3]],
           [m[0, 2], m[0, 3], m[1, 3], m[2, 3]], [m[0, 2], m[1, 2], m[1, 3], m[2, 3]]]
    return np.array([np.mean(q, axis=0) for q in sub])


_SAMPLES = _subtet_centroids()

# How far apart the points stress is read at may lie, in averaging radii: 0.36 is eight an element at 1.5 mm for
# PA12's 0.86 mm. Elements fine enough for that carry one each, their mean (a quadratic element's stress is linear).
_SPACING = 0.4


def _samples(pts, conn, radius):
    """(barycentric points an element's stress is read at, where they are, their volumes), element-major."""
    x = pts[conn[:, :4]]
    vol = np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6.0
    lams = np.full((1, 4), 0.25) if vol.mean() ** (1.0 / 3.0) <= _SPACING * radius else _SAMPLES
    return lams, np.einsum("sk,ekd->esd", lams, x).reshape(-1, 3), np.repeat(vol / len(lams), len(lams))


# The least radius the stress is averaged over, in element sizes: half an
# element, the spacing of a quadratic mesh's nodes. Below it the "average"
# is one element's own value again, which is the mesh's, not the part's.
_RESOLVED = 0.5


# Spacing of the grid a section's thickness is measured on (sectionread, reading.Wide), in averaging radii. It
# belongs to the material and not to the mesh: at 0.8 of the element it moved a truss beam's safety factor from
# 1.86 to 1.28 on one mesh. The elements are sampled every 0.22 of their edge, and the radius is at least half of one.
_CELL = 0.7


# The most of a section the stress is averaged over, in section thicknesses:
# 4/9. Averaging gives a bending member the support a stress gradient gives
# it (the surface reads 3/8 radius x gradient lower, so a member of
# thickness t in pure bending reads 1 / (1 - 3 r / 4 t) stronger than one
# pulled), and no section gains more than its fully plastic moment over
# its first-yield one, 1.5 for a rectangle: 3 r / 4 t <= 1/3. Without the
# limit a 1 mm blade read over 0.86 mm had its bending stress averaged
# away across its whole thickness.
_SECTION_SHARE = 4.0 / 9.0


def reading_radius(material, size: float, thinnest: float | None = None) -> tuple:
    """(radius in mm of the ball stress is averaged over, why): the
    material's own length (failure.material_length), no less than the mesh
    resolves (_RESOLVED elements), and no more than _SECTION_SHARE of the
    thinnest member (`thinnest`, mm) when that is given."""
    from .failure import material_length

    own, source, quality = material_length(material)
    radius, of = own, "material"
    why = {"materialLength": own, "source": source, "quality": quality}
    # a bending member's averaged reading is its outer-fibre stress less
    # 3 r / 4 t of it; past r = 4/9 t that support would exceed 1.5, the
    # most a rectangular section gains between first yield and collapse
    if thinnest and radius > _SECTION_SHARE * thinnest:
        radius, of = _SECTION_SHARE * float(thinnest), "section"
        why["thinnestMember"] = float(thinnest)
    if radius < _RESOLVED * size:
        radius, of = _RESOLVED * size, "mesh"
    why.update(radius=radius, of=of)
    return radius, why


def stress_radius(study: Study, size: float) -> tuple:
    """reading_radius for a study: its material, and the thinnest member its
    design may have (minMember)."""
    return reading_radius(study.material, size, getattr(study, "min_member", None) or None)


def stress_reach(study: Study):
    """(L, why): the length reading.Wide reads a printed glassy polymer's
    stress over (failure.fracture_length), when it is longer than the short
    ball stress_radius gives; None otherwise. LOADPATH_STRESS_REACH=0 turns
    it off (the short ball alone)."""
    import os

    if os.environ.get("LOADPATH_STRESS_REACH", "") == "0":
        return None
    from .failure import fracture_length

    got = fracture_length(study.material, getattr(study, "process", None))
    if got is None:
        return None
    return got[0], {"fractureLength": got[0], "source": got[1], "quality": got[2]}


def _averaged_stress(nodes, conn, us, E, nu, n_vertices, radius, chunk=50_000, reach=None, caps=None,
                     cell=None, wide=None, section=None):
    """Per displacement field in `us`: the stress tensor at each vertex
    (n_vertices, 6), averaged over the material within `radius` of it.

    The stress that is read against strength (failure.MATERIAL_LENGTH says
    why a material answers to an average and not to a point). It is also
    what makes the reading the part's and not the mesh's: the nodal peak
    next to a re-entrant corner or the rim of a held face grows without
    limit as the mesh is refined and moves with every remesh (the robot-arm
    wrist yoke's read 31, 44 and 71 MPa at its hub's rim on three meshes of
    one surface), while the integral of the same field over a fixed ball is
    finite and converges (11.1, 11.3, 11.4 MPa there).

    The ball is cut by the part's surface on its own, because only material
    is sampled: each element's stress at its _samples, weighted by their
    share of its volume. On a smooth field of gradient g (MPa/mm) a
    surface point reads 3/8 radius x g below its own value, which is the
    support a bending member has over a pulled one."""
    from scipy.spatial import cKDTree

    c = _elastic(E, nu)
    pts = nodes[:n_vertices]
    lams, xs, _ = _samples(pts, conn, radius)
    ns = len(lams)
    from . import tetsolve

    if tetsolve.available():
        w, sigs = tetsolve.stress_samples(nodes, conn, us, c, lams, _EDGES)
    else:  # pragma: no cover - numba is a dependency
        w = np.empty(len(conn) * ns)
        sigs = [np.empty((len(conn) * ns, 6)) for _ in us]
        for s0 in range(0, len(conn), chunk):
            cc = conn[s0:s0 + chunk]
            vol, g = _grads(nodes, cc)
            w[s0 * ns:(s0 + len(cc)) * ns] = np.repeat(np.abs(vol) / ns, ns)
            ues = [np.asarray(u).reshape(-1, 3)[cc].reshape(len(cc), 30) for u in us]
            for k, lam in enumerate(lams):
                cb = np.einsum("kl,eli->eki", c, _b_matrices(_shape_grads(g, lam)), optimize=True)
                for sig, ue in zip(sigs, ues):
                    sig[s0 * ns + k:(s0 + len(cc)) * ns:ns] = np.einsum("eki,ei->ek", cb, ue)
    import scipy.sparse as sp

    pairs = cKDTree(pts).sparse_distance_matrix(cKDTree(xs), radius, output_type="coo_matrix")
    a = sp.csr_matrix((w[pairs.col], (pairs.row, pairs.col)), shape=(len(pts), len(xs)))
    tot = np.asarray(a.sum(axis=1)).ravel()
    # (a vertex whose ball holds no sample, at a needle's tip: the nearest one)
    lone = np.nonzero(tot <= 0)[0]
    if len(lone):
        j = cKDTree(xs).query(pts[lone])[1]
        a = (a + sp.csr_matrix((w[j], (lone, j)), shape=a.shape)).tocsr()
        tot[lone] = w[j]
    out = [np.asarray(a @ sig) / tot[:, None] for sig in sigs]
    if reach is not None and reach > 1.25 * radius:
        # the material's own critical distance, over an ellipsoid the section
        # limits (reading.Wide): `wide` (a dict) keeps it for the next call
        from .reading import Wide

        if wide is None or "w" not in wide:
            wd = Wide(pts, xs, w, cell or radius, reach, radius, caps)
            if wide is not None:
                wide["w"] = wd
        else:
            wd = wide["w"]
        out = [wd.refine(o, sig) for o, sig in zip(out, sigs)]
    if section is not None:
        # inside the contact band, what the section carries (sectionread.py)
        from .sectionread import put

        out = [put(o, section, sig) for o, sig in zip(out, sigs)]
    return out


def _equivalent(sig, ratio, raster=None):
    """failure.equivalent_stress, and for a one-direction raster (`raster`
    = (unit normal to the lines, across-line strength over along-line)) the
    tension across the lines over that fraction where it is higher: the
    roads part from each other, as verify.py's reading (am.raster_normal,
    am.raster_across; the same fraction, so both checks judge the same
    printed part)."""
    from .failure import equivalent_stress

    eq = equivalent_stress(sig, ratio)
    if raster is None:
        return eq
    n, frac = np.asarray(raster[0], float), float(raster[1])
    mm = np.outer(n, n)[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]] * np.array([1, 1, 1, 2, 2, 2])
    return np.maximum(eq, np.maximum(np.asarray(sig) @ mm, 0.0) / frac)


def _read_stress(nodes, conn, us, E, nu, n_vertices, radius, normal=None, ratio=1.0,
                 shear_ratio=float(np.sqrt(3.0)), raster=None, **kw):
    """Per displacement field: (u, equivalent stress at the vertices), and
    with `normal` (the build direction, unit) the layer bond's equivalent
    stress too, each from the stress averaged over `radius`
    (_averaged_stress; failure.equivalent_stress and failure.bond_stress)."""
    from .failure import bond_stress, equivalent_stress

    out = []
    from .reading import short_of

    for u, sig in zip(us, _averaged_stress(nodes, conn, us, E, nu, n_vertices, radius, **kw)):
        row = (u, _equivalent(sig, ratio, raster))
        if normal is not None:
            # (the layer bond over the short ball: reading.Read)
            row += (bond_stress(short_of(sig), normal, shear_ratio)[0],)
        out.append(row)
    return out


# How far outside a region a surface node may sit and still be loaded or
# held by it, in element sizes, and (_CAPTURE_WIDE) what it is widened to
# for a region that catches nothing at that.
_CAPTURE = 0.2
_CAPTURE_WIDE = 0.6


def _capture_tolerance(mesh, size: float) -> float:
    """How far outside a support's or a load's region a surface node still
    belongs to it, mm: what the mesh's surface may be off the part's by
    (twice fTetWild's envelope), and no less than a fifth of an element.

    It was 0.6 elements (0.9 mm at the default size), which held a ring of
    the part beyond every support, one row of nodes wide where the mesh
    happened to put a row there and none where it did not: the robot-arm
    wrist yoke, held at one hub, deflected 0.284 to 0.308 mm on six meshes
    of one surface (8%); at this tolerance 0.323 to 0.327 (1%)."""
    diag = float(np.linalg.norm(np.ptp(np.asarray(mesh.vertices, float), axis=0)))
    return max(2.0 * TETWILD_EPSILON * diag, _CAPTURE * size)


def _inward(pts, tets, idx, radius):
    """(len(idx), 3): the inward unit normal at the vertices `idx`, the mean over the surface within `radius` of the
    nearest point of it."""
    from scipy.spatial import cKDTree

    f = np.sort(tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3), axis=1)
    _, first, count = unique_rows(f, return_index=True, return_counts=True)
    first = first[count == 1]
    faces, inside = f[first], pts[tets.ravel()[first]]      # (each face with the corner of its tet across from it)
    x = pts[faces]
    a = 0.5 * np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    a *= np.sign(np.einsum("ij,ij->i", a, inside - x[:, 0]))[:, None]
    surf = np.unique(faces)
    at = pts[surf[cKDTree(pts[surf]).query(pts[idx])[1]]]
    c = x.mean(axis=1)
    near = cKDTree(at).sparse_distance_matrix(cKDTree(c), radius, output_type="coo_matrix")
    n = np.stack([np.bincount(near.row, a[near.col, d], len(idx)) for d in range(3)], axis=1)
    size = np.linalg.norm(n, axis=1)
    lone = size < 1e-12
    if lone.any():
        n[lone] = a[cKDTree(c).query(at[lone])[1]]
        size[lone] = np.linalg.norm(n[lone], axis=1)
    return n / np.maximum(size, 1e-300)[:, None]


def _band_section(nodes, conn, n_vertices, band, cell, radius, reach, held, near_held):
    """sectionread.SectionRead at the vertices `band` (indices), on the points and
    weights _averaged_stress samples the elements at."""
    from .sectionread import SectionRead

    pts = nodes[:n_vertices]
    _, xs, w = _samples(pts, conn, radius)
    return SectionRead(pts, band, xs, w, cell, radius, reach, held=held, near_held=near_held,
                       normals=_inward(pts, conn[:, :4], band, radius))


def _held_distance(study, pts, skip=()):
    """Each point's distance (mm, signed) to the nearest region a support
    or a load of any case is applied over: the regions as the study draws
    them, not the nodes a mesh happened to put in them. Loads (case, load)
    in `skip` (a ring's solved contact) are not counted."""
    from .shapes import sdf_each

    on = list(study.supports) + [ld for ci, case in enumerate(study.load_cases) for li, ld in enumerate(case.loads)
                                 if (ci, li) not in skip]
    d = np.full(len(pts), np.inf)
    for _, di in sdf_each([r.shape if r.shape is not None else study.region_shape(r.region)[0] for r in on], pts):
        d = np.minimum(d, di)
    return d


def crosscheck(study: Study, mesh, size: float | None = None, contact_band: float | None = None,
               backend: str = "native", mesher: str | None = None) -> dict:
    """Independent analysis of `mesh` (trimesh) under the study's cases.
    Returns {safetyFactor, cases: [{name, peakStress, peakAt, deflection}],
    nodes, elements, seconds, timings, backend, mesher}.

    backend: "native" (P2 here), "ccx" (CalculiX), or "both" on the same
    mesh: then the native result carries `calculix` (CalculiX's) and
    `agreement` (CalculiX / native per case). Supports hold the axes the
    study gives them (`fix`), and pins hold radially and axially.
    mesher: "stuff" (default, stuffing.py), "tetwild" or "gmsh"."""
    t0 = time.time()
    asked = size or element_size(study)
    # an explicit size is the caller's; the default is coarsened to fit memory
    size = asked if size else fit_size(float(mesh.volume), asked)
    pts, tets = _tet_mesh(mesh, size, mesher=mesher)
    with _turn(len(tets), seated=any(getattr(s, "push", None) is not None for s in study.supports)):
        return _checked(study, mesh, asked, size, pts, tets, contact_band, backend, mesher, t0)


def _checked(study, mesh, asked, size, pts, tets, contact_band, backend, mesher, t0) -> dict:
    """crosscheck on its mesh (`t0`: when it began to make it)."""
    timings = {"mesh": time.time() - t0}
    from .shells import as_landed
    mat = study.material
    study = as_landed(study, mesh)
    # the voxel verify's elasticity and bond check (verify.py), so both read
    # a layered part the same way
    el = study.elastic(mat)
    proc = study.process
    from .failure import bond_shear_ratio, compression_ratio

    m_c = compression_ratio(mat)[0]
    shear_ratio = bond_shear_ratio(proc) if proc is not None else float(np.sqrt(3.0))
    normal, interlayer = None, 1.0
    if proc is not None and proc.build not in (None, "auto") and proc.interlayer < 1.0:
        from .am import build_vector

        normal = build_vector(proc.build)
        normal = normal / np.linalg.norm(normal)
        interlayer = float(proc.interlayer)
    raster = None
    if proc is not None:
        from .am import raster_across, raster_normal

        n_r = raster_normal(proc)
        if n_r is not None:
            raster = (n_r, raster_across(proc))
    # one thinnest member, the distance a contact's own peak dies out over (St Venant), and the study's own
    # (study.contact_band): tied to the element, a finer mesh would read nearer the support's rigid edge
    band = contact_band if contact_band is not None else 2.0 * element_size(study)
    from scipy.spatial import cKDTree
    bfaces = _boundary_faces(tets)
    surf = np.unique(bfaces)
    tol = _capture_tolerance(mesh, size)
    spreads, inserts, ringed, banded = [], [], set(), []
    loads = _load_vectors(study, pts, surf, tol, bfaces, spreads, inserts, ring_reach=size, ringed=ringed,
                          banded=banded)
    # the bores a ring's solved contact bears on are read, on the native
    # solve that solves it (CalculiX here takes the fixed pressure)
    if backend != "native" or not inserts:
        banded, ringed = [l[2] for l in loads], set()

    t1 = time.time()
    nodes, conn, edges = _p2_mesh(pts, tets)
    fixed_dof, supports, pin_blocks, fixed_nodes = _supports_on(study, pts, nodes, edges, surf, tol)
    fixed_nodes = np.unique(np.concatenate(fixed_nodes))
    _all_held(pts, tets, fixed_nodes if len(fixed_nodes) else np.concatenate([h for h, *_ in supports]), loads, size)
    if study.balanced:
        from .balance import at_rest, own_shape, tet_mass
        mass = tet_mass(pts, tets)
        loads = [(n, at_rest(n, f, pts, mass), *rest) for n, f, *rest in loads]
    weight = _weight(study, pts, tets)
    if weight is not None:
        loads = [(n, f + weight, *rest) for n, f, *rest in loads]
    contact = np.unique(np.concatenate([fixed_nodes] + banded))
    # Left out of the peak: within `band` of a region a load or a support is
    # applied over, measured to the region as drawn. (It was measured to the
    # nodes the mesh put in the region, and those move a whole element from
    # one mesh to the next: the edge of the band moved with them, across the
    # steepest stress in the part.) A region can reach deep into the part,
    # away from the surface it acts on; only what is also near a loaded or
    # held node is left out.
    # As a level set (positive = counted), so the peak can be read on the
    # band's edge itself, between nodes: a hot spot the edge passes through
    # (the root of a loaded boss, 3.5 mm from it on the wrist yoke) read
    # 10.8 or 11.4 MPa as a node did or did not fall just outside.
    level = np.maximum(_held_distance(study, pts, ringed) - band,
                       cKDTree(pts[contact]).query(pts)[0] - (band + size) if len(contact) else np.inf)
    far = level > 0
    cut = edges[far[edges[:, 0]] != far[edges[:, 1]]]
    cut_t = level[cut[:, 0]] / (level[cut[:, 0]] - level[cut[:, 1]])
    cut_x = pts[cut[:, 0]] + cut_t[:, None] * (pts[cut[:, 1]] - pts[cut[:, 0]])

    def peak_of(field):
        """(value, where) of the largest `field` (per vertex) over the
        counted region: at a counted vertex, or on the band's edge."""
        i = int(np.argmax(np.where(counted, field, -np.inf))) if counted.any() else int(np.argmax(field))
        best, at = float(field[i]), pts[i]
        if len(cut):
            on_edge = field[cut[:, 0]] + cut_t * (field[cut[:, 1]] - field[cut[:, 0]])
            j = int(np.argmax(on_edge))
            if on_edge[j] > best:
                best, at = float(on_edge[j]), cut_x[j]
        return best, at

    radius, reading = stress_radius(study, size)
    cell = _CELL * radius
    clear_nodes = _clearance_nodes(study, pts, tol)

    got = stress_reach(study)
    reach = got[0] if got is not None else None
    from .reading import ring_caps

    ring_cap = ring_caps(inserts, pts) if reach is not None else None
    wide_cache = {}
    # In the band the contact's peak is left out and the section is read (sectionread.py). The vertices an edge
    # joins to the counted ones keep their own stress: the peak on the band's edge is read between the two.
    inner = ~far
    if len(cut):
        inner[cut.ravel()] = False
    section = _band_section(nodes, conn, len(pts), np.nonzero(inner)[0], cell, radius, reach,
                            nodes[fixed_nodes], band + size)
    counted = far | section.has

    def stress_of(us):
        return _averaged_stress(nodes, conn, us, mat.E, el, len(pts), radius, reach=reach, caps=ring_cap,
                                cell=cell, wide=wide_cache, section=section)

    def summarize(results, dirs):
        cases = []
        sfs, sfs_raw = [], []
        for (name, f, lnodes), res, d in zip(loads, results, dirs):
            u, vm = res[0], res[1]
            # (a free part's own shape change: where it drifted to is where its three points happened to be)
            moved = u if not study.balanced else own_shape(u, nodes, mass)
            sn = res[2] if len(res) > 2 else None
            peak, peak_at = peak_of(vm)
            raw = mat.strength / peak if peak > 0 else float("inf")
            row = {}
            if sn is not None:
                # layers part along their bond: tension across them against
                # interlayer x strength, beside von Mises against strength
                # (verify.py's check, the same allowance)
                inter, inter_at = peak_of(np.maximum(sn, 0.0))
                raw_i = interlayer * mat.strength / inter if inter > 0 else float("inf")
                row = {"interlayerStress": inter, "interlayerAt": np.asarray(inter_at).tolist(),
                       "interlayerSafetyFactor": raw_i / STRESS_ALLOWANCE}
                raw = min(raw, raw_i)
            cf = study.case_factor(name) if hasattr(study, "case_factor") else 1.0
            sfs_raw.append(raw * cf)
            sfs.append(raw * cf / STRESS_ALLOWANCE)
            cases.append({"name": name, "peakStress": peak, "peakAt": np.asarray(peak_at).tolist(),
                          "deflection": float(np.linalg.norm(moved[lnodes].mean(axis=0))),
                          "maxDisplacement": float(np.linalg.norm(moved, axis=1).max()),
                          **({"clearances": _clearance_rows(study, name, pts, moved, clear_nodes)}
                             if clear_nodes else {}),
                          "safetyFactor": raw / STRESS_ALLOWANCE, **row,
                          **({"worstDirection": [float(v) for v in d]} if d is not None else {})})
        return {"safetyFactor": min(sfs), "safetyFactorNoAllowance": min(sfs_raw), "cases": cases}

    out = {}
    seats = _seats_on(study, pts, surf, tol, bfaces)
    from .failure import equivalent_stress
    if backend in ("native", "both"):
        springs = _pin_springs(pin_blocks, mat.E * size, len(nodes))
        if seats:
            us, dirs = _seated(seats, loads, spreads, nodes, size, mat.E,
                               lambda lowrank: _solver(nodes, conn, mat.E, el, fixed_dof, springs, len(pts), edges,
                                                       lowrank),
                               stress_of, counted, judge=lambda sig: peak_of(_equivalent(sig, m_c, raster))[0],
                               inserts=inserts)
        elif inserts:
            solver = _solver(nodes, conn, mat.E, el, fixed_dof, springs, len(pts), edges)
            try:
                loads = _ringed(loads, spreads, inserts, nodes, solver)
                us, _, dirs = _worst_directions(loads, spreads, solver.solve, stress_of, counted,
                                                ringed=_spread_rings(spreads, inserts, nodes, solver),
                                                judge=lambda sig: peak_of(_equivalent(sig, m_c, raster))[0])
            finally:
                solver.close()
        else:
            us, _, dirs = _worst_directions(
                loads, spreads, lambda ls: _solve(nodes, conn, mat.E, el, fixed_dof, springs, ls, len(pts), edges),
                stress_of, counted)
        out["native"] = summarize(_read_stress(nodes, conn, us, mat.E, el, len(pts), radius, normal, m_c,
                                               shear_ratio, raster, reach=reach, caps=ring_cap, cell=cell,
                                               wide=wide_cache, section=section), dirs)
        timings["native"] = time.time() - t1
    if backend in ("ccx", "both"):
        # the same quadratic mesh, held nodes and nodal forces: only the
        # solver and its stress recovery differ (a layered material as
        # engineering constants in the frame of its layers)
        t2 = time.time()
        # (its stress read from its displacements the way the native one's
        # is, averaged over the same radius: CalculiX's own nodal stress,
        # extrapolated from its integration points, is a point value)
        if seats:
            # the same contact (pushseat.py) on CalculiX's solves: the patches'
            # springs as springs on their means, every push a step of its own
            us_c, dirs_c = _seated(seats, loads, spreads, nodes, size, mat.E,
                                   lambda lowrank: _CcxSolver(mat, nodes, conn, supports, len(pts), el, lowrank),
                                   stress_of, counted, judge=lambda sig: peak_of(_equivalent(sig, m_c, raster))[0])
        else:
            us_c, _, dirs_c = _worst_directions(
                loads, spreads,
                lambda ls: [r[0] for r in _solve_ccx(mat, nodes, conn, supports, ls, len(pts), el, normal, m_c,
                                                     shear_ratio)],
                stress_of, counted)
        out["ccx"] = summarize(_read_stress(nodes, conn, us_c, mat.E, el, len(pts), radius, normal, m_c,
                                            shear_ratio, raster, reach=reach, caps=ring_cap, cell=cell,
                                            wide=wide_cache, section=section), dirs_c)
        timings["ccx"] = time.time() - t2
    if not out:
        raise ValueError(f"backend must be 'native', 'ccx' or 'both', not {backend!r}")
    result = dict(out.get("native") or out["ccx"])
    if len(out) == 2:
        # both solvers on one mesh: the native answer, CalculiX's beside it,
        # and how far apart they are (ratio CalculiX / native per case)
        result["calculix"] = out["ccx"]
        result["agreement"] = [{"name": a["name"], "peakStress": b["peakStress"] / a["peakStress"],
                                "deflection": b["deflection"] / a["deflection"]}
                               for a, b in zip(out["native"]["cases"], out["ccx"]["cases"])]
    return result | {"timings": timings, "backend": backend, "nodes": int(len(pts)), "elements": int(len(tets)),
                     "elementSize": size, "contactBand": band, "stressRadius": radius, "stressReading": reading,
                     "seated": bool(seats),
                     **({"coarsenedFrom": asked} if size > asked else {}),
                     "mesher": mesher or os.environ.get("LOADPATH_TET_MESHER") or "stuff",
                     "seconds": time.time() - t0}


# The element sizes a reading is repeated at, over the first's. The last only for a pass that what is left to move
# could still turn into a fail.
_FINER = (1.0 / 1.5, 0.5, 1.0 / 3.0)
# A reading has settled when what is left to move, going by its last step, is under this share of it.
SETTLED = 0.05
# A pass this far above its goal is not read again: the first reading has been up to 1.3 times the settled one (the
# seated syringe carriage's layer bond, 2.22 at 1.0 mm and 1.76, 1.69, 1.73 at 0.9, 0.8 and 0.75 mm).
REFINE_BELOW = 1.4


def _left(before: float, after: float, ratio: float) -> float:
    """The share of `after` the reading has still to move, from its last step (elements `ratio` times finer): the
    error of an averaged stress goes with the element size squared (quadratic elements on a facetted outline)."""
    return abs(after - before) / max(abs(after), 1e-30) / (ratio * ratio - 1.0)


def _whole_size(mesh, size: float) -> float | None:
    """The first of the finer element sizes that fits the memory and whose mesh is one piece, where the one at `size` is
    in several; None where that one is whole too, or none is. A sound 0.67 g mount fell into 5119 and 2603 elements at
    1.0 mm, was one piece at 0.8, 0.67 and 0.5 mm, and failed the whole search as a loose part."""
    if _pieces(*_tet_mesh(mesh, size))[0] == 1:
        return None
    for f in _FINER:
        h = f * size
        if fit_size(float(mesh.volume), h) > h * 1.0001:
            return None
        if _pieces(*_tet_mesh(mesh, h))[0] == 1:
            return h
    return None


def settle(study: Study, mesh, first: dict, contact_band: float | None = None) -> dict:
    """`first` (a crosscheck result) read again on finer elements until its safety factor has settled (SETTLED), when
    it is under REFINE_BELOW times the goal; a failing one too, since one bad element can fail a good part (a truss
    beam read 148 MPa at 1.5 mm, 48 at 1.0 and 0.75).

    Returns the finest reading with `convergence`: {readings: [{elementSize, safetyFactor}], left (the share it may
    still move), settled}. Where no finer mesh fits the memory, a coarser one says how far the first may be off.
    A reading that has not settled when the sizes or the memory run out (`stopped` says which) has its safety
    factor lowered by what is left, so it passes only with that to spare; `convergence.read` keeps the number read.
    A part still failing with twice what is left added back is not read again: no finer reading would pass it.
    A pass has to hold with what may still move taken off, or it is read again, and counted with that off when the
    sizes run out. There the step before counts too, by what it leaves at the finest size: two meshes agree by
    chance (a mount's side load read 1.72, 2.03, 2.03 at 1.0, 0.67 and 0.5 mm, and 1.89 to 1.98 at 0.45 to 0.3).
    The stress is averaged over the material's own length, so a sharp inside corner settles too once the elements
    resolve that length; while they do not (a metal's is far under a millimetre), the corner's reading is the mesh's, and
    `stopped` says so.

    Measured on delivered parts at 1.5, 1.0 and 0.75 mm (PA12, 2026-12-27): wrist yoke 2.28, 2.58, 2.54; truss beam
    1.21, 1.39, 1.37; motor mount 7.81, 7.11; printed hook 2.64, 2.61."""
    goal = getattr(study.goal, "safety_factor", None)
    if not goal or first["safetyFactor"] >= REFINE_BELOW * goal or os.environ.get("LOADPATH_TET_SETTLE", "") == "0":
        return first
    # moving further than it is long: a piece hangs loose, and finer elements only take longer to say so (a cast motor
    # bracket at 0.00007 of its goal: 17 minutes in the finer solve, not finished)
    base = first["elementSize"]

    def loose(read):
        moved = max((c["deflection"] for c in read.get("cases", ())), default=0.0)
        return moved > 0.0 and moved > float(np.max(mesh.extents))

    if loose(first):
        # unless it is the mesh that came apart, at a neck the lattice is too coarse for: read where it holds together
        whole = _whole_size(mesh, base)
        if whole:
            first = crosscheck(study, mesh, size=whole, contact_band=contact_band)
    if loose(first):
        return {**first, "convergence": {"settled": False, "left": None, "stopped": "the part being loose: it moves "
                                         "further than its own size", "read": first["safetyFactor"],
                                         "readings": [{"elementSize": first["elementSize"],
                                                       "safetyFactor": first["safetyFactor"]}]}}
    reads, left, moves, stopped = [first], None, None, "the finest elements tried"

    def flips():
        """A pass, but not with what may still move taken off."""
        return moves is not None and reads[-1]["safetyFactor"] >= goal > reads[-1]["safetyFactor"] / (1.0 + moves)

    for f in _FINER:
        if f == _FINER[-1] and not flips():
            break
        h = f * base
        if h > 0.999 * first["elementSize"]:
            continue
        if fit_size(float(mesh.volume), h) > h * 1.0001:
            stopped = "the memory budget (LOADPATH_TET_MEMORY, GB)"
            if len(reads) > 1 or first["elementSize"] < base:  # (the coarser mesh is the one that came apart)
                break
            h = base / f
        try:
            out = crosscheck(study, mesh, size=h, contact_band=contact_band)
        except Exception as exc:  # noqa: BLE001 - the readings there are stand, unsettled, and say why
            stopped = f"{h:.2f} mm elements failing: {exc}"
            break
        reads = sorted([*reads, out], key=lambda r: -r["elementSize"])
        b, a = reads[-2:]
        ratio = b["elementSize"] / a["elementSize"]
        before, left = left, _left(b["safetyFactor"], a["safetyFactor"], ratio)
        moves = max(left, (before or 0.0) / ratio ** 2)
        if h > a["elementSize"] or left <= SETTLED and not flips():
            break
        if a["safetyFactor"] * (1.0 + 2.0 * left) < goal:
            # (the finest read on a bolted bracket at 1.53 of 2.5 took 290 s to say 1.49)
            stopped = "the goal being out of reach by more than twice what is left"
            break
    settled = left is not None and left <= SETTLED and not flips()
    if left is not None and flips():
        left = moves
    if not settled and (reads[-1].get("stressReading") or {}).get("of") == "mesh":
        why = reads[-1]["stressReading"]
        stopped += (f"; the stress is read over {why['radius']:.2g} mm, half an element, where the material's own "
                    f"length is {why['materialLength']:.2g} mm: a sharp corner reads higher on every finer mesh")
    conv = {"settled": settled, "left": left,
            "readings": [{"elementSize": r["elementSize"], "safetyFactor": r["safetyFactor"]} for r in reads]}
    out = {**reads[-1], "convergence": conv}
    if not settled:
        # (one reading alone has no step to judge by: what the first has been off by)
        conv.update(stopped=stopped, read=out["safetyFactor"])
        out["safetyFactor"] = out["safetyFactor"] / (1.0 + (REFINE_BELOW - 1.0 if left is None else left))
    return out


class _CcxSolver:
    """_solver's interface on CalculiX: solve(loads) -> displacements (n, 3)
    per load, one deck a call, the seats' springs in it (write_abaqus's
    `lowrank`)."""

    def __init__(self, mat, nodes, conn, supports, n_vertices, el, lowrank):
        self.args = (mat, nodes, conn, supports)
        self.n_vertices, self.el, self.lowrank = n_vertices, el, lowrank

    def solve(self, loads):
        mat, nodes, conn, supports = self.args
        return [r[0] for r in _solve_ccx(mat, nodes, conn, supports, list(loads), self.n_vertices, self.el,
                                         lowrank=self.lowrank)]

    def close(self):
        pass


def _ccx_material(mat, el) -> str:
    """The *MATERIAL block: isotropic, or for a fem.Layered the same
    transversely isotropic constants as engineering constants in the frame
    of the layers (1, 2 in the layer, 3 along the build direction), with an
    *ORIENTATION putting axis 3 on the layer normal; the section names it.
    fem.Layered: E3 = ez E, nu12 = nu13 = nu23 = nu (so nu31 = nu ez),
    G12 = E / 2(1 + nu), G13 = G23 = gz G12."""
    from .fem import Layered

    if not isinstance(el, Layered):
        return (f"*MATERIAL,NAME=M\n*ELASTIC\n{mat.E:.9g},{float(el):.9g}\n"
                "*SOLID SECTION,ELSET=PART,MATERIAL=M\n")
    e, nu = mat.E, el.nu
    g = e / (2.0 * (1.0 + nu))
    z = np.asarray(el.normal, float)
    # the local frame fem.Layered.c rotates from
    a = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    consts = (e, e, el.ez * e, nu, nu, nu, g, el.gz * g, el.gz * g)
    return ("*MATERIAL,NAME=M\n*ELASTIC,TYPE=ENGINEERING CONSTANTS\n"
            + ",".join(f"{v:.9g}" for v in consts[:8]) + f"\n{consts[8]:.9g}\n"
            "*ORIENTATION,NAME=LAYERS,SYSTEM=RECTANGULAR\n" + ",".join(f"{v:.9g}" for v in (*x, *y)) + "\n"
            "*SOLID SECTION,ELSET=PART,MATERIAL=M,ORIENTATION=LAYERS\n")


def write_abaqus(fh, mat, nodes, conn, supports, loads, el=None, solver=None, heading=None, lowrank=None):
    """An Abaqus / CalculiX input deck: C3D10 elements, a node set per
    support (a pin in cylindrical axes about it), the material (layered as
    engineering constants in the layers' frame), and one static step per
    load case of nodal forces. `solver` names CalculiX's (its *STATIC
    option); without it the deck is plain Abaqus.

    `lowrank`: (rows (m x 3n), k (m,)), springs sum_j k_j (r_j . u)^2 / 2
    on weighted means of the nodes' displacements (a seat's patches,
    pushseat.hold): each a node of its own beyond the mesh (numbered from
    n + 1) tied to its mean by an *EQUATION, on a SPRING1 to ground. The
    same stiffness exactly; the steps' displacements of those nodes are
    the patches' means."""
    if heading:
        fh.write(f"*HEADING\n{heading}\n")
    fh.write("*NODE,NSET=NALL\n")
    np.savetxt(fh, np.column_stack([np.arange(1, len(nodes) + 1), nodes]), fmt="%d,%.9g,%.9g,%.9g")
    # _EDGES is CalculiX's C3D10 mid-node order (12, 23, 31, 14, 24, 34)
    fh.write("*ELEMENT,TYPE=C3D10,ELSET=PART\n")
    np.savetxt(fh, np.column_stack([np.arange(1, len(conn) + 1), conn + 1]), fmt="%d", delimiter=",")
    bc = []
    for k, (held, fix, pin) in enumerate(supports):
        fh.write(f"*NSET,NSET=S{k}\n")
        np.savetxt(fh, held + 1, fmt="%d")
        if pin is not None:
            # the pin exactly: cylindrical axes about it (radial,
            # tangential, axial), radial and axial held
            a, b = pin[0], pin[0] + pin[1]
            fh.write(f"*TRANSFORM,NSET=S{k},TYPE=C\n" + ",".join(f"{v:.9g}" for v in (*a, *b)) + "\n")
            bc += [f"S{k},1,1", f"S{k},3,3"]
        bc += [f"S{k},{a + 1},{a + 1}" for a in range(3) if fix[a]]
    if lowrank is not None:
        rows_, kk = lowrank
        n = len(nodes)
        from .pushseat import _nz

        nzs = [_nz(r_) for r_ in rows_]          # dense rows or sparse ones (crosscheck._seated)
        own = np.asarray([nodes[np.unique(dof // 3)].mean(axis=0) for dof, _ in nzs])
        fh.write("*NODE,NSET=PATCHES\n")
        np.savetxt(fh, np.column_stack([n + 1 + np.arange(len(kk)), own]), fmt="%d,%.9g,%.9g,%.9g")
        for j, k_ in enumerate(kk):
            fh.write(f"*ELEMENT,TYPE=SPRING1,ELSET=PS{j}\n{len(conn) + 1 + j},{n + 1 + j}\n"
                     f"*SPRING,ELSET=PS{j}\n1\n{float(k_):.12e}\n")  # (an integer reads as no data)
        for j in range(len(kk)):
            dof, val = nzs[j]
            terms = [(n + 1 + j, 1, -1.0)] + [(int(d // 3) + 1, int(d % 3) + 1, float(v)) for d, v in zip(dof, val)]
            fh.write(f"*EQUATION\n{len(terms)}\n")
            for t0 in range(0, len(terms), 4):
                fh.write(",".join(f"{a},{b},{c:.15g}" for a, b, c in terms[t0:t0 + 4]) + "\n")
        bc += [f"{n + 1 + j},2,3" for j in range(len(kk))]
    fh.write(_ccx_material(mat, mat.nu if el is None else el) + "*BOUNDARY\n" + "\n".join(bc) + "\n")
    for _name, f, _l in loads:
        fh.write("*STEP\n" + (f"*STATIC,SOLVER={solver}\n" if solver else "*STATIC\n") + "*CLOAD,OP=NEW\n")
        i, c = np.nonzero(f)
        np.savetxt(fh, np.column_stack([i + 1, c + 1, f[i, c]]), fmt="%d,%d,%.12g")
        fh.write("*NODE FILE\nU\n*NODE FILE\nS\n*END STEP\n")


def _solve_ccx(mat, nodes, conn, supports, loads, n_vertices, el=None, normal=None, ratio=1.0,
               shear_ratio=float(np.sqrt(3.0)), lowrank=None):
    """The quadratic system solved by CalculiX (ccx on PATH): one Abaqus-
    style deck, one static step per load case. Returns [(u, von Mises at
    the vertices)] per case, as the native solve does, and with `normal`
    (a layered study's build direction) the normal stress across the
    layers too, (u, vm, sn). CalculiX recovers stress at its integration
    points and extrapolates to the nodes: point values, which crosscheck()
    does not read (it averages the stress of these displacements,
    _read_stress); its nodal stresses are in the global frame."""
    exe = shutil.which("ccx")
    if exe is None:
        raise RuntimeError("CalculiX (ccx) is not on PATH; install it (Debian: apt install calculix-ccx) "
                           "or use the default backend")
    solver = _CCX_SOLVER or ("SPOOLES" if 3 * len(nodes) <= _CCX_DIRECT_MAX_DOF else "ITERATIVE CHOLESKY")
    with tempfile.TemporaryDirectory() as tmp:
        deck = os.path.join(tmp, "job")
        with open(deck + ".inp", "w") as fh:
            write_abaqus(fh, mat, nodes, conn, supports, loads, el, solver=solver, lowrank=lowrank)
        # One thread unless LOADPATH_CCX_THREADS asks for more: the packaged
        # CalculiX (2.21, SPOOLES) on several threads returned a different
        # answer run to run on the same deck (a propped cantilever's
        # deflection 0.0975 / 0.0963 / 0.0943 mm, its peak stress 1.23 or
        # 2.07 MPa; 2 runs in 6 off), and single-threaded the same every
        # time (8 of 8). The cross-check is a second opinion: it has to be
        # repeatable before it is fast.
        env = dict(os.environ)
        threads = os.environ.get("LOADPATH_CCX_THREADS", "1")
        env["OMP_NUM_THREADS"] = threads
        env["CCX_NPROC_EQUATION_SOLVER"] = threads
        env["CCX_NPROC_STIFFNESS"] = threads
        env["CCX_NPROC_RESULTS"] = threads
        run = subprocess.run([exe, "job"], cwd=tmp, capture_output=True, text=True, timeout=7200, env=env)
        if run.returncode != 0 or not os.path.exists(deck + ".frd"):
            raise RuntimeError(f"CalculiX failed: {(run.stdout + run.stderr)[-2000:]}")
        extra = 0 if lowrank is None else len(lowrank[1])
        steps = [(u[:len(nodes)], vm[:len(nodes)], sig[:len(nodes)])
                 for u, vm, sig in _read_frd(deck + ".frd", len(nodes) + extra)]
    if len(steps) != len(loads):
        raise RuntimeError(f"CalculiX returned {len(steps)} steps for {len(loads)} load cases")
    from .failure import bond_stress, equivalent_stress

    if normal is None:
        return [(u, equivalent_stress(sig[:n_vertices], ratio)) for u, _vm, sig in steps]
    return [(u, equivalent_stress(sig[:n_vertices], ratio), bond_stress(sig[:n_vertices], normal, shear_ratio)[0])
            for u, _vm, sig in steps]


# CalculiX's solver: its direct SPOOLES factorization up to this many
# unknowns (110 s on the motor-mount's 350k, where its preconditioned CG
# took 410 s), the CG above (memory stays linear in the mesh)
_CCX_DIRECT_MAX_DOF = 1_000_000
_CCX_SOLVER = None


def _read_frd(path, n):
    """Per step: displacements (n, 3), nodal von Mises (n,) and the nodal
    stress (n, 6: xx, yy, zz, xy, yz, zx) from a CalculiX .frd result file
    (fixed-width records)."""
    steps, u, s, block = [], None, None, None
    with open(path) as fh:
        for line in fh:
            if line.startswith(" -4"):
                block = line.split()[1]
                if block == "DISP":
                    u, s = np.zeros((n, 3)), np.zeros((n, 6))
                    steps.append((u, s))
            elif line.startswith(" -1") and block in ("DISP", "STRESS"):
                i = int(line[3:13]) - 1
                vals = [float(line[13 + 12 * k:25 + 12 * k]) for k in range((len(line.rstrip()) - 13) // 12)]
                if block == "DISP":
                    u[i] = vals[:3]
                else:
                    s[i] = vals[:6]
            elif line.startswith(" -3"):
                block = None
    out = []
    for u, s in steps:
        sx, sy, sz, sxy, syz, szx = s.T
        out.append((u, np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                               + 3 * (sxy ** 2 + syz ** 2 + szx ** 2)), s))
    return out
