"""
A direct factorization where it is the quickest way to solve a stiffness
system: the optimizer's and the verification's small and thin ones.

The iterative paths each have a regime. Smoothed-aggregation AMG (fem.Solver)
handles anything but pays a setup and tens of Gauss-Seidel sweeps for every
new design. Matrix-free geometric multigrid (mg.py) is several times quicker
on a large, bulky grid, but its coarse grids cannot represent members one or
two cells thick: on the wrist yoke's 4% design (1,650 live cells of 27,634)
it took 470-520 CG iterations where AMG took 28. A sparse Cholesky is exact
whatever the design looks like, shares one factor between every load case
and adjoint, and on what a density design leaves alive it is small: thin
members have tiny separators, so the factor fills in very little.

Measured on the 4-core cloud box, PARDISO, one factor plus the solves:

    printed hook     live  9,575 of 17,476 cells   38k dofs   0.45 s
    wrist yoke       live  3,266 of 27,634 cells   17k dofs   0.21 s
    printed hook     all  17,476 cells             61k dofs   0.80 s
    wrist yoke       all  27,634 cells             98k dofs   1.35 s
    printed hook     all  70,856 cells            233k dofs   5.4 s

against 0.8-1.4 s (AMG) and 0.4-0.5 s (multigrid, where it converges) per
optimizer iteration on the first four, 15-20 s and 1.0 s on the last. So:
direct up to SMALL dofs, multigrid above that on a grid big enough for it
(simp._Analysis), direct again up to LARGE where multigrid is not on offer
or has stalled, AMG beyond.

PARDISO (pypardiso: Intel MKL, x86-64) is the factorization meant here.
Without it SuperLU stands in up to a size where it is still quick; past that
the iterative paths run as before.

LOADPATH_DIRECT=0 turns it off; LOADPATH_DIRECT_DOFS="small,large" sets the
two sizes.
"""
from __future__ import annotations

import os
import threading

import numpy as np

__all__ = ["DirectSolver", "backend", "small_dofs", "large_dofs", "rescue_dofs", "factor_budget", "solve_many"]

# dofs up to which a factorization is the first choice / still beats AMG-CG
_SIZES = {"pardiso": (110_000, 300_000), "accelerate": (110_000, 300_000), "superlu": (9_000, 9_000)}
# ... and up to which one takes over from a CG that has not converged in
# fem.Solver.STALL iterations: slower than a CG that converges, but it ends,
# and by then it costs less than the iterations already spent. A solid
# block of 212k dofs: 400 AMG-CG iterations 118 s, PARDISO 9 s, SuperLU 72 s
# (and 0.8 GB); PARDISO on the wrist yoke's whole 119k-cell grid, 398k dofs,
# 19 s and 3.4 GB.
_RESCUE = {"pardiso": 450_000, "accelerate": 450_000, "superlu": 200_000}
# relative residual a solve must reach (after one refinement step at most);
# the callers' own tolerances are 1e-3 to 1e-6
RTOL = 1e-7
# A factor in single precision (`single`) is made in half the time and half
# the memory and its answer refined against k in double: each step takes the
# residual down by what single precision left (a hotspot box: 8e-7, 1e-11,
# 1e-15) until SINGLE_DONE or three are made. Over SINGLE_TOL then (a double
# factor leaves up to 5e-11 on a check's cut grids), k is too ill-conditioned
# for it and is factored in double.
SINGLE_DONE = 1e-13
SINGLE_TOL = 1e-10
SINGLE_STEPS = 3


def backend() -> str | None:
    """"pardiso", "accelerate" (Apple Silicon: macldlt), "superlu" or None (LOADPATH_DIRECT=0)."""
    if os.environ.get("LOADPATH_DIRECT", "1") == "0":
        return None
    if not os.environ.get("LOADPATH_NO_PARDISO"):
        from .nonlinear import _have_pardiso

        if _have_pardiso():
            return "pardiso"
    if not os.environ.get("LOADPATH_NO_ACCELERATE"):
        from .macfactor import Accelerate

        if Accelerate.available():
            return "accelerate"
    return "superlu"


def _sizes() -> tuple[int, int]:
    b = backend()
    if b is None:
        return 0, 0
    env = os.environ.get("LOADPATH_DIRECT_DOFS")
    if env:
        try:
            small, _, large = env.partition(",")
            small = int(float(small))
            return small, max(small, int(float(large))) if large else small
        except ValueError:
            pass
    return _SIZES[b]


def small_dofs() -> int:
    """Up to this many dofs a factorization is the quickest solve there is."""
    return _sizes()[0]


def large_dofs() -> int:
    """Up to this many it still beats AMG-preconditioned CG."""
    return _sizes()[1]


# The share of the memory now free that one factor may take. A stiffness
# matrix's factor depends on the shape as much as the size: what a density
# design leaves alive factors in tens of MB, a solid block of the same dofs
# in gigabytes (300k dofs: 3.8 GB). PARDISO's analysis says which before
# anything is allocated (nonlinear._Pardiso), and a factor over this share
# is not made: the caller's iterative solver runs instead, as it did before
# there was a factorization here. A third: two runs side by side (evals
# --jobs 2) that both factor at once still leave one.
FACTOR_SHARE = 1.0 / 3.0


# With many right-hand sides on one matrix (a seated part's check: its cases
# and a unit push per seat patch, 149 on the held-out tube tee) the CG that
# runs instead costs per right-hand side, and the factor pays for itself many
# times over: the tube tee's check was 84 min of CG next to a 4.1 GB factor
# that the third did not allow out of 9.4 GB free. Past MANY_RHS a factor may
# take this share instead: it is still read from the memory free at the time.
MANY_RHS = 16
ACCELERATE_BYTES_PER_DOF = 10_000
MANY_RHS_SHARE = 0.6

# Work another process does ahead of need (study._TetPrefetch: a tet check of
# an outcome the search may confirm later) gives way to a solve the check
# needs now: each callable stops its process and returns True if it did. A
# tet check of 8 GB beside the tube tee's 4.1 GB factor was out of memory.
_SPECULATIVE: list = []


def make_room() -> bool:
    """Stop the speculative work in other processes (_SPECULATIVE); True if
    any was stopped."""
    stopped = False
    for f in list(_SPECULATIVE):
        try:
            stopped = bool(f()) or stopped
        except Exception:  # noqa: BLE001 - a courtesy, never a reason a solve fails
            pass
    return stopped


def factor_budget(share: float | None = None) -> float | None:
    """Bytes one factor may hold: `share` (FACTOR_SHARE by default) of the
    memory free now (None where that cannot be read)."""
    forced = os.environ.get("LOADPATH_FACTOR_BUDGET_GB")
    if forced:
        try:
            return float(forced) * 1e9      # (measuring a factor's real footprint)
        except ValueError:
            pass
    try:
        from .study import _available_bytes

        free = _available_bytes()
    except Exception:  # noqa: BLE001 - no reading: no limit
        return None
    mac = _macos_available()
    if mac is not None:
        # study's reading on macOS is a fixed 0.6 of the physical memory, whatever is in use
        free = mac if not free else min(free, mac)
    return (share or FACTOR_SHARE) * free if free else None


def _macos_available() -> float | None:
    """Bytes macOS can hand a process now (free, inactive, speculative and purgeable
    pages, from vm_stat), or None off macOS or where it cannot be read. Only a budget
    for a factor reads it (study._available_bytes sizes grids and must not move)."""
    import sys

    if sys.platform != "darwin":
        return None
    try:
        import re
        import subprocess

        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = 0
        for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"{key}:\s+(\d+)", out)
            pages += int(m.group(1)) if m else 0
        # macOS keeps what it can compress out of these counts (the compressor grew 2.6 GB
        # under the arm link's 5 GB factor on a 17 GB iMac with 5 GB already swapped, pressure
        # normal, 0.3 GB more swapped out): never read it below 0.4 of the physical memory
        # (study's old fixed reading was 0.6)
        phys = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        return max(float(pages * page), 0.4 * phys)
    except Exception:  # noqa: BLE001 - no reading is no cap
        return None


def rescue_dofs() -> int:
    """Up to this many a factorization takes over from a CG that has
    stalled (fem.Solver.STALL)."""
    b = backend()
    return max(_RESCUE[b], large_dofs()) if b is not None else 0


# LOADPATH_REUSE_ANALYSIS=0: a fresh symbolic analysis for every matrix, as before
_REUSE_ANALYSIS = os.environ.get("LOADPATH_REUSE_ANALYSIS", "1") != "0"


class DirectSolver:
    """Stands in for fem.Solver: `solve_many(k, fs)` factors k once and
    solves every right-hand side as one block; a second call with the same
    matrix object (the adjoints of the same design) reuses the factor.

    A singular k (live cells joined by an edge or a corner: a hinge; a
    piece no support holds) does not always fail to factor, so every answer
    is checked against k: a residual over RTOL after one refinement step
    raises RuntimeError, as a CG that does not converge does."""

    def __init__(self, node_ijk=None, rtol=None, refine=True, nodal=False, single=False):
        self.node_ijk = node_ijk     # SuperLU's nested-dissection order
        # PARDISO's own iterative refinement on every solve (nonlinear._Pardiso)
        self.refine = refine
        self.nodal = nodal           # order by nodes, not dofs (nonlinear._node_order)
        self.single = single         # factor in single precision, refined to SINGLE_TOL (PARDISO)
        self.rtol = rtol             # (unused: the solve is exact; fem.Solver's attribute)
        self.last_iters = 0
        self._k = None
        self._fac = None
        self.share = None            # factor_budget's share (None: FACTOR_SHARE)
        self.bytes_per_dof = ACCELERATE_BYTES_PER_DOF

    def invalidate(self):
        self._k = None
        self._fac = None

    def _factor(self, k):
        if self._fac is not None and self._k is k:
            return self._fac
        prev = self._fac
        self.invalidate()
        try:
            if backend() == "pardiso":
                from .nonlinear import _Pardiso

                budget = factor_budget(self.share)
                # the next design on the same layout: the numbers only, on the
                # analysis the last factor made (_Pardiso.refactor: the same bits)
                if _REUSE_ANALYSIS and isinstance(prev, _Pardiso) and prev.refactor(k, budget):
                    fac = prev
                else:
                    prev = None
                    fac = _Pardiso(k, budget=budget, refine=self.refine, nodal=self.nodal,
                                   single=self.single)
            elif backend() == "accelerate":
                from .macfactor import Accelerate

                # no analysis-first size query in macldlt: the bytes a factor of this many dofs
                # may take (a solid block's is ~13 kB a dof, a density design's a fraction)
                # against the memory free (the share a many-right-hand-side factor gets)
                room = factor_budget(self.share or MANY_RHS_SHARE)
                if room is not None and self.bytes_per_dof * k.shape[0] > room:
                    raise MemoryError("an Accelerate factor of this size may not fit in the memory free")
                fac = Accelerate(k)
            else:
                from .nonlinear import _splu

                fac = _splu(k, self.node_ijk)
        except (RuntimeError, MemoryError):
            raise
        except Exception as exc:  # noqa: BLE001 - a factorization that broke down is a solve that failed
            raise RuntimeError(f"direct factorization failed ({type(exc).__name__}: {exc}); "
                               "the structure may be a mechanism (check supports)") from exc
        self._k, self._fac = k, fac
        return fac

    def _solve_block(self, fac, b):
        if hasattr(fac, "_s"):          # PARDISO: a block in one call
            return np.asarray(fac.solve(b)).reshape(b.shape)
        return np.column_stack([np.asarray(fac.solve(np.ascontiguousarray(b[:, j]))) for j in range(b.shape[1])])

    def solve_many(self, k, fs, x0s=None):
        fs = [np.asarray(f, float) for f in fs]
        if not fs:
            return []
        b = np.column_stack(fs)
        bn = np.linalg.norm(b, axis=0)
        fac = self._factor(k)
        with np.errstate(all="ignore"):
            x = self._solve_block(fac, b)
            r = b - k @ x
            rel = np.linalg.norm(r, axis=0) / np.where(bn > 0, bn, 1.0)
            if getattr(fac, "_single", False):
                for _ in range(SINGLE_STEPS):
                    if not np.all(np.isfinite(rel)) or rel.max() <= SINGLE_DONE:
                        break
                    x = x + self._solve_block(fac, r)
                    r = b - k @ x
                    rel = np.linalg.norm(r, axis=0) / np.where(bn > 0, bn, 1.0)
                if not (np.all(np.isfinite(rel)) and rel.max() <= SINGLE_TOL):
                    self.invalidate()
                    raise RuntimeError("a single precision factor did not refine to double precision")
            elif not (np.all(np.isfinite(rel)) and rel.max() <= RTOL):
                # one step of iterative refinement: enough for a stiff-to-void
                # contrast the factor rounded, not for a mechanism
                x = x + self._solve_block(fac, np.where(np.isfinite(r), r, 0.0))
                r = b - k @ x
                rel = np.linalg.norm(r, axis=0) / np.where(bn > 0, bn, 1.0)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(rel)) and rel.max() <= 100 * RTOL):
            self.invalidate()
            raise RuntimeError(f"direct solve left a residual of {float(np.nanmax(rel)):.1e}; "
                               "the structure may be a mechanism (check supports)")
        self.last_iters = 0
        return [np.ascontiguousarray(x[:, j]) for j in range(b.shape[1])]

    def solve(self, k, f, x0=None):
        return self.solve_many(k, [f])[0]


_ONE_SHOT = threading.Lock()


# A check's one grid (verify's cut-cell or voxel analysis, 150k-1M dofs) is where the
# matrix-free multigrid is slowest and a factor cheapest: the arm link's confirm grid
# (623k dofs, cut cells) took the multigrid ~1400 CG iterations a right-hand side (94 s
# each, 28 of them: 2710 s on the iMac) against 13 s for one factor (4.3 GB) and 0.9 s
# for the eight solves of a batch (PARDISO), the answers the same to 1e-10. The factor
# is tried first up to this many dofs; where it does not fit the memory (the guards in
# DirectSolver) the multigrid runs as before. LOADPATH_VERIFY_DIRECT_DOFS (0: never).
VERIFY_DOFS = 1_000_000
# What a factor of such a grid holds a dof, for Accelerate (no size query before the
# numbers): the arm link's 623k-dof cut grid took PARDISO 6.9 kB a dof
VERIFY_BYTES_PER_DOF = 8_000
# the share of the memory free that a check's one factor may take (a check solves dozens
# of right-hand sides on it; the multigrid it replaces is 30-200x slower)
VERIFY_SHARE = 0.85


def verify_dofs() -> int:
    """Up to this many dofs a check's grid is factored in place of a multigrid solve."""
    if backend() not in ("pardiso", "accelerate"):
        return 0
    try:
        return int(float(os.environ.get("LOADPATH_VERIFY_DIRECT_DOFS", VERIFY_DOFS)))
    except ValueError:
        return VERIFY_DOFS


def solve_many(k, fs, node_ijk=None, limit=None, single=False):
    """k x = f for each f on one factorization, or None where that is not
    the quick way (no backend, more than large_dofs()) or it did not hold
    its residual (a hinge, a piece nothing holds): the caller's iterative
    solver then runs, and reports a mechanism in its own words. For the one-off
    systems of a check (verify's grid and its submodels), where the AMG
    hierarchy and tens of CG iterations per right-hand side were most of
    the time: the wrist yoke's cut-cell grid (71k cells) 27 s to 4 s, a
    submodel 11 s to under 1. `single`: on a single precision factor
    refined to double (SINGLE_TOL), for a k that conditions well (a hotspot
    box, held all round: 1.19 s to 0.67 at 56k dofs, the same displacements
    to 1e-14); one that does not is factored in double."""
    n = k.shape[0]
    if not 0 < n <= max(large_dofs(), limit or 0):
        return None
    # One at a time: a check's submodels run on threads, and three solid
    # blocks' factors at once were 10 GB on a 60k-cell bar where the
    # iterative solves they replaced peaked at 3.8 (PARDISO runs on one
    # thread and all the cores as it is: nothing is lost by the wait).
    with _ONE_SHOT:
        try:
            # PARDISO's two refinement steps per solve are half its solve
            # time; solve_many measures the residual itself and refines once
            # where it is over RTOL (a verify box of 127k dofs: 2e-15 without
            # them, 0.33 -> 0.14 s)
            if single and backend() == "pardiso":
                try:
                    return DirectSolver(node_ijk, refine=False, nodal=True, single=True).solve_many(k, fs)
                except (RuntimeError, MemoryError):
                    pass
            ds = DirectSolver(node_ijk, refine=False, nodal=True)
            if limit:
                # a check's grid past the usual size: the verify allowance (VERIFY_SHARE,
                # VERIFY_BYTES_PER_DOF), as _memo_solve gives it. The wrist link MJF's 440k-dof
                # grid was refused at 4.4 GB needed / 4.1 allowed and ran 862 s of multigrid
                # (2593 iterations)
                make_room()
                ds.share = VERIFY_SHARE
                ds.bytes_per_dof = VERIFY_BYTES_PER_DOF
            return ds.solve_many(k, fs)
        except (RuntimeError, MemoryError):
            return None
