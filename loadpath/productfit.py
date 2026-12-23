"""Measured layouts for closed, machined and moulded parts.

Read sharp planar splits before remeshing can bury them. Keep the input's
frame, connected components and through-holes. A trial never writes over
the requested STEP until it survives a readback and a two-way shape check.
Checked on a rolled enclosure and separate halves of a circular housing.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from . import subd


class _Crossing(ValueError):
    def __init__(self, points):
        self.points = points
        super().__init__(f"{len(points)} triangles cross other walls after tessellation")


def _layout(mesh, tol):
    if mesh.body_count > 1:
        from . import lathefit
        return lathefit.recover(mesh, tol)
    if mesh.euler_number == 2:
        from . import shellfit
        return shellfit.recover(mesh, tol)
    if mesh.euler_number < 2:
        from . import housingfit
        return housingfit.recover(mesh, tol)


def _undoubled(V, F, ids):
    """The drawn faces, a diagonal that two of them both drew between the same two border points halved in one: welded, that
    edge would have four triangles, and a closed skin read as an open one."""
    import trimesh

    e = np.sort(np.stack([F, np.roll(F, -1, axis=1)], 2).reshape(-1, 2), axis=1)
    u, at, n = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    at = at.reshape(-1, 3)
    for k in np.flatnonzero(n == 4):
        f, s = np.nonzero(at == k)
        own, uses = np.unique(ids[f], return_counts=True)
        if len(own) != 2 or (uses != 2).any():
            continue
        V = np.vstack([V, V[u[k]].mean(axis=0)])
        for i, a in zip(f[ids[f] == own[0]], s[ids[f] == own[0]]):
            b = (a + 1) % 3
            new = F[i].copy()
            F[i, b], new[a] = len(V) - 1, len(V) - 1
            F, ids, at = np.vstack([F, new]), np.r_[ids, ids[i]], np.vstack([at, at[i]])
            at[i, b] = at[i, a] = at[-1, a] = at[-1, 3 - a - b] = -1
    return trimesh.Trimesh(V, F, process=False)


def _skin(model, chord):
    """Weld per-face copies of shared vertices. Each face must survive,
    even after excluding collapsed triangles at poles."""
    surface, ids = subd.tessellate(model.shape, deflection=chord)
    surface.merge_vertices()
    f = np.asarray(surface.faces)
    keep = (f != np.roll(f, 1, axis=1)).all(axis=1)
    if len(np.unique(ids[keep])) != len(model.faces):
        raise ValueError("not every STEP face tessellated")
    surface = _undoubled(surface.vertices, f[keep], ids[keep])
    if not surface.is_watertight or not surface.is_winding_consistent:
        raise ValueError("STEP did not tessellate to closed, oriented shells")
    return surface


def _measure(shape, patch, source, trial, tol, target, check, stages, sigma=0., gap=0., pcurves=False):
    from . import classa, resurface as R, step
    from .stepedit import Model

    start = time.perf_counter()
    if trial is not None:
        wrote = step.write_step(shape, str(trial), pcurves=pcurves, verify=True, decimals=None, keep_readback=True)
        if not wrote.get("readBackValid"):
            raise ValueError("invalid STEP on readback")
        shape = wrote["readBackShape"]
    elif not step.shape_valid(shape):
        raise ValueError("invalid fitted body")
    model = Model(shape)
    if model.open or model.solids != source.body_count:
        raise ValueError("open edge or changed solid count")
    chord = tol / 10
    surface = _skin(model, chord)
    if (surface.euler_number, surface.body_count) != (source.euler_number, source.body_count):
        raise ValueError("fitted layout changed the openings or shells")
    if model.solids > 1:
        def openings(m):
            return sorted(a.euler_number for a in m.split(only_watertight=False, repair=False))
        if openings(surface) != openings(source):
            raise ValueError("fitted layout changed a component's openings")
    # Very close webs can intersect between a patch's control rows,
    # or after a pair of independently fitted profiles move together.
    from .selfx import crossing_deeper
    crossed = crossing_deeper(surface.vertices, surface.faces, gap)
    if len(crossed):
        raise _Crossing(surface.vertices[surface.faces[crossed]].mean(axis=1))
    stages["patches"] = round(time.perf_counter()-start, 3)
    start = time.perf_counter()
    x, _ = R.source_samples(source)
    # No noise allowance unless the fit measured one (sigma). Check both directions
    # so a good overlay can never justify filling an empty region of space.
    noise = float(np.hypot(sigma, tol))
    # Of a clean input the fit may miss tol RMS. A measured noise is its RMS, which half of all good
    # fits exceed: there the 99th percentile decides alone, as for a cage (resurface.shape_gate).
    most = np.inf if sigma else noise
    distances = R._nearest(surface, x)[1]
    gate = R._distance_gate(distances, sigma, tol, 0.)
    if not gate["pass"] or np.mean(distances**2) > most**2:
        raise ValueError(f"source outside fit (rms {gate['lostRms']} mm, p99 {gate['lostP99']} mm)")
    dev = R.deviation(surface, source)
    if dev["p99"] > R.shape_limit() * noise or dev["rms"] > most:
        raise ValueError(f"fit outside source (rms {dev['rms']:.4f} mm, p99 {dev['p99']:.4f} mm)")
    quality = None
    if check:
        try:
            quality = classa.check(shape, target=target)
        except ValueError as e:                          # a band too thin for the grid says nothing of the rest
            if patch["layout"] not in ("primitives", "creases"):
                raise
            quality = {"pass": None, "error": str(e)}
        R._with_shape(quality, gate)
        # Sealing a perforated part can erase its openings. Keep the
        # topology-preserving fit to this class of input with an explicit
        # failed grade, as the ordinary cage does for unfaired surfaces.
        if not quality["pass"] and patch["layout"] not in ("housing", "primitives", "creases"):
            raise ValueError("direct fit missed the requested surface grade")
    stages["gates"] = round(time.perf_counter()-start, 3)
    converged = quality is None or bool(quality["pass"])
    inspection = dict(basis="step" if trial else "brep", deflection=chord, triangles=len(surface.faces))
    return dict(surface=surface, shape=shape, faces=len(model.faces), valid=True, freeEdges=0,
                quads=0, stars=0, patches=patch, symmetry=[], sigma=round(sigma, 4), tolerance=tol,
                lines=[], regions=[], deviation={k: round(v, 4) for k, v in dev.items()},
                shapeGate=gate, quality=quality, inspection=inspection,
                toSource={k: round(dev[k], 4) for k in ("rms", "p99", "max")},
                fit=dict(sigma=round(sigma, 4), components=surface.body_count,
                         genus=(2*surface.body_count-surface.euler_number)//2),
                cage=dict(route=patch["layout"], converged=converged), stages=stages,
                seal=None, body=None, parts=None)


def declines(exc):
    """OCCT 8 maps Standard_ConstructionError and other kernel failures to
    separate Exception subclasses. File I/O and unexpected programming
    errors must still reach the caller."""
    return (isinstance(exc, (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError))
            or type(exc).__module__.startswith("OCP."))


def recover(source, out, tolerance, target, check, progress):
    """Try a direct layout at the clean-input floor or a tighter request.
    Let the regular fit handle unsupported layouts and ungradeable faces."""
    tol = min(tolerance or np.inf, subd.pick_tolerance(noise=0.)[0])
    if tol <= 0 or not source.is_watertight or not source.is_winding_consistent:
        return None
    start = time.perf_counter()
    try:
        fitted = _layout(source, tol)
        if fitted is None:
            return None
        shape, patch = fitted
        stages = dict(fit=round(time.perf_counter()-start, 3))
        if progress:
            progress(f"{patch['layout']}: fitted in {stages['fit']} s")
        with TemporaryDirectory(dir=Path(out).parent if out else None) as tmp:
            trial = Path(tmp) / Path(out).name if out else None
            try:
                r = _measure(shape, patch, source, trial, tol, target, check, stages)
            except _Crossing as error:
                # The exporter can choose a different diagonal from
                # the fit's conforming grid. Pin those local webs and
                # subject the replacement to the full readback again.
                if patch["layout"] != "housing" or "corners" not in patch:
                    raise
                from . import housingfit
                if progress:
                    progress(f"{error}, refitting the affected supports")
                replacement = housingfit.recover(source, tol, crossings=error.points)
                if replacement is None:
                    raise
                shape, patch = replacement
                patch["crossingTrianglesRefitted"] = len(error.points)
                stages["retry"] = round(time.perf_counter()-start-stages["fit"], 3)
                r = _measure(shape, patch, source, trial, tol, target, check, stages)
            if trial:
                trial.replace(out)
            r["step"] = str(out) if out else None
            return r
    except Exception as exc:
        if not declines(exc):
            raise
        if progress:
            progress(f"direct layout declined ({exc})")
        return None
