"""
Conjugate heat transfer on a voxel grid, for heat sinks and cold plates in a
duct: the flow from flow.py's lattice Boltzmann run, the heat by finite
volumes, solid and fluid in one linear system.

Topology optimization of heat sinks usually rates a design with a fixed
convection coefficient h on its surface (thermal.py does). That is fine for
choosing where metal goes in conduction, but it cannot say what a design
costs in pressure drop, or that the fluid warms as it passes the first fins,
or that a fine lattice chokes its own flow. To compare a solid topology
against a lattice fairly, both are rated here the same way:

- the flow through the design (`duct_flow`): flow.network_flow on the fluid
  voxels, from a plug at the duct's inlet face to a fixed-pressure outlet,
  time-averaged; the flow rate is searched until the pressure drop matches a
  target (`at_pressure_drop`), since a fair comparison of sinks holds the fan
  fixed, not the flow;
- the heat (`solve_heat`): steady conduction in the solid and the fluid,
  advection in the fluid (first-order upwind on the voxel faces, from the
  averaged velocity), the heat entering through given faces of the solid
  (a die under the base), the fluid entering at the inlet temperature.
  Walls not named are adiabatic. One sparse solve.

The result is the thermal resistance (the hottest point of the heated face
over the inlet temperature, per watt) and the mean one, with the energy
balance as a check (what the fluid carries out over what went in).

Units: mm for geometry, SI for properties, W, K.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

__all__ = ["solve_heat", "duct_flow", "settled_duct_flow", "at_pressure_drop"]


def solve_heat(solid: np.ndarray, fluid: np.ndarray, velocity, h: float, k_solid: float, fluid_props,
               heat_faces: np.ndarray, power: float, flow_axis: int = 0, outlet=None, inlet=None,
               project: bool = False) -> dict:
    """Steady temperature rise over the inlet (K) in every solid and fluid voxel.

    solid, fluid: bool voxel masks (disjoint; everything else is an
    adiabatic wall). velocity: (3, *shape) m/s on the voxels (zero in the
    solid). heat_faces: bool mask of solid voxels whose face on the low side
    of axis 2 takes the heat (spread evenly by area), or a float field of
    weights (several dies at different powers), `power` W in all. The fluid
    enters through the voxels on the grid's low face along `flow_axis` at
    temperature 0 and leaves through the high one; or, with `inlet` and
    `outlet` = (mask, axis, sign), enters and leaves through the masked
    fluid voxels, inward (inlet) or outward (outlet) along `sign` x `axis`.
    project: first make the face fluxes conserve volume (`_project`); for a
    lattice Boltzmann flow through a fine network, without it the heat
    balance can be far off.

    Returns {"T": field (nan outside), "maxRise", "meanRise" (over the heated
    faces), "resistance" K/W (max), "meanResistance", "balance" (heat carried
    out over power), "warnings" (louvres or thin interrupted fins along the flow)}."""
    from .convection import interrupted_warning

    shape = solid.shape
    hm = h * 1e-3
    live = solid | fluid
    idx = -np.ones(shape, np.int64)
    n = int(live.sum())
    idx[live] = np.arange(n)
    k = np.where(solid, k_solid, fluid_props.k)
    rc = fluid_props.rho * fluid_props.cp
    U = np.asarray(velocity, float)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n)
    # the faces: conduction across every live pair, volume flux (m^3/s,
    # a to b positive) across fluid pairs from the averaged cell velocities
    fa, fb, flux = [], [], []
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(0, -1)
        b[ax] = slice(1, None)
        a, b = tuple(a), tuple(b)
        both = live[a] & live[b]
        ia, ib = idx[a][both], idx[b][both]
        ka, kb = k[a][both], k[b][both]
        g = 2.0 * ka * kb / (ka + kb) * hm                    # W/K across the face
        rows += [ia, ib, ia, ib]
        cols += [ib, ia, ia, ib]
        vals += [-g, -g, g, g]
        ff = fluid[a] & fluid[b]
        fa.append(idx[a][ff])
        fb.append(idx[b][ff])
        flux.append(0.5 * (U[ax][a][ff] + U[ax][b][ff]) * hm * hm)
    fa, fb, flux = np.concatenate(fa), np.concatenate(fb), np.concatenate(flux)
    # inlet and outlet: (cells, volume flux in / out)
    if inlet is None:
        lo = [slice(None)] * 3
        lo[flow_axis] = 0
        lo = tuple(lo)
        ii = idx[lo][fluid[lo]]
        qi = np.maximum(U[flow_axis][lo][fluid[lo]] * hm * hm, 0.0)
    else:
        im, iax, isign = inlet
        im = np.asarray(im, bool) & fluid
        ii, qi = idx[im], np.maximum(isign * U[iax][im] * hm * hm, 0.0)
    if outlet is None:
        hi = [slice(None)] * 3
        hi[flow_axis] = -1
        hi = tuple(hi)
        io = idx[hi][fluid[hi]]
        qo = np.maximum(U[flow_axis][hi][fluid[hi]] * hm * hm, 0.0)
    else:
        om, oax, osign = outlet
        om = np.asarray(om, bool) & fluid
        io, qo = idx[om], np.maximum(osign * U[oax][om] * hm * hm, 0.0)
    if project:
        flux, qo = _project(n, fa, fb, flux, ii, qi, io, qo)
    F = rc * flux                                             # W/K
    fp, fm = np.maximum(F, 0.0), np.maximum(-F, 0.0)
    Fo = rc * qo
    # upwind advection, conservative: each cell gives out at its own T and
    # takes in F T_upwind. A cell's diagonal is its outflow; where (the LBM's
    # averaged velocity is weakly compressible) a cell's inflow beats it, the
    # matrix loses diagonal dominance and AIR can diverge, so the diagonal
    # is max(outflow, inflow): exact for a divergence-free flow, and with
    # `project` the flow is made divergence-free first.
    outs = np.zeros(n)
    ins = np.zeros(n)
    np.add.at(outs, fa, fp)
    np.add.at(outs, fb, fm)
    np.add.at(ins, fb, fp)
    np.add.at(ins, fa, fm)
    np.add.at(ins, ii, rc * qi)                               # inflow at temperature 0
    np.add.at(outs, io, Fo)
    rows += [fb, fa]
    cols += [fa, fb]
    vals += [-fp, -fm]
    diag = np.maximum(outs, ins)
    # heat in
    wq = np.where(solid, np.asarray(heat_faces, float), 0.0)
    q = wq > 0
    if not q.any():
        raise ValueError("no heated face on the solid")
    np.add.at(rhs, idx[q], power * wq[q] / wq[q].sum())
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    A = A + sp.diags(diag)
    t = _solve(A, rhs)
    T = np.full(shape, np.nan)
    T[live] = t
    carried = float((Fo * t[io]).sum())
    tq = T[q]
    return {"T": T, "maxRise": float(tq.max()), "meanRise": float(tq.mean()),
            "resistance": float(tq.max() / power), "meanResistance": float(tq.mean() / power),
            "balance": carried / power, "inletCells": int(ii.size),
            "warnings": [w for w in [interrupted_warning(solid, flow_axis)] if w]}


def _project(n, fa, fb, flux, ii, qi, io, qo):
    """The nearest face fluxes to `flux` that conserve volume in every cell
    (least squares, the inlet fluxes held, the outlet ones free): flux -
    grad phi with L phi = div, L the fluid cells' graph Laplacian (the
    outlets tied to phi = 0). The averaged LBM velocity, interpolated to
    faces, gains and loses volume cell by cell; advected heat with it does
    the same, and on a water cold plate that lost 99% of the heat."""
    import pyamg

    div = np.zeros(n)
    np.add.at(div, fa, flux)
    np.add.at(div, fb, -flux)
    np.add.at(div, io, qo)
    np.add.at(div, ii, -qi)
    used = np.zeros(n, bool)
    used[fa] = used[fb] = used[io] = used[ii] = True
    m = np.flatnonzero(used)
    loc = -np.ones(n, np.int64)
    loc[m] = np.arange(m.size)
    a, b = loc[fa], loc[fb]
    d = np.zeros(m.size)
    np.add.at(d, a, 1.0)
    np.add.at(d, b, 1.0)
    np.add.at(d, loc[io], 1.0)
    d += 1e-9                                                 # pockets cut off from the outlet
    Lm = sp.coo_matrix((np.concatenate([-np.ones(a.size), -np.ones(a.size)]),
                        (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(m.size, m.size)).tocsr()
    Lm = Lm + sp.diags(d)
    rhs = -div[m]
    ml = pyamg.smoothed_aggregation_solver(Lm)
    phi = ml.solve(rhs, tol=1e-12, accel="cg", maxiter=500)
    flux = flux - (phi[b] - phi[a])
    qo = qo + phi[loc[io]]
    return flux, qo


def _solve(A, b):
    """Advection-diffusion is nonsymmetric and, on a 0.5 mm air sink of ~300k
    cells, more than SuperLU's fill-in can take (not done in 20 minutes),
    while GMRES on the symmetric part's multigrid stalls (metal and air
    conductances 10^4 apart). Rows scaled by the diagonal, then pyamg's AIR
    (built for upwinded advection) under GMRES: ~20 s to 1e-9."""
    import pyamg

    A = A.tocsr()
    d = 1.0 / A.diagonal()
    As = (sp.diags(d) @ A).tocsr()
    bs = d * b
    for make in (lambda: pyamg.air_solver(As),
                 lambda: pyamg.smoothed_aggregation_solver(As, symmetry="nonsymmetric")):
        x = make().solve(bs, tol=1e-10, accel="gmres", maxiter=300)
        if np.linalg.norm(b - A @ x) <= 1e-7 * np.linalg.norm(b):
            return x
    raise RuntimeError("conjugate heat solve did not converge")


def duct_flow(fluid: np.ndarray, h: float, flow_lpm: float, medium="air", flow_axis: int = 0, solver: str = "auto",
              **kw) -> dict:
    """The flow through a duct whose inlet is the grid's low face along
    `flow_axis` and outlet the high one (the fluid voxels there), from a plug.
    Returns "velocity" (3, *shape) m/s on the grid, "pressure" Pa, "dp" Pa
    (inlet to outlet), "reynolds" (`passage_reynolds`), "solver" and that
    solver's own report.

    solver "laminar": airflow.solve's steady finite volumes, for air at
    25 C. It adds no viscosity of its own, so a laminar passage reads near its
    answer on cells the lattice cannot use: the plate-fin sink of
    evals/published at 2.3 m/s drops 8.4 Pa on 0.25 mm cells in both, and on
    0.375 mm cells 8.7 Pa here against 13.4.
    "lattice": flow.network_flow, for any Reynolds number. `kw` goes to it.
    "wallEddyViscosity" is then the eddy viscosity its turbulence model adds
    in the cells along the walls over the fluid's own (the median): where
    that is not small the walls are not resolved, the pressure drop reads
    high and "warnings" says so.
    "auto": laminar for air under Reynolds LAMINAR with no `kw`, and the
    lattice where that is not so or the laminar solve does not converge."""
    if solver not in ("auto", "laminar", "lattice"):
        raise ValueError("solver is 'auto', 'laminar' or 'lattice'")
    fluid = np.asarray(fluid, bool)
    re = passage_reynolds(fluid, h, flow_lpm, medium, flow_axis)
    if solver == "laminar" or (solver == "auto" and medium == "air" and not kw and re < LAMINAR):
        if medium != "air" or kw:
            raise ValueError("the laminar solver takes air and none of network_flow's options")
        rep = _laminar_duct(fluid, h, flow_lpm, flow_axis)
        if rep["converged"] or solver == "laminar":
            if not rep["converged"]:
                rep["warnings"] = ["the laminar flow solve did not converge: do not use its pressure drop"]
            return {**rep, "reynolds": re}
    return {**_lattice_duct(fluid, h, flow_lpm, medium, flow_axis, **kw), "reynolds": re, "solver": "lattice"}


# the Reynolds number under which flow in a passage stays laminar whatever disturbs it (the textbook value for a pipe)
LAMINAR = 2300.0


def passage_reynolds(fluid, h, flow_lpm, medium="air", flow_axis: int = 0) -> float:
    """The highest Reynolds number of any cross-section, on its mean speed and four times its area over its perimeter."""
    from .heatx_thermal import FLUIDS, Fluid

    fl = medium if isinstance(medium, Fluid) else FLUIDS[medium]
    f = np.moveaxis(np.asarray(fluid, bool), flow_axis, 0)
    pad = np.pad(f, ((0, 0), (1, 1), (1, 1)))
    per = sum((pad != np.roll(pad, 1, a)).sum((1, 2)) for a in (1, 2)) * h * 1e-3
    if (per == 0).any():
        raise ValueError("the duct is closed: a cross-section has no fluid")
    return float(4.0 * flow_lpm / 6e4 * fl.rho / fl.mu / per.min())      # (Q / A) x (4 A / P) / nu


def _laminar_duct(fluid, h, flow_lpm, ax):
    from . import airflow

    area = np.take(fluid, 0, axis=ax).sum() * (h * 1e-3) ** 2
    name = "xyz"[ax]
    sides = {n: "wall" for n in "xyz" if n != name}
    sides.update({name + "-": {"kind": "inlet", "velocity": flow_lpm / 6e4 / area}, name + "+": "open"})
    # relaxed as the published sink needed at Re 1,300: airflow's own 0.6, 0.8 blows up there and 0.6, 0.5 circles its answer
    r = airflow.solve(~fluid, h, k=1.0, sides=sides, gravity=(0.0, 0.0, 0.0), film=25.0, relax=(0.4, 0.4, 1.0),
                      max_iter=1500, verbose=False)
    rep = {"solver": "laminar", "velocity": r.velocity, "pressure": np.where(fluid, r.p, 0.0), "steps": r.iterations,
           "converged": bool(r.converged and np.isfinite(r.p[fluid]).all()), "voxel": h, "reScale": 1.0}
    rep["dp"] = _dp(rep, fluid, ax)
    return rep


def _lattice_duct(fluid, h, flow_lpm, medium, flow_axis, **kw):
    """flow.network_flow with a port over each end of the grid."""
    from .flow import network_flow

    shape = np.asarray(fluid.shape)
    o = [a for a in range(3) if a != flow_axis]
    sel_in = np.take(fluid, 0, axis=flow_axis)
    ij = np.argwhere(sel_in)
    c = 0.5 * (ij.min(0) + ij.max(0)) * h
    rad = 0.5 * np.linalg.norm((ij.max(0) - ij.min(0) + 1) * h) + h

    def port(end):
        p = np.zeros(3)
        p[flow_axis] = 0.0 if end == 0 else (shape[flow_axis] - 1) * h
        p[o[0]], p[o[1]] = c
        ax = np.zeros(3)
        ax[flow_axis] = -1.0 if end == 0 else 1.0
        return {"point": p.tolist(), "axis": ax.tolist(), "radius": float(rad)}

    rep = network_flow(fluid, h, port(0), port(1), medium=medium, flow_lpm=flow_lpm, fields=True, **kw)
    fld = rep.pop("fields")
    rep["velocity"] = fld["velocity"][:, 1:-1, 1:-1, 1:-1]
    rep["pressure"] = fld["pressure"][1:-1, 1:-1, 1:-1]
    rep["dp"] = float(rep["totalPressureDrop"]) if "totalPressureDrop" in rep else _dp(rep, fluid, flow_axis)
    share = rep["wallEddyViscosity"] = _wall_eddy(rep["velocity"], fluid, h, medium, kw.get("cs", 0.17), rep["reScale"])
    if share > EDDY_SHARE:
        rep.setdefault("warnings", []).append(
            f"the flow is not resolved at {h:g} mm cells: at the walls the turbulence model adds {share:.0%} of the fluid's "
            "own viscosity, so where the flow is laminar the pressure drop reads high; use finer cells")
    return rep


# the wall eddy viscosity past which duct_flow warns: wall friction scales with the viscosity there, and 5% is the
# change in pressure drop at_pressure_drop and settled_duct_flow already accept
EDDY_SHARE = 0.05


def _wall_eddy(velocity, fluid, h, medium, cs, re_scale=1.0):
    """Smagorinsky's (cs h)^2 |S| over the fluid's viscosity in the cells along a wall, whose shear is |u| over the half
    cell to the wall: 2 cs^2 times the Reynolds number of one cell. The median over those cells."""
    from .heatx_thermal import FLUIDS, Fluid

    fl = medium if isinstance(medium, Fluid) else FLUIDS[medium]
    pad = np.pad(fluid, 1, mode="edge")
    wall = np.zeros_like(fluid)
    for ax in range(3):
        for d in (-1, 1):
            wall |= ~np.roll(pad, d, ax)[1:-1, 1:-1, 1:-1]
    wall &= fluid
    if not wall.any():
        return 0.0
    speed = np.sqrt((np.asarray(velocity)[:, wall] ** 2).sum(0))
    return float(2.0 * cs * cs * np.median(speed) * h * 1e-3 * fl.rho * re_scale / fl.mu)


def settled_duct_flow(fluid, h, flow_lpm: float, medium="air", flow_axis: int = 0, tol: float = 0.05,
                      max_cells: float = 1.5e6, **kw) -> dict:
    """duct_flow on finer and finer cells until the pressure drop stops moving.

    fluid, h: a voxel mask and its cell size, halved each time (the same shape on finer cells); or a function from a cell
    size (mm) to the mask at it, and the sizes to try.
    Both solvers are second order in the cell, so what is left after two grids is their difference over (ratio^2 - 1);
    stops when that is within `tol` of the pressure drop, or before a grid of more than `max_cells`. Returns the finest
    grid's report with "grid": {"cells", "dp" (one per grid run), "left" (the share still to go), "extrapolated" (dp with
    it taken off), "settled"}. When it does not settle "warnings" says so: that pressure drop is not an answer yet."""
    if callable(fluid):
        sizes, at = sorted((float(c) for c in h), reverse=True), fluid
        if len(sizes) < 2:
            raise ValueError("give at least two cell sizes: one grid cannot show that the answer has settled")
    else:
        base = np.asarray(fluid, bool)
        sizes = [h / 2 ** i for i in range(8) if i == 0 or base.size * 8 ** i <= max_cells]

        def at(c):
            m = int(round(h / c))
            return base.repeat(m, 0).repeat(m, 1).repeat(m, 2)
    ran, drops, left = [], [], None
    for c in sizes:
        mask = at(c)
        if ran and mask.size > max_cells:
            break
        rep = duct_flow(mask, c, flow_lpm, medium, flow_axis, **kw)
        ran.append(c)
        drops.append(rep["dp"])
        if len(drops) > 1:
            left = (drops[-1] - drops[-2]) / ((ran[-2] / ran[-1]) ** 2 - 1.0) / abs(drops[-1])
            if abs(left) <= tol:
                break
    settled = left is not None and abs(left) <= tol
    rep["grid"] = {"cells": ran, "dp": drops, "left": left, "settled": settled,
                   "extrapolated": None if left is None else float(drops[-1] * (1.0 + left))}
    if not settled:
        rep.setdefault("warnings", []).append(
            "the pressure drop has not settled: " + (
                f"it moved from {drops[-2]:.3g} to {drops[-1]:.3g} Pa between {ran[-2]:g} and {ran[-1]:g} mm cells"
                if left is not None else f"finer cells than {ran[-1]:g} mm would pass max_cells ({max_cells:.2g})"))
    return rep


def _dp(rep, fluid, ax):
    p = rep["pressure"]
    a = np.take(p, 0, axis=ax)[np.take(fluid, 0, axis=ax)].mean()
    b = np.take(p, -1, axis=ax)[np.take(fluid, -1, axis=ax)].mean()
    return float(a - b)


def at_pressure_drop(fluid: np.ndarray, h: float, dp: float, guess_lpm: float, medium="air", flow_axis: int = 0,
                     rtol: float = 0.05, tries: int = 5, **kw) -> dict:
    """duct_flow at the flow rate whose pressure drop is `dp` Pa (within
    rtol): secant on log(flow) against log(dp) from `guess_lpm`."""
    q = float(guess_lpm)
    seen = []
    rep = None
    for _ in range(tries):
        rep = duct_flow(fluid, h, q, medium, flow_axis, **kw)
        rep["flowLpm"] = q
        seen.append((np.log(q), np.log(max(rep["dp"], 1e-9))))
        if abs(rep["dp"] / dp - 1.0) <= rtol:
            break
        if len(seen) == 1:
            slope = 1.6                                  # dp ~ Q^1.6 between laminar and turbulent
        else:
            (x0, y0), (x1, y1) = seen[-2], seen[-1]
            slope = (y1 - y0) / (x1 - x0) if abs(x1 - x0) > 1e-9 else 1.6
            slope = float(np.clip(slope, 1.0, 2.0))
        q = float(np.exp(seen[-1][0] + (np.log(dp) - seen[-1][1]) / slope))
    rep["searched"] = [(float(np.exp(a)), float(np.exp(b))) for a, b in seen]
    return rep
