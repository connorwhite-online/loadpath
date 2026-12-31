"""Rebuild published flow measurements and run them on loadpath's own flow solvers.

Bodies in a stream go through `aero.external_flow`, channels and exchanger
surfaces through `flow.cell_flow`, both as a user would call them. Nothing is
fitted. Every model also returns `reynoldsRun`, the Reynolds number the solver
reached: cell_flow lands near its target, so where the measurement is a curve
the model corrects its drive (the step to within 3%, the louvred fin twice, which lands within 5%).
"""
from __future__ import annotations

import numpy as np

AIR_NU = 1.85e-5 / 1.18           # m^2/s; only Re matters, so any gas would do


def bluff_body(d, s):
    """Drag coefficient of a sphere, or a circular cylinder across the stream, at the specimen's Reynolds number."""
    import trimesh

    from loadpath.aero import external_flow

    D = 20.0
    if d["common"]["body"] == "sphere":
        mesh, kw = trimesh.creation.icosphere(subdivisions=5, radius=D / 2), {}
    else:                          # half a diameter of span between periodic faces: below Re 190 the wake is flat
        mesh, kw = trimesh.creation.cylinder(radius=D / 2, height=D / 2, sections=256), {"span": (0, 0, 1)}
    r = external_flow(mesh, s["reynolds"] * AIR_NU / (D * 1e-3), (1, 0, 0), **kw)
    return {"dragCoefficient": r["dragCoefficient"], "reynoldsRun": r["reynoldsRun"], "converged": r["converged"],
            "cellsAcross": r["cellsAcross"]}


def step_channel(common, cells):
    """The step's side view, one cell deep and repeating along the stream: `developing` inlet-channel heights of inlet
    channel, the step, `downstream` step heights of the taller channel. True = fluid. Returns (mask, cells in the
    inlet channel's height, cells of inlet channel's length)."""
    h = common["step"] / cells
    n_in = int(round(common["inletHeight"] / h))
    n_up = int(round(common.get("developing", 12) * common["inletHeight"] / h))
    n_down = int(round(common.get("downstream", 22) * cells))
    fluid = np.zeros((n_up + n_down, cells + n_in + 1, 1), bool)      # the last row is both walls: y repeats too
    fluid[:, cells:cells + n_in] = True
    fluid[n_up:, :cells] = True
    return fluid, n_in, n_up


def reattachment(u, cells, n_up):
    """Step heights from the step to where the flow by the lower wall turns downstream again (the corner's own small
    counter-eddy, within half a step, is not it), None if it never separates."""
    w = u[n_up:, 0, 0]
    for i in range(cells // 2, len(w) - 1):
        if w[i] < 0 <= w[i + 1]:
            return (i + 0.5 + w[i] / (w[i] - w[i + 1])) / cells
    return None


def backward_step(d, s, cells=12):
    """Reattachment length behind a step, in step heights, for two-dimensional laminar flow.

    The channel repeats: past the downstream reach it narrows to the inlet channel again, whose length develops the
    parabola the experiment had. Re = mean inlet velocity x twice the inlet height / viscosity, Armaly's."""
    from loadpath.flow import cell_flow

    fluid, n_in, n_up = step_channel(d["common"], cells)
    U = 0.05                                               # lattice, Mach 0.09
    nu = U * 2 * n_in / s["reynolds"]
    # first guess: plane Poiseuille over the inlet channel, the part that takes most of the drive
    force = 12 * nu * U / n_in ** 2 * n_up / len(fluid) * 1.5
    for _ in range(6):
        p = cell_flow(fluid, 1.0, 0, forces=[force], nu=nu, cs=0.0, heat=False, fields=True, tol=2e-4, chunk=2000,
                      develop=2.0, passes=1.0)["points"][0]
        inlet = p["velocity"][0][n_up // 2, cells:cells + n_in, 0].mean() * p["mach"] / 3 ** 0.5
        re = float(inlet * 2 * n_in / nu)
        if abs(re / s["reynolds"] - 1) < 0.03:
            break
        force *= (s["reynolds"] / re) ** 1.4               # between Stokes' 1 and a loss coefficient's 2
    x = reattachment(p["velocity"][0], cells, n_up)
    return {"reattachment": float("nan") if x is None else float(x), "reynoldsRun": re, "cellsPerStep": cells,
            "converged": p["ok"]}


def louvred_fin(c, h):
    """One fin pitch by the whole fin depth, one cell deep: the flat-tube fin's section, its two louvre banks tilted
    opposite ways, half-louvres at each bank's ends. True = air. The 0.05 mm fin is drawn two cells thick: one cell
    leaks through its diagonal steps."""
    F, Lp, depth, edge, bank, mid = (c[k] for k in ("finPitch", "louvrePitch", "finDepth", "edge", "bank", "middle"))
    nx, ny = int(round(depth / h)), int(round(F / h))
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * depth / nx, (np.arange(ny) + 0.5) * F / ny - F / 2, indexing="ij")
    lines = [((0, 0), (edge, 0)), ((edge + bank, 0), (edge + bank + mid, 0)), ((depth - edge, 0), (depth, 0))]
    n = int(round(bank / Lp))
    a = np.radians(c["louvreAngle"])
    for x0, way in ((edge, 1), (edge + bank + mid, -1)):
        rx, ry = 0.5 * Lp * np.cos(a), 0.5 * Lp * np.sin(a) * way
        lines.append(((x0, 0), (x0 + rx, ry)))
        lines += [((x0 + i * bank / n - rx, -ry), (x0 + i * bank / n + rx, ry)) for i in range(1, n)]
        lines.append(((x0 + bank - rx, -ry), (x0 + bank, 0)))
    solid = np.zeros((nx, ny), bool)
    r = max(c["finThickness"], 2 * h) / 2
    for (x1, y1), (x2, y2) in lines:
        dx, dy = x2 - x1, y2 - y1
        q = np.clip(((X - x1) * dx + (Y - y1) * dy) / (dx * dx + dy * dy), 0, 1)
        for k in (-F, 0, F):
            solid |= np.hypot(X - x1 - q * dx, Y - y1 - q * dy - k) <= r
    return ~solid[:, :, None]


def louvred_surface(d, s, h=0.04):
    """Friction factor and Stanton number of a flat-tube louvred fin, on the paper's own definitions: hydraulic
    diameter of the whole surface, velocity in the least free area.

    The section is solved between tubes, so what the tube walls add (they are 18% of the surface) is left out of both
    numbers: pressure drop and transfer units are the fins' alone over the paper's 4 L / dh."""
    from loadpath.flow import cell_flow

    c = {**d["common"], **s}
    fluid = louvred_fin(c, h)
    F, t, dh = c["finPitch"], c["finThickness"], c["hydraulicDiameter"]
    target = s["reynolds"]
    drive = {"re": [target * 2 * (F - t) / dh]}
    for heat in (False, False, True):                          # the drive is found without heat, a third of the cost
        r = cell_flow(fluid, h, 0, pr=0.71, heat=heat, heating="axial", develop=2.0, passes=1.0, **drive)
        p = r["points"][0]                                 # (a flow-through is the whole fin depth, not one small cell)
        through = p["mach"] / 3 ** 0.5 * r["phi"] * F / (F - t)            # lattice velocity in the least free area
        re = through * dh / h / p["nuLattice"]
        # friction falls as about Re^-0.7 here, so the drive goes as Re^1.3
        drive = {"forces": [p["force"] * (target / re) ** 1.3], "nu": p["nuLattice"]}
    return {"frictionFactor": 2 * p["force"] * dh / h / 4 / through ** 2,  # force x length = pressure drop / density
            "stanton": p["nu"] / (p["re"] * 0.71) * dh / r["dh"], "reynoldsRun": re, "converged": p["ok"],
            "unsteadiness": p["unsteadiness"], "cell": h, "smagorinsky": r["cs"]}


MODELS = {"bluff-body": bluff_body, "backward-step": backward_step, "louvred-surface": louvred_surface}
