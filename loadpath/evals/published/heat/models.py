"""Rebuild published heat-transfer measurements and run them on loadpath's own heat models.

Still air uses what `thermal.convection: "natural"` uses (convection.py and thermal.StudyHeat), a ducted sink the
conjugate flow and heat solve (conjugate.py), a printed wall the transient conduction (thermal.transient). Nothing is
fitted; what a source leaves out is in its dataset's `assumed`.
"""
from __future__ import annotations

import numpy as np


def vertical_plate(d, s):
    """Mean Nusselt number of an isothermal vertical plate in still air at a Rayleigh number (both on its height)."""
    from loadpath.convection import G, air_properties, natural_h

    room, plate = 20.0, 40.0                                # any small difference: the case is set by Ra alone
    film = 0.5 * (room + plate)
    rho, cp, k, mu = air_properties(film)
    nu, alpha = mu / rho, k / (rho * cp)
    height = (s["rayleigh"] * nu * alpha * (film + 273.15) / (G * (plate - room))) ** (1 / 3)
    h = natural_h(np.array([plate]), room, 0.0, height * 1e3, 1.0, emissivity=0.0)[0]
    return {"nusselt": float(h * height / k), "height": float(height)}


def finned_sink_still_air(d, s, cell=1.6):
    """The sink at the dataset's emissivity, and at the one its source states where the dataset doubts that."""
    out = _sink_in_still_air({**d["common"], **s}, cell)
    if "statedEmissivity" in d["common"]:
        said = _sink_in_still_air({**d["common"], **s, "emissivity": d["common"]["statedEmissivity"]}, cell)
        out["baseRiseAtStatedEmissivity"] = said["baseRise"]
    return out


def _sink_in_still_air(c, cell):
    """Mean base temperature rise of a vertical finned plate heated evenly on its insulated back, in still air.

    The cell (near `cell` mm) divides the gap between fins exactly: the draught between fins goes as the gap to the
    fourth power, while the thickness of an aluminium fin moves nothing."""
    from loadpath.fem import HexMesh
    from loadpath.spec import study_from_dict
    from loadpath.thermal import StudyHeat

    L, W, base, H, t, gap, n = (c[k] for k in ("length", "width", "base", "finHeight", "finThickness", "spacing", "fins"))
    n_gap = int(round(gap / cell))
    pitch = gap / n_gap
    n_fin = max(1, int(round(t / pitch)))
    nx, ny, nb, nh = (int(round(v / pitch)) for v in (L, W, base, H))
    solid = np.zeros((nx, ny, nb + nh), bool)
    solid[:, :, :nb] = True
    first = (ny - n * n_fin - (n - 1) * n_gap) // 2
    for i in range(n):
        lo = first + i * (n_fin + n_gap)
        solid[:, lo:lo + n_fin, nb:] = True
    mesh = HexMesh(np.argwhere(solid), pitch, np.zeros(3))
    back = {"type": "box", "min": [-1, -1, -1], "max": [L + 1, W + 1, 0.01]}
    study = study_from_dict({
        "name": c["id"], "designSpace": {"type": "box", "min": [0, 0, 0], "max": [L, W, base + H]},
        "supports": [{"shape": back}], "loadCases": [{"name": "none", "loads": [{"shape": back, "force": [0, 0, -1]}]}],
        "material": "alsi10mg", "goal": {"volumeFraction": 0.5},
        "thermal": {"ambient": c["ambient"], "conductivity": c["conductivity"], "expansion": False, "soften": False,
                    "heat": [{"shape": back, "watts": c["watts"]}],
                    "convection": {"type": "natural", "emissivity": c["emissivity"], "up": "+x"}}})
    heat = StudyHeat(study, mesh, 0.3, np.zeros(mesh.n_dof, bool))
    heat.bc.face_h[heat.bc.faces.normal[:, 2] < -0.5] = 0.0           # the foam behind the base
    heat._natural_setup(study.material)
    heat.temperature()
    on_back = mesh.node_xyz[:, 2] < 1e-6
    return {"baseRise": float(heat.t_node[on_back].mean() - c["ambient"]), "meanH": heat.convection["h"]["mean"],
            "meanView": heat.convection["meanView"]}


def ducted_sink(d, s, cells=(0.375, 0.25), lead=4.0):
    """Thermal resistance (mean base rise over total heat) and pressure drop of a plate-fin sink that fills its duct.

    One passage between two half fins, with `lead` mm of duct before and after, on `cells` mm until the pressure drop
    settles. The flow solvers' ducts have no repeating sides, so the lead's sides are walls: a little extra friction."""
    from loadpath.conjugate import settled_duct_flow, solve_heat
    from loadpath.heatx_thermal import FLUIDS

    c = d["common"]

    def passage(h):
        n_len, n_lead, n_gap, n_half, n_fin = (int(round(v / h)) for v in (
            c["length"], lead, c["spacing"], c["finThickness"] / 2, c["finHeight"]))
        air = np.ones((n_len + 2 * n_lead, n_gap + 2 * n_half, n_fin), bool)
        air[n_lead:n_lead + n_len, :n_half] = air[n_lead:n_lead + n_len, n_half + n_gap:] = False
        return air

    lpm = s["velocity"] * (c["spacing"] + c["finThickness"]) * c["finHeight"] * 1e-6 * 6e4
    r = settled_duct_flow(passage, cells, lpm)
    h, p = r["grid"]["cells"][-1], r["pressure"]
    air, below = passage(h), int(round(c["base"] / h))
    drop = p[1][air[1]].mean() - p[-2][air[-2]].mean()
    n_lead = int(round(lead / h))
    pad = ((0, 0), (0, 0), (below, 0))
    metal = np.pad(~air, pad, constant_values=True)
    metal[:n_lead] = metal[len(metal) - n_lead:] = False
    base = np.zeros_like(metal)
    base[:, :, 0] = metal[:, :, 0]
    q = solve_heat(metal, np.pad(air, pad), np.pad(r["velocity"], ((0, 0),) + pad), h, c["conductivity"], FLUIDS["air"],
                   base, 1.0, 0, project=True)
    return {"resistance": q["meanResistance"] / c["fins"], "pressureDrop": float(drop), "balance": q["balance"],
            "reynolds": r["reynolds"], "solver": r["solver"], "grid": r["grid"], "warnings": r.get("warnings", [])}


def road_temperatures(c, times, p=0.05):
    """Mean surface temperature (C) of the road just laid and the two under it at `times` (s) after it is laid, for a
    wall one road wide: conduction in the wall, still air on its sides and top, the plate held below."""
    from loadpath import thermal as th
    from loadpath.convection import natural_h
    from loadpath.fem import HexMesh

    n, road = c["layers"], c["layerHeight"]
    nx, nz = int(round(c["width"] / p)), int(round(n * road / p))
    mesh = HexMesh(np.argwhere(np.ones((nx, 1, nz), bool)), p, np.zeros(3))
    x, z = mesh.node_xyz[:, 0], mesh.node_xyz[:, 2]
    top, room = (n - 1) * road, c["ambient"]
    side, up = (float(natural_h(np.array([c["plate"]]), room, f, n * road, c["width"] / 2)[0]) for f in (0.0, 1.0))
    bc = th.thermal_bc(mesh, ambient=room, temperatures=[(z < 1e-6, c["plate"])], convection=[
        th.Convection(side, where=lambda _, m: np.abs(m[:, 0]) > 0.5, internal=False),
        th.Convection(up, where=lambda _, m: m[:, 2] > 0.5, internal=False)])
    start = np.where(z > top + 1e-6, float(c["laidAt"]), float(c["beneath"]))
    start[np.abs(z - top) < 1e-6] = 0.5 * (c["laidAt"] + c["beneath"])
    start[z < 1e-6] = c["plate"]
    capacity = th.node_capacity(mesh, c["density"] * 1e-6 * th.specific_heat(c["material"]))
    steps = np.concatenate([np.full(20, 0.005), np.full(40, 0.01), np.full(50, 0.02), np.full(52, 0.05)])
    field = th.transient(mesh, th.conductivity(c["material"]), bc, capacity, steps, start)
    clock = np.cumsum(steps)
    out = []
    for k in range(3):
        lo = top - k * road
        on = (x < 1e-6) & (z >= lo - 1e-6) & (z <= lo + road + 1e-6)
        w = np.where((np.abs(z[on] - lo) < 1e-6) | (np.abs(z[on] - lo - road) < 1e-6), 0.5, 1.0)
        out.append(np.interp(times, clock, [float(t[on] @ w / w.sum()) for t in field]))
    return np.array(out)


def printed_road(d, s):
    """A printed wall's temperatures at one moment after a road is laid."""
    t = road_temperatures(d["common"], [s["seconds"]])[:, 0]
    return {"road": t[0], "firstBelow": t[1], "secondBelow": t[2]}


def moving_melt(d, s):
    raise NotImplementedError("loadpath has no moving-laser melt model")


MODELS = {"vertical-plate": vertical_plate, "finned-sink-still-air": finned_sink_still_air, "ducted-sink": ducted_sink,
          "printed-road": printed_road, "moving-melt": moving_melt}
