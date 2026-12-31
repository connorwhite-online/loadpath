"""The delivered part's safety factor when it prints thinner by the process's accuracy (goal.printTolerance).

A report number, never a pass/fail: `deliver.passes`, the search and the defaults do not read it. It says what the part holds
if its walls come out thinner by the process's accuracy, so a reader can see how much of the safety factor the printer's
tolerance would use up, and so a design that holds its goal only on the drawn shape says so.

The value is Materialize's typical accuracy for the material and process (dfm_reference.MATERIALS, "+- mm"; FDM PLA 0.3). It
is read as the error of a dimension, i.e. of a wall's total width: a wall can come out `accuracy` thinner, so each surface
moves in by half of it. No sourced value for the process and material (milled, cast, volumetric, a card Materialize does
not list) means the check is not run and the report says so: no value is assumed.

Method: the part's solid cells on a fine grid (cutcell.scan_voxelize), a signed distance from them (cell-centre
distances, the surface half a cell out), the surface at that distance inward by marching cubes, then the same tetrahedral
cross-check and settling the delivered part had (crosscheck.crosscheck, crosscheck.settle) with its contact band.

Assumptions: every surface moves in, the drawn interfaces' too (a bore's wall moves out), which bounds thinner members and
is not a model of hole bias; the grid is 0.25 mm, or two moves where the move is under 0.125 mm, and the check is not run
where that passes _MAX_CELLS cells. Checked on the printed hook (2026-12-28, evals/strengthfirst rounds 12-13): five delivered hooks kept 0.94-1.00 of their
safety factor at 0.15 mm per side. The reading moves 2.5-6% with element size and grid at a fixed geometry (the 32.28 g hook
read 2.24-2.39 thinned, the 61.66 g one 2.47-2.58), so a retention within about 0.05 of another is not a difference. The layer
bond governs the hook's safety factor, so a von Mises peak ratio between the two shapes is not this number.
"""
from __future__ import annotations

import time

import numpy as np

# The finest the thinned surface's grid goes and the most cells it may take
_PITCH = 0.25
_MAX_CELLS = 40_000_000


def accuracy(study, material_name: str | None = None) -> tuple[float | None, str]:
    """(+- mm, where it is from) for the study's process and material, or (None, why not)."""
    proc = getattr(study, "process", None)
    if proc is None:
        return None, "the study names no process"
    from .dfm_reference import material_entry

    name = material_name or getattr(study.material, "name", None)
    entry = material_entry(name, proc.kind)
    if entry is None or not entry.get("accuracy"):
        return None, f"no sourced accuracy for {name} on {proc.kind} (dfm_reference.MATERIALS)"
    return float(entry["accuracy"]), f"Materialize typical accuracy for {entry['name']} (dfm_reference.MATERIALS)"


def thinned_mesh(mesh, move: float, pitch: float | None = None):
    """`mesh` (a closed trimesh) with its surface moved in by `move` mm everywhere. None where the grid that
    resolves the move would pass _MAX_CELLS."""
    import trimesh
    from scipy import ndimage
    from skimage.measure import marching_cubes

    from .cutcell import scan_voxelize

    # (the grid is at most two moves across a cell: the surface is placed within a cell by interpolation, checked at 0.25 mm for a 0.15 mm move)
    pitch = float(pitch or min(_PITCH, 2.0 * move))
    lo, hi = mesh.bounds
    origin = lo - 3.0 * pitch
    dims = np.ceil((hi + 3.0 * pitch - origin) / pitch).astype(int)
    if int(np.prod(dims)) > _MAX_CELLS:
        return None
    solid = scan_voxelize(mesh, pitch, origin, dims)
    # distance to the surface in cells: inside the cell-centre distance to the nearest outside cell, less half a cell
    inside = ndimage.distance_transform_edt(solid) - 0.5
    outside = ndimage.distance_transform_edt(~solid) - 0.5
    sdf = np.where(solid, inside, -outside)
    if sdf.max() <= move / pitch:
        return None
    level = move / pitch
    if abs(level % 1.0 - 0.5) < 0.08:
        # the distances next to the surface are k + 0.5 cells: a level on them makes marching cubes return degenerate,
        # flipped triangles (a 0.15 mm move on a 0.30 mm grid gave a negative volume and 10^5 bodies); the nudge is under 0.1 cell
        level += 0.08
    verts, faces, _, _ = marching_cubes(sdf, level, spacing=(1.0, 1.0, 1.0))
    verts = verts * pitch + origin + 0.5 * pitch
    out = trimesh.Trimesh(verts, faces, process=True)
    out.fix_normals()
    if not (0.0 < out.volume < float(mesh.volume)) or len(out.split(only_watertight=False)) > 50:
        return None   # a surface that did not mesh is not a reading
    return out


def check(study, outcome, contact_band: float | None) -> dict:
    """The report's `printTolerance` block for `outcome` (a delivered Outcome with a tetrahedral reading)."""
    t0 = time.time()
    goal = study.goal.safety_factor
    name = (outcome.report.get("material") or {}).get("name")
    acc, source = accuracy(study, name)
    if acc is None:
        return {"checked": False, "reason": source}
    if goal is None:
        return {"checked": False, "reason": "the goal has no safety factor to read it against"}
    if (outcome.report.get("confirm") or {}).get("method") != "tet":
        # a voxel confirm too: the thinned part is read on tets, and over a voxel reading the ratio would be the
        # two methods' difference as much as the lost wall's
        return {"checked": False, "reason": "the delivered part has no tetrahedral reading to compare with (goal.confirm)"}
    move = 0.5 * acc
    base = {"accuracyMm": acc, "totalWidthMm": acc, "perSideMm": move, "source": source, "goal": goal}
    mesh = thinned_mesh(outcome.mesh, move)
    if mesh is None:
        return {"checked": False, "reason": f"the {move:.2f} mm inward move did not mesh on a grid of {_MAX_CELLS:,} cells or fewer",
                **base}
    from .crosscheck import crosscheck, settle

    try:
        cc = crosscheck(study, mesh, contact_band=contact_band)
        cc = settle(study, mesh, cc, contact_band=contact_band)
    except Exception as exc:  # noqa: BLE001 - a failed reading leaves the delivered report standing
        return {"checked": False, "reason": f"the tetrahedral reading of the thinned part failed: {exc}", **base}
    sf = float(cc["safetyFactor"])
    nominal = float(outcome.report["safetyFactor"])
    out = {"checked": True, **base, "safetyFactor": sf, "nominalSafetyFactor": nominal,
           "retention": sf / nominal if nominal else None, "meetsGoal": bool(sf >= goal),
           "massLost": 1.0 - float(mesh.volume) / float(outcome.mesh.volume),
           "bodies": int(len(mesh.split(only_watertight=False))), "elementSize": cc["elementSize"],
           "seconds": round(time.time() - t0, 1)}
    if "convergence" in cc:
        out["convergence"] = cc["convergence"]
    return out


def warning(block: dict) -> str | None:
    """The line the report's warnings carry when the thinned part falls below the goal (None otherwise)."""
    if not block.get("checked") or block.get("meetsGoal"):
        return None
    return (f"printed {block['totalWidthMm']:.2f} mm thinner in width (the process accuracy, {block['source']}) the part's "
            f"safety factor is {block['safetyFactor']:.2f} against the goal's {block['goal']:g} "
            f"(drawn shape {block['nominalSafetyFactor']:.2f}); a reading only, deliver.passes is unchanged")
