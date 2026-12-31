"""Rebuild published strength, stiffness and buckling specimens and read them with `loadpath verify`'s own check.

Each model draws the specimen as a mesh, writes the study an agent would (the
fixture as supports and loads, the source's material, how it was printed) and
calls verify_part with the settings of the `verify` command. The check is
linear, so the load at which a reading reaches the strength is

    predicted = applied load x safety factor x STRESS_ALLOWANCE

without the 1.15 the reported safety factor holds back. No constant here is
fitted; what a source leaves out is in its dataset's `assumed`.
"""
from __future__ import annotations

import numpy as np


def _study(name, lo, hi, supports, load, material, process, buckling=False):
    # a safety-factor goal makes the check look for a buckling load too, asked for only where the test measured one
    # (in a bar under pure tension there is none, and looking took minutes)
    return {"name": name, "designSpace": {"type": "box", "min": list(lo), "max": list(hi)}, "supports": supports,
            "loadCases": [{"name": "test", "loads": [load]}], "material": material, "process": process,
            "goal": {"safetyFactor": 1.0} if buckling else {}}


def _box(lo, hi):
    return {"type": "box", "min": list(lo), "max": list(hi)}


def _extrude(outline, width):
    """A plate from an (x, z) outline (shapely), `width` along y, centred on y = 0."""
    import trimesh

    m = trimesh.creation.extrude_polygon(outline, width)
    v = m.vertices
    # (x, z, h) -> (x, width / 2 - h, z): a rotation, so the faces keep their sense
    return trimesh.Trimesh(np.column_stack([v[:, 0], width / 2 - v[:, 2], v[:, 1]]), m.faces, process=True)


def read(study: dict, mesh) -> dict:
    """The verify command's reading of a part: multiples of the study's load at first failure and at buckling."""
    from loadpath import quick
    from loadpath.domain import choose_pitch
    from loadpath.spec import study_from_dict
    from loadpath.verify import STRESS_ALLOWANCE, verify_part

    st = study_from_dict(study)
    pitch = choose_pitch(st)
    rep = verify_part(st, mesh, max_cells=quick.verify_cells(60_000), min_pitch=0.5 * pitch, contact_band=pitch,
                      max_pitch=pitch)
    c = rep["cases"][0]
    at = c["interlayerAt"] if c.get("limitedBy") == "layer bond" else c["peakAt"]
    return {"fails": c["safetyFactor"] * STRESS_ALLOWANCE, "limitedBy": c.get("limitedBy", "in-plane"),
            "at": [round(float(v), 2) for v in at], "deflection": c["deflection"], "buckles": rep.get("bucklingFactor"),
            "pitch": round(float(rep["analysisPitch"]), 3)}


def _detail(r):
    return {k: r[k] for k in ("limitedBy", "at", "pitch")}


def _rollers(L, span, wide):
    """Two rollers under a bar: each holds one line of nodes, since two lines side by side would hold it from turning
    (a 1 mm wide patch read a plain bar 10% stiffer than beam theory)."""
    a, w = (L - span) / 2, 0.02
    return [{"shape": _box([x - w, -wide, -0.5], [x + w, wide, w]), "fix": fix} for x, fix in ((a, "xyz"), (L - a, "yz"))]


# ---- tension and bending of a plain bar ---------------------------------------------------------------------------

BUILD = {"flat": "+z", "edge": "+y", "upright": "+x"}      # the bar lies along x, its thickness along z


def _process(common, s):
    p = {"type": "fdm", "buildDirection": BUILD[s["printed"]]}
    p.update({k: s[k] for k in ("interlayer", "stiffnessAcrossLayers") if k in s})
    return p


def tension_bar(d, s):
    """A straight 10 x 4 mm gauge length pulled along x: strength (MPa over the section) and modulus over the free
    length. Upright bars are pulled across their layers."""
    import trimesh

    L, b, h, grip = 80.0, 10.0, 4.0, 10.0
    F = 100.0
    mesh = trimesh.creation.box(extents=[L, b, h])
    mesh.apply_translation([L / 2, 0, h / 2])
    study = _study(s["id"], [0, -b / 2, 0], [L, b / 2, h],
                   [{"shape": _box([-1, -b, -1], [grip, b, h + 1]), "fix": "all"}],
                   {"shape": _box([L - grip, -b, -1], [L + 1, b, h + 1]), "force": [F, 0, 0]}, s["material"],
                   _process(d, s))
    r = read(study, mesh)
    stress = F / (b * h)
    # the load is spread over the far grip, which stretches by half as much per mm as the free length
    free = L - 1.5 * grip
    return {"tensileStrength": stress * r["fails"], "tensileModulus": stress * free / r["deflection"], **_detail(r)}


def three_point_bend(d, s):
    """ISO 178: an 80 x 10 x 4 mm bar on a 64 mm span, loaded at mid-span; outer-fibre stress 3 F L / (2 b h^2) at
    first failure and modulus F L^3 / (4 b h^3 y), the standard's own formulas (shear is in both)."""
    import trimesh

    g = d["common"]
    L, b, h, span = (float(g[k]) for k in ("length", "width", "thickness", "span"))
    F = 20.0
    w = 0.5
    mesh = trimesh.creation.box(extents=[L, b, h])
    mesh.apply_translation([L / 2, 0, h / 2])
    study = _study(s["id"], [0, -b / 2, 0], [L, b / 2, h],
                   _rollers(L, span, b),
                   {"shape": _box([L / 2 - w, -b, h - 0.05], [L / 2 + w, b, h + 0.5]), "force": [0, 0, -F]},
                   s["material"], _process(d, s))
    r = read(study, mesh)
    return {"flexuralStrength": 1.5 * F * span / (b * h * h) * r["fails"],
            "flexuralModulus": F * span ** 3 / (4 * b * h ** 3 * r["deflection"]), **_detail(r)}


# ---- notched plates -----------------------------------------------------------------------------------------------

def _notch(depth, root, angle, reach):
    """The material a notch takes from an edge at z = 0 going up: sides opening at `angle` (deg, 0 = parallel) with a
    root of radius `root`, `depth` deep."""
    from shapely.geometry import Point, Polygon

    zc = depth - root
    round_ = Point(0.0, zc).buffer(root, 64)
    half = np.radians(angle) / 2
    # each side touches the root circle where its normal is the side's
    tx, tz = root * np.cos(half), zc + root * np.sin(half)
    ex = tx + (tz + reach) * np.tan(half)
    return round_.union(Polygon([(-tx, tz), (tx, tz), (ex, -reach), (-ex, -reach)]))


def notched_plate(d, s):
    """A flat printed plate with notches: `double` edge notches in tension or a single one in three-point bending.
    Returns the breaking load, N."""
    from shapely import affinity
    from shapely.geometry import box

    L, W, t = (float(s[k]) for k in ("length", "width", "thickness"))
    cut = affinity.translate(_notch(float(s["depth"]), float(s["root"]), float(s["angle"]), 1.0), L / 2, 0)
    plate = box(0, 0, L, W).difference(cut)
    F = 1000.0
    if s["loading"] == "tension":
        plate = plate.difference(affinity.translate(affinity.scale(cut, 1, -1, origin=(0, 0)), 0, W))
        g = float(s["grip"])
        supports = [{"shape": _box([-1, -t, -1], [g, t, W + 1]), "fix": "all"}]
        load = {"shape": _box([L - g, -t, -1], [L + 1, t, W + 1]), "force": [F, 0, 0]}
    else:
        w = 0.5
        supports = _rollers(L, float(s["span"]), t)
        load = {"shape": _box([L / 2 - w, -t, W - 0.05], [L / 2 + w, t, W + 0.5]), "force": [0, 0, -F]}
    study = _study(s["id"], [0, -t / 2, 0], [L, t / 2, W], supports, load, d["common"]["material"],
                   {"type": "fdm", "buildDirection": "+y"})
    r = read(study, _extrude(plate, t))
    return {"failureLoad": F * r["fails"], **_detail(r)}


# ---- buckling -----------------------------------------------------------------------------------------------------

def strut(d, s):
    """A flat strut on pins at both ends, bowed in a full sine wave; the load at which it buckles, N.

    It buckles in a half sine, whose middle moves sideways without turning, so half of it is modelled: held at the
    middle, pushed along the line of the pins at its free end. (Drawn whole, with a small patch at each end as the
    hinge, the patch held one row of the buckling grid's nodes across the strut at some bows and two at others; two
    rows do not turn, and those bows read 2.7-3.6 times the measured load.)"""
    from shapely.geometry import LineString

    g = d["common"]
    L, b, h = float(g["length"]), float(g["width"]), float(g["thickness"])
    A = float(s["bow"])
    x = np.linspace(0, L / 2, 121)
    mesh = _extrude(LineString(np.column_stack([x, A * np.sin(2 * np.pi * x / L)])).buffer(h / 2, cap_style="flat"), b)
    P, grip = 1.0, h
    lo, hi = mesh.bounds
    study = _study(s["id"], lo, hi, [{"shape": _box([lo[0] - 1, -b, lo[2] - 1], [grip, b, hi[2] + 1]), "fix": "all"}],
                   {"shape": _box([L / 2 - 1, -b, lo[2] - 1], [hi[0] + 1, b, hi[2] + 1]), "force": [-P, 0, 0]},
                   g["material"], {"type": "fdm", "buildDirection": g["buildDirection"]}, buckling=True)
    r = read(study, mesh)
    return {"bucklingLoad": P * r["buckles"], **_detail(r)}


def box_column(d, s):
    """A thin-walled square tube printed upright and squeezed between platens; the load at which its walls buckle."""
    from shapely.geometry import box
    import trimesh

    g = d["common"]
    L, B, t = float(g["length"]), float(g["width"]), float(g["wall"])
    outline = box(-B / 2, -B / 2, B / 2, B / 2).difference(box(-B / 2 + t, -B / 2 + t, B / 2 - t, B / 2 - t))
    mesh = trimesh.creation.extrude_polygon(outline, L)
    P = 1000.0
    study = _study(s["id"], [-B / 2, -B / 2, 0], [B / 2, B / 2, L],
                   [{"shape": _box([-B, -B, -1], [B, B, 0.05]), "fix": "all"},
                    {"shape": _box([-B, -B, L - 0.05], [B, B, L + 1]), "fix": "xy"}],
                   {"shape": _box([-B, -B, L - 0.05], [B, B, L + 1]), "force": [0, 0, -P]}, s["material"],
                   {"type": "fdm", "buildDirection": "+z"}, buckling=True)
    r = read(study, mesh)
    return {"bucklingLoad": P * r["buckles"], **_detail(r)}


# ---- pins in holes and printed lattices ---------------------------------------------------------------------------

def pin_plate(d, s):
    """A flat printed plate held at one end and pulled through a steel pin in a hole near the other; the breaking
    load, N. The pin only pushes (`"distribution": "bearing"`, insert.py)."""
    from shapely.geometry import Point, box
    import trimesh

    L, W, t, D = (float(s[k]) for k in ("L", "W", "t", "D"))
    xh = L - float(s["hole"])
    mesh = trimesh.creation.extrude_polygon(box(0, -W / 2, L, W / 2).difference(Point(xh, 0).buffer(D / 2, 32)), t)
    mesh.apply_translation([0, 0, -t / 2])
    F = 1000.0
    process = {"type": "fdm", "buildDirection": "+z"}
    if str(s.get("raster")) in ("0", "90"):      # lines along the load or across it; +-45 has no one direction
        process["rasterDirection"] = {"0": "+x", "90": "+y"}[str(s["raster"])]
    study = _study(s["id"], [0, -W / 2, -t / 2], [L, W / 2, t / 2],
                   [{"shape": _box([-0.5, -W / 2 - 0.5, -t / 2 - 0.5], [s["grip"], W / 2 + 0.5, t / 2 + 0.5]),
                     "fix": "all"}],
                   {"region": "hole", "force": [F, 0, 0], "distribution": "bearing"},
                   s.get("material") or d["common"]["material"], process)
    study["keepOut"] = [{"id": "hole", "shape": {"type": "cylinder", "center": [xh, 0, 0], "axis": "z", "length": t,
                                                 "r": D / 2}}]
    r = read(study, mesh)
    return {"failureLoad": F * r["fails"], **_detail(r)}


def lattice_cube(d, s):
    """A cube of printed lattice squeezed between platens (validation.specimen_model), read by the homogenized check
    with the as-printed stiffness factor fitted without this specimen: modulus and the stress at first yield, MPa."""
    from loadpath.homogenized import homogenized_check
    from loadpath.spec import study_from_dict
    from loadpath.validation import specimen_model

    mat, plate = d["common"]["materials"][s["material"]], 2.0
    doc, study, area, height = specimen_model(s, mat, plate=plate)
    c = homogenized_check(doc, study_from_dict(study), cells=60_000, contact_band=float(s["lattice"]["cell"]),
                          as_printed=float(s["factorHeldOut"]))["cases"][0]
    stress = abs(study["loadCases"][0]["loads"][0]["force"][2]) / area
    squeeze = c["deflection"] - stress * plate / mat["E"]        # less the top platen's own
    return {"modulus": stress * height / squeeze, "strength": mat["strength"] * stress / c["peakStress"]}


MODELS = {"tension-bar": tension_bar, "three-point-bend": three_point_bend, "notched-plate": notched_plate,
          "strut": strut, "box-column": box_column, "pin-plate": pin_plate, "lattice-cube": lattice_cube}
