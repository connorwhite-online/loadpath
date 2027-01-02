"""The changes, applied to a study (JSON dict) and to the CAD it was imported from, by rules rather than by hand.

Every size comes from the part: a hole moves by its own diameter, the stretch is 10% of the length. Nothing is
chosen per part, so a new part from the truth manifest gets the same changes with no definition to tune.

    load-x2       every force and moment doubles
    load-side     one more load case: the first case's loads turned 90 degrees about the axis they act across
    material-abs  the part is made of ABS instead (it sits somewhere hot; weaker in the layer plane than PLA and PETG);
                 a sintered or metal part then becomes a filament print
    move-hole     one hole, with its bore wall and washer seat, moves sideways by its diameter
    stretch-10    the part is 10% longer; holes, seats and pads keep their size and the material between them stretches

A change a part cannot take (no gap to stretch, no free hole) raises NotApplicable with the reason, and is reported,
not dropped. Checked: tests/test_changes_harness.py (hole radii, volumes and positions on parts with known answers).
"""
from __future__ import annotations

import copy
import os

import numpy as np

STRETCH = 0.10


class NotApplicable(ValueError):
    pass


def _walk(shape):
    yield shape
    for s in shape.get("shapes", []):
        yield from _walk(s)
    if isinstance(shape.get("shape"), dict):
        yield from _walk(shape["shape"])


def _region_shapes(study):
    """(owner, shape) of everything drawn in the study but the design space."""
    for sec in ("preserve", "keepOut"):
        for it in study.get(sec, []):
            yield it["id"], it["shape"]
    for i, s in enumerate(study.get("supports", [])):
        if "shape" in s:
            yield f"supports[{i}]", s["shape"]
    for lc in study.get("loadCases", []):
        for ld in lc.get("loads", []):
            if "shape" in ld:
                yield lc["name"], ld["shape"]


def _load(folder, path):
    import trimesh

    return trimesh.load(os.path.join(folder, path), force="mesh")


def _space_path(study):
    ds = study["designSpace"]
    if len(ds) != 1 or ds[0].get("type") != "mesh":
        raise NotApplicable("the design space is not one imported mesh")
    return ds[0]["path"]


def space_mesh(study, folder):
    """The part's CAD under this study: the design space is the imported part (the case's `space: part`)."""
    return _load(folder, _space_path(study))


# ------------------------------------------------------------------------------------------------ loads, material
def load_x2(study, folder, tag):
    for lc in study["loadCases"]:
        for ld in lc["loads"]:
            for k in ("force", "moment"):
                if k in ld:
                    ld[k] = [2.0 * v for v in ld[k]]
    return study, "Every load doubles."


def load_side(study, folder, tag):
    """The first case's loads, turned a quarter turn: a force swings from its largest axis to its smallest, which
    is the direction the original was least designed for as far as the load itself says."""
    base = study["loadCases"][0]
    vec = next((np.asarray(ld[k], float) for ld in base["loads"] for k in ("force", "moment") if k in ld), None)
    if vec is None:
        raise NotApplicable("the first load case has no force or moment")
    a, b = int(np.argmax(abs(vec))), int(np.argmin(abs(vec)))
    R = np.eye(3)
    R[a, a] = R[b, b] = 0.0
    R[b, a], R[a, b] = 1.0, -1.0
    new = copy.deepcopy(base)
    new["name"] = "side"
    for ld in new["loads"]:
        for k in ("force", "moment"):
            if k in ld:
                ld[k] = [round(float(v), 6) + 0.0 for v in R @ np.asarray(ld[k], float)]
    study["loadCases"].append(new)
    return study, (f"The part must also survive the '{base['name']}' loads turned 90 degrees, from {'xyz'[a]} to "
                   f"{'xyz'[b]} (as a separate load case, 'side').")


def material_abs(study, folder, tag):
    if study.get("material") == "abs":
        raise NotApplicable("already ABS")
    had = study.get("process")
    study["material"], study["process"] = "abs", "fdm"
    if had not in (None, "fdm"):            # ABS is only in the library as a filament
        return study, "Make it by filament printing in ABS instead."
    return study, "Print it in ABS instead: it now sits somewhere hot."


# ------------------------------------------------------------------------------------------------------- stretch
def _shape_bounds(shape, folder):
    k = shape["type"]
    if k == "subtract":
        return _shape_bounds(shape["shapes"][0], folder)
    if k in ("union", "intersect"):
        bs = [_shape_bounds(s, folder) for s in shape["shapes"]]
        return np.min([b[0] for b in bs], axis=0), np.max([b[1] for b in bs], axis=0)
    if k == "mesh":
        b = _load(folder, shape["path"]).bounds
        return b[0], b[1]
    if k == "box" and "min" in shape:
        return np.asarray(shape["min"], float), np.asarray(shape["max"], float)
    if k in ("cylinder", "cone") and "p0" in shape:
        p, q = np.asarray(shape["p0"], float), np.asarray(shape["p1"], float)
        r = max(shape.get(n, 0.0) for n in ("r", "r0", "r1"))
        d = (q - p) / np.linalg.norm(q - p)
        e = r * np.sqrt(np.clip(1.0 - d * d, 0.0, 1.0))
        return np.minimum(p, q) - e, np.maximum(p, q) + e
    raise NotApplicable(f"a {k} shape written this way has no stretch rule")


def _rigid_spans(study, folder, ax, lo, hi):
    """Merged [lo, hi] spans along `ax` that hold an interface and so may move but not deform."""
    import trimesh

    spans = []
    for _, shape in _region_shapes(study):
        for s in _walk(shape):
            if s["type"] == "mesh":
                # an interface file holds several separate seats: each is its own rigid piece
                spans += [m.bounds[:, ax] for m in _load(folder, s["path"]).split(only_watertight=False)]
            elif s["type"] not in ("union", "subtract", "intersect"):
                b = _shape_bounds(s, folder)
                spans.append([b[0][ax], b[1][ax]])
    out = []
    for a, b in sorted((max(float(a), lo), min(float(b), hi)) for a, b in spans):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def stretch_map(spans, lo, hi, add):
    """Piecewise-linear x -> x': slope 1 on the rigid spans and outside [lo, hi], one common slope elsewhere, so
    that hi moves by `add`. Returns a vectorised function, or None when the gaps would more than double."""
    gap = (hi - lo) - sum(b - a for a, b in spans)
    if gap < add:
        return None
    k = 1.0 + add / gap
    xs = [lo]
    ys = [lo]
    for a, b in spans + [[hi, hi]]:
        for x, slope in ((a, k), (b, 1.0)):
            if x > xs[-1]:
                ys.append(ys[-1] + slope * (x - xs[-1]))
                xs.append(x)
    xs, ys = np.asarray(xs), np.asarray(ys)
    return lambda x: np.where(x < lo, x, np.where(x > hi, x + (ys[-1] - hi), np.interp(x, xs, ys)))


def stretch(study, folder, tag):
    path = _space_path(study)
    mesh = _load(folder, path)
    f = ax = None
    for ax in np.argsort(-mesh.extents):
        ax = int(ax)
        lo, hi = map(float, mesh.bounds[:, ax])
        f = stretch_map(_rigid_spans(study, folder, ax, lo, hi), lo, hi, STRETCH * (hi - lo))
        if f is not None:
            break
    if f is None:
        raise NotApplicable("interfaces fill the part along every axis: nothing between them can stretch 10%")
    done = {}

    def moved(p):
        if p not in done:
            m = _load(folder, p)
            v = np.array(m.vertices)
            v[:, ax] = f(v[:, ax])
            m.vertices = v
            done[p] = f"{tag}-{os.path.basename(p)}"
            m.export(os.path.join(folder, done[p]))
        return done[p]

    study["designSpace"][0]["path"] = moved(path)
    seen = set()
    for _, shape in _region_shapes(study):
        for s in _walk(shape):
            if id(s) in seen:
                continue
            seen.add(id(s))
            if s["type"] == "mesh":
                s["path"] = moved(s["path"])
            else:
                for k in ("p0", "p1", "min", "max"):
                    if k in s:
                        s[k] = [float(v) for v in s[k]]
                        s[k][ax] = round(float(f(np.asarray(s[k][ax]))), 4)
    return study, (f"The part is 10% longer along {'xyz'[ax]}: {hi - lo:.1f} mm becomes {1.1 * (hi - lo):.1f} mm. Holes, "
                   "seats and pads keep their size and move apart; the material between them stretches.")


# ----------------------------------------------------------------------------------------------------- move a hole
def _line_gap(c, p, d):
    w = np.asarray(c, float) - p
    return float(np.linalg.norm(w - d * (w @ d)))


def _holes(study, folder):
    """Each hole of each imported interface: its coaxial cylinders and cones, and the seat pieces round it."""
    preserve = {p["id"]: p for p in study.get("preserve", [])}
    out = []
    for ko in study.get("keepOut", []):
        base = ko["id"][:-5] if ko["id"].endswith("-hole") else ko["id"]
        keep = preserve.get(base + "-keep")
        if keep is None or keep["shape"]["type"] != "mesh":
            continue
        prims = [s for s in _walk(ko["shape"]) if s["type"] in ("cylinder", "cone")]
        groups = []
        for s in prims:
            p, q = np.asarray(s["p0"], float), np.asarray(s["p1"], float)
            d = (q - p) / np.linalg.norm(q - p)
            g = next((g for g in groups if abs(g["d"] @ d) > 0.9999 and _line_gap(p, g["p"], g["d"]) < 0.05), None)
            if g is None:
                groups.append({"interface": base, "keepOut": ko["id"], "keep": keep["id"], "p": p, "d": d, "prims": [],
                               "seats": []})
                g = groups[-1]
            g["prims"].append(s)
        groups = [g for g in groups if any(s["type"] == "cylinder" for s in g["prims"])]
        if not groups:
            continue
        for m in _load(folder, keep["shape"]["path"]).split(only_watertight=False):
            min(groups, key=lambda g: _line_gap(m.bounds.mean(axis=0), g["p"], g["d"]))["seats"].append(m)
        out += [g for g in groups if g["seats"]]
    return out


def _solid(s, grow=0.0):
    """A cylinder or cone spec as a closed mesh, its radius grown by `grow`."""
    import trimesh

    p, q = np.asarray(s["p0"], float), np.asarray(s["p1"], float)
    h = float(np.linalg.norm(q - p))
    r0, r1 = (s["r"], s["r"]) if s["type"] == "cylinder" else (s["r0"], s["r1"])
    m = trimesh.creation.revolve([[0, 0], [r0 + grow, 0], [r1 + grow, h], [0, h]], sections=96)
    T = trimesh.geometry.align_vectors([0, 0, 1], (q - p) / h)
    T[:3, 3] = p
    m.apply_transform(T)
    if m.volume < 0:
        m.invert()
    return m


def _plug(part, hole):
    """Solid that closes the hole: a rod over the stretch of its axis where material rings it (read 0.2 mm outside
    the bore wall), 0.05 mm over size so it fuses with the wall instead of touching it."""
    d = hole["d"]
    e = np.eye(3)[int(np.argmin(abs(d)))]
    u = np.cross(d, e)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    out = []
    for s in hole["prims"]:
        p, q = np.asarray(s["p0"], float), np.asarray(s["p1"], float)
        ts = np.linspace(0.0, 1.0, max(int(np.linalg.norm(q - p) / 0.1), 4) + 1)
        r0, r1 = (s["r"], s["r"]) if s["type"] == "cylinder" else (s["r0"], s["r1"])
        pts = [p + t * (q - p) + (r0 + t * (r1 - r0) + 0.2) * (np.cos(a) * u + np.sin(a) * v) for t in ts for a in ang]
        ringed = part.contains(np.asarray(pts)).reshape(len(ts), -1).mean(axis=1) >= 0.5
        if not ringed.any():
            continue
        a, b = ts[ringed][0], ts[ringed][-1]
        if b <= a:
            continue
        cut = dict(s, p0=(p + a * (q - p)).tolist(), p1=(p + b * (q - p)).tolist())
        if s["type"] == "cone":
            cut.update(r0=r0 + a * (r1 - r0), r1=r0 + b * (r1 - r0))
        out.append(_solid(cut, grow=0.05))
    return out


def _used(study, hole):
    """0: the hole is loaded, 1: it is a support, 2: neither. A move that shifts the load path says more."""
    ids = {hole["keepOut"], hole["keep"]}
    if any(ld.get("region") in ids for lc in study["loadCases"] for ld in lc["loads"]):
        return 0
    return 1 if any(s.get("region") in ids for s in study.get("supports", [])) else 2


def _overlap(a, b):
    import trimesh

    if (a.bounds[0] > b.bounds[1]).any() or (b.bounds[0] > a.bounds[1]).any():
        return 0.0
    m = trimesh.boolean.intersection([a, b], engine="manifold")
    return 0.0 if m.is_empty else abs(float(m.volume))


def _one_body(mesh):
    """The boolean's main body, with edges shorter than 5 um collapsed (an STL rounds them away and tears), or less
    where that folds the surface through itself (so-arm-base-mount: 58 crossing faces at 5 um, none at 2, and every
    part cut from it was refused). Faceted walls that nearly coincide leave specks; anything larger than a speck means
    the edit cut the part in two, which is an error in the edit and not a part to benchmark."""
    import manifold3d
    import trimesh

    from ...buildcheck import sound_check

    man = manifold3d.Manifold(manifold3d.Mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)))
    for eps in (0.005, 0.002, 0.001, 0.0005):
        pieces = sorted(man.simplify(eps).decompose(), key=lambda m: -m.volume())
        if sum(m.volume() for m in pieces[1:]) > 1e-3 * pieces[0].volume():
            raise NotApplicable("moving the hole cuts the part in two")
        out = pieces[0].to_mesh()
        part = trimesh.Trimesh(out.vert_properties[:, :3], out.tri_verts)
        sound = sound_check(part)
        if sound["ok"]:
            return part
    raise NotApplicable(f"the edited part is not sound: {sound['detail']}")


def _opened(part, s, by=0.5):
    """The hole's spec run `by` mm past each end that opens to air in the part as drawn: a cut that stops flush
    with the face leaves a skin of rounding error over the hole."""
    p, q = np.asarray(s["p0"], float), np.asarray(s["p1"], float)
    d = (q - p) / np.linalg.norm(q - p)
    air = ~part.contains(np.array([p - 0.3 * d, q + 0.3 * d]))
    if s["type"] == "cone":
        return s
    return dict(s, p0=(p - by * air[0] * d).tolist(), p1=(q + by * air[1] * d).tolist())


def move_hole(study, folder, tag):
    """The first free hole (loaded ones first), one diameter sideways, to the side where most of its seat still
    lands in the part. A hole something else runs through (a pin, a rod) is not free: moving it alone is not a
    change anyone would ask for."""
    import trimesh

    part = space_mesh(study, folder)
    holes = _holes(study, folder)
    own = {h["keepOut"] for h in holes}
    fixed = []
    for it in study.get("keepOut", []):
        if it["id"] not in own:
            for s in _walk(it["shape"]):
                if s["type"] in ("cylinder", "cone"):
                    fixed.append(_solid(s))
                elif s["type"] == "box" and "min" in s:
                    fixed.append(trimesh.creation.box(bounds=[s["min"], s["max"]]))
                elif s["type"] == "mesh":
                    fixed.append(_load(folder, s["path"]))
    best = None
    for h in sorted(holes, key=lambda h: _used(study, h)):
        body = [_solid(s) for s in h["prims"]]
        if any(_overlap(b, f) > 1e-3 for b in body for f in fixed):
            continue
        step = 2.0 * max(s["r"] for s in h["prims"] if s["type"] == "cylinder")
        others = [m for g in holes if g is not h for m in g["seats"] + [_solid(s) for s in g["prims"]]]
        for ax in range(3):
            if abs(h["d"][ax]) > 0.5:
                continue
            for sign in (1.0, -1.0):
                t = np.zeros(3)
                t[ax] = sign * step
                new = [m.copy().apply_translation(t) for m in body + h["seats"]]
                if any(_overlap(n, o) > 1e-3 for n in new for o in others + fixed):
                    continue
                seats = new[len(body):]
                inside = sum(_overlap(m, part) for m in seats) / max(sum(abs(m.volume) for m in seats), 1e-9)
                if best is None or inside > best[0] + 0.01:
                    best = (inside, h, t, step)
        if best is not None:
            break
    if best is None:
        raise NotApplicable("no hole can move by its diameter without meeting another interface")
    _, h, t, step = best
    old_keep = next(p for p in study["preserve"] if p["id"] == h["keep"])["shape"]["path"]
    solid = trimesh.boolean.union([part] + _plug(part, h) + [m.copy().apply_translation(t) for m in h["seats"]],
                                  engine="manifold")
    cut = [_solid(_opened(part, s)).apply_translation(t) for s in h["prims"]]
    solid = _one_body(trimesh.boolean.difference([solid] + cut, engine="manifold"))
    # seats of other holes that a stray cut could have clipped are the study's to keep, and stay as drawn
    pieces = [m for m in _load(folder, old_keep).split(only_watertight=False)]
    own_c = [m.bounds.mean(axis=0) for m in h["seats"]]
    for m in pieces:
        if any(np.linalg.norm(m.bounds.mean(axis=0) - c) < 1e-6 for c in own_c):
            m.apply_translation(t)
    keep_new, space_new = f"{tag}-{os.path.basename(old_keep)}", f"{tag}-{os.path.basename(_space_path(study))}"
    trimesh.util.concatenate(pieces).export(os.path.join(folder, keep_new))
    solid.export(os.path.join(folder, space_new))
    for s in h["prims"]:
        for k in ("p0", "p1"):
            s[k] = [round(float(v), 4) for v in np.asarray(s[k], float) + t]
    for _, shape in _region_shapes(study):
        for s in _walk(shape):
            if s["type"] == "mesh" and s["path"] == old_keep:
                s["path"] = keep_new
    study["designSpace"][0]["path"] = space_new
    ax = int(np.argmax(abs(t)))
    return study, (f"The {step:.1f} mm hole of '{h['interface']}' at ({', '.join(f'{v:.1f}' for v in h['p'])}) moves "
                   f"{t[ax]:+.1f} mm along {'xyz'[ax]}, with its bore wall and washer seat; the old hole is closed.")


CHANGES = {"load-x2": load_x2, "load-side": load_side, "material-abs": material_abs, "move-hole": move_hole,
           "stretch-10": stretch}


def apply(change, study, folder):
    """(new study, what a person would say). New meshes land in `folder` beside the old, so a study's paths stay
    relative to one folder and an unchanged mesh keeps its name (a diff of the two studies shows only the change)."""
    return CHANGES[change](copy.deepcopy(study), folder, change)
