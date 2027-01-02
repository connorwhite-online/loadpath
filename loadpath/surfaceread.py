"""The surface of a part a run wrote, read the way its strength is: every bad spot named, with where it is.

`loadpath surface-check` and `python -m loadpath.transitions` found torn joints and ragged rims on most of our parts, and
nobody ran them. So a run does. `read` puts the readings the repo has into one block; it measures nothing itself and holds no
limit of its own:

- joints: the grown body where it meets each kept region (`transitions`), on the mesh;
- seats: the plate behind each face a body sits on (`seatread`): its edge, and dimples in its back, on the mesh;
  and the rim of each drawn mounting plate the body carries, where part of it sticks out bare;
- openings, pockets: the rims of a product's ports and of what its snaps drop into (`rimcheck`), on the mesh;
- ragged: the generated surface away from anything drawn, where it folds or pinches (`unevenness`, read by reconstruct as it
  makes the part; a mesh from elsewhere has its own edges, and nothing says which are meant);
- facets: bare triangles meeting at sharp angles, anywhere on the part (`unevenness.facets`), on the mesh;
- flats: an area that reads as flat and is several planes (`flatfaces`), on the mesh;
- step: the grade of a STEP with curved faces and its ripples (what `loadpath surface-check` prints), where the run wrote one.
  A STEP of facets has nothing to grade: its joints and flats are the mesh's.

The block is {"ok", "checks", "findings", "notRead", "seconds"}. `checks` says of each reading "clean", "N found", "nothing to read", or
"not read: why"; `findings` is a list of {"check", "what", "where", "at", "why"}: `where` is a region, an opening or a STEP face or
edge, `at` a point in mm to put a close-up on. `ok` is False with any finding, True when every check that applies was read and
found nothing, and None when one could not be read (embreex missing, most often): unread is never clean.

`notRead` says what the block did not look at, and there the close-ups have to be opened. `ragged` needs a part `reconstruct` has
just made (on an STL read back, by `verify` or from an enclosure's half, nothing tells grown surface from drawn), and leaves out what
runs near a keep-out or the edge of the design space: there `facets` names what is raw, and nothing names a lump that is smooth.

A finding does not change whether a part `passes`, which stays its strength and its drawn geometry: on 2026-12-31 23 of 29 parts
had one. What changes is that such a part is not called finished: `finished` in report.json's `deliver` and in checks.json is
true only for a part that passes with a clean surface, and `sentences` puts every finding among the warnings.
"""
from __future__ import annotations

import time

NOT_READ = ("lumps and creases of the grown body away from a kept region or an opening",            # `ragged` had nothing to read
            "lumps and creases of the grown body within a member's thickness of a keep-out or the design space's edge")  # it had
SHOWN = 6                # faults told one by one among the warnings; the block has them all


def _tried(what):
    """(result, None), or (None, why it was not read): a missing optional package or a mesh a reading cannot take loses the
    reading, never the run it is read at the end of."""
    try:
        return what(), None
    except ModuleNotFoundError as exc:
        extra = " (pip install \"loadpath[raytrace]\")" if exc.name == "embreex" else ""
        return None, f"{exc.name or exc} is not installed{extra}"
    except Exception as exc:  # noqa: BLE001 - the part and its strength are worth more than this reading
        return None, f"{type(exc).__name__}: {exc}"


def _point(p):
    return None if p is None else [round(float(x), 1) for x in p]


def _block(rows, t0, part=None) -> dict:
    """`rows`: [(check, findings, why not read, whether it had anything to read)]."""
    found = [{**({"part": part} if part else {}), **f} for _, fs, _, _ in rows for f in fs or []]
    said = {c: f"not read: {why}" if why else "nothing to read" if not some else f"{len(fs)} found" if fs else "clean"
            for c, fs, why, some in rows}
    unread = any(why for _, _, why, _ in rows)
    return {"ok": False if found else None if unread else True, "checks": said, "findings": found,
            "notRead": [NOT_READ[any(c.startswith("ragged") for c in said)]],
            "seconds": round(time.perf_counter() - t0, 2)}


def _joints(study, mesh):
    from .transitions import transitions

    out, rows = [], transitions(study, mesh)["regions"]
    for r in rows:
        # a bare plate has a place of its own; the region's is where its edge or its chips are worst
        plates = [p for p in r["barePlates"] if p["carries"] is not None and p["reach"] > p["carries"]]
        for why in r["why"]:
            what, _, text = why.partition(": ")
            at = plates.pop(0)["at"] if what == "bare plate" and plates else r["at"]
            out.append({"check": "joints", "what": what, "where": r["region"], "at": _point(at), "why": text})
    return out, bool(rows)


def _seats(study, mesh):
    from .seatread import rims, seats

    got = seats(study, mesh) + rims(study, mesh)
    return [{"check": "seats", "what": what, "where": r.get("region", "seat"), "at": _point(r["at"]), "why": text}
            for r in got for what, _, text in (w.partition(": ") for w in r["why"])], bool(got)


def _rims(part, openings=(), pockets=(), skin=1.6):
    """Rims of openings or pockets as rimcheck takes them, each at the middle of its outline."""
    from .rimcheck import rims

    got = rims(part, openings, pockets, skin=skin)
    tools, out = {o["id"]: o for o in [*openings, *pockets]}, []
    for r in got["rims"]:
        if r["ok"]:
            continue
        o = tools[r["id"]]
        at = o["tool"].bounds.mean(axis=0)
        at["xyz".index(o["inward"][1])] = o["at"]
        out.append({"check": r["kind"] + "s", "what": "ragged rim", "where": r["id"], "at": _point(at),
                    "why": f"{100 * r['ragged']:.0f}% of its edge or sides is not as drawn, {100 * got['limit']:.0f}% allowed "
                           f"({r['raggedMm']:g} of {r['outlineMm']:g} mm of edge wanders)"})
    return out, bool(got["rims"])


def _ragged(mesh):
    got = (getattr(mesh, "metadata", None) or {}).get("generatedSurface")
    if not got:
        return [], False
    return [{"check": "ragged", "what": "ragged or pinched surface", "where": "generated surface", "at": _point(s["at"]),
             "why": f"it turns {s['degrees']:.0f} degrees off the surface round it"} for s in got["spots"]], True


def _facets(mesh, drawn):
    from .unevenness import facets

    got = facets(mesh, drawn)
    return [{"check": "facets", "what": "raw facets", "where": "the body", "at": _point(s["at"]),
             "why": f"{s['facets']} bare triangles, {s['area']:g} mm2, meeting at up to {s['degrees']} degrees"} for s in got], True


def _flats(mesh):
    from .flatfaces import flat_faces

    got = flat_faces(mesh)
    return [_flat({**r, "point": r["stepAt"]}, got["limit"], "flats") for r in got["flats"] if not r["ok"]], bool(got["flats"])


def _flat(r, limit, check):
    return {"check": check, "what": "patchwork", "where": f"flat face of {r['area']:g} mm2", "at": _point(r["point"]),
            "why": f"{r['pieces']} pieces up to {r.get('step', r.get('value')):.3g} mm off each other, {limit:g} allowed; "
                   f"{r['flatness']:.3g} mm out of flat"}


ON_GIVEN = 0.05          # mm: enclosure.exterior_check's tolerance, how near the given surface an edge lies that is on it
SAME_BEND = 0.15         # of the jump: how near the given form's bend on each side has to be to the STEP's


def as_given(shape, rows, given) -> set:
    """The edges of `rows` (`classa.check` rows of the B-rep `shape`) that are the designer's own: {edge}. Each of five places along such an
    edge lies on the `given` exterior (a mesh) itself, and that bends there as the STEP does, on both sides of the edge: a plain round drawn
    from arc to flat, kept as drawn. What the form does is read from the form: points a little off the place, straight across the edge, are
    dropped on to it, and the way its facets face there turns as tan a = k s does where it bends by k (1/mm). Nothing is known of the edge
    but that, its size least of all; an edge a wall inside, or one on the outside where the form runs on smooth, is not given."""
    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.GeomLProp import GeomLProp_SLProps
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED
    from trimesh.proximity import closest_point

    from .classa import _topology

    faces, edges, _ = _topology(shape, seams=True)
    at, out = {e[0]: e[1] for e in edges}, set()

    def faced(f, q):
        """The way out of face f nearest q."""
        srf = BRep_Tool.Surface_s(faces[f])
        u, v = GeomAPI_ProjectPointOnSurf(gp_Pnt(*q), srf).LowerDistanceParameters()
        p = GeomLProp_SLProps(srf, u, v, 1, 1e-9)
        n = np.array([p.Normal().X(), p.Normal().Y(), p.Normal().Z()])
        return -n if faces[f].Orientation() == TopAbs_REVERSED else n

    def on(f, q):
        return BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*q)).Vertex(), faces[f]).Value()

    def same(edge, two):
        c = BRepAdaptor_Curve(at[edge])
        for x in np.linspace(0.1, 0.9, 5):
            p, t = gp_Pnt(), gp_Vec()
            c.D1(c.FirstParameter() + x * (c.LastParameter() - c.FirstParameter()), p, t)
            p, t = np.array([p.X(), p.Y(), p.Z()]), np.array([t.X(), t.Y(), t.Z()])
            if closest_point(given, p[None])[1][0] > ON_GIVEN:
                return False
            n = faced(two[0], p)
            d = np.cross(n, t)
            d /= np.linalg.norm(d)
            if on(two[0], p + 0.02 * d) > on(two[0], p - 0.02 * d):
                d = -d
            has = [(faced(f, p + 1e-3 * w) - faced(f, p)) @ w / 1e-3 for f, w in zip(two, (d, -d))]
            jump = abs(has[0] - has[1])
            if jump < 1e-6:
                return False
            s = np.linspace(0.0, 0.7 / max(map(abs, has)), 41)[1:]                  # (35 degrees round the tighter side)
            for k, w in zip(has, (d, -d)):
                m = given.face_normals[closest_point(given, p + s[:, None] * w)[2]]
                sharp = (m * np.vstack([n, m[:-1]])).sum(1) < np.cos(np.radians(25.0))
                so = int(np.argmax(sharp)) if sharp.any() else len(s)           # (as far as a drawn corner, a port's edge beside the round)
                if so < len(s) // 4:
                    return False
                turn = (m @ w)[:so] / (m @ n)[:so]
                if abs(float(turn @ s[:so] / (s[:so] @ s[:so])) - k) > SAME_BEND * jump:
                    return False
        return True
    for r in rows:
        try:
            if same(r["edge"], r["faces"]):
                out.add(r["edge"])
        except (RuntimeError, ValueError, KeyError):      # a place that cannot be read is nobody's
            continue
    return out


def _step(path, given=None):
    """What `loadpath surface-check` says of the STEP file, with every failure's place. `given`: the exterior the designer drew (a mesh). A
    kink that is its own (`as_given`) has "asGiven": it is told, and whoever judges the file leaves it out. Nothing else is: a gap or a break
    in tangent fails wherever it is."""
    from .classa import check_file
    from .step import _faces_report, read_step

    shape = read_step(path)
    if not _faces_report(shape, [])["smoothArea"]:
        return [], False
    rep, out = check_file(path, limit=10000), []
    own = as_given(shape, [f for f in rep["failures"] if f["metric"] == "kink"], given) if given is not None else set()
    for f in rep["failures"]:
        if f["metric"] == "flat":
            out.append(_flat(f, f["limit"], "step"))
            continue
        where = f"STEP face {f['face']}" if "face" in f else f"STEP edge {f['edge']} (faces {f['faces'][0]}-{f['faces'][1]})"
        out.append({"check": "step", "what": f["metric"], "where": where, "at": _point(f["point"]),
                    "why": f"{f['value']:.3g} {f['unit']}, {f['limit']:.3g} allowed",
                    **({"asGiven": True} if f["metric"] == "kink" and f["edge"] in own else {})})
    for f in (rep.get("faceWiggle") or {}).get("failures") or []:
        out.append({"check": "step", "what": "ripple", "where": f"STEP face {f['face']}", "at": _point(f["from"]),
                    "why": f"a wave that repeats, {f['heightUm']:.3g} um high, turning {f['turnDeg']:.3g} deg"})
    return out, True


def read(study, mesh, step=None, part=None, drawn=None) -> dict:
    """The surface block of one part: `mesh` against its `study`, and `step`, the path of its STEP file, if one was written. `part`: a name
    put on each finding, for a product of several. `drawn`: the shapes a person drew, whose own facets are meant; all of the study's unless
    given (a product's study holds our own mounts, lips and swept rooms too, and those have to come out clean)."""
    t0 = time.perf_counter()
    if drawn is None:
        drawn = [*(r.shape for r in (*study.preserve, *study.keep_out)), *study.design_space]
    whole = mesh.copy()
    whole.merge_vertices()
    todo, rows = [("joints", lambda: _joints(study, mesh)), ("seats", lambda: _seats(study, mesh)),
                  ("facets", lambda: _facets(whole, drawn)), ("flats", lambda: _flats(whole)), ("ragged", lambda: _ragged(mesh))], []
    if step is not None:
        todo.append(("step", lambda: _step(step)))
    for name, what in todo:
        got, why = _tried(what)
        if name not in ("ragged", "seats") or why or got[1]:    # (a mesh nobody says was generated is under `notRead`; most parts carry no body)
            rows.append((name, *((got[0], None, got[1]) if got else (None, why, True))))
    return _block(rows, t0, part)


def _tool(shape):
    import trimesh

    m = shape.to_manifold().to_mesh()
    return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts)


def _level(exterior, tool, axis, sign):
    """Where the outside stands round an opening, along its axis: the middle of what rays from outside meet just off its outline."""
    import numpy as np

    from .rimcheck import _outline
    from .transitions import _Rays

    loops = _outline(tool, axis, float(tool.bounds[:, axis].mean()))
    if not loops:
        return None
    P = np.concatenate(loops)
    P[:, axis] = exterior.bounds[0 if sign > 0 else 1][axis] - sign
    d = _Rays(exterior)(P, np.tile(np.eye(3)[axis] * sign, (len(P), 1)))[0]
    return float(P[0, axis] + sign * np.median(d[np.isfinite(d)])) if np.isfinite(d).any() else None


def _depth(exterior, tool, axis, sign, at, skin):
    """How deep the exterior is drawn hollow at an opening, or None: no deeper than the wall (placement._Rim's rule), or right through."""
    import numpy as np
    from shapely.geometry import Polygon

    from .rimcheck import _outline
    from .transitions import _Rays

    flat = [k for k in range(3) if k != axis]
    loops = _outline(tool, axis, at + sign * 0.5 * skin)
    P = np.full((len(loops), 3), float(at))
    for p, loop in zip(P, loops):
        p[flat] = Polygon(loop[:, flat]).representative_point().coords[0]
    if not len(P):
        return None
    d = _Rays(exterior)(P, np.tile(np.eye(3)[axis] * sign, (len(P), 1)))[0].min()
    return float(d) if skin + 0.5 < d <= sign * (tool.bounds[1 if sign > 0 else 0][axis] - at) + 0.1 else None


def product(halves, exterior=None, openings=(), report=None, skin=1.6, base_dir=None, steps=None) -> dict:
    """The surface block of a product: `halves`, {name: (study, mesh), or None where it was not delivered}, each read as `read` does; the rims of its `openings`
    ([{"id", "tool": mesh, "inward"}]) on the halves put together, for a port may cross the split; and the pockets of the snaps in its
    `report` (enclosure.json, whose meshes are relative to `base_dir`), each in the half it is cut in. {"ok", "checks", "findings", "seconds", "parts": {half: block}}.
    `steps`: {name: halfstep.write's report}: what of each half's STEP is facets, or that there is none, is said in `notRead`."""
    import trimesh

    from .shapes import MeshShape

    t0 = time.perf_counter()
    one = len(halves) == 1
    gone = [k for k, h in halves.items() if h is None]
    halves = {k: h for k, h in halves.items() if h is not None}
    outside = [MeshShape(exterior)] if exterior is not None else []
    parts = {k: read(st, m, part=None if one else k, drawn=outside) for k, (st, m) in halves.items()}
    rows = [(c if one else f"{c} ({k})", [f for f in b["findings"] if f["check"] == c], said.partition("not read: ")[2] or None,
             said != "nothing to read") for k, b in parts.items() for c, said in b["checks"].items()]
    rows += [(f"joints ({k})", None, "it was not delivered", True) for k in gone]

    def port(o):
        if not isinstance(o["inward"], str):             # (a slanted way in)
            raise ValueError("it does not point along an axis")
        way = "xyz".index(o["inward"][1]), 1.0 if o["inward"][0] == "+" else -1.0
        at = _level(exterior, o["tool"], *way)
        got = _rims(whole, [{**o, "at": at, "depth": _depth(exterior, o["tool"], *way, at, skin)}], skin=skin) if at is not None else ([], False)
        if not got[1]:
            raise ValueError("no outline of it was found on the exterior")
        return got

    def pockets():
        from .shapes import shape_from_spec

        split, out, some = (report or {}).get("split") or {}, [], False
        sites = {s["id"]: s for s in (split.get("snaps") or {}).get("sites") or []}
        n = (split.get("cut") or {}).get("normal", "+z")
        for s in split.get("snapsGeometry") or []:
            home = {"cover": "base", "base": "cover"}.get((sites.get(s["id"]) or {}).get("hookOn"))
            if "room" not in s or home not in halves:
                continue
            f, x = _rims(halves[home][1], pockets=[{
                "id": s["id"], "tool": _tool(shape_from_spec(s["room"], base_dir)), "inward": ("+" if (n[0] == "-") == (home == "base") else "-") + n[-1],
                "at": sites[s["id"]]["at"]["xyz".index(n[-1])]}])
            out, some = out + [{"part": home, **y} for y in f], some or x
        return out, some

    whole = trimesh.util.concatenate([m for _, m in halves.values()])
    jobs = [(f"opening {o['id']!r}", lambda o=o: port(o)) for o in openings]
    if ((report or {}).get("split") or {}).get("snapsGeometry"):
        jobs.append(("snap pockets", pockets))
    for name, what in jobs:
        got, why = _tried(what)
        rows.append((name, *((got[0], None, got[1]) if got else (None, why, True))))
    out = {**_block(rows, t0), "parts": parts}
    out["notRead"] += [f"the STEP of {'the part' if one else k}: {facets(s)}" for k, s in (steps or {}).items() if s]
    return out


def facets(step) -> str:
    """What a half's STEP has to read, from halfstep.write's report."""
    if not step.get("ok"):
        return f"not written, {step.get('why')}"
    n, a = step["faces"], step["area"]
    return (f"{n.get('plane', 0)} planes, {n.get('cylinder', 0)} cylinders and {n.get('sphere', 0) + n.get('free', 0)} other curved faces, "
            f"and {n.get('facet', 0)} facets on "
            f"{100 * a.get('facet', 0.0) / sum(a.values()):.0f}% of its surface, which have no grade")


def sentences(block) -> list:
    """The block as warnings: a line for each fault of each place (the first SHOWN), and one for what was not read."""
    if not block:
        return []
    same = {}
    for f in block["findings"]:
        same.setdefault((f.get("part"), f["where"], f["what"]), []).append(f)
    out = [f"surface: {what} at {part + ' ' if part else ''}{where!r}" + (f" near {fs[0]['at']}" if fs[0].get("at") else "")
           + f": {fs[0]['why']}" + (f", and {len(fs) - 1} more like it there" if len(fs) > 1 else "")
           for (part, where, what), fs in list(same.items())[:SHOWN]]
    if len(same) > SHOWN:
        out.append(f"surface: {len(same) - SHOWN} more places, all listed in the surface block")
    unread = [f"{c} {s}" for c, s in block["checks"].items() if s.startswith("not read")]
    return out + ([f"surface not fully read, so not known to be clean: {'; '.join(unread)}"] if unread else [])


def finished(passes, block):
    """True: passes with a clean surface. False: fails, or its surface does. None: neither, but the study set nothing to pass
    or the surface was not fully read."""
    ok = block["ok"] if block else None
    return False if passes is False or ok is False else True if passes and ok else None


def main(argv=None) -> int:
    import argparse
    import glob
    import json
    import os

    a = argparse.ArgumentParser(prog="python -m loadpath.surfaceread", description="A finished part's surface, or a product's: each "
                                "bad spot and where it is. Exit 1 with a finding, 2 where it could not be read.")
    a.add_argument("study", help="the study, or the folder `loadpath enclosure --run` wrote")
    a.add_argument("part", nargs="?", help="the STL made from it")
    a = a.parse_args(argv)
    if os.path.isdir(a.study):
        from .enclosure import delivered_surface

        whole = min(glob.glob(os.path.join(glob.escape(a.study), "*.study.json")), key=len)
        stem = whole[: -len(".study.json")]
        halves = {f[len(stem) + 1: -len(".study.json")]: f for f in sorted(glob.glob(glob.escape(stem) + "-*.study.json"))} or {"whole": whole}
        s = delivered_surface(halves, whole, a.study)
    else:
        import trimesh

        from .spec import study_from_dict

        with open(a.study) as fh:
            st = study_from_dict(json.load(fh), base_dir=os.path.dirname(os.path.abspath(a.study)))
        s = read(st, trimesh.load(a.part, force="mesh"))
    print(json.dumps({k: v for k, v in s.items() if k != "parts"}, indent=1))
    return {True: 0, False: 1, None: 2}[s["ok"]]


if __name__ == "__main__":
    raise SystemExit(main())
