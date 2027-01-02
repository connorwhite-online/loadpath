"""
Command line: run a study file and write the parts, a report and renders.

    python -m loadpath run study.json --out out/
    python -m loadpath check study.json        # validate + show the voxel problem, no solve
    python -m loadpath verify study.json part.stl   # check a finished part (or a run's folder) against a study
    python -m loadpath schema [study|heatExchanger|lattice]   # JSON Schema
    python -m loadpath examples [name]         # list the packaged examples, or print one
    python -m loadpath lattice study.json part.stl --out out/ [--options lattice.json]
    python -m loadpath heatx exchanger.json --out out/ [--size]
    python -m loadpath field part.json --out out/ [--pitch 0.3]   # a field graph (nTop-style implicit part)
    python -m loadpath tune part.json --out out/ [--evaluations 20]   # its `tune` knobs vs an FE check
    python -m loadpath edit part.json [--html editor.html]   # edit a field graph in the browser, live preview
    python -m loadpath mcp                     # local MCP server for agents (needs loadpath[mcp])
    python -m loadpath orient part.stl [--study study.json] [--3mf part.3mf]
                                               # rank build orientations, write the best as 3MF
    python -m loadpath calibrate kit --material petg --out calibration/   # coupons to print + predictions
    python -m loadpath calibrate fit measurements.json [--predictions predictions.json] [--name petg-a1mini --save]
    python -m loadpath assembly robot.urdf --link forearm --study forearm.json --region j4-mount --payload 1
                                               # loads + neighbour keep-outs derived from the mechanism
    python -m loadpath buildsim part.stl --material ti64 [--compensate 2] --out sim/
                                               # simulate the print: warp, residual stress, recoater lift

Progress goes to stderr as one JSON object per line, so an agent can tail it.
Results go to stdout as one JSON document, and to report.json in --out.
Exit codes: 0 done, 2 the input is invalid.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
import time

from .tasks import jsonable as _jsonable



def _stop_children() -> None:
    """End this process's worker processes (a run's multiprocessing pools, helper
    subprocesses) before it exits: `os._exit` skips the pools' own shutdown, and the
    workers it leaves keep computing at 100% CPU after a SIGTERM."""
    import multiprocessing

    kids = []
    try:
        import psutil

        kids = psutil.Process().children(recursive=True)
    except Exception:  # noqa: BLE001 - psutil is optional
        pass
    for c in multiprocessing.active_children():
        try:
            c.kill()
        except Exception:  # noqa: BLE001
            pass
    for k in kids:
        try:
            k.kill()
        except Exception:  # noqa: BLE001
            pass


def _load_mesh_file(source, **kw):
    from .exterior import load_mesh
    return load_mesh(source, **kw)

def _load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        print(json.dumps({"ok": False, "error": f"{path} is not valid JSON: {exc}"}))
        sys.exit(2)


_T0 = time.time()


def _progress(event, _field=None):
    if event.get("stage") == "optimize" and "iteration" in event and event["iteration"] % 5:
        return
    ev = {k: v for k, v in event.items() if k not in ("cases", "optimizer", "reconstruction")}
    cases = event.get("cases") or []
    if event.get("stage") == "outcome" and cases:
        # the governing case and the worst deflection, so a failed step says why
        sf = [c for c in cases if c.get("safetyFactor") is not None]
        if sf:
            g = min(sf, key=lambda c: c["safetyFactor"])
            ev["governingCase"] = {"name": g.get("name"), "safetyFactor": g["safetyFactor"]}
        dfl = [c for c in cases if c.get("deflection") is not None]
        if dfl:
            w = max(dfl, key=lambda c: c["deflection"])
            ev["maxDeflection"] = {"name": w.get("name"), "deflection": w["deflection"]}
    # seconds since the command started: where a run's minutes go is the
    # first thing asked of a slow one, and the events did not say
    ev["t"] = round(time.time() - _T0, 1)
    print(json.dumps(_jsonable(ev)), file=sys.stderr, flush=True)


def _write_report(out_dir, summary):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(_jsonable(summary), fh, indent=2)
    print(json.dumps(_jsonable(summary), indent=2))


def _calibrate(args):
    from . import calibration as cal
    if args.action == "kit":
        kit = cal.coupon_kit(args.material, args.process, crush=args.crush, hole_gauge=args.hole_gauge)
        paths = cal.write_kit(kit, args.out, args.material, args.process)
        print(json.dumps({"ok": True, "files": paths,
                          "coupons": {c.id: {"title": c.title, "test": c.test, "predicted": c.predicted}
                                      for c in kit}}, indent=2, default=float))
        return 0
    if not args.measurements:
        print(json.dumps({"ok": False, "error": "calibrate fit needs the measurements.json"}))
        return 2
    meas = _load(args.measurements)
    pred = _load(args.predictions) if args.predictions else None
    try:
        card = cal.fit(meas, pred, args.name)
    except (ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{card['name']}.json")
    with open(path, "w") as fh:
        json.dump(card, fh, indent=2)
    if args.save:
        os.makedirs(cal.CALIBRATION_DIR, exist_ok=True)
        with open(os.path.join(cal.CALIBRATION_DIR, f"{card['name']}.json"), "w") as fh:
            json.dump(card, fh, indent=2)
    print(json.dumps(card, indent=2))
    return 0


def _step(args):
    import trimesh

    from . import step as stp

    m = _load_mesh_file(args.part)
    out = args.out or os.path.splitext(args.part)[0] + ".step"
    name = os.path.splitext(os.path.basename(args.part))[0]
    rep = stp.export_step(m, out, faces=args.faces or stp.DEFAULT_FACES, name=name, surface=args.surface,
                          tolerance=args.tolerance)
    rep.pop("shape", None)
    rep["volumeError"] = round(rep["volume"] / rep["meshVolume"] - 1, 5) if rep.get("meshVolume") else None
    print(json.dumps(rep, indent=1))
    return 0 if rep["valid"] and rep["solids"] == 1 else 1


def _slices(args):
    import trimesh

    from .layerfiles import export_layers

    m = _load_mesh_file(args.part)
    if not m.is_watertight:
        print(json.dumps({"error": f"{args.part} is not closed: a powder-bed layer needs closed contours "
                                   "(run `loadpath exterior` on it first)"}))
        return 1
    axis = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[args.axis]
    fmt = args.format or ("slc" if (args.out or "").lower().endswith(".slc") else "cli")
    out = args.out or os.path.splitext(args.part)[0] + (".slc" if fmt == "slc" else ".cli")
    name = os.path.splitext(os.path.basename(args.part))[0]
    rep = export_layers(m, out, fmt, layer=args.layer, hatch=None if args.hatch == 0 else args.hatch, axis=axis,
                        label=name)
    rep["volumeError"] = round(rep["volume"] / rep["meshVolume"] - 1, 5) if rep["meshVolume"] else None
    print(json.dumps(rep, indent=1))
    return 0 if not rep["openLayers"] else 1


def _nest(args):
    import trimesh

    from .nesting import BED_PROCESSES, nest

    parts = []
    for item in args.parts:
        path, _, n = item.rpartition(":") if ":" in item and item.rsplit(":", 1)[1].isdigit() else (item, "", "1")
        parts.append((_load_mesh_file(path), int(n)))
    vol = args.volume
    if vol is None:
        from . import dfm_reference

        lim = dfm_reference.limits(args.process, args.material) if args.material else None
        if not lim or "material" not in lim:
            print(json.dumps({"error": "give --volume X Y Z (mm), or --process with --material to use the "
                                       "largest build volume Materialize lists for it"}))
            return 1
        vol = lim["material"]["buildVolume"]
    mode = args.mode or ("bed" if (args.process or "fdm") in BED_PROCESSES else "volume")
    res = nest(parts, vol, gap=args.gap, mode=mode, rotations=args.rotations, pitch=args.pitch)
    rep = res.report()
    out = args.out or "nest.stl"
    res.combined().export(out)
    rep["out"] = out
    print(json.dumps(rep if args.full else {k: v for k, v in rep.items() if k != "placements"}, indent=1))
    return 0 if not rep["unplaced"] else 2


def _external_flow(args):
    import numpy as np
    import trimesh

    from .aero import external_flow

    mesh = _load_mesh_file(args.part)
    axes = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}

    def vector(text):
        d = text.strip().lower()
        if d.lstrip("+-") in axes:
            return np.array(axes[d.lstrip("+-")], float) * (-1 if d.startswith("-") else 1)
        return np.array([float(v) for v in d.split(",")])

    try:
        rotors = None
        if args.rotors:
            rotors = _load(args.rotors)
            rotors = rotors.get("aero", rotors).get("rotors", rotors) if isinstance(rotors, dict) else rotors
        rep = external_flow(mesh, args.speed, vector(args.direction), medium=args.medium, cells=args.cells,
                            re_max=args.re_max, layers=args.layers, max_layers=args.max_layers,
                            span=vector(args.span) if args.span else None, rotors=rotors,
                            max_time=args.max_time)
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    rep.pop("_surface", None)
    rep.pop("_tunnel", None)
    if args.study:
        doc = _load(args.study)
        doc.setdefault("loadCases", []).append(rep["load_case"])
        out = args.out or os.path.splitext(args.study)[0] + "-flow.json"
        with open(out, "w") as fh:
            json.dump(doc, fh, indent=1)
        rep["study"] = out
    print(json.dumps(rep, indent=1))
    return 0


def _duct(args):
    from . import duct

    try:
        d = duct.design(_load(args.spec), base_dir=os.path.dirname(os.path.abspath(args.spec)))
        rep = {"ok": True, **d.report, "print": duct.check(d)}
        rep["ok"] = rep["print"]["ok"]
        if args.solve:
            rep["solver"] = duct.solve_laminar(d)
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    rep["out"] = args.out or os.path.splitext(args.spec)[0] + ".stl"
    d.mesh.export(rep["out"])
    if args.passage:
        d.passage.export(args.passage)
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


def _fe_export(args):
    import trimesh

    from .fe_export import export_fe
    from .spec import study_from_dict

    raw = _load(args.study)
    base = os.path.dirname(os.path.abspath(args.study))
    try:
        study = study_from_dict(raw, base_dir=base)
        mesh = _load_mesh_file(args.part)
        out = args.out or os.path.splitext(args.part)[0] + (".inp" if args.format == "abaqus" else ".bdf")
        info = export_fe(study, mesh, out, fmt=args.format, size=args.size)
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(info, indent=1))
    return 0


def _bundle(args):
    """`loadpath bundle study.json part.stl`: the part verified with its
    fields and written as a results bundle (bundle.py). A run's report.json
    beside the STL supplies the analysis grid, the outcome's report and the
    candidates for tradeoff.csv."""
    import trimesh

    from .bundle import export_bundle
    from .spec import study_from_dict
    from .verify import verify_part

    raw = _load(args.study)
    try:
        study = study_from_dict(raw, base_dir=args.base_dir or os.path.dirname(os.path.abspath(args.study)))
        mesh = _load_mesh_file(args.part)
    except (ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    grid = _verified_grid(args.part)
    kw = {"min_pitch": 0.5 * grid["pitch"], "contact_band": grid["contactBand"]} if grid else {}
    rep = verify_part(study, mesh, fields=True, **kw)
    summary, outcome = None, rep
    rp = os.path.join(os.path.dirname(os.path.abspath(args.part)), "report.json")
    if os.path.exists(rp):
        summary = _load(rp)
        outs = summary.get("outcomes") or []
        name = os.path.basename(args.part)
        o = outs[summary["best"]] if name == "best.stl" and summary.get("best") is not None else \
            next((q for q in outs if os.path.basename(q.get("stl") or "") == name), None)
        if o is not None:
            outcome = {**rep, **{k: o[k] for k in ("safetyFactor", "cases", "passes", "bucklingFactor") if k in o}}
    out = args.out or os.path.splitext(args.part)[0] + "-bundle"
    man = export_bundle(out, study, mesh, outcome, rep["fields"], summary=summary,
                        name=os.path.splitext(os.path.basename(args.part))[0], stl=args.part)
    print(json.dumps({"ok": True, "dir": out, "manifest": os.path.join(out, "manifest.json"),
                      "files": [f["path"] for f in man["files"]], "verdict": man["verdict"]}, indent=1))
    return 0


def _scan(args):
    from .scanstudy import scan_to_study
    try:
        dev = args.device
        if dev and dev.strip().startswith("{"):
            dev = json.loads(dev)
        crop = None
        if args.crop:
            v = [float(x) for x in args.crop.split(",")]
            if len(v) != 6:
                raise ValueError("--crop is xmin,ymin,zmin,xmax,ymax,zmax")
            crop = [v[:3], v[3:]]
        loads = []
        for item in args.load:
            k, _, v = item.partition("=")
            f = [float(x) for x in v.split(",")]
            if len(f) != 3:
                raise ValueError(f"--load {item!r}: write ID=FX,FY,FZ in N")
            loads.append((k, f))
        out_dir = None if args.features_only else args.out
        brief = None
        if args.brief or args.mount or args.mass is not None or args.shock is not None:
            brief = json.loads(args.brief) if args.brief else {}
            for k, v in (("mountOn", args.mount), ("family", args.family), ("hold", args.hold),
                         ("mass", None if args.mass is None else args.mass / 1000.0), ("shock", args.shock),
                         ("clamp", args.clamp)):
                if v is not None:
                    brief[k] = v
            brief.setdefault("mountOn", "bar")
        r = scan_to_study(args.scan, out_dir, device=dev, units=args.units, scale=args.scale, up=args.up,
                          crop=crop, keep=args.keep, reference=args.reference or None, known=args.known or None,
                          support=args.support or None, loads=loads or None, material=args.material,
                          process=args.process, grow=args.grow, confidence=args.confidence, bar_fit=args.fit,
                          max_points=args.max_points, brief=brief,
                          families=[args.family] if args.family else None,
                          reference_objects=tuple(args.reference_object or ["card"]),
                          clamp=None if brief else args.clamp, mu=args.mu)
        if args.mesh:
            from .scan import load_scan, reconstruct
            s = load_scan(args.scan, device=dev, units=args.units, scale=args.scale, up=args.up, crop=crop,
                          keep=args.keep, max_points=args.max_points)
            m, info = reconstruct(s)
            m.export(args.mesh)
            r["mesh"] = {"path": args.mesh, **info["report"]}
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    rep = r["report"]
    out = {"ok": True, **r["summary"], "scale": rep.get("scale"), "units": rep.get("units"),
           "spacingP95": rep.get("spacing", {}).get("p95"), "noiseCorrelation": rep.get("noise", {}).get("neighbourCorrelation"),
           "deviceSource": rep.get("device", {}).get("source"), "asks": r.get("asks", []),
           "todo": r.get("todo", [])}
    if r.get("scaledBy"):
        out["scaledBy"] = r["scaledBy"]
    if r.get("plan"):
        out["picked"] = r["plan"].get("picked")
    if r.get("clamp"):
        c = r["clamp"]
        out["clamp"] = {k: c.get(k) for k in ("ok", "bolts", "size", "preloadN", "tighteningTorqueNm", "gap",
                                              "slipMargin", "openMargin", "warning", "verdict") if c.get(k) is not None}
    if r["features"].get("selfConsistency"):
        out["selfConsistency"] = r["features"]["selfConsistency"]["verdict"]
    if "studyPath" in r:
        out["study"] = r["studyPath"]
        out["clearance"] = r["clearance"]
    if "mesh" in r:
        out["mesh"] = r["mesh"]
    if args.out and not args.features_only:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "scan-report.json"), "w") as fh:
            json.dump({"report": rep, "features": r["features"]}, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    return 0


def _import(args):
    from .cadimport import import_part

    pick = "all" if args.pick == ["all"] else args.pick or None
    try:
        if args.features_only:
            r = import_part(args.part, tolerance=args.tolerance, part=pick)
            print(json.dumps({**r["summary"], "suggested": r["features"]["suggested"]}, indent=1))
            return 0
        loads = []
        for item in args.load:
            k, _, v = item.partition("=")
            f = [float(x) for x in v.split(",")]
            if len(f) != 3:
                raise ValueError(f"--load {item!r}: write ID=FX,FY,FZ in N")
            loads.append((k, f))
        out = import_part(args.part, args.out, tolerance=args.tolerance, part=pick, space=args.space, grow=args.grow,
                          material=args.material or "petg", force=args.force, pad=args.pad,
                          safety_factor=args.safety_factor, process=args.process, support=args.support,
                          loads=loads or None, ring=args.ring)
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    f = out["features"]
    stem = out["study"]["name"]
    given = bool(loads)
    todo = [] if given else [f"replace the placeholder load ({f['suggested'].get('note', 'none suggested')}): "
                             "--load ID=FX,FY,FZ with an interface id below, one load case per --load"]
    if not args.material:
        todo.append("material is the default (petg, FDM): pass --material/--process for anything else")
    if args.space == "part" and not args.grow:
        todo.append("the design space is the part as drawn, so the optimizer can only remove material from it: "
                    "to lighten within the same envelope, or let it find a new shape, use --space box (or hull)")
    if f.get("pieces", 1) > 1:
        todo.append(f"the {f['bodies']} bodies read do not join: they are {f['pieces']} separate pieces. Name the one "
                    "to design with --part NAME/1, NAME/2, ...")
    setup = {"setup": {"support": args.support or f["suggested"].get("support"),
                       "loads": [{"interface": k, "force": v} for k, v in loads]}} if given else \
        {"suggested": f["suggested"]}
    print(json.dumps({"ok": True, "study": os.path.join(args.out, f"{stem}.study.json"),
                      "features": os.path.join(args.out, f"{stem}.features.json"),
                      **out["summary"], **setup, "material": args.material or "petg",
                      "todo": todo, **({"healed": f["healed"]} if "healed" in f else {})}, indent=1))
    return 0


def _assembly(args):
    from .assembly import Payload, Robot, derive_study

    robot = Robot.from_urdf(args.urdf)
    study = _load(args.study)
    base = os.path.dirname(os.path.abspath(args.study))
    payload = None
    if args.payload > 0:
        link = args.payload_link
        if link is None:
            # down the chain of revolute joints from the part to its end (the tool)
            link = robot.joints[args.joint or robot.far_joint(args.link)].child
            while True:
                kids = [j for j in robot.order if j.parent == link and j.type in ("revolute", "continuous")]
                if len(kids) != 1:
                    break
                link = kids[0].child
        payload = Payload(args.payload, link, tuple(float(v) for v in args.payload_at.split(",")),
                          radius=args.payload_radius, min_kg=0.0)
    from . import quick
    sweep_kw = {"samples": quick.assembly_samples(args.samples), "ramp": args.ramp, "push": args.push, "contact_max": args.contact_max,
                "balanced": tuple(j for j in args.balanced.split(",") if j), "joint": args.joint}
    os.makedirs(args.out, exist_ok=True)
    derived, report = derive_study(robot, args.link, study, args.region, payload=payload, keep_cases=args.keep_cases,
                                   sweep_space=not args.no_space, k=args.cases, method=args.method,
                                   sweep_kw=sweep_kw, space_kw={"clearance": args.clearance}, out_dir=args.out,
                                   base_dir=base, frame=args.frame, cycles={k: float(v) for k, v in
                                                          (kv.split("=") for kv in args.cycles.split(",") if kv)})
    # the study's own mesh paths are relative to its folder: make them absolute
    for key in ("designSpace", "preserve", "keepOut"):
        for item in derived.get(key, []):
            sh = item.get("shape", item)
            if sh.get("type") == "mesh" and sh.get("path") and not os.path.isabs(sh["path"]) \
                    and not os.path.exists(os.path.join(args.out, sh["path"])):
                sh["path"] = os.path.join(base, sh["path"])
    name = os.path.splitext(os.path.basename(args.study))[0]
    with open(os.path.join(args.out, f"{name}.derived.json"), "w") as fh:
        json.dump(derived, fh, indent=1)
    with open(os.path.join(args.out, "assembly.json"), "w") as fh:
        json.dump(_jsonable(report), fh, indent=1)
    print(json.dumps(_jsonable({k: v for k, v in report.items() if k != "states"}), indent=1))
    return 0


def _making_summary(m: dict) -> dict:
    """The headline numbers of a manufacturing report (manufacture.report)."""
    out = {}
    a = m.get("access")
    if a:
        out["undercutVolume"] = a["undercutVolume"] - a["undercutInKeepOuts"]
        # the part the drawn keep-outs force (tunnels, side bores) is reported beside it, never dropped
        out["undercutForcedByKeepOuts"] = a.get("undercutForced", a["undercutInKeepOuts"])
        if a.get("secondSetup"):
            out["secondSetup"] = a["secondSetup"]
    d = m.get("draft")
    if d:
        out["draft"] = {k: d.get(k) for k in ("required", "underDraftedArea", "underDraftedShare", "p5Draft",
                                              "parting")}
    mc = m.get("machining")
    if mc:
        out["machining"] = {"minutes": round(mc["minutes"]["total"], 1), "cost": round(mc["cost"]["total"], 2),
                            "setups": mc["setups"], "toolUnreachableVolume": mc["toolUnreachableVolume"],
                            "maxStickoutToDiameter": round(mc["maxStickoutToDiameter"], 2)}
        for k in ("drillingSides", "beyondReachVolume", "openingsNoSideReaches"):
            if mc.get(k):
                out["machining"][k] = mc[k]
    if m.get("maxMember"):
        out["maxMember"] = m["maxMember"]
    return out


# flags that only choose what a run writes, honoured when given with --resume
_RESUME_OUTPUTS = ("step", "step_surface", "no_render", "no_bundle")
_OUTPUT_DEFAULTS = {"step_surface": "smooth"}


def _remesh(args):
    """A run's saved optimized field meshed again and verified: the same
    reconstruction and check `run` gives an outcome, without the optimizer."""
    from .domain import build_domain
    from .reconstruct import reconstruct
    from .spec import study_from_dict
    from .study import _margin, fragment_warnings, load_field, mesh_fidelity
    from .tasks import check_study
    from .verify import verify_part

    raw = _load(args.study)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.study))
    checked = check_study(raw, base)
    if not checked["ok"]:
        print(json.dumps(checked, indent=2))
        return 2
    study = study_from_dict(raw, base_dir=base)
    xphys, pitch = load_field(args.field)
    domain = build_domain(study, pitch=pitch)
    if domain.n_elem != len(xphys):
        # `run` optimizes thin drawn walls as cut cells, on a coarser grid
        domain = build_domain(study, pitch=pitch, cut_walls=True)
    if domain.n_elem != len(xphys):
        print(json.dumps({"ok": False, "error": f"{args.field} has {len(xphys)} cells and this study's grid at "
                                                f"pitch {domain.pitch:g} has {domain.n_elem}: not the same "
                                                "study (or design space) the field was optimized on"}))
        return 2
    mesh, info = reconstruct(study, domain, xphys)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.basename(args.field).split(".")[0]
    stl = os.path.join(args.out, stem + ".stl")
    mesh.export(stl)
    rep = {"ok": True, "stl": stl, "pitch": domain.pitch, "reconstruction": info}
    warnings = fragment_warnings(info, mesh)
    fid = mesh_fidelity(domain, xphys, mesh)
    if fid is not None:
        rep["meshFidelity"] = fid
    if not args.no_verify:
        report = verify_part(study, mesh, min_pitch=0.5 * domain.pitch, contact_band=domain.pitch)
        m = _margin(study, report)
        if m is not None:
            report["margin"] = m
        warnings = report.get("warnings", []) + warnings
        rep["verify"] = {k: v for k, v in report.items() if k != "warnings"}
    rep["warnings"] = warnings
    _write_report(args.out, rep)
    return 0


def _fair(args):
    """meshfair.fair_mesh on a finished part against its study's drawn shapes and keep-outs;
    the report is printed, the result is for `verify` to re-check (mass, SF, intrusion)."""
    import trimesh

    from .fields import load_study
    from .meshfair import fair_axial, fair_mesh

    raw = _load(args.study)
    study = load_study(args.study, args.base_dir or os.path.dirname(os.path.abspath(args.study)), raw.get("material"))
    shapes = [r.shape for r in list(study.preserve) + list(study.keep_out)]
    out = args.out or os.path.splitext(args.part)[0] + ".faired.stl"
    mesh = trimesh.load(args.part)
    faired, rep = fair_mesh(mesh, shapes, max_move=args.max_move)
    if args.axial:
        faired, rep["axial"] = fair_axial(faired, shapes, max_move=args.max_move)
    faired.export(out)
    print(json.dumps({"ok": True, "out": out, **rep}, indent=1))
    return 0


def _verify(args):
    """A finished part (an STL, or a run's folder: its best outcome) checked
    against a study: the same check `run` gives its outcomes."""
    import trimesh

    from . import quick
    from .domain import choose_pitch
    from .spec import study_from_dict
    from .study import _margin
    from .tasks import check_study
    from .verify import verify_part

    raw = _load(args.study)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.study))
    checked = check_study(raw, base)
    if not checked["ok"]:
        print(json.dumps(checked, indent=2))
        return 2
    part = args.part
    if os.path.isdir(part):
        rep = os.path.join(part, "report.json")
        if not os.path.exists(rep):
            print(json.dumps({"ok": False, "error": f"{part} is a folder with no report.json: name the STL"}))
            return 2
        r = _load(rep)
        if r.get("best") is None:
            print(json.dumps({"ok": False, "error": f"{rep} has no best outcome: name the STL"}))
            return 2
        # report.json names it as seen from where `run` ran: look beside the report
        part = os.path.join(part, os.path.basename(r["outcomes"][r["best"]]["stl"]))
    if not os.path.exists(part):
        print(json.dumps({"ok": False, "error": f"no such part: {part}"}))
        return 2
    study = study_from_dict(raw, base_dir=base)
    mesh = _load_mesh_file(part)
    pitch = choose_pitch(study)
    # the default grid matches the run's own check (no finer than half the
    # design cell); --cells asks for a grid, so it gets one: it used to be
    # floored to that same pitch, and 120k cells read exactly as 60k did
    asked = args.cells is not None
    rep = verify_part(study, mesh, max_cells=quick.verify_cells(args.cells if asked else 60_000),
                      min_pitch=None if asked else 0.5 * pitch, contact_band=pitch,
                      max_pitch=None if asked or quick.on() else pitch)
    if study.access is not None or study.pattern is not None or study.max_member is not None:
        # draft, undercuts, tool reach and the machining estimate, on the
        # study's own design grid (manufacture.report)
        from .domain import build_domain
        from .manufacture import report as manufacturing_report

        making = manufacturing_report(study, build_domain(study, pitch=pitch), mesh)
        if making:
            rep["manufacturing"] = making
            rep.setdefault("warnings", []).extend(making.get("warnings", []))
    m = _margin(study, rep)
    from .surfaceread import finished, sentences
    from .surfaceread import read as read_surface
    surf = read_surface(study, mesh)
    rep.setdefault("warnings", []).extend(sentences(surf))
    good = None if m is None else bool(m >= 1.0 and rep.get("bodies", 1) <= 1)
    summary = {"ok": True, "part": part, "study": args.study, "mass": rep["mass"],
               "safetyFactor": rep.get("safetyFactor"), "margin": m,
               "passes": good, "finished": finished(good, surf), "surface": surf,
               "safetyFactorMethod": "voxel", "analysisPitch": rep.get("analysisPitch"),
               "keepOutIntrusion": rep.get("keepOutIntrusion"), "preserveMissing": rep.get("preserveMissing"),
               "bodies": rep.get("bodies"),
               **({"manufacturing": _making_summary(rep["manufacturing"])} if rep.get("manufacturing") else {}),
               **({"durabilitySafetyFactor": rep["durability"].get("safetyFactor")}
                  if isinstance(rep.get("durability"), dict) else {}),
               "warnings": list(rep.get("warnings") or []),
               "cases": {c["name"]: {"safetyFactor": c.get("safetyFactor"), "deflection": c.get("deflection"),
                                     "peakStress": c.get("peakStress"), "peakAt": c.get("peakAt")}
                         for c in rep.get("cases", [])},
               "report": rep}
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "verify.json"), "w") as fh:
            json.dump(_jsonable(summary), fh, indent=2)
    print(json.dumps(_jsonable({k: v for k, v in summary.items() if k != "report"}), indent=2))
    return 0


def _rebuild(args):
    from .editverb import edit

    edits = []
    for item in args.set:
        path, _, val = item.partition("=")
        try:
            edits.append({"path": path, "value": json.loads(val)})
        except ValueError:
            edits.append({"path": path, "value": val})
    try:
        handles = json.loads(args.handles) if getattr(args, "handles", None) else None
        rec = edit(args.prev, args.study, args.out, edits=edits or None, handles=handles, policy=args.policy,
                   dry_run=args.dry_run, run_args=["--quick"] if args.quick else None)
    except (ValueError, KeyError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(_jsonable(rec), indent=2))
    return 0


def _materials(args):
    from .calibration import list_cards
    from .material_library import card_names, describe
    from .materials import MATERIALS, _ALIASES

    if getattr(args, "stock", False):
        # bought members' cards (study `stock`): laminates, their laminae, adhesives, with sources
        from .stock import describe_cards

        print(json.dumps(describe_cards(), indent=1))
        return 0
    if args.name:
        key = args.name.strip().lower()
        out = describe(_ALIASES.get(key, key))
        if key in list_cards():
            out = {"calibrated": key, "note": "a calibrated card of this name overrides the library one",
                   "library": out}
        if out is None:
            print(f"unknown material {args.name!r}; known: {', '.join(card_names())}", file=sys.stderr)
            return 1
        print(json.dumps(out, indent=1))
        return 0
    rows = [{"name": k, "title": MATERIALS[k].note, "E": MATERIALS[k].E, "strength": MATERIALS[k].strength,
             "strengthZ": MATERIALS[k].strength_z, "density": MATERIALS[k].density,
             "processes": list(MATERIALS[k].processes)} for k in card_names()]
    print(json.dumps({"library": rows, "calibrated": list_cards()}, indent=1))
    return 0


def _put_json(path: str, obj) -> None:
    """Written whole beside the file and swapped in: a poll that opened
    status.json between a plain write's truncate and its first byte read an
    empty file (the MCP status call failed on a JSON error that way)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def _run_pid() -> int:
    """The process that stands for this run: its watcher (membudget.guard), which outlives a restart, else this one."""
    return int(os.environ.get("LOADPATH_RUN_PID") or os.getpid())


def _run_started() -> float:
    """When the run began: a part restarted by its watcher keeps the clock (--time-limit) of the first."""
    return float(os.environ.get("LOADPATH_RUN_STARTED") or time.time())


def run_status(out: str) -> dict:
    """out/status.json, with `running` checked against the process: a run
    the OOM killer or a closed shell took down (SIGKILL) never gets to write
    its own end, and its status kept reading `running` with a dead pid."""
    path = os.path.join(out, "status.json")
    if not os.path.exists(path):
        return {"state": "none", "error": f"no {path}: the run has not started, or --out was another folder"}
    with open(path) as fh:
        st = json.load(fh)
    part = os.path.join(out, "partial", "outcomes.jsonl")
    if os.path.exists(part):
        rows = {}      # by STL: a part read again (its tet check) is written again, and the last line stands
        with open(part) as fh:
            for line in fh:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[o.get("stl") or len(rows)] = o
        st["partialOutcomes"] = len(rows)
        ok = [o for o in rows.values() if o.get("passes") and o.get("mass") is not None]
        if ok and st.get("state") != "done":
            # The lightest passing part so far, a confirmed one when there
            # is one: `confirmed` true means it has passed the re-check the
            # delivered part gets (the tet cross-check, or the finer grid
            # where that does not run), so it can be handed over now and
            # the run left to look for a lighter one. Unconfirmed, it has
            # passed its analysis grid only and may still fail the
            # re-check: `loadpath verify` it before delivering.
            conf = [o for o in ok if o.get("confirm")]
            b = min(conf or ok, key=lambda o: o["mass"])
            st["bestSoFar"] = {"stl": os.path.join(os.path.abspath(out), "partial", b.get("stl", "")),
                               "mass": b["mass"], "safetyFactor": b.get("safetyFactor"),
                               "volumeFraction": b.get("volumeFraction"), "confirmed": bool(conf),
                               **({"confirmedBy": b["confirm"].get("method") or "voxel-fine"} if conf else {}),
                               **({"afterSeconds": round(float(b["at"]) - float(st["started"]))}
                                  if b.get("at") and st.get("started") else {})}
    if st.get("state") == "running" and st.get("pid"):
        alive = True
        try:
            os.kill(int(st["pid"]), 0)
            with open(f"/proc/{int(st['pid'])}/cmdline", "rb") as fh:
                alive = b"loadpath" in fh.read()
        except ProcessLookupError:
            alive = False
        except (OSError, ValueError):
            pass
        if not alive:
            st["state"] = "died"
            st["hint"] = ("the process is gone without writing an end: killed (out of memory, a machine "
                          "restart, or the shell that launched it). Outcomes found so far are in out/partial/. "
                          "Continue it detached with `setsid nohup loadpath run --resume OUT > run.log 2>&1 "
                          "< /dev/null &`: finished optimizations are kept and the one in progress goes on "
                          "from its last checkpoint; if it was memory, set LOADPATH_CONFIRM_CELLS lower or "
                          "resolution.maxElements and start fresh")
            if os.path.exists(os.path.join(out, "checkpoint", "run.json")):
                st["resumable"] = True
    if st.get("started") and st.get("state") == "running":
        st["elapsedSeconds"] = round(time.time() - float(st["started"]))
    return st


def _run_checkpoint(p, args, argv):
    """`run`: checkpoints under OUT/checkpoint (checkpoint.py), and with
    --resume OUT the interrupted run's own arguments, read back from there."""
    import hashlib

    from . import checkpoint

    if args.resume:
        out = os.path.abspath(args.resume)
        try:
            with open(os.path.join(out, "checkpoint", checkpoint.RUN_FILE)) as fh:
                saved = json.load(fh)
        except (OSError, ValueError):
            print(json.dumps({"ok": False, "error": f"{out} holds no resumable run "
                                                    f"(no checkpoint/{checkpoint.RUN_FILE})"}))
            return None
        given = args
        args = p.parse_args(saved["argv"])
        # what to write is not part of the design problem: a STEP asked for
        # on resume (the run's own argv had none) is written, not dropped
        for k in _RESUME_OUTPUTS:
            if getattr(given, k, None) not in (None, False, _OUTPUT_DEFAULTS.get(k)):
                setattr(args, k, getattr(given, k))
        cwd = saved["cwd"]
        args.study = os.path.join(cwd, args.study)
        args.base_dir = args.base_dir and os.path.join(cwd, args.base_dir)
        args.out = out
        args.resume = out
        try:
            with open(args.study, "rb") as fh:
                sha = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            sha = None
        if sha != saved.get("studySha256"):
            # every optimization's key holds its design problem, so a changed
            # study runs fresh where it changed; still worth saying
            print(f"loadpath: {args.study} changed since the run started: optimizations of a changed "
                  "problem run again", file=sys.stderr)
        if saved.get("code") != checkpoint.code_version():
            print("loadpath: loadpath's code changed since the run started: the optimizations it finished are "
                  "kept as the older code made them, the rest run on the new code", file=sys.stderr)
        checkpoint.start(out, resume=True)
        return args
    if args.study is None:
        p.error("run: give a study, or --resume OUT")
    if args.no_checkpoint:
        return args
    root = checkpoint.start(args.out, resume=False)
    with open(args.study, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    saved = [a for a in argv if a != "--no-checkpoint"]
    # the study as it ran: what `loadpath rebuild` diffs an edit against
    if not (os.path.exists(os.path.join(args.out, "study.json"))
            and os.path.samefile(args.study, os.path.join(args.out, "study.json"))):
        shutil.copy(args.study, os.path.join(args.out, "study.json"))
    from .rebuild import record_inputs
    try:
        record_inputs(args.study, args.base_dir or os.path.dirname(os.path.abspath(args.study)), args.out)
    except (OSError, ValueError):
        pass    # a study that does not read is reported by the run itself
    with open(os.path.join(root, checkpoint.RUN_FILE), "w") as fh:
        json.dump({"argv": saved, "cwd": os.getcwd(), "studySha256": sha, "code": checkpoint.code_version(),
                   "started": time.time()}, fh, indent=1)
    return args


def main(argv=None):
    p = argparse.ArgumentParser(prog="loadpath", description="Generative design for manufactured parts.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="optimize, mesh and verify a study")
    r.add_argument("study", nargs="?", help="the study JSON (not with --resume: the run's own is used)")
    r.add_argument("--resume", metavar="OUT",
                   help="continue a run that was killed partway (a container reset): OUT is its --out folder. "
                        "Optimizations it finished are taken from OUT/checkpoint, the one it was in continues "
                        "from its last checkpoint (written every few minutes), with the run's own study and "
                        "options; the result is the one the uninterrupted run would have delivered")
    r.add_argument("--no-checkpoint", action="store_true",
                   help="do not write OUT/checkpoint (the run then cannot be resumed)")
    r.add_argument("--out", default="loadpath-out")
    r.add_argument("--no-render", action="store_true")
    r.add_argument("--viewer", choices=["best", "all", "none"], default="best",
                   help="interactive HTML viewer (viewer.html) for the best outcome, all of them, or none")
    r.add_argument("--base-dir", help="folder relative mesh paths resolve against (default: the study's)")
    r.add_argument("--no-bundle", action="store_true",
                   help="skip the results bundle (out/bundle: part.glb, analysis.vtu, surface.vtp, tradeoff.csv "
                        "and manifest.json: the simulation's fields and meaning, for other viewers)")
    r.add_argument("--step-surface", choices=["facets", "smooth", "subd"], default="smooth",
                   help="with --step: the organic body as smooth Bezier patches (default; facets where they do not "
                        "come out a valid solid), facets, or a fitted subdivision surface in few B-spline faces "
                        "(subd; the surface extra)")
    r.add_argument("--step", action="store_true",
                   help="also write the best outcome as STEP: keep-outs, preserved shapes and the design space "
                        "exact (planes, cylinders), the organic body as --step-surface says (needs loadpath[step])")
    r.add_argument("--3mf-coordinates", dest="mm_coordinates", choices=["bed", "study"], default="bed",
                   help="multiMaterial studies: the 3MF placed for printing (bed: build direction +z, on the bed "
                        "at 128,128; default) or in the study's coordinates (study), as the STLs are")
    r.add_argument("--time-limit", type=float, metavar="MINUTES",
                   help="stop searching after MINUTES and deliver the best outcome verified by then (or set "
                        "LOADPATH_TIME_LIMIT): a run's length depends on how the search goes, an agent's "
                        "time does not")
    r.add_argument("--memory-limit", type=float, metavar="GB",
                   help="stop the run before it holds more than GB (default: before the machine is full). A stopped "
                        "run goes on once from its checkpoint with one thing at a time, then ends with the reason")
    r.add_argument("--ignore-memory", action="store_true",
                   help="start even when the grid alone needs more memory than is free (the run is still watched)")
    r.add_argument("--recall", action="store_true",
                   help="start from what earlier runs on the same design space found (recall.py; "
                        "or set LOADPATH_RECALL=1)")
    rm = sub.add_parser("remesh", help="mesh a run's saved optimized field again (out/<name>-NN.field.npz) and "
                                       "verify it, without optimizing: after a meshing fix, or to check one")
    rm.add_argument("study")
    rm.add_argument("field", help="a .field.npz `run` saved beside an outcome's STL (or a .npy of xphys)")
    rm.add_argument("--out", default="loadpath-remesh")
    rm.add_argument("--base-dir", help="folder relative mesh paths resolve against (default: the study's)")
    rm.add_argument("--no-verify", action="store_true", help="mesh only: skip the stress check")
    rp = sub.add_parser("replay", help="add the optimization's playback to a run's viewer.html (10 to 30 s; `run` "
                                       "only records it)")
    rp.add_argument("out", help="the run's OUT folder")
    rb = sub.add_parser("rebuild", help="old name of `edit` on a study folder or surface output (docs/REBUILD.md)")
    rb.add_argument("prev", help="the previous run's OUT folder")
    rb.add_argument("study", nargs="?", help="the edited study JSON (or give --set)")
    rb.add_argument("--set", action="append", default=[], metavar="PATH=JSON",
                    help="edit the previous study: PATH like loadCases[push].loads[0].force=[0,700,0] (list items by id or name)")
    rb.add_argument("--out", required=True, help="folder for the rebuilt part and rebuild.json")
    rb.add_argument("--policy", choices=["auto", "keep", "step", "warm", "cold"], default="auto")
    rb.add_argument("--dry-run", action="store_true", help="print what changed and which stages it reaches; run nothing")
    rb.add_argument("--handles", metavar="JSON", help="surface edit: a JSON list of handle moves on a resurface "
                    "output PREV (docs/SURFACE-EDIT.md); needs loadpath.surfedit")
    rb.add_argument("--quick", action="store_true", help="pass --quick to the run a failing keep falls back to")
    stp = sub.add_parser("status", help="is a background run still going? reads out/status.json and checks its "
                                        "process is alive (a killed run cannot update the file itself)")
    stp.add_argument("out", nargs="?", default="out", help="the run's --out folder (default out)")
    stp.add_argument("--wait", type=float, metavar="SECONDS",
                     help="block until the run ends or SECONDS pass, then print its status: one call that fits "
                          "under an agent's tool timeout (say --wait 540), repeated until the state is not "
                          "running. Exit code 0 done, 1 failed/killed/died, 3 still running")
    v = sub.add_parser("verify", help="check a finished part against a study: mass, SF per load case, keep-outs")
    v.add_argument("study")
    v.add_argument("part", help="the part's STL, or a `run` output folder (its best outcome)")
    v.add_argument("--out", help="also write verify.json (with the full report) here")
    v.add_argument("--cells", type=int, default=None,
                   help="analysis grid cells (default: 60000, no finer than half the study's design cell, as "
                        "`run` checks; given, the grid is about this many cells whatever the design cell)")
    v.add_argument("--base-dir", help="folder relative mesh paths resolve against (default: the study's)")
    fr = sub.add_parser("fair", help="fair a finished part's free surfaces (ripples, lumps) within a move cap; "
                                     "drawn faces, bores and keep-outs stay exact")
    fr.add_argument("study")
    fr.add_argument("part", help="the part's STL")
    fr.add_argument("--out", help="the faired STL (default <part>.faired.stl)")
    fr.add_argument("--max-move", type=float, default=0.15, help="mm any vertex may move (default 0.15)")
    fr.add_argument("--axial", action="store_true", help="also fair 4-5 mm beading along struts (fair_axial); "
                                                         "use with --max-move 0.3")
    fr.add_argument("--base-dir", help="folder relative mesh paths resolve against (default: the study's)")
    c = sub.add_parser("check", help="validate a study and report the voxel problem (or a heat exchanger "
                                     "spec: its design grid and memory; a lattice or field graph: lint)")
    c.add_argument("study")
    c.add_argument("--base-dir")
    s = sub.add_parser("schema", help="print the JSON Schema for a study, heat exchanger, lattice or field graph")
    s.add_argument("kind", nargs="?", default="study", choices=["study", "heatExchanger", "lattice", "field",
                                                                "handoff", "split", "enclosure", "wires", "antenna",
                                                                "stack", "freeform", "bundle"])
    e = sub.add_parser("examples", help="list the packaged examples, or print one")
    e.add_argument("name", nargs="?")
    lt = sub.add_parser("lattice", help="fill a finished part with a stress-graded TPMS lattice")
    lt.add_argument("study")
    lt.add_argument("part", help="the part's STL (an outcome of `run`)")
    lt.add_argument("--options", help="lattice options JSON file (default: the study's \"lattice\")")
    lt.add_argument("--out", default="loadpath-out")
    lt.add_argument("--no-render", action="store_true")
    lt.add_argument("--base-dir")
    h = sub.add_parser("heatx", help="design (or --size) a two-fluid TPMS heat exchanger")
    h.add_argument("spec")
    h.add_argument("--out", help="output folder (default loadpath-out; with --size: also write sizing.json "
                                 "and best.json there)")
    h.add_argument("--size", action="store_true", help="only sweep cell and wall for the duty (seconds)")
    h.add_argument("--objective", choices=["effectiveness", "mass", "pressure", "metal"],
                   help="--size ranking: best effectiveness (default), least mass meeting the limits (metal: the "
                        "same), or least pressure drop against the limits; overrides the spec's sizing.objective")
    h.add_argument("--min-effectiveness", type=float, help="--size: drop candidates below this")
    h.add_argument("--splits", help="--size: first fluid's shares of the void to sweep, e.g. 0.5,0.6,0.66")
    h.add_argument("--max-pressure-drop", metavar="FLUID=PA,...",
                   help="--size: drop candidates over these pressure drops, e.g. coolant=2000,water=2000")
    h.add_argument("--min-wall", type=float,
                   help="--size: thinnest wall to try, mm (default the process's minimum: fdm 0.8, lpbf 0.5)")
    h.add_argument("--axes", choices=["xy", "yx"],
                   help="--size with an envelope: the first fluid runs along axes[0] (default: both tried; the "
                        "spec's axes pins it too)")
    h.add_argument("--max-points", type=int,
                   help="design grid cap (default 16000000, about 6.6 GB at its peak); --size keeps only "
                        "designs that mesh within it")
    h.add_argument("--force", action="store_true",
                   help="design even when the estimated peak memory is over what is free")
    h.add_argument("--no-render", action="store_true")
    h.add_argument("--no-viewer", action="store_true", help="skip the interactive HTML viewer")
    h.add_argument("--base-dir")
    fg = sub.add_parser("field", help="mesh a field graph: implicit part with field-driven walls, lattices, fillets")
    fg.add_argument("graph")
    fg.add_argument("--out", default="loadpath-out")
    fg.add_argument("--pitch", type=float, help="mesh grid, mm (overrides the graph's mesh.pitch)")
    fg.add_argument("--node", help="mesh this node instead of the graph's output (a copy's nodes: <copy>__<node>)")
    fg.add_argument("--decimate", type=float, metavar="MM", help="thin the triangles where the mesh stays within "
                                                                 "MM of the surface (e.g. 0.02)")
    fg.add_argument("--stream", action="store_true", help="write the STL slab by slab in bounded memory "
                                                          "(huge lattices; skips the checks that need the mesh)")
    fg.add_argument("--no-render", action="store_true")
    fg.add_argument("--step", action="store_true", help="also write a STEP file (exact planes and cylinders; "
                                                         "needs loadpath[step])")
    fg.add_argument("--lattice-3mf", action="store_true",
                    help="also write <name>-lattice.3mf with the lattice as a lattice (implicit TPMS level set or "
                         "beam lattice; needs loadpath[3mf])")
    fg.add_argument("--base-dir")
    tu = sub.add_parser("tune", help="tune a field graph's numbers (its `tune` block) for the lightest part "
                                     "that still meets a study's safety factor and deflection")
    tu.add_argument("graph")
    tu.add_argument("--out", default="loadpath-tune")
    tu.add_argument("--evaluations", type=int, help="analyses to spend (overrides tune.evaluations)")
    tu.add_argument("--base-dir")
    lo_ = sub.add_parser("lattice-orient", help="turn a field graph's lattice cells (their `orient`) to line "
                                                "their stiff directions up with the load: best safety factor "
                                                "or stiffness at the same mass")
    lo_.add_argument("graph")
    lo_.add_argument("--study", help="study JSON or example:<name> (default: the graph's tune.study)")
    lo_.add_argument("--objective", choices=["safetyFactor", "stiffness"], default="safetyFactor")
    lo_.add_argument("--cells", type=int, default=15000, help="homogenized analysis cells per evaluation")
    lo_.add_argument("--refine", type=int, default=16, help="Nelder-Mead evaluations after the screen")
    lo_.add_argument("--zones", type=int, default=1, help="split the lattice into this many zones by stress "
                                                          "direction and turn each its own way (orient.zones)")
    lo_.add_argument("--seam", type=float, default=1.0, help="zones: mm solid plate between zones (orient.seam), "
                                                             "0 for cross-faded zones (unconfirmed, read too stiff)")
    lo_.add_argument("--confirm", choices=["auto", "resolved", "none"], default="auto",
                     help="a lattice cut open at bare faces: auto keeps its cells as laid (the homogenized check "
                          "misreads turned against square-cut cells there), resolved checks the turn at full "
                          "resolution (minutes), none trusts the homogenized reading")
    lo_.add_argument("--resolved-pitch", type=float, help="mm voxels for --confirm resolved (default wall/6)")
    lo_.add_argument("--out", default="loadpath-lattice-orient")
    lo_.add_argument("--base-dir")
    rc = sub.add_parser("resolved-check", help="full-resolution voxel FE of a field graph's part, lattice "
                                               "struts and sheets resolved (the arbiter for homogenized readings)")
    rc.add_argument("graph")
    rc.add_argument("--study", help="study JSON or example:<name> (default: the graph's tune.study)")
    rc.add_argument("--pitch", type=float, help="mm (default: the lattice wall / 6)")
    rc.add_argument("--band", type=float, help="contact band, mm (default one lattice cell)")
    rc.add_argument("--max-cells", type=int, default=4_000_000)
    rc.add_argument("--base-dir")
    lg = sub.add_parser("lattice-grade", help="grade a field graph's lattice wall to the stress (fully stressed, "
                                              "on the anisotropic homogenized check), optionally turning its cells")
    lg.add_argument("graph")
    lg.add_argument("--study", help="study JSON or example:<name> (default: the graph's tune.study)")
    lg.add_argument("--target-sf", type=float, help="safety factor to size to (default: the study's goal)")
    lg.add_argument("--orient", help="'uniform' (one direction) or N (zones) to turn the cells too")
    lg.add_argument("--seam", type=float, default=1.0, help="zones: mm solid plate between zones (0: none)")
    lg.add_argument("--confirm", choices=["auto", "none"], default="auto",
                    help="auto: a lattice cut open at bare faces is graded but not turned (unconfirmed there)")
    lg.add_argument("--wall-min", type=float, help="mm (default: the process's minimum feature, at least 0.6)")
    lg.add_argument("--wall-max", type=float, help="mm (default: density 0.6)")
    lg.add_argument("--cells", type=int, default=15000)
    lg.add_argument("--out", default="loadpath-lattice-grade", help="folder for graded.json and its density "
                                                                    "grid (inside the graph's folder)")
    lg.add_argument("--base-dir")
    co = sub.add_parser("cores", help="tune each core option (hollow, ribbed, lattice...) of a part and pick the "
                                      "lightest that meets its loads and can be built by each process")
    co.add_argument("spec")
    co.add_argument("--out", default="loadpath-cores")
    co.add_argument("--process", help="comma-separated: fdm, sls, mjf (overrides the spec's processes)")
    co.add_argument("--base-dir")
    sw = sub.add_parser("switch", help="a target-force push pad: minimize the volume inside a fixed exterior so "
                                       "a press anywhere on the touch area fires a switch at a chosen force "
                                       "(the study's switch block)")
    sw.add_argument("study")
    sw.add_argument("--out", default="loadpath-switch")
    sw.add_argument("--pitches", help="comma-separated mm, coarse to fine (default: switch.pitches)")
    sw.add_argument("--iterations", help="comma-separated, per pitch")
    sw.add_argument("--nonlinear", action=argparse.BooleanOptionalAction, default=None,
                    help="the large-deflection fire-force check (default: switch.nonlinear, on unless the study "
                    "turns it off); --no-nonlinear skips it")
    sw.add_argument("--skin-review", action="store_true",
                    help="read the bare skin only, in seconds, before designing anything: which presses the fixed "
                         "exterior alone puts over their ceilings, where, and what the designer could change "
                         "(report skinReview; nothing is optimized or edited)")
    sw.add_argument("--lattice", help="a graded lattice instead of ribs: TYPE[:CELL_MM[:MODE]], e.g. "
                    "octet:5:where-needed (default: switch.lattice, if the study has one)")
    sw.add_argument("--base-dir")
    ho = sub.add_parser("handoff", help="a designer's handoff: the exterior and the component CAD in, a push-pad "
                                        "study out (keep-outs and clearance per component, insertFrom from the "
                                        "assembly order, supports, the plunger and its seat); --run designs it")
    ho.add_argument("brief", help="the handoff brief (`loadpath schema handoff`)")
    ho.add_argument("--out", default="loadpath-handoff")
    ho.add_argument("--run", action="store_true", help="then run `loadpath switch` on the study")
    ho.add_argument("--pitches", help="with --run: comma-separated mm")
    ho.add_argument("--iterations", help="with --run: comma-separated, per pitch")
    ho.add_argument("--base-dir", help="where the brief's relative paths start (default: the brief's folder)")
    ex = sub.add_parser("exterior", help="any exterior in (STEP, mesh, an AI-generated or scanned mesh, an SDF "
                                         "function or build123d object in file.py[:name], an .npz SDF): one clean "
                                         "watertight skin out, with a report of what was wrong, what the wrap "
                                         "changed and where the shape is too thin to hold anything")
    ex.add_argument("source")
    ex.add_argument("--out", default="loadpath-exterior")
    ex.add_argument("--size", type=float, help="the real longest extent, mm (generated meshes come at unit scale)")
    ex.add_argument("--scale", type=float, help="a factor instead of --size (metres to mm: 1000)")
    ex.add_argument("--up", help="the source's up axis (default +y for GLB/glTF, else +z)")
    ex.add_argument("--place", choices=["keep", "center", "origin"])
    ex.add_argument("--pitch", type=float, help="mm, the wrap's grid (default longest extent / 320)")
    ex.add_argument("--wrap", choices=["auto", "always", "never"], default="auto")
    ex.add_argument("--keep", choices=["largest", "all"], default="largest")
    ex.add_argument("--skin", type=float, default=1.0, help="the wall the study will keep, mm (for the room report)")
    ex.add_argument("--sdf", action="store_true", help="also write exterior.sdf.npz (a signed distance grid)")
    su = sub.add_parser("surface", help="organic mesh in (a scan, an AI-generated mesh, an optimized part), editable "
                                        "STEP out: a quad cage whose Catmull-Clark surface is fitted to the mesh "
                                        "within a tolerance from the process and the input's own noise, written "
                                        "as smooth B-spline patches (C2, with curvature-continuous caps at star points) plus the cage as OBJ")
    su.add_argument("source")
    su.add_argument("--out", help="the .step (default <source>.step); the cage goes beside it as .cage.obj")
    su.add_argument("--size", type=float, help="the real longest extent, mm (generated meshes come at unit scale)")
    su.add_argument("--scale", type=float, help="a factor instead of --size")
    su.add_argument("--up", help="the source's up axis (default +y for GLB/glTF, else +z)")
    su.add_argument("--tolerance", type=float, help="mm, two-way deviation (p99) allowed (default: a third of "
                                                    "the process accuracy, or twice the input's noise)")
    su.add_argument("--accuracy", type=float, help="the process's +- mm (default FDM 0.3)")
    su.add_argument("--faces", type=int, help="cage faces, instead of growing the cage to the tolerance")
    su.add_argument("--ripple", type=float, help="degrees: the cage sized by curvature place by place, so the "
                                                 "surface's own curvature ripple over one cage edge turns less "
                                                 "than this (1 is what surface-check counts as a wiggle; more "
                                                 "faces and time)")
    pn = sub.add_parser("panel-step", help="fit a visible panel as one or more smoothly joined B-spline faces")
    pn.add_argument("source", help="mesh file in its original world axes")
    pn.add_argument("--view", required=True, help="look from a signed axis, e.g. +y or --view=-z")
    pn.add_argument("--window", type=float, nargs=4, required=True, metavar=("MIN1", "MAX1", "MIN2", "MAX2"),
                    help="mm bounds on remaining axes in XYZ order, e.g. X and Z for +y")
    pn.add_argument("--grid", type=int, default=49, help="fitting rays per axis (default 49)")
    pn.add_argument("--polish", action="store_true", help="try reducing fit peaks with extra A+ comb checks")
    pn.add_argument("--material", help="isolate a material by exact name, requiring full window coverage")
    pn.add_argument("--seam", action="append", default=[], nargs=2, metavar=("AXIS", "MM"),
                    help="join patches along a fixed coordinate, e.g. --seam x 0 (repeatable)")
    pn.add_argument("--scale", type=float, default=1., help="mm per source unit (1000 for GLB in metres)")
    pn.add_argument("--tolerance", type=float, required=True, help="maximum p99 height error in mm")
    pn.add_argument("--out", required=True, help="output STEP file")
    ol = sub.add_parser("outline-step", help="a product silhouette to one NURBS envelope with elliptical sections")
    ol.add_argument("image", help="a complete foreground on a plain background, or a concept image with --outline")
    ol.add_argument("--outline", help="optional JSON array of ordered [x, y] silhouette pixels for a complex background")
    ol.add_argument("--length", required=True, type=float, help="length on the dominant image axis, mm")
    ol.add_argument("--depth", required=True, type=float, help="assumed maximum thickness normal to the image, mm")
    ol.add_argument("--out", required=True, help="output STEP file")
    vs = sub.add_parser("views-step", help="side and top concept pictures (and a front one) to one closed body, no mesh and no "
                                           "depth to supply; line drawings keep the edges they show")
    vs.add_argument("side", help="length across, height up, on a plain background")
    vs.add_argument("top", nargs="?", help="length across the same way round as the side view, width up; not needed "
                                           "when the front view is a circle")
    vs.add_argument("--front", help="width across, height up: sets the section shape, else it is an ellipse")
    vs.add_argument("--length", required=True, type=float, help="the product's length, mm")
    vs.add_argument("--section", help="hatched section along the length, drawn like the side view: how deep a hollow goes")
    vs.add_argument("--turn-top", action="store_true", help="the top view is drawn end for end: turn it round")
    vs.add_argument("--out", required=True, help="output STEP file")
    rs = sub.add_parser("resurface", help="AI-generated mesh in (Tripo, Meshy), a few faired patches out: symmetry, "
                                          "feature lines and surface families are read from the mesh, a sparse "
                                          "symmetric cage is fitted for least curvature variation with the weight "
                                          "set by the measured lumps, and the STEP is graded as Class A")
    rs.add_argument("source")
    rs.add_argument("--out", help="the .step (default <source>.resurface.step); the report goes beside it as .json")
    rs.add_argument("--size", type=float, help="the real longest extent, mm (generated meshes come at unit scale)")
    rs.add_argument("--scale", type=float, help="a factor instead of --size")
    rs.add_argument("--up", help="the source's up axis (default +y for GLB/glTF, else +z)")
    rs.add_argument("--lines", help="marked character lines, a JSON file: [{points: [[x, y, z], ...], kind: "
                                    "crease | ridge}] in the mesh's frame after --size/--up; held as given")
    rs.add_argument("--image", help="compare the mesh and STEP silhouettes to a plain-background image with one camera, optionally add --marks")
    rs.add_argument("--marks", help="character lines marked on --image, a JSON file: [{points_px: [[u, v], ...], "
                                    "kind: crease | ridge}]; the camera is fitted from the silhouette, the marks "
                                    "are cast onto the mesh (mirrored across its symmetry) and held")
    rs.add_argument("--sharpen", action="store_true", help="make the creases found on the mesh sharp too "
                                                           "(default: only marked lines are sharp)")
    rs.add_argument("--heatmap", help="a .png of the deviation to the input mesh, six views")
    rs.add_argument("--seal", action=argparse.BooleanOptionalAction, default="auto",
                    help="how an input that is not one closed body of genus 0 is made one skin. Default (auto): closed "
                         "parts are united exactly with no ball, a ball is rolled only round open sheets, handles are "
                         "kept, and a skin that loses the source's shape is refused before any fitting (exit 2, the "
                         "reason in the JSON). --seal: seal and fit regardless (car panels with gaps). --no-seal: "
                         "never (an open mesh is then wrapped as before)")
    rs.add_argument("--body", action="store_true",
                    help="the mesh is one fused skin of a body with things attached (a generated car with wheels, roof "
                         "rack and mirrors): resurface the BODY alone. Parts thinner than the body that leave it at a "
                         "re-entrant root are found on its solid (no size is given), reported in the JSON's \"parts\" "
                         "and left out of the surface and of its shape gate")
    rs.add_argument("--layout", action=argparse.BooleanOptionalAction, default=True,
                    help="where the dense quad cage is kept, lay the box cage's few rectangles on its surface as one "
                         "B-spline each, kept when the source's p99 holds (default on; --no-layout: today's export)")
    ff = sub.add_parser("freeform", help="curve-driven surfaces from a document (`loadpath schema freeform`): lofts, "
                                         "adaptive patches, NURBS, revolutions and flats. Refine, edit, cut, fillet, "
                                         "blend and cap. Joins default to G2. Writes STEP, STL, a report and a "
                                         "zebra sheet (docs/FREEFORM.md)")
    ff.add_argument("spec")
    ff.add_argument("--out", default="loadpath-freeform")
    jn = sub.add_parser("joins", help="every join of an exterior graded (crease, tangent, curvature) with a zebra "
                                      "close-up of each: a STEP's shared edges, or a mesh's creases and rounds. "
                                      "Reads only")
    jn.add_argument("source")
    jn.add_argument("--out", help="the sheet (default <source>-joins.png)")
    jn.add_argument("--limit", type=int, default=12, help="close-ups on the sheet")
    jn.add_argument("--min-radius", type=float, help="mesh: mm, a round is tighter than this (default the part's "
                                                     "smallest extent)")
    sq = sub.add_parser("surface-check", help="grade a STEP's surface quality against Class A: G0/G1/G2/G3 at every "
                                              "edge, the stripe offset and kink a zebra shows (worst over every "
                                              "light), curvature-comb wiggles per face; exit 1 when it fails. Reads only")
    sq.add_argument("source", help="a .step/.stp file")
    sq.add_argument("--class", dest="target", default="A", choices=["A", "A+"], help="the class to hold it to")
    sq.add_argument("--sheet", help="a PNG: a zebra close-up of each failing place")
    sq.add_argument("--crease-deg", type=float, default=10.0, help="edges turning more than this are design creases, "
                                                                   "listed and not graded")
    sq.add_argument("--creases", help="edge indices meant to be sharp, comma separated (as the report numbers them)")
    sq.add_argument("--grid", type=int, help="comb samples per face axis (default: enough for "
                                                          "each face's own knots, minimum 3)")
    sq.add_argument("--panel-gaps", nargs=2, type=float, metavar=("REACH_MM", "PITCH_MM"),
                    help="measure gap and flush across nearby open panel rims within this reach at this pitch")
    sq.add_argument("--detail", action="store_true", help="every edge, face and requested gap station in the report")
    dw = sub.add_parser("drawing", help="shop drawing from a STEP: three views, sections, hole callouts and ordinates from "
                                        "datum faces, as SVG and DXF with a JSON of every dimension (docs/DRAWING.md)")
    dw.add_argument("source", help="a .step/.stp file")
    dw.add_argument("--out", default="drawing.svg", help="the SVG; the DXF and JSON go beside it (default drawing.svg)")
    dw.add_argument("--name", help="part name in the title block (default: the file's)")
    dw.add_argument("--material", help="material in the title block")
    dw.add_argument("--tolerance", help="general tolerance in the title block, e.g. 'ISO 2768-mK' (default: what the process "
                                        "holds, marked as a shop default)")
    dw.add_argument("--spec", help="JSON with what a STEP cannot say: process, finish, fits, bolts, threads, how it mounts, "
                                   "tolerance chains (docs/DRAWING.md)")
    dw.add_argument("--study", help="the part's study: its fits, fasteners and supports set the tolerances and datums")
    dw.add_argument("--part", help="draw this one part of a file with several, by name")
    dw.add_argument("--buy", action="append", default=[], metavar="NAME", help="a part that is bought: on the parts list, "
                                                                               "no sheet (repeat; * matches)")
    dw.add_argument("--together", action="store_true", help="one sheet for all the bodies, as if they were one part (default: "
                                                            "a sheet for each part and an assembly sheet)")
    dw.add_argument("--projection", choices=["third", "first"], default="third", help="third angle (US) or first angle (ISO)")
    dw.add_argument("--sheet", choices=["A4", "A3", "A2", "A1", "A0"], help="default: the smallest that reads")
    dw.add_argument("--scale", type=float, help="drawing scale, 0.5 for 1:2 (default: the largest standard one that fits)")
    dw.add_argument("--grade", action="store_true", help="read the DXF back and hold every printed number to the STEP's own "
                                                         "text; exit 1 on an error of 0.01 mm or a hole left out")
    se = sub.add_parser("surface-edit", help="edit a STEP B-spline or NURBS face by intent and write the new STEP: match "
                                             "a face's edge to its neighbour (G0/G1/G2), fair it within a bound, move "
                                             "points, match a grid of faces; every result measured and graded Class A "
                                             "(docs/SURFACE-EDIT.md). Faces and edges are numbered as surface-check "
                                             "reports them. Exit 1 when the edit did not hold")
    se.add_argument("op", choices=["info", "match", "match-all", "fair", "move"],
                    help="info: which faces can be edited and why not; the rest edit")
    se.add_argument("source", help="a .step/.stp file")
    se.add_argument("--out", help="the edited STEP (default <source>-edit.step; the input is never overwritten "
                                  "unless --overwrite)")
    se.add_argument("--overwrite", action="store_true", help="allow --out to be the input file")
    se.add_argument("--face", type=int, help="the face to change (the index surface-check reports)")
    se.add_argument("--edge", type=int, help="match: the edge to make continuous (the index surface-check reports); "
                                             "gives the side of --face and the neighbour")
    se.add_argument("--side", choices=["u0", "u1", "v0", "v1"], help="match: the side of --face, instead of --edge")
    se.add_argument("--to-face", type=int, help="match: the face to match to (default: the one across --edge)")
    se.add_argument("--to-side", choices=["u0", "u1", "v0", "v1"], help="match: which side of --to-face")
    se.add_argument("--continuity", default="G1", help="G0, G1 or G2 (default G1). C3 for match-all on aligned polynomial grids")
    se.add_argument("--c3-widths", help="C3 match-all: positive parameter widths as JSON [[u rows], [v columns]], "
                                     "or auto to estimate widths from transverse speeds (default equal)")
    se.add_argument("--c3-refine", type=int, default=0, help="C3 match-all with --max-move allows this many rounds "
                    "of span halving in joining directions after degree elevation (default 0)")
    se.add_argument("--max-move", type=float, help="maximum movement in mm (required for fair, optional for C3 match-all)")
    se.add_argument("--targets", help="move: a JSON file or text [{\"at\": [u, v] or [x, y, z], \"to\": [x, y, z]}]; "
                                      "[u, v] are 0..1 on the face")
    se.add_argument("--keep", help="move: JSON [[u, v], ...] points that must not move")
    se.add_argument("--hold", default="auto", help="the rows of the other sides that stay: auto (the continuity the "
                                                   "file has there), none, G0, G1, G2, or u1=G1,v0=G0")
    se.add_argument("--faces", help="match-all: a rectangular grid of face indices, rows split by ';' and entries by "
                                    "',' (e.g. 3,4;7,8): row i, column j meets i+1 across u and j+1 across v")
    se.add_argument("--class", dest="target", default="A", choices=["A", "A+"], help="the class the result is graded to")
    se.add_argument("--crease-deg", type=float, default=10.0)
    se.add_argument("--creases", help="edge indices meant to be sharp, comma separated")
    se.add_argument("--max-poles", type=int, default=48, help="pole limit per refined direction for match and match-all")
    se.add_argument("--list", action="store_true", help="info: one row per face")
    sd = sub.add_parser("sdf", help="a part (STL/STEP/GLB) or an SDF as a signed distance grid (.npz: distance, "
                                    "origin, pitch; mm, negative inside) for SDF tools; loads back as a study "
                                    "shape {type: sdf}")
    sd.add_argument("source")
    sd.add_argument("--out", help="the .npz, or a .vdb for an OpenVDB level set (default <source>.sdf.npz)")
    sd.add_argument("--pitch", type=float, help="mm (default longest extent / 256)")
    spl = sub.add_parser("split", help="cut a study's exterior into a base and a cover that go together round "
                                       "its components: the cut checked or searched, an alignment lip, screw "
                                       "posts and snap fits inside the skin; a study per half")
    spl.add_argument("study", help="a study with a skin and a split block (`loadpath schema split`)")
    spl.add_argument("--split", help="the split block as a JSON file, instead of the study's own")
    spl.add_argument("--out", default="loadpath-split")
    spl.add_argument("--base-dir", help="where the study's relative paths start (default: its folder)")
    shr = sub.add_parser("shroud", help="grow a study's exterior: a smooth skin round its load paths and what "
                                        "shroud.conceal hides, shaped by the skin's own load share; writes the "
                                        "study with it (run it, or `loadpath split` it) and envelope.stl")
    shr.add_argument("study", help="a study with a shroud block")
    shr.add_argument("--out", default="loadpath-shroud")
    shr.add_argument("--base-dir", help="where the study's relative paths start (default: its folder)")
    wi = sub.add_parser("wires", help="lay and check a product's cables with rod physics: wires, bundles and "
                                      "flat flexes between ports, round the bodies in the way; bend radius, "
                                      "twist, connector loads; followed through a joint's range or an assembly "
                                      "path; a channel per cable and a viewer")
    wi.add_argument("brief", help="the wires brief (`loadpath schema wires`)")
    wi.add_argument("--out", default="loadpath-wires")
    wi.add_argument("--base-dir", help="where the brief's relative paths start (default: the brief's folder)")
    wi.add_argument("--no-viewer", action="store_true")
    wi.add_argument("--quiet", action="store_true")
    an = sub.add_parser("antenna", help="a board antenna solved in what surrounds it (Maxwell's equations in "
                                        "the time domain): reflection across the band, resonance and how far "
                                        "the printed shell and nearby metal move it, impedance, efficiency "
                                        "with the heat split by material, and the sensitivity field round it")
    an.add_argument("brief", help="the antenna brief (`loadpath schema antenna`)")
    an.add_argument("--out", default="loadpath-antenna")
    an.add_argument("--base-dir", help="where the brief's relative paths start (default: the brief's folder)")
    an.add_argument("--quiet", action="store_true")
    ca = sub.add_parser("cast", help="pour a part in metal (sand, investment, plaster, permanent mold, die): "
                                     "solidification in the mold, where it shrinks and what feeds it, risers "
                                     "sized by solving, porosity, whether the thinnest wall fills, the pattern "
                                     "scale; writes the pattern and mold to print (docs/CASTING.md)")
    ca.add_argument("mesh", help="the part as drawn (.stl, .obj, .3mf; mm)")
    ca.add_argument("--process", default="sand", choices=["sand", "investment", "plaster", "permanent", "die"])
    ca.add_argument("--alloy", default="a356", help="a356, a380, wcb (cast carbon steel), silicon-bronze")
    ca.add_argument("--up", default="+z", help="which way is up in the mold")
    ca.add_argument("--pour-temperature", type=float, help="C (default liquidus + the alloy's usual superheat)")
    ca.add_argument("--mold-temperature", type=float, help="C (default per process)")
    ca.add_argument("--head", type=float, help="metal head above the part while it fills, mm (default 100)")
    ca.add_argument("--no-risers", action="store_true", help="report the part as poured alone")
    ca.add_argument("--pitch", type=float, help="grid pitch, mm (default from --cells)")
    ca.add_argument("--cells", type=int, default=60000, help="cells in the part (default 60000)")
    ca.add_argument("--no-molds", action="store_true", help="skip the pattern and mold meshes")
    ca.add_argument("--out", default="loadpath-cast")
    ca.add_argument("--quiet", action="store_true")
    sc = sub.add_parser("slipcast", help="slip cast a ceramic part in a plaster mold: the time to build the "
                                         "wall (filtration), the wall the real shape gets, slip trapped behind "
                                         "necks, drying and firing shrinkage and the mold scale, kiln sag, green "
                                         "and fired strength; writes the plaster mold halves and the boxes to "
                                         "pour them in (docs/CASTING.md)")
    sc.add_argument("mesh", help="the fired part's outside (.stl, .obj, .3mf; mm)")
    sc.add_argument("--body", default="porcelain", help="porcelain, stoneware, earthenware, alumina, or JSON "
                    "overrides on one: '{\"base\": \"porcelain\", \"shrinkage\": 0.10}'")
    sc.add_argument("--wall", type=float, default=4.0, help="fired wall thickness, mm (drain casting)")
    sc.add_argument("--solid", action="store_true", help="solid casting: leave the slip until the walls meet")
    sc.add_argument("--up", default="+z", help="which way is up in the mold (the pour opening is on top)")
    sc.add_argument("--casts", type=int, default=5, help="casts the mold takes between dryings (sizes the plaster)")
    sc.add_argument("--pressure", type=float, default=0.0, help="pressure on the slip, Pa (pressure casting)")
    sc.add_argument("--pitch", type=float, help="grid pitch, mm")
    sc.add_argument("--no-molds", action="store_true", help="skip the mold meshes")
    sc.add_argument("--out", default="loadpath-slipcast")
    sc.add_argument("--quiet", action="store_true")
    stk = sub.add_parser("stack", help="boards on standoffs: search the order and the gaps for board temperature "
                                       "(airflow through each gap solved), centre of mass and height; the cables "
                                       "between boards laid as rods; the stack as a carried mass for the frame")
    stk.add_argument("brief", help="the stack brief (`loadpath schema stack`)")
    stk.add_argument("--out", default="loadpath-stack")
    stk.add_argument("--base-dir", help="where the brief's relative paths start (default: the brief's folder)")
    tst = sub.add_parser("tolstack", help="tolerance stack-up of a gap across several parts: worst case, RSS and "
                                          "Monte Carlo, the contributors ranked (docs/TOLERANCES.md)")
    tst.add_argument("chain", help="the dimension chain (JSON); or a product file or enclosure folder, for every gap in it")
    tst.add_argument("--out", help="also write the report here")
    kc = sub.add_parser("kicad", help="read a KiCad board (.kicad_pcb): outline, stackup thickness, every part's "
                                      "body and height (3D model, else package), mass, mounting holes, "
                                      "connectors and which way they face, heat; writes the board as an STL, "
                                      "board.json, and the components an enclosure brief or a stack takes")
    kc.add_argument("board", help="the .kicad_pcb file")
    kc.add_argument("--out", default="loadpath-kicad")
    kc.add_argument("--id", default="board", help="the board's component id (default board)")
    kc.add_argument("--models", action="append", default=[], help="a folder of 3D models (repeatable; KiCad's "
                                                                   "model folder variables are read too)")
    kc.add_argument("--power", action="append", default=[], metavar="REF=W", help="a part's heat, e.g. U3=0.6")
    kc.add_argument("--height", action="append", default=[], metavar="REF=MM", help="a part's height off its face")
    ba = sub.add_parser("board-advice", help="what a move of a connector, a tall part, a cable's socket or a screw hole would gain the "
                                             "case, each tried by placing the board again; suggestions only, the board file is never "
                                             "written (docs/KICAD.md)")
    ba.add_argument("brief", help="the enclosure brief with the board in it (`loadpath schema enclosure`)")
    ba.add_argument("--board", help="the board's component id, where there are several")
    ba.add_argument("--fixed", default="", metavar="J1,U3", help="parts that may not move (one locked in KiCad never does)")
    ba.add_argument("--out", default="loadpath-board-advice")
    it = sub.add_parser("interior", help="grade the inside of a finished product: every part held six ways, room for "
                                         "tolerances, ports lined up, assembly, walls; a section picture through each")
    it.add_argument("product", help="a product file (docs/INTERIOR.md) or the folder `loadpath enclosure --run` wrote")
    it.add_argument("--out", help="folder for interior.json and sections/ (default: the enclosure folder, or interior/)")
    it.add_argument("--no-pictures", action="store_true")
    en = sub.add_parser("enclosure", help="a product from its outside in: the designer's exterior fixed, the "
                                          "components placed inside it (or as given), their assembly paths, "
                                          "mounts, drops, squeezes, heat, a push pad or feel targets; a study "
                                          "out, and with --run the designed part, the exterior checked untouched")
    en.add_argument("brief", help="the enclosure brief (`loadpath schema enclosure`)")
    en.add_argument("--out", default="loadpath-enclosure")
    en.add_argument("--run", action="store_true", help="then design it (run, switch or feel) and check the part")
    en.add_argument("--pitches", help="with --run on a switch/feel study: comma-separated mm")
    en.add_argument("--iterations", help="with --run on a switch/feel study: comma-separated, per pitch")
    en.add_argument("--time-limit", type=float, metavar="MINUTES", help="with --run: as `run --time-limit`")
    en.add_argument("--base-dir", help="where the brief's relative paths start (default: the brief's folder)")
    pr = sub.add_parser("product", help="a form and a plain parts list to an enclosure brief: first what each line became, "
                                        "what was assumed and what is missing; then, with --run, `loadpath enclosure --run` on it")
    pr.add_argument("form", help="the outside: a closed mesh or STEP")
    pr.add_argument("bom", help="the parts list: CSV, TSV, a Markdown table, JSON or KiCad's BOM export")
    pr.add_argument("--out", default="loadpath-product")
    pr.add_argument("--use", choices=["table", "wall", "hand", "pocket", "worn"], help="where it is used; the loads follow from it")
    pr.add_argument("--material")
    pr.add_argument("--process")
    pr.add_argument("--answer", action="append", default=[], metavar="ID=VALUE", help="the answer to a question it stopped at (board.size=40x20x5)")
    pr.add_argument("--accept", action="append", default=[], metavar="ID", help="take what a question offers, by its name; there is no way to take all unread")
    pr.add_argument("--run", action="store_true", help="when nothing needed is missing, design and check it")
    pr.add_argument("--time-limit", type=float, metavar="MINUTES", help="with --run: as `run --time-limit`")
    pr.add_argument("--base-dir", help="where the list's file names start (default: the list's folder)")
    fe = sub.add_parser("feel", help="design the inside of a fixed exterior for how it feels: grip squeeze, drop "
                                     "cushioning, vibration isolation of a part inside (the study's feel block; "
                                     "with a switch block too, the click force with them)")
    fe.add_argument("study")
    fe.add_argument("--out", default="loadpath-feel")
    fe.add_argument("--pitches", help="comma-separated mm, coarse to fine (default: switch.pitches or feel.pitches)")
    fe.add_argument("--iterations", help="comma-separated, per pitch")
    fe.add_argument("--no-modal", action="store_true", help="skip the modal check of isolate targets")
    fe.add_argument("--base-dir")
    stb = sub.add_parser("stability", help="will a product stay put on a desk: presses, cable tugs and levers, "
                                           "plugging in; margins and the least mass that holds (a stability brief, "
                                           "docs/STABILITY.md)")
    stb.add_argument("brief")
    stb.add_argument("--out", help="write the report JSON here")
    stb.add_argument("--base-dir", help="where the brief's relative paths start (default: the brief's folder)")
    bld = sub.add_parser("build", help="make a part in one run from a spec: the exterior and the features that "
                                       "must be exact as CAD solids (interfaces), the parts inside (components), "
                                       "a target mass, asserted features and reference images; the body between "
                                       "is filled, the features cut and added exactly, and every check and a "
                                       "side-by-side against the references are written each build (docs/BUILD.md). "
                                       "Exit 0 only when every check passes")
    bld.add_argument("spec")
    bld.add_argument("--out", default="loadpath-build")
    bld.add_argument("--quick", action="store_true", help="a coarser inner surface, for a first look")
    bld.add_argument("--pitch", type=float, help="mm the inner surface is sampled at (default: from the walls)")
    bld.add_argument("--no-render", action="store_true", help="skip the close-up and view sheets")
    bld.add_argument("--base-dir")
    jnt = sub.add_parser("joint", help="size a printed thread, hinge or snap from its load and check every way "
                                       "it fails, across the layers and at the process's tolerances "
                                       "(docs/JOINTS.md)")
    jnt.add_argument("entry", help="a joints entry as JSON or a JSON file: {type: thread | hinge | snap, ...} "
                                   "(loadpath schema study, $.joints), or a snap or web sized by strain: {type: "
                                   "cantilever | annular | torsion | living-hinge, ...} (docs/JOINTS.md)")
    jnt.add_argument("--material", default="petg")
    jnt.add_argument("--process", default="fdm")
    jnt.add_argument("--step", help="write the joint's solids here as STEP and STL (needs build123d)")
    cbd = sub.add_parser("check-build", help="run a build spec's checks on a mesh that already exists (one made "
                                             "another way, or edited since)")
    cbd.add_argument("spec")
    cbd.add_argument("part")
    cbd.add_argument("--out", help="write checks.json and the sheets here")
    cbd.add_argument("--no-render", action="store_true")
    cbd.add_argument("--base-dir")
    mfp = sub.add_parser("massfill", help="make a product as heavy as it can be (or a target mass) without changing "
                                          "how it presses, swings or assembles: fill only the room under the skin it "
                                          "never reaches, off keep-outs, clear of a hinge's sweep (docs/STABILITY.md)")
    mfp.add_argument("brief")
    mfp.add_argument("--out", help="the fill STL (with a moving part: -moving.stl and -fixed.stl)")
    mfp.add_argument("--report", help="write the report JSON here")
    mfp.add_argument("--base-dir")
    co = sub.add_parser("cooling", help="design the inside of a fixed exterior around the heat its parts make: "
                                        "components under their maxTemp, the touched skin under its touch "
                                        "limit (the study's cooling block; with feel or switch blocks, "
                                        "together with them)")
    co.add_argument("study")
    co.add_argument("--out", default="loadpath-cooling")
    co.add_argument("--pitches", help="comma-separated mm, coarse to fine (default: switch.pitches or "
                                      "cooling.pitches)")
    co.add_argument("--iterations", help="comma-separated, per pitch")
    co.add_argument("--verify", help="comma-separated mm grids for the delivered mesh's temperatures")
    co.add_argument("--base-dir")
    ex = sub.add_parser("explore", help="one study, an outcome per manufacturing method and material (fdm, sls, "
                                        "mjf, sla, lpbf, cast, milled, moulded, sheet...): mass, safety factor, cost and lead "
                                        "time, ranked, with Pareto fronts")
    ex.add_argument("study")
    ex.add_argument("--out", default="loadpath-explore")
    ex.add_argument("--methods", help="comma-separated (default: the study's explore.methods, else "
                                      "fdm,mjf,sla,lpbf,cast,milled-3axis)")
    ex.add_argument("--materials", help="comma-separated library names; each runs on every method that makes it")
    ex.add_argument("--quantity", type=int, help="parts ordered: spreads tooling and set-up cost (default 1)")
    ex.add_argument("--rank", choices=["mass", "cost", "leadTime"], help="order of the ranking (default mass)")
    ex.add_argument("--jobs", type=int, help="methods run at once (default half the cores)")
    ex.add_argument("--screen", action="store_true", help="every route on the coarse grid first, then full runs "
                                                          "only for the Pareto fronts and the top of the ranking")
    ex.add_argument("--plan", action="store_true", help="list the routes and their studies, run nothing")
    ex.add_argument("--base-dir")
    ed = sub.add_parser("edit", help="change an existing design and get the part back with what changed: PREV is a "
                                     "finished study's OUT folder (--set PATH=JSON: noop, keep, step or cold) or a "
                                     "resurface STEP (--handles JSON: local refit); PREV a field graph file opens the "
                                     "browser editor (docs/REBUILD.md)")
    ed.add_argument("graph", metavar="PREV", help="the previous run's OUT folder, a resurface STEP, or a field graph file")
    ed.add_argument("study", nargs="?", help="the edited study JSON (or give --set)")
    ed.add_argument("--set", action="append", default=[], metavar="PATH=JSON",
                    help="edit the previous study: PATH like loadCases[push].loads[0].force=[0,700,0] (list items by id or name)")
    ed.add_argument("--handles", metavar="JSON", help="surface edit: a JSON list of handle moves on a resurface "
                    "output PREV (docs/SURFACE-EDIT.md); needs loadpath.surfedit")
    ed.add_argument("--policy", choices=["auto", "keep", "step", "warm", "cold"], default="auto")
    ed.add_argument("--dry-run", action="store_true", help="print what changed and which stages it reaches; run nothing")
    ed.add_argument("--html", help="write one self-contained editor page (every bake inside) instead of serving")
    ed.add_argument("--port", type=int, default=8765)
    ed.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this machine only)")
    ed.add_argument("--out", help="where runs go (default: loadpath-edit/ beside the graph)")
    ed.add_argument("--no-open", action="store_true", help="don't open a browser")
    ed.add_argument("--base-dir")
    sub.add_parser("mcp", help="run a local MCP server (stdio) for agents")
    mt = sub.add_parser("materials", help="list the material library, or print one card with its sources")
    mt.add_argument("name", nargs="?")
    mt.add_argument("--stock", action="store_true",
                    help="the cards for bought members (study `stock`): carbon tube, rod and plate laminates, "
                         "and adhesives with their lap-shear strength on each plastic and metal")
    o = sub.add_parser("orient", help="rank build orientations of a mesh (support, bed, layer bond)")
    o.add_argument("mesh")
    o.add_argument("--study", help="the part's study: adds the interlayer reading under its loads")
    o.add_argument("--3mf", dest="threemf", help="write the best orientation as a slicer-ready 3MF")
    o.add_argument("--process", default="fdm")
    cal = sub.add_parser("calibrate", help="coupons to print, and a material card fitted from their measurements")
    cal.add_argument("action", choices=["kit", "fit"])
    cal.add_argument("measurements", nargs="?", help="fit: the filled-in measurements.json")
    cal.add_argument("--material", default="petg", help="kit: the starting card")
    cal.add_argument("--process", default="fdm")
    cal.add_argument("--crush", action="store_true", help="kit: add gyroid crush blocks (impact.py's crush law)")
    cal.add_argument("--hole-gauge", type=float, default=None,
                     help="kit: diameter (mm) of the drill bit or pin used on the hole-fit coupons (default 5)")
    cal.add_argument("--out", default="calibration", help="kit: folder for the STLs; fit: folder for the card")
    cal.add_argument("--predictions", help="fit: the kit's predictions.json (adds part-test model factors)")
    cal.add_argument("--name", help="fit: the card's name, usable as a study's material once saved")
    cal.add_argument("--save", action="store_true", help="fit: also save the card to loadpath/calibrations/")
    gd = sub.add_parser("guide", help="print the agent guide (SKILL.md: how to turn a request into a study)")
    gd.add_argument("topic", nargs="?", help="core, study (every field), lattice, heat, multimaterial, example, "
                                             "report, docs (shipping a build with documentation), or all (default: all of SKILL.md)")
    dp = sub.add_parser("docpack", help="ship a build with its documentation: BOM, illustrated step guide, wiring "
                                        "diagram, close-ups and a Blender hero script, from a manifest of the "
                                        "real assembly (see `loadpath guide docs`)")
    dp.add_argument("manifest", help="the manifest JSON (parts with meshes, steps, wiring, closeups)")
    dp.add_argument("--out", default="docs-out", help="folder for the results")
    dp.add_argument("--check", action="store_true", help="only report the manifest's errors and warnings")
    dp.add_argument("--no-render", action="store_true", help="skip step and close-up images (BOM, wiring, scripts only)")
    dp.add_argument("--no-pdf", action="store_true", help="HTML guide only")
    dp.add_argument("--stats", help="after a Blender run: overlay these comma-separated lines lower right on "
                                    "<out>/hero-raw.png, e.g. '9.0 g,SF 2.95,PET-CF'")
    fc = sub.add_parser("faces", help="list a CAD solid's faces by stable name (top, hole-1, boss-1...) and test a "
                                      "selector against them (docs/SELECTORS.md)")
    fc.add_argument("solid", help="file.py:name (build123d / CadQuery), or a STEP file")
    fc.add_argument("--select", help="a selector, e.g. 'hole r<3 axis:z': print only the faces it picks")
    fd = sub.add_parser("faces-diff", help="which named faces survive a rebuild: moved, resized, gone, new between two "
                                           "<part>.faces.json sidecars (written beside a --step export)")
    fd.add_argument("a", help="the earlier part's .faces.json")
    fd.add_argument("b", help="the rebuilt part's .faces.json")
    fd.add_argument("--json", action="store_true", help="the whole diff as JSON")
    explain = sub.add_parser("explain", help="what changed between two finished runs, feature by feature, each with the check "
                                             "that fails without it (docs/REBUILD.md 4.3)")
    explain.add_argument("old", help="the earlier run's folder")
    explain.add_argument("new", help="the later run's folder")
    explain.add_argument("--no-analysis", action="store_true", help="name the changes only: no finite-element what-ifs")
    explain.add_argument("--json", action="store_true", help="the whole record as JSON")
    ct = sub.add_parser("contacts", help="lint an assembly: which parts touch, seat, clear or interfere, and whether "
                                         "the guide's order and insertion paths work (docpack manifest)")
    ct.add_argument("manifest", help="a docpack manifest with part meshes, steps and optional `mates`")
    ct.add_argument("--json", action="store_true", help="the whole graph as JSON")
    im = sub.add_parser("import", help="a STEP/STL part as a draft study: bores, bolt patterns and mounting "
                                       "faces found, interfaces preserved, a support and load suggested")
    im.add_argument("part", help="STEP (.step/.stp, needs loadpath[step]), STL, 3MF or OBJ, in mm")
    im.add_argument("--out", default="loadpath-import", help="folder for the study, its STLs and features.json")
    im.add_argument("--part", dest="pick", action="append", default=[], metavar="NAME",
                    help="which part of a STEP assembly (an assembly with none named lists its parts); repeat it "
                    "for parts made as one piece, NAME/2 for a part's second body, or 'all'")
    im.add_argument("--space", choices=["part", "hull", "box"], default="part",
                    help="design space: the part as drawn, its convex hull, or its bounding box")
    im.add_argument("--grow", type=float, default=0.0, help="mm to grow the design space by")
    im.add_argument("--material", help="material card (`loadpath materials`); without it the draft says petg")
    im.add_argument("--process", help="fdm, sls, mjf, sla, dlp, lpbf, volumetric")
    im.add_argument("--support", help="interface id that holds the part (default: the suggested one)")
    im.add_argument("--load", action="append", default=[], metavar="ID=FX,FY,FZ",
                    help="N on an interface, e.g. bore-0=0,0,-250; repeat it for more load cases, one per --load; "
                    "replaces the placeholder")
    im.add_argument("--ring", type=float, help="mm of wall kept round every bore, as exact tubes in the study "
                    "(default: 2 mm + a tenth of the radius, cut to the part)")
    im.add_argument("--force", type=float, default=100.0, help="N: the suggested (placeholder) load")
    im.add_argument("--pad", type=float, default=2.0, help="mm of material kept under each bolted face")
    im.add_argument("--safety-factor", type=float, default=2.0)
    im.add_argument("--tolerance", type=float, default=0.05, help="mm chord error tessellating a STEP")
    im.add_argument("--features-only", action="store_true", help="print the features, write no study")
    sc = sub.add_parser("scan", help="a lidar / structured-light / photogrammetry scan or a Gaussian splat in: "
                                     "planes and cylinders fitted with their measured uncertainty, and a study "
                                     "that builds a part round the scanned object, its clearances from the scan")
    sc.add_argument("scan", help="PLY (cloud, 3DGS splat or mesh), .splat, PCD, LAS, E57, XYZ/TXT/CSV/PTS, STL/OBJ/GLB")
    sc.add_argument("--device", help="the scanner: " + ", ".join(sorted(__import__("loadpath.scan", fromlist=["DEVICES"]).DEVICES))
                    + "; or JSON {\"sigma\": mm, \"scale\": relative} (default: measured scatter only)")
    sc.add_argument("--units", help="the file's length unit: m, cm, mm, in, ft (required unless the format says)")
    sc.add_argument("--scale", type=float, help="a factor to mm instead of --units")
    sc.add_argument("--up", help="the file's up axis, e.g. +y (glTF), -y (most splat trainers)")
    sc.add_argument("--crop", help="xmin,ymin,zmin,xmax,ymax,zmax in the file's units: cut the object out of a room")
    sc.add_argument("--keep", choices=["all", "largest"], default="all",
                    help="all clusters (default; specks dropped) or the largest one")
    sc.add_argument("--reference", action="append", default=[], metavar="ID=D[+-TOL]",
                    help="a known dimension that fixes the scale: cyl-0=31.8+-0.05 (a diameter), "
                         "plane-0/plane-1=40+-0.05 (two faces' distance); repeat for more")
    sc.add_argument("--known", action="append", default=[], metavar="ID=D[+-TOL]",
                    help="a measured diameter that replaces a fitted one (calipers: the scan says where, the "
                         "caliper how big), e.g. cyl-0=31.8+-0.05")
    sc.add_argument("--support", action="append", default=[], help="feature id the part is held by (repeat)")
    sc.add_argument("--load", action="append", default=[], metavar="ID=FX,FY,FZ",
                    help="N on a feature (the face the object sits on); one load case per --load")
    sc.add_argument("--material", default="pa12")
    sc.add_argument("--process", default="sls", help="fdm, sls, mjf, sla, ...: its scatter joins the clearance")
    sc.add_argument("--grow", type=float, default=15.0, help="mm the design space reaches past the features")
    sc.add_argument("--fit", default="slip", help="the fit on a bar the part mounts round (fits.py)")
    sc.add_argument("--confidence", type=float, default=0.95)
    sc.add_argument("--max-points", type=int, default=300_000)
    sc.add_argument("--mesh", help="also write the reconstructed surface here (STL)")
    sc.add_argument("--out", help="folder for the study (with --support and --load)")
    sc.add_argument("--features-only", action="store_true", help="print the features, write nothing")
    sc.add_argument("--brief", help="JSON brief: {\"mountOn\": \"bar\", \"family\": \"handlebar\", \"mass\": kg, "
                                    "\"shock\": g} (scanplan.py): support and loads picked from the features")
    sc.add_argument("--mount", help="brief: what the part mounts on: bar, wall or a feature id")
    sc.add_argument("--family", help="brief: the standard sizes the bar can be (handlebar, seatpost, pipe, "
                                     "tube-inch, shaft, ...: scanstd.FAMILIES); it snaps to one when the band allows")
    sc.add_argument("--hold", help="brief: the face the part holds (default: the one facing the mount)")
    sc.add_argument("--mass", type=float, help="brief: grams the part carries")
    sc.add_argument("--shock", type=float, help="brief: g of shock on top of gravity")
    sc.add_argument("--clamp", choices=["split", "ring"], help="a bar mount as two bolted halves (split, the "
                                                                 "brief's default) or a ring that slides on")
    sc.add_argument("--mu", type=float, help="friction of the clamp on the bar (default 0.2, nylon on dry metal)")
    sc.add_argument("--reference-object", action="append", choices=sorted(
        __import__("loadpath.scanstd", fromlist=["REFERENCE_OBJECTS"]).REFERENCE_OBJECTS),
                    help="an object in the frame that sets an unscaled scan's scale (default card; name the coin)")
    spc = sub.add_parser("split-clamp", help="cut an optimized bar clamp into body and cap at its plan's gap "
                                             "(the <name>.clamp.json `loadpath scan` wrote)")
    spc.add_argument("part", help="the optimized part (STL)")
    spc.add_argument("plan", help="<name>.clamp.json")
    spc.add_argument("--out", help="folder for <name>-body.stl and <name>-cap.stl (default: the part's)")
    bs = sub.add_parser("buildsim", help="simulate printing a part (lpbf, fdm, sls): distortion, residual stress, "
                                         "recoater lift; --compensate writes the pre-distorted part to print")
    bs.add_argument("part", help="STL, 3MF or OBJ, in mm, in its build position")
    bs.add_argument("--material", default="ti64", help="material card (`loadpath materials`)")
    bs.add_argument("--process", choices=["lpbf", "fdm", "sls"], default="lpbf")
    bs.add_argument("--build", default="+z", help="build direction in the part's frame (default +z)")
    bs.add_argument("--plate", type=float, default=10.0, help="mm of build plate under the part (lpbf)")
    bs.add_argument("--pitch", type=float, help="mm voxel (default: about --cells cells; the LPBF strain is "
                    "calibrated at 0.5 mm)")
    bs.add_argument("--cells", type=int, default=60_000, help="part cells when --pitch is not given")
    bs.add_argument("--scale", type=float, default=1.0, help="multiplies the inherent strain (a calibration)")
    bs.add_argument("--recoater-gap", type=float, default=0.05, help="mm of build-plane lift that is a risk")
    bs.add_argument("--compensate", type=int, default=0, metavar="N",
                    help="also write <part>-compensated.stl, pre-distorted over N rounds")
    bs.add_argument("--nominal", help="the design the printed shape is compared with (default: the part itself; "
                    "give the design when simulating a compensated part)")
    bs.add_argument("--out", default="loadpath-buildsim")
    sx = sub.add_parser("step", help="a closed STL/3MF/OBJ part as a STEP solid (needs loadpath[step]); a part "
                                     "with a gyroid or other TPMS core keeps every tunnel")
    sx.add_argument("part", help="STL, 3MF or OBJ, in mm, closed")
    sx.add_argument("--out", help="STEP path (default: the part's name with .step)")
    sx.add_argument("--faces", type=int, default=None, help="facet budget (default 20000); a TPMS core goes over "
                    "it rather than lose a tunnel")
    sx.add_argument("--tolerance", type=float, default=None,
                    help="mm the facets may move to keep a TPMS core's tunnels (default 0.05)")
    sx.add_argument("--surface", choices=["facets", "smooth"], default="facets")
    sl = sub.add_parser("slices", help="a closed part as powder-bed layers: contours and scan hatches in a CLI "
                                       "file (Common Layer Interface, ASCII) for EOS, 3D Systems, Renishaw and "
                                       "other build processors")
    sl.add_argument("part", help="STL, 3MF or OBJ, in mm, closed")
    sl.add_argument("--out", help="layer file path (default: the part's name with .cli, or .slc)")
    sl.add_argument("--layer", type=float, default=0.03, help="layer thickness, mm (default 0.03, LPBF)")
    sl.add_argument("--hatch", type=float, default=0.1,
                    help="hatch spacing, mm (default 0.1; 0 for contours only); turned 67 degrees a layer")
    sl.add_argument("--axis", choices=["x", "y", "z"], default="z", help="build axis (default z)")
    sl.add_argument("--format", choices=["cli", "cli-binary", "slc"],
                    help="cli (ASCII, default), cli-binary, or slc (3D Systems, contours only; default when --out "
                         "ends .slc)")
    ef = sub.add_parser("external-flow", help="a part in a stream of air or water (lattice Boltzmann wind "
                                              "tunnel): drag, lift, moment, and the surface forces as a load case")
    ef.add_argument("part", help="STL, 3MF or OBJ in mm, closed")
    ef.add_argument("--speed", type=float, default=0.0, help="m/s (0 with --rotors: hover)")
    ef.add_argument("--direction", default="x", help="the way the fluid moves: x, -z, ... or vx,vy,vz (default x)")
    ef.add_argument("--medium", default="air", help="air, water, glycol50, oil (default air)")
    ef.add_argument("--cells", type=int, default=24,
                    help="voxels across the part's thickness to the stream, before the surface layers (default 24)")
    ef.add_argument("--layers", type=int, default=None,
                    help="fine layers hugging the surface, each half the cell (default: as many as the boundary "
                         "layer needs, up to --max-layers)")
    ef.add_argument("--max-layers", type=int, default=1, help="most layers added automatically (default 1; each "
                                                              "costs about four times the run)")
    ef.add_argument("--span", help="x, y, z or a vector: the part runs the whole width of the tunnel this way "
                                   "(a slice of a long strut), periodic")
    ef.add_argument("--rotors", help="JSON: [{center, axis, radius, thrust, hub}] (mm, N; axis the way the air "
                                     "goes), or a study with aero.rotors: actuator disks blowing on the part")
    ef.add_argument("--re-max", type=float, default=None, help="cap the run's Reynolds number")
    ef.add_argument("--max-time", type=float, default=100.0, help="most convective times to run (default 100)")
    ef.add_argument("--study", help="append the flow's load case to this study, written to --out")
    ef.add_argument("--out", help="the study with the flow case (default <study>-flow.json)")
    du = sub.add_parser("duct", help="a duct designed from its two ports and a flow: the path and taper that lose the "
                                     "least pressure, its wall as an STL, its pressure drop and whether it prints")
    du.add_argument("spec", help="JSON: ports [{center, direction, diameter | size + across}], flow (L/min), and "
                                 "optionally medium, process, wall, keepOut, envelope, build (docs/DUCTS.md)")
    du.add_argument("--out", help="the duct's STL (default <spec>.stl)")
    du.add_argument("--passage", help="also write the space inside, as an STL")
    du.add_argument("--solve", action="store_true", help="check the pressure drop with the laminar flow solver "
                                                         "(under Re 2300; seconds to minutes)")
    fx = sub.add_parser("fe-export", help="a part with the study's material, supports and load cases as a "
                                          "Nastran (.bdf) or Abaqus / CalculiX (.inp) deck in 10-node tets")
    fx.add_argument("study")
    fx.add_argument("part", help="the part's STL, 3MF or OBJ (closed)")
    fx.add_argument("--out", help="deck path; the extension picks the format (.bdf/.nas/.dat or .inp)")
    fx.add_argument("--format", choices=["nastran", "abaqus"], default=None)
    fx.add_argument("--size", type=float, default=None, help="tet edge, mm (default: the cross-check's)")
    bu = sub.add_parser("bundle", help="a part's results bundle for other viewers: glTF with the safety-factor "
                                       "map and named loads and keep-outs, the analysis as VTK, a tradeoff CSV and "
                                       "a manifest saying what every field means (`run` writes one to out/bundle)")
    bu.add_argument("study")
    bu.add_argument("part", help="the part's STL (a run's best.stl reads the run's report.json beside it)")
    bu.add_argument("--out", help="folder (default: <part>-bundle)")
    bu.add_argument("--base-dir")
    ns = sub.add_parser("nest", help="pack parts (and copies) into one build volume: on the plate (FDM, resin, "
                                     "metal) or stacked in the powder (SLS, MJF), with a measured gap")
    ns.add_argument("parts", nargs="+", help="STL/3MF/OBJ paths, each optionally with :copies (bracket.stl:6)")
    ns.add_argument("--volume", type=float, nargs=3, metavar=("X", "Y", "Z"), help="build volume, mm")
    ns.add_argument("--process", default=None, help="fdm, sla, dlp, lpbf (on the plate) or sls, mjf (stacked)")
    ns.add_argument("--material", default=None, help="with --process and no --volume: Materialize's build volume")
    ns.add_argument("--mode", choices=["bed", "volume"], default=None, help="override the process's mode")
    ns.add_argument("--rotations", choices=["z", "any", "none"], default=None,
                    help="z: quarter turns about the build axis (default on a plate); any: 24 axis-aligned "
                         "orientations (default stacked)")
    ns.add_argument("--gap", type=float, default=2.0, help="least distance between parts, mm (default 2)")
    ns.add_argument("--pitch", type=float, default=None, help="packing grid, mm (default from the volume)")
    ns.add_argument("--out", default=None, help="the packed build as one mesh (default nest.stl; .3mf needs lxml)")
    ns.add_argument("--full", action="store_true", help="print every placement's transform")
    asm = sub.add_parser("assembly",help="derive a part's load cases and neighbour keep-outs from a URDF")
    asm.add_argument("urdf")
    asm.add_argument("--link", required=True, help="the URDF link the study designs")
    asm.add_argument("--study", required=True, help="the part's study: interfaces, material, goal, design space")
    asm.add_argument("--region", required=True, help="the study region the far joint loads (a socket, a mount)")
    asm.add_argument("--joint", help="the far joint, if the link has more than one moving child joint")
    asm.add_argument("--frame", choices=["world", "link"], default="world",
                     help="the study's frame: world (the URDF's world at the home pose, mm) or link (the "
                     "designed link's own frame, mm, origin at its joint)")
    asm.add_argument("--payload", type=float, default=0.0, help="kg at the end of the chain")
    asm.add_argument("--payload-link", help="link that carries the payload (default: the chain's last link)")
    asm.add_argument("--payload-at", default="0,0,0", help="payload position in that link's frame, m: x,y,z")
    asm.add_argument("--payload-radius", type=float, default=0.0, help="m: payload position scatters this far")
    asm.add_argument("--samples", type=int, default=1500, help="random poses (on top of the limit corners)")
    asm.add_argument("--ramp", type=float, default=0.2, help="s to full speed (before the effort limit)")
    asm.add_argument("--push", type=float, default=20.0, help="N: contact at the payload, any direction (default 20; often sizes the part, 0 if nothing pushes)")
    asm.add_argument("--contact-max", type=float, help="N: hardest an obstacle pushes back on a stalled joint "
                     "(default: --push)")
    asm.add_argument("--balanced", default="", help="joints a counterbalance holds against gravity: j2,...")
    asm.add_argument("--cases", type=int, default=8, help="most governing cases to keep")
    asm.add_argument("--method", choices=["stress", "hull"], default="stress")
    asm.add_argument("--keep-cases", action="store_true", help="keep the study's own load cases too")
    asm.add_argument("--no-space", action="store_true", help="loads only: no swept keep-outs")
    asm.add_argument("--clearance", type=float, default=1.0, help="mm round each swept neighbour")
    asm.add_argument("--cycles", default="", help="life cycles by sample kind, for fatigue: "
                     "dynamic=1e6,pose=1e6,push=1e4,stall=1e3 (stall:j2=... for one joint)")
    asm.add_argument("--out", default="loadpath-out")
    for sp in (r, lt, h, fg, tu, ed, asm, v, bs, ex, explain, en):
        sp.add_argument("--quick", action="store_true",
                        help="coarse grid, fewer iterations: a first look in a minute or two (quick.py)")
    # `--direction -x`: argparse reads a value that starts with a dash as a flag
    argv = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] in ("--direction", "--span") and argv[i + 1][:1] == "-" and argv[i + 1][1:2] in ("x", "y", "z"):
            argv[i:i + 2] = [f"{argv[i]}={argv[i + 1]}"]
    args = p.parse_args(argv)
    if args.cmd == "run":
        args = _run_checkpoint(p, args, argv)
        if args is None:
            return 2
    if getattr(args, "quick", False):
        from . import quick
        quick.enable()

    if args.cmd == "mcp":
        from .mcp_server import serve
        serve()
        return 0
    if args.cmd == "schema":
        from .schema import schema
        print(json.dumps(schema(args.kind), indent=2))
        return 0
    if args.cmd == "examples":
        from .tasks import example, examples
        print(json.dumps(example(args.name) if args.name else examples(), indent=2))
        return 0
    if args.cmd == "materials":
        return _materials(args)
    if args.cmd == "heatx":
        return _heatx(args)
    if args.cmd == "field":
        return _field(args)
    if args.cmd == "edit":
        # a field graph (a file) opens the browser editor; a study folder or surface output is the edit verb
        if not (args.set or args.handles or args.study) and os.path.isfile(args.graph) \
                and not args.graph.lower().endswith((".step", ".stp")):
            return _edit(args)
        if not args.out:
            print(json.dumps({"ok": False, "error": "--out is required: the folder for the edited part"}))
            return 2
        args.prev = args.graph
        return _rebuild(args)
    if args.cmd == "tune":
        return _tune(args)
    if args.cmd == "cores":
        return _cores(args)
    if args.cmd == "switch":
        return _switch(args)
    if args.cmd == "feel":
        return _feel(args)
    if args.cmd == "massfill":
        return _massfill(args)
    if args.cmd == "joint":
        return _joint(args)
    if args.cmd in ("build", "check-build"):
        return _build(args)
    if args.cmd == "stability":
        return _stability(args)
    if args.cmd == "cooling":
        return _cooling(args)
    if args.cmd == "handoff":
        return _handoff(args)
    if args.cmd == "exterior":
        return _exterior(args)
    if args.cmd == "surface":
        return _surface(args)
    if args.cmd == "panel-step":
        return _panel_step(args)
    if args.cmd == "outline-step":
        return _outline_step(args)
    if args.cmd == "views-step":
        return _views_step(args)
    if args.cmd == "resurface":
        return _resurface(args)
    if args.cmd == "sdf":
        return _sdf(args)
    if args.cmd == "freeform":
        return _freeform(args)
    if args.cmd == "joins":
        return _joins(args)
    if args.cmd == "drawing":
        return _drawing(args)
    if args.cmd == "surface-check":
        return _surface_check(args)
    if args.cmd == "surface-edit":
        return _surface_edit(args)
    if args.cmd == "split":
        return _split(args)
    if args.cmd == "shroud":
        return _shroud(args)
    if args.cmd == "wires":
        return _wires(args)
    if args.cmd == "antenna":
        return _antenna(args)
    if args.cmd == "cast":
        return _cast(args)
    if args.cmd == "slipcast":
        return _slipcast(args)
    if args.cmd == "stack":
        return _stack(args)
    if args.cmd == "tolstack":
        return _tolstack(args)
    if args.cmd == "kicad":
        return _kicad(args)
    if args.cmd == "board-advice":
        from .boardadvice import refs, run
        try:
            out = run(args.brief, args.out, board=args.board, fixed=refs(args.fixed), on_progress=_progress)
        except (OSError, ValueError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 2
        print(out["say"])
        return 0
    if args.cmd == "interior":
        return _interior(args)
    if args.cmd == "enclosure":
        return _enclosure(args)
    if args.cmd == "product":
        return _product(args)
    if args.cmd == "explore":
        return _explore(args)
    if args.cmd == "lattice-orient":
        return _lattice_orient(args)
    if args.cmd == "resolved-check":
        return _resolved_check(args)
    if args.cmd == "lattice-grade":
        return _lattice_grade(args)
    if args.cmd == "orient":
        return _orient(args)
    if args.cmd == "calibrate":
        return _calibrate(args)
    if args.cmd == "assembly":
        return _assembly(args)
    if args.cmd == "rebuild":
        return _rebuild(args)
    if args.cmd == "status":
        st = run_status(args.out)
        if args.wait:
            t0 = time.time()
            t_end = t0 + args.wait
            # a missing status.json gets 30 s to appear (a run just launched), not the whole wait
            while (st.get("state") == "running" or st.get("state") == "none" and time.time() < t0 + 30) \
                    and time.time() < t_end:
                time.sleep(min(5.0, max(0.1, t_end - time.time())))
                st = run_status(args.out)
        print(json.dumps(st, indent=1))
        if not args.wait:
            return 0
        return 0 if st.get("state") == "done" else 3 if st.get("state") in ("running", "none") else 1
    if args.cmd == "verify":
        return _verify(args)
    if args.cmd == "fair":
        return _fair(args)
    if args.cmd == "remesh":
        return _remesh(args)
    if args.cmd == "import":
        return _import(args)
    if args.cmd == "scan":
        return _scan(args)
    if args.cmd == "split-clamp":
        from .scanplan import split_clamp
        with open(args.plan) as fh:
            plan = json.load(fh)
        if not plan or not plan.get("ok"):
            print(json.dumps({"ok": False, "error": "the plan has no clamp (see its verdict)"}))
            return 2
        od = args.out or os.path.dirname(os.path.abspath(args.part))
        os.makedirs(od, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.plan))[0].replace(".clamp", "")
        print(json.dumps({"ok": True, **split_clamp(args.part, plan, od, name=stem)}, indent=1))
        return 0
    if args.cmd == "step":
        return _step(args)
    if args.cmd == "external-flow":
        return _external_flow(args)
    if args.cmd == "duct":
        return _duct(args)
    if args.cmd == "fe-export":
        return _fe_export(args)
    if args.cmd == "bundle":
        return _bundle(args)
    if args.cmd == "nest":
        return _nest(args)
    if args.cmd == "slices":
        return _slices(args)
    if args.cmd == "buildsim":
        return _buildsim(args)
    if args.cmd == "faces":
        from . import select as _sel
        from .brepio import load_brep
        brep = load_brep(args.solid, os.getcwd())
        rows = _sel.describe(brep)
        if args.select:
            keep = set(_sel.select(brep, args.select))
            rows = [r for r in rows if r["index"] in keep]
        print(json.dumps(rows, indent=1))
        return 0
    if args.cmd == "explain":
        from .explaindiff import summary
        from .rebuild import explain_runs
        try:
            d = explain_runs(args.old, args.new, analyse=not args.no_analysis)
        except (ValueError, OSError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 2
        print(json.dumps(_jsonable(d), indent=1) if args.json else "\n".join(summary(d)))
        return 0
    if args.cmd == "faces-diff":
        from . import facenames
        with open(args.a) as fa, open(args.b) as fb:
            d = facenames.diff(json.load(fa), json.load(fb))
        if args.json:
            print(json.dumps(d, indent=1))
            return 0
        for m in d["moved"]:
            print(f"moved   {m['name']:<32} {m['delta']:.3f} mm {m['dCenter']}" + ("" if m["stable"] else "  (organic pool)"))
        for m in d["resized"]:
            print(f"resized {m['name']:<32} area {m['area'][0]} -> {m['area'][1]}" + ("" if m["stable"] else "  (organic pool)"))
        for n in d["gone"]:
            print(f"gone    {n}")
        for n in d["new"]:
            print(f"new     {n}")
        for al, st in d["references"].items():
            print(f"ref     {al:<32} {st}")
        sv = d["survive"]
        print(f"{sv['named']}/{sv['namedTotal']} named faces survive; {sv['nearRegions']}/{sv['nearTotal']} near/ pools; "
              f"{len(d['same'])} unchanged within {d['tolerance']} mm")
        return 0
    if args.cmd == "contacts":
        from . import contacts, docpack
        rep = contacts.lint(docpack.load(args.manifest))
        if args.json:
            print(json.dumps(rep, indent=1))
        else:
            for r in rep["pairs"]:
                print(f"{r['a']:>14} {r['b']:<14} {r['relation']:<8} gap {r['gap']:.3f}"
                      + (f"  depth {r['overlapDepth']:.3f}" if r["relation"] == "overlap" else "")
                      + (f"  area {r['area']:.1f} mm2" if r["area"] else ""))
            for line in rep["errors"]:
                print("ERROR  ", line)
            for line in rep["warnings"]:
                print("warning", line)
        return 1 if rep["errors"] else 0
    if args.cmd == "docpack":
        from . import docpack
        man = docpack.load(args.manifest)
        rep = docpack.check(man)
        for line in rep["errors"]:
            print("ERROR  ", line)
        for line in rep["warnings"]:
            print("warning", line)
        if args.check or rep["errors"]:
            return 1 if rep["errors"] else 0
        if args.stats:
            raw = os.path.join(args.out, "hero-raw.png")
            print(docpack.overlay_stats(raw, [t.strip() for t in args.stats.split(",")]))
            return 0
        wrote = docpack.write_all(man, args.out, render=not args.no_render, pdf=not args.no_pdf)
        print(json.dumps({k: v for k, v in wrote.items() if k != "warnings"}, indent=1))
        return 0
    if args.cmd == "guide":
        if args.topic:
            from .mcp_server import guide
            try:
                print(guide(args.topic))
            except ValueError as exc:
                print(exc, file=sys.stderr)
                return 2
            return 0
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "SKILL.md")) as fh:
            print(fh.read())
        return 0

    if args.cmd == "replay":
        from .replay import into_page
        try:
            print(json.dumps({"ok": True, "viewer": into_page(args.out)}))
        except (OSError, ValueError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 2
        return 0

    raw = _load(args.study)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.study))
    if args.cmd == "check":
        from .tasks import check_document
        checked = check_document(raw, base)
        print(json.dumps(checked, indent=2))
        return 0 if checked["ok"] else 2
    if getattr(args, "recall", False):
        os.environ.setdefault("LOADPATH_RECALL", "1")
    from .tasks import check_study
    checked = check_study(raw, base)
    if not checked["ok"]:
        print(json.dumps(checked, indent=2))
        return 2
    if args.cmd == "check":
        print(json.dumps(checked, indent=2))
        return 0

    from .spec import study_from_dict
    study = study_from_dict(raw, base_dir=base)
    if args.cmd == "lattice":
        import trimesh
        opts = _load(args.options) if args.options else raw.get("lattice") or {}
        mesh = _load_mesh_file(args.part)
        stem = os.path.splitext(os.path.basename(args.part))[0]
        try:
            rep = _lattice(study, mesh, opts, args.out, stem, not args.no_render and _can_render())
        except ValueError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 2
        _write_report(args.out, rep)
        return 0

    if not args.ignore_memory:
        from .membudget import grid_refusal
        why = grid_refusal(checked.get("cells") or 0, checked.get("pitch") or 0.0,
                           args.memory_limit and args.memory_limit * 1e9)
        if why:
            os.makedirs(args.out, exist_ok=True)
            _put_json(os.path.join(args.out, "status.json"), {"state": "failed", "pid": os.getpid(), "error": why})
            print(json.dumps({"ok": False, "error": why}))
            return 2
    if study.multi_material is not None:
        return _run_multimaterial(args, study)
    if not args.no_render and not _can_render():
        args.no_render = True
    from .study import DrawnFault, run_study

    # a run can take half an hour: say which process it is, so a caller polling
    # from elsewhere can tell it apart from other runs and see it finish
    os.makedirs(args.out, exist_ok=True)
    status_path = os.path.join(args.out, "status.json")

    def _status(state, **kw):
        _put_json(status_path, {"state": state, "pid": _run_pid(), "study": os.path.abspath(args.study), **kw})

    started = _run_started()
    _status("running", started=started)
    import signal

    def _killed(signum, _frame):
        # a hang-up or kill from the shell that launched us (an agent's tool
        # call ending takes its process group down): say so, then go
        try:
            _status("killed", signal=signal.Signals(signum).name, stage=seen.get("stage"),
                    partial=os.environ.get("LOADPATH_PARTIAL_DIR"),
                    hint="continue it detached: setsid nohup loadpath run --resume OUT > run.log 2>&1 < /dev/null &")
        finally:
            _stop_children()
            os._exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _killed)
        except (ValueError, OSError):
            pass
    # each outcome as the search finds it, kept if a later stage dies
    os.environ.setdefault("LOADPATH_PARTIAL_DIR", os.path.join(args.out, "partial"))
    rec = None
    if args.viewer != "none" and not os.environ.get("LOADPATH_NO_RENDER"):
        from .viewer import HistoryRecorder
        rec = HistoryRecorder(chain=_progress)
    seen = {"stage": None, "outcomes": 0}

    def _tracked(event, *rest):
        # status.json carries the stage and outcomes so far: one file to poll
        st = event.get("stage")
        if st == "outcome":
            seen["outcomes"] += 1
        if st and st != seen["stage"] or st == "outcome":
            seen["stage"] = st
            try:
                _status("running", started=started, stage=st, outcomes=seen["outcomes"],
                        **({"volumeFraction": event["volumeFraction"]} if "volumeFraction" in event else {}))
            except OSError:
                pass
        return (rec or _progress)(event, *rest)

    limit = getattr(args, "time_limit", None) or float(os.environ.get("LOADPATH_TIME_LIMIT") or 0) or None
    should_stop = None
    if limit:
        deadline = started + 60.0 * limit

        def should_stop():
            if time.time() < deadline:
                return False
            if not seen.get("timeUp"):
                seen["timeUp"] = True
                _progress({"stage": "warning", "message": f"time limit {limit:g} min reached: delivering the "
                                                          "best outcome verified so far"}, None)
            return True
        # (the stages plan by it: study._deadline)
        should_stop.deadline = deadline
    try:
        result = run_study(study, on_progress=_tracked, should_stop=should_stop)
    except BaseException as exc:
        _status("failed", error=f"{type(exc).__name__}: {exc}",
                partial=os.environ.get("LOADPATH_PARTIAL_DIR"))
        if isinstance(exc, DrawnFault):
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 1
        raise
    os.makedirs(args.out, exist_ok=True)
    summary = result.to_dict()
    stems = []
    for i, o in enumerate(result.outcomes):
        stem = f"{study.name}-{int(round(o.volume_fraction * 100)):02d}"
        if stem in stems:
            # two outcomes within half a percent (a search bisecting): one
            # file each, or the second overwrites the first's STL
            stem = f"{study.name}-{o.volume_fraction * 100:.1f}".replace(".", "p")
            k = 2
            while stem in stems:
                stem, k = f"{study.name}-{int(round(o.volume_fraction * 100)):02d}-{k}", k + 1
        stems.append(stem)
        stl = os.path.join(args.out, stem + ".stl")
        o.mesh.export(stl)
        summary["outcomes"][i]["stl"] = stl
        # the optimized field beside it: `loadpath remesh` meshes it again
        # without optimizing (a mesh that lost material to a meshing bug)
        from .study import save_field
        dom = summary.get("domain") or {}
        field = save_field(os.path.join(args.out, stem + ".field.npz"), getattr(o, "xphys", None),
                           dom.get("pitch"), dom.get("cells"), level=getattr(o, "xlevel", None),
                           design=getattr(o, "x", None), grid=getattr(o, "grid", None)) \
            if dom.get("pitch") else None
        if field:
            summary["outcomes"][i]["field"] = field
        if getattr(o, "compensated", None) is not None:
            # pre-distorted against the simulated build: print this one
            cstl = os.path.join(args.out, stem + "-compensated.stl")
            o.compensated.export(cstl)
            summary["outcomes"][i]["compensatedStl"] = cstl
        rs = result.study      # with an "auto" build direction resolved
        build = rs.print_direction if rs.print_direction is not None else \
            (rs.process.build if rs.process is not None and rs.process.build != "auto" else None)
        if build is not None:
            # stood the way it was designed to print, for the slicer
            from .threemf import write_3mf
            summary["outcomes"][i]["3mf"] = write_3mf(os.path.join(args.out, stem + ".3mf"), o.mesh, build,
                                                      name=stem, material=rs.material, process=rs.process)
            if o.grading is not None:
                # the slicer grades it: infill and perimeters per region
                summary["outcomes"][i]["graded3mf"] = write_3mf(
                    os.path.join(args.out, stem + "-graded.3mf"), o.mesh, build, name=stem, material=rs.material,
                    process=rs.process, object_settings=o.grading["objectSettings"],
                    modifiers=o.grading["modifiers"])
        if not args.no_render:
            from .render import render_views
            png = os.path.join(args.out, stem + ".png")
            sf = o.report.get("safetyFactor")
            render_views(o.mesh, png, study,
                         title=f"{study.name}  vf {o.volume_fraction:.2f}  {o.report['mass']:.1f} g  "
                               f"SF {sf:.2f}" if sf is not None else stem)
            summary["outcomes"][i]["render"] = png
    if args.step and result.outcomes:
        from .step import export_step

        bi = result.best if result.best is not None else len(result.outcomes) - 1
        try:
            st = export_step(result.outcomes[bi].mesh, os.path.join(args.out, stems[bi] + ".step"), name=stems[bi],
                             surface=getattr(args, "step_surface", "smooth"), study=study)
            st.pop("shape", None)
            summary["outcomes"][bi]["step"] = st
        except Exception as exc:  # noqa: BLE001 - the STL is the deliverable; say why STEP is missing
            summary.setdefault("warnings", []).append(f"STEP not written: {type(exc).__name__}: {exc}")
    if result.best is not None:
        # a fixed name for the best outcome, for the next command in a script
        best_stl = os.path.join(args.out, "best.stl")
        result.outcomes[result.best].mesh.export(best_stl)
        summary["bestStl"] = best_stl
    if raw.get("lattice") is not None and result.best is not None:
        best = result.outcomes[result.best]
        summary["lattice"] = _lattice(study, best.mesh, raw["lattice"], args.out, stems[result.best],
                                      not args.no_render)
    verified = {}
    if not args.no_bundle and result.best is not None:
        # the best outcome verified again with its fields, once, for the
        # bundle and the viewer both
        from .viewer import verify_kwargs
        from .verify import verify_part
        _progress({"stage": "bundle", "message": "fields for the results bundle"})
        try:
            verified[result.best] = verify_part(result.study, result.outcomes[result.best].mesh, fields=True,
                                                **verify_kwargs(result))
        except Exception as exc:  # noqa: BLE001 - the parts and report matter more
            summary.setdefault("warnings", []).append(f"bundle not written: {type(exc).__name__}: {exc}")
    if rec is not None and result.outcomes:
        from .viewer import study_viewer
        _progress({"stage": "viewer", "outcomes": args.viewer})
        html = os.path.join(args.out, "viewer.html")
        try:
            # Past the time limit, a part not already verified with its
            # fields is shown without them: a seated part's fields on a fine
            # grid are another full check (the held-out tube tee: over half
            # an hour past a 40 min limit, on a part already reported)
            late = limit is not None and time.time() >= started + 60.0 * limit
            if late and any(i not in verified for i in _viewer_indices(result, args.viewer)):
                summary.setdefault("warnings", []).append(
                    "viewer shows parts without stress fields: the time limit was reached "
                    "(`loadpath bundle study.json part.stl` makes them)")
            # recorded, not drawn: most runs are never watched (`loadpath replay OUT` draws it)
            from .replay import save
            shown = _viewer_indices(result, args.viewer)
            bi = result.best if result.best in shown else shown[0]
            base = args.base_dir or os.path.dirname(os.path.abspath(args.study))
            kept = save(os.path.join(args.out, "playback.npz"), raw, base, rec, result.outcomes, bi, shown.index(bi),
                        stems[bi] + ".stl", (summary.get("domain") or {}).get("pitch"))
            study_viewer(result, html, outcomes=args.viewer, verified=verified, fields=not late, recorded=bool(kept))
            summary["viewer"] = html
            if kept:
                summary["replay"] = f"loadpath replay {shlex.quote(args.out)}"
        except Exception as exc:  # noqa: BLE001 - the parts and report matter more than the page
            summary.setdefault("warnings", []).append(f"viewer not written: {exc}")
    from .delivery import delivered, delivery
    bi = delivered(summary)
    if bi is not None:
        # its surface read as its strength is, and each bad spot named (surfaceread.py)
        from .surfaceread import read as read_surface
        _progress({"stage": "surface", "message": "joints, rims and faces of the part"}, None)
        summary["outcomes"][bi]["surface"] = read_surface(result.study, result.outcomes[bi].mesh,
                                                          step=(summary["outcomes"][bi].get("step") or {}).get("path"))
    summary["deliver"] = delivery(summary, raw)
    dv = summary["deliver"]
    if dv and dv.get("safetyFactorMethod") != "tet":
        # say why the body-fitted cross-check did not confirm it
        try:
            from .crosscheck import unsupported
            why = unsupported(study)
        except Exception as exc:  # noqa: BLE001
            why = f"{type(exc).__name__}: {exc}"
        dv["tetCrossCheck"] = f"not run: {why}" if why else "not run: goal.confirm chose the voxel re-check"
    if result.best in verified:
        from .bundle import export_bundle
        bi = result.best
        rep = verified[bi]
        try:
            man = export_bundle(os.path.join(args.out, "bundle"), result.study, result.outcomes[bi].mesh,
                                result.outcomes[bi].report, rep["fields"], summary=_jsonable(summary),
                                name=stems[bi], stl=summary["outcomes"][bi].get("stl"))
            summary["bundle"] = {"dir": os.path.join(args.out, "bundle"),
                                 "manifest": os.path.join(args.out, "bundle", "manifest.json"),
                                 "files": [f["path"] for f in man["files"]]}
        except Exception as exc:  # noqa: BLE001
            summary.setdefault("warnings", []).append(f"bundle not written: {type(exc).__name__}: {exc}")
    if os.environ.get("LOADPATH_CHECKPOINT"):
        from . import checkpoint
        summary["checkpoint"] = checkpoint.summary()
    _write_report(args.out, summary)
    _status("done", report=os.path.join(os.path.abspath(args.out), "report.json"))
    return 0


def _run_multimaterial(args, study):
    """`run` on a multiMaterial study (multimat.py): bodies, an STL per
    material, a multi-material 3MF and report.json, with out/status.json
    and out/partial/ kept as the single-material run keeps them."""
    from .multimat import run_multimaterial

    os.makedirs(args.out, exist_ok=True)
    status_path = os.path.join(args.out, "status.json")

    def _status(state, **kw):
        _put_json(status_path, _jsonable({"state": state, "pid": _run_pid(), "study": os.path.abspath(args.study),
                                          "multiMaterial": True, **kw}))

    started = _run_started()
    _status("running", started=started)
    os.environ.setdefault("LOADPATH_PARTIAL_DIR", os.path.join(args.out, "partial"))
    seen = {"stage": None, "outcomes": []}

    def _tracked(event, *_):
        st = event.get("stage")
        if st == "outcome":
            # each verified fraction: mass and safety factors, per material and bond
            seen["outcomes"].append({k: event.get(k) for k in (
                "volumeFraction", "mass", "safetyFactor", "interfaceSafetyFactor", "margin", "passes")})
        if st and st != seen["stage"] or st == "outcome":
            seen["stage"] = st
            try:
                _status("running", started=started, stage=st, outcomes=len(seen["outcomes"]),
                        tried=seen["outcomes"],
                        **({"volumeFraction": event["volumeFraction"]} if "volumeFraction" in event else {}))
            except OSError:
                pass
        _progress(event, None)

    try:
        mres = run_multimaterial(study, on_progress=_tracked)
        files = mres.write(args.out, coordinates=getattr(args, "mm_coordinates", None) or "bed")
    except BaseException as exc:
        _status("failed", error=f"{type(exc).__name__}: {exc}", partial=os.environ.get("LOADPATH_PARTIAL_DIR"))
        raise
    rep = mres.report
    print(json.dumps(_jsonable({"ok": True, "mass": rep.get("mass"), "materialMass": rep.get("materialMass"),
                                "safetyFactor": rep.get("safetyFactor"),
                                "interfaceSafetyFactor": rep.get("interfaceSafetyFactor"),
                                "requirementsMet": rep.get("requirementsMet"), "passes": rep.get("passes"),
                                **({"unchecked": rep["unchecked"]} if rep.get("unchecked") else {}),
                                **({"warnings": rep["warnings"]} if rep.get("warnings") else {}),
                                "3mf": {k: v for k, v in (getattr(mres, "delivered_3mf", None) or {}).items()
                                        if k != "transform"} or None,
                                "files": files}), indent=2, default=str))
    _status("done", report=os.path.abspath(files["report"]), passes=rep.get("passes"))
    return 0


def _can_render():
    if os.environ.get("LOADPATH_NO_RENDER"):
        return False
    try:
        import matplotlib  # noqa: F401
        import shapely  # noqa: F401
        return True
    except ImportError:
        print(json.dumps({"stage": "warning", "message": "no renders: pip install \"loadpath[render]\""}),
              file=sys.stderr, flush=True)
        return False


def _lattice(study, mesh, opts, out, stem, render):
    from .tasks import lattice_part
    return lattice_part(study, mesh, opts, out, stem, render=render, on_progress=_progress)


def _heatx(args):
    from .tasks import heat_exchanger, size_heat_exchanger
    spec = _load(args.spec)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.spec))
    status_path = None

    def _status(state, **kw):
        if status_path is None:
            return
        try:
            _put_json(status_path, _jsonable({"state": state, "pid": os.getpid(), "spec": os.path.abspath(args.spec),
                                              "started": started, "updated": time.time(), **kw}))
        except OSError:
            pass

    started = time.time()
    try:
        if args.size:
            splits = [float(x) for x in args.splits.split(",")] if args.splits else None
            max_dp = None
            if args.max_pressure_drop:
                try:
                    pairs = (kv.split("=") for kv in args.max_pressure_drop.split(","))
                    max_dp = {k.strip(): float(v) for k, v in pairs}
                except ValueError:
                    raise ValueError(f"--max-pressure-drop takes FLUID=PA pairs, e.g. water=2000,oil=5000; "
                                     f"got {args.max_pressure_drop!r}") from None
                fluids = list(spec.get("fluids") or ["A", "B"])
                unknown = sorted(set(max_dp) - set(fluids))
                if unknown:
                    raise ValueError(f"--max-pressure-drop names {unknown}; the fluids are {fluids}")
            print(json.dumps(size_heat_exchanger(spec, base, max_pressure_drop=max_dp, min_wall=args.min_wall,
                                                 objective=args.objective, min_effectiveness=args.min_effectiveness,
                                                 splits=splits, axes=args.axes, max_points=args.max_points,
                                                 out_dir=args.out), indent=2))
            return 0
        out = args.out or "loadpath-out"
        # a design can take minutes and gigabytes: status.json says which stage it is
        # in (a run killed for memory leaves "running" with its stage and pid)
        os.makedirs(out, exist_ok=True)
        status_path = os.path.join(out, "status.json")
        _status("running", stage="check")

        seen = {}

        def _tracked(event):
            if event.get("stage"):
                seen.update({k: v for k, v in event.items() if k in ("stage", "gridStep", "gridPoints",
                                                                    "peakMemoryGB")})
                _status("running", **seen)
            _progress(event)

        rep = heat_exchanger(spec, out, base, render=not args.no_render and _can_render(),
                             on_progress=_tracked, viewer=not args.no_viewer and not os.environ.get("LOADPATH_NO_RENDER"),
                             max_points=args.max_points, force=args.force)
    except ValueError as exc:
        _status("failed", error=str(exc))
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    except BaseException as exc:
        _status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    _write_report(out, rep)
    _status("done", report=os.path.join(out, "report.json"), passes=rep.get("passes"),
            warnings=(rep.get("report") or {}).get("warnings"))
    return 0


def _field(args):
    from .fields import run_field
    from .schema import format_issues, lint

    doc = _load(args.graph)
    issues = lint(doc, "field")
    if any(i["level"] == "error" for i in issues):
        print(json.dumps({"ok": False, "issues": issues, "error": format_issues(issues)}, indent=2))
        return 2
    if args.pitch:
        doc = {**doc, "mesh": {**(doc.get("mesh") or {}), "pitch": args.pitch}}
    if args.step and not doc.get("step"):
        doc = {**doc, "step": True}
    if getattr(args, "lattice_3mf", False) and not doc.get("lattice3mf"):
        doc = {**doc, "lattice3mf": True}
    if args.stream:
        doc = {**doc, "mesh": {**(doc.get("mesh") or {}), "stream": True}}
    if args.decimate:
        doc = {**doc, "mesh": {**(doc.get("mesh") or {}), "decimate": args.decimate}}
    base = args.base_dir or os.path.dirname(os.path.abspath(args.graph))
    try:
        _, rep = run_field(doc, args.out, base, progress=_progress, render=not args.no_render and _can_render(),
                           node=args.node)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    _write_report(args.out, {"ok": True, **rep, **({"warnings": issues} if issues else {})})
    return 0


def _tune(args):
    from .schema import format_issues, lint
    from .tune import tune_field

    doc = _load(args.graph)
    issues = lint(doc, "field")
    if any(i["level"] == "error" for i in issues):
        print(json.dumps({"ok": False, "issues": issues, "error": format_issues(issues)}, indent=2))
        return 2
    base = args.base_dir or os.path.dirname(os.path.abspath(args.graph))
    try:
        out = tune_field(doc, base, args.out, progress=_progress, evaluations=args.evaluations)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    summary = {"ok": bool(out["best"] and out["best"].get("ok")), "best": out["best"], "start": out["start"],
               "limits": out["limits"], "evaluations": len(out["history"]),
               "tuned": os.path.join(args.out, "tuned.json")}
    if out["best"] is not None:
        # tuned.json keeps the graph's relative paths (its study): they resolve from the graph's folder
        summary["next"] = f"loadpath field {summary['tuned']} --base-dir {os.path.relpath(base)}"
    if out["best"] is None:
        summary["error"] = "no candidate met the limits: widen the params' ranges or ease the limits"
    elif not summary["ok"]:
        summary["error"] = ("the lightest candidates met the limits on the search's grid but not on the confirming "
                            "one: widen the ranges, ease the limits or give more evaluations")
    _write_report(args.out, summary)
    return 0 if summary["ok"] else 1


def _lattice_orient(args):
    from .fields import load_study
    from .lattice_orient import optimize_orientation, optimize_zones

    doc = _load(args.graph)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.graph))
    ref = args.study or (doc.get("tune") or {}).get("study")
    if not ref:
        print(json.dumps({"ok": False, "error": "give --study (or a tune.study in the graph)"}))
        return 2
    try:
        study = load_study(ref, base, doc.get("material"))
        if args.zones > 1:
            out = optimize_zones(doc, study, zones=args.zones, base_dir=base, cells=args.cells,
                                 objective=args.objective, progress=_progress, seam=args.seam,
                                 confirm=args.confirm, resolved_pitch=args.resolved_pitch)
        else:
            out = optimize_orientation(doc, study, base_dir=base, cells=args.cells, objective=args.objective,
                                       refine=args.refine, progress=_progress, confirm=args.confirm,
                                       resolved_pitch=args.resolved_pitch)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "oriented.json")
    with open(path, "w") as fh:
        json.dump(out["doc"], fh, indent=1)
    summary = {"ok": True, **{k: v for k, v in out.items() if k not in ("doc", "history")},
               "oriented": path, "next": f"loadpath field {path} --base-dir {os.path.relpath(base)}"}
    _write_report(args.out, summary)
    return 0


def _resolved_check(args):
    from .fields import load_study
    from .resolved import resolved_check

    doc = _load(args.graph)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.graph))
    ref = args.study or (doc.get("tune") or {}).get("study")
    if not ref:
        print(json.dumps({"ok": False, "error": "give --study (or a tune.study in the graph)"}))
        return 2
    try:
        study = load_study(ref, base, doc.get("material"))
        rep = resolved_check(doc, study, pitch=args.pitch, base_dir=base, contact_band=args.band,
                             max_cells=args.max_cells)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": True, **rep}, indent=1))
    return 0


def _lattice_grade(args):
    import numpy as np

    from .fields import load_study
    from .lattice_grade import grade_lattice

    doc = _load(args.graph)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.graph))
    ref = args.study or (doc.get("tune") or {}).get("study")
    if not ref:
        print(json.dumps({"ok": False, "error": "give --study (or a tune.study in the graph)"}))
        return 2
    out_dir = os.path.abspath(args.out if os.path.isabs(args.out) else os.path.join(base, args.out))
    if os.path.commonpath([os.path.realpath(base), os.path.realpath(out_dir)]) != os.path.realpath(base):
        print(json.dumps({"ok": False, "error": "--out must be inside the graph's folder (its density grid is "
                                                "read from there)"}))
        return 2
    orient = args.orient
    if orient and orient.isdigit():
        orient = int(orient)
    try:
        study = load_study(ref, base, doc.get("material"))
        out = grade_lattice(doc, study, target_sf=args.target_sf, wall_min=args.wall_min, wall_max=args.wall_max,
                            cells=args.cells, orient=orient, base_dir=base, progress=_progress, seam=args.seam,
                            confirm=args.confirm)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    if out["best"] is None:
        print(json.dumps({"ok": False, "error": "no graded design met the target: raise --wall-max or lower "
                                                "--target-sf", "history": out["history"]}))
        return 1
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, "density.npz")
    d = out["density"]
    np.savez(npz, origin=np.asarray(d["origin"]), pitch=d["pitch"], values=d["values"])
    g = out["doc"]
    g["nodes"][out["densityNode"]] = {"op": "grid", "path": os.path.relpath(npz, base)}
    path = os.path.join(out_dir, "graded.json")
    with open(path, "w") as fh:
        json.dump(g, fh, indent=1)
    summary = {"ok": True, "best": out["best"], "target": out["target"], "densityLimits": out["densityLimits"],
               "graded": path, "density": npz, "seconds": out["seconds"], "guard": out.get("guard"),
               "next": f"loadpath field {path} --base-dir {os.path.relpath(base)}"}
    _write_report(out_dir, summary)
    return 0


def _cores(args):
    from .cores import choose_core

    spec = _load(args.spec)
    if args.process:
        spec["processes"] = args.process.split(",")
    base = args.base_dir or os.path.dirname(os.path.abspath(args.spec))
    try:
        rep = choose_core(spec, base, args.out, progress=_progress)
    except (ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    _write_report(args.out, {"ok": any(rep["winners"].values()), **rep})
    return 0 if all(rep["winners"].values()) else 1


def _explore(args):
    from .explore import explore, plan
    from .schema import format_issues, lint

    study = _load(args.study)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.study))
    opts = {}
    if args.methods:
        opts["methods"] = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.materials:
        opts["materials"] = [m.strip() for m in args.materials.split(",") if m.strip()]
    for k in ("quantity", "rank"):
        if getattr(args, k) is not None:
            opts[k] = getattr(args, k)
    if args.screen:
        opts["screen"] = True
    errors = [x for x in lint({**study, "explore": {**(study.get("explore") or {}), **opts}}, "study")
              if x["level"] == "error"]
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    try:
        if args.plan:
            p = plan(study, opts, base)
            print(json.dumps({"ok": True, **p}, indent=1))
            return 0
        from . import quick
        rep = explore(study, args.out, opts, base_dir=base, jobs=args.jobs, quick=quick.on(),
                      progress=_progress)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(rep.pop("table"), file=sys.stderr)
    _write_report(args.out, {"ok": bool(rep["picks"]), **rep})
    return 0 if rep["picks"] else 1


def _switch(args):
    from .schema import format_issues, lint
    from .spec import study_from_dict
    from .switch import run_switch

    doc = _load(args.study)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.study))
    errors = [x for x in lint(doc, "study") if x["level"] == "error"]
    if not doc.get("switch"):
        errors.append({"level": "error", "path": "$.switch", "message": "the study needs a switch block"})
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    try:
        if args.lattice:
            parts = args.lattice.split(":")
            lb = dict(doc["switch"].get("lattice") or {}, type=parts[0])
            if len(parts) > 1:
                lb["cell"] = float(parts[1])
            if len(parts) > 2:
                lb["mode"] = parts[2]
            doc = {**doc, "switch": {**doc["switch"], "lattice": lb}}
        st = study_from_dict(doc, base)
        pitches = [float(v) for v in args.pitches.split(",")] if args.pitches else None
        its = [int(v) for v in args.iterations.split(",")] if args.iterations else None
        if args.skin_review:
            from .skinreview import skin_preflight
            sr = skin_preflight(st, pitches[0] if pitches else None)
            _write_report(args.out, {"ok": sr["skinLimited"] == 0, "name": st.name, "skinReview": sr})
            return 0 if sr["skinLimited"] == 0 else 1
        if doc["switch"].get("lattice"):
            from .switch_lattice import run_switch_lattice
            rep = run_switch_lattice(st, args.out, iterations=its[0] if its else 80, on_progress=_progress)
            rep["passes"] = rep["inWindow"] == len(rep["finalReadback"]["forceGf"])
            _write_report(args.out, {"ok": rep["passes"], **rep})
            return 0 if rep["passes"] else 1
        rep = run_switch(st, args.out, pitches=pitches, iterations=its, nonlinear=args.nonlinear,
                         on_progress=_progress)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    _write_report(args.out, {"ok": rep["passes"], **rep})
    return 0 if rep["passes"] else 1


def _shroud(args):
    from .shroud import write_shroud

    try:
        r = write_shroud(args.study, args.out, base_dir=args.base_dir)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": True, **r}, default=float))
    return 0


def _stack(args):
    from .schema import format_issues, lint
    from .stack import run_stack

    doc = _load(args.brief)
    errors = [x for x in lint(doc, "stack") if x["level"] == "error"]
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    try:
        r = run_stack(args.brief, args.out, base_dir=getattr(args, "base_dir", None),
                      on_progress=lambda ev, *_: print(f"  {ev.get('message', '')}", file=sys.stderr, flush=True))
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": r["ok"], "report": os.path.join(args.out, "stack.json"), "best": r.get("best"),
                      "asGiven": r.get("asGiven"), "inertiaRelief": r.get("inertiaRelief"),
                      "envelope": r.get("envelope"), "tried": r["tried"], "seconds": r["seconds"]}, indent=1))
    return 0 if r["ok"] else 1


def _tolstack(args):
    from .tolstack import run_tolstack

    try:
        r = run_tolstack(args.chain, args.out)
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": r["passes"] is not False, **r}, indent=1))
    return 1 if r["passes"] is False else 0


def _kicad(args):
    from .kicad import enclosure_components, stack_board

    def pairs(items, what):
        out = {}
        for it in items:
            k, _, v = it.partition("=")
            try:
                out[k.strip()] = float(v)
            except ValueError:
                raise SystemExit(f"--{what} {it!r}: give REF=number")
        return out
    spec = {"id": args.id, "kicad": {"file": os.path.abspath(args.board), "models": [os.path.abspath(m) for m in
                                                                                    args.models],
                                     "power": pairs(args.power, "power"), "heights": pairs(args.height, "height")}}
    try:
        comps, loads, rep = enclosure_components(spec, None, args.out)
        sb = stack_board(spec)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    info = sb.pop("_kicad")
    import shutil
    kdir = os.path.join(args.out, "cad", "kicad")
    shutil.copy(os.path.join(kdir, f"{args.id}.json"), os.path.join(args.out, "board.json"))
    from .kicad import board_manifold, load_board, _write_stl
    _write_stl(board_manifold(load_board(spec)), os.path.join(args.out, f"{args.id}-assembled.stl"))
    with open(os.path.join(args.out, "components.json"), "w") as fh:
        json.dump({"components": comps, "loads": {"connector": loads} if loads else {}}, fh, indent=1)
    with open(os.path.join(args.out, "stack-board.json"), "w") as fh:
        json.dump(sb, fh, indent=1)
    conns = {p["ref"]: p["connector"] for p in rep["parts"] if p.get("connector")}
    print(json.dumps({"ok": True, "board": os.path.join(args.out, "board.json"),
                      "stl": os.path.join(args.out, f"{args.id}-assembled.stl"),
                      "components": os.path.join(args.out, "components.json"),
                      "stackBoard": os.path.join(args.out, "stack-board.json"),
                      "size": rep["size"], "massKg": rep["mass"], "watts": rep["watts"],
                      "holes": [{k: h[k] for k in ("ref", "at", "screw")} for h in info["holes"]],
                      "connectors": conns, "warnings": rep["warnings"]}, indent=1))
    return 0


def _load_part(path):
    import trimesh

    m = _load_mesh_file(path)
    if not len(getattr(m, "faces", ())):
        raise ValueError(f"{path}: no triangles")
    return m


def _cast(args):
    from . import casting, castmold

    try:
        mesh = _load_part(args.mesh)
        kw = {k: v for k, v in (("pour_temperature", args.pour_temperature),
                                ("mold_temperature", args.mold_temperature), ("head", args.head)) if v is not None}
        kw["up"] = args.up
        log = None if args.quiet else (lambda m, _=None: print(f"  {json.dumps(m, default=float)}",
                                                               file=sys.stderr, flush=True))
        report, fields = casting.cast_part(mesh, args.process, args.alloy, pitch=args.pitch, cells=args.cells,
                                           risers=None if args.no_risers else "auto", on_progress=log, **kw)
        files = {}
        if not args.no_molds:
            try:
                made = castmold.metal_pattern(mesh, report, casting.setup(args.process, args.alloy, **kw))
                files = castmold.write_meshes(made["meshes"], args.out)
                report["pattern"] = made["info"]
            except Exception as exc:  # noqa: BLE001 - the report stands without its meshes
                report.setdefault("warnings", []).append(f"pattern and mold not written: {type(exc).__name__}: {exc}")
    except (ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "castability.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    out = {"ok": report["ok"], "report": path, "files": files,
           "solidification": report["solidification"], "shrinkage": report["shrinkage"],
           "risers": report["risers"], "yield": report["yield"], "microporosity": report["microporosity"],
           "fill": {k: report["fill"].get(k) for k in ("thinnestWall", "minWallAtFlowLength", "misrunShare")},
           "patternScale": report["contraction"]["patternScale"], "warnings": report["warnings"]}
    if not args.quiet:
        print(json.dumps(out, indent=1, default=float))
    return 0 if report["ok"] else 1


def _slipcast(args):
    from . import castmold, slipcast

    try:
        mesh = _load_part(args.mesh)
        report, fields = slipcast.slipcast_part(mesh, args.body, wall=None if args.solid else args.wall,
                                                solid=args.solid, pitch=args.pitch, up=args.up, casts=args.casts,
                                                pressure=args.pressure)
        files = {}
        if not args.no_molds:
            try:
                from .casting import _direction

                made = castmold.slip_mold(mesh, report, fields, up=_direction(args.up), casts=args.casts)
                meshes = dict(made["meshes"])
                if not args.solid:
                    meshes["fired-part"] = castmold.cast_body(mesh, fields)
                files = castmold.write_meshes(meshes, args.out)
                report["moldMeshes"] = made["info"]
                report.setdefault("warnings", []).extend(made["info"]["dfm"]["warnings"])
            except Exception as exc:  # noqa: BLE001 - the report stands without its meshes
                report.setdefault("warnings", []).append(f"mold not written: {type(exc).__name__}: {exc}")
    except (ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "slipcast.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    out = {"ok": report.get("ok", True), "report": path, "files": files,
           **{k: report[k] for k in ("casting", "shrinkage", "part", "mold", "kiln", "strength", "warnings")
              if k in report}}
    if not args.quiet:
        print(json.dumps(out, indent=1, default=float))
    return 0 if out["ok"] else 1


def _antenna(args):
    from .antenna import run_brief
    from .schema import format_issues, lint

    doc = _load(args.brief)
    errors = [x for x in lint(doc, "antenna") if x["level"] == "error"]
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    base = args.base_dir or os.path.dirname(os.path.abspath(args.brief))
    log = None if args.quiet else (lambda m: print(f"  {m}", file=sys.stderr, flush=True))
    try:
        r = run_brief(doc, args.out, base_dir=base, log=log)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    final = r.get("installed") or r["bare"]
    out = {"ok": r["ok"], "report": os.path.join(args.out, "antenna.json"),
           "sweep": os.path.join(args.out, "s11.csv"), "limit": r["limit"],
           "bare": {k: r["bare"].get(k) for k in ("resonance", "inBand", "efficiency")},
           **({"installed": {k: final.get(k) for k in ("resonance", "inBand", "efficiency", "heat")},
               "change": r["change"]} if "installed" in r else {}),
           "sensitivity": r["sensitivity"], "seconds": r["seconds"]}
    if not args.quiet:
        print(json.dumps(out, indent=1, default=float))
    return 0 if r["ok"] else 1


def _wires(args):
    from .schema import format_issues, lint
    from .wires import run_harness

    doc = _load(args.brief)
    errors = [x for x in lint(doc, "wires") if x["level"] == "error"]
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2

    def prog(ev, *_):
        if not args.quiet:
            print(f"  {ev.get('message', '')}", file=sys.stderr, flush=True)
    try:
        r = run_harness(args.brief, args.out, base_dir=args.base_dir, on_progress=prog, viewer=not args.no_viewer)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    out = {"ok": r["ok"], "report": os.path.join(args.out, "wires.json"),
           "wires": {k: {kk: v.get(kk) for kk in ("cable", "length", "minBendRadius", "allowedBendRadius",
                                                 "maxTwist", "ends", "ok") if kk in v}
                     | ({"motion": {kk: v["motion"].get(kk) for kk in ("minBendRadius", "allowedBendRadius",
                                                                       "strainRange", "twistRange", "ok")}}
                        if v.get("motion") else {})
                     for k, v in r["wires"].items()},
           "problems": r["problems"], "seconds": r["seconds"]}
    if r.get("viewer"):
        out["viewer"] = os.path.join(args.out, r["viewer"])
    if not args.quiet:
        print(json.dumps(out, indent=1))
    return 0 if r["ok"] else 1


def _split(args):
    from .schema import format_issues, lint
    from .shells import run_split

    doc = _load(args.study)
    split = _load(args.split) if args.split else doc.get("split")
    if not isinstance(split, dict):
        print(json.dumps({"ok": False, "error": "no split block: give the study one, or --split split.json"}))
        return 2
    errors = [x for x in lint(split, "split") if x["level"] == "error"]
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    try:
        r = run_split(args.study, args.out, split=split, base_dir=args.base_dir)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    rep = r["report"]
    ok = not any(rep["lint"].values())
    out = {"ok": ok, "studies": r["studyPaths"], "report": os.path.join(args.out, "split.json"),
           "cut": {k: rep["cut"].get(k) for k in ("normal", "at", "seam", "how")},
           "componentsIn": rep["assembly"]["componentsIn"],
           "screws": len(rep["screws"]), "snaps": (rep["snaps"] or {}).get("count", 0),
           "snapStrain": None if not rep["snaps"] else [rep["snaps"]["strain"], rep["snaps"]["allowable"]],
           "exteriorChanges": rep["exteriorChanges"], "warnings": rep["warnings"]}
    print(json.dumps(out, default=float))
    return 0 if ok else 2


def _handoff(args):
    from .handoff import run_handoff
    from .schema import format_issues, lint

    doc = _load(args.brief)
    errors = [x for x in lint(doc, "handoff") if x["level"] == "error"]
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    try:
        r = run_handoff(args.brief, args.out, base_dir=args.base_dir)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    rep = r["report"]
    out = {"ok": not rep["lint"], "study": r["studyPath"], "report": os.path.join(args.out, "handoff.json"),
           "assembly": {k: v.get("insertFrom") for k, v in rep["assembly"]["components"].items()},
           "plunger": {"tip": rep["plunger"]["tip"], "radius": rep["plunger"]["radius"]},
           "warnings": rep["warnings"]}
    print(json.dumps(out, default=float))
    if args.run and out["ok"]:
        args.study, args.base_dir, args.out = r["studyPath"], None, os.path.join(args.out, "switch")
        args.nonlinear, args.skin_review, args.lattice = None, False, None
        return _switch(args)
    return 0 if out["ok"] else 2


def _exterior(args):
    from .exterior import load_exterior, save_sdf
    try:
        e = load_exterior(args.source, size=args.size, scale=args.scale, up=args.up, place=args.place,
                          pitch=args.pitch, wrap=args.wrap, keep=args.keep, skin=args.skin)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    stl = e.save(args.out)
    r = e.report
    out = {"ok": bool(r["result"]["watertight"]), "stl": stl, "report": os.path.join(args.out, "exterior.json"),
           "kind": r["kind"], "wrapped": "wrap" in r, "extents": r["result"]["extents"],
           "volume": r["result"]["volume"], "warnings": r["warnings"]}
    if "wrap" in r:
        out["onSourceP95"] = r["wrap"]["onSource"]["p95"]
        out["patchedArea"] = r["wrap"]["patched"]["area"]
    if r.get("capacity"):
        out["cavityVolume"] = r["capacity"]["cavityVolume"]
        out["thinRegions"] = [x["center"] for x in r["capacity"].get("thinRegions", [])]
    if args.sdf:
        out["sdf"] = save_sdf(e.mesh, os.path.join(args.out, "exterior.sdf.npz"))["path"]
    print(json.dumps(out, default=float))
    return 0 if out["ok"] else 2


def _surface(args):
    from .subd import surface_file
    out = args.out or os.path.splitext(args.source)[0] + ".step"
    try:
        rep = surface_file(args.source, out, size=args.size, scale=args.scale, up=args.up, tolerance=args.tolerance,
                           accuracy=args.accuracy, faces=args.faces, ripple=args.ripple)
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    rep["quality"] = _surface_quality(out, rep)
    print(json.dumps(rep, indent=1, default=float))
    if rep["missed"]:
        print(f"WARNING: {out}: {rep['missed']}", file=sys.stderr)
    return 0 if rep["ok"] else 1


def _surface_stdout():
    """Drain native progress messages before restoring the CLI JSON stream."""
    from .stepedit import _quiet
    return _quiet()


def _panel_step(args):
    from .panel import panel_step

    try:
        with _surface_stdout():
            report = panel_step(args.source, args.out, view=args.view, window=args.window,
                                tolerance=args.tolerance, scale=args.scale, seams=args.seam, grid=args.grid,
                                material=args.material, polish=args.polish)
    except (ValueError, RuntimeError, OSError) as e:
        print(json.dumps(dict(ok=False, error=str(e))))
        return 2
    print(json.dumps(report, default=float))
    return 0 if report["ok"] else 1


def _outline_step(args):
    from .outlinefit import outline_step

    try:
        trace = None
        if args.outline:
            with open(args.outline) as f:
                trace = json.load(f)
        with _surface_stdout():
            report = outline_step(args.image, args.out, length=args.length, depth=args.depth, outline=trace)
    except (ValueError, RuntimeError, OSError) as e:
        print(json.dumps(dict(ok=False, error=str(e))))
        return 2
    solid = bool(report["valid"] and not report["freeEdges"])
    report["ok"] = solid and report["outline"]["pass"]
    print(json.dumps(report, default=float))
    return 0 if report["ok"] else 3 if solid else 1


def _views_step(args):
    from .viewfit import body_from_views

    try:
        with _surface_stdout():
            report = body_from_views(args.side, args.top, args.out, length=args.length, front=args.front, turn_top=args.turn_top,
                                     section=args.section)
    except (ValueError, RuntimeError, OSError) as e:
        print(json.dumps(dict(ok=False, error=str(e))))
        return 2
    report.pop("body")
    print(json.dumps(report, default=float))
    return 0 if report["ok"] else 3 if report["closed"] else 1


def _resurface(args):
    from .resurface import resurface_file
    out = args.out or os.path.splitext(args.source)[0] + ".resurface.step"
    try:
        with _surface_stdout():
            rep = resurface_file(args.source, out, lines=args.lines, size=args.size, scale=args.scale, up=args.up,
                                 heatmap=args.heatmap, sharpen=args.sharpen,
                                 view_lines=args.marks, image=args.image, seal=args.seal, body=args.body,
                                 layout=args.layout)
    except (ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    code, why = _resurface_exit(rep)
    rep["ok"] = code == 0
    if why:
        rep["failed"] = why
    print(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    if why:
        print(f"loadpath resurface: FAILED: {why}", file=sys.stderr)
    return code


def _resurface_exit(rep):
    """(exit code, reason) of a resurface report: 0 for a valid closed
    solid that kept the source's shape; 1 when the solid is not valid or
    has free edges; 3 when the shape gate failed (the result lost part of
    the source: a tool downstream must not take it for the part). The
    Class-A grade is not an exit code: a valid solid that kept the shape
    and fails the highlight check is still the part, graded in "quality"."""
    if not rep.get("valid") or rep.get("freeEdges"):
        return 1, f"not a valid closed solid (valid {rep.get('valid')}, {rep.get('freeEdges')} free edges)"
    gate = rep.get("shapeGate")
    if isinstance(gate, dict) and gate.get("pass") is False:
        return 3, (f"the result lost the source's shape (shape gate: {gate.get('lostP99')} mm of the source is "
                   f"missing at the 99th percentile, {gate.get('ratio')} x the noise against a limit of {gate.get('limit')})")
    return 0, None


def _surface_quality(out, rep):
    """The written STEP graded as Class A (classa.check, a second or less), added to the report
    and to the .json beside the STEP. A failure to grade is reported, never raised."""
    try:
        from .classa import check_file, summary
        q = summary(check_file(out))
    except Exception as exc:                  # the surfacing worked; do not lose it to a grading error
        return {"error": f"{type(exc).__name__}: {exc}"}
    path = os.path.splitext(out)[0] + ".json"
    try:
        with open(path) as fh:
            saved = json.load(fh)
        saved["quality"] = q
        with open(path, "w") as fh:
            json.dump(saved, fh, indent=1, default=float)
    except (OSError, ValueError):
        pass
    return q


def _freeform(args):
    from .freeform import build
    try:
        rep = build(args.spec, os.path.abspath(args.out))
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(rep, indent=1, default=float))
    return 0 if rep["ok"] else 1


def _drawing(args):
    from . import drawing, drawset, drawspec
    kw = {"name": args.name, "material": args.material, "tolerance": args.tolerance, "projection": args.projection,
          "sheet": args.sheet, "scale": args.scale, "spec": args.spec}
    try:
        found = [] if args.together else drawset.pieces(args.source)
        if args.part:
            one = [p for p in found if p.name == args.part]
            if not one:
                raise ValueError(f"no part {args.part!r}; the file has {', '.join(repr(p.name) for p in found[:30])}")
            order = drawset.order_for(drawspec.load(args.spec, None, args.material, args.tolerance), one[0],
                                      os.path.dirname(os.path.abspath(args.spec)) if args.spec else None, args.study)
            kw["part"] = one[0]
        if not args.part and sum(p.count for p in found) > 1:
            if args.study:
                raise ValueError("a study is of one part: name it with --part, or give each its own under parts in the spec")
            rep = drawset.draw_set(args.source, args.out, buy=args.buy, **kw)
            out = {"assembly": {k: rep["assembly"][k] for k in ("svg", "dxf", "sheet", "scale", "size", "notVisible")}, "json": rep["json"],
                   "bought": rep["bought"], "parts": [{k: p[k] for k in ("item", "part", "count", "svg", "sheet", "scale", "open", "conflicts")}
                                                      for p in rep["parts"]]}
            if args.grade:
                out["grade"] = drawset.grade_set(rep)
            print(json.dumps({"ok": True, **out}, indent=1, default=float))
            return 0 if out.get("grade", {"pass": True})["pass"] else 1
        if not args.part:
            order = drawspec.load(args.spec, args.study, args.material, args.tolerance)
        rep = drawing.draw(args.source, args.out, **{**kw, "spec": order})
        out = {k: rep[k] for k in ("svg", "dxf", "json", "sheet", "scale", "size", "holes", "datums", "notDimensioned", "notSectioned",
                                   "marks", "open", "conflicts")}
        out["dimensions"] = len(rep["dimensions"])
        if args.grade:
            out["grade"] = g = drawing.grade(rep)
            g["tolerances"] += drawspec.check_chains(order, [rep], whole=False)
            g["pass"] = g["pass"] and not g["tolerances"]
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": True, **out}, indent=1, default=float))
    return 0 if out.get("grade", {"pass": True})["pass"] else 1


def _surface_check(args):
    from .classa import check_file
    try:
        cr = [int(x) for x in args.creases.split(",") if x.strip()] if args.creases else None
        rep = check_file(args.source, sheet=args.sheet, target=args.target, crease_deg=args.crease_deg,
                         creases=cr, detail=args.detail, grid=args.grid, panel_gaps=args.panel_gaps)
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": True, **rep}, indent=1, default=float))
    return 0 if rep["pass"] else 1


def _surface_edit(args):
    from . import stepedit
    try:
        if args.op == "info":
            if args.c3_refine:
                raise ValueError("--c3-refine requires C3 match-all with --max-move")
            rep = stepedit.info(args.source, faces=args.list)
        else:
            rep = stepedit.edit(
                args.source, args.op, out=args.out, face=args.face, edge=args.edge, side=args.side,
                to_face=args.to_face, to_side=args.to_side, continuity=args.continuity, max_move=args.max_move,
                targets=stepedit.load_json(args.targets), keep=stepedit.load_json(args.keep) or (), hold=args.hold,
                faces=stepedit.parse_grid(args.faces), target=args.target, crease_deg=args.crease_deg,
                creases=[int(x) for x in args.creases.split(",") if x.strip()] if args.creases else None,
                overwrite=args.overwrite, max_poles=args.max_poles, c3_refine=args.c3_refine,
                c3_widths="auto" if args.c3_widths == "auto" else stepedit.load_json(args.c3_widths))
    except (ValueError, RuntimeError, OSError, NotImplementedError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(rep, indent=1, default=float))
    return 0 if rep["ok"] else 1


def _joins(args):
    from .freeform import audit
    try:
        rep = audit(args.source, args.out, args.limit, args.min_radius)
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps(rep, indent=1, default=float))
    return 0


def _sdf(args):
    from .exterior import save_sdf
    src = args.source
    path = args.out or os.path.splitext(src.partition(".py:")[0])[0] + ".sdf.npz"
    try:
        if ".py" in src:
            from .exterior import _from_source
            m, kind, _, sdf = _from_source(src)
            src = m if sdf is None else sdf[0]
            r = save_sdf(src, path, args.pitch, None if sdf is None else sdf[1])
        else:
            r = save_sdf(src, path, args.pitch)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": True, **r}, default=float))
    return 0
def _interior(args):
    from .interior import run_interior
    try:
        rep = run_interior(args.product, args.out, pictures=not args.no_pictures, on_progress=_progress)
    except (ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(json.dumps({"ok": rep["ok"], "summary": rep["summary"],
                      "fails": [f"{m['id']}: {r['subject']}: {r['why']}" for m in rep["measures"] for r in m["rows"]
                                if r["verdict"] == "fail"],
                      "pictures": [x["path"] for x in rep["pictures"]]}, default=float))
    return 0 if rep["ok"] else 1


def _enclosure(args):
    from .enclosure import run_enclosure
    from .schema import format_issues, lint

    doc = _load(args.brief)
    errors = [x for x in lint(doc, "enclosure") if x["level"] == "error"]
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    try:
        r = run_enclosure(args.brief, args.out, base_dir=args.base_dir, on_progress=_progress)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    rep = r["report"]
    out = {"ok": not rep["lint"], "study": r["studyPath"], "report": os.path.join(args.out, "enclosure.json"),
           "placement": {k: {"centre": v["centre"], "roomToSkin": v["roomToSkin"], "auto": v["auto"],
                             **({"why": {a: w["set"] for a, w in v["why"].items()}}
                                if isinstance((v.get("why") or {}).get("x"), dict) else {})}
                         for k, v in rep["placement"]["components"].items()},
           "spare": rep["placement"].get("spare"),
           "assembly": {k: v.get("insertFrom") for k, v in rep["assembly"]["components"].items()},
           "steps": [f"{s['n']}. {s['text']}" for s in rep["assembly"].get("steps") or []],
           "loadCases": rep["loadCases"], "holds": rep["holds"], "warnings": rep["warnings"],
           **({"lint": rep["lint"]} if rep["lint"] else {})}
    print(json.dumps(out, default=float))
    if not (args.run and out["ok"]):
        return 0 if out["ok"] else 2
    from .enclosure import design_and_check
    pitches = [float(v) for v in args.pitches.split(",")] if args.pitches else None
    its = [int(v) for v in args.iterations.split(",")] if args.iterations else None
    chk = design_and_check(r, args.out, pitches=pitches, iterations=its, time_limit=args.time_limit,
                           quick=getattr(args, "quick", False), on_progress=_progress)
    print(json.dumps({"ok": chk["ok"], "finished": chk["finished"], "summary": chk["summary"], "interior": chk["interior"],
                      "surface": {k: chk["surface"][k] for k in ("ok", "checks", "findings", "notRead")},
                      "checks": os.path.join(args.out, "checks.json"),
                      "parts": {k: {"part": v.get("part"), "exterior": v.get("exterior"), "summary": v.get("summary"),
                                    **({"error": v["error"]} if v.get("error") else {})}
                                for k, v in chk["parts"].items()}}, default=float))
    return 0 if chk["ok"] else 1


def _product(args):
    from .product import describe, make_brief

    try:
        bad = [a for a in args.answer if "=" not in a]
        if bad:
            raise ValueError(f"--answer takes ID=VALUE, got {bad[0]!r}")
        _, rep = make_brief(os.path.abspath(args.form), os.path.abspath(args.bom), args.out, args.use, args.material, args.process, args.base_dir or os.path.dirname(os.path.abspath(args.bom)),
                            answers=dict(a.split("=", 1) for a in args.answer), accept=args.accept)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    print(describe(rep), flush=True)
    if not rep["ready"]:
        return 2
    if not args.run:
        return 0
    return _enclosure(argparse.Namespace(brief=os.path.join(args.out, rep["brief"]), out=os.path.join(args.out, "enclosure"), base_dir=None, run=True, pitches=None,
                                         iterations=None, time_limit=args.time_limit))


def _feel(args):
    from .feel import run_feel
    from .schema import format_issues, lint
    from .spec import study_from_dict

    doc = _load(args.study)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.study))
    errors = [x for x in lint(doc, "study") if x["level"] == "error"]
    if not doc.get("feel"):
        errors.append({"level": "error", "path": "$.feel", "message": "the study needs a feel block"})
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    try:
        st = study_from_dict(doc, base)
        pitches = [float(v) for v in args.pitches.split(",")] if args.pitches else None
        its = [int(v) for v in args.iterations.split(",")] if args.iterations else None
        rep = run_feel(st, args.out, pitches=pitches, iterations=its, on_progress=_progress,
                       modal=not args.no_modal)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    _write_report(args.out, {"ok": rep["passes"], **rep})
    return 0 if rep["passes"] else 1


def _build_lines(rep):
    """A build's checks as lines: what failed first, each with its number."""
    rows = sorted(rep["checks"], key=lambda c: (c["ok"] is not False, c["ok"] is None))
    out = []
    for c in rows:
        mark = "FAIL" if c["ok"] is False else ("  ? " if c["ok"] is None else " ok ")
        val = "" if c.get("value") is None else f"  {c['value']}"
        lim = "" if c.get("limit") is None else f"  (limit {c['limit']})"
        det = f"  {c['detail']}" if c.get("detail") and c["ok"] is not True else ""
        out.append(f"{mark} {c['id']}{val}{lim}{det}")
    return out


def _build(args):
    from .build import check_part, run_build
    from .tasks import read_doc
    try:
        doc, base = read_doc(args.spec, args.base_dir)
    except (json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": f"cannot read the spec: {exc}"}))
        return 2
    try:
        if args.cmd == "check-build":
            rep = check_part(doc, args.part, base_dir=base, out=args.out, render=not args.no_render)
        else:
            rep = run_build(doc, base_dir=base, out=args.out, quick=args.quick, pitch=args.pitch,
                            render=not args.no_render,
                            progress=lambda e: print(json.dumps(e, default=float), file=sys.stderr, flush=True))
    except (ValueError, KeyError, ImportError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc) or type(exc).__name__}))
        return 2
    print("\n".join(_build_lines(rep)))
    print(json.dumps({"ok": rep["ok"], "failed": rep["failed"], "mass": rep["mass"],
                      "out": os.path.abspath(args.out) if args.out else None, "seconds": rep["seconds"]},
                     default=float))
    return 0 if rep["ok"] else 1


def _joint(args):
    from .joints import design_joint

    text = args.entry
    try:
        entry = json.loads(open(text).read() if os.path.isfile(text) else text)
        des = design_joint(entry, args.material, args.process)
    except (json.JSONDecodeError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc) or type(exc).__name__}))
        return 2
    des.pop("strengths", None)
    if args.step and des["type"] not in ("thread", "hinge", "snap"):
        print(json.dumps({"ok": False, "error": f"--step draws threads, hinges and snaps; a {des['type']} is sized only"}))
        return 2
    if args.step:
        from build123d import export_step, export_stl

        from .jointcad import hinge_solids, snap_solids, thread_solids

        os.makedirs(args.step, exist_ok=True)
        sol = {"thread": thread_solids, "hinge": hinge_solids, "snap": snap_solids}[des["type"]](des)
        des["files"] = []
        for k, v in sol.items():
            if v is None:
                continue
            base = os.path.join(args.step, f"{entry.get('id', des['type'])}-{k}")
            export_step(v, base + ".step")
            export_stl(v, base + ".stl", tolerance=0.01, angular_tolerance=0.1)
            des["files"] += [base + ".step", base + ".stl"]
    for r in des["checks"]:
        if r.get("sf") is not None:
            print(f"{'ok  ' if r['pass'] else 'FAIL'} {r['id']:<16} SF {r['sf']:<6} {r['what']}", file=sys.stderr)
        else:
            print(f"{'ok  ' if r['pass'] else 'FAIL'} {r['id']:<16} {r['stress']} {r['unit']} {r['what']}",
                  file=sys.stderr)
    print(json.dumps(des, indent=1, default=float))
    return 0 if des["pass"] else 1


def _massfill(args):
    from .massfill import run_massfill
    try:
        rep = run_massfill(args.brief, base_dir=args.base_dir, out=args.out)
    except (ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    ok = rep.get("reaches", True)
    if args.report:
        with open(args.report, "w") as fh:
            json.dump({"ok": ok, **rep}, fh, indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ("room_cm3", "maxFill_g", "fill_g", "fills", "reaches", "note") if k in rep},
                     default=float))
    return 0 if ok else 1


def _stability(args):
    from .stability import run_stability
    try:
        rep = dict(run_stability(args.brief, base_dir=args.base_dir))
    except (ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    out = {"ok": rep["holds"], **rep}
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    print(rep["summary"])
    return 0 if rep["holds"] else 1


def _cooling(args):
    from .cooling import run_cooling
    from .schema import format_issues, lint
    from .spec import study_from_dict

    doc = _load(args.study)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.study))
    errors = [x for x in lint(doc, "study") if x["level"] == "error"]
    if not doc.get("cooling"):
        errors.append({"level": "error", "path": "$.cooling", "message": "the study needs a cooling block"})
    if errors:
        print(json.dumps({"ok": False, "error": format_issues(errors)}))
        return 2
    try:
        st = study_from_dict(doc, base)
        pitches = [float(v) for v in args.pitches.split(",")] if args.pitches else None
        its = [int(v) for v in args.iterations.split(",")] if args.iterations else None
        vps = [float(v) for v in args.verify.split(",")] if args.verify else None
        rep = run_cooling(st, args.out, pitches=pitches, iterations=its, on_progress=_progress,
                          verify_pitches=vps)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    _write_report(args.out, {"ok": rep["passes"], **rep})
    return 0 if rep["passes"] else 1


def _edit(args):
    from .schema import lint

    doc = _load(args.graph)
    base = args.base_dir or os.path.dirname(os.path.abspath(args.graph))
    if args.html:
        from .editor import field_editor

        issues = lint(doc, "field")
        if any(i["level"] == "error" for i in issues):
            print(json.dumps({"ok": False, "issues": issues}, indent=2))
            return 2
        field_editor(doc, args.html, base, progress=_progress)
        print(json.dumps({"ok": True, "html": args.html}))
        return 0
    from .editor import serve_editor

    serve_editor(args.graph, host=args.host, port=args.port, out_dir=args.out, base_dir=base,
                 open_browser=not args.no_open)
    return 0


def _buildsim(args):
    """Simulate printing a mesh (buildsim.py): distortion, residual stress,
    recoater lift; with --compensate, the pre-distorted mesh to print."""
    import trimesh

    from . import quick
    from .buildsim import BuildSetup, compensate_mesh, deviation, printed_shape, refine_mesh, simulate_part

    try:
        setup = BuildSetup(process=args.process, material=args.material, plate=args.plate,
                           recoater_gap=args.recoater_gap, scale=args.scale)
        mesh = _load_mesh_file(args.part)
        nominal = _load_mesh_file(args.nominal) if args.nominal else mesh
        cells = quick.buildsim_cells(args.cells)
        pitch = args.pitch
        if pitch is None or quick.on():
            pitch = max(pitch or 0.0, float((abs(mesh.volume) / cells) ** (1 / 3)))
        stem = os.path.splitext(os.path.basename(args.part))[0]
        os.makedirs(args.out, exist_ok=True)
        res = simulate_part(mesh, setup, pitch=pitch, build=args.build)
        fine = refine_mesh(mesh, pitch)
        printed = printed_shape(fine, res, args.build)
        dev, aligned = deviation(printed, nominal)
        aligned.export(os.path.join(args.out, f"{stem}-printed.stl"))
        rep = {k: v for k, v in res.report.items() if k != "rotation"}
        summary = {"ok": True, "part": args.part, "nominal": args.nominal or args.part, "build": args.build,
                   **rep, "deviation": dev, "printed": os.path.join(args.out, f"{stem}-printed.stl")}
        if args.compensate:
            comp, crep = compensate_mesh(mesh, setup, pitch=pitch, build=args.build, iterations=args.compensate,
                                         first=res)
            path = os.path.join(args.out, f"{stem}-compensated.stl")
            comp.export(path)
            summary["compensation"] = {**crep, "stl": path}
    except (ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2
    _write_report(args.out, summary)
    return 0


def _viewer_indices(result, which):
    """The outcomes study_viewer shows for `which` ("best", "all" or indices)."""
    if which == "best":
        return [result.best if result.best is not None else len(result.outcomes) - 1] if result.outcomes else []
    if which == "all":
        return list(range(len(result.outcomes)))
    return list(which)


def _verified_grid(mesh_path):
    """The analysis grid a run verified this STL on ({pitch, contactBand}),
    from the report.json beside it (best.stl is the report's best outcome),
    or None."""
    folder = os.path.dirname(os.path.abspath(mesh_path))
    rep = os.path.join(folder, "report.json")
    if not os.path.exists(rep):
        return None
    try:
        r = _load(rep)
        outs = r.get("outcomes") or []
        name = os.path.basename(mesh_path)
        if name == "best.stl" and r.get("best") is not None:
            o = outs[r["best"]]
        else:
            o = next((q for q in outs if os.path.basename(q.get("stl") or "") == name), None)
        g = (o or {}).get("analysis")
        return g if g and g.get("pitch") and g.get("contactBand") else None
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def _orient(args):
    import trimesh

    from .orient import rank_orientations
    from .spec import study_from_dict

    mesh = _load_mesh_file(args.mesh)
    study = None
    if args.study:
        with open(args.study) as fh:
            study = study_from_dict(json.load(fh), base_dir=os.path.dirname(os.path.abspath(args.study)))
    grid = _verified_grid(args.mesh) if study is not None else None
    rows = rank_orientations(mesh, study, process=args.process,
                             **({"analysis_pitch": grid["pitch"], "contact_band": grid["contactBand"]} if grid else {}))
    out = [{k: v for k, v in r.items() if k != "build"} for r in rows]
    for r in out:
        r["print"] = {k: v for k, v in r["print"].items() if k != "bridgeList"}
    if args.threemf:
        from .threemf import write_3mf
        write_3mf(args.threemf, mesh, rows[0]["build"], name=os.path.splitext(os.path.basename(args.mesh))[0],
                  material=study.material if study else None, process=study.process if study else args.process)
    print(json.dumps(_jsonable({"best": out[0]["direction"], "orientations": out,
                                **({"3mf": args.threemf} if args.threemf else {})}), indent=2))
    return 0


def _main():
    # `loadpath check study.json | head` closes the pipe early: exit quietly
    try:
        if sys.argv[1:2] == ["run"]:
            from .membudget import guard
            code = guard(sys.argv[1:])
            if code is not None:
                return code
        return main()
    except BrokenPipeError:
        import os
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    sys.exit(_main())
