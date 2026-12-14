"""The panel-mode eval on a real car: one table from a `loadpath resurface
--panels` report (`<stem>.json`) and its STEP read back, and two gates.
The CI job `.github/workflows/panels-car.yml` runs it on the PlayCanvas
Porsche 911 Carrera 4S (the GLB main's tools/porsche_panels.py pins).

    python -m loadpath.benchmarks.panels_car 911/911.json

The rows:
- skin: the skin check's share (`panels.skin`: panels' share of the seen
  sheets' seen area) and its largest seen sheet;
- faces against panels;
- the STEP's trimmed faces (BRepGProp, read back, the shells in the
  report's panel order: `panels._write_step`) against the panels' area,
  and the worst face/panel ratio;
- faces whose box is longer than the car (the box round the report's
  parts, the pieces that are not panels: wheels, glass, lamps, trim);
- the worst "own edge off" and "surface off its loop" from the demotion
  `why`s (`panels._trimmed`);
- shut lines, joins, continuous; Class A panels; the shape gate;
- seconds per stage.

Fails (exit 1) when a face is over `AREA_RATIO` x its panel's area (a face
trimmed to more than its loop: up to 215 x on the Mission X before 2d18118)
or the skin share is below `SKIN_SHARE`.

`SKIN_SHARE`: the 911's paint (its seven "paint" primitives) is 0.857 of the
skin check's seen sheets' seen area (10.18 of 11.87 m2), measured at
faee330 with its clear coat and shadow quad taken out so the paint is seen.
A run that keeps the whole body as panels clears 0.85 with every other seen
sheet a part; below it, body was lost. Assumed: the paint is the body.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

AREA_RATIO = 2.0
SKIN_SHARE = 0.85

_OWN_EDGE = re.compile(r"the panel's own edge lies ([\d.]+) mm off it")
_OFF_LOOP = re.compile(r"the surface runs ([\d.]+) mm off its loop")


def step_faces(path):
    """[(area mm2, box extents (3,) mm)] of each face in a STEP, in order."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    from ..step import read_step
    out, ex = [], TopExp_Explorer(read_step(path), TopAbs_FACE)
    while ex.More():
        f = ex.Current()
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g, 1e-3)
        b = Bnd_Box()
        BRepBndLib.Add_s(f, b, False)
        lo, hi = b.CornerMin(), b.CornerMax()
        out.append((float(g.Mass()), (hi.X() - lo.X(), hi.Y() - lo.Y(), hi.Z() - lo.Z())))
        ex.Next()
    return out


def worst(pattern, parts):
    """(the largest value `pattern` reads in the parts' whys, its part's name), or (None, None)."""
    hits = [(float(v), p["name"]) for p in parts for v in pattern.findall(p.get("why") or "")]
    return max(hits) if hits else (None, None)


def measure(rep, faces):
    """The table's numbers from a report and its STEP's faces (`step_faces`)."""
    panels, parts = rep.get("panels", []), rep.get("parts", [])
    boxes = [(p["lo"], p["hi"]) for p in parts if "lo" in p and "hi" in p]
    length = (max(max(hi[i] for _, hi in boxes) - min(lo[i] for lo, _ in boxes) for i in range(3))
              if boxes else None)
    ratios = [(a / max(p["area"], 1e-300), p["name"]) for p, (a, _) in zip(panels, faces)]
    sk, gate, q = rep.get("skin") or {}, rep.get("shapeGate") or {}, rep.get("quality") or {}
    return dict(
        skinShare=sk.get("share"), skinPass=sk.get("pass"), largest=sk.get("largest"), largestKind=sk.get("largestKind"),
        faces=len(faces), panels=len(panels),
        stepArea=sum(a for a, _ in faces), panelArea=sum(p["area"] for p in panels),
        worstRatio=max(ratios) if ratios else (None, None),
        carLength=length, overLength=[p["name"] for p, (_, e) in zip(panels, faces) if length and max(e) > length],
        ownEdge=worst(_OWN_EDGE, parts), offLoop=worst(_OFF_LOOP, parts),
        shutLines=q.get("shutLines"), joins=q.get("joins"), continuous=q.get("continuous"),
        classA=q.get("panelsClassA"),
        gateP99=gate.get("lostP99"), gateRatio=gate.get("ratio"), gateLimit=gate.get("limit"), gatePass=gate.get("pass"),
        stages=rep.get("stages") or {}, seconds=rep.get("seconds"), mismatch=len(faces) != len(panels))


def failures(m):
    """Why the eval fails, [] when it passes."""
    out = []
    if m["mismatch"]:
        out.append(f"the STEP holds {m['faces']} faces for {m['panels']} panels: faces cannot be matched to panels")
    r, name = m["worstRatio"]
    if r is not None and r > AREA_RATIO:
        out.append(f"face {name} is {r:.3g} x its panel's area (limit {AREA_RATIO:g})")
    if m["skinShare"] is None or m["skinShare"] < SKIN_SHARE:
        out.append(f"skin share {m['skinShare']} is below {SKIN_SHARE} (the 911's paint is 0.857 of its seen skin)")
    return out


def _mm(v):
    return "n/a" if v is None else f"{v:.1f} mm"


def table(m):
    """The numbers as a Markdown table."""
    r, rn = m["worstRatio"]
    rows = [
        ("skin share (skin check)", f"{m['skinShare']} (bound {SKIN_SHARE}; check pass {m['skinPass']}; "
                                    f"largest seen sheet {m['largest']}: {m['largestKind']})"),
        ("faces / panels", f"{m['faces']} / {m['panels']}"),
        ("STEP trimmed area / panels' area", f"{m['stepArea'] / 1e6:.4f} / {m['panelArea'] / 1e6:.4f} m2"),
        ("worst face / panel area", "n/a" if r is None else f"{r:.3f} ({rn}; limit {AREA_RATIO:g})"),
        ("faces over the car's length", f"{len(m['overLength'])} (car {_mm(m['carLength'])})"
                                        + (f": {', '.join(m['overLength'])}" if m["overLength"] else "")),
        ("worst own edge off", _mm(m["ownEdge"][0]) + (f" ({m['ownEdge'][1]})" if m["ownEdge"][1] else "")),
        ("worst surface off its loop", _mm(m["offLoop"][0]) + (f" ({m['offLoop'][1]})" if m["offLoop"][1] else "")),
        ("shut lines / joins / continuous", f"{m['shutLines']} / {m['joins']} / {m['continuous']}"),
        ("Class A panels", f"{m['classA']} / {m['panels']}"),
        ("shape gate p99 / ratio / pass", f"{m['gateP99']} mm / {m['gateRatio']} (limit {m['gateLimit']}) / {m['gatePass']}"),
        ("seconds per stage", ", ".join(f"{k} {v:g}" for k, v in m["stages"].items()) + f"; total {m['seconds']}"),
    ]
    return "\n".join(["| | |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows])


def main(argv):
    report = Path(argv[0])
    if not report.exists():
        print(f"no report at {report}: the run stopped before writing it (its error is in the run step's log)")
        return 1
    rep = json.loads(report.read_text())
    step = Path(rep.get("step") or report.with_suffix(".step"))
    if not step.exists():
        step = report.with_suffix(".step")
    m = measure(rep, step_faces(step) if step.exists() else [])
    print(table(m))
    bad = failures(m)
    for b in bad:
        print(f"\nFAIL: {b}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["911/911.json"]))
