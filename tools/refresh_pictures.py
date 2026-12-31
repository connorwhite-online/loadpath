"""
One repeatable job for every picture of a generated part on GitHub.

    python tools/refresh_pictures.py --list                  # every job: tier, time, outputs, command
    python tools/refresh_pictures.py --check                 # every tracked image is owned by a job (CI-safe, fast)
    python tools/refresh_pictures.py --run tiles             # run jobs by id or tier name (evals, tiles, gallery, ...)
    python tools/refresh_pictures.py --run tiles --compare   # then: before/after sheets in refresh-out/compare/

Run it after every measurable step (new surfaces, a solver fix, a changed check). The order that matters:

1. `evals`: the full eval table (`python -m loadpath.evals.run --out evals-out/`), which every gallery picture and
   every number beside a picture reads. Publish the numbers as they come out, heavier or weaker included.
2. `gallery`: docs/gallery.py re-renders docs/images/{cases,stress,heatx}/ and docs/GALLERY.md from that run.
3. `tiles`: the README's pictures that have their own script (tools/readme_tiles.py and the examples).
4. `examples`, `tutorials`, `benchmarks`: the rest, from their own scripts.

`--compare` writes one sheet per changed image (old from git HEAD on the left, new on the right) so every picture
can be looked at close up before it replaces the old one. Nothing here commits. A part that still looks rough stays
off the page: revert that file (`git checkout -- <image>`) and say why in the commit.

Jobs marked `verified: False` name the script that makes the picture and its documented usage, but this registry's
author has not run that command end to end; the first run of such a job is also its test. Jobs with no `cmd` are made
by a person or another tool (a Blender render, a drawing) and are listed so nothing is forgotten.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "python"

# id, tier, minutes (4-core cloud box; None = not measured), machine, cmd, outputs (globs from the repo root), note
JOBS = [
    dict(id="evals", tier="evals", minutes=None, cmd=f"{PY} -m loadpath.evals.run --out evals-out/ --jobs 2", outputs=[],
         verified=True, note="26 cases; needs .[crosscheck]. Cloud boxes restart: run one case per process on the iMac (detached) "
                             "and merge scorecards. Every number beside a picture comes from this."),
    dict(id="gallery", tier="gallery", minutes=15, cmd=f"{PY} docs/gallery.py --evals evals-out/",
         outputs=["docs/images/cases/*", "docs/images/stress/*", "docs/images/heatx/*", "docs/GALLERY.md"], verified=True,
         note="Re-renders from the eval run's meshes; README tiles are hand-picked and not rewritten by it."),
    dict(id="tile-heat-exchanger", tier="tiles", minutes=6, cmd=f"{PY} tools/readme_tiles.py heat-exchanger",
         outputs=["docs/images/readme/heat-exchanger.png"], verified=True, note="SLS cylinder counterflow, 0.22 mm grid, cutaway."),
    dict(id="tile-duct", tier="tiles", minutes=1, cmd=f"{PY} tools/readme_tiles.py duct",
         outputs=["docs/images/readme/duct.png"], verified=True, note="Pressure loss beside it: `loadpath duct` report totalPressureLoss."),
    dict(id="tile-energy-absorber", tier="tiles", minutes=7, cmd=f"{PY} tools/readme_tiles.py energy-absorber",
         outputs=["docs/images/readme/energy-absorber.png"], verified=True,
         note="Prints the mass and peak force for the caption (graded 4.6 g / 5.4 kN, even lattice 6.6 kN on 2026-12-31)."),
    dict(id="tile-upper-arm", tier="tiles", minutes=None, cmd=None, outputs=["docs/images/readme/upper-arm.jpg"], verified=False,
         note="Plain studio render of robot-upper-arm; made by the render thread (/mnt/project-files/renders/studio, Blender). "
              "Regenerate the part first (`python -m loadpath.evals.run robot-upper-arm`)."),
    dict(id="tile-drawing", tier="tiles", minutes=None, cmd=None, outputs=["docs/images/readme/drawing-so101.png", "docs/images/drawing/*"],
         verified=False, note="`loadpath drawing` on the SO-ARM101 under-arm STEP (loadpath.evals.truth fetch); crop of the sheet."),
    dict(id="tile-hero", tier="tiles", minutes=None, cmd=None, outputs=["docs/images/readme/robot-arm-exploded*.png"], verified=False,
         note="Exploded drawing from the robot-arm fileset (/mnt/project-files/robot-arm-fileset); remake after the arm's links are regenerated."),
    dict(id="tile-porsche", tier="tiles", minutes=None, cmd=f"{PY} tools/porsche_bench.py", outputs=["docs/images/benchmarks/porsche*.png"],
         verified=False, note="Zebra grades on 911 panels (CC BY-SA 4.0, Karol Miklas via PlayCanvas). The grades cover panel interiors only."),
    dict(id="tile-sensor-puck", tier="tiles", minutes=None, cmd=f"{PY} examples/enclosure/sensor_puck.py --out puck-out && {PY} examples/enclosure/render.py puck-out/enclosure docs/images/enclosure/sensor-puck.png",
         outputs=["docs/images/enclosure/sensor-puck.png"], verified=False,
         note="Not on the README until the judging thread passes the interior; it needs a proper cutaway render, not this script's."),
    dict(id="examples-impact", tier="examples", minutes=10, cmd=f"{PY} examples/impact/knock_pad.py --out knock-out/ && {PY} examples/isolator/mount.py --out isolator-out/",
         outputs=["docs/images/impact/*"], verified=False, note="end-stop.json designs: examples/impact/end_stop.py."),
    dict(id="examples-cooling", tier="examples", minutes=None, cmd=f"{PY} examples/cooling/handheld.py --out hh-out && {PY} examples/cooling/render.py hh-out/handheld.png \"loadpath=hh-out/handheld.stl\"",
         outputs=["docs/images/cooling/*", "docs/images/capabilities/handheld.jpg"], verified=False, note="see each script's usage line"),
    dict(id="examples-feel", tier="examples", minutes=None, cmd=f"{PY} examples/feel/soft_top.py --out soft-top-out && {PY} examples/feel/render.py soft-top-out/soft-top.png \"loadpath=soft-top-out/soft-top.stl\"",
         outputs=["docs/images/feel/*", "docs/images/capabilities/soft-top.jpg", "docs/images/capabilities/mic-cradle.jpg"], verified=False, note=""),
    dict(id="examples-switch", tier="examples", minutes=None, cmd=f"{PY} examples/switch/touch_pad.py --out touch-pad-out && {PY} examples/switch/render.py touch-pad-out/touch-pad.png \"loadpath=touch-pad-out/touch-pad-body.stl\"",
         outputs=["docs/images/switch/*", "docs/images/capabilities/touch-pad.jpg"], verified=False, note=""),
    dict(id="examples-mechanism", tier="examples", minutes=None, cmd=f"{PY} examples/mechanism/curling_finger.py && {PY} examples/mechanism/tendon_grip.py && {PY} examples/mechanism/tendon_grip_render.py",
         outputs=["docs/images/mechanism/*"], verified=False, note=""),
    dict(id="examples-stock", tier="examples", minutes=None,
         cmd=f"{PY} -m loadpath run examples/stock/tube-arm.json --out stock-out/ && {PY} examples/stock/render.py examples/stock/tube-arm.json stock-out/best.stl docs/images/stock/tube-arm", outputs=["docs/images/stock/*"],
         verified=False, note="a full run of the study, then the renders from its best.stl"),
    dict(id="examples-shells", tier="examples", minutes=None, cmd=f"{PY} examples/shells/handheld.py --out /tmp/handheld",
         outputs=["docs/images/shells/*", "docs/images/shroud/*"], verified=False, note=""),
    dict(id="examples-bike-hook", tier="examples", minutes=None, cmd=f"{PY} examples/readme/bike-hook/render.py", outputs=["docs/images/readme/bike-hook.png"],
         verified=False, note="not on the README (its numbers were taken out); remake before it returns"),
    dict(id="tutorials", tier="tutorials", minutes=None, cmd=None, outputs=["docs/images/fields/*", "docs/images/buildsim/*", "docs/images/import/*",
         "docs/images/one-run/*", "docs/images/wires/*", "docs/images/scan/*", "docs/images/joints/*"], verified=False,
         note="Each docs/tutorials/<name>/README.md lists its commands, then `python render.py`. Run them folder by folder."),
    dict(id="benchmarks", tier="benchmarks", minutes=None, cmd=f"{PY} -m loadpath.benchmarks.run --out bench-out/",
         outputs=["docs/images/benchmarks/*", "docs/images/case-studies/*", "docs/images/manufacturing/*", "docs/images/surface/*"],
         verified=False, note="textbook problems and surface cases; manufacturing/ comes from full study runs (see docs/gallery.py)"),
    dict(id="interiors", tier="interiors", minutes=None, cmd=None, outputs=["docs/images/interiors/*"], verified=False,
         note="Interior-review pictures from the interiors threads (loadpath/boardscrews.py and the enclosure scorecards); remade with each interior version."),
    dict(id="docs-misc", tier="examples", minutes=None, cmd=None,
         outputs=["docs/images/*.png", "docs/images/*.jpg", "docs/images/*.svg", "docs/images/multimaterial-*", "docs/images/readme/evaluation.svg",
                  "docs/images/readme/bug-*", "docs/images/loadpath-logo*"], verified=False,
         note="Top-level pictures (casting, multimaterial, moulded, explore, logo, antenna s11): each from its own bench/ or examples/ script; "
              "casting-metal.png is still a plain-box picture; a real cast part (arm link, `loadpath cast part.stl --process sand --alloy a356`, ~2 min) is waiting for a smoothed regeneration of the part, the old draft is too rough for the page."),
]


def tracked_images():
    out = subprocess.check_output(["git", "ls-files", "docs/images"], cwd=ROOT, text=True).split()
    return [p for p in out if p.lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".gif"))]


def owner(path):
    return [j["id"] for j in JOBS if any(fnmatch.fnmatch(path, g) for g in j["outputs"])]


def check():
    imgs = tracked_images()
    unowned = [p for p in imgs if not owner(p)]
    print(f"{len(imgs)} tracked images, {len(imgs) - len(unowned)} owned by a job")
    for p in unowned:
        print("  unowned:", p)
    dead = [(j["id"], g) for j in JOBS for g in j["outputs"] if not any(fnmatch.fnmatch(p, g) for p in imgs)
            and not g.startswith("docs/GALLERY")]
    for jid, g in dead:
        print(f"  job {jid}: pattern matches no tracked image: {g}")
    return 1 if unowned else 0


def listing():
    for j in JOBS:
        mins = f"{j['minutes']} min" if j["minutes"] else "? min"
        print(f"{j['id']:22} {j['tier']:10} {mins:8} {'verified' if j['verified'] else 'UNVERIFIED' if j['cmd'] else 'manual':10} {j['cmd'] or '-'}")
        if j["note"]:
            print(f"{'':22} {j['note']}")


def run(selectors, dry):
    jobs = [j for j in JOBS if j["id"] in selectors or j["tier"] in selectors]
    if not jobs:
        sys.exit(f"no job or tier named {selectors}; try --list")
    for j in jobs:
        if not j["cmd"]:
            print(f"[skip] {j['id']}: made by hand. {j['note']}")
            continue
        print(f"[run] {j['id']}: {j['cmd']}", flush=True)
        if not dry:
            subprocess.run(j["cmd"], shell=True, cwd=ROOT, check=True)
    return jobs


def compare(jobs, out):
    """One sheet per changed image: HEAD on the left, now on the right."""
    import io

    from PIL import Image

    os.makedirs(out, exist_ok=True)
    changed = [p for p in subprocess.check_output(["git", "status", "--porcelain", "docs/images"], cwd=ROOT, text=True).splitlines()]
    n = 0
    for line in changed:
        path = line[3:].strip()
        if not path.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        try:
            old = Image.open(io.BytesIO(subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT, stderr=subprocess.DEVNULL))).convert("RGB")
        except subprocess.CalledProcessError:
            old = None
        new = Image.open(os.path.join(ROOT, path)).convert("RGB")
        h = 900
        sc = lambda im: im.resize((round(im.width * h / im.height), h)) if im else Image.new("RGB", (10, h), "white")
        a, b = sc(old), sc(new)
        sheet = Image.new("RGB", (a.width + b.width + 20, h), "white")
        sheet.paste(a, (0, 0))
        sheet.paste(b, (a.width + 20, 0))
        sheet.save(os.path.join(out, path.replace("/", "__").rsplit(".", 1)[0] + ".png"))
        n += 1
    print(f"{n} before/after sheets in {out}: look at each before committing")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", nargs="+", metavar="ID_OR_TIER")
    ap.add_argument("--dry", action="store_true", help="with --run: print the commands only")
    ap.add_argument("--compare", action="store_true", help="after --run (or alone): before/after sheets of changed images")
    ap.add_argument("--out", default="refresh-out")
    a = ap.parse_args(argv)
    if a.check:
        sys.exit(check())
    if a.list:
        listing()
    jobs = run(a.run, a.dry) if a.run else []
    if a.compare:
        compare(jobs, os.path.join(a.out, "compare"))
    if not (a.list or a.run or a.compare):
        ap.print_help()


if __name__ == "__main__":
    main()
