"""Does `loadpath import` (cadimport) draft a sound study from each pinned source?

    python -m loadpath.evals.truth.importcheck [source-id ...] [--out DIR]

One row per source, and one per part of a source that is an assembly: interfaces found, whether every
preserved/keep-out mesh the draft wrote reads back as a closed solid (the study's own reader, then the boolean
kernel), how far the mesh's volume is from the B-rep's exact one as a mean offset of its surface, seconds (an
assembly's file is read once: its own row has the reading time). A source with no bores or bolt faces imports with no
interfaces, which is a pass for this check ("0 interfaces"). Needs the sources fetched (`truth.fetch`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

from . import fetch


def _offset(part):
    """mm: |mesh volume - volume integrated on the exact surfaces| over the area, a part of one solid."""
    if part.brep is None or part.bodies != 1:
        return None
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(part.brep, g, 1e-4)
    return round(abs(part.mesh.volume - abs(g.Mass())) / part.mesh.area, 4)


def _row(sid):
    return {"id": sid, "interfaces": None, "closed": None, "open": [], "bodies": None, "pieces": None,
            "offset": None, "seconds": None, "error": None, "warning": None}


def check_part(path, sid, d, part=None):
    from ... import cadimport
    from ...shapes import shape_from_spec
    from ...stepparts import AssemblyError

    t0 = time.time()
    row = _row(sid)
    try:
        read = cadimport.load_part(path, part=part) if str(path).lower().endswith((".step", ".stp")) \
            else cadimport.load_part(path)
        feats = cadimport.detect_features(read)
        study = cadimport.draft_study(read, feats, d, name="part")
        row["seconds"] = round(time.time() - t0, 1)
        row.update(interfaces=len(feats["interfaces"]), bodies=read.bodies, pieces=read.pieces,
                   offset=_offset(read), warning=read.healed.get("warning"))
        paths = []

        def walk(x):
            if isinstance(x, dict):
                if x.get("type") == "mesh" and x.get("path"):
                    paths.append(x["path"])
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        walk(study)
        for p in sorted(set(paths)):
            try:
                shape_from_spec({"type": "mesh", "path": p}, d).to_manifold()
            except ValueError:
                row["open"].append(p)
        row["closed"] = not row["open"]
    except AssemblyError:
        raise
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        row["seconds"] = round(time.time() - t0, 1)
    return row


def check_source(src, out):
    from ...stepparts import AssemblyError, parts_in

    d = os.path.join(out, src["id"])
    t0 = time.time()
    try:
        path, _ = fetch.fetch(src)
        t0 = time.time()
        return [check_part(path, src["id"], d)]
    except AssemblyError as e:
        rows = [{**_row(src["id"]), "assembly": len(e.parts), "seconds": round(time.time() - t0, 1)}]
        for i, p in enumerate(parts_in(path)):
            rows.append(check_part(path, f"{src['id']}: {p.name}", os.path.join(d, str(i)), p))
        return rows
    except Exception as e:  # noqa: BLE001
        return [{**_row(src["id"]), "error": f"{type(e).__name__}: {str(e)[:160]}",
                 "seconds": round(time.time() - t0, 1)}]


def table(rows):
    """A line per source: an assembly's sums its parts, and only the parts with something to say get their own."""
    out = ["| source | interfaces | all closed | volume off, mm | s | notes |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("assembly"):
            mine = [q for q in rows if q["id"].startswith(r["id"] + ": ")]
            slow = max(mine, key=lambda q: q["seconds"])
            off = max((q["offset"] for q in mine if q["offset"] is not None), default=None)
            out.append(f"| {r['id']} | {sum(q['interfaces'] or 0 for q in mine)} | {sum(bool(q['closed']) for q in mine)}"
                       f" of {len(mine)} parts | {off} | {r['seconds']} to read and list | each part then up to "
                       f"{slow['seconds']} s ({slow['id'].split(': ', 1)[1]}) |")
            continue
        note = r["error"] or ", ".join(r["open"]) or r["warning"] or ""
        if ": " in r["id"] and not note:
            continue
        if (r["bodies"] or 1) > 1:
            note = f"{r['bodies']} bodies, {r['pieces']} piece(s). {note}".strip()
        ok = "yes" if r["closed"] else ("ERROR" if r["error"] else "NO")
        out.append(f"| {r['id']} | {r['interfaces']} | {ok} | {r['offset']} | {r['seconds']} | {note} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    m = fetch.load_manifest()
    out = a.out or tempfile.mkdtemp(prefix="importcheck-")
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in m["sources"]:
        if (a.ids and s["id"] not in a.ids) or s.get("status") == "pending" or not s.get("url"):
            continue
        for r in check_source(s, out):
            rows.append(r)
            print(r["id"], r["closed"], r["error"] or "", r["seconds"], flush=True)
    md = table(rows)
    print(md)
    json.dump(rows, open(os.path.join(out, "importcheck.json"), "w"), indent=1)
    return sum(1 for r in rows if r["error"] or r["closed"] is False)


if __name__ == "__main__":
    sys.exit(main())
