"""Does `loadpath import` (cadimport) draft a sound study from each pinned source?

    python -m loadpath.evals.truth.importcheck [source-id ...] [--out DIR]

One row per source: interfaces found, whether every preserved/keep-out mesh the draft wrote is a closed mesh
(trimesh, welded, as the solver reads it), seconds. A source with no bores or bolt faces imports with no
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


def check_source(src, out):
    import trimesh

    from ... import cadimport

    t0 = time.time()
    row = {"id": src["id"], "interfaces": None, "closed": None, "open": [], "seconds": None, "error": None}
    try:
        path, _ = fetch.fetch(src)
        d = os.path.join(out, src["id"])
        r = cadimport.import_part(path, d, name=src["id"])
        row["interfaces"] = len(r["features"]["interfaces"])
        study = r["study"]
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
            m = trimesh.load(os.path.join(d, p), force="mesh")
            if not m.is_watertight:
                row["open"].append(p)
        row["closed"] = not row["open"]
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    row["seconds"] = round(time.time() - t0, 1)
    return row


def table(rows):
    out = ["| source | interfaces | keeps closed | s | notes |", "|---|---|---|---|---|"]
    for r in rows:
        ok = "yes" if r["closed"] else ("ERROR" if r["error"] else "NO")
        note = r["error"] or (", ".join(r["open"]) if r["open"] else "")
        out.append(f"| {r['id']} | {r['interfaces']} | {ok} | {r['seconds']} | {note} |")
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
        if s["url"].lower().endswith((".stl", ".glb", ".obj")) and not a.ids:
            pass
        rows.append(check_source(s, out))
        print(rows[-1]["id"], rows[-1]["closed"], rows[-1]["error"] or "", flush=True)
    md = table(rows)
    print(md)
    json.dump(rows, open(os.path.join(out, "importcheck.json"), "w"), indent=1)
    return sum(1 for r in rows if r["error"] or r["closed"] is False)


if __name__ == "__main__":
    sys.exit(main())
