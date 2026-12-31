"""Download the manifest's sources into a cache, verify sha256, never into git.

    python -m loadpath.evals.truth.fetch [source-id ...] [--pin] [--list]

Cache: $LOADPATH_TRUTH_CACHE or ~/.cache/loadpath/truth. A file whose sha256
differs from the manifest is refused (a moved upstream file is a new answer
key: re-pin on purpose with --pin and say so in the commit). Only sources with
a url and no `status: pending` are fetched. raw.githubusercontent.com works
from cloud containers and CI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "manifest.json")


def load_manifest():
    with open(MANIFEST) as f:
        return json.load(f)


def cache_dir():
    d = os.environ.get("LOADPATH_TRUTH_CACHE") or os.path.expanduser("~/.cache/loadpath/truth")
    os.makedirs(d, exist_ok=True)
    return d


def _ext(src):
    u = (src.get("member") or src["url"]).lower()
    for e in (".stp", ".stl", ".glb", ".obj", ".3mf", ".kicad_pcb"):
        if u.endswith(e):
            return e
    return ".step"


def path_of(src):
    return os.path.join(cache_dir(), src["id"] + _ext(src))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _from_archive(src, p):
    """`member` is a path inside the zip at `url`; the manifest sha256 is the member's, not the zip's."""
    import zipfile
    z = os.path.join(cache_dir(), src["id"] + ".zip.part")
    req = urllib.request.Request(src["url"], headers={"User-Agent": "loadpath-truth-fetch"})
    with urllib.request.urlopen(req, timeout=300) as r, open(z, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    try:
        with zipfile.ZipFile(z) as a, a.open(src["member"]) as m, open(p + ".part", "wb") as f:
            f.write(m.read())
        os.replace(p + ".part", p)
    finally:
        os.remove(z)


def fetch(src, pin=False):
    """Path of the verified file, downloading it if it is not cached."""
    p = path_of(src)
    if not os.path.exists(p) and src.get("member"):
        _from_archive(src, p)
    if not os.path.exists(p):
        req = urllib.request.Request(src["url"], headers={"User-Agent": "loadpath-truth-fetch"})
        with urllib.request.urlopen(req, timeout=300) as r, open(p + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(p + ".part", p)
    got = sha256(p)
    if pin:
        return p, got
    if src.get("sha256") and got != src["sha256"]:
        os.remove(p)
        raise ValueError(f"{src['id']}: sha256 {got} is not the manifest's {src['sha256']}; "
                         f"upstream changed (re-pin with --pin on purpose)")
    return p, got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--pin", action="store_true", help="print sha256 and size instead of verifying")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    m = load_manifest()
    if a.list:
        for s in m["sources"]:
            have = os.path.exists(path_of(s)) if s.get("url") and s.get("status") != "pending" else False
            print(f"{s['id']:26s} {s['licence']:16s} {s.get('status', 'ready'):8s} {'cached' if have else '-'}")
        return 0
    bad = 0
    for s in m["sources"]:
        if a.ids and s["id"] not in a.ids or s.get("status") == "pending":
            continue
        try:
            p, h = fetch(s, pin=a.pin)
            print(f"{s['id']}: {p} {os.path.getsize(p)} bytes sha256 {h}")
        except Exception as e:
            bad += 1
            print(f"{s['id']}: FAILED {e}", file=sys.stderr)
    return bad


if __name__ == "__main__":
    sys.exit(main())
