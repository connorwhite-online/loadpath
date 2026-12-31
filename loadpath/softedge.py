"""
Soft edges that fail cleanly: `soften` rolls a constant or variable radius
along chosen edges (chains follow tangent continuity, so one seed edge softens
its whole chain, including edges left by booleans).

OpenCascade's fillet either rounds everything asked or nothing, throws on
some inputs and can crash the process (a bake-off script lost three runs
that way, and a hand-rolled version rounded only 26 of 149 edges). Here:

- every attempt runs in a worker process (`python -m loadpath.softedge`, so
  the caller's script is never re-imported; shape handed over as a BREP file) under a time limit; a crash or timeout kills the worker, marks
  that attempt failed and starts a fresh one, so the calling script lives;
- all wanted edges are tried together first; on failure the set is split in
  halves and tried again, so k bad edges cost about k log n attempts instead
  of n, and every good edge still gets its blend;
- an attempt counts only if the result is valid, has the same number of
  solids, its mesh volume moved by less than a fillet can explain (<= 5 % of
  the part, `max_volume_change`), and a later boolean still works on it (the
  probe slice from `booleans`);
- the report names what was skipped and why, with a point on each edge.

    body, rep = soften(body, "all", 3.0)                       # every sharp edge
    body, rep = soften(body, lambda e: on_hood(e), (2.0, 5.0)) # variable radius
    rep["skipped"]   # [{"edge": 17, "at": [x, y, z], "why": "crashed"}, ...]

`edges` is "all" (creases over 5 degrees only: smooth joins are left), a
callable on a TopoDS_Edge, or a list of TopoDS_Edge or `edge_list(shape)`
indices. `radius` is mm, or (start, end) for a linear change along each edge.

Assumption: the blend is OpenCascade's rolling ball (BRepFilletAPI_MakeFillet,
G1 to its faces), not a curvature-continuous blend; use `vertexblend.round_edges`
on a solid for G2 along edges and over corners, or `surfacing.fillet` between two fitted faces. Checked on boxes with chains, a cylinder
union with sharp and tangent edges, and a forced worker crash
(tests/test_softedge.py).
"""
from __future__ import annotations

import os
import secrets
import subprocess
import sys
import tempfile
from multiprocessing.connection import Client, Listener

import numpy as np

from . import booleans as _bool

MAX_VOLUME_CHANGE = 0.05
SHARP_DEGREES = 5.0
TIMEOUT = 120.0                      # seconds for one attempt


def _edge_map(shape):
    from OCP.OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as Map
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    m = Map()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, m)
    return m


def _cast(kind, s):
    """TopoDS.Edge / Face under either binding spelling (`Edge_s` or `Edge`)."""
    from OCP.TopoDS import TopoDS
    return getattr(TopoDS, kind + "_s", None) and getattr(TopoDS, kind + "_s")(s) or getattr(TopoDS, kind)(s)


def edge_list(shape):
    """The edges of `shape` in index order (the numbers `soften` reports)."""
    m = _edge_map(shape)
    return [_cast("Edge", m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def _sharp(shape, edge, degrees=SHARP_DEGREES):
    """True if the two faces at `edge` meet at more than `degrees` (surface
    normals at the edge midpoint; the recorded continuity is C0 on most STEP
    edges, so it cannot tell a crease from a smooth join)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as DM
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    m = DM()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    if not m.Contains(edge):
        return True
    fs = list(m.FindFromKey(edge))
    if len(fs) != 2:
        return False                                  # a free edge or a seam: nothing to round
    normals = []
    for f in fs:
        face = _cast("Face", f)
        pc = BRepAdaptor_Curve2d(edge, face)
        uv = pc.Value(0.5 * (pc.FirstParameter() + pc.LastParameter()))
        p, v = gp_Pnt(), gp_Vec()
        BRepGProp_Face(face).Normal(uv.X(), uv.Y(), p, v)
        normals.append(np.array([v.X(), v.Y(), v.Z()]))
    n0, n1 = normals
    c = float(n0 @ n1 / max(np.linalg.norm(n0) * np.linalg.norm(n1), 1e-300))
    return np.degrees(np.arccos(np.clip(c, -1, 1))) > degrees


def _attempt(shape, seeds, radius, v0, n_solids):
    """(result or None, why) for one fillet of `seeds` (edge list) on `shape`."""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    mk = BRepFilletAPI_MakeFillet(shape)
    for k, e in enumerate(seeds):
        r = radius[k] if isinstance(radius, dict) else radius
        if isinstance(r, (tuple, list)):
            mk.Add(float(r[0]), float(r[1]), e)
        else:
            mk.Add(float(r), e)
    mk.Build()
    if not mk.IsDone():
        return None, "OpenCascade could not build the blend"
    res = mk.Shape()
    if not _bool.is_valid(res):
        return None, "invalid result"
    if len(_bool.solids(res)) != n_solids:
        return None, "solid count changed"
    v = _bool.volume(res)
    if abs(v - v0) > MAX_VOLUME_CHANGE * abs(v0):
        return None, f"volume moved {abs(v - v0) / abs(v0):.1%}"
    if not _bool._probe(res, v):
        return None, "a later boolean fails on it"
    return res, "ok"


def _worker(address, key, path):
    conn = Client(address, authkey=key)
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    shape = TopoDS_Shape()
    BRepTools.Read_s(shape, path, BRep_Builder())
    edges = edge_list(shape)
    v0, n = _bool.volume(shape), len(_bool.solids(shape))
    while True:
        job = conn.recv()
        if job is None:
            return
        idx, radius, out = job
        if out == "crash":                                # test hook: die like OpenCascade does
            os._exit(139)
        if isinstance(radius, dict):
            radius = {k: radius[i] for k, i in enumerate(idx)}
        try:
            res, why = _attempt(shape, [edges[i] for i in idx], radius, v0, n)
            if res is not None and out:
                BRepTools.Write_s(res, out)
            conn.send((res is not None, why))
        except Exception as e:
            conn.send((False, f"{type(e).__name__}: {e}"))


class _Guard:
    """A worker process holding the shape; restarted after a crash or timeout."""

    def __init__(self, path, timeout):
        self.path, self.timeout, self.proc, self.conn, self.crashes = path, timeout, None, None, 0
        self._start()

    def _start(self):
        key = secrets.token_bytes(16)
        with Listener(authkey=key) as lis:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "loadpath.softedge", repr(lis.address), key.hex(), self.path],
                stdout=subprocess.DEVNULL)
            self.conn = lis.accept()

    def run(self, idx, radius, out=None, _hook=None):
        why = "crashed"
        try:
            self.conn.send((list(idx), radius, _hook or out))
            if self.conn.poll(self.timeout):
                return self.conn.recv()
            why = "timed out"
        except (EOFError, OSError):
            pass
        self.proc.kill()                       # a dead, hung or confused worker is replaced
        self.proc.wait()
        self.crashes += 1
        self._start()
        return False, why

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def soften(shape, edges="all", radius=1.0, *, timeout=TIMEOUT, _crash_on=None):
    """Round `edges` of `shape` by `radius` mm (or (start, end), or a dict of
    either by `edge_list` index, all laid at once so that corners of unlike radii close). Returns
    (shape, report); the shape is the input again if nothing could be done."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    shape = _bool._shape(shape)
    tmp = tempfile.mkdtemp(prefix="loadpath-soft-")
    src, dst = os.path.join(tmp, "in.brep"), os.path.join(tmp, "out.brep")
    BRepTools.Write_s(shape, src)
    work = TopoDS_Shape()                         # index against the copy the worker reads
    BRepTools.Read_s(work, src, BRep_Builder())
    all_edges = edge_list(work)
    if isinstance(edges, str) and edges == "all":
        want = [i for i, e in enumerate(all_edges) if _sharp(work, e)]
    elif callable(edges):
        want = [i for i, e in enumerate(all_edges) if edges(e)]
    else:
        want = []
        for e in edges:
            if isinstance(e, (int, np.integer)):
                want.append(int(e))
            else:
                hit = [i for i, c in enumerate(all_edges) if c.IsSame(e)]
                if not hit:                       # shape copy lost identity: nearest midpoint
                    hit = [_nearest(all_edges, e)]
                want.append(hit[0])
    want = sorted(set(want))

    guard = _Guard(src, timeout)
    accepted, skipped = [], []

    def add(chunk):
        if not chunk:
            return
        ok, why = guard.run(accepted + chunk, radius, _hook="crash" if _crash_on in chunk else None)
        if ok:
            accepted.extend(chunk)
        elif len(chunk) == 1:
            skipped.append({"edge": chunk[0], "at": _mid(all_edges[chunk[0]]), "why": why})
        else:
            h = len(chunk) // 2
            add(chunk[:h])
            add(chunk[h:])

    try:
        add(want)
        result = shape
        if accepted:
            ok, why = guard.run(accepted, radius, out=dst)
            if ok:
                result = TopoDS_Shape()
                BRepTools.Read_s(result, dst, BRep_Builder())
            else:                                  # cannot happen unless the worker died: nothing applied
                skipped.extend({"edge": i, "at": _mid(all_edges[i]), "why": why} for i in accepted)
                accepted = []
    finally:
        crashes = guard.crashes
        guard.close()
    rep = {"ok": not skipped and bool(accepted), "requested": len(want), "softened": len(accepted),
           "skipped": sorted(skipped, key=lambda s: s["edge"]), "crashes": crashes}
    if skipped:
        rep["failed"] = f"{len(skipped)} of {len(want)} edges skipped"
    return result, rep


def _mid(edge):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(edge)
    p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
    return [round(p.X(), 3), round(p.Y(), 3), round(p.Z(), 3)]


def _nearest(cands, e):
    m = np.array(_mid(e))
    return int(np.argmin([np.linalg.norm(np.array(_mid(c)) - m) for c in cands]))


if __name__ == "__main__":
    import ast
    _worker(ast.literal_eval(sys.argv[1]), bytes.fromhex(sys.argv[2]), sys.argv[3])
