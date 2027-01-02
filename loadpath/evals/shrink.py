"""
How small a form a brief's parts still fit, and what placement does near it.

A product drawn with room to spare is laid out on the first try, so nothing
placement does after that (the parts put in again, moved up for each other,
turned to the form) is ever run under a real brief's rules: sockets on their
ports, ways in, `against`, press points. This makes the form smaller a step at
a time until no layout is left, and reads every rule off the solids each time.

    python -m loadpath.evals.shrink brief.json [more.json ...] [--axes xyz] [--step 4] [--least 0.5] [--json out.json]

**How the form gets smaller.** Never scaled: a scaled form has other radii,
and its ports are other ports. A length is taken out across one axis and the
two ends, each as drawn, are put together again (`take_out`, the way back from
formgrowth.stretch). The length may not touch an opening, a part placed as
drawn, the designer's fixed geometry or a press point: they keep their size
and move with their end. It is taken where the outlines at its two cuts agree
best. Where they differ by more than the accuracy of the brief's own process
(interiorfits.wall_accuracy; `FLUSH` where none is published) the ends make no
wall, and the form cannot be made smaller along that axis; the answer says
which it was, an opening or the wall's curve. `ledge` is the most the two
outlines are apart at a join (mm), `crease` the angle there (degrees).

**What is read.** `kept` measures a layout again, apart from placement's own
report: each part's least distance to every other solid and to the skin the
study would print, how far its socket stands off its opening's middle and
back from its mouth, how much further it could go the way `against` asks,
whether it is on its press line, and the way in (all but a split product's,
whose ways in come after the split). A form fits when every part is in
and no rule is broken. A rule counts as broken against what was asked, or
against the drawn form's own reading where that already falls short.
Cells keep the room to swell the layout says they have; a layout that gave
some of it up says so (`swellLess`). `found` is the step of placement that had
the last part in. Loads are not moved, so a smaller brief is for layout only.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

__all__ = ["take_out", "best_length", "Form", "kept", "shrink"]

FLUSH = 0.05            # mm: what placement lets a part come to its own opening's wall, the least gap it knows
_READ = 0.02            # mm: what a distance off the solids may read under what was asked (placement settles to that)


def _outline(mesh, axis: int, at: float, step: float = 0.1):
    """The mesh's outline cut across `axis`: (points no more than `step` apart, the wall's angle to the axis at each in
    degrees, the two ends of the segment each is on), in the other two axes."""
    T = np.asarray(mesh.triangles, float)
    z = T[:, :, axis]
    i = np.flatnonzero((z.min(axis=1) < at) & (z.max(axis=1) > at))
    t, zt = T[i], z[i]
    ends = np.full((len(i), 3, 3), np.nan)
    for j in range(3):
        k = (j + 1) % 3
        on = (zt[:, j] > at) != (zt[:, k] > at)
        w = (at - zt[on, j]) / (zt[on, k] - zt[on, j])
        ends[on, j] = t[on, j] + w[:, None] * (t[on, k] - t[on, j])
    seg = ends[~np.isnan(ends[:, :, 0])].reshape(-1, 2, 3)[:, :, [k for k in range(3) if k != axis]]
    n = np.maximum(np.ceil(np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) / step).astype(int), 1)
    which = np.repeat(np.arange(len(seg)), n + 1)
    f = np.concatenate([np.linspace(0.0, 1.0, k + 1) for k in n]) if len(n) else np.zeros(0)
    lean = np.degrees(np.arcsin(np.clip(np.asarray(mesh.face_normals)[i, axis], -1.0, 1.0)))
    return seg[which, 0] + f[:, None] * (seg[which, 1] - seg[which, 0]), lean[which], seg[which, 0], seg[which, 1]


def _join(a, b) -> tuple[float, float]:
    """(ledge mm, crease degrees) of two outlines put on each other."""
    from scipy.spatial import cKDTree
    ledge, crease = 0.0, 0.0
    for p, q in ((a, b), (b, a)):
        j = cKDTree(q[0]).query(p[0], k=min(8, len(q[0])))[1].reshape(len(p[0]), -1)
        A, u = q[2][j], q[3][j] - q[2][j]
        f = np.clip(((p[0][:, None] - A) * u).sum(-1) / np.maximum((u * u).sum(-1), 1e-18), 0.0, 1.0)
        d = np.linalg.norm(p[0][:, None] - A - f[..., None] * u, axis=-1)
        # at a corner two walls are as near: the one that leans alike
        lean = np.where(d <= d.min(axis=1)[:, None] + 1e-3, np.abs(p[1][:, None] - q[1][j]), np.inf).min(axis=1)
        ledge, crease = max(ledge, float(d.min(axis=1).max())), max(crease, float(np.percentile(lean, 99)))
    return ledge, crease


def best_length(mesh, axis: int, length: float, keep_off=(), flush: float = FLUSH) -> dict:
    """Where to take `length` mm out across `axis`: {from, to, ledge, crease}, or {why} it cannot be. keep_off: (name,
    low corner, high corner) of what may not be touched."""
    from ..formgrowth import _clear_of
    V = np.asarray(mesh.vertices, float)
    lv = np.unique(np.round(V[:, axis], 6))
    lo, hi = lv[0], lv[-1]
    spans = [(float(a[axis]), float(b[axis])) for _, a, b in keep_off]
    ends = np.array([x for a, b in spans for x in (a - length, b)] + [0.5 * (lo + hi - length)], float)
    C = np.unique(np.concatenate([np.linspace(lo, hi - length, 60)[1:-1], ends]))
    C = C[(C > lo) & (C + length < hi)]
    C = [c for c in C if not any(a < c + length - 1e-9 and b > c + 1e-9 for a, b in spans)]
    if not C:
        return {"why": f"no {length:g} mm clear of " + ", ".join(sorted(n for n, _, _ in keep_off))}
    cut = {}

    def at(c):
        c = _clear_of(lv, c)
        if c not in cut:
            cut[c] = _outline(mesh, axis, c)
        return cut[c]
    rows = [(*_join(at(c), at(c + length)), abs(c + 0.5 * length - 0.5 * (lo + hi)), float(c)) for c in C]
    r = min(rows, key=lambda r: (max(round(r[0], 2), FLUSH), round(r[1]), r[2]))
    if r[0] > flush:
        return {"why": f"the wall curves: its outlines {length:g} mm apart differ by {r[0]:.2f} mm at best", "ledge": round(r[0], 3)}
    return {"from": r[3], "to": r[3] + length, "ledge": round(r[0], 3), "crease": round(r[1], 1)}


def take_out(mesh, axis: int, at: float, to: float):
    """The closed mesh with what lies from `at` to `to` along `axis` taken out and the far end moved up to the near one."""
    from ..shapes import manifold_from_trimesh, trimesh_from_manifold
    d = np.zeros(3)
    d[axis] = 1.0
    m = manifold_from_trimesh(mesh)
    # a micron into each other: ends that only touch are two bodies
    out = m.trim_by_plane(tuple(-d), -at) + m.trim_by_plane(tuple(d), to).translate(tuple(-(to - at + 1e-3) * d))
    return trimesh_from_manifold(out)


class Form:
    """A brief with the solids it names in hand, and its form made smaller a length at a time."""

    def __init__(self, brief: dict, base_dir: str | None):
        from ..formgrowth import _mesh
        from ..handoff import _fine_mesh_shape, _shape_spec
        from ..interiorfits import wall_accuracy
        from ..placement import _root
        from ..shapes import shape_from_spec

        def solid(spec):
            return shape_from_spec(_shape_spec(spec, base_dir))
        self.brief = {k: v for k, v in brief.items() if k != "loads"}
        self.mesh = _mesh(_fine_mesh_shape(_shape_spec(brief["exterior"], base_dir, one=True), None))
        self.things = {(kind, i): solid(x["shape"] if isinstance(x, dict) and "shape" in x else x)
                       for kind in ("openings", "fixed", "keepOut") for i, x in enumerate(brief.get(kind) or [])}
        self.parts = [{**c, **({"shape": _shape_spec(c["shape"], base_dir)} if c.get("shape") is not None else {})}
                      for c in brief["components"]]
        self.root = {c["id"]: _root(c["id"], {x["id"]: x for x in self.parts}) for c in self.parts}
        self.flush = wall_accuracy(brief.get("material"), brief.get("process"))[0] or FLUSH
        self.taken, self.ledge, self.crease = {}, 0.0, 0.0

    def _named(self, key):
        x = self.brief[key[0]][key[1]]
        return (x.get("id") if isinstance(x, dict) else None) or f"{key[0]}-{key[1]}"

    def smaller(self, axis: int, length: float):
        """This form with `length` less along `axis`, or a dict that says why not."""
        import copy

        from ..formgrowth import Grown, _mesh
        from ..placement import component_mesh
        from ..shapes import MeshShape
        given = {}
        for c in self.parts:
            if next(x for x in self.parts if x["id"] == self.root[c["id"]]).get("place") == "given":
                given.setdefault(self.root[c["id"]], []).append(component_mesh(c).bounds)
        off = [(self._named(k), *sh.bounds()) for k, sh in self.things.items()]
        off += [(k, np.min([b[0] for b in v], axis=0), np.max([b[1] for b in v], axis=0)) for k, v in given.items()]
        off += [(f"{c['id']}'s press point", *[np.asarray(c["under"]["at"], float)] * 2) for c in self.parts if c.get("under")]
        r = best_length(self.mesh, axis, length, off, self.flush)
        if "why" in r:
            return r
        out = copy.copy(self)
        out.mesh = take_out(self.mesh, axis, r["from"], r["to"])
        g = Grown({axis: r["from"]}, -length)
        out.things = {k: g.shape(sh) for k, sh in self.things.items()}
        out.parts = g.components(self.parts)
        for c, was in zip(out.parts, self.parts, strict=True):
            if isinstance(c.get("shape"), MeshShape) and isinstance(was.get("shape"), dict) and "size" in was:
                c.pop("size", None)
        out.taken = {**self.taken, "xyz"[axis]: self.taken.get("xyz"[axis], 0.0) + length}
        out.ledge, out.crease = max(self.ledge, r["ledge"]), max(self.crease, r["crease"])
        assert out.mesh.is_watertight and _mesh(MeshShape(out.mesh)) is not None
        return out

    def write(self, folder: str, **more) -> dict:
        """The brief of this form, its solids beside it."""
        from ..shapes import Shape
        os.makedirs(folder, exist_ok=True)

        def solid(sh, name):
            from ..formgrowth import _mesh
            path = os.path.abspath(os.path.join(folder, f"{name}.obj"))
            (sh if not isinstance(sh, Shape) else _mesh(sh)).export(path, digits=12)     # an STL rounds a join open
            return {"type": "mesh", "path": path}
        b = {**self.brief, **more, "exterior": solid(self.mesh, "exterior")}
        for (kind, i), sh in self.things.items():
            x = b[kind][i]
            b[kind] = [*b[kind][:i], {**(x if isinstance(x, dict) and "shape" in x else {}), "shape": solid(sh, f"{kind}-{i}")},
                       *b[kind][i + 1:]]
        b["components"] = [{**c, "shape": solid(c["shape"], c["id"])} if isinstance(c.get("shape"), Shape) else c for c in self.parts]
        with open(os.path.join(folder, "brief.json"), "w") as fh:
            json.dump(b, fh, indent=1)
        return b


def kept(r: dict) -> dict:
    """Every rule of a layout (`enclosure(..., layout_only=True)`), read off the solids: {part: {...}}; see the docstring."""
    from ..interiorlayout import travel
    from ..placement import _OPENING_FIT, _axis_vec, _body, _dense, _face_point, _faces_exact
    lay, comps = r["placement"]["best"], {c["id"]: c for c in r["components"]}
    ext, skin = r["exterior"], r["skin"]
    deep = max(float(v["clearance"]["need"]) for v in lay["components"].values() if v.get("clearance")) + 0.5
    _faces_exact(ext, skin + deep)
    solids = {i: _body(m) for i, m in lay["meshes"].items()}
    for s in solids.values():
        _faces_exact(s, deep)
    pts = {i: np.vstack([_dense(m, 0.4, 20000), m.vertices]) for i, m in lay["meshes"].items()}
    ops = {o["id"]: o for o in r["openings"]}

    def wall(p):
        # off the skin the study prints: its own distance, or the exterior's less the skin, a floor under it that no grid blurs
        return np.maximum(r["skinShape"].sdf(p), -(ext.sdf(p) + skin))
    out = {}
    for g in sorted({v["group"] for v in lay["components"].values() if v["auto"]}):
        mem = [i for i, v in lay["components"].items() if v["group"] == g]
        rec, others = lay["components"][g], [i for i in solids if i not in mem]
        need = float(rec["clearance"]["need"])
        row = out[g] = {"need": need}
        gaps = {(i, j): min(float(solids[j].exact_sdf(pts[i][k])[0]) if len(k) else np.inf
                            for k in [np.argsort(solids[j].sdf(pts[i]))[:1]]) for i in mem for j in others}
        gaps |= {(j, i): float(solids[i].sdf(pts[j]).min()) for i in mem for j in others}
        if gaps:
            k = min(gaps, key=gaps.get)
            row["toParts"], row["nearest"] = round(gaps[k], 3), next(x for x in k if x not in mem)
        # inside its own opening a part keeps placement's fit there, not its clearance; the bead it is said to take is gone
        own = [c["alignTo"]["opening"] for i in mem for c in [comps[i]] if c.get("alignTo")]
        out_by = own + [o for i in mem for o in comps[i].get("through") or []]
        room = []
        for i in mem:
            p = pts[i]
            w = wall(p)
            for o in out_by:
                near = ops[o]["region"].sdf(p) <= 0
                w[near] += need - _OPENING_FIT
            bead = lay["components"][i].get("intoRim")
            if bead:
                a, b = np.asarray(bead["box"])
                w[np.all((p >= a - 0.5) & (p <= b + 0.5), axis=1)] = np.inf
            room.append(float(w.min()))
        row["toSkin"] = round(min(room), 3)
        if any(lay["components"][i].get("intoRim") for i in mem):
            row["intoRim"] = max(lay["components"][i]["intoRim"]["mm"] for i in mem if lay["components"][i].get("intoRim"))
        R, T = np.asarray(rec["matrix"])[:3, :3], np.asarray(rec["matrix"])[:3, 3]
        row["rigid"] = bool(np.abs(R @ R.T - np.eye(3)).max() < 1e-6 and np.linalg.det(R) > 0)
        if rec.get("growthAsked"):
            row["swellLess"] = round(rec["growthAsked"] - rec.get("growth", 0.0), 3)
        lined = any(comps[i].get(k) for i in mem for k in ("alignTo", "under"))
        for i in mem:
            c, v = comps[i], lay["components"][i]
            if c.get("alignTo"):
                row["socket"] = {"opening": c["alignTo"]["opening"], "recess": v["recess"], "asked": v["recessAsked"],
                                 "off": max(map(abs, v["port"]["offset"].values())), "gapEachSide": v["port"]["gapEachSide"]}
            if c.get("under"):
                d = _axis_vec(c["under"].get("direction", "-z"))
                f = _face_point(np.asarray(lay["meshes"][i].vertices), -d) - np.asarray(c["under"]["at"], float)
                row["offPress"] = round(float(np.linalg.norm(f - (f @ d) * d)), 3)
            if c.get("against") is not None and not lined:          # its line outranks it
                P = np.vstack([pts[j] for j in mem])
                row["furtherAgainst"] = round(float(travel(P, lambda q, o=others: np.minimum.reduce(
                    [wall(q), *(solids[j].sdf(q) for j in o)]), _axis_vec(c["against"]), need - _READ, 50.0)[0]), 3)
    return out


def broken(now: dict, drawn: dict) -> list:
    """The rules a layout breaks, each said in a line; what the drawn form's own layout falls short of is not held against it."""
    out = []
    for g, v in now.items():
        was = drawn.get(g, {})
        for k, what in (("toParts", f"{v.get('nearest')}"), ("toSkin", "the skin")):
            if v.get(k, np.inf) < min(v["need"], was.get(k, np.inf)) - _READ:
                out.append(f"{g}: {v[k]:.3f} mm to {what}, {v['need']:g} asked")
        if v.get("socket"):
            a, b = v["socket"], was.get("socket", {})
            if a["off"] > b.get("off", 0.0) + _READ:
                out.append(f"{g}: its socket {a['off']:.3f} mm off the middle of {a['opening']}")
            if round(a["recess"] - max(a["asked"], b.get("recess", 0.0)), 2) > _READ:      # both are said to 0.01 mm
                out.append(f"{g}: its socket {a['recess']:.2f} mm behind {a['opening']}, {b.get('recess', a['asked']):.2f} in the drawn form")
        if v.get("offPress", 0.0) > was.get("offPress", 0.0) + _READ:
            out.append(f"{g}: {v['offPress']:.3f} mm off its press line")
        if v.get("furtherAgainst", 0.0) > was.get("furtherAgainst", 0.0) + 0.1:
            out.append(f"{g}: could go {v['furtherAgainst']:.2f} mm further the way it is asked")
        if not v["rigid"]:
            out.append(f"{g}: its outline changed")
        if v.get("noWayIn"):
            out.append(f"{g}: no way in")
    return out


def no_form(t: dict) -> str:
    return "no place for " + ", ".join(t["blocked"]) if t["blocked"] else f"every part in ({t['found']}), and a rule broken"


def _lay_out(form: Form, folder: str, grow: bool = False) -> dict:
    """One form laid out as `enclosure` does it: {fits, found, seconds, blocked, rules, growth?}."""
    from ..enclosure import enclosure
    brief = form.write(folder, placement={**(form.brief.get("placement") or {}), "growth": grow})
    t = time.time()
    try:
        r = enclosure(brief, folder, folder, layout_only=True)
    except ValueError as e:
        if not form.taken:
            raise
        # said before a part is put in: no cavity left that the parts can reach
        return {"seconds": round(time.time() - t, 1), "found": None, "blocked": {"form": str(e)}, "fits": False}
    pr = r["placement"]
    row = {"seconds": round(time.time() - t, 1), "found": pr["found"] + (", seats by root sum square" if r["seats"] == "rss" else ""),
           "blocked": {k: v["reason"] for k, v in pr["blocked"].items()}, "fits": pr["best"] is not None and not pr["blocked"]}
    if grow:
        row["growth"] = {k: v["growth"] for k, v in r["growth"].get("ways", {}).items()}
        row["say"] = r["growth"].get("say")
    if row["fits"]:
        row["rules"] = kept(r)
        if not form.brief.get("split"):
            for i, way in r["waysIn"](pr["best"]).items():
                if i in row["rules"] and way.get("insertFrom") is None:
                    row["rules"][i]["noWayIn"] = True
        row["layout"] = {k: v["matrix"] for k, v in pr["best"]["components"].items() if v["auto"]}
    return row


def shrink(brief: dict, base_dir: str | None, folder: str, axes: str = "xyz", step: float = 4.0, least: float = 0.5,
           growth: bool = False, say=print) -> dict:
    """Along each axis alone from the drawn form, then along all of them one after another, lengths taken out from `step` mm,
    twice as much each time, then halved down to `least`, while every part has a place. Returns {drawn, axes: {axis: {taken, volume, why, tries}}, smallest}."""
    form = Form(brief, base_dir)
    start = _lay_out(form, os.path.join(folder, "drawn"))
    size, vol = np.ptp(np.asarray(form.mesh.bounds), axis=0), float(abs(form.mesh.volume))
    out = {"name": brief.get("name"), "size": np.round(size, 2).tolist(), "volume": round(vol, 1), "drawn": start, "axes": {}}
    say(f"{out['name']}: {np.round(size, 1)} mm, {vol / 1000:.1f} cm3; as drawn: {start['found']}, {start['seconds']} s"
        + (f"; no place for {', '.join(start['blocked'])}" if start["blocked"] else ""))
    if not start["fits"]:
        return out
    seen = {}

    def down(form, axis, tag, most=None):
        """The form as small as it goes along one axis from here. most: what came out along it alone, tried whole first."""
        row, by, best, more = {"tries": []}, float(most or step), form, most is None
        while by >= least - 1e-9 and (most is None or best.taken.get(axis, 0.0) < most - 1e-9):
            f = best.smaller("xyz".index(axis), by)
            if isinstance(f, dict):
                row["why"] = f["why"]
                by, more = by * 0.5, False
                continue
            key = tuple(round(f.taken.get(a, 0.0), 6) for a in "xyz")
            if key in seen and not seen[key]["fits"]:
                by, more = by * 0.5, False
                continue
            if key not in seen:
                seen[key] = _lay_out(f, os.path.join(folder, tag + "-" + "-".join(f"{k}{v:g}" for k, v in f.taken.items())))
                seen[key]["broken"] = broken(seen[key].get("rules", {}), start["rules"])
                seen[key]["fits"] &= not seen[key]["broken"]
            t = {"taken": f.taken, "ledge": f.ledge, "crease": f.crease, "volume": round(float(abs(f.mesh.volume)), 1), **seen[key]}
            row["tries"].append(t)
            say(f"  {tag}: {', '.join(f'{k} -{v:g}' for k, v in f.taken.items())} (ledge {f.ledge:.2f} mm, crease {f.crease:.0f} deg): "
                + (f"fits, {t['found']}" if t["fits"] else no_form(t)) + f", {t['seconds']} s"
                + "".join(f"\n      BROKEN {x}" for x in t["broken"]))
            if t["fits"]:
                best, by = f, by * 2.0 if more else by
            else:
                row["why"] = no_form(t)
                row["refused"] = f
                by, more = by * 0.5, False
        return best, row
    best = {}
    for a in axes:
        best[a], row = down(form, a, a)
        no = row.pop("refused", None)
        row |= {"taken": best[a].taken.get(a, 0.0), "volume": round(float(abs(best[a].mesh.volume)), 1)}
        if no is not None and growth:
            # what placement says is missing, against what the steps found
            g = _lay_out(no, os.path.join(folder, f"{a}-refused"), True)
            row["refused"] = {"taken": no.taken[a], "short": round(no.taken[a] - row["taken"], 3), "growth": g.get("growth"),
                              "say": g.get("say"), "seconds": g["seconds"]}
            say(f"  {a}: refused at -{no.taken[a]:g}, {row['refused']['short']:g} mm past the smallest that fits; placement says: {g.get('say')}")
        else:
            say(f"  {a}: stops at -{row['taken']:g}: {row.get('why')}")
        out["axes"][a] = row
    # all of them: from the axis that saved most, the others after it
    order = sorted((a for a in axes if best[a] is not form), key=lambda a: out["axes"][a]["volume"])
    f = best[order[0]] if order else form
    for a in order[1:]:
        f, row = down(f, a, "all", out["axes"][a]["taken"])
        row.pop("refused", None)
        out["axes"]["".join(order)] = row
    out["smallest"] = {"taken": f.taken, "size": np.round(np.ptp(np.asarray(f.mesh.bounds), axis=0), 2).tolist(),
                       "volume": round(float(abs(f.mesh.volume)), 1), "ledge": f.ledge, "crease": f.crease,
                       "found": seen[tuple(round(f.taken.get(a, 0.0), 6) for a in "xyz")]["found"] if f.taken else start["found"]}
    s = out["smallest"]
    say(f"  smallest: {s['size']} mm, {s['volume'] / 1000:.1f} cm3 ({100 * s['volume'] / vol:.0f}%), {s['found']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="loadpath.evals.shrink", description="How small a form a brief's parts still fit.")
    ap.add_argument("briefs", nargs="+")
    ap.add_argument("--axes", default="xyz")
    ap.add_argument("--step", type=float, default=4.0, help="mm taken out at first: doubled until refused, then halved")
    ap.add_argument("--least", type=float, default=0.5, help="mm under which it stops")
    ap.add_argument("--growth", action="store_true", help="ask placement what each refused form lacks, against what the steps found")
    ap.add_argument("--out", help="keep the smaller briefs here")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = []
    import tempfile
    for path in a.briefs:
        with open(path) as fh:
            b = json.load(fh)
        with tempfile.TemporaryDirectory() as tmp:
            rows.append(shrink(b, os.path.dirname(os.path.abspath(path)), os.path.join(a.out or tmp, b.get("name") or "product"),
                               a.axes, a.step, a.least, a.growth))
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(rows, fh, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
