"""A form and a plain parts list in; an enclosure brief out, and before anything runs, what was assumed and what is missing.

    loadpath product form.stl parts.csv --use hand --out out/ [--run]

`loadpath enclosure` wants a solid, a mass, a side and an opening for every part (docs/ENCLOSURE.md). A person has a form and a
list. This is the step between: bom.py reads the list and finds the parts (partlib.py, devboards.py, their own CAD or size),
portopenings.py says which part shows in which opening of the form, and what is written here is an ordinary brief that anyone
can read, change and run again (docs/PRODUCT.md).

Nothing is guessed silently. Each figure in the brief has a row in `sources`: where it came from, as a `partrecord.Figure` says
it. One nobody gave or published is in `assumed`, with what it was taken from. What nobody knows is in `missing`, with the question, and a
question that placing or holding a part depends on stops the run, until it is answered (`answers={"board.size": "25.4x38.1x1.6"}`)
or what is offered instead is accepted by name (`accept=["use"]`). There is no way to accept everything unread.

What this module decides itself, and from what:

- which way up a part goes in, from its ports: of the 24 quarter turns, those that bring every matched mouth to its own opening
  (`turns`). Ports at two known places usually leave one, and one port leaves two (either way up); nothing else is told apart;
- the wall: the least the process makes (dfm_reference), because `enclosure` thickens it where a load asks;
- the loads: `loads.use` (useloads.py) and each plug's own standard (connectors.py), nothing else;
- the split: searched by `enclosure` (`normal: auto`), not chosen here.

Checked on five published products against their makers' own parts: loadpath/evals/bom.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import os
import re

import numpy as np

from .partrecord import Figure, Mouth, Part

__all__ = ["make_brief", "describe", "turns"]

SAFETY = 2.0                                # enclosure.py's own, written out so that the brief says it
FILL = 2.0                                  # g/cm^3, kicad.py's effective density of a moulded package: only ever offered, never used unasked
SLACK = 0.5                                 # mm two mouths of one part may be off the openings' own spacing and still be the same ports
NONE = ("none", "leave out", "left out", "no")
FIGURES = ("mass", "watts", "maxTemp", "growth", "tolerance", "conductivity")


def _piece(name):
    """A module of the input side, or None where this install has none."""
    try:
        return importlib.import_module("." + name, __package__)
    except ModuleNotFoundError as exc:
        if exc.name != f"{__package__}.{name}":
            raise
        return None


def _providers(lines, base_dir, notes):
    """Who knows a part, in the order they are asked; then the reader falls back on the line's own file or size. A board given as its
    .kicad_pcb is read with the whole list beside it, so that what the list says of a soldered part's height or socket reaches it."""
    from .boardstep import find as board_step
    dev, lib = _piece("devboards"), _piece("partlib")

    def kicad(line):
        f = _get(line, "file")
        if not f or not str(f).lower().endswith(".kicad_pcb") or not hasattr(dev, "on_board") or not os.path.isfile(os.path.join(base_dir or "", f)):
            return None
        on, _ = dev.on_board([k for k in lines if k is not line], f, base_dir=base_dir)
        notes.extend(f"{line.name}: {c['ref']} is {c['list']} on the list and {c['board']} on the board; the board's was kept" for c in on.conflicts)
        # its solid and its sockets are what is placed; `component.kicad`, the same board read again by enclosure, would be a second one
        return dataclasses.replace(on.part, id="board", name=line.name, component={k: v for k, v in on.part.component.items() if k != "kicad"})
    return [kicad] + [m.find for m in (dev, lib) if m is not None] + [lambda line: board_step(line, base_dir)]


def _slug(text, taken=()):
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:32].strip("-") or "part"
    out, k = s, 2
    while out in taken:
        out, k = f"{s}-{k}", k + 1
    return out


def _get(o, key, default=None):
    return o.get(key, default) if isinstance(o, dict) else getattr(o, key, default)


def _vec(face):
    v = np.zeros(3)
    v["xyz".index(face[-1])] = -1.0 if face[0] == "-" else 1.0
    return v


def _across(face):
    return [k for k in range(3) if k != "xyz".index(face[-1])]


def _other(face):
    return ("+" if face[0] == "-" else "-") + face[-1]


def _mesh(solid):
    """A Part's solid as one closed mesh: a manifold as it is, a mesh of several closed bodies as their union."""
    import manifold3d as m3
    import trimesh
    if not isinstance(solid, m3.Manifold):
        bodies = solid.split(only_watertight=False) if solid.body_count > 1 else [solid]
        ks = [m3.Manifold(m3.Mesh(np.asarray(b.vertices, np.float32), np.asarray(b.faces, np.uint32))) for b in bodies]
        ks = [k for k in ks if k.status() == m3.Error.NoError and k.volume() > 0]
        if not ks:
            return solid
        solid = m3.Manifold.batch_boolean(ks, m3.OpType.Add) if len(ks) > 1 else ks[0]
    r = solid.to_mesh()
    return trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False)


def _prism(face, centre, outline, out, inn):
    """The solid of `outline` ([u, v] about `centre`, across `face`) from `out` mm outside `centre` to `inn` mm inside it."""
    import trimesh
    from shapely.geometry import Polygon
    ax, side = "xyz".index(face[-1]), (-1.0 if face[0] == "-" else 1.0)
    m = trimesh.creation.extrude_polygon(Polygon(np.asarray(outline, float)[:, :2]).buffer(0), out + inn)
    V, (a, b), c = np.asarray(m.vertices), _across(face), np.asarray(centre, float)
    W = np.empty_like(V)
    W[:, a], W[:, b] = V[:, 0] + c[a], V[:, 1] + c[b]
    W[:, ax] = c[ax] + side * (V[:, 2] - inn)
    m = trimesh.Trimesh(W, m.faces, process=False)
    if m.volume < 0:
        m.invert()
    return m


def _size(part):
    if part.solid is not None:
        b = part.solid.bounding_box() if hasattr(part.solid, "bounding_box") and not hasattr(part.solid, "bounds") else None
        return (np.array(b[3:]) - np.array(b[:3])).tolist() if b is not None else np.ptp(part.solid.bounds, axis=0).tolist()
    v = part.value("size")
    return None if v is None else [float(x) for x in v]


def _numbers(text, n, what):
    v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(text))] if not isinstance(text, (list, tuple)) else [float(x) for x in text]
    if len(v) not in (n if isinstance(n, tuple) else (n,)):
        raise ValueError(f"{what}: {n if isinstance(n, int) else ' or '.join(map(str, n))} number(s) wanted, got {text!r}")
    return v


def turns(pairs, slack: float = SLACK) -> list:
    """The quarter turns (3x3) that bring every mouth of one rigid part to its own opening. pairs: [(Mouth, opening)], the opening with `face`,
    `centre`, `outline` in the product's frame. A mouth sits somewhere inside its opening: on each axis across it the part's place
    is known to the gap between the two, plus `slack`; turns that leave no place common to all are out."""
    from .placement import rotations
    out = []
    for R in rotations("any"):
        lo, hi, ok = np.full(3, -np.inf), np.full(3, np.inf), True
        for m, o in pairs:
            if not np.allclose(R @ _vec(m.face), _vec(_get(o, "face"))):
                ok = False
                break
            loop = np.zeros((len(m.outline), 3))
            loop[:, _across(m.face)] = np.asarray(m.outline, float)[:, :2]
            c, hole = R @ np.asarray(m.centre, float), np.asarray(_get(o, "outline"), float)[:, :2]
            loop = (loop @ R.T)[:, _across(_get(o, "face"))]
            at = np.asarray(_get(o, "centre"), float)
            for j, k in enumerate(_across(_get(o, "face"))):
                # inside its hole; or, where it is the bigger (a glass behind its window, a board behind a light's hole), over all of it
                a, b = sorted((hole[:, j].min() - loop[:, j].min(), hole[:, j].max() - loop[:, j].max()))
                lo[k], hi[k] = max(lo[k], at[k] - c[k] + a - slack), min(hi[k], at[k] - c[k] + b + slack)
            if len(pairs) == 1:                         # one port tells only which way its long side lies
                s, h = np.ptp(loop, axis=0), np.ptp(hole, axis=0)
                ok = not ((s[0] - s[1]) * (h[0] - h[1]) < 0 and (s > h + 2 * slack).any())
        if ok and (lo <= hi).all():
            out.append(R)
    return out


class _Say:
    """What the report says, kept while the brief is made."""

    def __init__(self, answers, accept):
        self.answers, self.accept, self.used = dict(answers or {}), set(accept or ()), set()
        self.assumed, self.missing, self.sources, self.known = [], [], {}, {}

    def put(self, where, fig: Figure, what=None):
        """Figure `fig` goes into the brief at `where`; an assumed one is listed."""
        self.sources[where] = {"kind": fig.kind, **({"ref": fig.ref} if fig.ref else {})}
        if fig.kind == "assumed":
            row = {"id": where, "what": what or where, "value": fig.value, "from": fig.ref}
            if row not in self.assumed:
                self.assumed.append(row)
        return fig.value

    def ask(self, id, what, why, ask, blocks, offer=None, basis=None):
        """The answer given for question `id` as ("given", text), the offer when it was accepted by name as ("accepted", offer), or the
        question goes in `missing` and (None, None). Four magnets are asked about once: a question asked again has the answer it had."""
        if id in self.known:
            return self.known[id]
        self.known[id] = None, None
        if id in self.answers:
            self.used.add(id)
            self.known[id] = "given", self.answers[id]
        elif id in self.accept and offer is not None:
            self.used.add(id)
            self.assumed.append({"id": id, "what": what, "value": offer, "from": basis, "accepted": True})
            self.known[id] = "accepted", offer
        if self.known[id][0]:
            return self.known[id]
        self.missing.append({"id": id, "what": what, "why": why, "ask": ask, "blocks": bool(blocks),
                             **({"offer": offer, "offerFrom": basis} if offer is not None else {})})
        return None, None

    def unused(self):
        return sorted((set(self.answers) | self.accept) - self.used)


def _form(form, base_dir):
    from .exterior import load_mesh
    path = form if os.path.isabs(form) else os.path.join(base_dir or os.getcwd(), form)
    if not os.path.isfile(path):
        raise ValueError(f"no form at {path}")
    if path.lower().endswith((".step", ".stp")):
        from .cadimport import load_part
        return os.path.abspath(path), load_part(path, 0.01).mesh
    return os.path.abspath(path), load_mesh(path)


def _maker(say, material, process):
    """(material, process), each from the person or the library's own first choice."""
    from .dfm_reference import MATERIALS
    if material is None:
        material = say.put("material", Figure("pa12", "assumed", "nobody named one: loadpath enclosure's default"), "material")
    else:
        say.put("material", Figure(material, "given"))
    if process is None:
        kinds = list(MATERIALS.get(material) or {})
        if kinds:
            process = say.put("process", Figure(kinds[0], "assumed", f"nobody named one: the first process dfm_reference lists for {material}"), "process")
        else:
            kind, v = say.ask("process", "process", f"no printing process is known for {material}", f"How is it made ({material})?", True)
            process = say.put("process", Figure(v, "given")) if v else None
    else:
        say.put("process", Figure(process, "given"))
    return material, process


def _wall(say, material, process):
    from .dfm_reference import limits
    kind = process.get("type") if isinstance(process, dict) else process
    lim = limits(kind, material) if kind else None
    if lim:
        return say.put("skin", Figure(float(lim["minWall"]), "datasheet", f"the thinnest wall {kind} makes ({lim['reference']}, read {lim['accessed']}); "
                                                                          "loadpath thickens it where a load asks"))
    got, v = say.ask("wall", "wall", f"no least wall is known for {kind}", "How thick is the wall to be, mm?", True)
    return say.put("skin", Figure(_numbers(v, 1, "wall")[0], "given")) if got else None


def _line_rows(lines):
    return [{"n": _get(li, "n", i + 1), "name": _get(li, "name", ""), "role": _get(li, "role", "unknown"), "why": _get(li, "why", ""),
             "quantity": _get(li, "quantity", 1), "became": []} for i, li in enumerate(lines)]


def _line_of(part, rows):
    """The list's line a part stands for: its name is the line's (partrecord.Part.name), and a line has as many parts as pieces."""
    same = [r for r in rows if r["name"] == part.name]
    return next((r for r in same if len(r["became"]) < max(int(r["quantity"] or 1), 1)), same[0] if same else None)


def _whole_list(say, res):
    """What the reader asks or took for granted about the list as a whole, or about a line rather than a part's figure."""
    for m in res.get("missing") or []:
        if m.get("part") is None and m.get("what") not in ("role", None):
            way = "way" in m["what"]
            got, v = say.ask("list.way" if way else f"list.{_slug(m['what'])}", m["what"], m.get("why", ""), m.get("ask", ""), not way and "not on the list" in m.get("why", ""),
                             None if way else "none", None if way else "nothing of it goes inside")
            if got == "given" and not way and str(v).strip().lower() not in NONE:
                raise ValueError(f"list.{_slug(m['what'])}: put it on the list as a line of its own, with its file")
    of = {p.id: p for p in res.get("parts") or []}
    for a in res.get("assumed") or []:
        p, what = of.get(a.get("part")), str(a.get("what"))
        fig = p.figures.get(what) if p is not None else None
        if not (fig is not None and fig.kind == "assumed" or what.startswith("mouth ")):             # those are listed with the part
            say.assumed.append({"id": f"list.{a.get('line') or 'all'}.{_slug(what)}", "what": f"{p.name if p else 'the list'}: {what}", "value": a.get("value"), "from": a.get("from")})


def _bodies(say, res, rows):
    """The parts the list became, each with a body and a mass, or a question for what it lacks."""
    taken, parts, rename = set(), [], {}
    for p in res.get("parts") or []:
        pid = _slug(p.id, taken)
        rename.setdefault(p.id, pid)
        taken.add(pid)
        q = dataclasses.replace(p, id=pid, figures=dict(p.figures), mouths=list(p.mouths), component=dict(p.component), missing=list(p.missing))
        q.on = rename.get(p.on, p.on)
        row = _line_of(p, rows) if p.on is None else None
        if row is not None:
            row["became"].append(pid)
        parts.append((q, row))
    for row in rows:                                    # a line nobody found a part for is asked about, never dropped
        if row["role"] in ("place", "unknown") and not row["became"]:
            pid = _slug(row["name"], taken)
            taken.add(pid)
            told = next((m for m in res.get("missing") or [] if m.get("n") == row["n"] or m.get("line") in (row["n"], row["name"])), {})
            parts.append((Part(pid, row["name"], "unknown" if row["role"] == "unknown" else "part", missing=[told] if told.get("ask") else []), row))
            row["became"].append(pid)
    out, gone, first = [], set(), {}
    for p, row in parts:
        if p.on in gone:
            gone.add(p.id)
            continue
        q = p.id if row is None else first.setdefault(row["n"], p.id)                            # the pieces of one line share its questions
        if not p.placeable:
            told = next((m for m in p.missing if m.get("ask")), {})
            got, v = say.ask(f"{q}.size", f"{p.name}: its size", told.get("why") or (row or {}).get("why") or "the list gives no size and no maker's figure was found",
                             told.get("ask") or f"How big is \"{p.name}\" (length x width x height, mm), or where is its CAD? Say none if it is not inside.",
                             True, "none", "left out of the product")
            if got is None or str(v).strip().lower() in NONE:
                gone.add(p.id)
                if row is not None:
                    row["became"].remove(p.id)
                    row["left"] = "waits for its size" if got is None else "left out, as said" if got == "given" else "left out, as accepted"
                continue
            n = _numbers(v, (3, 4), f"{q}.size")
            p.figures["size"] = Figure(n[:3], "given")
            if len(n) == 4:                                  # "12x12x3, 1.5 g"
                p.figures["mass"] = Figure(round(n[3] * 1e-3, 9), "given")
        elif p.missing:
            for m in p.missing:
                if m.get("what") not in ("mass", "size", "solid", "body", "file"):
                    got, v = say.ask(f"{q}.{_slug(m.get('what', 'detail'))}", f"{p.name}: {m.get('what')}", m.get("why", ""), m.get("ask", ""), False)
                    if got and m.get("what") in FIGURES:
                        p.figures[m["what"]] = Figure(_numbers(v, 1, p.id)[0], "given")
        if p.value("mass") is None and p.on is None:
            vol = abs(_mesh(p.solid).volume) if p.solid is not None else float(np.prod(_size(p)))
            told = next((m for m in p.missing if m.get("what") == "mass"), {})
            got, v = say.ask(f"{q}.mass", f"{p.name}: its mass", told.get("why") or "no figure was found; nothing holds a part that weighs nothing, and its weight is what a drop loads",
                             told.get("ask") or f"What does \"{p.name}\" weigh, in grams?", True, float(f"{vol * FILL * 1e-3:.2g}"),
                             f"grams: its body, {vol:.0f} mm^3, at {FILL:g} g/cm^3 (kicad.py's estimate for a moulded package)")
            if got:
                g = _numbers(v, 1, f"{q}.mass")[0]
                p.figures["mass"] = Figure(round(g * 1e-3, 9), "given") if got == "given" else Figure(round(g * 1e-3, 9), "assumed", f"accepted: {vol:.0f} mm^3 at {FILL:g} g/cm^3")
        n = max(int((row or {}).get("quantity") or 1), 1) if p.on is None and (row is None or len(row["became"]) == 1) else 1
        if n > 1:
            row["became"] = [f"{p.id}-{k + 1}" for k in range(n)]
            out += [dataclasses.replace(p, id=i) for i in row["became"]]
        else:
            out.append(p)
    return out


def _stacked(say, parts, rows, lines, mesh):
    """(parts, what was put on what): the boards whose lines say they plug onto another one, there (boardstack.py)."""
    lib = _piece("boardstack")
    if lib is None:
        return parts, []
    text = {pid: _get(li, "text") or _get(li, "name", "") for r, li in zip(rows, lines) for pid in r["became"]}
    ask = lambda id, what, why, q, offer, basis: say.ask(id, what, why, q, True, offer, basis)[1]
    return lib.stack(parts, text, np.ptp(mesh.bounds, axis=0), ask)


def _too_big(say, parts, mesh, skin):
    """Parts no turn fits inside the form's own box, less its walls: said now, not after the layout search."""
    room = np.sort(np.ptp(mesh.bounds, axis=0) - 2 * (skin or 0.0))
    for p in parts:
        s = _size(p)
        if p.on is None and s is not None and (np.sort(s) > room + 2 * (skin or 0.0)).any():
            say.missing.append({"id": f"{p.id}.fit", "what": f"{p.name}: it does not fit", "blocks": True,
                                "why": f"it is {' x '.join(f'{v:.1f}' for v in s)} mm and the form is {' x '.join(f'{v:.1f}' for v in np.ptp(mesh.bounds, axis=0))} mm outside",
                                "ask": "A bigger form, or another part?"})


def _openings(say, parts, form, mesh, notes):
    """(matched [(part id, Mouth, opening)], openings used, the report's rows)."""
    lib, by = _piece("portopenings"), {p.id: p for p in parts}
    rep = {"matched": [], "proposed": [], "idle": []}
    if lib is None:
        rep["notRead"] = "this install has no portopenings.py: the form's openings were not read"
        return [], [], rep
    read = list(getattr(lib, "read_openings", lambda f: [])(form))
    res = lib.match(parts, form, read or None)
    holes, slots = {}, {}
    for o in read:
        if _get(o, "group"):
            slots.setdefault(_get(o, "group"), []).append({k: _get(o, k) for k in ("face", "centre", "outline")})

    def hole(o):
        # "-x1" would read as a flag on a command line: the ids a person answers by say xmin1
        o = o if isinstance(o, str) else {"id": _get(o, "id") or f"opening-{len(holes) + 1}", **{k: _get(o, k) for k in ("face", "centre", "outline", "group", "sure", "why", "kind")}}
        oid = o if isinstance(o, str) else o["id"]
        key = re.sub(r"^([+-])([xyz])", lambda m: m.group(2) + ("min" if m.group(1) == "-" else "max"), oid).replace(" ", "-")
        return holes[key] if isinstance(o, str) else holes.setdefault(key, {**o, "id": key, **({"slots": slots[o["group"]]} if o.get("group") in slots else {})})

    pairs = []
    for r in res["matched"]:
        p = by[_get(r["part"], "id", r["part"])]
        m = r["mouth"] if isinstance(r["mouth"], Mouth) else next(m for m in p.mouths if m.id == r["mouth"])
        pairs.append((p.id, m, hole(r["opening"])))
        if r.get("sure") is False:
            notes.append(f"{p.id}: its {m.id} is taken to show in {pairs[-1][2]['id']}, but not for certain: {r.get('why', '')}")
    for r in res["proposed"]:
        p = by[_get(r["part"], "id", r["part"])]
        m = r["mouth"] if isinstance(r["mouth"], Mouth) else next(m for m in p.mouths if m.id == r["mouth"])
        loop = r.get("outline") if r.get("outline") is not None else m.outline
        size = np.ptp(np.asarray(loop, float)[:, :2], axis=0)
        row = {"part": p.id, "mouth": m.id, "use": m.use, "size": np.round(size, 2).tolist(), "outline": np.round(np.asarray(loop, float), 3).tolist()}
        rep["proposed"].append(row)
        at = next((f for f in r.get("faces") or [] if f.get("centre") is not None), None)            # settled by the board's other ports
        there = at and f"{at['face']}@" + ",".join(f"{at['centre'][k]:g}" for k in _across(at["face"]))
        q = f"{p.id}.{m.id}.opening"
        if m.use != "plug" and not there and q not in say.answers:
            say.known[q] = None, None                       # a button or a light on a board often stays inside: listed as proposed, not asked about
            continue
        # a plug that cannot get in is a product that cannot be used
        got, v = say.ask(q, f"{p.name}: an opening for its {m.connector or m.id}", f"{r.get('why') or 'the form has none that fits it'}; it would be {size[0]:.1f} x {size[1]:.1f} mm",
                         f"Is an opening to be cut for {p.id}'s {m.connector or m.id}, and on which side and where on it (as {there or '-y@0,3.2'}), or does it stay closed in?", m.use == "plug",
                         there or "closed", "where the board's other ports put it" if there else "no opening: it stays closed in")
        if got and str(v).strip().lower() not in (*NONE, "closed"):
            side = re.match(r"\s*([+-][xyz])\s*(?:@(.*))?$", str(v))
            if not side:
                raise ValueError(f"{p.id}.{m.id}.opening: a side and a place on it, as -y@0,3.2; got {v!r}")
            face = side.group(1)
            mid = mesh.bounds.mean(axis=0)
            a = _across(face)
            if side.group(2):
                mid[a] = _numbers(side.group(2), 2, f"{p.id}.{m.id}.opening")
            o = _drawn(mesh, face, mid, loop, f"{p.id}-{m.id}")
            holes[o["id"]] = o
            row["cut"] = {"face": face, "centre": o["centre"]}
            say.put(f"openings.{o['id']}", Figure(None, "given", "the side and place the person gave; its outline is the port's own") if side.group(2) else
                    Figure(row["cut"], "assumed", "the person named the side only: put at its middle, turned as the part has it"))
            pairs.append((p.id, m, o))
    groups = {}
    for o in (hole(o) for o in res["idle"]):
        groups.setdefault(o.get("group") or (o["face"], *np.round(np.ptp(np.asarray(o["outline"], float)[:, :2], axis=0) / 0.5).tolist()), []).append(o)
    for g in groups.values():
        o, n = g[0], len(g)
        s = np.ptp(np.asarray(o["outline"], float)[:, :2], axis=0)
        text = f"{n} openings of" if n > 1 else "an opening of"
        # a row of equal slots is there for air or sound, and what may be lettering is no port: neither holds the run up
        sure = o.get("sure") is not False and o.get("kind") != "grille"
        text += f" {s[0]:.1f} x {s[1]:.1f} mm on {o['face']} at {', '.join(f'{c:.1f}' for c in o['centre'])}"
        got, v = say.ask(f"{o['id']}.shows", text, "nothing on the list is known to show there; what does decides where that part sits" if sure else o.get("why") or "it may not be an opening",
                         f"What shows through {text}: a part and its side (as board:-y), or air?", sure, "air", "a hole nothing has to line up with")
        rep["idle"].append({"openings": [q["id"] for q in g], "face": o["face"], "size": np.round(s, 2).tolist(), "shows": v})
        if got and str(v).strip().lower() not in (*NONE, "air"):
            who = re.match(r"\s*(.+?)\s*:\s*([+-][xyz])\s*$", str(v))
            if not who or who.group(1) not in by:
                raise ValueError(f"{o['id']}.shows: a part of {sorted(by)} and its side, as board:-y; got {v!r}")
            p, face = by[who.group(1)], who.group(2)
            pairs += [(p.id, _side(p, face, q["id"]), q) for q in g]
    rep["matched"] = [{"part": p, "mouth": m.id, "opening": o["id"], "face": o["face"]} for p, m, o in pairs]
    return pairs, list(holes.values()), rep


def _drawn(mesh, face, at, loop, oid):
    """An opening on the form's own surface at `at`, seen from outside `face`."""
    d = _vec(face)
    start = np.asarray(at, float) * (1 - np.abs(d)) + d * (np.abs(mesh.bounds).max() + 10)
    hit, _, _ = mesh.ray.intersects_location([start], [-d], multiple_hits=False)
    if not len(hit):
        raise ValueError(f"{oid}: the form has no surface on {face} at {np.round(at, 1).tolist()}")
    return {"id": oid, "face": face, "centre": np.round(hit[0], 3).tolist(), "outline": np.asarray(loop, float)[:, :2].tolist()}


def _said(m):
    """Whether a mouth is a whole side the person named (`_side`), not a port that was read."""
    return m.source is not None and m.source.ref == "said"


def _side(p, face, mid):
    """A part's whole side as its mouth, where the person says that side shows: something on it does, and where on it is not known."""
    b = np.asarray(_mesh(p.solid).bounds) if p.solid is not None else 0.5 * np.outer([-1, 1], _size(p))
    a, c = _across(face), b.mean(axis=0)
    c["xyz".index(face[-1])] = b[int(face[0] != "-")]["xyz".index(face[-1])]
    h = 0.5 * np.ptp(b, axis=0)[a]
    return Mouth(mid, face, c.tolist(), [[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]]], use="look", source=Figure(face, "given", "said"))


def make_brief(form, bom, out_dir, use=None, material=None, process=None, base_dir=None, *, answers=None, accept=(), name=None) -> tuple:
    """(brief, report) of a form (a closed mesh or STEP) and a parts list (whatever bom.read_bom reads). Writes `product.brief.json`,
    `parts/` and `product.json` into `out_dir`. answers: {question id: answer}; accept: question ids whose offer is taken.
    `report["ready"]` is False while a question that blocks is open; the brief then holds what is known so far, or is None."""
    import trimesh

    from .connectors import CONNECTORS
    from .schema import lint
    from .useloads import PLACES

    say = _Say(answers, accept)
    path, mesh = _form(form, base_dir)
    os.makedirs(os.path.join(out_dir, "parts"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "openings"), exist_ok=True)
    name = name or _slug(os.path.splitext(os.path.basename(path))[0])
    if use is None:
        got, use = say.ask("use", "where it is used", "every load follows from it: what it weighs in the hand, whether it falls",
                           f"Where is it used: {', '.join(PLACES)}?", True, "hand", "held and dropped from 1 m, the most any place asks")
        use_from = Figure(use, "given" if got == "given" else "assumed", "accepted, not said: held and dropped from 1 m") if got else None
    else:
        use_from = Figure(use, "given")
    if use is not None and use not in PLACES:
        raise ValueError(f"use {use!r}: one of {', '.join(PLACES)}")
    material, process = _maker(say, material, process)
    skin = _wall(say, material, process)

    lib, notes = _piece("bom"), []
    if lib is None:
        lines, res = [], {"parts": [], "missing": []}
        say.missing.append({"id": "list", "what": "the parts list", "why": "this install has no bom.py", "ask": "Nothing here reads a parts list.", "blocks": True})
    else:
        lines = lib.read_bom(bom, base_dir=base_dir)
        if base_dir is None and isinstance(bom, str) and os.path.isfile(bom):
            base_dir = os.path.dirname(os.path.abspath(bom))
        way = {"choose": say.answers["list.way"]} if "list.way" in say.answers else {}
        res = lib.resolve(lines, base_dir=base_dir, providers=_providers(lines, base_dir, notes), **way)
    rows = _line_rows(lines)
    _whole_list(say, res)
    parts, stacks = _stacked(say, _bodies(say, res, rows), rows, lines, mesh)
    _too_big(say, parts, mesh, skin)
    pairs, holes, op_rep = _openings(say, parts, path, mesh, notes)

    # the brief
    brief = {"name": name, "description": f"Made by loadpath product from {os.path.basename(path)} and a parts list of {len(rows)} lines.",
             "exterior": os.path.relpath(path, out_dir), "skin": skin, "openings": [], "components": [], "split": {"normal": "auto"}, "rest": "-z",
             "loads": {"use": {"place": use}}, "material": material, "process": process, "goal": {"safetyFactor": SAFETY}}
    say.put("exterior", Figure(path, "given"))
    say.put("split", Figure("auto", "code", "searched by loadpath enclosure: the shortest seam every part goes in through"))
    say.put("rest", Figure("-z", "assumed", "nobody said which side is down: the form's -z"), "the side it stands on")
    say.put("goal.safetyFactor", Figure(SAFETY, "code", "loadpath enclosure's default"))
    if use_from is not None:
        say.put("loads.use.place", use_from, "where it is used")
    for o in holes:
        f = os.path.join("openings", o["id"] + ".stl")
        cut = [_prism(q["face"], q["centre"], q["outline"], 1.0, (skin or 1.0) + 1.0) for q in o.get("slots") or [o]]       # a grille is its slots, not the area they cover
        (cut[0] if len(cut) == 1 else trimesh.util.concatenate(cut)).export(os.path.join(out_dir, f))
        brief["openings"].append({"id": o["id"], "shape": f, "inward": _other(o["face"])})
        say.sources.setdefault(f"openings.{o['id']}", {"kind": "cad", "ref": "read off the form"})
    by, plugs = {p.id: p for p in parts}, []

    def root(pid):
        while by[pid].on in by:
            pid = by[pid].on
        return pid

    comp = {}
    for p in parts:
        c, at = {"id": p.id}, f"components.{p.id}."
        size = p.figures.get("size") or Figure(None, "cad", "its solid")
        if p.solid is not None:
            c["shape"] = os.path.join("parts", p.id + ".stl")
            m = _mesh(p.solid)
            m.export(os.path.join(out_dir, c["shape"]))
            say.put(at + "shape", dataclasses.replace(size, value=np.round(np.ptp(m.bounds, axis=0), 2).tolist()), f"{p.name}: its size")
        else:
            c["size"] = say.put(at + "size", size, f"{p.name}: its size")
            if p.on is not None:
                notes.append(f"{p.id}: sits on {p.on}, where is not known")
        if p.on in by:
            c["installedOn"] = p.on
            say.put(at + "installedOn", p.figures.get("stacked") or Figure(p.on, "given", "the list or the board's own file"))
        else:
            c["place"] = "auto"
        for k in (*FIGURES, "margin"):                       # a figure nobody asked about can be told all the same: board.margin=0.1
            if f"{p.id}.{k}" in say.answers and f"{p.id}.{k}" not in say.used:
                say.used.add(f"{p.id}.{k}")
                p.figures[k] = Figure(round(_numbers(say.answers[f"{p.id}.{k}"], 1, f"{p.id}.{k}")[0] * (1e-3 if k == "mass" else 1.0), 9), "given")
            if isinstance(p.value(k), (int, float)):             # (a cell's three tolerances are interiorfits' own, by its kind)
                c[k] = say.put(at + k, p.figures[k], f"{p.name}: {k}")
        for k, v in p.component.items():
            c[k] = v
            fig = p.figures.get(k)
            say.put(at + k, dataclasses.replace(fig, value=v) if fig else Figure(v, "code", f"what a {p.kind} asks for (its part record)"), f"{p.name}: {k}")
        c.setdefault("kind", p.kind)
        for k, f in p.figures.items():                       # an assumed figure the brief has no field for is still said
            if f.kind == "assumed" and k not in (*FIGURES, "size"):
                say.assumed.append({"id": f"{p.id}.{k}", "what": f"{p.name}: {k}", "value": f.value, "from": f.ref})
        for a in p.assumed:
            if a["what"].startswith("mouth "):
                say.assumed.append({"id": f"{p.id}.{_slug(a['what'])}", "what": f"{p.name}: {a['what']}", "value": a["value"], "from": a["from"]})
        comp[p.id] = c

    groups = {}
    for pid, m, o in pairs:
        groups.setdefault(root(pid), []).append((pid, m, o))
    for r, ms in groups.items():
        # the mouth the group is lined up by: a plug's, which has least room to be off, then the tightest
        def play(x):
            _, m, o = x
            s, h = np.sort(np.ptp(np.asarray(m.outline, float)[:, :2], axis=0)), np.sort(np.ptp(np.asarray(o["outline"], float)[:, :2], axis=0))
            return (_said(m), m.use != "plug", float(np.abs(h - s).max()))
        ms = sorted(ms, key=play)
        rot = turns([(m, o) for _, m, o in ms])
        if rot:
            comp[r]["rotate"] = [np.round(q).astype(int).tolist() for q in rot]
            say.put(f"components.{r}.rotate", Figure(None, "cad", f"the {len(rot)} of 24 quarter turns that bring its {len(ms)} port{'s' * (len(ms) > 1)} to the form's openings"))
        else:
            say.missing.append({"id": f"{r}.ports", "what": f"{by[r].name}: its ports and the form's openings", "blocks": True,
                                "why": f"no way of turning it brings {', '.join(m.id for _, m, _ in ms)} to {', '.join(o['id'] for _, _, o in ms)} at once",
                                "ask": "Is this the right board for this form, or does another part show there?"})
        for k, (pid, m, o) in enumerate(ms):
            who = pid
            whole = len(by[pid].mouths) == 1 and by[pid].kind == m.connector
            if k == 0 or (m.use == "plug" and m.connector in CONNECTORS):
                if not whole and by[pid].solid is not None and m.use == "plug":
                    # the port as its own part: what of the board's body stands behind its mouth, so that the plug pushes there, not on the board's middle
                    cut = _lip(by[pid], m)
                    if cut is not None:
                        who = _slug(f"{pid}-{m.id}", comp)
                        f = os.path.join("parts", who + ".stl")
                        cut.export(os.path.join(out_dir, f))
                        comp[who] = {"id": who, "shape": f, "installedOn": pid, "kind": m.connector or m.id}
                        say.put(f"components.{who}.shape", Figure(None, "cad", f"{pid}'s own body behind its {m.id}"))
                        say.put(f"components.{who}.installedOn", Figure(pid, "cad", "part of its body"))
            if k == 0:
                comp[who]["alignTo"] = {"opening": o["id"], "face": m.face}
                say.put(f"components.{who}.alignTo", Figure(f"the middle of its {m.face} side", "assumed", "only the side was said, not where on it") if _said(m) else
                        Figure(m.face, "cad", "its mouth, and the opening of the form it fits"), f"{by[pid].name}: what sits on the middle of {o['id']}")
            else:
                comp[pid].setdefault("through", [])
                comp[pid]["through"] += [o["id"]] if o["id"] not in comp[pid]["through"] else []
                say.put(f"components.{pid}.through", Figure(None, "cad", "its other mouths, each at an opening of the form"))
            if m.use == "plug" and m.connector in CONNECTORS:
                plugs.append({"component": who, "type": m.connector, **({} if k == 0 else {"out": o["face"]})})
                say.put(f"loads.connector.{who}", Figure(m.connector, "standard", CONNECTORS[m.connector]["source"]))
            elif m.use == "plug":
                notes.append(f"{pid}: no published plug force for {m.connector or m.id} (connectors.py), so its plug loads nothing here")
    if plugs:
        brief["loads"]["connector"] = plugs[0] if len(plugs) == 1 else plugs
    brief["components"] = list(comp.values())

    ready = not any(m["blocks"] for m in say.missing)
    if not comp:
        if ready:
            say.missing.append({"id": "parts", "what": "the parts", "why": "no line of the list is a part that goes inside", "ask": "What goes inside it?", "blocks": True})
        ready, brief = False, None
    elif use is None or skin is None or process is None:            # not a brief yet
        brief = {k: v for k, v in brief.items() if v is not None and not (k == "loads" and use is None)}
    problems = [x for x in lint(brief, "enclosure") if x["level"] == "error"] if brief is not None and ready else []
    report = {"format": "loadpath.product/1", "ready": ready and not problems,
              "form": {"path": path, "size": np.round(np.ptp(mesh.bounds, axis=0), 2).tolist(), "openings": len(holes)},
              "lines": rows, "skipped": [list(x) for x in getattr(lines, "skipped", [])], "parts": [{"id": p.id, "name": p.name, "kind": p.kind, "size": None if _size(p) is None else np.round(_size(p), 2).tolist(),
                                        **({"on": p.on} if p.on else {}), "figures": {k: dataclasses.asdict(f) for k, f in p.figures.items()},
                                        "mouths": [{"id": m.id, "face": m.face, "use": m.use, "connector": m.connector} for m in p.mouths]} for p in parts],
              "stacks": stacks, "assumed": say.assumed, "missing": say.missing, "openings": op_rep, "sources": say.sources, "notes": notes,
              **({"lint": problems} if problems else {}), **({"brief": "product.brief.json"} if brief is not None else {})}
    if say.unused():
        raise ValueError(f"nothing asked for {', '.join(say.unused())}; the questions are {', '.join(sorted(say.known)) or 'none'}")
    if brief is not None:
        with open(os.path.join(out_dir, "product.brief.json"), "w") as fh:
            json.dump(brief, fh, indent=1, default=float)
    with open(os.path.join(out_dir, "product.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    return brief, report


def _lip(part, m, deep=1.0):
    """The first `deep` mm of a part's body behind its mouth `m`, or None where there is none."""
    import manifold3d as m3
    import trimesh
    q = _prism(m.face, m.centre, m.outline, 0.05, deep)
    a, b = (m3.Manifold(m3.Mesh(np.asarray(x.vertices, np.float32), np.asarray(x.faces, np.uint32))) for x in (_mesh(part.solid), q))
    k = a ^ b
    if k.status() != m3.Error.NoError or k.volume() < 1e-3:
        return None
    r = k.to_mesh()
    return trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False)


def describe(report: dict) -> str:
    """The report as the short plain list a person reads before anything runs."""
    mm = lambda s: " x ".join(f"{v:.1f}" for v in s)
    out = [f"Form: {os.path.basename(report['form']['path'])}, {mm(report['form']['size'])} mm, {report['form']['openings']} openings"]
    parts = {p["id"]: p for p in report["parts"]}
    says = {"on-board": "soldered on a board, comes with it", "fastener": "a fastener, not placed", "cable": "a cable, not placed", "printed": "part of what gets designed",
            "consumable": "used up in assembly, not placed", "tool": "a tool"}
    quiet = {}
    out.append(f"The list, {len(report['lines'])} lines:")
    for r in report["lines"]:
        if r["became"]:
            ps = [parts.get(i) or next((p for p in report["parts"] if p["id"].startswith(i)), None) for i in r["became"]]
            p = ps[0]
            kg = p and (p["figures"].get("mass") or {}).get("value")
            got = f"{', '.join(r['became'])}: {p['kind']}" + (f", {mm(p['size'])} mm" if p.get("size") else "") + (f", {1e3 * kg:.3g} g" if kg else "") if p else ", ".join(r["became"])
        elif r["role"] in says and not r.get("left"):
            quiet.setdefault(r["role"], []).append(r)
            continue
        else:
            got = r.get("left") or f"{r['role']}: {r['why']}"
        out.append(f"  {r['n']}. {r['name']} -> {got}")
    for role, rs in quiet.items():
        out.append(f"  {len(rs)} {says[role]}: " + ", ".join(str(r["name"]) for r in rs[:6]) + (f" and {len(rs) - 6} more" if len(rs) > 6 else ""))
    rest = [(t, w) for _, t, w in report.get("skipped", []) if t.strip(" |-:") and "header" not in w]
    if rest:
        out.append(f"  {len(rest)} rows are not parts: " + "; ".join(f"{t} ({w})" for t, w in rest[:6]))
    out += [f"Plugged together: {r['part']} on {r['on']} by {', '.join(a for a, _ in r['by'])}, {r['height']}" for r in report.get("stacks") or [] if r.get("on")]
    if report["assumed"]:
        out.append(f"Assumed, {len(report['assumed'])}:")
        out += list(dict.fromkeys(f"  {a['what']} = {a['value']}: {a['from']}" for a in report["assumed"]))
    op = report["openings"]
    if op.get("matched"):
        out.append("Openings: " + "; ".join(f"{m['opening']} <- {m['part']}'s {m['mouth']}" for m in op["matched"]))
    if op.get("notRead"):
        out.append("Openings: " + op["notRead"])
    same = {}
    for p in op["proposed"]:
        same.setdefault((p["part"], mm(p["size"]), f", cut on {p['cut']['face']}" if p.get("cut") else ", not cut"), []).append(p["mouth"])
    out += [f"  proposed: {size} mm for {part}'s {', '.join(ms)}{cut}" for (part, size, cut), ms in same.items()]
    for head, blocks in (("Needed before it can be placed", True), ("Would help, not needed", False)):
        ms = [m for m in report["missing"] if m["blocks"] is blocks]
        if ms:
            out.append(f"{head}, {len(ms)}:")
            for m in ms:
                out.append(f"  {m['id']}: {m['ask']} ({m['why']})" + (f" Offered: {m['offer']}, {m['offerFrom']}." if "offer" in m else ""))
    out += list(dict.fromkeys(f"Note: {n}" for n in report["notes"]))
    if report.get("lint"):
        out.append("The brief is not sound: " + "; ".join(f"{x.get('path', '')} {x.get('message', '')}" for x in report["lint"]))
    if not report["ready"] and not report.get("lint"):
        out.append("Stopped here. Answer with --answer ID=VALUE, or take what is offered with --accept ID.")
    return "\n".join(out)
