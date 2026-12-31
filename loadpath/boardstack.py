"""Boards that plug onto each other, as one rigid stack: a list that says "plugs onto the 40-pin header" gives the place where the connectors mate.

    parts, rows = stack(parts, texts, room=(51.2, 99.2, 130.1), ask=ask)    # texts: {part id: its line's words}

A HAT on its Pi is one body with a dozen ports, and a form's openings can only be given to them when it is known where one board stands on
the other. The list says that it plugs on (`ONTO`, `KINDS`); where is read off the two parts (`partrecord.Mate` and their mouths), never supposed:

- **a pin header and its socket**: every contact of the smaller one on a contact of the other, pin 1 on pin 1 where both say which it is. The
  socket's open end rests on the header's insulator: that is the mated height, and its figures are the two parts' own.
- **plugs into ports**: each plug in a port of its kind, all of them at once, within `OFF` mm across. How far in is read off the bodies: until a
  plug's shoulder comes to its port or anything else of the two boards touches, whichever is first.

What is left open is settled only by what cannot be otherwise: a way round in which the boards run into each other, or in which the stack is
bigger than the form, is out, and a board the list calls a HAT lies over its Pi as the HAT drawing has it. Where two ways are left, or
none, or nothing of the two mates, it is a question (`ask`), with the ways to choose from.

A stacked part has `on` its host and its solid, mouths and mates in the host's frame. Ports that are plugged together are no longer ports.

Checked on the Ubo Pod's three boards (loadpath/evals/interiors/ubo.py, whose poses were found by hand from the maker's housing): tests/test_boardstack.py.
"""
from __future__ import annotations

import dataclasses
import re
from itertools import product as ways

import numpy as np

from .partrecord import Figure, Mate
from .portopenings import _face

__all__ = ["stack", "plugs_on", "poses"]

OFF = 0.6           # mm a plug may be off its port's middle across, or a contact off its fellow (0.3): two drawings' worth of error
TOUCH = 0.05        # mm^3 of overlap that is a touch
CLASH = 1.0         # mm^3 two boards on one host may overlap: their parts are boxes and hulls, a tenth of a millimetre either way
PIN = 6.0           # mm a 2.54 mm header's pins stand over its insulator (kicad.py's header)
GRIP = 3.0          # mm of pin or plug that has to be in for it to hold
BOARDS = ("board", "dev-board", "pcb")
HAT = Figure("over the Pi", "standard", "HAT board mechanical specification, the header along one long edge and the board over the Pi "
                                        "(https://github.com/raspberrypi/hats/blob/master/hat-board-mechanical.pdf, read 2026-12-31)")
ONTO = re.compile(r"\b(?:plugs?|plugged|plugging|stacks?|stacked|piggy-?backs?|sits?|mounts?|mounted)\s+(?:directly\s+|right\s+)?(?:on\s+top\s+of|on\s*to|in\s*to|on|in|atop)\s+"
                  r"(?P<what>[^,;()]*)", re.I)
KINDS = re.compile(r"(?<![a-z])(p?hat\+?|bonnet|shield|feather\s?wing|pi\s?cowbell)(?![a-z])", re.I)
_PINS = re.compile(r"header|\bpins?\b|gpio|\bhat\b", re.I)
_PORTS = re.compile(r"\bports?\b|jacks?\b|usb|hdmi", re.I)
_STRONG = re.compile(r"plug|piggy", re.I)
_PLAIN = set("the a an its of on to and board boards pcb main side top bottom front back header headers pin pins port ports model rev socket sockets connector connectors".split())


def plugs_on(text) -> str | None:
    """What a line says its board plugs onto ("the 40-pin header"), "" where it only says it is a board made for that (a HAT), or None."""
    text = str(text or "")
    for m in ONTO.finditer(text):
        lead, clause = re.match(r"(.*[,;:(])?(.*)$", text[:m.start()], re.S).groups()
        if lead and set(re.findall(r"[a-z0-9]+", clause.lower())) - {"that", "which", "it", "and", "this", "board"}:
            continue                                                   # "Main board, battery plugs into J3": the battery does
        if _STRONG.search(m.group(0)) or _PINS.search(m.group("what")):
            return m.group("what").strip()
    return "" if KINDS.search(text) else None


def _v(face):
    v = np.zeros(3)
    v["xyz".index(face[1])] = -1.0 if face[0] == "-" else 1.0
    return v


def _solid(part):
    """A part's body as one manifold."""
    import manifold3d as m3
    s = part.solid
    if isinstance(s, m3.Manifold):
        return s
    ks = [m3.Manifold(m3.Mesh(np.asarray(b.vertices, np.float32), np.asarray(b.faces, np.uint32))) for b in s.split(only_watertight=False)]
    return m3.Manifold.batch_boolean([k for k in ks if k.status() == m3.Error.NoError and k.volume() > 0], m3.OpType.Add)


def _prism(face, centre, outline, out, inn, grow=0.0):
    """The solid over an outline, from `out` mm outside `centre` to `inn` inside it."""
    import manifold3d as m3
    from shapely.geometry import Polygon
    k, s = "xyz".index(face[1]), -1.0 if face[0] == "-" else 1.0
    u, v = [i for i in range(3) if i != k]
    p = Polygon(np.asarray(outline, float)).buffer(0)
    q = np.asarray((p.buffer(grow) if grow else p).exterior.coords)[:-1]
    if 0.5 * float(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) < 0:
        q = q[::-1]
    from .m3dcompat import cross_section
    lo = centre[k] - inn if s > 0 else centre[k] - out
    T = np.zeros((3, 4))
    T[u, 0] = T[v, 1] = T[k, 2] = 1.0
    T[u, 3], T[v, 3], T[k, 3] = centre[u], centre[v], lo
    return m3.Manifold.extrude(cross_section([q], "positive"), float(out + inn)).transform(T)


def _place(k, R, t):
    return k.transform(np.hstack([R, np.asarray(t, float).reshape(3, 1)]))


@dataclasses.dataclass
class _Pose:
    turn: np.ndarray
    move: np.ndarray
    by: list                    # [(the host's id for it, the guest's)]
    how: str                    # the mated height, in words
    source: Figure
    off: float                  # mm, the worst contact off its fellow across the joint
    sockets: list = dataclasses.field(default_factory=list)     # the host's mouths that are taken
    plugs: list = dataclasses.field(default_factory=list)       # the guest's own


def _joined(mates):
    """A board's headers one by one, and those whose ends are level as one (a Pico's two rows)."""
    hs = [m for m in mates if m.kind == "header" and m.pins]
    out = list(hs)
    for f in {m.face for m in hs}:
        k = "xyz".index(f[1])
        same = [m for m in hs if m.face == f and abs(m.at[k] - hs[0].at[k]) < 0.3]
        if len(same) > 1:
            pins = [p for m in same for p in m.pins]
            one = [m.pin1 for m in same if m.pin1]
            out.append(Mate("+".join(m.id for m in same), "header", f, (0.5 * (np.min(pins, axis=0) + np.max(pins, axis=0))).tolist(), same[0].male, pins,
                            one[0] if len(one) == 1 else None, same[0].source))
    return out


def _on_pins(h, g):
    """Every way two headers go together: [(turn, move, off)]."""
    from scipy.spatial import cKDTree

    from .placement import rotations
    A, B = np.asarray(h.pins, float), np.asarray(g.pins, float)
    out = []
    for R in rotations("any"):
        if not np.allclose(R @ _v(g.face), -_v(h.face)):
            continue
        Q = B @ R.T
        few, many, s = (Q, A, 1.0) if len(Q) <= len(A) else (A, Q, -1.0)
        tree = cKDTree(many)
        tries = [np.asarray(h.pin1, float) - R @ np.asarray(g.pin1, float)] if h.pin1 and g.pin1 else [s * (p - few[0]) for p in many]
        for t in tries:
            d, j = tree.query(few + s * t)
            if d.max() <= OFF / 2 and len(set(j.tolist())) == len(few):
                t = t + s * (many[j] - few - s * t).mean(axis=0)
                k = "xyz".index(h.face[1])
                t[k] = h.at[k] - (R @ np.asarray(g.at, float))[k]
                if not any(np.allclose(R, q[0]) and np.allclose(t, q[1], atol=0.3) for q in out):
                    out.append((R, t, float(tree.query(few + s * t)[0].max())))
    return out


def _into_ports(host, guest):
    """Every way a board's plugs go into another's ports, all of them at once: [(turn, move across, off, [(host's mouth, guest's plug)])], most plugs first."""
    from .placement import rotations
    plugs = [m for m in guest.mates if m.male and m.kind != "header"]
    out = []
    for face in {m.face for m in plugs}:
        mine = [m for m in plugs if m.face == face]
        # a plug the file does not call one: a connector on the same side that goes in with those that are
        more = [m for m in guest.mouths if m.face == face and m.connector]
        for R in rotations("any"):
            to = R @ _v(face)
            ports = [m for m in host.mouths if m.use == "plug" and np.allclose(_v(m.face), -to)]
            if not ports:
                continue
            flat = np.abs(to) < 0.5
            first = [p for p in ports if p.connector == mine[0].kind]
            for p0 in first:
                t0 = np.asarray(p0.centre, float) - R @ np.asarray(mine[0].at, float)
                pairs, sure = [], True
                for g in mine + more:
                    at, kind = np.asarray(g.at if isinstance(g, Mate) else g.centre, float), g.kind if isinstance(g, Mate) else g.connector
                    near = [(float(np.abs(np.asarray(p.centre) - R @ at - t0)[flat].max()), p) for p in ports if p.connector == kind and all(p is not q for q, _ in pairs)]
                    d, p = min(near, key=lambda q: q[0], default=(np.inf, None))
                    if d <= OFF:
                        pairs.append((p, g))
                    elif isinstance(g, Mate):
                        sure = False
                if not sure:
                    continue
                ds = np.array([np.asarray(p.centre, float) - R @ np.asarray(g.at if isinstance(g, Mate) else g.centre, float) for p, g in pairs])
                t = ds.mean(axis=0)
                off = float(np.abs(ds - t)[:, flat].max())
                if off <= OFF and not any(np.allclose(R, q[0]) and np.allclose(t[flat], q[1][flat], atol=0.3) for q in out):
                    out.append((R, t, off, pairs))
    most = max((len(q[3]) for q in out), default=0)
    return [q for q in out if len(q[3]) == most]


def _home(G, H, R, t, way, far, free=0.0):
    """How far along `way` (into the host) G goes from t before it touches H, up to `far` mm; None where it cannot even start. `free`: from where it starts."""
    over = lambda d: (_place(G, R, t + way * d) ^ H).volume() > TOUCH
    if over(free):
        return None
    a, b = free, free
    while b < far:
        b = min(b + 0.5, far)
        if over(b):
            while b - a > 0.02:
                m = 0.5 * (a + b)
                a, b = (a, m) if over(m) else (m, b)
            return a
        a = b
    return far


def poses(host, guest, others=(), words="") -> tuple:
    """([_Pose], [why a way was left out]) of `guest` on `host`, both in their own frames; `others` are parts already on the host, in its frame."""
    import manifold3d as m3
    H, G = _solid(host), _solid(guest)
    out, no = [], []
    pins, ports = bool(_PINS.search(words)), bool(_PORTS.search(words))
    heads = [] if ports and not pins else [(h, g) for h, g in ways(_joined(host.mates), _joined(guest.mates)) if h.male != g.male]
    whole = [(h, g) for h, g in heads if len(h.pins) == len(g.pins)]                      # a 16-way socket fits on a 40-pin header too; the 40-way one is its own
    for h, g in whole or heads:
        up = _v(h.face)
        rest = H - _prism(h.face, h.at, _under(h), 40.0, 0.0) if h.male else H           # its pins are in the socket, drawn with their holes or not
        for R, t, off in _on_pins(h, g):
            got = _home(G, rest, R, t + up * (PIN - GRIP), -up, PIN - GRIP)
            if got is None:
                n = (_place(G, R, t) ^ rest)
                b = np.array(n.bounding_box()).reshape(2, 3)
                no.append(f"{_side(host, guest, R, t)}, it runs into what stands on {host.name} at {', '.join(f'{v:.0f}' for v in b.mean(axis=0))}")
                continue
            lift = PIN - GRIP - got
            if lift < 0.03:
                lift = 0.0
            src = [s for s in (h.source, g.source) if s is not None]
            kind = "assumed" if any(s.kind == "assumed" for s in src) else "cad"
            how = f"the socket's end on the header's insulator{f', less {lift:.2f} mm where the boards touch first' if lift else ''}"
            out.append(_Pose(R, t + up * lift, [(h.id, g.id)], how, Figure(None, kind, f"pin on pin; {how}: " + "; ".join(s.ref for s in src if s.ref)), off))
    if not pins or ports:
        for R, t, off, pairs in _into_ports(host, guest):
            up = _v(pairs[0][0].face)
            k = "xyz".index(pairs[0][0].face[1])
            rest, inn, far = H, [], []
            for p, g in pairs:
                at = np.asarray(g.at if isinstance(g, Mate) else g.centre, float)
                tip = (R @ at + t - np.asarray(p.centre))[k] * -up[k]                     # mm its tip is in at t
                inn.append(tip)
                rest = rest - _prism(p.face, p.centre, p.outline, 40.0, 20.0)
                # its shoulder: the first of the guest's body behind the tip that is wider than the port, about the plug's own axis
                axis = np.where(np.abs(up) > 0.5, np.asarray(p.centre), R @ at + t)
                ring = _prism(p.face, axis, p.outline, 40.0, 20.0, 0.45) - _prism(p.face, axis, p.outline, 41.0, 21.0, 0.15)
                body = _place(G, R, t + up * tip) ^ ring                                  # the tip at the port's mouth
                far.append(float((np.array(body.bounding_box()).reshape(2, 3)[0 if up[k] > 0 else 1][k] - p.centre[k]) * up[k]) if body.volume() > TOUCH else np.inf)
            inn = np.array(inn)
            start = t + up * inn.max()                                                    # the longest plug's tip at its port
            most = float(min(f + (inn.max() - i) for f, i in zip(far, inn)))
            got = _home(G, rest, R, start, -up, min(most, 40.0))
            inside = [] if got is None else [got - (inn.max() - i) for i in inn]
            names = ", ".join(p.connector for p, _ in pairs)
            if got is None or min(inside) < GRIP:
                no.append(f"{_side(host, guest, R, t)}, the boards touch before the plugs ({names}) are in" + (f": {min(inside):.1f} mm" if inside else ""))
                continue
            stop = "a plug's shoulder is at its port" if got >= most - 0.05 else "the boards touch"
            how = f"pushed in until {stop}: " + ", ".join(f"{p.id} {d:.1f} mm" for (p, _), d in zip(pairs, inside))
            soft = [p.source for p, _ in pairs if p.source is not None and p.source.kind == "assumed"]
            out.append(_Pose(R, start - up * got, [(p.id, g.id) for p, g in pairs], how, Figure(None, "assumed" if soft else "cad", how + (f"; {soft[0].ref}" if soft else "")), off,
                             [p.id for p, _ in pairs], [g.id for _, g in pairs]))
    # what is on the host already: which went on first is not known, so only where both end up counts
    left = []
    for q in out:
        here = [dataclasses.replace(m, face=_face(q.turn @ _v(m.face)), at=q.turn @ np.asarray(m.at, float) + q.move, pins=(np.asarray(m.pins, float) @ q.turn.T + q.move).tolist())
                for m in guest.mates if m.pins and not m.male]
        hit = []
        for p in others:
            v, also = _clash(_place(G, q.turn, q.move) ^ _solid(p), here + [m for m in p.mates if m.pins and not m.male])
            if v > CLASH:
                hit.append(f"it and {p.name} would overlap by {v:.1f} mm^3")
            elif also:
                q = dataclasses.replace(q, how=f"{q.how}; and {also} of its and {p.name.split(',')[0]}'s contacts are in each other")
        if hit:
            no.append(f"{_side(host, guest, q.turn, q.move)}, {'; '.join(hit)}")
        else:
            left.append(q)
    return left, no


def _under(m, grow=1.3):
    """The outline of a header's contacts about its middle, [u, v] across the way it faces."""
    k = "xyz".index(m.face[1])
    P, c = np.delete(np.asarray(m.pins, float), k, axis=1), np.delete(np.asarray(m.at, float), k)
    (a, b), (d, e) = P.min(axis=0) - grow - c, P.max(axis=0) + grow - c
    return [[a, b], [d, b], [d, e], [a, e]]


def _clash(o, sockets):
    """(mm^3 of an overlap of two boards that is one, how many contacts are in each other). A pin drawn a little fatter than its hole is a joint of the
    two, not a clash: slivers inside a header socket's own open end, a twentieth of it at most, are pins."""
    also = 0
    for m in sockets if o.volume() > 0 else ():
        box = _prism(m.face, np.asarray(m.at, float), _under(m), 0.0, 10.0)
        inside = o ^ box
        if 0 < inside.volume() < 0.05 * box.volume():
            also += sum(k.volume() > 0.01 for k in inside.decompose())
            o = o - box
    return o.volume(), also


def _box(part, R=np.eye(3), t=np.zeros(3)):
    b = part.solid.bounds if hasattr(part.solid, "bounds") else np.array(part.solid.bounding_box()).reshape(2, 3)
    c = np.array(list(ways(*np.asarray(b).T))) @ np.asarray(R).T + t
    return np.array([c.min(axis=0), c.max(axis=0)])


def _side(host, guest, R, t):
    """Which way round, in words a person can check: where the board lies from the one it is on."""
    d = _box(guest, R, t).mean(axis=0) - _box(host).mean(axis=0)
    k = int(np.argmax(np.abs(d) * (1, 1, 0.2)))
    return f"with it over the {'+' if d[k] > 0 else '-'}{'xyz'[k]} side of {host.name}" if abs(d[k]) > 2 else f"with it in the middle of {host.name}"


def _over(host, guest, R, t):
    """How much of the smaller board's box lies over the other's."""
    a, b = _box(host)[:, :2], _box(guest, R, t)[:, :2]
    both = np.prod(np.maximum(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]), 0))
    return float(both / min(np.prod(np.ptp(a, axis=0)), np.prod(np.ptp(b, axis=0))))


def _moved(part, q, host):
    """A part in its host's frame, less the ports that are plugged in."""
    import manifold3d as m3

    from .portopenings import _turned
    R, t = q.turn, q.move
    if isinstance(part.solid, m3.Manifold):
        s = _place(part.solid, R, t)
    else:
        s = part.solid.copy()
        s.apply_transform(np.vstack([np.hstack([R, t.reshape(3, 1)]), [0, 0, 0, 1]]))
    at = lambda p: np.round(R @ np.asarray(p, float) + t, 4).tolist()
    mouths = []
    for m in part.mouths:
        if m.id not in q.plugs:
            face, _, o = _turned(m, R)
            mouths.append(dataclasses.replace(m, face=face, centre=at(m.centre), outline=np.round(o, 4).tolist()))
    mates = [dataclasses.replace(m, face=_face(R @ _v(m.face)), at=at(m.at), pins=[at(p) for p in m.pins], pin1=at(m.pin1) if m.pin1 else None)
             for m in part.mates if m.id not in {i for _, g in q.by for i in g.split("+")}]
    comp = {k: v for k, v in part.component.items() if k not in ("mount", "rotate", "ports")}            # what it is plugged onto holds it
    if part.component.get("ports"):
        comp["ports"] = [{**p, "at": at(p["at"]), "direction": _face(R @ _v(p["direction"]))} for p in part.component["ports"] if isinstance(p.get("direction"), str)]
    fig = Figure(f"on {host.id} by {', '.join(a for a, _ in q.by)}" if q.by else f"on {host.id}", q.source.kind, q.source.ref)
    return dataclasses.replace(part, solid=s, mouths=mouths, mates=mates, component=comp, on=host.id, figures={**part.figures, "stacked": fig})


def _hosts(guest, words, parts):
    """The parts it could be on: those its line names, else every other board with something to plug into."""
    can = [p for p in parts if p is not guest and p.on is None and p.solid is not None and (p.mates or p.mouths) and (p.kind in BOARDS or p.mates)]
    said = set(re.findall(r"[a-z0-9]+", words.lower())) - _PLAIN
    named = [p for p in can if said & (set(re.findall(r"[a-z0-9]+", p.name.lower().split(",")[0])) - _PLAIN)]
    return named or can


def stack(parts, texts, room=None, ask=None) -> tuple:
    """(parts, rows): each board whose line says that it plugs onto another put there, in the other's frame with `on` set, and a row for each such
    line: {part, on, by, height, off, from} or {part, open: why}.

    texts: {part id: its line's words}. room: the form's outside, mm along its three axes. ask(id, what, why, question, offer, basis) -> an answer or
    None, for what the parts do not settle: "apart" for a board of its own, or the number of one of the ways."""
    parts, rows = list(parts), []
    todo = []
    for p in parts:
        words = plugs_on(texts.get(p.id))
        if words is None or p.on is not None or not (p.kind in BOARDS or p.mates) or (words == "" and p.kind == "dev-board"):
            continue
        todo.append((p.id, words))
    at = lambda i: next(k for k, p in enumerate(parts) if p.id == i)
    for pid, words in todo:
        guest = parts[at(pid)]
        hosts, found, no = _hosts(guest, words, parts), [], []
        for h in hosts:
            if guest.solid is None:
                break
            got, why = poses(h, guest, [p for p in parts if p.on == h.id], words)
            no += why
            for q in got:
                size = np.ptp(np.vstack([_box(p) for p in parts if p is h or p.on == h.id] + [_box(guest, q.turn, q.move)]), axis=0)
                if room is not None and (np.sort(size) > np.sort(room) + OFF).any():
                    no.append(f"{_side(h, guest, q.turn, q.move)}, the stack is {' x '.join(f'{v:.0f}' for v in size)} mm and the form {' x '.join(f'{v:.0f}' for v in room)}")
                else:
                    found.append((h, q))
        settled = list(no)
        if len(found) > 1 and KINDS.search(texts.get(pid) or "") and "hat" in KINDS.search(texts[pid]).group(0).lower() and len({h.id for h, _ in found}) == 1:
            over = [_over(h, guest, q.turn, q.move) for h, q in found]
            if max(over) > 0.8 and sorted(over)[-2] < 0.6:
                h, q = found[int(np.argmax(over))]
                found = [(h, dataclasses.replace(q, source=Figure(None, q.source.kind, f"{q.source.ref}; which way round: {HAT.ref}")))]
        if len(found) != 1:
            can = [f"{i + 1}: on {h.name} by {', '.join(a for a, _ in q.by)}, {_side(h, guest, q.turn, q.move)}" for i, (h, q) in enumerate(found)]
            why = ("nothing says which end of its socket is pin 1, or which of these it is: " + "; ".join(can)) if found else (
                "no way of plugging it on is left: " + "; ".join(no)) if no else (
                f"its line says it plugs onto {words or 'another board'}, and " + ("nothing is known of its connectors" if not guest.mates else
                "nothing on the list has what its connectors go onto" if hosts else "no board on the list is known that it could go onto"))
            what = f"{guest.name}: where it plugs on"
            say = (f"Which way is it on: {', '.join(str(i + 1) for i in range(len(found)))}, or apart?" if found else
                   "Is it the right board, or does it go in apart from the other? A STEP or .kicad_pcb of it with its connectors settles where it sits.")
            v = ask(f"{pid}.onto", what, why, say, "apart", "a board of its own, wherever it fits, not plugged on") if ask else None
            pick = re.match(r"\s*(\d+)\s*$", str(v or ""))
            if not pick or not 0 < int(pick.group(1)) <= len(found):
                if v is not None and str(v).strip().lower() != "apart":
                    raise ValueError(f"{pid}.onto: apart{''.join(f', {i + 1}' for i in range(len(found)))}; got {v!r}")
                rows.append({"part": pid, "open": why, **({"said": str(v)} if v else {})})
                continue
            h, q = found[int(pick.group(1)) - 1]
            found = [(h, dataclasses.replace(q, source=Figure(None, q.source.kind, f"{q.source.ref}; the person said which way round")))]
        h, q = found[0]
        k = at(pid)
        mine = [p for p in parts if p.on == pid]
        parts[k] = _moved(guest, q, h)
        for p in mine:                                                 # what is on it goes with it
            parts[at(p.id)] = _moved(p, dataclasses.replace(q, by=[], plugs=[]), h)
        if q.sockets:
            parts[at(h.id)] = dataclasses.replace(h, mouths=[m for m in h.mouths if m.id not in q.sockets])
        rows.append({"part": pid, "on": h.id, "by": [list(b) for b in q.by], "height": q.how, "off": round(q.off, 2), "turn": q.turn.astype(int).tolist(),
                     "move": np.round(q.move, 3).tolist(), "from": q.source.ref, **({"not": settled} if settled else {})})
    return parts, rows
