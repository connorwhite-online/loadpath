"""
The gaps inside a product, from tolerance chains.

A seat cut to a part's exact size takes about half of the parts made: the
other half came out a little large, or the seat a little small. This module
says how much play each seat needs, and reads a finished product for the three
things that depend on more than one dimension (tolstack.py adds them up):

  seat     one printed part stops the component on both sides: the seat's
           width and the component's size must not meet.
  closure  the component is stopped by two printed parts: both faces are out
           by their own error, and if the play runs out the shell stays open.
  port     where a port ends up in its opening: the opening's edge, the seat,
           the play the board can take up either way, and the port on its board.

    from loadpath.interiorfits import seat_play, product_fits
    seat_play({"id": "battery"}, (25, 20, 4), "pa12", "sls")     # per axis: play to draw, and why
    product_fits(product, base_dir)                               # docs/INTERIOR.md's product file
    python -m loadpath tolstack puck-out/enclosure                # the same, from the command line

Sizes of bought parts vary by what they are (`TOLERANCES`, each with its
source and the day it was read); a component's own `tolerance` replaces them.
A printed face is out by the accuracy of its material and process
(dfm_reference.MATERIALS), or the part's `accuracy`, about a size that is not
the drawn one: printed walls grow into a gap by the process's hole bias
(fits.HOLES, through shells.joint_tolerance as the lips and mounts take it;
0.15 mm for SLS, design-guide figures for holes, assumed to hold for pockets).
`product_fits` takes it off what is drawn; `seat_play` and `side_gap` give the
gap as made, so draw it wider by the bias. A cell's growth
(interiorlayout.swelling) is kept free on top: it is not a tolerance, it comes.

A row is read at its worst case (docs/FIT.md): two tolerances at their limits,
three or more by root sum square. A port first goes as far toward each edge of
its opening as its board can carry it, by any slide and turn that every point
of the board has room for (`reach`), plus what the lip or the screws between
the halves let them shift; a plug whose size is known stands for its socket.

Assumed: turns are small (a corner's path is a straight line); a component
that another one stops finds that one in its drawn place; a screw stands in a
hole of ISO 273's middle series. Checked in tests/test_interiorfits.py on boxes
whose chains are known in closed form, and against 1,000 made at random and
moved by plain geometry: no row that holds is one that count fails.
"""
from __future__ import annotations

import math

import numpy as np

from .tolstack import stack_up

__all__ = ["TOLERANCES", "tolerance_of", "wall_accuracy", "seat_play", "side_gap", "too_tight", "product_fits"]

_XYZ = "xyz"
# the share that runs out when a gap is one standard deviation wide, one in six: past it a gap fails, as in
# interior.py, whose choice this is; products people build ship at 1 to 15% of these figures (docs/TOLERANCES.md)
ONE_SD = 0.5 * math.erfc(1 / math.sqrt(2))
# +- mm of a bought part's size: across it, through its thinnest side, and along its longest where that differs
TOLERANCES = {
    "board": {"across": 0.2, "through": 0.2, "what": "a routed board's outline is +-0.2 mm",
              "from": "https://jlcpcb.com/capabilities/pcb-capabilities", "read": "2026-12-31"},
    "pouch-cell": {"across": 0.5, "through": 0.3, "along": 1.0,
                   "what": "a pouch pack is drawn 53 +-1.0 long, 26.0 +-0.5 wide, 5.0 +-0.3 thick",
                   "from": "LiPol LPHD5026053 drawing, https://e2e.ti.com/cfs-file/__key/communityserver-discussions-components-files/196/LPHD5026053-800mAh-5C.pdf",
                   "read": "2026-12-31"},
    "cylindrical-cell": {"across": 0.2, "through": 0.2, "what": "an 18650 cell is 18.30 +-0.20 by 65.05 +-0.20 mm",
                         "from": "EVE ICR18650-26V specification, 3.x and its drawing", "read": "2026-12-31"},
    "lcd": {"across": 0.2, "through": 0.2, "what": "general tolerance +-0.20 mm on a TFT module's drawing",
            "from": "https://cdn.sparkfun.com/assets/0/2/3/0/c/ZJY200S0800TG01.pdf (search index)", "read": "2026-12-31"},
    "oled": {"across": 0.3, "through": 0.3, "what": "+-0.3 mm unless specified on an OLED module",
             "from": "Crystalfontz CFAL5016A-PY and Raystar data sheets (search index)", "read": "2026-12-31"},
}
# a bare board's thickness: +-10%, or +-0.1 mm under 1 mm (the board source above); thicker than this it carries parts
_BARE_BOARD = 2.4
_WORDS = {"oled": ("oled",), "lcd": ("lcd", "tft", "display", "screen"), "cylindrical-cell": ("18650", "21700", "14500"),
          "board": ("board", "pcb")}


def _kind_of(c: dict) -> tuple[str, str | None]:
    """(TOLERANCES key, what was assumed)."""
    from .interior import _kind

    said, note = _kind(c)
    if said in TOLERANCES:
        return said, note
    words = f"{said or ''} {c.get('id', '')}".lower()
    for k, ws in _WORDS.items():
        if any(w in words for w in ws):
            return k, None if k == "board" else f"read as {k} from its name; say `kind` or `tolerance` to change that"
    return "board", "no `tolerance` given and not a kind with a source: a routed board's taken"


def tolerance_of(c: dict, size) -> tuple[list, str, str | None]:
    """([+- mm along x, y, z], where from, what was assumed) of a component
    `size` mm big, both along the same axes."""
    if c.get("tolerance") is not None:
        return [float(c["tolerance"])] * 3, f"{c.get('id', 'component')}.tolerance, given", None
    size = np.asarray(size, float)
    kind, note = _kind_of(c)
    t = TOLERANCES[kind]
    out = [t["across"]] * 3
    k = int(np.argmin(size))
    if "along" in t:
        out[int(np.argmax(size))] = t["along"]
    out[k] = t["through"]
    if kind == "board" and size[k] <= _BARE_BOARD:
        out[k] = 0.1 * float(size[k]) if size[k] >= 1.0 else 0.1
    return out, f"{t['what']} ({t['from']})", note


def wall_accuracy(material=None, process=None, given=None, size=None) -> tuple[float | None, str]:
    """(+- mm a printed face may be out, where from); None where no figure was published
    (dfm_reference.face_accuracy). `size`: the part's longest side in mm, where it is known."""
    from .dfm_reference import face_accuracy

    if given is not None:
        return float(given), f"+-{float(given):g} mm, given"
    kind = str(process.get("type", "") if isinstance(process, dict) else process or "").lower()
    return face_accuracy(material.get("name") if isinstance(material, dict) else material, kind or None, size)


def _chain(links, need=0.0):
    return stack_up({"links": links, "gap": {"min": need}})


def _faces(walls):
    return [{"id": f"{w[0]}'s face" if len(walls) > 1 else f"seat in {w[0]}", "nominal": 0.0, "tol": _shut(w[1], *w[3:]), "source": w[2]}
            for w in walls]


def _shut(a, bias=0.0):
    """+-a mm, about `bias` mm less than drawn."""
    return [-a - bias, a - bias] if bias else a


def _swell(c, size):
    """(axis, mm) of a cell's growth, or None: interiorlayout.swelling, for a cell by its kind."""
    from .interiorlayout import swelling

    return swelling(c, size)


# held by these a part does not rattle, however wide its seat
_SOFT_HOLDS = ("tape", "glue", "adhesive", "foam", "pad", "solder")


def _bias(process) -> float:
    """mm the process closes of a drawn gap whose faces run up the build."""
    from .fits import _process_of

    holes = _process_of({"process": process})[2] if process else None
    return abs(float((holes or {}).get("bias", 0.0)))


def _loosest(c, a, process) -> float:
    """The most play as made that interior.py's `holding` does not call loose
    (twice the root sum square, read as drawn): inf for a part that is taped,
    glued or on foam, as mounts.py holds a pouch cell."""
    held = c.get("held")
    held = held.get("by") if isinstance(held, dict) else held
    if held in _SOFT_HOLDS or _kind_of(c)[0] == "pouch-cell":
        return math.inf
    t = c.get("tolerance")
    return 2.0 * math.hypot(a, float(t) if t is not None else 0.2) - _bias(process)


def seat_play(c: dict, size, material=None, process=None, accuracy=None, room=None, goal="worst") -> list[dict]:
    """The play to draw round a component, one row per axis of `size`:

      play     total, stop to stop and as made (a drawing adds the process's
               bias): `worst` where that does not rattle past interior.py's
               limit (`_loosest`) or pass `room` ([mm drawn between what
               stands each side], from the layout), else as near it as they
               let it, and `least` at the least. `goal` "rss": `least`
      least    for it to go in by RSS (99.9% of pairs)
      worst    with every dimension at its limit
      closing  where its two stops are in different printed halves: three
               dimensions, so by RSS (docs/FIT.md)
      side     what one stop stands off the part: half of `play` less `growth`
      growth   mm of `play`, `worst` and `closing` that is room for a cell to swell
      contributors, closingContributors   [{id, tol, varianceShare}]
      from     where each number is from; `assumed` when something was

    The room between two stops is one printed dimension less one of the part,
    so wall + part is the whole play at their limits, and each stop has half;
    a stop that stands off by all of it doubles the rattle and is not needed
    for the part to go in. The growth
    goes on the side the cell is not held by. Without a published accuracy for the
    wall each side is interiorlayout's 0.5 mm default, and says so."""
    size = np.asarray(size, float)
    tol, src, note = tolerance_of(c, size)
    a, wsrc = wall_accuracy(material, process, accuracy)
    sw = _swell(c, size)
    rows = []
    for k in range(3):
        g = float(sw[1]) if sw is not None and sw[0] == k else 0.0
        row = {"axis": _XYZ[k], "growth": round(g, 3), "side": 0.5}
        if a is None:
            row.update(play=1.0 + g, least=1.0 + g, worst=None, closing=1.0 + g, contributors=[], closingContributors=[], **{"from": [f"0.5 mm default: {wsrc}"]})
        else:
            part = {"id": c.get("id", "component"), "nominal": 0.0, "direction": -1, "tol": tol[k], "source": src}
            seat = _chain([*_faces([("wall", a, wsrc)]), part], g)
            shut = _chain([*_faces([("one half", a, wsrc), ("the other half", a, wsrc)]), part], g)
            one, two = seat["moveNominal"], shut["moveNominal"]
            by = [[{j: q[j] for j in ("id", "tol", "varianceShare")} for q in rep["contributors"]] for rep in (seat, shut)]
            free = math.inf if room is None or room[k] is None else float(room[k]) - _bias(process)
            play = one["rss"] if goal == "rss" else max(one["rss"], min(one["worst"], _loosest(c, a, process) + g, free))
            row.update(play=round(play, 3), least=round(one["rss"], 3), worst=round(one["worst"], 3), closing=round(two["rss"], 3),
                       side=round(0.5 * (play - g), 3), contributors=by[0], closingContributors=by[1],
                       **{"from": [wsrc, f"+-{tol[k]:g} mm: {src}"]})
        if note:
            row["assumed"] = note
        rows.append(row)
    return rows


def side_gap(c: dict, size, material=None, process=None, goal="worst") -> tuple[list, str]:
    """([mm along x, y, z of `size`'s axes], why): the gap to keep on each
    side of a component, as placement keeps it: half its seat's `play`
    (seat_play; `goal` "rss" where the product has no room for that). A cell's growth is not in it (interiorlayout.swelling reserves
    it). 0.5 mm a side where the wall has no published accuracy or is soft."""
    rows = seat_play(c, size, material, process, goal=goal)
    if rows[0]["worst"] is None:
        return [0.5] * 3, rows[0]["from"][0]
    tol, src, _ = tolerance_of(c, size)
    why = f"half the seat's play {'by RSS' if goal == 'rss' else 'at the worst sizes, or as near as its rattle allows'}: {rows[0]['from'][0]}; +-{', '.join(f'{t:g}' for t in tol)} mm along x, y, z: {src}"
    return [r["side"] for r in rows], why


def too_tight(components: list, placed: dict, material=None, process=None) -> list[dict]:
    """The placed parts with less room between what stands each side of them
    (placement's `why`) than their seats need, before anything is designed:
    [{part, axis, room, need, short, between, say}]. `need` is `seat_play`'s
    `least`, what interior.py asks of the finished product, plus what is left
    for a cell to swell. A brief's `margin` can ask for less than its process
    holds; the layout keeps to it, and this says so. Also the parts whose
    given place is inside the skin (axis None)."""
    by, rows = {c.get("id"): c for c in components}, []
    for cid, v in placed.items():
        c = by.get(cid) or {}
        if not v.get("auto", True) and not c.get("external") and v.get("roomToSkin") is not None and v["roomToSkin"] < -0.05:
            short = -float(v["roomToSkin"])
            rows.append({"part": cid, "axis": None, "room": -round(short, 3), "need": 0.0, "short": round(short, 3), "between": ["skin"],
                         "say": f"{cid}: its given place is {short:.2f} mm inside the skin: move it, or thin the wall there"})
        if not v.get("why") or v.get("bounds") is None or c.get("external"):
            continue
        size = np.ptp(np.asarray(v["bounds"], float), axis=0)
        # its own axes turn with it: `size` is as it lies, so the tolerance is read as it lies too
        rows_ = seat_play(c, size, material, process)
        if rows_[0]["worst"] is None:
            continue
        for k, a in enumerate(_XYZ):
            ends = [v["why"].get(a, {}).get(s) or {} for s in "-+"]
            if any(e.get("gap") is None for e in ends):
                continue
            room, need = sum(float(e["gap"]) for e in ends), float(rows_[k]["least"])
            if room >= need - 0.02:                      # the gaps are given to 0.01 each
                continue
            tol = {q["id"] == c.get("id", "component"): float(q["tol"]) for q in rows_[k]["contributors"]}
            wall, part, ends = tol[False], tol[True], [e.get("to") for e in ends]
            left, short = room - float(rows_[k]["growth"]), need - room
            holds = math.sqrt(left ** 2 - part ** 2) if left > part else 0.0
            do = (f"Make the outside {short:.2f} mm bigger along {a}, or the wall {short / ends.count('skin'):.2f} mm thinner"
                  if "skin" in ends else f"Move {ends[0]} and {ends[1]} {short:.2f} mm farther apart")
            rows.append({"part": cid, "axis": a, "room": round(room, 3), "need": round(need, 3), "short": round(short, 3), "between": ends,
                         "say": f"{cid}: {room:.2f} mm of room along {a} between {' and '.join(ends)}, {need:.2f} needed (the wall is "
                                f"good to +-{wall:g} mm, the part to +-{part:g}"
                                + (f", and the cell swells {rows_[k]['growth']:.2f}" if rows_[k]["growth"] else "") + f"). {do}"
                                + (f", or use a process that holds +-{holds:.2f} mm" if holds >= 0.02 else
                                   "; a finer process alone will not do, the part's own tolerance takes the room")})
    return rows


# --- a finished product ----------------------------------------------------

def _wall(r, bid):
    b = next(b for b in r.parts if b.id == bid)
    return wall_accuracy(b.d.get("material"), b.d.get("process"), b.d.get("accuracy"), float(np.ptp(b.mesh.bounds, axis=0).max()))


def _closes(r, bid, size, gap=None, hole=None) -> float:
    """mm that two faces of one printed part come closer than drawn, `size` mm
    apart, across axis `gap` or as a hole along axis `hole`; one face has half
    (shells.joint_tolerance: fits.HOLES, a calibrated card or the process's
    own `holeBias`). 0 where the process has none (milled)."""
    from .fits import _process_of
    from .shells import joint_tolerance

    d = next(b for b in r.parts if b.id == bid).d
    pr = d.get("process")
    pr = dict(pr) if isinstance(pr, dict) else {"type": pr}
    if d.get("build") is not None:
        pr.setdefault("buildDirection", d["build"])
    _, build, holes = _process_of({"process": pr, "material": d.get("material")})
    if not holes:
        return 0.0
    # the direction the faces run along: up the build, unless the gap is a floor and a roof
    e = np.eye(3)
    if hole is not None:
        run = e[hole]
    elif build is None or abs(build[gap]) >= 0.7:
        run = e[(gap + 1) % 3]
    else:
        run = build
    return joint_tolerance(holes, build, run, size)["bias"]


def _lowest(u, v, g):
    """Of points (u, v) that may each move no more than g, those that decide
    for a rigid body: a turn's motion is linear in (u, v), so only the
    corners of the convex hull's underside can be the first to touch."""
    from scipy.spatial import ConvexHull, QhullError

    p = np.column_stack([u, v, g])
    if len(p) < 5:
        return p
    # flat or in a line: a lid far above gives the hull its volume, and is not among its lower corners
    mid, high = p[:, :2].mean(axis=0), p[:, 2].max() + 1e3
    try:
        h = ConvexHull(np.vstack([p, [*mid, high]]), qhull_options="Qt")
    except QhullError:
        o = np.lexsort((p[:, 1], p[:, 0]))
        return p[np.unique(np.r_[o[0], o[-1], np.argmin(p[:, 2]), np.argsort(p[:, 2])[:200]])]
    return p[h.vertices[h.vertices < len(p)]]


def _contacts(r, cols, others, size, clamped=False) -> list:
    """[(axis, side, points (u, v, mm free as made))] of a body whose columns
    along axis k are `cols(k)`, against each of `others`. `clamped`: a
    fastener keeps it on the faces it touches, where nothing else would."""
    from .interior import TOUCH, _gaps

    out = []
    printed = {b.id for b in r.parts}
    for k in range(3):
        c = cols(k)
        both = {}
        for side in (-1, 1):
            free = np.full(len(c.cell), np.inf)
            for o in others:
                g = _gaps(c, r.cols(o, k), side)
                shut = 0.5 * _closes(r, o, size[k], gap=k) if o in printed else 0.0
                free = np.minimum(free, np.maximum(g - shut, 0.0))
            both[side] = free
        for side in (-1, 1):
            free = both[side]
            on = np.isfinite(free)
            if not on.any() and clamped:
                on = both[-side] <= TOUCH
                free = np.zeros(len(free))
            if on.any():
                u, v = c.uv(c.cell[on])
                out.append((k, side, _lowest(u, v, free[on])))
    return out


def reach(contacts, at, axis, side) -> float:
    """How far the point `at` of a rigid body can move along an axis before
    its stops hold it, by any slide and turn at once: mm, inf when nothing
    stops it. A linear program over three slides and three (small) turns."""
    from scipy.optimize import linprog

    at = np.asarray(at, float)
    a_ub, b_ub = [], []
    for k, s, p in contacts:
        a, b = (k + 1) % 3, (k + 2) % 3
        rows = np.zeros((len(p), 6))
        rows[:, k] = s
        rows[:, 3 + a] = s * (p[:, 1] - at[b])               # (turn x arm) along k
        rows[:, 3 + b] = -s * (p[:, 0] - at[a])
        a_ub.append(rows)
        b_ub.append(p[:, 2])
    if not a_ub:
        return math.inf
    c = np.zeros(6)
    c[axis] = -side
    far = 50.0
    got = linprog(c, np.vstack(a_ub), np.concatenate(b_ub), bounds=[(-far, far)] * 3 + [(-0.3, 0.3)] * 3, method="highs")
    if got.status != 0 or -got.fun > 0.9 * far:
        return math.inf
    return max(float(-got.fun), 0.0)


def _row(subject, kind, links, need=0.0, eased=False, plays=(), **more):
    """A gap's verdict. `links` are what its tolerances do to it, `plays`
    [(id, back, toward)] what may lie anywhere: used up whole for the worst
    case, spread evenly for the share that does not fit."""
    used = sum(p[2] for p in plays)
    tol = [dict(q) for q in links]
    tol[0]["nominal"] = tol[0]["nominal"] - used
    worst = _chain(tol, need)
    spread = _chain([*links, *({"id": q, "nominal": 0.0, "direction": -1, "tol": [-back, to], "distribution": "uniform",
                                "source": "read off the product: it may lie anywhere between its stops"} for q, back, to in plays)], need)
    # three or more independent dimensions are read as a root sum square, fewer at their limits (docs/FIT.md)
    several = sum(1 for q in worst["contributors"] if q["tol"] > 0) >= 3
    way = "rss" if several else "worst"
    holds = worst["moveNominal"][way] <= 1e-3                  # drawings are rounded to a micron
    share = spread["monteCarlo"]["outside"]
    verdict = "holds" if holds else "tight" if eased or share <= ONE_SD else "fails"
    takes = [{"id": q["id"], "tol": q["tol"], "uses": q["tol"] + max(-q["bias"] * q["sensitivity"], 0.0), "source": q["source"]}
             for q in worst["contributors"]]
    takes += [{"id": q, "tol": 0.0, "uses": to, "source": "read off the product, any slide and turn"} for q, _, to in plays]
    takes.sort(key=lambda q: -q["uses"])
    return {"subject": subject, "kind": kind, "case": "worst", "drawn": spread["nominal"], "left": worst[way]["range"][0] - need,
            "read": f"root sum square of {len(worst['contributors'])}" if several else "every size at its limit",
            "rss": worst["rss"]["range"], "worst": worst["worst"]["range"], "short": share, "verdict": verdict,
            "atWorst": worst["moveNominal"]["worst"] <= 1e-3, "add": worst["moveNominal"][way], "addWorst": worst["moveNominal"]["worst"],
            "most": {k: takes[0][k] for k in ("id", "uses")}, "contributors": takes, **more}


def _unread(subject, kind, why):
    return {"subject": subject, "kind": kind, "verdict": "unmeasured", "why": why}


def _seats(r, travel, only=None) -> list:
    """Every component (or `only` one) along every axis it is stopped on both sides."""
    from .interior import _declared, _held

    rows = []
    printed = {b.id for b in r.parts}
    fastened = {b.id for b in r.parts if _held(b)}
    for g in [only] if only else r.groups:
        c = r.comps[g].d
        size = np.ptp(np.asarray(r.box(g)), axis=0)
        tol, src, note = tolerance_of(c, size)
        # what grows is the cell, not what is fitted to it
        sw = _swell(c, np.ptp(r.comps[g].mesh.bounds, axis=0))
        for k in range(3):
            name = f"{g} along {_XYZ[k]}"
            lo, hi = travel[g]["-" + _XYZ[k]], travel[g]["+" + _XYZ[k]]
            if not (math.isfinite(lo["gap"]) and math.isfinite(hi["gap"])):
                continue                                  # open on a side: nothing pinches it
            stops = list(dict.fromkeys((lo["by"], hi["by"])))
            walls, links, bad = [s for s in stops if s in printed], [], None
            closes = {s: sum(0.5 * _closes(r, s, size[k], gap=k) for q in (lo, hi) if q["by"] == s) for s in walls}
            for s in walls or [r.parts[0].id]:            # between two components: their own seat's error
                a, why = _wall(r, s)
                if a is None:
                    bad = f"{s}: {why}; give `accuracy` (+- mm)"
                else:
                    links.append((s, a, why, closes.get(s, 0.0)))
            if bad:
                rows.append({**_unread(name, "seat", bad), "part": g, "axis": k})
                continue
            links = _faces(links)
            for s in stops:
                if s not in printed:
                    q, qs, _ = tolerance_of(r.comps[s].d, np.ptp(np.asarray(r.box(s)), axis=0))
                    links.append({"id": s, "nominal": 0.0, "direction": -1, "tol": q[k], "source": qs})
            links.append({"id": g, "nominal": 0.0, "direction": -1, "tol": tol[k], "source": src})
            links[0]["nominal"] = max(lo["gap"], 0.0) + max(hi["gap"], 0.0)
            grow = float(sw[1]) if sw is not None and sw[0] == k else 0.0
            more = {"between": stops, "growth": grow} if grow else {"between": stops}
            if any(closes.values()):
                more["closes"] = round(sum(closes.values()), 3)
            if note:
                more["assumed"] = note
            # a part glued or screwed down was fitted by hand, and a cover's fastener pulls it onto the part
            eased = bool(_declared(r, g)) or (len(walls) > 1 and bool(fastened & set(walls)))
            rows.append(_row(name, "closure" if len(walls) > 1 else "seat", links, grow, eased, part=g, axis=k, **more))
    return rows


def _round_port(r, k, box, reach=3.0) -> list:
    """The printed parts with material beside a port, across its axis k."""
    lo, hi = np.array(box[0], float), np.array(box[1], float)
    out = []
    a, b = (k + 1) % 3, (k + 2) % 3
    for p in r.parts:
        pc = r.cols(p.id, k)
        u, v = pc.uv(pc.cell)
        near = ((u > lo[a] - reach) & (u < hi[a] + reach) & (v > lo[b] - reach) & (v < hi[b] + reach)
                & (pc.hi > lo[k] - reach) & (pc.lo < hi[k] + reach))
        # beside it, not behind it: what a plug's line crosses is the opening's own part
        if near.any() and (pc.hi[near].max() >= hi[k] - 0.5 or pc.lo[near].min() <= lo[k] + 0.5):
            out.append(p.id)
    return out


def plug_of(b) -> dict | None:
    """{"wide", "thin", "round"} of the plug a port takes (connectors.CONNECTORS):
    what its `connector` says, or a USB-C by its name."""
    from .connectors import CONNECTORS

    kind = b.d.get("connector")
    if not kind and any(w in b.id.lower().replace("-", "").replace("_", "") for w in ("usbc", "typec")):
        kind = "usb-c"
    size = (CONNECTORS.get(kind) or {}).get("plug")
    # a USB-C shell's narrow ends are half circles; the others are taken square
    return {**size, "round": kind == "usb-c"} if size else None


def edges(r, i, k, s, face, wall, centre, mouth=False, plug=None) -> dict | None:
    """{"+y": mm, ...} from a port to the edge of its opening, across the axis
    `k` it faces along (`s` 1 or -1): read line by line on the shapes, not on
    the grid's cells. `wall`: (from, to) of the opening's edge along k;
    `centre`: a point in the opening; `mouth`: from the hole in the port's
    face instead of its outline. `plug`: its size, where it is known: that is
    what has to go through, not the socket's shell. None where a line finds no edge."""
    out = {}
    if plug:
        a, b = (q for q in range(3) if q != k)
        lo, hi = {}, {}
        for q in (a, b):
            c = r.cols(i, q)
            u, v = c.uv(c.cell)
            near = s * (face - (u if (q + 1) % 3 == k else v)) < 0.3
            lo[q], hi[q] = c.lo[near].min(), c.hi[near].max()
        wide = max((a, b), key=lambda q: hi[q] - lo[q])
        at = {q: (0.5 * (lo[q] + hi[q]), 0.5 * plug["wide" if q == wide else "thin"]) for q in (a, b)}
    for ax in range(3):
        if ax == k:
            continue
        line = 3 - k - ax                                    # the lines run along ax, one for each step of `line`
        c = r.cols(i, ax)

        def where(cols):
            u, v = cols.uv(cols.cell)
            return (u, v) if (ax + 1) % 3 == k else (v, u)  # (along k, along line)

        dk, dl = where(c)
        near = s * (face - dk) < 0.3
        port: dict = {}
        for w, a, b in zip(np.round(dl[near] / c.h).astype(int), c.lo[near], c.hi[near]):
            port.setdefault(w, []).append((a, b))
        ends = {}
        if plug:
            m, half = at[line]
            port = {w: () for w in range(math.ceil((m - half) / c.h), math.floor((m + half) / c.h) + 1)}
        for w, runs in port.items():
            if plug:
                half = at[ax][1]
                if plug["round"]:
                    rad, t = 0.5 * plug["thin"], w * c.h - at[line][0]
                    half = half - rad + math.sqrt(max(rad ** 2 - t ** 2, 0.0)) if ax == wide else \
                        math.sqrt(max(rad ** 2 - max(abs(t) - (at[line][1] - rad), 0.0) ** 2, 0.0))
                ends[w] = at[ax][0] - half, at[ax][0] + half
            elif mouth:
                below, above = [b for _, b in runs if b <= centre[ax]], [a for a, _ in runs if a >= centre[ax]]
                if not below or not above:
                    continue                                 # the rim beside the mouth
                ends[w] = max(below), min(above)
            else:
                ends[w] = min(a for a, _ in runs), max(b for _, b in runs)
        lo, hi = {}, {}
        for p in r.parts:
            pc = r.cols(p.id, ax)
            ek, el = where(pc)
            on = (ek > wall[0]) & (ek < wall[1])
            for w, a, b in zip(np.round(el[on] / pc.h).astype(int), pc.lo[on], pc.hi[on]):
                if w in ends:
                    mid = 0.5 * (ends[w][0] + ends[w][1])
                    if b <= mid:
                        lo[w] = max(lo.get(w, -math.inf), b)
                    elif a >= mid:
                        hi[w] = min(hi.get(w, math.inf), a)
                    else:
                        return None                          # material across the port itself
        both = [w for w in ends if w in lo and w in hi]
        if not both:
            return None
        out["-" + _XYZ[ax]] = min(ends[w][0] - lo[w] for w in both)
        out["+" + _XYZ[ax]] = min(hi[w] - ends[w][1] for w in both)
    return out


def _screw_play(helds) -> float | None:
    """mm a part can shift on the screws it says hold it: half the clearance
    of the tightest, in a hole of ISO 273's middle series (assumed: the drawn
    hole is not read)."""
    from .fits import BOLT_HOLES

    sizes = [str(q.get("size", "")).upper() for h in helds if isinstance(h, dict) for q in h.get("screws") or []]
    return min((0.5 * (BOLT_HOLES[d][1] - float(d[1:])) for d in sizes if d in BOLT_HOLES), default=None)


def _joint_play(r, holder, other, at, ax, side) -> tuple[float | None, str]:
    """(mm, what it is) that `holder` can shift against `other` at a point,
    both closed: the play of the lip between them, or a screw's hole."""
    from .interior import _held

    a, b = (next(q for q in r.parts if q.id == i) for i in (holder, other))
    size = np.ptp(a.mesh.bounds, axis=0)
    fast = [q.d.get("held") for q in (a, b) if _held(q)]
    lip = reach(_contacts(r, lambda k: r.cols(holder, k), [other], size, clamped=bool(fast)), at, ax, side)
    best = (lip, f"play of {holder} in {other}") if math.isfinite(lip) else (None, "")
    c = _screw_play(fast)
    if c is not None and (best[0] is None or c < best[0]):
        best = (c, "play of a screw in its clearance hole")
    return best


def grip_room(r, k, b) -> float:
    """mm a side a plug's overmould needs in the hole round port `b`, which faces along axis k: portshape.grip_gap, on the finished parts."""
    near = (_round_port(r, k, b.mesh.bounds) or [p.id for p in r.parts])[0]
    t = b.d.get("tolerance")
    return 0.5 * _closes(r, near, float(np.ptp(b.mesh.bounds, axis=0).max()), hole=k) + (_wall(r, near)[0] or 0.0) + \
        (float(t) if t is not None else TOLERANCES["board"]["across"])


def port_rows(r, travel, i, op, k, room) -> list:
    """A port against the edges of its opening, both ways across its axis
    `k`: `room` is {"+y": mm drawn, ...}. The board first goes as far that way
    as its stops let it, sliding and turning, then every size is at its worst."""
    from .interior import _declared

    b = r.comps[i]
    name = f"{i} in {op}"
    rows = []
    g = next(g for g, ids in r.groups.items() if i in ids)
    round_it = _round_port(r, k, b.mesh.bounds) or [p.id for p in r.parts]
    wide = [ax for ax in _XYZ if "+" + ax in room and room["+" + ax] + room["-" + ax] < 0]
    if wide:
        # a whole board, or a receptacle behind a plug's hole: its edges are not the plug's
        return [{**_unread(name, "port", f"wider than its opening along {' and '.join(wide)}, so its outline does not say "
                                         "where the plug goes; give the connector its own body, the size of its mouth"), "part": i}]
    size = np.ptp(np.asarray(r.box(g)), axis=0)
    printed = [p.id for p in r.parts]
    contacts = _contacts(r, lambda a: r.cols(g, a).inner(), r.solids(but=(g,)), size)
    lo, hi = b.mesh.bounds
    for m, nominal in room.items():
        ax, side = _XYZ.index(m[1]), 1 if m[0] == "+" else -1
        back = ("-" if side > 0 else "+") + m[1]
        subject = f"{name} toward {m}"
        left = []
        seats = [t["by"] for t in (travel[g][m], travel[g][back]) if t["by"] in printed]
        # one printed part holds the board and has the opening in it: one dimension; else one in each part
        parts = list(dict.fromkeys([round_it[0], *(q for q in seats if q not in round_it)])) if seats else round_it[:1]
        acc = [(p, *_wall(r, p)) for p in parts]
        if any(a is None for _, a, _ in acc):
            rows.append({**_unread(subject, "port", "; ".join(f"{p}: {w}; give `accuracy` (+- mm)" for p, a, w in acc if a is None)), "part": i})
            continue
        shut = 0.5 * _closes(r, acc[0][0], float(hi[ax] - lo[ax]), hole=k)
        links = [{"id": f"opening in {acc[0][0]}", "nominal": nominal, "tol": _shut(acc[0][1], shut), "source": acc[0][2]}]
        # the port's edge on that side, at its middle and its four corners: a turn moves the corners further
        c = 0.5 * (lo + hi)
        c[ax] = hi[ax] if side > 0 else lo[ax]
        q = 3 - k - ax
        ends = [c] + [c + np.eye(3)[q] * (u - c[q]) + np.eye(3)[k] * (v - c[k]) for u in (lo[q], hi[q]) for v in (lo[k], hi[k])]
        plays, bad = [], None
        for p, a, w in acc[1:]:
            links.append({"id": f"seat in {p}", "nominal": 0.0, "tol": a, "source": w})
            to = max((_joint_play(r, p, acc[0][0], e, ax, side) for e in ends), key=lambda v: (v[0] is None, v[0] or 0.0))
            fro = _joint_play(r, p, acc[0][0], c, ax, -side)
            if to[0] is None or fro[0] is None:
                bad = (f"nothing drawn keeps {p} in line with {acc[0][0]}: give the screws that do "
                       "(`held`: {\"by\": \"screw\", \"screws\": [{\"size\": \"M2.5\"}]}) or a lip")
            else:
                plays.append((to[1], fro[0], to[0]))
        to = max(reach(contacts, e, ax, side) for e in ends)
        fro = reach(contacts, c, ax, -side)
        said = _declared(r, g)
        c_hole = _screw_play(b_.d.get("held") for b_ in [r.comps[g]])
        if said in ("glue", "tape", "solder", "adhesive"):
            to = fro = 0.0                                   # it stays where it was put
        elif c_hole is not None:
            to, fro = min(to, c_hole), min(fro, c_hole)
        if to == fro == 0.0 and said:
            pass
        elif math.isfinite(to) and math.isfinite(fro):
            plays.append((f"play of {g}", fro, to))
        elif _declared(r, g):
            left.append(f"what {g}'s {_declared(r, g)} lets it move")
        else:
            bad = f"nothing stops {g} along {m[1]}, so the port is anywhere"
        if bad:
            rows.append({**_unread(subject, "port", bad), "part": i})
            continue
        if i != g:
            t = b.d.get("tolerance")
            links.append({"id": f"{i} on {g}", "nominal": 0.0, "tol": float(t) if t is not None else TOLERANCES["board"]["across"],
                          "source": f"{i}.tolerance, given" if t is not None else
                          "the board's edge to its copper: " + TOLERANCES["board"]["what"] + f" ({TOLERANCES['board']['from']})"})
        else:
            tol, src, _ = tolerance_of(b.d, hi - lo)
            links.append({"id": g, "nominal": 0.0, "tol": tol[ax], "source": src})
        rows.append(_row(subject, "port", links, 0.0, False, plays, part=i,
                         **({"closes": round(shut, 3)} if shut else {}), **({"leftOut": left} if left else {})))
    return rows


def _ports(r, travel) -> list:
    """`port_rows` of every port that says which opening it belongs to."""
    from .interior import _openings

    margins = {q["subject"].rsplit(":", 1)[0]: q["margins"] for q in _openings(r)["rows"] if q.get("margins")
               and q["subject"].endswith("room round the port")}
    rows = []
    for i, b in r.comps.items():
        op = (b.d.get("alignTo") or {}).get("opening")
        if not op:
            continue
        name = f"{i} in {op}"
        if name not in margins:
            rows.append({**_unread(name, "port", "the interior reading found no closed opening round it (loadpath interior says why)"), "part": i})
            continue
        k = next(j for j in range(3) if not any(m[1] == _XYZ[j] for m in margins[name]))
        rows += port_rows(r, travel, i, op, k, margins[name])
    return rows


def product_fits(product: dict, base_dir: str | None = None, reading=None, travel=None) -> dict:
    """Every seat, closure and port of a finished product (docs/INTERIOR.md's
    product file) as a chain, at its worst case. `drawn` is the play or room there is, `closes`
    the mm of it the process takes up, `rss` and `worst` what is left, `short`
    the share of products where it runs out, `add` the mm that make it hold
    by RSS and `addWorst` at worst case. `verdict`: holds (by RSS), tight,
    or fails: it runs out in over one in six and nothing eases it. `reading`,
    `travel`: interior.py's, when they are already made."""
    from .interior import _Reading

    r = reading or _Reading(product, base_dir)
    travel = travel or {g: r.travel(g) for g in r.groups}
    rows = _seats(r, travel) + _ports(r, travel)
    n = {v: sum(q["verdict"] == v for q in rows) for v in ("holds", "tight", "fails", "unmeasured")}
    worst = max((q for q in rows if q["verdict"] in ("tight", "fails")), key=lambda q: (q["verdict"] == "fails", q["short"]), default=None)
    say = f"{n['holds']} gaps hold at their worst sizes, {n['tight']} are tight, {n['fails']} fail, {n['unmeasured']} not measured"
    if worst:
        say += (f"; worst {worst['subject']}: {worst['drawn']:.2f} mm drawn, runs out in {100 * worst['short']:.0f}% as made, "
                f"add {worst['add']:.2f} mm")
    judged = n["holds"] + n["tight"] + n["fails"]
    return {"name": product.get("name"), "passes": n["fails"] == 0 if judged and not n["unmeasured"] else False if n["fails"] else None,
            "summary": say, **n, "rows": rows}
