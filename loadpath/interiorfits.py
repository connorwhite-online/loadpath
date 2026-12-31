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

Assumed: parts slide square to their seats (a board tilted in its seat reaches
further); the two halves meet exactly where they are drawn to, so the play of
the lip between them is not in a port's chain (`leftOut` says so); what a
screw's clearance hole lets a board move is not read either. Checked in
tests/test_interiorfits.py on boxes whose chains are known in closed form.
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


def wall_accuracy(material=None, process=None, given=None) -> tuple[float | None, str]:
    """(+- mm a printed face may be out, where from); None where no figure
    was published, or for a soft card, whose wall gives round the part."""
    from .dfm_reference import material_entry

    if given is not None:
        return float(given), f"+-{float(given):g} mm, given"
    kind = str(process.get("type", "") if isinstance(process, dict) else process or "").lower()
    mat = material.get("name") if isinstance(material, dict) else material
    e = material_entry(mat, kind) if mat and kind else None
    if not e or not e.get("accuracy"):
        return None, f"no published accuracy for {mat or 'an unnamed material'} by {kind or 'an unnamed process'}"
    if float(e["accuracy"]) > 1.0:
        return None, f"{mat} is soft and gives round a part (its own figure is +-{e['accuracy']:g} mm)"
    return float(e["accuracy"]), f"{mat} by {kind}, +-{e['accuracy']:g} mm (dfm_reference.MATERIALS)"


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


def seat_play(c: dict, size, material=None, process=None, accuracy=None) -> list[dict]:
    """The play to draw round a component, one row per axis of `size`:

      play     total, stop to stop and as made (a drawing adds the process's
               bias), for it to go in by RSS (99.9% of pairs)
      worst    the same with every dimension at its limit
      closing  as `play`, where its two stops are in different printed halves
      side     what one stop stands off the part: half of `play` less `growth`
      growth   mm of `play`, `worst` and `closing` that is room for a cell to swell
      contributors, closingContributors   [{id, tol, varianceShare}]
      from     where each number is from; `assumed` when something was

    The room between two stops is one printed dimension less one of the part,
    so sqrt(wall^2 + part^2) is the whole play (interior.py's floor, read the
    same way), and each stop has half; a stop that stands off by all of it
    doubles the rattle and is not needed for the part to go in. The growth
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
            row.update(play=1.0 + g, worst=None, closing=1.0 + g, contributors=[], closingContributors=[], **{"from": [f"0.5 mm default: {wsrc}"]})
        else:
            part = {"id": c.get("id", "component"), "nominal": 0.0, "direction": -1, "tol": tol[k], "source": src}
            seat = _chain([*_faces([("wall", a, wsrc)]), part], g)
            shut = _chain([*_faces([("one half", a, wsrc), ("the other half", a, wsrc)]), part], g)
            one, two = seat["moveNominal"], shut["moveNominal"]
            by = [[{j: q[j] for j in ("id", "tol", "varianceShare")} for q in rep["contributors"]] for rep in (seat, shut)]
            row.update(play=round(one["rss"], 3), worst=round(one["worst"], 3), closing=round(two["rss"], 3),
                       side=round(0.5 * (one["rss"] - g), 3), contributors=by[0], closingContributors=by[1],
                       **{"from": [wsrc, f"+-{tol[k]:g} mm: {src}"]})
        if note:
            row["assumed"] = note
        rows.append(row)
    return rows


def side_gap(c: dict, size, material=None, process=None) -> tuple[list, str]:
    """([mm along x, y, z of `size`'s axes], why): the gap to keep on each
    side of a component, as placement keeps it: half the play its seat needs
    by RSS. A cell's growth is not in it (interiorlayout.swelling reserves
    it). 0.5 mm a side where the wall has no published accuracy or is soft."""
    rows = seat_play(c, size, material, process)
    if rows[0]["worst"] is None:
        return [0.5] * 3, rows[0]["from"][0]
    tol, src, _ = tolerance_of(c, size)
    why = f"half the seat's play by RSS: {rows[0]['from'][0]}; +-{', '.join(f'{t:g}' for t in tol)} mm along x, y, z: {src}"
    return [r["side"] for r in rows], why


def too_tight(components: list, placed: dict, material=None, process=None) -> list[dict]:
    """The placed parts with less room between what stands each side of them
    (placement's `why`) than their seats need, before anything is designed:
    [{part, axis, room, need, short, between, say}]. `need` is `side_gap`
    twice, what interior.py asks of the finished product, plus what is left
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
            room, need = sum(float(e["gap"]) for e in ends), float(rows_[k]["play"])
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
    return wall_accuracy(b.d.get("material"), b.d.get("process"), b.d.get("accuracy"))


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


def _row(subject, kind, rep, eased=False, **more):
    top = rep["contributors"][0]
    share = rep["monteCarlo"]["outside"]
    verdict = "holds" if rep["passes"] else "tight" if eased or share <= ONE_SD else "fails"
    return {"subject": subject, "kind": kind, "drawn": rep["nominal"], "rss": rep["rss"]["range"], "worst": rep["worst"]["range"],
            "short": share, "verdict": verdict, "atWorst": rep["verdict"] == "holds at worst case",
            "add": rep["moveNominal"]["rss"], "addWorst": rep["moveNominal"]["worst"],
            "most": {"id": top["id"], "share": top["varianceShare"]},
            "contributors": [{k: q[k] for k in ("id", "tol", "varianceShare", "source")} for q in rep["contributors"]], **more}


def _unread(subject, kind, why):
    return {"subject": subject, "kind": kind, "verdict": "unmeasured", "why": why}


def _seats(r, travel) -> list:
    """Every component along every axis it is stopped on both sides."""
    from .interior import _declared, _held

    rows = []
    printed = {b.id for b in r.parts}
    fastened = {b.id for b in r.parts if _held(b)}
    for g in r.groups:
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
                rows.append(_unread(name, "seat", bad))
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
            rows.append(_row(name, "closure" if len(walls) > 1 else "seat", _chain(links, grow), eased, **more))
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


def _ports(r, travel) -> list:
    """Each port against the edges of its opening, both ways across its axis."""
    from .interior import _declared, _openings

    margins = {q["subject"].rsplit(":", 1)[0]: q for q in _openings(r)["rows"] if q.get("margins")
               and q["subject"].endswith("room round the port")}
    rows = []
    for i, b in r.comps.items():
        op = (b.d.get("alignTo") or {}).get("opening")
        if not op:
            continue
        name = f"{i} in {op}"
        if name not in margins:
            rows.append(_unread(name, "port", "the interior reading found no closed opening round it (loadpath interior says why)"))
            continue
        g = next(g for g, ids in r.groups.items() if i in ids)
        k = next(j for j in range(3) if not any(m[1] == _XYZ[j] for m in margins[name]["margins"]))
        round_it = _round_port(r, k, b.mesh.bounds) or [p.id for p in r.parts]
        room = margins[name]["margins"]
        wide = [ax for ax in _XYZ if "+" + ax in room and room["+" + ax] + room["-" + ax] < 0]
        if wide:
            # a whole board, or a receptacle behind a plug's hole: its edges are not the plug's
            rows.append(_unread(name, "port", f"wider than its opening along {' and '.join(wide)}, so its outline does not say "
                                              "where the plug goes; give the connector its own body, the size of its mouth"))
            continue
        for m, nominal in room.items():
            ax, way = m[1], m[0]
            back = {"+": "-", "-": "+"}[way]
            toward, away = travel[g][way + ax], travel[g][back + ax]
            subject = f"{name} toward {m}"
            left = []
            seats = [t["by"] for t in (toward, away) if t["by"] is not None and t["by"] in [p.id for p in r.parts]]
            # one printed part holds the board and has the opening in it: one dimension; else one in each part
            parts = list(dict.fromkeys([round_it[0], *(s for s in seats if s not in round_it)])) if seats else round_it[:1]
            acc = [(p, *_wall(r, p)) for p in parts]
            if any(a is None for _, a, _ in acc):
                rows.append(_unread(subject, "port", "; ".join(f"{p}: {w}" for p, a, w in acc if a is None)))
                continue
            shut = 0.5 * _closes(r, acc[0][0], float(np.ptp(b.mesh.bounds[:, _XYZ.index(ax)])), hole=k)
            links = [{"id": f"opening in {acc[0][0]}", "nominal": nominal, "tol": _shut(acc[0][1], shut), "source": acc[0][2]}]
            for p, a, w in acc[1:]:
                links.append({"id": f"seat in {p}", "nominal": 0.0, "tol": a, "source": w})
                left.append(f"the play of the joint between {acc[0][0]} and {p}")
            if math.isfinite(toward["gap"]) and math.isfinite(away["gap"]):
                j = _XYZ.index(ax)
                t, s = (max(q["gap"] - (0.5 * _closes(r, q["by"], np.ptp(np.asarray(r.box(g)), axis=0)[j], gap=j)
                                        if q["by"] in seats else 0.0), 0.0) for q in (toward, away))
                links.append({"id": f"play of {g}", "nominal": 0.0, "direction": -1, "tol": [-s, t], "distribution": "uniform",
                              "source": "read off the product: it may lie anywhere between its stops"})
            elif _declared(r, g):
                left.append(f"what {g}'s {_declared(r, g)} lets it move")
            else:
                rows.append(_unread(subject, "port", f"nothing stops {g} along {ax}, so the port is anywhere"))
                continue
            if i != g:
                q = b.d.get("tolerance")
                links.append({"id": f"{i} on {g}", "nominal": 0.0, "tol": float(q) if q is not None else TOLERANCES["board"]["across"],
                              "source": f"{i}.tolerance, given" if q is not None else
                              "the board's edge to its copper: " + TOLERANCES["board"]["what"] + f" ({TOLERANCES['board']['from']})"})
            else:
                tol, src, _ = tolerance_of(b.d, np.ptp(b.mesh.bounds, axis=0))
                links.append({"id": g, "nominal": 0.0, "tol": tol[_XYZ.index(ax)], "source": src})
            rows.append(_row(subject, "port", _chain(links), **({"closes": round(shut, 3)} if shut else {}), **({"leftOut": left} if left else {})))
    return rows


def product_fits(product: dict, base_dir: str | None = None, reading=None, travel=None) -> dict:
    """Every seat, closure and port of a finished product (docs/INTERIOR.md's
    product file) as a chain. `drawn` is the play or room there is, `closes`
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
    say = f"{n['holds']} gaps hold by RSS, {n['tight']} are tight, {n['fails']} fail, {n['unmeasured']} not measured"
    if worst:
        say += (f"; worst {worst['subject']}: {worst['drawn']:.2f} mm drawn, runs out in {100 * worst['short']:.0f}% as made, "
                f"add {worst['add']:.2f} mm")
    judged = n["holds"] + n["tight"] + n["fails"]
    return {"name": product.get("name"), "passes": n["fails"] == 0 if judged and not n["unmeasured"] else False if n["fails"] else None,
            "summary": say, **n, "rows": rows}
