"""
Route a KiCad board from physics, then let KiCad judge it.

A router that only knows "connect pin A to pin B" picks widths by habit. Here
the numbers come from the board and the datasheets:

- **RF and controlled-impedance lines**: the width that gives the target
  impedance on the board's own stackup (`microstrip_z0`, Hammerstad-Jensen
  1980 with the thickness correction; `stripline_z0`, IPC-2141; USB and MIPI
  pairs by `diff_microstrip_z0`, IPC-2141A). The dielectric height under the
  outer layer is the stackup's, never a typical value: a board without a
  stackup is refused for controlled-impedance nets (`StackupMissing`).
- **Power**: copper width from the current and the allowed rise
  (`ipc2221_width`, IPC-2221 figure 6-4 curve fit, k = 0.048 outer, 0.024
  inner), at the board's copper thickness. A net's current is a number the
  rules file gives with its source (a datasheet limit, a charger setting).
- **Returns**: a signal layer next to a solid ground plane is where RF and
  pairs may go (`use_layer` in the class); the router never gets a plane to
  cross a slot because planes are zones the board owns.

`route_board` writes one Specctra DSN from the board with a class per rule
(width, clearance, via, allowed layers), runs Freerouting headless, reads the
session back with pcbnew, and returns KiCad's own design-rule and connectivity
report (`kicad-cli pcb drc`): unrouted nets and violations are counted from
that file, nothing is self-scored. The rules are data (`Rules`), so a board
that is regenerated is routed again by running the same script.

Checked against: `microstrip_z0` vs the Hammerstad-Jensen worked example and
the 1.6 mm FR-4 rule of thumb (50 ohm at w/h about 1.9, er 4.4); `stripline_z0`
vs IPC-2141 (w/b 0.1); `ipc2221_width` vs the IPC-2221 chart (1 A, 10 C rise,
1 oz external: 0.3 mm). See tests/test_pcbroute.py.

    python -m loadpath.pcbroute board.kicad_pcb rules.json --out routed.kicad_pcb
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

C0_ETA = 376.730313668        # free-space impedance, ohm


class StackupMissing(ValueError):
    """Controlled impedance asked for on a board whose dielectric heights are unknown."""


# --------------------------------------------------------------------------- impedance


def _z01(u: float) -> float:
    f = 6 + (2 * math.pi - 6) * math.exp(-((30.666 / u) ** 0.7528))
    return C0_ETA / (2 * math.pi) * math.log(f / u + math.sqrt(1 + (2 / u) ** 2))


def _eeff(u: float, er: float) -> float:
    a = (1 + math.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49
         + math.log(1 + (u / 18.1) ** 3) / 18.7)
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)


def microstrip_z0(w: float, h: float, er: float, t: float = 0.0) -> float:
    """Characteristic impedance (ohm) of a microstrip of width w over a dielectric of height h
    (same length unit), strip thickness t. Hammerstad & Jensen 1980, thickness as effective width."""
    u = w / h
    if t > 0:
        du1 = t / (math.pi * h) * math.log(1 + 4 * math.e / ((t / h) / math.tanh(math.sqrt(6.517 * u)) ** 2))
        dur = 0.5 * (1 + 1 / math.cosh(math.sqrt(er - 1))) * du1
        u = u + dur
    return _z01(u) / math.sqrt(_eeff(u, er))


def stripline_z0(w: float, b: float, er: float, t: float = 0.0) -> float:
    """Centred stripline between planes b apart (IPC-2141): 60/sqrt(er) ln(1.9 b / (0.8 w + t))."""
    return 60 / math.sqrt(er) * math.log(1.9 * b / (0.8 * w + t))


def diff_microstrip_z0(w: float, s: float, h: float, er: float, t: float = 0.0) -> float:
    """Differential impedance of an edge-coupled microstrip pair, gap s (IPC-2141A):
    2 Z0 (1 - 0.48 exp(-0.96 s/h))."""
    return 2 * microstrip_z0(w, h, er, t) * (1 - 0.48 * math.exp(-0.96 * s / h))


def solve_width(z_target: float, fn, lo: float = 0.02, hi: float = 5.0) -> float:
    """Width whose impedance fn(w) equals z_target (impedance falls as the strip widens)."""
    if not (fn(hi) <= z_target <= fn(lo)):
        raise ValueError(f"{z_target} ohm not reachable between w={lo} and {hi} mm")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if fn(mid) > z_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ipc2221_width(current: float, rise: float = 10.0, thickness_mm: float = 0.035,
                  internal: bool = False) -> float:
    """Trace width (mm) that carries `current` (A) with `rise` (C) over ambient (IPC-2221):
    I = k dT^0.44 A^0.725, A in mil^2, k 0.048 outer / 0.024 inner."""
    k = 0.024 if internal else 0.048
    area_mil2 = (current / (k * rise ** 0.44)) ** (1 / 0.725)
    return area_mil2 / (thickness_mm / 0.0254) * 0.0254


def ipc2221_rise(current: float, width_mm: float, thickness_mm: float = 0.035, internal: bool = False) -> float:
    """Temperature rise (C) of a trace of `width_mm` carrying `current` (inverse of ipc2221_width)."""
    k = 0.024 if internal else 0.048
    area_mil2 = width_mm / 0.0254 * thickness_mm / 0.0254
    return (current / (k * area_mil2 ** 0.725)) ** (1 / 0.44)


# --------------------------------------------------------------------------- stackup


@dataclass
class Stackup:
    """Copper layers top to bottom with the dielectric between each pair.

    cu: [(name, thickness_mm)], dielectrics: [(height_mm, er)] one fewer than cu. `source` says
    where the numbers came from (a fab's stackup sheet, the board file)."""
    cu: list
    dielectrics: list
    source: str = ""

    def names(self):
        return [n for n, _ in self.cu]

    def thickness(self, layer: str) -> float:
        return dict(self.cu)[layer]

    def height_to_next(self, layer: str, towards: str) -> tuple[float, float]:
        """(height, er) from `layer` to the adjacent copper layer on the `towards` side ('below'|'above')."""
        i = self.names().index(layer)
        j = i if towards == "below" else i - 1
        if not 0 <= j < len(self.dielectrics):
            raise StackupMissing(f"{layer} has no copper layer {towards} it")
        return self.dielectrics[j]

    def microstrip(self, layer: str, z0: float) -> float:
        """50 ohm (or z0) trace width on an outer layer over the adjacent plane."""
        h, er = self.height_to_next(layer, "below" if layer == self.names()[0] else "above")
        t = self.thickness(layer)
        return solve_width(z0, lambda w: microstrip_z0(w, h, er, t))

    def diff_pair(self, layer: str, zdiff: float, gap: float) -> float:
        h, er = self.height_to_next(layer, "below" if layer == self.names()[0] else "above")
        t = self.thickness(layer)
        return solve_width(zdiff, lambda w: diff_microstrip_z0(w, gap, h, er, t))

    @classmethod
    def from_dict(cls, d: dict) -> "Stackup":
        return cls([(n, float(t)) for n, t in d["cu"]], [(float(h), float(e)) for h, e in d["dielectrics"]],
                   d.get("source", ""))


# --------------------------------------------------------------------------- rules


@dataclass
class NetClass:
    name: str
    nets: list
    width: float
    clearance: float
    via_dia: float
    via_drill: float
    layers: list | None = None          # allowed copper layers (None = all)
    why: str = ""                       # where the width came from
    diff_gap: float | None = None


@dataclass
class Rules:
    """clearance/via limits are the fab's (JLCPCB 6-layer, from the board file's own settings
    unless given); `classes` is the list of {name, nets, kind, ...} the rules file holds."""
    stackup: Stackup | None
    classes: list
    clearance: float = 0.1
    min_width: float = 0.1
    via_dia: float = 0.4
    via_drill: float = 0.2
    rise: float = 10.0
    ground: str = "GND"
    planes: tuple = ()
    fine_via_dia: float = 0.0              # escape vias of fine-pitch leads (0 = the class via)
    fine_via_drill: float = 0.0
    via_hole_clr: float = 0.0              # fab limit, via hole to copper (JLCPCB 6-layer page: 0.2 mm)
    fab_clearance: float | None = None     # the fab's published limit; the DRC runs at this, the router aims for `clearance`

    @classmethod
    def load(cls, path) -> "Rules":
        d = json.loads(Path(path).read_text())
        return cls(Stackup.from_dict(d["stackup"]) if d.get("stackup") else None, d["classes"],
                   d.get("clearance", 0.1), d.get("minWidth", 0.1), d.get("viaDia", 0.4),
                   d.get("viaDrill", 0.2), d.get("rise", 10.0), d.get("ground", "GND"),
                   tuple(d.get("planes", ())), d.get("fineViaDia", 0.0), d.get("fineViaDrill", 0.0), d.get("fabHoleToCopper", 0.0), d.get("fabClearance"))


def net_classes(rules: Rules, board_nets) -> list[NetClass]:
    """Turn the rules into widths. Kinds: `rf` (z0 on the outer layers, one layer), `pair` (zdiff, gap),
    `power` (current, IPC-2221), `signal` (fab minimum). A rule's `nets` may use * as a wildcard."""
    out = []
    taken = set()
    for c in rules.classes:
        pats = [re.compile("^" + re.escape(p).replace(r"\*", ".*") + "$") for p in c["nets"]]
        nets = [n for n in board_nets if any(p.match(n) for p in pats) and n not in taken]
        if not nets:
            continue
        taken.update(nets)
        kind = c.get("kind", "signal")
        layers = c.get("layers")
        clr = c.get("clearance", rules.clearance)
        if kind == "rf":
            if rules.stackup is None:
                raise StackupMissing(f"class {c['name']}: 50 ohm needs the stackup's dielectric heights")
            layer = (layers or [rules.stackup.names()[0]])[0]
            w = rules.stackup.microstrip(layer, c.get("z0", 50.0))
            h, er = rules.stackup.height_to_next(layer, "below" if layer == rules.stackup.names()[0] else "above")
            why = (f"{c.get('z0', 50.0)} ohm microstrip on {layer}: h {h} mm, er {er}, t {rules.stackup.thickness(layer)} mm; "
                   f"other copper kept at least h = {h} mm away (the field's fringe)")
            out.append(NetClass(c["name"], nets, w, c.get("clearance", max(clr, h)), rules.via_dia, rules.via_drill,
                                layers or [layer], why))
        elif kind == "pair":
            if rules.stackup is None:
                raise StackupMissing(f"class {c['name']}: a pair needs the stackup's dielectric heights")
            layer = (layers or [rules.stackup.names()[0]])[0]
            gap = c.get("gap", 0.1)
            w = rules.stackup.diff_pair(layer, c.get("zdiff", 90.0), gap)
            why = f"{c.get('zdiff', 90.0)} ohm differential, gap {gap} mm on {layer}"
            out.append(NetClass(c["name"], nets, max(w, rules.min_width), clr, rules.via_dia, rules.via_drill,
                                layers, why, gap))
        elif kind == "power":
            amps = float(c["current"])
            internal = bool(c.get("internal", False))
            t = rules.stackup.thickness(rules.stackup.names()[1 if internal else 0]) if rules.stackup else 0.035
            w = max(ipc2221_width(amps, c.get("rise", rules.rise), t, internal), rules.min_width)
            why = f"{amps} A, {c.get('rise', rules.rise)} C rise, IPC-2221, {t * 1000:.0f} um copper ({c.get('source', 'no source')})"
            if c.get("maxWidth") and w > c["maxWidth"]:
                # the pads and the board's room cap the trace; say what that costs, and that a pour must carry it
                rise = ipc2221_rise(amps, c["maxWidth"], t, internal)
                why += f"; capped at {c['maxWidth']} mm (pads/room): {rise:.0f} C rise at {amps} A on a long run, a pour must carry it"
                w = c["maxWidth"]
            out.append(NetClass(c["name"], nets, w, clr, c.get("viaDia", rules.via_dia), c.get("viaDrill", rules.via_drill), layers, why))
        else:
            out.append(NetClass(c["name"], nets, c.get("width", rules.min_width), clr, rules.via_dia,
                                rules.via_drill, layers, c.get("why", "fab minimum")))
    return out


# --------------------------------------------------------------------------- KiCad + Freerouting


def _pcbnew():
    sys.path.append("/usr/lib/python3/dist-packages")
    import pcbnew
    return pcbnew


def _via_width(v) -> float:
    """A via's diameter, mm: KiCad 9 asks for the layer, 7 and 8 take none."""
    pcbnew = _pcbnew()
    try:
        return pcbnew.ToMM(v.GetWidth(pcbnew.F_Cu))
    except TypeError:
        return pcbnew.ToMM(v.GetWidth())


def _default_class(settings):
    return settings.GetDefaultNetclass() if hasattr(settings, "GetDefaultNetclass") else settings.m_DefaultNetClass


def apply_classes(board, classes: list[NetClass]):
    """Write the classes into the board's design settings (and so into the DSN). KiCad 9 keeps them behind functions, 7 in a map."""
    pcbnew = _pcbnew()
    MM = pcbnew.FromMM
    ns = board.GetDesignSettings().m_NetSettings
    new = hasattr(ns, "SetNetclass")
    if new:
        ns.ClearNetclasses()
        ns.ClearNetclassPatternAssignments()
    else:
        ns.m_NetClasses.clear()
    for c in classes:
        nc = pcbnew.NETCLASS(c.name)
        nc.SetTrackWidth(MM(c.width))
        nc.SetClearance(MM(c.clearance))
        nc.SetViaDiameter(MM(c.via_dia))
        nc.SetViaDrill(MM(c.via_drill))
        if c.diff_gap:
            nc.SetDiffPairGap(MM(c.diff_gap))
            nc.SetDiffPairWidth(MM(c.width))
        if new:
            ns.SetNetclass(c.name, nc)
            for n in c.nets:
                ns.SetNetclassPatternAssignment(n, c.name)
        else:
            ns.m_NetClasses[c.name] = nc
            for n in c.nets:
                board.GetNetInfo().GetNetItem(n).SetNetClass(nc)
    if new:
        board.SynchronizeNetsAndNetClasses(False)


def _pad_box(pad):
    """The copper's own bounding box in mm (left, top, right, bottom). Pad.GetBoundingBox() adds the
    pad's clearance and mask margins, which on a 0.35 mm QFN seals every lead in."""
    pcbnew = _pcbnew()
    bb = pad.GetEffectiveShape(pad.GetLayer()).BBox()
    mm = pcbnew.ToMM
    return mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom())


def _polys(ps) -> list:
    """A KiCad polygon set as shapely polygons, mm."""
    from shapely.geometry import Polygon
    mm = _pcbnew().ToMM
    ring = lambda c: [(mm(c.CPoint(k).x), mm(c.CPoint(k).y)) for k in range(c.PointCount())]      # noqa: E731
    return [Polygon(ring(ps.Outline(i)), [ring(ps.Hole(i, h)) for h in range(ps.HoleCount(i))]).buffer(0) for i in range(ps.OutlineCount())]


def _copper(pad, layer):
    """The true copper of a pad on a layer: a round pad has no corners to end a track in."""
    from shapely.ops import unary_union
    try:
        return unary_union(_polys(pad.GetEffectivePolygon()))           # KiCad 7
    except TypeError:                                                   # from 8 on a pad may differ by layer
        return unary_union(_polys(pad.GetEffectivePolygon(layer)))


def _drawn(g, fp):
    """A drawn shape on copper as a shapely polygon, mm. KiCad 7 gives a footprint's polygon in the footprint's own frame."""
    from shapely import affinity
    from shapely.geometry import LineString, Point, box
    from shapely.ops import unary_union
    pcbnew = _pcbnew()
    mm = pcbnew.ToMM
    kind, w = g.GetShape(), mm(g.GetWidth()) / 2
    at = lambda p: (mm(p.x), mm(p.y))                                   # noqa: E731
    if kind == pcbnew.SHAPE_T_POLY:
        out = unary_union(_polys(g.GetPolyShape())).buffer(w)
        bb = g.GetBoundingBox()
        want = (mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))
        if fp is not None and max(abs(p - q) for p, q in zip(out.bounds, want)) > 0.2:
            out = affinity.translate(affinity.rotate(out, -fp.GetOrientationDegrees(), origin=(0, 0)), *at(fp.GetPosition()))
        return out
    if kind == pcbnew.SHAPE_T_CIRCLE:
        disc, r = Point(at(g.GetCenter())), mm(g.GetRadius())
        return disc.buffer(r + w) if g.IsFilled() else disc.buffer(r + w).difference(disc.buffer(max(r - w, 0)))
    a, b = at(g.GetStart()), at(g.GetEnd())
    if kind == pcbnew.SHAPE_T_RECT:
        r = box(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
        return r.buffer(w) if g.IsFilled() else r.exterior.buffer(w)
    if kind == pcbnew.SHAPE_T_SEGMENT:
        return LineString([a, b]).buffer(max(w, 0.01))
    bb = g.GetBoundingBox()                                             # an arc or a curve: what it stands in
    return box(mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()))


def _board_area(board):
    """The board itself, arcs, slots and cut-outs as drawn, a shapely polygon in mm."""
    from shapely.ops import unary_union
    ps = _pcbnew().SHAPE_POLY_SET()
    if not board.GetBoardPolygonOutlines(ps) or not ps.OutlineCount():
        raise ValueError("the board's outline is not closed: nothing can be routed in it")
    return unary_union(_polys(ps))


def _plane(board, net: str):
    """Where a via of `net` meets a plane: its zones less what is kept clear of them, each layer by itself. None if the board has no zone of it."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    layers, kept = {}, {}
    for z in list(board.Zones()) + [z for fp in board.GetFootprints() for z in fp.Zones()]:
        rule = z.GetIsRuleArea()
        if (rule and z.GetDoNotAllowCopperPour()) or (not rule and z.GetNetname() == net):
            for l in z.GetLayerSet().Seq():
                (kept if rule else layers).setdefault(l, []).extend(q for q in _polys(z.Outline()) if isinstance(q, Polygon))
    if not layers:
        return None
    edge = _pcbnew().ToMM(board.GetDesignSettings().m_CopperEdgeClearance)
    return unary_union([unary_union(v).difference(unary_union(kept.get(l, []))) for l, v in layers.items()]).intersection(_board_area(board).buffer(-edge))


def _drawn_copper(board) -> list:
    """Copper that is neither pad, track nor zone: [(layer, polygon, pads it touches)]. A printed antenna is one, and it is no net's."""
    pcbnew = _pcbnew()
    kinds = {getattr(pcbnew, k) for k in ("PCB_SHAPE_T", "PCB_FP_SHAPE_T") if hasattr(pcbnew, k)}
    out = []
    for fp, items in [(None, board.GetDrawings())] + [(f, f.GraphicalItems()) for f in board.GetFootprints()]:
        for g in items:
            for layer in (pcbnew.F_Cu, pcbnew.B_Cu):
                if g.IsOnLayer(layer) and g.Type() in kinds:            # (words on copper are left to KiCad's check)
                    shape = _drawn(g, fp)
                    if not shape.is_empty:
                        out.append((layer, shape, [p for p in (fp.Pads() if fp else ()) if p.IsOnLayer(layer) and _copper(p, layer).intersects(shape)]))
    return out


def _obstacles(board, skip_net: str | None = None, extra: dict | None = None):
    """Shapely shapes (mm, board coordinates) of copper per side: pads (bounding box), tracks, vias; and the
    board's outline polygon. Items of `skip_net` are left out (they may touch the thing being placed)."""
    from shapely.geometry import LineString, Point, box
    from shapely.ops import unary_union
    pcbnew = _pcbnew()
    mm = pcbnew.ToMM
    out = {"F": [], "B": []}
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            if skip_net and pad.GetNetname() == skip_net:
                continue
            l_, t_, r_, b_ = _pad_box(pad)
            e = (extra or {}).get(pad.GetNetname(), 0.0)
            r = box(l_ - e, t_ - e, r_ + e, b_ + e)
            through = pad.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)
            if pad.IsOnLayer(pcbnew.F_Cu) or through:
                out["F"].append(r)
            if pad.IsOnLayer(pcbnew.B_Cu) or through:
                out["B"].append(r)
    for t in board.GetTracks():
        if skip_net and t.GetNetname() == skip_net:
            continue
        if t.Type() == pcbnew.PCB_VIA_T:
            c = Point(mm(t.GetPosition().x), mm(t.GetPosition().y)).buffer(_via_width(t) / 2)
            out["F"].append(c); out["B"].append(c)
        else:
            e = (extra or {}).get(t.GetNetname(), 0.0)
            ln = LineString([(mm(t.GetStart().x), mm(t.GetStart().y)), (mm(t.GetEnd().x), mm(t.GetEnd().y))]).buffer(mm(t.GetWidth()) / 2 + e)
            out["F" if t.GetLayer() == pcbnew.F_Cu else "B"].append(ln)
    for layer, shape, _ in _drawn_copper(board):
        out["F" if layer == pcbnew.F_Cu else "B"].append(shape)
    return out


def gnd_fanout(board, rules: "Rules", max_reach: float = 0.9, extra: dict | None = None) -> dict:
    """Give each ground pad on an outer layer its own via to the ground planes, next to the pad.

    The nearest free spot on a ring around the pad: a via (rules.via_dia) with the clearance to every other
    net's copper and to the board edge, joined to the pad by a minimum-width stub that also clears
    everything. A pad with no room stays for the router. Returns {placed, skipped:[refs], at:[(x, y, side)] of those (a switch has two pads of one number)}."""
    from shapely.geometry import LineString, Point
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    pcbnew = _pcbnew()
    mm, MM = pcbnew.ToMM, pcbnew.FromMM
    obs = _obstacles(board, skip_net=rules.ground, extra=extra)
    room = _board_area(board).buffer(-max(mm(board.GetDesignSettings().m_CopperEdgeClearance), 0.2))
    keepouts = []
    zones = list(board.Zones()) + [z for fp in board.GetFootprints() for z in fp.Zones()]
    for z in zones:
        if z.GetIsRuleArea() and (z.GetDoNotAllowVias() or z.GetDoNotAllowTracks()):
            for i in range(z.Outline().OutlineCount()):
                ol = z.Outline().Outline(i)
                keepouts.append(Polygon([(mm(ol.GetPoint(k).x), mm(ol.GetPoint(k).y)) for k in range(ol.PointCount())]))
    if keepouts:
        ko = unary_union(keepouts)
        for k in obs:
            obs[k].append(ko)
    gnd = board.GetNetInfo().GetNetItem(rules.ground)
    clr, vr, w = max(rules.clearance, rules.via_hole_clr - (rules.via_dia - rules.via_drill) / 2), rules.via_dia / 2, rules.min_width
    placed, skipped, at = 0, [], []
    plane = _plane(board, rules.ground)
    trees = {k: unary_union(v) for k, v in obs.items()}
    for fp in list(board.GetFootprints()):
        for pad in fp.Pads():
            if pad.GetNetname() != rules.ground or pad.GetAttribute() != pcbnew.PAD_ATTRIB_SMD:
                continue
            side = "F" if pad.IsOnLayer(pcbnew.F_Cu) else "B"
            layer = pcbnew.F_Cu if side == "F" else pcbnew.B_Cu
            cx, cy = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
            l_, t_, r_, b_ = _pad_box(pad)
            half = max(r_ - l_, b_ - t_) / 2
            done = False
            import math
            for reach in (0.0, 0.2, 0.4, 0.6, 0.8):
                if reach > max_reach:
                    break
                rr = half + clr + vr + reach
                for k in range(24):
                    a = 2 * math.pi * k / 24
                    vx, vy = cx + rr * math.cos(a), cy + rr * math.sin(a)
                    via = Point(vx, vy).buffer(vr + clr)
                    stub = LineString([(cx, cy), (vx, vy)]).buffer(w / 2 + clr)
                    if trees[side].intersects(via) or not room.contains(Point(vx, vy).buffer(vr)) or (
                            plane is not None and not plane.contains(Point(vx, vy).buffer(vr))):
                        continue
                    # the stub may touch its own pad, but not other copper
                    if trees[side].intersects(stub) or trees["F" if side == "B" else "B"].intersects(via):
                        continue
                    v = pcbnew.PCB_VIA(board)
                    v.SetPosition(pcbnew.VECTOR2I(MM(vx), MM(vy)))
                    v.SetWidth(MM(rules.via_dia)); v.SetDrill(MM(rules.via_drill))
                    v.SetNet(gnd); v.SetViaType(pcbnew.VIATYPE_THROUGH)
                    board.Add(v)
                    t = pcbnew.PCB_TRACK(board)
                    t.SetStart(pcbnew.VECTOR2I(MM(cx), MM(cy))); t.SetEnd(pcbnew.VECTOR2I(MM(vx), MM(vy)))
                    t.SetWidth(MM(w)); t.SetLayer(layer); t.SetNet(gnd)
                    board.Add(t)
                    cv = Point(vx, vy).buffer(vr)
                    cs = LineString([(cx, cy), (vx, vy)]).buffer(w / 2)
                    for kk in ("F", "B"):
                        trees[kk] = unary_union([trees[kk], cv])
                    trees[side] = unary_union([trees[side], cs])
                    placed += 1
                    done = True
                    break
                if done:
                    break
            if not done:
                skipped.append(f"{fp.GetReference()}-{pad.GetNumber()}")
                at.append((cx, cy, side))
    return {"placed": placed, "skipped": skipped, "at": at}


def route_grid(pcb_in: str, rules: Rules, pcb_out: str, pitch: float = 0.05, routing_layers=None,
               rounds: int = 6, budget_s: int = 3000, skip=(), keepaway=(), prefer=(), pours=(), log=print) -> dict:
    """Route with loadpath.gridroute: classes from the rules, ground by fan-out vias to the planes,
    everything else by the grid router. `skip` nets are left as drawn (a printed antenna arm);
    `keepaway` is [(net, mm)]: no other copper that close to that net's drawn copper on the outer layer and
    the inner routing layers. Returns the same report as route_board (KiCad DRC counts)."""
    import numpy as np
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union
    import shapely
    from . import gridroute as gr
    pcbnew = _pcbnew()
    mm, MM = pcbnew.ToMM, pcbnew.FromMM
    board = pcbnew.LoadBoard(str(pcb_in))
    names = [str(n) for n in board.GetNetsByName().keys()]
    classes = net_classes(rules, names)
    apply_classes(board, classes)
    extra = {n: max(0.0, c.clearance - rules.clearance) for c in classes for n in c.nets}
    fan = gnd_fanout(board, rules, extra=extra)
    import dataclasses
    joined = [t for t in board.GetTracks() if t.Type() == pcbnew.PCB_VIA_T and t.GetNetname() == rules.ground]
    pour_fan = {}
    for pnet, _pl in pours:       # a power net on a pour: each pad gets its own via, the pour joins them
        pour_fan[pnet] = gnd_fanout(board, dataclasses.replace(rules, ground=pnet), extra=extra)
    skip = tuple(skip) + tuple(p for p, _ in pours)
    cls_of = {n: c for c in classes for n in c.nets}
    lnames = routing_layers or [n for n in (rules.stackup.names() if rules.stackup else ["F.Cu", "B.Cu"])
                                if n not in rules.planes]
    lid = {board.GetLayerID(n): i for i, n in enumerate(lnames)}
    lcore = {n: i for i, n in enumerate(lnames)}
    # outline
    avail = _board_area(board)
    x0, y0, x1, y1 = avail.bounds
    grid = gr.Grid(x0 - 1.0, y0 - 1.0, pitch, int((x1 - x0 + 2) / pitch) + 1, int((y1 - y0 + 2) / pitch) + 1, len(lnames))
    xs = grid.x0 + np.arange(grid.W) * pitch
    ys = grid.y0 + np.arange(grid.H) * pitch
    XX, YY = np.meshgrid(xs, ys)
    # a net's disc already keeps `clearance` from what is hard: the rest of the board's own edge clearance is made up here
    inner = avail.buffer(-max(mm(board.GetDesignSettings().m_CopperEdgeClearance) - rules.clearance, 0.0))
    ok = shapely.contains_xy(inner, XX, YY)
    grid.owner[:, ~ok] = gr.HARD
    # net ids
    nid = {n: i + 1 for i, n in enumerate(sorted(names)) if n}
    # keep-aways round drawn copper (set before pads so a pad inside it keeps its net)
    pre_keep = grid.owner.copy()
    for net, dist in keepaway:
        for t in board.GetTracks():
            if t.GetNetname() == net and t.Type() != pcbnew.PCB_VIA_T and t.GetLayer() in lid:
                a = (mm(t.GetStart().x), mm(t.GetStart().y)); b = (mm(t.GetEnd().x), mm(t.GetEnd().y))
                for l in range(len(lnames)):
                    if lnames[l] != "B.Cu":
                        grid.fill_segment(l, a, b, mm(t.GetWidth()) + 2 * dist, gr.HARD)
    # the RF chain that feeds the arm (matching parts, feed pads) has to sit beside it: no keep-away around those pads
    rf_nets = {n for c in rules.classes if c.get("kind") == "rf" for n in c.get("nets", [])}
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            if not (pad.GetNetname() and keepaway):
                continue
            px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
            # a pad that sits inside the keep-away (placed there before the router ran) must still be reachable: lift the zone
            # around it (RF pads: all of it; others: a via and a track beside the pad)
            inside = grid.owner[:, min(max(grid.cy(py), 0), grid.H - 1), min(max(grid.cx(px), 0), grid.W - 1)].tolist() != \
                pre_keep[:, min(max(grid.cy(py), 0), grid.H - 1), min(max(grid.cx(px), 0), grid.W - 1)].tolist()
            if pad.GetNetname() in rf_nets or inside:
                r = max(d for _, d in keepaway) + 0.3 if pad.GetNetname() in rf_nets else rules.via_dia / 2 + 1.0
                ix0, ix1 = grid.cx(px - r), grid.cx(px + r)
                iy0, iy1 = grid.cy(py - r), grid.cy(py + r)
                sl = (slice(None), slice(max(iy0, 0), iy1 + 1), slice(max(ix0, 0), ix1 + 1))
                sub_x, sub_y = np.meshgrid(xs[max(ix0, 0):ix1 + 1], ys[max(iy0, 0):iy1 + 1])
                disc = (sub_x - px) ** 2 + (sub_y - py) ** 2 <= r * r
                blk = grid.owner[sl]
                blk[:, disc] = pre_keep[sl][:, disc]
    for z in list(board.Zones()) + [z for fp in board.GetFootprints() for z in fp.Zones()]:
        if z.GetIsRuleArea() and z.GetDoNotAllowTracks():
            for i in range(z.Outline().OutlineCount()):
                ol = z.Outline().Outline(i)
                poly = Polygon([(mm(ol.GetPoint(k).x), mm(ol.GetPoint(k).y)) for k in range(ol.PointCount())])
                m = shapely.contains_xy(poly, XX, YY)
                grid.owner[:, m] = gr.HARD
    for layer, shape, touch in _drawn_copper(board):       # hard, but for the way to the pads it is joined to
        if layer in lid:
            near = unary_union([_copper(q, layer).buffer(rules.clearance + rules.min_width + pitch) for q in touch]) if touch else None
            grid.owner[lid[layer], shapely.contains_xy(shape.buffer(pitch / 2) if near is None else shape.buffer(pitch / 2).difference(near), XX, YY)] = gr.HARD
    pins = {}
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            r = _pad_box(pad)
            through = pad.GetAttribute() in (pcbnew.PAD_ATTRIB_PTH, pcbnew.PAD_ATTRIB_NPTH)
            nm = pad.GetNetname()
            val = nid.get(nm, gr.HARD) if pad.GetAttribute() != pcbnew.PAD_ATTRIB_NPTH else gr.HARD
            layers = []
            if through:
                layers = [-1]
            else:
                for lyr, i in lid.items():
                    if pad.IsOnLayer(lyr):
                        layers.append(i)
            for l in layers:
                g_ = extra.get(nm, 0.0)
                if pad.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH:
                    # a hole keeps the board's hole clearance from copper; the net discs already carry the net clearance
                    g_ = max(g_, mm(board.GetDesignSettings().m_HoleClearance) - rules.clearance)
                grid.fill_rect(l, *r, val, 0, grow=g_)
            if nm and val > 0 and pad.GetAttribute() != pcbnew.PAD_ATTRIB_NPTH and layers:
                c = pad.GetPosition()
                pins.setdefault(nm, []).append((mm(c.x), mm(c.y), layers[0], r, _copper(pad, next(k for k in lid if pad.IsOnLayer(k)))))
    for t in board.GetTracks():
        nm = t.GetNetname()
        val = nid.get(nm, gr.HARD)
        if t.Type() == pcbnew.PCB_VIA_T:
            grid.fill_disc(-1, mm(t.GetPosition().x), mm(t.GetPosition().y), _via_width(t) / 2 + max(0.0, rules.via_hole_clr - (_via_width(t) - mm(t.GetDrill())) / 2 - rules.clearance) + 0.5 * pitch, val)
        elif t.GetLayer() in lid:
            grid.fill_segment(lid[t.GetLayer()], (mm(t.GetStart().x), mm(t.GetStart().y)),
                              (mm(t.GetEnd().x), mm(t.GetEnd().y)), mm(t.GetWidth()), val)
    # fine-pitch fan-out: a narrow lead (under 0.3 mm) of a part with six or more leads gets a stub and a via straight out of its end before routing
    # (neighbours' clearance discs would otherwise wall the inner leads in); the via stands in for the pad.
    fixed = []           # (net name, [(x,y)...] stub, via xy)
    import math as _m
    for fp in board.GetFootprints():
        pads_ = list(fp.Pads())
        if len(pads_) < 6:
            continue
        cxp, cyp = mm(fp.GetPosition().x), mm(fp.GetPosition().y)
        for pad in pads_:
            nm = pad.GetNetname()
            bx = _pad_box(pad)                              # on the board: a turned part's pads lie across their own axes
            sz = (bx[2] - bx[0], bx[3] - bx[1])
            if (not nm or nm == rules.ground or nm in skip or min(sz) >= 0.3 or pad.GetAttribute() != pcbnew.PAD_ATTRIB_SMD
                    or not pad.IsOnLayer(pcbnew.F_Cu) or nm not in pins):
                continue
            px, py = mm(pad.GetPosition().x), mm(pad.GetPosition().y)
            # only the leads the neighbours' clearance leave no way out of: a via to every lead walls the others in
            # (a bare-board flood from the pad stays within a few hundred cells)
            lay_ = lid.get(pad.GetLayer())
            if lay_ is None:
                continue
            c_ = cls_of.get(nm)
            clr_ = c_.clearance if c_ else rules.clearance
            o_ = gr.disc_offsets((rules.min_width / 2 + clr_ + 0.5 * pitch) / pitch)
            i_ = gr.disc_offsets((rules.min_width / 2 + 0.5 * pitch) / pitch)
            z_ = np.zeros(grid.owner.shape, np.uint8)
            st_ = [(grid.cx(px), grid.cy(py))]
            seen_ = set(st_)
            while st_ and len(seen_) < 600:
                x_, y_ = st_.pop()
                for dx_, dy_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    q_ = (x_ + dx_, y_ + dy_)
                    if q_ not in seen_ and gr._free(grid.owner, z_, lay_, q_[0], q_[1], nid[nm], o_, False, i_):
                        seen_.add(q_)
                        st_.append(q_)
            if len(seen_) >= 600:
                continue
            horiz = sz[0] > sz[1]
            ux, uy = (1 if px > cxp else -1, 0) if horiz else (0, 1 if py > cyp else -1)
            half = (sz[0] if horiz else sz[1]) / 2
            c = cls_of.get(nm)
            clr = c.clearance if c else rules.clearance
            fvd = rules.fine_via_dia or rules.via_dia
            vr = fvd / 2
            voffs_mm = vr + max(clr, rules.via_hole_clr - (fvd - (rules.fine_via_drill or rules.via_drill)) / 2) + 0.9 * pitch
            done_ = False
            stub_, core_ = (gr.disc_offsets((rules.min_width / 2 + k + 0.5 * pitch) / pitch) for k in (clr, 0.0))
            for d in (half + 0.30, half + 0.65, half + 1.0, half + 1.35):
                vx, vy = px + ux * d, py + uy * d
                ix, iy = grid.cx(vx), grid.cy(vy)
                ok_ = True
                rc = int(_m.ceil(voffs_mm / pitch))
                for dy in range(-rc, rc + 1):
                    for dx in range(-rc, rc + 1):
                        if dx * dx + dy * dy <= (voffs_mm / pitch) ** 2:
                            xx, yy = ix + dx, iy + dy
                            if not (0 <= xx < grid.W and 0 <= yy < grid.H) or any(
                                    grid.owner[l, yy, xx] not in (0, nid[nm]) for l in range(grid.L)):
                                ok_ = False
                                break
                    if not ok_:
                        break
                ok_ = ok_ and gr._line_free(grid.owner, grid.ripable, lid[pcbnew.F_Cu], grid.cx(px), grid.cy(py), ix, iy, nid[nm], stub_, False, core_)
                if ok_:
                    grid.fill_disc(-1, vx, vy, vr + 0.5 * pitch, nid[nm])
                    grid.fill_segment(lid[pcbnew.F_Cu], (px, py), (vx, vy), rules.min_width, nid[nm])
                    fixed.append((nm, (px, py), (vx, vy)))
                    # the via stands for the pad: every layer, a small box
                    old = [q for q in pins[nm] if abs(q[0] - px) < 1e-6 and abs(q[1] - py) < 1e-6]
                    for q in old:
                        pins[nm].remove(q)
                    pins[nm].append((vx, vy, -1, (vx - 0.1, vy - 0.1, vx + 0.1, vy + 0.1), None))
                    done_ = True
                    break
    # ground pads with no room for a via beside them: a track to the nearest place with room for one, or to ground that has one
    gnd_left, gnd_routes = [], []
    if fan["skipped"]:
        g_ = gr.Net(nid[rules.ground], rules.ground, [], rules.min_width, rules.clearance, rules.via_dia, rules.via_drill, via_hole_clr=rules.via_hole_clr)
        r_ = gr.Router(grid, [g_], log=log)
        where = {(mm(pad.GetPosition().x), mm(pad.GetPosition().y), "F" if pad.IsOnLayer(pcbnew.F_Cu) else "B"): pad
                 for fp in board.GetFootprints() for pad in fp.Pads() if pad.GetNetname() == rules.ground}
        plane = _plane(board, rules.ground)
        under = None if plane is None else shapely.contains_xy(plane.buffer(-rules.via_dia / 2), XX, YY)
        on = [(mm(v.GetPosition().x), mm(v.GetPosition().y), -1, (0, 0, 0, 0)) for v in joined]
        for name, xy in zip(fan["skipped"], fan["at"]):
            pad = where[xy]
            lay = next(k for k in lid if pad.IsOnLayer(k))
            c = pad.GetPosition()
            pin = (mm(c.x), mm(c.y), lid[lay], _pad_box(pad), _copper(pad, lay))
            (gnd_routes if r_.to_plane(g_, pin, on, under) else gnd_left).append(name)
    # nets to route
    todo = []
    neck = 0.15      # power nets are routed at this width, then widened to the class width where the room allows
    prio = {"rf": 0, "pair": 1, "power": 2}
    kinds = {c["name"]: c.get("kind", "signal") for c in rules.classes}
    for nm, pl in pins.items():
        if nm == rules.ground or nm in skip or len(pl) < 2:
            continue
        c = cls_of.get(nm)
        w = c.width if c else rules.min_width
        clr = c.clearance if c else rules.clearance
        layers = [lcore[x] for x in c.layers if x in lcore] if c and c.layers else None
        isp = bool(c) and kinds.get(c.name) == "power"
        pref_l = -1
        if c and kinds.get(c.name) == "pair" and layers and len(layers) == 1:
            # a pair runs on its inner layer between the grounds; its pads are on the outer layer, so a short outer-layer
            # escape to the via is allowed (priced per cell) rather than a via in every pad
            pref_l = layers[0]
            layers = [layers[0]] + [lcore[x] for x in (lnames[0],) if x in lcore and lcore[x] != layers[0]]
        todo.append(gr.Net(nid[nm], nm, pl, min(w, neck) if isp else w, clr, c.via_dia if c else rules.via_dia,
                           c.via_drill if c else rules.via_drill, layers,
                           (3 if nm in prefer else prio.get(kinds.get(c.name if c else "", "signal"), 5)), w if isp and w > neck else 0.0,
                           extra.get(nm, 0.0), pref_l, via_hole_clr=rules.via_hole_clr))
    if os.environ.get('ONLY_NETS'):   # diagnostic: route just these nets
        todo = [n for n in todo if n.name in os.environ['ONLY_NETS'].split(',')]
    for n in todo:
        xs_ = [p[0] for p in n.pins]; ys_ = [p[1] for p in n.pins]
        n.hpwl = (max(xs_) - min(xs_)) + (max(ys_) - min(ys_))
    mode = os.environ.get("NET_ORDER", "short")      # short (default): short nets first; long: long first; seedN: shuffled within a priority class (noise test)
    if mode.startswith("seed"):
        import random
        rnd_ = random.Random(int(mode[4:] or 0))
        todo.sort(key=lambda n: (n.priority, rnd_.random()))
    else:
        todo.sort(key=lambda n: (n.priority, n.hpwl if mode == "short" else -n.hpwl))
    dirs = [0 if k % 2 else 1 for k in range(len(lnames))]
    dirs[0] = 2
    dirs[-1] = 2
    if os.environ.get('GRID_DUMP'):
        np.save(os.environ['GRID_DUMP'], grid.owner); json.dump({'x0': grid.x0, 'y0': grid.y0, 'pitch': pitch, 'nid': nid, 'layers': lnames}, open(os.environ['GRID_DUMP'] + '.json', 'w'))
    router = gr.Router(grid, todo, layer_dirs=dirs, log=log)
    failed = router.run(todo, rounds=rounds, budget_s=budget_s, negotiate=int(os.environ.get('NEGOTIATE', 0)))
    gr.neck_down(router)
    if os.environ.get('GRID_DUMP'):
        np.save(os.environ['GRID_DUMP'] + '.final', grid.owner)
    widened = gr.widen(router)
    # write back
    layer_of = {i: board.GetLayerID(n) for i, n in enumerate(lnames)}
    byid = {n.id: n for n in todo}
    nets_pc = {n: board.GetNetInfo().GetNetItem(n) for n in names if n}
    wrote = 0
    if gnd_routes:
        byid[g_.id] = g_
        router.routes[g_.id] = r_.routes[g_.id]
    for nid_, routes in router.routes.items():
        net = byid[nid_]
        ni = nets_pc[net.name]
        for r_ in routes:
            if r_[0] == "seg":
                _, l, a, b, w = r_
                t = pcbnew.PCB_TRACK(board)
                t.SetStart(pcbnew.VECTOR2I(MM(a[0]), MM(a[1]))); t.SetEnd(pcbnew.VECTOR2I(MM(b[0]), MM(b[1])))
                t.SetWidth(MM(w)); t.SetLayer(layer_of[l]); t.SetNet(ni)
                board.Add(t)
            else:
                _, p, dia, drill = r_
                v = pcbnew.PCB_VIA(board)
                v.SetPosition(pcbnew.VECTOR2I(MM(p[0]), MM(p[1])))
                v.SetWidth(MM(dia)); v.SetDrill(MM(drill)); v.SetNet(ni); v.SetViaType(pcbnew.VIATYPE_THROUGH)
                board.Add(v)
            wrote += 1
        # tie each route's ends to the pad it starts or ends in
        for r_ in routes:
            pass
    if rules.fab_clearance:
        import dataclasses
        apply_classes(board, [dataclasses.replace(c, clearance=min(c.clearance, rules.fab_clearance)) if c.clearance <= rules.clearance
                              else c for c in classes])
        _default_class(board.GetDesignSettings().m_NetSettings).SetClearance(MM(rules.fab_clearance))
    for nm, a, b in fixed:
        ni = nets_pc[nm]
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(pcbnew.VECTOR2I(MM(a[0]), MM(a[1]))); t.SetEnd(pcbnew.VECTOR2I(MM(b[0]), MM(b[1])))
        t.SetWidth(MM(rules.min_width)); t.SetLayer(pcbnew.F_Cu); t.SetNet(ni)
        board.Add(t)
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(pcbnew.VECTOR2I(MM(b[0]), MM(b[1])))
        v.SetWidth(MM(rules.fine_via_dia or rules.via_dia)); v.SetDrill(MM(rules.fine_via_drill or rules.via_drill)); v.SetNet(ni); v.SetViaType(pcbnew.VIATYPE_THROUGH)
        board.Add(v)
    if pours:
        # one plane layer shared by several rails: the layer is divided by proximity (Voronoi cells of every rail's
        # pad and via points, merged per rail) so no rail's region wraps around another's pads
        from shapely.geometry import MultiPoint, Point
        from shapely.ops import voronoi_diagram
        for play in sorted({pl for _, pl in pours}):
            rails = [pn for pn, pl in pours if pl == play]
            pts_by = {}
            for pnet in rails:
                pp = [(mm(p.GetPosition().x), mm(p.GetPosition().y)) for fp in board.GetFootprints() for p in fp.Pads() if p.GetNetname() == pnet]
                pp += [(mm(t.GetPosition().x), mm(t.GetPosition().y)) for t in board.GetTracks() if t.Type() == pcbnew.PCB_VIA_T and t.GetNetname() == pnet]
                pts_by[pnet] = pp
            allp = [(xy, pn) for pn, pp in pts_by.items() for xy in pp]
            if len(allp) < 3:
                continue
            region = avail.buffer(-0.40)
            cells = voronoi_diagram(MultiPoint([xy for xy, _ in allp]), envelope=region.buffer(5))
            owner = {}
            for cell in cells.geoms:
                for xy, pn in allp:
                    if cell.contains(Point(xy)):
                        owner.setdefault(pn, []).append(cell)
                        break
            for pnet in rails:
                if pnet not in owner:
                    continue
                shape = unary_union(owner[pnet]).intersection(region)
                polys_ = [shape] if shape.geom_type == "Polygon" else [g for g in getattr(shape, "geoms", []) if g.geom_type == "Polygon"]
                for poly in polys_:
                    z = pcbnew.ZONE(board)
                    z.SetLayer(getattr(pcbnew, play.replace(".", "_"))); z.SetNet(board.GetNetInfo().GetNetItem(pnet))
                    z.SetZoneName(f"{pnet} pour"); z.SetLocalClearance(MM(rules.clearance)); z.SetMinThickness(MM(rules.min_width))
                    ol = z.Outline(); ol.NewOutline()
                    for x_, y_ in list(poly.exterior.coords)[:-1]:
                        ol.Append(MM(x_), MM(y_))
                    board.Add(z)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.Save(str(pcb_out))
    work = Path(tempfile.mkdtemp(prefix="gridroute-"))
    rep = drc(Path(pcb_out), work / "drc.json")
    rep["classes"] = [c.__dict__ for c in classes]
    rep["groundFanout"] = fan
    rep["gridFailedNets"] = sorted([*failed.values(), *([rules.ground] if gnd_left else [])])
    rep["groundByRouter"] = {"joined": gnd_routes, "open": gnd_left}
    rep["openPins"] = {byid[i].name: n for i, n in router.open_pins.items()}
    rep["onlyKiCadFoundOpen"] = sorted(set(rep["openNets"]) - set(rep["gridFailedNets"]))
    rep["gridRoutedNets"] = len(todo) - len(failed)
    rep["fineFanoutVias"] = len(fixed)
    rep["pourFanout"] = pour_fan
    rep["powerWidened"] = {k: v for k, v in widened.items()}
    rep["work"] = str(work)
    return rep


def restrict_layers(dsn: str, classes: list[NetClass]) -> str:
    """Add (circuit (use_layer ...)) to each class that limits its layers: the DSN a board exports
    has no way to say a net stays on one layer."""
    for c in classes:
        if not c.layers:
            continue
        m = re.search(r"\(class " + re.escape(c.name) + r"\b", dsn)
        if not m:
            continue
        i = dsn.index("(rule", m.end())
        use = "(circuit (use_layer " + " ".join(c.layers) + ")) "
        dsn = dsn[:i] + use + dsn[i:]
    return dsn


def freerouting(dsn: Path, ses: Path, jar: str, passes: int = 20, timeout: int = 1800, threads: int = 4) -> str:
    """Run Freerouting headless; returns its log tail. Version 2.x (`--gui.enabled=false`)."""
    cmd = ["java", "-jar", jar, "--gui.enabled=false", "-de", str(dsn), "-do", str(ses), "-mp", str(passes)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        log = r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        log = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        log += "\n[timeout]"
    return log


_NET = re.compile(r"\[([^\[\]]*)\](?: \(| of | on |$)")


def _net_of(text: str) -> str:
    """The net in KiCad's words for an item: "Pad 3 [GND] of U1 on F.Cu", "Zone [GND] on In1.Cu", "Via [SDA] on F.Cu - B.Cu"."""
    m = _NET.search(text)
    return m[1] if m else ""


def read_report(text: str) -> tuple[dict, list]:
    """(violations by type, [[item, item] of each missing connection]) of the text report KiCad writes (WriteDRCReport)."""
    by, missing, kind = {}, [], None
    for line in text.splitlines():
        m = re.match(r"\[(\w+)\]: ", line)
        if m:
            kind = m[1]
            if kind == "unconnected_items":
                missing.append([])
            else:
                by[kind] = by.get(kind, 0) + 1
        elif kind == "unconnected_items" and line.strip().startswith("@("):
            missing[-1].append(line.split("): ", 1)[-1].strip())
    return by, missing


def drc(pcb: Path, out_json: Path) -> dict:
    """KiCad's own check, under the rules of the project file beside the board (`<board>.kicad_pro`; without one KiCad's own defaults
    hold, and `rules` says so). `violations` by type; `unconnected`, the connections missing; `openNets`, how many on each net. Every
    net counts, the ground's too: a plane that does not reach a pad leaves its net open. Fill the zones first.

    KiCad 8 and later by `kicad-cli pcb drc`. KiCad 7's has no such command: there its Python writes the same check's report."""
    pcb, out_json = Path(pcb), Path(out_json)
    out_json.unlink(missing_ok=True)                        # never read an older run's
    r = None
    if shutil.which("kicad-cli"):
        r = subprocess.run(["kicad-cli", "pcb", "drc", "--severity-all", "--format", "json", "--all-track-errors",
                            "-o", str(out_json), str(pcb)], capture_output=True, text=True)
    if out_json.exists():
        d = json.loads(out_json.read_text())
        by = {}
        for v in d.get("violations", []):
            by[v["type"]] = by.get(v["type"], 0) + 1
        missing = [[i.get("description", "") for i in v.get("items", [])] for v in d.get("unconnected_items", [])]
    else:
        pcbnew = _pcbnew()
        txt = out_json.with_suffix(".rpt")
        txt.unlink(missing_ok=True)
        if not pcbnew.WriteDRCReport(pcbnew.LoadBoard(str(pcb)), str(txt), pcbnew.EDA_UNITS_MILLIMETRES, True) or not txt.exists():
            raise RuntimeError("KiCad's rule check did not run: " + ((r.stderr or r.stdout)[-300:] if r else "no kicad-cli, and its Python wrote no report"))
        d = {"report": txt.read_text()}
        by, missing = read_report(d["report"])
    nets = {}
    for q in missing:
        n = next((x for x in map(_net_of, q) if x), "")
        nets[n] = nets.get(n, 0) + 1
    pro = pcb.with_suffix(".kicad_pro")
    return {"violations": by, "unconnected": len(missing), "openNets": dict(sorted(nets.items())), "rules": pro.name if pro.exists() else "KiCad's defaults",
            "raw": d}


def route_board(pcb_in: str, rules: Rules, pcb_out: str, jar: str, passes: int = 20, timeout: int = 1800,
                work: str | None = None, keep_nets_unrouted=()) -> dict:
    """Class the nets, route with Freerouting, read the result, run KiCad DRC. Returns the report."""
    pcbnew = _pcbnew()
    work = Path(work or tempfile.mkdtemp(prefix="pcbroute-"))
    work.mkdir(parents=True, exist_ok=True)
    board = pcbnew.LoadBoard(str(pcb_in))
    names = [n for n in board.GetNetsByName().keys()]
    classes = net_classes(rules, [str(n) for n in names])
    apply_classes(board, classes)
    extra = {n: max(0.0, c.clearance - rules.clearance) for c in classes for n in c.nets}
    fan = gnd_fanout(board, rules, extra=extra)
    prepared = work / "prepared.kicad_pcb"
    board.Save(str(prepared))
    dsn = work / "board.dsn"
    pcbnew.ExportSpecctraDSN(board, str(dsn))
    dsn.write_text(restrict_layers(dsn.read_text(), classes))
    ses = work / "board.ses"
    log = freerouting(dsn, ses, jar, passes, timeout)
    (work / "freerouting.log").write_text(log)
    if not ses.exists():
        raise RuntimeError("Freerouting wrote no session; log tail:\n" + log[-1500:])
    board = pcbnew.LoadBoard(str(prepared))
    pcbnew.ImportSpecctraSES(board, str(ses))
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.Save(str(pcb_out))
    rep = drc(Path(pcb_out), work / "drc.json")
    rep["classes"] = [c.__dict__ for c in classes]
    rep["groundFanout"] = fan
    rep["work"] = str(work)
    return rep


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pcb")
    ap.add_argument("rules")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jar", default=os.environ.get("FREEROUTING_JAR", "freerouting.jar"))
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args(argv)
    rep = route_board(a.pcb, Rules.load(a.rules), a.out, a.jar, a.passes, a.timeout)
    rep.pop("raw", None)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
