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

    @classmethod
    def load(cls, path) -> "Rules":
        d = json.loads(Path(path).read_text())
        return cls(Stackup.from_dict(d["stackup"]) if d.get("stackup") else None, d["classes"],
                   d.get("clearance", 0.1), d.get("minWidth", 0.1), d.get("viaDia", 0.4),
                   d.get("viaDrill", 0.2), d.get("rise", 10.0), d.get("ground", "GND"))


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
            why = f"{c.get('z0', 50.0)} ohm microstrip on {layer}: h {h} mm, er {er}, t {rules.stackup.thickness(layer)} mm"
            out.append(NetClass(c["name"], nets, w, c.get("clearance", max(clr, w)), rules.via_dia, rules.via_drill,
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
            out.append(NetClass(c["name"], nets, w, clr, rules.via_dia, rules.via_drill, layers, why))
        else:
            out.append(NetClass(c["name"], nets, c.get("width", rules.min_width), clr, rules.via_dia,
                                rules.via_drill, layers, c.get("why", "fab minimum")))
    return out


# --------------------------------------------------------------------------- KiCad + Freerouting


def _pcbnew():
    sys.path.append("/usr/lib/python3/dist-packages")
    import pcbnew
    return pcbnew


def apply_classes(board, classes: list[NetClass]):
    """Write the classes into the board's design settings (and so into the DSN)."""
    pcbnew = _pcbnew()
    MM = pcbnew.FromMM
    ns = board.GetDesignSettings().m_NetSettings
    ns.ClearNetclasses()
    ns.ClearNetclassPatternAssignments()
    for c in classes:
        nc = pcbnew.NETCLASS(c.name)
        nc.SetTrackWidth(MM(c.width))
        nc.SetClearance(MM(c.clearance))
        nc.SetViaDiameter(MM(c.via_dia))
        nc.SetViaDrill(MM(c.via_drill))
        if c.diff_gap:
            nc.SetDiffPairGap(MM(c.diff_gap))
            nc.SetDiffPairWidth(MM(c.width))
        ns.SetNetclass(c.name, nc)
        for n in c.nets:
            ns.SetNetclassPatternAssignment(n, c.name)
    board.SynchronizeNetsAndNetClasses(False)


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


def drc(pcb: Path, out_json: Path) -> dict:
    """KiCad's own check: violations and unconnected items, counted by type."""
    subprocess.run(["kicad-cli", "pcb", "drc", "--severity-all", "--format", "json", "--all-track-errors",
                    "-o", str(out_json), str(pcb)], capture_output=True, text=True)
    d = json.loads(Path(out_json).read_text())
    by = {}
    for v in d.get("violations", []):
        by[v["type"]] = by.get(v["type"], 0) + 1
    return {"violations": by, "unconnected": len(d.get("unconnected_items", [])), "raw": d}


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
    board.Save(str(pcb_out))
    rep = drc(Path(pcb_out), work / "drc.json")
    rep["classes"] = [c.__dict__ for c in classes]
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
