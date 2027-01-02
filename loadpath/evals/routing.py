"""Our trace routing on boards their makers routed, judged by KiCad's own rule check: `python3 -m loadpath.evals.routing OUT [ID ...]`.

Needs KiCad's Python (`pcbnew`; 7 or later), so the system's python3 and not a bare virtual environment. Issue #268.

Each board is the maker's own file, openly licensed and pinned in `truth/manifest.json`. Three readings of it, all by `pcbroute.drc` with the maker's
rules (the project file beside the board, or the board's own where it has none), its zones filled and every net counted, the ground's too:

- **maker**: as published. What it fails is the board's own (an antenna drawn over its feed, a pad by the edge), so it is the bar, not zero.
- **bare**: every track and via taken off a copy: how many connections there are to make.
- **ours**: `pcbroute.route_grid` on the bare copy, with the maker's least clearance, each net no wider than its narrowest track of the maker's, the maker's
  smallest via and the layers the maker put tracks on.

`added` are the faults of a kind past the maker's count. `silent` are the nets KiCad finds open that the router's own list does not have: a fault of ours however few they are.
A width chosen so is not the maker's width everywhere, and nothing here reads signal quality, pairs or heat. One watch in three versions: no claim about boards in general.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

KINDS = ("clearance", "hole_clearance", "hole_near_hole", "track_width", "shorting_items", "tracks_crossing", "copper_edge_clearance", "annular_width",
         "via_diameter", "drill_out_of_range", "items_not_allowed", "track_dangling", "via_dangling")
BOARDS = {"watchy-v3": ("watchy-v3-kicad", "watchy-v3-project"), "watchy-v2": ("watchy-v2-kicad", None), "watchy-v1": ("watchy-kicad", None)}


def _rules(board):
    """The maker's rules and habits as `pcbroute.Rules`, and the layers it put tracks on."""
    from .. import pcbroute as pr
    pcbnew = pr._pcbnew()
    mm = pcbnew.ToMM
    ds = board.GetDesignSettings()
    least, vias, used = {}, set(), set()
    for t in board.GetTracks():
        if t.Type() == pcbnew.PCB_VIA_T:
            vias.add((round(pr._via_width(t), 4), round(mm(t.GetDrill()), 4)))
        else:
            n, w = str(t.GetNetname()), round(mm(t.GetWidth()), 4)
            least[n] = min(w, least.get(n, w))
            used.add(t.GetLayer())
    classes = {}
    for n, w in least.items():
        classes.setdefault(w, []).append(n)
    via = min(vias)
    rules = pr.Rules(None, [{"name": f"w{w}", "nets": sorted(v), "width": w} for w, v in sorted(classes.items())],
                     clearance=max(mm(pr._default_class(ds.m_NetSettings).GetClearance()), mm(ds.m_MinClearance)), min_width=max(mm(ds.m_TrackMinWidth), min(classes)),
                     via_dia=via[0], via_drill=via[1], via_hole_clr=mm(ds.m_HoleClearance))
    return rules, [board.GetLayerName(k) for k in board.GetEnabledLayers().CuStack() if k in used] if hasattr(board.GetEnabledLayers(), "CuStack") else [
        board.GetLayerName(k) for k in sorted(used)]


def measure(name: str, out: str, budget_s: int = 300, log=lambda *_: None) -> dict:
    from .. import pcbroute as pr
    from .interiors import source as fetch
    pcbnew = pr._pcbnew()
    os.makedirs(out, exist_ok=True)
    at = {k: os.path.join(out, f"{name}-{k}.kicad_pcb") for k in ("maker", "bare", "ours")}
    pcb, pro = BOARDS[name]
    for k in at:
        if pro:
            shutil.copy(fetch(pro), at[k].replace(".kicad_pcb", ".kicad_pro"))
    shutil.copy(fetch(pcb), at["maker"])
    board = pcbnew.LoadBoard(at["maker"])
    rules, layers = _rules(board)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.Save(at["maker"])
    for t in list(board.GetTracks()):
        board.Delete(t)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.Save(at["bare"])
    rep = pr.route_grid(at["bare"], rules, at["ours"], routing_layers=layers, budget_s=budget_s, log=log)
    if pro:                                                 # saving a board rewrites its project: the check is under the maker's
        for k in at:
            shutil.copy(fetch(pro), at[k].replace(".kicad_pcb", ".kicad_pro"))
    got = {k: pr.drc(p, os.path.join(out, f"{name}-{k}.json")) for k, p in at.items()}
    r = {"board": name, "layers": layers, "connections": got["bare"]["unconnected"], "nets": len(got["bare"]["openNets"]),
         "routerOpen": rep["gridFailedNets"], "silent": sorted(set(got["ours"]["openNets"]) - set(rep["gridFailedNets"]))}
    for k in at:
        r[k] = {"open": got[k]["unconnected"], "openNets": got[k]["openNets"], "faults": {t: got[k]["violations"][t] for t in KINDS if got[k]["violations"].get(t)}}
    r["added"] = {t: n - r["maker"]["faults"].get(t, 0) for t, n in r["ours"]["faults"].items() if n > r["maker"]["faults"].get(t, 0)}
    return r


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if not a:
        print(__doc__)
        return 2
    rs = []
    for n in a[1:] or BOARDS:
        rs.append(r := measure(n, a[0]))
        print(f"{n}: {r['ours']['open']} of {r['connections']} connections open (the maker's: {r['maker']['open']}), ground {r['ours']['openNets'].get('GND', 0)}; "
              f"clearance {r['ours']['faults'].get('clearance', 0)} (the maker's {r['maker']['faults'].get('clearance', 0)}); faults past the maker's: {r['added'] or 'none'}; "
              f"open nets the router did not name: {', '.join(r['silent']) or 'none'}", flush=True)
    with open(os.path.join(a[0], "routing.json"), "w") as f:
        json.dump(rs, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
