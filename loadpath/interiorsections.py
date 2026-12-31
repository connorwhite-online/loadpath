"""
Section pictures through every component of a finished product.

Numbers alone missed a board held on one edge that anyone would have seen in
a section. For each component (with what is installed on it) this cuts the
product on the three planes through its middle and draws the plastic, the
component and its neighbours to scale, with how far it can slide each way
before something stops it (interior.py's reading, so picture and numbers
are the same measurement).
"""
from __future__ import annotations

import math
import os

import numpy as np

__all__ = ["section_pictures"]

_NEIGHBOUR = "#c9d6e8"
_PLASTIC = "#5b5f66"
_SUBJECT = "#e8a33d"
_BAD, _GOOD = "#c62828", "#2e7d32"


def _loops(mesh, axis: int, at: float):
    """Closed outlines of a mesh cut at `at` along `axis`, as (u, v)."""
    from .reconstruct import manifold_from_trimesh
    a, b = (axis + 1) % 3, (axis + 2) % 3
    turn = axis == 1                                              # drawn as (x, z), not (z, x)
    m = mesh.copy()
    m.vertices = np.asarray(m.vertices)[:, [a, b, axis]]          # a cyclic turn keeps the winding
    m.merge_vertices()
    return [np.asarray(p)[:, ::-1] if turn else np.asarray(p) for p in manifold_from_trimesh(m).slice(float(at)).to_polygons()]


def _fill(ax, loops, color, z):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    if not loops:
        return
    v, c = [], []
    for p in loops:
        v += [*p, p[0]]
        c += [Path.MOVETO] + [Path.LINETO] * (len(p) - 1) + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), facecolor=color, edgecolor="#222222", lw=0.4, zorder=z))


def _state(g, along: str, side: str, holding: dict, clearance: dict) -> tuple[bool, str]:
    """(good, what to write beside the gap) of one arrow, from the rows the
    score is made of, so the picture cannot say more than the score."""
    row = next(q for q in holding["rows"] if q["subject"] == g)
    state = row["directions"][side + along]["state"]
    room = next((q["verdict"] for q in clearance["rows"] if q["subject"] == f"{g} along {along}"), None)
    word = "" if state in ("held", "loose", "open") else " not a stop"
    return state == "held" and room != "fail", word or (" no room" if room == "fail" else "")


def section_pictures(r, travel: dict, folder: str, holding: dict, clearance: dict) -> list[dict]:
    """One picture per component group into `folder`; [{subject, path, planes}]."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    os.makedirs(folder, exist_ok=True)
    by_group = {g: {} for g in r.groups}
    groups = [(g, ids, i) for g, ids in r.groups.items() for i in ids]
    for g, ids, subject in groups:
        mid = r.comps[subject].mesh.bounds.mean(axis=0)
        limit = r.fit(g)[1]
        size = r.hi - r.lo + 6.0
        wide = np.array([size[0], size[0], size[1]])               # one scale across the three
        scale = 15.0 / (wide.sum() + 0.12 * wide.sum())
        fig = Figure(figsize=(15, max(size[1], size[2]) * scale + 1.6), dpi=110)
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(1, 3, width_ratios=wide)
        for n, k in enumerate((2, 1, 0)):
            ax = fig.add_subplot(grid[0, n])
            a, b = sorted(((k + 1) % 3, (k + 2) % 3))
            for o in r.bodies():
                lo, hi = o.mesh.bounds
                if not lo[k] < mid[k] < hi[k]:
                    continue
                mine = o.id in ids and o.role == "component"
                _fill(ax, _loops(o.mesh, k, mid[k]), _PLASTIC if o.role == "part" else _SUBJECT if mine else _NEIGHBOUR,
                      3 if mine else 2)
            lo, hi = r.comps[subject].mesh.bounds
            for j, along in ((0, a), (1, b)):
                for s, end in ((-1, lo), (1, hi)):
                    t = travel[g][("+" if s > 0 else "-") + "xyz"[along]]
                    p = np.array([mid[a], mid[b]])
                    p[j] = end[along]
                    ok, word = _state(g, "xyz"[along], "+" if s > 0 else "-", holding, clearance)
                    q = p.copy()
                    q[j] += s * (0.07 * float((r.hi - r.lo).max()))
                    ax.annotate("", q, p, arrowprops={"arrowstyle": "->", "color": _GOOD if ok else _BAD, "lw": 1.6},
                                zorder=6)
                    ax.text(*q, "open" if not math.isfinite(t["gap"]) else f"{t['gap']:.1f}{word}", fontsize=9,
                            color="white", ha="center", va="center", zorder=7,
                            bbox={"boxstyle": "round,pad=0.2", "fc": _GOOD if ok else _BAD, "ec": "none"})
            ax.set_xlim(r.lo[a] - 3, r.hi[a] + 3)
            ax.set_ylim(r.lo[b] - 3, r.hi[b] + 3)
            ax.set_aspect("equal")
            ax.set_title(f"cut at {'xyz'[k]} = {mid[k]:.1f} mm", fontsize=10)
            ax.set_xlabel("xyz"[a])
            ax.set_ylabel("xyz"[b])
        label = subject if subject == g else f"{subject} on {g}"
        fig.suptitle(f"{r.p.get('name') or 'product'}: {label}   (mm the group can slide before it meets something; "
                     f"red: over {limit:.2f}, no room, or nothing it may rest on)", fontsize=12)
        fig.tight_layout()
        if os.path.basename(subject) != subject:
            raise ValueError("component ids cannot include directory separators")
        p = os.path.join(folder, f"{subject}.png")
        fig.savefig(p)
        picture = {"subject": subject, "path": p, "planes": {"xyz"[k]: round(float(mid[k]), 3) for k in range(3)}}
        if subject == g:
            by_group[g].update(picture)
        else:
            by_group[g].setdefault("installed", []).append(picture)
    return list(by_group.values())
