"""
Manufacturing constraints for parts that are not printed, and the size and
pattern controls that go with them: the rest of what Fusion 360's
generative design offers beside additive.

- **Milling** (`"milling"`): every void must be reachable by a cutter coming
  straight in along one of the access directions. 3-axis mills from one
  side (+z by default), 2.5-axis does the same with flat pocket floors at a
  fixed step-down, and 5-axis is approximated as 3+2 positional machining
  from the six axis directions. `toolDiameter` keeps every slot and inside
  corner at least as wide as the cutter.
- **Casting / molding** (`"casting"`): no undercuts along the draw
  direction. A two-sided mold (the default) pulls halves both ways along the
  draw, so every line parallel to it crosses the part once; a one-sided mold
  pulls one way off a flat parting plane.
- **Circular pattern** (`"pattern"`): N identical sectors round an axis (a
  turret, a hub, a wheel), as Fusion's circular symmetry.
- **Maximum member** (`"maxMember"`): no member thicker than this, the
  counterpart of minMember.

Access is one operator for milling and casting. A cell is blocked from
direction d when anything solid lies between it and the outside along d;
it must then be solid itself, because neither a cutter nor a mold half can
get there. With several access directions a cell has to be blocked from
all of them:

    accessible_i = min over d of  max(x_j : j on the ray from i along d)

which is a cumulative max per direction (exact, with the gradient routed to
the cell that set the max) and a min across directions. It runs on the
projected densities like the AM filter (am.py), so material that would
leave an undercut is credited as filled, and the optimizer stops putting it
there. Casting two-sided along z is access from +z and -z; 3-axis milling
from the top is access from +z, the same as a one-sided mold.

The cutter's radius and the 2.5-axis floors are applied exactly to the
delivered design (`machinable`): the void a flat end mill of that radius, or a
wider one where the cut is deeper than four of its diameters, can sweep from
each side with its holder clear of the part, with each pocket's depth rounded up to the step-down,
and everything else in the design space filled. It only adds material, so
it can only lower stress; the final analysis runs on the filled part. The
same fill is also held as passive solid inside the optimization once the
projection is sharp (simp, SimpOptions.tool_fill), so its volume is paid
for there instead of appearing at delivery.

Draft (`casting.draft`, degrees) is built into the delivered surface:
reconstruct takes the drafted closure of the meshed field
(`drafted_distance`, every wall leaning in going away from the parting
plane) and leans the design space's own walls in the same way, leaving
the user's interfaces (bores, bosses, mounting faces) exact. On the
optimizer's grid a degree or two moves a wall well under a cell, so it
is not modelled in the loop; it only adds material (except along the
design space's walls), and the delivered part is analysed with it.
`draft_report` reads the draft of every facet against the mold half
that releases it.

`machining_report` gives a milled part's tool reach (void the smallest
cutter cannot reach, how many diameters a cutter must stand out of its
holder) and a rough time and
cost: roughing with a 10 mm cutter, rest machining with the smallest,
finishing passes over the machined area, setups from the directions that
cut, at per-family rates (MACHINING) a study can override.

The maximum member is the local volume constraint of Wu, Aage, Westermann &
Sigmund (2018, "Infill optimization for additive manufacturing", IEEE TVCG
24): the solid share of every ball round a design cell stays under ALPHA. A
slab thicker than the limit fills the ball past it. The ball is sized so a
flat slab exactly maxMember thick reads ALPHA (a ball of radius R cut by a
centred slab of half-thickness h holds 1.5 u - 0.5 u^3 of solid, u = h/R);
a round strut of the same diameter reads less, so for struts the limit is
looser. Instead of one aggregated constraint each violating ball adds a
penalty to the optimality-criteria update, as a cost on top of volume,
whose weight grows while any ball is over: thick members hollow out or split
in two, and the volume they free goes where the stiffness is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

__all__ = ["Access", "Pattern", "AccessFilter", "MaxMember", "parse_milling", "parse_casting", "parse_foundry",
           "parse_pattern", "tie_groups", "machinable", "member_thickness", "report", "AXIS_DIRECTIONS",
           "drafted_distance", "parting_index", "draft_report", "machining_report", "MACHINING"]

AXIS_DIRECTIONS = [(a, s) for a in range(3) for s in (1, -1)]
# Solid share of a ball allowed by maxMember.
ALPHA = 0.85
# Ball radius / maxMember for which a slab maxMember thick reads ALPHA.
_BALL = 0.754

# Machining cost model (machining_report), per material family: roughing
# metal removal rate with a 10 mm end mill (cm^3/min, a mid-size VMC at
# conservative job-shop parameters), finishing feed (mm/min) and stock
# price ($/kg, bar or plate). Every figure can be overridden per study
# (milling.rates). Rough on purpose: the point is ranking designs and
# showing where the minutes go, not a quote.
MACHINING = {
    "plastic":   {"roughingRate": 30.0, "finishFeed": 2000.0, "stockPerKg": 15.0},
    "aluminium": {"roughingRate": 25.0, "finishFeed": 1500.0, "stockPerKg": 10.0},
    "titanium":  {"roughingRate": 2.5, "finishFeed": 300.0, "stockPerKg": 45.0},
    "steel":     {"roughingRate": 6.0, "finishFeed": 600.0, "stockPerKg": 4.0},
    "stainless": {"roughingRate": 4.0, "finishFeed": 400.0, "stockPerKg": 9.0},
    "nickel":    {"roughingRate": 1.5, "finishFeed": 200.0, "stockPerKg": 60.0},
}
# machine $/h by axes, $ per setup (fixture, probe, first-article check)
MACHINE_RATE = {2.5: 65.0, 3.0: 75.0, 5.0: 120.0}
PER_SETUP = 40.0
MACHINING_KEYS = {"roughingRate", "finishFeed", "stockPerKg", "machinePerHour", "perSetup", "stepover",
                  "stockMargin"}
# An end mill reaches about four times its diameter past its holder (Hubs, "How to design parts for CNC machining":
# cutting length "typically 3-4 times their diameter"; read 2026-12-31). Deeper needs a wider cutter, or a long-reach
# tool that bends and chatters.
REACH = 4.0
# the cutters a shop has on the shelf from the study's smallest up, and the collet nut that holds each: (largest
# cutter, nut's outside diameter), mm: ER 16, 20, 25 and 32 (Rego-Fix ER catalogue, Hi-Q/ER nuts, 2015)
CUTTERS = (6.0, 8.0, 10.0, 12.0, 16.0, 20.0)
NUTS = ((10.0, 28.0), (13.0, 34.0), (16.0, 42.0), (20.0, 50.0))
# turning the part over more than this is excessive (Hubs, same page: three or four is "often acceptable")
SETUPS_WARN = 4
# draft read on mesh facets: tolerance (deg) for facet noise, and the
# extra draft reconstruct builds in so the meshed walls clear the request
DRAFT_TOL = 0.5
DRAFT_MARGIN = 1.0
# ...at mesh cells up to this size (mm); coarser cells read walls shallower,
# so the margin grows in proportion (the coarse eval tier's 0.97 mm cells
# left the cast arm link 373 mm^2 under draft at 1 deg, against 300)
DRAFT_MARGIN_STEP = 0.55


def _label(d):
    return ("+" if d[1] > 0 else "-") + "xyz"[d[0]]


def _axis_direction(v, field_name):
    s = str(v).strip().lower()
    if len(s) == 1:
        s = "+" + s
    if len(s) != 2 or s[0] not in "+-" or s[1] not in "xyz":
        raise ValueError(f"{field_name} entries are axis directions like '+z' or '-x' "
                         f"(tilted directions are not supported yet), got {v!r}")
    return "xyz".index(s[1]), (1 if s[0] == "+" else -1)


@dataclass
class Access:
    """Which way a cutter or mold half reaches the part."""
    kind: str                         # "milling" | "casting"
    directions: list                  # (axis, sign): the side the cutter comes from / a mold half pulls toward
    axes: float | None = None         # milling: 2.5, 3 or 5
    tool_radius: float | None = None  # mm
    step: float | None = None         # mm between 2.5-axis pocket floors
    draw: tuple | None = None         # casting
    draft: float = 0.0                # casting: degrees of draft on every wall the mold pulls off
    parting: float | None = None      # casting: parting plane, mm along the draw axis (None: chosen)
    rates: dict | None = None         # milling: cost-model overrides (MACHINING)
    reach: float | None = None        # milling: how far a cutter stands out of its holder, in its own diameters

    def cutters(self, least: float = 0.0) -> list:
        """The cutters that may be used, smallest first: (radius, reach below the holder or None, holder radius), mm.
        The study's own and every stock size above it, none under `least` mm radius unless it is all there is."""
        if not self.tool_radius:
            return [(0.0, None, 0.0)]
        d0 = 2.0 * self.tool_radius
        if not self.reach:
            return [(max(self.tool_radius, least), None, 0.0)]
        ds = [d0] + [d for d in CUTTERS if d > d0]
        ds = [d for d in ds if d >= 2.0 * least] or ds[-1:]
        return [(0.5 * d, self.reach * d, 0.5 * next((n for c, n in NUTS if d <= c), d + 30.0)) for d in ds]

    def summary(self) -> dict:
        out = {"kind": self.kind, "directions": [_label(d) for d in self.directions]}
        if self.kind == "milling":
            out["axes"] = self.axes
            if self.tool_radius:
                out["toolDiameter"] = 2.0 * self.tool_radius
            if self.step:
                out["stepDown"] = self.step
            if self.reach:
                out["reach"] = self.reach
        else:
            out["draw"] = _label(self.draw)
            out["sides"] = len(self.directions)
            if self.draft:
                out["draft"] = self.draft
            if self.parting is not None:
                out["parting"] = self.parting
        return out


@dataclass
class Pattern:
    """N identical sectors round an axis through `center`."""
    axis: int
    count: int
    center: np.ndarray | None = None

    def summary(self) -> dict:
        out = {"type": "circular", "axis": "xyz"[self.axis], "count": self.count}
        if self.center is not None:
            out["center"] = [float(c) for c in self.center]
        return out


def parse_milling(v) -> Access | None:
    """`"milling": {"axes": 3, "directions": ["+z"], "toolDiameter": 6, "stepDown": 2}`."""
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("milling is an object: {axes: 2.5 | 3 | 5, directions: ['+z', ...], toolDiameter: mm}")
    axes = float(v.get("axes", 3))
    if axes not in (2.5, 3.0, 5.0):
        raise ValueError("milling.axes is 2.5, 3 or 5")
    dirs = v.get("directions")
    if dirs is None:
        dirs = [_label(d) for d in AXIS_DIRECTIONS] if axes == 5 else ["+z"]
    if isinstance(dirs, str):
        dirs = [dirs]
    if not dirs:
        raise ValueError("milling.directions needs at least one direction the cutter comes from")
    parsed = []
    for d in dirs:
        p = _axis_direction(d, "milling.directions")
        if p not in parsed:
            parsed.append(p)
    tool = v.get("toolDiameter")
    if tool is not None and not (isinstance(tool, (int, float)) and tool > 0):
        raise ValueError("milling.toolDiameter is the smallest cutter's diameter in mm (> 0)")
    step = v.get("stepDown")
    if step is not None and not (isinstance(step, (int, float)) and step > 0):
        raise ValueError("milling.stepDown is the spacing of 2.5-axis pocket floors in mm (> 0)")
    if step is not None and axes != 2.5:
        raise ValueError("milling.stepDown is for 2.5-axis milling (axes: 2.5)")
    if axes == 2.5 and step is None:
        step = 2.0
    reach = v.get("reach", REACH)
    if not isinstance(reach, (int, float)) or isinstance(reach, bool) or reach <= 0:
        raise ValueError("milling.reach is how far a cutter stands out of its holder, in cutter diameters (> 0; "
                         f"default {REACH:g}, what an ordinary end mill does)")
    rates = v.get("rates")
    if rates is not None:
        if not isinstance(rates, dict) or any(k not in MACHINING_KEYS for k in rates):
            raise ValueError(f"milling.rates overrides the cost model: keys {sorted(MACHINING_KEYS)}")
        for k, x in rates.items():
            if not isinstance(x, (int, float)) or isinstance(x, bool) or x < 0:
                raise ValueError(f"milling.rates.{k} is a number >= 0")
    return Access("milling", parsed, axes=axes, tool_radius=0.5 * float(tool) if tool else None,
                  step=float(step) if step else None, rates=dict(rates) if rates else None,
                  reach=float(reach) if tool else None)


def parse_casting(v) -> Access | None:
    """`"casting": {"draw": "+z", "sides": 2}`; a string is the draw direction."""
    if v is None:
        return None
    if isinstance(v, str):
        v = {"draw": v}
    if not isinstance(v, dict) or ("draw" not in v and "process" not in v):
        raise ValueError("casting is {draw: '+z', sides: 1 | 2}: the direction the mold opens "
                         "(or {process, alloy} alone for a mold formed round an expendable pattern)")
    if "draw" not in v:
        if v["process"] not in ("investment", "plaster"):
            raise ValueError(f"casting.process '{v['process']}' pulls a pattern or a die out of the mold: "
                             "give casting.draw (only investment and plaster molds need none)")
        return None
    draw = _axis_direction(v["draw"], "casting.draw")
    sides = v.get("sides", 2)
    if sides not in (1, 2):
        raise ValueError("casting.sides is 2 (mold halves pull both ways along the draw) or 1 (one half pulls "
                         "toward draw off a flat parting plane)")
    draft = v.get("draft", 0.0)
    if not isinstance(draft, (int, float)) or isinstance(draft, bool) or not 0.0 <= draft <= 15.0:
        raise ValueError("casting.draft is the draft angle in degrees (0-15; 1-3 is usual for die casting "
                         "and injection molding, 3-5 for sand)")
    parting = v.get("parting")
    if parting is not None and (not isinstance(parting, (int, float)) or isinstance(parting, bool)):
        raise ValueError("casting.parting is the parting plane's coordinate along the draw axis, mm")
    if parting is not None and sides == 1:
        raise ValueError("casting.parting is for two-sided molds; a one-sided mold parts at the part's far face")
    dirs = [draw] if sides == 1 else [draw, (draw[0], -draw[1])]
    return Access("casting", dirs, draw=draw, draft=float(draft),
                  parting=None if parting is None else float(parting))


def parse_foundry(v) -> dict | None:
    """The pour of a `casting` block that names a process: the keyword
    arguments of casting.cast_part, or None when the study only asks for
    mold access."""
    if not isinstance(v, dict) or v.get("process") is None:
        return None
    from .casting import PROCESSES, alloy

    if v["process"] not in PROCESSES:
        raise ValueError(f"casting.process '{v['process']}': one of {sorted(PROCESSES)}")
    out = {"process": v["process"], "alloy_name": v.get("alloy", "a356")}
    alloy(out["alloy_name"])                                  # raises on an unknown alloy
    for key, kw in (("pourTemperature", "pour_temperature"), ("moldTemperature", "mold_temperature"),
                    ("head", "head")):
        if v.get(key) is not None:
            if not isinstance(v[key], (int, float)) or isinstance(v[key], bool):
                raise ValueError(f"casting.{key} is a number")
            out[kw] = float(v[key])
    if v.get("up") is not None:
        _axis_direction(v["up"], "casting.up")
        out["up"] = v["up"]
    risers = v.get("risers", True)
    if not isinstance(risers, bool):
        raise ValueError("casting.risers is true (size risers) or false (the part poured alone)")
    out["risers"] = "auto" if risers else None
    return out


def parse_pattern(v) -> Pattern | None:
    """`"pattern": {"type": "circular", "axis": "z", "count": 6, "center": [x, y, z]}`."""
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("pattern is {type: 'circular', axis: 'z', count: N, center: [x, y, z]}")
    if v.get("type", "circular") != "circular":
        raise ValueError("pattern.type must be 'circular'")
    a = str(v.get("axis", "z")).strip().lower().lstrip("+-")
    if a not in ("x", "y", "z"):
        raise ValueError("pattern.axis is 'x', 'y' or 'z'")
    n = v.get("count")
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError("pattern.count is the number of identical sectors (an integer, at least 2)")
    c = v.get("center")
    if c is not None:
        c = np.asarray(c, float)
        if c.shape != (3,) or not np.all(np.isfinite(c)):
            raise ValueError("pattern.center is a point [x, y, z] on the axis")
    return Pattern("xyz".index(a), n, c)


# --- access ---------------------------------------------------------------

def _cummax(f, axis, sign, track):
    """Max over each cell and everything beyond it toward the `sign` end of
    `axis` (where the cutter comes from), and the axis coordinate of the
    cell that set it."""
    g = np.moveaxis(f, axis, -1)
    if sign > 0:
        g = g[..., ::-1]
    m = np.maximum.accumulate(g, axis=-1)
    idx = None
    if track:
        n = g.shape[-1]
        pos = np.where(g >= m, np.arange(n), 0)
        idx = np.maximum.accumulate(pos, axis=-1)
        if sign > 0:
            idx = (n - 1 - idx)[..., ::-1]
        idx = np.moveaxis(idx, -1, axis)
    if sign > 0:
        m = m[..., ::-1]
    return np.moveaxis(m, -1, axis), idx


class AccessFilter:
    """Same interface as am.AMFilter: forward/backward on full grids."""

    def __init__(self, dims, directions, track: bool = True):
        self.dims = tuple(int(d) for d in dims)
        self.directions = list(directions)
        self.track = track
        self._state = None

    def forward(self, field: np.ndarray) -> np.ndarray:
        vals, idxs = [], []
        for a, s in self.directions:
            m, idx = _cummax(field, a, s, self.track)
            vals.append(m)
            idxs.append(idx)
        if len(vals) == 1:
            out, choice = vals[0], None
        else:
            stack = np.stack(vals)
            choice = np.argmin(stack, axis=0)
            out = np.take_along_axis(stack, choice[None], axis=0)[0]
        self._state = (idxs, choice) if self.track else None
        return out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        if self._state is None:
            raise RuntimeError("AccessFilter.backward needs a tracked forward first")
        idxs, choice = self._state
        flat = np.arange(int(np.prod(self.dims))).reshape(self.dims)
        strides = [self.dims[1] * self.dims[2], self.dims[2], 1]
        coords = np.indices(self.dims)
        out = np.zeros(flat.size)
        for k, (a, _) in enumerate(self.directions):
            g = grad if choice is None else np.where(choice == k, grad, 0.0)
            target = flat + (idxs[k] - coords[a]) * strides[a]
            out += np.bincount(target.ravel(), weights=g.ravel(), minlength=flat.size)
        return out.reshape(self.dims)


def _disk_max(f, r_cells: float):
    """Largest value of a 2D map within a disk (radius in cells) round each cell: a running maximum along
    each of the disk's rows, so the cost grows with the radius and not its square."""
    k = int(np.floor(r_cells + 1e-9))
    if k < 1:
        return f
    n = f.shape[1]
    out = np.full(f.shape, -np.inf)
    for i in range(-k, k + 1):
        w = int(np.floor(np.sqrt(max(r_cells * r_cells + 1e-9 - i * i, 0.0))))
        row = ndimage.maximum_filter1d(f, 2 * w + 1, axis=0, mode="constant", cval=-np.inf) if w else f
        if i < 0:
            out[:, :i] = np.maximum(out[:, :i], row[:, -i:])
        elif i > 0:
            out[:, i:] = np.maximum(out[:, i:], row[:, :n - i])
        else:
            out = np.maximum(out, row)
    return out


def cut_height(h, r: float, reach: float | None = None, holder: float = 0.0, step: float | None = None,
               n: int | None = None):
    """How far down one cutter clears each column of a part whose columns stand `h` high (all in cells; -inf or 0 in
    an empty one): its tip rests on the highest column under it, and no more than `reach` below the highest under its
    holder. The columns outside the map are empty. `step`: floors only at whole steps below the top, `n`."""
    r = r if r >= 1.0 else 0.0
    pad = int(np.ceil(max(r, holder if reach is not None else 0.0))) + 1
    f = np.pad(np.asarray(h, float), pad, constant_values=-np.inf)
    tip = _disk_max(f, r)
    if reach is not None:
        tip = np.maximum(tip, _disk_max(f, holder) - reach)
    if step:
        depth = n - tip
        level = np.floor(np.floor(np.maximum(depth, 0) / step + 1e-9) * step + 1e-9)
        tip = np.where((tip <= 0) | (depth <= 0), tip, n - level)
    return -_disk_max(-tip, r)[pad:-pad, pad:-pad]


def _columns(solid, axis: int, sign: int):
    """Height (cells from the far side) of each column of a bool grid seen from `sign` of `axis`."""
    g = np.moveaxis(solid, axis, -1)
    if sign < 0:
        g = g[..., ::-1]
    return np.where(g.any(-1), g.shape[-1] - np.argmax(g[..., ::-1], axis=-1), 0).astype(float)


def _cut_from(solid, direction, tools, pitch: float, step: float | None = None):
    """The cells some one of `tools` (Access.cutters) clears coming straight in from `direction`."""
    a, sign = direction
    n = solid.shape[a]
    h = _columns(solid, a, sign)
    low = np.min([cut_height(h, r / pitch, None if reach is None else reach / pitch, holder / pitch,
                             step / pitch if step else None, n) for r, reach, holder in tools], axis=0)
    cut = np.arange(n) >= low[..., None] - 1e-9
    return np.moveaxis(cut if sign > 0 else cut[..., ::-1], -1, a)


def machinable(solid: np.ndarray, access: Access, pitch: float) -> np.ndarray:
    """The void a cutter (or mold half) can reach: exact, on a bool grid.
    Returns the bool grid of cells it cannot reach; with a tool radius the
    cutter is a flat end mill of that radius or any stock size above it
    (Access.cutters), each no deeper than it reaches below its holder,
    and with a step-down each pocket's depth is rounded up to it (floors on
    a grid of levels from the stock face). A cutter coming straight in is
    settled by the height of the part under it, so this works on heights."""
    cut = np.zeros_like(solid)
    for d in access.directions:
        cut |= _cut_from(solid, d, access.cutters(), pitch, access.step)
    return ~cut


# --- pattern and ties -----------------------------------------------------

def tie_groups(domain, extrusion: int | None = None, pattern: Pattern | None = None):
    """Label per element: cells with one label share one design value (the
    columns of an extruded part, the sectors of a circular pattern, or
    both). None when nothing is tied."""
    mesh = domain.mesh
    if extrusion is None and pattern is None:
        return None
    if pattern is None:
        a = extrusion
        others = [i for i in range(3) if i != a]
        ij = mesh.elem_ijk[:, others]
        _, columns = np.unique(ij[:, 0] * (domain.dims[others[1]] + 1) + ij[:, 1], return_inverse=True)
        return columns
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = mesh.n_elem
    rows, cols = [], []
    if extrusion is not None:
        cols_ = tie_groups(domain, extrusion, None)
        _, first = np.unique(cols_, return_index=True)
        rows.append(np.arange(n))
        cols.append(first[cols_])
    lut = np.full(domain.dims, -1, np.int64)
    lut[tuple(mesh.elem_ijk.T)] = np.arange(n)
    pts = domain.origin + (mesh.elem_ijk + 0.5) * domain.pitch
    c = pattern.center if pattern.center is not None else domain.origin + 0.5 * np.asarray(domain.dims) * domain.pitch
    a = pattern.axis
    u_ax, v_ax = (a + 1) % 3, (a + 2) % 3
    q = pts - c
    theta = np.mod(np.arctan2(q[:, v_ax], q[:, u_ax]), 2 * np.pi)
    sector = 2 * np.pi / pattern.count
    k = np.floor(theta / sector + 1e-9)
    back = -k * sector
    cu, sv = np.cos(back), np.sin(back)
    p0 = pts.copy()
    p0[:, u_ax] = c[u_ax] + cu * q[:, u_ax] - sv * q[:, v_ax]
    p0[:, v_ax] = c[v_ax] + sv * q[:, u_ax] + cu * q[:, v_ax]
    ijk0 = np.floor((p0 - domain.origin) / domain.pitch).astype(int)
    ok = np.all((ijk0 >= 0) & (ijk0 < np.asarray(domain.dims)), axis=1)
    rep = np.full(n, -1)
    rep[ok] = lut[tuple(ijk0[ok].T)]
    has = rep >= 0
    rows.append(np.arange(n)[has])
    cols.append(rep[has])
    r = np.concatenate(rows)
    cc = np.concatenate(cols)
    g = coo_matrix((np.ones(len(r)), (r, cc)), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    return labels


# --- maximum member -------------------------------------------------------

class MaxMember:
    """Local volume penalty (module docstring). Call with the projected
    densities; returns the excess over ALPHA (as a share of 1 - ALPHA) at
    the worst ball and the 95th percentile over the solid, and the penalty
    gradient per element."""

    def __init__(self, domain, max_member: float, design: np.ndarray):
        from scipy.signal import fftconvolve

        self._conv = lambda f: fftconvolve(f, self.kernel, mode="same")
        self.domain = domain
        r = _BALL * float(max_member) / domain.pitch
        k = int(np.ceil(r))
        i, j, l = np.mgrid[-k:k + 1, -k:k + 1, -k:k + 1]
        self.kernel = ((i * i + j * j + l * l) <= r * r).astype(float)
        self.ijk = tuple(domain.mesh.elem_ijk.T)
        self.design = design
        # normalized by the whole ball: the outside and keep-outs count as
        # void, so a flange along a face reads its own thickness (normalized
        # over the cells that exist, it read as if mirrored: twice as thick)
        self.norm = float(self.kernel.sum())

    def local(self, xp: np.ndarray) -> np.ndarray:
        f = np.zeros(self.domain.dims)
        f[self.ijk] = np.where(self.design, xp, 0.0)   # preserved bosses are not members
        return np.clip(self._conv(f)[self.ijk], 0.0, None) / self.norm

    def __call__(self, xp: np.ndarray):
        """(worst excess, 95th percentile excess over the solid, gradient)."""
        rho = self.local(xp)
        v = np.where(self.design, np.maximum(rho - ALPHA, 0.0) / (1.0 - ALPHA), 0.0)
        solid = self.design & (xp > 0.5)
        over = float(np.percentile(v[solid], 95)) if solid.any() else 0.0
        g = np.zeros(self.domain.dims)
        g[self.ijk] = 2.0 * v / (1.0 - ALPHA) / self.norm
        grad = np.clip(self._conv(g)[self.ijk], 0.0, None) * self.design
        return float(v.max()), over, grad


def member_thickness(solid: np.ndarray, preserved: np.ndarray, pitch: float) -> float:
    """Thickest member (mm) of a bool grid, from the distance transform:
    twice the largest inscribed ball in the solid that keeps clear of
    preserved geometry (a boss is the user's, not a member)."""
    if not solid.any():
        return 0.0
    d = ndimage.distance_transform_edt(np.pad(solid, 1)) [1:-1, 1:-1, 1:-1]
    dp = ndimage.distance_transform_edt(~preserved) if preserved.any() else np.full(solid.shape, np.inf)
    ok = solid & ~preserved & (d <= dp)
    if not ok.any():
        return 0.0
    return float(max(2.0 * d[ok].max() - 1.0, 1.0) * pitch)


ROUGH_BALL = 1.0          # mm: hard edges are counted within this distance of each other
ROUGH_ANGLE = 30.0        # deg: two facets that meet at more than this make a hard edge
ROUGH_TIMES = 2.0         # a clean corner of three edges has 1.5 times the length of one edge through the ball


def rough_edges(mesh) -> float:
    """Length (mm) of hard edges crowded together: pits, steps and torn rims, not drawn corners.

    One edge through a ball of radius R has 2 R of length in it, and a corner of
    three has 3 R; a surface built of small boxes has many times that. An edge
    counts where the ball round it holds more than ROUGH_TIMES 2 R. The milled bell
    crank read 1377 mm with its void filled by boxes and 4 as cutterfield leaves it."""
    from scipy.spatial import cKDTree

    from .profilemill import FILM

    # a step under FILM is within the tolerance the face is cut to (two drawn faces 0.01 mm apart, a boolean's sliver)
    longest = np.linalg.norm(np.diff(mesh.triangles[:, [0, 1, 2, 0]], axis=1), axis=2).max(axis=1)
    tall = 2.0 * mesh.area_faces > FILM * longest
    hard = (mesh.face_adjacency_angles > np.radians(ROUGH_ANGLE)) & tall[mesh.face_adjacency].all(axis=1)
    if not hard.any():
        return 0.0
    ends = np.asarray(mesh.vertices)[mesh.face_adjacency_edges[hard]]
    length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    n = np.maximum(np.ceil(length / (0.25 * ROUGH_BALL)).astype(int), 1)
    own = np.repeat(np.arange(len(n)), n)
    t = (np.arange(len(own)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[own]
    pts = ends[own, 0] + t[:, None] * (ends[own, 1] - ends[own, 0])
    w = length[own] / n[own]
    tree = cKDTree(pts)
    near = tree.sparse_distance_matrix(tree, ROUGH_BALL, output_type="coo_matrix")
    around = np.bincount(near.row, weights=w[near.col], minlength=len(pts))
    return float(w[around > ROUGH_TIMES * 2.0 * ROUGH_BALL].sum())


# --- report ---------------------------------------------------------------

REACH_CELLS = 10          # cells across a milling tool's radius on the reach grid
REACH_MAX_CELLS = 8_000_000


REACH_SHIFTS = (0.0, 1.0 / 3.0, 2.0 / 3.0)   # grid offsets (cells) the delivered mesh is also read on


def reach_grid(mesh, access, design_pitch: float, shift: float = 0.0):
    """The grid tool reach and undercut are read on: (origin, dims, pitch).

    Reach is decided by features finer than the design cell (the crescent a
    10 mm cutter leaves in a 1 mm concave ripple, a 1 mm gap beside a
    wall), so on the design grid it is aliased: one delivered plate read
    5 mm^3 unreachable on the grid the run filled it on and 900 to 1570
    mm^3 on every other (converged value, at 0.25 to 0.5 mm: 950 to 1000).
    Every caller (the run's check, `loadpath verify`, the scorer, the fill
    in reconstruct) reads on this grid, which depends only on the mesh's
    bounds and the tool, so they agree. The pitch is a tenth of the tool
    radius (never coarser than the design cell), coarsened only to stay
    under REACH_MAX_CELLS."""
    b = np.asarray(mesh.bounds, float)
    pitch = float(design_pitch)
    if access is not None and access.tool_radius:
        pitch = min(pitch, float(access.tool_radius) / REACH_CELLS)
    span = b[1] - b[0]
    n = np.prod(np.ceil(span / pitch) + 5)
    if n > REACH_MAX_CELLS:
        pitch *= (n / REACH_MAX_CELLS) ** (1.0 / 3.0)
    lo = b[0] - (2.0 + shift) * pitch
    dims = tuple(int(x) for x in np.ceil(span / pitch) + 5)
    return lo, dims, pitch


def _reach_read(study, mesh, access, design_pitch: float, shift: float):
    """(unreachable, undercut) volumes in mm^3 read on the reach grid offset by `shift` cells."""
    from .verify import voxelize

    rlo, rdims, rp = reach_grid(mesh, access, design_pitch, shift)
    solid, _ = voxelize(mesh, rp, box=(rlo, rlo + np.asarray(rdims) * rp))
    bb = np.asarray(mesh.bounds, float)
    rc = [rlo[i] + (np.arange(rdims[i]) + 0.5) * rp for i in range(3)]
    rin = [(c > bb[0][i]) & (c < bb[1][i]) for i, c in enumerate(rc)]
    stock = rin[0][:, None, None] & rin[1][None, :, None] & rin[2][None, None, :]
    keep = np.zeros(rdims, bool)
    if study.keep_out:
        ctr = rlo + (np.indices(rdims).reshape(3, -1).T + 0.5) * rp
        for r in study.keep_out:
            keep |= r.shape.contains(ctr).reshape(rdims)
        keep = ndimage.binary_dilation(keep, iterations=1)
    hidden = machinable(solid, Access(access.kind, access.directions), rp) & ~solid & stock
    cut = np.zeros_like(solid)
    for c in _reach_by_direction(solid, access, rp, access.tool_radius or 0.0):
        cut |= c
    unreach = ~solid & ~cut & ~keep & stock
    return float(unreach.sum() * rp ** 3), float(hidden.sum() * rp ** 3)


def _second_setup(solid, access, pitch: float, forced) -> dict:
    """The one other side that cuts most of the undercut the drawn keep-outs force."""
    best = {"direction": None, "reaches": 0.0}
    for d in [(a, sg) for a in range(3) for sg in (1, -1)]:
        if d in access.directions:
            continue
        blocked = machinable(solid, Access(access.kind, [d]), pitch)
        share = 1.0 - float((blocked & forced).sum()) / max(int(forced.sum()), 1)
        if share > best["reaches"]:
            best = {"direction": _label(d), "reaches": share}
    return best


def report(study, domain, mesh) -> dict:
    """What the delivered mesh does against the study's manufacturing
    constraints. Milling reach and undercut are read on the reach grid
    (`reach_grid`); member thickness on the design grid."""
    from .verify import voxelize

    out = {}
    access, pattern, mx = study.access, study.pattern, study.max_member
    if access is None and pattern is None and mx is None:
        return out
    lo = domain.origin
    hi = lo + np.asarray(domain.dims) * domain.pitch
    solid, _ = voxelize(mesh, domain.pitch, box=(lo, hi))
    if access is not None:
        if access.kind == "milling":
            rlo, rdims, rp = reach_grid(mesh, access, domain.pitch)
            rsolid, _ = voxelize(mesh, rp, box=(rlo, rlo + np.asarray(rdims) * rp))
            shifted = [_reach_read(study, mesh, access, domain.pitch, sh) for sh in REACH_SHIFTS[1:]]
        else:
            rlo, rdims, rp, rsolid = domain.origin, domain.dims, domain.pitch, solid
        v = rp ** 3
        rough = Access(access.kind, access.directions)   # exact access, no cutter radius or floors
        blocked = machinable(rsolid, rough, rp)
        # (only inside the part's bounding box: the grid's margin under the
        # part's bottom face is air no cutter was ever meant to reach)
        bb = np.asarray(mesh.bounds, float)
        rc = [rlo[i] + (np.arange(rdims[i]) + 0.5) * rp for i in range(3)]
        rin = [(c > bb[0][i]) & (c < bb[1][i]) for i, c in enumerate(rc)]
        hidden = blocked & ~rsolid
        if access.kind == "milling":
            hidden &= rin[0][:, None, None] & rin[1][None, :, None] & rin[2][None, None, :]
        keep = np.zeros(rdims, bool)
        if study.keep_out:
            ctr = rlo + (np.indices(rdims).reshape(3, -1).T + 0.5) * rp
            for r in study.keep_out:
                keep |= r.shape.contains(ctr).reshape(rdims)
            # the cells its surface cuts through are its shadow too
            keep = ndimage.binary_dilation(keep, iterations=1)
        out["access"] = access.summary() | {
            "undercutVolume": float(hidden.sum() * v),
            "undercutInKeepOuts": float((hidden & keep).sum() * v),
            # what the drawn keep-outs force (a driver's tunnel along x, a side bore) against what the
            # grown shape adds: only the second is the part's to fix
            "undercutForced": float((hidden & keep).sum() * v),
            "undercutGrown": float((hidden & ~keep).sum() * v),
        }
        if access.kind == "milling" and (hidden & keep).any():
            out["access"]["secondSetup"] = _second_setup(rsolid, access, rp, hidden & keep)
        if access.kind == "casting":
            out["draft"] = draft_report(study, mesh, access, domain.pitch,
                                        center=lo + 0.5 * np.asarray(domain.dims) * domain.pitch)
        else:
            out["machining"] = machining_report(study, mesh, rsolid, access, rp, keep, rlo)
            out["machining"]["roughEdges"] = rough_edges(mesh)
            out["machining"]["reachPitch"] = float(rp)
            # The fill closes what one grid sees; sub-cell crescents it leaves
            # read differently on a grid offset by a fraction of a cell. The
            # reading is the worst of the grids, so a part is never judged
            # on the one grid it was filled on.
            reads = [(out["machining"]["toolUnreachableVolume"], out["access"]["undercutVolume"])] + shifted
            out["machining"]["toolUnreachableVolume"] = float(max(r[0] for r in reads))
            out["access"]["undercutVolume"] = float(max(r[1] for r in reads))
            out["machining"]["reachGrids"] = len(reads)
    if pattern is not None:
        out["pattern"] = pattern.summary()
    if mx is not None:
        pres = domain.full_grid(domain.preserve.astype(float)) > 0.5
        out["maxMember"] = {"limit": mx, "measured": member_thickness(solid, pres, domain.pitch)}
    warn = list((out.get("machining") or {}).get("warnings", []))
    acc_out = out.get("access") or {}
    if access is not None and access.kind == "milling":
        noise = 25.0 * (out["machining"]["reachPitch"] ** 3)      # a 3 x 3 x 3 block of cells: the grid's own slivers
        if acc_out.get("undercutGrown", 0.0) > noise:
            warn.append(f"{acc_out['undercutGrown']:.0f} mm^3 of the grown shape is undercut for the cutter "
                        f"({', '.join(_label(d) for d in access.directions)} only): this part is not machinable in this setup")
        if acc_out.get("undercutForced", 0.0) > noise:
            sec = acc_out.get("secondSetup") or {}
            where = (f"; they need a second setup from {sec['direction']} (it reaches {sec['reaches']:.0%} of them)"
                     if sec.get("direction") else "")
            warn.append(f"{acc_out['undercutForced']:.0f} mm^3 of the drawn keep-outs (screw-driver tunnels, side bores) "
                        f"cannot be cut from {', '.join(_label(d) for d in access.directions)}{where}")
    d = out.get("draft")
    if d and d["required"] > 0 and d["underDraftedArea"] > 0.02 * max(d["wallArea"], 1.0):
        warn.append(f"{d['underDraftedArea']:.0f} mm^2 of wall ({d['underDraftedShare']:.0%}) has less than "
                    f"{d['required']:g} deg of draft")
    if warn:
        out["warnings"] = warn
    return out


# --- draft ----------------------------------------------------------------

def parting_index(solid: np.ndarray, axis: int) -> int:
    """The layer index along `axis` where a two-sided mold parts: the
    widest cross-section (the mold halves must both pull away from it),
    the one nearest the middle of the part among near-ties."""
    area = solid.sum(axis=tuple(i for i in range(3) if i != axis)).astype(float)
    if area.max() <= 0:
        return solid.shape[axis] // 2
    idx = np.nonzero(area > 0)[0]
    mid = 0.5 * (idx[0] + idx[-1])
    cand = np.nonzero(area >= 0.98 * area.max())[0]
    return int(cand[np.argmin(np.abs(cand - mid))])


def drafted_distance(d: np.ndarray, axis: int, sign: int, sides: int, parting: int | None, step: float,
                     angle: float, grow: bool = True) -> np.ndarray:
    """Signed distance (negative inside) of the drafted closure of a part:
    every wall leaning in by `angle` degrees as it runs away from the
    parting plane, so each mold half pulls clear. A point is solid if it
    lies within (h tan angle) sideways of solid h further from the parting
    plane: G(z) = min(d(z), G(z + step) - step tan angle), a running
    minimum outward from the parting plane on each side (one side for a
    one-sided mold, parting at its far face). Exact on the grid and in
    sub-cell steps; it only adds material.

    grow=False gives the largest drafted subset instead (a design space's
    walls leaning in: G(z) = max(d(z), G(z - step) + step tan angle), a
    running maximum outward from the parting plane): it only removes."""
    t = np.tan(np.radians(angle)) * step
    g = np.moveaxis(d, axis, 0).copy()
    n = g.shape[0]

    def run(outward):
        # `outward` runs away from the parting plane
        if grow:
            for a, b in zip(outward[::-1][:-1], outward[::-1][1:]):
                g[b] = np.minimum(g[b], g[a] - t)   # b one layer nearer the parting plane than a
        else:
            for a, b in zip(outward[:-1], outward[1:]):
                g[b] = np.maximum(g[b], g[a] + t)   # b one layer further out than a

    if sides == 1:
        # mold half pulls toward +sign: walls lean in going that way
        run(list(range(n)) if sign > 0 else list(range(n - 1, -1, -1)))
    else:
        p = n // 2 if parting is None else int(np.clip(parting, 0, n - 1))
        run(list(range(p, n)))
        run(list(range(p - 1, -1, -1)) if p > 0 else [])
        if grow and p > 0:
            # one section either side of the parting plane: no ledge there
            # for the surface smoothing to lean the wrong way
            g[p] = g[p - 1] = np.minimum(g[p], g[p - 1])
    return np.moveaxis(g, 0, axis)


def interface_shapes(study) -> list:
    """The user's interfaces: preserved and keep-out shapes, and the faces
    the part is held and loaded at. Bores, bosses and mounting faces are
    machined after casting or drafted in CAD, so draft leaves them alone."""
    out = [r.shape for r in study.preserve] + [r.shape for r in study.keep_out]
    for sup in getattr(study, "supports", ()):
        try:
            out.append(sup.shape if sup.shape is not None else study.region_shape(sup.region)[0])
        except (ValueError, AttributeError):
            pass
    for case in getattr(study, "load_cases", ()):
        for ld in case.loads:
            try:
                out.append(ld.shape if ld.shape is not None else study.region_shape(ld.region)[0])
            except (ValueError, AttributeError):
                pass
    return out


def _interface_mask(study, pts, tol, keep_tol=None):
    """Points on the interfaces; within `keep_tol` of a keep-out (the
    meshed field fades out over half a cell round each one before the
    exact cut, so that band is the keep-out's own wall too)."""
    near = np.zeros(len(pts), bool)
    keeps = {id(r.shape) for r in study.keep_out}
    for sh in interface_shapes(study):
        t = keep_tol if keep_tol is not None and id(sh) in keeps else tol
        near |= np.abs(sh.sdf(pts)) < t
    return near


def symmetric_parting(study, access: Access, center) -> float | None:
    """A two-sided mold on a part symmetric about a plane across the draw
    parts on that plane (study symmetry planes run through the design
    space's centre `center`)."""
    if access.parting is not None:
        return access.parting
    if center is None or len(access.directions) != 2:
        return None
    a = access.draw[0]
    if "xyz"[a] in [str(x).lower() for x in (getattr(study, "symmetry", None) or [])]:
        return float(np.asarray(center, float)[a])
    return None


def wall_draft(study, access: Access, pitch: float, parting: float | None, T: np.ndarray, past: float = 0.0):
    """Of each triangle of `T` (n, 3, 3): its draft, degrees, against the mold half that releases it; whether it is on an
    interface, `past` further out round a keep-out than its own wall; whether it is the parting line, a band one cell wide
    round the plane (of a one-sided mold, which parts at its far face, what lies flat there)."""
    a, sgn = access.draw
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    c = T.mean(axis=1)
    both = len(access.directions) == 2
    if not both:
        parting = float((T[:, :, a].min if sgn > 0 else T[:, :, a].max)())
    h = c[:, a] - parting
    s = n[:, a] * (np.where(h * sgn >= 0, sgn, -sgn) if both else sgn) / np.maximum(np.linalg.norm(n, axis=1), 1e-300)
    band = np.abs(h) < 0.5 * pitch
    if not both:
        band &= s < -0.9
    iface = _interface_mask(study, c, max(0.05, 0.1 * pitch), 0.6 * pitch + past)
    return np.degrees(np.arcsin(np.clip(s, -1.0, 1.0))), iface, band


def draft_report(study, mesh, access: Access, pitch: float, center=None) -> dict:
    """Draft angle of every facet against the mold half that releases it.
    A facet on the far side of the parting plane from a half's pull must
    face that way by at least the draft: n . pull >= sin(draft). Facets on
    preserved or keep-out surfaces are counted apart (interfaces), and a
    band one cell wide round the parting plane is the parting line."""
    a, sgn = access.draw
    area = mesh.area_faces
    if len(access.directions) == 1:
        parting = float(mesh.bounds[0 if sgn > 0 else 1][a])
    else:
        parting = (getattr(mesh, "metadata", None) or {}).get("parting")
        if parting is None:
            parting = symmetric_parting(study, access, center)
        if parting is None:
            from .verify import voxelize
            solid, org = voxelize(mesh, pitch)
            parting = float(org[a] + (parting_index(solid, a) + 0.5) * pitch)
        parting = float(parting)
    angle, iface, band = wall_draft(study, access, pitch, parting, np.asarray(mesh.triangles))
    s = np.sin(np.radians(angle))
    need = float(access.draft)
    low = angle < need - DRAFT_TOL
    walls = ~iface & ~band
    bad = low & walls
    out = {"required": need, "parting": parting,
           "underDraftedArea": float(area[bad].sum()),
           "undercutFacetArea": float(area[walls & (s < -0.05)].sum()),
           "interfaceUnderDraftedArea": float(area[low & iface].sum()),
           "wallArea": float(area[walls & (np.abs(s) < 0.9)].sum())}
    sw = walls & (np.abs(s) < 0.9)
    if sw.any():
        order = np.argsort(angle[sw])
        cum = np.cumsum(area[sw][order]) / area[sw].sum()
        out["p1Draft"] = float(angle[sw][order][np.searchsorted(cum, 0.01)])
        out["p5Draft"] = float(angle[sw][order][np.searchsorted(cum, 0.05)])
    out["underDraftedShare"] = out["underDraftedArea"] / out["wallArea"] if out["wallArea"] > 0 else 0.0
    return out


# --- machining ------------------------------------------------------------

def _family(material) -> str:
    name = (getattr(material, "name", "") or "").lower()
    rho = float(getattr(material, "density", 2.7))
    if rho < 2.0:
        return "plastic"
    if rho < 3.3:
        return "aluminium"
    if rho < 5.0:
        return "titanium"
    if rho > 8.2 or any(k in name for k in ("inconel", "625", "718", "nickel")):
        return "nickel"
    if any(k in name for k in ("316", "304", "stainless", "15-5", "17-4")):
        return "stainless"
    return "steel"


def _reach_by_direction(solid: np.ndarray, access: Access, pitch: float, radius: float, reach: bool = True):
    """Per access direction, the cells a cutter of at least `radius` can cut
    from that side (bool grids); `reach` False takes any depth."""
    if reach and access.reach:
        tools = access.cutters(radius)
    else:
        tools = [(radius, None, 0.0)]
    return [_cut_from(solid, d, tools, pitch) for d in access.directions]


REACH_READS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0)


def _reach_needed(solid, access: Access, pitch: float, every, floor: float) -> float:
    """Diameters a cutter must stand out of its holder to clear all that any depth would (`every`), of REACH_READS."""
    from dataclasses import replace

    for k in REACH_READS:
        cut = np.zeros_like(solid)
        for d in access.directions:
            cut |= _cut_from(solid, d, replace(access, reach=k).cutters(), pitch)
        if int((every & ~cut).sum()) <= floor:
            return k
    return REACH_READS[-1]


def extra_sides(solid, keep_outs, directions, pitch: float, origin) -> tuple:
    """The further sides the part must be turned to so every drawn opening can be drilled or cut straight in.

    An opening (a keep-out) is done from a side when at least 95% of its cells in the part's bounding box see that
    side. Returns ([(axis, sign)], [ids no single side does])."""
    b = [np.nonzero(solid.any(axis=tuple(j for j in range(3) if j != i)))[0] for i in range(3)]
    if not all(len(x) for x in b):
        return [], []
    box = np.zeros(solid.shape, bool)
    box[tuple(slice(x[0], x[-1] + 1) for x in b)] = True
    ctr = np.asarray(origin, float) + (np.argwhere(box) + 0.5) * pitch
    sides = {d: _cut_from(solid, d, [(0.0, None, 0.0)], pitch)[box] for d in AXIS_DIRECTIONS}
    todo, never = [], []
    for q in keep_outs:
        at = q.shape.contains(ctr) & ~solid[box]
        if not at.any():
            continue
        ok = {d for d, c in sides.items() if c[at].mean() >= 0.95}
        if ok & set(directions):
            continue
        (todo if ok else never).append((q.id, ok))
    out = []
    while todo:
        best = max(AXIS_DIRECTIONS, key=lambda d: sum(d in ok for _, ok in todo))
        out.append(best)
        todo = [t for t in todo if best not in t[1]]
    return out, [i for i, _ in never]


def milling_sides(study, first=None) -> list:
    """The sides to mill `study` from in the fewest set-ups: both ways along one axis, and each further side its
    drawn openings need anyway, read on the full design space. Ties go to the axis `first`, then the thinnest."""
    lo, hi = (np.asarray(b, float) for b in study.bounds())
    # a cell under a third of the narrowest opening, within two million of them
    pitch = max(float((np.prod(hi - lo) / 2e6) ** (1.0 / 3.0)), 0.25)
    dims = np.ceil((hi - lo) / pitch).astype(int)
    ctr = lo + (np.indices(dims).reshape(3, -1).T + 0.5) * pitch
    solid = np.zeros(len(ctr), bool)
    for sh in study.design_space:
        solid |= sh.contains(ctr)
    for q in study.keep_out:
        solid &= ~q.shape.contains(ctr)
    solid = solid.reshape(dims)
    best = None
    for a in range(3):
        pair = [(a, 1), (a, -1)]
        more, _ = extra_sides(solid, study.keep_out, pair, pitch, lo)
        rank = (len(more), a != first, float((hi - lo)[a]))
        if best is None or rank < best[0]:
            best = (rank, pair + more)
    return best[1]


def machining_report(study, mesh, solid: np.ndarray, access: Access, pitch: float, keep: np.ndarray,
                     origin) -> dict:
    """Tool reach and a machining time and cost estimate for a milled part
    on its voxel grid `solid` (the part's bounding box plus a cell all
    round). Stock: the bounding box plus `stockMargin` (1 mm) a side.
    Roughing clears the stock with a 10 mm end mill at the family's rate;
    rest machining clears what only the smallest cutter reaches at its
    rate (scaled with diameter squared, as both cut depth and width are);
    finishing passes over every machined surface at a stepover of a tenth
    of the cutter. Setups: the access directions that cut anything the
    others do not (over a ten-thousandth of it), and each further side a drawn opening has to be drilled from
    (`extra_sides`); 3+2 five-axis reaches five sides per fixture. Reach: how
    far a cutter must stand out of its holder, with the holder's nut kept off
    the part and the widest stock cutter each corner takes."""
    mat = study.material
    fam = _family(mat)
    rates = dict(MACHINING[fam])
    rates["machinePerHour"] = MACHINE_RATE.get(float(access.axes or 3.0), 75.0)
    rates["perSetup"] = PER_SETUP
    tool_d = 2.0 * access.tool_radius if access.tool_radius else 6.0
    rates["stepover"] = 0.1 * tool_d
    rates["stockMargin"] = 1.0
    rates.update(access.rates or {})
    v = pitch ** 3
    bounds = np.asarray(mesh.bounds, float)
    size = bounds[1] - bounds[0] + 2.0 * rates["stockMargin"]
    stock_vol = float(np.prod(size))              # mm^3
    part_vol = float(mesh.volume)
    removed = max(stock_vol - part_vol, 0.0)
    out = {"family": fam, "stock": [float(x) for x in size],
           "stockMass": stock_vol * mat.density / 1000.0, "removedVolume": removed}

    # what each direction can cut with the roughing tool and the smallest
    rough_r = max(5.0, access.tool_radius or 0.0)
    fine_r = access.tool_radius or 0.0
    void = ~solid
    by_dir = _reach_by_direction(solid, access, pitch, fine_r, reach=False)
    cut_fine = np.zeros_like(solid)
    for c in by_dir:
        cut_fine |= c
    cut_rough = np.zeros_like(solid)
    if rough_r > fine_r:
        for c in _reach_by_direction(solid, access, pitch, rough_r):
            cut_rough |= c
    else:
        cut_rough = cut_fine
    # the stock: cells inside the part's bounding box (outside it is air)
    ctr = [np.asarray(origin, float)[i] + (np.arange(solid.shape[i]) + 0.5) * pitch for i in range(3)]
    inb = [(c > bounds[0][i]) & (c < bounds[1][i]) for i, c in enumerate(ctr)]
    stock = inb[0][:, None, None] & inb[1][None, :, None] & inb[2][None, None, :]
    unreach = void & ~cut_fine & ~keep & stock
    out["toolDiameter"] = 2.0 * fine_r if fine_r else None
    out["toolUnreachableVolume"] = float(unreach.sum() * v)
    # setups: greedy, the direction cutting most of what is left first
    left = void & cut_fine
    total = max(int(left.sum()), 1)
    used = []
    rest = left.copy()
    for _ in range(len(by_dir)):
        gains = [int((c & rest).sum()) for c in by_dir]
        k = int(np.argmax(gains))
        if used and gains[k] <= max(27, 1e-4 * total):
            break
        used.append(access.directions[k])
        rest &= ~by_dir[k]
    setups = max(1, int(np.ceil(len(used) / 5.0))) if access.axes == 5 else max(1, len(used))
    out["directionsUsed"] = [_label(d) for d in used]
    more, never = extra_sides(solid, study.keep_out, used, pitch, origin) if access.axes != 5 else ([], [])
    out["drillingSides"] = [_label(d) for d in more]
    setups += len(more)
    out["setups"] = setups
    if never:
        out["openingsNoSideReaches"] = never
    # stickout: tool-centre depth below the stock face each cut needs,
    # the shallower side when two directions reach a cell
    need = np.full(solid.shape, np.inf)
    for (a, sign), c in zip(access.directions, by_dir):
        n_ = solid.shape[a]
        idx = np.arange(n_)
        # the stock face along this direction: the part's own extent
        prof = solid.any(axis=tuple(i for i in range(3) if i != a))
        nz = np.nonzero(prof)[0]
        if not len(nz):
            continue
        face = nz[-1] + 1 if sign > 0 else nz[0]
        depth = (face - idx) if sign > 0 else (idx - face + 1)
        shape = [1, 1, 1]
        shape[a] = n_
        dgrid = np.broadcast_to(np.clip(depth, 0, None).reshape(shape), solid.shape).astype(float)
        need = np.where(c, np.minimum(need, dgrid), need)
    cut_cells = void & cut_fine & np.isfinite(need) & stock
    out["maxCutDepth"] = float(need[cut_cells].max() * pitch) if cut_cells.any() else 0.0
    if access.reach:
        held = np.zeros_like(solid)
        for c in _reach_by_direction(solid, access, pitch, fine_r):
            held |= c
        every = cut_fine & void & stock & ~keep
        beyond = int((every & ~held).sum())
        out["reach"] = access.reach
        out["beyondReachVolume"] = float(beyond * v)
        out["maxStickoutToDiameter"] = _reach_needed(solid, access, pitch, every, max(27, 1e-4 * every.sum()))
    else:
        out["maxStickoutToDiameter"] = out["maxCutDepth"] / tool_d

    # time
    rr = rates["roughingRate"]
    rough_mm3 = removed - float((cut_fine & ~cut_rough & void).sum() * v)
    rest_mm3 = float((cut_fine & ~cut_rough & void).sum() * v)
    fine_rate = rr * float(np.clip((tool_d / 10.0) ** 2, 0.05, 2.0))
    rough_min = max(rough_mm3, 0.0) / 1000.0 / rr
    rest_min = rest_mm3 / 1000.0 / fine_rate if rest_mm3 > 0 else 0.0
    # machined surface: every facet not lying on the stock's faces
    c = mesh.triangles_center
    on_face = np.zeros(len(c), bool)
    for ax in range(3):
        on_face |= (np.abs(c[:, ax] - bounds[0][ax]) < 1e-3) | (np.abs(c[:, ax] - bounds[1][ax]) < 1e-3)
    area = float(mesh.area_faces[~on_face].sum())
    finish_min = area / (rates["stepover"] * rates["finishFeed"])
    minutes = rough_min + rest_min + finish_min
    out["machinedArea"] = area
    out["minutes"] = {"roughing": rough_min, "rest": rest_min, "finishing": finish_min, "total": minutes}
    cost_machine = minutes / 60.0 * rates["machinePerHour"]
    cost_setup = setups * rates["perSetup"]
    cost_stock = out["stockMass"] / 1000.0 * rates["stockPerKg"]
    out["cost"] = {"machine": cost_machine, "setups": cost_setup, "stock": cost_stock,
                   "total": cost_machine + cost_setup + cost_stock, "currency": "USD"}
    out["rates"] = rates
    warn = []
    limit = access.reach or REACH
    if out["maxStickoutToDiameter"] > limit:
        warn.append(f"a cut needs a tool standing out {out['maxStickoutToDiameter']:g}x its diameter, even with the widest "
                    f"cutter that fits: past {limit:g}x it needs a long-reach tool and chatters")
    if setups > SETUPS_WARN:
        warn.append(f"{setups} set-ups: past {SETUPS_WARN} is more turning over than a shop likes")
    if never:
        warn.append(f"no one side reaches all of {', '.join(map(str, never))}: its set-up is not counted")
    if out["toolUnreachableVolume"] > 10 * v:
        warn.append(f"{out['toolUnreachableVolume']:.0f} mm^3 of void the cutter cannot reach from "
                    f"{', '.join(_label(d) for d in access.directions)}")
    if warn:
        out["warnings"] = warn
    return out
