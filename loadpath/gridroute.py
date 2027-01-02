"""
A clearance-exact multi-layer grid router for dense boards (numba A*, rip-up and reroute).

Why it exists: on the Wake Go board (230 parts, 0201 passives, 0.1 mm rules on 63 x 39 mm) Freerouting 2.1
stalls at 415 unrouted connections after 24 passes and throws in its maze search, and 1.9 gives no output in
15 minutes. A router that is ours can honour what the board's physics asks for (pcbroute.NetClass): a width per
class, a clearance per class, the layers a net may use (50 ohm RF on the outer layer next to the ground plane,
no vias), keep-outs, and it says what it could not do.

How: the board is rasterised at `pitch` (0.05 mm) into an owner map per routable layer (0 free, -1 hard,
n = net n's copper, with a flag for copper that may be ripped). A candidate cell for net n and width w is
legal when a disc of w/2 + clearance (+ 0.7 cell of rounding) holds no other net's copper; a via needs the
disc on every routable layer. Net n's own copper never blocks it, and a
route can start inside a pad whose neighbours are closer than a trace could pass (the start cells are not tested; every
later cell, and every via, is). Connections are made
Prim-style (the closest unconnected pin to the net's tree), each by A* with octile steps and layer changes,
then pulled tight (any-angle shortcuts that stay legal). A connection that fails is retried with other nets'
routed copper passable at a cost; the nets it crossed are ripped and queued again, a few rounds. Inner planes
(ground) are not routed: vias pass through them and KiCad's zone fill clears them.

Limits: pairs are two nets routed one after the other on the same layer (not coupled: gap and skew are not
held, and say so in the report); pad shapes are their bounding boxes (conservative for rotated pads); no
teardrops, no length matching; ground connects through vias to the planes, made before routing.
Whether a result is clean is decided by KiCad's DRC, not here.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import os
import numpy as np
from numba import njit

HARD = -1


@dataclass
class Net:
    id: int
    name: str
    pins: list            # [(cx, cy, layer_index_or_-1 for all, (x0, y0, x1, y1)[, its copper, a shapely polygon])]
    width: float
    clearance: float
    via_dia: float
    via_drill: float
    layers: list | None = None     # allowed routable layer indices
    priority: int = 5
    final_width: float = 0.0       # widen the routed copper to this where the clearance allows (0 = keep `width`)
    extra: float = 0.0             # extra clearance other nets must keep from this net's copper (its class asks for more)
    prefer: int = -1               # layer the net should run on; the others it may use only to reach it (cost `prefer_pen` per cell)
    prefer_pen: float = 0.6
    via_hole_clr: float = 0.0      # fab limit from a via's drilled hole to other copper; the via keeps (limit - ring) from copper


@dataclass
class Grid:
    x0: float
    y0: float
    pitch: float
    W: int
    H: int
    L: int
    owner: np.ndarray = None
    ripable: np.ndarray = None

    def __post_init__(self):
        self.owner = np.zeros((self.L, self.H, self.W), np.int16)
        self.ripable = np.zeros((self.L, self.H, self.W), np.uint8)

    def cx(self, x):
        return int(round((x - self.x0) / self.pitch))

    def cy(self, y):
        return int(round((y - self.y0) / self.pitch))

    def xy(self, ix, iy):
        return self.x0 + ix * self.pitch, self.y0 + iy * self.pitch

    def fill_rect(self, layer, x0, y0, x1, y1, val, rip=0, grow=0.0):
        g = self.pitch
        ix0 = max(0, int(math.floor((x0 - grow - self.x0) / g + 0.5)))
        ix1 = min(self.W - 1, int(math.ceil((x1 + grow - self.x0) / g - 0.5)))
        iy0 = max(0, int(math.floor((y0 - grow - self.y0) / g + 0.5)))
        iy1 = min(self.H - 1, int(math.ceil((y1 + grow - self.y0) / g - 0.5)))
        layers = range(self.L) if layer < 0 else [layer]
        for l in layers:
            if ix1 >= ix0 and iy1 >= iy0:
                self.owner[l, iy0:iy1 + 1, ix0:ix1 + 1] = val
                self.ripable[l, iy0:iy1 + 1, ix0:ix1 + 1] = rip

    def fill_disc(self, layer, x, y, r, val, rip=0):
        g = self.pitch
        rc = int(math.ceil(r / g)) + 1
        icx, icy = self.cx(x), self.cy(y)
        yy, xx = np.ogrid[-rc:rc + 1, -rc:rc + 1]
        m = (xx * g - (x - self.x0 - icx * g)) ** 2 + (yy * g - (y - self.y0 - icy * g)) ** 2 <= r * r
        ys, xs = np.nonzero(m)
        ys = ys - rc + icy
        xs = xs - rc + icx
        ok = (ys >= 0) & (ys < self.H) & (xs >= 0) & (xs < self.W)
        layers = range(self.L) if layer < 0 else [layer]
        for l in layers:
            self.owner[l, ys[ok], xs[ok]] = val
            self.ripable[l, ys[ok], xs[ok]] = rip

    def fill_segment(self, layer, a, b, w, val, rip=0):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.pitch * 0.5)))
        for k in range(n + 1):
            t = k / n
            self.fill_disc(layer, a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, w / 2 + 0.5 * self.pitch, val, rip)


def disc_offsets(r_cells: float) -> np.ndarray:
    rc = int(math.ceil(r_cells))
    out = [(dx, dy) for dy in range(-rc, rc + 1) for dx in range(-rc, rc + 1) if dx * dx + dy * dy <= r_cells * r_cells]
    return np.array(out, np.int32)


@njit(cache=True)
def _free(owner, ripable, l, x, y, nid, offs, soft, ioffs):
    """0 blocked, 1 free, 2 passable at a cost (other nets' routed copper, soft mode). A cell whose trace
    (the disc `ioffs`, half the width) lies wholly in the net's own copper is free: a track inside its own
    pad overhangs nothing, however close the next pad is."""
    L, H, W = owner.shape
    if x < 0 or y < 0 or x >= W or y >= H:
        return 0
    if ioffs.shape[0] > 0 and owner[l, y, x] == nid:
        inside = True
        for k in range(ioffs.shape[0]):
            xx = x + ioffs[k, 0]
            yy = y + ioffs[k, 1]
            if xx < 0 or yy < 0 or xx >= W or yy >= H or owner[l, yy, xx] != nid:
                inside = False
                break
        if inside:
            return 1
    res = 1
    for k in range(offs.shape[0]):
        xx = x + offs[k, 0]
        yy = y + offs[k, 1]
        if xx < 0 or yy < 0 or xx >= W or yy >= H:
            return 0
        o = owner[l, yy, xx]
        if o != 0 and o != nid:
            if o < 0 or not soft or ripable[l, yy, xx] == 0:
                return 0
            res = 2
    return res


@njit(cache=True)
def _via_free(owner, ripable, x, y, nid, voffs, layer_ok, soft):
    L = owner.shape[0]
    res = 1
    for l in range(L):
        if not layer_ok[l]:
            continue
        r = _free(owner, ripable, l, x, y, nid, voffs, soft, voffs[:0])
        if r == 0:
            return 0
        if r == 2:
            res = 2
    return res


@njit(cache=True)
def _astar(owner, ripable, nid, srcs, tgt, offs, ioffs, voffs, layer_ok, via_ok, via_cost, soft, soft_cost,
           pref, wrong_cost, stamp, gen, gcost, parent, max_exp, stat, hist):
    L, H, W = owner.shape
    n = L * H * W
    HW = H * W
    heap = [(0.0, 0.0, np.int64(-1))]
    heap.pop()
    # target bbox centre for the heuristic: use nearest of a few target samples
    tx = 0
    ty = 0
    cnt = 0
    for i in range(n):
        if tgt[i]:
            tx += (i % W)
            ty += (i // W) % H
            cnt += 1
    if cnt == 0:
        return -1
    tx //= cnt
    ty //= cnt
    for s in srcs:
        stamp[s] = gen
        gcost[s] = 0.0
        parent[s] = -1
        heapq.heappush(heap, (0.0, 0.0, np.int64(s)))
    exp = 0
    dxs = np.array([1, -1, 0, 0, 1, 1, -1, -1])
    dys = np.array([0, 0, 1, -1, 1, -1, 1, -1])
    while len(heap) > 0:
        f, gp, cur = heapq.heappop(heap)
        cur = np.int64(cur)
        g = gcost[cur]
        if gp > g + 0.001:
            continue          # a cheaper path to this cell was found after this entry was pushed
        if tgt[cur]:
            return cur
        exp += 1
        if exp > max_exp:
            stat[0] = exp
            return -1
        l = cur // HW
        rem = cur - l * HW
        y = rem // W
        x = rem - y * W
        for d in range(8):
            nx = x + dxs[d]
            ny = y + dys[d]
            if nx < 0 or ny < 0 or nx >= W or ny >= H:
                continue
            ni = l * HW + ny * W + nx
            step = 1.0 if d < 4 else 1.4142
            if pref[l] == 0 and dys[d] != 0 and dxs[d] == 0:
                step += wrong_cost
            elif pref[l] == 1 and dxs[d] != 0 and dys[d] == 0:
                step += wrong_cost
            ng = g + step + hist[l, ny, nx]
            if stamp[ni] == gen and gcost[ni] <= ng + 0.001:
                continue
            fr = _free(owner, ripable, l, nx, ny, nid, offs, soft, ioffs)
            if fr == 0:
                continue
            if fr == 2:
                ng += soft_cost
            stamp[ni] = gen
            gcost[ni] = ng
            parent[ni] = cur
            hx = abs(nx - tx)
            hy = abs(ny - ty)
            h = max(hx, hy) + 0.4142 * min(hx, hy)
            heapq.heappush(heap, (ng + h, ng, np.int64(ni)))
        if via_ok:
            for l2 in range(L):
                if l2 == l or not layer_ok[l2]:
                    continue
                ni = l2 * HW + y * W + x
                ng = g + via_cost
                if stamp[ni] == gen and gcost[ni] <= ng + 0.001:
                    continue
                fr = _via_free(owner, ripable, x, y, nid, voffs, layer_ok, soft)
                if fr == 0:
                    continue
                if fr == 2:
                    ng += soft_cost
                stamp[ni] = gen
                gcost[ni] = ng
                parent[ni] = cur
                vx = abs(x - tx)
                vy = abs(y - ty)
                heapq.heappush(heap, (ng + max(vx, vy) + 0.4142 * min(vx, vy), ng, np.int64(ni)))
    stat[0] = exp
    return -1


@njit(cache=True)
def _line_free(owner, ripable, l, x0, y0, x1, y1, nid, offs, soft, ioffs):
    n = max(abs(x1 - x0), abs(y1 - y0))
    if n == 0:
        return True
    for k in range(n + 1):                                  # a slanted run passes between two cells: both have to be free
        x = x0 + (x1 - x0) * k // n
        y = y0 + (y1 - y0) * k // n
        if _free(owner, ripable, l, x, y, nid, offs, soft, ioffs) == 0:
            return False
        xx = x0 - (-(x1 - x0) * k // n)
        yy = y0 - (-(y1 - y0) * k // n)
        if (xx != x or yy != y) and _free(owner, ripable, l, xx, yy, nid, offs, soft, ioffs) == 0:
            return False
    return True


class Router:
    def __init__(self, grid: Grid, nets: list[Net], layer_dirs=None, via_cost=25.0, wrong_cost=0.6, log=print):
        self.g = grid
        self.nets = {n.id: n for n in nets}
        self.log = log
        self.via_cost = via_cost
        self.wrong_cost = wrong_cost
        self.pref = np.array(layer_dirs if layer_dirs is not None else [2] * grid.L, np.int8)
        n = grid.L * grid.H * grid.W
        self.stamp = np.zeros(n, np.int32)
        self.gcost = np.zeros(n, np.float32)
        self.parent = np.zeros(n, np.int64)
        self.gen = 0
        self.routes = {i: [] for i in self.nets}       # net -> [("seg", l, (x,y), (x,y), w) | ("via", (x,y), dia, drill)]
        self.conn = {i: [] for i in self.nets}          # net -> [flat cell index arrays of connected copper]
        self.failed = {}
        self.open_pins = {}                             # net left open -> how many of its pins have no way
        self._off = {}
        self._neck = {}
        self.hist = np.zeros((grid.L, grid.H, grid.W), np.float32)
        self.soft_cost = 40.0
        self.hist_inc = 4.0
        self.stat = np.zeros(1, np.int64)
        self.why = 0
        self.max_exp = int(os.environ.get('MAX_EXP', 800_000))

    # -- geometry helpers
    def _offs(self, r_mm):
        k = round(r_mm / self.g.pitch, 3)
        if k not in self._off:
            self._off[k] = disc_offsets(k)
        return self._off[k]

    @staticmethod
    def _vclr(net: Net) -> float:
        """Pad-edge clearance a via keeps: the fab's hole-to-copper limit less the copper ring around the hole."""
        return max(net.clearance, net.via_hole_clr - (net.via_dia - net.via_drill) / 2)

    def _net_offs(self, net: Net):
        g = self.g.pitch
        t = self._offs((net.width / 2 + net.clearance) + 0.5 * g)
        v = self._offs((net.via_dia / 2 + self._vclr(net)) + 0.5 * g)
        return t, v

    def _inner(self, net: Net):
        """What of a track has to lie in the net's own copper to be free there: its half width, or its narrowest pad's if that is less."""
        pad = min((min(q[3][2] - q[3][0], q[3][3] - q[3][1]) for q in net.pins if len(q) > 4 and q[4] is not None), default=0.1)
        return self._offs(min(net.width, pad) / 2 + 0.5 * self.g.pitch)

    def _pad_cells(self, net: Net, pin):
        cx, cy, layer, (x0, y0, x1, y1) = pin[:4]
        g = self.g
        ix0, ix1 = g.cx(x0) - 0, g.cx(x1)
        iy0, iy1 = g.cy(y0), g.cy(y1)
        ix0, ix1 = max(0, min(ix0, ix1)), min(g.W - 1, max(ix0, ix1))
        iy0, iy1 = max(0, min(iy0, iy1)), min(g.H - 1, max(iy0, iy1))
        layers = range(g.L) if layer < 0 else [layer]
        out = []
        HW = g.H * g.W
        ys, xs = np.mgrid[iy0:iy1 + 1, ix0:ix1 + 1]
        if len(pin) > 4 and pin[4] is not None:             # a track that ends in the corner of a round pad's box touches nothing
            import shapely
            on = shapely.contains_xy(pin[4].buffer(-min(0.02, 0.1 * min(x1 - x0, y1 - y0))), g.x0 + xs * g.pitch, g.y0 + ys * g.pitch)
            if not on.any():
                on[min(max(g.cy(cy), iy0), iy1) - iy0, min(max(g.cx(cx), ix0), ix1) - ix0] = True
            ys, xs = ys[on], xs[on]
        for l in layers:
            out.append((l * HW + ys * g.W + xs).ravel())
        return np.concatenate(out)

    def _mask(self, idxs):
        m = np.zeros(self.g.L * self.g.H * self.g.W, np.bool_)
        for a in idxs:
            m[a] = True
        return m

    # -- one connection
    def _connect(self, net: Net, src_cells, soft: bool, max_exp=None):
        g = self.g
        max_exp = max_exp or self.max_exp
        layer_ok = np.zeros(g.L, np.bool_)
        for l in (net.layers if net.layers is not None else range(g.L)):
            layer_ok[l] = True
        via_ok = layer_ok.sum() > 1
        offs, voffs = self._net_offs(net)
        tgt = self._mask(self.conn[net.id])
        self.gen += 1
        end = _astar(g.owner, g.ripable, net.id, src_cells.astype(np.int64), tgt, offs, self._inner(net), voffs, layer_ok, via_ok,
                     self.via_cost, soft, self.soft_cost, self.pref, self.wrong_cost, self.stamp, self.gen, self.gcost,
                     self.parent, max_exp, self.stat, self.hist)
        if end < 0:
            self.why = int(self.stat[0])
            return None
        path = []
        cur = int(end)
        HW = g.H * g.W
        while cur >= 0:
            l = cur // HW
            rem = cur - l * HW
            path.append((l, rem % g.W, rem // g.W))
            cur = int(self.parent[cur])
        path.reverse()
        return path

    def _pull_tight(self, net: Net, path, soft):
        """Merge the cell path into straight runs: shortcut any stretch on one layer that stays legal."""
        g = self.g
        offs, _ = self._net_offs(net)
        out = []
        i = 0
        n = len(path)
        while i < n:
            l = path[i][0]
            j = i
            while j + 1 < n and path[j + 1][0] == l:
                j += 1
            # path[i..j] stays on layer l: shortcut greedily
            a = i
            pts = [path[a]]
            while a < j:
                b = j
                while b > a + 1:
                    if _line_free(g.owner, g.ripable, l, path[a][1], path[a][2], path[b][1], path[b][2], net.id, offs, soft, self._inner(net)):
                        break
                    b -= 1
                pts.append(path[b])
                a = b
            out.append((l, pts))
            i = j + 1
        return out

    def _commit(self, net: Net, runs, soft):
        g = self.g
        HW = g.H * g.W
        cells = []
        prev_end = None
        for (l, pts) in runs:
            for k in range(len(pts) - 1):
                a = g.xy(pts[k][1], pts[k][2])
                b = g.xy(pts[k + 1][1], pts[k + 1][2])
                if a != b:
                    self.routes[net.id].append(("seg", l, a, b, net.width))
                    g.fill_segment(l, a, b, net.width + 2 * net.extra, net.id, 1)
            for p in pts:
                cells.append(np.array([l * HW + p[2] * g.W + p[1]]))
            if prev_end is not None:
                pass
            prev_end = (pts[-1][1], pts[-1][2])
        # the copper meets its pad where the path starts and ends: a track point inside the pad's bounding box
        # is connected already; one in the rounding margin is moved onto the pad. The first and last
        # segments are necked down to the pad (0.9 of its narrow side) rather than overhang it.
        segs = self.routes[net.id]
        first_i = len(segs)
        for (l, p, which) in ((runs[0][0], runs[0][1][0], "first"), (runs[-1][0], runs[-1][1][-1], "last")):
            x, y = g.xy(p[1], p[2])
            for pin in net.pins:
                px, py, pl, (bx0, by0, bx1, by1) = pin[:4]
                if (pl < 0 or pl == l) and bx0 - g.pitch <= x <= bx1 + g.pitch and by0 - g.pitch <= y <= by1 + g.pitch:
                    nx, ny = min(max(x, bx0 + 0.02), bx1 - 0.02), min(max(y, by0 + 0.02), by1 - 0.02)
                    if math.hypot(nx - x, ny - y) > 1e-6:
                        segs.append(("seg", l, (nx, ny), (x, y), min(net.width, 0.9 * min(bx1 - bx0, by1 - by0))))
                    self._neck.setdefault(net.id, []).append((l, (x, y), 0.9 * min(bx1 - bx0, by1 - by0)))
                    break
        # vias between consecutive runs
        for k in range(len(runs) - 1):
            p = runs[k][1][-1]
            x, y = g.xy(p[1], p[2])
            self.routes[net.id].append(("via", (x, y), net.via_dia, net.via_drill))
            g.fill_disc(-1, x, y, net.via_dia / 2 + max(0.0, self._vclr(net) - net.clearance) + 0.5 * g.pitch, net.id, 1)
        # connected cells: the cells of the new copper (re-derived from the owner map around the path)
        for (l, pts) in runs:
            for k in range(len(pts) - 1):
                n = max(abs(pts[k + 1][1] - pts[k][1]), abs(pts[k + 1][2] - pts[k][2]), 1)
                for s in range(n + 1):
                    x = pts[k][1] + (pts[k + 1][1] - pts[k][1]) * s // n
                    y = pts[k][2] + (pts[k + 1][2] - pts[k][2]) * s // n
                    cells.append(np.array([l * HW + y * g.W + x]))
        for k in range(len(runs) - 1):
            p = runs[k][1][-1]
            for l in range(g.L):
                cells.append(np.array([l * HW + p[2] * g.W + p[1]]))
        self.conn[net.id].append(np.concatenate(cells))

    def _crossed(self, net: Net, runs):
        """Nets whose ripable copper lies in the disc of the new path."""
        g = self.g
        offs, voffs = self._net_offs(net)
        hit = set()
        for (l, pts) in runs:
            for k in range(len(pts) - 1):
                n = max(abs(pts[k + 1][1] - pts[k][1]), abs(pts[k + 1][2] - pts[k][2]), 1)
                for s in range(n + 1):
                    x = pts[k][1] + (pts[k + 1][1] - pts[k][1]) * s // n
                    y = pts[k][2] + (pts[k + 1][2] - pts[k][2]) * s // n
                    for dx, dy in offs:
                        xx, yy = x + dx, y + dy
                        if 0 <= xx < g.W and 0 <= yy < g.H:
                            o = g.owner[l, yy, xx]
                            if o > 0 and o != net.id and g.ripable[l, yy, xx]:
                                hit.add(int(o))
        for k in range(len(runs) - 1):
            p = runs[k][1][-1]
            for l in range(g.L):
                for dx, dy in voffs:
                    xx, yy = p[1] + dx, p[2] + dy
                    if 0 <= xx < g.W and 0 <= yy < g.H:
                        o = g.owner[l, yy, xx]
                        if o > 0 and o != net.id and g.ripable[l, yy, xx]:
                            hit.add(int(o))
        return hit

    def rip(self, nid):
        g = self.g
        m = (g.owner == nid) & (g.ripable == 1)
        g.owner[m] = 0
        g.ripable[m] = 0
        self.routes[nid] = []
        self.conn[nid] = []
        self._neck.pop(nid, None)

    def _init_net(self, net: Net, left=None):
        """Start a net's tree from its first pin (the one nearest the others' centroid), or from the first of `left`."""
        cs = np.array([[p[0], p[1]] for p in net.pins])
        c = cs.mean(0)
        order = np.argsort(np.hypot(cs[:, 0] - c[0], cs[:, 1] - c[1]))
        k = next(int(i) for i in order if left is None or int(i) in left)
        self.conn[net.id] = [self._pad_cells(net, net.pins[k])]
        return {k}

    def route_net(self, net: Net, soft=False, negotiate=False):
        if net.prefer >= 0:
            pen = np.full(self.g.L, net.prefer_pen, np.float32)
            pen[net.prefer] = 0.0
            self.hist += pen[:, None, None]
            try:
                return self._route_net(net, soft, negotiate)
            finally:
                self.hist -= pen[:, None, None]
        return self._route_net(net, soft, negotiate)

    def to_plane(self, net: Net, pin, vias, under=None) -> bool:
        """Join one pad to a plane (`under`: the cells it is under, all without it): by the cheapest track to a place with room for a via, or
        to one of `vias` ((x, y, ...), already on it). The copper stays: later nets go round it."""
        from scipy import ndimage
        g = self.g
        _, voffs = self._net_offs(net)
        room = np.ones((g.H, g.W), bool) if under is None else under.copy()
        r = math.sqrt(float((voffs.astype(float) ** 2).sum(1).max())) + 1e-6
        for l in range(g.L):
            room &= ndimage.distance_transform_edt((g.owner[l] == 0) | (g.owner[l] == net.id)) > r
        other = 1 if pin[2] != 1 and g.L > 1 else 0         # a via ends on another layer: the target is its far end
        HW = g.H * g.W
        tgt = [other * HW + np.flatnonzero(room)]
        for q in vias:
            tgt.append(np.array([l * HW + g.cy(q[1]) * g.W + g.cx(q[0]) for l in range(g.L)]))
        self.conn[net.id] = tgt
        path = self._connect(net, self._pad_cells(net, pin), False)
        if path is None:
            return False
        net.pins.append(pin)
        runs = self._pull_tight(net, path, False)
        self._commit(net, runs, False)
        g.ripable[g.owner == net.id] = 0
        return True

    def _route_net(self, net: Net, soft=False, negotiate=False, partial=False):
        """Connect every pin of `net`; returns (all connected, set of nets crossed). `partial`: what one tree cannot reach is joined in
        trees of its own, and `open_pins` has how many connections are then missing."""
        left, crossed, trees = set(range(len(net.pins))), set(), 0
        while left and (partial or not trees):
            got, hit = self._tree(net, left, soft, negotiate, partial)
            left -= got
            crossed |= hit
            trees += 1
        if partial and trees > 1:
            self.open_pins[net.id] = trees - 1
        return trees == 1 and not left, crossed

    def _tree(self, net: Net, want: set, soft, negotiate, on):
        """Grow one tree over the pins `want`, the nearest first; returns (the pins it has, the nets it crossed). `on`: a pin with no way
        to it is passed over; otherwise it ends there."""
        done = self._init_net(net, want)
        todo, crossed = want - done, set()
        near = lambda i: min(abs(net.pins[i][0] - net.pins[j][0]) + abs(net.pins[i][1] - net.pins[j][1]) for j in done)      # noqa: E731
        while todo:
            best = min(sorted(todo), key=near)
            todo.discard(best)
            pin = net.pins[best]
            path = self._connect(net, self._pad_cells(net, pin), soft)
            if path is None:
                if on:
                    continue
                break
            runs = self._pull_tight(net, path, soft)
            hit = self._crossed(net, runs) if soft else set()
            if hit:
                # negotiated congestion: the cells this path fought for cost more next time, for every net
                for (l_, pts_) in runs:
                    for (_, px, py) in pts_:
                        self.hist[l_, max(0, py - 2):py + 3, max(0, px - 2):px + 3] += self.hist_inc
                for h in hit:
                    if not negotiate:        # negotiating: the other net keeps its route, the overlap is what gets priced
                        self.rip(h)
                    crossed.add(h)
            self._commit(net, runs, soft)
            self.conn[net.id].append(self._pad_cells(net, pin))
            done.add(best)
        return done, crossed

    def negotiate(self, order: list[Net], complete: set, rounds=8, budget_s=3000):
        """Negotiated congestion (PathFinder): every net is ripped and routed again each round, allowed to overlap
        the routed copper of others at a present cost that rises each round plus a remembered cost on the cells
        that were fought over. Only pads, keep-outs and the outline stay hard. After a round the nets that were
        overlapped (the earlier one of each pair) are ripped, so what remains is legal; the best round is kept.
        Returns the set of complete net ids; logs how many overlaps are left (falling to zero = routable)."""
        import copy
        t0 = time.time()
        base = self.soft_cost
        full_exp = self.max_exp
        self.max_exp = int(os.environ.get('NEG_EXP', 400_000))
        best = None
        last_done = set(complete)
        state = os.environ.get('NEG_STATE')
        start = 0
        if state and os.path.exists(state):       # a stopped run picks up at the round it reached
            import pickle
            st = pickle.load(open(state, 'rb'))
            self.g.owner[:], self.g.ripable[:], self.routes, self.conn, self._neck, self.hist = (
                st['owner'], st['ripable'], st['routes'], st['conn'], st['neck'], st['hist'])
            start = st['rnd'] + 1
            self.log(f"resumed negotiation at round {start}")
        for rnd in range(start, start + rounds):
            if time.time() - t0 > budget_s:
                break
            self.soft_cost = base * (1 + rnd)
            victims, unrouted, pairs = set(), set(), 0
            for net in order:
                if time.time() - t0 > budget_s:
                    break
                self.rip(net.id)
                ok, crossed = self.route_net(net, soft=True, negotiate=True)
                if not ok:
                    unrouted.add(net.id)
                    self.rip(net.id)
                    continue
                victims |= crossed
                pairs += len(crossed)
            for v in victims:
                self.rip(v)
            done = {n.id for n in order} - victims - unrouted
            last_done = done
            self.log(f"negotiation round {rnd}: {len(done)} of {len(order)} nets legal; {pairs} overlaps "
                     f"({len(victims)} nets overlapped, {len(unrouted)} cannot route even overlapping) ({time.time() - t0:.0f} s)")
            if best is None or len(done) > best[0]:
                best = (len(done), done, self.g.owner.copy(), self.g.ripable.copy(), copy.deepcopy(self.routes),
                        copy.deepcopy(self.conn), copy.deepcopy(self._neck))
            if state:
                import pickle
                pickle.dump({'owner': self.g.owner, 'ripable': self.g.ripable, 'routes': self.routes, 'conn': self.conn,
                             'neck': self._neck, 'hist': self.hist, 'rnd': rnd}, open(state, 'wb'))
            if pairs == 0:
                break
        self.soft_cost = base
        self.max_exp = full_exp
        if best is not None and best[0] > len(last_done):
            _, last_done, self.g.owner, self.g.ripable, self.routes, self.conn, self._neck = best
            self.log(f"negotiation kept the best round: {len(last_done)} nets")
        return last_done if best is not None else complete

    def run(self, order: list[Net], rounds=6, budget_s=3000, negotiate=0):
        """Route `order` (a list of Net). Round 0 keeps off other nets' routed copper; later rounds may cross it
        at a cost, ripping what they cross and queueing it again. Returns {net id: name} of nets left open."""
        t0 = time.time()
        complete = set()
        st_ = os.environ.get('NEG_STATE')
        if negotiate and st_ and os.path.exists(st_):      # resume: skip the hard round
            self.log("resuming from a saved negotiation state")
            complete = self.negotiate(order, set(), rounds=negotiate, budget_s=budget_s)
            self.failed = {n.id: n.name for n in order if n.id not in complete}
            for nid in self.failed:
                if self.conn[nid]:
                    self.rip(nid)
            return self.failed
        best = None            # (count, owner, ripable, routes, conn, neck): rip-up may make a round worse; keep the best
        for rnd in range(rounds):
            queue = [n for n in order if n.id not in complete]
            if not queue or time.time() - t0 > budget_s:
                break
            for net in queue:
                if time.time() - t0 > budget_s:
                    break
                if net.id in complete:
                    continue
                if rnd == 0:
                    ok, _ = self.route_net(net, soft=False)
                    if ok:
                        complete.add(net.id)
                    else:
                        if self.why:
                            self.log(f"  open {net.name} ({len(net.pins)} pins, w {net.width:.2f}, layers {net.layers}): search ended after {self.why} cells")
                        self.rip(net.id)
                    continue
                # later rounds: a net may push others aside only if every one it pushes can be routed again at
                # once; otherwise the board goes back to how it was (the count of complete nets never falls)
                import copy
                snap = (self.g.owner.copy(), self.g.ripable.copy(), copy.deepcopy(self.routes), copy.deepcopy(self.conn),
                        copy.deepcopy(self._neck))
                self.soft_cost = 20.0 * (1 + rnd)
                ok, crossed = self.route_net(net, soft=True)
                good = ok
                if ok:
                    for h in sorted(crossed):
                        ok2, _ = self.route_net(self.nets[h], soft=False)
                        if not ok2:
                            good = False
                            break
                if good:
                    complete.add(net.id)
                else:
                    self.g.owner, self.g.ripable, self.routes, self.conn, self._neck = snap
            self.log(f"round {rnd}: {len(complete)} of {len(order)} nets complete ({time.time() - t0:.0f} s)")
            if rnd == 0 and negotiate:
                complete = self.negotiate(order, complete, rounds=negotiate, budget_s=budget_s - (time.time() - t0))
                break
            if best is None or len(complete) > best[0]:
                import copy
                best = (len(complete), set(complete), self.g.owner.copy(), self.g.ripable.copy(), copy.deepcopy(self.routes),
                        copy.deepcopy(self.conn), copy.deepcopy(self._neck))
        if best is not None and best[0] > len(complete):
            _, complete, self.g.owner, self.g.ripable, self.routes, self.conn, self._neck = best
            self.log(f"kept the best round: {len(complete)} nets")
        self.failed = {n.id: n.name for n in order if n.id not in complete}
        self._push(budget_s - (time.time() - t0))
        self._rest()
        return self.failed

    def _snap(self):
        import copy
        return (self.g.owner.copy(), self.g.ripable.copy(), copy.deepcopy(self.routes), copy.deepcopy(self.conn), copy.deepcopy(self._neck))

    def _push(self, budget_s, moves=12):
        """Close the nets left open by pushing others aside, and those others again: a net pushed out goes back in the queue, and the cells
        fought for cost more each time. Ends when none is open, or after `moves` pushes a net without fewer left open; the best board
        seen is kept, so this never leaves more open than it found."""
        t0, best, since = time.time(), None, 0
        queue = list(self.failed)
        was = len(queue)
        for nid in queue:
            self.rip(nid)
        best = (len(queue), list(queue), self._snap())
        while queue and since < moves * was and time.time() - t0 < budget_s:
            nid = queue.pop(0)
            since += 1
            self.soft_cost = 20.0
            self.rip(nid)
            ok, crossed = self.route_net(self.nets[nid], soft=True)
            if not ok:
                self.rip(nid)
                queue.append(nid)
            for h in sorted(crossed):
                if h not in queue and not self.route_net(self.nets[h], soft=False)[0]:
                    self.rip(h)
                    queue.append(h)
            if len(queue) < best[0]:
                best, since = (len(queue), list(queue), self._snap()), 0
        self.g.owner, self.g.ripable, self.routes, self.conn, self._neck = best[2]
        self.failed = {i: self.nets[i].name for i in best[1]}
        if was:
            self.log(f"pushing nets aside: {was} open to {best[0]} ({time.time() - t0:.0f} s)")

    def _rest(self):
        """What can be joined of each net left open: one pin with no way does not leave the other thirty apart."""
        self.open_pins = {}
        for nid in list(self.failed):
            if self.conn[nid]:
                self.rip(nid)
            if self._route_net(self.nets[nid], partial=True)[0]:
                del self.failed[nid]


def neck_down(router: "Router"):
    """Narrow the segment that ends at each pad entry to the pad (see _commit): (net id) -> routes updated."""
    for nid, necks in router._neck.items():
        segs = router.routes.get(nid, [])
        for (l, pt, wmax) in necks:
            for i, r in enumerate(segs):
                if r[0] == "seg" and r[1] == l and r[4] > wmax and (_close(r[2], pt) or _close(r[3], pt)):
                    segs[i] = (r[0], r[1], r[2], r[3], wmax)


def _close(a, b, eps=1e-6):
    return abs(a[0] - b[0]) < eps and abs(a[1] - b[1]) < eps


def widen(router: "Router", log=print) -> dict:
    """Give each segment of a net with `final_width` that width where a disc of the wider trace plus the
    clearance holds no other copper (a neck-down stays where it does not). Returns per net
    {"length": mm, "wide": mm of it widened}."""
    g = router.g
    out = {}
    for nid, net in router.nets.items():
        if net.final_width <= net.width:
            continue
        w = net.final_width
        offs = router._offs(w / 2 + net.clearance + 0.5 * g.pitch)
        tot = wide = 0.0
        segs = router.routes.get(nid, [])
        for i, r in enumerate(segs):
            if r[0] != "seg":
                continue
            _, l, a, b, w0 = r
            n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / g.pitch))
            ln = math.hypot(b[0] - a[0], b[1] - a[1])
            tot += ln
            ok = True
            for k in range(n + 1):
                x = a[0] + (b[0] - a[0]) * k / n
                y = a[1] + (b[1] - a[1]) * k / n
                if _free(g.owner, g.ripable, l, g.cx(x), g.cy(y), nid, offs, False, offs[:0]) == 0:
                    ok = False
                    break
            if ok and w0 < w:
                segs[i] = ("seg", l, a, b, w)
                g.fill_segment(l, a, b, w + 2 * net.extra, nid, 1)
                wide += ln
        if tot:
            out[net.name] = {"length": round(tot, 2), "wide": round(wide, 2)}
    return out
