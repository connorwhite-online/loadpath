"""The outer envelope of an assembly of sheets and parts: one closed skin.

A car exterior comes as panels, glass and trim with gaps between them, an
open underside and a cabin behind the glass; a surfaced body ("theme
surface", panel cuts trimmed in later) is the one skin a finger outside
could touch. That skin is the boundary of what a ball of radius r rolled
round the outside cannot enter (a morphological closing of the union of
the parts): where the ball touches a panel the skin IS the panel, across a
gap narrower than 2 r it is the ball's own surface, and everything behind
(cabin, engine bay) is inside.

r is not chosen by hand: it is the smallest radius, on a ladder of grid
pitches, at which the envelope is one closed shell of genus 0 (the ball no
longer gets through a panel gap, a grille or a window frame). A caller who
knows the widest gap passes `probe` instead.

`outer_envelope` returns the envelope as a distance field on a grid
(negative inside): exact to the source triangles (closest points on them)
where the ball touches a sheet from one side with nothing else within two
nodes, within half a pitch of them elsewhere on the source, and the
ball's own surface to the grid's distance transform across a gap; and
`envelope_mesh` marches it.

Checked against (tests/test_envelope.py): a sphere shell with a round
window comes back a closed sphere to within the stated error, with the
probe found just over the window's leak radius; a closed box is returned
as it is, at the smallest probe.
"""
import numpy as np

from . import edtjit

LADDER = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)      # probe radii tried, in pitches


def _samples(V, F, spacing, seed=0):
    """Points on the triangles at about `spacing`: every vertex and a
    uniform random set at 2 / spacing^2 per unit area."""
    V = np.asarray(V, float)
    T = V[np.asarray(F)]
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    n = int(2.0 * area.sum() / spacing ** 2) + 1
    rng = np.random.default_rng(seed)
    f = rng.choice(len(T), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = T[f, 0] + u[:, None] * (T[f, 1] - T[f, 0]) + v[:, None] * (T[f, 2] - T[f, 0])
    return np.concatenate([V[np.unique(np.asarray(F))], P])


def _topology(inside):
    """(shells, Euler number) of the boundary of a voxel set, marched at half a node (a closed manifold with shared
    vertices, so Euler = V - F / 2)."""
    from scipy import sparse
    from skimage.measure import marching_cubes

    if not inside.any():
        return 0, 0             # the ball goes everywhere: nothing is enclosed
    V, T, _, _ = marching_cubes(np.pad(inside, 1).astype(np.float32), 0.5)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    used = np.bincount(T.ravel(), minlength=len(V)) > 0
    _, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
    # every edge of the closed surface is shared by two triangles: V - 3F/2 + F
    return int(len(np.unique(lab[used]))), int(used.sum() - len(T) // 2)


class _Grid:
    """The source's samples on a grid of `pitch` whose nodes lie on one lattice (origin `lo0`) for every
    padding, so a grid cropped to what a rung needs is the same field as a larger one."""

    def __init__(self, P, pitch, lo0, pad):
        k = int(np.ceil(pad))
        self.pitch, self.lo = pitch, lo0 - k * pitch
        self.n = np.ceil((P.max(0) + k * pitch - self.lo) / pitch).astype(int) + 1
        self.shell = np.zeros(self.n, bool)
        ijk = np.rint((P - self.lo) / pitch).astype(int)
        self.shell[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        self.D = edtjit.distance(self.shell)            # pitches, to the nearest sample's node


def _unsafe(F0, F1, near, flip):
    """Which of the nodes `near` (the changed nodes `flip` among them) lie in a connected patch of side
    changes that alone changes the topology of the skin around it: the voxel set F < 0 of F0 and of F1 with
    only that patch changed, on the patch's box and two nodes round it, compared as `_topology`."""
    from scipy import ndimage

    fl = np.zeros(F0.shape, bool)
    fl[near[flip, 0], near[flip, 1], near[flip, 2]] = True
    lab, _ = ndimage.label(fl, np.ones((3, 3, 3), bool))
    bad = [0]
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        c = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
        before = F0[c] < 0
        if _topology(before) != _topology(np.where(lab[c] == i, F1[c] < 0, before)):
            bad.append(i)
    return np.isin(lab[near[:, 0], near[:, 1], near[:, 2]], bad[1:])


def _rung(g, r):
    """The ball of r pitches rolled round the outside of grid g: (inside, centres, distance of every node
    to the centres, (shells, Euler number) of the skin)."""
    from scipy import ndimage

    lab, _ = ndimage.label(g.D > r)
    centres = lab == lab[0, 0, 0]                                        # where the ball's centre can be, from outside
    # (opened by a node: a fin or a pin thinner than the grid can hold is not part of the skin's topology)
    # (r + 1/2: centres are the nodes past r, half a pitch past it on average, so this puts the skin's
    # nodes either side of the sheet and not half a pitch outside it)
    dc = edtjit.distance(centres)
    inside = ndimage.binary_opening(dc > r + 0.5, np.ones((3, 3, 3), bool))
    return inside, centres, dc, _topology(inside)


COARSE_ABOVE = 2e6   # nodes of the fine grid below which the whole ladder runs on it
COARSE = 3          # the probe search runs on a grid this many times coarser first (when the fine grid is big)


def _nominee(P, pitch, lo0, ladder):
    """Where to start on the fine grid, from a scan on a grid COARSE times coarser: (small, j), the first
    rung under 1.5 coarse pitches that the scan calls closed, if any (it cannot be told from one node
    there, and a ball of a node closes anything, so the fine grid must judge it; the other rungs under
    that size are taken as failing with it), and j, the first rung from there up that it finds closed,
    else the one with the best topology it reaches."""
    c = COARSE
    g = _Grid(P, pitch * c, lo0, max(ladder) / c + 3.0)
    small, best = None, None
    for i, r in enumerate(ladder):
        topo = _rung(g, r / c)[3]
        if r / c < 1.5:
            if topo == (1, 2) and small is None:
                small = i
            continue
        if topo == (1, 2):
            return small, i
        if best is None or (topo[0] == 1, topo[1]) > best[0]:
            best = ((topo[0] == 1, topo[1]), i)
    return small, (best[1] if best else len(ladder) - 1)


def outer_envelope(vertices, faces, pitch=None, probe=None, progress=None):
    """The envelope's distance field. Returns (F, lo, pitch, report): F on
    the grid lo + pitch * (i, j, k), negative inside; report = {probe (mm),
    tried: [{probe, shells, euler}], closed (one shell of genus 0),
    buried (share of the source's samples the ball cannot touch from
    either side: interior parts, gaps bridged over)}. `pitch` defaults to 1/300 of the longest extent.

    The probe is found on a grid COARSE times coarser, and the rungs from the one below the coarse
    scan's answer upward are tried on the fine grid (cropped to the ball's reach): the first closed
    there is the probe, so a result differs from a scan of the whole ladder on the fine grid only by
    the fine grid's own rung-to-rung resolution (the rung below the fine answer is not rerun)."""
    from scipy import ndimage

    V = np.asarray(vertices, float)
    ext = float(np.ptp(V, axis=0).max())
    pitch = float(pitch) if pitch else ext / 300.0
    ladder = [float(probe) / pitch] if probe else list(LADDER)
    P = _samples(V, faces, pitch / 3.0)
    lo0 = P.min(0) - 0.37 * pitch               # no grid node on a flat of the form (generated._field)
    order = list(range(len(ladder)))
    if len(ladder) > 1 and np.prod(np.ptp(P, axis=0) / pitch + 2.0 * (max(ladder) + 3.0)) > COARSE_ABOVE:
        small, j = _nominee(P, pitch, lo0, ladder)
        j = max(j - 1, 0 if small is None else small + 1)
        order = ([] if small is None else [small]) + list(range(j, len(ladder)))
        if progress:
            progress(f"envelope probe search: coarse scan at {COARSE * pitch:.2f} mm, fine rungs from {ladder[order[0]] * pitch:.2f} mm")
    tried, got, g, gpad = [], None, None, -1.0
    for i in order:
        r = ladder[i]
        if g is None or r + 3.0 > gpad:
            gpad = (ladder[min(i + 1, len(ladder) - 1)] if len(order) > 1 and i == order[0] else r) + 3.0
            g = _Grid(P, pitch, lo0, max(gpad, r + 3.0))
        inside, centres, dc, topo = _rung(g, r)
        shells, euler = topo
        tried.append(dict(probe=r * pitch, shells=shells, euler=euler))
        if progress:
            progress(f"envelope probe {r * pitch:.2f} mm: {shells} shells, Euler number {euler}")
        if got is None or (shells == 1, euler) > got[2]:
            got = (r, inside, (shells == 1, euler), dc, g, topo)               # the smallest probe at the best topology reached
        if shells == 1 and euler == 2:
            break
    r, inside, _, dc, g, topo = got
    lo = g.lo
    F = (edtjit.distance(inside) - edtjit.distance(~inside)) * pitch
    F -= np.sign(F) * 0.5 * pitch                                       # the boundary is half way between two nodes
    # On the source where the skin lies on it: the exact distance. The two transforms place the skin to a
    # pitch only (a ball's centre is at a node), so a node's side is read where that is safe: three pitches
    # off its nearest source point, on the node's side of the sheet and on the other. Outside there: the
    # sheet is the skin here and the node is outside, or inside behind it; neither: the sheet is buried or
    # bridged over, and the ball's surface stands.
    Gd = dc - r                                                         # pitches, > 0 where the ball cannot reach
    # (a node's source within 3 pitches is within 3.2 of a sample (the samples are a third of a pitch apart), and its node distance g.D within sqrt(3)/2 of that)
    near = np.argwhere((np.abs(F) < 4.0 * pitch) & (g.D < 3.2 + 0.87))
    X = near * pitch + lo
    import trimesh
    from . import subd
    src = trimesh.Trimesh(V, np.asarray(faces), process=False)
    q = subd._closest(src, X, 2.0 * pitch)[0]                    # the triangles themselves, not their samples
    d = np.linalg.norm(X - q, axis=1)
    use = (d < 3.0 * pitch) & (d > 1e-9 * pitch)
    near, X, d, q = near[use], X[use], d[use], q[use]
    nrm = (X - q) / d[:, None]
    side = [ndimage.map_coordinates(Gd, ((q + sg * 3.0 * pitch * nrm - lo) / pitch).T, order=1, mode="nearest") < -1.0
            for sg in (1.0, -1.0)]
    val = np.where(side[0], d, -d)
    f = F[near[:, 0], near[:, 1], near[:, 2]]
    # A node changes side only where that is safe. The transforms place the skin to a node, so beside a
    # sheet the ball touches from one side only the nodes' true sides are the sheet's (outside on the side
    # the ball is), and taking them makes the skin the sheet itself, exact. Within two nodes of anything
    # else (a fin touched from both sides, a buried sheet, the edge of a bridge) no node changes side: there
    # the skin keeps the transforms' topology and is within half a pitch. If the changes cost the skin its
    # topology after all, none is made.
    one = side[0] ^ side[1]
    other = np.zeros(F.shape, bool)
    other[near[~one, 0], near[~one, 1], near[~one, 2]] = True
    other = ndimage.maximum_filter(other, size=5)
    agree = np.sign(val) == np.sign(f)
    free = one & ~other[near[:, 0], near[:, 1], near[:, 2]]
    keep_ = (side[0] | side[1]) & agree
    F0 = F.copy()
    on = free | keep_
    F = F0.copy()
    F[near[on, 0], near[on, 1], near[on, 2]] = val[on]
    if _topology(F < 0) != topo:
        on = on & ~_unsafe(F0, F, near, on & ~agree)
        F = F0.copy()
        F[near[on, 0], near[on, 1], near[on, 2]] = val[on]
        if _topology(F < 0) != topo:                                    # patches that only break it together
            on = keep_
            F = F0.copy()
            F[near[on, 0], near[on, 1], near[on, 2]] = val[on]
    # no node on the skin itself: a zero at a node marches to a pinched vertex
    tiny = np.abs(F) < 1e-3 * pitch
    F[tiny] = np.where(F0[tiny] < 0, -1e-3, 1e-3) * pitch
    rim = d < 0.75 * pitch
    rep = dict(probe=r * pitch, pitch=pitch, tried=tried, closed=bool(got[2] == (True, 2)),
               buried=float(1.0 - on[rim].mean()) if rim.any() else 0.0)
    return F, lo, pitch, rep


def envelope_mesh(vertices, faces, pitch=None, probe=None, progress=None):
    """The envelope as a closed mesh: (mesh, report)."""
    from .benchmarks.generated import _march

    F, lo, pitch, rep = outer_envelope(vertices, faces, pitch, probe, progress)
    m = _march(F, lo, pitch)
    rep.update(faces=int(len(m.faces)), euler=int(m.euler_number), watertight=bool(m.is_watertight))
    return m, rep
