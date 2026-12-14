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
as it is, at the smallest probe. A double sheet with a back face half
a pitch inside still follows the front sheet.

One skin of genus 0 is more than closing a mesh needs, and the ball that
makes it fills a handle and webs a figure's arms to its body. `seal` (and
`seal_mesh`) is what `loadpath resurface` calls: the closed parts are
united as they are (generalized winding number, no ball, any genus), the
ball is rolled only for open sheets, and the probe is the one whose skin
still carries the source by the shape gate's own measure. See `seal`.

A hollow part that opens through one mouth (a generated pod: a shell 2 mm thick round an empty inside, a
pipe opening into it) defeats every ball: one that passes the mouth fills the inside as outside and leaves
only the wall's slab, one that does not webs the part's own concavities. `seal` then tries rooms and doors
(`_rooms`): the inside a small ball reaches only through a door the ladder's largest ball cannot pass, and
that is wider and deeper behind its door than that ball, is filled, and its door is the large ball's
surface across the mouth. The room's own walls (the inner face of the shell, a bore into it) are then
buried at any depth (`room_walls`), and its outer face still counts.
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


def _ball(g, r):
    """The ball of r pitches rolled round the outside of grid g: (inside, centres, distance of every node
    to the centres)."""
    from scipy import ndimage

    lab, _ = ndimage.label(g.D > r)
    centres = lab == lab[0, 0, 0]                                        # where the ball's centre can be, from outside
    # (opened by a node: a fin or a pin thinner than the grid can hold is not part of the skin's topology)
    # (r + 1/2: centres are the nodes past r, half a pitch past it on average, so this puts the skin's
    # nodes either side of the sheet and not half a pitch outside it)
    dc = edtjit.distance(centres)
    inside = ndimage.binary_opening(dc > r + 0.5, np.ones((3, 3, 3), bool))
    return inside, centres, dc


def _rung(g, r):
    """`_ball` and the (shells, Euler number) of its skin."""
    inside, centres, dc = _ball(g, r)
    return inside, centres, dc, _topology(inside)


# How much farther than r_b - r_s from the big ball's centres a small ball's centre still counts as inside the
# big ball's sweep, pitches: each ball's centres are read off the distance to the samples' nodes, each up to half
# a node diagonal off the surface, so the two can disagree by sqrt(3). Within it, the small balls resting on a
# flat or convex face lie in the big ball's sweep, and no film of small centres joins one concavity to another.
DOOR_SLACK = float(np.sqrt(3.0))


def _big(g, rb):
    """The distance of every node to the centres of a ball of rb pitches rolled round the outside, pitches."""
    from scipy import ndimage

    lab, _ = ndimage.label(g.D > rb)
    return edtjit.distance(lab == lab[0, 0, 0])


def _rooms(g, rs, rb, dcb=None):
    """Rooms and doors: the small ball's centres (r_s pitches) with the rooms taken out, and the rooms.

    S, the centres a ball of r_s reaches from outside that the sweep of a ball of r_b does not cover, is the
    concavities the big ball webs (a fillet at a boss's root, the gap between two bosses, the space under a
    pipe) and the hollows the small ball enters through an opening the big one cannot pass (a pod's inside,
    reached through its mouth). Each face-connected piece of S meets the big ball's sweep across its door.
    A piece is a room when it is both:
    - wider behind its door than at it: the largest ball inside it (its largest distance to the source)
      more than a pitch (D's resolution) larger than the largest that sits in its door; a slot as wide
      inside as at its mouth is not a room, however deep;
    - deeper behind its door than the big ball: its volume over its door's area over r_b. Behind its
      opening, a concavity the big ball webs lies within about r_b of the ball's surface (a dovetail, an
      undercut), so a room is measured past that, not picked by size.
    `dcb`: the distance of every node to the big ball's centres (`_big`), when the caller has it.
    Returns (centres, [{volume (pitches^3), door (pitches^2), depth (pitches), wide, narrow (the largest
    ball inside and in the door, pitches)}] of the rooms, the rooms' centres), the last two None for no room."""
    from scipy import ndimage

    lab, _ = ndimage.label(g.D > rs)
    cs = lab == lab[0, 0, 0]
    dcb = _big(g, rb) if dcb is None else dcb
    swept = dcb <= rb - rs + DOOR_SLACK
    kl, k = ndimage.label(cs & ~swept)
    if k == 0:
        return cs, None, None
    by = cs & swept                                     # the small ball's centres the big ball's sweep holds
    door = np.zeros(k + 1)
    at = np.zeros(g.D.shape, bool)                      # a piece's nodes beside its door
    for a in range(3):
        lo_, hi_ = [slice(None)] * 3, [slice(None)] * 3
        lo_[a], hi_[a] = slice(None, -1), slice(1, None)
        lo_, hi_ = tuple(lo_), tuple(hi_)
        for x, y in ((lo_, hi_), (hi_, lo_)):
            face = (kl[x] > 0) & by[y]
            door += np.bincount(kl[x][face], minlength=k + 1)
            at[x] |= face
    idx = np.arange(1, k + 1)
    volume = np.bincount(kl.ravel(), minlength=k + 1)[1:].astype(float)
    wide = np.asarray(ndimage.maximum(g.D, kl, idx), float)
    narrow = np.asarray(ndimage.maximum(g.D, np.where(at, kl, 0), idx), float)
    depth = volume / np.maximum(door[1:], 1.0)
    room = (door[1:] > 0) & (depth > rb) & (wide > narrow + 1.0)
    if not room.any():
        return cs, None, None
    keep = np.zeros(k + 1, bool)
    keep[idx[room]] = True
    info = [dict(volume=float(volume[i]), door=float(door[1 + i]), depth=float(depth[i]), wide=float(wide[i]),
                 narrow=float(narrow[i])) for i in np.flatnonzero(room)]
    rm = keep[kl]
    # The door is where the sweep itself ends. DOOR_SLACK only absorbs D's resolution when the pieces are told
    # apart; the swept nodes it adds beside a room are the room's. Left outside, they let the small ball
    # past the door's rim, and a lip thinner than the grid there is left outside the skin as a fin. On the
    # test pod at 5 mm, the last 20 mm of its 2 mm pipe was lost that way (19 mm off; 10 with this).
    rm |= by & (dcb > rb - rs) & (edtjit.distance(rm) <= DOOR_SLACK + 1.0)
    return cs & ~rm, info, rm


def _walls(rm, g, rs):
    """What `room_walls` needs of the rooms whose centres are `rm` (r_s pitches): their centres' outer layer
    (mm) and how near a source sample lies to it when it bounds a room (r_s and two pitches: a node is a
    centre when it lies over r_s from its nearest sample's node, which is itself up to a pitch off)."""
    from scipy import ndimage

    edge = rm & ~ndimage.binary_erosion(rm)
    return dict(points=(g.lo + np.argwhere(edge) * g.pitch).astype(np.float32), near=float((rs + 2.0) * g.pitch),
                pitch=float(g.pitch))


def room_walls(source, X, walls):
    """Which of the samples X (of the trimesh `source`) bound a room the seal filled (`walls`: its report's):
    within walls["near"] of the room's centres, with no source between the sample and its nearest centre.
    The inner face of a wall round the room, the bore of a pipe or fitting that opens into it, a floater
    inside it. The outer face of the same wall sees the room only through the wall, so it is not one,
    however thin the wall. Filling the room is what put these under the skin: they are buried at any
    depth, where the gate's reach rule would count those within the small ball's radius."""
    X = np.asarray(X, float)
    out = np.zeros(len(X), bool)
    if not walls or not len(walls["points"]) or not len(X):
        return out
    from scipy.spatial import cKDTree

    pts = np.asarray(walls["points"], float)
    d, i = cKDTree(pts).query(X, distance_upper_bound=walls["near"])
    near = np.flatnonzero(np.isfinite(d))
    if not len(near):
        return out
    O = X[near]
    v = pts[i[near]] - O
    L = np.linalg.norm(v, axis=1)
    u = v / np.maximum(L, 1e-12)[:, None]
    eps = 0.02 * walls["pitch"]                         # off the sample's own triangle
    loc, ray, _ = source.ray.intersects_location(O + eps * u, u, multiple_hits=False)
    hit = np.full(len(O), np.inf)
    if len(ray):
        np.minimum.at(hit, ray, np.einsum("ij,ij->i", loc - O[ray], u[ray]))
    out[near] = hit >= L
    return out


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


def _grid_field(inside, pitch):
    """Signed distance with the boundary halfway between opposite grid signs."""
    F = (edtjit.distance(inside) - edtjit.distance(~inside)) * pitch
    F -= np.sign(F) * 0.5 * pitch
    return F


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
    import trimesh

    V = np.asarray(vertices, float)
    ext = float(np.ptp(V, axis=0).max())
    pitch = float(pitch) if pitch else ext / 300.0
    src = trimesh.Trimesh(V, np.asarray(faces), process=False)
    return _envelope(src, _samples(V, faces, pitch / 3.0), pitch, probe, progress)


def _envelope(src, P, pitch, probe=None, progress=None):
    """One probe or a ladder. All probes in a seal share the same source
    samples and the closest-triangle grid cached on the source mesh."""
    ladder = [float(probe) / pitch] if probe else list(LADDER)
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
    F, buried = _project_ball(src, r, g, dc, topo, _grid_field(inside, pitch))
    rep = dict(probe=r * pitch, pitch=pitch, tried=tried, closed=bool(got[2] == (True, 2)), buried=buried)
    return F, g.lo, pitch, rep


def _project_ball(src, r, g, dc, topo, F):
    """Refine a ball's grid field against the triangles, preserving the ball's topology."""
    from scipy import ndimage

    from . import subd

    pitch, lo = g.pitch, g.lo
    # On the source where the skin lies on it: the exact distance. The two transforms place the skin to a
    # pitch only (a ball's centre is at a node), so a node's side is read where that is safe: three pitches
    # off its nearest source point, on the node's side of the sheet and on the other. Outside there: the
    # sheet is the skin here and the node is outside, or inside behind it; neither: the sheet is buried or
    # bridged over, and the ball's surface stands.
    Gd = dc - r                                                         # pitches, > 0 where the ball cannot reach
    # (a node's source within 3 pitches is within 3.2 of a sample (the samples are a third of a pitch apart), and its node distance g.D within sqrt(3)/2 of that)
    near = np.argwhere((np.abs(F) < 4.0 * pitch) & (g.D < 3.2 + 0.87))
    X = near * pitch + lo
    q = subd._closest(src, X, 2.0 * pitch)[0]                    # the triangles themselves, not their samples
    d = np.linalg.norm(X - q, axis=1)
    use = (d < 3.0 * pitch) & (d > 1e-9 * pitch)
    near, X, d, q = near[use], X[use], d[use], q[use]
    nrm = (X - q) / d[:, None]
    side = [ndimage.map_coordinates(Gd, ((q + sg * 3.0 * pitch * nrm - lo) / pitch).T, order=1, mode="nearest") < -1.0
            for sg in (1.0, -1.0)]
    val = np.where(side[0], d, -d)
    # A node changes side only where that is safe. The transforms place the skin to a node, so beside a
    # sheet the ball touches from one side only the nodes' true sides are the sheet's (outside on the side
    # the ball is), and taking them makes the skin the sheet itself, exact. Within two nodes of anything
    # else (a fin touched from both sides, a buried sheet, the edge of a bridge) no node changes side: there
    # the skin keeps the transforms' topology and is within half a pitch. If the changes cost the skin its
    # topology after all, none is made.
    f = F[near[:, 0], near[:, 1], near[:, 2]]
    # A node just under a thin panel can be nearer its back than its front, or even between them.
    # Look again one pitch outward from q, on the side the ball reaches. For a single sheet q is
    # still nearest and the distance is one pitch. For locally parallel sheets the shortfall is
    # their separation: subtract it from the signed distance to the back to get that to the front.
    # Only the nodes within a grid edge of the sheet can move a crossing on that edge.
    rim = (side[0] ^ side[1]) & (d < pitch)
    off = q[rim] + np.where(side[0][rim], pitch, -pitch)[:, None] * nrm[rim]
    front = subd._closest(src, off, 2.0 * pitch)[0]
    val[rim] += np.linalg.norm(off - front, axis=1) - pitch
    agree = np.sign(val) == np.sign(f)
    F0 = F

    def project(guard, one, keep_):
        other = np.zeros(F0.shape, bool)
        other[near[guard, 0], near[guard, 1], near[guard, 2]] = True
        other = ndimage.maximum_filter(other, size=5)
        on = (one & ~other[near[:, 0], near[:, 1], near[:, 2]]) | keep_
        F = F0.copy()
        F[near[on, 0], near[on, 1], near[on, 2]] = val[on]
        if _topology(F < 0) != topo:
            on = on & ~_unsafe(F0, F, near, on & ~agree)
            F = F0.copy()
            F[near[on, 0], near[on, 1], near[on, 2]] = val[on]
            if _topology(F < 0) != topo:                                # patches that only break it together
                on = keep_
                F = F0.copy()
                F[near[on, 0], near[on, 1], near[on, 2]] = val[on]
        return F, on

    two = side[0] ^ side[1]
    keep_ = (side[0] | side[1]) & agree
    # A sheet buried just under the skin (a panel's own back face a millimetre or two behind its front, a
    # coincident inner shell) reads inside from both sides at nodes already inside: nothing changes side
    # there, so it need not make the sheet in front ambiguous. Guarding round it froze the front sheet to
    # the transforms' staircase wherever a panel is thinner than two nodes (measured on a car body's
    # panels). A node whose nearest source lies where the ball cannot reach (`deep`: the ball's skin is laid
    # half a pitch past its centres' reach, and a node places it to half a diagonal) is that buried sheet's
    # and keeps its side, since read three pitches off a back face the side past the front sheet looks
    # outside. Where the back face is too close to tell by that and the skin as marched changes its Euler
    # number (a void opened between the two), the guard stands as before.
    deep = ndimage.map_coordinates(Gd, ((q - lo) / pitch).T, order=1, mode="nearest") > 0.5 + 0.5 * np.sqrt(3.0)
    buried = ~side[0] & ~side[1] & (f < 0)
    F, on = project(~two & ~buried, two & ~deep, keep_ & ~deep)
    if buried.any():
        ins = F < 0
        keep, _ = _largest(ins)                          # a node the changes left alone outside the skin: as it was
        void = _outer(keep) & ~keep                      # and pockets they opened under it
        back = (ins & ~keep) | void
        F[back] = F0[back]
        if _euler(F) != _euler(F0):
            F, on = project(~two, two, keep_)
    # no node on the skin itself: a zero at a node marches to a pinched vertex
    tiny = np.abs(F) < 1e-3 * pitch
    F[tiny] = np.where(F0[tiny] < 0, -1e-3, 1e-3) * pitch
    rim = d < 0.75 * pitch
    return F, float(1.0 - on[rim].mean()) if rim.any() else 0.0


def envelope_mesh(vertices, faces, pitch=None, probe=None, progress=None):
    """The envelope as a closed mesh: (mesh, report)."""
    from .benchmarks.generated import _march

    F, lo, pitch, rep = outer_envelope(vertices, faces, pitch, probe, progress)
    m = _march(F, lo, pitch)
    rep.update(faces=int(len(m.faces)), euler=int(m.euler_number), watertight=bool(m.is_watertight))
    return m, rep


# ---------------------------------------------------------------------------------------------------------
# Sealing per part: the union of the closed parts needs no ball; a ball only where sheets are open, and
# only as large as the source's shape allows (see `seal`).

def parts(vertices, faces):
    """The connected parts of a mesh (faces joined through shared vertices): (label per face, closed per
    part, signed volume per part). A part is closed when every edge of it is shared by exactly two of its
    triangles, wound opposite ways: a solid on its own, whatever its genus. Assumed: vertices are welded by
    position (exterior._weld), or a glTF's seam splits read as open sheets."""
    from scipy import sparse

    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    n = len(V)
    _, vl = sparse.csgraph.connected_components(
        sparse.coo_matrix((np.ones(2 * len(F)), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), shape=(n, n)), directed=False)
    used = np.unique(vl[F[:, 0]])
    lab = np.searchsorted(used, vl[F[:, 0]])
    k = len(used)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.minimum(e[:, 0], e[:, 1]) * n + np.maximum(e[:, 0], e[:, 1])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    way = np.bincount(inv, weights=np.where(e[:, 0] < e[:, 1], 1.0, -1.0))
    bad = (cnt[inv] != 2) | (way[inv] != 0)
    closed = np.bincount(np.tile(lab, 3), weights=bad, minlength=k) == 0
    T = V[F] - V.mean(0)
    vol = np.bincount(lab, weights=np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6.0, minlength=k)
    return lab, closed, vol


def _outer(inside):
    """A voxel set with its enclosed voids filled: what cannot be reached from the grid's corner through
    face neighbours."""
    from scipy import ndimage

    lab, _ = ndimage.label(~inside)
    return lab != lab[0, 0, 0]


def _largest(inside):
    """(the largest face-connected piece of a voxel set, the share of the set's nodes in the others)."""
    from scipy import ndimage

    lab, k = ndimage.label(inside)
    if k <= 1:
        return inside, 0.0
    n = np.bincount(lab.ravel())[1:]
    return lab == 1 + int(np.argmax(n)), float(1.0 - n.max() / n.sum())


def _union(V, Fc, g, *, field=True):
    """The union of closed, outward-wound shells `Fc` on grid g: (inside, F), F the signed distance in mm
    (negative inside), exact to the triangles (closest points on them) at the nodes within two pitches of
    the surface and the grid's distance transform beyond. A node is inside when its generalized winding
    number (libigl; Jacobson et al. 2013) is over a half: the number of shells round it, so parts that
    overlap or pierce each other need no boolean and no ball. The winding is read at the nodes near the
    surface and once per region between (no surface crosses a region farther than two nodes from every
    sample, so it has one answer). Triangles wholly inside another shell (winding over a half just off
    their outward side, at the centre and towards each corner) are left out of the distances.
    The coarse probe scan uses only the inside mask, so `field=False` skips the distances and
    returns (inside, None). Checked against the full union on a mug with an overlapping handle."""
    import igl
    from scipy import ndimage

    pitch = g.pitch
    band = g.D <= 2.1                       # a node beside a surface crossing is within 0.5 + 1/3 + 0.87 of a sample's node
    lab, k = ndimage.label(~band)
    first = np.unique(lab.ravel(), return_index=True)
    reps = np.stack(np.unravel_index(first[1][first[0] > 0], lab.shape), 1)
    near = np.argwhere(band)
    X = np.concatenate([near, reps]) * pitch + g.lo
    w = np.asarray(igl.fast_winding_number(V, Fc, X)) > 0.5
    inside = np.zeros(lab.shape, bool)
    inside[near[:, 0], near[:, 1], near[:, 2]] = w[:len(near)]
    region = np.zeros(k + 1, bool)
    region[1:] = w[len(near):]
    inside |= region[lab]
    inside = _outer(inside)
    if not field:
        return inside, None
    C = V[Fc]
    nrm = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    mid = C.mean(1)
    Q = np.concatenate([mid] + [0.8 * C[:, i] + 0.2 * mid for i in range(3)]) + 0.01 * pitch * np.tile(nrm, (4, 1))
    deep = (np.asarray(igl.fast_winding_number(V, Fc, Q)) > 0.5).reshape(4, -1).all(0)
    Fs = Fc[~deep] if (~deep).any() else Fc
    F = _grid_field(inside, pitch)
    d = np.sqrt(igl.point_mesh_squared_distance(X[:len(near)], V, Fs)[0])
    d = np.maximum(d, 1e-3 * pitch)         # no node on the skin itself (a zero at a node marches to a pinched vertex)
    F[near[:, 0], near[:, 1], near[:, 2]] = np.where(inside[near[:, 0], near[:, 1], near[:, 2]], -d, d)
    return inside, F


def _euler(F):
    """Euler number of the skin F = 0 as it will be marched (`generated._march`): of the field, not of its
    signs alone. Where two parts meet in a sharp groove the signs leave diagonal neighbours that a march
    at half a node joins either way (a figure's union read 5 to 8 handles from its signs at three pitches,
    3 from its field at each); the field's own values decide them."""
    import trimesh
    from skimage.measure import marching_cubes

    V, T, _, _ = marching_cubes(np.pad(F, 1, constant_values=float(np.abs(F).max())), 0.0)
    m = trimesh.Trimesh(V, T, process=False)
    m.merge_vertices()
    return int(m.euler_number)


def _embed(A, lo_a, g, fill):
    """Array A (on the lattice, origin lo_a) laid into grid g's frame; `fill` where A has no node."""
    out = np.full(tuple(g.n), fill, A.dtype)
    o = np.rint((lo_a - g.lo) / g.pitch).astype(int)
    a0, b0 = np.maximum(-o, 0), np.maximum(o, 0)
    m = np.minimum(np.array(A.shape) - a0, g.n - b0)
    out[b0[0]:b0[0] + m[0], b0[1]:b0[1] + m[1], b0[2]:b0[2] + m[2]] = A[a0[0]:a0[0] + m[0], a0[1]:a0[1] + m[1], a0[2]:a0[2] + m[2]]
    return out


def _lost(F, lo, pitch, X, reach, share, wall=None):
    """How far the source's samples X lie from the skin F < 0 (`resurface.source_samples`' rule: a sample
    inside the skin and deeper than `reach` is buried, not lost; so is one inside that bounds a filled
    room, `wall`: `room_walls`): (the 1 - share quantile, RMS, buried share), read off the field, so good
    to what the field is (a pitch off the source triangles)."""
    from scipy import ndimage

    f = ndimage.map_coordinates(F, ((X - lo) / pitch).T, order=1, mode="nearest")
    keep = f > -reach
    if wall is not None:
        keep &= (f > 0) | ~wall
    if not keep.any():
        return float("inf"), float("inf"), 1.0
    d = np.abs(f[keep])
    return float(np.quantile(d, 1.0 - share)), float(np.sqrt((d ** 2).mean())), float(1.0 - keep.mean())


def seal(vertices, faces, pitch=None, limit=None, share=0.01, probe=None, progress=None, n=30000):
    """One closed skin of a mesh of parts and sheets, changed as little as closing it needs. Returns
    (F, lo, pitch, report) as `outer_envelope`.

    - Closed parts (`parts`) are solids already: their union is taken exactly (`_union`), whatever its
      genus. A figure of overlapping shells (body, arms, petals) is sealed with no ball at all, and a
      handle stays a handle.
    - Open sheets (panels with gaps, a shell with a hole) have no inside until a ball rolled round them
      cannot get behind them (`outer_envelope`): the ball's skin at a probe on the ladder, united with the
      closed parts.
    - Which probe: a ball of radius r fills every hollow narrower than 2 r and webs parts nearer than 2 r,
      and too small a ball gets behind the sheets, which then enclose nothing and are not in the skin. Both
      show as source the skin does not carry, so the test of a probe is the one the pipeline already makes
      of a result (`resurface.shape_gate`): the `1 - share` quantile of the source's samples' distance to
      the skin, against `limit` (mm; resurface passes shape_limit() times its tolerance floor). Among the
      candidates that keep the source (the union alone as probe 0, then the ladder) the one with the
      fewest handles is taken (largest Euler number: a tunnel between three parts that touch is closed by
      the next ball up if the source allows it, a kettle's handle is not, since filling it loses the
      handle), then the smallest probe. With none that keeps it: the candidate that loses least, `kept`
      False, for the caller to refuse (resurface does, before any fitting). `limit` None: no test, the
      first candidate of genus 0 (the old rule), else the largest Euler number.
    - With no candidate that keeps the source: rooms and doors (`_rooms`), from the smallest probe up, with
      the ladder's largest ball as the door's: the small ball's skin with its rooms filled, judged by the
      same test with the small ball's reach, and the samples that bound a room buried at any depth
      (`room_walls`: filling it put them there). The first that keeps the source is taken; with none, the
      room skins are weighed with the balls for the candidate that loses least.
    - A piece not joined to the largest one (a floating button) is dropped and counts as lost source.
    - `probe` (mm): that ball and no search; 0 for the union of the closed parts alone.

    On a grid over COARSE_ABOVE nodes the ladder is first run on one COARSE times coarser, and the fine
    grid runs only the rungs the scan does not rule out: with nothing kept yet, from the rung below the
    first the scan keeps at 1.5 coarse pitches or more (down from there while that fails, then up); after
    a kept candidate, only rungs the scan gives fewer handles. The scan rules a rung out only by a
    coarse pitch more than the limit. Past a kept candidate the first rung that loses the source ends the
    search: a larger ball only fills more.

    report: probe (0.0: no ball), pitch, closed (always True: the skin is the boundary of a voxel set),
    kept, euler, genus, parts, closedParts, lostP99, lostRms (mm, off the field: good to a third of a
    pitch on the source), buried, dropped (volume share of the pieces dropped), limit, reach (mm: how deep
    under the skin a source sample still counts, max(probe, pitch)), rooms (how many filled; 0 for a
    ball's skin), roomInfo (`_rooms`' per room), walls (what `room_walls` needs to bury the rooms' walls
    among other samples; None for a ball's skin), tried: [{probe, euler, lostP99, kept, rooms}] on the
    fine grid.

    Checked against (tests/test_seal.py): a figure of overlapping closed shells keeps its arms and
    petals at probe 0 to a third of a pitch where `outer_envelope` webs them; a mug keeps its handle; a
    sphere with a window still takes the ball that `outer_envelope` finds; a pod (a box and an L pipe as
    one wall 2 mm thick, 6 mm on one side and 20 mm on another with a bore through it, the pipe opening
    through a 190 mm mouth, two bosses 30 mm apart) comes back genus 0 with its inside and bore filled,
    its mouth closed and its bosses kept, where every ball on the ladder loses it (to 80 mm by 510-550
    mm, 120-160 mm by 78-88). On a grid too coarse for it, the refusal names the room skin, not a ball."""
    import trimesh
    from scipy import ndimage

    V = np.asarray(vertices, float)
    Fa = np.asarray(faces, np.int64)
    ext = float(np.ptp(V, axis=0).max())
    pitch = float(pitch) if pitch else ext / 300.0
    lab, closed, vol = parts(V, Fa)
    try:
        import igl  # noqa: F401
    except ImportError:                     # without libigl every part is a sheet to the ball
        closed = np.zeros(len(closed), bool)
    isc = closed[lab]
    Fc = np.where((vol[lab] < 0)[:, None], Fa[:, ::-1], Fa)[isc]
    P = _samples(V, Fa, pitch / 3.0)
    lo0 = P.min(0) - 0.37 * pitch
    src = trimesh.Trimesh(V, Fa, process=False)
    X = np.asarray(trimesh.sample.sample_surface(src, int(n), seed=0)[0], float)
    unions = {}

    def union(c):
        """(grid, inside, field, dropped) of the closed parts, or None. Only the fine grid needs a field."""
        if c not in unions:
            unions[c] = None
            if isc.any():
                g = _Grid(P, pitch * c, lo0, 3.0)
                ins, F = _union(V, Fc, g, field=c == 1)
                keep, drop = _largest(ins)          # one skin: a part that touches no other is left out, and counts as lost
                if F is not None:
                    F[ins & ~keep] = np.abs(F[ins & ~keep])
                # Closed trim can be thinner than the grid, as on the
                # Porsche GLB. With no inside node there is no zero set
                # to march or field to merge into the sheet probes.
                if keep.any():
                    unions[c] = (g, keep, F, drop)
        return unions[c]

    last_ball = None

    def cheap(r, c=1):
        """The candidate at r pitches off the transforms alone, on a grid c times coarser."""
        nonlocal last_ball
        last_ball = None                    # retain at most one fine rung, never the whole ladder
        h = pitch * c
        u = union(c)
        if r == 0.0 and c == 1:             # the union's own field is at hand: no need to judge it off its signs
            p99 = _lost(u[2], u[0].lo, h, X, h, share)[0]
            return dict(probe=0.0, r=0.0, euler=_euler(u[2]), lostP99=p99, dropped=u[3], kept=bool(limit is None or p99 <= limit))
        raw = None
        if r == 0.0:
            g, ins = u[0], u[1]
        else:
            g = _Grid(P, h, lo0, r / c + 3.0)
            # A fine sheet probe is reusable only if its radius round-trips through mm exactly.
            if c == 1 and u is None and r * pitch / pitch == r:
                raw, dc = _ball(g, r)[::2]
                ins = raw
            else:
                ins = _ball(g, r / c)[0]
            if u is not None:
                ins = ins | _embed(u[1], u[0].lo, g, False)
            ins = _outer(ins)
        ins, drop = _largest(ins)
        if not ins.any():
            return dict(probe=r * pitch, r=r, euler=None, lostP99=float("inf"), dropped=1.0, kept=False)
        Fd = _grid_field(ins, h)
        p99 = _lost(Fd, g.lo, h, X, max(r * pitch, h), share)[0]
        topo = _topology(ins)
        # Reuse the four transforms only if filling voids and dropping pieces preserved every node.
        if raw is not None and np.array_equal(raw, ins):
            last_ball = (r, g, dc, topo, Fd)
        # the transforms place the skin to a node: a candidate within one of the limit is settled on the exact field
        return dict(probe=r * pitch, r=r, euler=topo[1], lostP99=p99, dropped=drop,
                    kept=bool(limit is None or p99 <= limit + h))

    def exact(c, ball=None, rooms=None):
        """The candidate's field, exact on the source where the skin lies on it, and its loss measured on it.
        `ball`: `outer_envelope`'s own (F, lo), taken as it is (the old rule's skin, node for node).
        `rooms`: (grid, the small ball's centres' distance with the rooms out, its inside, which of X bound a
        room) of a rooms candidate."""
        nonlocal last_ball
        r = c["r"]
        u = union(1) if ball is None else None
        wall = None
        if rooms is not None:
            g, dc, raw, wall = rooms
            F, _ = _project_ball(src, r, g, dc, _topology(raw), _grid_field(raw, pitch))
            lo = g.lo
            if u is not None:
                F = np.minimum(F, _embed(u[2], u[0].lo, g, float(np.abs(u[2]).max())))
            ball = None
        elif ball is not None:
            F, lo = ball
            p99, rms, buried = _lost(F, lo, pitch, X, max(r, 1.0) * pitch, share)
            return F, lo, dict(c, euler=_euler(F), lostP99=p99, lostRms=rms, buried=buried, dropped=0.0,
                               kept=bool(limit is None or p99 <= limit))
        if rooms is not None:
            pass
        elif r == 0.0:
            F, lo = u[2].copy(), u[0].lo
        elif last_ball is not None and last_ball[0] == r:
            lo = last_ball[1].lo
            F, _ = _project_ball(src, *last_ball)
            last_ball = None
        else:
            last_ball = None
            F, lo = _envelope(src, P, pitch, r * pitch)[:2]
            if u is not None:
                gg = type("G", (), dict(n=np.array(F.shape), lo=lo, pitch=pitch))
                F = np.minimum(F, _embed(u[2], u[0].lo, gg, float(np.abs(u[2]).max())))
        ins = F < 0
        void = _outer(ins) & ~ins
        F[void] = -np.maximum(np.abs(F[void]), 1e-3 * pitch)
        keep, drop = _largest(F < 0)
        off = (F < 0) & ~keep
        F[off] = np.abs(F[off])
        p99, rms, buried = _lost(F, lo, pitch, X, max(r, 1.0) * pitch, share, wall)
        return F, lo, dict(c, euler=_euler(F), lostP99=p99, lostRms=rms, buried=buried, dropped=drop,
                           kept=bool(limit is None or p99 <= limit))

    tried, done = [], {}

    def say(c, where=""):
        if progress:
            progress(f"seal probe {c['probe']:.2f} mm{where}: Euler number {c['euler']}, the source's p{100 * (1 - share):g} "
                     f"{c['lostP99']:.2f} mm off the skin" + ("" if limit is None else f" (limit {limit:.2f})"))

    def fine(r):
        """Rung r on the fine grid, settled on the exact field when the transforms cannot tell."""
        c = cheap(r)
        if c["kept"] and limit is not None and c["lostP99"] > limit - pitch:
            done[r] = exact(c)
            c = {k: done[r][2][k] for k in c}
        tried.append(c)
        say(c)
        return c

    if probe is not None:
        ladder = []
        if float(probe) <= 0 and union(1) is None:
            raise ValueError("seal: probe 0 is the union of the closed parts, and none enclose a grid node (libigl missing, sheets or sub-grid parts)")
        c = cheap(max(float(probe), 0.0) / pitch)
        if c["euler"] is None:
            raise ValueError(f"seal: nothing is enclosed at a probe of {float(probe):g} mm")
        tried.append(c)
    else:
        ladder = list(LADDER)
        if union(1) is not None:
            fine(0.0)
    best = lambda: max((c["euler"] for c in tried if c["kept"]), default=None)
    todo = list(range(len(ladder)))
    if best() == 2:
        todo = []
    hint = {}
    if todo and limit is not None and np.prod(np.ptp(P, axis=0) / pitch + 2.0 * (max(ladder) + 3.0)) > COARSE_ABOVE:
        seen = False
        for i in todo:
            hint[i] = cheap(ladder[i], COARSE)
            say(hint[i], f" (scan at {COARSE * pitch:.2f} mm)")
            if seen and not hint[i]["kept"]:
                break
            seen = seen or hint[i]["kept"]
        todo = [i for i in todo if i in hint and hint[i]["kept"]]
        if best() is None and todo:
            j = next((i for i in todo if ladder[i] / COARSE >= 1.5), None)
            start = max(j - 1, 0) if j is not None else todo[0]
            down = [i for i in range(start, -1, -1)]
            for i in down:
                if fine(ladder[i])["kept"]:
                    break
            todo = [i for i in range(start + 1, len(ladder)) if i in hint and hint[i]["kept"]]
    for i in todo:
        b = best()
        if b == 2:
            break
        if b is not None and i in hint and hint[i]["euler"] is not None and hint[i]["euler"] <= b:
            continue                        # the scan gives this rung no fewer handles than a smaller ball already has
        c = fine(ladder[i])
        if limit is not None and b is not None and not c["kept"]:
            break                           # past a probe that kept the source a larger ball only fills more of it
    # Rooms and doors (`_rooms`): when no ball keeps the source, a hollow the small ball enters through an
    # opening the big one cannot pass is filled and its door closed by the big ball's surface. Tried from the
    # smallest probe up; the shape gate decides as for any candidate, with the small ball's reach and the
    # room's own walls buried (`room_walls`: filling the room is what put them under the skin).
    roomy, rbest = None, None
    if probe is None and limit is not None and best() is None and ladder:
        rb = ladder[-1]
        gR = _Grid(P, pitch, lo0, rb + 3.0)
        dcb = _big(gR, rb)

        def room(rs):
            """The candidate with the rooms at rs pitches filled, and what `exact` needs of it; None for no room."""
            cs, info, rm = _rooms(gR, rs, rb, dcb)
            if info is None:
                return None
            dc = edtjit.distance(cs)
            raw = ndimage.binary_opening(dc > rs + 0.5, np.ones((3, 3, 3), bool))
            u = union(1)
            ins = _outer(raw | _embed(u[1], u[0].lo, gR, False) if u is not None else raw)
            ins, drop = _largest(ins)
            if not ins.any():
                return None
            walls = _walls(rm, gR, rs)
            wall = room_walls(src, X, walls)
            p99 = _lost(_grid_field(ins, pitch), gR.lo, pitch, X, rs * pitch, share, wall)[0]
            return (dict(probe=rs * pitch, r=rs, rooms=len(info), euler=_topology(ins)[1], lostP99=p99, dropped=drop,
                         kept=bool(p99 <= limit + pitch), roomInfo=info, walls=walls), (gR, dc, raw, wall))

        inputs = None
        for rs in (r for r in ladder if r < rb):
            last_ball = None
            got_ = room(rs)
            if got_ is None:
                continue
            c, inputs = got_
            tried.append(c)
            say(c, f" with {c['rooms']} room(s) filled")
            if not c["kept"]:
                if rbest is None or c["lostP99"] < rbest[0]["lostP99"]:
                    rbest = (c, None)
                continue
            got_ = exact(c, rooms=inputs)
            c.update({k: got_[2][k] for k in ("euler", "lostP99", "kept")})
            say(c, f" with {c['rooms']} room(s) filled, on the exact field")
            if rbest is None or c["lostP99"] < rbest[0]["lostP99"]:
                rbest = (c, got_)
            if c["kept"]:
                roomy = got_
                break
        del inputs
        if roomy is None and rbest is not None and rbest[1] is None:
            # the room candidate that loses least, on its exact field, for the fallback below to weigh
            c, inputs = room(rbest[0]["r"])
            got_ = exact(c, rooms=inputs)
            rbest[0].update({k: got_[2][k] for k in ("euler", "lostP99", "kept")})
            rbest = (rbest[0], got_)
            del inputs
        del gR, dcb
    cands = [c for c in tried if c["euler"] is not None and not c.get("rooms")]
    if not cands and probe is None and hint and roomy is None:
        # A coarse scan may reject every ball on distance alone. Keep
        # the best measured fine skin for the shape gate's diagnosis.
        i = min(hint, key=lambda i: hint[i]["lostP99"])
        candidate = fine(ladder[i])
        if candidate["euler"] is not None:
            cands.append(candidate)
    if not cands and rbest is None:
        raise ValueError("seal: nothing is enclosed at any probe on the ladder (the input has a gap wider than the largest "
                         f"ball, {max(ladder) * pitch:.1f} mm)")
    got = roomy
    for c in sorted((c for c in cands if c["kept"] and roomy is None), key=lambda c: (-c["euler"], c["r"])):
        if c["r"] not in done:
            done[c["r"]] = exact(c)
            c.update({k: done[c["r"]][2][k] for k in ("euler", "lostP99", "kept")})
        if c["kept"]:
            got = done[c["r"]]
            break
    kept = got is not None
    if got is None:
        # nothing keeps the source: the candidate that loses least, with the old rule's among them (the
        # smallest ball that makes one skin of genus 0: `outer_envelope`'s own search and its field as it
        # is, so a caller that fits the skin regardless gets the skin it got before), for the caller to refuse
        if probe is None:
            last_ball = None
            F0, l0, _, rep0 = _envelope(src, P, pitch)
            r0 = rep0["probe"] / pitch
            if not any(abs(c["r"] - r0) < 1e-9 for c in cands):
                c = dict(probe=r0 * pitch, r=r0, kept=False)
                done[r0] = exact(c, (F0, l0))
                c.update({k: done[r0][2][k] for k in ("euler", "lostP99", "dropped")})
                tried.append(c)
                cands.append(c)
                say(c, " (the smallest ball to genus 0)")
        for c in cands:
            if c["r"] not in done and c["lostP99"] <= min(x["lostP99"] for x in cands) + pitch:
                done[c["r"]] = exact(c)
                c.update({k: done[c["r"]][2][k] for k in ("euler", "lostP99")})
        least = [done[c["r"]] for c in cands if c["r"] in done] + ([rbest[1]] if rbest is not None else [])
        got = min(least, key=lambda e: (e[2]["lostP99"], e[2]["r"]))
    F, lo, e = got
    tiny = np.abs(F) < 1e-3 * pitch
    F[tiny] = np.where(F[tiny] < 0, -1e-3, 1e-3) * pitch
    rep = dict(probe=e["probe"], pitch=pitch, closed=True, kept=bool(kept), euler=int(e["euler"]), genus=int((2 - e["euler"]) // 2),
               parts=int(len(closed)), closedParts=int(closed.sum()), lostP99=e["lostP99"], lostRms=e["lostRms"],
               buried=e["buried"], dropped=e["dropped"], limit=limit, reach=max(e["probe"], pitch),
               rooms=int(e.get("rooms", 0)), roomInfo=e.get("roomInfo", []), walls=e.get("walls"),
               tried=[{k: c.get(k) for k in ("probe", "euler", "lostP99", "kept", "rooms")}
                      for c in sorted(tried, key=lambda c: (c["r"], bool(c.get("rooms"))))])
    return F, lo, pitch, rep


def seal_mesh(vertices, faces, pitch=None, limit=None, probe=None, progress=None):
    """`seal` as a closed mesh: (mesh, report)."""
    from .benchmarks.generated import _march

    F, lo, pitch, rep = seal(vertices, faces, pitch, limit, probe=probe, progress=progress)
    m = _march(F, lo, pitch)
    rep.update(faces=int(len(m.faces)), meshEuler=int(m.euler_number), watertight=bool(m.is_watertight))
    return m, rep
