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
    """(shells, Euler number) of the boundary of a voxel set."""
    from skimage.measure import marching_cubes
    import trimesh

    if not inside.any():
        return 0, 0             # the ball goes everywhere: nothing is enclosed
    V, T, _, _ = marching_cubes(np.pad(inside, 1).astype(np.float32), 0.5)
    m = trimesh.Trimesh(V, T, process=False)
    m.merge_vertices()
    return int(m.body_count), int(m.euler_number)


def outer_envelope(vertices, faces, pitch=None, probe=None, progress=None):
    """The envelope's distance field. Returns (F, lo, pitch, report): F on
    the grid lo + pitch * (i, j, k), negative inside; report = {probe (mm),
    tried: [{probe, shells, euler}], closed (one shell of genus 0),
    buried (share of the source's samples the ball cannot touch from
    either side: interior parts, gaps bridged over)}. `pitch` defaults to 1/300 of the longest extent."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    V = np.asarray(vertices, float)
    ext = float(np.ptp(V, axis=0).max())
    pitch = float(pitch) if pitch else ext / 300.0
    ladder = [float(probe) / pitch] if probe else list(LADDER)
    pad = (max(ladder) + 3.0) * pitch
    P = _samples(V, faces, pitch / 3.0)
    lo = P.min(0) - pad - 0.37 * pitch          # no grid node on a flat of the form (generated._field)
    n = np.ceil((P.max(0) + pad - lo) / pitch).astype(int) + 1
    shell = np.zeros(n, bool)
    ijk = np.rint((P - lo) / pitch).astype(int)
    shell[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    D = ndimage.distance_transform_edt(~shell)                          # pitches, to the nearest sample's node
    tried, got = [], None
    for r in ladder:
        free = D > r
        lab, _ = ndimage.label(free)
        centres = lab == lab[0, 0, 0]                                    # where the ball's centre can be, from outside
        # (opened by a node: a fin or a pin thinner than the grid can hold is not part of the skin's topology)
        # (r + 1/2: centres are the nodes past r, half a pitch past it on average, so this puts the skin's
        # nodes either side of the sheet and not half a pitch outside it)
        inside = ndimage.binary_opening(ndimage.distance_transform_edt(~centres) > r + 0.5, np.ones((3, 3, 3), bool))
        shells, euler = _topology(inside)
        tried.append(dict(probe=r * pitch, shells=shells, euler=euler))
        if progress:
            progress(f"envelope probe {r * pitch:.2f} mm: {shells} shells, Euler number {euler}")
        if got is None or (shells == 1, euler) > got[2]:
            got = (r, inside, (shells == 1, euler), centres)                # the smallest probe at the best topology reached
        if shells == 1 and euler == 2:
            break
    r, inside, _, centres = got
    F = (ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(inside)) * pitch
    F -= np.sign(F) * 0.5 * pitch                                       # the boundary is half way between two nodes
    # On the source where the skin lies on it: the exact distance. The two transforms place the skin to a
    # pitch only (a ball's centre is at a node), so a node's side is read where that is safe: three pitches
    # off its nearest source point, on the node's side of the sheet and on the other. Outside there: the
    # sheet is the skin here and the node is outside, or inside behind it; neither: the sheet is buried or
    # bridged over, and the ball's surface stands.
    Gd = ndimage.distance_transform_edt(~centres) - r                   # pitches, > 0 where the ball cannot reach
    tree = cKDTree(P)
    near = np.argwhere(np.abs(F) < 4.0 * pitch)
    X = near * pitch + lo
    near, X = near[use := tree.query(X, workers=-1)[0] < 3.5 * pitch], X[use]
    import trimesh
    from . import subd
    src = trimesh.Trimesh(V, np.asarray(faces), process=False)
    q = subd._closest(src, X, subd._edge_for(src))[0]                    # the triangles themselves, not their samples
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
    other = ndimage.binary_dilation(other, np.ones((5, 5, 5), bool))
    agree = np.sign(val) == np.sign(f)
    free = one & ~other[near[:, 0], near[:, 1], near[:, 2]]
    keep_ = (side[0] | side[1]) & agree
    F0 = F.copy()
    for on in (free | keep_, keep_):
        F = F0.copy()
        F[near[on, 0], near[on, 1], near[on, 2]] = val[on]
        if on is keep_ or _topology(F < 0) == _topology(inside):
            break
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
