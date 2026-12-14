"""The patch layout a surfacing artist would draw over a generated mesh:
`sparse_cage(mesh, tolerance, symmetry, lines, families) -> subd.Cage`,
an all-quad Catmull-Clark control cage with few quads, exactly symmetric,
its edge loops along the form's feature lines, eight star points.

Why not a remesher and a low-pass. `subd.surface_mesh` grows a uniform
Instant Meshes cage until it hugs the mesh to its local scatter: it fits
the lumps of a generated mesh, with thousands of faces (bench mouse,
typical: 2317 quads, 28 star points, 0.354 mm RMS to truth, the input's
own 0.358). A low-pass does not take the lumps out first (bi-Laplacian
smoothing at every strength, same mesh: 0.31 mm at best, then worse as
the form's own fillets go): lumps and form share a band. What separates
them is redundancy (the mirror image) and sparsity (a cage of a hundred
quads cannot follow a 12 mm lump). So the layout is laid sparse from the
start, and refined only where the SYMMETRIC part of the misfit says the
form, not the lumps, is missed.

Route "box" (a closed form of genus 0 that one cube maps onto; the three
bench forms):
- frame: the mirror normals / the axis of revolution, the rest by the
  principal axes of the vertices; the symmetry group is the signed
  permutations of the frame axes the symmetries make (a mirror: 2, two:
  4, an axis: the 8 of a square);
- eight star points, the fewest an all-quad genus-0 mesh can have (sum of
  4 - valence = 8, all of valence 3). On a rounded side they are the
  support points of the eight diagonals (the Gauss map of a cube's
  corners). Where the form shows a flat along the loop axis that holds
  that face at half its size (`_plateau`: the 2 tol band of height with
  the most projected area, at least a quarter of the Gauss face; the loop
  axis is the axis of revolution when one is given), they go
  into the flat, half way from its centre to its rim: on a flat a star
  point is curvature continuous whatever the fit does, and the rim (a
  crease, a fillet) becomes a regular edge loop;
- twelve cube edges: plane sections of the mesh between the star points;
  where the plane cuts the form in pieces between the two (a car's body
  between its wheels), the path along the mesh's edges that leaves the
  plane least (`_slab_path`: the thinnest slab about the plane that joins
  them, and in it the shortest way);
- three families of edge loops (knots along each frame axis, every loop
  closed round the form). Round the loop axis each loop is the mesh's
  section between its points on the four edges along the axis: parallels
  on a form of revolution (each kept in one plane, its eight control
  points at one radius), the meridians its other two families. A loop is
  kept on every closed feature line that winds round the axis and lies on
  the line itself ("crease" ones tagged sharp the way subd.Cage holds
  creases), and on the rim of every flat; a line along a cube edge pulls
  the edge onto it;
- edges that end on the form (lines of kind "crease" that are no closed
  loop round the axis: resurface says which found lines are edges,
  featurelines.edge_kind). The faces' maps are laid at the start, since a
  section lattice has no parameter to hold a line at. A piece of a line
  that holds one parameter of a face's map (`_line_runs`) gets the next
  loop the search asks for in its span (`snap`), the loop's vertices on
  the line, and the cage edges inside the piece are creases that end at
  the last lattice vertex inside it (a dart), mirrored with the group. A
  line diagonal on the map, or closed inside one face (an arch's lip), is
  not carried: a box has no loop there. Measured on a box with four
  sharp cut edges that end on its corners (tests): 0.100 mm RMS to the
  mesh at 144 quads for 0.136 with the same lines smooth. On a generated
  truck body no map can be laid (a cube corner in a wheel arch), see
  docs/RESURFACE.md;
- when sections are no start for a fit, the faces' maps (`_charts`). A
  section between two points dives into every concavity its plane meets
  and a Coons blend of a face's edges lands inside a form that is not
  convex; the fit moves a limit point along the mesh's normal only, so a
  lattice that starts folded or bunched stays so (a sealed concept car
  skin, 435 mm, wheels in their arches: the section lattice [16, 4, 2]
  put a fan of its underside's vertices on one arch corner and the fits
  from it stood 2.8 mm RMS off the body at 192 quads). The first time a
  fit from a section lattice folds, the mesh is cut along the cube's
  twelve edges (each the mesh path nearest its curve) into the six faces
  and each is mapped onto the unit square, every vertex the mean of its
  neighbours by Floater's mean value weights: with the boundary on the
  square that map has no triangle turned over on any form (Tutte 1963,
  Floater 2003; tests: none on a plate with two domes). The standing
  lattice is fitted again from its place on the maps, and if the
  held-out half does not score that fit worse (without a symmetry: the
  fit's own estimate), every lattice from there on is read off the maps
  (`report["charts"]` says which happened and why). Same car, a uniform
  [6, 12, 4] lattice off the maps: 1.58 mm off the body outside the
  wheels at 288 quads, no fold. The bench forms never get there: their
  section lattices did not fold in the cases measured (mouse, bottle,
  remote, typical, seed 0);
- density from approximation theory, measured instead of differentiated:
  the cage is fitted (subd.fit_cage), averaged over the group, and the
  signed residual at each limit point and at its g images is split into
  its mean (form missed + lumps / sqrt(g)) and its scatter (lumps only).
  mean^2 - scatter^2 / g is an unbiased estimate of the squared form
  error with no lump amplitude or wavelength assumed (with no symmetry:
  r^2 - sigma^2, sigma given or 0). On each face it is averaged along the
  rows of the face's 9 x 9 limit grid, each way (a row averages lumps and
  keeps a miss that runs along it); a face whose worst row passes
  tolerance^2 by three standard errors of the estimate (read from the
  negative half of all rows, which only noise fills) gets a new loop
  across the way its error is peaked, at the error's centre of weight
  (the middle for the smooth h^4 error of a cubic spline, a support loop
  beside a fillet), one family a round (halving h takes the h^4 error
  down 16 times), never a span under four mesh edges or 2 `tolerance`
  (the search samples a span at 2^LEVEL_S = 4 limit points a side, and
  the mesh tells points nearer than its edges nothing). A round stands
  unless its fit folds or its estimate of the form error is above the
  round before's; with a held-out half (below) it also stands when that
  half scores it better by more than one standard error of the
  difference (the estimate reads a mesh that is not its own mirror image
  somewhere, a car's steered wheels, as lumps there, and takes the noise
  of its rows everywhere for what it is at worst). The search stops when
  no face fails, when no failing span has room or every family's loops
  folded or did not help, or when the next loops would take the cage
  past `max_quads` (`report["stopped"]` says which; `converged` False,
  `facesOver` says how many faces are still over). A form with crisp
  steps (a real bottle's sleeve and raised panels) is never met by a
  smooth cage at any count the search could lay: that stop is the honest
  one there. Then every loop the search laid is tried
  without (from the standing fit's control points) and dropped if no face
  fails: the early rounds split on fits far from the form. The search's
  fits are at level 2 with four samples a limit point; the cage handed
  over is fitted once more at subd.LEVEL and its numbers are from that
  fit;
- which of the cages the search fitted is kept: mirror cross-validation
  (with a symmetry; without, the search's last as before). The rows above
  estimate the form error from the fit's own residual, which a denser
  cage lowers by following the lumps (the optimism of a training error:
  mouse typical, six seeds, the search's choice read 0.16 to 0.23 mm to
  truth and the denser the worse). The symmetry gives a held-out
  measurement instead: the two sides of a mirror plane (of the group's
  planes the one the mesh crosses least: a lump across the plane is in
  both halves, and every further plane between them would add its own)
  are two halves of the mesh with independent lumps. Every cage the search
  visits is fitted to each half completed by its own image (one
  least-squares step of subd.fit_cage's own rows from the fit to both
  halves, with that half's closest-point pairs: 0.1 to 0.2 s a cage where
  two more fits were 0.8 s, and the same choices), and scored at
  20 000 fixed samples of the mesh against the half that was held out
  (signed distance off the fine limit surface, level 3 or 4: the limit points
  of a sparse cage sit on its own loops and read an edge it rounds off as
  met). For a linear fit S the score's expectation is
  |(I - S) f|^2 + V_half + sigma^2: the squared distance to the truth
  plus the held-out lumps, nothing assumed of their size or wavelength.
  The half fit has twice the variance of the fit to both halves
  (V_half = 2 V), which alone would favour a cage sparser than the whole
  data can carry; the two half fits differ by noise only,
  E |S y_A - S y_B|^2 = 4 V, so a quarter of their squared distance is
  taken off and the score estimates bias^2 + V + sigma^2 of the fit kept
  (measured, exact for a linear fit; the closest-point fit is linear to
  first order). Kept: the cage of least score, or the sparsest whose
  score is above it by no more than one standard error of the difference
  (the one-standard-error rule: the smallest model the held-out half
  cannot tell from the best; the difference is taken sample by sample,
  where the held-out lumps both scores carry cancel, its error from the
  scatter between the best cage's faces taken with their images, a face
  being wider than a lump). The cage's control points are the mean of
  the two half fits (the fit to both, one step further on).
  Checked against the truth (mouse typical pitch 1.0, seeds 0-5, every
  cage the search visited, the truth distance of each read on a level 4
  limit mesh; measured with the halves fitted in full and scored at the
  limit points): rank correlation of score and truth 0.99 0.99 1.00 0.57
  0.67 0.94 (the two low ones: six cages within 0.02 mm of each other);
  the least score was the cage nearest the truth in five seeds of six.
  Two folds are used whatever the group. The cells of two mirrors or of
  an axis are more folds in name only: taken alternately (measured: the
  bottle's eight sectors, four and four) the halves share the lumps
  across every plane, the score reads a cage that follows them as
  confirmed, and denser cages farther from the truth were kept (bottle
  seeds 1 and 2: 208 and 176 quads, 0.138 and 0.156 mm for 0.124 and
  0.149);
- the form is the largest shell; smaller ones (a generator's floating
  debris) are named in `report["dropped"]`, and the route is left if one
  is larger than a face of the cage.
Route "quad_cage" (anything else, said in `cage.report["fallback"]`, or
asked for: `route="quad_cage"`, which resurface asks for when the box
cage stopped short of the form and its result lost the source's shape):
subd.quad_cage at the face count the h^4 law gives from measured fits
(error ~ faces^-2; a face's RMS to its max by the profile u^2 (1 - u)^2),
star points cancelled by subdcoarse.simplify. Not symmetric, no lines.

What the cage declares (attributes on the returned subd.Cage):
- `cage.mirror`: (n,) int, for each vertex the index of its image in the
  FIRST plane of `cage.mirrors` (itself on the plane); None without;
- `cage.mirrors`: [{"point", "normal", "index"}], every plane the cage is
  exactly symmetric about, the caller's planes first in the caller's
  order (a form of revolution: the two planes through the axis the cage
  is laid on and the two diagonal ones);
- `cage.report`: route, quads, stars, knots, sigma (the per-side lump RMS
  the group scatter reads), formError (estimated RMS form error, mm),
  worstFace, facesOver, converged, unaligned (indices of lines no loop
  runs along), creaseEdges, flats, loopAxis, frame, origin, group,
  dropped, fits, tolerance, seconds, fallback (why the box route was
  left), cv (the kept cage's cross-validation score, mm^2), cvError,
  cvRaw (before the variance correction), halfVar, cvSeconds, visited
  ([{quads, n, formError, facesOver, folds, cv, cvError, cvOver,
  cvOverError, chosen}], every cage the search fitted), stopped (why the
  search ended), charts (if the faces' maps were laid: why, and whether
  they were kept).

Real forms, measured 2026-12-12 (4 cores shared with two other runs, so
the seconds read high; deviation = RMS distance both ways between the
level 4 limit surface and the mesh):
- sealed concept car skin (CarConcept at 1:10, 435 mm, 352k faces, one
  mirror, 110 found lines, tolerance 0.28): before, no box layout ("two
  star points are not on one section curve"), quad route 491 faces, 1.73
  mm RMS, 366 s end to end. Now: box route, maps taken at the fold of
  [8, 8, 2], 152 quads, 8 star points, 23.5 s alone (46 s beside another
  run); through resurface 30 STEP faces, valid, 2.39 mm RMS to the input,
  wiggle on 6 faces, fair fit 6.8 s. The 0.5 mm asked of it is not
  reached and cannot be by this cage: the skin is not its own mirror
  image (front wheels steered: mirrored onto itself it misses by 2.74 mm
  RMS, 6.3 in the wheel boxes, 1.34 outside), so no symmetric surface is
  nearer than half of that, 1.37 mm; the cage is at 5.4 mm RMS in the
  wheel boxes (15 % of the skin) and 1.85 outside. A uniform lattice off
  the maps, fitted with no symmetry: 448 quads 1.45 mm (3.2 in the wheel
  boxes, 0.88 outside); symmetric: 448 quads 2.70 (0.99 where the skin is
  symmetric and no wheel), 760 quads 2.28 (0.67). Wheels standing in
  arches are walls and grooves no loop of a box lattice ends at: every
  loop laid for one wheel runs the length of the car. A layout that held
  them would cut the skin round each arch and each tyre (closed crease
  loops, a disc face per wheel, star points on the arch); not built.
- real water bottle (260 mm, 371k faces, crisp sleeve step and raised
  panels, one mirror found, tolerance 0.1, no lines): before, the search
  shut every family at 96 quads (held-out score 7.4 mm^2); now the maps
  at the fold of [8, 4, 2], stopped at "400 quads", 352 quads kept, 1.85
  mm^2 held out, 376 faces still over, 30 s. Not met: tolerance, and the
  cage stage's 20 s. Seen and not changed: the folds the search counts
  are the plain fit's; the group average it keeps had none at [8, 4, 2].
- bench, resurface, typical, seed 0, pitch 0.5, quads / to truth mm,
  before -> after (the maps never laid; the difference is the held-out
  half accepting a round): mouse 40 / 0.130 -> 40 / 0.144 (same knots,
  another warm start), bottle 192 / 0.142 -> 168 / 0.139, remote 168 /
  0.162 -> 128 / 0.169.

Checked against benchmarks.generated (tests/test_sparsecage.py at pitch
1.0). Measured 2026-12-12 at pitch 0.5 (150-370k faces), tolerance = the
level's lump RMS, true symmetry given, no lines, 2 of 4 cores, the
machine shared; to_truth is generated.to_truth's RMS (both ways, truth
marched at 0.5 mm) of the returned cage's limit surface, a plain
subd.fit_cage averaged over the group; "raw" the input mesh's own.
quads / star points / to_truth (raw) mm / seconds, seeds 0 and 1:

  mouse  mild     56/8 0.151 (0.142)  6.9 s    40/8 0.121 (0.142)  6.7 s
  mouse  typical  40/8 0.234 (0.377)  6.0 s    48/8 0.188 (0.376)  7.2 s
  mouse  rough    fallback 103/8 0.558 (0.871) 18.6 s; fallback 111/10 0.476 (0.861) 13.3 s
  bottle mild    112/8 0.052 (0.154) 18.1 s   104/8 0.066 (0.150) 18.3 s
  bottle typical  96/8 0.097 (0.400) 16.3 s   fallback 303/12 0.302 (0.395) 20.7 s
  bottle rough    56/8 0.330 (0.828) 16.1 s   fallback 326/18 0.594 (0.838) 24.8 s
  remote mild    fallback 776/12 0.159 (0.147) 12.8 s; 168/8 0.062 (0.143) 12.7 s
  remote typical 112/8 0.165 (0.390)  7.5 s   112/8 0.194 (0.375)  7.8 s
  remote rough   fallback 134/8 0.630 (0.872) 18.1 s; fallback 196/10 0.672 (0.845) 19.3 s

Every cage is a closed manifold all-quad mesh. The seven fallbacks: four
bench meshes are not genus 0 (Euler number 0, 3 or 5: a lump's handle or
a pinched vertex of the marching), two have star points a plane section
does not join (rough lumps break the section), which is intake's and this
module's open work. At pitch 1.0 (36-91k faces) the box route took 3-12
s and 16 of 18 cases (measured one revision before this table). Not met: the mouse at mild is no nearer the truth
than the mesh (its 2 mm base radius wants spans the four-edge floor does
not allow); the bottle and every fallback are over the 10-15 s budget
(the closest-point grid of a 300k mesh is 2.5 s, the plane sections 3 s,
Instant Meshes 0.8 s a round). Tried and left out: quadric decimation of
the search mesh (fast_simplification left the bench meshes non-manifold),
choosing the family to split by error per quad added (the remote grew
slivers and the fit folded).

Assumed: after a fold the layout that cannot fold is the one to go on
with unless the held-out half says worse; the cube's edges as mesh paths
do not cross (else the maps are not laid and the sections stand); QUADS
is what the stages after were seen to carry. One cube is enough (no handles, the diagonals see the form); a
line is "along" a cube edge when it is nearer to it than to the middle of
the faces beside it; the star points sit half way into a flat; a 5 x 5
limit grid a face splits form error from lumps (the estimate's own noise
sets the test); shells smaller than a face of the cage are debris; the lumps of the two
halves are independent (what symmetry.py reads sigma from; a lump across
the plane is in both, and is counted as form).
"""
import itertools
import time

import numpy as np

from . import subd

__all__ = ["sparse_cage", "shortest_span"]

CURVE = 129            # samples kept on each cube edge curve (a table, not a tolerance)
POOL = 60_000          # samples of the mesh the fits draw from (subd.surface_mesh's count)
LEVEL_CV = 4           # highest subdivision level the cross-validation scores at (16 x 16 limit points a face)
FINE = 8_000           # fine limit points at least on the surface a cage is scored on
SCORE = 20_000         # samples of the mesh every cage is scored at (the standard error of the score is set by the lumps' count, not by this)
LEVEL_S = 2            # subdivision level of the search's fits (5 x 5 limit points a face; the last fit is at subd.LEVEL)
CELL = np.array([1.0, 0.6180339887, 0.3819660113])   # a point on no mirror plane of the frame: its images name the group's cells
_charts_on = False    # experiments: the faces' maps from the first lattice on
_keep = False         # experiments: the score fields stay in report["visited"]
_probe = None          # experiments: called with (H, C) of every cage the search fits, its value kept in report["visited"]
QUADS = 400            # most quads the search lays unless asked (`max_quads`): what the stages after it were seen to carry near the
#                        pipeline's minute (2026-12-12: fair fit and patches 4 s at 40-100 quads, 215 s at 491 on the quad route)
DRAWS = 4            # seeded lays of the quad_cage route's growing step, the closest kept (one worker each): see _quad_route
QUADS_DENSE = 2000     # most quads the quad_cage route splits to: at 5887 on a sealed car body the fit took 40 s and the patches 32 s
PROFILE = np.sqrt(630.0) / 16.0     # max / RMS of u^2 (1 - u)^2: the cubic spline error profile


class _NoLayout(Exception):
    """The box route does not apply to this mesh (reason in the message)."""


def _get(o, k, default=None):
    return o.get(k, default) if isinstance(o, dict) else getattr(o, k, default)


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-300)


# ------------------------------------------------------------------ frame and group

def _frame(mesh, symmetry):
    """Frame axes (rows of A), origin, and the generators of the symmetry
    group as signed permutations of the frame axes: [(perm, signs)] with
    x'[perm[a]] = signs[a] x[a]."""
    V = np.asarray(mesh.vertices, float)
    syms = list(symmetry or [])
    axes = [s for s in syms if _get(s, "kind") == "axis"]
    mirrors = [s for s in syms if _get(s, "kind") == "mirror"]
    c = V.mean(0)
    cov = np.cov((V - c).T)
    gens = []
    flip = lambda a: ((0, 1, 2), tuple(-1 if k == a else 1 for k in range(3)))      # noqa: E731
    if axes:
        e2 = _unit(_get(axes[0], "normal"))
        o = np.asarray(_get(axes[0], "point"), float)
        e0 = None
        for m in mirrors:
            n = _unit(_get(m, "normal"))
            if abs(n @ e2) < 0.02:
                e0 = _unit(n - (n @ e2) * e2)
                break
        if e0 is None:
            w, U = np.linalg.eigh(cov)
            k = int(np.argmin(np.abs(U.T @ e2)))
            e0 = _unit(U[:, k] - (U[:, k] @ e2) * e2)
        A = np.stack([e0, np.cross(e2, e0), e2])
        gens = [flip(0), flip(1), ((1, 0, 2), (1, 1, 1))]
        if any(abs(_unit(_get(m, "normal")) @ e2) > 0.9998 for m in mirrors):
            gens.append(flip(2))
        o = o + ((0.5 * (V.min(0) + V.max(0)) - o) @ e2) * e2 if not gens[-1][1][2] < 0 else o
        return A, o, gens
    E, planes = [], []
    for m in mirrors:
        n = _unit(_get(m, "normal"))
        if all(abs(n @ e) < 0.02 for e in E) and len(E) < 3:
            for e in E:
                n = _unit(n - (n @ e) * e)
            E.append(n)
            planes.append(np.asarray(_get(m, "point"), float))
    k = len(E)
    if k < 3:
        # the rest: principal axes of the vertices in the complement
        Pm = np.eye(3) - sum(np.outer(e, e) for e in E) if E else np.eye(3)
        w, U = np.linalg.eigh(Pm @ cov @ Pm)
        for j in np.argsort(-w)[:3 - k]:
            n = U[:, j]
            for e in E:
                n = n - (n @ e) * e
            E.append(_unit(n))
    A = np.stack(E)
    if np.linalg.det(A) < 0:
        A[2] = -A[2]
    F = V @ A.T
    o = 0.5 * (F.min(0) + F.max(0))
    for a in range(k):
        o[a] = planes[a] @ A[a]
    return A, o @ A, [flip(a) for a in range(k)]


def _closure(gens):
    """All elements of the group the generators make."""
    def mul(g, h):          # g after h
        (pg, sg), (ph, sh) = g, h
        return tuple(pg[ph[a]] for a in range(3)), tuple(sh[a] * sg[ph[a]] for a in range(3))
    G = {((0, 1, 2), (1, 1, 1))}
    grew = True
    while grew:
        grew = False
        for g in list(G):
            for h in gens:
                x = mul(h, g)
                if x not in G:
                    G.add(x)
                    grew = True
    return sorted(G)


def _matrix(g):
    perm, sg = g
    M = np.zeros((3, 3))
    for a in range(3):
        M[perm[a], a] = sg[a]
    return M


def _corner_image(g, s):
    perm, sg = g
    out = [0, 0, 0]
    for a in range(3):
        out[perm[a]] = sg[a] * s[a]
    return tuple(out)


def _edge_image(g, e):
    """Image of cube edge e = (axis a, sign on a+1, sign on a+2) and
    whether it runs the other way."""
    perm, sg = g
    a, sb, sc = e
    s = [0, 0, 0]
    s[(a + 1) % 3], s[(a + 2) % 3] = sb, sc
    t = _corner_image(g, s)
    a2 = perm[a]
    return (a2, t[(a2 + 1) % 3], t[(a2 + 2) % 3]), sg[a] < 0


# ------------------------------------------------------------------ corners and edges on the mesh

def _resample(P, n=CURVE):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if d[-1] <= 0:
        return np.repeat(P[:1], n, axis=0)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, column) for column in P.T], 1)


def _section_path(mesh, c0, c1, d_mid, n=CURVE):
    """The mesh's section by the plane through c0, c1 and direction d_mid,
    from c0 to c1 the short way."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    m = np.cross(c1 - c0, d_mid)
    if np.linalg.norm(m) < 1e-9 * max(np.linalg.norm(c1 - c0), 1e-300):
        raise _NoLayout("two star points in line with their edge's direction")
    seg = trimesh.intersections.mesh_plane(mesh, _unit(m), 0.5 * (c0 + c1))
    if len(seg) < 2:
        raise _NoLayout("empty section between two star points")
    P = seg.reshape(-1, 3)
    scale = float(np.linalg.norm(mesh.extents))
    # the two faces at a mesh edge give the same point but for rounding: points merged on a lattice of scale / 2^20
    key = np.round((P - P.min(0)) / np.maximum(np.ptp(P, axis=0).max(), 1e-300) * (2 ** 20 - 1)).astype(np.int64)
    _, first, inv = np.unique((key[:, 0] << 40) | (key[:, 1] << 20) | key[:, 2], return_index=True, return_inverse=True)
    inv = inv.ravel()
    N = P[first]
    a, b = inv[0::2], inv[1::2]
    w = np.linalg.norm(N[a] - N[b], axis=1) + 1e-12 * scale
    n_out, n = n, len(N)
    Gm = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
    tree = cKDTree(N)
    i0, i1 = int(tree.query(c0)[1]), int(tree.query(c1)[1])
    dist, pred = dijkstra(Gm, indices=i0, return_predecessors=True)
    if not np.isfinite(dist[i1]):
        # the plane cuts the form in pieces there (a wheel arch, a waist under the plane): the path on the
        # surface that leaves the plane least
        V = np.asarray(mesh.vertices, float)
        E, _, tree = _graph(mesh)
        h = np.abs((V - 0.5 * (c0 + c1)) @ _unit(m))
        Pp = V[_slab_path(mesh, int(tree.query(c0)[1]), int(tree.query(c1)[1]), h)]
        return _resample(np.concatenate([c0[None], Pp, c1[None]]), n_out)
    path = [i1]
    while path[-1] != i0:
        path.append(int(pred[path[-1]]))
    Pp = N[path[::-1]]
    return _resample(np.concatenate([c0[None], Pp, c1[None]]), n_out)


def _graph(mesh):
    """The mesh's edges, their lengths and a tree of its vertices (kept on the mesh)."""
    from scipy.spatial import cKDTree

    g = getattr(mesh, "_loadpath_graph", None)
    if g is None:
        V = np.asarray(mesh.vertices, float)
        E = np.asarray(mesh.edges_unique)
        g = mesh._loadpath_graph = (E, np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1), cKDTree(V))
    return g


def _slab_path(mesh, i0, i1, h, closed=None):
    """Vertex indices of the path along the mesh's edges from vertex i0 to
    i1 that stays where `h` (one value a vertex: its distance from a plane
    or from a guide curve) is least: in the thinnest slab h <= w that joins
    the two (the minimax path, w found by bisection to half a mesh edge:
    the mesh resolves no less), and in that slab the shortest. `closed`:
    vertices the path may not pass (another path's)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    E, L, _ = _graph(mesh)
    nv = len(mesh.vertices)
    he = np.maximum(h[E[:, 0]], h[E[:, 1]])
    if closed is not None:
        he = np.where(closed[E[:, 0]] | closed[E[:, 1]], np.inf, he)
    step = float(np.median(L))

    def graph(w):
        k = he <= w
        return coo_matrix((np.r_[L[k], L[k]], (np.r_[E[k, 0], E[k, 1]], np.r_[E[k, 1], E[k, 0]])), (nv, nv)).tocsr()

    def joined(w):
        lab = connected_components(graph(w), directed=False)[1]
        return lab[i0] == lab[i1]
    top = float(he[np.isfinite(he)].max())
    lo = hi = max(float(h[i0]), float(h[i1]), step)
    while not joined(hi):
        if hi > top:
            raise _NoLayout("two star points are not joined on the mesh")
        lo, hi = hi, 2.0 * hi
    while hi - lo > 0.5 * step:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if joined(mid) else (mid, hi)
    _, pred = dijkstra(graph(hi), indices=i0, return_predecessors=True)
    path = [i1]
    while path[-1] != i0:
        path.append(int(pred[path[-1]]))
    return np.asarray(path[::-1], np.int64)


def _charts(mesh, lay):
    """The mesh cut along the cube's twelve edges into its six faces, each
    mapped onto the unit square: {(axis, side): (uv, xyz)} and the edges as
    {edge: (t, xyz)}. An edge is the path along mesh edges nearest its
    curve (`_slab_path`, no two sharing a vertex but the star points);
    the edge's parameter runs along the path as it does along the curve.
    Inside a face every vertex is the mean of its neighbours by Floater's
    mean value weights (positive on any triangulation): with the boundary
    on a convex polygon that map has no fold whatever the form does
    (Tutte 1963; Floater 2003), where a plane section between two points
    on a wheel and beyond it is in pieces and a Coons blend of the edges
    lands inside the form. Raises _NoLayout when the paths do not cut the
    mesh into six discs."""
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree

    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces, np.int64)
    E, L, tree = _graph(mesh)
    step = float(np.median(L))
    corners, curves = lay["corners"], lay["curves"]
    cv = {s: int(tree.query(p)[1]) for s, p in corners.items()}
    if len(set(cv.values())) < 8:
        raise _NoLayout("two star points at one vertex of the mesh")
    closed = np.zeros(len(V), bool)
    closed[list(cv.values())] = True
    paths = {}
    for e, C in curves.items():
        k, sb, sc = e
        s = [0, 0, 0]
        s[(k + 1) % 3], s[(k + 2) % 3] = sb, sc
        lo, hi = list(s), list(s)
        lo[k], hi[k] = -1, 1
        i0, i1 = cv[tuple(lo)], cv[tuple(hi)]
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        m = max(2, int(np.ceil(arc[-1] / (0.5 * step))) + 1)
        x = np.linspace(0, arc[-1], m)
        guide = np.stack([np.interp(x, arc, C[:, j]) for j in range(3)], 1)
        closed[[i0, i1]] = False
        path = _slab_path(mesh, i0, i1, cKDTree(guide).query(V)[0], closed)
        closed[path] = True
        pa = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(V[path], axis=0), axis=1))]
        t = np.interp(pa / pa[-1], arc / arc[-1], np.linspace(0, 1, len(C)))
        paths[e] = (path, t)
    # the faces of the mesh either side of the paths
    key = lambda a, b: np.minimum(a, b) * len(V) + np.maximum(a, b)      # noqa: E731
    cut = np.concatenate([key(p[:-1], p[1:]) for p, _ in paths.values()])
    adj = np.asarray(mesh.face_adjacency)
    ae = np.asarray(mesh.face_adjacency_edges)
    keep = ~np.isin(key(ae[:, 0], ae[:, 1]), cut)
    nf = len(F)
    ncomp, lab = connected_components(coo_matrix((np.ones(keep.sum()), (adj[keep, 0], adj[keep, 1])), (nf, nf)),
                                      directed=False)
    if ncomp != 6:
        raise _NoLayout(f"the cube's edges cut the mesh into {ncomp} pieces, not six")
    names = list(paths)
    onpath = -np.ones(len(V), np.int64)
    for k, e in enumerate(names):
        onpath[paths[e][0][1:-1]] = k
    out = {}
    order = np.argsort(lab, kind="stable")
    cuts = np.searchsorted(lab[order], np.arange(7))
    for comp in range(6):
        Fc = F[order[cuts[comp]:cuts[comp + 1]]]
        vs = np.unique(Fc)
        es = {names[k] for k in np.unique(onpath[vs]) if k >= 0}
        face = [(a, sd) for a in range(3) for sd in (-1, 1)
                if es == {((a + 1) % 3, -1, sd), ((a + 1) % 3, 1, sd), ((a + 2) % 3, sd, -1), ((a + 2) % 3, sd, 1)}]
        if len(face) != 1 or face[0] in out:
            raise _NoLayout("a piece of the mesh between the cube's edges is not a face of the cube")
        a, sd = face[0]
        b, c = (a + 1) % 3, (a + 2) % 3
        loc = -np.ones(len(V), np.int64)
        loc[vs] = np.arange(len(vs))
        uv = np.full((len(vs), 2), np.nan)
        for e, col, val in (((b, -1, sd), 1, 0.0), ((b, 1, sd), 1, 1.0), ((c, sd, -1), 0, 0.0), ((c, sd, 1), 0, 1.0)):
            p, t = paths[e]
            uv[loc[p], col] = val
            uv[loc[p], 1 - col] = t
        fixed = ~np.isnan(uv[:, 0])
        Fl = loc[Fc]
        if len(vs) - (len(np.unique(np.sort(np.concatenate([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]]), axis=1), axis=0))) + len(Fl) != 1:
            raise _NoLayout("a face of the cube is not a disc on the mesh")
        # mean value weights: w_ij = (tan(a/2) + tan(b/2)) / |ij|, the angles at i either side of the edge
        X = V[vs]
        I, J, W = [], [], []
        for r in range(3):
            i, j, k = Fl[:, r], Fl[:, (r + 1) % 3], Fl[:, (r + 2) % 3]
            e1, e2 = X[j] - X[i], X[k] - X[i]
            l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
            th = np.linalg.norm(np.cross(e1, e2), axis=1) / np.maximum(l1 * l2 + np.einsum("ij,ij->i", e1, e2), 1e-300 + 1e-12 * l1 * l2)
            I += [i, i]
            J += [j, k]
            W += [th / np.maximum(l1, 1e-300), th / np.maximum(l2, 1e-300)]
        Wm = csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (len(vs), len(vs)))
        Lm = (Wm - csr_matrix((np.asarray(Wm.sum(1)).ravel(), (np.arange(len(vs)), np.arange(len(vs)))), Wm.shape)).tocsr()
        free = np.flatnonzero(~fixed)
        if len(free):
            lu = splu(Lm[free][:, free].tocsc())
            rhs = -(Lm[free][:, np.flatnonzero(fixed)] @ uv[fixed])
            uv[free] = np.stack([lu.solve(rhs[:, 0]), lu.solve(rhs[:, 1])], 1)
        out[(a, sd)] = (uv, X, Fl)
    return out, {e: (t, V[p]) for e, (p, t) in paths.items()}


def _support(V, d, tol):
    """The support point of direction d, to within `tol`: the centroid of
    the vertices within `tol` of the support plane."""
    h = V @ d
    return V[h >= h.max() - tol].mean(0)


def _line_points(lines, A, o, step):
    """Feature lines in frame coordinates, densified to `step`: [(points, kind, radius)]."""
    out = []
    for ln in lines or []:
        P = (np.asarray(_get(ln, "points"), float).reshape(-1, 3) - o) @ A.T
        if len(P) < 2:
            continue
        if _get(ln, "closed", False):
            P = np.concatenate([P, P[:1]])
        d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        t = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1))
        out.append((np.stack([np.interp(t, d, P[:, k]) for k in range(3)], 1), _get(ln, "kind", "ridge"),
                    float(_get(ln, "radius", 0.0) or 0.0)))
    return out


def _line_runs(faces, lines, lengths, min_len):
    """The pieces of feature lines a box lattice can carry inside a face,
    read on the faces' maps (`_charts`): [{face (axis, side), fam (the
    family whose loop runs along the piece), t (that loop's knot), other
    (the family the piece runs across), lo, hi (its range of the other
    family's parameter), y, pts (its points, by that parameter), crease,
    line (index), length (mm)}]. A loop of a box lattice is one parameter
    held on a face, so a piece is carried where the line holds one: of the
    run of a line on a face, the longest stretch that stays in a band of
    one shortest span (2 `min_len`: no second loop fits in it), taken when
    it is at least half the run (the rule for a line along a cube edge)
    and a shortest span long. A line that runs diagonally over a face's
    map, or round a closed curve inside one face (an arch's lip), has no
    such stretch: a loop there would be a staircase."""
    from scipy.spatial import cKDTree

    keys = list(faces)
    trees = [cKDTree(faces[k][1]) for k in keys]
    out = []
    for li, (P, kind, _) in enumerate(lines):
        near = [t.query(P) for t in trees]
        f = np.argmin(np.stack([d for d, _ in near]), axis=0)
        for run in np.split(np.arange(len(P)), np.flatnonzero(np.diff(f)) + 1):
            if len(run) < 3:
                continue
            a, sd = keys[int(f[run[0]])]
            uv = faces[(a, sd)][0][near[int(f[run[0]])][1][run]]
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[run], axis=0), axis=1))]
            fams = ((a + 1) % 3, (a + 2) % 3)
            best = None
            for col in (0, 1):
                x, band = uv[:, col], 2.0 * min_len / lengths[fams[col]]
                i = 0
                for j in range(len(run)):
                    while x[i:j + 1].max() - x[i:j + 1].min() > band:
                        i += 1
                    if best is None or arc[j] - arc[i] > best[0]:
                        best = (float(arc[j] - arc[i]), col, i, j)
            ln, col, i, j = best
            if ln < 2.0 * min_len or ln < 0.5 * arc[-1]:
                continue
            x, y = uv[i:j + 1, col], uv[i:j + 1, 1 - col]
            o = np.argsort(y, kind="stable")
            out.append(dict(face=(a, sd), fam=fams[col], other=fams[1 - col], t=float(0.5 * (x.min() + x.max())),
                            lo=float(y.min()), hi=float(y.max()), y=y[o], pts=P[run[i:j + 1]][o],
                            crease=kind == "crease", line=li, length=ln))
    return out


def _plateau(mesh, a, side, tol):
    """The flat the form shows along frame axis a (side +1 / -1): the
    2 tol band of height holding the most projected area. Returns (its
    share of the silhouette, its projected area, face mask, level)."""
    fn = np.asarray(mesh.face_normals, float)[:, a] * side
    w = np.asarray(mesh.area_faces, float) * np.maximum(fn, 0.0)
    h = np.asarray(mesh.triangles_center, float)[:, a] * side
    o = np.argsort(h)
    hs, cw = h[o], np.r_[0.0, np.cumsum(w[o])]
    j = np.searchsorted(hs, hs + 2.0 * tol, side="right")
    got = cw[j] - cw[np.arange(len(hs))]
    k = int(np.argmax(got))
    mask = (h >= hs[k]) & (h <= hs[k] + 2.0 * tol) & (fn > 0)
    return float(got[k] / max(w.sum(), 1e-300)), float(got[k]), mask, float(hs[k] + tol) * side


def _layout(mesh, G, tol, lines, min_len, axis=None, sigma=None):
    """The cube laid on the mesh (frame coordinates), symmetric under the
    group: the loop axis a, the eight corners, the twelve edge curves
    (uniform in the loop parameter), the knots every lattice must keep
    (loops on feature lines and on the rims of flats) and which of them
    are creases, which cube edges are creases, which lines no loop runs
    along, which sides are flats."""
    from scipy.spatial import cKDTree

    V = np.asarray(mesh.vertices, float)
    edge = subd._edge_for(mesh)
    signs = list(itertools.product((-1, 1), repeat=3))
    # the loop axis: the axis of revolution, else the one whose two ends show the most flat. A flat that
    # holds the face the Gauss map lays there at half its size (a quarter
    # of its area) takes the star points off its rim, where the form turns
    # hardest, into the flat, where any star point is curvature continuous
    plat = {(a, sd): _plateau(mesh, a, sd, tol) for a in range(3) for sd in (-1, 1)}
    a = max(range(3), key=lambda k: plat[(k, -1)][1] + plat[(k, 1)][1]) if axis is None else axis
    b, c = (a + 1) % 3, (a + 2) % 3
    X = np.asarray(mesh.triangles_center, float)
    gauss = {s: _support(V, _unit(s), tol) for s in signs}
    cap = {}
    for sd in (-1, 1):
        # the face the Gauss map would lay there, as a quadrilateral
        q = [gauss[tuple(np.roll([sd, sb, sc], a))] for sb, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        quad = 0.5 * abs(float(np.cross(q[2] - q[0], q[3] - q[1])[a]))
        cap[sd] = plat[(a, sd)][1] >= 0.25 * quad
    corners, out = {}, {}
    for s in signs:
        if cap[s[a]]:
            _, _, mask, _ = plat[(a, s[a])]
            P = X[mask]
            w = np.asarray(mesh.area_faces, float)[mask]
            cen = (P * w[:, None]).sum(0) / w.sum()
            d = np.zeros(3)
            d[b], d[c] = s[b], s[c]
            out[s] = _support(P, _unit(d), tol) - cen
            p = cen + 0.5 * out[s]
        else:
            p = gauss[s]
        corners[s] = subd._closest(mesh, p[None], edge)[0][0]
    # the eight are one set under the group. Where the images of the support points do not agree (a
    # form with pockets: a support point is the extreme of a height with a flat top, and a millimetre
    # of asymmetry moves it across a pocket), their average is not on the form, and edge curves cut
    # between corners that are not each other's images average to curves off the form (a generated
    # truck body: the corners' average 15 mm off its skin, the cube's edges 4 to 17 mm off, a cage of
    # 64 quads 4.3 mm RMS from the form; seated: edges 0.5 to 1.7 mm off, 160 quads at 2.5). Lumps
    # move the support points too (the bench: averages up to 3.0 mm off at 0.76 mm of lumps), so the
    # test is the shape gate's: an average further off than a result may be, (20/3) tau, is no corner
    # of this form (bench: 3.8 tau at most, twelve meshes; the truck: over 100). Then the corners are
    # the averages set back on the form, before the curves are cut
    from .resurface import shape_limit
    avg = {s: np.mean([_matrix(g).T @ corners[_corner_image(g, s)] for g in G], axis=0) for s in signs}
    seat = {s: subd._closest(mesh, avg[s][None], edge)[0][0] for s in signs}
    seated = len(G) > 1 and max(float(np.linalg.norm(avg[s] - seat[s])) for s in signs) > shape_limit() * float(np.hypot(sigma or 0.0, tol))
    if seated:
        corners = seat
    edges = [(k, sb, sc) for k in range(3) for sb in (-1, 1) for sc in (-1, 1)]

    def ends(e):
        k, sb, sc = e
        s = [0, 0, 0]
        s[(k + 1) % 3], s[(k + 2) % 3] = sb, sc
        lo, hi = list(s), list(s)
        lo[k], hi[k] = -1, 1
        return tuple(lo), tuple(hi), _unit(s)

    for s in signs:
        if s not in out:
            out[s] = corners[s] - np.mean([corners[t] for t in signs if t[a] == s[a]], axis=0)
    dense = 4 * (CURVE - 1) + 1
    curves = {}
    for e in edges:
        lo, hi, d = ends(e)
        if e[0] == a:
            # over the rim where the flat's own diagonal meets it
            d = out[lo] + out[hi]
            d[a] = 0.0
        curves[e] = _section_path(mesh, corners[lo], corners[hi], d, dense)

    def reach(e):
        k, sb, sc = e
        return 0.25 * min(float(np.linalg.norm(curves[e] - curves[(k, -sb, sc)], axis=1).mean()),
                          float(np.linalg.norm(curves[e] - curves[(k, sb, -sc)], axis=1).mean()))
    sharp = {e: False for e in edges}
    used = [False] * len(lines)
    trees = [cKDTree(P) for P, _, _ in lines]
    # loops round the axis: where the four edges along a cross a line, or
    # leave a flat (its rim), every lattice keeps a knot, at the same
    # parameter on all four
    ae = [e for e in edges if e[0] == a]
    arc = {e: np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curves[e], axis=0), axis=1))] for e in ae}
    marks = {}                                   # id -> {edge: arc fraction}
    for e in ae:
        C, L = curves[e], arc[e][-1]
        for sd in (-1, 1):
            if cap[sd]:
                lvl = plat[(a, sd)][3]
                on = np.flatnonzero(np.abs(C[:, a] - lvl) <= tol)
                half = on[on < len(C) // 2] if sd < 0 else on[on >= len(C) // 2]
                if not len(half):
                    continue
                i = int(half.max() if sd < 0 else half.min())
                marks.setdefault(("rim", sd), {})[e] = arc[e][i] / L
        for li, (P, kind, rad) in enumerate(lines):
            # a closed line that winds once round the axis crosses every
            # edge along it: at its nearest approach
            th = np.unwrap(np.arctan2(P[:, c], P[:, b]))
            if abs(abs(th[-1] - th[0]) - 2 * np.pi) > 1.0 or np.linalg.norm(P[-1] - P[0]) > 2.0 * min_len:
                continue
            d, _ = trees[li].query(C)
            i = int(np.argmin(d))
            if 0 < i < len(C) - 1:
                marks.setdefault(("line", li), {})[e] = arc[e][i] / L
    Lmean = float(np.mean([arc[e][-1] for e in ae]))
    marks = {k: v for k, v in marks.items() if len(v) == 4}
    mean = {k: float(np.mean(list(v.values()))) for k, v in marks.items()}
    keep = []
    for k in sorted(marks, key=lambda k: (k[0] != "line", mean[k])):      # lines first: a rim beside one is that line
        if all(abs(mean[k] - mean[j]) * Lmean >= max(min_len, lines[j[1]][2] if j[0] == "line" else 0.0) for j in keep) \
                and min_len <= mean[k] * Lmean <= Lmean - min_len:
            keep.append(k)
    keep.sort(key=lambda k: mean[k])
    T = [mean[k] for k in keep]
    crease_T = [k[0] == "line" and lines[k[1]][1] == "crease" for k in keep]
    for k in keep:
        if k[0] == "line":
            used[k[1]] = True
    for e in ae:
        # the parameter: piecewise linear in arc length, the marks at their shared values
        xs = np.r_[0.0, T, 1.0]
        ys = np.r_[0.0, [marks[k][e] for k in keep], 1.0] * arc[e][-1]
        t = np.interp(np.linspace(0, 1, CURVE), xs, ys)
        curves[e] = np.stack([np.interp(t, arc[e], curves[e][:, j]) for j in range(3)], 1)
    for e in edges:
        if e[0] != a:
            curves[e] = _resample(curves[e])
    # a cube edge with a line along it (nearer than the middle of the faces beside it) lies on the line
    if lines:
        R = {e: reach(e) for e in edges}
        hits = {}
        for e in edges:
            best = None
            for li, (P, kind, rad) in enumerate(lines):
                d, j = trees[li].query(curves[e])
                near = d < R[e]
                if near.mean() >= 0.5 and (best is None or d[near].mean() < best[0]):
                    best = (float(d[near].mean()), li, near, P[j])
            if best is not None:
                hits[e] = best
        for s in signs:
            cand = []
            for e, (_, li, near, Q) in hits.items():
                lo, hi, _ = ends(e)
                if s == lo and near[0]:
                    cand.append(Q[0])
                if s == hi and near[-1]:
                    cand.append(Q[-1])
            if cand:
                corners[s] = np.mean(cand, axis=0)
        for e, (_, li, near, Q) in hits.items():
            C = curves[e].copy()
            C[near] = Q[near]
            curves[e] = C
            sharp[e] = near if lines[li][1] == "crease" else False     # a crease only where the line is along the edge
            used[li] = True
    unaligned = [i for i, u in enumerate(used) if not u]
    # the group's average: corner s from its images, a curve from its images
    Gm = {g: _matrix(g) for g in G}
    c2 = {s: np.mean([Gm[g].T @ corners[_corner_image(g, s)] for g in G], axis=0) for s in signs}
    cv2, sh2 = {}, {}
    for e in edges:
        acc = []
        any_sharp = np.zeros(CURVE, bool)
        for g in G:
            e2, rev = _edge_image(g, e)
            C = curves[e2][::-1] if rev else curves[e2]
            acc.append(C @ Gm[g])          # rows: G^T y
            if sharp[e2] is not False:
                any_sharp |= sharp[e2][::-1] if rev else sharp[e2]
        C = np.mean(acc, axis=0)
        lo, hi, _ = ends(e)
        # ends on the corners: the offset blended out along the curve
        t = np.linspace(0, 1, len(C))[:, None]
        cv2[e] = C + (1 - t) * (c2[lo] - C[0]) + t * (c2[hi] - C[-1])
        sh2[e] = any_sharp if any_sharp.any() else False
    return dict(axis=a, corners=c2, curves=cv2, edge_sharp=sh2, unaligned=unaligned, knots=T, knot_crease=crease_T,
                knot_line={round(float(mean[k]), 9): lines[k[1]][0] for k in keep if k[0] == "line"},
                caps=[sd for sd in (-1, 1) if cap[sd]], seated=bool(seated))


def _along_line(L, p1, p2, n=CURVE):
    """The closed polyline L (first point repeated last) from its point
    nearest p1 to its point nearest p2, the short way round."""
    i1 = int(np.argmin(np.linalg.norm(L - p1, axis=1)))
    i2 = int(np.argmin(np.linalg.norm(L - p2, axis=1)))
    m = len(L) - 1
    fwd = np.arange(i1, i1 + (i2 - i1) % m + 1) % m
    back = np.arange(i1, i1 - (i1 - i2) % m - 1, -1) % m
    seg = np.linalg.norm(np.diff(L, axis=0), axis=1)
    way = fwd if seg[fwd[:-1]].sum() <= seg[back[1:]].sum() else back
    return _resample(L[way], n)


# ------------------------------------------------------------------ the lattice

def on_curve_arr(C, t):
    x = float(t) * (len(C) - 1)
    i = min(max(int(np.floor(x)), 0), len(C) - 2)
    return C[i] * (1 - (x - i)) + C[i + 1] * (x - i)


class _Box:
    """A box lattice with knots t[a] (0..1 along each frame axis): the
    vertices on its boundary, the quads, each quad's place (chart, the
    families its u and v run along, its span in each)."""

    def __init__(self, knots):
        self.t = [np.asarray(k, float) for k in knots]
        n = self.n = [len(k) - 1 for k in self.t]
        idx = -np.ones((n[0] + 1, n[1] + 1, n[2] + 1), np.int64)
        on = np.zeros_like(idx, bool)
        on[[0, -1], :, :] = on[:, [0, -1], :] = on[:, :, [0, -1]] = True
        idx[on] = np.arange(int(on.sum()))
        self.idx = idx
        self.ijk = np.argwhere(on)
        Q, fam, span = [], [], []
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            for side in (0, 1):
                for i in range(n[b]):
                    for j in range(n[c]):
                        def at(di, dj):
                            x = [0, 0, 0]
                            x[a], x[b], x[c] = side * n[a], i + di, j + dj
                            return idx[tuple(x)]
                        if side:
                            Q.append([at(0, 0), at(1, 0), at(1, 1), at(0, 1)])
                            fam.append((b, c))
                            span.append((i, j))
                        else:
                            Q.append([at(0, 0), at(0, 1), at(1, 1), at(1, 0)])
                            fam.append((c, b))
                            span.append((j, i))
        self.Q = np.asarray(Q, np.int64)
        self.fam = np.asarray(fam, np.int64)
        self.span = np.asarray(span, np.int64)

    def image(self, g):
        """Vertex index of each vertex's image under g."""
        perm, sg = g
        out = np.zeros_like(self.ijk)
        for a in range(3):
            out[:, perm[a]] = self.n[a] - self.ijk[:, a] if sg[a] < 0 else self.ijk[:, a]
        return self.idx[out[:, 0], out[:, 1], out[:, 2]]

    def on_runs(self, runs, reach):
        """Where the lattice meets the line pieces of `_line_runs`: for
        each piece with a loop on it (a knot of its family within `reach`
        [family] of the piece's), the vertices of that loop on the piece's
        face inside the piece's range: [(piece, vertex indices in order,
        their parameters along the piece)]."""
        n, out = self.n, []
        for r in runs:
            a, sd = r["face"]
            k = int(np.argmin(np.abs(self.t[r["fam"]] - r["t"])))
            if abs(self.t[r["fam"]][k] - r["t"]) > reach[r["fam"]] or not 0 < k < n[r["fam"]]:
                continue
            tt = self.t[r["other"]]
            js = np.flatnonzero((tt >= r["lo"] - 1e-9) & (tt <= r["hi"] + 1e-9))
            if not len(js):
                continue
            x = np.zeros((len(js), 3), np.int64)
            x[:, a], x[:, r["fam"]], x[:, r["other"]] = (n[a] if sd > 0 else 0), k, js
            out.append((r, self.idx[x[:, 0], x[:, 1], x[:, 2]], tt[js]))
        return out

    def positions(self, mesh, curves, axis, cache=None, knot_line=None, charts=None, runs=None):
        """Vertices on the mesh: the two faces across `axis` by a Coons
        blend of their edge curves set on the mesh; round the axis each
        loop is the mesh's section between the points it has on the four
        edge curves along the axis, by the plane through the two points
        and the mesh's normal there (parallels on a form of revolution);
        a loop on a feature line (`knot_line`: knot -> closed polyline) is
        the line itself between its points nearest the edge curves."""
        def on_curve(e, t):
            C = curves[e]
            x = np.atleast_1d(np.asarray(t, float)) * (len(C) - 1)
            i = np.clip(np.floor(x).astype(int), 0, len(C) - 2)
            f = (x - i)[:, None]
            return C[i] * (1 - f) + C[i + 1] * f
        n = self.n
        edge = subd._edge_for(mesh)
        cache = {} if cache is None else cache
        P = np.full((len(self.ijk), 3), np.nan)
        a = axis
        b, c = (a + 1) % 3, (a + 2) % 3
        if charts is not None:
            P = self._on_charts(charts, P, a, cache, knot_line)
            for r, vi, y in runs or []:
                # a loop on a line piece: its vertices inside a face on the line itself
                ins = np.all((self.ijk[vi] > 0) & (self.ijk[vi] < np.asarray(n)) | (np.arange(3) == r["face"][0]), axis=1)
                P[vi[ins]] = np.stack([np.interp(y[ins], r["y"], r["pts"][:, j]) for j in range(3)], 1)
            return P
        inner = np.zeros(len(P), bool)
        for side in (-1, 1):
            sel = np.flatnonzero(self.ijk[:, a] == (n[a] if side > 0 else 0))
            u, v = self.t[b][self.ijk[sel, b]], self.t[c][self.ijk[sel, c]]
            # edges along b at c = -/+ : (b, sign on c, sign on a); along c at b = -/+ : (c, sign on a, sign on b)
            B0, B1 = on_curve((b, -1, side), u), on_curve((b, 1, side), u)
            C0, C1 = on_curve((c, side, -1), v), on_curve((c, side, 1), v)
            k00, k10 = curves[(b, -1, side)][0], curves[(b, -1, side)][-1]
            k01, k11 = curves[(b, 1, side)][0], curves[(b, 1, side)][-1]
            U, W = u[:, None], v[:, None]
            P[sel] = ((1 - W) * B0 + W * B1 + (1 - U) * C0 + U * C1
                      - ((1 - U) * (1 - W) * k00 + U * (1 - W) * k10 + (1 - U) * W * k01 + U * W * k11))
            ins = (self.ijk[sel, b] > 0) & (self.ijk[sel, b] < n[b]) & (self.ijk[sel, c] > 0) & (self.ijk[sel, c] < n[c])
            inner[sel[ins]] = True
        if inner.any():
            P[inner] = subd._closest(mesh, P[inner], edge)[0]
        x = [0, 0, 0]
        for k in range(1, n[a]):
            tk = float(self.t[a][k])
            x[a] = k
            # the four sides: (free family f, fixed family h at side sh)
            for f, h in ((c, b), (b, c)):
                for sh in (-1, 1):
                    def akey(sf):
                        s = [0, 0, 0]
                        s[f], s[h] = sf, sh
                        return (a, s[b], s[c])
                    key = (round(tk, 9), f, sh)
                    if key not in cache:
                        p1, p2 = on_curve(akey(-1), tk)[0], on_curve(akey(1), tk)[0]
                        L = (knot_line or {}).get(round(tk, 9))
                        if L is not None:
                            cache[key] = _along_line(L, p1, p2)
                        else:
                            nn = subd._closest(mesh, np.stack([p1, p2]), edge)[1].sum(0)
                            if np.linalg.norm(np.cross(p2 - p1, nn)) < 1e-6 * np.linalg.norm(p2 - p1) * max(np.linalg.norm(nn), 1e-300):
                                nn = np.eye(3)[h] * sh
                            cache[key] = _section_path(mesh, p1, p2, nn)
                    x[h] = n[h] if sh > 0 else 0
                    for j in range(n[f] + 1):
                        x[f] = j
                        P[self.idx[tuple(x)]] = on_curve_arr(cache[key], self.t[f][j])
        if np.isnan(P).any():
            raise RuntimeError("lattice vertex without a position")
        return P

    def _on_charts(self, charts, P, axis, cache, knot_line):
        """Vertices at the knots of the six faces' maps (`_charts`): a
        vertex on a cube edge on the edge's path, one inside a face where
        the face's map takes its (u, v), linear in the mesh triangle that
        holds it (looked for among the sixteen of nearest centre in the
        map; failing those, the nearest vertex); a loop on a feature line
        on the line itself."""
        from scipy.spatial import cKDTree

        faces, paths = charts
        n, ijk = self.n, self.ijk
        for (a, sd), (uv, X, Fl) in faces.items():
            b, c = (a + 1) % 3, (a + 2) % 3
            sel = np.flatnonzero((ijk[:, a] == (n[a] if sd > 0 else 0)) & (ijk[:, b] > 0) & (ijk[:, b] < n[b])
                                 & (ijk[:, c] > 0) & (ijk[:, c] < n[c]))
            if not len(sel):
                continue
            if ("chart", a, sd) not in cache:
                cache[("chart", a, sd)] = (cKDTree(uv[Fl].mean(1)), cKDTree(uv))
            tc, tv = cache[("chart", a, sd)]
            q = np.stack([self.t[b][ijk[sel, b]], self.t[c][ijk[sel, c]]], 1)
            got = X[tv.query(q)[1]]
            T = Fl[tc.query(q, k=min(16, len(Fl)))[1].reshape(len(q), -1)]             # (points, 16, 3)
            A0, B0, C0 = uv[T[..., 0]], uv[T[..., 1]], uv[T[..., 2]]
            d1, d2, dq = B0 - A0, C0 - A0, q[:, None, :] - A0
            det = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
            det = np.where(np.abs(det) > 1e-300, det, np.inf)
            w1 = (dq[..., 0] * d2[..., 1] - dq[..., 1] * d2[..., 0]) / det
            w2 = (d1[..., 0] * dq[..., 1] - d1[..., 1] * dq[..., 0]) / det
            inside = (w1 >= -1e-9) & (w2 >= -1e-9) & (w1 + w2 <= 1 + 1e-9) & np.isfinite(det)
            hit = inside.any(1)
            j = np.argmax(inside, axis=1)[hit]
            r = np.flatnonzero(hit)
            t = T[r, j]
            u1, u2 = w1[r, j][:, None], w2[r, j][:, None]
            got[r] = (1 - u1 - u2) * X[t[:, 0]] + u1 * X[t[:, 1]] + u2 * X[t[:, 2]]
            P[sel] = got
        for (k, sb, sc), (t, X) in paths.items():
            x = np.zeros((n[k] + 1, 3), np.int64)
            x[:, k] = np.arange(n[k] + 1)
            x[:, (k + 1) % 3] = n[(k + 1) % 3] if sb > 0 else 0
            x[:, (k + 2) % 3] = n[(k + 2) % 3] if sc > 0 else 0
            P[self.idx[x[:, 0], x[:, 1], x[:, 2]]] = np.stack([np.interp(self.t[k], t, X[:, j]) for j in range(3)], 1)
        a = axis
        b, c = (a + 1) % 3, (a + 2) % 3
        x = [0, 0, 0]
        for k in range(1, n[a]):
            L = (knot_line or {}).get(round(float(self.t[a][k]), 9))
            if L is None:
                continue
            x[a] = k
            for f, h in ((c, b), (b, c)):
                for sh in (0, n[h]):
                    x[h] = sh
                    x[f] = 0
                    p1 = P[self.idx[tuple(x)]]
                    x[f] = n[f]
                    p2 = P[self.idx[tuple(x)]]
                    C = _along_line(L, p1, p2)
                    for j in range(1, n[f]):
                        x[f] = j
                        P[self.idx[tuple(x)]] = on_curve_arr(C, self.t[f][j])
        if np.isnan(P).any():
            raise RuntimeError("lattice vertex without a position")
        return P

    def loop_sharp(self, axis, ks):
        """Vertex pairs of the loops round `axis` at knot indices ks."""
        a = axis
        b, c = (a + 1) % 3, (a + 2) % 3
        n = self.n
        out = []
        x = [0, 0, 0]
        for k in ks:
            x[a] = k
            for f, h in ((c, b), (b, c)):
                for sh in (0, n[h]):
                    x[h] = sh
                    for j in range(n[f]):
                        x[f] = j
                        p = self.idx[tuple(x)]
                        x[f] = j + 1
                        out.append((p, self.idx[tuple(x)]))
        return np.asarray(out, np.int64).reshape(-1, 2)

    def sharp(self, edge_sharp):
        """Vertex pairs of the cage edges on the cube edges tagged sharp
        (`edge_sharp`: per cube edge False, or along its curve where a
        crease line lies on it: a cage edge is a crease when the line is
        on at least half of it, the rule that laid the cube edge on the
        line)."""
        out = []
        n = self.n
        for (a, sb, sc), on in edge_sharp.items():
            if on is False or not np.any(on):
                continue
            b, c = (a + 1) % 3, (a + 2) % 3
            x = [0, 0, 0]
            x[b], x[c] = (n[b] if sb > 0 else 0), (n[c] if sc > 0 else 0)
            m = len(on) - 1
            for i in range(n[a]):
                i0, i1 = int(round(self.t[a][i] * m)), int(round(self.t[a][i + 1] * m))
                if np.mean(on[i0:i1 + 1]) < 0.5:
                    continue
                x[a] = i
                p = self.idx[tuple(x)]
                x[a] = i + 1
                out.append((p, self.idx[tuple(x)]))
        return np.asarray(out, np.int64).reshape(-1, 2)


def _sym_knots(knots, G):
    """The knots closed under the group (a family's knots mirrored, or
    shared with the family it is swapped with)."""
    out = [set() for _ in range(3)]
    for perm, sg in G:
        for a in range(3):
            t = np.asarray(knots[a], float)
            out[perm[a]].update(np.round(1 - t if sg[a] < 0 else t, 12).tolist())
    res = []
    for a in range(3):
        t = np.array(sorted(out[a]))
        res.append(t[np.r_[True, np.diff(t) > 1e-9]] if len(t) else t)
    return res


def _symmetrize(C, box, G):
    """Control points averaged over the group, then every vertex set to the
    exact image of its orbit's first one."""
    Gm = [_matrix(g) for g in G]
    img = [box.image(g) for g in G]
    S = np.mean([C[im] @ M for im, M in zip(img, Gm)], axis=0)      # rows: G^T C[image]
    rep = np.min(np.stack(img), axis=0)           # the orbit's lowest index
    out = S.copy()
    for im, M in zip(img, Gm):
        # vertex im[v] is the image of v: where v is its orbit's first, set the image from it
        first = rep == np.arange(len(C))
        out[im[first]] = S[first] @ M.T
    # a vertex on a mirror plane is its own image: exactly on the plane
    for im, M in zip(img, Gm):
        fixed = im == np.arange(len(C))
        out[fixed] = 0.5 * (out[fixed] + out[fixed] @ M.T)
    return out


# ------------------------------------------------------------------ the measured form error

def _limit_pairs(H, C, mesh, G):
    """The form error and both half fits use the same symmetrized limit
    points and closest triangles. Keep the pairs only for this candidate."""
    from scipy.spatial import cKDTree

    P = H.M @ C
    q, nq = subd._closest(mesh, P, subd._edge_for(mesh))
    return P, q, nq, cKDTree(P) if len(G) > 1 else None


def _form_error(H, C, mesh, G, sigma, *, pairs=None):
    """At every fine limit point: the signed residual's mean over the
    group and the unbiased estimate of the squared form error (mean^2 -
    scatter^2 / g; r^2 - sigma^2 with no group). Also the lump RMS the
    scatter reads."""
    P, q, nq, tree = _limit_pairs(H, C, mesh, G) if pairs is None else pairs
    r = np.einsum("ij,ij->i", P - q, nq)
    far = np.linalg.norm(P - q, axis=1)
    r = np.where(np.abs(r) < 0.5 * far, np.sign(r + 1e-300) * far, r)     # off an edge: the distance itself
    if len(G) == 1:
        return r, r ** 2 - float(sigma or 0.0) ** 2, float(sigma or 0.0)
    R = np.stack([r[tree.query(P @ _matrix(g).T)[1]] for g in G])
    m = R.mean(0)
    s2 = R.var(0, ddof=1)
    return m, m ** 2 - s2 / len(G), float(np.sqrt(s2.mean()))


def _block_error(e, blocks):
    """Standard error of the mean of the field `e` from its scatter
    between blocks (`blocks`: for each value the cage face it lies on,
    taken with the face's images under the group: a face is wider than a
    lump, and what its images hold is not independent of it)."""
    n = np.bincount(blocks).astype(float)
    m = np.bincount(blocks, weights=e) / np.maximum(n, 1.0)
    w = n / n.sum()
    return float(np.sqrt((w ** 2 * (m - float(w @ m)) ** 2).sum()))


def _select(visited):
    """The one-standard-error rule over the cages the search fitted
    (records with "cv", "quads", the score field "_e" at the scoring
    samples, the same samples for every cage, and their "_blocks"): the
    cage of least cross-validation score, or the sparsest one whose score
    is not above the best's by more than one standard error of the
    difference (taken sample by sample: both scores carry the same
    held-out lumps, which leave the difference). That is the smallest
    model the held-out half cannot tell from the best; among equally
    sparse ones the least score. None if there is none."""
    if not visited:
        return None
    best = min(visited, key=lambda v: v["cv"])
    keep = [best]
    for v in visited:
        if v is best or v["quads"] >= best["quads"]:
            continue
        d = v["_e"] - best["_e"]
        v["cvOver"] = float(d.mean())
        v["cvOverError"] = _block_error(d, best["_blocks"])
        if v["cvOver"] <= v["cvOverError"]:
            keep.append(v)
    return min(keep, key=lambda v: (v["quads"], v["cv"]))


def span_ripple(theta):
    """The curvature ripple of a uniform cubic B-spline round a circle,
    each span turning `theta` (rad), as classa.face_metrics weighs it: the
    change of curvature from a knot to mid-span times the arc between
    them, rad (the turning the ripple adds; exact, from the basis: the
    control points on a regular polygon, which is what a symmetric fit of
    a circle gives). Leading order theta^3 / 16 (a curvature
    ripple of theta^2 / 8, peak to peak, over half a span)."""
    t = np.linspace(0.0, 1.0, 65)
    b1 = np.stack([-(1 - t) ** 2, 3 * t ** 2 - 4 * t, -3 * t ** 2 + 2 * t + 1, t ** 2]) / 2.0
    b2 = np.stack([1 - t, 3 * t - 2, -3 * t + 1, t])
    c = np.exp(1j * theta * np.arange(-1, 3))
    d1, d2 = c @ b1, c @ b2
    k = (d1.real * d2.imag - d1.imag * d2.real) / np.abs(d1) ** 3
    return float((k.max() - k.min()) * np.abs(d1).mean() / 2.0)


def span_turn_limit():
    """The most a span may turn where a section is round over several
    spans, rad: where `span_ripple` reaches the stripe kink the Class-A
    check counts as a curvature extremum (classa.KINK_DEG; three on one
    face's iso-curve fail it). 36.5 degrees: ten spans round a circle
    pass, nine do not, and the eight of a 2 x 2 box section do not.
    NOT yet used by the search: refining every face whose spans turn more
    (2026-12-12, typical, seed 0, pitch 0.5) took the mouse off the box
    route (213 quads, 14 failing faces for 3, 0.169 mm to truth for
    0.130) and the bottle to 240 quads for 184 (17 failing faces for 12,
    0.179 mm for 0.140, 24 s for 20): the failing faces there are not
    this ripple alone (see fairfit's MEASURED note on the ripple count)."""
    from scipy.optimize import brentq

    from .classa import KINK_DEG
    return float(brentq(lambda th: span_ripple(th) - np.radians(KINK_DEG), 0.05, 1.5))


def _refine(box, H, b2, tol, G, lengths, min_len):
    """New knots where the form error fails `tol`: {family: [t]} and the
    number of failing faces, the worst face's estimate."""
    g = H.G                                   # (faces, s+1, s+1)
    B = b2[g]
    D = B.mean(axis=(1, 2))
    # the error's profile along u (mean over v) and along v: a row of the
    # face's grid averages the lumps along it and keeps a miss that runs
    # along it (a fillet, a shoulder), which the face's mean would dilute
    Bu, Bv = B.mean(axis=2), B.mean(axis=1)
    rows = np.concatenate([Bu.ravel(), Bv.ravel()])
    neg = rows[rows < 0]
    se = float(np.sqrt((neg ** 2).mean())) if len(neg) else 0.0
    fu, fv = Bu.max(axis=1), Bv.max(axis=1)
    top = np.maximum(fu, fv)
    fail = top > tol ** 2 + 3.0 * se
    # and in blocks of 3 x 3 grid points: a miss shorter than a row (the
    # tip of a nose) at the same count of points averaged
    n3 = (g.shape[1] // 3) * 3
    Bk = B[:, :n3, :n3].reshape(len(B), n3 // 3, 3, n3 // 3, 3).mean(axis=(2, 4)).reshape(len(B), -1)
    negk = Bk[Bk < 0]
    sek = float(np.sqrt((negk ** 2).mean())) if len(negk) else 0.0
    fail |= Bk.max(axis=1) > tol ** 2 + 3.0 * sek
    top = np.maximum(top, Bk.max(axis=1))
    s = g.shape[1] - 1
    x = np.arange(s + 1) / s
    acc = {}
    score = [0.0, 0.0, 0.0]

    def room(a, i):
        return (box.t[a][i + 1] - box.t[a][i]) * lengths[a] >= 2.0 * min_len

    def vote(a, i, prof, top_):
        w = np.maximum(prof, 0.0)
        w0, w1 = float(w.sum()), float((w * x).sum())
        # the orbit's first span carries the weights of all its images
        best = None
        for perm, sg in G:
            cand = (perm[a], box.n[a] - 1 - i if sg[a] < 0 else i, sg[a] < 0)
            if best is None or cand[:2] < best[:2]:
                best = cand
        a2, i2, flip = best
        rec = acc.setdefault((a2, i2), [0.0, 0.0])
        score[a2] = max(score[a2], float(top_))
        rec[0] += w0
        rec[1] += (w0 - w1) if flip else w1
    for f in np.flatnonzero(fail):
        along_u = fu[f] >= fv[f]
        a, i = int(box.fam[f, 0 if along_u else 1]), int(box.span[f, 0 if along_u else 1])
        if not room(a, i):
            continue            # a loop the other way would not shorten the span the error is peaked along
        vote(a, i, Bu[f] if along_u else Bv[f], top[f])
    # a strip of faces between two loops, its rows averaged round the form:
    # a miss that runs along the loops (a fillet, a shoulder) shows there
    # under a noise smaller by the square root of the faces in the strip
    strips = 0
    for a in range(3):
        for i in range(box.n[a]):
            pu = Bu[(box.fam[:, 0] == a) & (box.span[:, 0] == i)]
            pv = Bv[(box.fam[:, 1] == a) & (box.span[:, 1] == i)]
            prof = np.concatenate([pu, pv])
            mean = prof.mean(axis=0)
            if mean.max() > tol ** 2 + 3.0 * se / np.sqrt(len(prof)):
                strips += 1
                if room(a, i):
                    vote(a, i, mean, mean.max())
    new = {0: [], 1: [], 2: []}
    for (a, i), (w0, w1) in acc.items():
        t0, t1 = box.t[a][i], box.t[a][i + 1]
        L = (t1 - t0) * lengths[a]
        if L < 2.0 * min_len:
            continue
        phi = w1 / w0 if w0 > 0 else 0.5
        # a span its own mirror image splits in the middle
        if any(sg[a] < 0 and perm[a] == a and box.n[a] - 1 - i == i for perm, sg in G):
            phi = 0.5
        lo = min_len / L
        new[a].append(float(t0 + np.clip(phi, lo, 1 - lo) * (t1 - t0)))
    return new, int(fail.sum()) + strips, float(np.sqrt(max(top.max(), 0.0))), float(np.sqrt(max(D.mean(), 0.0))), score


# ------------------------------------------------------------------ routes

def _out_of_reach(history, tol, max_quads, confidence=0.975):
    """Whether the search's own measurements say the form is out of reach
    of `max_quads`: None, or a reason. `history`: (quads, form error mm
    RMS) of each accepted round. A line through ln error against ln quads
    (least squares, at least three rounds) is read at `max_quads`, and
    the search stops when even the line's low side there (a one-sided
    `confidence` prediction bound, Student t with the fit's own residual
    scatter) is above `tol`: a cage that converges comes down to the
    tolerance within the quads it is allowed, a car body's box does
    not (0.69 mm at 240 quads for 0.17: error falls as quads^-0.6 there).
    Few rounds give a wide bound, so they stop only a search that is far
    off. Checked against every bench cage's trajectory (tests/test_sparsecage.py)."""
    if not max_quads or len(history) < 3:
        return None
    from scipy.stats import t as student

    x = np.log([float(q) for q, _ in history])
    y = np.log([max(float(e), 1e-12) for _, e in history])
    n = len(x)
    sxx = float(((x - x.mean()) ** 2).sum())
    if sxx <= 0.0:
        return None
    b = float(((x - x.mean()) * (y - y.mean())).sum() / sxx)
    a = float(y.mean() - b * x.mean())
    s2 = float(((y - a - b * x) ** 2).sum() / (n - 2))
    x0 = float(np.log(max_quads))
    low = a + b * x0 - float(student.ppf(confidence, n - 2)) * np.sqrt(s2 * (1.0 + 1.0 / n + (x0 - x.mean()) ** 2 / sxx))
    if low <= np.log(tol):
        return None
    reach = float(np.exp((np.log(tol) - a) / b)) if b < -1e-9 else float("inf")
    return (f"out of reach: form error {history[-1][1]:.2f} mm at {history[-1][0]} quads falls as quads^{b:.2f}, "
            f"{'never reaching' if not np.isfinite(reach) else f'reaching'} {tol:.2f} mm "
            f"{'' if not np.isfinite(reach) else f'at about {reach:.0f} quads '}"
            f"(at {max_quads}: {np.exp(low):.2f} mm or more, {confidence:.1%} bound)")


def _score_grid(H, previous=None):
    """The scoring stencil and root face of each point. Removing different
    loops often leaves the same connectivity. Keep only the last grid,
    using its topology and always applying its stencil to the new controls."""
    cage = H.cage
    level = int(np.clip(np.ceil(np.log(FINE / len(cage.Q)) / np.log(4.0)), LEVEL_S, LEVEL_CV))
    if previous is not None:
        old = previous[0]
        if (old.level == level and old.cage.n == cage.n and np.array_equal(old.cage.Q, cage.Q)
                and np.array_equal(old.cage.crease, cage.crease)):
            return previous
    fine = H if level == H.level else subd.Hierarchy(cage, level)
    face = np.zeros(fine.M.shape[0], int)
    face[fine.G.reshape(len(fine.G), -1)] = np.arange(len(fine.G))[:, None]
    return fine, face


def shortest_span(step, tol):
    """The shortest span the box search lays, mm, on a mesh of median edge
    `step` laid to `tol`: a span is sampled at 2^LEVEL_S limit points a
    side, the mesh has nothing to tell points nearer than its edges, and
    no span is under 2 `tol`."""
    return 2.0 * max(float(tol), 2 ** (LEVEL_S - 1) * float(step))


def _box_route(mesh, tol, symmetry, lines, sigma, max_rounds, report, progress, max_quads=None):
    import trimesh

    # the form is the largest shell; the others (a generator's floating
    # debris) are named in the report, and are form after all if one is
    # larger than a face of the cage laid (checked below)
    shells = sorted(mesh.split(only_watertight=False), key=lambda c: -float(c.area)) if mesh.body_count > 1 else [mesh]
    mesh, rest = shells[0], shells[1:]
    if mesh.euler_number != 2 or not mesh.is_watertight:
        raise _NoLayout(f"not a closed genus-0 mesh (Euler number {mesh.euler_number})")
    A, o, gens = _frame(mesh, symmetry)
    G = _closure(gens)
    mf = trimesh.Trimesh((np.asarray(mesh.vertices, float) - o) @ A.T, np.asarray(mesh.faces), process=False)
    step = float(np.median(mf.edges_unique_length))
    fl = _line_points(lines, A, o, step)
    min_len = 0.5 * shortest_span(step, tol)
    lay = _layout(mf, G, tol, fl, min_len, 2 if any(_get(s, "kind") == "axis" for s in symmetry or []) else None, sigma)
    curves, edge_sharp, unaligned, axis = lay["curves"], lay["edge_sharp"], lay["unaligned"], lay["axis"]
    lengths = [float(np.mean([np.linalg.norm(np.diff(curves[e], axis=0), axis=1).sum()
                              for e in curves if e[0] == a])) for a in range(3)]
    mirrored = [any(sg[a] < 0 and perm[a] == a for perm, sg in G) for a in range(3)]
    start = _sym_knots([np.r_[0.0, 1.0, [0.5] if mirrored[a] else [], lay["knots"] if a == axis else []]
                        for a in range(3)], G)
    crease_t = _sym_knots([np.asarray([t for t, cr in zip(lay["knots"], lay["knot_crease"]) if cr]) if a == axis
                           else np.zeros(0) for a in range(3)], G)[axis] if any(lay["knot_crease"]) else np.zeros(0)
    full = mf
    pool = subd._samples(mf, POOL)
    order = np.random.default_rng(0).permutation(len(pool[0]))
    cache = {}
    charts, no_charts, sections = None, False, None
    if _charts_on:
        charts = _charts(mf, lay)
        report["charts"] = "asked"

    def data_for(box, level):
        # as many samples as subd.fit_cage draws for itself: four to a limit point
        k = order[:4 * len(box.Q) * 4 ** level]
        return pool[0][k], pool[1][k]

    runs = []                         # the pieces of lines the lattice can carry inside its faces (`_line_runs`)
    reach = [min_len / L for L in lengths]

    def sharp_of(box):
        ks = [int(np.argmin(np.abs(box.t[axis] - t))) for t in crease_t]
        sh = np.concatenate([box.sharp(edge_sharp), box.loop_sharp(axis, ks)])
        on = [np.stack([vi[:-1], vi[1:]], 1) for r, vi, _ in (box.on_runs(runs, reach) if charts is not None else [])
              if r["crease"] and len(vi) > 1]
        if on:
            # a crease along a piece of line ends at the lattice's last vertex inside the piece (a dart), and
            # is one with its images: the cage's creases are as symmetric as its points
            on = np.concatenate(on)
            sh = np.concatenate([sh] + [box.image(g)[on] for g in G])
        return sh

    revolved = any(_get(s, "kind") == "axis" for s in symmetry or [])

    def sym(C, box):
        C = _symmetrize(C, box, G)
        if revolved:
            # a surface of revolution: every loop round the axis in one
            # plane square to it, and where its eight control points stand
            # at equal angles (corners and middles of the cube's sides) at
            # one radius, the control polygon of a parallel
            b, c = (axis + 1) % 3, (axis + 2) % 3
            for k in range(1, box.n[axis]):
                ring = box.ijk[:, axis] == k
                C[ring, axis] = C[ring, axis].mean()
                if box.n[b] == 2 and box.n[c] == 2:
                    rad = np.hypot(C[ring, b], C[ring, c])
                    C[ring, b] *= rad.mean() / rad
                    C[ring, c] *= rad.mean() / rad
        return C

    # mirror cross-validation (module docstring): the mesh in two halves
    # (the cells of the group with det +1 and -1), each completed by its own image
    dets = np.array([np.linalg.det(_matrix(g)) for g in G])
    cv_on = bool((dets < 0).any())
    if cv_on:
        seeds = np.stack([_matrix(g) @ CELL for g in G])            # the images of a point in general position
        # the two halves: the sides of ONE mirror plane, the one the mesh crosses least (a lump across the
        # plane is in both halves; every further plane between the halves would add its own)
        cut = None
        for g in G:
            w, U = np.linalg.eigh(_matrix(g)) if np.allclose(_matrix(g), _matrix(g).T) else (np.ones(3), None)
            if U is not None and (w < 0).sum() == 1:
                crossing = int((np.abs(np.asarray(mf.vertices) @ U[:, 0]) < step).sum())
                if cut is None or crossing < cut[0]:
                    cut = (crossing, U[:, 0], _matrix(g))
        if cut is not None:
            Mc = cut[2]

            def side(X, n=cut[1]):
                return np.where(X @ n >= 0, 1, -1)
        else:
            # no plane in the group (an inversion): its cells with det +1 and -1
            Mc = _matrix(G[int(np.flatnonzero(dets < 0)[0])])

            def side(X):
                return dets[np.argmax(X @ seeds.T, axis=1)]
        ps = side(pool[0])
        kcv = order[:SCORE]
        Xcv = pool[0][kcv]
        scv = ps[kcv]
        # every scoring sample's image in one cell of the group: a lump and its images are one block
        Mg = np.stack([_matrix(g) for g in G])
        Xfold = np.einsum("nji,nj->ni", Mg[np.argmax(Xcv @ seeds.T, axis=1)], Xcv)
        # Samples already in that cell have exactly the same nearest point.
        moved = np.any(Xfold != Xcv, axis=1)
        Xfold = Xfold[moved]

    score_grid = None

    def crossval(box, H, C, pairs):
        """Each half's fit (its data completed by its own image) against
        the samples of the other half: the score, its parts and its field
        at the scoring samples. A half's fit is one least-squares step of
        subd.fit_cage's own rows (two ways, the membrane) from the fit to
        both halves, with that half's closest-point pairs: no further
        closest-point search, and the fit is the linear one the score's
        derivation is for."""
        from scipy.spatial import cKDTree

        nonlocal score_grid
        sp = subd._sp()
        cage = H.cage
        M = H.M
        P, q, nq, tree = pairs
        NP = subd._limit_normals(H, P)
        ok1 = np.einsum("ij,ij->i", nq, NP) > 0.3
        d1 = -np.where(ok1, np.einsum("ij,ij->i", P - q, nq), 0.0)[:, None] * nq       # each limit point's pull
        if cage.crease.any():
            cf = np.unique(H.fine.sharp)
            d1[cf] = np.where(ok1[cf, None], q[cf] - P[cf], 0.0)
        sP = side(P)
        twin = tree.query(P @ Mc)[1]                # the limit point at Mc^-1 P (the cage is symmetric)
        k = order[:4 * len(box.Q) * 4 ** LEVEL_S]
        X, NX, sX = pool[0][k], pool[1][k], ps[k]
        rows = []
        for Y, NY in ((X, NX), (X @ Mc.T, NX @ Mc.T)):
            jy = tree.query(Y)[1]
            ok2 = np.einsum("ij,ij->i", NY, NP[jy]) > 0.3
            rows.append((jy, (np.einsum("ij,ij->i", Y - P[jy], NP[jy]) * ok2)[:, None] * NP[jy]))
        Lap = subd.cage_laplacian(cage)
        Reg = (subd.SMOOTH * M.shape[0] / cage.n) * (Lap.T @ Lap)
        # scoring: every sample off the fine limit surface of the fit to both halves, then each half's move
        # (FINE limit points at least: a 60 mm form's are then 1 mm apart, a tenth of its shortest lump)
        score_grid = _score_grid(H, score_grid)
        H4, face = score_grid
        P4 = H4.M @ C
        N4 = subd._limit_normals(H4, P4)
        tree4 = cKDTree(P4)
        jn = tree4.query(Xcv)[1]
        r0 = np.einsum("ij,ij->i", Xcv - P4[jn], N4[jn])
        blocks = face[jn]
        blocks[moved] = face[tree4.query(Xfold)[1]]
        Cs, r = {}, {}
        for s in (1, -1):
            # limit points of the half pull to their own closest points, the others as their twins do
            own = (sP * s > 0)[:, None]
            pull = np.where(own, d1, d1[twin] @ Mc.T)
            use = sX * s > 0
            jj = np.concatenate([rows[0][0][use], rows[1][0][use]])
            dd = np.concatenate([rows[0][1][use], rows[1][1][use]])
            w2 = 0.5 * len(P) / max(len(jj), 1)
            cnt = 1.0 + w2 * np.bincount(jj, minlength=len(P))
            acc = np.stack([np.bincount(jj, weights=dd[:, a], minlength=len(P)) for a in range(3)], 1)
            # (K) D = M^T (pull + w2 sum of the samples' pulls) - Reg C: the step from C
            K = (M.T @ sp.diags(cnt) @ M + Reg).toarray()
            D = np.linalg.solve(K, M.T @ (pull + w2 * acc) - Reg @ C)
            Cs[s] = sym(C + D, box)
            D4 = H4.M @ (Cs[s] - C)
            r[s] = r0 - np.einsum("ij,ij->i", D4[jn], N4[jn])
        held = np.where(scv > 0, r[-1], r[1]) ** 2                # a sample is held out of its own half's fit
        d2 = (r[1] - r[-1]) ** 2                                  # E = 2 x the half fit's variance = 4 x the full fit's
        e = held - 0.25 * d2
        Cm = 0.5 * (Cs[1] + Cs[-1])
        if _probe is not None:
            report["_probe2"] = _probe(H, Cm @ A + o)
        return dict(cv=float(e.mean()), cvRaw=float(held.mean()), halfVar=float(d2.mean()) / 4.0,
                    cvError=_block_error(e, blocks), _e=e, _blocks=blocks, _C=Cm)

    def measure(knots, warm=None):
        box = _Box(knots)
        if warm is None:
            V0 = box.positions(mf, curves, axis, cache, lay["knot_line"], charts, box.on_runs(runs, reach))
        else:
            # a layout with loops taken out of a fitted one starts from that fit's control points
            wb, wC = warm
            at = [np.array([int(np.argmin(np.abs(wb.t[a] - t))) for t in box.t[a]]) for a in range(3)]
            V0 = wC[wb.idx[at[0][box.ijk[:, 0]], at[1][box.ijk[:, 1]], at[2][box.ijk[:, 2]]]]
        cage = subd.Cage(V0, box.Q, sharp=sharp_of(box))
        cage, H = subd.fit_cage(cage, mf, level=LEVEL_S, data=data_for(box, LEVEL_S), settle=0.05 * tol)
        report["fits"] = report.get("fits", 0) + 1
        C = sym(cage.V, box)
        pairs = _limit_pairs(H, C, mf, G)
        m, b2, sg = _form_error(H, C, mf, G, sigma, pairs=pairs)
        new, failing, worst, mean, score = _refine(box, H, b2, tol, G, lengths, min_len)
        folds = int(H.folds)
        rec = dict(quads=int(len(box.Q)), n=[int(x) for x in box.n], formError=mean, facesOver=failing, folds=folds)
        if _probe is not None:
            rec["probe"] = _probe(H, C @ A + o)
        if cv_on and not folds:
            tc = time.time()
            report["cvSeconds"] = report.get("cvSeconds", 0.0) - tc
            rec.update(crossval(box, H, C, pairs))
            report["cvSeconds"] += time.time()
            rec["probe2"] = report.pop("_probe2", None)
        got = (box, C, sg, worst, mean, failing, folds)
        rec["_got"] = got
        report.setdefault("visited", []).append(rec)
        return got, new, score

    def by_charts(why):
        """The faces laid by their maps from here on, if the cube's edges
        cut the mesh into six discs."""
        nonlocal charts, cache, no_charts, sections
        if no_charts:
            return False
        try:
            charts = _charts(mf, lay)
        except _NoLayout as e:
            no_charts = True
            report["charts"] = f"not laid: {e}"
            return False
        sections, cache = cache, {}
        report["charts"] = why
        return True

    def snap(box, a, ts):
        """New knots of family a moved onto the line pieces they can reach: a loop asked for in a span
        that holds a piece's knot, or the end of a crease (where the crease can stop at a vertex), is
        laid there (the nearest such to where it was asked), if the spans left keep their floor."""
        if not runs or charts is None:
            return ts
        want = sorted({r["t"] for r in runs if r["fam"] == a}
                      | {r[k] for r in runs if r["other"] == a and r["crease"] for k in ("lo", "hi")})
        out = []
        for t in ts:
            i = int(np.clip(np.searchsorted(box.t[a], t) - 1, 0, box.n[a] - 1))
            for c in sorted((c for c in want if box.t[a][i] < c < box.t[a][i + 1]), key=lambda c: abs(c - t)):
                orbit = _sym_knots([[c] if k == a else [] for k in range(3)], G)
                if all(np.diff(np.sort(np.r_[box.t[k], orbit[k]])).min() >= reach[k] * (1 - 1e-9) for k in range(3)):
                    t = c
                    break
            out.append(float(t))
        return out

    if any(kind == "crease" for _, kind, _ in fl) and by_charts("crease lines to carry"):
        # edges of the form (resurface says which found lines are: featurelines.edge_kind): a section
        # lattice has no parameter to hold a line at, the faces' maps have
        runs = _line_runs(charts[0], fl, lengths, min_len)

    def held_out_better(r1, r0):
        if "_e" not in r1 or "_e" not in r0:
            return False
        d = r1["_e"] - r0["_e"]
        return float(d.mean()) < -_block_error(d, r0["_blocks"])

    def search():
        nonlocal best, charts, cache, no_charts
        # the search starts with a loop in the middle of every family; only `start` has to stay
        knots = _sym_knots([np.r_[start[a], 0.5] for a in range(3)], G)
        last = None
        history = []                    # (quads, form error) of every round that stood
        shut = set()                    # families whose loops, laid on the best layout, did not help
        for rnd in range(max_rounds):
            try:
                got, new_, score_ = measure(knots)
            except _NoLayout:
                if charts is not None or not by_charts("a section in pieces"):
                    raise
                got, new_, score_ = measure(knots)
            rec = report["visited"][-1]
            if got[6] and charts is None and best is not None and by_charts(f"the fit of the section lattice {list(got[0].n)} folds"):
                # the layout is the held-out half's choice as the cage is: the standing lattice fitted from
                # its place on the maps against its fit from the sections (without a held-out half: the
                # fit's own estimate of the form error)
                trial, _, _ = measure([np.asarray(t) for t in best[0].t])
                r2 = report["visited"][-1]
                if not trial[6] and (r2["cv"] < last["cv"] if "cv" in r2 and "cv" in last else trial[4] < best[4]):
                    report["charts"] = f"the fit of the section lattice {list(got[0].n)} folds"
                    if progress:
                        progress(f"sparse cage: {report['charts']}; the faces are laid by their maps from here")
                    best, last = trial, r2
                    got, new_, score_ = measure(knots)
                    rec = report["visited"][-1]
                else:
                    charts, cache = None, sections
                    no_charts = True
                    report["charts"] = "tried when a fit folded; the sections did no worse and stand"
            elif got[6] and charts is None and best is None and by_charts("the first fit of the section lattice folds"):
                got, new_, score_ = measure(knots)
                rec = report["visited"][-1]
            # worse by the fit's own estimate, unless the held-out half says better by more than one standard
            # error of the difference (the estimate reads a mesh that is not its own mirror image somewhere,
            # a steered wheel, as lumps there, and the noise of its rows as everywhere what it is at worst)
            worse = best is not None and got[4] > best[4] and not held_out_better(rec, last)
            if best is not None and (got[6] or worse):
                # the fit folds over, or misses the form by more with these loops: the layout before it
                # stands, and the next family its faces asked loops of is tried (a real bottle: the loops
                # its lid asked for folded, the ones along its axis were never laid, 2.3 mm off)
                shut.add(a)
            else:
                best, new, score, last = got, new_, score_, rec
                shut = set()
                box, failing = best[0], best[5]
                history.append((len(box.Q), float(best[4])))
                if progress:
                    progress(f"sparse cage round {rnd}: {len(box.Q)} quads {box.n}, {failing} faces or strips over, "
                             f"form error {best[4]:.3f} mm RMS (worst face {best[3]:.3f}), lumps {best[2]:.3f}")

            def with_loops(a):
                return _sym_knots([np.r_[box.t[k], snap(box, a, new[k]) if k == a else []] for k in range(3)], G)

            def quads(t):
                n = [len(x) - 1 for x in t]
                return 2 * (n[0] * n[1] + n[1] * n[2] + n[2] * n[0])
            open_ = [k for k in range(3) if new[k] and k not in shut]
            # (a family whose loops would take the cage past `max_quads` is not laid)
            fits_ = [k for k in open_ if not max_quads or quads(with_loops(k)) <= max_quads]
            report["stopped"] = ("tolerance met" if not failing else "no failing span has room, or its loops folded or did not help"
                                 if not open_ else f"{max_quads} quads" if not fits_ else f"{max_rounds} rounds")
            if not failing or not fits_:
                break
            gone = _out_of_reach(history, tol, max_quads)
            if gone:
                report["stopped"] = gone
                break
            # one family a round, the one whose faces miss by most: a fit this
            # far off says little about the other directions yet
            a = max(fits_, key=lambda k: score[k])
            knots = with_loops(a)
        # fewest: every loop the search laid is tried without (the early rounds
        # split on fits far from the form), the first laid first
        if not best[6] and not str(report.get("stopped")).startswith("out of reach"):      # (nor of a cage that cannot reach the form)
            tried = set()
            while True:
                box = best[0]
                cand = [(a, float(t)) for a in range(3) for t in box.t[a]
                        if not np.isclose(start[a], t).any() and (a, round(float(t), 9)) not in tried]
                if not cand:
                    break
                a, t = cand[0]
                orbit = _sym_knots([[t] if k == a else [] for k in range(3)], G)
                for k in range(3):
                    tried.update((k, round(float(x), 9)) for x in orbit[k])
                less = [np.array([x for x in box.t[k] if not np.isclose(orbit[k], x).any()]) for k in range(3)]
                trial, _, _ = measure(less, warm=best[:2])
                if progress:
                    progress(f"sparse cage without loop {a}@{t:.3f}: {len(trial[0].Q)} quads, {trial[5]} faces or strips over")
                # (where the search ended short of tolerance: no more faces over and no more form error)
                if not trial[6] and (not trial[5] or (best[5] and trial[5] <= best[5] and trial[4] <= best[4])):
                    best = trial

    best = None
    search()
    score_grid = None
    pick = _select([v for v in report.get("visited", []) if "cv" in v])
    if pick is not None:
        # the cage the held-out half likes best, or a sparser one it cannot tell from it; its control points the
        # mean of the two half fits (the fit to both halves, a fit's worth of closest-point rounds further on)
        best = pick["_got"][:1] + (pick["_C"],) + pick["_got"][2:]
        report.update(cv=pick["cv"], cvError=pick["cvError"], cvRaw=pick["cvRaw"], halfVar=pick["halfVar"])
    for v in report.get("visited", []):
        v["chosen"] = v is pick
        for k in [k for k in v if k.startswith("_") and not _keep]:
            del v[k]
    box, C, sg, worst, mean, failing, folds = best
    if not folds:
        # the cage handed over: one fit at the level the patches are sampled at, from the search's
        data = data_for(box, subd.LEVEL) if full is mf else subd._samples(full, 4 * len(box.Q) * 4 ** subd.LEVEL)
        cage, H = subd.fit_cage(subd.Cage(C, box.Q, sharp=sharp_of(box)), full, data=data, settle=0.05 * tol)
        if not H.folds:             # (if that one folds, the search's own fit and numbers stand)
            C = sym(cage.V, box)
            _, b2, sg = _form_error(H, C, full, G, sigma)
            _, failing, worst, mean, _ = _refine(box, H, b2, tol, G, lengths, min_len)
    if folds:
        raise _NoLayout(f"the fitted surface folds ({folds} places)")
    big = [c for c in rest if float(c.area) > float(mesh.area) / len(box.Q)]
    if big:
        raise _NoLayout(f"{len(big)} more shells larger than a face of the cage")
    report.update(dropped=[dict(faces=int(len(c.faces)), area=float(c.area)) for c in rest])
    Vw = C @ A + o
    cage = subd.Cage(Vw, box.Q, sharp=sharp_of(box))
    planes = []
    for g in G:
        perm, sgn = g
        Mg = _matrix(g)
        if np.linalg.det(Mg) < 0 and np.allclose(Mg @ Mg, np.eye(3)):
            w, U = np.linalg.eigh(Mg)
            if (w < 0).sum() == 1:              # a reflection in a plane
                planes.append(dict(point=o.copy(), normal=_unit(U[:, 0] @ A), index=box.image(g)))
    # the planes the caller gave first, in the caller's order
    given = [_unit(_get(s, "normal")) for s in (symmetry or []) if _get(s, "kind") == "mirror"]
    planes.sort(key=lambda p: min([i for i, n in enumerate(given) if abs(n @ p["normal"]) > 0.9998] or [len(given)]))
    for p in planes:
        # exact in world coordinates too: each pair set from its first vertex
        n, idx = p["normal"], p["index"]
        Vw = cage.V
        first = idx > np.arange(len(Vw))
        Vw[idx[first]] = Vw[first] - 2.0 * ((Vw[first] - p["point"]) @ n)[:, None] * n
        on = idx == np.arange(len(Vw))
        Vw[on] -= ((Vw[on] - p["point"]) @ n)[:, None] * n
    cage.mirrors = planes
    cage.mirror = planes[0]["index"] if planes else None
    if runs:
        on = box.on_runs(runs, reach) if charts is not None else []
        unaligned = sorted(set(unaligned) - {r["line"] for r, _, _ in on})
        report.update(lineRuns=len(runs), carried=sorted({r["line"] for r, _, _ in on}),
                      creaseLength=round(float(sum(r["length"] * (r["hi"] - r["lo"] > 0 and (y[-1] - y[0]) / (r["hi"] - r["lo"]))
                                                   for r, vi, y in on if r["crease"] and len(vi) > 1)), 1),
                      creaseLines=round(float(sum(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() for P, k, _ in fl if k == "crease")), 1))
    report.update(route="box", knots=[np.round(k, 6).tolist() for k in box.t], sigma=sg, formError=mean,
                  worstFace=worst, facesOver=failing, converged=not failing, unaligned=unaligned,
                  creaseEdges=int(cage.crease.sum()), cornersSeated=lay["seated"], loopAxis=A[axis].tolist(), flats=lay['caps'], frame=A.tolist(), origin=o.tolist(), group=len(G))
    return cage


def _split(cage, mir, point, normal):
    """`cage` with every quad split in four (one Catmull-Clark step: no
    star point is added), and the mirror map of the new vertices (None
    without one): each new vertex's image is the new vertex at its
    reflection, exact because the step is linear and the cage symmetric."""
    from scipy.spatial import cKDTree

    S, Q2, _ = subd.subdivision_matrix(cage)
    V = S @ cage.V
    if mir is None:
        return subd.Cage(V, Q2), None
    R = V - 2.0 * ((V - point) @ normal)[:, None] * normal
    d, j = cKDTree(V).query(R)
    if d.max() > 1e-6 * float(np.linalg.norm(np.ptp(V, axis=0))):
        raise ValueError("the split cage is not symmetric")
    return subd.Cage(V, Q2), j


class LayoutRejected(ValueError):
    """No closed layout with the input topology was recovered within budget."""


def _recover_layout(mesh, lay, n, cap, report, progress):
    """A torn layout (74 sides on the Adept top) or a non-manifold
    extraction (four faces on one Dream Recorder edge) needs a fresh field.
    Halve the target edge length per retry, within the existing face
    budget. Accept a repair only when components and handles match.
    Check later proposals too so a split or refit cannot hide a loss."""
    while True:
        try:
            cage, mirror = lay(n)
        except subd.CageTopologyError as exc:
            reason = str(exc)
        else:
            if not report.get("layoutRetries"):
                return cage, mirror, n
            topology = subd.topology(mesh, cage, [], subd.MIN_HOLE)
            if topology["kept"]:
                return cage, mirror, n
            reason = topology["why"]
        report.setdefault("layoutRetries", []).append(dict(requested=n, reason=reason))
        if progress:
            progress(f"quad layout at {n} faces rejected ({reason})")
        if n >= cap:
            raise LayoutRejected(f"no topology-preserving quad layout through {n} faces ({reason})")
        n = min(4 * n, cap)


def _layout_rank(cage, topology, error):
    """A small feature can change genus below the p99 sampling share.
    Prefer the correct number of handles and bodies before form error.
    Checked against solid and toroidal cages, including both ways
    that a local change can add or remove a through hole."""
    if topology is None:
        return False, error
    euler = cage.n - len(cage.E) + len(cage.Q)
    return subd._genus(cage.n, cage.Q, euler) != topology, error


def _crease_lines(mesh, lines, size, tol):
    """The `lines` (points, closed, kind, radius, angle) a cage laid to the
    edge field `size` (subdsize.for_field's) is to carry as creases, as
    (points, closed) pairs: those marked creases, and those the field's own
    span along the line cannot carry smooth (featurelines.edge_kind at that
    span, where resurface asked it at the shortest span the box search
    lays; Instant Meshes lays the field's span over an edge, no shorter).
    Checked on tests/test_cage_growth.py's box (edges of 84-91 degrees
    read at 0-6 mm radius, a 2 mm tolerance): at the 16 mm shortest span a
    4 mm edge is missed by 0.41 mm smooth (a blend), at the 62 mm span of
    a 60-quad field by 3.84 smooth and 0.86 creased (an edge)."""
    from scipy.spatial import cKDTree

    from .featurelines import edge_kind

    if not lines:
        return []
    tree = cKDTree(np.asarray(mesh.vertices, float))
    out = []
    for ln in lines:
        P = np.asarray(_get(ln, "points"), float)
        if len(P) < 2:
            continue
        kind = _get(ln, "kind", "crease")
        if kind != "crease":
            ang = _get(ln, "angle", None)
            if ang is None or not np.isfinite(float(ang)):
                continue
            span = float(np.median(size["h"][tree.query(P)[1]]))
            kind = edge_kind(float(_get(ln, "radius", 0.0) or 0.0), float(ang), tol, span)
        if kind == "crease":
            out.append((P, bool(_get(ln, "closed", False))))
    return out


def _quad_route(mesh, tol, sigma, report, progress, symmetry=None, max_quads=None, draws=None, size=None, lines=None):
    """A subd.quad_cage laid coarse, star points cancelled, then grown by
    whichever of a split (every quad in four) and a fresh lay of as many
    quads measures closer.

    Instant Meshes' lay is a function of the geometry and a seed
    (subd._canonical), but a chaotic one: four seeds over the same sealed
    bodies at ~2000 quads gave 1.20-1.27 mm form error p99 (concept car),
    1.23-1.75 (Porsche Mission X), 2.09-2.78 (Tripo truck), and at ~470
    quads 3.7-14.6 mm on the car. One draw says as much about the seed as
    about the density, so each lay of the growing step is `draws` seeds
    (default DRAWS, run side by side on up to that many cores), each
    fitted and measured, the closest kept: the same mesh gives the same
    cage on every run and machine (the count of draws does not follow
    the cores). No rate is read from such scattered
    lays to decide split or lay (the rule this replaces split the Porsche
    to 3.16 mm where a fresh lay of its size gave 1.32): both are laid
    and measured. A split adds no star point but keeps the coarse lay's
    rounding of crisp edges; on those three bodies the best fresh lay of
    ~2000 quads was closer than every split of a ~470-quad lay (car 1.20
    vs 2.27-12.8, Porsche 1.23 vs 2.99-4.25, truck 2.09 vs 2.87-6.25).

    Fresh cages are laid first, each at the face count the h^4 law gives
    from the last fit (error ~ h^4 ~ faces^-2; at most four times the last
    count, up to a quarter of `max_quads`), then grown by the measured
    choice while that gets closer, up to `max_quads` (QUADS_DENSE: the fit
    and the patches of more quads do not fit in the minute). A cage
    without the mesh's handles (a spray bottle's grip is closed at 540
    quads and open at 1052) ranks below every cage with them
    (`_layout_rank`), so a split never stands in for a lost handle. The
    report says converged or not, the splits, the draws and whether the
    handles match.

    With a mirror plane in `symmetry` the cage is laid on one half and
    reflected (subd.mirrored_quad_cage), its star points cancelled on one
    side and reflected, and its fitted control points are averaged with
    their images, so the cage is exactly symmetric in that plane and says
    so (`cage.mirror`, `cage.mirrors`). Where the halves do not close as
    one cage at any density tried the plain cage is laid instead
    (report["mirrored"] False).

    `size` (subdsize.for_field's): the cage laid once to that edge field
    and fitted, no search: resurface's growth where a result missed
    (`resurface._grown`) sets the field from the misses it measured, and
    measures the result itself. Not mirrored: the field is the misses'.
    `size["seed"]` (default 0) seeds the lay, for a draw again at a size.
    The `lines` a span of the field cannot carry smooth (`_crease_lines`)
    are laid on the cage's edges as creases (subdcrease.lay_creases)."""
    import os

    from .pools import pool as threads
    from .subdcoarse import simplify

    cap = QUADS_DENSE if max_quads is None else max_quads
    k_draws = max(1, int(DRAWS if draws is None else draws))
    workers = max(1, min(k_draws, os.cpu_count() or 1))
    try:
        workers = max(1, min(workers, int(os.getenv("LOADPATH_THREADS", workers))))
    except ValueError:
        pass
    plane = next((s for s in (symmetry or []) if _get(s, "kind") == "mirror"), None)
    pp = pn = None
    if plane is not None:
        pp, pn = np.asarray(_get(plane, "point"), float), _unit(np.asarray(_get(plane, "normal"), float))

    ext = float(np.linalg.norm(mesh.extents))
    n = max(24, int(mesh.area / (ext / 8.0) ** 2))          # a first guess, only to be measured
    pool = subd._samples(mesh, POOL)
    order = np.random.default_rng(0).permutation(len(pool[0]))
    topology = None
    if mesh.is_watertight:
        parts = mesh.body_count
        topology = ((2 * parts - int(mesh.euler_number)) // 2, parts)

    def lay_one(n, seed, tries):
        if plane is not None:
            for f in tries:          # a hole the plane runs through closes at a nearby density
                try:
                    c0, m0 = subd.mirrored_quad_cage(mesh, int(n * f), pp, pn, cancel=True, seed=seed)
                except (ValueError, subd.CageTopologyError):
                    continue
                if topology is None or not _layout_rank(c0, topology, 0.0)[0]:
                    return c0, m0
                # the half-and-mirror lay bridged a handle: the plain lay is
                # taken where it keeps them (a Flipper hull's 12 mm gap: lost
                # mirrored, kept plain at 2000 quads), else the mirrored one
                try:
                    c1, _ = lay_one(n, seed, ())
                except subd.CageTopologyError:
                    return c0, m0
                return (c1, None) if not _layout_rank(c1, topology, 0.0)[0] else (c0, m0)
        c0 = subd.quad_cage(mesh, n, seed=seed)
        try:
            V, Q, _, _ = simplify(c0.V, c0.Q)
            c0 = subd.Cage(V, Q)
        except Exception:
            pass
        return c0, None

    def fit(c0, mir, level=LEVEL_S):
        k = order[:4 * len(c0.Q) * 4 ** level]
        c0, H = subd.fit_cage(c0, mesh, level=level, data=(pool[0][k], pool[1][k]))
        if mir is not None:
            # each control point and its image's reflection, averaged: on
            # the plane a vertex is its own image and lands on it exactly
            R = c0.V[mir] - 2.0 * ((c0.V[mir] - pp) @ pn)[:, None] * pn
            c0.V[:] = 0.5 * (c0.V + R)
        r, b2, _ = _form_error(H, c0.V, mesh, [((0, 1, 2), (1, 1, 1))], sigma)
        D = b2[H.G].mean(axis=(1, 2))
        return c0, float(np.sqrt(max(np.percentile(D, 99), 0.0))) * PROFILE

    def drawn(n, tries=(1.0, 1.08, 0.93, 1.25, 1.5), k_draws=1):
        """The closest of `k_draws` seeded lays of about `n` quads, fitted:
        (cage, mirror) with cage.error set. Where a full fit would draw
        on the whole sample pool (4 x 4^LEVEL_S points a quad, POOL in
        all: ~940 quads) the draws are ranked by a fit one level coarser
        (a quarter of the points, 2-3x faster) and only the closest is
        fitted at LEVEL_S: on the car, Porsche and truck at ~2000 quads it
        picked the draw the full fits pick, or one 0.05 mm (4%) behind it
        where the four were within 6%. Below that the full fits are cheap,
        and the coarse one misranks (a Flipper hull's 50-quad lays: level
        1 put a 2.81 mm draw ahead of a 2.42 one)."""
        coarse = k_draws > 1 and 4 * n * 4 ** LEVEL_S > POOL
        level = max(LEVEL_S - 1, 1) if coarse else LEVEL_S

        def one(seed):
            try:
                c0, m0 = lay_one(n, seed, tries)
            except subd.CageTopologyError as exc:
                return exc
            c0, e0 = fit(c0, m0, level)
            c0.error = e0
            return c0, m0
        if workers == 1:
            got = [one(seed) for seed in range(k_draws)]
        else:
            # A fit can follow a parallel mesh check in the same process.
            # GNU OpenMP aborts on fork after it has started a thread team.
            # Use the thread-safe Instant Meshes wrapper on all platforms,
            # preserving seed order and keeping this draw local to its job.
            # pools.pool runs them one at a time under numba's workqueue
            # layer, which aborts on two draws in parallel kernels at once.
            with threads(workers) as ex:
                got = list(ex.map(one, range(k_draws)))
        ok = [g for g in got if not isinstance(g, Exception)]
        if not ok:
            raise got[0]
        c0, m0 = min(ok, key=lambda g: _layout_rank(g[0], topology, g[0].error))
        if level != LEVEL_S:
            c0, c0.error = fit(c0, m0)
        return c0, m0

    if size is not None:
        from . import subdsize
        from .subdcrease import lay_creases, network

        edges = _crease_lines(mesh, lines, size, tol)
        c0 = crep = None
        for f in (1.0, 1.08, 0.93, 1.17):          # a torn extraction at this density: nudge it, as lay_one does
            nf = int(size["faces"] * f)
            hf = float(np.sqrt(mesh.area / nf))
            try:
                # with lines to carry, the quads' field turned along the skin's edges sharper than a face of
                # the mean width rounds within the tolerance (subd.surface_mesh's rule)
                c1 = subdsize.lay(mesh, size, nf, crease=np.degrees(8.0 * tol / hf) if edges else None,
                                  seed=int(size.get("seed", 0)))
            except (ValueError, subd.CageTopologyError) as exc:
                if progress:
                    progress(f"sized quad layout at {nf} faces: {exc}; retrying")
                continue
            if not edges:
                try:
                    V, Q, _, _ = simplify(c1.V, c1.Q)
                    c1 = subd.Cage(V, Q)
                except Exception:
                    pass
                c0 = c1
                break
            # the lines laid on the cage's edges (no star points cancelled first: that moves the rows off
            # them); Instant Meshes' rows fall differently a few per cent off, so the densities are tried
            # until nearly all the length is laid (subd.CREASES_LAID), the lay that lays most kept
            hc = float(np.sqrt(mesh.area / len(c1.Q)))
            c1, r1 = lay_creases(c1, mesh, tol, h=hc, progress=progress, lines=network(edges, 0.5 * hc))
            if crep is None or r1["takenLength"] > crep["takenLength"]:
                c0, crep = c1, r1
            if r1["takenLength"] >= subd.CREASES_LAID * r1["length"]:
                break
        if c0 is None:
            raise LayoutRejected(f"no quad layout to the edge field ({size['faces']} faces)")
        c0, e = fit(c0, None)
        if progress:
            progress(f"sparse cage (quad_cage route) laid to the edge field: {len(c0.Q)} quads, form error {e:.3f} mm"
                     + (f", {crep['takenLength']:.0f} of {crep['length']:.0f} mm of sharp edge laid as creases"
                        if crep else ""))
        same = not _layout_rank(c0, topology, e)[0] if topology is not None else None
        c0.mirror, c0.mirrors = None, []
        report.update(route="quad_cage", formError=e, converged=e <= tol and same is not False, mirrored=False,
                      splits=0, draws=1, handles=same, sized=int(size["faces"]), seed=int(size.get("seed", 0)),
                      creases=None if crep is None else dict(lines=crep["lines"], taken=crep["taken"],
                                                             length=round(crep["length"], 1),
                                                             laid=round(crep["takenLength"], 1)))
        return c0

    rank = None
    splits = 0
    cage = mir = e = None
    asked = n
    for rnd in range(6):
        # The first guess is only measured, not worth five mirror lays.
        # (drawn like the growing step's: where no denser lay keeps the
        # handles, the first one is the cage, a Flipper hull's 62 or 50
        # quads by which single draw came: 2.25 or 2.81 mm)
        proposal = drawn if rnd else lambda count: drawn(count, (1.0,), k_draws=k_draws)
        c0, m0, n = _recover_layout(mesh, proposal, n, cap, report, progress)
        e0 = c0.error
        if progress:
            progress(f"sparse cage (quad_cage route) lay {rnd}: {len(c0.Q)} quads, form error {e0:.3f} mm")
        proposed = _layout_rank(c0, topology, e0)
        if rank is not None and rank <= proposed:
            if not rank[0]:
                break               # a denser lay that is no closer: keep the one before
            # Without the mesh's handles no error says how close: a lay that bridges
            # a gap misses its walls by the gap (a Flipper hull filled to its one
            # 12 mm gap: 2.3 mm at 57 quads, 8.1 at 133, genus 1 and within the
            # noise only at ~2000). Denser, keeping the best so far, to the cap.
            asked = n
            if n >= cap // 4:
                break
            n = min(4 * n, cap // 4)
            continue
        cage, mir, e, asked, rank = c0, m0, e0, n, proposed
        if e <= tol or n >= cap // 4:
            break
        # the law's step, at most four times the quads and room left to grow
        n = min(int(np.ceil(len(c0.Q) * np.sqrt(e / tol))), 4 * len(c0.Q), cap // 4)
    while (e > tol or rank[0]) and asked < cap:
        # grow: a split and a fresh lay of as many quads, the closer kept
        # (by the count asked: Instant Meshes lays about it, 540 or 704 for 500)
        n = min(4 * asked, cap)
        if 2 * n < 3 * asked:
            break                   # a step too small to tell from the draws' own scatter
        cands = []
        if not rank[0] and 4 * asked <= cap:
            try:
                c0, m0 = _split(cage, mir, pp, pn)
                c0, e0 = fit(c0, m0)
                cands.append((_layout_rank(c0, topology, e0), 0, c0, m0, e0, "split"))
            except ValueError:
                pass
        try:
            c0, m0, n = _recover_layout(mesh, lambda count: drawn(count, k_draws=k_draws), n, cap, report, progress)
            cands.append((_layout_rank(c0, topology, c0.error), 1, c0, m0, c0.error, "lay"))
        except (subd.CageTopologyError, LayoutRejected):
            pass
        if not cands:
            break
        proposed, _, c0, m0, e0, how = min(cands, key=lambda c: (c[0], c[1]))
        if progress:
            progress(f"sparse cage (quad_cage route) {how} at {n}: {len(c0.Q)} quads, form error {e0:.3f} mm")
        if rank <= proposed:
            if rank[0]:
                asked = n           # handles still lost: denser yet (above), the best kept
                continue
            break
        cage, mir, e, asked, rank = c0, m0, e0, n, proposed
        splits += how == "split"
    cage.mirror, cage.mirrors = None, []
    if mir is not None:
        cage.mirror, cage.mirrors = mir, [{"point": pp, "normal": pn, "index": mir}]
    same = not _layout_rank(cage, topology, e)[0] if topology is not None else None
    report.update(route="quad_cage", formError=e, converged=e <= tol and same is not False,
                  mirrored=mir is not None, splits=splits, draws=k_draws, handles=same)
    return cage


def sparse_cage(mesh, tolerance, symmetry=None, lines=None, families=None, sigma=None, max_rounds=16, progress=None,
                max_quads=QUADS, route="auto", fallback=None, size=None):
    """An all-quad Catmull-Clark control cage over `mesh` (trimesh, mm)
    with the fewest quads whose fitted limit surface carries the form
    within `tolerance` mm (the estimated form error of every face, lumps
    taken out by the symmetry's redundancy: see the module docstring).

    `symmetry`: objects (or dicts) with kind "mirror" | "axis", point,
    normal (the axis direction for "axis"). The cage is exactly symmetric
    in every mirror plane given (mutually perpendicular ones), and for an
    axis its loops are parallels and meridians, the cage symmetric in four
    planes through the axis. `lines`: feature polylines (points, closed,
    kind "crease" | "ridge"); the cube's edge loops are laid on the ones
    that run along them and "crease" ones tagged sharp. `families` is
    accepted for the pipeline's sake and not used yet. `sigma`: the lump
    RMS (mm) when there is no symmetry to measure it from. `max_quads`:
    the search lays no cage with more quads (None: no limit). `route`:
    "auto" (the box route, the quad_cage route where the box does not
    apply) or "quad_cage" (that route only, `fallback` the reason the
    report gives: resurface asks for it when the box cage's result lost
    the source's shape). `size`: with route "quad_cage", the cage laid to
    that edge field (subdsize.for_field) and no search (`_quad_route`).

    Returns a subd.Cage, its control points fitted to the mesh (group
    average of a plain subd.fit_cage), with `cage.mirror` ((n,) vertex
    index of each vertex's image in the first mirror plane, itself on the
    plane; None without symmetry), `cage.mirrors` ([{point, normal,
    index}], every plane of symmetry) and `cage.report` (route "box" or
    "quad_cage" with `fallback` saying why, quads, stars, knots, sigma,
    formError, facesOver, converged, stopped, unaligned lines, dropped
    shells, fits, seconds)."""
    if route not in ("auto", "quad_cage"):
        raise ValueError(f"route is 'auto' or 'quad_cage', not {route!r}")
    t0 = time.time()
    report = {}
    try:
        if route == "quad_cage":
            raise _NoLayout(fallback or "asked for")
        cage = _box_route(mesh, float(tolerance), symmetry, lines, sigma, max_rounds, report, progress, max_quads)
    except _NoLayout as e:
        report["fallback"] = str(e)
        cage = _quad_route(mesh, float(tolerance), sigma, report, progress, symmetry, size=size if route == "quad_cage" else None,
                           lines=lines)
    report.update(quads=int(len(cage.Q)), stars=int((cage.valence != 4).sum()), tolerance=float(tolerance),
                  seconds=round(time.time() - t0, 2))
    cage.report = report
    return cage
