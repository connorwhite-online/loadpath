"""Body and attached parts of one fused solid: `loadpath resurface --body`.

A generated vehicle or product (Tripo, Meshy) comes as ONE skin: the body
a designer would surface (hood, roof, sides, fenders as one theme surface)
with its wheels, roof rack, mirrors and handles melted onto it. A single
sparse surface fitted to all of it webs them together. This module tells
them apart on the solid's distance field and hands back the body alone.

What a part is. Roll a ball of radius r INSIDE the solid (a morphological
opening). Where the solid is thinner than 2 r the ball does not fit, and
where a neck thinner than 2 r joins two thick pieces the ball cannot pass:
the reach of the ball from the solid's thickest piece (the largest piece
of the erosion, dilated back) is the body at scale r, and the rest is the
residue. The residue is of two kinds:

- rounding: the ball also misses every convex edge and corner of the body.
  At an edge of dihedral angle t that sliver stands r (1 / sin(t/2) - 1)
  off the opening (0.41 r at a right angle, r only under 60 degrees) and
  its volume grows as r^2 (r^3 at a corner);
- parts: a rail, a mirror, a wheel on its hub stands further off the
  opening than the ball's own radius, and once the ball is too large to
  enter it, a larger ball removes the same thing: its volume does not
  grow with r at all.

So, on a ladder of radii a factor sqrt 2 apart from 1.5 grid pitches up,
the detail at r is the residue within reach (r) of a point of it that
stands more than r off the opening, and a connected piece of detail is a
PART when the detail an octave up (2 r) that overlaps it has less than
twice its volume: growth exponent under 1, between a part's 0 and a
sliver's 2. And a part leaves the body at a re-entrant root: on most of
the rim where it meets the body the skin turns inward more sharply than
the ball that found it (the field's Laplacian under -1 / r). A fender
skirt over a wheel arch is thin and stable too, but it carries the body's
own surface on with no crease, and stays (measured on the SUV: wheels and
mirrors -1.0 to -1.7 per node at the median of the rim, the rear fender
skirts and the suspension lugs -0.01 to -0.02, bound -0.06 to -0.33).
No size is given by hand; a part is taken at the smallest ball that finds
it (which takes least of the body with it), the larger balls then read
the solid without it, and the ladder ends where the octave above leaves
no core, so the body's own limbs (a hood off a cabin) are never tested.

Where a part came off, the body is closed by the ball's own surface (the
opening at that r): the least that can be said of what was behind it.
Everywhere else the field is the solid's, untouched.

Assumed: the solid is one piece and the body is its thickest piece. A
part thicker than the body's own walls joined by a broad root (a fender
flare, a bumper, a spare wheel flat on a tailgate) is body. Under 3
pitches of ball the root cannot be read on the grid and stability alone
decides. Checked against (tests/test_bodyparts.py): a
box with a rack of thin rails on posts and four wheel cylinders on hubs
in arches gives the rack and the four wheels as parts and the box back
within a pitch away from the roots; a plain rounded box and a box with a
thick limb (an L) give no parts. Measured on a real Tripo SUV (1.48M
triangles, 500 mm): docs/RESURFACE.md, "Body and parts".
"""
import numpy as np

from . import edtjit

FIRST = 1.5             # pitches: the smallest ball the grid can tell from a node (envelope.LADDER starts there too)
RESOLVED = 3.0          # pitches: a root under 6 nodes across is narrower than two Laplacian stencils (3 nodes each) side by side
STEP = np.sqrt(2.0)     # ladder ratio: two rungs to the octave the stability test spans


def _open(Din, ins, r):
    """The opening of the solid at r pitches, read from its thickest piece: (detail, off), detail the
    residue within reach of a point standing more than r off the opening, `off` the distance of every
    node outside the opening to it (pitches, negative inside it), or None when no ball of r fits."""
    from scipy import ndimage

    core = Din > r
    if not core.any():
        return None
    lab, k = ndimage.label(core)
    if k > 1:
        n = np.bincount(lab.ravel())
        n[0] = 0
        core = lab == int(np.argmax(n))
    # (r + 1/2: the core's nodes are those past r, half a pitch past it on average; envelope._ball)
    off = edtjit.distance(core) - (r + 0.5)
    seeds = ins & (off > r)
    if not seeds.any():
        return np.zeros(ins.shape, bool), off.astype(np.float32)
    detail = ins & (off > 0) & (edtjit.distance(seeds) <= r + 1.0)
    return detail, off.astype(np.float32)


def split(F, lo, pitch, progress=None):
    """Body and parts of the solid F < 0 (a distance field on the grid lo + pitch * (i, j, k), mm:
    `envelope.seal`'s or `solid`'s). Returns (Fb, labels, parts): Fb the body's field (F where nothing
    came off, the ball's surface across a part's root), labels an int16 grid (0, or 1 + the index of the
    part the node belonged to, one node of margin round each part), parts a list of {radius (mm, the
    ball that found it), volume (mm^3), share (of the solid's volume), lo, hi (bounding box, mm), centre,
    axis (unit, the direction of its least or greatest spread, whichever stands alone), kind}.
    kind: "revolution" when a quarter turn about `axis` leaves the part on itself to within the nodes at
    its surface (a wheel, a knob), else "part"."""
    from scipy import ndimage

    F = np.asarray(F, float)
    Fb = F.copy()
    ins = F < 0
    vol = float(ins.sum())
    Din = edtjit.distance(~ins)
    rmax = float(Din.max())
    rungs, r = [], FIRST
    while r < rmax:
        rungs.append(r)
        r *= STEP
    got = {}

    def rung(i):
        if i not in got:
            got[i] = _open(Din, ins, rungs[i]) if i < len(rungs) else None
        return got[i]

    box = np.ones((3, 3, 3), bool)
    labels = np.zeros(ins.shape, np.int16)
    parts = []
    for i in range(len(rungs)):
        up = rung(i + 2)
        if up is None or rung(i) is None:
            break
        D, off = rung(i)
        got.pop(i, None)
        ok = []
        if D.any() and up[0].any():
            lab, k = ndimage.label(D)
            lab2, _ = ndimage.label(up[0])
            n1 = np.bincount(lab.ravel(), minlength=k + 1)
            n2 = np.bincount(lab2.ravel())
            # the detail an octave up that overlaps each piece
            pair = np.unique(np.stack([lab[D], lab2[D]], 1), axis=0)
            pair = pair[pair[:, 1] > 0]
            v2 = np.bincount(pair[:, 0], weights=n2[pair[:, 1]], minlength=k + 1)
            ok = np.flatnonzero((v2 > 0) & (v2 < 2.0 * n1))
            ok = ok[ok > 0]
            if progress:
                progress(f"body: ball {rungs[i] * pitch:.2f} mm, {k} pieces of detail ({D.sum() / vol:.2%} of the solid), "
                         f"{len(ok)} of them parts")
        if not len(ok):
            continue
        objs = ndimage.find_objects(lab)
        n0 = len(parts)
        for j in ok:
            c = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in objs[j - 1])
            P = lab[c] == j
            halo = ndimage.binary_dilation(P, box)
            # the root is re-entrant: where the part leaves the body the skin turns inward more sharply
            # than the ball that found it (the field's Laplacian is the skin's curvature, 0 on a flat,
            # under -1 / r in a crease tighter than r), on most of the way round. A skirt that carries the
            # body's own surface on (a fender over a wheel arch) has no crease on that side. Read where
            # the ball is RESOLVED pitches or more; below, the part itself is inside the stencil.
            rim = halo & ~P & (np.abs(Fb[c]) < 1.5 * pitch) & ndimage.binary_dilation(ins[c] & ~D[c], box)
            bend = ndimage.laplace(Fb[c])[rim] * pitch
            if rungs[i] >= RESOLVED and (not len(bend) or np.median(bend) >= -1.0 / rungs[i]):
                continue
            # the root: the ball's surface, a node round the part (the slivers beside it go with it)
            Fb[c] = np.where(ndimage.binary_dilation(halo, box), np.maximum(Fb[c], off[c] * pitch), Fb[c])
            labels[c][halo & (labels[c] == 0)] = len(parts) + 1
            idx = np.argwhere(P) + [s.start for s in c]
            parts.append(dict(radius=float(rungs[i] * pitch), volume=float(len(idx) * pitch ** 3), share=float(len(idx) / vol),
                              **_shape(idx, lo, pitch)))
        if progress:
            progress(f"body: {len(parts) - n0} of them leave the body at a re-entrant root")
        if len(parts) == n0:
            continue
        # the larger balls read the solid these parts have left (what stood behind a wheel is then a
        # protrusion of its own, not a fringe of the wheel)
        ins = _largest(Fb < 0)
        Din = edtjit.distance(~ins)
        got.clear()
    # one body: its largest piece, no node on the skin itself
    keep = _largest(Fb < 0)
    Fb[(Fb < 0) & ~keep] = np.abs(Fb[(Fb < 0) & ~keep])
    tiny = np.abs(Fb) < 1e-3 * pitch
    Fb[tiny] = np.where(F[tiny] < 0, -1e-3, 1e-3) * pitch
    return Fb, labels, parts


def _largest(inside):
    from scipy import ndimage

    lab, k = ndimage.label(inside)
    if k <= 1:
        return inside
    n = np.bincount(lab.ravel())
    n[0] = 0
    return lab == int(np.argmax(n))


def _shape(idx, lo, pitch):
    """Bounding box, centre, axis and kind of a part from its nodes `idx`."""
    X = idx * pitch + np.asarray(lo, float)
    c = X.mean(0)
    out = dict(lo=X.min(0).tolist(), hi=X.max(0).tolist(), centre=c.tolist())
    if len(X) < 8:
        return dict(out, axis=[0.0, 0.0, 1.0], kind="part", turn=0.0)
    w, U = np.linalg.eigh(np.cov((X - c).T))
    # the axis of a body of revolution is the direction whose spread differs from the other two
    a = U[:, 0] if (w[1] - w[0]) > (w[2] - w[1]) else U[:, 2]
    Y = X - c
    z = Y @ a
    rho = np.linalg.norm(Y - np.outer(z, a), axis=1)
    # rings about the axis, a pitch square in section: a revolution fills each ring it enters
    iz = np.rint(z / pitch).astype(int)
    ir = np.floor(rho / pitch).astype(int)
    key = (iz - iz.min()) * (ir.max() + 1) + ir
    u, n = np.unique(key, return_counts=True)
    full = np.pi * (2.0 * (u % (ir.max() + 1)) + 1.0)          # nodes in a whole ring: pi ((k + 1)^2 - k^2)
    on = n > 0.5 * full
    turn = float(n[on].sum() / max(np.maximum(full[on], n[on]).sum() + n[~on].sum(), 1.0))
    # what the grid alone costs a true revolution: the nodes at its surface fall in or out of a ring by
    # chance, so the overlap is no better than the share of the part more than a node under its surface
    m = np.zeros(tuple(np.ptp(idx, axis=0) + 3), bool)
    m[tuple((idx - idx.min(0) + 1).T)] = True
    deep = float((edtjit.distance(~m)[m] > 1.5).mean())
    return dict(out, axis=a.tolist(), turn=turn, deep=deep, kind="revolution" if turn >= deep > 0 else "part")


def assign(X, labels, lo, pitch):
    """The part each point of X belongs to (index into `split`'s parts, -1: the body), by the label of
    its nearest node."""
    ijk = np.rint((np.asarray(X, float) - np.asarray(lo, float)) / pitch).astype(int)
    ok = ((ijk >= 0) & (ijk < np.array(labels.shape))).all(1)
    out = np.full(len(ijk), -1, int)
    out[ok] = labels[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]].astype(int) - 1
    return out


def solid(vertices, faces, pitch=None, n=30000, share=0.01):
    """The solid a nearly closed mesh bounds, with no ball: (F, lo, pitch, report), F the signed distance
    (mm, negative inside) on the grid lo + pitch * (i, j, k); inside is where the generalized winding
    number (libigl; Jacobson et al. 2013) is over a half. A generated mesh is one skin with a few open or
    doubled edges and parts that run into each other (the Tripo SUV: 2 open and 2 tripled edges in 2.2
    million, Euler -77): `envelope.parts` rightly does not call it closed, and a ball rolled round it
    fills the gap under a roof rack, but its winding number is 0 or 1 to the last node. report:
    {ambiguous (share of the nodes beside the surface whose winding is further than a quarter from a
    whole number: 0 for a skin that bounds a solid, large for open panels), lostP99, lostRms (mm: the
    source's samples off the skin, `envelope._lost`), pitch}. The caller decides from those whether this
    is the mesh's solid. The distance is exact (closest points on the triangles) at the nodes within
    two of a change of side, the grid's transform beyond; interior faces (a wheel run into the body)
    change no side and so leave no mark."""
    import igl
    import trimesh
    from scipy import ndimage

    from . import envelope as E

    V = np.asarray(vertices, float)
    Fa = np.asarray(faces, np.int64)
    pitch = float(pitch) if pitch else float(np.ptp(V, axis=0).max()) / 300.0
    P = E._samples(V, Fa, pitch / 3.0)
    g = E._Grid(P, pitch, P.min(0) - 0.37 * pitch, 3.0)
    band = g.D <= 2.1                       # envelope._union: every node beside a crossing of the surface is in it
    lab, k = ndimage.label(~band)
    first = np.unique(lab.ravel(), return_index=True)
    reps = np.stack(np.unravel_index(first[1][first[0] > 0], lab.shape), 1)
    near = np.argwhere(band)
    w = np.asarray(igl.fast_winding_number(V, Fa, np.concatenate([near, reps]) * pitch + g.lo))
    inside = np.zeros(lab.shape, bool)
    inside[near[:, 0], near[:, 1], near[:, 2]] = w[:len(near)] > 0.5
    region = np.zeros(k + 1, bool)
    region[1:] = w[len(near):] > 0.5
    inside |= region[lab]
    inside = E._outer(inside)
    inside = _largest(inside)
    F = (edtjit.distance(inside) - edtjit.distance(~inside)) * pitch
    F -= np.sign(F) * 0.5 * pitch
    edge = np.abs(F) < 2.5 * pitch           # within two nodes of a change of side, by the transform
    e = edge[near[:, 0], near[:, 1], near[:, 2]]
    q = near[e]
    d = np.sqrt(igl.point_mesh_squared_distance(q * pitch + g.lo, V, Fa)[0])
    d = np.maximum(d, 1e-3 * pitch)         # no node on the skin itself (a zero at a node marches to a pinched vertex)
    F[q[:, 0], q[:, 1], q[:, 2]] = np.where(inside[q[:, 0], q[:, 1], q[:, 2]], -d, d)
    X = np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(V, Fa, process=False), int(n), seed=0)[0], float)
    p99, rms, _ = E._lost(F, g.lo, pitch, X, pitch, share)
    wn = w[:len(near)]
    return F, g.lo, pitch, dict(ambiguous=float((np.abs(wn - np.rint(wn)) > 0.25).mean()), lostP99=p99, lostRms=rms, pitch=pitch)


def close_handles(F, pitch):
    """A solid's field with its handles filled by the smallest ball that makes it one skin of genus 0
    (`envelope.LADDER`, rolled round the outside as `envelope._ball` does), where only the gaps whose
    filling changes the skin's topology are filled (a tow-hook eye, a slot through a bumper), not every
    groove the ball bridges: (F, radius in mm or 0.0 when the solid is genus 0 already, None when no ball
    on the ladder closes it; Euler number after)."""
    from scipy import ndimage

    from . import envelope as E

    e0 = E._euler(F)
    if e0 == 2:
        return F, 0.0, 2
    ins = F < 0
    box = np.ones((3, 3, 3), bool)
    for r in E.LADDER:
        pad = int(np.ceil(r)) + 3           # room for the ball outside the grid, no more
        insp = np.pad(ins, pad)
        lab, _ = ndimage.label(edtjit.distance(insp) > r)
        dc = edtjit.distance(lab == lab[0, 0, 0])
        closed = dc > r + 0.5
        if E._topology(closed) != (1, 2):
            continue
        new = (closed & ~insp)[pad:-pad, pad:-pad, pad:-pad]
        fill = ((r + 0.5 - dc) * pitch)[pad:-pad, pad:-pad, pad:-pad]
        lab, k = ndimage.label(new)
        G = F.copy()
        for j, sl in enumerate(ndimage.find_objects(lab), 1):
            c = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
            P = lab[c] == j
            if E._topology(ins[c]) != E._topology(ins[c] | P):
                G[c] = np.where(ndimage.binary_dilation(P, box), np.minimum(G[c], fill[c]), G[c])
        e = _tidy(G, pitch)
        if e != 2:                          # gaps that only close together: every gap the ball bridges
            G = np.where(ndimage.binary_dilation(new, box), np.minimum(F, fill), F)
            e = _tidy(G, pitch)
        return G, float(r * pitch), int(e)
    return F, None, int(e0)


def _tidy(G, pitch):
    """Field G made one skin in place (voids a fill enclosed are solid, a piece it cut off is dropped, no
    node on the skin itself); its Euler number."""
    from . import envelope as E

    ins = G < 0
    void = E._outer(ins) & ~ins
    G[void] = -np.maximum(np.abs(G[void]), 1e-3 * pitch)
    off = (G < 0) & ~_largest(G < 0)
    G[off] = np.abs(G[off])
    tiny = np.abs(G) < 1e-3 * pitch
    G[tiny] = np.where(G[tiny] < 0, -1e-3, 1e-3) * pitch
    return E._euler(G)


def body(vertices, faces, pitch=None, limit=None, progress=None, seal=None):
    """The body of a fused mesh as one closed skin, and its parts. Returns a dict: mesh (trimesh, the
    body), F, lo, pitch (its field), labels (`split`), parts (`split`'s, each with "area": its share of
    the source's surface samples), report {solid: "winding" | "seal", kept, lostP99 (mm, the whole
    source off the solid before anything came off), closing (mm: the ball that filled the body's
    handles, 0.0 none needed, None: none closes it), euler, genus, seal (envelope.seal's report when the
    ball was needed)}.

    The solid: the mesh's own by winding number (`solid`) when that keeps the source within `limit` mm
    at its 99th percentile (`envelope.seal`'s test; with no limit, when no node's winding is
    ambiguous); otherwise `envelope.seal`'s skin (panels with gaps), whose verdict `kept` is passed on.
    `seal`: envelope.seal's own (F, lo, pitch, report) if the caller has it already."""
    import trimesh

    from . import envelope as E
    from .benchmarks.generated import _march

    V = np.asarray(vertices, float)
    Fa = np.asarray(faces, np.int64)
    rep = {}
    if seal is None:
        try:
            F, lo, pitch_, srep = solid(V, Fa, pitch)
            ok = srep["lostP99"] <= limit if limit is not None else srep["ambiguous"] == 0.0
        except ImportError:
            ok = False
        if ok:
            rep = dict(solid="winding", kept=True, lostP99=srep["lostP99"], ambiguous=srep["ambiguous"])
            if progress:
                progress(f"body: the mesh bounds a solid as it is (winding number; the source's p99 {srep['lostP99']:.2f} mm off it)")
        else:
            seal = E.seal(V, Fa, pitch, limit, progress=progress)
    if seal is not None:
        F, lo, pitch_, srep = seal
        rep = dict(solid="seal", kept=bool(srep["kept"]), lostP99=srep["lostP99"], seal=srep)
    pitch = pitch_
    Fb, labels, parts = split(F, lo, pitch, progress)
    Fb, closing, euler = close_handles(Fb, pitch)
    X = np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(V, Fa, process=False), 30000, seed=0)[0], float)
    a = np.bincount(assign(X, labels, lo, pitch) + 1, minlength=len(parts) + 1) / float(len(X))
    for p, s in zip(parts, a[1:]):
        p["area"] = float(s)
    m = _march(Fb, lo, pitch)
    rep.update(closing=closing, euler=int(euler), genus=int((2 - euler) // 2), parts=len(parts),
               partsVolume=float(sum(p["share"] for p in parts)), partsArea=float(a[1:].sum()))
    if progress:
        progress(f"body: {len(parts)} parts off ({rep['partsVolume']:.1%} of the volume, {rep['partsArea']:.1%} of the surface), "
                 f"body genus {rep['genus']}" + (f" after a {closing:.2f} mm ball closed its handles" if closing else ""))
    return dict(mesh=m, F=Fb, lo=lo, pitch=pitch, labels=labels, parts=parts, report=rep)
