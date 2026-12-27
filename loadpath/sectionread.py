"""What the section carries where the stress itself is left out of the peak.

The checks leave out the stress within a band of every load and support
(study.contact_band): nearer, the peak belongs to the idealized edge of a
rigid clamp or patch. But the band took the whole stress out, not only the
peak. A shelf loaded over its whole top lies inside the load's band from end
to end, so its root was never read: a 5 mm PLA cantilever at 82 MPa of
bending (6 M / b t^2) passed at a safety factor of 1.24 on the 17 MPa of the
back plate behind it (loadpath/evals/survive/cantilever_check.py).

What a contact makes and what the section has to carry are told apart the way
pressure-vessel practice does it, by linearizing the stress along a line
through the thickness (ASME BPVC VIII-2, Annex 5-A):

- the mean (membrane) and the linear part (bending) balance the force and the
  moment the section passes on. They do not depend on how the contact is
  idealized, and they do not grow with the mesh;
- what is left over, the peak, balances to nothing over the section. That is
  the contact's own, and it stays left out.

The linear part is kept for the stresses that lie in the surface alone. The
ones that act on it (the normal stress and the shears along the line) are the
surface's own traction there, nothing or what is applied, so only their mean
counts (the same annex, 5-A.4.1.2). Extrapolated too, the shear a clamp puts
round the foot of a pushed boss, which balances to nothing across it, read as
a load on the layer bond.

Beside a support the same is read. The check holds a face rigid, and that
face also stops the part narrowing under its own pull; but so does any body it
is fixed to. A bar grown out of a block of its own material, and a plate on
bosses of it instead of on rigid washers, read within 8% of the rigid ones
right beside the support (2026-12-26: 5 and 10 mm bars bent and pulled, a 6 mm
plate on two bolts), and by hand's 6 M / b t^2 to the same.

The layer bond is the exception. That squeeze lies along the support and
carries nothing into it, yet in a flat-printed bar held at its end it pulls
the layers apart where the load does not. How much of it a real joint makes
depends on how the part is fixed (glued or only clamped), which the study does
not say. So near a support the bond is read twice: `bond` keeps the pull into
the support, d (d . sigma . d) d with d the way from the nearest held point,
which has to be there for the load to be carried and is what the safety
factor counts; `short` without it is the most the fixing can add, and the
check reports a part that only passes without it as uncertain.

So a node in the band is read as the linear part of the stress along the
inward normal, fitted over a core of the material's own averaging radius, by
least squares (ASME's two integrals are the same fit). The read is made
3/8 r below the surface, r the averaging length and at most 4/9 of the
thickness: the support a stress gradient gives a surface fibre, exactly what
crosscheck._averaged_stress reads on a linear field, so a section reads one
number inside the band and outside it. No constant here is fitted to a case.

A stress field that is linear through the thickness is read exactly,
whatever the angle of the line. A line down a long member (the end face of a
plate) says little, but the plate's own faces have lines across it.

Checked against beam theory in tests/test_sectionread.py. Units: mm, MPa.
"""
from __future__ import annotations

import numpy as np

from .reading import SECTION_SHARE, Frames

__all__ = ["SectionRead", "unread_note"]

# a surface point reads a linear field this share of the averaging radius
# below the surface: the centroid of a half ball
_CENTROID = 3.0 / 8.0
# lines whose pairs are gathered together
_BATCH = 2048


class SectionRead:
    """The linearized reading at the surface nodes among `idx` of `pts`.

    `samples` (n, 3) are points of the material with volumes `w`, `cell` their
    spacing, `short` the radius stress is averaged over and `reach` the long
    reading's length (reading.Wide), when there is one. `has` marks the nodes
    read; the rest of `idx` (inside the part, where a linear stress is below
    one of its ends) stay left out. `held` (m, 3) are the
    supports' held points: within `near_held` of one the layer bond counts the
    pull into the support alone (above), and nothing on the support itself.
    `normals` (len(idx), 3) are the inward unit normals where the surface is known; else the fill's gradient
    gives them, which is some 20 degrees rough at a corner."""

    def __init__(self, pts, idx, samples, w, cell: float, short: float, reach: float | None = None,
                 frames: Frames | None = None, held=None, near_held: float = 0.0, normals=None):
        import scipy.sparse as sp
        from scipy.spatial import cKDTree

        pts = np.asarray(pts, float)
        idx = np.asarray(idx, int)
        samples = np.asarray(samples, float)
        w = np.asarray(w, float)
        self.has = np.zeros(len(pts), bool)
        self.nodes = np.zeros(0, int)
        self.thickness = np.zeros(0)
        # rows (nodes, samples): the mean over the thickness and the first moment about it, in one precision that
        # holds their sums to 1e-7 (a mesh at 0.8 mm keeps 1e8 numbers), and what a node's moment adds at the
        # depth read, over the long length and over the short
        self.mean = self.moment = sp.csr_matrix((0, len(samples)), dtype=np.float32)
        self.gain = self.gain_short = np.zeros(0)
        # per node, the part of the linear stress that lies in the surface (6, 6)
        self.inplane = np.zeros((0, 6, 6))
        self.of_bond = None            # (nodes, 6, 6): what of the tensor the layer bond counts, None for all of it
        self.at_support = np.zeros(0, bool)
        if not len(idx) or not len(samples):
            return
        fr = frames if frames is not None else Frames(samples, w, cell, 2.0 * cell)
        p0, normal, depth, ok = _lines(fr, pts[idx], None if normals is None else np.asarray(normals, float))
        idx, p0, normal, depth = idx[ok], p0[ok], normal[ok], depth[ok]
        core = max(float(short), 0.87 * float(cell))   # (half a cell's diagonal: a core that holds a sample at every depth)
        tree = cKDTree(samples)
        parts, kept = [], []
        for a in range(0, len(idx), _BATCH):
            sl = slice(a, a + _BATCH)
            *r, k = _fit(tree, samples, w, p0[sl], normal[sl], depth[sl], core, float(short), reach)
            parts.append(r)
            kept.append(k)
        if not parts:
            return
        kept = np.concatenate(kept)
        self.nodes = idx[kept]
        mean, moment, gain, short_ = zip(*parts)
        del parts
        self.mean = sp.vstack(mean, format="csr")[kept]
        del mean
        self.moment = sp.vstack(moment, format="csr")[kept]
        del moment
        self.gain, self.gain_short = np.concatenate(gain)[kept], np.concatenate(short_)[kept]
        self.inplane = _inplane(normal[kept])
        self.thickness = depth[kept]
        self.at_support = np.zeros(len(self.nodes), bool)
        if held is not None and len(held):
            held = np.asarray(held, float)
            dist, j = cKDTree(held).query(pts[self.nodes])
            self.at_support = dist < near_held
            if self.at_support.any():
                d = (pts[self.nodes] - held[j]) / np.maximum(dist, 1e-12)[:, None]
                d[dist < 0.5 * float(cell)] = 0.0
                self.of_bond = np.broadcast_to(np.eye(6), (len(d), 6, 6)).copy()
                self.of_bond[self.at_support] = _along(d[self.at_support])
        self.has[self.nodes] = True

    def __call__(self, sample_sig, short: bool = False):
        """(len(nodes), 6): the tensors at `nodes`."""
        lin = np.asarray(self.moment @ sample_sig) * (self.gain_short if short else self.gain)[:, None]
        return np.asarray(self.mean @ sample_sig) + np.einsum("nij,nj->ni", self.inplane, lin)

    def bond(self, tensors):
        """What the layer bond counts of `tensors` (len(nodes), 6) read at `nodes`."""
        return tensors if self.of_bond is None else np.einsum("nij,nj->ni", self.of_bond, tensors)

    def adjoint(self, g):
        """d(sum g . read)/d sample_sig, (samples, 6), for g (len(nodes), 6)."""
        return np.asarray(self.mean.T @ g) + np.asarray(
            self.moment.T @ (self.gain[:, None] * np.einsum("nij,ni->nj", self.inplane, g)))


_PAIR = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))      # the tensors' order: sx, sy, sz, txy, tyz, tzx


def _inplane(normal):
    """(n, 6, 6): the matrix that keeps the part of a stress tensor in the
    plane square to each unit normal, T sigma T with T = I - n n."""
    t = np.eye(3)[None] - normal[:, :, None] * normal[:, None, :]
    out = np.empty((len(normal), 6, 6))
    for b, (k, m) in enumerate(_PAIR):
        for a, (i, j) in enumerate(_PAIR):
            out[:, a, b] = t[:, i, k] * t[:, m, j] + (t[:, i, m] * t[:, k, j] if k != m else 0.0)
    return out


def _along(d):
    """(n, 6, 6): the matrix that keeps of a stress tensor its pull along each unit `d`, d (d . sigma . d) d."""
    v = np.stack([d[:, i] * d[:, j] for i, j in _PAIR], axis=1)
    return v[:, :, None] * (v * np.array([1.0, 1, 1, 2, 2, 2]))[:, None, :]


def _lines(fr: Frames, pts, normals=None):
    """(point on the surface, inward normal, thickness along it, whether the
    node is at the surface) for each of `pts`."""
    p = fr.start(pts)
    g = np.stack([fr._sample(c, p) for c in fr.grad], axis=1)
    norm = np.linalg.norm(g, axis=1)
    # the fill is flat inside the part (and at the middle of a sheet one cell thick)
    ok = norm > 0.02
    n = g / np.maximum(norm, 1e-9)[:, None] if normals is None else normals
    step = 0.25 * fr.cell

    def march(at, u, most):
        """how far along u the material goes: the half-filled level, between steps"""
        out = np.zeros(len(at))
        prev = np.maximum(fr._sample(fr.smooth, at), 0.5)
        alive = ok.copy()
        for j in range(1, most + 1):
            i = np.nonzero(alive)[0]
            if not len(i):
                break
            s = fr._sample(fr.smooth, at[i] + j * step * u[i])
            gone = s < 0.5
            out[i] = j * step
            t = (prev[i] - 0.5) / np.maximum(prev[i] - s, 1e-9)
            out[i[gone]] = (j - 1 + t[gone]) * step
            prev[i] = s
            alive[i[gone]] = False
        return out, alive

    up, inside = march(p, -n, 6)
    ok &= ~inside & (up <= 1.25 * fr.cell)
    surf = p - up[:, None] * n
    down, _ = march(p, n, int(np.ceil(np.linalg.norm(fr.dims) * fr.cell / step)))
    depth = up + down
    return surf, n, depth, ok & (depth > 0.5 * fr.cell)


def _fit(tree, xs, w, p0, normal, depth, core, short, reach):
    """Rows (lines, samples) of each line's mean and of its first moment, what a unit of that moment adds at
    the depth a surface fibre is read at, over the long length and over the short; and which lines met any
    material."""
    import scipy.sparse as sp

    # slabs of the core along each line, one ball query each: a sample falls in one slab
    slabs = np.maximum(np.ceil(depth / core).astype(int), 1)
    thick = depth / slabs
    line = np.repeat(np.arange(len(p0)), slabs)
    k = np.arange(len(line)) - np.repeat(np.cumsum(slabs) - slabs, slabs)
    mid = (k + 0.5) * thick[line]
    c = p0[line] + mid[:, None] * normal[line]
    hits = tree.query_ball_point(c, np.sqrt(core ** 2 + (0.5 * thick[line]) ** 2), workers=-1)
    n_hit = np.fromiter((len(h) for h in hits), int, len(hits))
    j = np.concatenate([np.asarray(h, int) for h in hits]) if n_hit.sum() else np.zeros(0, int)
    q = np.repeat(np.arange(len(line)), n_hit)
    d = xs[j] - p0[line[q]]
    s = np.einsum("ij,ij->i", d, normal[line[q]])
    off = np.linalg.norm(d - s[:, None] * normal[line[q]], axis=1)
    lo = k[q] * thick[line[q]]
    # (the first and last slab also take what the surface's blur left just outside)
    first, last = k[q] == 0, k[q] == slabs[line[q]] - 1
    keep = (off <= core) & ((s >= lo) | first) & ((s < lo + thick[line[q]]) | last)
    j, i, s = j[keep], line[q[keep]], s[keep]
    n = len(p0)
    ww = w[j]
    s0 = np.bincount(i, ww, n)
    m = np.bincount(i, ww * s, n) / np.maximum(s0, 1e-300)
    var = np.bincount(i, ww * (s - m[i]) ** 2, n) / np.maximum(s0, 1e-300)
    # a sheet with one layer of samples has a mean and no slope
    slope = var > 1e-3 * depth ** 2

    def rows(val):
        return sp.csr_matrix((val.astype(np.float32), (i, j)), shape=(n, len(xs)))

    def gain(length):
        at = _CENTROID * np.minimum(length, SECTION_SHARE * depth)
        return np.where(slope, (at - m) / np.maximum(var, 1e-300), 0.0)

    share = ww / np.maximum(s0[i], 1e-300)
    return rows(share), rows(share * (s - m[i])), gain(short if reach is None else max(reach, short)), gain(short), s0 > 0


def put(reading, section: SectionRead, sample_sig, counted=None):
    """`reading` (n, 6; a reading.Read keeps its short ball) with the section's
    tensors at `section`'s nodes, only those in `counted` (bool per node) when
    given. Linear in the stress, so a search over load directions may combine
    readings made with it."""
    from .reading import Read

    n = section.nodes
    on = np.ones(len(n), bool) if counted is None else np.asarray(counted)[n]
    if not on.any():
        return reading
    out = np.array(reading, float)
    out[n[on]] = section(sample_sig)[on]
    short = getattr(reading, "short", None)
    if short is not None or section.of_bond is not None:
        plain = np.array(reading if short is None else short, float)
        out = out.view(Read)
        out.short = plain
        out.short[n[on]] = section.bond(section(sample_sig, short=True))[on]
    return out


def unread_note(name: str, stress, counted, touching, band: float) -> str | None:
    """What a check that still leaves out all the stress near its contacts
    (the lattice and multi-material checks) has to say about case `name`, or
    None. `stress` per cell or node, `counted` the ones it judged, `touching`
    those on a contact. Where the ones left out read no more than the ones
    counted nothing is hidden; where they do, part of it is the contact's own
    and part may be bending the section carries, and the check cannot tell."""
    left = ~np.asarray(counted) & ~np.asarray(touching)
    if not left.any() or not np.asarray(counted).any():
        return None
    most, read = float(np.asarray(stress)[left].max()), float(np.asarray(stress)[counted].max())
    if most <= read:
        return None
    return (f"case {name!r}: stress within {band:.2g} mm of a load or a support is not read by this check, bending "
            f"included. It reaches {most:.3g} MPa there, against the {read:.3g} MPa the safety factor counts; part "
            "of that is the contact's own peak, the rest is not checked")
