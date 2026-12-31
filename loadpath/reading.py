"""The stress a printed polymer answers to over its fracture length, read
with the section it sits in.

failure.MATERIAL_LENGTH reads every material over PA 12's 0.86 mm. Printed
glassy polymers have a far longer critical distance (failure.FRACTURE_LENGTH:
4.1 mm for FDM ABS, 4.6 mm for FDM PLA, both fitted to notched tests), and
at 0.86 mm a plate pulled through a pin in a hole read 0.3-0.5 of the load
the published tests broke it at (bench/published_joints.py). Over the whole
4.6 mm the same plates read 0.92-1.04 (net tension).

A long ball cannot simply replace the short one. It reaches across a thin
member, and the stress of a member in bending falls through its thickness:
averaged over the whole section it vanishes, though the fibre at the surface
carries it. So the ball is an ellipsoid, flattened where the material is
thin:

- its axes are the section's own: the directions the part's surface turns
  across (the eigenvectors of the structure tensor of the fill's gradient,
  `Frames`), thinnest first;
- along each axis it reaches the material length L, but no more than 4/9 of
  the section's chord through the node along that axis. That is the bound
  crosscheck.reading_radius sets from a bending section's plastic shape
  factor (averaging may not take a surface fibre's stress down by more than a
  third: 1.5), made along the direction the stress actually falls in. A
  plate's face is read over 4/9 of its thickness but all L across it, so a
  hole's edge in a plate loaded in its plane reads the notch's averaged
  stress, and a face in bending reads its surface;
- never less than the ball the check already reads (`base`): the ellipsoid
  holds it, so this reading is never above the one it refines at a node
  whose stress falls away from it;
- round a bearing's contact (`caps`: ring centre, axis, radius) no wider
  than the ring's radius. Published bearing failures of printed plates
  (Khosravani 2023, PLA, 3-6 mm pins in 5 mm plate) read 0.8-1.0 of the
  measured load with the ball held to the pin's radius and 1.5-1.7 over the
  whole 4.6 mm: a contact smaller than the critical distance is read over its
  own size, because the stress concentration it makes is that small.

Cost: the wide reading is made only where it can matter. The stress read
over any region is at most the point stress somewhere in it, so a node's
reading cannot exceed the largest point stress within the ball
(`_upper`); nodes are read in descending order of that bound and the search
ends when the best reading found is at least the next bound. Everywhere
else the short reading stays, which is no lower than the wide one.

Units: mm, MPa.
"""
from __future__ import annotations

import numpy as np

__all__ = ["Wide", "Frames", "SECTION_SHARE", "ring_caps", "Read", "short_of"]

# round a bearing ring, the half that it bears on (radians from the side it
# pushes toward) is read over no more than the ring's radius; the flanks and
# the far side, where the hoop pulls, over the whole length
BEARING_SECTOR = np.radians(75.0)
# the most of a section's chord an axis of the ball reaches (crosscheck._SECTION_SHARE)
SECTION_SHARE = 4.0 / 9.0
# node batches whose rows are built together, and the node-sample pairs a
# batch may hold at once
_BATCH = 4096
_PAIRS = 2_000_000


class Read(np.ndarray):
    """Stress tensors read over the long kernel, with `short`: the same nodes
    read over the short ball (None on anything derived from them). The layer
    bond reads the short one: the critical distance of an interface a layer
    wide is about 0.6 mm ((K_Ic / strength)^2 / pi at an FDM interlayer
    toughness near 0.8 N/mm and 0.6 of the in-plane strength), nothing like
    the 4.6 mm measured on notched plates loaded in their plane."""

    short = None


def short_of(sig):
    """The short-ball tensors of a reading that has them, else `sig`."""
    s = getattr(sig, "short", None)
    return sig if s is None else s


def _vm(sig):
    sx, sy, sz, txy, tyz, tzx = np.asarray(sig, float).T
    return np.sqrt(np.maximum(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                              + 3.0 * (txy ** 2 + tyz ** 2 + tzx ** 2), 0.0))


def ring_caps(inserts, xyz):
    """The (centre, axis, radius, side) of each bearing ring (insert.Insert)
    for Wide's `caps`: the radius is the bore's, from its wall nodes, `side`
    the unit direction across the axis the ring bears on (None: any)."""
    out = []
    for ins in inserts or []:
        ax = np.asarray(ins.axis, float)
        d = np.asarray(xyz)[ins.nodes] - ins.center
        rho = np.linalg.norm(d - (d @ ax)[:, None] * ax, axis=1)
        if not len(rho):
            continue
        # the side the ring bears on: the force's direction across the axis;
        # a force of unknown direction (thrust set) bears on every side
        f = np.asarray(ins.force, float)
        f = f - (f @ ax) * ax
        side = None if ins.thrust is not None or np.linalg.norm(f) < 1e-9 else f / np.linalg.norm(f)
        out.append((np.asarray(ins.center, float), ax, float(np.mean(rho)), side))
    return out


def _directions(n: int = 32) -> np.ndarray:
    """(n // 2, 3): axes spread evenly over the sphere (Fibonacci), one of
    each antipodal pair."""
    k = np.arange(n // 2) + 0.5
    z = 1.0 - k / (n // 2)
    phi = np.pi * (1.0 + 5.0 ** 0.5) * k
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


DIRECTIONS = _directions()
# least squares from a chord's 1 / reach^2 along each direction to the six
# entries of the ellipsoid's form: u Q u = qxx ux^2 + qyy uy^2 + qzz uz^2 + 2 qxy ux uy + 2 qyz uy uz + 2 qxz ux uz
_PHI = np.stack([DIRECTIONS[:, 0] ** 2, DIRECTIONS[:, 1] ** 2, DIRECTIONS[:, 2] ** 2,
                 2 * DIRECTIONS[:, 0] * DIRECTIONS[:, 1], 2 * DIRECTIONS[:, 1] * DIRECTIONS[:, 2],
                 2 * DIRECTIONS[:, 0] * DIRECTIONS[:, 2]], axis=1)
_FIT = np.linalg.pinv(_PHI)


class Frames:
    """The material's fill on a regular grid, and from it, at any point, the
    section's chord along each of DIRECTIONS."""

    def __init__(self, xs, w, cell: float, reach: float):
        from scipy.ndimage import gaussian_filter

        xs = np.asarray(xs, float)
        pad = 3.0 * cell + reach
        hi = xs.max(axis=0) + pad
        # a grid that fits: no finer than the box allows
        cell = max(float(cell), float(np.cbrt(np.prod(hi - xs.min(axis=0) + pad) / 6.0e7)))
        # the grid's cells centred on the samples' lattice
        lo = xs.min(axis=0) - 0.5 * cell - np.ceil(pad / cell) * cell
        self.cell = cell
        self.lo = lo
        dims = np.maximum(np.ceil((hi - lo) / cell).astype(int), 4)
        self.dims = dims
        ijk = np.clip(np.floor((xs - lo) / cell).astype(np.int64), 0, dims - 1)
        flat = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        vol = np.bincount(flat, weights=np.asarray(w, float), minlength=int(np.prod(dims)))
        self.fill = np.clip(vol.reshape(dims) / cell ** 3, 0.0, 1.0).astype(np.float32)
        # a little blurred, the 0.5 level of it is the surface to a fraction of a cell
        self.smooth = gaussian_filter(self.fill, 0.8)
        self.grad = [g.astype(np.float32) for g in np.gradient(self.smooth)]

    def _sample(self, field, pts):
        from scipy.ndimage import map_coordinates

        c = ((np.asarray(pts, float) - self.lo) / self.cell - 0.5).T
        return map_coordinates(field, c, order=1, mode="nearest")

    def start(self, pts):
        """`pts` moved onto the material's side of the surface where they
        sit outside it (the nodes of a cut-cell grid do, by up to a cell)."""
        pts = np.asarray(pts, float)
        s = self._sample(self.smooth, pts)
        g = np.stack([self._sample(c, pts) for c in self.grad], axis=1) / self.cell
        norm = np.linalg.norm(g, axis=1)
        move = np.where((s < 0.5) & (norm > 1e-6), np.minimum((0.5 - s) / np.maximum(norm, 1e-9), 1.5 * self.cell), 0.0)
        return pts + (move / np.maximum(norm, 1e-9))[:, None] * g

    def chords(self, pts, cap: float):
        """(n, len(DIRECTIONS)): the length of material through each point
        along each direction, at most `cap` each way."""
        p0 = self.start(pts)
        # a node on a wall reads a fill under a half all along the wall (the
        # blur of the wall itself): inside is half of what the node reads
        thr = 0.5 * np.clip(self._sample(self.smooth, p0), 0.35, 1.0)
        step = 0.5 * self.cell
        n_step = max(int(np.ceil(cap / step)), 1)
        out = np.zeros((len(p0), len(DIRECTIONS)))
        for k, u in enumerate(DIRECTIONS):
            for sgn in (1.0, -1.0):
                alive = np.ones(len(p0), bool)
                run = np.zeros(len(p0))
                for j in range(1, n_step + 1):
                    idx = np.nonzero(alive)[0]
                    if not len(idx):
                        break
                    ok = self._sample(self.smooth, p0[idx] + sgn * j * step * u) >= thr[idx]
                    run[idx[ok]] = j * step
                    alive[idx[~ok]] = False
                out[:, k] += run
        return out


class Wide:
    """The refinement of a short reading (verify._MaterialAverage,
    crosscheck._averaged_stress) to the ellipsoid of the module's text.

    `samples` are the points of the material (n, 3) with their volumes `w`,
    `pts` the nodes a reading is made at, `cell` the sample spacing, `reach`
    the length L, `base` the radius of the short ball, `caps` a list of
    (centre, axis, radius) rings. `values` is passed per reading."""

    def __init__(self, pts, samples, w, cell: float, reach: float, base: float, caps=None):
        from scipy.spatial import cKDTree

        self.pts = np.asarray(pts, float)
        self.xs = np.asarray(samples, float)
        self.w = np.asarray(w, float)
        self.cell = float(cell)
        self.reach = float(reach)
        self.base = float(base)
        self.frames = Frames(self.xs, self.w, cell, reach)
        # the least radius a ring leaves round its contact, per node
        self.cap = np.full(len(self.pts), np.inf)
        for centre, axis, radius, side in (caps or []):
            axis = np.asarray(axis, float)
            axis = axis / np.linalg.norm(axis)
            d = self.pts - np.asarray(centre, float)
            rad = d - (d @ axis)[:, None] * axis
            rho = np.linalg.norm(rad, axis=1)
            near = rho <= radius + reach
            if side is not None:
                # the bearing half: within BEARING_SECTOR of the side the ring bears on
                near &= (rad @ np.asarray(side, float)) >= np.cos(BEARING_SECTOR) * np.maximum(rho, 1e-12)
            self.cap[near] = np.minimum(self.cap[near], max(float(radius), self.base))
        self._tree = None
        self._tree_cls = cKDTree
        self._rows = {}
        self._geom = {}
        self._sets = {}

    # -- geometry of a node's kernel -------------------------------------

    def _kernels(self, idx):
        """(Q (m, 3, 3), rad (m,)): per node the quadratic form of its
        ellipsoid (d is inside when d Q d <= 1) and the radius of its ball,
        cached. The ellipsoid's reach along each of DIRECTIONS is 4/9 of the
        chord there (SECTION_SHARE), between the short ball and the whole
        length: fitted to those reaches by least squares in 1 / reach^2,
        which is exactly u Q u for an ellipsoid."""
        need = [i for i in idx if int(i) not in self._geom]
        if need:
            need = np.asarray(need)
            ch = self.frames.chords(self.pts[need], self.reach / SECTION_SHARE)
            # (not capped at the length yet: a chord past it still says what the form is)
            half = np.maximum(SECTION_SHARE * ch, self.base)
            q6 = (1.0 / half ** 2) @ _FIT.T
            q = np.empty((len(need), 3, 3))
            q[:, 0, 0], q[:, 1, 1], q[:, 2, 2] = q6[:, 0], q6[:, 1], q6[:, 2]
            q[:, 0, 1] = q[:, 1, 0] = q6[:, 3]
            q[:, 1, 2] = q[:, 2, 1] = q6[:, 4]
            q[:, 0, 2] = q[:, 2, 0] = q6[:, 5]
            # an ellipsoid that holds the short ball and sits in the long one
            lam, vec = np.linalg.eigh(q)
            lam = np.clip(lam, 1.0 / self.reach ** 2, 1.0 / self.base ** 2)
            q = np.einsum("nij,nj,nkj->nik", vec, lam, vec)
            rad = np.minimum(self.reach, np.maximum(self.cap[need], self.base))
            for i, qq, r in zip(need, q, rad):
                self._geom[int(i)] = (qq, r)
        return (np.array([self._geom[int(i)][0] for i in idx]),
                np.array([self._geom[int(i)][1] for i in idx]))

    def _sample_set(self, b: int):
        """The samples gathered into blocks of b cells: (centres, volumes, matrix
        (blocks, samples) of volume shares)."""
        if b in self._sets:
            return self._sets[b]
        import scipy.sparse as sp

        # (blocks of b cells; on a grid's own cell centres, b = 1 is the samples themselves)
        h = b * self.cell
        key = np.floor((self.xs - self.xs.min(axis=0)) / h + 1e-9).astype(np.int64)
        from .meshops import unique_rows

        _, gid = unique_rows(key, return_inverse=True)
        gid = np.asarray(gid).ravel()
        agg = sp.csr_matrix((self.w, (gid, np.arange(len(self.xs)))), shape=(int(gid.max()) + 1, len(self.xs)))
        wb = np.asarray(agg.sum(axis=1)).ravel()
        xb = (agg @ self.xs) / wb[:, None]
        out = (xb, wb, (sp.diags(1.0 / wb) @ agg).tocsr(), self._tree_cls(xb))
        self._sets[b] = out
        return out

    def _row_block(self, idx, form, rad, b):
        """CSR (len(idx), samples): each node's normalized weights over the
        samples inside its ball and every slab, on block size b."""
        import scipy.sparse as sp

        xb, wb, agg, tree = self._sample_set(b)
        p = self.pts[idx]
        # nodes in runs whose pairs fit the budget
        n_near = tree.query_ball_point(p, float(rad.max()), return_length=True)
        cut = np.searchsorted(np.cumsum(n_near), np.arange(1, int(n_near.sum() // _PAIRS) + 2) * _PAIRS)
        edges = np.unique(np.concatenate([[0], np.minimum(cut + 1, len(idx)), [len(idx)]]))
        if len(edges) > 2:
            import scipy.sparse as _sp

            return _sp.vstack([self._row_block(idx[a:b_], form[a:b_], rad[a:b_], b)
                               for a, b_ in zip(edges[:-1], edges[1:]) if b_ > a]).tocsr()
        pairs = self._tree_cls(p).sparse_distance_matrix(tree, float(rad.max()), output_type="coo_matrix")
        r, c = pairs.row, pairs.col
        keep = pairs.data <= rad[r]
        r, c = r[keep], c[keep]
        d = xb[c] - p[r]
        mask = np.empty(len(r), bool)
        for k0 in range(0, len(r), 2_000_000):
            sl = slice(k0, k0 + 2_000_000)
            mask[sl] = np.einsum("pi,pij,pj->p", d[sl], form[r[sl]], d[sl]) <= 1.0 + 1e-9
        r, c = r[mask], c[mask]
        # a node whose kernel holds no block (a sliver): the nearest
        lone = np.setdiff1d(np.arange(len(idx)), np.unique(r))
        if len(lone):
            j = tree.query(p[lone])[1]
            r = np.concatenate([r, lone])
            c = np.concatenate([c, j])
        a = sp.csr_matrix((wb[c], (r, c)), shape=(len(idx), len(xb)))
        tot = np.asarray(a.sum(axis=1)).ravel()
        a = (sp.diags(1.0 / np.maximum(tot, 1e-300)) @ a).tocsr()
        return a @ agg

    def rows(self, idx):
        """CSR (len(idx), samples) of the normalized kernel weights."""
        import scipy.sparse as sp

        idx = np.asarray(idx)
        form, rad = self._kernels(idx)
        # blocks as fine as half the thinnest axis, from a cell to four
        thin = 1.0 / np.sqrt(np.linalg.eigvalsh(form)[:, -1])
        b = np.clip(np.round(thin / (2.0 * self.cell)), 1, 4).astype(int)
        parts, order = [], []
        for bb in np.unique(b):
            sel = np.nonzero(b == bb)[0]
            for s0 in range(0, len(sel), _BATCH):
                s = sel[s0:s0 + _BATCH]
                parts.append(self._row_block(idx[s], form[s], rad[s], int(bb)))
                order.append(s)
        order = np.concatenate(order)
        stacked = sp.vstack(parts).tocsr()
        inv = np.empty(len(order), dtype=np.int64)
        inv[order] = np.arange(len(order))
        return stacked[inv]

    # -- the reading ------------------------------------------------------

    def _upper(self, point_vm_samples):
        """The largest point stress within `reach` of each node (a bound on
        any average over the ball), from the samples' point stress."""
        from scipy.ndimage import maximum_filter

        f = self.frames
        ijk = np.clip(np.floor((self.xs - f.lo) / f.cell).astype(np.int64), 0, f.dims - 1)
        grid = np.zeros(f.dims, np.float32)
        np.maximum.at(grid, tuple(ijk.T), point_vm_samples.astype(np.float32))
        k = 2 * int(np.ceil(self.reach / f.cell)) + 1
        grid = maximum_filter(grid, size=k, mode="nearest")
        pi = np.clip(np.floor((self.pts - f.lo) / f.cell).astype(np.int64), 0, f.dims - 1)
        return grid[tuple(pi.T)].astype(float)

    def refine(self, base, sample_sig, score=_vm, eligible=None):
        """The short reading `base` (n, 6) with the ellipsoid's tensor at the
        nodes where it can set the peak. `sample_sig` is the stress tensor at
        the samples (len(samples), 6). `score` turns tensors into the number
        the peak is judged on."""
        out = np.array(base, float)
        pv = score(sample_sig)
        upper = self._upper(pv)
        ok = np.ones(len(out), bool) if eligible is None else np.asarray(eligible)
        order = np.nonzero(ok)[0]
        order = order[np.argsort(-upper[order], kind="stable")]
        best = 0.0
        for s0 in range(0, len(order), _BATCH):
            blk = order[s0:s0 + _BATCH]
            if upper[blk[0]] <= best * 1.02:
                break
            a = self.rows(blk)
            sig = np.asarray(a @ sample_sig)
            out[blk] = sig
            best = max(best, float(score(sig).max()))
        out = out.view(Read)
        out.short = np.asarray(base, float)
        return out
