"""
The viewer's optimization playback (viewer.html, "Play the optimization"):
the frames a HistoryRecorder kept, drawn so a person can follow the part
forming, ending on the finished part itself.

Display only. Nothing here is read by the optimizer, the checks or an
exported part. What is drawn, and what was assumed:

- The runs shown are those the finished part came out of: the first layout
  and each lighter one started from it (report["start"]). Runs the search
  tried and left are counted, not shown.
- A frame is the half-way surface of the recorded density, as a distance
  field held to the drawn shapes. Half way is to the member's own density:
  a design still grey has members under half full, and cut at a half they
  looked broken. So a grey member is drawn whole, heavier than it counts,
  and fainter than FAINT it is not drawn. It is smoothed over about a cell, which takes
  out the cells' steps, and moved back to the volume it had, so members
  keep the size the optimizer gave them.
- Between two recorded states the distance fields are blended, and frames
  are spaced by how much of the part changes, so a new run (or the last
  step, from the optimizer's cells to the finished mesh) reads as motion
  and not as a jump. In-between frames are drawing, not solutions; each
  carries the numbers of the recorded state nearest to it.

Drawing it takes 10 to 30 s, and most runs are never watched. So a run only
saves its recording (save, OUT/playback.npz), and `loadpath replay OUT`
(into_page) draws it into the run's viewer.html when somebody wants it.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

FRAMES = 80            # drawn frames, the finished part included
FACES = 9_000          # per frame
NODES = 700_000        # the display grid is no finer than this
FAINT = 0.2            # density under which nothing is drawn, however grey the design
BLUR = 0.8             # optimizer cells the distance field is smoothed over
ROD = 0.56             # optimizer cells: radius of a member one cell across (the same section as the cell's)
THIN = 0.12            # optimizer cells the smoothing may take off such a member
REACH = 4              # optimizer cells from the surface the distance fields are exact to
SETTLE = 1.2           # recorded states the fields are averaged over in time, so a strut at its limit does not flicker
SPECK = 0.01           # loose pieces under this share of the part, touching nothing drawn, are left out
SMOOTH = 8             # Taubin passes on the mesh (one shrinking, one growing each)
FINISH = 8             # frames at least from the optimizer's last state to the finished part


def attempts(recorder) -> list:
    """The recorder's runs as [{"volumeFraction", "frames"}], one per attempt.
    A fraction the search ran twice (a warm start that came out badly, run
    again cold) is recorded as one run whose iterations start over; a pass
    that goes on from where the last one ended (escape holes drilled, the
    projection still sharp) starts over too, and is the same attempt."""
    out = []
    for r, frames in zip(recorder.runs, recorder._frames()):
        part = []
        for f in frames:
            if part and f["iteration"] <= part[-1]["iteration"] and (f["beta"] or 0) < (part[-1]["beta"] or 0):
                out.append({"volumeFraction": r["volumeFraction"], "frames": part})
                part = []
            part.append(f)
        if part:
            out.append({"volumeFraction": r["volumeFraction"], "frames": part})
    return out


def chain(outcomes, runs, target) -> list:
    """Indices of the `runs` (see attempts) that led to `outcomes[target]`,
    in order: its own, the one it was warm-started from, and so on back to a
    cold start. All of them when that cannot be told."""
    everything = list(range(len(runs)))

    def run_of(o, before):
        """The run before `before` at this outcome's fraction that ended nearest its design."""
        best = None
        for i in range(before):
            r = runs[i]
            if r["volumeFraction"] is None or abs(r["volumeFraction"] - o.volume_fraction) > 1e-6:
                continue
            end = r["frames"][-1]["x"]
            if o.xphys is None or len(o.xphys) != len(end):
                return None
            d = float(np.abs(np.asarray(end, np.float32) - o.xphys).mean())
            if best is None or d < best[0]:
                best = (d, i)
        return None if best is None else best[1]

    out, o, before = [], outcomes[target], len(runs)
    while True:
        i = run_of(o, before)
        if i is None:
            return everything
        out.append(i)
        start = str((o.report or {}).get("start") or "")
        if not start.startswith("warm from "):
            return out[::-1]
        try:
            vf = float(start.split()[2])
        except (IndexError, ValueError):
            return everything
        src = [q for q in outcomes if q is not o and abs(q.volume_fraction - vf) < 6e-4]
        if not src:
            return everything
        o, before = src[0], i


def _taubin(v, f, passes=None):
    """Taubin's smoothing on the mesh's own edges. (trimesh's filter_taubin
    threw one or two vertices of most frames 100 mm off the wrist link.)"""
    from scipy import sparse

    n = len(v)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    a = sparse.coo_matrix((np.ones(2 * len(e), np.float32), (e.ravel(), e[:, ::-1].ravel())), (n, n)).tocsr()
    a.data[:] = 1.0
    deg = np.asarray(a.sum(axis=1)).ravel()
    a = sparse.diags((1.0 / np.maximum(deg, 1.0)).astype(np.float32)) @ a
    v = np.asarray(v, np.float32)
    for _ in range(SMOOTH if passes is None else passes):
        for w in (0.5, -0.53):
            v = v + w * np.where(deg[:, None] > 0, a @ v - v, 0.0).astype(np.float32)
    return v


def _bridges(solid):
    """The solid cells of struts one cell across: not in any 2x2x2 solid
    block, in a piece that joins the blocks at two places or more (one that
    touches at a single place is a bump on a member, and stays one)."""
    from scipy import ndimage

    near = np.ones((3, 3, 3), bool)
    body = ndimage.binary_opening(solid, np.ones((2, 2, 2), bool))
    pieces, n = ndimage.label(solid & ~body, near)
    out = np.zeros_like(solid)
    for i, box in enumerate(ndimage.find_objects(pieces, n), 1):
        box = tuple(slice(max(0, s.start - 1), s.stop + 1) for s in box)
        me = pieces[box] == i
        if ndimage.label(ndimage.binary_dilation(me, near) & body[box], near)[1] != 1:
            out[box] |= me
    return out


class _Canvas:
    """The display grid of a domain: distance fields on it, and their meshes."""

    def __init__(self, study, domain):
        self.domain = domain
        self.pad = 2
        dims = np.asarray(domain.dims) + 2 * self.pad
        self.up = 2 if np.prod(dims * 2.0) <= NODES else 1
        self.step = domain.pitch / self.up
        self.origin = np.asarray(domain.origin) - self.pad * domain.pitch + 0.5 * self.step
        self.dims = tuple(int(v) for v in dims * self.up)
        P = np.stack(np.meshgrid(*[self.origin[a] + self.step * np.arange(self.dims[a]) for a in range(3)],
                                 indexing="ij"), -1).reshape(-1, 3)
        self.points = P
        self._shapes(study, P)

    def _shapes(self, study, P):
        """What every frame shares: where material may be, and the drawn regions with their holes cut."""
        from .spec import cuts_of

        def least(shapes):
            d = np.full(len(P), 1e6, np.float32)
            for s in shapes:
                d = np.minimum(d, np.asarray(s.sdf(P), np.float32))
            return d

        room = np.maximum(least(study.design_space), -least([r.shape for r in study.keep_out]))
        drawn = np.full(len(P), 1e6, np.float32)
        for r in study.preserve:
            drawn = np.minimum(drawn, np.maximum(np.asarray(r.shape.sdf(P), np.float32),
                                                 -least([k.shape for k in cuts_of(study, r)])))
        self.room, self.drawn = room.reshape(self.dims), drawn.reshape(self.dims)

    def _rods(self, solid):
        """Distance to rods along the lines between the cells of the struts
        one cell across, diagonal ones too: where such a row of cells steps
        sideways the cells touch at an edge or a corner only, and the
        density's own surface comes apart there."""
        from scipy import ndimage
        from scipy.spatial import cKDTree

        far = np.full(self.dims, 10 * self.domain.pitch, np.float32)
        c = np.argwhere(_bridges(solid))
        if not len(c):
            return far
        pts = [c.astype(float)]
        for o in ((a, b, e) for a in (-1, 0, 1) for b in (-1, 0, 1) for e in (-1, 0, 1)):
            if o != (0, 0, 0):   # the grid is padded, so a neighbour is on it
                q = c[solid[tuple((c + o).T)]]
                pts += [q + np.array(o) * s for s in (0.25, 0.5, 0.75)]
        # only the nodes within REACH of a rod; where they are, in cells
        seeds = np.zeros(solid.shape, np.uint8)
        seeds[tuple(c.T)] = 1
        close = ndimage.maximum_filter(seeds, 2 * REACH + 1).astype(bool)
        for a in range(3 if self.up > 1 else 0):
            close = np.repeat(close, self.up, axis=a)
        at = (self.points[close.ravel()] - np.asarray(self.domain.origin)) / self.domain.pitch + self.pad - 0.5
        d, _ = cKDTree(np.concatenate(pts)).query(at, distance_upper_bound=REACH)
        far[close] = np.where(np.isfinite(d), (d - ROD) * self.domain.pitch, 10 * self.domain.pitch)
        return far

    def of_density(self, x):
        from scipy import ndimage

        from .reconstruct import _surface_distance

        x = np.asarray(x, np.float32)
        g = np.pad(self.domain.full_grid(x), self.pad)
        # a member's edge is half way up to its own density: the most any cell beside it has (a mean
        # would count the half-full cells at its surface, and draw a sharp design too thick)
        near = ndimage.maximum_filter(g, 3)
        g = g - np.clip(0.5 * near, FAINT, 0.5) + 0.5
        rods = self._rods(g >= 0.5)
        if self.up > 1:
            g = ndimage.zoom(g, self.up, order=1, grid_mode=True, mode="nearest")
        if g.max() <= 0.5:
            return self.drawn.copy()
        d = _surface_distance(g, self.step, reach=REACH * self.domain.pitch).astype(np.float32)
        d = np.minimum(d, rods)
        inside = int((d < 0).sum())
        soft = ndimage.gaussian_filter(d, BLUR * self.up, truncate=2.5)
        if inside:
            soft -= np.partition(soft.ravel(), inside)[inside]
        d = np.minimum(soft, rods + THIN * self.domain.pitch)
        return np.minimum(np.maximum(d, self.room), self.drawn)

    def of_mesh(self, mesh):
        from .shapes import MeshShape

        try:
            return np.asarray(MeshShape(mesh).sdf(self.points), np.float32).reshape(self.dims)
        except Exception:  # noqa: BLE001 - an open mesh has no inside: the playback then ends on the last design
            return None

    def _without_specks(self, m):
        import trimesh
        from scipy.ndimage import map_coordinates

        parts = m.split(only_watertight=False)
        if len(parts) < 2:
            return m
        total = abs(m.volume)
        near = [map_coordinates(self.drawn, (p.vertices - self.origin).T / self.step, order=1, mode="nearest").min()
                for p in parts]
        keep = [p for p, d in zip(parts, near) if abs(p.volume) >= SPECK * total or d < self.step]
        return trimesh.util.concatenate(keep) if keep and len(keep) < len(parts) else m

    def mesh(self, d, faces=FACES):
        import trimesh
        from skimage.measure import marching_cubes

        from .viewer import _decimate

        d = np.pad(d, 1, constant_values=self.step)
        if d.min() >= 0:
            return None
        v, f, _, _ = marching_cubes(d, 0.0, spacing=(self.step,) * 3, allow_degenerate=False)
        m = trimesh.Trimesh(_taubin(v, f) + self.origin - self.step, f, process=False)
        if m.volume < 0:
            m.invert()
        m = self._without_specks(m)
        return _decimate(m, faces)


def _changed(a, b) -> float:
    """How much of the part differs between two distance fields: cells on
    the other side of the surface, over the cells inside either."""
    ia, ib = a < 0, b < 0
    return float((ia ^ ib).sum()) / max(1, int((ia | ib).sum()))


def payload(study, recorder, outcomes=None, target=None, part=None, frames=FRAMES, faces=FACES):
    """The viewer's `history`, or None when there is nothing to play.
    `outcomes[target]` is the finished part it ends on, `part` its index
    among the viewer's parts."""
    keys, info = states(recorder, outcomes, target)
    domain = _domain_of(study, keys)
    if domain is None:
        return None
    return draw(study, domain, keys, info, outcomes[target].mesh if outcomes and target is not None else None,
                part, frames, faces)


def _domain_of(study, keys, pitch=None):
    """The grid the states were recorded on, or None (another resolution, or nothing recorded)."""
    from .domain import build_domain

    cells = {len(f["x"]) for _, f in keys}
    for kw in ({}, {"cut_walls": True}):   # `run` optimizes thin drawn walls as cut cells, on a coarser grid
        if len(cells) == 1:
            domain = build_domain(study, pitch=pitch, **kw)
            if domain.n_elem in cells:
                return domain
    return None


def states(recorder, outcomes=None, target=None):
    """The recorded states to play, [(run, frame)], and {"runs", "skipped"}."""
    runs = attempts(recorder)
    show = list(range(len(runs)))
    if outcomes and target is not None:
        show = chain(outcomes, runs, target)
    # A run started from the last one's design begins by going grey again (its projection softened, to move):
    # members fade and come back within a dozen iterations. That stage is skipped, the last design blended into
    # the first settled one, and the page says so.
    keys = []
    for n, i in enumerate(show):
        fr = runs[i]["frames"]
        settled = [f for f in fr if (f["beta"] or 0) > (fr[0]["beta"] or 0)]
        keys += [(n, {**f, "volumeFraction": runs[i]["volumeFraction"]}) for f in (settled if n and settled else fr)]
    return keys, {"runs": len(show), "skipped": len(runs) - len(show)}


def draw(study, domain, keys, info, finished=None, part=None, frames=FRAMES, faces=FACES):
    """The viewer's `history` of these states, ending on the `finished` mesh."""
    from .viewer import _clean, _mesh

    canvas = _Canvas(study, domain)
    end = canvas.of_mesh(finished) if finished is not None else None

    # each state's field once, for the pace (how much changes from state to state) and the drawing;
    # a field is hundreds of thousands of numbers and a run has a hundred states, so half floats
    reach = REACH * domain.pitch
    if end is not None:
        end = np.clip(end, -reach, reach)
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        raw = list(pool.map(lambda k: np.clip(canvas.of_density(k[1]["x"]), -reach, reach).astype(np.float16), keys))
    fields, moved, prev = [], [], None
    for k in range(len(raw)):
        near = range(max(0, k - 3), min(len(raw), k + 4))
        w = np.exp(-0.5 * ((np.array(near) - k) / SETTLE) ** 2)
        d = np.zeros(canvas.dims, np.float32)
        for q, wq in zip(near, w / w.sum()):
            d += np.float32(wq) * raw[q]
        fields.append(d.astype(np.float16))
        if prev is not None:
            moved.append(_changed(prev, d))
        prev = d
    # every state takes some time too, so a settled stage is a short rest and not a cut
    moved = np.asarray(moved, float)
    pace = moved + (0.25 * moved.sum() / len(moved) if len(moved) and moved.sum() > 0 else 1.0)
    at = np.concatenate([[0.0], np.cumsum(pace)])
    n_end = 0
    if end is not None:
        n_end = int(np.clip(round(frames * _changed(prev, end) / max(at[-1], 1e-9)), FINISH, frames // 4))
    n_grow = min(max(2, frames - n_end), 4 * len(keys)) if len(keys) > 1 else 1

    def record(k, mesh, **more):
        n, f = keys[k]
        return _clean({"run": n, "volumeFraction": f["volumeFraction"],
                       "iteration": f["iteration"], "compliance": f["compliance"], "volume": f["volume"],
                       "beta": f["beta"], "mesh": None if mesh is None else _mesh(mesh, quantize=True)[0], **more})

    out = []

    def field(k):
        return fields[k].astype(np.float32)

    for s in np.linspace(0.0, at[-1], n_grow):
        k = int(np.clip(np.searchsorted(at, s, side="right") - 1, 0, max(0, len(keys) - 2)))
        t = float(np.clip((s - at[k]) / pace[k], 0.0, 1.0)) if len(keys) > 1 else 0.0
        d = field(k) if t < 1e-6 else field(k + 1) if t > 1 - 1e-6 else (1 - t) * field(k) + t * field(k + 1)
        out.append(record(k + (t >= 0.5), canvas.mesh(d, faces)))
    last = len(keys) - 1
    for t in np.linspace(0.0, 1.0, n_end + 1)[1:]:
        # eased, so the part settles into its finished shape
        w = float(t * t * (3 - 2 * t))
        out.append(record(last, canvas.mesh((1 - w) * prev + w * end, faces), finishing=True))
    if end is not None and part is not None:
        out[-1]["part"] = part
    return {**info, "frames": out}


_NUMBERS = ("iteration", "compliance", "volume", "beta", "volumeFraction")


def save(path, raw, base_dir, recorder, outcomes, target, part, stl, pitch):
    """Keep what `loadpath replay` needs to draw the playback later: the
    study, the states it shows (densities to 1/255, enough to draw), and the
    finished part's STL, named beside the file. None when nothing was recorded."""
    keys, info = states(recorder, outcomes, target)
    if not keys or len({len(f["x"]) for _, f in keys}) != 1:
        return None
    x = np.stack([np.round(np.clip(np.asarray(f["x"], np.float32), 0, 1) * 255).astype(np.uint8) for _, f in keys])
    meta = {**info, "study": raw, "baseDir": os.path.abspath(base_dir), "pitch": pitch, "part": part, "stl": stl,
            "states": [[n, *(None if f[k] is None else float(f[k]) for k in _NUMBERS)] for n, f in keys]}
    np.savez_compressed(path, x=x, meta=np.array(json.dumps(meta)))
    return path


def into_page(out):
    """Draw the playback a run saved in `out` into its viewer.html. The page's path."""
    import trimesh

    from .spec import study_from_dict

    page, kept = os.path.join(out, "viewer.html"), os.path.join(out, "playback.npz")
    for p in (page, kept):
        if not os.path.exists(p):
            raise ValueError(f"no {p}: `loadpath run` writes it, unless it is told --viewer none")
    with np.load(kept) as z:
        meta, x = json.loads(str(z["meta"])), z["x"].astype(np.float32) / 255
    keys = [(int(s[0]), {**dict(zip(_NUMBERS, s[1:])), "iteration": int(s[1]), "x": xi})
            for s, xi in zip(meta["states"], x)]
    study = study_from_dict(meta["study"], base_dir=meta["baseDir"])
    domain = _domain_of(study, keys, meta["pitch"])
    if domain is None:
        raise ValueError(f"{kept} was recorded on another grid than its study gives now")
    finished = trimesh.load(os.path.join(out, meta["stl"]), force="mesh")
    history = draw(study, domain, keys, {k: meta[k] for k in ("runs", "skipped")}, finished, meta["part"])
    with open(page) as fh:
        text = fh.read()
    head, rest = text.split('id="loadpath-data">', 1)
    data, tail = rest.split("</script>", 1)
    data = json.dumps({**json.loads(data), "history": history}, separators=(",", ":")).replace("</", "<\\/")
    with open(page + ".part", "w") as fh:
        fh.write(head + 'id="loadpath-data">' + data + "</script>" + tail)
    os.replace(page + ".part", page)
    return page
