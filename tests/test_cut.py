"""cut.py: a fused closed body cut into panels at its grooves. A tube with
flat ends (R 15 mm, 100 mm long) carries a 3 mm V groove and a 4 mm U
groove round it (three panels designed), a 2 mm groove leaving the V and
fading out along the top (it closes off nothing), and a convex crease round
one end (the surface beyond it tapers in). The two grooves cut and nothing
else does; each cut's width is read within an edge of the groove's; a cut
leaves no sliver (a crossing beside a vertex moves onto it); a split
channel is filled onto the envelope; a groove only a few noise floors deep
is not read; a drawn line cuts where it closes off a sheet and not where it
stops short; the panel path's reader cuts a fused source before classifying
it. The car-sized case is
benchmarks/fusedcar.py (docs/RESURFACE.md, Panels)."""
import os
import tempfile

import numpy as np

from loadpath import cut

R, L = 15.0, 100.0
GROOVES = ((20.0, "V", 3.0), (-20.0, "U", 4.0))     # x, profile, width (depth half the width)
FADE = (20.0, 42.0, 2.0)                           # the top groove: from x, fading out by x, width
KINK = -35.0                                        # the convex crease round the far end


def _profile(u, kind, w):
    t = np.abs(u) / (0.5 * w)
    return 0.5 * w * (np.clip(1.0 - t, 0.0, None) if kind == "V" else np.clip(1.0 - t ** 4, 0.0, None) ** 0.25)


def _axial(fine=0.4, coarse=2.0):
    """Ring positions: `fine` within 3 mm of a groove's middle, `coarse` elsewhere."""
    xs, x = [-0.5 * L], -0.5 * L
    while x < 0.5 * L:
        near = min(abs(x - g[0]) for g in GROOVES) - 3.0
        x = min(x + (fine if near < 0 else min(coarse, fine + 0.5 * near)), 0.5 * L)
        xs.append(x)
    return np.array(xs)


def tube(groove_depth=1.0, jitter=0.0, seed=0, sections=240, fine=0.4):
    """The fused body: (V, F), closed. `groove_depth` scales every groove's depth; `fine` the rings' spacing over
    the grooves."""
    xs = _axial(fine)
    th = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    X, T = np.meshgrid(xs, th, indexing="ij")
    r = R - 0.1 * np.clip(KINK - X, 0.0, None)                       # tapering in beyond the crease
    d = np.zeros_like(X)
    for x0, kind, w in GROOVES:
        d = np.maximum(d, _profile(X - x0, kind, w))
    x0, x1, w = FADE
    arc = R * np.angle(np.exp(1j * (T - 0.5 * np.pi)))
    fade = np.clip((x1 - X) / (x1 - x0), 0.0, 1.0) * (X >= x0 - 1.0)
    d = np.maximum(d, fade * _profile(arc, "V", w))
    r = r - groove_depth * d
    if jitter:
        r = r + jitter * np.random.default_rng(seed).standard_normal(r.shape)
    V = np.column_stack([X.ravel(), (r * np.cos(T)).ravel(), (r * np.sin(T)).ravel()])
    n, m = X.shape
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    a, b, c, e = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
    F = [np.column_stack([a.ravel(), e.ravel(), c.ravel()]), np.column_stack([a.ravel(), c.ravel(), b.ravel()])]
    for end, ring in ((0, 0), (1, n - 1)):                            # flat ends: rings of a disc to a centre
        rr = r[ring]
        base, k = len(V), 0
        rings = [ring * m + np.arange(m)]
        steps = int(np.ceil(rr.mean() / 1.0))
        pts = []
        for s in range(1, steps):
            f = 1.0 - s / steps
            pts.append(np.column_stack([np.full(m, xs[ring]), f * rr * np.cos(th), f * rr * np.sin(th)]))
            rings.append(base + k + np.arange(m))
            k += m
        pts.append(np.array([[xs[ring], 0.0, 0.0]]))
        V = np.vstack([V] + pts)
        centre = len(V) - 1
        for p, q in zip(rings[:-1], rings[1:]):
            p1, q1 = np.roll(p, -1), np.roll(q, -1)
            quads = [np.column_stack([p, p1, q1]), np.column_stack([p, q1, q])]
            F += [x[:, ::-1] for x in quads] if end else quads
        last = rings[-1]
        fan = np.column_stack([last, np.roll(last, -1), np.full(m, centre)])
        F.append(fan[:, ::-1] if end else fan)
    F = np.vstack(F)
    x, y, z = (V[F[:, k]] for k in range(3))
    if np.einsum("ij,ij->i", x, np.cross(y, z)).sum() < 0:          # outward normals
        F = F[:, ::-1]
    return V, F


def _which(sheet):
    """The designed panel of a sheet: 0 beyond the U, 1 between, 2 beyond the V."""
    x = np.median(sheet[0][:, 0])
    return 0 if x < GROOVES[1][0] else (1 if x < GROOVES[0][0] else 2)


def test_the_body_is_closed():
    import trimesh
    V, F = tube()
    m = trimesh.Trimesh(V, F, process=False)
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0


def test_the_grooves_cut_and_nothing_else():
    import trimesh
    V, F = tube()
    sheets, rep = cut.cut(V, F)
    assert len(sheets) == 3, rep
    assert sorted(_which(s) for s in sheets) == [0, 1, 2]
    for v, f in sheets:
        assert not trimesh.Trimesh(v, f, process=False).is_watertight
    # the fading groove and the crease are inside their panels: the far end and the near end are one sheet each
    widths = sorted((c["width"], c["mode"]) for c in rep["cuts"])
    assert len(widths) == 2, rep["cuts"]
    h = 0.4 + 1e-9                                                   # the rings' spacing over the grooves
    for (w, mode), (_, _, designed) in zip(widths, sorted(GROOVES, key=lambda g: g[2])):
        assert abs(w - designed) <= 2 * h, rep["cuts"]               # each lip to half an edge... and the ring step
    assert rep["restored"] > 0, rep                                  # the fading groove was read, and put back


def test_a_groove_the_mesh_barely_carries_is_split_on_the_envelope():
    V, F = tube(fine=1.2, sections=80)                 # the grooves 2.5-3.3 edges across
    sheets, rep = cut.cut(V, F)
    assert len(sheets) == 3, rep
    split = [c for c in rep["cuts"] if c["mode"] == "split"]
    assert split, rep["cuts"]
    # the split channel was filled to the resting ball: no panel keeps half a channel down its edge
    for x0, kind, w in GROOVES:
        near = [v[np.abs(v[:, 0] - x0) < w] for v, _ in sheets]
        r = np.concatenate([np.hypot(p[:, 1], p[:, 2]) for p in near if len(p)])
        if any(c["width"] and abs(c["width"] - w) < 1.5 and c["mode"] == "split" for c in rep["cuts"]):
            assert r.min() > R - 0.25 * w, (x0, r.min(), rep["cuts"])


def test_a_split_channel_is_filled_onto_the_envelope():
    # the fill is a thin plate from lip to lip, not the resting ball's underside (0.16-0.18 mm low here): it must
    # not cost the panel fit its tolerance (subd.pick_tolerance). The fading groove's arc along the top is left out.
    from loadpath.subd import pick_tolerance
    V, F = tube(fine=1.2, sections=80)
    sheets, rep = cut.cut(V, F)
    x0, _, w = GROOVES[0]
    assert any(c["mode"] == "split" and abs(c["width"] - w) < 1.5 for c in rep["cuts"]), rep["cuts"]
    P = np.concatenate([v[np.abs(v[:, 0] - x0) < 0.5 * w] for v, _ in sheets])
    P = P[np.abs(np.arctan2(P[:, 2], P[:, 1]) - 0.5 * np.pi) > 0.5]
    assert len(P) and R - np.hypot(P[:, 1], P[:, 2]).min() <= pick_tolerance()[0], R - np.hypot(P[:, 1], P[:, 2]).min()


def _thinness(V, F):
    """Each triangle's height over its longest edge, squared ratio: 2 area / longest edge^2."""
    e = np.max([np.linalg.norm(V[F[:, (k + 1) % 3]] - V[F[:, k]], axis=1) for k in range(3)], axis=0)
    return np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / e ** 2


def test_a_cut_leaves_no_sliver():
    # the tube's rings run along the cuts, so a crossing beside a vertex is the rule here: a crossing within a
    # quarter edge moves onto the vertex, and a piece of a cut triangle is no thinner than (1/4 / 3/4)^2 of it
    for kw in ({}, dict(fine=1.2, sections=80)):
        V, F = tube(**kw)
        sheets, rep = cut.cut(V, F)
        assert len(sheets) == 3, rep
        worst = min(float(_thinness(v, f).min()) for v, f in sheets)
        assert worst >= float(_thinness(V, F).min()) / 9.0, (kw, worst)


def test_a_groove_inside_the_noise_is_not_read():
    V, F = tube(groove_depth=0.02, jitter=0.01)
    sheets, rep = cut.cut(V, F)
    assert len(sheets) == 1 and rep["threshold"] > 0.02, rep


def test_a_drawn_line_cuts_where_it_closes_a_sheet():
    V, F = tube()
    th = np.linspace(0.0, 2.0 * np.pi, 97)
    ring = np.column_stack([np.zeros_like(th), R * np.cos(th), R * np.sin(th)])            # round the middle panel
    half = np.column_stack([np.full(49, -42.0), R * np.cos(th[:49]), R * np.sin(th[:49])])  # stops short
    sheets, rep = cut.cut(V, F, lines=[ring, half])
    assert len(sheets) == 4, rep
    kinds = sorted(c["kind"] for c in rep["cuts"])
    assert kinds == ["groove", "groove", "line"], rep["cuts"]


def test_the_panel_reader_cuts_a_fused_source():
    import trimesh

    from loadpath import panels as pn
    V, F = tube()
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "body.stl")
        trimesh.Trimesh(V, F, process=False).export(src)
        pieces, _ = pn.read_pieces(src)
    assert len(pieces) == 3 and not any(p.closed for p in pieces)
    assert all(p.extra["cut"]["panels"] == 3 for p in pieces)


def test_a_body_with_no_groove_comes_back_whole():
    import trimesh
    m = trimesh.creation.box((80.0, 40.0, 30.0))
    m = m.subdivide().subdivide().subdivide()
    sheets, rep = cut.cut(np.asarray(m.vertices), np.asarray(m.faces))
    assert len(sheets) == 1 and rep["panels"] == 1


if __name__ == "__main__":
    import time
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            f()
            print("ok", k, round(time.time() - t, 1), "s")
