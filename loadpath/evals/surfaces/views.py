"""Concept views of known forms, drawn as shaded pictures: the input of
`viewfit.body_from_views` with the answer kept for a separate reading.

`grip` is a handheld body made of superellipses whose upper and lower halves
differ, on spline rails: not a form viewfit can write down exactly. `mouse`,
`remote` and `bottle` are the bench forms of benchmarks/generated.py. The
last two have flat ends with corners. `sketch` draws a known form in ink with the
faults of a hand drawing; `block` and `wedge` are such forms."""
import numpy as np

from ... import raster

# eye direction, picture up, in the body's frame (x width, y height, z length)
EYES = {"side": ((1, 0, 0), (0, 1, 0)), "top": ((0, -1, 0), (1, 0, 0)), "front": ((0, 0, -1), (0, 1, 0))}


def grip():
    import trimesh
    from scipy.interpolate import CubicSpline

    nt, nz = 240, 241
    s = (1 - np.cos(np.linspace(0, np.pi, nz))) / 2
    at = [0, .2, .45, .7, 1]
    rail = lambda *v: CubicSpline(at, v)(s)[:, None]                      # noqa: E731
    end = lambda p: ((1 - np.abs(2 * s - 1) ** p) ** (1 / p))[:, None]    # noqa: E731
    t = np.arange(nt) * 2 * np.pi / nt
    c, h = (np.sign(f(t)) * np.abs(f(t)) ** (2 / 2.6) for f in (np.cos, np.sin))
    x = end(2.6) * rail(20, 22, 19, 24, 25) * c
    y = rail(0, 1, 2.5, 2, -1) + end(2.4) * np.where(h > 0, rail(12, 14, 15, 13, 11), rail(9, 9, 8, 10, 11)) * h
    V = np.stack([x, y, np.broadcast_to(120 * s[:, None], x.shape)], -1).reshape(-1, 3)
    a = np.arange((nz - 1) * nt).reshape(nz - 1, nt)
    b = np.roll(a, -1, 1)
    F = np.vstack([np.stack(f, -1).reshape(-1, 3) for f in ((a, b, b + nt), (a, b + nt, a + nt))])
    m = trimesh.Trimesh(V, F)
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    if m.volume < 0:
        m.invert()
    return m


def form(name):
    """The clean form as a mesh, length along z, centred."""
    if name == "grip":
        m = grip()
    else:
        from ...benchmarks import generated
        m = generated.truth(name, 0.5)
        if name != "bottle":
            m.vertices = m.vertices[:, [1, 2, 0]]                # an even permutation: still right handed
    m.vertices = m.vertices - m.bounds.mean(0)
    return m


def pictures(mesh, width=1000):
    """Shaded orthographic pictures, one scale for each."""
    out = {}
    for name, (look, up) in EYES.items():
        cam = raster.Camera(direction=look, up=up, width=width, height=width)
        out[name] = raster.shade_image(raster.render(mesh, cam))
    return out


def off(path, mesh, n=20000):
    """Two-way distance of a STEP from the form, mm: rms, p99, max. The
    pictures fix no origin, so both are centred on their extents."""
    import trimesh
    from trimesh.proximity import closest_point

    from ...step import read_step
    from ...surfacing import mesh as tessellate

    got = tessellate(read_step(str(path)), 0.02, 0.05)
    got.vertices = got.vertices - got.bounds.mean(0)
    a, b = (trimesh.sample.sample_surface(m, n, seed=0)[0] for m in (got, mesh))
    d = np.r_[closest_point(mesh, a)[1], closest_point(got, b)[1]]
    return {"rms": float(np.sqrt((d ** 2).mean())), "p99": float(np.percentile(d, 99)), "max": float(d.max())}


def rounded(corners):
    """A closed polygon from (x, y, radius) corners, counter-clockwise."""
    out = []
    for i, (x, y, r) in enumerate(corners):
        at, a, b = (np.array(c[:2], float) for c in (corners[i], corners[i - 1], corners[(i + 1) % len(corners)]))
        if not r:
            out.append(at[None])
            continue
        u, v = (a - at) / np.linalg.norm(a - at), (b - at) / np.linalg.norm(b - at)
        h = np.arccos(u @ v) / 2
        p, q = at + u * r / np.tan(h), at + v * r / np.tan(h)
        c = at + (u + v) / np.linalg.norm(u + v) * r / np.sin(h)
        t, w = np.linspace(0, 1, 24)[:, None], np.pi - 2 * h
        out.append(c + (np.sin((1 - t) * w) * (p - c) + np.sin(t * w) * (q - c)) / np.sin(w))
    return np.vstack(out)


def sketch(outline, lines=(), px=8, wobble=1.2, tilt=1., stroke=5, seed=0):
    """An outline and open lines (mm, centred) in black ink as a hand would: a pen
    that drifts by `wobble` px RMS over some 50 px, on a sheet `tilt` degrees askew."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter1d

    rng = np.random.default_rng(seed)
    w, h = (np.ptp(outline, axis=0) * px + 120).astype(int)
    im = Image.new("RGB", (int(w), int(h)), "white")
    pen, a = ImageDraw.Draw(im), np.radians(tilt)
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    for P in (np.vstack([outline, outline[:1]]), *map(np.asarray, lines)):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        t = np.linspace(0, s[-1], max(8, int(s[-1] * px / 4)))
        drift = gaussian_filter1d(rng.normal(size=(len(t), 2)), 12, axis=0, mode="wrap")
        q = np.column_stack([np.interp(t, s, P[:, k]) for k in (0, 1)]) @ turn * px + drift * wobble / drift.std()
        pen.line([tuple(x) for x in q * [1, -1] + [w / 2, h / 2]], fill="black", width=stroke, joint="curve")
    return np.array(im)


def drawing(name, **pen):
    """Side, top and front line drawings of `block` (one radius all over) or `wedge` (a sharp
    ridge across, round ends, a seam all round), 120 x 60 x 30 mm."""
    def box(w, h, r):
        return [(-w, -h, r), (w, -h, r), (w, h, r), (-w, h, r)]
    if name == "block":
        shapes = {"side": (box(60, 15, 8), ()), "top": (box(60, 30, 8), ()), "front": (box(30, 15, 8), ())}
    else:
        shapes = {"side": ([(-60, -15, 0), (60, -15, 0), (60, 5, 6), (10, 15, 0), (-60, -3, 6)], [[(-60, -10), (60, -10)]]),
                  "top": (box(60, 30, 8), [[(10, -30), (10, 30)]]), "front": (box(30, 15, 0), [[(-30, -10), (30, -10)]])}
    return {n: sketch(rounded(c), lines, seed=k, **pen) for k, (n, (c, lines)) in enumerate(shapes.items())}
