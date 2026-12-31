"""Concept views of known forms, drawn as shaded pictures: the input of
`viewfit.body_from_views` with the answer kept for a separate reading.

`grip` is a handheld body made of superellipses whose upper and lower halves
differ, on spline rails: not a form viewfit can write down exactly. `mouse`,
`remote` and `bottle` are the bench forms of benchmarks/generated.py. The
last two have flat ends with corners, outside what viewfit claims."""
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
