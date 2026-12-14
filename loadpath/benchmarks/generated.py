"""Noisy generated meshes with the truth kept: the test bench for
`loadpath resurface` (generated mesh in, faired surface out).

An image-to-3D generator (Tripo, Meshy, ...) decodes a neural field on a
grid and marches it. What comes out differs from the form the picture
meant in ways that follow from that process, and `generate` applies each
to a clean form whose signed distance is known:

- melt: the field is band-limited, so an edge sharper than about a grid
  cell or two of the generator comes out round (a Gaussian blur of the
  distance field, `melt` mm standard deviation);
- lumps: the field is wrong smoothly, at wavelengths of a twentieth to a
  fifth of the object (a band-limited Gaussian random displacement,
  `lumps` mm RMS at `wavelength` mm), independently on the two sides of a
  form that was meant symmetric;
- warp: the whole form leans (a smooth low-order bend, `warp` mm at the
  ends);
- grid: marching cubes at `pitch` mm, then `jitter` mm on every vertex.

Open holes, double shells and debris are exterior.load_exterior's job and
its tutorial's stand-in; they are left out here so the surfacing error is
measured alone.

`measured` is the one level read off a real generated mesh (Tripo, a truck with no CAD truth): a mirror
mismatch sees only lumps that differ side to side, so symmetric lumps are not in it, and the melt is read
off a ball-sealed skin. It is 24 times milder than `typical` in lumps.
Assumed, not measured: the other sizes (`LEVELS`) are read off a handful
of published generated meshes by eye (lumps about 0.3-1% of the object's
size, edges melted over 1-2%). A real generated mesh's spectrum against
its picture's CAD truth would set them; none with a free licence and a
known truth was at hand (2026-12-12).

The forms (`FORMS`) are product-like and carry the three kinds of intent a
surfacing artist reads: `mouse` (one freeform skin, mirror-symmetric, a
flat base met at a tight radius), `bottle` (a surface of revolution with a
shoulder), `remote` (planes and cylinders, a sharp top edge all round,
two mirror planes).
"""
import numpy as np

LEVELS = {
    "mild": dict(lumps=0.15, wavelength=14.0, melt=0.4, warp=0.2, jitter=0.02),
    "typical": dict(lumps=0.4, wavelength=12.0, melt=0.8, warp=0.5, jitter=0.03),
    "rough": dict(lumps=0.9, wavelength=10.0, melt=1.5, warp=1.0, jitter=0.05),
    # measured on a real Tripo mesh (the truck, resurface/tripo/truck, scaled to 500 mm long, body skin):
    # lumps = per-side mirror mismatch RMS (symmetry.lump_spectrum "total" / sqrt 2), wavelength = its
    # strongest octave band, warp = the band beyond a quarter of the size, jitter = the band under four
    # sample spacings, melt = featurelines.melt_scale; all scaled by REF_SIZE / 500
    "measured": dict(lumps=0.018, wavelength=5.5, melt=0.21, warp=0.0044, jitter=0.012),
}


REF_SIZE = 130.0        # mm: the bench forms' length (mouse 110, remote 140, bottle 150), what LEVELS were set on


def _smax(a, b, k):
    h = np.clip(0.5 - 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h + k * h * (1 - h)


def mouse_sdf(P):
    """A 110 x 62 x 36 mm mouse-like skin on a flat base (z = 0), the base
    edge a 2 mm radius. Mirror plane y = 0."""
    P = np.asarray(P, float)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    a = 55.0
    b = 31.0 - 5.0 * (x / a)             # narrower at the front (+x)
    c = 36.0 - 8.0 * (x / a) ** 2 - 6.0 * (x / a)
    r = np.sqrt((x / a) ** 2 + (y / b) ** 2 + (np.maximum(z, 0) / c) ** 2 + 1e-12)
    d = (r - 1.0) * 30.0
    return _smax(d, -z, 2.0)


def bottle_sdf(P):
    """A 150 mm bottle of revolution about z: a 30 mm radius body, a
    shoulder, a 12 mm radius neck, flat ends."""
    P = np.asarray(P, float)
    rho = np.hypot(P[:, 0], P[:, 1])
    z = P[:, 2]
    t = np.clip((z - 95.0) / 30.0, 0, 1)
    R = 30.0 - 18.0 * (3 * t ** 2 - 2 * t ** 3)      # body -> neck, C1 profile
    d = rho - R
    d = _smax(d, -z, 4.0)                            # base, 4 mm radius
    return np.maximum(d, z - 150.0)                  # sharp lip


def remote_sdf(P):
    """A 140 x 44 x 16 mm remote: a rounded rectangle (8 mm corner radius)
    extruded; the top edge sharp, the bottom edge a 3 mm radius. Mirror
    planes x = 0 and y = 0."""
    P = np.asarray(P, float)
    q = np.abs(P[:, :2]) - (np.array([70.0, 22.0]) - 8.0)
    dxy = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - 8.0
    z = P[:, 2]
    d = _smax(dxy, -z, 3.0)
    return np.maximum(d, z - 16.0)


FORMS = {
    "mouse": dict(sdf=mouse_sdf, bounds=((-60, -41, -3), (60, 41, 48)),
                  mirrors=[((0, 0, 0), (0, 1, 0))], axis=None),
    "bottle": dict(sdf=bottle_sdf, bounds=((-35, -35, -4), (35, 35, 155)),
                   mirrors=[], axis=((0, 0, 0), (0, 0, 1))),
    "remote": dict(sdf=remote_sdf, bounds=((-75, -27, -3), (75, 27, 20)),
                   mirrors=[((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0))], axis=None),
}


def _field(name, pitch):
    """The form's distance field on a grid, made a true distance to first
    order near the surface (value over gradient length)."""
    f = FORMS[name]
    lo, hi = (np.asarray(b, float) for b in f["bounds"])
    lo = lo - 0.37 * pitch       # no grid node on a flat face of the form (a zero there marches degenerate)
    n = np.ceil((hi - lo) / pitch).astype(int) + 1
    ax = [lo[i] + np.arange(n[i]) * pitch for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    F = f["sdf"](G).reshape(n)
    g = np.sqrt(sum(d ** 2 for d in np.gradient(F, pitch)))
    near = np.abs(F) < 6 * pitch + 6.0
    F = np.where(near, F / np.maximum(g, 0.2), F)
    return F, lo


def _march(F, lo, pitch):
    import trimesh
    from skimage.measure import marching_cubes

    F = np.pad(F, 1, constant_values=float(np.abs(F).max()))
    V, T, _, _ = marching_cubes(F, 0.0, spacing=(pitch,) * 3)
    m = trimesh.Trimesh(V + lo - pitch, T, process=False)
    m.merge_vertices()
    if m.volume < 0:
        m.invert()
    return m


def truth(name, pitch=0.25):
    """The clean form as a fine mesh, mm."""
    F, lo = _field(name, pitch)
    return _march(F, lo, pitch)


def _degrade(F, lo, pitch, s, seed):
    """A distance field as a generator would hand its form over: melted,
    lumped, marched, warped, jittered (settings s, lengths in mm)."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    if s["melt"] > 0:
        F = ndimage.gaussian_filter(F, s["melt"] / pitch)
    if s["lumps"] > 0:
        # white noise band-passed about the wavelength: a Gaussian of
        # sigma = wavelength / (2 pi) has its spectrum's knee there
        N = ndimage.gaussian_filter(rng.standard_normal(F.shape), s["wavelength"] / (2 * np.pi) / pitch)
        N *= s["lumps"] / N.std()
        F = F + N
    m = _march(F, lo, pitch)
    V = np.asarray(m.vertices).copy()
    if s["warp"] > 0:
        c = 0.5 * (m.bounds[0] + m.bounds[1])
        e = m.extents
        k = int(np.argmax(e))                        # bend along the long axis
        j = (k + 1) % 3
        t = (V[:, k] - c[k]) / (0.5 * e[k])
        V[:, j] += s["warp"] * t ** 2 * rng.choice([-1.0, 1.0])
    if s["jitter"] > 0:
        V += rng.normal(0, s["jitter"], V.shape)
    m.vertices = V
    return m


def degrade(F, lo, pitch, level="typical", seed=0, size=None, **over):
    """Any form's distance field (negative inside; `loadpath.envelope`
    makes one from a real mesh) as a generator would hand it over, and the
    clean form: (mesh, truth mesh, info). LEVELS are lengths on the bench
    forms (110 to 150 mm long); a generator's errors are a share of the
    form's size, not millimetres, so they are scaled by size / REF_SIZE
    (`size`: the form's longest extent; given None, read off the field)."""
    t = _march(F, lo, pitch)
    size = float(size) if size else float(t.extents.max())
    k = size / REF_SIZE
    s = {key: v * k for key, v in dict(LEVELS[level], **over).items()}
    return _degrade(F, lo, pitch, s, seed), t, dict(level=level, seed=seed, pitch=pitch, size=size, **s)


def generate(name, level="typical", seed=0, pitch=0.5, **over):
    """The form as a generator would hand it over. Returns (mesh, info);
    info carries the settings and the form's symmetry (mirrors as (point,
    normal), axis as (point, direction)) for the checks. The warp moves the
    symmetry plane by less than `warp`; the checks allow for that."""
    from scipy import ndimage

    s = dict(LEVELS[level], **over)
    F, lo = _field(name, pitch)
    m = _degrade(F, lo, pitch, s, seed)
    f = FORMS[name]
    return m, dict(form=name, level=level, seed=seed, pitch=pitch, **s, mirrors=f["mirrors"], axis=f["axis"])


def to_truth(surface_mesh, name, pitch=0.25, n=40000, seed=0):
    """How far a recovered surface is from the clean form, mm, both ways
    (samples of each against the other): {"rms", "p99", "max"}. The number
    that counts: a surface close to the noisy input is close to its lumps."""
    import trimesh

    t = truth(name, pitch)
    a = trimesh.sample.sample_surface(surface_mesh, n, seed=seed)[0]
    b = trimesh.sample.sample_surface(t, n, seed=seed)[0]
    d = np.concatenate([np.abs(trimesh.proximity.closest_point(t, a)[1]),
                        np.abs(trimesh.proximity.closest_point(surface_mesh, b)[1])])
    return dict(rms=float(np.sqrt((d ** 2).mean())), p99=float(np.percentile(d, 99)), max=float(d.max()))
