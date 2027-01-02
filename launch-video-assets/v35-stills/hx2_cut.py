"""The cutaway: the real part (hx-part.stl, plenums and ports as designed) sectioned on one plane through the port
centres, and on that plane each fluid drawn from its own solved field: where it is, how fast, and which way (line
integral convolution of the in-plane velocity). Nothing about the faces is drawn by hand. argv: SOLVED_DIR FIELD_DIR
OUT_DIR. The lattice (inside the core box) is solid; the housing, plenums and ports are separate meshes, drawn as a phantom."""
import sys, json
import numpy as np
import trimesh, manifold3d as mf
from scipy.ndimage import map_coordinates, gaussian_filter
from PIL import Image
from meshio_bin import save

import os
CFG = json.load(open(os.environ.get("HX_CONFIG", "hx-config.json")))
src = fields = CFG["solveDir"]; out = CFG["cutDir"]
SPEC = json.load(open(CFG["spec"])); os.makedirs(out, exist_ok=True)
import os
FALL = float(os.environ.get("FALL", "0"))   # see the plenum fade below
PHASES = 8                                 # frames in one loop of the moving streaks
Z = 0.0                                    # the saw plane, in the object frame below
PX = 0.08                                  # mm per pixel of the section picture
CORE = SPEC["core"]                        # cylinder, axis z: the frame below is centred on it, the saw plane passes through its axis
AX_C = np.array(CORE["center"], float)
R_CORE, HALF_L = float(CORE["r"]), float(CORE["length"]) / 2
rng = np.random.default_rng(5)

m = trimesh.load(f"{src}/hx-part.stl")
# object frame: centred on the part, the core axis along y, and the saw's plane (hx.json y = 14) at z = 0 with the kept half below it
mv = np.asarray(m.vertices, float) - AX_C
EX, EZ = np.abs(mv[:, 0]).max(), np.abs(mv[:, 2]).max()            # half extents across (x) and along (z) the core axis
LO, HI = np.array([-EX - 2, -EZ - 2]), np.array([EX + 2, EZ + 2])
FAX = CFG["fluidAxes"]                                              # which of the two in-plane axes each fluid runs along
m = trimesh.Trimesh(np.stack([mv[:, 0], mv[:, 2], -mv[:, 1]], 1), np.asarray(m.faces), process=False)
man = mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
half = man.trim_by_plane((0.0, 0.0, -1.0), -Z).to_mesh()
v, f = np.asarray(half.vert_properties)[:, :3].astype(np.float32), np.asarray(half.tri_verts)
cap = np.all(np.abs(v[f][..., 2] - Z) < 1e-3, axis=1)


def write(name, faces):
    used, inv = np.unique(faces, return_inverse=True)
    save(f"{out}/{name}.bin", v[used], inv.reshape(-1, 3).astype(np.uint32))


def inbox(tri, pad=0.0):
    """Inside the round core, a little proud: radius about the core axis (object y), length along it."""
    c = tri.mean(1)
    return (np.hypot(c[:, 0], c[:, 2]) < R_CORE + 0.4 + pad) & (np.abs(c[:, 1]) < HALF_L + 0.3 + pad)
lat = inbox(v[f])
write("cut-lat-body", f[~cap & lat]); write("cut-lat-face", f[cap])    # the whole sawn section is one face: splitting it at the core wall left long slivers
# the phantom is the outer skin only: a wall drawn from both its faces reads as stacked sheets. A face is outer when it
# looks away from the part's centre; the sawn faces are always kept
C = (v.min(0) + v.max(0)) / 2
def outer(vv, ff):
    tri = vv[ff]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return np.einsum("ij,ij->i", n, tri.mean(1) - C) > 0.0
skin = outer(v, f) | cap
# faces hugging the core box (the plenum side of the lattice's own boundary) read as ragged scraps: not part of the skin
near = lambda tri: inbox(tri, 2.0)
write("cut-shell", f[~cap & ~lat & skin & ~near(v[f])])                           # walls, plenums, ports, and their sawn faces: the phantom
wh = man.to_mesh()
wv, wf = np.asarray(wh.vert_properties)[:, :3].astype(np.float32), np.asarray(wh.tri_verts)
wl = inbox(wv[wf])
wskin = outer(wv, wf)
for name, sel in (("whole-lat", wl), ("whole-shell", ~wl & wskin & ~near(wv[wf]))):
    used, inv = np.unique(wf[sel], return_inverse=True)
    save(f"{out}/{name}.bin", wv[used], inv.reshape(-1, 3).astype(np.uint32))
print("lattice", (cap & lat).sum(), "section tris,", (~lat).sum(), "shell tris")

nx, ny = ((HI - LO) / PX).astype(int)
X, Y = np.meshgrid(LO[0] + (np.arange(nx) + 0.5) * PX, LO[1] + (np.arange(ny) + 0.5) * PX)
DEPTHS = (0.25, 1.1, 2.2)                  # three slices of the solved field below the sawn face: the fluid has depth
for fluid, ax, c0, c1 in (("hot", 1 if FAX["hot"] == "z" else 0, (1.0, 0.20, 0.10), (0.20, 0.50, 1.0)), ("cold", 1 if FAX["cold"] == "z" else 0, (0.02, 0.50, 0.85), (0.10, 0.95, 0.45))):
    z = np.load(f"{fields}/hx-flow-{fluid}.npz")
    U0, wet0, o, h = z["velocity"], z["fluid"].astype(np.float32), z["origin"], float(z["h"])
    W = gaussian_filter(wet0, 1.0)                         # smoothed over the fluid only: slow corners stay clean
    U = [gaussian_filter(U0[k] * wet0, 1.0) / np.maximum(W, 1e-3) for k in range(3)]
    top = None
    for L, dz in enumerate(DEPTHS):
        noise = gaussian_filter(rng.random((ny, nx)).astype(np.float32), 2.4)
        noise = (noise - noise.mean()) / noise.std()
        q = np.stack([(X + AX_C[0] - o[0]) / h, np.full(X.shape, (AX_C[1] + dz - o[1]) / h), (Y + AX_C[2] - o[2]) / h])
        at = lambda F: map_coordinates(F.astype(np.float32), q, order=1, mode="constant")
        inside = at(wet0) > 0.5
        ux, uy = at(U[0]), at(U[2])                 # in-plane: hx.json x and z (image x and y)
        speed = np.sqrt(ux ** 2 + uy ** 2 + at(U[1]) ** 2)
        if top is None:
            top = np.percentile(speed[inside], 96)
        s = np.hypot(ux, uy); dx, dy = ux / (s + 1e-9), uy / (s + 1e-9)
        rel = np.clip(speed / top, 0, 1)
        fall = np.ones_like(X, np.float32)
        # colour runs from where this fluid comes in to where it leaves (the heat changing hands: drawn, not solved)
        along = np.clip(((X + EX) / (2 * EX)) if ax == 0 else ((Y + EZ) / (2 * EZ)), 0, 1)
        if np.mean((ux if ax == 0 else uy)[inside]) < 0:
            along = 1 - along
        col = np.array(c0) * (1 - along[..., None]) + np.array(c1) * along[..., None]
        # LIC: smooth noise averaged along each pixel's own streamline, both ways; the window travels downstream with
        # phase, and the step grows with the speed, so fast flow moves faster
        jj, ii = np.mgrid[0:ny, 0:nx].astype(np.float32)
        acc, wsum = np.zeros((PHASES, ny, nx), np.float32), np.zeros(PHASES)
        step = (0.8 + 2.2 * rel ** 0.7).astype(np.float32)
        dx, dy = dx.astype(np.float32), dy.astype(np.float32)
        for sign in (1.0, -1.0):
            px, py = ii.copy(), jj.copy()
            for k in range(36):
                n = map_coordinates(noise, [py, px], order=1, mode="reflect")
                for p in range(PHASES):
                    w = 0.5 + 0.5 * np.cos(2 * np.pi * (sign * k / 24.0 + p / PHASES))
                    acc[p] += w * n; wsum[p] += w
                a_ = map_coordinates(dx, [py, px], order=1, mode="nearest")
                b_ = map_coordinates(dy, [py, px], order=1, mode="nearest")
                h_ = map_coordinates(step, [py, px], order=1, mode="nearest")
                px += sign * h_ * a_; py += sign * h_ * b_
        acc /= wsum[:, None, None]
        spread = 3.2 * acc[0][inside].std()
        for p in range(PHASES):
            lic = np.clip(0.5 + acc[p] / spread, 0, 1)
            lic = lic * lic * (3 - 2 * lic)
            bright = (0.30 + 0.70 * rel ** 0.5) * (0.35 + 1.15 * lic)
            rgb = np.clip(col * bright[..., None] + 0.35 * np.clip(lic - 0.7, 0, 1)[..., None] * rel[..., None], 0, 1)
            rgb = rgb * inside[..., None]
            # a soft glow: the dye lit from within, spilling a little past its own streaks
            halo = np.stack([gaussian_filter(rgb[..., c], 7) for c in range(3)], -1)
            rgb = np.clip(rgb + 0.55 * halo * inside[..., None], 0, 1)
            img = np.zeros((ny, nx, 4)); img[..., :3] = rgb * fall[..., None]; img[..., 3] = inside * fall
            Image.fromarray((255 * img[::-1]).astype(np.uint8), "RGBA").save(f"{out}/{fluid}-{L}-{p}.png", compress_level=3)
        print(fluid, "layer", L, "section share", inside.mean().round(3), "top speed m/s", float(top), flush=True)
json.dump({"lo": LO.tolist(), "hi": HI.tolist(), "z": Z, "depths": DEPTHS, "fluids": ["cold", "hot"],
           "axes": {"cold": 0 if FAX["cold"] == "x" else 1, "hot": 0 if FAX["hot"] == "x" else 1},
           "width": 2 * EX, "height": 2 * EZ, "halfDepth": float(-mv[:, 1].min() if False else np.abs(mv[:, 1]).max()),
           "fillRange": {"x": [-EX - 4, EX + 4], "y": [-EZ - 4, EZ + 4]}}, open(f"{out}/cut.json", "w"))
