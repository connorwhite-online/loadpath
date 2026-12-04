"""
In-process ray-traced renders: no browser, no GPU, no Blender.

Embree (`embreex`, a pip wheel: `pip install loadpath[raytrace]`; kept out of `render` because it
switches trimesh's own ray queries to Embree and that moves support-area numbers) intersects a BVH of the mesh; primary rays,
ambient occlusion under a sky dome, a soft area-light key shadow, a rim and a
shadow-catcher ground are all shaded from those rays. A 3840x2160 frame of a
30k-face part takes about a second or two on four cores; docs/SPEED-LOG.md
has the measured numbers and the comparison against docs/render3d.py (three.js
in headless Chromium, ~3 s a set, 1.3 s of it browser start-up).

Camera, lights and ground come from the part's bounds, so nothing is tuned by
hand: the view fits the vertices with the same margin as render3d, the key
sits over the viewer's right shoulder, and the ground sits at the part's
lowest point. Assumed (not checked against Cycles): Lambert + a Blinn-Phong
highlight; the sky is a two-colour hemisphere like render3d's; AO radius is
0.6 of the part's half-diagonal. three.js stays for the interactive viewer.

    from loadpath.fastrender import render
    render(mesh, "out.png", size=(3840, 2160))
    render([(body, (0.78, 0.78, 0.8)), (motor, (0.2, 0.2, 0.22))], "out.png")
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

__all__ = ["render", "available"]

CLAY = (0.78, 0.78, 0.80)


def available() -> bool:
    try:
        import embreex  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _basis(view):
    e, a = np.radians(view[0]), np.radians(view[1])
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    r = np.cross([0, 0, 1.0], d)
    r /= np.linalg.norm(r)
    return d, r, np.cross(d, r)


def _parts(meshes):
    import trimesh

    if hasattr(meshes, "faces"):
        meshes = [(meshes, CLAY)]
    vs, fs, cs, off = [], [], [], 0
    for item in meshes:
        m, col = item if isinstance(item, tuple) else (item, CLAY)
        sm = trimesh.graph.smooth_shade(m, angle=np.radians(40))   # creased normals, like render3d
        vs.append(np.asarray(sm.vertices, np.float64))
        fs.append(np.asarray(sm.faces, np.int32) + off)
        cs.append(np.broadcast_to(np.asarray(col, float), (len(sm.vertices), 3)))
        off += len(sm.vertices)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(cs), meshes


def _vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-30)


def render(meshes, path, size=(3840, 2160), view=(24, -58), fov=20.0, ao_samples=12, shadow_samples=6,
           ground=True, background=(1.0, 1.0, 1.0), threads=None, seed=0):
    """Render `meshes` (a trimesh, or a list of (trimesh, rgb)) to `path`. Returns the path."""
    from embreex import mesh_construction as mc
    from embreex import rtcore_scene as rs
    from PIL import Image

    threads = threads or os.cpu_count() or 1
    W, H = size
    V, F, C, _ = _parts(meshes)
    VN = _vertex_normals(V, F)
    scene = rs.EmbreeScene()
    mc.TriangleMesh(scene, V.astype(np.float32), F)
    lo, hi = V.min(0), V.max(0)
    rad = float(np.linalg.norm(hi - lo)) / 2
    d, r, u = _basis(view)
    # ground: a plane at the lowest point, big enough to catch the shadow; its own triangles join the BVH
    zg = lo[2] - 1e-3 * rad
    if ground:
        g = rad * 3
        cx0, cy0 = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        gv = np.array([[cx0 - g, cy0 - g, zg], [cx0 + g, cy0 - g, zg], [cx0 + g, cy0 + g, zg], [cx0 - g, cy0 + g, zg]])
        mc.TriangleMesh(scene, gv.astype(np.float32), np.array([[0, 1, 2], [0, 2, 3]], np.int32))
    nF = len(F)

    # camera fit: every vertex inside the frustum with a 6% margin (render3d's rule)
    P = V[:: max(1, len(V) // 20000)]
    t = np.tan(np.radians(fov / 2))
    asp = W / H
    pr, pu, pd = P @ r, P @ u, P @ d
    cx, cy, zc = (pr.min() + pr.max()) / 2, (pu.min() + pu.max()) / 2, pd.mean()
    z = pd - zc
    dist = float(np.max(np.maximum(1.06 * np.abs(pr - cx) / (t * asp) + z, 1.06 * np.abs(pu - cy) / t + z)))
    eye = (cx * r + cy * u + zc * d) + dist * d

    def parallel(fn, n):
        edges = np.linspace(0, n, threads + 1).astype(int)
        with ThreadPoolExecutor(threads) as ex:
            return list(ex.map(lambda i: fn(edges[i], edges[i + 1]), range(threads)))

    r32, u32, nd32 = r.astype(np.float32), u.astype(np.float32), (-d).astype(np.float32)
    eye32 = eye.astype(np.float32)
    sx, sy = np.float32(2 * t * asp / W), np.float32(2 * t / H)

    def rays(ix):
        """Unit directions of the pixels `ix` (flat indices), float32."""
        px = ((ix % W).astype(np.float32) + 0.5) * sx - np.float32(t * asp)
        py = np.float32(t) - ((ix // W).astype(np.float32) + 0.5) * sy
        Dk = nd32[None] + px[:, None] * r32 + py[:, None] * u32
        Dk /= np.sqrt((Dk * Dk).sum(1, keepdims=True))
        return Dk

    def prim(a, b):
        Dk = rays(np.arange(a, b))
        Ok = np.ascontiguousarray(np.broadcast_to(eye32, Dk.shape))
        o = scene.run(Ok, Dk, output=1)
        return o["tfar"], o["primID"], o["u"], o["v"], o["geomID"]

    res = parallel(prim, W * H)
    tfar, pid, uu, vv, gid = (np.concatenate([x[k] for x in res]) for k in range(5))
    hit = pid >= 0
    idx_all = np.nonzero(hit)[0]
    key = d + 0.45 * r + np.array([0, 0, 0.9])
    key /= np.linalg.norm(key)
    hv = key + d
    hv /= np.linalg.norm(hv)
    cxy = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
    bg = np.asarray(background)
    out = np.empty((len(idx_all), 3), np.float32)
    chunk = 1 << 18

    def shade(ci):
        """Everything after the primary hit, for one slice of the hit pixels; numpy
        releases the GIL on arrays this size, so slices run on all cores."""
        sl = slice(ci * chunk, (ci + 1) * chunk)
        idx = idx_all[sl]
        n = len(idx)
        rng = np.random.default_rng([seed, ci])
        isg = gid[idx] == 1
        pid_i, u_i, v_i, t_i = pid[idx], uu[idx], vv[idx], tfar[idx]
        Dh = rays(idx)
        Pt = eye + Dh.astype(np.float64) * t_i[:, None]
        f = F[np.where(isg, 0, pid_i)]
        w0 = 1 - u_i - v_i
        N = VN[f[:, 0]] * w0[:, None] + VN[f[:, 1]] * u_i[:, None] + VN[f[:, 2]] * v_i[:, None]
        alb = C[f[:, 0]] * w0[:, None] + C[f[:, 1]] * u_i[:, None] + C[f[:, 2]] * v_i[:, None]
        N[isg] = (0, 0, 1)
        alb[isg] = (1, 1, 1)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-30
        N[(N * Dh).sum(1) > 0] *= -1       # face the viewer (open or flipped meshes)
        Po = (Pt + N * (rad * 2e-4)).astype(np.float32)
        aux = np.where(np.abs(N[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        tx = np.cross(aux, N)
        tx /= np.linalg.norm(tx, axis=1, keepdims=True)
        ty = np.cross(N, tx)
        vis, lit, spec = np.zeros(n), np.zeros(n), np.zeros(n)

        def light(sel, n_ao, n_sh):
            """AO under the sky dome and the soft key shadow (cosine-sampled, stratified)."""
            Ps, Ns, txs, tys = Po[sel], N[sel], tx[sel], ty[sel]
            m = len(Ps)
            if not m:
                return
            v = np.zeros(m)
            for k in range(n_ao):
                u1 = (rng.random(m) + k) / n_ao
                ph = 2 * np.pi * rng.random(m)
                rr = np.sqrt(u1)
                dd = txs * (rr * np.cos(ph))[:, None] + tys * (rr * np.sin(ph))[:, None] + Ns * np.sqrt(1 - u1)[:, None]
                blk = scene.run(Ps, dd.astype(np.float32), dists=rad * 0.6, query="OCCLUDED") >= 0
                v += (~blk) * (0.5 + 0.5 * dd[:, 2])
            vis[sel] = v / n_ao
            li, sp = np.zeros(m), np.zeros(m)
            for k in range(n_sh):
                L = key[None] + (rng.random((m, 3)) - 0.5) * 0.3     # area light: ~9 degrees across
                L /= np.linalg.norm(L, axis=1, keepdims=True)
                free = scene.run(Ps, L.astype(np.float32), dists=rad * 40, query="OCCLUDED") < 0
                li += np.clip((Ns * L).sum(1), 0, 1) * free
                sp += free * np.clip((Ns * hv).sum(1), 0, 1) ** 60
            lit[sel], spec[sel] = li / n_sh, sp / n_sh

        light(np.nonzero(~isg)[0], ao_samples, shadow_samples)
        light(np.nonzero(isg)[0], max(2, ao_samples // 3), max(2, shadow_samples // 2))   # smooth: fewer samples
        rim = np.clip((N * (-d + np.array([0, 0, 0.6]))[None]).sum(1), 0, 1) * 0.12
        up = 0.5 + 0.5 * N[:, 2]
        amb = (up * 1.0 + (1 - up) * 0.49) * vis
        lin = alb * (0.55 * amb + 0.75 * lit + rim)[:, None] + 0.06 * spec[:, None]
        if isg.any():   # ground: darkens to the shadow, fades into the background
            sh = 0.55 * amb[isg] + 0.75 * lit[isg]
            fall = np.clip(1 - np.linalg.norm(Pt[isg, :2] - cxy, axis=1) / (rad * 3), 0, 1)
            lin[isg] = bg[None] * (1 - np.clip(1 - sh / 0.85, 0, 1) * 0.55 * fall)[:, None]
        lin = (1 - np.exp(-lin * 1.5)) / (1 - np.exp(-1.5))    # soft shoulder, then sRGB
        out[sl] = np.clip(lin, 0, 1) ** (1 / 2.2)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(shade, range((len(idx_all) + chunk - 1) // chunk)))
    idx, srgb = idx_all, out
    img = np.empty((H * W, 3), np.float32)
    img[:] = np.asarray(background, np.float32)
    img[idx] = srgb
    img = _denoise(img.reshape(H, W, 3), hit.reshape(H, W))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
    return path


def _denoise(img, hit):
    """Light 3x3 blur on the interior of the part only (edges and the
    background untouched), to take the sampling grain off AO and shadow."""
    from scipy.ndimage import uniform_filter

    inner = hit.copy()
    inner[1:] &= hit[:-1]
    inner[:-1] &= hit[1:]
    inner[:, 1:] &= hit[:, :-1]
    inner[:, :-1] &= hit[:, 1:]
    blur = uniform_filter(img, size=(3, 3, 1))
    return np.where(inner[..., None], blur, img)
