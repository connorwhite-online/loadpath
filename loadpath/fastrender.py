"""
In-process ray-traced renders: no browser, no GPU, no Blender.

Embree (`embreex`, a pip wheel: `pip install loadpath[raytrace]`; kept out of `render` because it
switches trimesh's own ray queries to Embree and that moves support-area numbers) intersects a BVH of the mesh; primary rays,
ambient occlusion under a sky dome, a soft area-light key shadow, a rim and a
shadow-catcher ground are all shaded from those rays. A 3840x2160 frame of a
30k-face part takes about a second or two on four cores; docs/development-notes/SPEED-LOG.md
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
from numba import prange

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
    vs, fs, cs, ns, off = [], [], [], [], 0
    for item in meshes:
        m, col = item if isinstance(item, tuple) else (item, CLAY)
        m = trimesh.Trimesh(m.vertices, m.faces, process=False)
        m.merge_vertices(merge_tex=True, merge_norm=True)
        v, f, n = _creased(np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64))
        vs.append(v)
        ns.append(n)
        fs.append(f.astype(np.int32) + off)
        cs.append(np.broadcast_to(np.asarray(col, float), (len(v), 3)))
        off += len(v)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(cs), np.concatenate(ns)


def _creased(V, F, angle=40.0):
    """(vertices, faces, vertex normals), a vertex once for each normal it has. A face's corner is smoothed with the faces round it that lie within `angle` of
    that face, each by its corner's angle and its area. Grouping faces by any path of gentle steps between them instead put a top face and the wall
    under it in one group, because they join through a round somewhere else: their square edge was drawn as a wavy round one."""
    e = [V[F[:, (k + 1) % 3]] - V[F[:, k]] for k in range(3)]
    fn = np.cross(e[0], -e[2])
    area = np.linalg.norm(fn, axis=1)
    fn /= area[:, None] + 1e-30
    unit = [x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-30) for x in e]
    wide = np.stack([np.arccos(np.clip(-(unit[k] * unit[k - 1]).sum(1), -1, 1)) for k in range(3)], 1).ravel()
    wide *= np.repeat(area, 3)                                   # by area too, or a flat side turns with the sliver of a round it runs into
    at, face = F.ravel(), np.repeat(np.arange(len(F)), 3)
    order = np.argsort(at, kind="stable")
    count = np.bincount(at, minlength=len(V))
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    out = np.zeros((len(at), 3))
    for k in range(int(count.max(initial=0))):                   # the k-th face round each corner's vertex
        c = np.flatnonzero(count[at] > k)
        other = order[first[at[c]] + k]
        near = (fn[face[c]] * fn[face[other]]).sum(1) > np.cos(np.radians(angle))
        out[c[near]] += fn[face[other[near]]] * wide[other[near], None]
    size = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(size > 1e-12, out / np.maximum(size, 1e-12), fn[face])
    _, one, back = np.unique(np.column_stack([at, np.round(out * 1e4).astype(np.int64)]), axis=0, return_index=True, return_inverse=True)
    return V[at[one]], back.reshape(-1, 3), out[one]


def render(meshes, path, size=(3840, 2160), view=(24, -58), fov=20.0, quality="final", ao_samples=None, shadow_samples=None,
           ground=True, background=(1.0, 1.0, 1.0), threads=None, seed=0, stride=None, camera=None):
    """Render `meshes` (a trimesh, or a list of (trimesh, rgb)) to `path`. Returns the path. `camera=(eye, target, up)` overrides the auto-fit view (`view` and the fit are then ignored). `seed` fixes
    the sampling noise: the same scene and seed give the same image, and a pixel keeps its sample pattern from
    frame to frame. `background` is any RGB in 0-1. `quality`: "preview"
    (4 AO + 2 shadow rays) or "final" (12 + 6). AO and the key shadow are traced on every `stride`-th pixel
    each way (preview 3, final 2, one less below 2 Mpx) and spread edge-aware."""
    _gbuffer, _shade = _kernels()
    q_ao, q_sh, q_stride = {"preview": (4, 2, 3), "final": (12, 6, 2)}[quality]
    ao_samples, shadow_samples = ao_samples or q_ao, shadow_samples or q_sh
    from embreex import mesh_construction as mc
    from embreex import rtcore_scene as rs
    from PIL import Image

    threads = threads or os.cpu_count() or 1
    W, H = size
    V, F, C, VN = _parts(meshes)
    scene = rs.EmbreeScene()
    mc.TriangleMesh(scene, V.astype(np.float32), F)
    lo, hi = V.min(0), V.max(0)
    rad = float(np.linalg.norm(hi - lo)) / 2
    if camera is not None:           # (eye, target, up): replaces the auto-fit view
        e_, tg_, up_ = (np.asarray(x, float) for x in camera)
        d = (e_ - tg_) / np.linalg.norm(e_ - tg_)
        r = np.cross(up_, d)
        r /= np.linalg.norm(r)
        u = np.cross(d, r)
    else:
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
    if camera is not None:
        eye = e_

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
    N = np.empty((W * H, 3), np.float32)
    alb = np.empty((W * H, 3), np.float32)
    _gbuffer(pid, uu, vv, gid, tfar, V.astype(np.float32), F, VN.astype(np.float32), C.astype(np.float32), W, H, eye32, nd32, r32, u32,
             np.float32(t * asp), np.float32(t), N, alb)
    hit = pid >= 0
    stride = stride or (q_stride if W * H > 2_000_000 else max(1, q_stride - 1))
    Ws, Hs = (W + stride - 1) // stride, (H + stride - 1) // stride
    sidx = ((np.arange(Hs)[:, None] * stride) * W + np.arange(Ws)[None, :] * stride).ravel()
    sidx = sidx[hit[sidx]]                       # the pixels that get rays
    key = d + 0.45 * r + np.array([0, 0, 0.9])
    key /= np.linalg.norm(key)
    chunk = 1 << 18
    vis_s = np.zeros(len(sidx), np.float32)
    sh_s = np.zeros(len(sidx), np.float32)

    def light(ci):
        """AO under the sky dome (cosine-sampled, stratified) and the soft key shadow for one slice of the sample pixels."""
        sl = slice(ci * chunk, (ci + 1) * chunk)
        ix = sidx[sl]
        m = len(ix)
        rng = np.random.default_rng([seed, ci])
        Ns = N[ix].astype(np.float64)
        Pt = eye + rays(ix).astype(np.float64) * tfar[ix][:, None]
        Po = (Pt + Ns * (rad * 2e-4)).astype(np.float32)
        aux = np.where(np.abs(Ns[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        tx = np.cross(aux, Ns)
        tx /= np.linalg.norm(tx, axis=1, keepdims=True)
        ty = np.cross(Ns, tx)
        v = np.zeros(m)
        for k in range(ao_samples):
            u1 = (rng.random(m) + k) / ao_samples
            ph = 2 * np.pi * rng.random(m)
            rr = np.sqrt(u1)
            dd = tx * (rr * np.cos(ph))[:, None] + ty * (rr * np.sin(ph))[:, None] + Ns * np.sqrt(1 - u1)[:, None]
            blk = scene.run(Po, dd.astype(np.float32), dists=rad * 0.6, query="OCCLUDED") >= 0
            v += (~blk) * (0.5 + 0.5 * dd[:, 2])
        vis_s[sl] = v / max(ao_samples, 1)
        free = np.zeros(m)
        for k in range(shadow_samples):
            L = key[None] + (rng.random((m, 3)) - 0.5) * 0.3     # area light: ~9 degrees across
            L /= np.linalg.norm(L, axis=1, keepdims=True)
            free += scene.run(Po, L.astype(np.float32), dists=rad * 40, query="OCCLUDED") < 0
        sh_s[sl] = free / max(shadow_samples, 1)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(light, range((len(sidx) + chunk - 1) // chunk)))
    grid_v = np.zeros(Hs * Ws, np.float32)
    grid_s = np.zeros(Hs * Ws, np.float32)
    ok = np.zeros(Hs * Ws, np.uint8)
    gi = ((sidx // W) // stride) * Ws + (sidx % W) // stride
    grid_v[gi], grid_s[gi], ok[gi] = vis_s, sh_s, 1
    key32 = key.astype(np.float32)
    hv = key + d
    hv = (hv / np.linalg.norm(hv)).astype(np.float32)
    img = np.empty((H, W, 3), np.uint8)
    _shade(N, alb, gid, tfar, grid_v, grid_s, ok, W, H, Ws, Hs, stride, key32, hv, (-d).astype(np.float32),
           eye32, nd32, r32, u32, np.float32(t * asp), np.float32(t), np.float32(rad),
           np.asarray([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2], np.float32), np.asarray(background, np.float32), img)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(img).save(path, compress_level=1)
    return path


def _njit(f):
    import numba

    return numba.njit(parallel=True, cache=True, fastmath=True)(f)


def _gbuffer_py(pid, uu, vv, gid, tfar, V, F, VN, C, W, H, eye, nd, r, u, tx_, ty_, N, alb):
    for i in prange(W * H):
        if pid[i] < 0:
            N[i, 0] = N[i, 1] = N[i, 2] = 0.0
            alb[i, 0] = alb[i, 1] = alb[i, 2] = 0.0
            continue
        x, y = i % W, i // W
        px = ((x + 0.5) * 2.0 / W - 1.0) * tx_
        py = (1.0 - (y + 0.5) * 2.0 / H) * ty_
        dx = nd[0] + px * r[0] + py * u[0]
        dy = nd[1] + px * r[1] + py * u[1]
        dz = nd[2] + px * r[2] + py * u[2]
        ln = (dx * dx + dy * dy + dz * dz) ** 0.5
        dx, dy, dz = dx / ln, dy / ln, dz / ln
        if gid[i] == 1:
            nx, ny, nz = 0.0, 0.0, 1.0
            a0 = a1 = a2 = 1.0
        else:
            f = F[pid[i]]
            w0 = 1.0 - uu[i] - vv[i]
            nx = VN[f[0], 0] * w0 + VN[f[1], 0] * uu[i] + VN[f[2], 0] * vv[i]
            ny = VN[f[0], 1] * w0 + VN[f[1], 1] * uu[i] + VN[f[2], 1] * vv[i]
            nz = VN[f[0], 2] * w0 + VN[f[1], 2] * uu[i] + VN[f[2], 2] * vv[i]
            a0 = C[f[0], 0] * w0 + C[f[1], 0] * uu[i] + C[f[2], 0] * vv[i]
            a1 = C[f[0], 1] * w0 + C[f[1], 1] * uu[i] + C[f[2], 1] * vv[i]
            a2 = C[f[0], 2] * w0 + C[f[1], 2] * uu[i] + C[f[2], 2] * vv[i]
        ln = (nx * nx + ny * ny + nz * nz) ** 0.5 + 1e-30
        nx, ny, nz = nx / ln, ny / ln, nz / ln
        s = nx * dx + ny * dy + nz * dz
        if s > 0 and gid[i] == 1:                    # the ground from below
            nz = -nz
        elif s > 0:
            p, q = V[f[0]], V[f[1]]
            e0, e1, e2, g0, g1, g2 = q[0] - p[0], q[1] - p[1], q[2] - p[2], V[f[2], 0] - p[0], V[f[2], 1] - p[1], V[f[2], 2] - p[2]
            h0, h1, h2 = e1 * g2 - e2 * g1, e2 * g0 - e0 * g2, e0 * g1 - e1 * g0
            if (h0 * nx + h1 * ny + h2 * nz) * (h0 * dx + h1 * dy + h2 * dz) > 0:          # seen from behind: face the viewer (open or flipped meshes)
                nx, ny, nz = -nx, -ny, -nz
            else:                                    # the smoothed normal leans over the edge of sight, its face does not. Turned round it drew a line of black
                nx, ny, nz = nx - s * dx, ny - s * dy, nz - s * dz                         # dots along a puck's rounded rib, read as a saw-tooth edge
                ln = (nx * nx + ny * ny + nz * nz) ** 0.5 + 1e-30
                nx, ny, nz = nx / ln, ny / ln, nz / ln
        N[i, 0], N[i, 1], N[i, 2] = nx, ny, nz
        alb[i, 0], alb[i, 1], alb[i, 2] = a0, a1, a2


def _shade_py(N, alb, gid, tfar, gv, gs, ok, W, H, Ws, Hs, stride, key, hv, view, eye, nd, r, u, tx_, ty_, rad, cxy, bg, img):
    inv = 1.0 / (1.0 - np.exp(-1.5))
    for y in prange(H):
        for x in range(W):
            i = y * W + x
            if N[i, 0] == 0.0 and N[i, 1] == 0.0 and N[i, 2] == 0.0:
                for c in range(3):
                    img[y, x, c] = np.uint8(min(max(bg[c], 0.0), 1.0) * 255.0 + 0.5)
                continue
            nx, ny, nz = N[i, 0], N[i, 1], N[i, 2]
            t = tfar[i]
            # edge-aware spread of the sampled AO / shadow: 3x3 samples weighted by normal, depth and distance
            cx, cy = x / stride, y / stride
            sx0, sy0 = int(cx), int(cy)
            wsum = vs = ss = 0.0
            for dy_ in range(-1, 3):
                for dx_ in range(-1, 3):
                    sx, sy = sx0 + dx_, sy0 + dy_
                    if sx < 0 or sy < 0 or sx >= Ws or sy >= Hs or ok[sy * Ws + sx] == 0:
                        continue
                    j = min(sy * stride, H - 1) * W + min(sx * stride, W - 1)
                    nd_ = max(0.0, nx * N[j, 0] + ny * N[j, 1] + nz * N[j, 2])
                    dt = (t - tfar[j]) / (0.01 * rad)
                    ddx, ddy = cx - sx, cy - sy
                    w = nd_ ** 8 * np.exp(-dt * dt - 0.5 * (ddx * ddx + ddy * ddy) / 0.6)
                    if gid[j] != gid[i]:
                        w = 0.0
                    wsum += w
                    vs += w * gv[sy * Ws + sx]
                    ss += w * gs[sy * Ws + sx]
            if wsum < 1e-6:                      # no sample on this surface nearby: the nearest one
                sx, sy = min(int(cx + 0.5), Ws - 1), min(int(cy + 0.5), Hs - 1)
                wsum, vs, ss = 1.0, gv[sy * Ws + sx], gs[sy * Ws + sx]
            vis, shf = vs / wsum, ss / wsum
            ndl = max(0.0, nx * key[0] + ny * key[1] + nz * key[2])
            spec = shf * max(0.0, nx * hv[0] + ny * hv[1] + nz * hv[2]) ** 60
            rim = max(0.0, nx * (view[0]) + ny * view[1] + nz * (view[2] + 0.6)) * 0.12
            up = 0.5 + 0.5 * nz
            amb = (up + (1.0 - up) * 0.49) * vis
            sh = 0.55 * amb + 0.75 * ndl * shf
            if gid[i] == 1:
                px = ((x + 0.5) * 2.0 / W - 1.0) * tx_
                py = (1.0 - (y + 0.5) * 2.0 / H) * ty_
                dx = nd[0] + px * r[0] + py * u[0]
                dy = nd[1] + px * r[1] + py * u[1]
                dz = nd[2] + px * r[2] + py * u[2]
                ln = (dx * dx + dy * dy + dz * dz) ** 0.5
                gx = eye[0] + dx / ln * t - cxy[0]
                gy = eye[1] + dy / ln * t - cxy[1]
                fall = min(max(1.0 - (gx * gx + gy * gy) ** 0.5 / (rad * 3.0), 0.0), 1.0)
                k = 1.0 - min(max(1.0 - sh / 0.85, 0.0), 1.0) * 0.55 * fall
                for c in range(3):
                    lin = bg[c] * k
                    lin = (1.0 - np.exp(-lin * 1.5)) * inv
                    img[y, x, c] = np.uint8(min(max(lin, 0.0), 1.0) ** (1 / 2.2) * 255.0 + 0.5)
            else:
                for c in range(3):
                    lin = alb[i, c] * sh + alb[i, c] * rim + 0.06 * spec
                    lin = (1.0 - np.exp(-lin * 1.5)) * inv
                    img[y, x, c] = np.uint8(min(max(lin, 0.0), 1.0) ** (1 / 2.2) * 255.0 + 0.5)


_gbuffer = _shade = None


def _kernels():
    global _gbuffer, _shade
    if _gbuffer is None:
        _gbuffer, _shade = _njit(_gbuffer_py), _njit(_shade_py)
    return _gbuffer, _shade
