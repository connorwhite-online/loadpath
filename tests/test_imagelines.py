"""imagelines: a block rendered with Lambert shading, one edge crisp and its collinear neighbour filleted
(r = 8 mm, 90 degrees), on a plain background with noise of 1 level and a blur of 0.8 px. The crisp edge must read as a
crease, the fillet as a soft line with a radius between a third and 1.6 times the truth (stated tolerance: the 10-90 % rise of a
ramp is 0.29 of it under this raking light and 0.59 is assumed, so the read is a lower bound)."""
import math

import numpy as np
import trimesh
from scipy import ndimage as ndi

from loadpath import imagelines as il
from loadpath.raster import Camera, render

R_TRUE = 8.0


def _prism(profile, y0, y1):
    n = len(profile)
    V = np.array([[x, y, z] for y in (y0, y1) for x, z in profile], float)
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i]]
    cx = np.mean(profile, axis=0)
    cap = lambda off, flip: [[off + 0, off + k, off + k + 1] if not flip else [off + 0, off + k + 1, off + k]
                             for k in range(1, n - 1)]
    F += cap(0, True) + cap(n, False)
    m = trimesh.Trimesh(V, F, process=True)
    trimesh.repair.fix_normals(m)
    return m


def _scene():
    crisp = [(-60, 0), (0, 0), (0, 30), (-60, 30)]
    arc = [(-R_TRUE + R_TRUE * math.sin(t), 30 - R_TRUE + R_TRUE * math.cos(t)) for t in np.linspace(math.pi / 2 * 0, math.pi / 2, 48)]
    # top face z = 30 up to x = -R, fillet to the vertical face x = 0
    fil = [(-60, 0), (0, 0)] + [(-R_TRUE + R_TRUE * math.sin(t), 30 - R_TRUE + R_TRUE * math.cos(t))
                                for t in np.linspace(math.pi / 2, 0, 48)] + [(-60, 30)]
    return [_prism(crisp, 0, 100), _prism(fil, 100, 200)]


def _picture(sigma_blur=0.8, seed=0):
    ms = _scene()
    cam = Camera(direction=(-0.55, 0.12, -0.83), up=(0, 0, 1), ortho=330.0, width=660, height=440)
    r = render(ms, cam)
    n = r["normal"]
    face = -(n @ cam.forward)
    n = np.where((face < 0)[..., None], -n, n)
    Ld = np.array([0.45, -0.25, 0.85])
    Ld /= np.linalg.norm(Ld)
    lam = np.clip(n @ Ld, 0, 1)
    img = np.full((440, 660, 3), 255.0)
    alb = np.array([0.25, 0.75, 0.35])
    m = r["mask"]
    img[m] = 255.0 * (0.12 + 0.85 * lam[m, None]) * alb[None]
    img = np.stack([ndi.gaussian_filter(img[..., c], sigma_blur) for c in range(3)], -1)
    img += np.random.default_rng(seed).normal(0, 1.0, img.shape)
    return np.clip(img, 0, 255), cam, r


def test_crisp_and_filleted_edge():
    img, cam, r = _picture()
    mask, minfo = il.foreground_mask(img)
    assert mask.mean() > 0.05
    strokes, info = il.detect_lines(img, mask)
    mm_px = cam.mm_per_pixel if not callable(getattr(cam, "mm_per_pixel", None)) else 330.0 / 660
    mm_px = 330.0 / 660
    # the two edges (top face / x = 0 face), found in the picture by projecting the edge's two ends
    def px(y):
        return cam.project(np.array([[0.0, y, 30.0]]))[0, :2]
    got = {}
    for name, y in (("crisp", 50.0), ("fillet", 150.0)):
        u, v = px(y)
        # the filleted edge's shading ramp straddles the corner: the stroke is within a few px of it
        best = None
        for s in strokes:
            P = s["points_px"]
            d = np.min(np.hypot(P[:, 0] - u, P[:, 1] - v))
            if d < 12 and (best is None or s["length_px"] > best["length_px"]):
                best = s
        assert best is not None, (name, len(strokes), info)
        got[name] = il._read(best, info, mm_px)
    assert got["crisp"][0] == "crease", (got, info)
    kind, r_est = got["fillet"]
    assert kind == "ridge" and R_TRUE / 3.0 <= r_est <= R_TRUE * 1.6, (got, info)


if __name__ == "__main__":
    test_crisp_and_filleted_edge()
    print("ok")
