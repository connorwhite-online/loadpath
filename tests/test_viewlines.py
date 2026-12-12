"""viewlines: a concept image's marks become 3D lines on the generated mesh. Checked on the bench's remote:
the clean form rendered from a three-quarter view is the picture, its true top edge (z = 16, rounded
rectangle 140 x 44, 8 mm corners) the marks, the noisy mesh (typical, seed 0, pitch 1.0) the input.
The remote has the symmetry of a 180 degree turn about z, so a silhouette cannot tell a pose from that turn
of it: the pose error is taken modulo it. A line lying on a melted edge cannot sit on the true corner (the
shoulder is about 0.9 mm inside it): that floor is measured here, not assumed."""
import math

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from loadpath import viewlines as vl
from loadpath.benchmarks.generated import generate, truth
from loadpath.raster import Camera, render, shade_image


def _loop(n=720):
    a, b, r = 70.0, 22.0, 8.0
    P = []
    for ang in np.linspace(0, 2 * np.pi, n, endpoint=False):
        d = np.array([math.cos(ang), math.sin(ang)])
        lo, hi = 0.0, 200.0
        for _ in range(50):
            m = 0.5 * (lo + hi)
            q = np.abs(d * m) - np.array([a - r, b - r])
            v = np.linalg.norm(np.maximum(q, 0)) + min(q.max(), 0) - r
            lo, hi = (lo, m) if v > 0 else (m, hi)
        P.append(d * lo)
    return np.c_[np.array(P), np.full(n, 16.0)]


def _dense(P, step=0.05):
    Q = np.vstack([P, P[:1]])
    return np.vstack([a + (b - a) * np.linspace(0, 1, max(int(np.linalg.norm(b - a) / step), 1), endpoint=False)[:, None]
                      for a, b in zip(Q[:-1], Q[1:])])


def test_segment_matches_render():
    cam = Camera(direction=(0.55, 0.75, -0.6), up=(0, 0, 1), width=400, height=320)
    r = render(truth("remote", 0.5), cam)
    m = vl.segment_image(shade_image(r))
    assert vl._iou(m, r["mask"]) > 0.97


def test_remote_marks_to_mesh():
    mesh, info = generate("remote", "typical", 0, 1.0)
    cam = Camera(direction=(0.55, 0.75, -0.6), up=(0, 0, 1), width=800, height=640)
    r = render(truth("remote", 0.5), cam)
    L = _loop()
    uv = cam.project(L)[:, :2]
    v = vl.fit_view(mesh, shade_image(r))
    B = np.stack([cam.right, cam.up, cam.forward])
    Rz = np.diag([-1.0, -1.0, 1.0])
    pose = min(vl._angle(B, v.frame), vl._angle(B @ Rz, v.frame))
    assert pose < 8.0 and v.ok and v.iou > 0.95 and v.residual_px < 3.0, (pose, v.to_dict())
    tree = cKDTree(_dense(L))
    # mark only the quarter of the loop nearest the camera: the other three are the mirror images
    n = len(L)
    q = np.arange(n) * 4 // n
    near = np.argmin([cam.project(L[q == k])[:, 2].mean() for k in range(4)])
    part = uv[q == near]
    lines = vl.lines_from_view(mesh, v, [{"points_px": part, "closed": False}], symmetry=info["mirrors"])
    vis = [ln for ln in lines if not ln["mirror"]]
    mir = [ln for ln in lines if ln["mirror"]]
    assert vis and mir
    e = np.concatenate([tree.query(ln["points"])[0] for ln in vis])
    # the floor: the true loop pulled onto the mesh (the melted shoulder is inside the corner)
    floor = np.sqrt((tree.query(trimesh.proximity.closest_point(mesh, L)[0])[0] ** 2).mean())
    assert np.sqrt((e ** 2).mean()) < 1.6 * floor + 0.3, (np.sqrt((e ** 2).mean()), floor)
    # the hidden three quarters are held by the mirrors: the true loop is covered
    P = np.vstack([ln["points"] for ln in lines])
    cover = (cKDTree(P).query(L)[0] < 2.0).mean()
    assert cover > 0.8, cover
    sn = [vl.snap_to_crest(mesh, ln) for ln in vis]
    e2 = np.concatenate([tree.query(ln["points"])[0] for ln in sn])
    assert np.sqrt((e2 ** 2).mean()) <= np.sqrt((e ** 2).mean()) + 0.1 and all("snapped" in s for s in sn)


def test_runs_off_the_silhouette():
    box = trimesh.creation.box(extents=(40, 40, 20))
    cam = Camera(direction=(0.3, 0.5, -0.8), up=(0, 0, 1), width=400, height=400)
    r = render(box, cam)
    v = vl.View(camera=cam, frame=np.stack([cam.right, cam.up, cam.forward]), perspective=False, residual_px=0.5,
                residual_mm=0.5 * cam.ortho / 400, iou=1.0, mm_per_px=cam.ortho / 400, ok=True, ortho_residual_px=0.5)
    ys, xs = np.nonzero(r["mask"])
    cx, cy = xs.mean(), ys.mean()
    # a mark from inside the part out past its outline: the line ends at the rim (a pixel or two snapped) ...
    out = vl.lines_from_view(box, v, [[[cx, cy], [xs.max() + 60.0, cy]]])
    assert len(out) == 1 and out[0]["ends"][1] == "split" and out[0]["rim_samples"] <= 3
    # ... and a mark that follows the outline 1 px outside it is snapped onto the rim and says so
    x0 = xs.min()
    col = np.nonzero(r["mask"][:, x0 + 2])[0]
    rim = vl.lines_from_view(box, v, [[[x0 - 1.0, col.min() + 3], [x0 - 1.0, col.max() - 3]]])
    assert rim and rim[0]["mode"] == "rim" and rim[0]["rim_samples"] > 10


if __name__ == "__main__":
    import time
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            f()
            print(name, "ok", round(time.time() - t, 1), "s")
