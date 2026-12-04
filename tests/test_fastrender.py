"""loadpath.fastrender: the Embree ray-traced renders frame the part, light it
from above (AO + key shadow), draw a ground shadow, and honour per-mesh colour."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loadpath.fastrender import available, render  # noqa: E402


def _img(meshes, **kw):
    from PIL import Image

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.png")
        render(meshes, p, size=(320, 180), ao_samples=4, shadow_samples=2, **kw)
        return np.asarray(Image.open(p).convert("RGB")).astype(float)


def test_box_is_framed_lit_and_grounded():
    import trimesh

    if not available():
        return
    im = _img(trimesh.creation.box((10, 10, 10)))
    assert im.shape == (180, 320, 3)
    dark = (im.sum(2) < 3 * 245)
    ys, xs = np.nonzero(dark)
    # the part sits inside the frame with margin and is not the whole frame
    assert 0 < ys.min() and ys.max() < 179 and 0 < xs.min() and xs.max() < 319
    # the top face is brighter than a side face (light from above)
    assert im[ys.min() + 8, im.shape[1] // 2].mean() > im[ys.max() - 25, im.shape[1] // 2 - 20].mean() - 1
    # the corners are background (the ground fades out)
    assert im[0, 0].min() > 250 and im[-1, -1].min() > 250


def test_mesh_colour_is_used():
    import trimesh

    if not available():
        return
    im = _img([(trimesh.creation.box((10, 10, 10)), (0.9, 0.1, 0.1))])
    r, g, b = im[90, 160]
    assert r > g + 40 and r > b + 40


if __name__ == "__main__":
    test_box_is_framed_lit_and_grounded()
    test_mesh_colour_is_used()
    print("ok")
