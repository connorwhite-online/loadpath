# ci-group: resurface
"""A thin member held out to its minimum thickness is smooth, not bare facets (#224): reconstruct._smooth_surface.

Smoothing shrinks a thin member, so its vertices go back out, each by its own amount. Left there, the end of the motor mount's side posts
was 96 bare triangles meeting at up to 76 degrees."""
from types import SimpleNamespace

import numpy as np
import trimesh
from skimage import measure

import loadpath.reconstruct as rc
from loadpath.unevenness import facets

MIN = 3.0


def _post(step=1.0, turn=20.0):
    """A square post 2.6 mm wide, turned against the grid, smoothed and held out to 1.3 mm each way."""
    g = np.stack(np.meshgrid(*[np.arange(-n, n + step / 2, step) for n in (6, 6, 15)], indexing="ij"), -1)
    a = np.radians(turn)
    x, y = g[..., 0] * np.cos(a) + g[..., 1] * np.sin(a), g[..., 1] * np.cos(a) - g[..., 0] * np.sin(a)
    d = np.maximum(np.maximum(np.abs(x), np.abs(y)) - 1.3, np.abs(g[..., 2]) - 11.0)
    v, f, _, _ = measure.marching_cubes(np.clip(0.5 - d / step, 0.0, 1.0), 0.5, spacing=(step,) * 3)
    m = trimesh.Trimesh(v - (6, 6, 15), f[:, ::-1], process=True)
    m.fix_normals()
    m.metadata["halfThickness"] = np.full(len(m.vertices), 1.3)
    rc._smooth_surface(m, SimpleNamespace(pitch=2 * step, origin=np.zeros(3)), None, 40, min_member=MIN)
    return m, m.section([0, 0, 1], [0, 0, 0.1]).to_2D()[0].area


def test_a_member_held_at_its_minimum_has_no_bare_facets(monkeypatch):
    held, across = _post()
    assert held.is_watertight and not facets(held)
    monkeypatch.setattr(rc, "HOLD_ROUNDS", 0)                # the vertices left where the hold put them
    raw, before = _post()
    assert facets(raw)[0]["facets"] >= 4
    assert across > 0.99 * before                            # rounded, and no thinner
