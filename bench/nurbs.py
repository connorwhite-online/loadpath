"""Compare grid evaluation to the original einsum and fit a known C2 shoulder.

OPENBLAS_NUM_THREADS=1 python bench/nurbs.py  (installed with [surface])
Timings include basis lookup on a warm cache. Only evaluate the patch, not
construction, tessellation, STEP transfer, or validation.
"""
from timeit import repeat

import numpy as np

from loadpath import surfacing as S


def grid(n, m):
    s = S.Surface(np.random.default_rng(403).normal(size=(n, n, 3)))
    t = np.linspace(0, 1, m)

    def direct():
        a = S.basis(n, 3, False, t)
        b = S.basis(n, 3, False, t)
        return np.einsum("ai,ijk,bj->abk", a, s.poles, b)

    np.testing.assert_allclose(s(t, t), direct(), atol=1e-12, rtol=1e-12)
    old = np.median(repeat(direct, number=1, repeat=7))
    new = np.median(repeat(lambda: s(t, t), number=100, repeat=7)) / 100
    print(f"{n}x{n} poles, {m}x{m} samples   {old*1000:.3f} ms -> {new*1000:.3f} ms   {old/new:.1f}x")


def shoulder():
    u, v = np.meshgrid(np.linspace(0, 1, 81), np.linspace(0, 1, 21), indexing="ij")
    points = np.stack((50*u, 10*v, 600 * np.maximum(0.2 - u, 0)**3 * (1 + v)), axis=2)
    fixed = S.fit_surface(points, (5, 4), fair=0)
    adaptive = S.fit_surface(points, (5, 4), tolerance=0.01)
    a, b = fixed.fit["maxDeviation"], adaptive.fit["maxDeviation"]
    print(f"5x4 poles, shoulder grid max error   {a:.6f} mm -> {b:.6f} mm   {a/b:.1f}x")


if __name__ == "__main__":
    for size in ((4, 64), (16, 100), (24, 160)):
        grid(*size)
    shoulder()
