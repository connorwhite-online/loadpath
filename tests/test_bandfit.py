"""bandfit: the fairest face inside a hard band round the samples."""
import numpy as np

from loadpath import bandfit


def _face(ripple):
    br = np.linspace(0.0, 1.0, 21)
    n = len(br) + 2
    g = bandfit._greville(br)
    U, V = np.meshgrid(g, g, indexing="ij")
    z = 5.0 * np.exp(-((U - 0.5) ** 2 + (V - 0.5) ** 2) / 0.05)            # a 5 mm bump on a 100 mm plate
    w = np.clip(np.minimum(np.minimum(U, 1 - U), np.minimum(V, 1 - V)) / 0.1 - 1, 0, 1)  # held edge rows stay clean
    z = z + ripple * w * np.sin(2 * np.pi * 5 * U) * np.cos(2 * np.pi * 5 * V)   # pole ripple
    C = np.stack([100 * U, 100 * V, z], -1).reshape(n, n, 3)
    return ("nurbs", C, br, br)


def _extrema(face):
    """Curvature extrema along the middle iso-curve (second difference of height, sign changes of its slope)."""
    u = np.linspace(0.02, 0.98, 400)
    z = bandfit.evaluate(face, u, np.full_like(u, 0.5))[0][:, 2]
    k = np.diff(z, 2)
    dk = np.diff(k)
    dk = dk[np.abs(dk) > 1e-9 * np.abs(k).max()]
    return int(np.sum(np.sign(dk[1:]) != np.sign(dk[:-1])))


def test_ripple_removed_inside_band():
    rough = _face(0.1)
    g = np.linspace(0.0, 1.0, 120)
    U, V = np.meshgrid(g, g, indexing="ij")
    u, v = U.ravel(), V.ravel()
    X = bandfit.evaluate(rough, u, v)[0]
    band = 0.15
    fair, rep = bandfit.fair_face(rough, X, band, uv=(u, v))
    assert rep["offsetMax"] <= band * 1.05, rep
    # the samples stay in the band measured on the new face itself
    _, _, dist = bandfit.project(fair, X)
    assert np.percentile(dist, 99) <= band * 1.05
    before, after, truth = _extrema(rough), _extrema(fair), _extrema(_face(0.0))
    assert after <= truth + 2 < before, (before, after, truth)
    # the bump without its ripple lies inside the band, so the fairest face is no rougher than it
    smooth = _face(0.0)
    e_truth = float(np.sum((bandfit.energy(smooth[2], smooth[3]) @ smooth[1].reshape(-1, 3)) ** 2))
    assert rep["energy"][1] <= 1.2 * e_truth < rep["energy"][0], (rep["energy"], e_truth)


if __name__ == "__main__":
    test_ripple_removed_inside_band()
    print("ok")
