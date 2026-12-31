"""How even the generated surface of a finished part is, and where it is not.

A surface that runs on smoothly keeps, at every point, the direction its
neighbourhood averages to; a ripple, a chip, a torn edge or a sudden change
of curvature turns it off that direction. `read` measures the turn, in
degrees, over a length of half the thinnest member, everywhere further than
that from a drawn face, a keep-out or the limit of the design space (drawn
edges are meant; the seams at them are transitions.py's to read).

`reconstruct` reads every part it makes, and the spots are findings in a run's
surface block (surfaceread.py). Read 2026-12-31 on four eval parts, before and after
fairform.py: unevenness 4.3 to 2.7, 7.6 to 6.0, 5.2 to 3.2 and 3.5 to 1.9
degrees, spots 1 to 0, 5 to 5 (pits behind the arm link's boss), 3 to 0 and 2
to 0. A designer's part reads 4 to 19: its own edges count, so this is for
generated surface only.
"""
from __future__ import annotations

import numpy as np

from .fairform import _averaging, cotan, normals


ROUGH = 8.0    # degrees: seen as a wobble in a reflection; what a smooth form's own changes of curvature seldom pass
SPOT = 15.0    # degrees: a pinch, a chip or a torn edge (the surface folds by about twice this)


def tilt(V, F, length):
    """(degrees each vertex normal stands off the average of those within about `length`, vertex areas)"""
    K, m = cotan(V, F)
    n = normals(V, F)
    a = _averaging(K, m[:, None], length)(n)
    a /= np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n, a), -1.0, 1.0))), m


def read(study, mesh, member, worst=5):
    """{"unevenness": rms degrees over the generated surface, "rough": share
    of it past ROUGH, "area": mm^2 read, "spots": [{at, degrees}] worst first,
    each past SPOT}, or {} where nothing of the part is generated. `member`:
    the thinnest member, mm."""
    from .meshfair import free_distance

    m = mesh.copy()
    m.merge_vertices()
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
    length = 0.5 * float(member)
    drawn = [r.shape for r in list(study.preserve) + list(study.keep_out)] + list(study.design_space)
    free = free_distance(V, drawn) > 2.0 * length
    if not free.any():
        return {}
    t, area = tilt(V, F, length)
    t, area = np.where(free, t, 0.0), np.where(free, area, 0.0)
    total = area.sum()
    out = {"unevenness": round(float(np.sqrt((area * t ** 2).sum() / total)), 2),
           "rough": round(float(area[t > ROUGH].sum() / total), 4), "area": round(float(total), 1), "spots": []}
    while len(out["spots"]) < worst and t.max() > SPOT:
        i = int(t.argmax())
        out["spots"].append({"at": np.round(V[i], 2).tolist(), "degrees": round(float(t[i]), 1)})
        t[np.linalg.norm(V - V[i], axis=1) < 6.0 * length] = 0.0
    return out

