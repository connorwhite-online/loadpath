"""manifold3d 4.0 dropped the FillRule argument of CrossSection (contours are always
unioned with the Positive rule). `cross_section` keeps the 3.x meaning of each rule on
both versions: "positive" takes the loops as wound, "nonzero" ignores each loop's
winding (every loop made counter-clockwise, then unioned), "evenodd" is the symmetric
difference of the loops (a point inside an odd number of loops is solid).
Assumed: loops are simple (no self-crossings), which holds for every caller here."""
import numpy as np


def _ccw(loop):
    p = np.asarray(loop, float)
    x, y = p[:, 0], p[:, 1]
    a = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return (p if a >= 0 else p[::-1]).tolist()


def cross_section(loops, rule="positive"):
    import manifold3d as m3d
    if hasattr(m3d, "FillRule"):
        fr = {"positive": m3d.FillRule.Positive, "nonzero": m3d.FillRule.NonZero,
              "evenodd": m3d.FillRule.EvenOdd}[rule]
        return m3d.CrossSection([np.asarray(lp, float).tolist() for lp in loops], fr)
    if rule == "positive":
        return m3d.CrossSection([np.asarray(lp, float).tolist() for lp in loops])
    if rule == "nonzero":
        return m3d.CrossSection([_ccw(lp) for lp in loops])
    cs = None
    for lp in loops:
        c = m3d.CrossSection([_ccw(lp)])
        cs = c if cs is None else (cs + c) - (cs & c)
    return cs


def shell_volumes(man):
    """Signed volume of each connected surface shell of a manifold: an enclosed
    cavity is its own shell with a negative volume. manifold3d 3.x listed these in
    `decompose()`; 4.0 keeps a cavity with the body around it, so split by mesh
    connectivity instead."""
    import trimesh

    from .shapes import trimesh_from_manifold

    m = trimesh_from_manifold(man)
    parts = trimesh.Trimesh(m.vertices, m.faces, process=False).split(only_watertight=False)
    return [float(p.volume) for p in parts]
