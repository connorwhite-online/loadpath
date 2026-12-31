"""Edges and corners loadpath rounds, by the two ways it has: a rolling ball and `vertexblend`.

No edge of these parts is meant to stay sharp, so an edge the grader sets aside as a
crease counts against the case ("smooth" is taken over every edge, not the graded ones).
"""
import numpy as np

from ... import booleans as B, groove, recess, softedge, vertexblend

DOWN = (0, 0, -1)


def _box(lo, hi):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    return BRepPrimAPI_MakeBox(gp_Pnt(*map(float, lo)), gp_Pnt(*map(float, hi))).Shape()


def _middle(edge):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(edge)
    return np.array(c.Value(0.5 * (c.FirstParameter() + c.LastParameter())).Coord())


def _part(name):
    """(solid, [(edges, setback), ...]): what to round, in order."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeWedge
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    block = _box((0, 0, 0), (40, 30, 20))
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()

    def sphere(xy):
        return np.c_[xy, np.sqrt(2500 - (xy**2).sum(1))]
    if name == "block":
        return block, [("all", 2.0)]
    if name == "wedge":                                       # corners of 51 and 129 degrees
        return BRepPrimAPI_MakeWedge(40.0, 30.0, 20.0, 15.0).Shape(), [("all", 2.0)]
    if name == "pocket":                                      # corners that turn both ways
        return B.cut(block, _box((10, 8, 10), (30, 22, 50)))[0], [("all", 2.0)]
    if name == "boss":
        post = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20, 15, 10), gp_Dir(0, 0, 1)), 8.0, 25.0).Shape()
        return B.fuse(block, post)[0], [("all", 2.0)]
    if name == "case":                                        # 5 mm uprights, then 2 mm all round
        return block, [(lambda e: abs(_middle(e)[2] - 10) < 1e-6, 5.0), ("all", 2.0)]
    if name == "crossing":                                    # a round hole through a round bar
        hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -50, 20), gp_Dir(0, 1, 0)), 5.0, 100.0).Shape()
        return B.cut(BRepPrimAPI_MakeCylinder(10.0, 40.0).Shape(), hole)[0], [("all", 1.5)]
    if name == "recess":                                      # a round recess with sloped walls in a curved skin
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        args = ball, sphere(15 * np.c_[np.cos(t), np.sin(t)]), 3.0, DOWN, 8.0
        return (lambda **k: recess.pocket(*args, **k)), 0.8
    if name == "window":                                      # the same with four corners
        args = ball, sphere(np.array([[-12, -12], [12, -12], [12, 12], [-12, 12.0]])), 3.0, DOWN, 8.0
        return (lambda **k: recess.pocket(*args, **k)), 0.8
    if name == "groove":
        y = np.linspace(-28, 28, 33)
        return (lambda **k: groove.groove(ball, np.c_[4 * np.sin(y / 12), y, np.full(33, 60.0)], 3.0, 2.0, DOWN, **k)), 0.6
    raise ValueError(f"unknown blend part {name}")


def build(parts):
    """(name, solid) for each part and way of rounding. A way that fails leaves the part sharp there."""
    for name in parts:
        what, how = _part(name)
        for way in ("ball", "g2"):
            if callable(what):                                # a cut that rounds its own edges
                if way == "g2":
                    body, rep = what(round_top=how, round_floor=how)
                    if not rep["ok"]:
                        raise ValueError(f"{name}: {rep['failed']}")
                else:
                    body = softedge.soften(what()[0], "all", how)[0]
            else:
                body = what
                for edges, r in how:
                    if way == "g2":
                        body, rep = vertexblend.round_edges(body, edges, r)
                        if not rep["ok"]:
                            raise ValueError(f"{name}: {rep['failed']}")
                    else:
                        pick = edges if isinstance(edges, str) else [e for e in softedge.edge_list(body) if edges(e)]
                        body = softedge.soften(body, pick, r)[0]
            yield f"{name}-{way}", body
