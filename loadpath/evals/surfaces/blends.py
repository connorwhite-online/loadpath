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


def _flat(points, loops):
    """The solid between plane faces, each a loop of point numbers."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepLib import BRepLib
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    sew = BRepBuilderAPI_Sewing(1e-7)
    for loop in loops:
        wire = BRepBuilderAPI_MakePolygon()
        for k in loop:
            wire.Add(gp_Pnt(*map(float, points[k])))
        wire.Close()
        sew.Add(BRepBuilderAPI_MakeFace(wire.Wire()).Face())
    sew.Perform()
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL).Current())).Solid()
    BRepLib.OrientClosedSolid_s(solid)
    return solid


def _roof(lo, hi, ridge):
    """A roof over the rectangle lo to hi at z = 10, its ridge between two points."""
    (x0, y0), (x1, y1) = lo, hi
    P = [(x0, y0, 10), (x1, y0, 10), (x1, y1, 10), (x0, y1, 10), *ridge]
    along = [[0, 1, 5, 4], [1, 2, 5], [2, 3, 4, 5], [3, 0, 4]] if ridge[0][1] == ridge[1][1] else [[0, 1, 4], [1, 2, 5, 4], [2, 3, 5], [3, 0, 4, 5]]
    return _flat(P, [[3, 2, 1, 0], *along])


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
    if name == "spire":                                       # six faces at a point, all turning one way
        a = np.arange(6) * np.pi / 3 + 0.3
        return _flat([*np.c_[20 * np.cos(a), 20 * np.sin(a), 0 * a], (1.5, -1, 14)],
                     [list(range(6))[::-1], *([k, (k + 1) % 6, 6] for k in range(6))]), [("all", 1.5)]
    if name == "gable":                                       # two ridges and two valleys at a point
        return B.fuse(_roof((0, 0), (40, 16), [(0, 8, 18), (40, 8, 18)]),
                      _roof((12, -14), (28, 8), [(20, -14, 18), (20, 8, 18)]))[0], [("all", 0.8)]
    if name == "hips":                                        # an L of hipped roof on its walls: an eave over an inside corner
        roof = B.fuse(_roof((0, 0), (40, 16), [(8, 8, 18), (32, 8, 18)]), _roof((0, 0), (16, 40), [(8, 8, 18), (8, 32, 18)]))[0]
        return B.fuse(roof, B.fuse(_box((0, 0, 0), (40, 16, 10)), _box((0, 0, 0), (16, 40, 10)))[0])[0], [("all", 0.8)]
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
                        body, rep = vertexblend.round_edges(body, edges, r, level=name == "crossing")
                        if not rep["ok"]:
                            raise ValueError(f"{name}: {rep['failed']}")
                    else:
                        pick = edges if isinstance(edges, str) else [e for e in softedge.edge_list(body) if edges(e)]
                        body = softedge.soften(body, pick, r)[0]
            yield f"{name}-{way}", body
