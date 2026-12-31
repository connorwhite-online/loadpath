# ci-group: solvers
"""
Snap fits and living hinges by strain (snapfit.py): the resin makers' worked
examples, shell and bar theory from the textbooks, and every model against
the large-deflection solver with the deflection prescribed.
Run: `python -m pytest tests/test_snapfit.py`.
"""
import math

import numpy as np
import pytest

from loadpath import snapfit as S

E, NU = 1500.0, 0.38


def near(a, b, tol=0.05):
    assert abs(a - b) <= tol * abs(b), f"{a:g} against {b:g}: {100 * (a / b - 1):+.1f}%"


def test_handbook_examples():
    # Bayer, Snap-Fit Joints for Plastics: PC hook 19 x 9.5 x 3.28 mm halving to its tip, y 2.4: e 2%, P 32.5 N,
    # W 58.5 N at 30 degrees and friction 0.6
    r = S.cantilever(19, 3.28, 9.5, 2.4, 1815, taper=0.5, lead=30, mu=0.6)
    near(r["strain"], 0.02, 0.01)
    near(r["deflectionForce"], 32.5, 0.01)
    near(r["push"], 58.5, 0.01)
    # lamp cover, d 200, wall 2.5, y 1, E 2200: P 748 N by the handbook's factor
    near(S.annular(200, 2.5, 1.0, 2200)["handbook"]["deflectionForce"], 748, 0.02)
    # its 0.67 and 1.09
    near(1.5, 1 / S._taper(1.0)[0], 0.01)
    near(S._taper(0.5)[0], 1.09, 0.01)


def test_textbook_shell_and_bars():
    # a thin tube: Roark's long cylinder, an end load and one far from the end (four times it), and the
    # bending that comes with the second, 3 (w / r) / (beta^2 r t)
    r, t = 400.0, 2.0
    beta = (3 * (1 - NU ** 2) / (r * t) ** 2) ** 0.25
    q = S._tube(r, t, E, NU, 0.0, "outer")
    near(1 / q["give"], E * t / (2 * beta * r ** 2), 0.02)
    far = S._tube(r, t, E, NU, 400.0, "outer")
    near(q["give"] / far["give"], 4.0, 0.03)
    near(far["bend"] * r, 3 * (1 - NU ** 2) / (beta ** 2 * r * t), 0.03)
    # Timoshenko's table for rectangles: J = 0.1406 a^4, W = 0.208 a^3; 0.229 and 0.246 at 2 to 1
    J, W = S._bar((1, 1))
    near(J, 0.1406, 0.002), near(W, 0.208, 0.002)
    J, W = S._bar((2, 1))
    near(J, 2 * 0.229, 0.002), near(W, 2 * 0.246, 0.002)
    J, W = S._bar(1.0)
    near(J, math.pi / 2, 1e-9)


def test_cantilever_against_the_solver():
    for y, L in ((1.0, 16), (4.0, 20)):
        r, c, f = (S.ride(L, 2, 4, y, E, NU, barb=-1, mu=0, root="rigid"), S.cantilever(L, 2, 4, y, E),
                   S.solve_cantilever(L, 2, 4, y, E, NU))
        for k in ("strain", "deflectionForce"):
            near(r[k], f[k])
            near(c[k], f[k])


def test_push_up_a_slope_against_contact():
    for pull, deg in ((False, 30.0), (True, 40.0)):
        r = S.ride(16, 2, 4, 1.5, E, NU, barb=0, lead=deg, ret=deg, slope="catch", root="rigid")
        near(r["pull" if pull else "push"], S.solve_push(16, 2, 4, 1.5, E, NU, deg, pull=pull)["force"], 0.03)


def test_annular_against_the_solver():
    r, f = S.annular(40, 2, 0.6, E, NU, end=4 / 3), S.solve_annular(40, 2, 0.6, E, NU, end=4 / 3)
    near(r["deflectionForce"], f["deflectionForce"])
    # both ways round, and shared by two parts
    a, b = (S.annular(40, 2, 0.6, E, NU, end=2, elastic=e)["deflectionForce"] for e in ("outer", "inner"))
    both = S.annular(40, 2, 0.6, E, NU, end=2, elastic="both")
    near(1 / both["deflectionForce"], 1 / a + 1 / b, 1e-6)
    near(sum(p["undercut"] for p in both["parts"].values()), 0.6, 1e-9)


def test_torsion_against_the_solver():
    f = S.solve_torsion(12, 16, (2, 2), 2.0, E, NU, cells=6)
    near(S.torsion(f["arm"], 16, (2, 2), 2.0, E, NU, bars=1)["deflectionForce"], f["deflectionForce"])


def test_living_hinge_against_the_solver():
    r, f = S.hinge_web(12, 1, 2, 45, E, NU), S.solve_hinge(12, 1, 2, 45, E, NU)
    near(r["strain"], f["strain"])
    near(r["moment"], f["moment"])
    near(S._plate(50, 1, 0.2, NU), 1 / (1 - NU ** 2), 0.03)


def test_a_hook_cut_from_a_part():
    """A barbed hook on a block: the elastica with the push at the barb and
    the solver on the mesh agree; the handbook's pull is more than twice
    either."""
    trimesh = pytest.importorskip("trimesh")
    import manifold3d as m3d

    t, L, b, y, lead, ret = 1.0, 6.0, 2.0, 0.8, 30.0, 45.0
    up, down = y / math.tan(math.radians(lead)), y / math.tan(math.radians(ret))
    # the hook's outline in x-z, drawn in x-y and turned
    out = [(-1, -t / 2), (L + 0.1 + up, -t / 2), (L + 0.1 + up, t / 2), (L + 0.1, t / 2 + y), (L - 0.1, t / 2 + y),
           (L - 0.1 - down, t / 2), (-1, t / 2)]
    hook = m3d.CrossSection([out]).extrude(b).translate((0, 0, -b / 2)).rotate((90, 0, 0))
    part = (hook + m3d.Manifold.cube((3, 6, 6)).translate((-3, -3, -3))).to_mesh()
    m = trimesh.Trimesh(np.asarray(part.vert_properties)[:, :3], np.asarray(part.tri_verts))
    f = S.solve_hook(m, (0, 0, 0), (1, 0, 0), (0, 0, 1), L + 0.15 + up, b, y, E, NU, lead, ret, cells=3, back=2, side=1.6,
                     depth=1.7)
    r = S.ride(L, t, b, y, E, NU, lead=lead, ret=ret)
    for k in ("push", "pull"):
        near(r[k], f[k], 0.10)
    near(r["strain"], f["strain"], 0.10)
    assert r["handbook"]["pull"] > 2 * f["pull"]


def test_allowance_comes_from_the_card():
    from loadpath.shells import snap_allowable

    a = S.allowable_strain("petg", "fdm")["strain"]
    assert a == snap_allowable("petg", "fdm")["strain"]
    assert S.allowable_strain("petg", "fdm", True)["strain"] < a
    many = [S.allowable_strain("petg", "fdm", False, n)["strain"] for n in (1, 10, 1e4, 1e6)]
    assert many == sorted(many, reverse=True) and many[-1] < many[0] / 2


def test_design_sizes_and_says_why_not():
    d = S.design("cantilever", "petg", "fdm", (0, 0, 1), undercut=0.8, hold=15, ret=45, lengthDir=(1, 0, 0),
                 deflectDir=(0, 1, 0))
    assert d["pass"] and d["forces"]["pull"] >= 15 * 0.999 and d["strain"] <= d["allowable"] * 1.001
    assert not d["acrossLayers"]
    # standing hooks bend across the layers: a smaller allowance, so a longer hook at the same thickness
    kw = dict(undercut=0.8, hold=5, t=1.2)
    stand, lie = (S.design("cantilever", "petg", "fdm", (0, 0, 1), lengthDir=v, deflectDir=(0, 1, 0), **kw)
                  for v in ((0, 0, 1), (1, 0, 0)))
    assert stand["acrossLayers"] and stand["L"] > 1.2 * lie["L"]
    short = S.design("cantilever", "pla", "fdm", (0, 0, 1), undercut=0.5, hold=4, maxL=5)
    assert not short["pass"] and [r["id"] for r in short["checks"] if not r["pass"]] == ["strain"]
    h = S.design("living-hinge", "petg", "fdm", (0, 0, 1), angle=90, width=20, t=0.5)
    near(h["L"], 0.5 * math.radians(90) / (2 * h["allowable"]), 0.01)
    r = S.design("torsion", "petg", "fdm", (0, 0, 1), arm=12, undercut=0.8, hold=5, ret=60)
    assert r["pass"]
    a = S.design("annular", "petg", "fdm", (0, 0, 1), d=30, undercut=0.5, hold=20, push=600)
    assert a["pass"]
    with pytest.raises(ValueError, match="unknown"):
        S.design("annular", d=30, undercut=0.5, wall=2)
    with pytest.raises(ValueError, match="needs"):
        S.design("torsion", undercut=1)


def test_joints_entry_reaches_it():
    from loadpath.joints import design_joint

    d = design_joint({"type": "living-hinge", "angle": 90, "width": 20, "material": "tpu95a", "process": "fdm"})
    assert d["type"] == "living-hinge" and d["pass"]
