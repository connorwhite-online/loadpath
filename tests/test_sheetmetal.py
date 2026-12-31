# ci-group: step
"""Bent sheet metal design (sheetmetal.py): folding, flat pattern, reliefs, beads and the search, against closed forms."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("OCP")
ezdxf = pytest.importorskip("ezdxf")

from loadpath import dfm_process  # noqa: E402
from loadpath import sheetmetal as sm  # noqa: E402
from loadpath.shell import Rigid, Shell  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "sheetmetal"


def spec(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def pan(t=1.02, R=1.016, lip=8.0, beads=True):
    b = sm.Blank(t, R)
    root = b.root("A", [(0, 0, 0), (120, 0, 0), (120, 80, 0), (0, 80, 0)], (0, 0, 1))
    for i in range(4):
        b.lip(root, i, lip, 1)
    b.holes = [{"panel": root, "at": (x, y), "d": 4.5, "pad": 9} for x in (12, 108) for y in (12, 68)]
    b.finish(8.0)
    if beads:
        root.beads.append(sm.bead((30, 40), (90, 40), 20, 0.5, -1, R + t / 2))
    return b


def test_bend_allowance_is_the_printed_formula():
    # The Fabricator: 90 degrees of 0.060 in at R 0.060 in is (0.017453 R + 0.0078 t) 90 = 0.13637 in
    b = sm.Blank(0.06 * 25.4, 0.06 * 25.4)
    assert b.allowance(math.pi / 2) / 25.4 == pytest.approx(0.13637, abs=1e-4)


def test_curved_bar_factor():
    # Shigley table 3-4 form for a rectangle: ro/ri = 2 gives rn = t / ln 2, and the inside reads 1.288 times 6M/t^2
    assert sm.inside_bend(1.0, 1.0) == pytest.approx(1.2875, abs=1e-3)
    assert sm.inside_bend(1000.0, 1.0) == pytest.approx(1.0, abs=1e-3)


def test_a_bead_stretches_the_sheet_by_its_arc():
    n = sm.hardening(70000.0, 193.0, 228.0)
    K = 228.0 * (math.e / n) ** n                                  # ultimate = K (n/e)^n, and back through yield
    assert K * (193.0 / 70000.0 + 0.002) ** n == pytest.approx(193.0, rel=1e-6)
    phi = sm.bead_angle("5052-h32")
    d = sm.bead((0, 0), (50, 0), 30.0, phi, 1, 1.5)
    y = np.linspace(-15, 15, 20001)
    z = sm._bead_height(d, np.column_stack([np.full(len(y), 25.0), y]))
    stretch = np.hypot(np.diff(y), np.diff(z)).sum() / 30.0
    assert stretch == pytest.approx(phi / math.sin(phi), rel=1e-4)
    assert math.log(stretch) == pytest.approx(sm.FORMING * sm.hardening(69300.0, 193.0, 228.0), rel=1e-3)
    assert z.max() == pytest.approx(d["height"])


def test_a_beaded_strip_is_as_stiff_as_its_section():
    """The strength mesh's bead against the second moment of its own section."""
    L, w, t, P = 400.0, 40.0, 1.0, 5.0
    d = sm.bead((-100, 0), (500, 0), 24.0, 0.55, 1, 1.5)
    y = np.unique(np.concatenate([np.linspace(-20, -12, 4), np.linspace(-12, 12, 21), np.linspace(12, 20, 4)]))
    x = np.linspace(0, L, 61)
    i = np.arange(len(x) * len(y)).reshape(len(x), len(y))
    X = np.array([(a, b, 0.0) for a in x for b in y])
    X[:, 2] = sm._bead_height(d, X[:, :2])
    q = [i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()]
    F = np.concatenate([np.column_stack([q[0], q[1], q[2]]), np.column_stack([q[0], q[2], q[3]])])
    Y, Z = X[: len(y), 1], X[: len(y), 2]
    ds, zm = np.hypot(np.diff(Y), np.diff(Z)), 0.5 * (Z[1:] + Z[:-1])
    zc = (ds @ zm) / ds.sum()
    c2 = (np.diff(Y) / ds) ** 2
    I = float((t * ds * ((zm - zc) ** 2 + np.diff(Z) ** 2 / 12) + ds * t ** 3 / 12 * c2).sum())
    ends = [Rigid(np.flatnonzero(X[:, 0] == e), (e, 0, zc), e == 0) for e in (0.0, L)]
    s = Shell(X, F, t, 70000.0, 0.3, ends)
    b, _ = s.load([(1, (0, 0, P), (0, 0, 0))])
    tip = s.solve(b)[ends[1].nodes, 2].mean()
    assert tip == pytest.approx(P * L ** 3 / (3 * 70000.0 * I), rel=0.03)
    assert I > 5 * w * t ** 3 / 12


def test_the_solid_is_the_drawing_and_a_shop_can_make_it():
    b = pan()
    s = b.solid()
    assert sm.solid_volume(s) == pytest.approx(b.volume(), rel=2e-4)
    r = dfm_process.check(s, "sheet", "5052-h32")
    assert r["makeable"] and not r["findings"] and r["thickness"] == 1.02
    assert len(r["bends"]) == 4                                    # the bead's root is not taken for a bend


def test_the_flat_pattern_file(tmp_path):
    b = pan()
    b.dxf(tmp_path / "pan.dxf")
    doc = ezdxf.readfile(tmp_path / "pan.dxf")
    assert doc.units == ezdxf.units.MM and not doc.audit().errors
    cut = list(doc.modelspace().query('*[layer=="CUT"]'))
    outline = [e for e in cut if e.dxftype() == "LWPOLYLINE"]
    assert len(outline) == 1 and outline[0].closed and len([e for e in cut if e.dxftype() == "CIRCLE"]) == 4
    # its area, arcs and all, is the metal's
    pts = [(p[0], p[1], p[4]) for p in outline[0].get_points()]
    area = 0.0
    for (x, y, k), (u, v, _) in zip(pts, pts[1:] + pts[:1]):
        a, c = 4 * math.atan(k), math.hypot(u - x, v - y)
        area += 0.5 * (x * v - u * y)
        if k:
            area += 0.5 * (c / (2 * math.sin(a / 2))) ** 2 * (a - math.sin(a))
    assert area - 4 * math.pi * 4.5 ** 2 / 4 == pytest.approx(b.area, rel=1e-3)
    # each 90 degree lip adds its height and the bend allowance beyond the tangent line
    x = [p[0] for p in pts]
    assert max(x) - min(x) == pytest.approx(120 + 2 * (8 + b.allowance(math.pi / 2)), abs=1e-6)
    assert len(doc.modelspace().query('LINE[layer=="BEND_UP"]')) == 4
    assert len(doc.modelspace().query('LWPOLYLINE[layer=="FORM"]')) == 1


def test_folding_keeps_lengths_and_puts_the_lips_up():
    b = pan(beads=False)
    lip = b.panels[1]
    assert lip.to3(lip.V)[:, 2].max() == pytest.approx(8 + 1.016 + 0.51)
    X, F, T, tag, held = b.mesh(8.0, [(h["panel"], h["at"], 4.5) for h in b.holes])
    a = 0.5 * np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1)
    flat = sum(p.poly.area for p in b.panels) - 4 * math.pi * 4.5 ** 2
    assert a[tag < 0].sum() == pytest.approx(flat, rel=2e-3)
    assert np.isfinite(X).all() and len(held) == 4
    # every edge inside the sheet is shared by two facets, wound the same way round
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    assert np.unique(e, axis=0, return_counts=True)[1].max() == 2


def test_mounts_land_where_they_were_asked():
    s = sm._read(spec("shelf-bracket"))
    for lay in ({"type": "fold"}, {"type": "web", "web": 1, "corner": True}, {"type": "web", "web": -1}):
        b = sm.build(s, dict(lay, thickness=1.52))
        at = {m["id"]: m for m in s["mounts"]}
        for h in b.holes:
            m = at[h["id"]]
            face = h["panel"].to3(h["at"]) + b.t / 2 * m["normal"]
            assert np.allclose(face, m["at"], atol=1e-6), (lay, h["id"])


def test_openings_and_what_is_refused():
    s = sm._read(spec("shelf-bracket"))
    lay = {"type": "web", "web": 1, "corner": True, "thickness": 1.52}
    whole, cut = sm.build(s, lay), sm.build(s, dict(lay, openings={"W": 12.0}))
    assert cut.area < 0.8 * whole.area
    assert sm.solid_volume(cut.solid()) == pytest.approx(cut.volume(), rel=2e-3)
    with pytest.raises(ValueError, match="stock gauge"):
        sm.build(s, dict(lay, thickness=1.5))
    with pytest.raises(ValueError, match="brake can hold"):
        sm.build(s, dict(lay, lips=[["W", 2, 1.0, 1]]))
    with pytest.raises(ValueError, match="too near the corner"):
        near = spec("shelf-bracket")
        near["mounts"][0]["at"] = [0, 0, -6]
        sm.build(sm._read(near), {"type": "fold", "thickness": 1.52})
    with pytest.raises(ValueError, match="planes"):
        odd = spec("shelf-bracket")
        odd["mounts"].append({"id": "x", "at": [0, 50, 0], "normal": [0, 1, 0], "hole": 4})
        sm._read(odd)


def test_the_search_beats_a_plain_plate(tmp_path):
    """A small panel on four corner screws, loaded in the middle: lighter than any flat plate that passes."""
    s = {"material": "5052-h32", "safetyFactor": 1.5, "maxDeflection": 0.6, "supports": ["a", "b", "c", "d"],
         "gauges": [0.81, 1.02, 1.3, 1.63],
         "mounts": [{"id": i, "at": [x, y, 0], "normal": [0, 0, 1], "hole": 4.5, "washer": 9}
                    for i, x, y in (("a", 0, 0), ("b", 120, 0), ("c", 120, 60), ("d", 0, 60))] +
                   [{"id": "load", "at": [60, 30, 0], "normal": [0, 0, 1], "hole": 4.5, "washer": 9}],
         "loadCases": [{"name": "push", "loads": [{"on": "load", "force": [0, 0, -30.0]}]}]}
    plain = next(r for t in (0.81, 1.02, 1.3, 1.63, 2.06, 2.31, 2.59)
                 for r in [sm.evaluate(s, {"type": "plate", "thickness": t})] if r["passes"])
    r = sm.design(s, tmp_path, "panel")
    assert r["passes"] and r["shop"]["makeable"] and r["margin"] >= 1
    assert r["mass"] < 0.8 * plain["mass"]
    assert (tmp_path / "panel.step").stat().st_size and (tmp_path / "panel.dxf").stat().st_size
    again = sm.evaluate(s, r["layout"])
    assert again["mass"] == r["mass"] and again["margin"] == pytest.approx(r["margin"], rel=1e-6)
