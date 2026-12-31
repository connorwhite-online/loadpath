"""
Tests for conjugate.py's heat solve (the flow side is flow.py's, tested
there). Run: `python3 tests/test_conjugate.py`.
"""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from loadpath.conjugate import solve_heat
from loadpath.heatx_thermal import FLUIDS

AIR = FLUIDS["air"]


def test_plug_flow_over_a_heated_plate_balances():
    """A plate under a channel of plug flow: every watt leaves with the air,
    and the air's mean outlet rise is P / (m cp)."""
    n = (30, 6, 8)
    h = 1.0
    solid = np.zeros(n, bool)
    solid[:, :, :2] = True
    fluid = ~solid
    U = np.zeros((3,) + n)
    U[0][fluid] = 0.5
    heat = np.zeros(n, bool)
    heat[10:20, :, 0] = True
    r = solve_heat(solid, fluid, U, h, 125.0, AIR, heat, 5.0)
    assert abs(r["balance"] - 1.0) < 1e-6, r["balance"]
    m_cp = AIR.rho * AIR.cp * 0.5 * fluid[-1].sum() * (h * 1e-3) ** 2
    t_out = r["T"][-1][fluid[-1]].mean()
    assert abs(t_out - 5.0 / m_cp) < 1e-6 * (5.0 / m_cp), (t_out, 5.0 / m_cp)
    assert r["maxRise"] > t_out


def test_a_duct_says_when_its_grid_has_not_settled():
    """The wall share is 2 cs^2 Re of one cell; refinement stops when two grids agree and says so when none do."""
    from unittest import mock

    from loadpath import conjugate as cj

    fluid = np.ones((4, 6, 4), bool)
    fluid[:, 0] = fluid[:, -1] = False
    share = cj._wall_eddy(np.full((3,) + fluid.shape, 2.0 / 3 ** 0.5), fluid, 0.5, "air", 0.17)
    assert abs(share - 2 * 0.17 ** 2 * 2.0 * 0.5e-3 * AIR.rho / AIR.mu) < 1e-9
    assert cj._wall_eddy(np.zeros((3,) + fluid.shape), fluid, 0.5, "air", 0.17) == 0.0

    def err(k):                                              # a second-order error on 5 Pa
        return lambda mask, h, *a, **kw: {"dp": 5.0 * (1.0 + k * h * h), "cells": mask.size}

    with mock.patch.object(cj, "duct_flow", err(0.5)):
        r = cj.settled_duct_flow(fluid, 1.0, 1.0)
        assert r["grid"]["cells"] == [1.0, 0.5, 0.25] and r["grid"]["settled"] and "warnings" not in r
        assert abs(r["grid"]["extrapolated"] - 5.0) < 1e-9 and r["cells"] == fluid.size * 64
        r = cj.settled_duct_flow(fluid, 1.0, 1.0, max_cells=fluid.size * 8)
        assert not r["grid"]["settled"] and "not settled" in r["warnings"][0]
        r = cj.settled_duct_flow(lambda h: fluid, (0.5, 1.0), 1.0)
        assert r["grid"]["cells"] == [1.0, 0.5]


def test_a_laminar_duct_drops_what_the_exact_solution_says():
    """Developed flow between walls 4 x 4 mm: f Re = 56.9 (Shah and London), read over the second half of the duct."""
    from loadpath.conjugate import duct_flow

    lpm = 0.05 * 16e-6 * 6e4                                 # 0.05 m/s, Re 13: developed within a millimetre or two
    f_re = []
    for n in (6, 9):
        h = 4.0 / n
        r = duct_flow(np.ones((5 * n, n, n), bool), h, lpm)
        assert r["solver"] == "laminar" and r["converged"] and abs(r["reynolds"] - 0.05 * 4e-3 * AIR.rho / AIR.mu) < 1e-6
        p = r["pressure"].mean((1, 2))
        slope = (p[2 * n] - p[4 * n]) / 8e-3                 # two widths of the duct
        f_re.append(slope * 2 * 4e-3 / (AIR.rho * 0.05 ** 2) * r["reynolds"])
    settled = f_re[1] + (f_re[1] - f_re[0]) / (1.5 ** 2 - 1)  # second order in the cell, what settled_duct_flow assumes
    assert abs(settled / 56.9 - 1) < 0.02, (f_re, settled)


def test_louvres_and_strip_fins_are_named_and_plain_fins_are_not():
    from loadpath.convection import interrupted_share, interrupted_warning

    sink = np.zeros((60, 40, 20), bool)
    sink[:, :, :4] = True
    sink[:, ::10] = True
    assert interrupted_share(sink) == 0.0
    plate = sink[:, :, :4].copy()
    plate[10:14, 10:14] = plate[40:44, 10:14] = False         # two mounting holes
    assert interrupted_share(np.pad(plate, ((0, 0), (0, 0), (0, 9)))) == 0.0 and interrupted_warning(plate) is None
    strips = sink.copy()
    for i in range(8, 60, 10):
        strips[i:i + 3, :, 4:] = False
    assert interrupted_share(strips, 0) > 0.3 and "hopeful" in interrupted_warning(strips)
    assert interrupted_share(strips, 1) == 0.0


def test_conduction_bar_matches_fourier():
    """A metal bar heated at one end, cooled by a fast stream at the other:
    the bar's drop is P L / (k A) plus what the stream takes."""
    n = (40, 4, 4)
    h = 1.0
    solid = np.zeros(n, bool)
    solid[:30] = True
    fluid = ~solid
    U = np.zeros((3,) + n)
    U[1][fluid] = 0.0
    U[0][fluid] = 50.0
    heat = np.zeros(n, bool)
    heat[0] = True
    k = 10.0
    r = solve_heat(solid, fluid, U, h, k, AIR, heat, 1.0)
    T = r["T"]
    drop = T[0].mean() - T[29].mean()
    want = 1.0 * 29e-3 / (k * 16e-6)
    assert abs(drop - want) < 1e-3 * want, (drop, want)


TESTS = [test_plug_flow_over_a_heated_plate_balances, test_conduction_bar_matches_fourier]


def main():
    failures = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    if failures:
        print(f"\n{failures}/{len(TESTS)} FAILED")
        sys.exit(1)
    print(f"\nall {len(TESTS)} passed")


if __name__ == "__main__":
    main()
