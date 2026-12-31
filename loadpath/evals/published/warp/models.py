"""Build published distortion specimens layer by layer with loadpath/buildsim.py and read what was measured on them.

The strain factors are the ones buildsim ships (LPBF_K from the NIST AM-Bench 2018 IN625 bridge, the FDM hold and
relaxation from Armillotta 2018 ABS bars); nothing is fitted to a specimen here. A distortion read low is the unsafe
side.
"""
from __future__ import annotations

import numpy as np


def bridge(pitch):
    """Bool grid (x along the bridge, z up) and origin of the AM-Bench
    bridge: 75 x 5 x 12 mm, legs 0-5 mm high, 45 degree overhangs closing
    each 2 mm window from its left side between z 5 and 7, solid above,
    1 mm x 0.5 mm ridges on 7 mm pitch on top. The 45 degree chisel at the
    attached end (2.5 mm in plan) is left square."""
    nx, ny, nz = int(round(75 / pitch)), int(round(5 / pitch)), int(round(12.5 / pitch))
    xc = (np.arange(nx) + 0.5) * pitch
    zc = (np.arange(nz) + 0.5) * pitch
    xx, zz = np.meshgrid(xc, zc, indexing="ij")
    solid = zz < 12.0
    windows = []
    x = 5.0
    for _ in range(4):
        for leg in (0.5, 2.5, 5.0):
            windows.append((x, x + 2.0))
            x += 2.0 + leg
    for a, b in windows:
        open_ = (xx > a) & (xx < b) & ((zz < 5.0) | ((zz < 7.0) & (xx > a + (zz - 5.0))))
        solid &= ~open_
    for i in range(11):
        solid |= (xx > 7.0 * i) & (xx < 7.0 * i + 1.0) & (zz >= 12.0) & (zz < 12.5)
    return np.repeat(solid[:, None, :], ny, axis=1), np.zeros(3)


def bridge_release(d, s):
    """The bridge cut off its plate under the legs (x 0 to 56): mean rise over each 1 mm ridge, mm."""
    from loadpath.buildsim import BuildSetup, simulate_build

    p = s["pitch"]
    solid, origin = bridge(p)
    r = simulate_build(solid, p, origin, BuildSetup(
        process="lpbf", material=s["material"], yield_strength=s["yieldStrength"], E=s["E"], plate=s["plate"],
        plate_margin=1.0, release="cut", cut=((-5.0, -5.0, -1e-6), (56.0, 10.0, p))))
    m = r.mesh
    top = m.node_ijk[:, 2] == m.node_ijk[:, 2].max()
    rise = {}
    for q, x in s["ridges"].items():
        at = top & (np.abs(m.node_xyz[:, 0] - x) <= 0.5 + 1e-9)
        rise[q] = float((r.u[at, 2] - r.u_built[at, 2]).mean())
    return rise


def _slab(s, **setup):
    """A box built on its largest face and freed: the vertical shape (mm) of its underside, and the nodes' x, y."""
    from loadpath.buildsim import BuildSetup, simulate_build

    p = s["pitch"]
    solid = np.ones([int(round(v / p)) for v in s["size"]], bool)
    r = simulate_build(solid, p, np.zeros(3), BuildSetup(**setup))
    under = r.mesh.node_ijk[:, 2] == 0
    return r.u[under, 2], r.mesh.node_xyz[under, :2]


def fdm_block(d, s):
    """A printed box: mean height of its four bottom corners over the lowest point of the underside."""
    g = d["common"]
    u, xy = _slab(s, process="fdm", material=g["material"], bed=float(g["bed"]), chamber=float(g["chamber"]),
                  print_layer=g["printLayer"])
    corner = [u[np.argmin(np.hypot(xy[:, 0] - x, xy[:, 1] - y))] for x in (0, s["size"][0]) for y in (0, s["size"][1])]
    return {"cornerLift": float(np.mean(corner) - u.min())}


def sls_bar(d, s):
    """A sintered bar: how far its underside is from flat."""
    u, _ = _slab(s, process="sls", material="pa12")
    return {"curl": float(np.ptp(u))}


MODELS = {"bridge-release": bridge_release, "fdm-block": fdm_block, "sls-bar": sls_bar}
