"""Solve published antennas whose reflection or impedance somebody measured, with loadpath's own field solver.

A specimen's `brief` is an ordinary antenna brief (docs/ANTENNA.md), so the same JSON runs through `loadpath antenna`.
The dimensions and the permittivity are the source's; what it leaves out is in the dataset's `assumed`, and nothing is
adjusted to the measurement. The grid is the library's default (0.5 mm at copper, 1 mm in bodies) unless the brief
says otherwise, with the reason in `assumed`. Conductors are perfect, and the connector and cable are left out.

What is read off the solved curve, MHz:
    dip1, dip2, ...        minima of |S11| going up in frequency
    bandLower, bandUpper   where |S11| crosses -10 dB round the first dip that goes below it
    bandwidth              the distance between them, or to the end of the sweep if it stays below
    resistancePeak         the highest maximum of the input resistance inside the sweep
    resistanceWidth        the width of that peak at half its height
"""
from __future__ import annotations

import os

import numpy as np

LEVEL = -10.0       # dB: the reflection the sources quote their bandwidths at
POINTS = 801        # frequencies over the sweep; every reading is interpolated between them


def _vertex(f, y, i):
    """The extremum of a parabola through three samples round i."""
    den = y[i - 1] - 2 * y[i] + y[i + 1]
    return float(f[i] + (0.5 * (y[i - 1] - y[i + 1]) / den if den else 0.0) * (f[i + 1] - f[i]))


def _edge(f, y, level, start, step):
    """Walking from `start`, where y crosses `level`; None if it does not before the sweep ends."""
    i = start
    while 0 <= i + step < len(y):
        if (y[i] - level) * (y[i + step] - level) <= 0 and y[i] != y[i + step]:
            return float(f[i] + (level - y[i]) / (y[i + step] - y[i]) * (f[i + step] - f[i]))
        i += step
    return None


def read(f, s11, z) -> dict:
    """The quantities above from a reflection and an impedance over evenly spaced frequencies (MHz)."""
    f, db, r = np.asarray(f, float), 20 * np.log10(np.maximum(np.abs(s11), 1e-6)), np.real(z)
    dips = [i for i in range(1, len(f) - 1) if db[i] < db[i - 1] and db[i] <= db[i + 1]]
    out = {f"dip{n + 1}": _vertex(f, db, i) for n, i in enumerate(dips)}
    out["dipDepths"] = [round(float(db[i]), 1) for i in dips]
    if len(dips) > 1:
        out["worstBetweenDips"] = round(float(db[dips[0]:dips[-1] + 1].max()), 1)
    first = next((i for i in dips if db[i] < LEVEL), None)
    if first is not None:
        a, b = _edge(f, db, LEVEL, first, -1), _edge(f, db, LEVEL, first, 1)
        if a is not None:
            out["bandLower"] = a
        if b is not None:
            out["bandUpper"] = b
        out["bandwidth"] = (f[-1] if b is None else b) - (f[0] if a is None else a)
    peaks = [i for i in range(1, len(f) - 1) if r[i] > r[i - 1] and r[i] >= r[i + 1]]
    if peaks:
        k = max(peaks, key=lambda i: r[i])
        out["resistancePeak"], out["peakResistance"] = _vertex(f, r, k), round(float(r[k]), 1)
        a, b = _edge(f, r, r[k] / 2, k, -1), _edge(f, r, r[k] / 2, k, 1)
        if a is not None and b is not None:
            out["resistanceWidth"] = b - a
    return out


def antenna(d, s):
    import numba

    from loadpath import antenna as ant

    # the runner solves two specimens at once: half the cores each, since two full sets of threads fight for them
    numba.set_num_threads(max(1, min(numba.get_num_threads(), (os.cpu_count() or 2) // 2)))
    res = s["brief"].get("resolution") or {}
    summary, out = ant.simulate(ant.scene_from_brief(s["brief"]), fine=float(res.get("copper", 0.5)),
                                body=float(res.get("body", 1.0)), n_freq=POINTS)
    if not summary["run"]["rungDown"]:
        raise RuntimeError("the fields were still ringing when the run stopped")
    got = read(out["freqs"] / 1e6, out["s11"], out["z"])
    return {**{k: round(v, 2) if isinstance(v, float) else v for k, v in got.items()},
            "cells": summary["run"]["cells"], "smallestCell": summary["run"]["smallestCell"]}


MODELS = {"antenna": antenna}
