"""Read published constant-load creep tests with loadpath's creep law (loadpath/durability.py): strain grows as
eps0 (1 + phi(t)), phi(t) = phi_1000 (t / 1000 h)^n, with no dependence on stress. Creep read low is the unsafe side.
"""
from __future__ import annotations


def _phi(s, hours):
    from loadpath.durability import creep_ratio, durability_data, strength_retention

    r = strength_retention(s["material"], s.get("temperature", 23.0))
    return float(creep_ratio(durability_data(s["material"]), hours, 1.0 if r is None else r))


def creep_strain(d, s):
    """Total strain, %, after 10 and 1000 h."""
    elastic = 100.0 * s["stress"] / s["E"]
    return {f"strain{h}h": elastic * (1 + _phi(s, h)) for h in (10, 1000)}


def creep_ratio(d, s):
    """Creep strain over elastic strain."""
    return {q: _phi(s, h) for q, h in s["hours"].items()}


def creep_growth(d, s):
    """Creep strain at the later time over that at the earlier one."""
    a, b = (_phi(s, t / 3600.0) for t in s["seconds"])
    return {"growth": b / a}


MODELS = {"creep-strain": creep_strain, "creep-ratio": creep_ratio, "creep-growth": creep_growth}
