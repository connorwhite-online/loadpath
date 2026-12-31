"""Read published constant-load creep tests with loadpath's creep law (loadpath/durability.py): strain grows as
eps0 (1 + phi(t)), phi(t) = phi_1000 (t / 1000 h)^n, and for PA12 phi rises with stress over
strength (the card's 50 MPa). Creep read low is the unsafe side.
"""
from __future__ import annotations


STRENGTH = {"pa12": 50.0}      # MPa, the library card's


def _phi(s, hours):
    from loadpath.durability import creep_ratio, durability_data, strength_retention

    r = strength_retention(s["material"], s.get("temperature", 23.0))
    r = 1.0 if r is None else r
    u = s["stress"] / (r * STRENGTH[s["material"]]) if s["material"] in STRENGTH else None
    return float(creep_ratio(durability_data(s["material"]), hours, r, u))


def creep_strain(d, s):
    """Total strain, %, after 1, 10 and 1000 h."""
    elastic = 100.0 * s["stress"] / s["E"]
    return {f"strain{h}h": elastic * (1 + _phi(s, h)) for h in (1, 10, 1000)}


def creep_ratio(d, s):
    """Creep strain over elastic strain."""
    return {q: _phi(s, h) for q, h in s["hours"].items()}


def creep_growth(d, s):
    """Creep strain at the later time over that at the earlier one."""
    a, b = (_phi(s, t / 3600.0) for t in s["seconds"])
    return {"growth": b / a}


MODELS = {"creep-strain": creep_strain, "creep-ratio": creep_ratio, "creep-growth": creep_growth}
