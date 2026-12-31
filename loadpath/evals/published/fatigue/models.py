"""Read published S-N tests with loadpath's own durability curve (loadpath/durability.py).

The curve is a design line (survival above 90%), so a fair result is a stress below the measured one: a ratio over 1
says loadpath promises a stress that broke the bar at that life. Stress and not life is compared, because life goes as
the 5th to 10th power of stress and a small stress miss reads as a factor of ten. Run-outs are compared on life, as a
bound. Nothing is fitted here; the bar's own measured tensile strength is the only input, as a user's would be.
"""
from __future__ import annotations


def design_curve(d, s):
    from loadpath.durability import cycles_to_failure, durability_data, fatigue_strength

    data = durability_data(s["material"])
    out = {"curve": data.source, "quality": data.quality}
    if "cycles" in s:
        out["stressAtLife"] = float(fatigue_strength(data, s["uts"], s["cycles"]))
    if "stress" in s:
        out["life"] = float(cycles_to_failure(data, s["uts"], s["stress"]))
    return out


MODELS = {"design-curve": design_curve}
