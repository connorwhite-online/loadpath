"""
Durability: fatigue under repeated loads, creep and stress relaxation under
sustained ones, for printed parts (mostly plastics).

The static check (verify.py) asks whether a part survives its load once. A
robot arm's printed links see the same servo load hundreds of thousands of
times, and its bolted bosses hold a clamp load for years, sometimes warm.
Plastics are poor at both: fatigue strength at a million cycles is a small
fraction of the tensile strength, and a polymer under a steady load keeps
straining (creep) or, held at fixed strain by a bolt, loses its stress
(relaxation). This module turns the verified stresses into those readings.

A load case opts in with `cycles` (how many times it is applied over the
part's life: fatigue) and/or `hours` (how long it is held: creep), and
`temperature` (C) if it differs from the study's `durability.temperature`.
Fasteners' preload cases are held for `durability.preloadHours`.

Fatigue. Ezeh and Susmel (2018, 2019) re-analysed every published fatigue
dataset on FDM PLA with their own tests across raster angles and load
ratios R = -1..0.3 and found that (a) fatigue strength scales with the
static tensile strength, (b) the raster angle matters little for parts
printed flat, and (c) Goodman's mean-stress correction is unconservative
for printed PLA, while the maximum stress in the cycle captures the mean
stress effect on its own. Their design curve (survival probability > 90%,
100% infill) is

    sigma_max(N) = 0.10 * UTS * (N / 2e6) ** (-1 / 5.5)

so a load case's life is N = 2e6 * (0.10 UTS / sigma_max) ** 5.5, and
several cyclic cases add up by Miner's rule. The fatigue safety factor is
the factor on every cyclic load that brings the Miner sum to 1: D ** (-1/k).
(The peaks of different cases can sit in different places; summing them is
conservative.) Across layers the same curve is scaled by the process's
bond ratio (process.interlayer) and read against the tension normal to the
layers, as the static bond check does.

No comparable design curve was found for printed PETG, ABS, ASA or TPU, so
those use the PLA curve normalized by their own strength (the
strength-proportional result above), flagged "assumed". Two materials break
below that kind of line and have curves of their own, fitted with
bench/fatigue_fit.py (log life on log stress, run-outs as censored lives, the
line moved to 90% survival), against the maximum stress in the cycle:
- PA12, printed or sintered: 0.174 UTS at 2e6, slope 9.5, on Sommer et al. 2024
  (sintered, R = -1, 5 Hz). It replaces 0.30 UTS and slope 10, which came from one
  survival of 18 MPa at 1e6 cycles (Van Hooreweder and Kruth 2014) and sat
  1.2-1.9x above other bars' failures. It is a line for fully reversed load at
  a few Hz, where the bars also heat themselves; a slow one-way load lasts far
  longer (Park et al. 2020: 40 MPa for 4e4 cycles at 0.33 Hz), and that is not
  relied on. Printed nylon 12 (R = 0.05) breaks above it.
- PC: 0.042 UTS at 2e6, slope 3.3, on Rodrigues et al. 2026 (one paper, ten
  bars, no second one to check it on).
Metals get rough as-built-surface values (machining or HIP raises them 2-3x).

Creep. Strain under a held stress grows as a power of time (Findley):
eps(t) = eps0 * (1 + phi(t)), phi(t) = phi_1000 * (t / 1000 h) ** n, with
phi_1000 the creep-to-elastic strain ratio after 1000 h at 23 C, read off
typical design-data creep moduli (E_creep(1000 h) / E ~ 0.65-0.75 for
amorphous FDM plastics, ~0.5 for resins). PA12's is fitted to 1000 h tests of
sintered bars at 5-20 MPa (Kronert et al. 2022): phi_1000 = 1.57 at 0.2 of its
strength, n = 0.22, and phi grows as (stress / strength) ** 0.48, held at its
value for 0.1 below that. Moeskops et al. 2004, kept out of the fit, reads
1.11-1.22x its strain at 1000 h and 0.83-1.11x at 1 and 10 h. Their strain is a
straight line in log time, so the power law overstates years-long holds. Warmer, a polymer
creeps faster as it softens: phi is divided by the modulus retention r(T)
(thermal.MODULUS_RETENTION) and the elastic strain too, so a held
deflection grows by (1 + phi / r) / r. That is a coarse stand-in for
time-temperature superposition and is least trustworthy near the glass
transition, where both readings run away together, as real parts do.

Creep rupture: a held stress breaks a polymer eventually. Its long-term
strength falls roughly linearly in log time from the short test (~6 min):
S_r(t) = UTS * r_s(T) * max(0.25, 1 - 0.10 * log10(t / 0.1 h)), which is
~60% of UTS at 1000 h and ~40% at ten years, typical of amorphous
thermoplastics. Strength retention with temperature is taken as the
modulus retention: conservative below Tg (strength falls less than
modulus there), right at it.

Bolted joints: a screw clamping a plastic part holds it at nearly fixed
strain, so the clamp load relaxes with the relaxation modulus: preload
retention ~ r(T) / (1 + phi(t, T)). Below about half, the joint will need
a compression limiter (a metal sleeve the screw clamps on), a heat-set
insert clamping metal to metal, a spring washer, or retightening.

Thermal cycling: a study whose thermal block has a duty cycle (thermal.
Cycle, with `cycles`) heats up and cools down that many times. verify_part
solves the cycle's hot and cold moments and, per node, takes the larger
von Mises stress over strength retention (so it reads against room-
temperature strength) as the cycle's maximum; where the stress barely moves
over the cycle (R above ~0.3, where the max-stress reading stops holding
and the load is closer to creep), the range over 0.7 counts instead. The
worst load case's peak of that, times `cycles`, joins the in-plane Miner
sum. An estimate on top of an estimate: no printed-polymer thermal-fatigue
data were found, so it is the mechanical design curve at the thermal
stress.

Checked against published tests (loadpath/evals/published/fatigue and
creep, docs/VALIDATION.md): the PLA curve is a safe line for printed PLA,
ABS, ASA and PC-ABS; the short-time creep of printed PLA and ABS reads low.

Everything here is an estimate to compare designs and catch parts that will
not last, not an allowable: printed fatigue scatters by a factor of 3 in
life even within one study, creep data for printed parts is sparse, and
both depend on infill, moisture (nylons), frequency (self-heating above
~5 Hz) and print settings. Test the part that matters.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field

import numpy as np

__all__ = ["DurabilityData", "DURABILITY", "Durability", "durability_from_spec", "durability_data",
           "strength_retention", "fatigue_strength", "cycles_to_failure", "creep_ratio", "rupture_strength",
           "assess", "hold_life", "temperature_ceiling", "envelope"]

N_REF = 2e6           # cycles at which fatigue strength is quoted
T_REF = 23.0          # C
RUPTURE_T0 = 0.1      # h: the duration of a short-term tensile test
RUPTURE_FLOOR = 0.25  # long-term strength never read below this share of UTS

CREEP_U_REF = 0.2     # share of the strength at which a stress-dependent phi_1000 is quoted
CREEP_U_MIN = 0.1     # the lowest stress tested: below it phi is not read lower

_EZEH = "Ezeh & Susmel, Int J Fatigue 2019 (FDM PLA design curve, Ps > 90%)"


@dataclass(frozen=True)
class DurabilityData:
    fatigue_ratio: float        # max stress / strength survived for N_REF cycles
    fatigue_slope: float        # k: life goes as stress ** -k
    creep_ratio: float          # creep / elastic strain after 1000 h at 23 C (phi_1000)
    creep_exponent: float       # n in phi ~ t ** n
    rupture_per_decade: float   # long-term strength lost per decade of time, share of UTS
    source: str
    quality: str                # "measured", "assumed" or "rough"
    creep_stress: float = 0.0   # phi goes as (stress / strength / CREEP_U_REF) ** creep_stress
    note: str = ""              # what a report must say about these values

    def to_dict(self):
        return {"fatigueStrength": self.fatigue_ratio, "fatigueSlope": self.fatigue_slope,
                "creepRatio": self.creep_ratio, "creepExponent": self.creep_exponent,
                "rupturePerDecade": self.rupture_per_decade, "source": self.source, "quality": self.quality, "creepStressExponent": self.creep_stress,
                **({"note": self.note} if self.note else {})}


_PLA_CURVE = (0.10, 5.5)
_PA12 = DurabilityData(
    0.174, 9.5, 1.57, 0.22, 0.10,
    "SLS PA12 at 90% survival, fitted to Sommer et al., Polymers 2024 (R=-1, 5 Hz); creep fitted to Kronert et al., "
    "IJAMT 2022 (SLS, 1000 h, 23 C, 50% RH)", "measured", creep_stress=0.48,
    note="PA12 fatigue strength is read at 0.174 of its strength at 2e6 cycles for a fully reversed load at a few Hz "
         "(it was 0.30, and published bars broke below that); a slow load in one direction lasts longer")
DURABILITY = {
    "pla": DurabilityData(*_PLA_CURVE, 0.30, 0.20, 0.10, _EZEH, "measured"),
    "petg": DurabilityData(*_PLA_CURVE, 0.40, 0.20, 0.10,
                           "PLA design curve scaled by strength (no printed PETG design curve found); "
                           "creep from copolyester creep-modulus data", "assumed"),
    "abs": DurabilityData(*_PLA_CURVE, 0.45, 0.20, 0.10,
                          "PLA design curve scaled by strength; creep from ABS creep-modulus data", "assumed"),
    "asa": DurabilityData(*_PLA_CURVE, 0.45, 0.20, 0.10,
                          "PLA design curve scaled by strength; creep as ABS", "assumed"),
    "tpu": DurabilityData(0.15, 8.0, 1.00, 0.15, 0.10,
                          "engineering estimate: elastomer fatigue is strain-governed and no printed-TPU "
                          "S-N data was found; verify with nonlinear analysis and a test", "rough"),
    "pa-cf": DurabilityData(0.15, 8.0, 0.50, 0.20, 0.10,
                            "estimate between FDM PLA and filled nylon; moisture lowers both", "rough"),
    "pp": DurabilityData(0.20, 8.0, 1.00, 0.20, 0.10,
                         "rough estimate: PP fatigues well but creeps fast at room temperature", "rough"),
    "pa12": _PA12,
    "pa11": dataclasses.replace(_PA12, source="as PA12", quality="assumed"),
    "pc": DurabilityData(0.042, 3.3, 0.50, 0.20, 0.10,
                         "FDM PC at 90% survival, fitted to Rodrigues et al., Polymers 2026 (one paper); creep as ABS",
                         "assumed",
                         note="printed PC loses strength with cycles faster than PLA or ABS: its fatigue strength is "
                              "0.042 of its strength at 2e6 cycles, where the general curve would allow 0.10"),
    "pc-abs": DurabilityData(*_PLA_CURVE, 0.50, 0.20, 0.10, "PLA design curve scaled by strength; creep as ABS",
                             "assumed"),
    "resin": DurabilityData(0.08, 5.0, 1.00, 0.25, 0.12,
                            "estimate: standard SLA resins are brittle and creep at room temperature", "rough"),
    "resin-tough": DurabilityData(0.10, 6.0, 1.20, 0.25, 0.12, "estimate, as standard resin", "rough"),
    # metals, against `strength` (yield): as-built surfaces, no creep at these temperatures
    "alsi10mg": DurabilityData(0.30, 6.0, 0.0, 0.2, 0.0,
                               "rough: LPBF AlSi10Mg as built, ~60-70 MPa at 1e7 R=-1", "rough"),
    "ti64": DurabilityData(0.28, 6.0, 0.0, 0.2, 0.0, "rough: LPBF Ti-6Al-4V as built", "rough"),
    "316l": DurabilityData(0.40, 8.0, 0.0, 0.2, 0.0, "rough: LPBF 316L as built", "rough"),
}
_GENERIC = DurabilityData(*_PLA_CURVE, 0.50, 0.20, 0.10,
                          "no data for this material: generic FDM thermoplastic (PLA curve, ABS-like creep)",
                          "assumed")


@dataclass
class Durability:
    temperature: float = T_REF
    safety_factor: float = 1.5
    # True (the default): a life the study declares is designed for, the
    # search holding the fatigue and creep safety factor; False reports only
    constrain: bool = True
    preload_hours: float = 8760.0
    overrides: dict = field(default_factory=dict)


_OVERRIDES = {"fatigueStrength": "fatigue_ratio", "fatigueSlope": "fatigue_slope",
              "creepRatio": "creep_ratio", "creepExponent": "creep_exponent"}


def durability_from_spec(spec) -> Durability | None:
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError("durability must be an object: {temperature, safetyFactor, constrain, preloadHours}")
    t = float(spec.get("temperature", T_REF))
    if not -60.0 <= t <= 400.0:
        raise ValueError("durability.temperature is the service temperature in C")
    sf = float(spec.get("safetyFactor", 1.5))
    if sf <= 0:
        raise ValueError("durability.safetyFactor must be positive")
    ph = float(spec.get("preloadHours", 8760.0))
    if ph <= 0:
        raise ValueError("durability.preloadHours must be positive (h)")
    over = {}
    for key, attr in _OVERRIDES.items():
        if spec.get(key) is not None:
            v = float(spec[key])
            if v < 0 or (key in ("fatigueStrength", "fatigueSlope", "creepExponent") and v <= 0):
                raise ValueError(f"durability.{key} must be positive")
            over[attr] = v
    return Durability(t, sf, bool(spec.get("constrain", True)), ph, over)


def _key(material) -> str:
    from .thermal import _material_key

    key = _material_key(material)
    if key in DURABILITY or key.split("-")[0] in DURABILITY and not key.startswith("pc-"):
        return key
    # a study's own material goes by its words: "PC (Fortus)" must not fall through to the general curve
    words = set(re.findall(r"[a-z]+|\d+", key))
    if words & {"pc", "polycarbonate"}:
        return "pc-abs" if "abs" in words else "pc"
    if words & {"nylon", "pa", "polyamide"}:
        return "pa12"
    return key


def durability_data(material, overrides: dict | None = None) -> DurabilityData:
    key = _key(material)
    base = DURABILITY.get(key)
    if base is None and key.split("-")[0] in DURABILITY:
        # a filled grade (pa12-gf, pa12-gb) without its own curve: the base
        # polymer's (fillers stiffen it and shift its fatigue a little either
        # way; far closer than the generic FDM curve)
        root = key.split("-")[0]
        base = dataclasses.replace(DURABILITY[root], source=f"as {root} (no curve for the filled grade {key}): "
                                   + DURABILITY[root].source, quality="assumed")
    base = base or _GENERIC
    if overrides:
        if "creep_ratio" in overrides:      # a study's own ratio is for its own stress
            base = dataclasses.replace(base, creep_stress=0.0)
        base = dataclasses.replace(base, **overrides, note="", source=base.source + " (overridden in the study)",
                                   quality="study")
    return base


def strength_retention(material, t: float) -> float | None:
    """Share of room-temperature modulus (and, as a proxy, strength) kept at
    t (C), or None when the material has no table."""
    from .thermal import MODULUS_RETENTION, retention

    if _key(material) not in MODULUS_RETENTION:
        return None
    return float(retention(material, np.array([t]))[0][0])


def fatigue_strength(data: DurabilityData, strength: float, cycles: float) -> float:
    """Max stress survived for `cycles` (MPa), never above `strength`."""
    s = data.fatigue_ratio * strength * (max(cycles, 1.0) / N_REF) ** (-1.0 / data.fatigue_slope)
    return float(min(s, strength))


def cycles_to_failure(data: DurabilityData, strength: float, sigma_max: float) -> float:
    if sigma_max <= 0:
        return float("inf")
    if sigma_max >= strength:
        return 1.0
    return float(N_REF * (data.fatigue_ratio * strength / sigma_max) ** data.fatigue_slope)


def creep_ratio(data: DurabilityData, hours: float, retention: float = 1.0, utilization: float | None = None) -> float:
    """phi: creep strain over elastic strain after `hours`, at a temperature
    where the modulus is `retention` of its room value and at a stress of
    `utilization` x the strength there (None: CREEP_U_REF)."""
    if data.creep_ratio <= 0 or hours <= 0:
        return 0.0
    u = CREEP_U_REF if utilization is None else min(max(utilization, CREEP_U_MIN), 1.0)
    return float(data.creep_ratio * (u / CREEP_U_REF) ** data.creep_stress
                 * (hours / 1000.0) ** data.creep_exponent / max(retention, 0.02))


def clamp_retention(material, spec=None) -> float:
    """The share of a clamp's force a plastic part keeps after the
    durability block's preloadHours (a year by default) at its temperature:
    held at a fixed strain, the force relaxes with the relaxation modulus,
    r(T) / (1 + phi(t, T)). `spec`: the study's durability block (dict) or
    None (its defaults: room temperature, 8760 h). Metals keep it all."""
    dur = durability_from_spec(spec) if isinstance(spec, dict) else (spec or Durability())
    data = durability_data(material, dur.overrides)
    r = strength_retention(material, dur.temperature)
    r = 1.0 if r is None else float(r)
    return float(min(1.0, r / (1.0 + creep_ratio(data, dur.preload_hours, r))))


def rupture_strength(data: DurabilityData, strength: float, hours: float) -> float:
    """Stress held for `hours` before creep rupture, MPa (strength already at temperature)."""
    if hours <= RUPTURE_T0 or data.rupture_per_decade <= 0:
        return float(strength)
    f = max(RUPTURE_FLOOR, 1.0 - data.rupture_per_decade * np.log10(hours / RUPTURE_T0))
    return float(strength * f)


def hold_life(data: DurabilityData, utilization: float) -> float | None:
    """Hours a stress of `utilization` x the short-term strength is held
    before creep rupture (rupture_strength, inverted). None: no rupture
    predicted (a metal, or a stress under the law's long-term floor)."""
    if utilization >= 1.0:
        return 0.0
    if data.rupture_per_decade <= 0 or utilization <= RUPTURE_FLOOR:
        return None
    return float(RUPTURE_T0 * 10.0 ** ((1.0 - utilization) / data.rupture_per_decade))


def temperature_ceiling(material, utilization: float) -> float | None:
    """The temperature (C) at which a part worked to `utilization` of its
    room-temperature strength has no margin left: where the retention curve
    falls to that share. None without a curve; the curve's last point when
    the stress is under everything it lists."""
    from .thermal import MODULUS_RETENTION

    pts = MODULUS_RETENTION.get(_key(material))
    if not pts or utilization >= 1.0:
        return None if not pts else float(pts[0][0])
    tt = np.array([p[0] for p in pts], float)
    gg = np.array([p[1] for p in pts], float)
    if utilization <= gg[-1]:
        return float(tt[-1])
    # retention falls with temperature: interpolate on the reversed curve
    return float(np.interp(utilization, gg[::-1], tt[::-1]))


def envelope(study, cases: list, allowance: float = 1.0) -> dict:
    """What the delivered part's stresses mean for loads nobody timed.

    A static check reads every load as applied once, briefly, at room
    temperature. Real loads are held (a shelf bracket for years), repeated
    (a latch every day) and warm (a car in the sun), whether or not the
    study says so. This turns each case's verified stress into the three
    limits the same material data already implies, at no extra solve: the
    hours the load can be held before creep rupture, the times it can be
    applied before fatigue, and the temperature at which the short-term
    margin is gone. They are estimates at a safety factor of 1, with the
    scatter durability.py describes; a case that declares `hours`,
    `cycles` or `temperature` is held to them by the durability check."""
    dur = study.durability or Durability()
    mat = study.material
    data = durability_data(mat, dur.overrides)
    proc = study.process
    inter = proc.interlayer if proc is not None and proc.build not in (None, "auto") else None
    heated = getattr(study, "thermal", None) is not None
    rows, undeclared = [], []
    for lc, c in zip(study.load_cases, cases):
        s = mat.strength * (c.get("strengthRetention") or 1.0)
        peak = (c.get("peakStress") or 0.0) * allowance
        tens = (c.get("interlayerStress") or 0.0) * allowance if inter is not None else 0.0
        u_in = peak / s if s > 0 else 0.0
        u_bond = tens / (inter * s) if inter and s > 0 else 0.0
        u = max(u_in, u_bond)
        life = cycles_to_failure(data, s, peak)
        if u_bond > 0:
            life = min(life, cycles_to_failure(data, inter * s, tens))
        row = {"name": lc.name, "utilization": u,
               "limitedBy": "layer bond" if u_bond > u_in else "in-plane",
               "heldHours": hold_life(data, u),
               "cycles": life if np.isfinite(life) else None,
               # a study with heat has solved its own temperatures
               "maxTemperature": None if heated else temperature_ceiling(mat, u),
               "declared": {k: v for k, v in (("hours", lc.hours), ("cycles", lc.cycles),
                                              ("temperature", lc.temperature)) if v is not None}}
        rows.append(row)
        if not lc.hours and not lc.cycles:
            undeclared.append(lc.name)
    out = {"cases": rows, "data": data.to_dict(), "undeclared": undeclared}
    for key in ("heldHours", "cycles", "maxTemperature"):
        vals = [r[key] for r in rows if r[key] is not None]
        out[key] = min(vals) if vals else None
    u_now = max((r["utilization"] for r in rows), default=0.0)
    if rows and u_now > 0:
        out["trade"] = service_trade(data, u_now)
    if undeclared and rows:
        def span(h):
            if h is None:
                return "indefinitely"
            return f"about {h:.2g} h" if h < 8760 else f"about {h / 8760:.2g} years"
        n = out["cycles"]
        parts = [f"held {span(out['heldHours'])}", "applied without limit" if n is None else f"applied about {n:.2g} times"]
        if out["maxTemperature"] is not None:
            parts.append(f"up to about {out['maxTemperature']:.0f} C")
        out["note"] = (f"{', '.join(undeclared[:4])}{' ...' if len(undeclared) > 4 else ''}: no duration or "
                       "repeat count given, so checked as applied once, briefly, at room temperature. As "
                       f"delivered the material data puts the limits at: {'; '.join(parts)} (each alone, at a "
                       f"safety factor of 1; {data.quality} data). Give the case `hours`, `cycles` or "
                       "`temperature` to design for its real service; serviceEnvelope.trade lists what "
                       "each life costs.")
    return out


# the lives the trade table prices: (key, value, label)
TRADE_CYCLES = (1e3, 1e4, 1e5, 1e6)
TRADE_HOURS = ((720.0, "a month"), (8760.0, "a year"), (87600.0, "ten years"))


def service_trade(data: DurabilityData, utilization: float) -> list:
    """What each service life costs, from the laws the checks use: for a
    count of load cycles or a time under load, the share of the short-term
    strength the stress may reach (`allowed`), the static safety factor
    that is (`staticSafetyFactor` = 1 / allowed), whether the part as
    delivered meets it, and `stressTo`: the share its peak stress has to
    fall to. A member sized by its stress grows by about 1 / stressTo in
    section (a tie or strut in proportion; a beam's depth by its square
    root), which is the mass the life costs. At a safety factor of 1 on the
    life: durability.safetyFactor comes on top."""
    rows = []
    for n in TRADE_CYCLES:
        rows.append({"cycles": n, "allowed": fatigue_strength(data, 1.0, n)})
    for h, label in TRADE_HOURS:
        rows.append({"hours": h, "label": label, "allowed": rupture_strength(data, 1.0, h)})
    for r in rows:
        a = r["allowed"]
        r["staticSafetyFactor"] = 1.0 / a if a > 0 else None
        r["met"] = bool(utilization <= a)
        r["stressTo"] = min(1.0, a / utilization) if utilization > 0 else 1.0
    return rows


def service_question(study) -> list:
    """The question a study that times none of its loads leaves open, for
    whoever wrote it to answer from what the part is for: how long is each
    load held, how often is it applied, how warm does it get? A life is
    intent, so there is no default to fall back on; the answer goes on the
    load case and the search designs for it. A study that declares a
    life for every case asks nothing."""
    names = [c.name for c in study.load_cases if not c.hours and not c.cycles]
    if not names:
        return []
    data = durability_data(study.material, (study.durability or Durability()).overrides)
    lives = [f"{n:.0e} cycles: {1 / fatigue_strength(data, 1.0, n):.1f}" for n in TRADE_CYCLES] + \
            [f"{label} held: {1 / rupture_strength(data, 1.0, h):.1f}" for h, label in TRADE_HOURS]
    return [{"about": "serviceLife", "cases": names,
             "ask": "How long is each of these loads held, and how many times is it applied over the part's "
                    "life? Nothing in the study says, so it is designed as applied once, briefly. Decide from "
                    "what the part is for and put `hours` and/or `cycles` (and `temperature`) on the load "
                    "case; the search then sizes the part for it.",
             "trade": f"static safety factor each life needs in {study.material.name} ({data.quality} data): "
                      + "; ".join(lives)}]


def _thermal_cycles(study):
    th = getattr(study, "thermal", None)
    return th.cycle.cycles if th is not None and th.cycle is not None and th.cycle.cycles else None


def active(study) -> bool:
    return study.durability is not None or any(c.cycles or c.hours for c in study.load_cases) \
        or _thermal_cycles(study) is not None


def _hdt(mat):
    """The library card's heat deflection temperature at 0.45 MPa, if any."""
    from .material_library import value
    return value(_key(mat), "hdt")


def assess(study, cases: list, allowance: float = 1.0) -> dict:
    """The durability block of a verification report. `cases` are the
    report's per-case dicts (peakStress, interlayerStress, deflection) in
    load-case order; stresses are multiplied by `allowance` (the same
    discretization allowance the static safety factor uses)."""
    dur = study.durability or Durability()
    mat = study.material
    data = durability_data(mat, dur.overrides)
    proc = study.process
    inter = proc.interlayer if proc is not None and proc.build not in (None, "auto") else None
    out = {"temperature": dur.temperature, "target": dur.safety_factor, "constrain": dur.constrain,
           "material": mat.name, "data": data.to_dict(), "cases": [], "warnings": []}

    def ret(t):
        r = strength_retention(mat, t)
        if r is None:
            if abs(t - T_REF) > 5:
                out["warnings"].append(f"no temperature data for {mat.name}: read at room-temperature properties")
            return 1.0
        return r

    damage = {"inPlane": 0.0, "acrossLayers": 0.0}
    # a load of unknown in-plane direction expands into one case per
    # direction (name@angle, spec._expand_planar), each carrying the case's
    # cycles: the cycles happen once, in some direction, so the group adds
    # its worst direction's damage, not the sum (16 directions read PETG's
    # fatigue SF 1.66x low)
    group = {}
    creep_sf = np.inf
    for lc, c in zip(study.load_cases, cases):
        hours = lc.hours
        if hours is None and lc.name == "preload" and study.joints and study.durability is not None:
            hours = dur.preload_hours
        if not lc.cycles and not hours:
            continue
        t = lc.temperature if lc.temperature is not None else dur.temperature
        # a study with heat has solved the temperature at the peak itself
        r = c["strengthRetention"] if c.get("strengthRetention") is not None else ret(t)
        if c.get("peakTemperature") is not None:
            t = c["peakTemperature"]
        hdt = _hdt(mat)
        if hdt is not None and t >= hdt:
            msg = (f"{lc.name}: {t:g} C is at or above {mat.name}'s heat deflection temperature ({hdt:g} C at "
                   "0.45 MPa, material_library.py): the part will sag; use a material rated hotter")
            if msg not in out["warnings"]:
                out["warnings"].append(msg)
        s_t = mat.strength * r
        peak = c["peakStress"] * allowance
        tens = (c.get("interlayerStress") or 0.0) * allowance if inter is not None else 0.0
        row = {"name": lc.name, "temperature": t, "strengthAtTemperature": s_t}
        if lc.cycles:
            life = cycles_to_failure(data, s_t, peak)
            row.update(cycles=lc.cycles, fatigueStrength=fatigue_strength(data, s_t, lc.cycles), life=life,
                       damage=lc.cycles / life)
            g = group.setdefault(str(lc.name).split("@")[0], {"inPlane": 0.0, "acrossLayers": 0.0})
            g["inPlane"] = max(g["inPlane"], lc.cycles / life)
            if tens > 0:
                life_i = cycles_to_failure(data, inter * s_t, tens)
                row.update(interlayerLife=life_i, interlayerDamage=lc.cycles / life_i)
                g["acrossLayers"] = max(g["acrossLayers"], lc.cycles / life_i)
        if hours:
            phi = creep_ratio(data, hours, r, peak / s_t if s_t > 0 else None)
            s_r = rupture_strength(data, s_t, hours)
            sf = s_r / peak if peak > 0 else np.inf
            if tens > 0:
                sf = min(sf, inter * s_r / tens)
            creep_sf = min(creep_sf, sf)
            row.update(hours=hours, creepRatio=phi, creepDeflection=c["deflection"] * (1.0 + phi) / r,
                       ruptureStrength=s_r, creepSafetyFactor=sf)
            if sf < 2.0 and data.creep_ratio > 0:
                out["warnings"].append(
                    f"{lc.name}: held at {1 / sf:.0%} of its {hours:g} h rupture strength; creep there is "
                    "nonlinear and faster than the estimate")
        out["cases"].append(row)

    for g in group.values():
        for where in damage:
            damage[where] += g[where]
    n_th = _thermal_cycles(study)
    if n_th is not None and any("cycleStress" in c for c in cases):
        # heating up and cooling down (thermal.Cycle): the worst load case's
        # equivalent cycle stress (verify_part, over strength retention, so
        # read against room-temperature strength), n_th times
        worst = max((c for c in cases if "cycleStress" in c), key=lambda c: c["cycleStress"])
        sig = worst["cycleStress"] * allowance
        life = cycles_to_failure(data, mat.strength, sig)
        damage["inPlane"] += n_th / life
        out["thermalCycling"] = {"cycles": n_th, "case": worst["name"], "stress": sig,
                                 "stressRange": worst["cycleStressRange"] * allowance, "life": life,
                                 "damage": n_th / life,
                                 "fatigueStrength": fatigue_strength(data, mat.strength, n_th)}

    k = data.fatigue_slope
    fat_sf = np.inf
    for where, d in damage.items():
        if d > 0:
            fat_sf = min(fat_sf, d ** (-1.0 / k))
    out["fatigueDamage"] = max(damage.values())
    out["fatigueSafetyFactor"] = fat_sf if np.isfinite(fat_sf) else None
    out["creepSafetyFactor"] = creep_sf if np.isfinite(creep_sf) else None
    sfs = [v for v in (fat_sf, creep_sf) if np.isfinite(v)]
    out["safetyFactor"] = min(sfs) if sfs else None
    if damage["acrossLayers"] > damage["inPlane"] and damage["acrossLayers"] > 0:
        out["fatigueLimitedBy"] = "layer bond"
    elif damage["inPlane"] > 0:
        out["fatigueLimitedBy"] = "in-plane"

    if study.joints and study.durability is not None:
        t = dur.temperature
        r = ret(t)
        phi = creep_ratio(data, dur.preload_hours, r)
        s_r = rupture_strength(data, mat.strength * r, dur.preload_hours)
        joints, relaxed = [], []
        for j in study.joints:
            bearing = j["preload"] / j["area"] if j["area"] > 0 else 0.0
            keep = r / (1.0 + phi)
            row = {"id": j["id"], "preload": j["preload"], "bearingStress": bearing,
                   "preloadRetention": keep, "bearingSafetyFactor": s_r / bearing if bearing > 0 else None,
                   "hours": dur.preload_hours, "temperature": t}
            joints.append(row)
            if keep < 0.5 and data.creep_ratio > 0:
                relaxed.append(j["id"])
            if bearing > 0 and s_r / bearing < 1.0:
                out["warnings"].append(f"fastener {j['id']}: the head's bearing stress {bearing:.1f} MPa is above "
                                       f"the {dur.preload_hours:g} h creep strength {s_r:.1f} MPa; use a washer "
                                       "or lower the preload")
        if relaxed:
            # the same for every screw in one material: one line, not one per screw
            keep = r / (1.0 + phi)
            who = f"fastener {relaxed[0]}" if len(relaxed) == 1 else f"fasteners {', '.join(relaxed)}"
            out["warnings"].append(
                f"{who}: about {keep:.0%} of the clamp load is left after {dur.preload_hours:g} h "
                f"at {t:g} C; clamp on a metal compression limiter or insert, or add a spring washer")
        out["joints"] = joints

    if data.note and any(row.get("cycles") for row in out["cases"]):
        out["warnings"].append(data.note)
    if data.quality in ("assumed", "rough"):
        out["warnings"].append(f"{mat.name} fatigue/creep data is {data.quality}: {data.source}")
    return out
