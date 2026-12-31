"""
What a part costs to make, and how long until it is in hand, for each way
of making it: the numbers `explore` (explore.py) ranks outcomes by, next to
mass and safety factor.

These are ESTIMATES of a service-bureau quote (2026 USD), good to tell a
$20 part from a $200 one and to see where a method's fixed costs stop
mattering as the quantity grows; not a quote. Every rate below is a typical
published or quoted figure for the method, rounded, and every one can be
overridden (`explore.costs`, or `estimate(..., rates=...)`). A real quote
(Materialize's `materialize_get_quote`, a machine shop) replaces them.

What each model counts, per part at `quantity` parts:

  fdm        filament (mass x 1.1 for purge and support) x $/kg, printer hours
             (the slicer's when the run sliced it, else volume over a solid
             deposition rate plus a tenth of an hour per 10 mm of height for
             travel and layer changes) x $/h, and a handling fee.
  sls, mjf   powder for the part (part volume x $/cm^3, refresh included),
             the share of a build it occupies (its bounding box x $/cm^3)
             and a handling fee; built in a shared batch, so lead time is
             set by the bureau's queue, not the part.
  sla, dlp,  resin (volume x 1.3 for supports) x $/cm^3, printer hours
  jetting    (height / layer x seconds per layer) x $/h, wash and cure fee.
  volumetric as SLA, without supports.
  lpbf       powder (mass x 1.3 for supports) x $/kg, machine hours (volume /
             melt rate + height / layer x recoat seconds) x $/h, a build
             set-up share and post-processing (stress relief, cut from the
             plate, support removal) per part.

  Given the part's own supports (`support`: printcheck's supportVolume and
  supportArea for its build direction), fdm and lpbf count them instead of
  the flat allowance: the support's volume at its fill density as material
  and machine time, and its removal (breaking off, cutting and finishing
  the scarred downward faces) per cm^2 of supported face.
  cast       tooling (pattern and core boxes) once per order, metal (mass x 2
             for gates and risers) x $/kg, foundry labour per part, and
             machining of the preserved interfaces (bores, faces) per part.
  milled     programming once per order, a fixture set-up per side the cutter
             comes from, the stock (bounding box + 3 mm a side) x $/kg, and
             machine hours: the removed volume over a roughing rate plus the
             part's surface over a finishing rate.

  moulded    a mould once, a set-up per order, resin (mass x 1.1, runner) x $/kg, and
             press time: fill, cooling and opening, at a rate that grows with
             the force that holds the mould shut. Cooling is conduction out of
             the thickest wall to the resin's ejection temperature (`cooling`),
             so the wall sets the cycle. One cavity.
  sheet      blank metal x $/kg, laser cutting by length and by hole, handling by
             blank area, a price per bend, and a set-up that grows with the work.
             Laser and press brake; no stamping die, so an order of tens of
             thousands is overpriced.

Checked against published prices (all read 2026-12-31; SOURCES). Nothing here was
fitted to moulded part prices; the mould and the sheet rates were fitted as said.

  mould      its growth with size (305 $ x sqrt of the envelope in cm^3) and the
             price of a slide (4950 $) are a fit to the mean quotes for 30 moulds
             (Fagade and Kazmer, 75 quotes, 17 to 136000 cm^3): leaving each part
             out, the median miss is 13% and the worst +42%/-33%. The number of
             dimensions on the drawing, which that paper uses, adds nothing once
             size is in as a square root. Prices have fallen since those quotes, so the
             constant is today's: 7000 $ lands 21% under one US estimator's housing
             and 20% over another's. OVERSEAS: 3400 $, within 8% of both moulds
             in a UK broker's price table (19 and 1610 cm^3).
  moulded    one housing in seven resins at 10000 pieces (SSG): -30% to +1%, low
  part       in the cheap resins.
  sheet      fitted to six parts at 1, 100 and 1000 pieces from a US shop's price page
             (cut lengths read off its pictures): -19% to +39%. A seventh, bent, not in
             the fit: +13% at one, +1% at 100. OVERSEAS is fitted to instant quotes for
             one blank with 0, 1, 2 and 4 bends at 1 to 2500 pieces, within 9%.

US and overseas prices differ by 2 to 4 times for the same part, more than any
error above. The default is US, like the other rates; pass `rates=OVERSEAS`
(`explore.costs: "overseas"`) for the other.

Lead time: the method's queue (days to start and ship) plus its machine
hours for the whole order at `hoursPerDay`.
"""
from __future__ import annotations

import copy
import math

import numpy as np

__all__ = ["RATES", "OVERSEAS", "MATERIAL_PRICE", "RESIN", "SOURCES", "cooling", "estimate", "method_family"]

SOURCES = {
    "moulds": {"title": "Fagade and Kazmer, Early cost estimation for injection molded components, table 2",
               "url": "https://pdfs.semanticscholar.org/f82c/60c54de1598a753b2986b6085035118d661c.pdf"},
    "press": {"title": "DFMA: injection molding cost drivers (press rate by force, cavity pressure, mould life)",
              "url": "https://www.dfma.com/resources/injection-molding-cost.asp"},
    "temperatures": {"title": "Influence of the mold material on the injection molding cycle time, table 2 and eq. 3",
                     "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8472572/"},
    "diffusivity": {"title": "Injection molding cooling time guide: thermal diffusivity by resin",
                    "url": "https://engicalchub.com/guides/injection-cooling-guide/"},
    "resins": {"title": "MakerStage: injection molding costs (resin $/lb, a housing's mould at 10000 parts)",
               "url": "https://www.makerstage.com/resources/injection-molding-costs"},
    "housing": {"title": "SSG: injection molding in ABS (one housing priced in twelve resins)",
                "url": "https://ssgmfg.com/processes/plastic-injection-molding/abs"},
    "moulded-uk": {"title": "Get It Made: how much does injection moulding cost (two parts, 500 to 50000)",
                   "url": "https://get-it-made.co.uk/resources/how-much-injection-moulding-costs"},
    "sheet-us": {"title": "SendCutSend: pricing, and bending (parts at 1, 100 and 1000)",
                 "url": "https://sendcutsend.com/pricing/"},
    "sheet-overseas": {"title": "Komacut: sheet metal fabrication cost, real part prices",
                       "url": "https://www.komacut.com/blog/sheet-metal-fabrication-cost-guide/"},
}

# by resin: $/kg of pellets ("resins", middle of its range), melt, mould and ejection temperature C ("temperatures"),
# thermal diffusivity mm^2/s ("diffusivity"; a glass-filled grade takes its base resin's, which errs slow), and shots a
# steel mould lasts ("press")
RESIN = {
    "abs": (2.76, 226, 44, 86, 0.090, 1e6), "polycarbonate": (5.3, 285, 85, 128, 0.105, 1e6),
    "polypropylene": (1.8, 240, 40, 111, 0.083, 1e6), "acetal": (4.4, 200, 90, 110, 0.085, 1e6),
    "nylon": (5.0, 280, 70, 220, 0.080, 1e6), "nylon-gf": (6.6, 290, 85, 195, 0.080, 3e5),
}

# $/kg of feedstock, by material (filament, powder, bar stock, ingot)
MATERIAL_PRICE = {
    "pla": 25, "petg": 25, "abs": 25, "asa": 30, "tpu": 40, "pa-cf": 70, "pp": 40,
    "pa12": 60, "pa11": 70, "pa12-gb": 60, "pa12-gf": 70, "tpu88a": 90,
    "resin": 150, "resin-tough": 175, "resin-rigid": 250, "vero": 300, "agilus30": 350,   # $/kg ~ $/L
    "alsi10mg": 80, "ti64": 350, "316l": 60, "in625": 120, "15-5ph": 70,
    "a356-t6": 4, "6061-t6": 9, "7075-t6": 16, "304": 6, "5052-h32": 9, "crs": 3,
}

# per method; see the module docstring for what each number is
RATES = {
    "fdm": {"materialFactor": 1.1, "machinePerHour": 3.0, "depositionCm3PerHour": 12.0,
            "hoursPer10mmHeight": 0.1, "perPart": 5.0, "queueDays": 2.0, "hoursPerDay": 20.0,
            # slicer support at ~15% fill; break-away support comes off at a
            # few cm^2 a minute of a $30/h hand, and the face it leaves is rough
            "supportDensity": 0.15, "supportRemovalPerCm2": 0.15},
    "sls": {"partPerCm3": 0.45, "boxPerCm3": 0.04, "perPart": 10.0, "queueDays": 6.0},
    "mjf": {"partPerCm3": 0.40, "boxPerCm3": 0.04, "perPart": 10.0, "queueDays": 5.0},
    "sla": {"materialFactor": 1.3, "machinePerHour": 5.0, "layerMm": 0.05, "secondsPerLayer": 9.0,
            "perPart": 15.0, "queueDays": 3.0, "hoursPerDay": 20.0},
    "dlp": {"materialFactor": 1.3, "machinePerHour": 5.0, "layerMm": 0.05, "secondsPerLayer": 5.0,
            "perPart": 15.0, "queueDays": 3.0, "hoursPerDay": 20.0},
    "jetting": {"materialFactor": 1.6, "machinePerHour": 12.0, "layerMm": 0.03, "secondsPerLayer": 9.0,
                "perPart": 15.0, "queueDays": 5.0, "hoursPerDay": 20.0},
    "volumetric": {"materialFactor": 1.0, "machinePerHour": 20.0, "secondsPerPart": 120.0,
                   "perPart": 15.0, "queueDays": 5.0, "hoursPerDay": 16.0},
    "lpbf": {"materialFactor": 1.3, "machinePerHour": 60.0, "meltCm3PerHour": 18.0, "layerMm": 0.04,
             "recoatSeconds": 8.0, "buildSetup": 150.0, "postPerPart": 80.0, "queueDays": 10.0,
             "hoursPerDay": 22.0,
             # block and lattice supports scan at ~25% of solid; they are cut
             # and ground off welded metal, ~1 cm^2 a minute at $60/h, and the
             # downward face is left rough (Ra 15-25 um) to finish
             "supportDensity": 0.25, "supportRemovalPerCm2": 1.0},
    "cast": {"tooling": 900.0, "materialFactor": 2.0, "perPart": 25.0, "interfaceMachining": 30.0,
             "queueDays": 25.0, "hoursPerDay": 8.0, "hoursPerPart": 0.5},
    "milled": {"programming": 180.0, "setupPerSide": 45.0, "stockMarginMm": 3.0,
               "roughCm3PerMinute": 8.0, "finishCm2PerMinute": 3.0,
               "machinePerHour": {"2.5": 70.0, "3": 80.0, "5": 120.0},
               "queueDays": 6.0, "hoursPerDay": 16.0},
    # setup 285 $: the middle of what the "moulded-uk" and "housing" tables charge an order beyond the mould (128 to
    # 452 $); fill 2 s, opening and ejection 5 s, cooling 20% over plain conduction ("press", "diffusivity")
    "moulded": {"mould": 7000.0, "mouldPerRootCm3": 305.0, "perSlide": 4950.0, "setup": 285.0,
                "materialFactor": 1.1, "machinePerHour": 44.0, "machinePerHourPerTon": 0.061, "cavityMPa": 50.0,
                "fillSeconds": 2.0, "openSeconds": 5.0, "coolingFactor": 1.2, "queueDays": 45.0, "hoursPerDay": 20.0},
    "sheet": {"setup": 0.0, "setupShare": 2.29, "bendSetup": 11.3, "nextBendSetup": 0.55, "perDm2": 1.81,
              "cutPerMetre": 1.06, "perCut": 0.076, "firstBend": 3.47, "nextBend": 1.74, "materialFactor": 1.09,
              "queueDays": 6.0},
}
# the same work bought from an overseas shop, before freight and duty (see the docstring)
OVERSEAS = {
    "moulded": {"mould": 3400.0},
    "sheet": {"setup": 22.5, "setupShare": 0.0, "bendSetup": 6.8, "nextBendSetup": 0.32, "perDm2": 0.0,
              "cutPerMetre": 0.30, "perCut": 0.05, "firstBend": 0.83, "nextBend": 0.42},
    "materialPrice": {"crs": 0.8, "5052-h32": 3.0},
}
# per-method melt rate where the alloy differs much from AlSi10Mg (cm^3/h)
_LPBF_MELT = {"ti64": 8.0, "316l": 6.0, "in625": 5.0, "15-5ph": 6.0}


def resin_family(material: str) -> str:
    """'pa66-gf30' -> 'nylon-gf': the row of RESIN a resin's name falls in."""
    from .dfm_process import RESIN_NAMES
    name = str(material).lower()
    head = name.split("-")[0]
    head = RESIN_NAMES.get(head, head)
    if "-gf" in name and head + "-gf" in RESIN:
        head += "-gf"
    if head not in RESIN:
        raise ValueError(f"no moulding figures for {material!r}; known: {', '.join(RESIN)}")
    return head


def cooling(material: str, wall: float) -> float:
    """Seconds for the middle of a `wall` mm thick wall to fall to the resin's ejection temperature, both faces at the
    mould's: the first term of conduction through a slab, s^2 / (pi^2 a) ln(4/pi (melt - mould) / (eject - mould))."""
    _, melt, mould, eject, a, _ = RESIN[resin_family(material)]
    return wall ** 2 / (math.pi ** 2 * a) * math.log(4 / math.pi * (melt - mould) / (eject - mould))


def method_family(method: str) -> str:
    """'milled-3axis' -> 'milled'; a process name stays itself."""
    m = str(method).lower()
    return "milled" if m.startswith("milled") or m.startswith("mill") else m


def _rates(family: str, rates: dict | None) -> dict:
    r = copy.deepcopy(RATES[family])
    for k, v in ((rates or {}).get(family) or {}).items():
        if k == "machinePerHour" and isinstance(r.get(k), dict) and isinstance(v, (int, float)):
            r[k] = {a: float(v) for a in r[k]}
        elif isinstance(r.get(k), dict) and isinstance(v, dict):
            r[k].update(v)
        else:
            r[k] = v
    return r


def _price(material: str, rates: dict | None) -> float:
    over = (rates or {}).get("materialPrice") or {}
    if material in over:
        return float(over[material])
    if material in MATERIAL_PRICE:
        return float(MATERIAL_PRICE[material])
    base = material.split("-custom")[0]
    return float(over.get(base, MATERIAL_PRICE.get(base, 50.0)))


def _geometry(mesh, build=None) -> dict:
    """Volume (cm^3), surface (cm^2), bounding box (mm, cm^3) and height
    along the build direction (mm)."""
    lo, hi = mesh.bounds
    ext = np.asarray(hi) - np.asarray(lo)
    vol = float(abs(mesh.volume)) / 1000.0
    if build is None:
        height = float(ext[2])
    else:
        if isinstance(build, (tuple, list)) and len(build) == 2 and not isinstance(build[0], (list, tuple)):
            d = np.zeros(3)
            d[int(build[0])] = float(build[1])
        else:
            d = np.asarray(build, float)
        d = d / (np.linalg.norm(d) or 1.0)
        h = np.asarray(mesh.vertices) @ d
        height = float(h.max() - h.min())
    return {"volume": vol, "surface": float(mesh.area) / 100.0, "extent": ext.tolist(),
            "box": float(np.prod(ext)) / 1000.0, "height": height}


def estimate(method: str, material: str, mesh=None, *, mass: float | None = None, quantity: int = 1,
             build=None, milling_sides: int = 1, milling_axes: float = 3, print_seconds: float | None = None,
             rates: dict | None = None, geometry: dict | None = None, machining: dict | None = None,
             support: dict | None = None, moulding: dict | None = None, blank: dict | None = None) -> dict:
    """{"unitCost", "orderCost", "fixedCost", "machineHours", "leadDays",
    "breakdown", ...} for `quantity` parts of `mesh` made by `method` in
    `material`. `mass` (g) is the verified mass; `print_seconds` the
    slicer's print time when there is one (FDM); `machining` the
    outcome's manufacture.machining_report (milled), whose cutter-path
    minutes and set-ups replace the volume/area estimate; `support`
    ({"volume": mm^3, "area": mm^2}, printcheck's supportVolume and
    supportArea) the part's own supports (fdm, lpbf), which replace the flat
    allowance for them. `moulding` ({wall, projectedCm2, envelopeCm3, slides})
    and `blank` ({areaCm2, cutMm, insideCuts, bends}) say what a moulded and a
    sheet part ask of the shop (routes.py measures both)."""
    fam = method_family(method)
    if fam == "milled" and str(method).lower().startswith("milled-"):
        milling_axes = float(str(method).lower()[7:].replace("axis", "") or milling_axes)
    if fam not in RATES:
        raise ValueError(f"no cost model for {method!r}; known: {sorted(RATES)}")
    q = max(1, int(quantity))
    r = _rates(fam, rates)
    g = geometry or _geometry(mesh, build)
    kg = (mass if mass is not None else g["volume"]) / 1000.0
    if fam == "moulded" and material not in ((rates or {}).get("materialPrice") or {}):
        price = RESIN[resin_family(material)][0]            # pellets, not filament of the same name
    else:
        price = _price(material, rates)
    fixed = 0.0
    parts = {}
    hours = 0.0
    note = None
    sup_cm3 = sup_cm2 = 0.0
    if support is not None and fam in ("fdm", "lpbf"):
        # the part's own supports in place of the flat allowance
        r["materialFactor"] = 1.0
        sup_cm3 = float(support.get("volume") or 0.0) / 1000.0 * r["supportDensity"]
        sup_cm2 = float(support.get("area") or 0.0) / 100.0
    if fam == "fdm":
        if print_seconds:
            hours = print_seconds / 3600.0
            note = "printer hours from the slicer"
        else:
            hours = (g["volume"] + sup_cm3) / r["depositionCm3PerHour"] + r["hoursPer10mmHeight"] * g["height"] / 10.0
            note = "printer hours estimated (no slicer run): solid deposition rate and height"
        parts = {"material": kg * r["materialFactor"] * price, "machine": hours * r["machinePerHour"],
                 "handling": r["perPart"]}
    elif fam in ("sls", "mjf"):
        parts = {"powder": g["volume"] * r["partPerCm3"], "buildShare": g["box"] * r["boxPerCm3"],
                 "handling": r["perPart"]}
        note = "built in a shared batch: lead time is the bureau's queue"
    elif fam in ("sla", "dlp", "jetting"):
        hours = g["height"] / r["layerMm"] * r["secondsPerLayer"] / 3600.0
        parts = {"material": g["volume"] * r["materialFactor"] * price / 1000.0 * _density_cm3(mass, g),
                 "machine": hours * r["machinePerHour"], "handling": r["perPart"]}
    elif fam == "volumetric":
        hours = r["secondsPerPart"] / 3600.0
        parts = {"material": g["volume"] * price / 1000.0 * _density_cm3(mass, g),
                 "machine": hours * r["machinePerHour"], "handling": r["perPart"]}
    elif fam == "lpbf":
        melt = (rates or {}).get("lpbf", {}).get("meltCm3PerHour") or _LPBF_MELT.get(material, r["meltCm3PerHour"])
        hours = ((g["volume"] * r["materialFactor"] + sup_cm3) / melt
                 + g["height"] / r["layerMm"] * r["recoatSeconds"] / 3600.0)
        fixed = r["buildSetup"]
        parts = {"powder": kg * r["materialFactor"] * price, "machine": hours * r["machinePerHour"],
                 "postProcessing": r["postPerPart"]}
        note = "recoating is paid per build; parts sharing a plate share it (counted once per order here)"
    elif fam == "cast":
        fixed = r["tooling"]
        hours = r["hoursPerPart"]
        parts = {"metal": kg * r["materialFactor"] * price, "foundry": r["perPart"],
                 "interfaceMachining": r["interfaceMachining"]}
        note = "tooling (pattern, core boxes) is paid once per order"
    elif fam == "moulded":
        if moulding is None:
            raise ValueError("a moulded part's cost needs its wall, projected area and envelope (`moulding`)")
        tons = r["cavityMPa"] * moulding["projectedCm2"] * 100.0 / 8896.0
        cycle = r["fillSeconds"] + r["coolingFactor"] * cooling(material, moulding["wall"]) + r["openSeconds"]
        hours = cycle / 3600.0
        mould = (r["mould"] + r["mouldPerRootCm3"] * math.sqrt(moulding["envelopeCm3"])
                 + r["perSlide"] * moulding.get("slides", 0))
        moulds = math.ceil(q / RESIN[resin_family(material)][5])
        fixed = mould * moulds + r["setup"]
        parts = {"resin": kg * r["materialFactor"] * price,
                 "press": hours * (r["machinePerHour"] + r["machinePerHourPerTon"] * tons)}
        note = (f"{moulds} steel mould(s) at ${mould:,.0f}, one cavity, {cycle:.0f} s a shot, "
                f"{tons:.0f} tons; the mould and a set-up are paid once per order")
    elif fam == "sheet":
        if blank is None:
            raise ValueError("a sheet part's cost needs its blank (`blank`)")
        n = int(blank["bends"])
        parts = {"metal": kg * r["materialFactor"] * price, "handling": blank["areaCm2"] / 100.0 * r["perDm2"],
                 "cutting": blank["cutMm"] / 1000.0 * r["cutPerMetre"] + blank["insideCuts"] * r["perCut"],
                 "bending": (r["firstBend"] + (n - 1) * r["nextBend"]) if n else 0.0}
        fixed = r["setup"] + r["setupShare"] * sum(parts.values()) + (
            r["bendSetup"] + (n - 1) * r["nextBendSetup"] if n else 0.0)
        note = f"laser cut and bent, {n} bend(s); set-up paid once per order"
        if blank.get("beads"):
            note += "; the beads' forming tool is not priced"
    elif fam == "milled":
        m = float(r["stockMarginMm"])
        ext = np.asarray(g["extent"], float) + 2.0 * m
        stock_cm3 = float(np.prod(ext)) / 1000.0
        density = (mass / g["volume"]) if mass and g["volume"] > 0 else 2.7
        removed = max(0.0, stock_cm3 - g["volume"])
        hours = removed / r["roughCm3PerMinute"] / 60.0 + g["surface"] / r["finishCm2PerMinute"] / 60.0
        if machining and (machining.get("minutes") or {}).get("total") is not None:
            hours = float(machining["minutes"]["total"]) / 60.0
            milling_sides = int(machining.get("setups") or milling_sides)
        key = "2.5" if float(milling_axes) == 2.5 else str(int(float(milling_axes)))
        rate = r["machinePerHour"][key] if isinstance(r["machinePerHour"], dict) else float(r["machinePerHour"])
        fixed = r["programming"] + r["setupPerSide"] * max(1, int(milling_sides))
        parts = {"stock": stock_cm3 * density / 1000.0 * price, "machine": hours * rate}
        note = (f"stock {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm; programming and {milling_sides} "
                "fixture set-up(s) paid once per order")
        if machining and (machining.get("minutes") or {}).get("total") is not None:
            note += "; machine hours and set-ups from the part's machining report (cutter reach per direction)"
        if float(milling_axes) == 5:
            note += "; 5-axis reaches every side from 2 set-ups (3+2 positioning)"
    if support is not None and fam in ("fdm", "lpbf"):
        density = (mass / g["volume"]) if mass and g["volume"] > 0 else 1.0
        parts["supportMaterial"] = sup_cm3 * density / 1000.0 * price
        parts["supportRemoval"] = sup_cm2 * r["supportRemovalPerCm2"]
    unit_var = float(sum(parts.values()))
    order = unit_var * q + fixed
    lead = float(r["queueDays"]) + hours * q / float(r.get("hoursPerDay", 24.0))
    out = {
        "method": method, "material": material, "quantity": q,
        "unitCost": round(order / q, 2), "orderCost": round(order, 2), "fixedCost": round(fixed, 2),
        "machineHours": round(hours, 3) if hours else None,
        "leadDays": round(lead, 1),
        "breakdown": {k: round(float(v), 2) for k, v in parts.items()},
        "materialPricePerKg": price,
        "geometry": {k: (round(v, 2) if isinstance(v, float) else [round(x, 1) for x in v]) for k, v in g.items()},
    }
    if note:
        out["note"] = note
    return out


def _density_cm3(mass, g) -> float:
    """g/cm^3 of the part (resin priced by kg ~ litre)."""
    if mass and g["volume"] > 0:
        return mass / g["volume"]
    return 1.15


def crossover(rows: list[dict], quantities=(1, 10, 100, 1000, 10000, 100000)) -> list[dict]:
    """Which method is cheapest at each quantity, from estimate() rows that
    carry fixedCost and orderCost at quantity 1 (unit cost scales linearly
    above the fixed part)."""
    out = []
    for q in quantities:
        best = None
        for row in rows:
            fixed = row["fixedCost"]
            var = row["orderCost"] - fixed
            unit = (var * q + fixed) / q
            # (a worn-out mould is not bought again here: 300000 shots or more)
            if best is None or unit < best[1]:
                best = (row, unit)
        if best:
            out.append({"quantity": q, "route": best[0].get("route"), "unitCost": round(best[1], 2)})
    return out


def switches(rows: list[dict]) -> list[dict]:
    """Where the cheapest route changes: [{"from": quantity, "route", "unitCost"}], from one part up. Each route's
    order is a fixed sum and a price per part, so the next one to take over is the one with a lower price per part
    whose line crosses soonest."""
    line = {r["route"]: (float(r["fixedCost"]), float(r["orderCost"]) - float(r["fixedCost"])) for r in rows}
    if not line:
        return []
    q, out = 1, []
    now = min(line, key=lambda k: (sum(line[k]), line[k][1]))
    while True:
        f, v = line[now]
        out.append({"from": q, "route": now, "unitCost": round(v + f / q, 2)})
        later = [((g - f) / (v - w), w, k) for k, (g, w) in line.items() if w < v - 1e-12]
        if not later:
            return out
        at, _, now = min(later)
        at = max(q, math.floor(at) + 1)
        if at == q:
            out.pop()
        q = at
