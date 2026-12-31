"""
Tolerance stack-up: what a gap across several parts comes out as.

fits.py reads one hole against one mating part. A gap that several parts'
dimensions add up to (a link between two carriers, a lid over a board on
standoffs) moves with every one of them. This module takes the chain,

    gap = sum_i s_i x_i        s_i = direction x sensitivity

with a tolerance on each dimension x_i, and reads it three ways:

  worst   every dimension at its limit against the gap: mean +- sum |s_i| t_i.
          No probability in it; it is a bound whatever moves together.
  rss     root sum square: mean +- sqrt(sum (s_i t_i)^2), for dimensions that
          vary independently.
  Monte Carlo  each dimension drawn from its distribution: the spread, and the
          share of assemblies outside the limits, with its sampling error.

    python -m loadpath tolstack chain.json        (format: docs/TOLERANCES.md)

Contributors are ranked by their share of the gap's variance, s_i sd_i cov /
var, which adds to 1. Dimensions made together (`group`: the same printer's
scale error) move together: their s_i t_i add with sign before the squares, so
a pair on opposite sides of the gap cancels and a pair on one side does not.

Where a tolerance comes from, per link, and the report repeats it as `source`:
  tol             given (mm), with the `source` you name; unnamed is flagged
  standard        "ISO 2768-f/m/c" linear dimensions (the table below), or
                  "IT5".."IT11" of ISO 286 (fits._it)
  process         feature "hole": the process's hole bias and band
                  (fits.HOLES, or the study material's calibrated card);
                  feature "length" (default): the material's typical accuracy
                  for that process (dfm_reference.MATERIALS), ISO 2768-m if
                  milled, the CT9 band of fits.HOLES if cast. No sourced value
                  is an error, never a guess.

Assumptions: the chain is linear (an angle enters by its lever arm as the
`sensitivity`); parts are rigid; a tolerance is three standard deviations of a
centred normal unless `cp` or `distribution` says otherwise, so a normal draw
passes its limit 0.27% of the time. The design-guide bands are not measured
distributions: measure a few parts and give `tol` and `cp` to do better.

Checked against closed forms in tests/test_tolstack.py: worst case and RSS by
hand, the uniform pair's triangular tail, the normal tail, and correlated sums.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .fits import HOLES, _bias, _it, _process_of

__all__ = ["stack_up", "run_tolstack", "read_faces", "ISO_2768"]

# ISO 2768-1:1989 table 1, linear dimensions: +- mm by nominal size, "over" the
# first number "up to and including" the second (0.5 to 3 mm is the first step)
_2768_STEPS = (3, 6, 30, 120, 400, 1000, 2000)
ISO_2768 = {"f": (0.05, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5),
            "m": (0.1, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2),
            "c": (0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0)}
# standard deviations in one half-width t, for a distribution bounded at +-t
_SD = {"uniform": 1 / math.sqrt(3), "triangular": 1 / math.sqrt(6)}
_CHAIN_KEYS = {"name", "note", "assembly", "axis", "gap", "goal", "links", "defaults", "samples", "seed"}
_TOL_KEYS = ("tol", "standard", "process")
_LINK_KEYS = {"id", "nominal", "direction", "sensitivity", "part", "planes", "tol", "source", "standard", "process",
              "material", "feature", "orientation", "distribution", "cp", "group", "note"}
_DEFAULT_KEYS = {"tol", "source", "standard", "process", "material", "feature", "orientation", "distribution", "cp", "group"}
FACE_TOL = 0.01          # mm: a named face must sit this close to the coordinate given (coordinates are typed to 0.01)


def _unknown(d, allowed, what):
    if not isinstance(d, dict):
        raise ValueError(f"{what} must be an object")
    bad = sorted(set(d) - allowed)
    if bad:
        raise ValueError(f"{what}: unknown {', '.join(bad)}; it takes {', '.join(sorted(allowed))}")


def _num(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{what} must be a finite number, got {v!r}")
    return float(v)


def _standard(name, size):
    """(+- mm, source) of a linear dimension of `size` mm."""
    s = str(name).upper().replace(" ", "").replace("-", "")
    if s.startswith("ISO2768") and s[7:].lower() in ISO_2768:
        cls = s[7:].lower()
        if not 0.5 <= size <= _2768_STEPS[-1]:
            raise ValueError(f"ISO 2768-1 covers 0.5 to {_2768_STEPS[-1]} mm, not {size:g} mm: give tol")
        k = next(i for i, hi in enumerate(_2768_STEPS) if size <= hi)
        return ISO_2768[cls][k], f"ISO 2768-1 class {cls}, {size:g} mm"
    if s.startswith("IT") and s[2:].isdigit() and 5 <= int(s[2:]) <= 11:
        if not 0 < size <= 500:
            raise ValueError(f"ISO 286's IT grades here cover sizes to 500 mm, not {size:g} mm: give tol")
        return 0.5 * float(_it(int(s[2:]), size)[0]), f"ISO 286 {s}, {size:g} mm, centred (fits._it)"
    raise ValueError(f"standard must be 'ISO 2768-f', '-m', '-c' or 'IT5' to 'IT11', got {name!r}")


def _from_process(k, size):
    """(bias, +- mm, source) of a dimension made by the link's process."""
    feature = k.get("feature", "length")
    if feature not in ("length", "hole"):
        raise ValueError("feature must be 'length' or 'hole'")
    p = k["process"]
    kind = str(p.get("type", "") if isinstance(p, dict) else p).lower()
    if kind not in HOLES:
        raise ValueError(f"process must be one of {', '.join(HOLES)}, got {kind!r}")
    material = k.get("material")
    if feature == "hole":
        study = {"process": p, "material": material}
        if kind == "milled":
            study = {"milling": {}}
        elif kind == "cast":
            study = {"casting": {}}
        holes = _process_of(study)[2]
        orient = k.get("orientation", "unknown")
        if orient not in ("along", "across", "unknown"):
            raise ValueError("orientation (the hole's axis to the build direction) must be 'along', 'across' or 'unknown'")
        z = np.array([0.0, 0, 1])
        axis = np.array([1.0, 0, 0]) if orient == "across" else z
        bias, tol, _ = _bias(holes, axis, None if orient == "unknown" else z, size)
        how = "calibrated process values" if holes.get("calibrated") else "design guide, fits.HOLES"
        return float(bias), float(tol), f"{kind} hole {orient} the build ({how})"
    if kind == "milled":
        return (0.0, *_standard("ISO 2768-m", size))
    if kind == "cast":
        return 0.0, HOLES["cast"]["tol"] + HOLES["cast"]["tolPerMm"] * size, "cast, about ISO 8062 CT9 (fits.HOLES)"
    from .dfm_reference import material_entry

    entry = material_entry(material, kind) if material else None
    if not entry or not entry.get("accuracy"):
        raise ValueError(f"no sourced accuracy for a length in {material or 'an unnamed material'} by {kind} "
                         "(dfm_reference.MATERIALS): name the material, or give tol and its source")
    return 0.0, float(entry["accuracy"]), f"typical accuracy, {entry['name']} by {kind} (dfm_reference.MATERIALS)"


# --- the assembly ----------------------------------------------------------

def read_faces(path, axis, names) -> dict:
    """{part name: [the coordinates along `axis` of its flat faces square to
    it, one list per placement]} for the named parts of a STEP assembly."""
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Surface
    except ImportError:
        raise ValueError("reading the assembly's faces needs OpenCascade: pip install 'loadpath[step]', or leave out "
                         "assembly to use the planes as given") from None
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .stepparts import choose, parts_in

    parts = parts_in(path)
    out = {}
    for name in names:
        part = choose(parts, name, os.path.basename(str(path)))[0]
        out[name] = []
        for shape in (part.shape, *part.others):
            at = set()
            ex = TopExp_Explorer(shape, TopAbs_FACE)
            while ex.More():
                a = BRepAdaptor_Surface(TopoDS.Face(ex.Current()))
                if a.GetType() == GeomAbs_Plane:
                    ax = a.Plane().Axis()
                    n = np.array([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
                    p = ax.Location()
                    if abs(float(n @ axis)) > 1 - 1e-8:
                        at.add(round(float(np.array([p.X(), p.Y(), p.Z()]) @ axis), 6))
                ex.Next()
            out[name].append(sorted(at))
    return out


def _axis(a):
    if isinstance(a, str) and a.lower().lstrip("+") in ("x", "y", "z"):
        v = np.zeros(3)
        v["xyz".index(a.lower().lstrip("+"))] = 1.0
        return v
    v = np.asarray(a, float) if isinstance(a, (list, tuple)) else np.zeros(0)
    if v.shape != (3,) or not np.linalg.norm(v) > 0:
        raise ValueError("axis must be 'x', 'y', 'z' or a direction [x, y, z]")
    return v / np.linalg.norm(v)


def _walk(links, chain, base_dir, read):
    """The links given by `planes` ([from, to] along the axis): each one's
    nominal and direction, checked to meet the next (a jump between two links
    is a dimension left out), and against the assembly's faces."""
    walked = [k for k in links if k.get("planes") is not None]
    if not walked:
        if chain.get("assembly"):
            raise ValueError("assembly is named but no link gives planes to read on it")
        return None
    if len(walked) != len(links):
        raise ValueError("give planes on every link or on none: a chain walked face to face has no gaps in it")
    for k in links:
        if "nominal" in k or "direction" in k or "sensitivity" in k:
            raise ValueError(f"link {k['id']!r}: planes set the nominal and direction; leave out nominal, direction, sensitivity")
        p = k["planes"]
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"link {k['id']!r}: planes is [from, to], mm along the axis")
        k["planes"] = p = [_num(v, f"link {k['id']!r} planes") for v in p]
        k["nominal"], k["direction"] = abs(p[1] - p[0]), 1 if p[1] >= p[0] else -1
    for a, b in zip(links, links[1:]):
        if abs(a["planes"][1] - b["planes"][0]) > FACE_TOL:
            raise ValueError(f"the chain jumps from {a['id']!r} at {a['planes'][1]:g} to {b['id']!r} at "
                             f"{b['planes'][0]:g}: a dimension is missing between them")
    if not chain.get("assembly"):
        return None
    missing = [k["id"] for k in links if not k.get("part")]
    if missing:
        raise ValueError(f"links {', '.join(missing)} name no part of the assembly")
    path = os.path.join(base_dir or "", os.path.expanduser(str(chain["assembly"])))
    faces = read(path, _axis(chain.get("axis", "z")), sorted({k["part"] for k in links}))
    for k in links:
        placed = faces[k["part"]]
        if not any(all(any(abs(z - v) <= FACE_TOL for v in at) for z in k["planes"]) for at in placed):
            raise ValueError(f"link {k['id']!r}: no placement of {k['part']!r} has flat faces at both "
                             f"{k['planes'][0]:g} and {k['planes'][1]:g}; it has {placed[:4]}")
    return {"file": os.path.basename(path), "facesChecked": 2 * len(links)}


# --- the chain -------------------------------------------------------------

def _resolve(k):
    """The link's tolerance as mean, half-width, standard deviation, source."""
    what = f"link {k['id']!r}"
    nominal = _num(k.get("nominal"), f"{what} nominal")
    given = [t for t in _TOL_KEYS if k.get(t) is not None]
    if len(given) != 1:
        raise ValueError(f"{what}: give one of tol, standard or process (it has {', '.join(given) or 'none'})")
    bias, sourced = 0.0, True
    try:
        if given[0] == "tol":
            t = k["tol"]
            if isinstance(t, (list, tuple)):
                if len(t) != 2:
                    raise ValueError("tol is +- mm, or [lower, upper] deviations")
                lo, hi = _num(t[0], "tol"), _num(t[1], "tol")
                if lo > hi:
                    raise ValueError("tol [lower, upper] has lower over upper")
            else:
                hi = _num(t, "tol")
                lo = -hi
                if hi < 0:
                    raise ValueError("tol must not be negative")
            bias, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            sourced = bool(k.get("source"))
            src = k.get("source") or "given, no source named"
        elif given[0] == "standard":
            half, src = _standard(k["standard"], abs(nominal))
        else:
            bias, half, src = _from_process(k, abs(nominal))
    except ValueError as exc:
        raise ValueError(f"{what}: {exc}") from None
    dist = k.get("distribution", "normal")
    if dist == "normal":
        cp = _num(k.get("cp", 1.0), f"{what} cp")
        if cp <= 0:
            raise ValueError(f"{what}: cp must be positive")
        sd = half / (3.0 * cp)
    elif dist in _SD:
        if k.get("cp") is not None:
            raise ValueError(f"{what}: cp is for a normal distribution, not {dist}")
        sd = half * _SD[dist]
    else:
        raise ValueError(f"{what}: distribution must be normal, uniform or triangular, got {dist!r}")
    d = k.get("direction", 1)
    if isinstance(d, bool) or d not in (1, -1):
        raise ValueError(f"{what}: direction must be 1 (opens the gap) or -1 (closes it)")
    s = d * _num(k.get("sensitivity", 1.0), f"{what} sensitivity")
    return {"id": k["id"], "nominal": nominal, "bias": bias, "tol": half, "sd": sd, "s": s, "dist": dist,
            "group": k.get("group"), "source": src, "sourced": sourced}


def _move(lo, hi, gmin, gmax):
    """How far to move the nominal gap so [lo, hi] is inside the limits (mm,
    0 when it is), or None when the band is wider than they are."""
    d = max(gmin - lo, 0.0) if gmin is not None else 0.0
    if gmax is not None and hi + d > gmax:
        d = gmax - hi
        if gmin is not None and lo + d < gmin - 1e-12:
            return None
    return d


def _phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def stack_up(chain: dict, base_dir: str | None = None, read=read_faces) -> dict:
    """The chain's report (docs/TOLERANCES.md): `worst`, `rss`,
    `monteCarlo`, `contributors` ranked, and the verdict against `gap`."""
    _unknown(chain, _CHAIN_KEYS, "the chain")
    defaults = chain.get("defaults") or {}
    _unknown(defaults, _DEFAULT_KEYS, "defaults")
    if sum(defaults.get(t) is not None for t in _TOL_KEYS) > 1:
        raise ValueError("defaults: give one of tol, standard or process")
    if not isinstance(chain.get("links"), list) or not chain["links"]:
        raise ValueError("links must be a list of at least one dimension")
    links = []
    for i, k in enumerate(chain["links"]):
        _unknown(k, _LINK_KEYS, f"links[{i}]")
        base = dict(defaults)
        if any(k.get(t) is not None for t in _TOL_KEYS):      # its own tolerance replaces the default one whole
            for t in (*_TOL_KEYS, "source", "material", "feature", "orientation"):
                if t in base and not (t == "material" and k.get("process") is not None):
                    del base[t]
        links.append({"id": f"link{i + 1}", **base, **k})
    ids = [k["id"] for k in links]
    if len(set(ids)) != len(ids):
        raise ValueError("two links have the same id")
    gap = chain.get("gap") or {}
    _unknown(gap, {"min", "max"}, "gap")
    gmin, gmax = (None if gap.get(m) is None else _num(gap[m], f"gap.{m}") for m in ("min", "max"))
    if gmin is not None and gmax is not None and gmin > gmax:
        raise ValueError("gap.min is over gap.max")
    goal = chain.get("goal", "rss")
    if goal not in ("rss", "worst"):
        raise ValueError("goal must be 'rss' or 'worst'")
    n, seed = chain.get("samples", 200_000), chain.get("seed", 0)
    if isinstance(n, bool) or not isinstance(n, int) or not 1000 <= n <= 20_000_000:
        raise ValueError("samples must be a whole number from 1000 to 20000000")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a whole number, 0 or more")
    assembly = _walk(links, chain, base_dir, read)
    rows = [_resolve(k) for k in links]

    # what moves as one: a group's links share one draw, every other link has its own
    moves: dict = {}
    for i, r in enumerate(rows):
        moves.setdefault(("group", r["group"]) if r["group"] is not None else ("link", i), []).append(r)
    for (kind, g), rs in moves.items():
        if kind == "group" and len({r["dist"] for r in rs}) > 1:
            raise ValueError(f"group {g!r} moves together, so its links need one distribution")
    nominal = sum(r["s"] * r["nominal"] for r in rows)
    mean = nominal + sum(r["s"] * r["bias"] for r in rows)
    worst = sum(abs(r["s"]) * r["tol"] for r in rows)
    rss = math.sqrt(sum(sum(r["s"] * r["tol"] for r in rs) ** 2 for rs in moves.values()))
    var = sum(sum(r["s"] * r["sd"] for r in rs) ** 2 for rs in moves.values())
    sd = math.sqrt(var)

    rng = np.random.default_rng(seed)
    x = np.full(n, mean)
    for rs in moves.values():
        amp = sum(r["s"] * r["sd"] for r in rs)
        d = rs[0]["dist"]
        if amp == 0:
            continue
        # unit standard deviation, then scaled
        z = (rng.standard_normal(n) if d == "normal" else
             rng.uniform(-1, 1, n) / _SD["uniform"] if d == "uniform" else
             rng.triangular(-1, 0, 1, n) / _SD["triangular"])
        x += amp * z
    q = np.quantile(x, [0.00135, 0.5, 0.99865])
    mc = {"samples": n, "seed": seed, "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
          "meanError": sd / math.sqrt(n), "range99.73": [float(q[0]), float(q[2])], "median": float(q[1])}

    out = {"name": chain.get("name"), "nominal": nominal, "mean": mean,
           "worst": {"tol": worst, "range": [mean - worst, mean + worst]},
           "rss": {"tol": rss, "range": [mean - rss, mean + rss]}, "sd": sd, "monteCarlo": mc}
    warnings = []
    if assembly:
        out["assembly"] = assembly
    contributors = []
    for i, r in enumerate(rows):
        rs = moves[("group", r["group"]) if r["group"] is not None else ("link", i)]
        share = r["s"] * r["sd"] * sum(q_["s"] * q_["sd"] for q_ in rs) / var if var > 0 else 0.0
        row = {"id": r["id"], "nominal": r["nominal"], "sensitivity": r["s"], "bias": r["bias"], "tol": r["tol"],
               "distribution": r["dist"], "varianceShare": share,
               "worstShare": abs(r["s"]) * r["tol"] / worst if worst > 0 else 0.0, "source": r["source"]}
        if r["group"] is not None:
            row["group"] = r["group"]
        contributors.append(row)
    contributors.sort(key=lambda c: (-round(c["varianceShare"], 12), -round(c["worstShare"], 12)))
    out["contributors"] = contributors
    bare = [r["id"] for r in rows if not r["sourced"]]
    if bare:
        warnings.append(f"no source named for the tolerance of {', '.join(bare)}")

    if gmin is None and gmax is None:
        out.update(gap=None, verdict="no limits given", passes=None)
    else:
        below = int((x < gmin).sum()) if gmin is not None else 0
        above = int((x > gmax).sum()) if gmax is not None else 0
        p = (below + above) / n
        # nothing seen outside: the 95% upper bound is 3/n (the rule of three)
        mc.update(below=below / n, above=above / n, outside=p,
                  outsideError=math.sqrt(p * (1 - p) / n) if 0 < p < 1 else 3.0 / n)
        if sd > 0:
            out["outsideIfNormal"] = (_phi((gmin - mean) / sd) if gmin is not None else 0.0) + \
                                     (_phi((mean - gmax) / sd) if gmax is not None else 0.0)
        moved = {k: _move(*out[k]["range"], gmin, gmax) for k in ("worst", "rss")}
        eps = 1e-9
        ok = {k: v is not None and abs(v) <= eps for k, v in moved.items()}
        out["gap"] = {"min": gmin, "max": gmax}
        out["verdict"] = ("holds at worst case" if ok["worst"] else
                          "holds by RSS, not at worst case" if ok["rss"] else "fails by RSS")
        out["passes"] = ok[goal]
        out["goal"] = goal
        # what to change on the drawing: move the nominal gap this far, or null: only tighter tolerances do it
        out["moveNominal"] = moved
        # 0.27% is what a normal band of +-3 sd leaves out; a bounded or shifted mix can leave more than RSS says
        if ok["rss"] and p - 3 * mc["outsideError"] > 0.0027:
            warnings.append(f"RSS holds but {100 * p:.2g}% of the drawn assemblies are outside: these distributions "
                            "are wider than RSS assumes; read monteCarlo.outside")
    out["warnings"] = warnings
    return _rounded(out)


def _rounded(v):
    if isinstance(v, float):
        return float(f"{v:.6g}") if abs(v) > 1e-12 else 0.0
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_rounded(x) for x in v]
    return v


def run_tolstack(path: str, out: str | None = None) -> dict:
    """`loadpath tolstack`: the chain file's report, written to `out`; for a
    product file or an enclosure folder, every gap in it (interiorfits.py)."""
    if os.path.isdir(path):
        from .interior import load_product
        from .interiorfits import product_fits

        r = product_fits(*load_product(path))
    else:
        with open(path) as f:
            chain = json.load(f)
        base = os.path.dirname(os.path.abspath(path))
        if isinstance(chain, dict) and "components" in chain:
            from .interiorfits import product_fits

            r = product_fits(chain, base)
        else:
            r = stack_up(chain, base_dir=base)
    if out:
        with open(out, "w") as f:
            json.dump(r, f, indent=1)
    return r
