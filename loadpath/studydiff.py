"""
Study diff: what changed between two study dicts, and which pipeline stages
the change can reach, so a rerun after a small edit redoes only that.

`diff_studies(old, new)` walks two study JSON dicts and returns one `Change`
per differing leaf, with a stable path: list items that carry an `id` (else
a `name`, as load cases do) are keyed by it, not by position, so
`loads[hook].force` and `keepOut[a-pin].shape.center` survive a reorder or
an insert; items with neither are keyed by index. A list of numbers (a force,
a centre, a box corner) is one leaf, with its per-component delta.

`impact(change, study)` gives the stages of `run_study` (study.py) the change
can alter: "domain", "optimize", "mesh", "verify", "process-checks", "slice",
"buildsim", "castability". `READS` below is the one table; every row cites
the code that reads the key. A key the table does not list reaches every
stage, so an unknown edit is never reported as free.

`uniform_load_scale(old, new)` reports a pure uniform load scaling. The
verification is linear elastic (recall.py), so every stress and deflection
rescales exactly by the factor and the safety factor by its inverse: a
margin is known without a solve.

Assumed: a stage that reads a key also sees everything downstream of it (a
different domain means a different part, so mesh, verify and the checks on
the delivered mesh all rerun); `_DOWNSTREAM` says which. Checked against the
code by reading it, and by tests/test_studydiff.py on the shipped cases.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

__all__ = ["Change", "STAGES", "READS", "diff_studies", "impact", "impact_of", "uniform_load_scale",
           "LoadScale"]

# run_study's order (study.py run_study: _run_restarts / _run_auto, then
# _process_checks, _slice, _build_sim, _castability on the delivered outcome)
STAGES = ("domain", "optimize", "mesh", "verify", "process-checks", "slice", "buildsim", "castability")
_ALL = frozenset(STAGES)


@dataclass(frozen=True)
class Change:
    path: str
    kind: str                 # "added" | "removed" | "changed"
    old: Any = None
    new: Any = None
    delta: Any = None         # new - old: a number, or a list for a list of numbers; else None

    def __str__(self):
        d = "" if self.delta is None else f"  (delta {self.delta})"
        return f"{self.kind} {self.path}: {self.old!r} -> {self.new!r}{d}"


# --- diff ------------------------------------------------------------------

def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _numlist(v):
    return isinstance(v, list) and bool(v) and all(_num(x) for x in v)


def _key(item, i):
    if isinstance(item, dict):
        for f in ("id", "name"):
            if isinstance(item.get(f), (str, int)) and not isinstance(item.get(f), bool):
                return str(item[f])
    return None


def _item_keys(seq):
    """Keys of a list's items: id/name when every item has a distinct one among those that have one,
    else the index for all (a duplicate would make two paths collide)."""
    keys = [_key(it, i) for i, it in enumerate(seq)]
    named = [k for k in keys if k is not None]
    if len(set(named)) != len(named):
        return [str(i) for i in range(len(seq))]
    return [k if k is not None else str(i) for i, k in enumerate(keys)]


def _delta(old, new):
    if _num(old) and _num(new):
        return new - old
    if _numlist(old) and _numlist(new) and len(old) == len(new):
        return [b - a for a, b in zip(old, new)]
    return None


def _same(a, b):
    """Equal, with True not equal to 1 (== alone says it is) and 2 equal to 2.0."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _walk(old, new, path, out):
    if _same(old, new):
        return
    if isinstance(old, dict) and isinstance(new, dict):
        for k in old:
            p = f"{path}.{k}" if path else str(k)
            if k not in new:
                out.append(Change(p, "removed", old=old[k]))
            else:
                _walk(old[k], new[k], p, out)
        for k in new:
            if k not in old:
                out.append(Change(f"{path}.{k}" if path else str(k), "added", new=new[k]))
        return
    if isinstance(old, list) and isinstance(new, list) and not (_numlist(old) and _numlist(new)) \
            and any(isinstance(x, (dict, list)) for x in old + new):
        ko, kn = _item_keys(old), _item_keys(new)
        # a list that mixes keyed and index items is keyed by index throughout when the id sets differ in kind
        by_o, by_n = dict(zip(ko, old)), dict(zip(kn, new))
        for k in ko:
            p = f"{path}[{k}]"
            if k not in by_n:
                out.append(Change(p, "removed", old=by_o[k]))
            else:
                _walk(by_o[k], by_n[k], p, out)
        for k in kn:
            if k not in by_o:
                out.append(Change(f"{path}[{k}]", "added", new=by_n[k]))
        return
    out.append(Change(path, "changed", old=old, new=new, delta=_delta(old, new)))


def diff_studies(old: dict, new: dict) -> list[Change]:
    """Every leaf that differs between two study dicts (see the module docstring for paths).
    Equal studies give []. An integer 2 and a float 2.0 are equal; True and 1 are not."""
    out: list[Change] = []
    _walk(old, new, "", out)
    return out


# --- impact ----------------------------------------------------------------

# Which stages read each study key directly. Keys are the path with list keys
# removed ("loads[hook].force" -> "loads.force"); the longest listed prefix
# wins. Citations are loadpath/ files at the time of writing.
#
#   spec.study_from_dict (spec.py:2182) turns the dict into the Study the stages read.
#   domain   = domain.build_domain: design_space/preserve/keep_out/supports/load_cases/symmetry
#              (domain.py:1290-1500, 661-930), gravity and material.density (919-921, 406-483),
#              cells from pitch / max_elements / goal volume fraction (domain.py:145-175),
#              min_member (1683), feel/cooling (1717); fasteners, stock, fuses, shroud, skin
#              and fits expand into those regions inside study_from_dict.
#   optimize = study._search / simp.optimize: _making (study.py:247: print_direction, extrusion,
#              access, pattern, max_member, min_hole, drains, one_piece), max_iterations,
#              goal and material (the fraction search compares margins, study.py:485),
#              durability (_durability_drives 412), vibration, aero, mass_properties
#              (study.py:407-540), cast_feed (castfeed.py), build_sim warp terms (study.py:2104,2987),
#              pitchStarts (study.py:1384), filter radius from min_member (simp.py:1128).
#   mesh     = reconstruct (reconstruct.py:2385 the `mesh` block; access, min_member; 2409
#              resolution.keepThinMembers), and study._round_hotspots (study.py:444).
#   verify   = verify.verify_part: load_cases, material, goal, process, thermal, print_direction,
#              shells, inertia_relief, impact_scale (verify.py usage), resolution.cutCells (verify.py:1001).
#   process-checks = study._process_checks (1740): process, material, preserve.
#   slice    = study._slice (1787): slicer options, process.build, print_direction, study.name (file names).
#   buildsim = study._build_sim (1635): build_sim, process.build, print_direction.
#   castability = study._castability (1612): foundry (the `casting` block).
_D, _O, _M, _V, _P, _S, _B, _C = STAGES
READS: dict[str, frozenset] = {
    # nothing in run_study reads these: labels, the eval's expectations, and the
    # blocks only build.py / explore.py / the separate commands read
    "description": frozenset(), "expect": frozenset(), "interfaces": frozenset(), "components": frozenset(),
    "assert": frozenset(), "references": frozenset(), "thin": frozenset(), "targetMass": frozenset(),
    "explore": frozenset(),
    "name": frozenset({_S}),                      # study.py:1813 names the slicer's files
    # the geometry and its loads
    "designSpace": frozenset({_D}), "preserve": frozenset({_D}), "keepOut": frozenset({_D}),
    "retain": frozenset({_D}), "fasteners": frozenset({_D}), "hardware": frozenset({_D}),
    "machineElements": frozenset({_D}),
    "fuses": frozenset({_D}), "stock": frozenset({_D}), "supports": frozenset({_D}),
    "skin": frozenset({_D}), "shroud": frozenset({_D}), "_shroud": frozenset({_D}),
    "symmetry": frozenset({_D}), "minMember": frozenset({_D, _O, _M}),
    "loadCases": frozenset({_D}), "loads": frozenset({_D}),
    "gravity": frozenset({_D}), "inertiaRelief": frozenset({_D}), "thermal": frozenset({_D}),
    "joints": frozenset({_D, _V}), "feel": frozenset({_D}), "cooling": frozenset({_D}),
    "switch": frozenset({_D}), "assets": frozenset({_D}), "split": frozenset({_D}),
    # cells
    "resolution": frozenset({_D, _M, _V}),
    "resolution.maxElements": frozenset({_D}), "resolution.pitch": frozenset({_D}),
    "resolution.pitchStarts": frozenset({_O}),
    "resolution.keepThinMembers": frozenset({_M}), "resolution.cutCells": frozenset({_V}),
    # material and goal
    "material": frozenset({_D}), "materials": frozenset({_D}),
    "goal": frozenset({_D}),                                   # unlisted goal fields: assume the worst
    "goal.volumeFraction": frozenset({_D}), "goal.safetyFactor": frozenset({_O}),
    "goal.maxDeflection": frozenset({_O}), "goal.minimize": frozenset({_S}),
    # how it is made
    "process": frozenset({_D}), "printDirection": frozenset({_O, _V, _B}),
    "extrusion": frozenset({_O}), "maxMember": frozenset({_O}), "milling": frozenset({_O, _M}),
    "pattern": frozenset({_O}), "minHole": frozenset({_O}), "drains": frozenset({_O}),
    "onePiece": frozenset({_O}), "maxIterations": frozenset({_O}),
    "casting": frozenset({_O, _C}), "casting.process": frozenset({_C}),
    "slicer": frozenset({_S}), "buildSim": frozenset({_O, _B}),
    "durability": frozenset({_O}), "vibration": frozenset({_O}), "aero": frozenset({_O}),
    "massProperties": frozenset({_O}), "multiMaterial": frozenset({_O}), "lattice": frozenset({_V}),
    "mesh": frozenset({_M}), "mesh.roundHotspots": frozenset({_V}),
}
# a stage's change reaches these too: every later stage reads the delivered mesh (or which outcome
# was delivered). process-checks, buildsim and castability only add to the report; slice can
# change the pick (goal.minimize) and then reaches the two after it (see impact).
_DOWNSTREAM = {
    _D: _ALL - {_D}, _O: set(STAGES[2:]), _M: set(STAGES[3:]), _V: set(STAGES[4:]),
    _P: set(), _S: set(), _B: set(), _C: set(),
}


def _norm(path: str) -> str:
    out, depth = [], 0
    for ch in path:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif not depth:
            out.append(ch)
    return "".join(out)


def _reads(path: str) -> frozenset:
    parts = _norm(path).split(".")
    for n in range(len(parts), 0, -1):
        hit = READS.get(".".join(parts[:n]))
        if hit is not None:
            return hit
    return _ALL


def impact(change: "Change | str", study: dict | None = None) -> set[str]:
    """The stages of run_study this change can alter. `study` (the new study dict) settles one
    case: a slicer change (or goal.minimize) reaches buildsim and castability only when the goal
    picks its outcome by the slice (goal.minimize printTime / filament, study.py:1780)."""
    path = change.path if isinstance(change, Change) else str(change)
    direct = set(_reads(path))
    out = set(direct)
    for s in direct:
        out |= _DOWNSTREAM[s]
    if _S in direct and ((study or {}).get("goal") or {}).get("minimize") in ("printTime", "filament"):
        out |= {_B, _C}
    return out


def impact_of(changes: list, study: dict | None = None) -> set[str]:
    """The union of `impact` over a diff; empty when nothing a run reads changed."""
    out: set[str] = set()
    for c in changes:
        out |= impact(c, study)
    return out


# --- uniform load scaling ---------------------------------------------------

# Anything in these blocks makes the response not proportional to the loads: a weight, a
# temperature, a hit's energy, a fatigue or creep life, contact or a moving press.
_NOT_LINEAR = ("gravity", "thermal", "durability", "cooling", "feel", "switch", "aero", "vibration",
               "massProperties")
_LOAD_FIELDS = ("force", "moment", "torque", "pressure")
_CASE_NOT_LINEAR = ("impact", "cycles", "hours")


@dataclass(frozen=True)
class LoadScale:
    factor: float             # every load is `factor` times the old
    stress: float             # stresses and deflections scale by this (= factor)
    safety_factor: float      # safety factors scale by this (= 1 / factor)


def _loads_of(study: dict):
    """(skeleton with load numbers blanked, [numbers in order]) or None when some case is not linear."""
    sk = copy.deepcopy(study)
    nums: list[float] = []

    def blank(load):
        if not isinstance(load, dict):
            return
        for f in _LOAD_FIELDS:
            v = load.get(f)
            if _numlist(v):
                nums.extend(float(x) for x in v)
                load[f] = ["<n>"] * len(v)
            elif _num(v):
                nums.append(float(v))
                load[f] = "<n>"

    for case in sk.get("loadCases") or []:
        if not isinstance(case, dict) or any(k in case for k in _CASE_NOT_LINEAR):
            return None
        for ld in case.get("loads") or []:
            blank(ld)
    for ld in sk.get("loads") or []:
        blank(ld)
    return sk, nums


def uniform_load_scale(old: dict, new: dict, rel_tol: float = 1e-9) -> LoadScale | None:
    """A LoadScale when `new` is `old` with every load (force, moment, pressure; all cases) times one
    factor k > 0, k != 1, and nothing else different; else None. Refused, because the response is
    then not proportional to the loads: gravity, thermal, durability, vibration and the other
    blocks in _NOT_LINEAR, impact cases and cases with cycles or hours. A load that is zero in
    both is ignored; one that is zero in only one is not a scaling."""
    if any(k in old or k in new for k in _NOT_LINEAR):
        return None
    a, b = _loads_of(old), _loads_of(new)
    if a is None or b is None or a[0] != b[0] or len(a[1]) != len(b[1]):
        return None
    k = None
    for x, y in zip(a[1], b[1]):
        if x == 0.0 or y == 0.0:
            if x != y:
                return None
            continue
        r = y / x
        if k is None:
            k = r
        elif not math.isclose(r, k, rel_tol=rel_tol):
            return None
    if k is None or k <= 0 or math.isclose(k, 1.0, rel_tol=rel_tol):
        return None
    return LoadScale(factor=k, stress=k, safety_factor=1.0 / k)
