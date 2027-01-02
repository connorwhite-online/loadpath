"""Re-editing: change one input of a study that already ran and get the part
back without searching again where the edit did not call for it.
`loadpath rebuild PREV_OUT study.json --out NEW` (design: docs/REBUILD.md).

What it does today (the tiers of docs/REBUILD.md section 3.1 that are built):

- noop: nothing in the study changed, nor in the files it names (inputs.json
  holds what the run read: file_inputs). The previous part is delivered as it
  was; nothing is computed.
- keep: the previous delivered part is the first candidate. It is verified
  under the edited study with the same check `loadpath run` gives its
  outcomes (verify.verify_part). First its shape: a moved or resized feature
  the part does not have (misfit) rules it out whatever its margin, and an
  edit the check does not judge (unjudged: a cutter, a print direction)
  does too. If it passes with a margin inside the band
  a search itself accepts (study._ACCEPT_LO..study._ACCEPT_HI, the same
  [1, 1.12) the constrained and fraction searches stop in), it is delivered
  unchanged: the geometry did not move, because the physics did not ask it to.
- step: it fails the edited study, or has more margin than the band (so the
  part could be lighter), and the edit left the design grid alone (every load
  times one factor, or nothing the domain reads): the design is still right,
  the amount of material is not. The edited study runs (`loadpath run`, so
  the same optimizer, mesher, verify_part, tet or fine-grid confirm and
  outputs as a cold run) on the previous pick's grid only, with the previous
  part as one end of the search's bracket (its fraction and the margin the
  keep check just read) and its first part warm-started from the previous
  design (OUT/<part>.field.npz: the design variables `x` when the run stored
  them, else the densities) at the fraction that margin points at:
  vf0 * (aim / m0) ** (1 / a), a the log-log slope of margin against fraction
  between the previous run's own outcomes next to its pick (1, the search's
  linear model, when it has none), then the slope between the parts read
  under the edited study. The run keeps what the previous run settled: its
  build direction and its word on supports (a study that left them to
  `auto` is not asked again), and the method that made the pick: the
  fraction search (no constrained probe), or the constrained method, whose
  loop then starts from the previous design at the limit scale it was made at
  (Seed.limits) instead of after a whole search.
  A warm part that does not solve or comes out
  malformed is run cold at the same fraction (study._cold_instead). The
  search stops by its own rules, in the band.
- warm: the edit moved the domain (a hole, boss, keep-out, support or load
  region moved or resized), which the step cannot take. The previous design is
  mapped onto the new grid (warmmap.py: resampled, reset to the uniform
  fraction within one feature size of the cells whose masks differ, new
  preserved cells pinned, supports and loads checked to stand on one piece)
  and the edited study runs from it at the previous fraction through the same
  seeded search the step uses (Seed, study.run_one), so what is delivered went
  through verify_part and the confirm read as a cold run's pick does. Cold
  instead when the design code is not the previous run's (report.json
  domain.designCode), the symmetry, process family, material or method
  changed, the map leaves a load on void, the run is not seeded, or
  the pick is the search's solid bound or does not pass.
- cold: no tier applies, or the one tried did not use the seed or delivered
  nothing that passes: the edited study runs from scratch, and the report
  says why and how much of the part changed.

Checked against (quick mode, cloud box, one run each): bell-crank loads x1.8,
previous part margin 0.835: step and cold both measured in docs/REBUILD.md.
Assumed: the slope between two outcomes of one run holds for a step of the
size the margin asks for; the search's bracket corrects it when it does not.
The MCP tool starts the step and warm tiers as a job of its own (job_seed);
that job does not fall back to a cold run by itself, and the tool's answer
says what to do when nothing passes.

Whatever is delivered went through verify_part, so a rebuild's part is judged
by the validator a cold run's part is, never by a rescaled prediction.

rebuild.json (in the new OUT): inputs changed (studydiff paths keyed by id),
the stages those inputs can reach (studydiff.impact), the tier and why,
seconds against the previous run, mass and safety factor per case before and
after, the geometry change as volume added and removed per region named
after the study's own ids (geomdiff), and `explained`: each changed feature with
the check that fails without it (explaindiff.py, a few verifies; its own
`seconds`). Assumed: the previous run's best
outcome (report.json `best`) is the part to keep.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

from .studydiff import diff_studies, impact_of, uniform_load_scale

# the band a search accepts a passing part in (study.py: _CONSTRAINED_DONE,
# and `1.0 <= hi_pass[1] < 1.12` in the fraction search)
ACCEPT_LO = 1.0
ACCEPT_HI = 1.12
# the margin the search aims a step at (study._search: nxt = vf * 1.05 / m)
AIM = 1.05
SEED_ENV = "LOADPATH_REBUILD_SEED"
INPUTS_FILE = "inputs.json"


def margin_slope(outcomes: list, best: int, heavier: bool) -> float | None:
    """d ln(margin) / d ln(fraction) between a run's pick and the outcome of
    the same run next to it in fraction (on the heavier side when the step
    goes up, else the lighter; the other side when that one is empty), or
    None when the run measured no such pair or the margin did not rise with
    the fraction there."""
    import math

    def point(o):
        v, m = o.get("volumeFraction"), o.get("margin")
        ok = v and m and v > 0 and m > 0 and (o.get("bodies") or 1) <= 1 and "bound" not in str(o.get("start"))
        return (float(v), float(m)) if ok else None

    p0 = point(outcomes[best])
    if p0 is None:
        return None
    others = [q for q in (point(o) for i, o in enumerate(outcomes) if i != best) if q and q[0] != p0[0]]
    side = [q for q in others if (q[0] > p0[0]) == heavier] or others
    if not side:
        return None
    v1, m1 = min(side, key=lambda q: abs(math.log(q[0] / p0[0])))
    a = math.log(m1 / p0[1]) / math.log(v1 / p0[0])
    return a if a > 0 and math.isfinite(a) else None


def step_fraction(vf: float, margin: float, slope: float | None) -> float:
    """The fraction a part at `vf` reading `margin` should go to: margin ~
    vf ** slope through that point, aimed at AIM (slope None: 1, the
    search's own linear model)."""
    return float(vf * (AIM / max(margin, 1e-9)) ** (1.0 / (slope or 1.0)))


def seed_carry() -> dict | None:
    """What a step rebuild's run takes from the previous run besides the
    design (the seed file's `carry`): the grid `pitch`, and when the
    previous run decided them, the build direction and whether the part is
    self-supporting (`build`, `overhangs`, with its `orientation` and
    `supportDecision` records) and the `method` that made the pick. None
    without a seed."""
    path = os.environ.get(SEED_ENV)
    if not path:
        return None
    try:
        import numpy as np

        with np.load(path) as z:
            return {**json.loads(str(z["carry"])), "pitch": float(z["pitch"])}
    except (OSError, KeyError, ValueError):
        return None


def _carried(prev_report: dict) -> dict:
    """The decisions of the previous run a step keeps (seed_carry)."""
    out: dict = {}
    choice = prev_report.get("methodChoice") or {}
    if choice.get("method"):
        out["method"] = choice["method"]
    opt = (prev_report["outcomes"][prev_report["best"]].get("optimizer") or {}) \
        if prev_report.get("best") is not None and prev_report.get("outcomes") else {}
    if opt.get("method") == "constrained":
        # the limits the pick was made at (study._search's t, and the buckling reading's scale): where the edited
        # study's constrained loop starts
        out.update(method="constrained", limitScale=opt.get("limitScale"), bucklingScale=opt.get("bucklingScale"))
    sd, ori = prev_report.get("supportDecision"), prev_report.get("orientation")
    row = None
    if isinstance(sd, dict) and sd.get("chosen") == "self-supporting":
        row = next((r for r in sd.get("ranking") or [] if r.get("overhangs")), None)
    elif isinstance(ori, list) and ori:
        row = {"direction": ori[0].get("direction"), "overhangs": False}
    elif isinstance(sd, dict) and sd.get("chosen") == "on supports":
        # a direction the study names, supports left to the run: settled too, and settling it again costs a design
        # and often a second search
        row = next((r for r in sd.get("ranking") or [] if not r.get("overhangs")), None)
    if row and row.get("direction"):
        out.update(build=row["direction"], overhangs=bool(row["overhangs"]), orientation=ori,
                   supportDecision={**(sd or {}), "carried": "from the previous run (loadpath rebuild, step)"})
    return out


def carried_study(study, carry: dict):
    """`study` the way the previous run settled it (seed_carry): on its grid, in its build direction with its
    word on supports, and by the search that made the pick. run_study's step run and verify_under both read
    the study through this, so the keep check and the run read a part alike."""
    import dataclasses

    sp = carry["pitch"]
    if study.pitch is None or abs(float(study.pitch) - sp) > 1e-9 * sp:
        study = dataclasses.replace(study, pitch=sp)
    proc = study.process
    if carry.get("build") and proc is not None and (
            proc.build == "auto" or (proc.overhangs and not proc.overhangs_declared and proc.build is not None)):
        from .am import parse_build_direction
        c = parse_build_direction(carry["build"])
        oh = bool(carry.get("overhangs"))
        study = dataclasses.replace(
            study, process=dataclasses.replace(proc, build=c, overhangs=oh, overhangs_declared=True),
            print_direction=c if oh else None,       # (as run_study's own pass on supports: no overhang rule)
            raw=dict(study.raw or {}, **{k: carry[k] for k in ("orientation", "supportDecision") if carry.get(k)}))
    if carry.get("method") in ("search", "constrained") and study.goal.method == "auto":
        study = dataclasses.replace(study, goal=dataclasses.replace(study.goal, method=carry["method"]))
    return study


def previous_carry(prev_out: str) -> dict | None:
    """seed_carry's content read from a finished run's folder (report.json and the pick's field), None when
    it left no grid for its pick."""
    try:
        report = _json(os.path.join(prev_out, "report.json"))
        o = report["outcomes"][report["best"]]
        pitch = (report.get("domain") or {}).get("pitch")
        import numpy as np

        with np.load(os.path.join(prev_out, os.path.splitext(os.path.basename(o["stl"]))[0] + ".field.npz")) as z:
            pitch = float(z["pitch"]) if "pitch" in z.files else pitch
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return None
    return {**_carried(report), "pitch": float(pitch)} if pitch else None


def _not_carried(carry: dict, prev_out: str) -> str | None:
    """Why the search cannot start where the previous one ended, or None when it can."""
    study = _prev_study_path(prev_out)
    asked = ((_json(study).get("goal") or {}).get("method") if study else None)
    if asked == "constrained" and carry.get("method") != "constrained":
        return "the study asks for the constrained method, which made no passing part in the previous run"
    if carry.get("method") == "constrained" and not carry.get("limitScale"):
        return "the previous pick was made by the constrained method and its run did not store the limits it held"
    if carry.get("method") not in (None, "search", "constrained"):
        return f"the previous pick was made by the {carry['method']} method"
    return None


class Seed:
    """What a step rebuild hands the search (study._search), read from the
    file LOADPATH_REBUILD_SEED names: the previous design on its grid, its
    fraction, the margin its part read under the edited study, and the
    previous run's margin-fraction slope. `ok` is False (and `why` says so)
    when the design is not on this search's grid."""

    def __init__(self, x, vf: float, margin: float, slope: float | None, pitch: float, cells: int):
        self.x, self.vf, self.margin, self.slope, self.pitch = x, float(vf), float(margin), slope, float(pitch)
        self.ok = len(x) == int(cells)
        self.why = (f"the previous design at {self.vf:.4f} reads margin {self.margin:.3f} under the edited study"
                    if self.ok else f"the previous design has {len(x)} cells and this grid {int(cells)}")
        self.used = False
        self.start = None
        self.points = [(self.vf, self.margin)]     # read under the edited study
        self.carry: dict = {}
        self.made = None        # the previous pick's finished fields (xphys, level), for a warm seed
        self.mapped = None      # warmmap.Mapped, for a warm seed: the previous design on the edited study's grid

    @classmethod
    def open(cls, domain) -> "Seed | None":
        path = os.environ.get(SEED_ENV)
        if not path:
            return None
        import numpy as np

        try:
            with np.load(path) as z:
                a = float(z["slope"])
                warm = "grid_ijk" in z.files
                x = z["x"].astype(float)
                seed = cls(x, float(z["vf"]), float(z["margin"]), a if a > 0 else None,
                           float(z["pitch"]), len(x) if warm else domain.n_elem)
                old = {"origin": z["grid_origin"], "pitch": float(z["pitch"]), "dims": z["grid_dims"],
                       "ijk": z["grid_ijk"], "pres": z["grid_pres"], "touch": z["grid_touch"]} if warm else None
                seed.carry = json.loads(str(z["carry"]))
                if warm and "xphys" in z.files:
                    seed.made = (z["xphys"].astype(float), z["level"].astype(float) if "level" in z.files else None)
        except (OSError, KeyError, ValueError):
            return None
        if old is not None:
            seed._map(old, domain)
            return seed
        if seed.ok and abs(seed.pitch - float(domain.pitch)) > 1e-6 * seed.pitch:
            seed.ok, seed.why = False, f"the previous design is on a {seed.pitch:.4f} mm grid and this one is {domain.pitch:.4f}"
        return seed

    def _map(self, old: dict, domain) -> None:
        """A warm seed: the previous design mapped onto this domain (warmmap), at the previous fraction."""
        from .warmmap import Mapped

        if abs(old["pitch"] - float(domain.pitch)) > 1e-6 * old["pitch"]:
            self.ok, self.why = False, f"the previous design is on a {old['pitch']:.4f} mm grid and this one is {domain.pitch:.4f}"
            return
        import numpy as np

        # the same grown volume in the new space: a design space made longer holds the old part at a lower fraction
        grown, room = int((~np.asarray(old["pres"], bool)).sum()), int((~np.asarray(domain.preserve, bool)).sum())
        if grown and room:
            self.vf *= grown / room
        self.mapped = Mapped(old, self.x, domain)
        x = self.mapped.start(self.vf)
        if x is None:
            self.ok, self.why = False, self.mapped.why
            return
        self.ok, self.x = True, x
        s = self.mapped.summary()
        self.why = (f"the previous design mapped onto the edited grid: {s['changedCells']} cells changed in "
                    f"{len(self.mapped.patches)} patch(es), {s['resetShare']:.0%} of the cells reset to the uniform fraction")
        # moved geometry: nothing is read under the edited study yet, the previous part was drawn for another one
        self.points = [(self.vf, self.margin)] if self.carry.get("read") else []

    def first_fraction(self, lo: float, hi: float) -> float:
        if self.mapped is not None:
            # The previous part's amount of material (docs/REBUILD.md 3.1, tier 3), or, when the previous run
            # stopped with margin to spare and nothing lighter had failed, the fraction that margin points at.
            v = self.vf
            if self.carry.get("read"):      # the edit moved no geometry: the margin is this design's, as in a step
                v = min(max(step_fraction(self.vf, self.margin, self.slope), 0.5 * self.vf), 2.0 * self.vf)
            elif self.carry.get("lighterOpen") and self.margin > ACCEPT_HI:
                v = max(step_fraction(self.vf, self.margin, self.slope), 0.5 * self.vf)
            return float(min(max(v, lo), hi))
        # never more than halve or double in one step, as the search steps
        v = min(max(step_fraction(self.vf, self.margin, self.slope), 0.5 * self.vf), 2.0 * self.vf)
        return float(min(max(v, lo), hi))

    def bracket(self):
        """(lo_fail, hi_pass) as the search keeps them: the previous part is one end."""
        if self.mapped is not None:
            return None, None
        p = (self.vf, self.margin)
        return (p, None) if self.margin < ACCEPT_LO else (None, p)

    def warm_start(self, vf: float | None = None):
        if self.mapped is not None:
            x = self.mapped.start(vf if vf is not None else self.vf) if vf is not None and abs(vf - self.vf) > 1e-12 else self.x
            if x is None:
                x = self.x      # the search's own fallbacks (a start that does not solve runs cold) take it from here
            return x, f"warm: the previous design ({self.vf:.4f}) mapped onto the edited grid"
        return self.x, f"warm from the previous design ({self.vf:.4f})"

    def carried(self) -> tuple | None:
        """(vf, x, xphys, level) of the previous part with the edit drawn into it (warmmap.Mapped.carried): the first
        part the search reads, at the price of one mesh and one check. When it holds, nothing heavier is delivered:
        the so-arm base mount's moved hole came back at 24.3 g from the optimizer's start where 9.7 g of the
        previous part already held. None when there is no such part, or its margin is known to fail."""
        if self.mapped is None or self.made is None or not self.ok:
            return None
        if self.carry.get("read") and self.margin < ACCEPT_LO:
            return None
        got = self.mapped.carried(*self.made)
        if got is None:
            return None
        import numpy as np

        # its fraction, by what the edit added to the previous part or took from it
        free = ~np.asarray(self.mapped.domain.preserve, bool)
        k = 1 if got[1] is not None else 0          # the field the part is meshed from: its solid cells, before and now
        was = np.asarray(self.made[k])[~np.asarray(self.mapped.old["pres"], bool)] > 0.5
        vf = self.vf * (got[k][free] > 0.5).sum() / max(was.sum(), 1)
        return (float(min(vf, 1.0)), self.x, *got)

    def limits(self) -> tuple[float, float | None] | None:
        """(t, kb) of the constrained run that made the previous design, or None when a fraction search did."""
        if self.carry.get("method") != "constrained" or not self.carry.get("limitScale"):
            return None
        return float(self.carry["limitScale"]), self.carry.get("bucklingScale")

    def started(self, start) -> None:
        self.used, self.start = True, start

    def next_fraction(self, vf: float, margin: float) -> float:
        """From (vf, margin) just read: by the slope to the nearest fraction
        read under the edited study, when the margin rose with the fraction
        between them; else by the search's linear model."""
        import math

        near = min((p for p in self.points if p[0] != vf), key=lambda p: abs(math.log(p[0] / vf)), default=None)
        self.points.append((float(vf), float(margin)))
        a = None
        if near is not None and near[1] > 0 and margin > 0:
            a = math.log(margin / near[1]) / math.log(vf / near[0])
        return step_fraction(vf, margin, a if a is not None and a > 0 and math.isfinite(a) else None)

    def summary(self) -> dict:
        return {"used": bool(self.used), "why": self.why, "from": self.vf, "margin": self.margin,
                "slope": self.slope, **({"start": self.start} if self.start else {}),
                **({"map": self.mapped.summary()} if self.mapped is not None else {})}


def write_seed(prev_out: str, prev_report: dict, margin: float, out: str) -> tuple[str | None, str]:
    """The seed file for a step from `prev_out`'s pick (OUT/rebuild-seed.npz), and what it holds in words;
    (None, why) when the previous run left no field for its pick."""
    import numpy as np

    o = prev_report["outcomes"][prev_report["best"]]
    stl = os.path.join(prev_out, os.path.basename(o["stl"]))
    field = os.path.splitext(stl)[0] + ".field.npz"
    pitch = (prev_report.get("domain") or {}).get("pitch")
    try:
        with np.load(field) as z:
            x = (z["x"] if "x" in z.files else z["xphys"]).astype(np.float32)
            what = "design variables" if "x" in z.files else "densities"
            pitch = float(z["pitch"]) if "pitch" in z.files else pitch
    except (OSError, KeyError, ValueError):
        return None, f"the previous run left no field for its pick ({os.path.basename(field)})"
    if not pitch or not o.get("volumeFraction"):
        return None, "the previous report names no grid pitch or fraction for its pick"
    carry = _carried(prev_report)
    no = _not_carried(carry, prev_out)
    if no:
        return None, no
    slope = margin_slope(prev_report["outcomes"], prev_report["best"], heavier=margin < ACCEPT_LO)
    path = os.path.join(out, "rebuild-seed.npz")
    np.savez_compressed(path, x=x, vf=np.float64(o["volumeFraction"]), margin=np.float64(margin),
                        slope=np.float64(slope or 0.0), pitch=np.float64(pitch), carry=json.dumps(carry, default=str))
    return path, (f"the previous {what} at {o['volumeFraction']:.4f}, "
                  + (f"margin-fraction slope {slope:.2f} from the previous run's outcomes" if slope
                     else "no slope measured by the previous run (the search's linear step)")
                  + (f"; built {carry['build']} {'self-supporting' if carry['overhangs'] else 'on supports'} as the "
                     "previous run settled" if carry.get("build") else ""))


def step_applies(changes: list, stages: list, scale, new: dict) -> str | None:
    """Why the step tier does not apply to this edit, or None when it does:
    the design grid must be the one the previous design is on (every load
    times one factor, or an edit the domain does not read), and the study
    must be one the fraction search runs."""
    if scale is None and "domain" in stages:
        return "the edit reaches the domain (not one factor on every load): the previous design is not on the new grid"
    goal = new.get("goal") or {}
    if goal.get("safetyFactor") is None and goal.get("maxDeflection") is None:
        return "the study has no pass/fail goal to step toward"
    return None


def _family(study: dict) -> str | None:
    """The process's type; a study may name it as a plain string ("fdm")."""
    p = study.get("process") or {}
    return p.lower() if isinstance(p, str) else p.get("type")


def warm_applies(old: dict, new: dict, stages: list, scale, prev_report: dict) -> str | None:
    """Why the warm tier (docs/REBUILD.md 3.3, 3.4) does not apply, or None when it does: the edit moved the
    domain (what the step tier cannot map), the symmetry, process family and method are the previous run's,
    the study has a goal to search toward, and the design code is the one that made the previous design."""
    if scale is not None or "domain" not in stages:
        return "the edit does not change the design grid: the step tier covers it"
    goal = new.get("goal") or {}
    if (old.get("goal") or {}).get("method") != goal.get("method"):
        return "the search method changed"
    if goal.get("safetyFactor") is None and goal.get("maxDeflection") is None:
        return "the study has no pass/fail goal to search toward"
    if old.get("symmetry") != new.get("symmetry"):
        return "the symmetry changed"
    if _family(old) != _family(new):
        return "the process family changed"
    if old.get("material") != new.get("material") and _family(new) is None:
        return "the material changed and the study names no process: how the part is made may have changed with it"
    try:
        from .recall import _code_key
        here = _code_key()
    except OSError:
        here = None
    was = (prev_report.get("domain") or {}).get("designCode")
    if was is None or here is None or was != here:
        return ("the design code is not the one the previous run used (hash " + str(was) + ", now " + str(here)
                + "): its design may not be what this code would make")
    return None


def write_warm_seed(prev_out: str, prev_report: dict, old: dict, base_dir: str, out: str,
                    files: list | None = None, read: float | None = None) -> tuple[str | None, str]:
    """The seed file for a warm start (OUT/rebuild-seed.npz): the step seed's content, with the previous
    grid (origin, dims, active cells, preserved and support/load-touching flags) beside the design.
    (None, why) when the previous design cannot be placed on its own grid. `read`: the margin the previous part
    reads under the edited study, when the edit moves no geometry (`read_margin`); without it the seed carries the
    margin of the previous run, which says nothing of the edit."""
    import numpy as np

    from . import quick
    from .domain import build_domain
    from .spec import study_from_dict
    from .warmmap import grid_of

    o = prev_report["outcomes"][prev_report["best"]]
    carry = previous_carry(prev_out)
    if carry is None:
        return None, "the previous run left no grid for its pick"
    no = _not_carried(carry, prev_out)
    if no:
        return None, no
    field = os.path.join(prev_out, os.path.splitext(os.path.basename(o["stl"]))[0] + ".field.npz")
    try:
        with np.load(field) as z:
            x = (z["x"] if "x" in z.files else z["xphys"]).astype(np.float32)
            made = {k: z[k] for k in ("xphys", "level") if k in z.files}
            have = {k: z[k] for k in ("grid_origin", "grid_dims", "grid_ijk", "grid_pres", "grid_touch") if k in z.files}
    except (OSError, KeyError, ValueError):
        return None, "the previous run left no field for its pick"
    if len(have) == 5:
        grid = {"origin": have["grid_origin"], "pitch": carry["pitch"], "dims": have["grid_dims"],
                "ijk": have["grid_ijk"], "pres": have["grid_pres"], "touch": have["grid_touch"]}
    elif files:
        return None, (f"the previous run stored no grid and {', '.join(files)} changed since: the grid its design "
                      "is on cannot be built again")
    else:
        # the field has no grid beside it: the previous study's own, built as the run built it
        study = carried_study(study_from_dict(quick.study(old), base_dir=_prev_base(prev_out, base_dir)), carry)
        grid = grid_of(build_domain(study, cut_walls=True))
    if len(grid["ijk"]) != len(x):
        return None, f"the previous design has {len(x)} cells and its grid {len(grid['ijk'])}"
    slope = margin_slope(prev_report["outcomes"], prev_report["best"], heavier=False)
    # nothing lighter than the pick failed in the previous run: it stopped on its run count, not on a bracket
    carry["lighterOpen"] = not any((q.get("volumeFraction") or 1.0) < o["volumeFraction"] and not q.get("passes")
                                   for q in prev_report["outcomes"])
    carry["read"] = read is not None
    path = os.path.join(out, "rebuild-seed.npz")
    np.savez_compressed(path, x=x, vf=np.float64(o["volumeFraction"]),
                        margin=np.float64(read or o.get("margin") or 1.0),
                        slope=np.float64(slope or 0.0), pitch=np.float64(carry["pitch"]),
                        carry=json.dumps(carry, default=str), grid_origin=grid["origin"], grid_dims=grid["dims"],
                        grid_ijk=grid["ijk"], grid_pres=grid["pres"], grid_touch=grid["touch"], **made)
    return path, (f"the previous design at {o['volumeFraction']:.4f} mapped onto the edited grid "
                  "(docs/REBUILD.md 3.3)")


def _prev_base(prev_out: str, default: str) -> str:
    """The folder the previous study's relative paths resolve against: what the run recorded, else where the study
    it was started on lies (OUT/study.json is a copy, and the files are not beside it), else `default`."""
    try:
        return _json(os.path.join(prev_out, INPUTS_FILE))["baseDir"]
    except (OSError, ValueError, KeyError):
        pass
    try:
        saved = _json(os.path.join(prev_out, "checkpoint", "run.json"))
        argv = saved["argv"]
        if "--base-dir" in argv:
            return os.path.join(saved["cwd"], argv[argv.index("--base-dir") + 1])
        p = os.path.join(saved["cwd"], argv[argv.index("run") + 1])
        return os.path.dirname(os.path.abspath(p)) if os.path.exists(p) else default
    except (OSError, ValueError, KeyError, IndexError):
        return default


def _json(path):
    with open(path) as fh:
        return json.load(fh)


def _prev_study_path(prev_out: str) -> str | None:
    """The study the previous run ran: its own copy (OUT/study.json, written
    by `run` now) or the path its run.json recorded."""
    own = os.path.join(prev_out, "study.json")
    if os.path.exists(own):
        return own
    try:
        saved = _json(os.path.join(prev_out, "checkpoint", "run.json"))
        argv = saved["argv"]
        p = os.path.join(saved["cwd"], argv[argv.index("run") + 1] if "run" in argv else argv[0])
        return p if os.path.exists(p) else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


def _set_path(d: dict, path: str, value) -> None:
    """--set a.b[id].c=JSON: dotted keys; a list item by index or by id/name."""
    import re

    cur = d
    toks = re.findall(r"[^.\[\]]+", path)
    for i, t in enumerate(toks):
        last = i == len(toks) - 1
        if isinstance(cur, list):
            if t.isdigit():
                k = int(t)
            else:
                k = next((j for j, it in enumerate(cur) if isinstance(it, dict) and t in (it.get("id"), it.get("name"))),
                         None)
                if k is None:
                    raise KeyError(f"no list item {t!r} on the way to {path}")
            if last:
                cur[k] = value
            else:
                cur = cur[k]
        else:
            if last:
                cur[t] = value
            else:
                cur = cur[t]


def apply_edits(study: dict, edits: list[dict]) -> dict:
    import copy

    new = copy.deepcopy(study)
    for e in edits:
        _set_path(new, e["path"], e["value"])
    return new


def _best_part(prev_out: str) -> tuple[str, dict]:
    r = _json(os.path.join(prev_out, "report.json"))
    if r.get("best") is None:
        raise ValueError(f"{prev_out} has no best outcome to keep")
    o = r["outcomes"][r["best"]]
    return os.path.join(prev_out, os.path.basename(o["stl"])), r


def verify_under(study_raw: dict, mesh_path: str, base_dir: str, mesh=None, tets: bool = False) -> dict:
    """The reading `loadpath run` gives a part against an edited study, so the keep check and the search
    agree: the design grid (build_domain, as the run builds it), the search's own analysis (study._attempt), then
    the finer confirm read of the pick (study._confirm), whose margin is the one a delivered part carries; the
    study is read the way the previous run settled it (carried_study: grid, build direction). `loadpath
    verify` read the wall bracket's previous part at 1.21 at x2.2 where the run read it 0.97: no build
    direction (so no layer-bond limit, which governs there) and one read at a coarser cell.
    `mesh`: read this trimesh in the place of the part at `mesh_path` (explaindiff's what-ifs).
    `tets`: a part that passes is read on tetrahedra too, as the run reads what it delivers (`tets` in the answer),
    and one they refuse does not pass on the grid's word (study._hold_refusals)."""
    import trimesh

    from . import quick
    from .domain import build_domain
    from .spec import study_from_dict
    from .study import _confirm_cells, _margin, contact_band, tet_margin
    from .verify import SEARCH_SHELL_CELLS, verify_part

    study = study_from_dict(quick.study(study_raw), base_dir=base_dir)
    carry = previous_carry(os.path.dirname(os.path.abspath(mesh_path)))
    if carry is not None:
        study = carried_study(study, carry)
    mesh = trimesh.load(mesh_path, force="mesh") if mesh is None else mesh
    domain = build_domain(study, cut_walls=True)
    band = contact_band(study, domain)
    rep = verify_part(study, mesh, min_pitch=0.5 * domain.pitch, contact_band=band, max_pitch=domain.pitch,
                      shell_cells=SEARCH_SHELL_CELLS)
    if rep.get("cases"):
        ac, ap = rep.get("analysisCells") or 0, rep.get("analysisPitch")
        rep = verify_part(study, mesh, max_cells=max(_confirm_cells(study), int(1.5 * ac)),
                          min_pitch=0.3 * domain.pitch, contact_band=band,
                          max_pitch=min(domain.pitch, 0.9 * ap) if ap else domain.pitch)
    m = _margin(study, rep)
    got = {"margin": m, "passes": None if m is None else bool(m >= ACCEPT_LO and rep.get("bodies", 1) <= 1),
           "report": rep, "study": study, "mesh": mesh}
    if tets and got["passes"]:
        got["tets"] = t = tet_margin(study, mesh, rep, band)
        if t["refused"]:
            got.update(margin=t["margin"], passes=False)
    return got


# The study keys whose edits verify_under answers for: strength, stiffness and the drawn geometry (misfit). An edit
# of anything else (a cutter, a print direction, a minimum member) can make the previous part wrong while its margin
# stays in the band, so the previous part is not kept on that margin. A key not listed is not judged.
_JUDGED = frozenset({
    "name", "description", "expect", "interfaces", "components", "assert", "references", "targetMass", "explore",
    "slicer", "resolution", "maxIterations", "goal", "material", "designSpace", "preserve", "keepOut", "retain",
    "fasteners", "hardware", "supports", "loadCases", "loads", "gravity", "inertiaRelief", "thermal", "durability",
    "vibration"})
# the edits that move no drawn geometry: the previous part still fits
_NO_GEOMETRY = _JUDGED - {"designSpace", "preserve", "keepOut", "retain", "fasteners", "hardware"}
# mm^3 a part may differ by from what is drawn (delivery.py and tasks.py hold a delivered part to the same)
_MISFIT = 1.0


def _roots(changes: list) -> set:
    return {c.path.split(".")[0].split("[")[0] for c in changes}


def unjudged(changes: list) -> list[str]:
    """The study keys edited that the keep check says nothing about."""
    return sorted(_roots(changes) - _JUDGED)


def _fit(study, mesh) -> dict:
    """mm^3 of the part in a keep-out, outside the design space, and of the preserved geometry it lacks: what
    verify_part's geometry checks read, without the stress analysis (a second or two)."""
    from .shapes import manifold_from_trimesh
    from .verify import _preserve_missing, _union, drawn_kept, edge_break

    part = manifold_from_trimesh(mesh)
    pres = drawn_kept(study)
    keep = _union([r.shape for r in study.keep_out])
    design = _union(study.design_space + [r.shape for r in study.preserve])
    designed = part - pres if pres is not None else part
    return {"in a keep-out": float((designed ^ keep).volume()) if keep is not None else 0.0,
            "outside the design space": float((part - design).volume()),
            "of the preserved geometry missing": _preserve_missing(pres, part, mesh, broken=edge_break(study)) if pres is not None else 0.0}


def misfit(old: dict, new: dict, mesh_path: str, old_base: str, base_dir: str) -> str | None:
    """Why the previous part does not fit the edited study's drawn geometry, or None when it does. A margin does
    not say it: with a screw hole moved, the old part still has the old hole and can read a passing margin. Read
    against the previous study too, so what the previous part was delivered with is not held against the edit."""
    import trimesh

    from .spec import study_from_dict

    mesh = trimesh.load(mesh_path, force="mesh")
    now = _fit(study_from_dict(new, base_dir=base_dir), mesh)
    if max(now.values()) <= _MISFIT:
        return None
    was = _fit(study_from_dict(old, base_dir=old_base), mesh)
    off = [f"{now[k]:.0f} mm^3 {k}" for k in now if now[k] > was[k] + _MISFIT]
    return ", ".join(off) or None


def file_inputs(raw, base_dir: str) -> dict:
    """{path as the study writes it: sha256} of every file a study names (meshes, STEP, sampled fields, boards):
    the study's text is the same when such a file is replaced, and the part is not."""
    import hashlib

    out: dict = {}

    def walk(v):
        if isinstance(v, dict):
            for w in v.values():
                walk(w)
        elif isinstance(v, list):
            for w in v:
                walk(w)
        elif isinstance(v, str) and v not in out and 0 < len(v) < 1024 and "\n" not in v:
            full = os.path.join(base_dir, v.split(".py:")[0] + ".py" if ".py:" in v else v)
            if os.path.isfile(full):
                h = hashlib.sha256()
                with open(full, "rb") as fh:
                    for block in iter(lambda: fh.read(1 << 20), b""):
                        h.update(block)
                out[v] = h.hexdigest()

    walk(raw)
    return out


def record_inputs(study_path: str, base_dir: str, out: str) -> None:
    """OUT/inputs.json, written as a run starts: where the study's relative paths resolve and what its files held."""
    base = os.path.abspath(base_dir)
    with open(os.path.join(out, INPUTS_FILE), "w") as fh:
        json.dump({"baseDir": base, "files": file_inputs(_json(study_path), base)}, fh, indent=1)


def changed_files(prev_out: str, new: dict, base_dir: str) -> list[str]:
    """The files the edited study names whose content is not what the previous run read. A run from before
    inputs.json cannot say, so each of its files that both studies name counts as changed."""
    now = file_inputs(new, base_dir)
    try:
        was = _json(os.path.join(prev_out, INPUTS_FILE))["files"]
    except (OSError, ValueError, KeyError):
        return sorted(now)
    return sorted(p for p, sha in now.items() if was.get(p) != sha)


def read_margin(changes: list, files: list | None, margin: float | None) -> float | None:
    """The keep check's margin where it is the edited design's own: the edit moves no geometry (a material, a load
    case), so the previous part is the previous design under the new study."""
    return margin if margin and margin > 0 and not files and not _roots(changes) - _NO_GEOMETRY else None


def job_seed(prev_out: str, old: dict, new: dict, base_dir: str, out: str, policy: str = "auto",
             margin: float | None = None, files: list | None = None) -> dict:
    """What a caller that starts the edited study as a job of its own (the MCP tool) needs to start it from the
    previous design: {"tier": "step"|"warm", "seed": path, "what": words, "margin": ...}, else {"why": ...}.
    The same tests as `rebuild`'s own tiers. `margin`: what the keep check read (None: not read, or the previous
    part does not fit the edit); the step needs it, the warm tier does not."""
    changes = diff_studies(old, new)
    stages = sorted(impact_of(changes, None) | ({"domain"} if files else set()))
    scale = None if files else uniform_load_scale(old, new)
    prev_report = _best_part(prev_out)[1]
    no_step = step_applies(changes, stages, scale, new)
    if no_step and policy in ("auto", "step", "warm"):
        no = warm_applies(old, new, stages, scale, prev_report)
        if no:
            return {"why": no, "margin": margin}
        seed, what = write_warm_seed(prev_out, prev_report, old, base_dir, out, files,
                                     read_margin(changes, files, margin))
        return {"tier": "warm", "seed": seed, "what": what, "margin": margin} if seed else {"why": what, "margin": margin}
    if no_step or policy not in ("auto", "step"):
        return {"why": no_step or f"policy {policy}", "margin": margin}
    if margin is None or margin <= 0:
        return {"why": "the previous part reads no margin under the edited study", "margin": margin}
    seed, what = write_seed(prev_out, prev_report, margin, out)
    return {"tier": "step", "seed": seed, "what": what, "margin": margin} if seed else {"why": what, "margin": margin}


def _cases(rep: dict) -> dict:
    return {c["name"]: {"safetyFactor": c.get("safetyFactor"), "deflection": c.get("deflection")}
            for c in rep.get("cases", [])}


def rebuild(prev_out: str, new_study_path: str | None, out: str, edits: list[dict] | None = None,
            policy: str = "auto", dry_run: bool = False, run_args: list[str] | None = None,
            run_cold: bool = True, base: str | None = None) -> dict:
    t0 = time.time()
    prev_out = os.path.abspath(prev_out)
    out = os.path.abspath(out)
    if out == prev_out:
        raise ValueError("--out must differ from the previous run's folder (its checkpoint is what a rebuild reuses)")
    prev_path = _prev_study_path(prev_out)
    if prev_path is None:
        raise ValueError(f"{prev_out} holds no study (study.json or a run.json that names it)")
    old = _json(prev_path)
    old_base = _prev_base(prev_out, os.path.dirname(prev_path))
    if (new_study_path is None) == (not edits):
        raise ValueError("give a new study file or edits, not both and not neither")
    if edits:
        new = apply_edits(old, edits)
        base_dir = old_base
    else:
        new = _json(new_study_path)
        base_dir = os.path.abspath(base) if base else os.path.dirname(os.path.abspath(new_study_path))
    changes = diff_studies(old, new)
    files = changed_files(prev_out, new, base_dir)
    stages = sorted(impact_of(changes, None) | ({"domain"} if files else set()))
    scale = None if files else uniform_load_scale(old, new)
    part, prev_report = _best_part(prev_out)
    prev_o = prev_report["outcomes"][prev_report["best"]]
    rec: dict = {
        "previous": {"out": prev_out, "study": prev_path},
        "inputsChanged": [{"path": c.path, "kind": c.kind, "before": c.old, "after": c.new} for c in changes],
        **({"filesChanged": files} if files else {}),
        "stagesReached": stages,
        **({"uniformLoadScale": {"factor": scale.factor, "stress": scale.stress, "safetyFactor": scale.safety_factor}}
           if scale else {}),
    }
    if dry_run:
        rec["policy"] = {"tier": "dry-run"}
        return rec
    os.makedirs(out, exist_ok=True)
    new_path = os.path.join(out, "study.json")
    with open(new_path, "w") as fh:
        json.dump(new, fh, indent=1)
    best_stl = os.path.join(out, "best.stl")
    if not changes and not files:
        shutil.copy(part, best_stl)
        rec.update(policy={"tier": "noop", "why": "no input changed"}, seconds={"rebuild": time.time() - t0,
                   "previousRun": prev_report.get("seconds")}, mass={"before": prev_o["mass"], "after": prev_o["mass"]},
                   stagesRecomputed=[])
        return _finish(out, rec)
    tier, why, keep = "cold", "", None
    unread = unjudged(changes) + files
    unfit = None
    if policy in ("auto", "keep", "step") and not unread and _roots(changes) - _NO_GEOMETRY:
        try:
            unfit = misfit(old, new, part, old_base, base_dir)
        except Exception as exc:  # noqa: BLE001 - a fit that cannot be read is not a fit
            unfit = f"its fit could not be read ({type(exc).__name__}: {exc})"
    if policy not in ("auto", "keep", "step"):
        why = f"policy {policy}"
    elif unfit:
        # before the stress read: a part that does not fit is not kept at any margin, and the read is most of a
        # minute at full resolution
        why = f"the previous part does not fit the edited study: {unfit}"
    elif unread and "domain" in stages:
        why = f"the keep check does not judge an edit of {', '.join(unread)}: the previous part is not kept"
    else:
        keep = verify_under(new, part, base_dir, tets=not unread)
        m = keep["margin"]
        if unread:
            keep["passes"] = False
        if keep["passes"] and m is not None and m < ACCEPT_HI:
            tier, why = "keep", f"the previous part passes the edited study with margin {m:.3f} inside [{ACCEPT_LO}, {ACCEPT_HI})"
        elif keep["passes"]:
            why = f"the previous part passes with margin {m:.3f}, above {ACCEPT_HI}: a lighter part exists"
        elif unread:
            why = f"the keep check does not judge an edit of {', '.join(unread)}: the previous part is not kept"
        else:
            why = ("the previous part fails the edited study" + (f" (margin {m:.3f})" if m is not None else ""))
    if tier == "keep":
        shutil.copy(part, best_stl)
        rep = keep["report"]
        rec.update(policy={"tier": "keep", "why": why}, stagesRecomputed=["verify"],
                   mass={"before": prev_o["mass"], "after": rep["mass"]},
                   cases={"before": _cases(prev_o), "after": _cases(rep)},
                   validator={"passes": True, "margin": keep["margin"], "tets": keep.get("tets")},
                   geometry={"added": 0.0, "removed": 0.0, "unchangedShare": 1.0, "regions": []})
        rec["seconds"] = {"rebuild": time.time() - t0, "previousRun": prev_report.get("seconds")}
        return _finish(out, rec)
    stepped = None
    if policy in ("auto", "step", "warm") and run_cold and step_applies(changes, stages, scale, new) \
            and not warm_applies(old, new, stages, scale, prev_report):
        stepped = _warm(prev_out, prev_report, old, new_path, out, base_dir, run_args, files,
                        read_margin(changes, files, keep and keep["margin"]))
        if stepped.get("deliver") in ("warm", "cold"):
            rec.update(policy={"tier": stepped["deliver"], "why": why + "; " + stepped["why"]}, step=stepped,
                       stagesRecomputed=["domain", "optimize", "mesh", "verify"])
            return _report_run(out, rec, part, prev_o, prev_report, old, old_base, new, base_dir, t0)
        _set_aside(out)
    elif policy == "warm":
        stepped = {"tried": False, "why": warm_applies(old, new, stages, scale, prev_report) or step_applies(changes, stages, scale, new)}
    if stepped is None and policy in ("auto", "step") and run_cold and keep is not None \
            and keep["margin"] is not None and keep["margin"] > 0:
        no = step_applies(changes, stages, scale, new)
        seed, what = (None, no) if no else write_seed(prev_out, prev_report, keep["margin"], out)
        if seed is None:
            stepped = {"tried": False, "why": what}
        else:
            stepped = _step(seed, what, new_path, out, base_dir, run_args, keep, prev_o)
            if stepped.get("deliver") == "step":
                rec.update(policy={"tier": "step", "why": why + "; " + what}, step=stepped,
                           stagesRecomputed=["optimize", "mesh", "verify"])
                return _report_run(out, rec, part, prev_o, prev_report, old, old_base, new, base_dir, t0)
            _set_aside(out)
            if stepped.get("deliver") == "keep":
                shutil.copy(part, best_stl)
                rep = keep["report"]
                rec.update(policy={"tier": "keep", "why": why + "; " + stepped["why"]}, step=stepped,
                           stagesRecomputed=["optimize", "mesh", "verify"],
                           mass={"before": prev_o["mass"], "after": rep["mass"]},
                           cases={"before": _cases(prev_o), "after": _cases(rep)},
                           validator={"passes": True, "margin": keep["margin"], "tets": keep.get("tets")},
                           geometry={"added": 0.0, "removed": 0.0, "unchangedShare": 1.0, "regions": []})
                rec["seconds"] = {"rebuild": time.time() - t0, "previousRun": prev_report.get("seconds")}
                return _finish(out, rec)
    if stepped is not None:
        rec["step"] = stepped
        why += "; no step: " + stepped["why"]
    # cold: the edited study from scratch
    if not run_cold:
        # the caller (the MCP tool) starts it as a job of its own
        rec.update(policy={"tier": "cold", "why": why}, needsRun=True, editedStudy=new, baseDir=base_dir,
                   keepMargin=keep and keep["margin"], keepPasses=bool(keep and keep["passes"]))
        return _finish(out, rec)
    cmd = [sys.executable, "-m", "loadpath", "run", new_path, "--out", out, "--base-dir", base_dir] + list(run_args or [])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        rec.update(policy={"tier": "cold", "why": why}, error=proc.stderr[-2000:])
        return _finish(out, rec)
    rec.update(policy={"tier": "cold", "why": why}, stagesRecomputed=["domain", "optimize", "mesh", "verify"])
    return _report_run(out, rec, part, prev_o, prev_report, old, old_base, new, base_dir, t0)


def _step(seed: str, what: str, new_path: str, out: str, base_dir: str, run_args, keep: dict, prev_o: dict) -> dict:
    """Run the edited study from the seed and say what to deliver: "step"
    (the run's pick passes and, when the previous part passes too, is
    lighter), "keep" (the previous part passes and nothing lighter did), or
    nothing (cold)."""
    t0 = time.time()
    cmd = [sys.executable, "-m", "loadpath", "run", new_path, "--out", out, "--base-dir", base_dir] + list(run_args or [])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, **{SEED_ENV: seed}))
    res: dict = {"tried": True, "seed": what, "seconds": time.time() - t0}
    if proc.returncode != 0:
        return {**res, "why": "the run from the previous design failed: " + proc.stderr[-400:]}
    rep = _json(os.path.join(out, "report.json"))
    info = (rep.get("domain") or {}).get("rebuildSeed") or {}
    res["search"] = info
    res["outcomes"] = [{k: o.get(k) for k in ("volumeFraction", "mass", "margin", "passes", "start")}
                       for o in rep.get("outcomes", [])]
    if not info.get("used"):
        return {**res, "why": "the search did not start from the previous design"
                              + (f" ({info['why']})" if info.get("why") and not info.get("used") else "")}
    o = rep["outcomes"][rep["best"]] if rep.get("best") is not None else None
    ok = bool(o and o.get("passes"))
    if keep["passes"] and not (ok and o["mass"] < prev_o["mass"]):
        return {**res, "deliver": "keep", "why": "no lighter part passed from the previous design, which passes: it is kept"}
    if ok:
        return {**res, "deliver": "step", "why": "stepped"}
    return {**res, "why": "no part from the previous design passed"}


def _warm(prev_out: str, prev_report: dict, old: dict, new_path: str, out: str, base_dir: str, run_args,
          files: list | None = None, read: float | None = None) -> dict:
    """The warm tier: the edited study runs from the previous design mapped onto its grid (warmmap). Delivers
    "warm" when the run used the map and its pick passes, "cold" when the map was refused (the run was a cold
    one already: its result stands), nothing when the warm run delivered no passing part."""
    t0 = time.time()
    seed, what = write_warm_seed(prev_out, prev_report, old, base_dir, out, files, read)
    if seed is None:
        return {"tried": False, "why": what}
    cmd = [sys.executable, "-m", "loadpath", "run", new_path, "--out", out, "--base-dir", base_dir] + list(run_args or [])
    proc = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, **{SEED_ENV: seed}))
    res: dict = {"tried": True, "seed": what, "seconds": time.time() - t0}
    if proc.returncode != 0:
        return {**res, "why": "the run from the mapped design failed: " + proc.stderr[-400:]}
    rep = _json(os.path.join(out, "report.json"))
    info = (rep.get("domain") or {}).get("rebuildSeed") or {}
    res["search"] = info
    res["outcomes"] = [{k: o.get(k) for k in ("volumeFraction", "mass", "margin", "passes", "start")}
                       for o in rep.get("outcomes", [])]
    o = rep["outcomes"][rep["best"]] if rep.get("best") is not None else None
    # (the whole design space as a solid block is the search's bound, not a design it made: a search that ended
    # there found nothing lighter that passed, which the cold run is better placed to decide)
    ok = bool(o and o.get("passes")) and "bound" not in str(o.get("start"))
    if not info.get("used"):
        # refused (a support or load left on void) or the grid is not the same one: go cold, saying so (3.4)
        return {**res, "deliver": "cold" if ok else None,
                "why": "the mapped start was not used (" + str(info.get("why")) + "): cold run"}
    if ok:
        return {**res, "deliver": "warm", "why": what}
    return {**res, "why": "no part from the mapped design passed"}


def _set_aside(out: str) -> None:
    """Move a step run's files out of the way (OUT/step-rejected): what is in OUT is what was delivered."""
    aside = os.path.join(out, "step-rejected")
    os.makedirs(aside, exist_ok=True)
    for name in os.listdir(out):
        if name not in ("step-rejected", "study.json"):
            shutil.move(os.path.join(out, name), os.path.join(aside, name))


def _report_run(out, rec, part, prev_o, prev_report, old, old_base, new, base_dir, t0) -> dict:
    """rebuild.json for a part `loadpath run` delivered into `out`: mass, cases, the validator's word and the
    geometry change against the previous part."""
    rep = _json(os.path.join(out, "report.json"))
    o = rep["outcomes"][rep["best"]] if rep.get("best") is not None else None
    rec.update(mass={"before": prev_o["mass"], "after": o and o["mass"]},
               cases={"before": _cases(prev_o), "after": _cases(o) if o else {}},
               validator={"passes": bool(o and o.get("passes")), "margin": o and o.get("margin")})
    if o is not None:
        try:
            import trimesh

            from .geomdiff import geometry_diff
            from .spec import study_from_dict

            ga = geometry_diff(trimesh.load(part, force="mesh"), trimesh.load(os.path.join(out, os.path.basename(o["stl"])),
                                                                            force="mesh"),
                               study_from_dict(old, base_dir=old_base),
                               study_from_dict(new, base_dir=base_dir))
            rec["geometry"] = {k: ga[k] for k in ("volumeA", "volumeB", "added", "removed", "iou")}
            rec["geometry"]["regions"] = [{"name": p["region"], "added": p["volume"], "sign": "+", "distance": p["distance"]}
                                          for p in ga["addedPieces"][:8]] + \
                                         [{"name": p["region"], "removed": p["volume"], "sign": "-", "distance": p["distance"]}
                                          for p in ga["removedPieces"][:8]]
        except Exception as exc:  # the diff is a report, not the delivery
            rec["geometry"] = {"error": f"{type(exc).__name__}: {exc}"}
        t1 = time.time()
        try:
            # the what-ifs may take as long as the change itself did, no longer
            rec["explained"] = explain_runs(rec["previous"]["out"], out, seconds=t1 - t0)
        except Exception as exc:  # noqa: BLE001 - a report, not the delivery
            rec["explained"] = {"error": f"{type(exc).__name__}: {exc}"}
        rec["explained"]["seconds"] = time.time() - t1
    rec["seconds"] = {"rebuild": time.time() - t0, "previousRun": prev_report.get("seconds")}
    return _finish(out, rec)


def explain_runs(prev_out: str, out: str, analyse: bool = True, seconds: float | None = None) -> dict:
    """What changed between two finished runs' delivered parts and the check that asks for each change
    (explaindiff.py). `analyse` False skips the finite-element what-ifs (a few verifies);
    `seconds`: no new one starts after this long."""
    import trimesh

    from .explaindiff import explain

    pa, pb = _prev_study_path(prev_out), _prev_study_path(out)
    if pa is None or pb is None:
        raise ValueError(f"{prev_out if pa is None else out} holds no study")
    old, new = _json(pa), _json(pb)
    part_a, part_b = _best_part(prev_out)[0], _best_part(out)[0]
    base_a, base_b = _prev_base(prev_out, os.path.dirname(pa)), _prev_base(out, os.path.dirname(pb))

    def read(mesh):
        got = verify_under(new, part_b, base_b, mesh=mesh)
        return got["study"], got["report"]
    return explain(old, new, trimesh.load(part_a, force="mesh"), trimesh.load(part_b, force="mesh"),
                   read=read if analyse else None, base_old=base_a, base_new=base_b,
                   seconds=seconds)


def _finish(out: str, rec: dict) -> dict:
    _faces_into(out, rec)
    with open(os.path.join(out, "rebuild.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    rec["rebuildJson"] = os.path.join(out, "rebuild.json")
    return rec


def _faces_into(out: str, rec: dict) -> None:
    """rec["faces"]: which named faces of the previous part survive (facenames.py), when both wrote a sidecar."""
    try:
        from .facenames import rebuild_record
        f = rebuild_record(out, (rec.get("previous") or {}).get("out"))
    except Exception as exc:  # noqa: BLE001 - a report, not the delivery
        f = {"available": False, "why": f"{type(exc).__name__}: {exc}"}
    if f is not None:
        rec["faces"] = f
