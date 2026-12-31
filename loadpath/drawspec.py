"""
What a shop needs beside the shape: tolerances, datums, threads, finish.

drawing.py reads a part's sizes off its STEP, and a STEP says nothing about how
true they must be. This module takes what is known about the part (its study,
the chains it stands in, what the owner wrote in a spec) and works out what to
print, under one rule: every tolerance on the sheet carries a mark, and the
table on the sheet says which of three kinds it is.

  C  calculated     from a fit, a bolt's clearance or a tolerance stack-up
  G  given          the spec says so; not checked here beyond its geometry
  S  shop default   nobody asked for it: what the process holds anyway

What nobody said (material, process, how it mounts, a hole that is some tap's
drill size) is listed as open, never filled in.

    loadpath drawing part.step --study study.json --spec order.json

The calculations:
  fit       the hole limits that give the fit's clearance on the mating
            diameter (fits.fit_window: ISO 286 for metal, the house plastic
            windows), rounded inwards to 0.001 mm.
  bolt      the position zone of a clearance hole. A screw of diameter F in a
            hole no smaller than H can sit (H - F)/2 off centre. Two holes
            share that: T = H - F each when both parts have clearance holes,
            T = (H - F)/2 each when the screw is fixed in the other part
            (ASME Y14.5's floating and fixed fastener cases). When the study
            does not say which, the tighter one is used. H is the hole as drawn
            less what the process may take off it. The thread's own maximum
            is taken as its nominal size.
  chain     the chain's limits shared out: every length in it that has no
            tolerance of its own (`tol`) keeps its process tolerance when the
            gap already holds, else all are scaled down together until the
            gap holds by the chain's own goal. Rounded down to 0.01 mm, so the
            printed values hold too; `check` runs the stack-up again on them.

Datums: the face the part mounts on is A. A bore that takes a mating part with
no play, or a pin the study holds the part by, locates it, so it is the zero of
the two directions across it. Bolt holes have clearance and locate nothing:
those directions keep their edge.

Assumed: the study is in the STEP's coordinates. Shop defaults: ISO 2768-m and
Ra 3.2 as machined (Protolabs Network's manufacturing standards, the finish and
tolerance it cuts when a drawing names none,
https://hubs.com/manufacturing-standards, read 2026-12-31); the material's
typical accuracy when printed (dfm_reference); about ISO 8062 CT9 when cast.
"""
from __future__ import annotations

import copy
import json
import math
import os

import numpy as np

from .fits import _family, _process_of, _bias, _cyl_ends, fit_window
from .tolstack import FACE_TOL, ISO_2768, _2768_STEPS, _axis, _from_process, stack_up

__all__ = ["load", "Order", "check", "THREADS"]

THREADS = {"M1.6": 0.35, "M2": 0.4, "M2.5": 0.45, "M3": 0.5, "M4": 0.7, "M5": 0.8, "M6": 1.0, "M8": 1.25, "M10": 1.5,
           "M12": 1.75, "M16": 2.0, "M20": 2.5}                       # ISO 261 coarse pitch, mm
KINDS = {"C": "CALCULATED", "G": "GIVEN", "S": "SHOP DEFAULT"}
ON_AXIS = 0.05                   # mm: a point given for a hole lies this close to its axis (coordinates are typed to 0.1 or 0.01)
NEAR_FACE = 0.3                  # mm: a support's region reaches this far past the face it holds (they are drawn a cell thick)
_SPEC = {"study", "part", "process", "material", "finish", "tolerance", "edges", "mount", "holes", "chains", "buy", "parts", "notes"}
_HOLE = {"id", "at", "diameter", "fit", "mate", "bolt", "otherPart", "thread", "pitch", "class", "depth", "insert", "tol", "source"}
_NO_PLAY = ("press", "transition", "slip")


def _n(x, k=2):
    s = f"{x:.{k}f}"
    return s[1:] if s.strip("-0.") == "" and s.startswith("-") else s


def _keys(d, allowed, what):
    if not isinstance(d, dict):
        raise ValueError(f"{what} must be an object")
    bad = sorted(set(d) - allowed)
    if bad:
        raise ValueError(f"{what}: unknown {', '.join(bad)}; it takes {', '.join(sorted(allowed))}")


def _read(src, base, what):
    """A JSON object given in place or by path, and the folder its own paths start from."""
    if isinstance(src, dict):
        return src, base
    p = os.path.join(base or "", os.path.expanduser(str(src)))
    with open(p) as fh:
        d = json.load(fh)
    if not isinstance(d, dict):
        raise ValueError(f"{what} {src}: not a JSON object")
    return d, os.path.dirname(os.path.abspath(p))


def load(spec=None, study=None, material=None, tolerance=None, base=None):
    """An Order from a spec (path or dict), a study (path or dict) and the
    command line's own words, which win."""
    spec, sbase = _read(spec, base, "spec") if spec is not None else ({}, base)
    _keys(spec, _SPEC, "the drawing spec")
    spec = dict(spec)
    for k, v in (("material", material), ("tolerance", tolerance)):
        if v:
            spec[k] = v
    raw, stbase = (_read(study, base, "study") if study is not None else
                   _read(spec["study"], sbase, "study") if spec.get("study") is not None else (None, None))
    chains = []
    for c in spec.get("chains") or []:
        chains.append(_read(c, sbase, "chain"))
    return Order(spec, raw, stbase, chains)


def _floor(x, step):
    return math.floor(x / step + 1e-6) * step


def share_out(chain, base):
    """The chain's lengths with the tolerances its gap allows: ({link id:
    (half, own half, how it was reached)}, report), or (None, why not)."""
    gap = chain.get("gap") or {}
    if gap.get("min") is None and gap.get("max") is None:
        return None, "it has no gap limits, so it asks nothing of the parts"
    c = {**copy.deepcopy(chain), "samples": 1000}
    first = stack_up(c, base_dir=base)
    own = {r["id"]: r for r in first["contributors"]}
    d = c.get("defaults") or {}
    links = [{"id": f"link{i + 1}", **k} for i, k in enumerate(c["links"])]
    c["links"] = links
    free = [k for k in links if k.get("tol") is None and (d.get("tol") is None or k.get("standard") or k.get("process"))
            and k.get("feature", d.get("feature", "length")) == "length"]
    plain = [dict(k) for k in links]

    def at(half):
        for k, was in zip(links, plain):
            if k["id"] in half:
                k.clear()
                k.update({q: v for q, v in was.items() if q not in ("standard", "process", "material", "feature", "orientation")},
                         tol=half[was["id"]], source="drawing")
        return stack_up(c)
    c.pop("assembly", None)                          # its faces were checked once; the walk is the same each time
    ids = [k["id"] for k in free]
    k = 1.0
    if not first["passes"]:
        if not ids or not at({i: 0.0 for i in ids})["passes"]:
            mv = first["moveNominal"][first["goal"]]
            return None, (f"no tolerance on these parts makes the gap hold; move its nominal by {mv:+.2f} mm" if mv is not None else
                          "the parts with their own tolerance already use up the whole gap")
        lo, hi = 0.0, 1.0
        for _ in range(30):
            k = 0.5 * (lo + hi)
            lo, hi = (k, hi) if at({i: k * own[i]["tol"] for i in ids})["passes"] else (lo, k)
        k = lo
    half = {i: round(_floor(k * own[i]["tol"], 0.01), 2) for i in ids}
    if min(half.values(), default=1.0) <= 0:
        return None, "the gap leaves less than 0.01 mm for some dimension"
    rep = at(half)
    assert rep["passes"], "tolerances rounded down cannot open a gap that held"
    return {i: (half[i], own[i]["tol"], own[i]["source"]) for i in ids}, rep


class Order:
    """What is known about one part, resolved against its STEP by `apply`."""

    def __init__(self, spec, study, study_base, chains):
        self.spec, self.study, self.study_base, self.chains = spec, study, study_base, chains
        self.marks, self.open, self.conflicts, self.shared = [], [], [], {}
        st = study or {}
        self.material = spec.get("material") or (st.get("material") if isinstance(st.get("material"), str) else
                                                 (st.get("material") or {}).get("name") if isinstance(st.get("material"), dict) else
                                                 st["material"][0] if isinstance(st.get("material"), list) and len(st["material"]) == 1
                                                 and isinstance(st["material"][0], str) else None)
        d = {"material": self.material or "pla"}
        if spec.get("process"):
            p = str(spec["process"]).lower()
            d.update({"milling": {}} if p in ("milled", "milling", "cnc", "machined") else
                     {"casting": {}} if p in ("cast", "casting") else {"process": p})
        else:
            d.update({k: st[k] for k in ("process", "milling", "casting") if st.get(k) is not None})
        self.kind, self.build, self.bores = _process_of(d)
        if spec.get("process") and self.kind is None:
            raise ValueError(f"process {spec['process']!r}: it is milled, cast, or a printing process of fits.HOLES")
        if st.get("process") and str((st["process"] or {}).get("buildDirection", "") if isinstance(st["process"], dict) else "") == "auto":
            self.build = None
        self.family = _family({"material": self.material}) if self.material else \
            "metal" if self.kind in ("milled", "cast", "lpbf") else "plastic"

    @property
    def known(self):
        return bool(self.spec or self.study)

    def mark(self, kind, text):
        for m in self.marks:
            if m["kind"] == kind and m["text"] == text:
                return m["mark"]
        name = f"{kind}{1 + sum(m['kind'] == kind for m in self.marks)}"
        self.marks.append({"mark": name, "kind": kind, "text": text})
        return name

    # ---- the general tolerance and finish -------------------------------------

    def general(self, size):
        """(title text, table lines) of what holds where nothing else is printed."""
        t = self.spec.get("tolerance")
        kind = "G" if t else "S"
        cls = str(t or "").upper().replace(" ", "").replace("-", "")
        cls = cls[7:8].lower() if cls.startswith("ISO2768") else None
        if t is None and self.kind == "milled":
            t, cls = "ISO 2768-m", "m"
        elif t is None and self.kind == "cast":
            t = "ISO 8062 CT9 (ABOUT)"
        elif t is None and self.kind:
            try:
                _, half, src = _from_process({"process": self.kind, "material": self.material}, size)
                t = f"\u00b1{_n(half)}"
                self._half = half
                self.mark(kind, f"{t} WHERE NO TOLERANCE IS SHOWN: {src.split(' (')[0].upper()}")
                return f"{t}  [{self.marks[-1]['mark']}]"
            except ValueError:
                pass
        if t is None:
            self.open.append("GENERAL TOLERANCE")
            return None
        text = f"{t.upper() if cls is None else t} WHERE NO TOLERANCE IS SHOWN"
        if cls in ISO_2768:
            steps, lo, prev = [], 0.5, None
            for hi, v in zip(_2768_STEPS, ISO_2768[cls]):
                if prev is not None and prev[2] == v:
                    prev[1] = hi
                else:
                    prev = [lo, hi, v]
                    steps.append(prev)
                lo = hi
                if hi >= size:
                    break
            text += ": " + ", ".join(f"{a:g}-{b:g} \u00b1{v:g}" for a, b, v in steps)
            self._cls = cls
        return f"{t}  [{self.mark(kind, text)}]"

    def _loss(self, dia, axis):
        """The most the process takes off a hole of this diameter (mm)."""
        if getattr(self, "_cls", None):
            return ISO_2768[self._cls][next((i for i, hi in enumerate(_2768_STEPS) if dia <= hi), -1)]
        if self.kind is None:
            return 0.0
        bias, tol, _ = _bias(self.bores, axis, self.build, dia)
        return max(0.0, float(tol) - float(bias))

    def finish(self):
        t = self.spec.get("finish")
        if t:
            return f"{t}  [{self.mark('G', 'FINISH ' + str(t).upper())}]"
        t = {"milled": "AS MACHINED, Ra 3.2 MAX", "cast": "AS CAST"}.get(self.kind, "AS PRINTED, SUPPORTS REMOVED" if self.kind else None)
        if t is None:
            self.open.append("FINISH")
            return None
        return f"{t}  [{self.mark('S', 'FINISH ' + t)}]"

    def edges(self):
        """The line about edges, or None."""
        t = self.spec.get("edges")
        if t:
            return f"EDGES: {str(t).upper()}  [{self.mark('G', 'EDGES')}]"
        return f"EDGES: DEBURRED, NO SHARP BURRS  [{self.mark('S', 'EDGES')}]" if self.kind == "milled" else None

    # ---- how it mounts --------------------------------------------------------

    def mount(self, part):
        """{frame direction: (level or axis coordinate, words, area)} of the
        datums the mounting fixes, the face first."""
        F, out = part["frame"], {}
        raw = self.study or {}

        def level(point, d, why):
            """The flat the point lies on, square to d (or to whichever frame direction has a flat there)."""
            best = None
            for f in part["flats"]:
                if d is not None and abs(f["n"] @ d) < 1 - 1e-6:
                    continue
                off = abs((np.asarray(point, float) - f["o"]) @ f["n"])
                k = int(np.argmax(np.abs(F @ f["n"])))
                if off <= FACE_TOL and abs(F[k] @ f["n"]) > 1 - 1e-8 and (best is None or f["area"] > best[2]):
                    best = (k, float(f["o"] @ F[k]), f["area"])
            if best is None:
                self.conflicts.append(f"MOUNT: NO FLAT FACE AT {' '.join(_n(q) for q in point)}")
            else:
                out.setdefault(best[0], (best[1], why, True))

        m = self.spec.get("mount") or {}
        _keys(m, {"face", "bore"}, "mount")
        if m.get("face"):
            level(m["face"], None, "FACE IT MOUNTS ON")
        elif raw.get("fasteners"):                   # what the screws pull it against
            for f in raw["fasteners"]:
                a = f["direction"]
                a = np.asarray(a, float) if not isinstance(a, str) else _axis(a.lstrip("+-")) * (-1 if a.startswith("-") else 1)
                a = a / np.linalg.norm(a)
                seat = np.asarray(f["seat"], float)
                if f.get("headOn", "this") == "mating":
                    level(seat, a, "FACE THE SCREWS CLAMP TO THE OTHER PART")
                elif f.get("end", "face") == "face":
                    level(seat + float(f["grip"]) * a, a, "FACE THE SCREWS CLAMP TO THE OTHER PART")
        regions = self._supports()
        if not out and regions:
            hit = {}
            for i, f in enumerate(part["flats"]):
                k = int(np.argmax(np.abs(F @ f["n"])))
                if abs(F[k] @ f["n"]) < 1 - 1e-8:
                    continue
                P = part["points"](f)
                if len(P):
                    share = max(float((s.sdf(P) < NEAR_FACE).mean()) for s, fix, _ in regions if fix is None or fix[k]) if \
                        any(fix is None or fix[k] for _, fix, _ in regions) else 0.0
                    key = (k, round(float(f["o"] @ F[k]), 3))
                    hit[key] = hit.get(key, 0.0) + share * f["area"]
            if hit and max(hit.values()) > 0.01 * part["area"]:
                k, z = max(hit, key=hit.get)
                out[k] = (z, "FACE THE STUDY HOLDS IT BY", True)
        # what locates it across that face
        bores = []
        if m.get("bore"):
            bores = [(h, "LOCATES IT") for h in self._find({"at": m["bore"]}, part)]
        else:
            for e in self._entries():
                if e.get("fit") in _NO_PLAY and e.get("held", True):
                    bores += [(h, f"{e['fit'].upper()} FIT, LOCATES IT") for h in self._find(e, part)]
            bores += [(h, "PINNED, LOCATES IT") for h in part["holes"] for s, _, pin in regions if pin and
                      s.sdf(np.array([h.p + 0.5 * sum(h.span()) * h.d]))[0] < NEAR_FACE]
        bores.sort(key=lambda q: -q[0].r)
        for h, why in bores[:1]:
            for k in range(3):
                if abs(h.d @ F[k]) < 1e-6 and k not in out:
                    out[k] = (float(h.p @ F[k]), f"AXIS OF \u00d8{_n(2 * h.r)} HOLE, {why}", False)
        if not out:
            self.open.append("HOW IT MOUNTS (DATUMS ARE ITS LARGEST FACES)")
        return out

    def _supports(self):
        """[(shape, which of x y z it holds, is it a pin)] of the study's supports."""
        if not self.study or not self.study.get("supports") or not isinstance(self.study["supports"], list):
            return []
        from .spec import study_from_dict
        try:
            st = study_from_dict(copy.deepcopy(self.study), base_dir=self.study_base)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self.conflicts.append(f"THE STUDY DID NOT READ, SO ITS SUPPORTS SET NO DATUM: {str(exc)[:80].upper()}")
            return []
        screws = {f"{f.get('id') or f'fastener-{i}'}-bore" for i, f in enumerate(self.study.get("fasteners") or [])}
        out = []
        for s in st.supports:
            if s.region in screws:
                continue
            shape = s.shape if s.shape is not None else st.region_shape(s.region)[0]
            out.append((shape, tuple(s.fix) if s.fix is not None else None, bool(s.pin)))
        return out

    # ---- holes ----------------------------------------------------------------

    def _entries(self):
        """What the spec and the study say about holes, one dict each."""
        out = []
        for i, e in enumerate(self.spec.get("holes") or []):
            _keys(e, _HOLE, f"holes[{i}]")
            if (e.get("at") is None) == (e.get("diameter") is None):
                raise ValueError(f"holes[{i}]: give `at` (a point on its axis) or `diameter` (every hole of that size)")
            if sum(e.get(k) is not None for k in ("fit", "bolt", "thread", "insert", "tol")) != 1:
                raise ValueError(f"holes[{i}]: give one of fit, bolt, thread, insert or tol")
            out.append({**e, "from": "spec"})
        raw = self.study or {}
        for k in raw.get("keepOut") or []:
            if isinstance(k, dict) and k.get("fit") not in (None, "none", "nominal") and isinstance(k.get("shape"), dict):
                ends = _cyl_ends(k["shape"]) if k["shape"].get("type") in ("cylinder", "tube") else None
                if ends is not None:
                    out.append({"id": k.get("id"), "at": 0.5 * (ends[0] + ends[1]), "fit": k["fit"],
                                "mate": float(k.get("mate", 2 * float(k["shape"]["r"]))), "from": "study"})
        for i, f in enumerate(raw.get("fasteners") or []):
            size = f.get("size")
            e = {"id": f.get("id") or f"fastener-{i}", "at": f["seat"], "from": "study"}
            if f.get("end", "face") == "thread":
                if f.get("insert"):
                    out.append({**e, "insert": f"{size or ''} INSERT, OD {_n(float(f['insert']))}".strip()})
                elif size:
                    out.append({**e, "thread": size, "depth": f.get("threadLength")})
            elif size:
                out.append({**e, "bolt": size})
        return out

    def _find(self, e, part):
        if e.get("at") is not None:
            q = np.asarray(e["at"], float)
            return [h for h in part["holes"] if np.linalg.norm(np.cross(q - h.p, h.d)) <= ON_AXIS]
        return [h for h in part["holes"] if any(abs(2 * s.r0 - float(e["diameter"])) < 0.01 for r in h.runs for s in r if not s.cone)]

    def holes(self, part):
        """Give every hole its lines: h.spec, and the records the grader recomputes."""
        for h in part["holes"]:
            h.spec, h.asked = [], []
        for e in self._entries():
            found = self._find(e, part)
            name = str(e.get("id") or (f"\u00d8{e['diameter']:g}" if e.get("diameter") else "HOLE AT " + " ".join(f"{q:g}" for q in e["at"])))
            if not found:
                self.conflicts.append(f"{name.upper()}: NO HOLE THERE IN THE STEP")
            for h in found:
                if any(a["what"] != "bolt" or e.get("bolt") for a in h.asked):
                    if e["from"] == "study":         # the spec's word stands
                        continue
                    raise ValueError(f"{name}: two entries for one hole")
                self._one(e, h, name.upper())
        taps = {}
        for h in part["holes"]:
            if h.asked or self.kind not in (None, "milled", "cast", "lpbf"):
                continue
            for size, pitch in THREADS.items():
                if abs(2 * h.r - (float(size[1:]) - pitch)) < 0.026:                       # the tap's drill, to its 0.05 mm step
                    taps.setdefault((size, _n(2 * h.r)), []).append(h.id)
        self.open += [f"IS \u00d8{d} ({len(v)}x) TO BE TAPPED {s}?" for (s, d), v in sorted(taps.items())]

    def _one(self, e, h, name):
        walls = [s for r in h.runs for s in r if not s.cone]
        core = 2 * h.r
        if e.get("fit"):
            mate = float(e.get("mate") or e.get("diameter") or core)
            dia = min((2 * s.r0 for s in walls), key=lambda q: abs(q - mate), default=core)
            win = fit_window(e["fit"], mate, self.family)
            if win["lo"] is None:
                return
            lo, hi = math.ceil(win["lo"] * 1000 - 1e-6) / 1000, _floor(win["hi"], 0.001)
            mk = self.mark("C", f"{e['fit'].upper()} FIT ON A \u00d8{_n(mate, 3)} MATING PART: CLEARANCE {win['clearance'][0]:+.3f} TO "
                                f"{win['clearance'][1]:+.3f}, {win['standard']}")
            h.spec.append(f"\u00d8{_n(dia)} FINISHED \u00d8{_n(lo, 3)} TO \u00d8{_n(hi, 3)}  [{mk}]")
            h.asked.append({"what": "fit", "fit": e["fit"], "mate": mate, "family": self.family, "lo": lo, "hi": hi, "mark": mk, "drawn": dia})
            if abs(dia - 0.5 * (lo + hi)) > max(0.5, 0.02 * mate):
                self.conflicts.append(f"{name}: DRAWN \u00d8{_n(dia)}, THE FIT NEEDS \u00d8{_n(lo, 3)} TO \u00d8{_n(hi, 3)}")
        elif e.get("bolt"):
            size = str(e["bolt"]).upper()
            if size not in THREADS:
                raise ValueError(f"{name}: bolt must be one of {', '.join(THREADS)}")
            other = e.get("otherPart")
            if other not in (None, "clearance", "thread"):
                raise ValueError(f"{name}: otherPart is 'clearance' or 'thread'")
            loss = self._loss(core, h.d)
            F, H = float(size[1:]), core - loss
            T = _floor((H - F) * (1.0 if other == "clearance" else 0.5), 0.01)
            if T <= 0:
                self.conflicts.append(f"{name}: \u00d8{_n(core)} MAY COME OUT AT \u00d8{_n(H)}, TOO TIGHT FOR {size}")
                return
            why = {"clearance": "BOTH PARTS HAVE CLEARANCE HOLES, T = H - F", "thread": "SCREW FIXED IN THE OTHER PART, T = (H - F)/2",
                   None: "SCREW TAKEN AS FIXED IN THE OTHER PART, T = (H - F)/2"}[other]
            mk = self.mark("C", f"{size} THROUGH \u00d8{_n(core)}, SMALLEST \u00d8{_n(H)}: {why}")
            h.spec.append(f"FOR {size}, POSITION \u00d8{_n(T)} TO A B C  [{mk}]")
            h.asked.append({"what": "bolt", "size": size, "T": T, "H": H, "loss": loss, "core": core, "other": other, "mark": mk})
        elif e.get("thread"):
            size = str(e["thread"]).upper()
            if size not in THREADS:
                raise ValueError(f"{name}: thread must be one of {', '.join(THREADS)} (give a fine one with `pitch`)")
            pitch, major = float(e.get("pitch") or THREADS[size]), float(size[1:])
            deep = e.get("depth")
            lo, hi = h.span()
            through = h.open_lo[0] and h.open_hi[-1] and len(h.runs) == 1
            if deep is not None and float(deep) > hi - lo + 1e-6:
                self.conflicts.append(f"{name}: THREAD {_n(float(deep))} DEEP IN A HOLE {_n(hi - lo)} DEEP")
            if deep is None and not through:
                self.open.append(f"THREAD DEPTH OF {name}")
            if not major - 1.0825 * pitch - 0.05 <= core <= major + 0.01:
                self.conflicts.append(f"{name}: \u00d8{_n(core)} IS NO CORE OF {size} x {pitch:g}")
            cls = e.get("class")
            mg = self.mark("G", f"THREADS AS THE {e['from'].upper()} SAYS")
            text = f"{size} x {pitch:g}" + (f" - {cls}" if cls else "") + (f" x {_n(float(deep))} DEEP" if deep is not None else " THRU" if through else "") + f"  [{mg}]"
            if not cls:
                text += f", CLASS 6H  [{self.mark('S', 'THREAD CLASS 6H (ISO 965-1, MEDIUM FIT)')}]"
            if abs(core - (major - pitch)) > 0.026:
                text += f", TAP DRILL \u00d8{_n(major - pitch)}"
            h.spec.append(text)
            h.asked.append({"what": "thread", "size": size, "pitch": pitch, "depth": deep, "core": core})
        elif e.get("insert"):
            h.spec.append(f"FOR {str(e['insert']).upper()}  [{self.mark('G', 'INSERTS AS THE ' + e['from'].upper() + ' SAYS')}]")
            h.asked.append({"what": "insert"})
        else:
            t = e["tol"]
            lo, hi = (float(t[0]), float(t[1])) if isinstance(t, (list, tuple)) else (-abs(float(t)), abs(float(t)))
            src = e.get("source")
            mk = self.mark("G", f"HOLE TOLERANCE: {str(src).upper() if src else 'NO SOURCE NAMED'}")
            dia = float(e.get("diameter") or core)
            h.spec.append(f"\u00d8{_n(dia)} " + (f"\u00b1{hi:g}" if abs(lo + hi) < 1e-9 else f"{lo:+g}/{hi:+g}") + f"  [{mk}]")
            h.asked.append({"what": "tol", "lo": lo, "hi": hi})

    # ---- lengths a chain needs --------------------------------------------------

    def lengths(self, part, name):
        """The chains' dimensions on this part: [{k, a, b, half, mark, chain, link}], a and b along frame direction k."""
        out = []
        for i, (chain, base) in enumerate(self.chains):
            title = str(chain.get("name") or f"chain {i + 1}")
            if i not in self.shared:
                self.shared[i] = share_out(chain, base)
            half, rep = self.shared[i]
            product = name.rpartition("/")[0]        # one solid of a product: the chain may name the product
            mine = [(k.get("id") or f"link{j + 1}", k) for j, k in enumerate(chain["links"]) if k.get("part") in {name, product} - {""}]
            if not mine:
                continue
            if half is None:
                self.conflicts.append(f"{title.upper()}: {rep.upper()}")
                continue
            ax = _axis(chain.get("axis", "z"))
            for lid, k in mine:
                if lid not in half or not k.get("planes"):
                    continue
                t, own, src = half[lid]
                got = self._place([float(q) for q in k["planes"]], ax, part)
                if got is None:
                    if k["part"] == product:         # then another of its solids has the faces, or grade_set says none does
                        continue
                    self.conflicts.append(f"{title.upper()}: {lid.upper()} IS NOT BETWEEN TWO FLAT FACES OF THIS PART")
                    continue
                d, a, b = got
                g = chain["gap"]
                lim = " AND ".join(f"{w} {_n(float(g[q]))}" for q, w in (("min", "AT LEAST"), ("max", "AT MOST")) if g.get(q) is not None)
                r = rep["rss" if rep["goal"] == "rss" else "worst"]["range"]
                mk = self.mark("C", f"STACK-UP '{title.upper()}': GAP {lim}, COMES OUT {_n(r[0])} TO {_n(r[1])} "
                                    f"({'ROOT SUM SQUARE' if rep['goal'] == 'rss' else 'WORST CASE'}, {len(chain['links'])} LENGTHS)")
                if t < own - 1e-9:
                    self.conflicts.append(f"{title.upper()}: NEEDS \u00b1{_n(t)} HERE, TIGHTER THAN \u00b1{_n(own)} ({src.split(' (')[0].upper()})")
                out.append({"k": d, "a": a, "b": b, "half": t, "own": own, "mark": mk, "chain": i, "link": lid})
        return out

    @staticmethod
    def _place(planes, ax, part):
        """Two planes of the assembly on the part as it is drawn: (frame direction, a, b). The chain may walk
        through any placement of a part placed several times."""
        F = part["frame"]
        for M in part["placements"]:                 # 4 x 4, that placement to the drawn one
            d = M[:3, :3] @ ax
            k = int(np.argmax(np.abs(F @ d)))
            if abs(F[k] @ d) < 1 - 1e-8:
                continue
            at = [float((M[:3, :3] @ (v * ax) + M[:3, 3]) @ F[k]) for v in planes]
            lev = [float(f["o"] @ F[k]) for f in part["flats"] if abs(f["n"] @ F[k]) > 1 - 1e-8]
            near = [min(lev, key=lambda q: abs(q - v), default=math.inf) for v in at]
            if all(abs(q - v) <= FACE_TOL for q, v in zip(near, at)):
                return k, near[0], near[1]
        return None

    # ---- what the sheet says about it ---------------------------------------------

    def table(self):
        """The lines that explain the marks."""
        out = []
        for m in sorted(self.marks, key=lambda m: ("CGS".index(m["kind"]), int(m["mark"][1:]))):
            if m["text"] == "EDGES":
                continue
            out.append(f"[{m['mark']}] {KINDS[m['kind']]}: {m['text']}")
        return out


# ---- the grader's side ----------------------------------------------------------------

def check(report, page):
    """What is wrong with the tolerances of a sheet: a list of sentences.
    `page` is the text read back from the DXF. Every calculated number is
    worked out again from the printed ones."""
    import re

    bad = []
    marks = {m["mark"]: m for m in report["marks"]}
    for mk in sorted(set(re.findall(r"\[([CGS]\d+)\]", page)) - set(marks)):
        bad.append(f"[{mk}] is on the sheet and nothing says what it is")
    for mk, m in marks.items():
        if m["text"] != "EDGES" and f"[{mk}] {KINDS[m['kind']]}: " not in page:
            bad.append(f"[{mk}] is not explained on the sheet")
    for line in page.split("\n"):                    # a tolerance with no mark says neither who asked nor why
        if line.startswith("    "):                  # inside a note, where the table itself is
            continue
        if re.search(r"\u00b1|FINISHED|POSITION \u00d8", line) and not re.search(r"\[[CGS]\d+\]", line):
            bad.append(f"no mark on: {line}")
    for d in report["dimensions"]:
        for x in d.get("spec", []):
            if x not in page:
                bad.append(f"{d['of'][0]}: not on the sheet: {x}")
        text = " ".join(d.get("spec", []))
        for a in d.get("asked", []):
            if a["what"] == "fit":
                got = re.search(r"FINISHED \u00d8(\d+\.\d+) TO \u00d8(\d+\.\d+)", text)
                w = fit_window(a["fit"], a["mate"], a["family"])
                if not got or float(got[1]) < w["lo"] - 1e-6 or float(got[2]) > w["hi"] + 1e-6 or float(got[1]) >= float(got[2]):
                    bad.append(f"{d['of'][0]}: the limits do not give a {a['fit']} fit on {a['mate']}")
            elif a["what"] == "bolt":
                got = re.search(r"FOR (M[\d.]+), POSITION \u00d8(\d+\.\d+)", text)
                # two worst holes, each off by half its zone, the screw between them
                room = (a["core"] - a["loss"] - float(got[1][1:])) / (1 if a["other"] == "clearance" else 2) if got else -1
                if not got or float(got[2]) > room + 1e-6:
                    bad.append(f"{d['of'][0]}: the position zone is wider than the {a['size']} screw's clearance")
    return bad


def check_chains(order, reports, whole=True):
    """Every chain again with the tolerances its sheets print: sentences for those that do not hold.
    `whole`: the reports are every part's, so each length has to be on one."""
    import re

    bad = []
    for i, (chain, _) in enumerate(order.chains):
        half, rep = order.shared.get(i, (None, "not used"))
        if half is None:
            bad.append(f"chain {chain.get('name') or i + 1}: {rep}")
            continue
        printed = {q["link"]: float(re.search(r"\u00b1(\d+\.\d+)", d["printed"])[1])
                   for r in reports for d in r["dimensions"] if d["kind"] == "chain" for q in [d] if q["chain"] == i}
        c = copy.deepcopy(chain)
        c.pop("assembly", None)
        for j, k in enumerate(c["links"]):
            lid = k.get("id") or f"link{j + 1}"
            if lid in half:
                if whole and lid not in printed:
                    bad.append(f"chain {chain.get('name') or i + 1}: {lid} is on no sheet")
                for q in ("standard", "process", "material", "feature", "orientation"):
                    k.pop(q, None)
                k.update(tol=printed.get(lid, half[lid][0]), source="as printed")
        if not stack_up(c)["passes"]:
            bad.append(f"chain {chain.get('name') or i + 1}: does not hold with the printed tolerances")
    return bad
