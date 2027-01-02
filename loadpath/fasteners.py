"""
Fasteners as interfaces, not bosses.

A bolted joint needs very little of the part to be fixed: a flat ring for
the head or washer to bear on, a flat ring where it clamps against the
mating part (or a sleeve of material for the thread, an insert or a nut), a
clear hole, and a clear path for the head and the driver. Drawing a solid
boss round all of that (the old habit) preserves material the joint does not
need; drawing only the hole loses the clamp. This expands a `fasteners`
entry into exactly those preserve and keep-out regions, plus a self-balanced
preload case that squeezes the seat towards the far end, so the optimizer
grows its own compression cone between them instead of inheriting a solid
cylinder.

    "fasteners": [{
      "id": "top", "size": "M5",
      "seat": [6, 0, -20],          # centre of the face the head bears on
      "direction": "-x",            # from the seat into the part, the way the screw goes
      "grip": 6,                    # mm from the seat to the far end
      "end": "face",                # "face" (clamps on a mating part), "thread", or "none"
      "headOn": "this",             # "mating": the head is on the mating part, which bears on
                                    # this part at the seat (no head or driver path to keep clear)
      "threadLength": 8,            # end = "thread": engagement length past the grip
      "insert": 6.4,                # optional: heat-set insert or nut OD; else a tapped hole
      "preload": 600,               # N; default from the seat's bearing area
      "fit": "normal"               # the clearance hole: "close", "normal" (ISO 273 medium, the
                                    # default) or "loose"; drawn for the process (fits.py)
    }]

A screw driven from the mating part into this one is `"headOn": "mating"`,
`"end": "thread"`: the seat is then where the mating part clamps down, and
only the bore and the tap are kept clear.

What holds a screw's part along the screw: a bore held across the screw
only (as above) leaves the part free along it, and where nothing else in
the supports holds that direction (the usual case beside a push support
on the face the part sits on), the screw itself does, one way: its head
bears on the seat and pulls the part toward the far end (`headOn: "this"`),
or its thread pulls it toward the seat (`headOn: "mating"`, `end:
"thread"`). That hold is added as a seat (a push support on the head's
bearing face, or on the thread) for each screw whose bore is a support.
A wall-mounted part pried off the wall then bears on its heads and its
heel, as it does; before, nothing held it and the solve flew off
(held-out batch 3: four of six studies written that way).

Regions it adds, by id: `<id>-bore`, `<id>-head` (unless the head is on
the other part; and `<id>-tap` for a thread) as keep-outs; `<id>-seat` and `<id>-face` or `<id>-thread` as
preserves. Supports and loads can name any of them. Hold a bore across
the screw only (`"fix": "yz"` for a screw along x): fixed along it too,
the bore would hold the preload ring and the preload would do nothing.
"""
from __future__ import annotations

import copy

import numpy as np

__all__ = ["expand_fasteners", "METRIC", "GRADES"]

# ISO metric: (medium clearance hole, ISO 4762 socket head diameter), mm. M1.4 and M1.6: DIN 84 cheese heads (2.6 and 3.0,
# fasten.it/norms/norm/din_84), the screws that close watches and bands.
# The heads were a mix of pan, socket and washer sizes (M4 8.5 mm): a brief
# with 8 mm M4 counterbores read 678 mm^3 of keep-out intrusion against the
# default's 10.5 mm head keep-out (2026-11-01). Give `head` for a washer or a
# pan head, `counterbore` for the pocket the head sits in.
METRIC = {"M1.4": (1.6, 2.6), "M1.6": (1.8, 3.0), "M2": (2.4, 3.8), "M2.5": (2.9, 4.5), "M3": (3.4, 5.5), "M4": (4.5, 7.0),
          "M5": (5.5, 8.5), "M6": (6.6, 10.0), "M8": (9.0, 13.0), "M10": (11.0, 16.0)}
# Property class: (tensile strength Rm, proof/yield Rp, MPa) of the steel screw (ISO 898-1; ISO 3506 for
# stainless). The default is 4.8, what a hardware-store screw is when nobody says.
GRADES = {"4.6": (400.0, 240.0), "4.8": (400.0, 320.0), "5.8": (500.0, 400.0), "8.8": (800.0, 640.0),
          "10.9": (1000.0, 900.0), "12.9": (1200.0, 1080.0), "A2-70": (700.0, 450.0), "A4-80": (800.0, 600.0)}
_AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


def _direction(v, label):
    if isinstance(v, str):
        s = v.strip().lower()
        sign = -1.0 if s.startswith("-") else 1.0
        ax = s.lstrip("+-")
        if ax not in _AXES:
            raise ValueError(f"{label}.direction must be like '-x' or a vector, got {v!r}")
        return sign * np.asarray(_AXES[ax], float)
    a = np.asarray(v, float).reshape(-1)
    if a.shape != (3,) or not np.linalg.norm(a) > 0:
        raise ValueError(f"{label}.direction must be like '-x' or a non-zero vector")
    return a / np.linalg.norm(a)


def _tube(p0, p1, r, r_inner=0.0):
    out = {"type": "cylinder", "p0": np.round(p0, 4).tolist(), "p1": np.round(p1, 4).tolist(), "r": float(r)}
    if r_inner:
        out["rInner"] = float(r_inner)
    return out


def _box_bounds(b: dict):
    """An inline box's bounds: min and max, or center and size, turned by axes or not."""
    if "min" in b:
        return np.asarray(b["min"], float), np.asarray(b["max"], float)
    c, ext = np.asarray(b["center"], float), 0.5 * np.asarray(b["size"], float)
    if b.get("axes") is not None:
        e1, e2 = (np.asarray(x, float) / np.linalg.norm(x) for x in b["axes"])
        ext = np.abs(np.stack([e1, e2, np.cross(e1, e2)], 1)) @ ext
    return c - ext, c + ext


def _exit_distance(d: dict, p, direction) -> float:
    """How far from p along `direction` the ray leaves the bounding box of
    the design space's boxes (0 when it has none)."""
    ds = d.get("designSpace") or []
    boxes = [s for s in (ds if isinstance(ds, list) else [ds]) if isinstance(s, dict) and s.get("type") == "box"]
    if not boxes:
        return 0.0
    los, his = zip(*(_box_bounds(b) for b in boxes))
    lo = np.min(los, axis=0)
    hi = np.max(his, axis=0)
    p, u = np.asarray(p, float), np.asarray(direction, float)
    t = np.inf
    for k in range(3):
        if u[k] > 1e-12:
            t = min(t, (hi[k] - p[k]) / u[k])
        elif u[k] < -1e-12:
            t = min(t, (lo[k] - p[k]) / u[k])
    return float(max(t, 0.0)) if np.isfinite(t) else 0.0


def _held_axes(supports) -> np.ndarray:
    """Which axes the study's fixed supports (not seats, not pins) hold."""
    held = np.zeros(3, bool)
    for s in supports or []:
        if not isinstance(s, dict) or s.get("push") is not None:
            continue
        fix = s.get("fix", "all")
        if fix == "all":
            held[:] = True
        elif isinstance(fix, str) and fix != "pin":
            held |= np.array([a in fix for a in "xyz"])
        elif isinstance(fix, (list, tuple)) and len(fix) == 3:
            held |= np.array([bool(v) for v in fix])
    return held


def _screw_holds(d: dict, fs, preloads=None) -> list:
    """Seats for the screws that hold the part along their axis (module
    docstring): one per screw whose bore (or tap) is a support, when no
    fixed support holds that axis. When the study's seats have friction,
    each takes its screw's preload (`preloads`: N by fastener id): the
    clamp is what the joint's friction holds by (pushseat.py)."""
    supports = d.get("supports") or []
    held = _held_axes(supports)
    named = {s.get("region") for s in supports if isinstance(s, dict) and s.get("push") is None}
    rough = any(isinstance(s, dict) and s.get("push") is not None and (s.get("friction") or 0) > 0
                for s in supports)
    keep = 1.0
    if rough:
        from .durability import clamp_retention
        from .materials import material_from_spec

        mat_in = d.get("material", "pla")
        keep = clamp_retention(material_from_spec(mat_in[0] if isinstance(mat_in, list) else mat_in),
                               d.get("durability"))
    out = []
    for i, f in enumerate(fs):
        fid = f.get("id") or f"fastener-{i}"
        if not ({f"{fid}-bore", f"{fid}-tap"} & named):
            continue
        a = _direction(f["direction"], f"fasteners[{i}]")
        if (held & (np.abs(a) > 0.1)).any():
            continue
        head_on = str(f.get("headOn", "this"))
        hold = None
        if head_on == "this":
            # the head bears on the seat ring (a face one cell wide of
            # annulus under the head finds no node on a coarse grid)
            hold = {"region": f"{fid}-seat", "push": a.tolist()}
        elif head_on == "mating" and str(f.get("end", "face")) == "thread":
            hold = {"region": f"{fid}-thread", "push": (-a).tolist()}
        if hold is not None:
            if rough and (preloads or {}).get(fid, 0.0) > 0:
                # what the clamp keeps over the joint's life (durability.clamp_retention):
                # the friction it holds by in every case is the relaxed one
                hold["preload"] = float(preloads[fid]) * keep
                hold["_relaxed"] = True
            out.append(hold)
    return out


def _seat_slabs(d: dict, fs) -> None:
    """A thin box support over the whole face a screw goes through, fixed along the screw, is the
    plate the part is bolted to, and a plate pushes: it cannot pull. Written as a fix it holds the
    part down everywhere, so a load that lifts or tips it reads far too strong (a stepper bracket
    read SF 3.5, and 0.98 held under its two bolts; brief evals 2026-11-01). It becomes a seat
    (push away from the plate) and the screws hold the part along their axes, as they do. Only
    for inline boxes against inline box design spaces; the thickness limit is the one `check`
    used to warn on (1.5 mm), the face cover 40% of the design space's."""
    ds = d.get("designSpace")
    ds = [ds] if isinstance(ds, dict) else list(ds or [])
    if not ds or not all(isinstance(b, dict) and b.get("type") == "box" and "min" in b and "max" in b for b in ds):
        return
    lo = np.min([np.asarray(b["min"], float) for b in ds], axis=0)
    hi = np.max([np.asarray(b["max"], float) for b in ds], axis=0)
    ext = np.maximum(hi - lo, 1e-9)
    for sp in d.get("supports") or []:
        sh = sp.get("shape") if isinstance(sp, dict) else None
        if not isinstance(sh, dict) or sh.get("type") != "box" or sp.get("push") is not None or sp.get("fix") == "pin":
            continue
        slo, shi = _box_bounds(sh)
        size = np.minimum(shi, hi) - np.maximum(slo, lo)
        thin = int(np.argmin(size))
        fix = sp.get("fix", "all")
        held = True if fix == "all" else ("xyz"[thin] in fix if isinstance(fix, str) else bool(fix[thin]))
        if size[thin] > 1.5 or not held:
            continue
        others = [a for a in range(3) if a != thin]
        if np.prod(np.clip(size[others], 0, None)) < 0.4 * np.prod(ext[others]):
            continue
        if not any(abs(np.asarray(_direction(f["direction"], "fasteners"), float)[thin]) > 0.9 for f in fs):
            continue
        sign = 1.0 if shi[thin] - lo[thin] < hi[thin] - slo[thin] else -1.0
        sp.pop("fix", None)
        sp["push"] = ("+" if sign > 0 else "-") + "xyz"[thin]
        # the screws now hold the part along their axes: each bore (or tap) that nothing names yet
        # is held across the screw, which is what _screw_holds builds the along-screw hold on
        named = {x.get("region") for x in d.get("supports") or [] if isinstance(x, dict)}
        across = "".join(c for k, c in enumerate("xyz") if k != thin)
        for i, f in enumerate(fs):
            fid = f.get("id") or f"fastener-{i}"
            if abs(np.asarray(_direction(f["direction"], "fasteners"), float)[thin]) <= 0.9:
                continue
            tap = str(f.get("headOn", "this")) == "mating" and str(f.get("end", "face")) == "thread"
            reg = f"{fid}-tap" if tap else f"{fid}-bore"
            if reg not in named and f"{fid}-bore" not in named and f"{fid}-tap" not in named:
                d["supports"].append({"region": reg, "fix": across})


def expand_fasteners(d: dict) -> dict:
    """The study with each `fasteners` entry turned into regions and a
    preload case. Returns d itself when there are none."""
    fs = d.get("fasteners")
    if not fs:
        return d
    from .materials import material_from_spec

    d = copy.deepcopy(d)
    _seat_slabs(d, fs)
    preserve = list(d.get("preserve") or [])
    keep_out = list(d.get("keepOut") or [])
    mat_in = d.get("material", "pla")
    mat = material_from_spec(mat_in[0] if isinstance(mat_in, list) else mat_in)
    preload_loads = []
    joints = []
    info = []
    for i, f in enumerate(fs):
        label = f"fasteners[{i}]"
        fid = f.get("id") or f"fastener-{i}"
        size = f.get("size")
        if size is not None and size not in METRIC:
            raise ValueError(f"{label}.size must be one of {sorted(METRIC)} (or give diameter and head)")
        hole, head = METRIC[size] if size else (None, None)
        hole = float(f.get("hole", hole or 0.0)) or (1.1 * float(f["diameter"]) if "diameter" in f else None)
        head = float(f.get("head", head or 0.0)) or None
        if not hole or not head:
            raise ValueError(f"{label} needs a size (e.g. 'M5') or diameter and head (mm)")
        nominal = float(f.get("diameter", hole / 1.1))
        if "seat" not in f or "direction" not in f or "grip" not in f:
            raise ValueError(f"{label} needs seat (point), direction (into the part) and grip (mm)")
        seat = np.asarray(f["seat"], float)
        a = _direction(f["direction"], label)
        grip = float(f["grip"])
        if grip < 0 or (grip == 0 and str(f.get("end", "face")) != "thread"):
            raise ValueError(f"{label}.grip is mm from the seat to the far end: > 0, or 0 for a thread or "
                             "insert that starts right at the seat")
        end_kind = str(f.get("end", "face"))
        grade = str(f.get("grade", "4.8"))
        if grade not in GRADES:
            raise ValueError(f"{label}.grade must be one of {sorted(GRADES)} (default 4.8, the common hardware-store screw)")
        info.append({"id": fid, "size": size, "diameter": nominal, "axis": a.tolist(), "end": end_kind,
                     "headOn": str(f.get("headOn", "this")), "grade": grade,
                     "threadLength": float(f.get("threadLength", 2.0 * nominal)) if end_kind == "thread" else 0.0,
                     "insert": float(f["insert"]) if f.get("insert") else None,
                     "grip": grip, "head": head})
        if "insertPullout" in f:
            rating = f["insertPullout"]
            if end_kind != "thread" or not info[-1]["insert"] or not 0 < info[-1]["insert"] < np.inf:
                raise ValueError(f"{label}.insertPullout needs end 'thread' and a positive insert diameter")
            force = rating.get("force") if isinstance(rating, dict) else None
            if (isinstance(force, bool) or not isinstance(force, (int, float)) or not 0 < force < np.inf
                    or not isinstance(rating.get("source"), str) or not rating["source"].strip()):
                raise ValueError(f"{label}.insertPullout needs a positive finite force (N) and a source citation")
            info[-1]["insertPullout"] = {"force": force, "source": rating["source"].strip()}
        if end_kind not in ("face", "thread", "none"):
            raise ValueError(f"{label}.end must be 'face', 'thread' or 'none'")
        head_on = str(f.get("headOn", "this"))
        if head_on not in ("this", "mating"):
            raise ValueError(f"{label}.headOn must be 'this' or 'mating'")
        # the rings: a little wider than the head, a couple of layers thick;
        # the thread sleeve's wall about a third of the screw's diameter.
        # (The optimizer adds what the loads need around them.)
        wall = float(f.get("wall", max(1.0, 0.15 * nominal)))
        ring = float(f.get("ring", max(2.0, 0.4 * nominal)))
        sleeve = float(f.get("sleeveWall", max(1.5, 0.35 * nominal)))
        # The driver comes in from outside the part, so by default its path
        # runs on until it leaves the design space: a fixed 60 mm path ended
        # inside the wall bracket's 120 mm arm, the optimizer built on along
        # the driver's line past it, and verify read the bore closed there
        # (wall-bracket-fasteners, every fraction from 4% to 19%).
        driver = float(f.get("driver", max(60.0, _exit_distance(d, seat, -a) + 2.0)))
        end = seat + a * grip
        r_ring = 0.5 * head + wall
        # the clearance hole's fit (fits.py): ISO 273 medium unless set, or the
        # given hole held as drawn
        fit = f.get("fit", "nominal" if "hole" in f else "normal")
        bore = {"id": f"{fid}-bore", "shape": _tube(seat - a * 1.0, end + a * 2.0, 0.5 * hole), "fit": fit}
        if fit in ("close", "normal", "loose"):
            bore.update({"mate": nominal, "_size": size})
        keep_out.append(bore)
        if head_on == "this":
            # as wide as the seat ring: a head path narrower than the ring
            # leaves a sub-millimetre lip of ring standing round it
            cb = f.get("counterbore")
            if cb is not None and float(cb) <= head:
                raise ValueError(f"{label}.counterbore ({float(cb):g} mm) must be wider than the head ({head:g} mm)")
            r_head = 0.5 * float(cb) if cb is not None else max(0.5 * head + 0.5, r_ring)
            keep_out.append({"id": f"{fid}-head", "shape": _tube(seat, seat - a * driver, r_head), "fit": "none"})
        preserve.append({"id": f"{fid}-seat", "shape": _tube(seat, seat + a * ring, r_ring, 0.5 * hole)})
        far = None
        if end_kind == "face":
            far = f"{fid}-face"
            preserve.append({"id": far, "shape": _tube(end - a * ring, end, r_ring, 0.5 * hole)})
        elif end_kind == "thread":
            tl = float(f.get("threadLength", 2.0 * nominal))
            insert = f.get("insert")
            r_hole = 0.5 * float(insert) if insert else 0.42 * nominal     # insert bore, or tap drill
            r_sleeve = (0.5 * float(insert) if insert else 0.5 * nominal) + sleeve
            far = f"{fid}-thread"
            keep_out.append({"id": f"{fid}-tap", "shape": _tube(end - a * 0.5, end + a * (tl + 1.0), r_hole)})
            preserve.append({"id": far, "shape": _tube(end, end + a * tl, r_sleeve, r_hole)})
        if far is not None:
            if "preload" in f:
                p = float(f["preload"])
            else:
                # a quarter of what the seat can bear: plastics creep under
                # sustained bearing stress
                area = 0.25 * np.pi * (head ** 2 - hole ** 2)
                p = 0.25 * mat.strength * area
                # ...and no more than a class 8.8 screw is tightened to (about
                # 60% of its proof load on the stress area): a titanium seat
                # read 10 kN for an M4, three times what the screw carries
                screw = 0.6 * 600.0 * 0.25 * np.pi * (0.83 * nominal) ** 2
                p = min(p, screw)
            if p > 0:
                joints.append({"id": fid, "preload": p, "area": 0.25 * np.pi * (head ** 2 - hole ** 2),
                               "axis": a.tolist()})
                preload_loads.append((fid, {"region": f"{fid}-seat", "force": (a * p).tolist()}))
                preload_loads.append((fid, {"region": far, "force": (-a * p).tolist()}))
    d["preserve"] = preserve
    d["keepOut"] = keep_out
    holds = _screw_holds(d, fs, {j["id"]: j["preload"] for j in joints})
    if holds:
        d["supports"] = list(d.get("supports") or []) + holds
    # a screw whose head seat takes its preload clamps in every case (pushseat.py), at what
    # the clamp keeps over its life; the preload case is the fresh clamp: the seat's
    # relaxed share plus a pair of forces for the share still to relax
    clamped = {(h["region"][:-len("-seat")] if h["region"].endswith("-seat") else h["region"][:-len("-thread")]):
               h["preload"] for h in holds if h.get("preload")}
    if preload_loads:
        loads = []
        for fid, ld in preload_loads:
            if fid in clamped:
                full = next(j["preload"] for j in joints if j["id"] == fid)
                rest = 1.0 - clamped[fid] / full if full > 0 else 0.0
                if rest <= 1e-6:
                    continue
                ld = {**ld, "force": [rest * v for v in ld["force"]]}
            loads.append(ld)
        cases = list(d.get("loadCases") or [])
        cases.append({"name": "preload", "loads": loads, **({"_clamp": True} if clamped else {})})
        d["loadCases"] = cases
    d.pop("fasteners")
    # for the durability check's preload relaxation (spec pops it)
    d["_joints"] = joints
    d["_fastenerInfo"] = info
    return d
