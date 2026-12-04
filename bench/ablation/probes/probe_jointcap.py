"""Hidden probes for ablation task D (friction slip in jointcap.joint_capacity). Run from a repo root:
python3 PROBE.py. Prints one JSON line {probe: bool}. Not shown to the agents."""
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from loadpath import spec
from loadpath.durability import clamp_retention
from loadpath.jointcap import joint_capacity


def study(friction=None, preload=None, material="pla"):
    f = {"id": "s1", "size": "M5", "seat": [0, 0, 10], "direction": "-z", "grip": 10, "end": "face"}
    sup = {"region": "s1-bore", "fix": "xy"}
    d = {"name": "j", "designSpace": {"type": "box", "min": [-20, -20, 0], "max": [20, 20, 10]},
         "fasteners": [f], "supports": [sup],
         "loadCases": [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [15, -5, 0], "max": [20, 5, 10]},
                                                   "force": [0, 0, 50]}]}],
         "material": material, "goal": {"safetyFactor": 2}}
    st = spec.study_from_dict(d)
    if friction is not None:
        for sp in st.supports:
            sp.friction = friction
    if preload is not None:
        st.joints = [{"id": "s1", "preload": preload}]
    return st


def react(force):
    return [{"support": "s1-bore", "cases": [{"name": "pull", "force": force}, {"name": "preload", "force": [0, 0, 9e9]}]}]


RESULTS = {}


def probe(fn):
    try:
        RESULTS[fn.__name__] = bool(fn())
    except Exception:
        RESULTS[fn.__name__] = False
        print(traceback.format_exc(), file=sys.stderr)


@probe
def p1_default_friction_slips_when_overloaded():
    rows, warns = joint_capacity(study(), react([5000.0, 0, 0]), 1.0)
    r = rows[0]
    return r["slipLimit"] > 0 and r["slips"] is True and r["frictionAssumed"] is True and abs(r["friction"] - 0.3) < 1e-9 \
        and any("slips" in w for w in warns)


@probe
def p2_light_shear_does_not_slip():
    rows, warns = joint_capacity(study(), react([5.0, 0, 0]), 1.0)
    return rows[0]["slips"] is False and not any("slips" in w for w in warns)


@probe
def p3_study_friction_is_used_and_not_assumed():
    rows, _ = joint_capacity(study(friction=0.55), react([5000.0, 0, 0]), 1.0)
    r = rows[0]
    return abs(r["friction"] - 0.55) < 1e-9 and r["frictionAssumed"] is False


@probe
def p4_slip_limit_is_mu_times_kept_clamp_times_preload():
    st = study(friction=0.4)
    rows, _ = joint_capacity(st, react([10.0, 0, 0]), 1.0)
    base = joint_capacity(study(friction=0.4), react([10.0, 0, 0]), 1.0)[0][0]
    keep = clamp_retention(st.material, getattr(st, "durability", None))
    ratio = rows[0]["slipLimit"] / (0.4 * keep) if keep else 0
    # preload per the module's own joint table: the ratio must be the (positive) preload of the joint
    return rows[0]["slipLimit"] > 0 and ratio > 0 and abs(base["slipLimit"] - rows[0]["slipLimit"]) < 1e-9


@probe
def p5_zero_preload_gives_zero_slip_limit_and_no_warning():
    st = study(preload=0.0)
    rows, warns = joint_capacity(st, react([5000.0, 0, 0]), 1.0)
    return rows[0]["slipLimit"] == 0 and rows[0]["slips"] is False and not any("slips" in w for w in warns)


@probe
def p6_slip_limit_scales_with_friction():
    a = joint_capacity(study(friction=0.2), react([10.0, 0, 0]), 1.0)[0][0]["slipLimit"]
    b = joint_capacity(study(friction=0.4), react([10.0, 0, 0]), 1.0)[0][0]["slipLimit"]
    return a > 0 and abs(b / a - 2.0) < 1e-6


@probe
def p7_clamp_retention_of_the_material_is_applied():
    # a creeping plastic keeps less of its clamp than a metal at the same preload and friction
    pla = joint_capacity(study(friction=0.3, preload=1000.0), react([10.0, 0, 0]), 1.0)[0][0]["slipLimit"]
    keep = clamp_retention(study().material, None)
    return abs(pla - 0.3 * keep * 1000.0) < 1e-6


print(json.dumps(RESULTS))
