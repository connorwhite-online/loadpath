"""Loaded parts this benchmark adds to the truth manifest's, and which parts are held out.

Same form as a manifest case (evals/truth/manifest.json: `source` is a pinned file there, `physics` says how the load
was derived), so evals.truth.run.import_study reads both.

HELD_OUT parts are for reporting, like evals/heldout: nobody shapes a fix to the library on them, and run.py makes them
only with --held-out. Chosen 2026-12-31, before either had been run here.
"""
from __future__ import annotations

# STS3215 12 V stall torque, 30 kg.cm (manufacturer), as in the manifest's SO-ARM cases
STALL = 2940.0        # N.mm


def _arm_link(cid, source, held, far, held_at, far_at, material, process, note):
    """A link of the SO-ARM101 between two servos: the first servo's horn bolts to `held` and stalls, the link's far
    end is blocked. The far servo's screws then carry the couple's force, torque / lever, square to the lever in the
    plane the horn turns in (its normal is z). A stall turns either way, so both signs are load cases."""
    dx, dy = far_at[0] - held_at[0], far_at[1] - held_at[1]
    lever = (dx * dx + dy * dy) ** 0.5
    f = [-STALL / lever * dy / lever / len(far), STALL / lever * dx / lever / len(far), 0.0]
    cases = [{"name": f"stall{s}", "loads": [{"region": r + "-hole" if r.startswith("face") else r,
                                              "force": [round(k * v, 3) for v in f]} for r in far]}
             for s, k in (("+", 1), ("-", -1))]
    return {"id": cid, "source": source, "kinds": ["strength"], "tiers": [],
            "physics": f"{note} Servo stall 2.94 N.m over the {lever:.1f} mm between the horn bolts' centre and the far "
                       f"servo's screws (both read from the STEP) = {STALL / lever:.1f} N, both ways. ASSUMED: which end "
                       "is the horn is read from the hole pattern (M3 on a square = horn, small pilot holes = servo body).",
            "import": {"material": material, "process": process, "space": "part", "support": held, "loads": {},
                       "safetyFactor": 2.0, "study": {"loadCases": cases}},
            "expect": {"minSafetyFactor": 2.0}}


CASES = [
    _arm_link("so101-under-arm-stall", "so101-under-arm", "face-3-mount", ["bore-4", "bore-5"], (64.85, -32.0),
              (-39.15, -26.95), "petg", "fdm", "SO-ARM101 forearm, held by the elbow servo's horn."),
    {"id": "syringepump-base-stall-metal", "source": "syringepump-base", "kinds": ["strength"], "tiers": [],
     "physics": "Frame of the open syringe pump whose carriage is the manifest's syringepump-carriage-stall, same stall "
                "thrust, 458 N (derived there; the motor's 0.40 N.m is ASSUMED). A blocked syringe's barrel flange pushes "
                "+x on the wall it sits against (the 71 x 55 mm face at x = 85.5, read from the STEP) and the motor, "
                "bolted at the other end (face-5-mount), holds the frame. The flange is centred on the plunger axis, 19 mm "
                "above the screw's (z 49.65), ASSUMED 50 mm wide, a 60 mL syringe's. The guide rods and the table are left out. "
                "Metal, ASSUMED printed in AlSi10Mg: in PLA the frame as drawn reads SF 1.26 under a stall (2026-12-31), so "
                "no lighter plastic part exists inside it.",
     "import": {"material": "alsi10mg", "process": "lpbf", "space": "part", "support": "face-5-mount", "loads": {},
                "safetyFactor": 2.0,
                "study": {"keepOut": [{"id": "barrel-flange", "shape": {"type": "box", "min": [83.6, 10.5, 45.5],
                                                                        "max": [85.5, 60.5, 93.6]}}],
                          "loadCases": [{"name": "stall", "loads": [{"region": "barrel-flange", "force": [458, 0, 0]}]}]}},
     "expect": {"minSafetyFactor": 2.0}},
    _arm_link("so101-upper-arm-stall-sls", "so101-upper-arm", "face-3-mount", ["face-5-mount", "face-7-mount"],
              (65.085, 12.0), (-47.44, 9.1), "pa12", "sls",
              "SO-ARM101 upper arm, held by the shoulder servo's horn, ASSUMED sintered in PA12 (the repo prints it in PLA)."),
]
HELD_OUT = ("syringepump-carriage-stall", "so101-upper-arm-stall-sls")
