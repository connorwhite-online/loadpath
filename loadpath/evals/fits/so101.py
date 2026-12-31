"""The SO-ARM101 robot arm (TheRobotStudio/SO-ARM100, Apache-2.0), for joints that turn: 11 printed parts, a plate and six
STS3215 servos, each where the maker's own URDF puts it. Fetched by url and sha256, never committed.

Each of the six joints turns through the limits the URDF gives with everything else as drawn (the arm stretched out). The
maker's servo is one solid with its two horns, which turn with the link they drive: `arm` cuts them off (the drive horn is
the outer 2.5 mm, the idle one what stands past 34.3 mm, read off the file) and gives them to that link, 0.4 mm clear of the case (how they run in it is the servo maker's
business).
Left out by the maker, and so not asked: the screws, so `ask` is about turning only.
Assumed: printed in PLA by FDM, as the repository says; a servo's case +-0.1 mm (its drawing gives no tolerance).
"""
from __future__ import annotations

import functools
import math
import os
import re

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@functools.lru_cache(1)
def arm():
    """({id: solid in mm}, {joint: (axis, point, low and high in degrees, the ids it carries)})."""
    import numpy as np

    from ...assembly import Robot
    from ...mechfit import _cyl, cylinders
    from ..interiors import _manifold, source
    from . import mesh
    r = Robot.from_urdf(source("so101-sim-new-calib"))
    T, solids, owner, seen = r.fk({}), {}, {}, {}
    for link, body in r.bodies.items():
        for n, (path, at, scale) in enumerate(body.meshes):
            stem = os.path.basename(path)[:-4]
            sid = "so101-sts3215-servo" if "no_horn" in stem else "so101-sim-" + stem.replace("_so101", "").replace("_", "-")
            body.meshes[n] = (source(sid), at, scale)
            name = "servo" if "sts3215" in stem else re.sub(r"_so101|_v\d+$", "", stem).replace("_", "-")
            seen[name] = seen.get(name, 0) + 1
            owner[f"{name}-{seen[name]}" if name == "servo" else name] = link
        for i, m in zip([i for i, q in owner.items() if q == link], r.meshes(link)):
            m.apply_transform(T[link])
            m.apply_scale(1000.0)
            m.merge_vertices()
            solids[i] = _manifold(m)
    round_ = {i: cylinders(mesh(k)) for i, k in solids.items() if i.startswith("servo")}
    joints = {}
    for n, j in enumerate(JOINTS, 1):
        q = r.joints[j]
        axis, at = T[q.child][:3, :3] @ np.asarray(q.axis), T[q.child][:3, 3] * 1000.0
        servo = min(round_, key=lambda i: _off(round_[i], axis, at))
        b = np.reshape(solids[servo].bounding_box(), (2, 3)).mean(0)
        into = axis if (b - at) @ axis > 0 else -axis
        near, far = (_cyl(into, at, 11.0, lo, hi) for lo, hi in ((-5.0, 2.5), (34.3, 45.0)))
        horns = sum((q for q in (solids[servo] ^ (near + far)).decompose() if q.volume() > 1.0), type(near)())     # not the case's own ribs
        solids[servo] = solids[servo] - horns - sum((_cyl(into, at, 10.4, lo, hi) for lo, hi in ((-5.0, 2.9), (33.9, 45.0))), type(near)())
        solids[f"horns-{n}"], owner[f"horns-{n}"] = horns, q.child
        go = r.subtree(j)
        joints[j] = (axis, at, math.degrees(q.lower), math.degrees(q.upper),
                     go)
    for j, q in joints.items():
        joints[j] = (*q[:4], [i for i, link in owner.items() if link in q[4]])
    return solids, joints


def _off(faces, axis, at) -> float:
    """How far a servo's horns, its 20 mm round faces, are from the axis: its own horns turn on its own axis."""
    import numpy as np
    return min([float(np.linalg.norm(np.cross(c.at - at, axis))) + 0.01 * abs(((c.at + c.spans[0][0] * c.axis) - at) @ axis) for c in faces
                if c.shaft and abs(c.d - 20) < 0.1 and abs(c.axis @ axis) > 0.999], default=1e9)


CLEAR = {"shoulder_pan": (-100, 100), "wrist_roll": (-110, 160)}


def product(joints=JOINTS, change=None, add=None, within=None) -> dict:
    """The arm turning about `joints`, `within`: {joint: (low, high) in place of the URDF's}; `change`: {id: solid -> solid}; `add`: {id: solid} fixed to the ground."""
    from . import mesh
    solids, turn = arm()
    s = {i: (change or {}).get(i, lambda k: k)(k) for i, k in solids.items()}
    s.update(add or {})
    return {"name": "so101", "components": [], "ask": ["moves"], "parts": [
        {"id": i, "shape": mesh(k), **({"accuracy": 0.1} if i.startswith(("servo", "horns")) else {"process": "fdm", "material": "pla"}),
         **({"ground": True} if i == "base" else {})} for i, k in s.items()],
        "moves": [{"part": turn[j][4][0], "with": turn[j][4][1:], "about": turn[j][0].tolist(), "at": turn[j][1].tolist(),
                   "range": list((within or {}).get(j, turn[j][2:4])), "joint": j} for j in joints]}


def _faults() -> dict:
    """Each meets its neighbour only part of the way round: the drawn pose is clear."""
    from . import Fault, rod

    def post():                                                 # up to 5 mm above the outer arm's underside (z 217), 100 mm out, 60 degrees round
        x, y, _ = arm()[1]["shoulder_pan"][1]
        a = math.radians(60)
        return rod(6, 222, (x + 100 * math.cos(a), y + 100 * math.sin(a), 0))

    def peg(k):                                                 # on the gripper's side away from the wrist's rim, reaching past the rim's edge
        _, y, z = arm()[1]["wrist_roll"][1]
        return k + rod(6, 9, (0, 0, 0)).rotate([0, 90, 0]).translate([291.5, y - 28, z])
    return {
        "arm that meets a post 60 degrees round": Fault("seats", "under-arm", 5.0, lambda: product(("shoulder_pan",), within=CLEAR, add={"post": post()})),
        "gripper with a peg that meets the wrist": Fault("seats", "wrist-roll-follower", 2.0, lambda: product(
            ("wrist_roll",), within=CLEAR, change={"wrist-roll-follower": peg})),
    }


GOOD = {"so101": lambda: product(tuple(CLEAR), within=CLEAR)}
FAULTS = {f"so101: {k}": f for k, f in _faults().items()}
