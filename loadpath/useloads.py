"""
The loads a product meets where it is used, for a brief that says where that
is and no more (`loads.use`): an enclosure is as thick as these need, or as
its process can make, not as stiff as the last one was.

`{"place": "table"}` gives, from the product's own weight and plug:

- **rest**: it stands on its rest face under its own weight, 1 g;
- **lift**: a finger and thumb across its narrower side, hard enough to lift
  it;
- **hold**: the same two fingers holding it while its plug is pulled out,
  where that takes more than its weight does: across the narrower of the
  sides the plug is not on, as a finger over the port would be in the plug's
  way (on a wall its mount does that, and only the joint of its halves takes
  the hand's pull on the cover). Two
  fingers hold 2 mu F before they slip: mu 0.4, what a fingertip measured on
  smooth aluminium at 10 to 20 N (PMC6756432; for plastic we found a model,
  no table, so this is assumed), and half the grip kept in hand (people keep
  20 to 50 % of it, Westling and Johansson 1984);
- **drop**: only for what is carried (`hand`, `pocket`, `worn`), or where the
  brief asks: 1 m, the height IEC 62368-1 T.7 drops hand-held equipment from
  (read from test houses' copies, not the standard). How hard that lands is
  not known from the height alone: the stop is taken as a half sine 2 ms long,
  in the "hundreds of g, milliseconds" published for small products (Exp.
  Mech. 2012, 10.1007/s11340-011-9584-y), 348 g from 1 m. Give `drop.g`
  where it is measured.

The push that closes the halves and the pull on their joints come from the
snaps themselves (shells.py); a plug's from its standard (connectors.py). No
squeeze, press or stiffness is assumed. Not checked against a product in use.
"""

from __future__ import annotations

import math

PLACES = {"table": 0.0, "wall": 0.0, "hand": 1.0, "pocket": 1.0, "worn": 1.0}
SKIN_FRICTION = 0.4
GRIP_IN_HAND = 0.5
STOP_S = 2e-3


def landing_g(height: float) -> float:
    """The peak g of a fall of `height` m stopped by a half sine of STOP_S, with no rebound."""
    return 0.5 * math.pi * math.sqrt(2.0 * 9.81 * height) / STOP_S / 9.81


def grip(pull: float) -> float:
    """N each of two fingers presses with to hold against `pull` N along the surface."""
    return pull / (2.0 * SKIN_FRICTION) / (1.0 - GRIP_IN_HAND)


def loads_of_use(use: dict, loads: dict, kg: float, extent, rest: int, ports=()) -> tuple[dict, list, float]:
    """`loads` with what `use` adds, why each is there, and the pull (N) a hand puts through the product. What the
    brief gives itself is kept. extent: the exterior's size (mm); rest: the axis it stands on; ports: the
    axes its plugs come out along."""
    from .connectors import CONNECTORS

    place = use.get("place", "table")
    out, why = {k: v for k, v in loads.items() if k != "use"}, []
    plugs = loads.get("connector") or []
    plugs = plugs if isinstance(plugs, list) else [plugs]
    plug = max([float(c.get("withdraw") or CONNECTORS.get(c.get("type", "usb-c"), {}).get("withdraw", 0.0)) for c in plugs], default=0.0)
    weight = 9.81 * kg
    # what a hand can pull its halves apart with: on a wall as well, for it goes up and comes down by its cover, with
    # its cable on it (assumed: at the plug's own pull, as it is held anywhere else, #208)
    pull = max(weight, plug)
    if place == "wall":
        plug = 0.0                                          # its mount, not a grip, holds it while the plug is pulled
    sides = [i for i in range(3) if i != rest]
    across = min(sides, key=lambda i: extent[i])
    clear = min([i for i in sides if i not in ports] or sides, key=lambda i: extent[i])
    given = out.get("squeeze") or []
    F = grip(weight)
    fingers = [] if plug > weight and clear == across else [
        ({"name": "lift", "axis": "xyz"[across], "force": round(F, 2)}, f"two fingers, {F:.1f} N each, hold it against its weight, {weight:.2f} N")]
    if plug > weight:
        F = grip(plug)
        fingers.append(({"name": "hold", "axis": "xyz"[clear], "force": round(F, 2)},
                        f"two fingers, {F:.1f} N each, hold it while its plug is pulled out at {plug:.0f} N"))
    out["squeeze"] = [*(given if isinstance(given, list) else [given]), *(f for f, _ in fingers)]
    why += [{"case": f["name"], "why": w} for f, w in fingers]
    drop = use.get("drop")
    height = PLACES[place] if drop is None or drop is True else float(drop)
    if drop is True and not height:
        height = 1.0
    if height and not out.get("drop"):
        out["drop"] = {"height": height, "g": round(landing_g(height), 0)}
        why.append({"case": "drop", "why": f"falls {height:g} m ({'asked for' if drop else place}), stopped in {1e3 * STOP_S:g} ms (assumed)"})
    elif not out.get("drop"):
        why.append({"case": "drop", "why": f"none: it stays on its {place}"})
    return out, why, pull
