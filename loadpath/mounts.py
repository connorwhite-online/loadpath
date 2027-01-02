"""
Mounts: the features inside a shell that locate, hold and let go of each part.

A part in a closed product can move six ways, and something has to stop each
one. Which feature can do it follows from how the part goes in. Take the way
the shell opens as `up`:

- **down** (away from the opening): the shell itself, a *seat*;
- **sideways**: the shell itself, a *stop* standing beside the part;
- **up**: nothing the shell has rigidly, since the part came in that way. It
  takes something that arrives later or bends: the other half pressing down
  (*press*), a *clip* that springs over the part's edge, a screw through the
  part's own holes, a part fitted after it, or a door;
- **back along a sideways slide** (a board slid into its port): a *latch*, a
  finger the board rides over that springs up behind it.

So the shell gets **ribs**: thin plates standing on the inside of the wall,
square to the part's outline, with a step the part sits on and a stop beside
it. One rib does two jobs, prints and moulds without undercuts (it is a prism
along the way the shell opens) and drops the load straight into the wall. The
other half gets **press ribs** that come down over the same stations, so the
squeeze goes through the part's edge and not across a board.

Where a screw through the base ends in a nut on the board (boardscrews.py), the
board goes into the cover from its front, and the cover's side wall carries it
on **ledges**: ribs with a 45 degree underside, checked for bending and shear.

What sets each number:

- *Where.* Along each straight edge, stations placed so the overhangs bend the
  part no more than the spans do (`stations`); along a round outline, evenly.
  A station is used only if the rib is clear of every part, every part's way
  in, the openings, and stands on wall that is there.
- *Gap.* Half the play the part needs to go in, axis by axis
  (interiorfits.seat_play), where the material has a published accuracy; else
  the process's band on the printed face and the part's own outline tolerance,
  root sum square, drawn wider by the process's bias (fits.HOLES). A battery
  also gets room to swell on its broad side (`SWELL`).
- *How much.* Each load (a drop onto each face, a plug's push and lever, a
  knock in the hand) is a force and a moment on a rigid part. Features only
  push, so the reactions are the non-negative least-squares solution
  (`reactions`); what no feature can balance is reported, not hidden. Each rib
  is then as deep as bending at its foot, bending of its stop, plate buckling
  and bearing on the part need.
- *What stands free* also takes a sideways push at its tip (`SIDE_PUSH`), as a
  cantilever: a post is made stouter, or gets arms or a web into the feature
  beside it, whichever is lighter (`_brace`). Two along one side of a part are
  one stop, run on between them (`_one_stop`); a press by itself is a round boss
  with one flat top (`_boss`).
- *How many.* A weak stop is made deeper, then broader (`THICK`, `_wider`), and
  only then does its edge get another. A press goes beside the other half's
  stop, not under it, so that its end runs to the wall with no notch.
- *Glued and taped parts* sit in one rim round their outline (`_pocket`), not
  among ribs. A pouch cell with a board over it is taped to its floor, raised
  under it where it stands clear (`_land`), and nothing presses on it.
- *A part in a hole of the wall*, `held: "foam"` (an air sensor that breathes through the back): a collar stands round it on the wall, and a
  foam strip squeezed between the two holds it by friction, lets no air by and takes up the sizes (`_collar`). Assumed: 0.2 of friction, the
  least quoted for polyurethane.
- *A side stop* stands where the wall behind it is whole (`_firm`), not on the
  bar between two air slots; one with no such place is left out where the
  others hold the part. A side cut by a notch is tried on every piece.
- *Clips and latches* are sized by strain (snapfit.py) and then by the load
  they hold. Round a part with a round outline (an upright cell) they are
  curved arms (`_arms_round`), on the front of its ribs where there is room.

The ribs are drawn to the wall, whole: they hold the part without the
optimizer, which adds to them where the product's own loads ask for it.

Checked against: beam and plate formulas in tests/test_mounts.py; the drawn
features are nudged against the parts (retention.nudge_check) and solved on
the delivered part by `verify` like any other material.

Units: mm, N, MPa, kg.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

__all__ = ["Part", "Shell", "hold", "reactions", "stations", "part_kind", "SWELL", "PART_TOL"]

# A pouch cell grows in thickness over its life: 8 to 10% over 500 cycles
# (batteryuniversity.com BU-301a, "Pouch cell - small but not trouble free",
# read 2026-12-31). The room left on its broad side, as a share of thickness.
SWELL = 0.10
# Outline tolerance of a bought part, +- mm: a routed board's edge is +-0.2 mm
# at ordinary fabs (jlcpcb.com/blog/pcb-board-outline, read 2026-12-31). Used
# for every part that gives no tolerance of its own.
PART_TOL = 0.2
# Room between a feature and anything it must not touch, as built (mm).
CLEAR = 0.3
# mm a rib reaches under a part. Fabs keep copper 0.25 to 0.5 mm off a board's
# edge and parts sit further in, so 1.5 mm bears on bare board.
BEAR = 1.5
# What a free-standing feature must take sideways at its tip without breaking: the steady force IEC 62368-1 (annex T.2)
# puts on a product's internal parts, as `interiorstandard.PRESS`. Taking it for a hand or a blast nozzle is a choice.
SIDE_PUSH = 10.0
FRICTION = 0.2                      # a part on its printed stops; nylon on dry metal, as elsewhere here
# A weak stop is made deeper and broader before its edge gets another: a few broad stops, not a comb. What is limited is how
# thick that gets, the smaller of the two: 3.0 mm, above which a sintered block holds heat and shrinks out of shape (Stratasys
# Direct, SLS design guide, 2023: walls 1.0 to 3.0 mm, and "no special design requirements for ribs" besides). Its length is the
# part's own edge. Moulded, 3 walls wide as before, as thick plastic sinks.
THICK = 3.0
_KNOCK_G = 5.0                      # a product with no drop load is still handled (enclosure's rattle.g default)


def _r(v, n=4):
    return np.round(np.asarray(v, float), n).tolist()


def _axis_name(d) -> str:
    k = int(np.argmax(np.abs(d)))
    return ("+" if d[k] > 0 else "-") + "xyz"[k]


def part_kind(c: dict) -> str:
    """What a component is, for how it may be held: its `kind`, else what
    its id says ("battery", "cell", "board", "pcb", "display"), else "part"."""
    if c.get("kind"):
        k = str(c["kind"])
        return "battery" if k == "pouch-cell" else k
    s = str(c.get("id", "")).lower()
    if any(w in s for w in ("batter", "lipo", "cell", "pouch")):
        # a cylinder is a metal can (18650, coin cell), which does not swell
        if (c.get("shape") or {}).get("type") == "cylinder" if isinstance(c.get("shape"), dict) else False:
            return "can"
        return "battery"
    if c.get("kicad") or any(w in s for w in ("board", "pcb")):
        return "board"
    if any(w in s for w in ("display", "screen", "lcd", "oled")):
        return "display"
    return "motor" if "motor" in s else "part"


@dataclass
class Part:
    """A component (with what is installed on it) where it sits.

    mesh: the part's own solid; riders: solids installed on it, which move
    with it but are not seats; legs: its way out of the shell it goes into,
    motion.py legs; loads: [{name, force, at}] on the part, N and mm."""
    id: str
    mesh: object
    riders: list = field(default_factory=list)
    mass: float = 0.0
    com: np.ndarray | None = None
    legs: list | None = None
    kind: str = "part"
    external: bool = False
    order: int = 0
    tol: float = PART_TOL
    taped: bool = False                 # nothing drawn keeps it in: `_place` puts it on tape
    loads: list = field(default_factory=list)
    holds: bool = True                  # False: only an obstacle
    held_as: dict | str | None = None   # the same as given, with its figures
    held: str | None = None             # what else holds it (tape, a screw), as the brief says
    growth: float | None = None         # mm a cell swells through its thickness (default SWELL of it)
    pulls: list = field(default_factory=list)   # where screws pull on it: a ledge goes by each
    fit: list | None = None             # interiorfits.seat_play's rows, along x, y and z
    through: bool = False               # it stands out of an opening and may move in it (a button, a light pipe)
    solids: list | None = field(default=None, repr=False)      # its meshes as solids, made when first measured to (`_off`)


@dataclass
class Shell:
    """One printed half: `up` the way it opens (an axis); `solid` the signed
    distance of its own wall (nothing past the cut); `avoid` more shapes no
    feature may touch. A feature may stand up past the cut, as the lip does:
    the other half comes down along the same axis it stands on."""
    id: str
    up: np.ndarray
    solid: object
    avoid: list = field(default_factory=list)
    home: set = field(default_factory=set)      # ids of the parts that go into it
    keep: object = None         # signed distance of what is left of a feature once the halves are cut to clear each other
    front: bool = False         # the same half seen the other way up, for a part that goes in from its closed side: ledges
    ports: list = field(default_factory=list)   # the product's openings: nothing stands in one, though it may stand right beside it
    cuts: list = field(default_factory=list)    # what an opening that a part fills takes out of this half
    shut: list = field(default_factory=list)    # openings a part closes (a display's window): no wall behind them, no hole either
    ways: dict = field(default_factory=dict)    # the way out of parts that leave along neither `up` nor their own legs
    lip: object = None          # the joint's lip on this half, a manifold: it stands past the cut, so `solid` has none of it
    lip_ends: object = None     # that lip with its ends square and its stubs gone, as it is delivered: what a holder may be joined to

    def loses(self, p) -> np.ndarray:
        """Points of a feature the seam takes off: past the cut and too near
        the other half's wall."""
        return self.keep(p) > 0.05 if self.keep is not None else np.zeros(len(p), bool)


# ---------------------------------------------------------------------------
# where along an edge


def stations(length: float, n: int, thick: float = 0.0) -> np.ndarray:
    """n supports along a straight edge of a uniformly loaded part, so the
    bending over each end's overhang is no more than between supports: for
    two, 0.207 L from each end (w a^2 / 2 = w s^2 / 8 - w a^2 / 2); for more,
    the overhang whose end moment equals a continuous beam's w s^2 / 12."""
    if n <= 1:
        return np.array([0.5 * length])
    k = 0.3536 if n == 2 else 1.0 / math.sqrt(6.0)       # overhang over span
    s = length / (n - 1 + 2 * k)
    a = max(k * s, 0.5 * thick)
    return np.linspace(a, length - a, n)


def _outline(mesh, R, body=False):
    """The part's shadow along `up`: its outer ring, counter-clockwise
    (N, 2). body: without what is slender next to the whole (a motor's
    shaft turns, and nothing may bear on it)."""
    from .shapes import manifold_from_trimesh
    import shapely.geometry as sg

    man = manifold_from_trimesh(mesh).transform(np.hstack([R, np.zeros((3, 1))]))
    rings = [np.asarray(p, float) for p in man.project().to_polygons()]
    polys = [sg.Polygon(p) for p in rings if len(p) >= 3]
    big = max(polys, key=lambda p: p.area)
    big = big.simplify(0.05)
    if body:
        a, b, c, d = big.bounds
        r = 0.2 * min(c - a, d - b)
        got = big.buffer(-r, join_style=2).buffer(r, join_style=2).intersection(big)
        got = max(getattr(got, "geoms", [got]), key=lambda g: g.area)
        big = got if got.area > 0.5 * big.area else big
    P = np.asarray(sg.polygon.orient(big, 1.0).exterior.coords)[:-1]
    return P


def _edges(P):
    """Straight edges (start, unit tangent, outward normal, length) longer
    than 5 mm, or the whole ring as one round outline when it has none. A side
    that sockets chop up has its shorter straights, from 3 mm: a computer's
    had no edge over its ports, and nothing stopped it there."""
    Q = np.roll(P, -1, axis=0)
    L = np.linalg.norm(Q - P, axis=1)
    total = float(L.sum())
    straight = [i for i in range(len(P)) if L[i] >= 5.0 and L[i] > 0.06 * total]
    if sum(L[i] for i in straight) > 0.5 * total:
        out = []
        for i in straight:
            t = (Q[i] - P[i]) / L[i]
            out.append({"kind": "edge", "p": P[i], "t": t, "n": np.array([t[1], -t[0]]), "L": float(L[i])})
        for n in (q for q in np.vstack([e["n"] for e in out]) if not any(e["n"] @ q < -0.9 for e in out)):
            for i in np.nonzero(L >= 3.0)[0]:
                t = (Q[i] - P[i]) / L[i]
                if (m := np.array([t[1], -t[0]])) @ n < -0.9:
                    out.append({"kind": "edge", "p": P[i], "t": t, "n": m, "L": float(L[i])})
        return out + _rest_of_side(P, out)
    return [{"kind": "round", "ring": P, "seg": L, "L": total}]


def _rest_of_side(P, edges, off=0.05, least=3.0):
    """The other straights, from 3 mm, on the line of an edge: a notch for its antenna cuts a board's side in two, and a
    stop may stand on either piece. off: how far the outline's own simplifying moves a point, so one line as drawn."""
    out = []
    for e in edges:
        x, y = (P - e["p"]) @ e["t"], (P - e["p"]) @ e["n"]
        on = np.abs(y) <= off
        if on.all():
            continue
        k0 = int(np.nonzero(~on)[0][0])                       # (from a point off the line, so no run wraps round)
        runs, run = [], []
        for i in (np.arange(len(P) + 1) + k0) % len(P):
            if on[i]:
                run.append(i)
            elif run:
                runs.append(run)
                run = []
        for r in runs:
            a, b = x[r[0]], x[r[-1]]
            if b - a >= least and not any(f["n"] @ e["n"] > 0.99 and abs((f["p"] - e["p"]) @ e["n"]) <= off
                                          and min(b, f0 + f["L"]) - max(a, f0) > 0.0
                                          for f in [*edges, *out] for f0 in [float((f["p"] - e["p"]) @ e["t"])]):
                out.append({"kind": "edge", "p": P[r[0]], "t": e["t"], "n": e["n"], "L": float(b - a)})
    return out


def _short_pieces(P, edges, least=2.0):
    """The straights from 2 mm that face as an edge does but stand off its line: what a socket set 0.2 mm proud of a watch
    board's side leaves of it at the corners, where a plug takes the middle. A dev board's shoulders beside its socket, 1.5 mm
    back from the socket's nose, are 2.6 and 2.8 mm: nothing else stops it where the nose stands in its port (#250)."""
    out = []
    for p, q in zip(P, np.roll(P, -1, axis=0)):
        L = float(np.linalg.norm(q - p))
        if L < least:
            continue
        t = (q - p) / L
        n = np.array([t[1], -t[0]])
        same = [e for e in edges if e["kind"] == "edge" and e["n"] @ n > 0.99]
        if same and all(abs((p - e["p"]) @ e["n"]) > 0.05 or (p - e["p"]) @ e["t"] > e["L"] - 0.1 or (q - e["p"]) @ e["t"] < 0.1 for e in same):
            out.append({"kind": "edge", "p": p, "t": t, "n": n, "L": L})
    return out


def _corners(P, edges, t):
    """Round corners between two square sides, each as a short edge on its 45 degree tangent, with the `sides` it stops: on a
    watch's board, whose lower side is all port and buttons, that is where there is depth for a stop. Only where the round
    is as wide as a stop `t` thick, 30 degrees each side of the tangent's: a sharp corner would dig in."""
    out, ns = [], []
    for e in edges:
        if e["kind"] == "edge" and not any(e["n"] @ n > 0.99 for n in ns):
            ns.append(e["n"])
    N = np.roll(P, -1, axis=0) - P
    N = np.column_stack([N[:, 1], -N[:, 0]]) / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    for i, a in enumerate(ns):
        for b in ns[i + 1:]:
            if abs(a @ b) > 0.1:
                continue
            u = (a + b) / np.linalg.norm(a + b)
            on = np.nonzero(N @ u > math.cos(math.radians(30.0)))[0]
            tan = np.array([-u[1], u[0]])
            if not len(on):
                continue
            ends = np.vstack([P[on], np.roll(P, -1, axis=0)[on]])
            if np.ptp(ends @ tan) < t:
                continue
            k = int(np.argmax(P @ u))
            mid = P[P @ u > P[k] @ u - 0.02].mean(axis=0)
            # (a corner cut out for a screw or a post: the outline there, not the line across its two tips)
            x, h = (P - mid) @ tan, P @ u
            x1, h1 = np.roll(x, -1), np.roll(h, -1)
            over = (x <= 0) != (x1 <= 0)
            mid = mid + (float((h + (h1 - h) * (0 - x) / np.where(over, x1 - x, 1.0))[over].max()) - mid @ u) * u
            L = t + 1.0
            out.append({"kind": "edge", "p": mid - 0.5 * L * tan, "t": tan, "n": u, "L": L, "sides": [a, b]})
    return out


def _on(edge, s):
    """(point, outward normal) at arc length s of an edge."""
    if edge["kind"] == "edge":
        return edge["p"] + s * edge["t"], edge["n"]
    P, L = edge["ring"], edge["seg"]
    s = s % edge["L"]
    c = np.concatenate([[0.0], np.cumsum(L)])
    i = min(int(np.searchsorted(c, s, side="right")) - 1, len(L) - 1)
    Q = P[(i + 1) % len(P)]
    p = P[i] + (s - c[i]) / max(L[i], 1e-9) * (Q - P[i])
    # the smooth normal: from a chord 1 mm either side
    def at(x):
        x %= edge["L"]
        j = min(int(np.searchsorted(c, x, side="right")) - 1, len(L) - 1)
        return P[j] + (x - c[j]) / max(L[j], 1e-9) * (P[(j + 1) % len(P)] - P[j])
    t = at(s + 1.0) - at(s - 1.0)
    t /= max(np.linalg.norm(t), 1e-12)
    return p, np.array([t[1], -t[0]])


# ---------------------------------------------------------------------------
# what a rigid part puts on features that only push


# N/mm a stop or a wall gives by: a room sensor's corner stop in a 1 mm wall went 0.11 mm under 20 N in the wall model. Only the sharing
# between contacts with different gaps reads it, and 0.05 mm is then 9 N
_STIFF = 180.0


def reactions(contacts: list, force, at, moment=None, mu: float = 0.0, shy=None) -> dict:
    """Non-negative pushes of the contacts on a rigid part that balance
    `force` acting at `at` (and a `moment`, N mm). contacts: [{p, d}], d the way each one stops the
    part from moving (it pushes back along -d). {"f": [N], "left": the share
    of the force and moment nothing balances, "push": [the force each one takes, a vector]}.

    mu: friction. Whether a part is stopped is asked without it; what its
    stops carry is not: a round board's ribs all point at its middle, and
    3.6 N mm that would turn it came out as 100 N on each of three of them,
    wedged against each other, where 0.6 N and friction hold it.

    shy: one number a contact, 1 for equals: where more than one sharing
    balances the load, a contact takes less the higher its number.

    Places on a wall (`near`, mm) that lie as near each other, or a stop that stands there, give together: n of them are one
    place, not n as stiff. A room sensor's side wall took 31 N from its plug pushed sideways with three places there counted
    as three, and 29 as one (#290).

    A contact with a `gap` (mm) gives only once the part has crossed it, so what stands nearest takes the push, and two that
    face each other never push at once. The balance with the least energy in the contacts, each as stiff as `_STIFF`, and in
    the gaps they close: the least complementary energy, which is what a rigid part resting on springs with play settles at.
    Without it the same board leaned 2.6 N on the middle of a bar between two vents and 2.8 N on the wall across from it."""
    from scipy.optimize import nnls

    F = np.asarray(force, float)
    T = np.zeros(3) if moment is None else np.asarray(moment, float)
    f0 = float(np.linalg.norm(F)) or float(np.linalg.norm(T)) / 10.0
    if not contacts or f0 <= 0:
        return {"f": np.zeros(len(contacts)), "left": 1.0 if f0 > 0 else 0.0, "push": np.zeros((len(contacts), 3))}
    at = np.asarray(at, float)
    X = np.array([c["p"] for c in contacts], float) - at
    D = -np.array([c["d"] for c in contacts], float)
    n = len(contacts)
    if mu > 0:
        # the friction cone as its four corners, square to the push
        a = np.cross(D, np.eye(3)[np.argmin(np.abs(D), axis=1)])
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = np.cross(D, a)
        X, D = np.tile(X, (4, 1)), np.concatenate([D + mu * t for t in (a, -a, b, -b)])
    ell = max(float(np.sqrt((X ** 2).sum(axis=1).mean())), 1.0)
    A = np.vstack([D.T, np.cross(X, D).T / ell])
    b = np.concatenate([-F, -T / ell]) / f0
    # a whisper of regularization shares a load evenly between equals
    eps = 1e-3
    each = np.ones(n) if shy is None else np.asarray(shy, float)
    near = np.array([c.get("near", 0.0) for c in contacts])
    if near.any():
        P, E = np.array([c["p"] for c in contacts], float), np.array([c["d"] for c in contacts], float)
        apart = np.linalg.norm(P[:, None] - P[None], axis=2)
        each = each * np.sqrt(((apart <= np.maximum(near[:, None], near[None])) & (E @ E.T > 0.9)).sum(axis=1))
    times = len(D) // n
    wide = np.tile(each, times)
    f, _ = nnls(np.vstack([A, eps * np.diag(wide)]), np.concatenate([b, np.zeros(len(D))]))
    gap = np.array([float(c.get("gap") or 0.0) for c in contacts])
    if (gap > 0).any():
        # each^2 f^2 / 2 + stiffness x gap x f, its square completed. What the part rests on, square to all that, stays as loaded
        # without the gaps, five times as stiffly: free, a board's posts and the ribs on top of it were squeezed against each
        # other, 11 N and more, for the friction that gave; and priced by its gap, one post of a watch's five took everything
        E = np.array([c["d"] for c in contacts], float)
        rests = np.tile((gap == 0) & (np.abs(E @ E[gap > 0].T).max(axis=1) < 0.5), times)
        aim = np.where(rests, 5.0 * wide * f, -_STIFF * np.tile(gap / (each * f0), times))
        f, _ = nnls(np.vstack([A, eps * np.diag(np.where(rests, 5.0, 1.0) * wide)]), np.concatenate([b, eps * aim]))
    return {"f": f.reshape(-1, n).sum(axis=0) * f0, "left": float(np.linalg.norm(A @ f - b)),
            "push": -(f[:, None] * D).reshape(-1, n, 3).sum(axis=0) * f0}


# ---------------------------------------------------------------------------
# the space: distances on one grid


class _Space:
    """Signed distances on one world grid: the exterior, each part where it
    sits, and each part over its whole way out of a shell."""

    def __init__(self, exterior, lo, hi, cells: float = 1.6e6):
        lo, hi = np.asarray(lo, float) - 1.0, np.asarray(hi, float) + 1.0
        self.h = h = max(0.35, float((np.prod(hi - lo) / cells) ** (1 / 3)))
        self.o = lo
        self.n = np.ceil((hi - lo) / h).astype(int) + 1
        ax = [lo[i] + np.arange(self.n[i]) * h for i in range(3)]
        self.P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        self.lo, self.hi = lo, hi
        self.ext = self.volume(exterior.sdf)

    def volume(self, fn, chunk=400_000):
        out = np.empty(len(self.P), np.float32)
        for i in range(0, len(self.P), chunk):
            out[i:i + chunk] = fn(self.P[i:i + chunk])
        return out.reshape(tuple(self.n))

    def read(self, vol, p, outside=5.0):
        from . import trilerp
        c = ((np.asarray(p, float).reshape(-1, 3) - self.o) / self.h).T
        ok = np.all((c >= 0) & (c <= (self.n[:, None] - 1.001)), axis=0)
        out = np.full(c.shape[1], float(outside))
        if ok.any():
            out[ok] = trilerp.sample(vol, c[:, ok])
        return out

    def swept(self, vol, legs, reach):
        """The least distance to a part over its whole way out. Slides
        along an axis are running minima of the grid; anything else is
        stepped, half a cell at a time."""
        from .motion import _is_turn, _turned, poses

        out = vol.copy()
        R, t = np.eye(3), np.zeros(3)
        lo, hi = self.lo, self.hi

        def posed(R, t):
            return self.read(vol, (self.P - t) @ R, outside=8.0).reshape(vol.shape).astype(np.float32)
        for leg in legs or []:
            if _is_turn(leg):
                for R2, t2, _d in poses([leg], reach=reach, step=0.5, start=(R, t)):
                    out = np.minimum(out, posed(R2, t2))
                R, t = _turned((R, t), leg)
                continue
            d, length = np.asarray(leg[0], float), leg[1]
            full = float(np.linalg.norm(hi - lo))
            k = int(np.argmax(np.abs(d)))
            here = vol if np.allclose(R, np.eye(3)) and np.allclose(t, 0) else posed(R, t)
            if abs(d[k]) > 0.9999:
                m = here if length is None else None
                if length is None:
                    m = np.minimum.accumulate(here if d[k] > 0 else np.flip(here, k), axis=k)
                    out = np.minimum(out, m if d[k] > 0 else np.flip(m, k))
                else:
                    a = here if d[k] > 0 else np.flip(here, k)
                    a = np.moveaxis(a, k, 0)
                    m, w = a.copy(), int(math.ceil(length / self.h))
                    for i in range(1, w + 1):
                        m[i:] = np.minimum(m[i:], a[:-i]) if i < len(a) else m[i:]
                    m = np.moveaxis(m, 0, k)
                    out = np.minimum(out, m if d[k] > 0 else np.flip(m, k))
            else:
                L = full if length is None else float(length)
                for s in np.arange(0.0, L + 0.25, 0.5):
                    out = np.minimum(out, posed(R, t + s * d))
            if length is None:
                break
            t = t + float(length) * d
        return out


def _part_volume(space, mesh):
    from .shapes import MeshShape
    sh = MeshShape(mesh)
    lo, hi = np.asarray(sh.bounds()[0], float) - 6.0, np.asarray(sh.bounds()[1], float) + 6.0
    P = space.P
    near = np.all((P >= lo) & (P <= hi), axis=1)
    q = np.maximum(np.maximum(lo + 6.0 - P, P - hi + 6.0), 0.0)
    out = np.linalg.norm(q, axis=1).astype(np.float32)      # beyond 6 mm: the box's distance, a lower bound
    if near.any():
        out[near] = sh.sdf(P[near])
    return out.reshape(tuple(space.n))


# ---------------------------------------------------------------------------
# one shell, seen with `up` as its third axis


def _half(shell_id: str) -> str:
    """The printed half a shell id names (`cover^` is the cover seen from its front)."""
    return shell_id.rstrip("^")


class _View:
    def __init__(self, job, shell):
        self.job, self.shell = job, shell
        up = np.zeros(3)
        k = int(np.argmax(np.abs(shell.up)))
        up[k] = np.sign(shell.up[k])
        e1 = np.eye(3)[(k + 1) % 3]
        e2 = np.cross(up, e1)
        self.R = np.stack([e1, e2, up])                       # local = R world
        self.up = up
        lo, hi = job.space.lo, job.space.hi
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ self.R.T
        self.s0, self.s1 = float(c[:, 2].min()), float(c[:, 2].max())
        self.sweep = {}
        self.solid = job.space.volume(shell.solid)
        # what is cut out of the half where a part stands in an opening. A board that goes in through its front has its
        # ledges in that opening, off the wall left beside it: only what they stand on has to be outside the cut
        self.cut = None
        self.shut = None
        for a in shell.shut:
            w = job.space.volume(a.sdf)
            self.shut = w if self.shut is None else np.minimum(self.shut, w)
        self.cut = self.shut
        for a in shell.cuts:
            w = job.space.volume(a.sdf)
            self.cut = w if self.cut is None else np.minimum(self.cut, w)
        self.wall_avoid = self.holes = None
        for a in [*shell.ports, *(() if shell.front else shell.cuts)]:
            w = job.space.volume(a.sdf)
            self.holes = w if self.holes is None else np.minimum(self.holes, w)
        for a, own in [(a, 0.0) for a in shell.avoid] + [(a, CLEAR) for a in [*shell.ports, *(() if shell.front else shell.cuts)]]:
            w = job.space.volume(a.sdf) + own
            self.wall_avoid = w if self.wall_avoid is None else np.minimum(self.wall_avoid, w)

    def world(self, p):
        return np.asarray(p, float) @ self.R

    def local(self, p):
        return np.asarray(p, float) @ self.R.T

    def way(self, pid):
        """Distance to a part over its way out of this shell."""
        if pid not in self.sweep:
            j, part = self.job, self.job.parts[pid]
            if part.external:
                v = j.vol[pid]
            else:
                legs = self.shell.ways.get(pid) or (part.legs if (pid in self.shell.home and part.legs) else [(self.up, None)])
                v = j.space.swept(j.vol[pid], legs, part.reach)
            self.sweep[pid] = v
        return self.sweep[pid]

    def others(self, pid):
        key = ("not", pid)
        if key not in self.sweep:
            v = None
            for o in self.job.parts:
                if o != pid:
                    w = self.way(o)
                    v = w if v is None else np.minimum(v, w)
            if self.wall_avoid is not None:
                v = self.wall_avoid if v is None else np.minimum(v, self.wall_avoid)
            self.sweep[key] = v
        return self.sweep[key]

    def read(self, vol, p_local, outside=5.0):
        if vol is None:                                # nothing else in there
            return np.full(len(np.asarray(p_local).reshape(-1, 3)), float(outside))
        return self.job.space.read(vol, self.world(p_local), outside)

    def floor(self, xy, top):
        """Under each point (N, 2) the wall's inside face below height top
        (N,): (height, whether wall is really there)."""
        h = 0.2
        t = self.job.skin
        n = max(int(math.ceil((float(np.max(top)) - self.s0) / h)), 0) + 1       # a top under the product: no wall
        s = float(np.max(top)) - h * np.arange(n)
        Q = np.column_stack([np.repeat(xy, n, axis=0), np.tile(s, len(xy))])
        E = self.read(self.job.space.ext, Q, outside=5.0).reshape(len(xy), n)
        below = s[None, :] <= np.asarray(top)[:, None] + 1e-6
        wall = (E > -t) & below
        if len(self.job.views_n) > 1:
            # above the cut the wall is the other half's: this half's starts
            # further down it, short of coming out of the exterior
            S = self.read(self.solid, Q).reshape(len(xy), n)
            out = np.cumsum((E > 0.0) & below, axis=1) > 0
            own = wall & (S < 0.1) & ~out
            wall = np.where(own.any(axis=1)[:, None], own, wall)
        i = np.argmax(wall, axis=1)
        has = wall.any(axis=1)
        f = np.where(has, s[i], self.s0)
        # between samples: the crossing of -t
        j = np.clip(i - 1, 0, n - 1)
        r_ = np.arange(len(xy))
        e1, e0 = E[r_, i], E[r_, j]
        w = np.where((i > 0) & (e1 > e0 + 1e-6), np.clip((e1 + t) / np.maximum(e1 - e0, 1e-6), 0, 1), 0.0)
        f = f + w * h
        S = self.read(self.solid, np.column_stack([xy, f - 0.45 * t]))
        return f, has & (S < 0.1)


# ---------------------------------------------------------------------------
# the job


class _Job:
    def __init__(self, exterior, parts, shells, skin, material, process, build, min_member, safety, openings=()):
        from .fits import HOLES
        from .joints import _material, _strengths
        from .spec import PROCESSES

        lo, hi = exterior.bounds()
        self.space = _Space(exterior, lo, hi)
        self.parts = {p.id: p for p in parts}
        self.skin = float(skin)
        self.material, self.process, self.build = material, process, build
        self.mat = _material(material)
        self.st = _strengths(self.mat, process)
        self.t = max(float(min_member), _min_wall(process))
        self.sf = float(safety)
        # a slot narrower than this cannot be cleared of powder or support
        self.min_slot = float((PROCESSES.get(process) or {}).get("minHole", 1.0))
        self.holes = dict(HOLES.get(process) or {}) or None
        self.openings = list(openings)
        self.vol = {}
        for p in parts:
            v = _part_volume(self.space, p.mesh)
            for m in p.riders:
                v = np.minimum(v, _part_volume(self.space, m))
            self.vol[p.id] = v
            V = np.vstack([p.mesh.vertices] + [m.vertices for m in p.riders])
            p.lo, p.hi = V.min(axis=0), V.max(axis=0)
            p.reach = float(np.linalg.norm(p.hi - p.lo))
            if p.com is None:
                p.com = 0.5 * (p.lo + p.hi)
            p.com = np.asarray(p.com, float)
        self.exterior = exterior
        self.views_n = [s.id for s in shells]
        self.views = {s.id: _View(self, s) for s in shells}
        self.moving = np.zeros((0, 3))           # where clips and latches bend, world points
        self.lined = {}                          # shell -> the ribs drawn so far, for the next part's to stand in line with
        self.fixed_pts = {}                      # shell -> points of the features drawn so far
        self.leans = {}                          # what `_walled` read
        self.facing = {}                         # what `_wall_across` read

    def gap(self, part, way, extent: float, halves=1, sides=2) -> dict:
        """The gap to draw at one stop of a bought part, along `way` (world):
        interiorfits.seat_play's where the material has a published accuracy
        (`Part.fit`), else `play`."""
        row = (part.fit or [{}] * 3)[int(np.argmax(np.abs(way)))]
        if row.get("worst") is None:
            return play(self.holes, self.build, part.tol, extent, halves, sides)
        from .shells import joint_tolerance
        # (a cell's growth is added where it goes, on the side it is not held by)
        built = max((row["closing"] if halves == 2 else row["play"]) - row["growth"], 0.1 * sides) / sides
        bias = joint_tolerance(self.holes, self.build, np.array([0.0, 0.0, 1.0]), extent)["bias"]
        by = row["closingContributors" if halves == 2 else "contributors"]
        # each printed face stands half the bias proud: a part that sits on one stop leaves both faces' to the other
        return {"built": round(built, 3), "drawn": round(built + bias / sides, 3),
                "worst": round(built - sum(q["tol"] for q in by) / sides, 3),
                "printed": max((q["tol"] for q in by[:-1]), default=0.0), "part": by[-1]["tol"]}

    def allow(self, normal, across_plane=None) -> float:
        """Strength (MPa) in tension along `normal`, over the safety factor."""
        from .joints import _utilization
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        b = _build_vec(self.build)
        return 1.0 / _utilization(np.outer(n, n), self.st, b) / self.sf


def play(holes, build, tol: float, extent: float, halves=1, sides=2) -> dict:
    """The gap at one stop so the part still goes between its two stops
    with everything off by its tolerance, by RSS: the printed distance
    between the stops (one dimension in one half, one in each where the
    other stop is on the other half) and the part's own size. `sides` 2:
    the part floats between two stops and each gets half; 1: it sits on one
    of them and the other gets it all. A gap for the whole chain at each
    side, as this once drew, goes together too and rattles twice as much."""
    from .shells import joint_tolerance
    tj = joint_tolerance(holes, build, np.array([0.0, 0.0, 1.0]), extent)
    dim = 2.0 * tj["face"]                       # both faces of the printed distance
    built = max(math.sqrt(halves * dim ** 2 + tol ** 2) / sides, 0.1)
    return {"built": round(built, 3), "drawn": round(built + tj["bias"] / sides, 3),
            "worst": round(built - (halves * dim + tol) / sides, 3), "printed": round(dim, 3), "part": tol}


def _min_wall(process) -> float:
    from .dfm_reference import PROCESSES as DFM
    return float((DFM.get(process) or {}).get("minWall") or 0.8)


def _build_vec(build):
    if build is None or isinstance(build, str) and build == "auto":
        return None
    from .am import build_vector
    try:
        return np.asarray(build_vector(build), float)
    except Exception:  # noqa: BLE001
        v = np.asarray(build, float)
        return v if v.shape == (3,) else None


def _heights(mesh, view, p2, up=True):
    """The part's surface met by vertical rays at p2 (N, 2): the lowest hit
    seen from below and the highest seen from above, local heights; NaN
    where the ray misses."""
    n = len(p2)
    z = view.s0 - 5.0
    org = view.world(np.column_stack([p2, np.full(n, z)]))
    loc, ray, _ = mesh.ray.intersects_location(org, np.tile(view.up, (n, 1)), multiple_hits=True)
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    if len(ray):
        s = loc @ view.up
        np.minimum.at(lo, ray, s)
        np.maximum.at(hi, ray, s)
    lo[~np.isfinite(lo)] = np.nan
    hi[~np.isfinite(hi)] = np.nan
    return lo, hi


def _prism(view, p, n, poly, width):
    """The solid of a (outward, up) polygon, `width` wide across it, at the
    outline point p with outward normal n; world coordinates."""
    import manifold3d as m3d
    P = np.asarray(poly, float)
    a = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    if abs(a) < 1e-6:
        return None
    if a < 0:
        P = P[::-1]
    man = m3d.Manifold.extrude(m3d.CrossSection([P]), float(width)).translate((0.0, 0.0, -0.5 * width))
    ex = np.array([n[0], n[1], 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    ey = np.cross(ex, ez)                              # polygon x, y, extrusion: right-handed
    M = np.stack([ex, ez, ey], axis=1)
    o = np.array([p[0], p[1], 0.0])
    A = view.R.T @ M
    man = man.transform(np.hstack([A, (view.R.T @ o)[:, None]]))
    return man


def _poly_points(view, p, n, R_, lo, hi, width, step=0.45):
    """Points filling a feature between lo(r) and hi(r), local."""
    tan = np.array([-n[1], n[0]])
    out = []
    for r, a, b in zip(R_, lo, hi):
        if b <= a:
            continue
        s = np.linspace(a, b, max(2, int(math.ceil((b - a) / step)) + 1))
        for w in np.linspace(-0.5, 0.5, max(3, int(math.ceil(width / 0.8)) + 1)):
            q = p + r * n + w * width * tan
            out.append(np.column_stack([np.tile(q, (len(s), 1)), s]))
    return np.vstack(out) if out else np.zeros((0, 3))


def _round(part, view):
    """(centre, radius) of a part whose outline across `up` is a circle to 0.1 mm, else None."""
    key = "round" + view.shell.id
    if key not in part.levels:
        P = _outline(part.mesh, view.R, part.kind == "motor")
        c, *_ = np.linalg.lstsq(np.column_stack([2 * P, np.ones(len(P))]), (P ** 2).sum(axis=1), rcond=None)
        d = np.linalg.norm(P - c[:2], axis=1)
        part.levels[key] = (c[:2], float(d.max())) if np.ptp(d) < 0.1 and _edges(P)[0]["kind"] == "round" else None
    return part.levels[key]


def _curl(q, p, n, R):
    """Local points laid out flat at p, bent round the circle of radius R that p lies on: the way across becomes the arc."""
    q = np.asarray(q, float)
    d = q[:, :2] - p
    r, a = R + d @ n, d @ np.array([-n[1], n[0]]) / R
    return np.column_stack([p - R * n + (r * np.cos(a))[:, None] * n + (r * np.sin(a))[:, None] * np.array([-n[1], n[0]]), q[:, 2:]])


def _sector(r0, t, a) -> tuple:
    """(area, centroid's radius, second moment about its own tangent, inner and outer fibre) of a ring's sector +-a."""
    r1 = r0 + t
    A = a * (r1 ** 2 - r0 ** 2)
    c = 2 * math.sin(a) * (r1 ** 3 - r0 ** 3) / (3 * A)
    return A, c, (r1 ** 4 - r0 ** 4) / 4 * (a + math.sin(a) * math.cos(a)) - A * c ** 2, c - r0 * math.cos(a), r1 - c


def _swept(view, p, n, poly, width, R):
    """`_prism` bent round the circle of radius R: a curved arm, `width` of arc wide at R."""
    import manifold3d as m3d
    P = np.asarray(poly, float) + [R, 0.0]
    a = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    wide = math.degrees(width / R)
    man = m3d.Manifold.revolve(m3d.CrossSection([P if a > 0 else P[::-1]]), 256, wide)
    at = math.atan2(n[1], n[0]) - math.radians(wide) / 2
    c, k = math.cos(at), math.sin(at)
    o = np.append(p - R * np.asarray(n), 0.0)
    A = view.R.T @ np.array([[c, -k, 0.0], [k, c, 0.0], [0.0, 0.0, 1.0]])
    return man.transform(np.hstack([A, (view.R.T @ o)[:, None]]))


def _clip_solid(view, f):
    return _swept(view, f["p"], f["n"], f["poly"], f["width"], f["R"]) if f.get("R") else \
        _prism(view, f["p"], f["n"], f["poly"], f["width"])


def _clear_of(pts, tree_pts, d) -> bool:
    if not len(pts) or not len(tree_pts):
        return True
    from scipy.spatial import cKDTree
    return bool(cKDTree(tree_pts).query(pts, distance_upper_bound=d)[0].min() > d - 1e-9)


def _near(pts, tree_pts, d) -> np.ndarray:
    from scipy.spatial import cKDTree
    return cKDTree(tree_pts).query(pts, distance_upper_bound=d)[0] <= d


# ---------------------------------------------------------------------------
# a rib: a step to sit on and a stop beside


def _bearing_reach(mesh, view, p, n, half):
    """How far under the part a rib reaches so it bears on a face within 45
    degrees of level: BEAR on a flat, further round under a cylinder."""
    r = np.arange(-0.1, -half - 1e-9, -0.2)
    if not len(r):
        return None
    H, _ = _heights(mesh, view, p + r[:, None] * n)
    ok = np.isfinite(H)
    if not ok[: max(1, int(BEAR / 0.2))].all():
        return None
    H = H[: int(np.argmin(ok)) if not ok.all() else len(ok)]
    slope = np.abs(np.gradient(H, 0.2)) if len(H) > 2 else np.zeros(len(H))
    k = int(BEAR / 0.2)
    if slope[:k].max() < 0.2:
        return min(BEAR, half)
    lvl = np.nonzero(slope < 1.0)[0]
    return float(min(0.2 * lvl[0] + BEAR, half)) if len(lvl) else None


def _short_of_steps(mesh, view, p, n, e, t, gap):
    """The reach `e` of a rib `t` thick, cut to stay `gap` beside anything that stands down from the face it bears on (a
    board's solder tails), or None where too little is left. Drawn up to such a step the ledge touched it, and a
    Raspberry Pi had no play that way, whatever its stops left."""
    tan = np.array([-n[1], n[0]])
    r = np.arange(0.05, e + gap + 0.05, 0.05)
    for k in (-1.0, -0.5, 0.0, 0.5, 1.0):
        H, _ = _heights(mesh, view, p - r[:, None] * n + k * (0.5 * t + gap) * tan)
        level = np.nonzero(np.abs(np.diff(H)) < 0.05)[0]       # past the round of a cylinder's side, which is no step
        if not len(level):
            continue
        down = np.nonzero(-np.diff(H[level[0]:]) > 0.1)[0]      # twice as steep as what it may bear on
        if len(down):
            e = min(e, float(r[level[0] + down[0]]) - gap)
    return e if e > 2.0 * gap else None        # the part may move a gap off it and still bears

_SEAM = "past the seam, against the other half's wall"


def _rib(job, view, part, p, n, w, seat=True, t=None, low=False, under=False):
    """_rib_at with its stop up past the part's centre of mass, or, where
    something is in the way of that (or `low`), 1 mm up the part's edge.
    under: or as high as what covers it leaves, for a way nothing else closes."""
    got, why = _rib_at(job, view, part, p, n, w, seat, t, low=low)
    # (not for a motor past the seam: it shakes about its middle, and a pendant's on four such stops could turn; it is glued instead)
    if not low and got is None and why in ("another part or its way in", "a clip's room", "an opening beside it", *([_SEAM] if part.kind != "motor" else [])):
        got, again = _rib_at(job, view, part, p, n, w, seat, t, low=True)
        if got is None and seat and why == again == _SEAM:
            # the seam takes any stop there: the step alone, for a part whose end stands level with it (a dev board's radio
            # hangs 0.9 mm under its lid's edge: with no seat below it the board lay on its plug's end alone, 44 mm long)
            got, _w = _rib_at(job, view, part, p, n, w, seat, t, low="seat")
            got = got if got and got["seat"] else None
    # (never unasked: as a first rib round a speaker's cell it took the room its arms need, and made deeper, a sound stop of a dev
    # board came back as one of these, 1.2 mm deep and 3.5 mm free, at 0.08 of its load)
    if under and not low and got is None and part.kind != "motor" and why in ("another part or its way in", _SEAM, "no wall under it"):
        got, _w = _rib_at(job, view, part, p, n, w, seat, t, low="under")
        # a neighbour that stands a little further out than the part: as far off it as that one leaves, up to twice the gap
        # (the square corner of a watch's display 0.27 mm past its board's round one, and no stop there at all)
        for low, off in [(q, q_) for q_ in (0.1, 0.2, 0.3, 0.4) for q in (False, True, "under")]:
            if got is not None:
                break
            got, _w = _rib_at(job, view, part, p, n, w, seat, t, low=low, off=off)
    return (got, None) if got is not None else (None, why)


def _wall_across(job, view, part, d, reach, step=0.05) -> float:
    """mm from a part to the wall it faces along `d` (across the view), `reach` where there is none nearer."""
    import trimesh
    key = (view.shell.id, part.id, *(np.round(d, 2) + 0.0), round(reach, 3))
    if key not in job.facing:
        way = view.world([d[0], d[1], 0.0])
        f = np.nonzero(part.mesh.face_normals @ way > 0.7)[0]
        got = reach
        if len(f):
            P, _ = trimesh.sample.sample_surface(part.mesh.submesh([f], append=True), 600, seed=0)
            r = np.arange(0.0, reach + step, step)
            Q = (np.asarray(P)[:, None] + r[None, :, None] * way).reshape(-1, 3)
            S = np.minimum.reduce([v.read(v.solid, v.local(Q)) for v in job.views.values()]).reshape(len(P), len(r))   # either half's
            S = S[S[:, 0] > 0]                           # (a socket in its opening starts in the wall)
            hit = S <= 0
            on = hit.any(axis=1)
            if on.any():
                i = np.argmax(hit[on], axis=1)
                a, b = S[on][np.arange(len(i)), i - 1], S[on][np.arange(len(i)), i]
                got = min(reach, float((r[i - 1] + step * a / np.maximum(a - b, 1e-9)).min()))
        job.facing[key] = got
    return job.facing[key]


def _stepped_back(view, xy, hi, side, oth, out, r):
    """(radii, points, tops) of a stop's columns at `r`, `xy` from tops `hi`, each (`out`: those past the part) no higher than the
    seam, the other parts and the product's outside leave it, none higher than the one before it; nan where nothing of it can
    stand. Where the seam ends it, it ends exactly there: on the parting face, and in one upright step under the other half's
    wall. Looked for 0.1 mm apart, a desk hub's stood 0.04 mm under the face of the wall they run into, with a crumb on top."""
    hi, r, xy, out = np.array(hi, float), np.array(r, float), np.array(xy, float), np.array(out, bool)
    across = np.array([-0.5, 0.0, 0.5])[:, None] * np.asarray(side, float)

    def free(c, s):
        """Whether the seam leaves all of a column over c at heights s."""
        q = np.column_stack([np.repeat(c + across, len(s), axis=0), np.tile(s, 3)])
        return np.ones(len(s), bool) if view.shell.keep is None else (view.shell.keep(view.world(q)) <= 1e-6).reshape(3, -1).all(axis=0)

    def between(ok, no, test):
        for _ in range(24):
            mid = 0.5 * (ok + no)
            ok, no = (mid, no) if test(mid) else (ok, mid)
        return ok
    seam = np.zeros(len(hi), bool)
    for i in np.nonzero(out)[0]:
        s = np.arange(hi[i], view.s0, -0.1)
        q = np.vstack([np.column_stack([np.tile(xy[i] + k, (len(s), 1)), s]) for k in across])
        bad = (view.read(oth, q) < CLEAR) | (view.read(view.job.space.ext, q) > -0.4 * view.job.skin)
        bad, wall = (v.reshape(3, -1).any(axis=0) if a else v.reshape(3, -1).all(axis=0) for a, v in ((1, bad), (0, view.read(view.solid, q) < 0.0)))
        lost = ~free(xy[i], s)
        end = int(np.argmax(wall)) if wall.any() else len(s)
        lost = np.nonzero(lost[:end])[0]                             # (the seam takes none of it, down to its own wall)
        ok = np.nonzero(~bad[:end])[0]
        ok = ok[ok > lost[-1]] if len(lost) else ok
        hi[i] = s[ok[0]] if len(ok) else np.nan
        if len(ok) and len(lost) and ok[0] == lost[-1] + 1:
            hi[i], seam[i] = round(between(s[ok[0]], s[lost[-1]], lambda z: free(xy[i], np.array([z]))[0]), 5), True
    k = np.nonzero(out)[0]
    hi[k] = np.minimum.accumulate(hi[k])
    for i in k[1:][::-1]:
        if seam[i] and hi[i - 1] - hi[i] > 0.02 and out[i - 1]:
            up = np.append(np.arange(hi[i] + 0.01, hi[i - 1], 0.1), hi[i - 1])
            f = between(0.0, 1.0, lambda f: free(xy[i - 1] + f * (xy[i] - xy[i - 1]), up).all())
            c, x = xy[i - 1] + f * (xy[i] - xy[i - 1]), r[i - 1] + f * (r[i] - r[i - 1])
            r, xy = np.insert(r, i, [x, x]), np.insert(xy, i, [c, c], axis=0)
            hi, out = np.insert(hi, i, [hi[i - 1], hi[i]]), np.insert(out, i, True)
            out = np.insert(out, i, True)
    return r, xy, hi


def _rib_at(job, view, part, p, n, w, seat=True, t=None, low=False, near=False, off=0.0):
    """A rib at an outline point, `w` mm deep past the gap, or (None, why). off: mm more of gap, never more than the gap again."""
    t, mesh = t or job.t, part.mesh
    tan = np.array([-n[1], n[0]])
    own, oth = view.way(part.id), view.others(part.id)
    half = 0.5 * float(np.min(np.ptp(view.local(np.vstack([part.lo, part.hi]))[:, :2], axis=0)))
    e = _bearing_reach(mesh, view, p, n, half - 0.2)
    lo_e, hi_e = _heights(mesh, view, (p - 0.1 * n)[None])
    if not np.isfinite(lo_e[0]):
        return None, "no edge here"
    sa, sb = float(lo_e[0]), float(hi_e[0])
    com = float(view.local(part.com)[2])
    ext_along = float(np.ptp(view.local(np.vstack([part.lo, part.hi])) @ np.array([n[0], n[1], 0.0])))
    g = job.gap(part, view.world([n[0], n[1], 0.0]), ext_along, halves=1 if part.id in view.shell.home or view.shell.id == "whole" else 2)
    # half the play each side, but where the wall across the part leaves it less, this stop leaves the rest: a Raspberry Pi
    # 0.1 mm off its case's far wall had 0.45 of the 0.70 mm it takes to go in at the worst sizes
    short = g["drawn"] - _wall_across(job, view, part, -n, g["drawn"])
    if short > 0.02:
        g = {**g, **{k: round(g[k] + short, 3) for k in ("built", "drawn", "worst")}}
    if off:
        if off > g["drawn"]:
            return None, "another part or its way in"
        g = {**g, **{k: round(g[k] + off, 3) for k in ("built", "drawn", "worst")}}
    gd = g["drawn"]
    if e:
        e = _short_of_steps(mesh, view, p, n, e, t, gd)
    # up to the part's centre of mass at least, so a side load does not tip
    # it over the stop, and never past the part's own edge
    stop = sa if low == "seat" else min(sb, sa + 1.0 if low else max(com + 0.5, sa + 1.0))
    c = 0.0 if low in ("seat", "under") else min(0.2 if low else 0.6, 0.5 * w)
    if low == "under":
        # as high as what lies over it leaves room for, if that still catches the part's edge: of its own half once the part
        # has lifted by all its play, of the other half with both halves and the part off by their tolerances. A watch's 1 mm
        # board has its display 0.28 mm behind it, which a stop past its far face ran into
        r, s = np.arange(gd, gd + w + 0.1, 0.2), np.arange(sa, stop + 1e-6, 0.05)
        q = np.column_stack([np.repeat(np.vstack([p + r[:, None] * n + k_ * t * tan for k_ in (-0.5, 0.0, 0.5)]), len(s), axis=0),
                             np.tile(s, 3 * len(r))])
        shut = (view.read(oth, q) < CLEAR).reshape(-1, len(s)).any(axis=0)
        stop = float(s[max(int(np.argmax(shut)) - 1, 0)]) if shut.any() else stop
        if stop - sa < job.gap(part, view.up, float(sb - sa), halves=2, sides=1)["drawn" if part.id in view.shell.home else "built"] + 0.2:
            return None, "another part or its way in"
    top_s = stop + c
    beside = None
    if view.shell.front:
        # the side wall it stands on, at the height of the ledge: not the floor over it (under a watch's display), which
        # its top meets first (a stop hung from that floor, 2.3 mm short of the wall, #203), and where there is one a wall
        # that is there over a root as deep as the ledge is thick: two ledges ended on the floor's edge, 0.9 mm of it, and
        # read 0.59 on tetrahedra where the board is pressed on them
        r = np.arange(0.0, 8.01, 0.1)

        def walled(down):
            at = [np.column_stack([p + r[:, None] * n + k_ * t * tan, np.full(len(r), sa - down * t)]) for k_ in (-0.45, 0.0, 0.45)]
            return np.all([(view.read(view.solid, q) < 0.0) & (view.read(view.cut, q) > 0.0) for q in at], axis=0)
        hit = walled(0.5)
        root = hit & walled(1.0) & walled(1.5)
        hit = root if root.any() and not near else hit
        if not hit.any():
            return None, "no wall under it"
        beside = float(r[int(np.argmax(hit))])
        w = max(w, beside - gd + 0.6 * job.skin)

    def shape(use_seat):
        ra = np.arange(-e, -0.05, 0.3) if use_seat else np.zeros(0)
        rb = np.arange(gd, gd + w + 1e-9, 0.25 if low == "under" else max(0.3, w / 8))
        if gd + 0.05 < (turn := gd + top_s - stop) < gd + w - 0.05:
            # (where its slope comes out at its top is a corner of it: between two places read it came out as a second slope, a
            # crease of 1.5 to 6.5 degrees over every stop of a desk hub)
            rb = np.sort(np.append(rb[np.abs(rb - turn) > 0.05], turn))
        rg = np.array([0.0, gd - 1e-3]) if use_seat else np.zeros(0)
        Ha = _heights(mesh, view, p + ra[:, None] * n)[0] if use_seat else np.zeros(0)
        if use_seat and not np.isfinite(Ha).all():
            return None
        up_ = np.concatenate([Ha, np.full(len(rg), sa), np.minimum(stop + (rb - gd), top_s)])
        return np.concatenate([ra, rg, rb]), up_

    for use_seat in ([True, False] if (seat and e) else [False]):
        if view.shell.front and not use_seat:
            why = locals().get("why") or "no room for a ledge under its edge"
            continue                            # there, a rib that carries nothing is of no use
        got = shape(use_seat)
        if got is None:
            continue
        rs, hi = got
        xy = p + rs[:, None] * n
        if low == "under" and not view.shell.front:
            # its back steps down under the other half's wall, to stand on its own side wall as deep as there is room: a
            # watch's stop past the seam, straight up from its floor, stood 9 mm free and 2 mm deep
            rs, xy, hi = _stepped_back(view, xy, hi, t * tan, oth, rs > gd - 1e-6, rs)
            end = int(np.argmin(np.append(np.isfinite(hi), False)))
            rs, hi, xy = rs[:end], hi[:end], xy[:end]
            if end < 2 or hi[rs > gd - 1e-6].max(initial=-1e9) < stop - 1e-6:
                why = _SEAM
                continue
        # a part that swings or slides in along a slope: the stop's face
        # leans back just enough to let it past
        out_ = np.nonzero(rs > gd - 1e-6)[0]
        # under what rides on the part and hangs out past its edge, with the play the part has that way: read on its own faces.
        # On the grid, 0.5 mm in a case as big as a desk computer's, two plates came out flush under a board on a Raspberry Pi
        if part.riders and len(out_):
            aside = np.arange(-0.5 * t - gd, 0.5 * t + gd + 0.2, 0.3)
            fine = np.arange(rs[out_[0]], rs[-1] + gd + 0.2, 0.3)
            q = (p + fine[:, None, None] * n + aside[None, :, None] * tan).reshape(-1, 2)
            over = np.nanmin([np.full(len(q), np.inf)] + [_heights(m, view, q)[0] for m in part.riders], axis=0).reshape(len(fine), -1).min(axis=1)
            if np.isfinite(over).any():
                over = over - job.gap(part, view.up, float(sb - sa), halves=2, sides=1)["drawn"]
                near_ = np.abs(fine[None] - rs[out_][:, None]) <= max(float(np.diff(rs[out_]).max(initial=0.0)), gd) + 0.01
                hi[out_] = np.minimum(hi[out_], np.where(near_, over, np.inf).min(axis=1))
        lean = 0.0
        for i in out_:
            ss = np.arange(sa - 0.6, hi[i] + 0.01, 0.2)
            v = np.min([view.read(own, np.column_stack([np.tile(xy[i] + k_ * t * tan, (len(ss), 1)), ss]))
                        for k_ in (-0.5, 0.0, 0.5)], axis=0)
            bad = v < min(gd, g["built"]) - 0.6 * job.space.h
            if bad.any():
                hi[i] = ss[max(int(np.argmax(bad)) - 1, 0)]
        if view.shell.front:
            # its stop ends under what the exterior leaves open (the display's pocket over a watch's board)
            for i in out_:
                ss = np.arange(sa, hi[i] + 0.01, 0.1)
                over = view.read(job.space.ext, np.column_stack([np.tile(xy[i], (len(ss), 1)), ss])) > -0.1
                if over.any():
                    hi[i] = max(ss[max(int(np.argmax(over)) - 1, 0)], sa)
            if use_seat and hi[out_[0]] < sa + 0.3:
                hi[out_] = sa                       # its way in passes there: a ledge with no stop
            hi[out_] = np.minimum(hi[out_], hi[out_[0]])
            stop = float(hi[out_[0]])
        face = hi[out_]
        if len(out_) and not view.shell.front and face[0] < stop - 0.25:
            up_i = np.nonzero(face >= sa + min(0.8, 0.8 * (stop - sa)))[0]
            if not len(up_i) or rs[out_][up_i[0]] - gd > 1.2:
                why = "its own way in"
                continue
            lean = float(rs[out_][up_i[0]] - gd)
        f, solid = view.floor(xy, hi)
        for dt in (-0.45, 0.45):
            f2, s2 = view.floor(xy + dt * t * tan, hi)
            f, solid = np.minimum(f, f2), solid & s2
        # where the wall is missing (a door under a battery) the rib spans
        # over the hole, clear of what is in it
        lo = np.where(solid, f - 0.6 * job.skin, np.nan)
        ledge = None
        if part.riders and (hi[rs > gd - 1e-6] < f[rs > gd - 1e-6]).any():
            why = "its own way in"                  # what rides on the part hangs down to the wall there
            continue
        if view.shell.front:
            # nothing under it but the seam: it stands on the side wall, its underside sloping
            # down to it at 45 degrees (it prints, and it is deepest where it bends most)
            solid = solid & (rs > beside - 1e-6)
            on = np.nonzero(solid)[0]
            if not len(on) or rs[on[-1]] - rs[on[0]] < 0.25:
                why = "no wall under it"
                continue
            first, end = int(on[0]), int(on[0] + np.argmin(np.append(solid[on[0]:], False)))
            rs, hi, xy, solid = rs[:end], hi[:end], xy[:end], solid[:end]
            f = lo = np.minimum(hi - t, sa - t - (rs - rs[0]))
            ledge = {"arm": float(rs[first] + 0.5 * e) if use_seat else 0.0, "depth": float(sa - lo[first])}
            solid = np.ones(len(rs), bool)
        elif not solid.all():
            for i in np.nonzero(~solid)[0]:
                s = np.arange(hi[i] - 0.3, view.s0, -0.2)
                if not len(s):
                    lo[i] = hi[i]                   # its top is already at the cut: no height for a rib here
                    continue
                q = np.column_stack([np.tile(xy[i], (len(s), 1)), s])
                bad = (view.read(oth, q) < CLEAR) | ((view.read(job.space.ext, q) > -job.skin) & (view.read(view.shut, q) > 0.0))
                k = int(np.argmax(bad)) if bad.any() else len(s) - 1
                lo[i] = s[max(k - 1, 0)]
            room = hi - lo
            if use_seat and (room[rs <= 0] < t).any():
                continue
            if (room[~solid] < t).any() or solid.sum() < 2:
                if not use_seat:
                    return None, "no wall under it"
                continue
        pts = _poly_points(view, p, n, rs, np.maximum(lo, f), hi - 0.02, t)
        if not len(pts):
            continue
        E = view.read(job.space.ext, pts)
        O = view.read(oth, pts)
        inside = E < -job.skin + 0.05
        if (O[inside] < CLEAR).any():
            why = "another part or its way in"
            continue
        r_ = (pts[:, :2] - p) @ n
        W = view.read(own, pts)
        # beside: the gap; under: touching the seat is the point
        by = (r_ > gd - 0.05) & ((not view.shell.front) | (pts[:, 2] > sa))
        if (W[by & inside] < min(gd, g["built"]) - 0.6 * job.space.h).any() or \
                (W[(r_ <= 0) & inside] < -0.6 * job.space.h).any():
            why = "its own way in"
            continue
        if not _clear_of(view.world(pts), job.moving, 0.5):
            why = "a clip's room"
            continue
        # the face that stops the part, and what it sits on, have to be left
        # once the seam is cut (a room sensor's ribs lost theirs and counted, #192)
        met = pts[((r_ > gd - 0.05) & (r_ < gd + 0.6) & (pts[:, 2] > sa)) | (r_ <= 0)]
        if view.shell.loses(view.world(met)).any():
            why = _SEAM
            continue
        # and where a hole is cut: behind one that the exterior draws, the grid reads the room as wall (a Raspberry Pi's three
        # stops stood behind its network and USB holes, and were cut away)
        if (view.read(view.holes, met) < 0.0).any():
            why = "an opening beside it"
            continue
        why = None
        break
    else:
        if view.shell.front and not near:           # the outer wall is too far off for a ledge: on whatever it meets first
            return _rib_at(job, view, part, p, n, w, seat, t, low, near=True)
        return None, locals().get("why") or "no room"
    # the side wall holds the rib's back up to where it rises to: only what
    # stands free above that bends
    back = f[(rs > gd - 1e-6) & solid]
    tied = float(back.max()) if len(back) else float(np.nanmin(f))
    H = float(stop - tied)
    foot = rs[solid]
    D = float(foot.max() - foot.min()) if len(foot) else 0.0
    if ledge:
        H = 0.0                                 # its stop runs out into the side wall
    poly = np.vstack([np.column_stack([rs, hi]), np.column_stack([rs, lo])[::-1]])
    neck = None
    if low == "under" and not view.shell.front and H > 0.2:
        # (arm, depth) at every height the stop stands free at: as deep as what of it goes on up past there
        neck = [(0.5 * (stop + sa) - h, max(float(np.max(rs[(rs > gd - 1e-6) & (hi > h - 1e-6)], initial=gd)) - gd, 0.1))
                for h in np.arange(sa, tied - 1e-6, -0.25)]
    return {"neck": neck, "kind": "rib", "part": part.id, "shell": view.shell.id, "p": p, "n": n, "w": w, "e": e if use_seat else 0.0,
            "seat": bool(use_seat), "gap": g, "t": t, "stop": stop, "sa": sa, "H": max(H, 0.0), "D": D, "poly": poly,
            "width": t, "tied": tied, "pts": view.world(pts), "tall": float(np.max(hi) - np.nanmin(lo)),
            "engage": float(np.max(hi[rs > gd - 1e-6])) - sa if lean else stop - sa, "lean": lean, "ledge": ledge, "low": low}, None


CELLS = {"battery", "coin-cell", "can"}


def _no_step(view, part, f):
    """Leave out the step under a cell where it is lower than the print is
    accurate to: it may come out level with the floor, which carries a flat
    cell as well (a watch's cell stood on eight 0.27 mm steps, #202)."""
    if f["kind"] != "rib" or not f["seat"] or part.kind not in CELLS:
        return
    r = -np.linspace(0.1, f["e"], 4)
    under, solid = view.floor(f["p"] + r[:, None] * f["n"], np.full(4, f["sa"]))
    high = float(np.max(f["sa"] - under))
    if not solid.all() or high >= f["gap"]["printed"]:
        return
    top, low = np.split(f["poly"], 2)
    keep = top[:, 0] > f["gap"]["drawn"] - 1e-6
    f["poly"], f["onFloor"] = np.vstack([top[keep], low[::-1][keep][::-1]]), round(high, 2)


def _to_wall(view, f) -> float | None:
    """The depth past the gap at which a rib's stop meets the side wall, or
    None when that is further than 8 mm."""
    r = np.arange(0.0, 8.01, 0.2)
    q = f["p"] + (f["gap"]["drawn"] + r)[:, None] * f["n"]
    P = np.column_stack([q, np.full(len(r), f["stop"])])
    E = view.read(view.job.space.ext, P)
    S = view.read(view.solid, P)
    k = np.nonzero((E > -view.job.skin + 0.1) & (S < 0.1))[0]
    return float(r[k[0]] + 0.4) if len(k) else None


def _rib_contacts(view, f):
    out = []
    n3 = np.array([f["n"][0], f["n"][1], 0.0])
    if f["seat"]:
        r = -0.5 * f["e"]
        k = int(np.argmin(np.abs(f["poly"][:, 0][: len(f["poly"]) // 2] - r)))
        s = float(f["poly"][k, 1])
        out.append({"p": view.world(np.append(f["p"] + r * f["n"], s)), "d": -view.up, "what": "seat",
                    "half": (0.5 * f["e"], 0.5 * f["t"], 0.6)})
    if f["n"] is not None and f["engage"] > 0.2:
        s = 0.5 * (f["sa"] + f["stop"])
        out.append({"p": view.world(np.append(f["p"] + f["gap"]["drawn"] * f["n"], s)), "d": view.world(_leaning(n3, f)),
                    "what": "stop", "gap": f["gap"]["drawn"], "half": (0.4, 0.5 * f["t"], 0.5 * f["engage"])})
    return out


def _leaning(n3, f):
    """The way a stop's face blocks: square to the part, or tipped toward
    the floor when it leans back for the part's way in."""
    if not f.get("lean"):
        return n3
    v = n3 + np.array([0.0, 0.0, -f["lean"] / max(f["engage"], 0.3)])
    return v / np.linalg.norm(v)


def _met(r) -> float:
    """How much of its goal a check meets: 1 or more only where it passes. Its safety is rounded, and a stop at 1.498 that
    read as 1.50 ended the sizing and then failed the plan."""
    m = r["sf"] / r["target"]
    return m if r["pass"] else min(m, 1.0 - 1e-3)


def _rib_checks(job, view, f, seat_N, stop_N) -> list:
    """The rib against its worst seat and stop load."""
    from .joints import _row
    from .verify import STRESS_ALLOWANCE

    t, sf = f["t"], job.sf
    rows = []
    seat_N, stop_N = (x if x > 0.01 else 0.0 for x in (seat_N, stop_N))
    a_up = job.allow(view.up) * sf
    if seat_N > 0 and f["seat"]:
        a_b = job.st["inPlane"]
        rows.append(_row("bearing", seat_N / (t * f["e"]), a_b, basis="part on the step", target=sf))
    if stop_N > 0:
        rows.append(_row("stop-bearing", stop_N / (t * max(f["engage"], 0.2)), job.st["inPlane"],
                         basis="part on the stop", target=sf))
    if stop_N > 0 and f["H"] > 0.2:
        # the stop above the step, bent about its foot in the rib's plane
        rows.append(_row("stop-bending", float(6 * stop_N * max([a / d ** 2 for a, d in f["neck"]]) / t) if f.get("neck") else
                         6 * stop_N * min(f["engage"], f["H"]) / (t * f["w"] ** 2), a_up,
                         basis="cantilever, depth the rib past the part", target=sf))
        rows.append(_row("foot-bending", 6 * stop_N * f["H"] / (t * max(f["D"], 1e-3) ** 2), a_up,
                         basis="cantilever from the wall, full depth", target=sf))
        # a deep thin cantilever tips over sideways before it breaks:
        # Timoshenko's 4.01 sqrt(E Iy G J) / L^2 for a tip load
        E, nu = float(job.mat.E), float(getattr(job.mat, "nu", 0.35))
        D = max(f["D"], t)
        cr = 4.01 * math.sqrt(E * D * t ** 3 / 12 * E / (2 * (1 + nu)) * D * t ** 3 / 3 * (1 - 0.63 * t / D)) \
            / max(f["H"], 0.5) ** 2
        rows.append(_row("tipping", stop_N / (t * D), cr / (t * D), basis="lateral-torsional buckling", target=sf))
    elif stop_N > 0 and f["engage"] > 0.2 and not f.get("ledge"):
        # one the side wall holds up to its top does not bend: its foot parts from the layer under it, and the wall behind
        # takes half. The bond's stress at six stops of a dev board's box, each solved on tets, was 0.37 to 0.52 of load over
        # foot, and 0.75 to 0.77 as the delivered half is judged: half of a beam's 1.5
        rows.append(_row("stop-foot", 0.5 * 1.5 * stop_N / (t * f["w"]), a_up / STRESS_ALLOWANCE,
                         basis="layer bond at the foot, half the push in the wall behind", target=sf))
    if seat_N > 0 and f["seat"] and f.get("ledge"):
        out3, d = view.world(np.array([f["n"][0], f["n"][1], 0.0])), f["ledge"]["depth"]
        rows.append(_row("ledge-bending", 6 * seat_N * f["ledge"]["arm"] / (t * d ** 2), job.allow(out3) * sf,
                         basis="cantilever off the side wall", target=sf))
        rows.append(_row("ledge-shear", 1.5 * seat_N / (t * d), job.allow(out3) * sf / math.sqrt(3.0),
                         basis="cantilever off the side wall", target=sf))
    elif seat_N > 0 and f["seat"]:
        A = t * max(f["D"], f["e"])
        I = t ** 3 * max(f["D"], f["e"]) / 12
        Lc = max(f["H"], 0.5)
        rows.append(_row("column", seat_N / A, math.pi ** 2 * float(job.mat.E) * I / (4 * Lc ** 2) / A,
                         basis="Euler, free top", target=sf))
    return rows


def _depth_for(job, view, f, stop_N) -> float:
    """The depth past the gap a stop load needs."""
    a = job.allow(view.up)
    if f["H"] <= 0.2:
        return f["w"]
    w1 = math.sqrt(6 * stop_N * max(min(f["engage"], f["H"]), 0.1) / (f["t"] * a))
    d = math.sqrt(6 * stop_N * f["H"] / (f["t"] * a))
    base = (f["e"] if f["seat"] else 0.0) + f["gap"]["drawn"]
    return max(w1, d - base, f["t"])


def _firm(view, f) -> bool:
    """Whether the wall behind a stop is whole: no opening nearer to where it meets the wall than its half width and the
    wall's thickness, over which its push spreads (45 degrees through the wall, assumed). A stop on the 2 mm bar between
    two air slots breaks the bar."""
    # (one that stands on the floor needs no side wall, and a step alone pushes none)
    r = _to_wall(view, f) if f.get("ledge") or (f["H"] < 0.3 and f.get("engage", 1.0) > 0.2) else None
    if r is None:
        return True
    q = f["p"] + (f["gap"]["drawn"] + r - 0.4 + 0.5 * view.job.skin) * f["n"]
    P = view.world(np.array([[*q, z] for z in np.linspace(f["sa"], f["stop"], 3)]))
    return all(float(np.min(o.sdf(P))) > 0.5 * f["t"] + view.job.skin for o in view.shell.ports)


def _crowds(job, p, n, ribs, t=None) -> bool:
    """Whether a rib at p would stand side by side with one of `ribs` with less between them than the process leaves open
    (minHole). Two ledges of a watch's board, on two short edges of its corner, stood 2.7 mm apart: what filled the slit
    between them left closed pockets, and either holds that corner."""
    return any(float(n @ f["n"]) > 0.7 and float(np.linalg.norm(p - f["p"])) < 0.5 * ((t or job.t) + f["t"]) + job.min_slot for f in ribs)


def _try_near(job, view, part, edge, s, w, slide=6.0, make=None, taken=(), seated=False, firm=False, beside=()):
    """The rib at arc length s, or the nearest place along the edge that
    takes one (no further than `slide`, no closer than 2 t to another).
    seated: only one the part rests on, not a stop at its side alone;
    firm: only one with whole wall behind it (`_firm`). beside: the part's ribs on its other edges, `_crowds` of none."""
    why = "no room"
    L = edge["L"]
    for ds in sorted(np.arange(-slide, slide + 1e-9, 0.5), key=abs):
        x = s + ds
        if edge["kind"] == "edge" and not 0.5 * job.t <= x <= L - 0.5 * job.t:
            continue
        if any(_apart(edge, x, y) < max(2.5 * job.t, job.t + job.min_slot) for y in taken):
            continue
        p, n = _on(edge, x)
        if _crowds(job, p, n, beside):
            why = "another rib of its own"
            continue
        if make is None:
            # deeper only where it has to be to reach wall (past a door)
            for w_ in (w, 2 * w, 4.0, 6.0, 8.0):
                got, why_ = _rib(job, view, part, p, n, w_)
                if got is not None or why_ != "no wall under it":
                    break
        else:
            got, why_ = make(job, view, part, p, n, w)
        if got is not None and seated and not got["seat"]:
            got, why_ = None, "no room for a step under its edge"
        if got is not None and firm and not _firm(view, got):
            got, why_ = None, "an opening beside it"
        if got is not None:
            got["at_s"] = x
            return got, None
        why = why_ or why
    return None, why


def _loads_of(job, part, drop_g):
    """[(name, force, at)] on the part: each drop, then what it was given."""
    out = []
    for f, g in drop_g.items():
        d = _vec(f)
        out.append((f"drop{f}", part.mass * 9.81 * g * d, part.com))
    out += [(ld["name"], np.asarray(ld["force"], float), np.asarray(ld["at"], float)) for ld in part.loads]
    return out


def _vec(name):
    v = np.zeros(3)
    v["xyz".index(name[-1])] = -1.0 if name[0] == "-" else 1.0
    return v


def _home_ribs(job, view, part, drop_g):
    """Ribs round one part in the shell it goes into (`_rounds`). A part pushed sideways at its edge, as a cable pushes its
    socket, gets them a second time with a stop beside each such push. Of the two, where the second leaves no more loads
    uncarried and is no weaker than asked, the one whose stops push less on the weakest wall behind them (`_on_walls`): stops a
    way off take the push as a couple, and that came out on the 2 mm lands between a room sensor's air slots (#290).
    Where some still lean on such strips, a third time with its corners, which have whole wall both ways: that board's ribs passed
    here and broke the strips at 0.89 of the 1.5 asked, and it has a cut-out at each corner for its maker's posts.
    So too where one is weaker than asked: a puck's board had room for one rib behind it, an 11 mm finger beside the motor that
    took its plug's 20 N at 0.33 of its margin, and two corners share that push (#250)."""
    got = _rounds(job, view, part, drop_g)
    if part.loads and got[2]:
        near = _rounds(job, view, part, drop_g, beside=True)
        walls = [_on_walls(job, view, part, g[2], drop_g) for g in (got, near)]
        if near[2] and near[0] <= got[0] and near[1] >= min(1.0, got[1]) and walls[1] < 0.9 * walls[0]:
            got = near
    bars = sum(not _firm(view, f) for f in got[2]) if view.shell.ports and part.kind != "motor" else 0
    weak = bool(got[2]) and got[1] < 1.0 and part.kind != "motor"
    loads = _loads_of(job, part, drop_g)
    for beside in (False, True) if weak and part.loads else (False,) if bars or weak else ():
        new = _rounds(job, view, part, drop_g, beside=beside, corners=True)
        on = sum(not _firm(view, f) for f in new[2]) if view.shell.ports else 0
        if new[0] <= got[0] and new[1] >= min(1.0, got[1]) and (on < bars or weak and on <= bars and (new[1] >= 1.0 > got[1] or new[1] > got[1] + 0.02)) \
                and (weak or _at_one_place(job, view, part, new[2], loads) <= 1.1 * _at_one_place(job, view, part, got[2], loads)):
            got, bars = new, on
        if got[1] >= 1.0:
            break
    # in line with the ribs of the parts placed before it, where that holds it as well for no more material: one stepped plate
    # does both their work (at a puck's corners a cell's ribs and its board's stood in two planes, 1.6 to 6 mm apart)
    others = [f["solid"] for f in job.lined.get(view.shell.id, [])]
    if others and got[2]:
        new = _rounds(job, view, part, drop_g, lined=True)
        if new[2] and new[0] <= got[0] and new[1] >= min(1.0, got[1]) and \
                (not view.shell.ports or sum(not _firm(view, f) for f in new[2]) <= sum(not _firm(view, f) for f in got[2])):
            sizes = [_together(view, others, g[2]) for g in (got, new)]
            got = new if sizes[1] <= 1.001 * sizes[0] else got
    return got[2], got[3]


def _at_one_place(job, view, part, feats, loads) -> float:
    """N: the most any load puts on one place of a side wall, by a stop on it and by the part against the wall within 4 skins."""
    cs = [c for f in feats for c in _rib_contacts(view, f)]
    cs += _screwed(view, part) + _walled(job, view, part, cs) + _pressed(job, view, part)
    side = [i for i, c in enumerate(cs) if c.get("what") in ("stop", "wall")]
    if not side:
        return 0.0
    P, D = np.array([cs[i]["p"] for i in side]), np.array([cs[i]["d"] for i in side])
    by = (np.linalg.norm(P[:, None] - P[None], axis=2) <= 4.0 * job.skin) & (D @ D.T > 0.9)
    return max((float((by @ reactions(cs, F, at, mu=FRICTION)["f"][side]).max()) for _n, F, at in loads), default=0.0)


def _together(view, others, feats) -> float:
    """mm3: what ribs add to the holders already there."""
    import manifold3d as m3d

    return m3d.Manifold.batch_boolean([*others, *(_prism(view, f["p"], f["n"], f["poly"], f["width"]) for f in feats)], m3d.OpType.Add).volume()


def _in_line(job, view, part, ed) -> list:
    """(where along a straight edge a rib stands in one plane with a rib of another part on that side, that rib's thickness)."""
    if ed["kind"] != "edge":
        return []
    return [(float((f["p"] - ed["p"]) @ ed["t"]), f["t"]) for f in job.lined.get(view.shell.id, [])
            if f["part"] != part.id and float(f["n"] @ ed["n"]) > 0.999]


def _on_walls(job, view, part, feats, drop_g) -> float:
    """N: the most any load puts through one stop into the side wall, on a wall with an opening beside the stop if there is one
    (`_firm`), else on any."""
    cs = [(f, c) for f in feats for c in _rib_contacts(view, f) if c["what"] == "stop"]
    rest = [c for f in feats for c in _rib_contacts(view, f) if c["what"] != "stop"]
    rest += _screwed(view, part) + _walled(job, view, part, [c for _f, c in cs]) + _pressed(job, view, part)
    weak = [not _firm(view, f) for f, _c in cs]
    top = [0.0, 0.0]
    for _n, F, at in _loads_of(job, part, drop_g):
        r = reactions([c for _f, c in cs] + rest, F, at, mu=FRICTION)
        for x, w in zip(r["f"], weak):
            top[w] = max(top[w], float(x))
    return top[1] if any(weak) else top[0]


def _rounds(job, view, part, drop_g, beside=False, corners=False, lined=False):
    """(loads left uncarried, least margin, ribs, why none): two on an edge, more
    on an edge whose ribs cannot be made strong enough where they stand. Of
    the rounds, the one that leaves the fewest loads uncarried, and among
    those the strongest. On a round outline a side none of its stops faces (`_unfaced`) gets one of them next time: the loads
    there are carried by two stops askew to it, which leave the part 1 mm to slide where one facing it leaves 0.3."""
    more, aims, best = {}, [], None
    loads = _loads_of(job, part, drop_g)
    for _ in range(5):
        feats, whys = _ribs_round(job, view, part, drop_g, more, beside, corners, lined, aims)
        low = {}
        for f in feats:
            for r in f["checks"]:
                low[f["edge"]] = min(low.get(f["edge"], 9e9), _met(r))
        worst = min(low.values(), default=9e9)
        cs = [c for f in feats for c in _rib_contacts(view, f)]
        cs += _screwed(view, part) + _walled(job, view, part, cs) + _pressed(job, view, part)
        loose = sum(reactions(cs, F, at, mu=FRICTION)["left"] > 0.05 for _n, F, at in loads)
        # a long side with one stop lets the part turn against it: a second where the strength is as good
        on = [f["edge"] for f in feats]
        lone = [f["edge"] for f in feats if f["ed"]["kind"] == "edge" and f["ed"]["L"] >= 8 * job.t and on.count(f["edge"]) == 1]
        bare = _unfaced(job, view, part, feats, cs)
        slack = len(lone) + len(bare)
        if best is None or loose < best[0] or (loose == best[0] and (min(worst, 1.0) > min(best[1], 1.0) + 0.02 or (
                worst > best[1] + 0.02 and slack <= best[4]) or (slack < best[4] and min(worst, 1.0) >= min(best[1], 1.0)))):
            best = (loose, worst, feats, whys, slack)
        weak = [e for e, v in low.items() if v < 1.0]
        if not weak:
            weak = [e for e in lone if e not in more]
        new = [s for s in bare if s not in aims]
        aims = [*aims, *new]
        if not weak and not new:
            break
        for e in weak:
            more[e] = more.get(e, 0) + 1
    return best


def _unfaced(job, view, part, feats, cs) -> list:
    """Where on a part's round outline a stop belongs on each side that nothing faces within 53 degrees, as `_report` reads it:
    its outermost place that way. [] for a part with straight edges: each of those has its own."""
    if not feats or any(f["ed"]["kind"] != "round" for f in feats):
        return []
    ed, out = feats[0]["ed"], []
    at = np.arange(0.0, ed["L"], 0.25)
    P = np.array([_on(ed, x)[0] for x in at])
    for name in ("-x", "+x", "-y", "+y", "-z", "+z"):
        d = _vec(name)
        if abs(d @ view.up) < 0.5 and not any(float(c["d"] @ d) > 0.6 for c in cs) and not any(g <= 0.5 for _o, g in _touching(job, part, d)):
            out.append(float(at[int(np.argmax(P @ (view.R @ d)[:2]))]))
    return out


def _pressed(job, view, part) -> list:
    """The other half's press on a part, before it is drawn: taken as one push over its middle. `_report` reads it as drawn."""
    return [{"p": np.asarray(part.com, float), "d": view.up}] if len(job.views) > 1 else []


def _beside_pushes(view, part, ed) -> list:
    """Where along a straight edge the stops of each sideways push on the part that this edge can take belong: level with it."""
    n, at = np.append(ed["n"], 0.0), np.arange(0.0, ed["L"] + 1e-9, 0.25)
    P = np.array([_on(ed, x)[0] for x in at])
    out = []
    for ld in part.loads:
        F = view.R @ np.asarray(ld["force"], float)
        if float(F @ n) > 0.7 * float(np.linalg.norm(F)) > 0:
            out.append(float(at[int(np.argmin(np.linalg.norm(P - view.local(np.asarray(ld["at"], float))[:2], axis=1)))]))
    return out


def _ribs_round(job, view, part, drop_g, more, beside=False, corners=False, lined=False, aims=()):
    ring = _outline(part.mesh, view.R, part.kind == "motor")
    edges = _edges(ring)
    edges += _corners(ring, edges, job.t) if corners else []
    feats, whys = [], []
    loads = _loads_of(job, part, drop_g)
    for ei, ed in enumerate(edges):
        if ed["kind"] == "edge":
            n = 1 if ed["L"] < 8 * job.t else 2
        else:
            n = 4
        n += more.get(ei, 0)
        S = stations(ed["L"], n, job.t) if ed["kind"] == "edge" else (np.arange(n) + 0.5) * ed["L"] / n
        if view.shell.front and part.pulls:
            # by a screw first: further along, the board bends between them
            at = np.arange(0.5 * job.t, ed["L"] - 0.5 * job.t + 1e-9, 0.25)
            P = np.array([_on(ed, x)[0] for x in at])
            by = [np.linalg.norm(P - view.local(q)[:2], axis=1) for q in part.pulls]
            S = [float(at[int(np.argmin(d))]) for d in by if d.min() < 8.0] + list(S)
        if beside and ed["kind"] == "edge":
            for x in _beside_pushes(view, part, ed):
                S = list(S)
                if all(abs(x - y) > job.t for y in S):
                    S[int(np.argmin([abs(x - y) for y in S]))] = x
        taken, mates = [], list(feats)
        for x in aims if ed["kind"] == "round" else ():
            # in the place of the nearest, and first: it goes where it has to face, the others make room
            S = [s for i, s in enumerate(S) if i != int(np.argmin([_apart(ed, x, y) for y in S]))]
            near = ed["L"] / 12                          # (30 degrees of a circle)
            one = _try_near(job, view, part, ed, x, job.t, slide=near, taken=taken, beside=mates, seated=True)[0] \
                or _try_near(job, view, part, ed, x, job.t, slide=near, taken=taken, beside=mates)[0]
            if one:
                one["edge"], one["ed"] = ei, ed
                taken.append(one["at_s"])
                feats.append(one)
        for s in S:
            # sized for an even share first; the reactions settle it below
            # A step the part rests on, along this rib's own stretch of the edge, comes before a nearer stop at its side
            # alone: with air slots along all four walls a room sensor's only seats are the corners, where its maker has them
            far = max(min(6.0, 0.25 * ed["L"]), 0.5 / len(S) * ed["L"])
            first = None
            for x, t in sorted(_in_line(job, view, part, ed), key=lambda q: abs(q[0] - s)) if lined else ():
                if first is None and abs(x - s) <= far:
                    first = _try_near(job, view, part, ed, x, job.t, slide=0.0, taken=taken, beside=mates, seated=True)[0]
                    first = first and {**(_resized(job, view, part, first, first["w"], t) or first), "at_s": first["at_s"]}
            for firm in (True, False) if view.shell.ports else (False,):
                first = first or _try_near(job, view, part, ed, s, job.t, slide=far, taken=taken, beside=mates, seated=True, firm=firm)[0]
            if first is None and view.shell.ports:
                first, _w = _try_near(job, view, part, ed, s, job.t, slide=far, taken=taken, beside=mates, firm=True)
            if first is None:
                first, why = _try_near(job, view, part, ed, s, job.t, slide=min(6.0, 0.25 * ed["L"]), taken=taken, beside=mates)
            if first is None:                            # anywhere on this half of the edge beats nowhere
                first, _w = _try_near(job, view, part, ed, s, job.t, slide=0.3 * ed["L"], taken=taken, beside=mates)
            if first is None:
                whys.append(why)
                continue
            first["edge"], first["ed"] = ei, ed
            taken.append(first["at_s"])
            feats.append(first)
    feats = _size_ribs(job, view, part, feats, loads)
    # one that cannot carry its share is better left out where the others
    # hold the part as well without it, and are stronger for it
    def margin(fs):
        return round(min((_met(r) for f in fs for r in f["checks"]), default=9.0), 3)

    def lefts(fs, more=()):
        cs = [c for f in fs for c in _rib_contacts(view, f)]
        cs += _walled(job, view, part, cs) + list(more)
        return [reactions(cs, F, at)["left"] for _n, F, at in loads], cs
    for _ in range(8):
        now = round(margin(feats), 3)
        if now >= 1.0 or len(feats) < 2:
            break
        w = min(feats, key=lambda f: margin([f]))
        rest = [f for f in feats if f is not w]
        (was, _c), (then, cs) = lefts(feats), lefts(rest)
        if any(x > max(0.05, y + 0.01) for x, y in zip(then, was)) \
                or any(not any(float(c["d"] @ q["d"]) > 0.7 for q in cs) for c in _rib_contacts(view, w)):
            break
        got = _size_ribs(job, view, part, [dict(f) for f in rest], loads)
        # (two alike, one each side, go one after the other)
        if (margin(got), -sum(margin([f]) < 1.0 for f in got)) <= (now, -sum(margin([f]) < 1.0 for f in feats)):
            break
        feats = got
    # one beside an opening stands on the bar between two slots. It goes where the others, sized for its share, hold the
    # part without it: a room sensor's cable, pulled out, broke such a bar at 0.68 of the 1.5 asked
    # Not where its share then lands on one place of another wall (a tenth more is let): the same board, pushed at its plug,
    # lost the stop across its far end and turned against one side wall with 29 N instead of 20
    # So does one of two that have grown too near each other to leave the slit between them open
    def crowd(f):
        return _crowds(job, f["p"], f["n"], [g for g in feats if g is not f], f["t"])
    for at in [(f["edge"], f["at_s"]) for f in feats if crowd(f) or view.shell.ports and not _firm(view, f)]:
        f = next((f for f in feats if (f["edge"], f["at_s"]) == at), None)
        if f is None or not crowd(f) and (not view.shell.ports or _firm(view, f)):
            continue
        rest = [dict(g) for g in feats if g is not f]
        if not rest or any(x > max(0.05, y + 0.01) for x, y in zip(lefts(rest)[0], lefts(feats)[0])) \
                or any(not any(float(c["d"] @ q["d"]) > 0.7 for q in lefts(rest)[1]) for c in _rib_contacts(view, f)):
            continue
        got = _size_ribs(job, view, part, rest, loads)
        if margin(got) >= min(1.0, margin(feats)) and (
                crowd(f) or _at_one_place(job, view, part, got, loads) <= 1.1 * _at_one_place(job, view, part, feats, loads)):
            feats = got
    # and where both are needed, one moves along until the slit is open
    for f in list(feats):
        near = next((g for g in feats if g is not f and g["edge"] == f["edge"] and _crowds(job, f["p"], f["n"], [g], f["t"])), None)
        if near is None or not any(f is x for x in feats):
            continue
        ed, rest = edges[f["edge"]], [x for x in feats if x is not f]
        off = 0.5 * (f["t"] + near["t"]) + job.min_slot - _apart(ed, f["at_s"], near["at_s"]) + 0.25
        for to in (off, -off):
            if _apart(ed, f["at_s"] + to, near["at_s"]) < _apart(ed, f["at_s"], near["at_s"]):
                continue
            g, _w = _try_near(job, view, part, ed, f["at_s"] + to, job.t, slide=0.0, seated=f["seat"], beside=rest)
            if g is None:
                continue
            g["edge"], g["ed"] = f["edge"], ed
            got = _size_ribs(job, view, part, [*(dict(x) for x in rest), g], loads)
            if margin(got) >= min(1.0, margin(feats)) and not any(x > max(0.05, y + 0.01) for x, y in zip(lefts(got)[0], lefts(feats)[0])):
                feats = got
                break
    # a stop as high as the centre of mass that is too weak standing there gives way to one at the part's own edge, if the
    # rest still keep the part from tipping over it: a dev board's pin headers put its middle 4 mm up, and fingers 8.4 mm
    # high, 3 of them free above the wall, bent at 1.13 of the 1.5 where stops 1 mm up the board carry 2.4. What it tips
    # against is the other half, pressing on it
    down = _pressed(job, view, part)
    for _ in range(3 if part.kind != "motor" else 0):
        # (or that holds by having been made wider than it is deep, and is the part's weakest: a development board's, 3.1 mm wide, held
        # 1.57 of 1.5, and the low one in its place 3.4)
        weak = [i for i, f in enumerate(feats) if not f["low"] and (margin([f]) < 1.0 or f["t"] > f["w"] and margin([f]) <= margin(feats))]
        less = {i: _rib(job, view, part, feats[i]["p"], feats[i]["n"], job.t, seat=feats[i]["seat"], low=True)[0] for i in weak}
        less = {i: {**g, "edge": feats[i]["edge"], "at_s": feats[i]["at_s"], "ed": feats[i].get("ed")} for i, g in less.items()
                if g is not None and g["seat"] == feats[i]["seat"]}
        if not less:
            break
        got = _size_ribs(job, view, part, [less.get(i) or dict(f) for i, f in enumerate(feats)], loads)
        if any(x > max(0.05, y + 0.01) for x, y in zip(lefts(got, down)[0], lefts(feats, down)[0])) or margin(got) <= margin(feats):
            break
        feats = got
    return feats, whys


def _screwed(view, part) -> list:
    """A screw through a part holds it across itself both ways: the head's
    half takes its share, through the lip, beside the ribs."""
    return [{"p": q, "d": s * view.world(np.eye(3)[k])} for q in part.pulls for k in (0, 1) for s in (1.0, -1.0)]


def _walled(job, view, part, ribs=()) -> list:
    """The product's own walls where they stop the part no later than a rib would (`_on_wall`, within the gap a rib is drawn
    at). Without them a room sensor's cable, pulled sideways, went into the ribs on its board's other two sides, 8.5 N on a
    bar between two air slots, while the board lay 0.2 mm off the wall it was pulled against.
    An edge that turns through its play leans on a length of wall and not on its end alone: there is a place every 3 walls, as wide
    as the patch each one's load goes in by. With its ends alone that sensor's corner took 26 N on 4 mm.
    ribs: the part's own contacts; no wall behind one of them (`_behind`)."""
    if part.id not in job.leans:
        on = job.leans[part.id] = []
        for name in ("-x", "+x", "-y", "+y", "-z", "+z"):
            d = _vec(name)
            if abs(d @ view.up) > 0.5 or name in part.pads or part.kind in CELLS or part.held in GLUED:
                continue
            at = _on_wall(job, part, d, min(_BOND, job.gap(part, d, float((part.hi - part.lo) @ np.abs(d)))["drawn"]), 3.0 * job.skin)
            # (a neighbour nearer than the wall is the stop there, and `_report` says what it takes)
            if at is not None and not any(g < at[1] for _o, g in _beside(job, part, d, reach=0.5)):
                on += [{"p": q, "d": d, "what": "wall", "gap": at[1], "near": 4.0 * job.skin} for q in at[0]]
    return [c for c in job.leans[part.id] if not _behind(c, ribs, 4.0 * job.skin)]


def _behind(wall, ribs, near) -> bool:
    """A place on the wall the part does not get to: between two of its own stops that way which stand nearer, or within `near` of
    one. The wall goes with the stop that stands on it: a room sensor's, pushed 0.11 mm by the one at its board's corner, had gone
    0.13 mm 2 mm along and 0.12 at 4 (wallfem.py)."""
    same = [c for c in ribs if c["what"] == "stop" and "gap" in c and c["d"] @ wall["d"] > 0.9 and c["gap"] < wall["gap"] - 0.05]
    if not same:
        return False
    X = np.array([c["p"] - wall["p"] for c in same])
    X -= np.outer(X @ wall["d"], wall["d"])
    far = np.linalg.norm(X, axis=1)
    return bool(far.min() <= near or any(a @ b < -0.9 * np.linalg.norm(a) * np.linalg.norm(b) for a in X for b in X))


def _resized(job, view, part, f, w, t):
    """Rib f at another depth and thickness, or None: one the part rests on
    is not traded for a stop at its side alone."""
    if min(w, t) > THICK and min(w, t) > min(f["w"], f["t"]) and job.process != "moulding":
        return None
    got, _why = _rib(job, view, part, f["p"], f["n"], float(w), seat=f["seat"], t=t, low=f["low"])
    return None if got is not None and f["seat"] and not got["seat"] else got


def _broadest(job, f) -> float:
    """mm a stop may run along its edge: all of it, where it stays thin the other way (`THICK`)."""
    if job.process == "moulding":
        return 3 * job.t
    ed = f.get("ed")
    return max(THICK, ed["L"] if ed and ed["kind"] == "edge" and f["w"] <= THICK else 0.0)


def _wider(job, view, part, f, t, mates=()):
    """Rib f made `t` wide, or None: where it stands, or, with something in the way on one side (a pin row, a socket), grown to
    the other alone, along its edge and clear of the others on it."""
    g, ed, rest = _resized(job, view, part, f, f["w"], t), f.get("ed"), [q for q in mates if q is not f]
    if g is not None and _crowds(job, f["p"], f["n"], rest, t) and not _crowds(job, f["p"], f["n"], rest, f["t"]):
        g = None                                       # (a slit too narrow to make, beside the next one)
    if g is not None or ed is None or job.process != "moulding" and min(f["w"], t) > THICK:
        return g
    for d in (0.5 * (t - f["t"]), t - f["t"]):
        for sg in (1.0, -1.0):
            x = f["at_s"] + sg * d
            if (ed["kind"] == "edge" and not 0.5 * t <= x <= ed["L"] - 0.5 * t) or _crowds(job, *_on(ed, x), rest, t) or any(
                    q["edge"] == f["edge"] and _apart(ed, q["at_s"], x) < 0.5 * (t + q["t"]) + 1.5 * job.t for q in rest):
                continue
            g, _why = _rib(job, view, part, *_on(ed, x), float(f["w"]), seat=f["seat"], t=t, low=f["low"])
            if g is not None and g["seat"] == f["seat"]:
                return {**g, "at_s": x}
    return None


def _size_ribs(job, view, part, feats, loads):
    # size each for what it carries; a rib that cannot be deep enough where
    # it stands keeps the depth that fits and its check says so
    for _ in range(3):
        cs = [(i, c) for i, f in enumerate(feats) for c in _rib_contacts(view, f)]
        more = _screwed(view, part) + _walled(job, view, part, [c for _i, c in cs])
        peak = {i: {"seat": 0.0, "stop": 0.0} for i in range(len(feats))}
        for _nm, F, at in loads:
            r = reactions([c for _, c in cs] + more, F, at, mu=FRICTION)
            for (i, c), x in zip(cs, r["f"]):
                peak[i][c["what"]] = max(peak[i][c["what"]], float(x))
        moved = False
        for i, f in enumerate(feats):
            need = min(_depth_for(job, view, f, peak[i]["stop"]), 16.0)
            f["peak"] = peak[i]
            if need > f["w"] + 0.05:
                for w in np.linspace(need, f["w"], 6)[:-1]:
                    g = _resized(job, view, part, f, w, f["t"])
                    if g is not None:
                        g.update(edge=f["edge"], at_s=f["at_s"], ed=f.get("ed"), peak=peak[i])
                        feats[i], moved = g, True
                        break
        if not moved:
            break
    for i, f in enumerate(feats):
        f["checks"] = _rib_checks(job, view, f, f["peak"]["seat"], f["peak"]["stop"])
        # out to the side wall where the slot left behind would be too narrow
        # to clear, or where the rib cannot carry its load standing free
        wall = _to_wall(view, f)
        if wall is not None and wall > f["w"] and (
                wall - f["w"] < job.min_slot or not all(r["pass"] for r in f["checks"])):
            g = _resized(job, view, part, f, wall, f["t"])
            if g is not None:
                g.update(edge=f["edge"], at_s=f["at_s"], ed=f.get("ed"), peak=f["peak"])
                g["checks"] = _rib_checks(job, view, g, g["peak"]["seat"], g["peak"]["stop"])
                if min(r["sf"] for r in g["checks"] or [{"sf": 9}]) >= min(r["sf"] for r in f["checks"] or [{"sf": 9}]) \
                        or all(r["pass"] for r in g["checks"]):
                    feats[i] = f = g
        for _ in range(24):
            if all(r["pass"] for r in f["checks"]):
                break
            g = None
            thin = any(r["id"] in ("tipping", "column", "bearing", "stop-bearing", "stop-foot", "ledge-bending", "ledge-shear") and not r["pass"] for r in f["checks"])
            # (deeper first where it bends: widened first, a button's stop slid to where no depth was left)
            if not thin or any(r["id"] in ("stop-bending", "foot-bending") and not r["pass"] for r in f["checks"]):
                g = _resized(job, view, part, f, 1.12 * f["w"], f["t"])
            if g is None and f["t"] < _broadest(job, f):
                g = _wider(job, view, part, f, min(1.15 * f["t"], _broadest(job, f)), feats)
            if g is None:
                break
            g.update(edge=f["edge"], at_s=g.get("at_s", f["at_s"]), ed=f.get("ed"), peak=f["peak"])
            g["checks"] = _rib_checks(job, view, g, g["peak"]["seat"], g["peak"]["stop"])
            feats[i] = f = g
    return _yielded(job, view, part, feats, loads)


def _yielded(job, view, part, feats, loads, grown=0):
    """The ribs' shares again where one is crushed at its tip and the rest
    stand: a plastic edge that yields in bearing passes what it cannot carry
    to its neighbours, so any sharing that balances the load within every
    rib's strength will do (the lower bound theorem; bending and buckling
    failures do not share, and are left as they are)."""
    def margins(fs):
        return [min((_met(r) for r in f["checks"]), default=9.0) for f in fs]
    now = margins(feats)
    crushed = [any(not r["pass"] for r in f["checks"]) and all(r["pass"] or r["id"] in ("bearing", "stop-bearing") for r in f["checks"])
               for f in feats]
    if not any(crushed) or sum(m < 1.0 for m in now) != sum(crushed):      # (or one that fails another way sets the margin)
        return feats
    cs = [(i, c) for i, f in enumerate(feats) for c in _rib_contacts(view, f)]
    more = _screwed(view, part) + _walled(job, view, part, [c for _i, c in cs])
    shy, best, last = np.ones(len(feats)), feats, now
    for _ in range(30):
        shy = np.clip(shy / np.sqrt(np.clip(last, 0.2, 5.0)), 0.05, 20.0)
        peak = [{"seat": 0.0, "stop": 0.0} for _f in feats]
        for _nm, F, at in loads:
            r = reactions([c for _, c in cs] + more, F, at, mu=FRICTION, shy=[shy[i] for i, _c in cs] + [1.0] * len(more))
            for (i, c), x in zip(cs, r["f"]):
                peak[i][c["what"]] = max(peak[i][c["what"]], float(x))
        got = [{**f, "peak": q, "checks": _rib_checks(job, view, f, q["seat"], q["stop"])} for f, q in zip(feats, peak)]
        last = margins(got)
        if min(last) > min(margins(best)):
            best = got
        if min(last) >= 1.0:
            return best
    if grown >= 6:
        return best
    # even, and still short: thicker where there is room for it, and shared again
    wide = []
    for f, m in zip(best, margins(best)):
        g = _wider(job, view, part, f, min(1.15 * f["t"], _broadest(job, f)), best) if m < 1.0 and f["t"] < _broadest(job, f) else None
        wide.append(f if g is None else {**g, "edge": f["edge"], "at_s": g.get("at_s", f["at_s"]), "ed": f.get("ed"), "peak": f["peak"],
                                         "checks": _rib_checks(job, view, g, f["peak"]["seat"], f["peak"]["stop"])})
    if all(g is f for g, f in zip(wide, best)):
        return best
    got = _yielded(job, view, part, wide, loads, grown + 1)
    return got if min(margins(got)) > min(margins(best)) else best


# ---------------------------------------------------------------------------
# from the other half: press ribs


def _off(part, solid, d: float) -> bool:
    """Whether a drawn feature stands `d` mm off the part and all that rides on it, measured between the solids."""
    from .shapes import manifold_from_trimesh
    if part.solids is None:
        part.solids = [manifold_from_trimesh(m) for m in (part.mesh, *part.riders)]
    return solid is None or all(m.min_gap(solid, 1.1 * d) > d - 0.005 for m in part.solids if not m.is_empty())


def _to_lip(job, view, part, f) -> None:
    """A rib or post that stands nearer its own half's lip than a slot can be made runs into it: over the heights it shares
    with the lip, nothing else grows. (A pendant's post left 0.16 mm by 1 mm deep, which holds its powder.)"""
    import shapely.geometry as sg
    if view.shell.lip is None:
        return
    d = f["solid"].min_gap(view.shell.lip, job.min_slot)
    poly = np.asarray(f["poly"], float)
    lo, hi = poly.min(0), poly.max(0)
    # (one that already runs through the lip has met it)
    if d >= job.min_slot - 1e-6:
        return
    reach = np.array([[lo[0], lo[1]], [hi[0] + job.min_slot, lo[1]], [hi[0] + job.min_slot, hi[1]], [lo[0], hi[1]]])
    met = _prism(view, f["p"], f["n"], reach, f["width"])
    met = met ^ view.shell.lip if met is not None else None
    if met is None or met.is_empty():
        return
    z = view.local(np.asarray(met.to_mesh().vert_properties)[:, :3])[:, 2]
    own = sg.Polygon(poly).buffer(0).intersection(sg.box(lo[0] - 1, z.min(), hi[0] + 1, z.max()))
    if own.is_empty:
        return
    r0, _z0, r1, z1 = own.bounds
    fill = np.array([[max(r0, r1 - job.t), z.min()], [r1 + job.min_slot, z.min()], [r1 + job.min_slot, z1], [max(r0, r1 - job.t), z1]])
    more = _prism(view, f["p"], f["n"], fill, f["width"])
    if more is None or not _off(part, more, CLEAR):
        return
    f["solid"], f["toLip"] = f["solid"] + more, round(float(d), 3)


def _joined(job, feats) -> None:
    """Two holders of one half, or one and the half's lip, that stand nearer each other than a slot can be made become one: what
    lies between them, seen along the way the half opens, is filled from the wall up to the height they share, clear of every
    part and its way in and of the other half's holders. Where a part is in the way they stay two. (Round a pendant's board,
    posts and magnets' cups each drawn alone stood 0 to 0.4 mm apart, slots nobody can clean.)"""
    import manifold3d as m3d
    import shapely.geometry as sg
    from shapely.ops import unary_union

    def plan(m, lo, hi):
        """The outline of what stands between two heights, in the half's own plane."""
        m = m.trim_by_plane((0.0, 0.0, 1.0), lo).trim_by_plane((0.0, 0.0, -1.0), -hi)
        return unary_union([sg.Polygon(r).buffer(0) for r in m.project().simplify(0.005).to_polygons()
                            if len(r) > 2]) if not m.is_empty() else sg.Polygon()

    def shut(q):
        return q.buffer(0.5 * reach).buffer(-0.5 * reach)
    # (a gap wider than the walls beside it clears, whatever its width: interiorstandard.slots)
    reach = min(job.min_slot, job.t)
    still = [f for f in feats if f.get("solid") is not None and f["kind"] not in ("clip", "latch")]
    for sid, view in job.views.items():
        mine = [f for f in still if f["shell"] == sid]
        theirs = [f["solid"] for f in feats if f.get("solid") is not None and f["shell"] != sid]
        turn = np.hstack([view.R, np.zeros((3, 1))])
        lip = []
        # (as delivered, and broken where a holder of the other half comes down through it: what ran on to an end of it that was
        # squared off later stood as a hooked stub at a desk hub's post, 0.5 mm short of the lip)
        if view.shell.lip is not None:
            left = view.shell.lip if view.shell.lip_ends is None else view.shell.lip_ends
            for q in {_half(f["shell"]) for f in still} - {_half(sid)}:
                for _, room in clear_boxes({"features": still, "job": job}, q, reach):
                    left = left - room
            lip = [{"solid": q} for q in left.decompose() if q.volume() > job.t ** 3]           # (a crumb beside a break goes)
        for f, g in [*combinations(mine, 2), *((f, q) for f in mine for q in lip)]:
            gap = f["solid"].min_gap(g["solid"], reach)
            # (two that meet somewhere may still leave a slot beside where they do: a pendant's post and its lip, 0.16 by 1 mm)
            if gap > reach - 1e-3:
                continue
            a, b = f["solid"].transform(turn), g["solid"].transform(turn)
            lo, hi = max(a.bounding_box()[2], b.bounding_box()[2]), min(a.bounding_box()[5], b.bounding_box()[5])
            # (more than the round such a closing leaves in a corner of 60 degrees, which is no slot)
            least, fill = 0.68 * (0.5 * reach) ** 2 if gap <= 1e-3 else 0.0, m3d.Manifold()
            # height by height, between the levels where either changes: an arm may cross to the lip over an open slot
            zs = [z for m in (a, b) for z in np.asarray(m.to_mesh().vert_properties)[:, 2] if lo < z < hi]
            zs = np.unique(np.round([lo, *zs, hi], 1)).clip(lo, hi)
            for z0, z1 in zip(zs[:-1], zs[1:]):
                if z1 - z0 < 0.05:
                    continue
                pa, pb = plan(a, z0 + 0.01, z1 - 0.01), plan(b, z0 + 0.01, z1 - 0.01)
                near = pa.buffer(2 * reach).intersection(pb.buffer(2 * reach))
                pa, pb = pa.intersection(near), pb.intersection(near)
                both = shut(pa.union(pb))
                add = both.difference(unary_union([shut(pa), shut(pb)])).buffer(-0.02).buffer(0.05).intersection(both)
                add = [q for q in getattr(add, "geoms", [add]) if q.geom_type == "Polygon" and q.area > least and max(q.distance(pa), q.distance(pb)) < 1e-3]
                if add:
                    flat = m3d.CrossSection([np.asarray(c.coords)[:-1] for q in add for c in (q.exterior, *q.interiors)], m3d.FillRule.EvenOdd)
                    foot = view.s0 if gap > 1e-3 else z0       # (two that meet already stand on each other below)
                    fill = fill + m3d.Manifold.extrude(flat, z1 - foot).translate((0.0, 0.0, foot))
            if fill.is_empty():
                continue
            fill = fill.transform(np.hstack([view.R.T, np.zeros((3, 1))])) ^ job.solid_ext
            off = min([CLEAR] + [q["gap"]["drawn"] for q in (f, g) if q.get("gap")])
            if not all(_off(q, fill - f["solid"] - g["solid"], off) for q in job.parts.values()) or any(
                    q.min_gap(fill, CLEAR) < CLEAR - 0.005 for q in theirs):
                continue
            P = view.local(np.asarray(fill.refine_to_length(0.3).to_mesh().vert_properties)[:, :3])
            inside = view.read(job.space.ext, P) < -job.skin + 0.05
            if any((view.read(view.way(q), P)[inside] < 0.0).any() for q in job.parts):
                continue
            f["solid"], f["joins"] = f["solid"] + fill, round(float(gap), 3)


def _press(job, view, part, p, n, w, t=None, short=0.0):
    """A rib of the other half that comes down onto the part's edge at an
    outline point; `w` its depth inward. Its height is the gap short of the
    part, as built."""
    t = t or job.t
    g = job.gap(part, view.up, float(np.ptp(view.local(np.vstack([part.lo, part.hi]))[:, 2])), halves=2, sides=1)
    # (its own half's post is what it lies on, as a rib's ledge is)
    room = 0.0 if part.id in view.shell.home else g["drawn"] + short
    if part.kind == "battery":
        # through its thickness, which is the way it swells
        ext_ = np.ptp(view.local(np.vstack([part.lo, part.hi])), axis=0)
        if int(np.argmin(ext_)) == 2:
            room += part.growth if part.growth is not None else SWELL * float(ext_[2])
    r = np.arange(-w, -0.05, 0.3)
    H, _ = _heights(part.mesh, view, p + r[:, None] * n)       # this shell's `below` is the part's top
    if not np.isfinite(H).all():
        return None, "no edge here"
    level = part.levels.get(view.shell.id)
    if level is None:
        level = part.levels[view.shell.id] = _edge_level(part, view)
    if level is not None and np.ptp(H) < 0.2 and abs(float(np.median(H)) - level) > 0.15:
        return None, "a component stands there"
    if level is not None and np.ptp(H) >= 0.2 and part.kind == "board":
        return None, "a component stands there"
    hi = H - room
    xy = p + r[:, None] * n
    f, solid = view.floor(xy, hi)
    tan = np.array([-n[1], n[0]])
    for dt in (-0.45, 0.45):
        f2, s2 = view.floor(xy + dt * t * tan, hi)
        f, solid = np.minimum(f, f2), solid & s2
    if not solid.all():
        return None, "no wall behind it"
    lo = f - 0.6 * job.skin
    pts = _poly_points(view, p, n, r, f, hi, t)
    if not len(pts):
        return None, "the wall is closer than the gap"
    inside = view.read(job.space.ext, pts) < -job.skin + 0.05
    if (view.read(view.others(part.id), pts)[inside] < CLEAR).any():
        return None, "another part or its way in"
    # riders of the part itself (a connector on the board)
    if (view.read(view.way(part.id), pts)[inside] < min(room, CLEAR) - 0.6 * job.space.h).any():
        return None, "something on the part"
    W = view.world(pts)
    for sid, q in job.fixed_pts.items():
        if sid != view.shell.id and not _clear_of(W, q, 0.6):
            return None, "a rib of the other half"
    if not _clear_of(W, job.moving, 0.5):
        return None, "a clip's room"
    gone = view.shell.loses(W[inside])
    if gone.any():
        # a part that stands in a pocket of the exterior (a watch's board under
        # its display) is pressed from the pocket's floor: a little further off,
        # never by more than the gap again
        over = float(np.max(view.shell.keep(W[inside][gone]))) + 0.05
        if short == 0.0 and over <= g["drawn"] and part.id not in view.shell.home:
            return _press(job, view, part, p, n, w, t, short=over)
        return None, "past the seam, against the other half's wall"
    poly = np.vstack([np.column_stack([r, hi]), np.column_stack([r, lo])[::-1]])
    # (from the lowest foot: a band of thicker wall under the seam can stand under its outer edge alone)
    tie = _side_tie(job, view, part, p, n, t, float(f.min()), float(hi[-1]), room)
    if tie:
        over = (f > tie["from"] + 0.3) & (np.arange(len(r)) > int(np.argmin(f)))
        if over.any():
            # down past that band beside the wall: no slot is left between
            more = _poly_points(view, p, n, r[over], np.full(over.sum(), tie["from"]), f[over], t)
            if (view.read(view.others(part.id), more) < CLEAR).any() or view.shell.loses(view.world(more)).any():
                tie = _side_tie(job, view, part, p, n, t, float(f[-1]), float(hi[-1]), room)
            else:
                lo, W = np.where(over, np.minimum(lo, tie["from"]), lo), np.vstack([W, view.world(more)])
    if tie:
        # out to the side wall over the heights that have one
        down, q = float(hi[-1]) - tie["to"], [r[-1], tie["to"]]
        if down > 0.05 and down < tie["wall"] - r[-1] - t:
            # (held lower than its top, under a snap's strap: a gusset at 45 degrees and not a notch, where that is clear and leaves
            # the gap beside the wall as wide as they are thick: one that ran up to the wall met it in a groove that kept its powder)
            x = np.linspace(0.05, 1.0, 8) * down
            more = np.vstack([np.column_stack([p + (r[-1] + x)[:, None] * n + k * t * tan, hi[-1] - x]) for k in (-0.5, 0.0, 0.5)])
            bare = [view.read(view.others(part.id), more) > CLEAR, view.read(view.way(part.id), more) > min(room, CLEAR) - 0.6 * job.space.h,
                    ~view.shell.loses(view.world(more))]
            if np.all(bare) and all(k == view.shell.id or _clear_of(view.world(more), o, 0.6) for k, o in job.fixed_pts.items()):
                q = [r[-1] + down, tie["to"]]
                W = np.vstack([W, view.world(more)])
        poly = np.vstack([np.column_stack([r, hi]), [q, [tie["out"], tie["to"]], [tie["out"], tie["from"]],
                          [r[-1], tie["from"]]], np.column_stack([r, lo])[::-1]])
        W = np.vstack([W, tie.pop("pts")])
    # the grid reads what stands up from the part to about its own cell: a post stood 0.1 mm beside a Raspberry Pi's display socket
    beside = job.gap(part, view.world([n[0], n[1], 0.0]), float(np.ptp(np.vstack([part.lo, part.hi]) @ view.world([n[0], n[1], 0.0]))),
                     halves=2)["drawn"]
    # (one that the part lies on is measured the same gap lower down)
    if not _off(part, _prism(view, p, n, poly - [0.0, 0.0 if room else beside], t), min(beside, room or beside)):
        return None, "something on the part"
    return {"kind": "press", "tie": tie, "part": part.id, "shell": view.shell.id, "p": p, "n": n, "w": w, "t": t, "width": t,
            "gap": {**g, "drawn": round(room, 3), "swell": round(room - short - g["drawn"], 3)}, "poly": poly, "pts": W,
            "H": float(np.mean(hi - f)), "s": float(np.mean(H))}, None


def _side_tie(job, view, part, p, n, t, floor, top, room, reach=6.0) -> dict | None:
    """Where a press rib can run out past the part's edge into this half's
    side wall: the longest run of heights with wall within `reach` and
    nothing before it, {"from", "to", "out" (just into the wall), "wall",
    "pts"}, or None. A plate held along one side buckles at many times what
    the same plate takes standing free."""
    S = np.append(np.arange(floor + 0.15, top - 0.05, 0.3), top)       # (up to the top of the press itself: one plane, no notch)
    rs = np.arange(0.0, reach + 1e-9, 0.2)
    if len(S) < 4:
        return None
    tan = np.array([-n[1], n[0]])
    A, B = np.meshgrid(S, rs, indexing="ij")
    hit, bad = np.zeros(A.shape, bool), np.zeros(A.shape, bool)
    for k, dt in enumerate((-0.5, 0.0, 0.5)):
        q = np.column_stack([p + B.ravel()[:, None] * n + dt * t * tan, A.ravel()])
        wall = view.read(view.solid, q) < 0.0
        hit = (hit & wall.reshape(A.shape)) if k else wall.reshape(A.shape)
        no = view.read(view.others(part.id), q) < CLEAR
        no |= view.read(view.way(part.id), q) < min(room, CLEAR) - 0.6 * job.space.h
        W = view.world(q)
        no |= view.shell.loses(W)
        for sid, o in job.fixed_pts.items():
            if sid != view.shell.id and len(o):
                no |= _near(W, o, 0.6)
        if len(job.moving):
            no |= _near(W, job.moving, 0.5)
        bad |= no.reshape(A.shape)
    first = np.where(hit.any(axis=1), np.argmax(hit, axis=1), len(rs))
    ok = np.array([i < len(rs) and not bad[j, :i + 1].any() for j, i in enumerate(first)])
    best, start = (0, 0), None
    for j, good in enumerate(np.append(ok, False)):
        if good and start is None:
            start = j
        elif not good and start is not None:
            best, start = max(best, (j - start, start)), None
    if best[0] < 4:
        return None
    a, b = best[1], best[1] + best[0] - 1
    far = float(rs[first[a:b + 1]].max())
    R, Z = np.meshgrid(np.arange(0.0, far + 0.1, 0.45), S[a:b + 1])
    pts = np.vstack([np.column_stack([p + R.ravel()[:, None] * n + d * t * tan, Z.ravel()]) for d in (-0.5, 0.5)])
    return {"from": float(S[a]), "to": float(S[b]), "wall": far, "out": far + 0.6 * job.skin, "pts": view.world(pts)}


def _edge_level(part, view):
    """The bare height of a board's own face along its edge, as this shell
    sees it: of the plate that is there nearly all over it (a dev board's long edges are header strips on top, and the height
    most of its edge shared was theirs, 8 mm over the board), else the height most of the edge band shares."""
    lo, hi = np.min(view.local(np.vstack([part.lo, part.hi])), axis=0), np.max(view.local(np.vstack([part.lo, part.hi])), axis=0)
    if part.kind == "board":
        G = np.stack(np.meshgrid(np.arange(lo[0] + 0.25, hi[0], 0.5), np.arange(lo[1] + 0.25, hi[1], 0.5), indexing="ij"), -1).reshape(-1, 2)
        a, b = _heights(part.mesh, view, G)
        on = np.isfinite(a) & np.isfinite(b)
        z = np.arange(lo[2] + 0.025, hi[2], 0.05)
        n = ((a[on, None] < z) & (z < b[on, None])).sum(axis=0) if on.any() else np.zeros(0)
        full = z[n >= 0.9 * n.max()] if len(n) and n.max() > 0.75 * on.sum() else z[:0]
        if len(full) and np.ptp(full) < len(full) * 0.05 + 1e-6:
            return float(full[0]) - 0.025
    P = []
    for ed in _edges(_outline(part.mesh, view.R, part.kind == "motor")):
        for s in np.arange(0.5, ed["L"], 1.0):
            p, n = _on(ed, s)
            P += [p - 0.6 * n, p - 1.4 * n]
    H, _ = _heights(part.mesh, view, np.asarray(P))
    H = np.round(H[np.isfinite(H)] / 0.1) * 0.1
    if not len(H):
        return None
    v, c = np.unique(H, return_counts=True)
    return float(v[np.argmax(c)])


def _under(job, part, feats, shells, drop, add, contacts) -> bool:
    """Posts inside a part's outline, where the stops round its edge leave it free to tip: a dev board's far edge is its radio's
    overhang and its long edges are header strips, so one half reached it at one end only and the other half at the other. Each
    goes on the bare face, where it leaves the least unbalanced and then where the hardest pushed stop is pushed least."""
    loads, got = _loads_of(job, part, drop), False
    for sh in shells:
        view = job.views[sh.id]
        if sh.front:
            continue
        into = [(F, at) for _n, F, at in loads if F @ -view.up > 0.7 * np.linalg.norm(F)]
        if not into:
            continue

        def left(cs):
            rs = [reactions(cs, F, at) for F, at in into]
            return round(max(r["left"] for r in rs), 2), max(float(r["f"].max(initial=0.0)) for r in rs)
        for _ in range(3):
            now = left(contacts)[0]
            if now <= 0.05:
                break
            level = part.levels.get(sh.id) if sh.id in part.levels else part.levels.setdefault(sh.id, _edge_level(part, view))
            q = view.local(np.vstack([part.lo, part.hi]))
            lo, hi = q.min(axis=0), q.max(axis=0)
            G = np.stack(np.meshgrid(np.arange(lo[0] + 0.5, hi[0], 1.0), np.arange(lo[1] + 0.5, hi[1], 1.0), indexing="ij"), -1).reshape(-1, 2)
            H = _heights(part.mesh, view, G)[0]
            G = G[np.isfinite(H) & (np.abs(H - level) < 0.15 if level is not None else True)]
            z = level if level is not None else lo[2]
            row = sorted((*left(contacts + [{"p": view.world(np.append(g, z)), "d": -view.up}]), i) for i, g in enumerate(G))
            edges = [e for e in _edges(_outline(part.mesh, view.R, False)) if e["kind"] == "edge"]
            made, weak = None, []
            for l_, f_, i in row:
                if l_ > now - 0.05:
                    break                              # no place on this face helps
                if any(np.linalg.norm(G[i] - q) < 1.6 for q in weak):
                    continue
                # its back to the nearest edge, where a wall to tie it to would be
                n = min(edges, key=lambda e: float((e["p"] - G[i]) @ e["n"]))["n"] if edges else np.array([1.0, 0.0])
                f, _why = _press(job, view, part, G[i] + 0.5 * BEAR * n, n, BEAR)
                if f is None:
                    continue
                f = _grow_press(job, view, part, {**f, "at_s": 0.0}, f_)
                if not all(c["pass"] for c in _press_checks(job, view, f, f_)):
                    continue
                # and one that a sideways push would not break off there: beside a light's hole a dev board's had no room for arms
                was = job.fixed_pts.get(sh.id)
                job.fixed_pts[sh.id] = np.vstack([np.zeros((0, 3)) if was is None else was, f["pts"]])
                side = _brace(job, view, part, {**f, "solid": _prism(view, f["p"], f["n"], f["poly"], f["width"])},
                              [g["pts"] for g in feats if g["shell"] == sh.id and g["kind"] not in ("clip", "latch")])
                job.fixed_pts[sh.id] = np.zeros((0, 3)) if was is None else was
                if side is None or side["pass"]:
                    made = f
                    break
                weak.append(G[i])
            if made is None:
                break
            add(view, [made], _press_contact)
            contacts = contacts + feats[-1]["contacts"]
            got = True
    return got


def _press_contact(view, f):
    q = np.append(f["p"] - 0.5 * f["w"] * f["n"], f["s"])
    return {"p": view.world(q), "d": -view.up, "what": "press", "half": (0.5 * f["w"], 0.5 * f["t"], 0.6)}


def _press_ribs(job, view, part, home_view, home, drop_g):
    """Press ribs over the home ribs' stations, two on each of the two edges
    furthest apart, else wherever the part's edge is bare."""
    edges = _edges(_outline(part.mesh, view.R, part.kind == "motor"))
    loads = [(n, F, a) for n, F, a in _loads_of(job, part, drop_g) if F @ -view.up > 1e-6]
    total = max([float(F @ -view.up) for _, F, _ in loads] or [0.0])
    want = []
    for f in home:
        q = view.local(home_view.world(np.append(f["p"], 0.0)))[:2]
        want.append(q)
    out, whys = [], []
    # the longest two opposite edges first: the squeeze is widest apart there
    order = sorted(range(len(edges)), key=lambda i: -edges[i]["L"])
    per = 2 if edges[0]["kind"] == "edge" else 4
    N = max(total, 0.0) / (2 * per if edges[0]["kind"] == "edge" else per)
    a = job.allow(view.up)
    w = max(BEAR, N / (job.t * a))
    for i in order:
        ed = edges[i]
        if len(out) >= 4 or (len(out) >= 2 and ed["L"] < 8 * job.t):
            break
        S = stations(ed["L"], per if ed["L"] >= 8 * job.t else 1, job.t) if ed["kind"] == "edge" else \
            (np.arange(per) + 0.5) * ed["L"] / per
        near = []
        for s in S:
            p, _n = _on(ed, s)
            c = [q for q in want if np.linalg.norm(q - p) < 8.0]
            if c and ed["kind"] == "edge":
                q = min(c, key=lambda q: np.linalg.norm(q - p))
                s = float((q - ed["p"]) @ ed["t"])
            near.append(s)
        taken = []
        for s in near:
            # where it can also be made strong enough, for twice an even share
            # (the parts' weight is never quite in the middle)
            best = None
            # over its own share of the edge: the bare wall may be only in the corners
            reach = max(9.0, 0.5 * ed["L"] / len(S)) if ed["kind"] == "edge" else 9.0
            to = 1.0 if s <= 0.5 * ed["L"] else -1.0          # (toward the middle first, so the two on an edge stay a pair)
            for off in [0.0] + [q * k for k in np.arange(3.0, reach + 0.1, 3.0) for q in (to, -to)]:
                got, why = _try_near(job, view, part, ed, s + off, w, slide=min(10.0, 0.4 * ed["L"]) if not off else 1.0,
                                     make=_press, taken=taken)
                if got is None:
                    continue
                g2 = _grow_press(job, view, part, got, 2 * N)
                m = min(r["sf"] for r in _press_checks(job, view, g2, 2 * N))
                # and take a knock at its tip: a room sensor's 27 mm post stood where no arm had room, and broke at 0.5 N
                up = _stands(job, view, part, g2)
                # where the other half's stop comes down beside the part, the wall can hold the press only below it, which
                # leaves a notch in its end: beside that stop it runs to the wall under one flat top
                flush = bool(g2.get("tie")) and g2["tie"]["to"] > g2["s"] - g2["gap"]["drawn"] - 0.05
                rank = (up, m >= job.sf, m >= job.sf and flush)
                if best is None or rank > best[0] or (rank == best[0] and not rank[1] and m > best[1] * 1.05):
                    best = (rank, m, got)
                if up and rank[1] and (flush or not g2.get("tie") or abs(off) >= 9.0):
                    break
            got = best[2] if best else None
            if got is None:
                whys.append(why)
                continue
            if any(np.linalg.norm(got["p"] - f["p"]) < job.t for f in out):
                continue                       # the same one, found from the edge before (a motor's shared corner)
            # a tall slender plate carries the squeeze by its thickness
            # first (its cube), then its depth
            got = _grow_press(job, view, part, got, N)
            taken.append(got["at_s"])
            got["edge"] = i
            out.append(got)
    return out, whys


def _stands(job, view, part, f) -> bool:
    """Whether `_brace` can make a post drawn here take its sideways push; nothing is kept of the try."""
    was, job.fixed_pts = job.fixed_pts, {view.shell.id: np.zeros((0, 3)), **job.fixed_pts}
    row = _brace(job, view, part, {**f, "solid": _prism(view, f["p"], f["n"], f["poly"], f["width"])})
    job.fixed_pts = was
    return row is None or row["pass"]


def _grow_press(job, view, part, got, N):
    for _ in range(16):
        if all(r["pass"] for r in _press_checks(job, view, got, N)):
            break
        g2 = None
        if got["t"] < 2.5 * job.t:
            g2, _ = _press(job, view, part, got["p"], got["n"], got["w"], t=1.12 * got["t"])
        if g2 is None:
            g2, _ = _press(job, view, part, got["p"], got["n"], 1.12 * got["w"], t=got["t"])
        if g2 is None:
            break
        got = {**g2, "at_s": got["at_s"]}
    return got


def _press_checks(job, view, f, N):
    from .joints import _row
    t, w = f["t"], f["w"]
    A = t * w
    I = w * t ** 3 / 12
    bears = _row("bearing", N / A, job.st["inPlane"], basis="on the part's edge", target=job.sf)
    if f.get("tie"):
        # the least of: the plate between the wall and its free side (simply held at the wall, k = 0.425,
        # Timoshenko and Gere 9.2), its end past the wall as a free strip, and its foot below the wall, pinned
        q, E, nu = f["tie"], float(job.mat.E), float(getattr(job.mat, "nu", 0.35))
        top = f["s"] - f["gap"]["drawn"] - q["to"]
        foot = q["from"] - (f["s"] - f["gap"]["drawn"] - f["H"])
        strip = math.pi ** 2 * E * t ** 2 / 12
        cr = min(0.425 * strip / (1 - nu ** 2) / (w + q["wall"]) ** 2, strip / (4 * max(top, 0.3) ** 2),
                 strip / max(foot, 0.3) ** 2)
        if cr > math.pi ** 2 * E * I / (4 * max(f["H"], 0.5) ** 2) / A:
            return [bears, _row("column", N / A, cr, basis="plate held along the side wall", target=job.sf)]
    return [bears,
            _row("column", N / A, math.pi ** 2 * float(job.mat.E) * I / (4 * max(f["H"], 0.5) ** 2) / A,
                 basis="Euler, free tip", target=job.sf)]


# ---------------------------------------------------------------------------
# a sideways push on what stands free


def _side_section(f):
    """A rib or press as a post: (inner, outer, foot, tip) of what stands free in its own (outward, up) plane, or None
    where a side wall or a ledge holds it to its tip."""
    if f["kind"] == "press":
        tip = f["s"] - f["gap"]["drawn"]
        foot = max(tip - f["H"], f["tie"]["to"]) if f.get("tie") else tip - f["H"]
        out = (-f["w"], 0.0, foot, tip)
    elif f["kind"] == "rib" and not f.get("ledge"):
        out = (f["gap"]["drawn"], f["gap"]["drawn"] + f["w"], f["stop"] - f["H"], f["stop"])
    else:
        return None
    return out if out[3] - out[2] > 0.3 else None


def _cross(f, a, b) -> float:
    """Where across a post the plate of its side arms stands: in its middle, or, thicker than a rib is deep, no nearer the
    part than the rib's own stop face."""
    return max(0.5 * (a + b), a + 0.5 * f["t"]) if f["kind"] == "rib" else 0.5 * (a + b)


def _side_use(job, view, f, arms) -> float:
    """The worst stress over strength of a post with `arms` ({way: length}, plates `f["t"]` thick up to a 45 degree slope
    from its tip) under SIDE_PUSH at the tip, over every way it can come from and every height: a cantilever. Where its
    outward arm runs into the side wall (`_wall_behind`), the wall is the plate across it, as wide each side as 45
    degrees from where they meet."""
    a, b, foot, tip = _side_section(f)
    t, c0, strong = f["t"], _cross(f, a, b), job.allow(view.up) * job.sf
    worst = 0.0
    for d in np.linspace(0.25, 1.0, 7) * (tip - foot):
        L = {k: min(v, d) if v else 0.0 for k, v in arms.items()}
        # x outward, y across: the post's own plate, and a plate across it with its arms
        x0, x1 = a - L.get("in", 0.0), b + L.get("out", 0.0)
        R = [(x0, x1, -0.5 * t, 0.5 * t)]
        for k, sg in (("left", -1.0), ("right", 1.0)):
            if L.get(k):
                y = sorted((sg * 0.5 * t, sg * (0.5 * t + L[k])))
                R.append((c0 - 0.5 * t, c0 + 0.5 * t, y[0], y[1]))
        met = f.get("wall")
        if met and arms.get("out", 0.0) >= met["gap"] - 1e-9 and d > met["gap"]:
            w0 = b + met["gap"]
            R.append((w0, w0 + job.skin, -0.5 * t - min(met["left"], d - met["gap"]), 0.5 * t + min(met["right"], d - met["gap"])))
        worst = max(worst, SIDE_PUSH * d * _per_moment(R) / strong)
    return worst


def _rooted(f) -> float:
    """mm of fillet a post's foot wants: as round as makes the peak in that corner (snaproot.rise) just allowed under the knock
    its beam is sized for, no more than past which more gains little. 0 for what does not stand free."""
    from .snaproot import ROOT, needed
    q = _side_section(f) if f.get("side") and f["kind"] in ("rib", "press") else None
    if q is None:
        return 0.0
    return min(needed(min(1.0 / max(f["side"]["sf"], 1e-6), 1.0)), ROOT) * min(f["t"], q[1] - q[0])


def _wall_behind(job, view, f, base, r0, floors, room, step) -> dict | None:
    """The side wall a post's outward arm runs into: {gap: from the post's back to it, left, right: how far it goes on
    each way at the height they meet}, or None."""
    _a, _b, foot, tip = _side_section(f)
    out = step * np.arange(1, len(floors) + 1)
    at = np.nonzero((floors >= tip - out - 0.25) & (out <= min(room, tip - foot - step) + 1e-9))[0]
    if not len(at):
        return None
    gap, tan = float(out[at[0]]), np.array([-f["n"][1], f["n"][0]])
    y = np.arange(0.0, tip - foot - gap + 1e-9, step)
    met = {"gap": gap}
    for k, sg in (("left", -1.0), ("right", 1.0)):
        ok = np.ones(len(y), bool)
        for h in (0.1, 0.5, 1.0):
            P = np.column_stack([base + (r0 + gap + 0.5 * job.skin) * f["n"] + sg * (0.5 * f["t"] + y)[:, None] * tan,
                                 foot + h * (tip - gap - y - foot)])
            ok &= (view.read(job.space.ext, P) > -job.skin - 0.1) & (view.read(view.solid, P) < 0) & ~view.shell.loses(view.world(P))
        met[k] = step * max(int(np.argmin(np.append(ok, False))) - 1, 0)
    return met


def _stouter(job, view, part, f) -> dict | None:
    """The same post thicker, its weaker side first, until a sideways push no longer snaps it: up to 2.5 walls, as
    `_grow_press` (past that a tee is lighter), else None. Not in a moulded part, where a rib thicker than 0.6 of its
    wall sinks."""
    if job.process == "moulding":
        return None
    none, g = {}, f
    while _side_use(job, view, g, none) > 1.0:
        thin = g["t"] <= g["w"]
        t, w = (1.08 * g["t"], g["w"]) if thin else (g["t"], 1.08 * g["w"])
        g = _remade(job, view, part, g, w, t)
        if g is None:
            return None
    return _drawn(view, part, g)


def _remade(job, view, part, f, w, t) -> dict | None:
    """The post at another depth and thickness, no more than 2.5 walls and clear of the other half's, or None."""
    if min(t, w) > 2.5 * job.t + 1e-9:
        return None
    if f["kind"] == "press":
        h, _ = _press(job, view, part, f["p"], f["n"], w, t=t)
    else:
        h, _ = _rib(job, view, part, f["p"], f["n"], w, seat=f["seat"], t=t, under=f["low"] == "under")
    if h is None or not _side_section(h) or any(
            sid != view.shell.id and not _clear_of(h["pts"], o, 0.6) for sid, o in job.fixed_pts.items()):
        return None
    return h


def _drawn(view, part, g) -> dict:
    _no_step(view, part, g)
    g = {k: v for k, v in g.items() if k not in ("kind", "part", "shell")}
    return {**g, "solid": _prism(view, g["p"], g["n"], g["poly"], g["width"])}


def _arms(job, view, f, ways, room, arms, step=0.4):
    """(use, arms) with the arms grown a step at a time where a step takes most off the stress, until the push is held or
    no step helps."""
    _a, _b, foot, tip = _side_section(f)
    use = _side_use(job, view, f, arms)
    while use > 1.0:
        tries = []
        for k in [(k,) for k in ways] + [("in", "out"), ("left", "right")]:     # (one arm of a tee moves its middle: in twos as well)
            if all(arms[i] + step <= min(room[i], tip - foot) + 1e-9 for i in k):
                x = _side_use(job, view, f, {**arms, **{i: arms[i] + step for i in k}})
                if x < use - 1e-6:
                    tries.append(((use - x) / len(k), x, k))
        if not tries:
            break
        _g, use, k = max(tries)
        arms = {**arms, **{i: arms[i] + step for i in k}}
    return use, arms


def _clear_at(job, view, part, P) -> bool:
    """Whether local points may be plastic of this half: clear of the other parts and their ways in, of this part's own, of
    what the seam takes, of the other half's features and of what bends."""
    P = P[view.read(job.space.ext, P) < -job.skin + 0.05]
    need = CLEAR - 0.6 * job.space.h
    W = view.world(P)
    return not (len(P) and ((view.read(view.others(part.id), P) < CLEAR).any() or (view.read(view.way(part.id), P) < need).any()
                            or view.shell.loses(W).any() or not _clear_of(W, job.moving, 0.5)
                            or any(k != view.shell.id and not _clear_of(W, o, 0.6) for k, o in job.fixed_pts.items())))


def _one_stop(job, view, part, f, g) -> bool:
    """Two posts that stand free along one side of a part made into one stop: their own stop face, top and lead-in run on
    between them as a plate of their thickness, and each keeps its step. Bent about its foot by the push at its tip, half the
    plate with each post (the other half's help is left out). A board's end 11 mm short of the wall had two posts 9 mm tall
    and 2.4 x 4 mm; joined, both are one wall thick. False where that is no stronger, a quarter heavier or has no room."""
    if any(x["kind"] != "rib" or x.get("ledge") or x["low"] or x.get("joined") for x in (f, g)) or abs(f["n"] @ g["n"]) < 0.9999 \
            or f["n"] @ g["n"] < 0 or abs((f["p"] - g["p"]) @ f["n"]) > 0.05 or abs(f["sa"] - g["sa"]) > 0.05:
        return False
    far = float(np.linalg.norm(f["p"] - g["p"]))
    q = [_side_section(x) for x in (f, g)]
    if None in q or not f["t"] < far <= 4.0 * max(x["H"] for x in (f, g)):
        return False
    if all(_side_use(job, view, x, {}) <= 1.0 and x["H"] <= 3.0 * x["t"] for x in (f, g)):
        return False                                   # (stubs)
    tan, strong = np.array([-f["n"][1], f["n"][0]]), job.allow(view.up) * job.sf
    was = [_stouter(job, view, part, x) for x in (f, g)]
    was = sum(x["solid"].volume() if x else 9e9 for x in was)
    for t in np.arange(1.0, 2.01, 0.25) * job.t:
        a, b = (_rib(job, view, part, x["p"], x["n"], max(t, job.t), seat=x["seat"], t=t)[0] for x in (f, g))
        if a is None or b is None or a["seat"] != f["seat"] or b["seat"] != g["seat"] or abs(a["gap"]["drawn"] - b["gap"]["drawn"]) > 0.02:
            return False
        worst = 0.0
        for x in (a, b):
            i, o, foot, tip = _side_section(x)
            # x outward, y along the part: the post's plate, step and all, and its half of the plate between them
            R = np.array([(i, o, -0.5 * t, 0.5 * t), (i, o, 0.5 * t, 0.5 * far)])
            worst = max(worst, SIDE_PUSH * (tip - foot) * _per_moment(R) / strong)
        fails = [r for x, y in ((a, f), (b, g)) for r in _rib_checks(job, view, x, y["peak"]["seat"], y["peak"]["stop"]) if not r["pass"]]
        if worst > 1.0 or fails:
            continue
        # between them: the profile past the gap, of whichever stands on the lower floor
        mid, n_ = 0.5 * (a["p"] + b["p"]), len(a["poly"]) // 2
        top = a["poly"][:n_]
        out = top[:, 0] > a["gap"]["drawn"] - 1e-6
        rs, hi = top[out].T
        y = np.arange(-0.5 * far, 0.5 * far + 1e-9, 0.4)
        lows = np.array([view.floor(mid + rs[:, None] * a["n"] + k * tan, hi) for k in y], dtype=object)
        if not all(np.all(s) for _z, s in lows):
            return False
        lo = np.min([np.asarray(z, float) for z, _s in lows], axis=0)
        P = np.vstack([_poly_points(view, mid + k * tan, a["n"], rs, lo, hi - 0.02, 0.01) for k in y])
        if not _clear_at(job, view, part, P[P[:, 2] < hi.max() - 0.02]):
            return False
        poly = np.vstack([np.column_stack([rs, hi]), np.column_stack([rs, lo - 0.6 * job.skin])[::-1]])
        plate = _prism(view, mid, a["n"], poly, far)
        a, b = _drawn(view, part, a), _drawn(view, part, b)
        if plate is None or (plate + a["solid"] + b["solid"]).volume() > 1.25 * was:
            return False
        from .joints import _row
        row = _row("side-push", worst * strong, strong, basis=f"{SIDE_PUSH:g} N at the tip, cantilever, with half the plate between the two", target=1.0)
        half = [P[(P[:, :2] - mid) @ tan * s >= 0] for s in (np.sign((x["p"] - mid) @ tan) for x in (a, b))]
        for x, y_, h, sh in ((f, a, half[0], plate), (g, b, half[1], None)):
            x.update({**y_, "joined": True, "side": row, "pts": np.vstack([y_["pts"], view.world(h)]),
                      "checks": _rib_checks(job, view, {**x, **y_}, x["peak"]["seat"], x["peak"]["stop"])})
            if sh is not None:
                x["solid"] = x["solid"] + sh
        return True
    return False


def _per_moment(R) -> float:
    """1/mm3: the worst stress a moment of 1 N mm gives a section of rectangles (x0, x1, y0, y1), about whichever axis."""
    R = np.asarray(R, float)
    w, h = R[:, 1] - R[:, 0], R[:, 3] - R[:, 2]
    A, cx, cy = w * h, 0.5 * (R[:, 0] + R[:, 1]), 0.5 * (R[:, 2] + R[:, 3])
    gx, gy = (A @ cx) / A.sum(), (A @ cy) / A.sum()
    Ixx = float((h * w ** 3 / 12 + A * (cx - gx) ** 2).sum())
    Iyy = float((w * h ** 3 / 12 + A * (cy - gy) ** 2).sum())
    Ixy = float((A * (cx - gx) * (cy - gy)).sum())
    C = np.array([[x, y] for q in R for x in q[:2] for y in q[2:]]) - [gx, gy]
    # stress at a corner c under a push u: M u . I^-1 c, worst for u along I^-1 c
    return float(np.linalg.norm(np.linalg.solve(np.array([[Ixx, Ixy], [Ixy, Iyy]]), C.T), axis=0).max())


def _boss(job, view, part, f, mates=()) -> dict | None:
    """A press that stands free as a round boss with one flat top, its rim as far under the part as the press reached (the rest
    stands past the edge): a round post is as strong every way, and has no arms to step. As thick as the sideways push, the squeeze
    and the column ask, and no weaker to that push than the post with its arms: 32 M / (pi d^3). None where there is no room for it."""
    from .joints import _row
    if f["kind"] != "press" or job.process == "moulding":
        return None
    strong, q = job.allow(view.up) * job.sf, _side_section(f)
    if q is None:
        return None
    tip = q[3]
    foot = tip - f["H"]
    tan, N = np.array([-f["n"][1], f["n"][0]]), f.get("load", 0.0)
    kept = job.fixed_pts.get(view.shell.id)
    armed = {**f}
    row = _brace(job, view, part, armed, mates)
    job.fixed_pts[view.shell.id] = np.zeros((0, 3)) if kept is None else kept
    goal = min(1.0, 1.0 / row["sf"]) if row else 1.0
    if f.get("tie") and row and row["pass"]:
        return None                                    # (the wall holds it well enough)
    d = max((32.0 * SIDE_PUSH * (tip - foot) / (math.pi * strong * goal)) ** (1 / 3) * 1.02, f["w"], f["t"])
    for d in d * np.linspace(1.0, 1.6, 7):
        r = np.array([(x, y) for x in np.linspace(-0.5, 0.5, 9) * d for y in np.linspace(-0.5, 0.5, 9) * d if math.hypot(x, y) < 0.501 * d])
        c = f["p"] + (0.5 * d - f["w"]) * f["n"]
        xy = c + r[:, :1] * f["n"] + r[:, 1:] * tan
        z, there = view.floor(xy, np.full(len(xy), tip))
        if not there.all():
            return None
        on = r[:, 0] + 0.5 * d - f["w"] <= 0.0
        H = _heights(part.mesh, view, xy[on])[0]
        if not np.isfinite(H).all() or np.ptp(H) > 0.15:
            return None                                # (something else of the part over its wider top)
        h = np.linspace(0.0, 1.0, 12)
        P = np.column_stack([np.repeat(xy, 12, axis=0), (z[:, None] * (1 - h) + tip * h).ravel()])
        E = view.read(job.space.ext, P) < -job.skin + 0.05
        if not _clear_at(job, view, part, P[E & (P[:, 2] < tip - 0.3)]) or (view.read(view.others(part.id), P)[E] < CLEAR).any():
            return None
        # the part rests on the piece of its top under it, a segment w deep
        a = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * f["w"] / d)))
        seg = 0.25 * d * d * (a - math.sin(a) * math.cos(a))
        col = math.pi ** 2 * float(job.mat.E) * (math.pi * d ** 4 / 64) / (4 * max(tip - float(z.min()), 0.5) ** 2) / (math.pi * d * d / 4)
        checks = [_row("bearing", N / seg, job.st["inPlane"], basis="on the part's edge", target=job.sf),
                  _row("column", N / (math.pi * d * d / 4), col, basis="Euler, free tip", target=job.sf)]
        use = 32.0 * SIDE_PUSH * (tip - float(z.min())) / (math.pi * d ** 3) / strong
        if use > goal or not all(x["pass"] for x in checks):
            continue
        import manifold3d as m3d
        lo = float(z.min()) - 0.6 * job.skin
        if math.pi * d * d / 4 * (tip - lo) > 1.5 * armed["solid"].volume() and row and row["pass"]:
            return None                                # (a plate with arms does it for much less)
        man = m3d.Manifold.cylinder(tip - lo, 0.5 * d, 0.5 * d, 96).translate((*c, lo))
        return {"solid": man.transform(np.hstack([view.R.T, np.zeros((3, 1))])), "pts": view.world(P), "round": round(float(d), 2), "tie": None, "checks": checks,
                "side": _row("side-push", use * strong, strong, basis=f"{SIDE_PUSH:g} N at the tip of a round boss, cantilever", target=1.0)}
    return None


def _wall_edge(job, view, part, base, d, r0, L, tip, t) -> float | None:
    """How high the side wall stands where an arm runs into it with its top sloped at 45 degrees, where the groove between the two is
    narrower there than the arm is thick and what fills it is clear of the other parts and the other half: a desk hub's post had one
    0.9 mm wide, running out to nothing, which keeps its powder. None: the slope stays."""
    side = np.array([-d[1], d[0]])

    def walled(z, solid=False):                                # (where it ends by the seam itself: the wall's grid has its edge rounded)
        P = np.array([[*(base + (r0 + L) * d + off * side), z] for off in (-0.5 * t, 0.0, 0.5 * t)])
        return bool((view.shell.keep(view.world(P)) <= 1e-6).all() and (not solid or (view.read(view.solid, P) < 0.0).all()))
    if view.shell.keep is None or not walled(tip - L, True):
        return None
    at = np.arange(tip - L, tip, 0.1)
    on = np.array([walled(z) for z in at])
    if on.all() or not on[0]:
        return None
    ok, no = at[int(np.argmin(on)) - 1], at[int(np.argmin(on))]
    for _ in range(24):
        mid = 0.5 * (ok + no)
        ok, no = (mid, no) if walled(mid) else (ok, mid)
    edge = round(float(ok), 5)
    r = np.arange(r0 + tip - edge, r0 + L, 0.1)
    xy = base + r[:, None] * d
    new = np.vstack([np.column_stack([xy + off * side, z]) for off in (-0.5 * t, 0.0, 0.5 * t) for z in np.linspace(tip - (r - r0), edge, 4)])
    room = view.read(job.space.ext, new) < -job.skin                          # (what of it is not in the wall)
    if not room.any() or float(np.ptp(r[room[:len(r)]], axis=0)) > max(t, job.min_slot) or (view.read(view.others(part.id), new)[room] < CLEAR).any() \
            or (view.read(view.way(part.id), new)[room] < 0.0).any() or view.shell.loses(view.world(new[room])).any():
        return None
    if any(sid != view.shell.id and len(o) and _near(view.world(new[room]), o, 0.6).any() for sid, o in job.fixed_pts.items()):
        return None
    return edge


def _brace(job, view, part, f, mates=(), last=False) -> dict | None:
    """What a sideways push at its tip does to a post, once it is made to take it, the lightest way that does: thicker
    (`_stouter`), or with arms, a tee or a cross, each only as long as the push needs and the room allows, or with an
    arm that runs into another feature of the same half (`mates`, their points); where none of these is enough, a
    thicker post with arms as thick. One that nothing makes hold is left as it was, not with arms that do not help
    enough. Sets f["braced"], the solid and the points; returns the check row."""
    from .joints import _row
    q = _side_section(f)
    if q is None:
        return None
    a, b, foot, tip = q
    t, step, c0 = f["t"], 0.4, _cross(f, a, b)
    tan = np.array([-f["n"][1], f["n"][0]])
    ways = {"in": (-f["n"], c0 - a, 0.0), "out": (f["n"], b - c0, 0.0), "left": (-tan, 0.5 * t, 0.0), "right": (tan, 0.5 * t, 0.0)}
    arms = dict.fromkeys(ways, 0.0)
    use = _side_use(job, view, f, arms)
    if use > 1.0:
        N = 24                                         # arms no longer than the post is tall: the slope ends there
        room, floors, hit = {}, {}, {}
        near = np.vstack(mates) if len(mates) else np.zeros((0, 3))
        base = f["p"] + c0 * f["n"]
        need = min(f["gap"]["built"], CLEAR) - 0.6 * job.space.h
        for k, (d, r0, _z) in ways.items():
            side = np.array([-d[1], d[0]])
            r = r0 + step * np.arange(1, N + 1)
            good = np.ones(N, bool)
            fl = np.full(N, np.inf)
            for off in (-0.5 * t, 0.0, 0.5 * t):
                xy = base + r[:, None] * d + off * side
                top = np.maximum(tip - (r - r0), foot + 0.2)
                z, there = view.floor(xy, top)
                good &= there
                fl = np.minimum(fl, z)
                for h in np.linspace(0.0, 1.0, 8):
                    P = np.column_stack([xy, z * (1 - h) + top * h])
                    in_ = view.read(job.space.ext, P) < -job.skin + 0.05
                    W = view.world(P)
                    bad = in_ & ((view.read(view.others(part.id), P) < CLEAR) | (view.read(view.way(part.id), P) < need))
                    bad |= in_ & view.shell.loses(W)
                    for sid, o in job.fixed_pts.items():
                        if sid != view.shell.id and len(o):
                            bad |= _near(W, o, 0.6)
                    if len(job.moving):
                        bad |= _near(W, job.moving, 0.5)
                    good &= ~bad
            if k == "in" and f["kind"] == "rib":
                good[:] = False                        # its stop face stands at the part's gap: an arm there is in the gap
            room[k] = step * int(np.argmin(np.append(good, False)))
            floors[k] = fl
            if len(near):
                mid = view.world(np.column_stack([base + r[:, None] * d, np.maximum(tip - (r - r0) - 0.3, foot + 0.1)]))
                on = np.nonzero(_near(mid, near, 0.5 * t))[0]
                n = on[0] + 1 + int(math.ceil((0.5 * t + 0.3) / step)) if len(on) else 0       # from half a wall off it to 0.3 mm into it
                if n and step * n <= min(room[k], tip - foot):
                    hit[k] = step * float(n)
        f["wall"] = met = _wall_behind(job, view, f, base, ways["out"][1], floors["out"], room["out"], step)
        if f["kind"] == "press" and met is None and _arms(job, view, f, ways, {**room, "out": 0.0}, dict(arms))[0] <= 1.0:
            # not towards the other half's wall where the other ways do: that wall bends in under a hand, and a room sensor's
            # met a post's 0.8 mm arm after 0.3 mm
            room["out"] = 0.0
            hit.pop("out", None)
        plans = [_arms(job, view, f, ways, room, dict(arms))] + [_arms(job, view, f, ways, room, {**arms, k: L}) for k, L in hit.items()]
        if met:
            plans.append(_arms(job, view, f, ways, room, {**arms, "out": met["gap"]}))
        for _u, got in plans:                          # an arm that stops just short of a neighbour leaves a slot nothing cleans
            for k, L in hit.items():
                if got[k] and got[k] < L <= got[k] + job.min_slot:
                    got[k] = L
        size = [t * sum(L * (tip - foot) - 0.5 * L ** 2 for L in got.values()) for _u, got in plans]
        # side arms close in front of the wall leave a slot behind them that the fillets of both half fill, in lumps
        tight = met is not None and met["gap"] + b - c0 - 0.5 * t < job.min_slot + job.skin
        i = min(range(len(plans)), key=lambda i: (max(plans[i][0], 1.0), tight and bool(plans[i][1]["left"] or plans[i][1]["right"]),
                                                  size[i]))
        if tight and not last and job.process != "moulding" and (plans[i][1]["left"] or plans[i][1]["right"]):
            t1 = 1.08 * t                              # one plate on to the wall, thicker, needs none
            while t1 <= 2.5 * job.t:
                g = _remade(job, view, part, f, f["w"], t1)
                if g is not None and _side_use(job, view, {**g, "wall": met}, {**arms, "out": met["gap"]}) <= 1.0:
                    was, h = job.fixed_pts.get(view.shell.id), {**f, **_drawn(view, part, g)}
                    row = _brace(job, view, part, h, mates, last=True)
                    if (row is None or row["pass"]) and not {"left", "right"} & set(h.get("arms") or {}):
                        f.update(h)
                        return row
                    job.fixed_pts[view.shell.id] = was
                t1 *= 1.08
        stout = _stouter(job, view, part, f)
        stub = min([L for L in plans[i][1].values() if L], default=0.0) < 1.5 * t       # (short arms only flute it)
        if stout and (plans[i][0] > 1.0 or stub or stout["solid"].volume() < f["solid"].volume() + size[i]):
            job.fixed_pts[view.shell.id] = np.vstack([job.fixed_pts.get(view.shell.id, np.zeros((0, 3))), stout["pts"]])
            f.update(stout)
            use = _side_use(job, view, f, {})
        elif plans[i][0] > 1.0:
            for t1 in () if last or job.process == "moulding" else np.linspace(1.0, 2.5, 7)[1:] * job.t:
                g = _remade(job, view, part, f, max(f["w"], 0.0), float(t1)) if t1 > t else None
                if g is None:
                    continue
                was, h = job.fixed_pts.get(view.shell.id), {**f, **_drawn(view, part, g)}
                row = _brace(job, view, part, h, mates, last=True)
                if row is None or row["pass"]:
                    f.update(h)
                    return row
                job.fixed_pts[view.shell.id] = was
        else:
            use, arms = plans[i][0], plans[i][1]
        f["braced"] = []
        mine = [np.asarray(f["pts"])]
        for k, (d, r0, _z) in ways.items():
            n = int(round(arms[k] / step))
            if not n:
                continue
            L = arms[k]
            zf = float(floors[k][:n].min()) - 0.6 * job.skin
            poly = np.array([[r0 - 0.3, zf], [r0 + L, zf], [r0 + L, tip - L], [r0 - 0.3, tip]])
            edge = _wall_edge(job, view, part, base, d, r0, L, tip, t) if k == "out" and met else None
            if edge is not None:
                poly = np.vstack([poly[:2], [[r0 + L, edge], [r0 + tip - edge, edge]], poly[3:]])
            f["braced"].append({"p": base, "n": d, "poly": poly, "width": t})
            r = r0 + step * np.arange(1, n + 1)
            mine.append(view.world(_poly_points(view, base, d, r, floors[k][:n], tip - (r - r0), t)))
            solid = _prism(view, base, d, poly, t)
            if solid is not None:
                f["solid"] = f["solid"] + solid
        f["pts"] = np.vstack(mine)
        f["arms"] = {k: round(v, 1) for k, v in arms.items() if v}
        job.fixed_pts[view.shell.id] = np.vstack([job.fixed_pts.get(view.shell.id, np.zeros((0, 3))), *mine[1:]])
    if use > 1.0 and tip - foot <= 3.0 * min(f["t"], b - a):
        return None                                    # (a stub: a finger bears down its whole side, as `interiorstandard.posts`)
    strong = job.allow(view.up) * job.sf
    return _row("side-push", use * strong, strong, basis=f"{SIDE_PUSH:g} N at the tip, cantilever", target=1.0)


# ---------------------------------------------------------------------------
# what bends: clips over an edge, latches behind one


def _strain_ok(job, L, t, b, y, along):
    """snapfit's ride for a beam along `along`, against its allowance."""
    from .snapfit import allowable_strain, ride
    bld = _build_vec(job.build)
    across = bool(job.process == "fdm" and bld is not None and abs(float(bld @ along)) > 0.7)
    al = allowable_strain(job.material, job.process, across_layers=across, cycles=10)
    try:
        r = ride(L, t, b, y, float(job.mat.E), nu=float(getattr(job.mat, "nu", 0.35)))
    except ValueError:                                   # it cannot be bent that far at all
        r = None
    return r, al


def _clip(job, view, part, p, n, b, back=None, t=2.4, lower=None):
    """A hook standing beside the part's edge, its barb over the edge. Beside a round part it is a curved arm, `b` of arc
    wide. t: at most this thick. back: a rib of the same part that it stands on the front of, free above the rib's top.
    lower: a curved arm's thickness below its lip's own stretch, sqrt(R t) long, over which the bending of a shell's edge
    dies out; further down the arc's whole depth carries the lip's lever."""
    mesh = part.mesh
    R = (_round(part, view) or (None, 0.0))[1]
    lo_e, hi_e = _heights(mesh, view, (p - 0.3 * n)[None])
    if not np.isfinite(hi_e[0]):
        return None, "no edge here"
    top = float(hi_e[0])
    if part.kind == "board":
        lv = part.levels.get("top" + view.shell.id)
        if lv is None:
            H = []
            for ed in _edges(_outline(mesh, view.R, part.kind == "motor")):
                for s in np.arange(0.5, ed["L"], 1.0):
                    q, m = _on(ed, s)
                    H.append(_heights(mesh, view, (q - 0.8 * m)[None])[1][0])
            H = np.round(np.asarray(H)[np.isfinite(H)] / 0.1) * 0.1
            v, c = np.unique(H, return_counts=True)
            lv = part.levels["top" + view.shell.id] = float(v[np.argmax(c)])
        if abs(top - lv) > 0.15:
            return None, "a component stands there"
    g = job.gap(part, view.world([n[0], n[1], 0.0]), float(np.ptp(np.vstack([part.lo, part.hi]) @ np.abs(view.world([n[0], n[1], 0.0])))))
    gd = g["drawn"]
    vgap = job.gap(part, view.up, 5.0, sides=1)["drawn"]
    catch = max(0.5, g["built"] + 0.3)                    # what is left over the edge with the part hard over
    y = gd + catch
    f, solid = view.floor((p + (gd + 0.6) * n)[None], np.array([top]))
    if not solid[0]:
        return None, "no wall under it"
    s_in = top + vgap
    L = s_in - (float(np.max(back["poly"][:, 1])) if back else float(f[0]))
    if L < 3.0:
        return None, f"too short to bend ({L:.1f} mm)"
    along = view.up
    tb = None
    for tt in np.arange(t, _min_wall(job.process) - 0.01, -0.2):
        deep, wide = float(tt), b
        if R:
            # the flat beam with the curved one's stiffness and its furthest fibre
            _A, _c, I, *ends = _sector(R + gd, min(lower or 9.9, float(tt)), 0.5 * b / R)
            deep = 2 * max(ends)
            wide = 12 * I / deep ** 3
        r, al = _strain_ok(job, L, deep, wide, y, along)
        if r and r.get("strain") is not None and r["strain"] <= al["strain"]:
            tb = float(tt)
            break
    if tb is None:
        return None, f"{L:.1f} mm is too short to bend {y:.1f} mm"
    hb = max(job.t, (y) / math.tan(math.radians(35)))
    # the hook, the space it bends into, and the barb's landing
    rs = np.arange(gd, gd + tb + y + 0.3, 0.4)
    bends = s_in - 0.65 * L
    free = _poly_points(view, p, n, rs, np.where(rs <= gd + tb, f[0], bends), np.full(len(rs), s_in + hb), b + 0.6)
    if R:
        free = _curl(free, p, n, R)
    E = view.read(job.space.ext, free)
    if (E > -job.skin + 0.05)[free[:, 2] > f[0] + 0.3 * L].any():
        return None, "the wall is in its way"
    if (view.read(view.others(part.id), free) < CLEAR).any():
        return None, "another part or its way in"
    lowb = free[free[:, 2] < s_in - 0.3]
    if (view.read(view.way(part.id), lowb) < min(gd, g["built"]) - 0.6 * job.space.h).any():
        return None, "its own way in"
    # over the edge the barb needs bare part, and stands in the way in on
    # purpose: it bends out of it
    rb = np.arange(-catch, gd, 0.3)
    barb = _poly_points(view, p, n, rb, np.full(len(rb), s_in), np.full(len(rb), s_in + hb), b)
    if R:
        barb = _curl(barb, p, n, R)
    if (view.read(job.vol[part.id], barb) < 0.5 * vgap - 0.5 * job.space.h).any():
        return None, "something on the part"
    if (view.read(view.others(part.id), barb) < CLEAR).any():
        return None, "another part or its way in"
    W = view.world(np.vstack([free, barb]))
    for q in job.fixed_pts.values():
        if back is not None and len(q):
            q = q[~_near(q, back["pts"], 1e-6)]
        if not _clear_of(W[view.local(W)[:, 2] > f[0] + 0.4], q, 0.45):
            return None, "a rib"
    poly = [(gd, f[0] - 0.6 * job.skin), (gd + tb, f[0] - 0.6 * job.skin), (gd + tb, s_in + hb),
            (gd + min(0.4, 0.4 * tb), s_in + hb), (-catch, s_in + 0.35), (-catch, s_in), (gd, s_in)]
    low = min(lower or tb, tb) if R else tb
    if low < tb - 0.01:
        z = s_in - math.sqrt(R * tb)
        poly[1:2] = [(gd + low, f[0] - 0.6 * job.skin), (gd + low, z - (tb - low)), (gd + tb, z)]
    return {"kind": "clip", "part": part.id, "shell": view.shell.id, "p": p, "n": n, "width": b, "t": tb, "w": tb,
            "L": L, "y": y, "catch": catch, "gap": {**g, "vertical": round(vgap, 3)}, "poly": np.asarray(poly),
            "pts": W, "strain": r["strain"], "allow": al["strain"], "basis": al["basis"], "push": r.get("push"),
            "s": top, "hb": hb, "tall": s_in - float(f[0]), **({"R": R, "back": back, "lower": low} if R else {})}, None


def _clip_contact(view, f):
    q, deep = f["p"] - 0.5 * f["catch"] * f["n"], 0.5 * f["catch"] + 0.2
    if f.get("R"):                                       # the middle of the curved lip stands inside its arc
        a = 0.5 * f["width"] / f["R"]
        r = f["R"] - 0.5 * f["catch"]
        q = q - r * (1 - math.sin(a) / a) * f["n"]
        deep += 0.5 * r * (1 - math.cos(a))
    return {"p": view.world(np.append(q, f["s"] + f["gap"]["vertical"])), "d": view.up, "what": "clip",
            "half": (deep, 0.5 * f["width"], 0.6)}


def _clip_checks(job, view, f, N):
    from .joints import _row
    a = job.allow(view.up) * job.sf
    b, t = f["width"], f["t"]
    arm = 0.5 * f["catch"] + f["gap"]["drawn"] + 0.5 * t
    return [_row("strain", 100 * f["strain"], 100 * f["allow"], basis=f["basis"], target=1.0, unit="%"),
            _row("pull", N / (b * t) + 6 * N * arm / (b * t ** 2), a, basis="tension and the barb's lever",
                 target=job.sf),
            _row("barb-shear", 1.5 * N / (b * f["hb"]), job.st["inPlane"] / math.sqrt(3), basis="barb root",
                 target=job.sf),
            *(_arm_checks(job, f, N, a) if f.get("R") else [])]


def _arm_checks(job, f, N, a) -> list:
    """A curved arm below its lip: pulled off its own middle, and, as tall as the part, pushed along its edge like any post."""
    from .joints import _row
    half = 0.5 * f["width"] / f["R"]
    A, c, I, inner, outer = _sector(f["R"] + f["gap"]["drawn"], f["lower"], half)
    off = c - (f["R"] - 0.5 * f["catch"]) * math.sin(half) / half
    return [_row("arm-pull", N / A + N * off * inner / I, a, basis="the curved section, pulled at its lip", target=job.sf),
            _row("side-push", 6 * SIDE_PUSH * f["tall"] / (f["lower"] * f["width"] ** 2), a,
                 basis=f"{SIDE_PUSH:g} N at the tip, cantilever", target=1.0)]


def _arms_round(job, view, part, feats, drop, why) -> list:
    """The curved arms that keep a round part in: the fewest and narrowest, stood where the reactions to its loads leave
    them the most margin, each on the front of one of the part's ribs or clear of them all.

    So an upright cell is held in makers' packs: each end in a collar 1.2 mm thick round the can, with a lip 1 mm thick
    over its rim (github.com/Addy771/Hex-Cell-Holder, hex_cell.scad: wall, separation, cell_top_overlap, read 2027-01-02).
    Here the collar is cut into arms, so that the lip bends out of the cell's way in."""
    c, R = _round(part, view)
    ribs = [f for f in feats if f["part"] == part.id and f["kind"] == "rib"]
    cs = [q for f in feats if f["part"] == part.id for q in f["contacts"]]
    loads = [*_loads_of(job, part, drop), ("knock", part.mass * 9.81 * _KNOCK_G * view.up, part.com)]
    free = [(n, None) for n in (np.array([math.cos(a), math.sin(a)]) for a in np.radians(np.arange(0, 360, 10)))]
    spots = [(f["n"], f) for f in ribs] + free
    T = [round(float(t), 2) for t in np.arange(job.t, 3 * job.t + 0.01, 0.4)]
    H = float(np.ptp(view.local(np.vstack([part.lo, part.hi]))[:, 2]))
    sizes = sorted(((b, t, low) for b in np.arange(5.0, 0.5 * math.pi * R, 1.0).tolist() for t in T for low in T if low <= t),
                   key=lambda x: x[0] * (x[2] * H + (x[1] - x[2]) * math.sqrt(R * x[1])))
    can, best, tried, no_room, tall = {}, None, set(), {}, H
    for k in (2, 3):
        for b, t, lower in sizes:
            if 6 * SIDE_PUSH * tall / (lower * b ** 2) > job.allow(view.up) * job.sf:
                continue                                 # too narrow to stand as tall as the part, wherever it goes
            if (b, t, lower) not in can:
                can[b, t, lower] = []
                for i, (n, back) in enumerate(spots):
                    if any(b >= b_ and t >= t_ for b_, t_ in no_room.get(i, ())):
                        continue                         # a smaller one found no room there
                    g, w = _clip(job, view, part, c + R * n, n, b, back, t, lower)
                    if g is not None:
                        can[b, t, lower].append(g)
                        tall = g["tall"]
                    else:
                        tried.add(w)
                        if "too short" not in w:
                            no_room.setdefault(i, []).append((b, t))
            for gs in combinations(can[b, t, lower], k):
                if any(math.acos(np.clip(float(x["n"] @ y["n"]), -1, 1)) * R < b + job.min_slot for x, y in combinations(gs, 2)):
                    continue
                on = [_clip_contact(view, g) for g in gs]
                r = [reactions(cs + on, F, at, mu=FRICTION) for _n, F, at in loads]
                peak = np.max([q["f"][-k:] for q in r], axis=0)
                low = min(_met(x) for g, N in zip(gs, peak) for x in _clip_checks(job, view, g, float(N)))
                fit = (max(q["left"] for q in r) <= 0.05, low)
                if best is None or fit > best[0]:
                    best = (fit, gs)
            if best and best[0][0] and best[0][1] >= 1.0:
                return [dict(g) for g in best[1]]
    if best is None:
        why.setdefault("clips", []).extend(sorted(tried))
    return [dict(g) for g in best[1]] if best else []


def _latch(job, view, part, p, n, b, back=None):
    """A finger under a sideways slide: it lies along the slide below the
    part, rooted on a post further out, and its tooth stands up behind the
    part's edge. The push it takes runs along the finger into the post."""
    lo_e, hi_e = _heights(part.mesh, view, (p - 0.3 * n)[None])
    if not np.isfinite(lo_e[0]):
        return None, "no edge here"
    under = float(lo_e[0])
    g = job.gap(part, view.world([n[0], n[1], 0.0]), 40.0)
    gd = g["drawn"]
    tooth = min(max(1.0, 0.5 * g["printed"] + 0.6), float(hi_e[0]) - under)
    below = CLEAR + 0.2                                  # the finger's top under the part's slide
    y = tooth + 0.1
    best = None
    f, solid = view.floor((p + (gd + 1.0) * n)[None], np.array([under]))
    for L in np.arange(6.0, 22.1, 2.0):
        for tb in np.arange(2.0, _min_wall(job.process) - 0.01, -0.2):
            if under - below - tb - y - 0.2 < f[0]:
                continue
            r, al = _strain_ok(job, float(L), float(tb), b, y, view.world([n[0], n[1], 0.0]))
            if not r or r["strain"] > al["strain"]:
                continue
            post = max(2.0 * job.t, 2.0)
            r1 = gd + 1.2 + L
            rp = np.arange(r1, r1 + post + 0.01, 0.4)
            fp, sp = view.floor(p + rp[:, None] * n, np.full(len(rp), under - below))
            if not sp.all():
                continue
            s_top, s_bot = under - below, under - below - tb
            rf = np.arange(gd, r1, 0.4)
            pts = np.vstack([
                _poly_points(view, p, n, rf, np.maximum(np.full(len(rf), s_bot - y), f[0]), np.full(len(rf), s_top), b + 0.6),
                _poly_points(view, p, n, rp, fp, np.full(len(rp), s_top), b)])
            up_ = _poly_points(view, p, n, np.arange(gd, gd + 1.2, 0.3), np.full(4, s_top), np.full(4, under + tooth), b)
            up_ = up_ if len(up_) else np.zeros((0, 3))
            E = view.read(job.space.ext, pts)
            in_ = E < -job.skin + 0.05
            if (~in_[: len(rf)]).any() and (view.read(job.space.ext, up_) > -job.skin).any():
                continue
            if (view.read(view.others(part.id), np.vstack([pts[in_], up_])) < CLEAR).any():
                continue
            if (view.read(view.way(part.id), pts[in_]) < below - 0.8 * job.space.h).any():
                continue
            W = view.world(np.vstack([pts[in_], up_]))
            if any(not _clear_of(W, q, 0.45) for q in job.fixed_pts.values()):
                continue
            base = float(np.min(fp)) - 0.6 * job.skin
            poly = [(gd, s_bot), (r1, s_bot), (r1, base), (r1 + post, base), (r1 + post, s_top), (gd + 1.2 + tooth, s_top),
                    (gd + 1.2, under + tooth), (gd, under + tooth)]
            got = {"kind": "latch", "part": part.id, "shell": view.shell.id, "p": p, "n": n, "width": b, "t": float(tb),
                    "w": float(tb), "L": float(L), "y": y, "tooth": tooth, "gap": g, "poly": np.asarray(poly), "pts": W,
                    "strain": r["strain"], "allow": al["strain"], "basis": al["basis"], "push": r.get("push"),
                    "s": under + 0.5 * tooth}
            m = min(c["sf"] for c in _latch_checks(job, view, got, back or 1.0) if c["unit"] == "MPa")
            if best is None or m > best[0]:
                best = (m, got)
            break                                         # the thickest finger this length allows
    return (best[1], None) if best else (None, "no room for a finger to bend")


def _corner_latch(job, view, part, ed, rear, back, N):
    """A finger beside the part that springs in behind its trailing corner: it stands on the floor just past where the
    part ends, its tooth reaching in over the line of the part's side `ed`. Dropped in, or slid by, the part holds the
    finger bent out with that side; home, the corner clears the tooth and it springs in. Pushed back, the part meets the
    tooth's flank, and the finger takes the push across its own width, where it is stiffest.

    So boards are held that go into a port: Adafruit's snap-in case for a Feather has its clips at the board's sides
    (https://learn.adafruit.com/case-for-feather-rp2040-usb-host), and the OpenAT design guide asks for hooked posts that
    the board bends aside, with more stops where the hooks do not hold
    (https://makersmakingchange.github.io/OpenAT_Design_Guide/Design_Elements_For_3D_Printed_Parts/Capturing-A-PCB.html).
    Unlike a finger under the part it is drawn upright, so it prints without support.

    ed: the side's edge; rear: the trailing edge; back: the way the part would slide back out (2,); N: what the finger is
    to hold. The thickest finger, and then the tallest flank on its tooth, that the bending allows."""
    n = ed["n"]
    ends = np.array([ed["p"], ed["p"] + ed["L"] * ed["t"]])
    end = ends[int(np.argmax(ends @ back))]
    if float((rear["p"] - end) @ back) > 0.5:
        return None, "its corner is cut away"             # (rounded off further than a tooth could reach behind)
    line = float(rear["p"] @ back)                       # where the part ends
    def side_gap(v):
        w = view.world([v[0], v[1], 0.0])
        return job.gap(part, w, float((part.hi - part.lo) @ np.abs(w)))
    g, gb = side_gap(n), side_gap(back)
    vgap = job.gap(part, view.up, 5.0, sides=1)["drawn"]
    gd = g["drawn"]
    catch = max(0.5, g["built"] + 0.3)                    # as a clip's: what is left behind the corner with the part hard over
    y = gd + catch
    corner = end + (line - float(end @ back)) * back
    lo_e, hi_e = _heights(part.mesh, view, (corner - 0.6 * back - 0.5 * catch * n)[None])
    if not np.isfinite(lo_e[0]):
        return None, "no corner here"
    sa, sb = float(lo_e[0]), float(hi_e[0])
    hb = y / math.tan(math.radians(35))                   # the slope the part rides down on, as a clip's barb
    why, best = "no room for a finger beside it", None
    def least(f):
        return min(q["sf"] / q["target"] for q in f["checks"])
    for b in (5.0, 6.5, 8.0, 10.0, 12.0):
        p = corner + (gb["drawn"] + 0.5 * b) * back
        f, solid = view.floor((p + (gd + 0.6) * n)[None], np.array([sa]))
        if not solid[0]:
            return None, "no wall under it"
        got = None
        for t in np.arange(2.4, _min_wall(job.process) - 0.01, -0.2):
            # the flank, from as low on the part's edge as the finger may be bent at up past its play; 45 degrees under it
            for s in np.arange(sa, sb - 0.3 + 1e-9, 0.1):
                if s - y <= float(f[0]):
                    continue
                r, al = _strain_ok(job, s - float(f[0]), float(t), b, y, view.up)
                if r and r["strain"] <= al["strain"]:
                    got = (float(t), float(s), r, al)
                    break
            if got:
                break
        if not got:
            return None, f"{sb - float(f[0]):.1f} mm is too short to bend {y:.1f} mm"
        t, s, r, al = got
        top = sb + vgap
        rs = np.arange(gd, gd + t + y + 0.3, 0.4)
        body = _poly_points(view, p, n, rs, np.where(rs <= gd + t, f[0], f[0] + 0.35 * (s - f[0])), np.full(len(rs), top + hb), b + 0.6)
        rt = np.arange(-catch, gd, 0.3)
        tooth = _poly_points(view, p, n, rt, s - (rt + catch), top + (rt + catch) / y * hb, b)
        up_ = body[:, 2] > f[0] + 0.3 * (s - f[0])
        if (view.read(job.space.ext, body) > -job.skin + 0.05)[up_].any():
            why = "the wall is in its way"
            continue
        if (view.read(view.others(part.id), np.vstack([body, tooth])) < CLEAR).any():
            why = "another part or its way in"
            continue
        # the tooth stands in the part's way on purpose and bends out of it; the finger itself never does
        if (view.read(view.way(part.id), body) < min(gd, g["built"]) - 0.6 * job.space.h).any() or \
                (view.read(job.vol[part.id], tooth) < min(gb["drawn"], gb["built"]) - 0.6 * job.space.h).any():
            why = "its own way in"
            continue
        W = view.world(np.vstack([body, tooth]))
        high = W[view.local(W)[:, 2] > f[0] + 0.4]
        if any(not _clear_of(high, q, 0.45) for q in job.fixed_pts.values()) or not _clear_of(W, job.moving, 0.5):
            why = "a rib"
            continue
        foot = f[0] - 0.6 * job.skin
        poly = [(gd, foot), (gd + t, foot), (gd + t, top + hb), (gd + min(0.4, 0.4 * t), top + hb), (-catch, top),
                (-catch, s), (gd, s - y)]
        was = {"kind": "latch", "corner": True, "part": part.id, "shell": view.shell.id, "p": p, "n": n, "back": back, "width": b,
               "t": t, "w": t, "L": s - float(f[0]), "y": y, "catch": catch, "tooth": sb - s, "gap": gb, "side_gap": g,
               "poly": np.asarray(poly), "pts": W, "strain": r["strain"], "allow": al["strain"], "basis": al["basis"],
               "push": r.get("push"), "s": 0.5 * (s + sb), "at": corner - 0.5 * catch * n, "arm": sb - float(f[0])}
        was["checks"] = _latch_checks(job, view, was, N)
        if all(q["pass"] for q in was["checks"]):
            return was, None
        best = was if best is None or least(was) > least(best) else best
    return (best, None) if best else (None, why)


def _latch_contact(view, f):
    if f.get("corner"):
        return {"p": view.world(np.append(f["at"], f["s"])), "d": view.world(np.array([*f["back"], 0.0])), "what": "latch",
                "half": (0.5, 0.5 * f["catch"], 0.5 * f["tooth"])}
    return {"p": view.world(np.append(f["p"] + f["gap"]["drawn"] * f["n"], f["s"])),
            "d": view.world(np.array([f["n"][0], f["n"][1], 0.0])), "what": "latch",
            "half": (0.5, 0.5 * f["width"], 0.5 * f["tooth"])}


def _latch_checks(job, view, f, N):
    from .joints import _row
    b, t, L = f["width"], f["t"], f["L"]
    if f.get("corner"):
        # pushed back along its width: a cantilever that deep, twisted by the push standing off its middle, and the
        # tooth's flank (and the 45 degrees under it) against the part's end
        bend = 6 * N * f["arm"] / (t * b ** 2)
        twist = 3 * N * (0.5 * f["catch"] + f["side_gap"]["drawn"] + 0.5 * t) / (b * t ** 2)
        return [_row("strain", 100 * f["strain"], 100 * f["allow"], basis=f["basis"], target=1.0, unit="%"),
                _row("push", math.sqrt(bend ** 2 + 3 * twist ** 2), job.allow(view.up) * job.sf,
                     basis="cantilever across its width, and its twist", target=job.sf),
                _row("bearing", N / (f["catch"] * f["tooth"] + 0.5 * f["catch"] ** 2), job.st["inPlane"],
                     basis="the tooth's flank on the part's end", target=job.sf)]
    arm = 0.5 * f["tooth"] + 0.5 * t + CLEAR
    along = view.world(np.array([f["n"][0], f["n"][1], 0.0]))
    return [_row("strain", 100 * f["strain"], 100 * f["allow"], basis=f["basis"], target=1.0, unit="%"),
            _row("push", N / (b * t) + 6 * N * arm / (b * t ** 2), job.allow(along) * job.sf,
                 basis="compression and the tooth's lever", target=job.sf),
            _row("column", N / (b * t), math.pi ** 2 * float(job.mat.E) * t ** 2 / 12 / (4 * L ** 2),
                 basis="Euler, free tip", target=job.sf)]


# ---------------------------------------------------------------------------
# what the parts already do for each other


def _touching(job, part, d, reach=1.6):
    """The part or wall already standing within `reach` mm on side d, and
    the least gap to it: [(what, mm)]."""
    import trimesh
    P, fi = trimesh.sample.sample_surface(part.mesh, 1500, seed=0)
    N = part.mesh.face_normals[fi]
    P = P[N @ d > 0.7]
    if not len(P):
        return []
    out = []
    ts = np.arange(0.0, reach + 0.05, 0.1)
    Q = (P[:, None, :] + ts[None, :, None] * d).reshape(-1, 3)
    for o, q in job.parts.items():
        if o == part.id:
            continue
        V = job.space.read(job.vol[o], Q).reshape(len(P), -1)
        hit = V <= 0.02
        ok = hit.any(axis=1)
        if ok.mean() > 0.04:
            out.append((o, round(float(ts[np.argmax(hit[ok], axis=1)].min()), 2)))
    return out


def _beside(job, part, d, reach=6.0):
    """`_touching`, of the parts this one may lean on: a pouch cell is soft and must not be pressed, and a button lighter
    than it would be thrown against its hole with this part's weight, its switch pressed all the while by any foam between."""
    return [(o, g) for o, g in _touching(job, part, d, reach=reach)
            if (q := job.parts[o]).kind != "battery" and not (q.through and not q.held and q.mass < part.mass)]


GLUED = {"glue", "tape"}
TAPE = 0.48                         # MPa, straight pull off: 3M VHB 5952's data sheet (2022), typical, to aluminium; a pouch's
#                                     film and a printed wall are assumed to take it as well
#                                     https://multimedia.3m.com/mws/media/2369604O/3m-vhb-tape-5952-technical-data-sheet.pdf
_BOND = 0.5                         # mm a glue line or a tape spans; as `_report` reads a part that touches the next


def _bond(job, part, shell) -> dict | None:
    """Where a glued or taped part meets the wall of the half it goes into: {"d", "gap", "area", "points"}, the way
    with the most wall within `_BOND`, the points four spread over that patch. None where it meets no wall, and only
    what is drawn for it holds it."""
    import trimesh
    P, fi = trimesh.sample.sample_surface(part.mesh, 3000, seed=0)
    N = part.mesh.face_normals[fi]
    ts = np.arange(0.0, _BOND + 0.01, 0.1)
    best = None
    for name in ("-x", "+x", "-y", "+y", "-z", "+z"):
        d = _vec(name)
        Q = P[N @ d > 0.7]
        if not len(Q):
            continue
        S = np.asarray(shell.solid((Q[:, None, :] + ts[None, :, None] * d).reshape(-1, 3))).reshape(len(Q), -1)
        # wall behind the glue, not the lip of a window it looks out of
        hit = (S < 0.0).any(axis=1)
        area = float(part.mesh.area) * hit.sum() / len(P)
        if hit.sum() >= 8 and (best is None or area > best["area"]):
            H = Q[hit]
            u, v = _vec("+y" if name[1] == "x" else "+x"), _vec("+y" if name[1] == "z" else "+z")
            c = H - H.mean(axis=0)
            pts = [H[int(np.argmax(c @ (a * u + b * v)))] for a in (-1, 1) for b in (-1, 1)]
            best = {"d": d, "gap": round(float(ts[np.argmax(S[hit] < 0.0, axis=1)].min()), 2), "area": area, "points": pts}
    return best


def _tapes(job, part, shell, drop) -> bool:
    """Whether tape on the wall it lies against holds the part in its worst drop, with the goal's safety (`TAPE`)."""
    bond = _bond(job, part, shell)
    return bool(bond) and part.mass * 9.81 * max(drop.values()) * job.sf <= TAPE * bond["area"]


def _land(job, view, part, drop) -> dict | None:
    """A raised floor under a part that stands clear of the wall it goes in toward, as large as the tape needs to hold it
    in its worst drop (`TAPE`) and in the middle of it: its own outline, smaller. None where the wall under it is not
    whole, something else is there, or the process sinks over so thick a place (moulding)."""
    import manifold3d as m3d
    import shapely.geometry as sg
    from shapely import affinity
    whole = sg.Polygon(_outline(part.mesh, view.R))
    need = part.mass * 9.81 * max(drop.values()) * job.sf / TAPE
    if job.process == "moulding" or need > whole.area:
        return None
    lo = float((part.mesh.vertices @ view.up).min())
    c = view.local(part.com)[:2]
    k = math.sqrt(need / whole.area)
    area = affinity.scale(whole, k, k, origin=(float(c[0]), float(c[1]))).intersection(whole)
    a, b, x, y = area.bounds
    q = np.array([(u, v) for u in np.linspace(a, x, 9) for v in np.linspace(b, y, 9) if area.buffer(1e-6).contains(sg.Point(u, v))])
    f, there = view.floor(q, np.full(len(q), lo))
    glue = 0.2                                         # (as `_pocket`)
    if area.geom_type != "Polygon" or area.area < 0.95 * need or not there.all() or lo - f.max() < glue:
        return None
    P = np.vstack([np.column_stack([q, f * (1 - h) + (lo - glue) * h]) for h in (0.1, 0.5, 1.0)])
    if (view.read(view.others(part.id), P) < CLEAR).any():
        return None
    base = float(f.min()) - 0.3
    ring = np.asarray(sg.polygon.orient(area, 1.0).exterior.coords)[:-1]
    man = m3d.Manifold.extrude(m3d.CrossSection([ring]), lo - glue - base).translate((0.0, 0.0, base))
    m = q - q.mean(axis=0)
    r, top = 0.5 * (x - a), lo - glue
    return {"part": part.id, "shell": view.shell.id, "kind": "land", "p": np.array([0.5 * (a + x), 0.5 * (b + y)]), "n": np.array([1.0, 0.0]),
            "poly": np.array([[-r, base], [r, base], [r, top], [-r, top]]), "width": y - b, "t": min(x - a, y - b), "w": x - a,
            "H": lo - glue - float(f.mean()), "gap": {"drawn": glue, "built": glue}, "pts": view.world(P), "contacts": [], "checks": [],
            "bond": {"d": -view.up, "gap": glue, "area": float(area.area), "points": [
                view.world(np.append(q[int(np.argmax(m @ np.array([u, v])))], lo)) for u in (-1, 1) for v in (-1, 1)]},
            "solid": man.transform(np.hstack([view.R.T, np.zeros((3, 1))]))}


def _side_pad(job, view, part, d=None) -> dict | None:
    """A pad on the side wall behind a flat face that stands along it (a coin motor on its edge, 0.5 to 0.9 mm off a
    pendant's round wall): the wall's own curve met the motor on one line, and it swung about that. The pad is all of that
    face its half has wall behind and nothing else in front of, flat, the fit's play off the part. None further off than two
    walls (assumed: past that it is a post), or where the process sinks over it or cannot draw it (moulding). d: only behind
    a face that looks that way, clear of the part's own way in (a button's flange, whose stem comes in past the pad)."""
    import manifold3d as m3d
    import shapely
    import shapely.geometry as sg
    from scipy.ndimage import binary_opening, label
    from shapely.ops import unary_union
    if job.process == "moulding":
        return None
    best, h = None, 0.2
    # each flat by itself: a motor's leads leave it on a step, a second flat that faces the same way
    F = np.round(part.mesh.face_normals, 2)
    F = np.column_stack([F, np.round((part.mesh.triangles_center * F).sum(axis=1), 1)])
    for key in np.unique(F[np.abs(F[:, :3] @ view.up) < 0.1], axis=0):
        n = key[:3] / np.linalg.norm(key[:3])
        if d is not None and n @ d < 0.95:
            continue
        u = np.cross(view.up, n)
        u /= np.linalg.norm(u)
        R = np.stack([u, np.cross(n, u), n])                     # local = R world
        T = part.mesh.triangles[(F == key).all(axis=1)] @ R.T
        level = float(T[:, :, 2].max())
        face = unary_union([sg.Polygon(t[:, :2]) for t in T])
        if face.area < (3 * job.t) ** 2:
            continue
        if d is not None:
            # (a wall wider all round: what laps a hole by less than the process forms is still a step of its wall)
            face = face.buffer(job.t, join_style=2)
        a, b, c, e = face.bounds
        G = np.stack(np.meshgrid(np.arange(a, c + h, h), np.arange(b, e + h, h), indexing="ij"), -1)
        q = G.reshape(-1, 2)
        gap = job.gap(part, n, float(np.ptp(part.mesh.vertices @ n)))
        ts = np.arange(0.0, 2.0 * job.skin + 0.05, 0.1)
        W = np.column_stack([np.repeat(q, len(ts), axis=0), level + np.tile(ts, len(q))]) @ R
        # (a flange that lies across the seam gets half of its face from each half: neither past it)
        wall = (view.read(view.solid, view.local(W)) < (0.0 if d is None else -0.5 * h)).reshape(len(q), -1)
        far = np.where(wall.any(axis=1), ts[np.argmax(wall, axis=1)], np.inf)
        near = (view.read(view.others(part.id), view.local(W)) < CLEAR).reshape(len(q), -1) & (ts[None, :] <= far[:, None])
        on = shapely.contains_xy(face, q[:, 0], q[:, 1]) & np.isfinite(far) & (far >= gap["drawn"]) & ~near.any(axis=1)
        on &= ~view.shell.loses(W).reshape(len(q), -1)[:, ts <= gap["drawn"] + 0.1].any(axis=1)
        if d is not None:
            # (in it, not near it: the hole's own wall, which the pad stands on, keeps the stem's room)
            own = view.read(view.way(part.id), view.local(W)).reshape(len(q), -1) < 0.0
            on &= ~(own & (ts[None, :] >= gap["drawn"]) & (ts[None, :] <= far[:, None])).any(axis=1)
        w = max(int(math.ceil(0.5 * (job.t / h - 1.0) - 1e-6)), 1)      # no narrower than the process forms
        ball = np.hypot(*np.mgrid[-w:w + 1, -w:w + 1]) <= w
        tag, _n = label(binary_opening(np.pad(on.reshape(G.shape[:2]), w), ball)[w:-w, w:-w])
        if d is not None:
            tag = np.minimum(tag, 1)                            # (both sides of a stem, or the flange tips on the one)
        size = np.bincount(tag.ravel())
        size[0] = 0
        if size.any() and (best is None or size.max() > best[0]):
            cells = tag == size.argmax()
            best = (size.max(), G[cells], R, level, float(far.reshape(cells.shape)[cells].max()), gap)
    if best is None:
        return None
    _s, at, R, level, deep, gap = best
    e, g = 0.5 * h, gap["drawn"]
    # (each cell a hair wide of its own, or rounding leaves slits between them)
    area = unary_union([sg.box(x - e, y - e, x + e, y + e).buffer(1e-3) for x, y in at]).buffer(-e).buffer(e).simplify(0.1 * h)
    # (a slanted edge of cells is a stair: straightened by less than a cell, its corners rounded)
    area = area.simplify(0.8 * h).buffer(-h).buffer(2 * h).buffer(-h)
    if area.geom_type != "Polygon" and d is None:
        return None
    flat = m3d.CrossSection([np.asarray(c.coords)[:-1] for q in getattr(area, "geoms", [area]) for c in (q.exterior, *q.interiors)], m3d.FillRule.EvenOdd)
    man = m3d.Manifold.extrude(flat, deep - g + 0.3).translate((0.0, 0.0, level + g))
    rim = np.vstack([np.column_stack([at, np.full(len(at), level + z)]) for z in (g, 0.5 * (g + deep), deep)]) @ R
    L = view.local(rim)
    lo, hi = L.min(axis=0), L.max(axis=0)
    w, c = 0.5 * float(hi[0] - lo[0]), at - at.mean(axis=0)
    return {"part": part.id, "shell": view.shell.id, "kind": "pad", "p": 0.5 * (lo + hi)[:2], "n": np.array([1.0, 0.0]),
            "poly": np.array([[-w, lo[2]], [w, lo[2]], [w, hi[2]], [-w, hi[2]]]), "width": float(hi[1] - lo[1]), "t": 2 * w, "w": 2 * w,
            "H": deep - g, "gap": gap, "pts": rim, "checks": [], "face": {"cells": at, "R": R, "level": level, "h": h},
            "contacts": [{"p": np.append(at[int(np.argmax(c @ np.array([x, y])))], level) @ R, "d": R[2], "what": "stop",
                          "half": (0.5 * job.t,) * 3} for x in (-1, 1) for y in (-1, 1)],
            "solid": man.transform(np.hstack([R.T, np.zeros((3, 1))]))}


FOAM = {"thickness": 1.57, "cfd": 0.076, "set": 0.10,     # mm, MPa at a quarter squeezed, the share it does not spring back of it
        "what": "PORON 4701-40, 320 kg/m3: 76 kPa at 25%, compression set 10% at most",
        "from": "https://rogerscorp.com/elastomeric-material-solutions/poron-industrial-polyurethanes/poron-4701-40 (search extract)", "read": "2027-01-02"}
SQUEEZED = 0.5                      # the most a strip is squeezed, at the worst sizes: where the maker's curve of it ends


def foam_strip(held, a: float, tol: float) -> dict:
    """What a foam strip round a part does: {"gap": mm a side as made, "least", "most": squeezed at the worst sizes, "pressure": MPa it keeps at the
    least, its set taken off}. a, tol: +- mm of the seat's width and the part's; a strip each side halves what they add up to. Its push is
    read straight up to a quarter squeezed and on along that line, which a foam's own curve only ever rises above."""
    said = held if isinstance(held, dict) else {}
    T, cfd = float(said.get("thickness", FOAM["thickness"])), float(said.get("cfd", FOAM["cfd"]))
    e = 0.5 * math.hypot(a, tol)
    gap = T * (1.0 - SQUEEZED) + e
    least = (T - gap - e) / T
    return {"thickness": T, "cfd": cfd, "gap": gap, "least": least, "most": SQUEEZED, "pressure": cfd * max(least, 0.0) / 0.25 * (1.0 - FOAM["set"])}


def _collar(job, view, part, drop) -> dict | None:
    """The collar a part's foam strip is squeezed against, standing round it on the wall it goes in toward: a wall thick, and as tall as the strip
    needs to hold the part's weight in a knock, no lower than twice the strip's thickness (assumed: a narrower one rolls as the part goes in). None
    where it cannot go all the way round."""
    import manifold3d as m3d
    import shapely.geometry as sg

    from .joints import _row

    V = part.mesh.vertices @ view.R.T
    lo, hi = V[:, 2].min(), V[:, 2].max()
    size = float(np.ptp(V[:, :2], axis=0).max())
    g = job.gap(part, view.world(np.array([1.0, 0.0, 0.0])), size)
    strip = foam_strip(part.held_as, g["printed"], g["part"])
    if strip["pressure"] <= 0:
        return None
    off = strip["gap"] + g["drawn"] - g["built"]
    drawn = sg.Polygon(_outline(part.mesh, view.R))
    whole = drawn.convex_hull                           # a strip pulled round it goes straight past a notch, and presses only where it lies on
    on = whole.exterior.intersection(drawn.exterior.buffer(0.02)).length
    ring = whole.buffer(off + 0.5 * job.t, join_style=2).exterior
    n = max(int(ring.length / 0.4), 12)
    P = np.array([ring.interpolate(q).coords[0] for q in np.arange(n) * ring.length / n])
    f, there = view.floor(P, np.full(n, 0.5 * (lo + hi)))
    need = part.mass * 9.81 * max([_KNOCK_G, *drop.values()]) * job.sf
    tall = max(need / (FRICTION * strip["pressure"] * on), 2 * strip["thickness"])
    foot = float(np.median(f))
    top = foot + tall
    if not there.all() or top > hi:
        return None
    z = np.linspace(foot + 0.1, top, 4)
    pts = np.column_stack([np.repeat(P, len(z), axis=0), np.tile(z, n)])
    if (view.read(view.others(part.id), pts) < CLEAR).any() or view.shell.loses(view.world(pts)).any():
        return None
    hole, out = (sg.polygon.orient(whole.buffer(off + q, join_style=2), 1.0) for q in (0.0, job.t))
    base = float(f.min()) - 0.3
    flat = m3d.CrossSection([np.asarray(q.exterior.coords)[:-1] for q in (out, hole)], m3d.FillRule.EvenOdd)
    man = m3d.Manifold.extrude(flat, top - base).translate((0.0, 0.0, base))
    a, b, c, d = out.bounds
    r = 0.5 * (c - a)
    # the strip at its tightest pushes the collar out: a straight side of it stands like a wall, with no help from its ends
    push = _row("foot-bending", 3 * strip["cfd"] / 0.25 * SQUEEZED * tall ** 2 / job.t ** 2, job.allow(view.up) * job.sf,
                basis="cantilever from the wall, the squeezed strip's push", target=job.sf)
    strip = {**{k: round(v, 4) for k, v in strip.items()}, "gap": round(off, 3), "width": round(tall, 2), "length": round(whole.length, 1),
             "holdsN": round(FRICTION * strip["pressure"] * on * tall, 2), "needsN": round(need, 2), "source": FOAM["from"]}
    return {"part": part.id, "shell": view.shell.id, "kind": "pocket", "p": np.array([0.5 * (a + c), 0.5 * (b + d)]), "n": np.array([1.0, 0.0]),
            "poly": np.array([[-r, base], [r, base], [r, top], [-r, top]]), "width": d - b, "t": job.t, "w": round(tall, 2),
            "gap": {**g, "drawn": off}, "pts": view.world(pts), "contacts": [], "checks": [push], "bond": None, "foam": strip,
            "solid": man.transform(np.hstack([view.R.T, np.zeros((3, 1))]))}


THIN_TAPE = (0.3, 0.69)             # mm, MPa: 3M VHB 5909, foam tape for small electronics: overlap shear and straight pull, both 690 kPa
#                                     https://multimedia.3m.com/mws/media/2366672O/3m-vhb-tape-5909.pdf (read 2026-12-31)


def _stuck_on(job, part, pad) -> dict | None:
    """What fills the play in front of a `_side_pad` and holds the part to it, as a `bond`: thin tape where that play is
    no wider and it is strong enough, else epoxy (stock.py's strength on this plastic and a steel can; assumed to fill
    0.3 mm as it does its 0.15), else None. It carries every drop alone, with the goal's safety: the pull, and the peel of
    a load that passes beside it, as bending over the area. (The stops round it stand clear of it and are not counted.
    A pendant's motor of 0.4 g asks 0.87 MPa of 11 mm2: tape has 0.69.)"""
    from .stock import adhesive, stock_material
    glue = None
    try:
        glue = adhesive("epoxy", str(job.material), stock_material("304"))
    except (KeyError, ValueError):
        pass                                             # (no published strength on this plastic)
    at, R, level, h = (pad["face"][k] for k in ("cells", "R", "level", "h"))
    mid, com, area = at.mean(axis=0), R @ np.asarray(part.com, float), len(at) * h * h
    c, arm = at - mid, np.append(com[:2] - mid, com[2] - level - pad["gap"]["drawn"])
    I = c.T @ c * h * h + np.eye(2) * area * h * h / 12
    worst = 0.0
    for name, g in part.g.items():
        F = R @ _vec(name) * part.mass * 9.81 * g * job.sf
        M = np.cross(arm, F)                             # about the pad's middle
        pull = max(-F[2], 0.0) / area + float((np.abs(c) + 0.5 * h).max(axis=0) @ np.abs(np.linalg.solve(I, np.array([-M[1], M[0]]))))
        worst = max(worst, pull, float(np.hypot(*F[:2])) / area)
    by = "tape" if pad["gap"]["drawn"] <= THIN_TAPE[0] + 1e-6 and worst <= THIN_TAPE[1] else \
        "glue" if glue and worst <= min(glue["strength"], glue["tension"]) else None
    return by and {"by": by, "d": R[2], "gap": pad["gap"]["drawn"], "area": area, "stress": worst / job.sf, "points": [q["p"] for q in pad["contacts"]]}


def _slot_behind(job, view, others, P, N, keep, foot, top) -> list:
    """What fills the slot between a rim and the side wall it runs along, where that is narrower than the rim is thick: powder
    stays in it (`interiorstandard.slots`). [(loop, height)]: run by run of the rim's stations `P` (`N` outward), from the
    middle of the rim into the wall, up to where the wall has curved far enough away. A band pod's rim stood 0.75 mm off its side."""
    import shapely.geometry as sg
    reach, n = job.t + 0.1, len(P)
    r, z = np.arange(0.0, reach + 2.0 * job.t, 0.1), np.arange(float(foot[keep].min()), top + 1e-6, 0.1)
    R, Z = np.meshgrid(0.5 * job.t + r, z, indexing="ij")
    Q = np.column_stack([(P[:, None, None] + R[None, ..., None] * N[:, None, None]).reshape(-1, 2), np.tile(Z.ravel(), n)])
    wall = (view.read(view.solid, Q) < 0.0).reshape(n, len(r), len(z))
    free = ((view.read(others, Q) > CLEAR) & ~view.shell.loses(view.world(Q))).reshape(wall.shape)
    off = np.where(wall.any(axis=1), r[np.argmax(wall, axis=1)], np.inf)                  # (station, level): to the wall
    near = off < reach
    high = np.where(near.all(axis=1), len(z), np.argmin(near, axis=1))                    # levels up from the floor with it near
    on = keep & (high * 0.1 > 0.3) & free[:, r <= reach].all(axis=(1, 2)) & ((off[:, 0] > 0.05) | (high > 3))
    if not on.any():
        return []
    k0 = 0 if on.all() else int(np.argmin(on))
    idx, out = (np.arange(n) + k0) % n, []
    for run in np.split(idx, np.nonzero(np.diff(on[idx].astype(int)))[0] + 1):
        if not on[run[0]] or len(run) < 3 or float(np.linalg.norm(P[run[-1]] - P[run[0]])) < 2 * job.t:
            continue
        lv = int(np.median(high[run]))                  # one height, and square ends: none where a corner takes the wall away
        ok = np.flatnonzero(high[run] >= lv - 2)
        run = run[ok[0]:ok[-1] + 1]
        far = np.array([min(off[i, min(lv, len(z)) - 1], reach + job.t) for i in run]) + 0.3
        ring = np.vstack([P[run], (P[run] + (0.5 * job.t + far)[:, None] * N[run])[::-1]])
        g = sg.Polygon(ring).buffer(0)
        for h in getattr(g, "geoms", [g]):
            if h.area > 0.1:
                out.append((np.asarray(sg.polygon.orient(h, 1.0).exterior.coords)[:-1], float(z[lv - 1])))
    return out


def _pocket(job, view, part, bond) -> dict | None:
    """The one rim round a part glued to the wall it goes in toward: its own outline, the fit's gap wider, a wall thick,
    standing on that wall. The glue carries the part, so the rim only says where it goes and keeps it there while the
    glue sets: as far up its side as the rim is thick, and no more than half (assumed). Where that wall only meets a
    corner of it (a magnet in the round of a pendant), the rim is filled up to the glue line under the part, so that it
    is glued over its whole face; not where it lies on a pad of its own (a foam one, `riders`), which nothing hard may
    stand beside under it. Left out where a neighbour, its
    way in or an opening is; None where neither what is left nor that neighbour stops it one of the four ways."""
    import shapely.geometry as sg
    from shapely.ops import unary_union

    V = part.mesh.vertices @ view.R.T
    lo, hi = V[:, 2].min(), V[:, 2].max()
    size = float(np.ptp(V[:, :2], axis=0).max())
    gap = job.gap(part, view.world(np.array([1.0, 0.0, 0.0])), size)
    top = float(lo + min(job.t, 0.5 * (hi - lo)))
    whole = sg.Polygon(_outline(part.mesh, view.R))
    pad, cell = None, 0.0
    if not bond or bond["d"] @ view.up > -0.7:
        # what lies under it: filled if all of it is wall, no further down than the part is wide
        a, b, c, d = whole.bounds
        q = np.array([(x, y) for x in np.linspace(a, c, 9) for y in np.linspace(b, d, 9) if whole.contains(sg.Point(x, y))])
        f, there = view.floor(q, np.full(len(q), lo))
        glue = bond["gap"] if bond and bond["gap"] else 0.2     # (0.2 mm of glue, as `_bond` finds between bought parts and walls)
        if not there.all() or lo - f.mean() > size or lo - f.min() < glue:
            return None
        P = np.vstack([np.column_stack([q, np.minimum(f * (1 - h) + (lo - glue) * h, lo - glue)]) for h in (0.0, 0.5, 1.0)])
        shut = ((view.read(view.others(part.id), P) < CLEAR) & (view.read(job.space.ext, P) < -job.skin + 0.05)).reshape(3, -1).any(axis=0)
        # (a corner of it that a neighbour's way in takes is left out, up to half the face, assumed: two of a pendant's four
        # magnets had 2 of 45 places in the board's way, and stood among five loose ribs instead of in a cup each)
        if shut.mean() > 0.5:
            return None
        cell = 0.5 * max(c - a, d - b) / 8
        taken = unary_union([sg.box(x - cell, y - cell, x + cell, y + cell) for x, y in q[shut]]).convex_hull
        q, f = q[~shut], f[~shut]
        c = q - q.mean(axis=0)
        pad = {"d": -view.up, "gap": glue, "area": float(whole.difference(taken).area), "floor": float(f.min()), "points": [
            view.world(np.append(q[int(np.argmax(c @ np.array([u, v])))], lo)) for u in (-1, 1) for v in (-1, 1)]}
        on = [sg.Polygon(_outline(m, view.R)) for m in part.riders if (m.vertices @ view.up).min() < lo - glue - CLEAR]
        on = [g for g in on if g.intersection(whole).area > 0.5 * g.area]
        if on:                                              # its own pad carries it, as large as that is
            pad.update(own=True, area=float(unary_union(on).intersection(whole).area))
    ring = whole.buffer(gap["drawn"] + 0.5 * job.t).exterior
    n = max(int(ring.length / 0.4), 12)
    s = np.arange(n) * ring.length / n
    P = np.array([ring.interpolate(q).coords[0] for q in s])
    T = np.array([ring.interpolate((q + 0.05) % ring.length).coords[0] for q in s]) - P
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.column_stack([T[:, 1], -T[:, 0]]) * (1.0 if ring.is_ccw else -1.0)
    ok, foot = np.ones(n, bool), np.full(n, top)
    others = view.others(part.id)
    for off in (-0.5 * job.t, 0.0, 0.5 * job.t):
        q = P + off * N
        f, there = view.floor(q, np.full(n, top))
        ok &= there
        foot = np.minimum(foot, f)
        for h in np.linspace(0.0, 1.0, 5):
            z = np.maximum(f, lo - 2.0) * (1 - h) + top * h
            Q = np.column_stack([q, z])
            ok &= (view.read(others, Q) > CLEAR) & ~view.shell.loses(view.world(Q))
            ok &= (z <= lo) | (view.read(view.way(part.id), Q) > min(gap["built"], CLEAR) - 0.6 * job.space.h)      # its own way in
    if not ok.any():
        return None
    # runs of it, none shorter than two walls
    if ok.all():
        lines, keep = [sg.LinearRing(P)], ok
    else:
        k0 = int(np.argmin(ok))
        idx = (np.arange(n) + k0) % n
        runs = [r for r in np.split(idx, np.nonzero(np.diff(ok[idx].astype(int)))[0] + 1) if ok[r[0]] and len(r) * ring.length / n >= 2 * job.t]
        if not runs:
            return None
        lines, keep = [sg.LineString(P[r]) for r in runs], np.isin(np.arange(n), np.concatenate(runs))
    for d in np.array([[1, 0], [-1, 0], [0, 1], [0, -1.0]]):
        if (N[keep] @ d).max() < 0.7 and not any(g <= 0.5 for _o, g in _touching(job, part, view.world(np.append(d, 0.0)))):
            return None                                # (a cell right beside it stops it that way, as `_report` reads it)
    area = unary_union([ln.buffer(0.5 * job.t, cap_style=2) for ln in lines])
    base = float(foot[keep].min()) - 0.3               # into the wall it stands on
    import manifold3d as m3d
    polys = [sg.polygon.orient(g, 1.0) for g in getattr(area, "geoms", [area])]
    flat = m3d.CrossSection([np.asarray(r.coords)[:-1] for g in polys for r in (g.exterior, *g.interiors)], m3d.FillRule.EvenOdd)
    man = m3d.Manifold.extrude(flat, top - base).translate((0.0, 0.0, base))
    if pad and not pad.get("own"):
        base = min(base, pad["floor"] - 0.3)
        # what fills the wall up under it stays clear of a neighbour that reaches as deep (a cell between its magnets)
        # or what rides on it (the cell on a pendant's board: the fill ran into it, and the cell stopped the board at no play)
        deep = [sg.Polygon(_outline(m, view.R)).buffer(max(CLEAR, job.gap(o, view.world(np.array([1.0, 0.0, 0.0])),
                                                                        float(np.ptp(m.vertices, axis=0).max()))["drawn"]))
                for o in job.parts.values() if o.id != part.id for m in (o.mesh, *o.riders)
                if (z := m.vertices @ view.up).min() < lo - pad["gap"] + CLEAR and z.max() > base]
        # (what is narrower than two walls in that neighbour's outline is not followed, and no thin tip is left beside it: a
        # board's own notches came out as teeth on a pendant's cups)
        deep = unary_union(deep).buffer(job.t).buffer(-job.t)
        if taken.difference(deep.buffer(2 * cell)).is_empty:
            taken = sg.Polygon()
        gone, r = deep.union(taken), 0.45 * job.t
        area, under = (g.difference(gone).buffer(-r).buffer(r) for g in (area, whole.buffer(gap["drawn"] + 0.1)))
        for g in (area, under):                        # (the rim's foot goes down with it)
            for h in [] if g.is_empty else getattr(g, "geoms", [g]):
                h = sg.polygon.orient(h, 1.0)
                sec = m3d.CrossSection([np.asarray(r.coords)[:-1] for r in (h.exterior, *h.interiors)], m3d.FillRule.EvenOdd)
                man = man + m3d.Manifold.extrude(sec, lo - pad["gap"] - base).translate((0.0, 0.0, base))
    for g, up in _slot_behind(job, view, others, P, N, keep, foot, top):
        man = man + m3d.Manifold.extrude(m3d.CrossSection([g]), up - base).translate((0.0, 0.0, base))
    a, b, c, d = area.bounds
    z = np.linspace(base + 0.3, top, 4)
    pts = np.column_stack([np.repeat(P[keep], len(z), axis=0), np.tile(z, int(keep.sum()))])
    r = 0.5 * (c - a)
    return {"part": part.id, "shell": view.shell.id, "kind": "pocket", "p": np.array([0.5 * (a + c), 0.5 * (b + d)]), "n": np.array([1.0, 0.0]),
            "poly": np.array([[-r, base], [r, base], [r, top], [-r, top]]), "width": d - b, "t": job.t, "w": round(top - base - 0.3, 2),
            "gap": gap, "pts": view.world(pts), "contacts": [], "checks": [], "bond": pad,
            "solid": man.transform(np.hstack([view.R.T, np.zeros((3, 1))]))}


# ---------------------------------------------------------------------------
# the whole product


def hold(exterior, parts: list, shells: list, skin: float, material, process: str | None = None, build=None,
         min_member: float = 1.0, safety: float = 2.0, drop: dict | None = None) -> dict:
    """Draw and size what holds every part.

    exterior: its shape (sdf, bounds). parts: [Part]; shells: [Shell], one,
    or the two halves of a split. drop: {face: G} the deceleration onto each
    face. Returns {"features": [...], "meshes": {(part, shell): manifold},
    "parts": {id: report}, "warnings": [...]}; a feature carries its solid,
    its contacts [{p, d, what}] and its checks."""
    import manifold3d as m3d

    drop = dict(drop or {}) or {f: _KNOCK_G for f in ("-x", "+x", "-y", "+y", "-z", "+z")}
    for p in parts:
        p.levels, p.pads = {}, {}
        p.g = drop
    job = _Job(exterior, parts, shells, skin, material, process, build, min_member, safety)
    # a clip and a neighbour's rib may want the same corner: where that
    # leaves a part free some way, the clips move along their edges
    best = None
    for off in (0.0, 3.0, -3.0, 6.0) if len(shells) == 1 else (0.0,):
        job.moving, job.fixed_pts, job.clip_off = np.zeros((0, 3)), {}, off
        for p in parts:
            p.pads = {}
        got = _place(job, parts, shells, drop)
        # (sideways only: along the way the shell opens, no rib was in it)
        free = sum(len([n for n in v["open"] if abs(_vec(n) @ shells[0].up) < 0.5]) for v in got[1].values())
        if best is None or free < best[0]:
            best = (free, *got, {p.id: getattr(p, "contacts", []) for p in parts})
        if not free:
            break
    _n, feats, report, warnings, cons = best
    for p in parts:
        p.contacts = cons[p.id]
    # (after every part's features are in: an arm keeps clear of them all)
    job.fixed_pts, job.moving = {}, np.zeros((0, 3))
    for f in feats:
        if f["kind"] in ("clip", "latch"):
            job.moving = np.vstack([job.moving, f["pts"]])
        else:
            job.fixed_pts[f["shell"]] = np.vstack([job.fixed_pts.get(f["shell"], np.zeros((0, 3))), f["pts"]])
    for i, f in enumerate(feats):
        for g in feats[i + 1:]:
            if (g["part"], g["shell"]) == (f["part"], f["shell"]) and _one_stop(job, job.views[f["shell"]], job.parts[f["part"]], f, g):
                job.fixed_pts[f["shell"]] = np.vstack([job.fixed_pts[f["shell"]], f["pts"], g["pts"]])
    for f in feats:
        if f.get("joined"):
            continue
        mates = [g["pts"] for g in feats if g is not f and g["shell"] == f["shell"] and g["kind"] not in ("clip", "latch")]
        # (one that needs arms, or a thicker plate, to take the push)
        got = _boss(job, job.views[f["shell"]], job.parts[f["part"]], f, mates) if f["kind"] == "press" \
            and _side_section(f) and _side_use(job, job.views[f["shell"]], f, {}) > 1.0 else None
        if got:
            f.update(got)
            job.fixed_pts[f["shell"]] = np.vstack([job.fixed_pts[f["shell"]], f["pts"]])
            continue
        row = _brace(job, job.views[f["shell"]], job.parts[f["part"]], f, mates)
        if row:
            f["side"] = row
    for p in parts:
        # a rib that would snap off, beside a part its tape holds, is better not drawn
        off = [f for f in feats if f["part"] == p.id and f.get("side") and not f["side"]["pass"]]
        glued = p.id in report and bool(report[p.id].get("tape"))
        if not (off or glued) or p.id not in report:
            continue
        home = next(s for s in shells if _half(s.id) == report[p.id]["shell"])
        # (or a motor its tape can hold instead: a pendant's disc of 0.4 g leaned on a 0.8 mm post that broke at 1 N)
        taped = p.taped
        p.taped = taped or (p.kind == "motor" and not p.held and _tapes(job, p, home, drop))
        kept = report[p.id]["stops"]
        # what stays may lean on a neighbour that is no cell: behind a room sensor's front board two posts stood sound and two,
        # 46 mm tall at the vents, took 0.04 of the knock, with the air sensor 0.4 mm off all along
        bodies = {f"part:{q.id}" for q in parts if q.kind not in CELLS and q.kind != "battery"} - {q["by"] for v in kept.values() for q in v}

        def without(gone):
            """The features left, and their report, or None where they do not hold it as well."""
            rest = [{**f} for f in feats if f["part"] == p.id and not any(f is g for g in gone)]
            was, r = p.contacts, _report(job, p, rest, drop, {}, home, [])
            # (without tape the others must do all it did: the same stops each way, none of them grown past its brace. A fifth
            # peg pressing on a Raspberry Pi broke at 0.06 of the knock, and four that take it held the board)
            if not r["open"] and not r["unbalanced"] and (p.taped or report[p.id].get("tape") or (
                    all({q["by"] for q in kept[k]} == {q["by"] for q in v if q["by"] not in bodies} for k, v in r["stops"].items())
                    and all(c["pass"] for f in rest for c in f.get("checks", []))
                    and all(any(f["solid"] is g["solid"] for g in feats) for f in rest))):
                return rest, r
            p.contacts = was
            return None
        got = without(off) if off else None
        gone = off if got else []
        for f in sorted(off, key=lambda f: f["side"]["sf"]) if not got and len(off) > 1 else []:
            now = without([*gone, f])
            if now:
                got, gone = now, [*gone, f]
        # nor does a motor its glue holds want a second rib, where it is as well held on the largest (a sliver 0.8 mm wide
        # stood beside a pendant's), or any beside the pad it is glued to
        stuck = any(f["part"] == p.id and f["kind"] == "pad" and f.get("bond") for f in feats)
        ribs = [f for f in feats if f["part"] == p.id and f["kind"] == "rib" and not any(f is g for g in gone)]
        for f in sorted(ribs, key=lambda f: f["solid"].volume())[:None if stuck else -1] if p.kind == "motor" and (glued or p.taped) else []:
            now = without([*gone, f])
            if now:
                got, gone = now, [*gone, f]
        if not got:
            p.taped = taped
            continue
        rest = iter(got[0])
        report[p.id] = got[1]
        feats = [next(rest) if f["part"] == p.id else f for f in feats if not any(f is g for g in gone)]
    for p in parts:
        if p.id not in report or report[p.id].get("caught") or p.kind in CELLS:       # (a pouch's edge is not left to the round of a wall)
            continue
        mine = [f for f in feats if f["part"] == p.id]
        idle = _never_reached(job, p, mine)
        if not idle:
            continue
        rest = [{**f} for f in mine if not any(f is g for g in idle)]
        home = next(s for s in shells if _half(s.id) == report[p.id]["shell"])
        was, r = p.contacts, _report(job, p, rest, drop, {}, home, [])

        def least(fs):
            return min((_met(c) for f in fs for c in f.get("checks", [])), default=9.0)
        if set(r["open"]) - set(report[p.id]["open"]) or any(x > report[p.id]["unbalanced"].get(k, 0.0) + 0.01 for k, x in r["unbalanced"].items()) \
                or least(rest) < min(1.0, least(mine)):
            p.contacts = was
            continue
        left, report[p.id] = iter(rest), r
        feats = [next(left) if f["part"] == p.id else f for f in feats if not any(f is g for g in idle)]
    for p in parts:
        weak = [f for f in feats if f["part"] == p.id and f.get("side") and not f["side"]["pass"]]
        if weak:
            warnings.append(f"{p.id}: {len(weak)} of what holds it would break off at {SIDE_PUSH:g} N sideways, with no room "
                            f"to make it stouter ({', '.join(f'{f['kind']} {f['side']['sf']}' for f in weak[:4])})")
    ext_m = job.solid_ext = exterior.to_manifold()
    _joined(job, feats)
    meshes = {}
    for f in feats:
        key = (f["part"], _half(f["shell"]))
        meshes[key] = f["solid"] if key not in meshes else meshes[key] + f["solid"]
    for k, m in meshes.items():
        meshes[k] = m ^ ext_m
    for i, f in enumerate(feats):
        f["id"] = f"{f['part']}-{f['kind']}-{sum(1 for g in feats[:i] if g['part'] == f['part'] and g['kind'] == f['kind']) + 1}"
    del m3d
    return {"features": feats, "meshes": meshes, "parts": report, "warnings": warnings, "job": job}


def _across(job, ov, part, feats, add, corners=False):
    """Stops from the other half for a sideways way the part's own half
    leaves open (the part goes in along it). corners: at the part's round
    corners, for a side that no stop on a straight of it could hold."""
    ring = _outline(part.mesh, ov.R, part.kind == "motor")
    edges = _edges(ring)
    whole = len(edges)
    edges, whole = (_corners(ring, edges, job.t), -1) if corners else (edges + _short_pieces(ring, edges), whole)
    stopped = [c["d"] for f in feats if f["part"] == part.id for c in f["contacts"]]
    for ei, ed in enumerate(edges):
        if ed["kind"] != "edge":
            continue
        d = ov.world(np.array([ed["n"][0], ed["n"][1], 0.0]))
        if ei <= whole:
            # (all the short pieces of a side that is still open once its edges are done: one stop at a corner lets it turn)
            stopped = [c["d"] for f in feats if f["part"] == part.id for c in f["contacts"]]
        sides = [ov.world(np.append(n, 0.0)) for n in ed.get("sides") or [ed["n"]]]
        if all(any(c @ q > (0.6 if corners else 0.7) for c in stopped) for q in sides):
            continue
        # (a corner's stop takes a drop onto either side at 45 degrees, on its own)
        N = max(part.mass * 9.81 * part.g.get(_axis_name(q), _KNOCK_G) / float(q @ d) for q in sides)
        got = []
        mates = [f for f in feats if f["part"] == part.id and f["kind"] == "rib" and f["shell"] == ov.shell.id]

        def tried(s, w, firm, t, slide):
            """(the least margin, the stop) at the nearest place that takes one, or None."""
            f, _why = _try_near(job, ov, part, ed, s, w, slide=slide, taken=[g["at_s"] for g in got], beside=mates,  # noqa: B023
                                make=lambda j, v, q, p_, n_, w_: _rib(j, v, q, p_, n_, w_, seat=False, t=t, under=True), firm=firm)
            if f is None or any(k != ov.shell.id and not _clear_of(f["pts"], q, 0.6) for k, q in job.fixed_pts.items()):
                return None
            f["edge"], f["firm"], f["peak"] = ei, firm, {"seat": 0.0, "stop": N}  # noqa: B023
            f["checks"] = _rib_checks(job, ov, f, 0.0, N)  # noqa: B023
            return min([_met(r) for r in f["checks"]] or [9.0]), f
        for s in stations(ed["L"], 1 if ed["L"] < 8 * job.t else 2, job.t):
            best = None
            # (beside the openings before between them)
            for firm, w in [(q, w) for q in ((True, False) if ov.shell.ports else (False,)) for w in (12.0, 8.0, 5.0, 3.0, job.t)]:
                if best is not None and best[1]["firm"] and not firm and best[0] >= 0.5:
                    break
                now = tried(s, w, firm, None, 0.3 * ed["L"])
                if now is not None and (best is None or now[0] > best[0]):
                    best = now
                if now is not None and now[0] >= 1.0:
                    break
            if best is not None and best[0] < 1.0 and (corners or best[1]["low"] == "under"):
                # one that steps back under the other half's wall, or bears on a corner, is helped by no depth: thicker, wherever along the edge
                # there is room for that
                for t, w in [(k * job.t, w) for k in (1.5, 2.0, 2.5, 3.0) for w in (8.0, 5.0)]:
                    now = tried(s, w, best[1]["firm"], t, ed["L"])
                    if now is not None and now[0] > best[0]:
                        best = now
                    if best[0] >= 1.0:
                        break
            # one that would snap off in the first drop holds nothing
            if best is not None and best[0] >= 0.5:
                got.append(best[1])
        add(ov, got, _rib_contacts)


def _place(job, parts, shells, drop):
    """One pass over the parts: (features, report, warnings)."""
    todo, job.lined = [p for p in parts if p.holds and not p.external], {}
    feats, warnings, why = [], [], {}
    home_of = {p.id: next((s for s in shells if p.id in s.home), shells[0]) for p in todo}
    if len(shells) == 1:
        # an upright round part's arms first: they stand only round it, where a driver's posts, 30 mm from its middle, can move
        todo.sort(key=lambda p: bool(p.held or not _round(p, job.views[home_of[p.id].id])
                                     or _touching(job, p, job.views[home_of[p.id].id].up, 1.6)))

    def add(view, got, contacts):
        for f in got:
            f["contacts"] = contacts(view, f)
            _no_step(view, job.parts[f["part"]], f)
            f["contacts"] = f["contacts"] if isinstance(f["contacts"], list) else [f["contacts"]]
            f["solid"] = _clip_solid(view, f) if f["kind"] == "clip" else _prism(view, f["p"], f["n"], f["poly"], f["width"])
            if f["solid"] is None:
                continue
            if f["kind"] not in ("clip", "latch"):
                _to_lip(job, view, job.parts[f["part"]], f)
            feats.append(f)
            if f["kind"] == "rib":
                job.lined.setdefault(view.shell.id, []).append(f)
            if f["kind"] in ("clip", "latch"):
                job.moving = np.vstack([job.moving, f["pts"]])
            else:
                job.fixed_pts[view.shell.id] = np.vstack([job.fixed_pts.get(view.shell.id, np.zeros((0, 3))), f["pts"]])

    caught = {}                                 # part -> what the product itself and its neighbours do for it
    for p in todo:
        p.taped = False
        if p.through and not p.held:
            # a button whose hole stops its stem and whose flange and switch stop the rest: posts round it would only stand
            # further off than the hole does (a watch's three, 0.67 mm to the hole's 0.14 to 0.50, on ten posts)
            r = _report(job, p, [], drop, {}, home_of[p.id], [])
            if not r["open"] and not r["unbalanced"] and not any(q["by"].startswith("pad:") for v in r["stops"].values() for q in v):
                # one whose flange is further off the wall than a stop would be drawn gets a face there on
                # that wall (a watch's three slid 0.9 mm; on the maker's own its front stands 0.06 to 0.16 mm off each flange)
                pads = []
                for k, (q, *_more) in r["stops"].items():
                    d = _vec(k)
                    if q["by"] == "wall" and q["gap"] > max(0.5, job.gap(p, d, float(np.ptp(p.mesh.vertices @ d)), halves=2)["drawn"]):
                        pads += [f for v in job.views.values() if (f := _side_pad(job, v, p, d))]
                if pads:
                    now = _report(job, p, pads, drop, {}, home_of[p.id], [])
                    r, pads = (now, pads) if not now["open"] and not now["unbalanced"] else (r, [])
                feats += pads
                for f in pads:
                    job.fixed_pts[f["shell"]] = np.vstack([job.fixed_pts.get(f["shell"], np.zeros((0, 3))), f["pts"]])
                caught[p.id] = {**r, "caught": True, "note": "held by its own opening and the parts beside it: " + (
                    "a face on the wall behind its flange takes up its play" if pads else "nothing is drawn for it")}
                continue
        view = job.views[home_of[p.id].id]
        rim = _pocket(job, view, p, _bond(job, p, home_of[p.id])) if p.held in GLUED else \
            _collar(job, view, p, drop) if p.held == "foam" else None
        if p.held == "foam" and not rim:
            warnings.append(f"{p.id}: no collar goes round it on the wall for its foam strip")
        if rim:
            feats.append(rim)
            job.fixed_pts[view.shell.id] = np.vstack([job.fixed_pts.get(view.shell.id, np.zeros((0, 3))), rim["pts"]])
            why[p.id] = {}
            continue
        got, w_ = _home_ribs(job, view, p, drop)
        why[p.id] = {"ribs": w_}
        add(view, got, _rib_contacts)
        if len(shells) == 1 and not p.held:
            # before the next part's ribs: a clip has fewer places to go
            _springs(job, view, p, drop, feats, add, why[p.id])
    for p in todo:
        if p.id in caught:
            continue
        view = job.views[home_of[p.id].id]
        mine = [f for f in feats if f["part"] == p.id]
        if any(f["kind"] == "pocket" for f in mine):
            continue
        if len(shells) > 1 and not view.shell.front:
            other = next(s for s in shells if s.id != view.shell.id)
            ov = job.views[other.id]
            if p.kind == "battery":
                # a pouch cell with a board over it: taped to the floor it lies on, so that nothing hard need press its
                # edge. Foam up to the board would push on a soft cell all its life, harder as it swells
                near = min(((g, o) for o, g in _beside(job, p, view.up)), default=None)
                size = float((p.hi - p.lo) @ np.abs(view.up))
                if near and near[0] > job.gap(p, view.up, size)["drawn"]:
                    p.taped = _tapes(job, p, home_of[p.id], drop)
                    land = None if p.taped else _land(job, view, p, drop)
                    if land:
                        # (about as much material as posts down past the board to its edge: a puck, 440 mm3 for 510)
                        p.taped = True
                        feats.append(land)
                        job.fixed_pts[view.shell.id] = np.vstack([job.fixed_pts.get(view.shell.id, np.zeros((0, 3))), land["pts"]])
                if p.taped:
                    _across(job, ov, p, feats, add)
                    continue
            got, w_ = _press_ribs(job, ov, p, view, mine, drop)
            why[p.id]["press"] = w_
            cs = [_press_contact(ov, g) for g in got]
            F = p.mass * 9.81 * drop.get(_axis_name(view.up), _KNOCK_G) * view.up
            r = reactions([c for f in mine for c in f["contacts"]] + cs, F, p.com)
            f0 = r["f"][len(r["f"]) - len(cs):]
            # the far end left free: the presses there would lever it
            lever = bool(got) and not p.held and (r["left"] > 0.05 or f0.max() > 1.05 * np.linalg.norm(F))
            if lever:
                far = p.com + 2 * (p.com - np.mean([c["p"] for c in cs], axis=0))
                _springs(job, view, p, drop, feats, add, why[p.id], far=view.local(far)[:2])
                mine = [f for f in feats if f["part"] == p.id]
                r = reactions([c for f in mine for c in f["contacts"]] + cs, F, p.com)
                f0 = r["f"][len(r["f"]) - len(cs):]
            if lever and (r["left"] > 0.05 or f0.max() > 1.05 * np.linalg.norm(F)):
                # nothing printed reaches it: foam between it and its neighbour
                near = _beside(job, p, view.up)
                pad = _pad(job, p, view.up, min(near, key=lambda x: x[1])[1], min(near, key=lambda x: x[1])[0], drop) \
                    if near else None
                if pad:
                    p.pads[_axis_name(view.up)] = pad
                    more_ = [{"p": q, "d": view.up} for q in _patch(job, p, view.up, pad["by"].split(":")[1])]
                    r = reactions([c for f in mine for c in f["contacts"]] + more_ + cs, F, p.com)
                    f0 = r["f"][len(r["f"]) - len(cs):]
            def pressed(gs):
                """These presses made strong enough for what each gets, and the least margin."""
                cs_ = [_press_contact(ov, g) for g in gs]
                more = [{"p": q, "d": view.up} for q in _patch(job, p, view.up, p.pads[_axis_name(view.up)]["by"].split(":")[1])] \
                    if _axis_name(view.up) in p.pads else []
                r_ = reactions([c for f in mine for c in f["contacts"]] + more + cs_, F, p.com)
                fs = r_["f"][len(r_["f"]) - len(cs_):]
                gs = [{**_grow_press(job, ov, p, g, float(x)), "edge": g["edge"]} for g, x in zip(gs, fs)]
                low = [min(_met(q) for q in _press_checks(job, ov, g, float(x))) if x > 1e-6 else 9.0
                       for g, x in zip(gs, fs)]
                return gs, low, r_["left"]
            grown, low, left = pressed(got)
            while len(got) > 2 and min(low) < 1.0:
                # as with the ribs: one that cannot carry its share is left
                # out where the others hold the part and are stronger for it
                rest = [g for i, g in enumerate(got) if i != int(np.argmin(low))]
                g2, low2, left2 = pressed(rest)
                if left2 > max(0.05, left + 0.01) or min(low2) <= min(low):
                    break
                got, grown, low, left = rest, g2, low2, left2
            add(ov, grown, _press_contact)
            _across(job, ov, p, feats, add)
            for v in (view, ov):
                _across(job, v, p, feats, add, corners=True)
        if p.held or p.taped or len(shells) == 1:
            continue
        def kept():
            return any(c["d"] @ view.up > 0.7 for f in feats if f["part"] == p.id for c in f["contacts"])
        if not kept():
            _springs(job, view, p, drop, feats, add, why[p.id])
            # a motor under a wall with a part between it and the other half, too thin for a hook to bend beside it:
            # it goes on tape, the maker's own way for coin motors
            # (https://www.precisionmicrodrives.com/content/ab-006-mechanical-mounting-for-vibration-motors-to-pcbs/)
            p.taped = p.kind == "motor" and not kept()
    report = {}
    for p in todo:
        if p.id in caught:
            report[p.id] = caught[p.id]
            continue
        mine, said = [f for f in feats if f["part"] == p.id], []
        r = _report(job, p, mine, drop, why[p.id], home_of[p.id], said)
        rocks = p.kind == "motor" and not p.held and _swings(p, home_of[p.id].up)
        pad, lies = None, _bond(job, p, home_of[p.id]) if p.taped and p.kind == "motor" else None
        if (r["unbalanced"] or r["open"] or rocks or lies) and p.kind == "motor" and not p.held and not home_of[p.id].front:
            pad = _side_pad(job, job.views[home_of[p.id].id], p)
            if pad:
                pad["bond"] = _stuck_on(job, p, pad)
            if lies and not (pad and pad["bond"] and pad["bond"]["area"] > 2 * lies["area"]):
                pad = None                             # (the tape has as much to hold by; twice: assumed, for what the pad costs)
        if (r["unbalanced"] or rocks) and p.kind == "motor" and not p.held and not p.taped and not (pad and pad["bond"]) \
                and _tapes(job, p, home_of[p.id], drop):
            # stopped every way, but by ribs that stand on one side of its middle: it tips off them (a pendant's disc
            # had a cell on its other side and no room for a rib there). Tape on the face that lies against the wall
            p.taped, said = True, []
            r = _report(job, p, mine, drop, why[p.id], home_of[p.id], said)
        elif pad:
            was, now = p.contacts, []
            # stuck to it where that holds: beside a pendant's cell nothing printed fits on its other side, and between
            # stops a millimetre apart it rocked 1.4 mm
            p.taped = bool(pad["bond"])
            r2 = _report(job, p, mine + [pad], drop, why[p.id], home_of[p.id], now)
            still = rocks and not p.taped and _swings(p, home_of[p.id].up)
            # (or where its tape met the round of a wall on a line: 2.4 mm2 of a pendant's motor, where the pad has 13)
            if (len(r2["open"]), sum(r2["unbalanced"].values()), still) < (len(r["open"]), sum(r["unbalanced"].values()), rocks or bool(lies)):
                r, said = r2, now
                feats.append(pad)
                job.fixed_pts[pad["shell"]] = np.vstack([job.fixed_pts.get(pad["shell"], np.zeros((0, 3))), pad["pts"]])
            else:
                p.contacts, p.taped = was, bool(lies)
        if (r["unbalanced"] or r["open"]) and not p.held and not p.taped and p.kind != "motor" and p.kind not in CELLS \
                and _under(job, p, feats, shells, drop, add, [c for _f, c in p.contacts]):
            mine, said = [f for f in feats if f["part"] == p.id], []
            r = _report(job, p, mine, drop, why[p.id], home_of[p.id], said)
        report[p.id] = r
        warnings += said
        if rocks and not p.taped and not r["unbalanced"] and not r["open"]:
            warnings.append(f"{p.id}: one place stops it up and one down, each to one side of its middle, so it can rock between its "
                            "side stops. Declare what holds it (held: tape, glue, ...)")
        if r["unbalanced"] and not r["open"]:
            worst = max(r["unbalanced"], key=r["unbalanced"].get)
            warnings.append(f"{p.id}: what holds it stands on one side of its middle, so it tips in {worst} "
                            f"({100 * r['unbalanced'][worst]:.0f}% of the load finds no stop). Declare what holds it (held: tape, screw, ...)")
    return feats, report, warnings


def _springs(job, view, part, drop, feats, add, why, far=None):
    """Clips against coming back up and a latch against sliding back, where
    nothing already stops it. far: the end the other half cannot reach,
    which is where the clips are wanted."""
    from .motion import _is_turn
    edges = _edges(_outline(part.mesh, view.R, part.kind == "motor"))
    legs = part.legs or []
    first = None if not legs or _is_turn(legs[0]) else np.asarray(legs[0][0], float)
    up_N = part.mass * 9.81 * max([g for f, g in drop.items() if _vec(f) @ view.up > 0.7] or [_KNOCK_G])
    stopped = far is None and bool(_touching(job, part, view.up, 1.6))
    if not stopped:
        got = _arms_round(job, view, part, feats, drop, why) if _round(part, view) else []
        for g in got:
            g["edge"] = 0
            add(view, [g], _clip_contact)
        order = sorted(range(len(edges)), key=lambda i: -edges[i]["L"]) if not got else []
        for i in order:
            ed = edges[i]
            S = (np.arange(2) + 0.25) * ed["L"] / 2
            if ed["kind"] == "edge":
                # beside the centre of mass, or as near the far end as it goes
                to = far if far is not None else view.local(part.com)[:2]
                S = [float(np.clip((to - ed["p"]) @ ed["t"] + job.clip_off * np.sign(ed["t"] @ np.ones(2)), 0.1 * ed["L"], 0.9 * ed["L"]))]
            for s in S:
                g, w_ = _try_near(job, view, part, ed, s, 5.0, slide=0.45 * ed["L"], make=_clip)
                for b in (6.5, 8.0, 10.0):
                    if g is None or all(r["pass"] for r in _clip_checks(job, view, g, 0.55 * up_N)):
                        break
                    g2, _ = _clip(job, view, part, g["p"], g["n"], b)
                    if g2 is not None:
                        g = {**g2, "at_s": g["at_s"]}
                if g is None:
                    why.setdefault("clips", []).append(w_)
                    continue
                g["edge"] = i
                got.append(g)
                add(view, [g], _clip_contact)
            if len(got) >= 2 and _opposed(got):
                cs = [c for f in feats if f["part"] == part.id for c in f["contacts"]]
                if len(got) >= 4 or reactions(cs, up_N * view.up, part.com)["left"] <= 0.05:
                    break
        for g in got:
            g["checks"] = _clip_checks(job, view, g, up_N / max(len(got), 1))
    if first is not None and abs(float(first @ view.up)) < 0.3:
        n2 = view.local(first)[:2]
        held = any(c["d"] @ first > 0.7 for f in feats if f["part"] == part.id for c in f["contacts"])
        if not held:
            N = part.mass * 9.81 * drop.get(_axis_name(first), _KNOCK_G)
            N = max([N] + [float(np.asarray(ld["force"]) @ first) for ld in part.loads])
            for ed in edges:
                if ed["kind"] == "edge" and ed["n"] @ n2 < 0.9:
                    continue
                s0 = 0.5 * ed["L"]
                def make(job_, view_, part_, p_, n_, b_):
                    return _latch(job_, view_, part_, p_, n_, b_, back=N)
                for b in (6.0, 9.0, 12.0):
                    g, w_ = _try_near(job, view, part, ed, s0, b, slide=0.3 * ed["L"], make=make)
                    if g is None or all(r["pass"] for r in _latch_checks(job, view, g, N)):
                        break
                if g is None:
                    why.setdefault("latch", []).append(w_)
                    continue
                g["edge"] = edges.index(ed) if ed["kind"] != "edge" else [e_ is ed for e_ in edges].index(True)
                g["checks"] = _latch_checks(job, view, g, N)
                add(view, [g], _latch_contact)
                break
            else:
                # no room for a finger behind it along its slide: one at each trailing corner, beside it
                rear = max((e_ for e_ in edges if e_["kind"] == "edge"), key=lambda e_: float(e_["n"] @ n2), default=None)
                sides = [e_ for e_ in edges if e_["kind"] == "edge" and abs(float(e_["n"] @ n2)) < 0.1] \
                    if rear is not None and float(rear["n"] @ n2) > 0.99 else []
                got = []
                for ed in sides:
                    g, w_ = _corner_latch(job, view, part, ed, rear, n2 / np.linalg.norm(n2), N / 2)
                    if g is None:
                        why.setdefault("latch", []).append(w_)
                    else:
                        g["edge"] = [e_ is ed for e_ in edges].index(True)
                        got.append(g)
                # (one alone would turn the part round it, against ribs that were sized without that)
                if _opposed(got):
                    add(view, got, _latch_contact)
    _grow_clips(job, view, part, drop, feats)


def _grow_clips(job, view, part, drop, feats):
    """Each clip wide enough for what it gets in any load, where its room allows. They were sized for a knock upward alone; a
    speaker's amp board dropped on its side rolls up into them, 15 N to the knock's 0.3, and they read 1.0 of 1.5 (#196)."""
    mine = [f for f in feats if f["part"] == part.id]
    clips = [f for f in mine if f["kind"] == "clip"]
    for _ in range(3):
        cs = [(f, c) for f in mine for c in f["contacts"]]
        peak = {id(f): 0.0 for f in clips}
        for _nm, F, at in _loads_of(job, part, drop):
            r = reactions([c for _f, c in cs], F, at, mu=FRICTION)
            for (f, _c), x in zip(cs, r["f"]):
                if id(f) in peak:
                    peak[id(f)] = max(peak[id(f)], float(x))
        moved = False
        for f in clips:
            f["checks"] = _clip_checks(job, view, f, peak[id(f)])
            for b in (6.5, 8.0, 10.0):
                if all(q["pass"] for q in f["checks"]):
                    break
                g = _clip(job, view, part, f["p"], f["n"], b, f.get("back"), **({"t": f["t"], "lower": f["lower"]} if f.get("R") else {}))[0] if b > f["width"] + 0.05 else None
                solid = _clip_solid(view, g) if g else None
                if solid is None:
                    continue
                f.update(g, solid=solid, contacts=[_clip_contact(view, g)], checks=_clip_checks(job, view, g, peak[id(f)]))
                job.moving = np.vstack([job.moving, g["pts"]])
                moved = True
        if not moved:
            return


def _pad(job, part, d, gap, other, drop):
    """A foam pad squeezed between two parts, where nothing printed can
    reach: its free thickness for a 25% squeeze, and the stress it must
    carry there, which is what to buy it by."""
    P = np.vstack([part.lo, part.hi])
    k = int(np.argmax(np.abs(d)))
    o = job.parts[other]
    a = [min(part.hi[i], o.hi[i]) - max(part.lo[i], o.lo[i]) for i in range(3) if i != k]
    A = max(a[0], 0.0) * max(a[1], 0.0)
    if A < 20.0 or P is None:
        return None
    N = part.mass * 9.81 * max([g for f, g in drop.items() if _vec(f) @ d > 0.7] or [_KNOCK_G])
    return {"by": f"pad:{other}", "gap": 0.0, "space": round(gap, 2), "freeThickness": round(gap / 0.75, 1),
            "area": round(A), "kPaAtQuarterSqueeze": round(1000 * N / A, 1)}


def _patch(job, part, d, other):
    """The corners of where another part covers this one, on its side d."""
    o, k = job.parts[other], int(np.argmax(np.abs(d)))
    ij = [i for i in range(3) if i != k]
    lo = [max(part.lo[i], o.lo[i]) for i in ij]
    hi = [min(part.hi[i], o.hi[i]) for i in ij]
    out = []
    for u in (0.15, 0.85):
        for v in (0.15, 0.85):
            q = np.zeros(3)
            q[k] = part.hi[k] if d[k] > 0 else part.lo[k]
            q[ij[0]], q[ij[1]] = lo[0] + u * (hi[0] - lo[0]), lo[1] + v * (hi[1] - lo[1])
            out.append(q)
    return out


def _may_travel(job, part, d) -> float:
    """How far off a wall or a neighbour still counts as what stops a part: 0.5 mm; for what stands out of an opening no
    further than a stop would be drawn, outward as far as its flange goes, its stem in the hole all the way (a watch's
    buttons: 1 mm), and inward as far as it stands out, for the same reason."""
    if not part.through or part.held:
        return 0.5
    V = np.asarray(part.mesh.vertices)
    far = job.space.read(job.space.ext, V)
    if far.max() > 0.05:
        way = V[far > 0.05].mean(axis=0) - part.mesh.bounds.mean(axis=0)
        if abs(way @ d) > 0.7 * np.linalg.norm(way):
            return 6.0 if way @ d > 0 else max(0.5, float(far.max()))       # (6 mm: as far as `_beside` looks)
    return max(0.5, job.gap(part, d, float((part.hi - part.lo) @ np.abs(d)), halves=2)["drawn"])


def _on_wall(job, part, d, reach=0.5, every=0.0):
    """(points, gap) where the product's own wall stops the part going `d`
    within `reach` mm, or None: at least 1 mm^2 of it, and round its middle. every: mm between more points, all along it."""
    import trimesh
    # (the faces that look that way, and those alone: of 4,000 points over all a room sensor's board carries, few fell on its
    # 1.6 mm edge, and the wall it leans on ended 4 mm short of where the edge does)
    faces = np.nonzero(part.mesh.face_normals @ d > 0.7)[0]
    if not len(faces):
        return None
    side = part.mesh.submesh([faces], append=True)
    P, _f = trimesh.sample.sample_surface(side, 4000, seed=0)
    each = float(side.area) / 4000
    for g in np.arange(0.1, reach + 1e-9, 0.1):
        hit = np.zeros(len(P), bool)
        for v in job.views.values():
            hit |= v.shell.solid(P + g * d) < -0.02
        if hit.sum() * each >= 1.0:
            Q = P[hit]
            c = Q.mean(axis=0)
            far = [Q[int(np.argmax((Q - c) @ e))] for a in range(3) if abs(d[a]) < 0.5 for e in (np.eye(3)[a], -np.eye(3)[a])]
            if every:
                a = int(np.argmax(np.ptp(Q, axis=0) * (np.abs(d) < 0.5)))
                lo, hi = float(Q[:, a].min()), float(Q[:, a].max())
                for x in np.linspace(lo, hi, int(round((hi - lo) / every)) + 1)[1:-1]:
                    on = np.abs(Q[:, a] - x) < 0.25 * every
                    if on.any():
                        far.append(Q[on].mean(axis=0))
            return far, round(float(g), 2)
    return None


def _never_reached(job, part, feats) -> list:
    """Ribs that only stop a part sideways, further off than the product's own wall already does: a music player's pin strips
    stand in their slots 0.16 mm off, before six ribs at 0.43 to 0.64. (A tenth: what `_on_wall` steps by.)"""
    at = {n: _on_wall(job, part, _vec(n)) for n in ("-x", "+x", "-y", "+y", "-z", "+z")}
    return [f for f in feats if f["kind"] == "rib" and f["contacts"] and all(
        c["what"] == "stop" and (w := at[_axis_name(c["d"])]) is not None and w[1] + 0.1 < f["gap"]["drawn"] for c in f["contacts"])]


def _opposed(fs) -> bool:
    return any(float(a["n"] @ b["n"]) < -0.7 for a in fs for b in fs)


def _apart(edge, x, y) -> float:
    """How far apart two places along an edge are. Round a ring its two ends are one place: a pendant's motor had two stops
    drawn inside each other."""
    a = abs(x - y)
    return min(a % edge["L"], edge["L"] - a % edge["L"]) if edge["kind"] == "round" else a


def _swings(part, up) -> bool:
    """Whether a part thrown up or down tips off what stops it that way, and is caught only by its side stops once it has
    turned through their play: a pendant's motor, on one step at its one end and one press at the other, could rock until
    its far edge was 2.9 mm off."""
    for d in (up, -up):
        by = [c for _f, c in getattr(part, "contacts", []) if float(c["d"] @ d) > 0.7]
        if by and reactions(by, part.mass * 9.81 * _KNOCK_G * d, part.com, mu=FRICTION)["left"] > 0.05:
            return True
    return False


def _report(job, part, feats, drop, why, home, warnings):
    """What stops the part each way, with its gap, load and margin."""
    cs = [(f, c) for f in feats for c in f["contacts"]]
    loads = _loads_of(job, part, drop)
    extra = {}                                  # way -> what another part does there
    for name in ("-x", "+x", "-y", "+y", "-z", "+z"):
        d = _vec(name)
        mine = [c for _, c in cs if float(c["d"] @ d) > 0.6]
        F = part.mass * 9.81 * drop.get(name, _KNOCK_G) * d
        if name in part.pads:
            extra[name] = [part.pads[name]]
            cs += [(None, {"p": q, "d": d, "what": part.pads[name]["by"]})
                   for q in _patch(job, part, d, part.pads[name]["by"].split(":")[1])]
            continue
        if mine and reactions([c for _, c in cs], F, part.com)["left"] <= 0.1:
            continue
        if part.taped and not part.held:
            continue                                   # (its tape, below: no foam, which would press on it)
        # (a display's glass takes no point load: only foam, which spreads it, may lie on its back, where there is room for some)
        near = [(o, g) for o, g in _beside(job, part, d) if job.parts[o].kind != "display" or g >= 0.3 and not part.held]
        reach = _may_travel(job, part, d)
        hard = [(o, g) for o, g in near if job.parts[o].kind != "display"]
        got = [{"by": f"part:{o}", "gap": g} for o, g in hard if g <= reach]
        o, g = min(hard, key=lambda x: x[1], default=(None, 0.0))
        at = _on_wall(job, part, d, reach) if not mine else None
        if at is not None and (not got or at[1] <= g):
            # a button's flange behind its hole, or its stem in it: the skin itself is the stop, met before any neighbour
            extra[name] = [{"by": "wall", "gap": at[1]}]
            cs += [(None, {"p": q, "d": d, "what": "wall"}) for q in at[0]]
            continue
        if got and part.kind in CELLS and job.parts[o].kind == "board":
            # a cell thrown onto a board lands on its tallest chips: foam spreads it, where the room is wider than
            # what the drawn gap may close by
            size = float((part.hi - part.lo) @ np.abs(d))
            pad = _pad(job, part, d, g, o, drop) if g > job.gap(part, d, size)["drawn"] else None
            got = [pad] if pad else got
        if not got and near and part.kind != "motor":
            o, g = min(near, key=lambda x: x[1])
            pad = _pad(job, part, d, g, o, drop)
            got = [pad] if pad else []
        if got:
            extra[name] = got
            cs += [(None, {"p": q, "d": d, "what": got[0]["by"]}) for q in _patch(job, part, d, got[0]["by"].split(":")[1])]
    # (what a rib stops the part may meet the wall first)
    cs += [(None, c) for c in _walled(job, job.views[home.id], part, [c for f, c in cs if f is not None])
           if not part.taped and not any(r["by"] == "wall" for r in extra.get(_axis_name(c["d"]), []))]
    by = "tape" if part.taped and not part.held else part.held
    pad = next((f for f in feats if f.get("bond")), None)
    bond = (pad["bond"] if pad else _bond(job, part, home)) if by in GLUED else None
    tape = None
    if bond:
        # the glue line holds it every way, over its whole patch: read at the ribs' few seats alone, which can stand
        # side by side, a pad of 0.3 g loaded them with 3,100 N
        cs += [(None, {"p": q, "d": s * _vec(w), "what": "bond", "pad": pad and pad["shell"]}) for q in bond["points"]
               for w in ("+x", "+y", "+z") for s in (1.0, -1.0)]
        for name in ("-x", "+x", "-y", "+y", "-z", "+z"):
            extra.setdefault(name, []).append({"by": f"held:{bond.get('by', by)}", "gap": bond["gap"], "area": round(bond["area"], 1)})
        if by != part.held:
            N = part.mass * 9.81 * drop.get(_axis_name(-bond["d"]), _KNOCK_G)
            tape = {**({"by": bond["by"]} if "by" in bond else {}), "on": _axis_name(bond["d"]), "area": round(bond["area"], 1), "thickness": bond["gap"],
                    "kPaPulled": round(1000 * (bond["stress"] if "stress" in bond else N / bond["area"]), 1)}
    elif part.held:
        # what the brief says holds it pulls back on the face it sits on
        seats = [c for _, c in cs if c["what"] == "seat"] or [c for _, c in cs]
        for c in list(seats):
            cs.append((None, {"p": c["p"], "d": -c["d"], "what": "held"}))
        # a screw that pulls a board into the other half keeps it there, not in this one: that takes a ledge under it
        out = [-v.up for v in job.views.values() if v.shell.front and part.id in v.shell.home and part.pulls]
        for name in ("-x", "+x", "-y", "+y", "-z", "+z"):
            if any(_vec(name) @ u > 0.7 for u in out):
                continue
            if name not in extra and not any(f is not None and float(c["d"] @ _vec(name)) > 0.6 for f, c in cs):
                extra[name] = [{"by": f"held:{part.held}", "gap": 0.0}]
    left, peak = {}, {id(f): 0.0 for f in feats}
    most = {id(f): {"seat": 0.0, "stop": 0.0} for f in feats}
    for nm, F, at in loads:
        left[nm] = round(reactions([c for _, c in cs], F, at)["left"], 3)
        r = reactions([c for _, c in cs], F, at, mu=FRICTION)
        for (f, _c), x in zip(cs, r["f"]):
            if f is not None:
                peak[id(f)] = max(peak[id(f)], float(x))
                most[id(f)][_c["what"]] = max(most[id(f)].get(_c["what"], 0.0), float(x))
    part.contacts = cs
    for f in feats:
        f["load"] = round(peak[id(f)], 2)
        if f["kind"] == "press":
            v = job.views[f["shell"]]
            f["checks"] = _press_checks(job, v, f, peak[id(f)])
            if not all(r["pass"] for r in f["checks"]):
                # another case leans on it harder than the drop it was sized for
                g = _grow_press(job, v, part, {**f}, peak[id(f)])
                f.update({k: g[k] for k in ("w", "t", "width", "poly", "pts", "H", "s")},
                         solid=_prism(v, g["p"], g["n"], g["poly"], g["width"]))
                f["checks"] = _press_checks(job, v, f, peak[id(f)])
        elif f["kind"] == "rib":
            # with the other half's parts in the sharing: not what it was sized for, before they were drawn
            f["checks"] = _rib_checks(job, job.views[f["shell"]], f, most[id(f)]["seat"], most[id(f)]["stop"])
        elif f["kind"] == "clip":
            f["checks"] = _clip_checks(job, job.views[f["shell"]], f, peak[id(f)])
        elif f["kind"] == "latch":
            f["checks"] = _latch_checks(job, job.views[f["shell"]], f, peak[id(f)])
    ways = {}
    for name in ("-x", "+x", "-y", "+y", "-z", "+z"):
        d = _vec(name)
        by = {}
        for f, c in cs:
            if f is not None and float(c["d"] @ d) > 0.6:
                # an upright gap for what stops it up or down, a side gap else
                g = 0.0 if c["what"] == "seat" else f["gap"].get("vertical", f["gap"]["drawn"]) if c["what"] == "clip" \
                    else f["gap"]["drawn"]
                k = f["kind"] if c["what"] != "seat" else "wall" if "onFloor" in f else "seat"
                g = f["onFloor"] if k == "wall" else g
                r = by.setdefault(k, {"by": k, "in": _half(f["shell"]), "count": 0, "gap": g})
                r["count"] += 1
        rows = list(by.values()) + [{"by": "pocket", "in": _half(f["shell"]), "count": 1, "gap": f["gap"]["drawn"]}
                                    for f in feats if f["kind"] == "pocket" and abs(d @ job.views[f["shell"]].up) < 0.5]
        rows += extra.get(name, [])
        ways[name] = rows
    open_ = [n for n, v in ways.items() if not v]
    if open_:
        said = "; ".join(f"{k}: {', '.join(sorted(set(v)))}" for k, v in why.items() if v)
        warnings.append(f"{part.id}: nothing drawn stops it going {', '.join(open_)}" + (f" ({said})" if said else "")
                        + ". Declare what holds it (held: tape, screw, ...), or change the way it goes in")
    bad = [f"{f['kind']} {r['id']} {r['sf']}" for f in feats for r in f.get("checks", []) if not r["pass"]]
    if bad:
        warnings.append(f"{part.id}: under its margin as drawn: {', '.join(bad[:6])}")
    if part.kind == "battery":
        note = "a pouch cell: the ribs only locate it; lay it on tape or foam so nothing hard presses its face"
    else:
        note = None
    return {"kind": part.kind, "shell": _half(home.id), "massKg": round(part.mass, 5), "stops": ways, "open": open_,
            "unbalanced": {k: v for k, v in left.items() if v > 0.05}, **({"note": note} if note else {}),
            **({"tape": tape} if tape else {}),
            **next(({"foam": f["foam"]} for f in feats if f.get("foam")), {}),
            "minSafety": min([r["sf"] for f in feats for r in f.get("checks", []) if r["unit"] == "MPa"] or [None],
                             key=lambda x: x if x is not None else 1e9)}


def rows(result: dict) -> list:
    """The features as plain rows for a report."""
    out = []
    for f in result["features"]:
        v = result["job"].views[f["shell"]]
        out.append({"id": f["id"], "kind": f["kind"], "part": f["part"], "in": _half(f["shell"]),
                    "at": _r(f["contacts"][0]["p"], 2) if f["contacts"] else None,
                    "faces": _r(v.world(np.array([f["n"][0], f["n"][1], 0.0])), 3),
                    "stops": sorted({_axis_name(c["d"]) for c in f["contacts"]}),
                    "thickness": round(f["t"], 2), "depth": round(f["w"], 2), "gap": f["gap"], "loadN": f.get("load"),
                    **({"length": round(f["L"], 2), "width": round(f["width"], 2), "bends": round(f["y"], 2), "pushN": None if f.get("push") is None
                        else round(float(f["push"]), 1)} if f["kind"] in ("clip", "latch") else {}),
                    **({"arms": f["arms"]} if f.get("arms") else {}), **({"round": f["round"]} if f.get("round") else {}),
                    **({"joined": True} if f.get("joined") else {}),
                    "checks": f.get("checks", []) + ([f["side"]] if f.get("side") else [])})
    return out


# ---------------------------------------------------------------------------
# into a study: the drawn features as preserves, the parts' loads on them


def clear_boxes(result: dict, shell: str, gap: float) -> list:
    """A box round each feature of one half, `gap` wider each side and
    through its height: (feature id, manifold). What a lip leaves out."""
    out = []
    for f in result["features"]:
        if _half(f["shell"]) == shell:
            P = np.asarray(f["poly"], float)
            lo, hi = P.min(axis=0), P.max(axis=0)
            q = np.array([[lo[0] - gap, lo[1]], [hi[0] + 40.0, lo[1]], [hi[0] + 40.0, hi[1] + gap], [lo[0] - gap, hi[1] + gap]])
            m = _prism(result["job"].views[f["shell"]], f["p"], f["n"], q, f["width"] + 2 * gap)
            for arm in f.get("braced", []):
                (x0, y0), (x1, y1) = np.min(arm["poly"], axis=0), np.max(arm["poly"], axis=0)
                more = _prism(result["job"].views[f["shell"]], arm["p"], arm["n"],
                              [[x0, y0], [x1 + gap, y0], [x1 + gap, y1 + gap], [x0, y1 + gap]], arm["width"] + 2 * gap)
                m = more if m is None else m + more
            if m is not None:
                out.append((f, m))
    return out


def _row_force(row):
    from .shells import _load_force
    return np.asarray(_load_force(row), float)


def wrenches(cases: list, pid: str, com) -> dict:
    """{case: (force, moment about com)} of the rows on a part's mount."""
    out = {}
    for lc in cases or []:
        F, M = np.zeros(3), np.zeros(3)
        for r in lc.get("loads") or []:
            if r.get("region") == f"mount-{pid}" and "shape" not in r:
                f = _row_force(r)
                F = F + f
                M = M + np.cross(np.asarray(r.get("at", com), float) - com, f)
        if np.linalg.norm(F) > 1e-6 or np.linalg.norm(M) > 1e-4:
            out[lc["name"]] = (F, M)
    return out


def _loads_from(cases, items):
    """The parts' own load rows, and how many G each face of a drop is."""
    g = {}
    for it in items:
        it["loads"] = []
        for nm, (F, M) in wrenches(cases, it["id"], np.asarray(it["com"], float)).items():
            f2 = float(F @ F)
            at = np.asarray(it["com"], float) + (np.cross(F, M) / f2 if f2 > 1e-9 else 0.0)
            it["loads"].append({"name": nm, "force": F, "at": at})
    for lc in cases or []:
        for r in lc.get("loads") or []:
            if r.get("mass") and str(r.get("region", "")).startswith("mount-"):
                F = _row_force(r) / (9.81 * float(r["mass"]))
                k = _axis_name(F)
                g[k] = max(g.get(k, 0.0), float(np.abs(F).max()))
    return g


def _box_on(contact, view):
    """The patch of a feature a contact presses, as a box spec: a little
    proud of it and 2 mm into it, so a coarse grid finds nodes there."""
    f = contact["f"]
    n, up = view.world(np.array([f["n"][0], f["n"][1], 0.0])), view.up
    w = np.cross(up, n)
    h = [max(x, 0.7) for x in contact["half"]]
    c = np.asarray(contact["p"], float)
    d = np.asarray(contact["d"], float)
    k = int(np.argmax([abs(d @ n), abs(d @ w), abs(d @ up)]))
    ax = (n, w, up)[k]
    h[k] = 1.2
    c = c + 0.8 * np.sign(d @ ax) * ax
    if max(np.abs(n)) > 0.9999:
        e = np.abs(n) * h[0] + np.abs(w) * h[1] + np.abs(up) * h[2]
        return {"type": "box", "min": _r(c - e), "max": _r(c + e)}
    return {"type": "box", "center": _r(c), "size": _r([2 * x for x in h]), "axes": [_r(n, 6), _r(w, 6)]}


SPRINGS = ("clip", "latch")     # the features a part bends aside as it goes in
_ROUNDED = 0.01                 # mm: a spring's room in the way in, past what an STL rounds its faces by


def _pushed_aside(result: dict, left: dict) -> dict:
    """{part: manifold} of what the part pushes aside on its way in and is then held by. Its way in leaves these uncut."""
    import manifold3d as m3d
    out = {}
    for f in result["features"]:
        man = left.get((f["part"], _half(f["shell"])))
        if f["kind"] in SPRINGS and man is not None:
            s = f["solid"].minkowski_sum(m3d.Manifold.cube((2 * _ROUNDED,) * 3, True))
            out[f["part"]] = out[f["part"]] + s if f["part"] in out else s
    return out


def into_study(study: dict, result: dict, out_dir: str, home: dict, trim: dict | None = None,
               members: dict | None = None) -> dict:
    """Put a `hold` result into a study: each part's features in one
    preserve per half (`mount-<part>` in the half it goes into,
    `mount-<part>-press` in the other), and each load row on
    `mount-<part>` on the features that carry it. home: {part: shell id};
    trim: {shell id: manifold} the features must stay inside. members:
    {part: [ids that go in with it]}, whose ways in leave its clips be.
    Returns {region: shell id}."""
    import os

    from .shapes import trimesh_from_manifold
    job, half_of = result["job"], {}
    out_dir = os.path.abspath(out_dir)
    cad = os.path.join(out_dir, "cad")
    os.makedirs(cad, exist_ok=True)
    drawn, left = {}, {}
    for (pid, sid), man in result["meshes"].items():
        if trim and sid in trim:
            man = man ^ trim[sid]
        if man.volume() >= 0.5:
            left[pid, sid] = man
    # held by the other half alone, a part's features there are its mount
    name = {(pid, sid): f"mount-{pid}" if home[pid] == sid or (pid, home[pid]) not in left else f"mount-{pid}-press"
            for pid, sid in left}
    for (pid, sid), man in left.items():
        rid = name[pid, sid]
        _save(trimesh_from_manifold(man), os.path.join(cad, f"{rid}.stl"))
        drawn[rid] = {"id": rid, "shape": {"type": "mesh", "path": os.path.abspath(os.path.join(cad, f"{rid}.stl"))}}
        if (r := max((_rooted(f) for f in result["features"] if f["part"] == pid and _half(f["shell"]) == sid), default=0.0)) > 0.05:
            drawn[rid]["blend"] = round(r, 2)
        half_of[rid] = sid
    held = {p for p in home if f"mount-{p}" in drawn}
    study["preserve"] = [p for p in study.get("preserve") or [] if p.get("id") not in drawn] + list(drawn.values())
    drawn_ids = {p.get("id") for p in study["preserve"]}
    for pid, man in _pushed_aside(result, left).items():
        path = os.path.abspath(os.path.join(cad, f"springs-{pid}.stl"))
        _save(trimesh_from_manifold(man), path)
        for k in study.get("keepOut") or []:
            if k.get("id") in (members or {}).get(pid, [pid]):
                k["springs"] = {"type": "mesh", "path": path}
    # each part's rows, then what its pads pass on to its neighbours
    for lc in study.get("loadCases") or []:
        rows_, todo, given = [], {}, {}
        for r in lc.get("loads") or []:
            pid = str(r.get("region", ""))[6:] if str(r.get("region", "")).startswith("mount-") else None
            if pid in held and "shape" not in r:
                com = job.parts[pid].com
                f = _row_force(r)
                F, M = todo.get(pid, (np.zeros(3), np.zeros(3)))
                todo[pid] = (F + f, M + np.cross(np.asarray(r.get("at", com), float) - com, f))
                given.setdefault(pid, []).append(r)
            elif pid in job.parts and r["region"] not in drawn_ids and "shape" not in r:
                # nothing is drawn for it (a button its own hole holds): what it does in a drop goes into the wall round it
                q = job.parts[pid]
                rows_.append({"region": "skin", "force": _r(_row_force(r), 4), "shape": {
                    "type": "box", "min": _r(q.lo - 2.5), "max": _r(q.hi + 2.5)}})
            else:
                rows_.append(r)
        for turn in range(3):
            nxt = {}
            for pid, (F, M) in todo.items():
                part = job.parts[pid]
                size = float(np.linalg.norm(F))
                if size < 1e-3 and float(np.linalg.norm(M)) < 1e-2:
                    continue
                cs = part.contacts
                got = reactions([c for _, c in cs], F, part.com, M)
                if got["left"] > 0.25:
                    # nothing drawn balances it: the whole mount takes it as before
                    rows_ += given.get(pid, []) if turn == 0 else \
                        [{"region": f"mount-{pid}", "force": _r(F, 3), "at": _r(part.com, 3)}]
                    continue
                got = reactions([c for _, c in cs], F, part.com, M, mu=FRICTION)
                edge = {}                                   # {way: the places of the wall the part's edge leans on, and what each takes}
                for (_f, c), x, push in zip(cs, got["f"], got["push"]):
                    if c["what"] == "wall" and x >= 0.01 * max(size, 1e-3):
                        edge.setdefault(tuple(np.round(c["d"], 3)), []).append((np.asarray(c["p"], float), x, push))
                for on in edge.values():
                    if len(on) > 1:
                        # one hard straight edge: this is the push and where its middle is, and the sizing solves for where along
                        # the wall it bears, which is where the wall is stiff (solid beside a room sensor's vents, 1 mm bars between them)
                        q, x = np.array([o[0] for o in on]), np.array([o[1] for o in on])
                        rows_.append({"region": "skin", "force": _r(sum(o[2] for o in on), 4), "at": _r(x @ q / x.sum(), 3), "distribution": "flat",
                                      "shape": {"type": "box", "min": _r(q.min(axis=0) - 1.5), "max": _r(q.max(axis=0) + 1.5)}})
                for (f, c), x, push in zip(cs, got["f"], got["push"]):
                    if x < 0.01 * max(size, 1e-3) or c["what"] == "wall" and len(edge[tuple(np.round(c["d"], 3))]) > 1:
                        continue
                    if f is not None:
                        # a step left out (`_no_step`): the floor under it carries the part
                        rid = "skin" if "onFloor" in f and c["what"] == "seat" else \
                            name.get((pid, _half(f["shell"])), f"mount-{pid}")
                        rows_.append({"region": rid, "shape": _box_on({**c, "f": f}, job.views[f["shell"]]),
                                      "force": _r(push, 4)})
                    elif c["what"] == "held":
                        rows_.append({"region": f"mount-{pid}", "force": _r(push, 4), "at": _r(c["p"], 3)})
                    elif c["what"] in ("bond", "wall"):
                        q = np.asarray(c["p"], float)
                        # (stuck to what is drawn for it, a raised floor or a pad: the wall behind that is out of reach)
                        rid = name.get((pid, _half(c["pad"])), "skin") if c.get("pad") else "skin"
                        rows_.append({"region": rid, "force": _r(push, 4), "shape": {
                            "type": "box", "min": _r(q - 1.5), "max": _r(q + 1.5)}})
                    else:
                        o = c["what"].split(":")[1]
                        q = job.parts[o]
                        if o in held and turn < 2:
                            F2, M2 = nxt.get(o, (np.zeros(3), np.zeros(3)))
                            nxt[o] = (F2 + push, M2 + np.cross(np.asarray(c["p"]) - q.com, push))
                        elif o in held:
                            rows_.append({"region": f"mount-{o}", "force": _r(push, 4), "at": _r(c["p"], 3)})
                        else:
                            # a door or a part with no mount: into the wall round it
                            rows_.append({"region": "skin", "force": _r(push, 4), "shape": {
                                "type": "box", "min": _r(q.lo - 2.5), "max": _r(q.hi + 2.5)}})
            todo = nxt
            if not todo:
                break
        # a 0.3 g part's push in a side drop can round to nothing, and a study refuses a load of nothing (a pendant's contact, glued all round)
        lc["loads"] = [r for r in rows_ if "force" not in r or np.any(r["force"])]
    return half_of


def _grown(mesh, g):
    """The mesh grown by g all round. It is swept along the part's way in
    and cut from the design many times over, so few triangles matter more
    than the last hundredth of a millimetre."""
    import manifold3d as m3d

    from .shapes import MeshShape, Offset, trimesh_from_manifold
    v = np.asarray(mesh.vertices)
    if mesh.is_convex and len(v) <= 600:
        ball = np.asarray(m3d.Manifold.sphere(float(g), 12).to_mesh().vert_properties)[:, :3]
        ball = ball * (g / 0.97 / np.linalg.norm(ball, axis=1, keepdims=True))      # its flats, not its corners, at g
        return trimesh_from_manifold(m3d.Manifold.hull_points((v[:, None, :] + ball[None]).reshape(-1, 3)))
    return trimesh_from_manifold(Offset(MeshShape(mesh), g).to_manifold().simplify(0.05))


def is_room(kid, parts) -> bool:
    """Whether a keep-out is a held part's own room: the gap round it, or
    what a cell swells into. The mounts leave both themselves (`gap`,
    `Part.growth`), so neither is in a rib's way."""
    k = str(kid)
    return k.startswith("room-") or any(k == f"{p}-growth" or k.startswith(f"{p}-growth-") for p in parts)


def _save(mesh, path: str):
    from .shapes import closed_in_file
    m = closed_in_file(mesh)
    if m is None:
        raise ValueError(f"{path}: came out as an open mesh, so nothing can be designed round it")
    m.export(path)


def rooms(items: list, material, process, build, out_dir: str, ways: dict | None = None, falls: dict | None = None) -> list:
    """Keep-outs that keep the designed material a fit away from each part
    (the features drawn above stand at their own gaps, inside these):
    [{id: room-<component>, ...}]. ways: {component: insertFrom}, its way in,
    which the room follows. falls: {component: (direction, thickness)}, what
    lies on foam: its room takes in the way it goes into the foam, or the
    designed rim bulges in over the part and is landed on first."""
    import os

    from .fits import HOLES
    from .shells import joint_tolerance

    out, holes = [], dict(HOLES.get(process) or {}) or None
    for it in items:
        for cid, mesh in zip(it["members"], it["meshes"]):
            ext = float(np.max(np.ptp(mesh.vertices, axis=0)))
            g = play(holes, build, float(it.get("tol") or PART_TOL), ext, 2)["drawn"]
            if it.get("fit") and it["fit"][0].get("worst") is not None:
                # drawn wider by the process's bias, as the stops are, or a fillet that runs up to the room
                # stands nearer the part than its stops do and takes their play. What is fixed to a part moves
                # with it: nearer it than the part's own stops takes their play too
                bias = joint_tolerance(holes, build, np.array([0.0, 0.0, 1.0]), ext)["bias"]
                seat = max(r_["side"] for r_ in it["fit"]) + 0.5 * bias
                g = seat if cid == it["id"] else max(g, seat)
            m = _grown(mesh, g)
            if cid in (falls or {}):
                from .feel import _axis, fall_room
                from .shapes import manifold_from_trimesh, trimesh_from_manifold
                m, (d, deep) = manifold_from_trimesh(m), falls[cid]
                back = np.zeros(3)
                back[_axis(d)[0]] = -_axis(d)[1] * g                 # from the part's own face, not its room's
                m = trimesh_from_manifold(m + fall_room(m, d, deep).translate(back))
            path = os.path.join(out_dir, "cad", f"room-{cid}.stl")
            _save(m, path)
            way = (ways or {}).get(cid)
            out.append({"id": f"room-{cid}", "shape": {"type": "mesh", "path": os.path.abspath(path)},
                        "bore": False, "cutsPreserve": False, "gap": round(g, 3),
                        **({"insertFrom": way} if way is not None else {})})
    return out


def draw(study: dict, items: list, exterior, shells: list, out_dir: str, trim: dict | None = None,
         extra: list | None = None) -> dict:
    """Hold the items (what enclosure.py knows of each part) in the shells
    and write the features into the study. {"half", "report", "warnings"}."""
    from .fits import _process_of
    process, build, _h = _process_of(study)
    sk = study["skin"]
    g = _loads_from(study.get("loadCases"), items)
    parts = [Part(it["id"], it["meshes"][0], list(it["meshes"][1:]), it["mass"], np.asarray(it["com"], float),
                  it.get("legs"), it["kind"], bool(it.get("external")), i, float(it.get("tol") or PART_TOL),
                  loads=it.get("loads") or [], holds=bool(it.get("holds", True)), held=it.get("held"), held_as=it.get("heldAs"), growth=it.get("growth"), fit=it.get("fit"),
                  pulls=it.get("pulls") or [], through=bool(it.get("through")))
             for i, it in enumerate(list(items) + list(extra or []))]
    goal = study.get("goal") or {}
    mat = study.get("material", "pa12")
    r = hold(exterior, parts, shells, float(sk["thickness"] if isinstance(sk, dict) else sk),
             mat[0] if isinstance(mat, list) else mat, process, build, float(study.get("minMember") or 0.8),
             float(goal.get("safetyFactor") or 2.0), g)
    home = {p.id: _half(next((s.id for s in shells if p.id in s.home), shells[0].id)) for p in parts if p.holds and not p.external}
    half = into_study(study, r, out_dir, home, trim, {it["id"]: list(it["members"]) for it in items})
    return {"half": half, "result": r, "report": {"parts": r["parts"], "features": rows(r)}, "warnings": r["warnings"],
            "empty": [p for p in home if f"mount-{p}" not in half and not (r["parts"].get(p) or {}).get("caught")]}
