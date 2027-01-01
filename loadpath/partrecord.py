"""What one line of a parts list becomes: a part loadpath can place, with every figure's source.

A plain parts list names parts ("LiPo 503035", "USB-C receptacle TYPE-C-31-M-12"); an enclosure brief needs solids,
masses and mating faces (docs/ENCLOSURE.md). The modules that know parts (cells and connectors, development boards, a
KiCad board) all answer with a `Part`, so what reads the list and what writes the brief need to know only this.

A figure is a value with where it came from. `kind` of a source is one of:

- "datasheet": the maker's own figure, `ref` says which document;
- "standard": a published standard's (IEC 60086 for a coin cell's code);
- "code": read out of the part's own name by a stated rule (503035 is 5.0 x 30 x 35 mm);
- "given": the parts list or the person said it;
- "cad": measured on a file that was handed over;
- "assumed": none of these. It is always listed in the report before anything runs, with what it was taken from.

What nobody knows is not a figure: it goes in `missing`, and a part missing something its placing needs is not placed.
Frames are the part's own, mm and kg.
"""
from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Figure", "Mate", "Mouth", "Part", "Zone", "MAY", "SOURCE_KINDS"]

SOURCE_KINDS = ("datasheet", "standard", "code", "given", "cad", "assumed")


@dataclass(frozen=True)
class Figure:
    """A value and where it came from."""
    value: object
    kind: str
    ref: str = ""

    def __post_init__(self):
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"source kind {self.kind!r}: one of {', '.join(SOURCE_KINDS)}")
        if self.kind not in ("given", "cad") and not self.ref:
            raise ValueError(f"a {self.kind} figure says what it was taken from (ref)")


@dataclass
class Mouth:
    """Where a part shows through the outside: a socket's mouth, a button's cap, a lens, a speaker's cone.

    outline: closed loop of [u, v] mm about `centre`, in the plane across `face`, along the part's own two other axes in
    x, y, z order (the enclosure's convention for an opening). It is the part's own section there, not its bounding box and not the hole:
    the gap round it and room for a plug belong to the opening."""
    id: str
    face: str                       # outward, in the part's frame: "-y"
    centre: list                    # on the mating face
    outline: list
    connector: str | None = None    # connectors.CONNECTORS key: its plug loads
    use: str = "plug"               # plug | press | look | sound | reach (pins, a knob) | air
    source: Figure | None = None


@dataclass
class Mate:
    """Where a part goes onto another part: a pin header, the socket that takes one, a plug that goes into another board's port (boardstack.py).

    at: the middle of the face that comes to rest on the other part's: the top of a header's insulator, a socket's open end, a plug's
    front. pins: [x, y, z] of each contact there, for a header or its socket, in no order that means anything; pin1: the one that is
    pin 1, or None where nothing says which end it is. names: what each contact is, in the order of `pins`, "GND" or "+5V", where that is known."""
    id: str
    kind: str                       # "header", or the connector: "usb-c", "hdmi-d"
    face: str                       # the way it goes onto the other part, in the part's frame: "-z"
    at: list
    male: bool                      # pins or a plug; False for what takes them
    pins: list = field(default_factory=list)
    pin1: list | None = None
    source: Figure | None = None
    names: list = field(default_factory=list)


MAY = ("hold", "bond", "never")


@dataclass
class Zone:
    """A patch of a part's surface and what the housing may do there: a speaker's rim and its cone, a display's border and its glass, its flat cable.

    may: "hold", a stop, a seat or a gasket may bear on it; "bond", only tape or glue, which spread the load; "never", nothing touches it.
    outline: closed loop of [u, v] mm about `centre`, as a Mouth has it. inner: loops cut out of it, so that a rim is a ring.
    clear: mm in front of a "never" kept free of everything (a cone moves, a cable bends)."""
    id: str
    may: str
    face: str                       # outward, in the part's frame: "+z"
    centre: list                    # on that face
    outline: list
    inner: list = field(default_factory=list)
    clear: float = 0.0
    source: Figure | None = None

    def __post_init__(self):
        if self.may not in MAY:
            raise ValueError(f"zone {self.id!r}: may is one of {', '.join(MAY)}, not {self.may!r}")


@dataclass
class Part:
    """A part to place, and what is known, assumed and missing about it."""
    id: str
    name: str                       # as the parts list has it
    kind: str                       # "pouch-cell", "coin-cell", "usb-c", "tact-switch", "dev-board", ...
    solid: object = None            # trimesh.Trimesh or manifold3d.Manifold, own frame, or None when only the size is known
    figures: dict = field(default_factory=dict)       # {"size": Figure, "mass": Figure, "growth": ..., "maxTemp": ...}
    mouths: list = field(default_factory=list)
    component: dict = field(default_factory=dict)     # enclosure component keys it settles (kind, held, mount, ports, rotate)
    on: str | None = None           # id of the board it is soldered to; its solid is then in that board's frame
    missing: list = field(default_factory=list)       # [{"what", "why", "ask"}]
    mates: list = field(default_factory=list)         # where it goes onto another part, or another onto it
    zones: list = field(default_factory=list)         # where it may be held and where nothing may touch it; [] says nobody has said

    @property
    def assumed(self) -> list:
        """[{"what", "value", "from"}] of every figure nobody published for this part."""
        rows = [{"what": k, "value": f.value, "from": f.ref} for k, f in self.figures.items() if f.kind == "assumed"]
        return rows + [{"what": f"mouth {m.id}", "value": m.face, "from": m.source.ref} for m in self.mouths
                       if m.source is not None and m.source.kind == "assumed"]

    @property
    def placeable(self) -> bool:
        """Whether there is a body to place."""
        return self.solid is not None or "size" in self.figures

    def value(self, key, default=None):
        f = self.figures.get(key)
        return default if f is None else f.value
