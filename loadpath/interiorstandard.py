"""
The rest of the interior standard (docs/INTERIOR.md): what an engineer asks
of an enclosure after its parts fit. Is there several times too much plastic
in it, is any of it a solid lump, can the wires get from one part to the
next, can the cell be changed, and does a push on the wall squeeze what is
behind it. `interior.grade` runs these on the same columns as its own.

- `pieces`: every part is one body. A part with crumbs beside it fails, and
  the rest of the report reads its largest body.
- `seams`: each printed part is stopped, within what two printed faces can be
  out, every way but the one it comes off; screws may do it instead.
- `material`: plastic spread over the outside it covers, mm. The reference is
  a plain shell of the wall the guides call rigid, or, where the product says
  the `wall` it is drawn with, that wall ribbed as densely as the guides
  allow, if that is less. More than that needs a load case to justify it, and
  `conventional` (interior.py) is how to give one. Seats and bosses have to
  come out of the same budget. Checked on four shipped products: 1.08, 1.41, 1.69 and 1.84 mm for the
  whole, 2.73 for the heaviest single part.
- `lumps`: plastic so far inside a part that a hollow could take its place
  and still leave a rigid wall all round (a core c of the thickness adds only
  c^3 of the bending stiffness: a third adds 4%). A moulded lump sinks: there
  the largest ball that fits is held to the wall.
- `smooth`: the inner face of each outer wall is straight, or follows the
  outside, along each of its two main bends. What does neither, and bends
  gently (radius 10 to 50 mm), is a lump nobody drew: material left by a
  search. Tighter bends are blends and bosses. The bend of the face and the
  bend of the wall's thickness are read together, from the same 1.5 mm patch.
- `shelves`: sheets of plastic inside the product that lie across the way it
  opens. One may stand no farther from what carries it than a rib may (3 of
  its thickness) unless something bears on it there; the rest does no work.
- `openings: open`: each opening the brief drew is open through the
  housing, slot by slot. What fills it on purpose (a dome, a
  socket) is a component and does not count.
- `wiring`: every part that takes current is joined to the rest, by a lead whose
  ends, joints, thickness, length and bend are said or by its own contacts
  (wiringneeds.py); room for each plug inside, the fingers that put it on, and
  each lead at its width and least bend (plugroom.py). wires.py lays real cables,
  and an enclosure with `wires` runs it.
- `service`: the bodies that stand in a cell's way out, and whether one of
  them is glued.
- `press`: a push at the middle of each stretch of outer wall with nothing
  behind it, read as a clamped round plate (Roark: w = F R^2 / 16 pi D at
  the centre). Curvature stiffens a real wall, so this reads high there.
- `slots`: air between two faces of one powder-bed part, narrower than the
  thinner of the walls beside it and deeper than it is wide, with nothing in
  it: powder stays there, and two ribs that close should be one. No published
  slot width was found for nylon powder, so the ribs' own thickness sets it.
  Read square to the axes. No maker's part here is a powder one, so theirs
  are listed and not judged.
- `teeth`: sharp edges that run to and fro five times or more in a row, by
  more than TOOTH: grid steps the smoothing did not reach. Makers' CAD: none.
- `sags`: the free edge of a rib that hangs or curls: for 4 mm or more it bends
  one way while it also leaves the outside by over 0.4 mm. A rib's top is level off
  the wall it stands on or a straight line, its corners and fillets shorter than that
  (read on two pucks' ribs: sags on the one seen to hang like cloth, none once level). Makers' CAD, a
  watch and a room sensor: none;
- `ribs`: each flat rib, web and inner wall, found by its two faces lying back
  to back: its top and ends and its root against a smooth line (a cubic over 3
  mm), its sides in sections against the same, by no more than TRUE; and each
  round boss or hole that stands clear, against a circle. Corners, and what is
  within 2 mm of one, are not read, nor a curved wall.
- `posts`: what stands up free inside a part (pegs, stubs, short ribs), as a
  cantilever pushed sideways at its tip with 10 N from its weakest side: the
  sections of the part across the way it opens, followed from each tip down to
  what it stands on. Only what is taller than 3 of its thickness (the guides'
  limit for a rib) can fail. A snap's own arm is meant to bend and does not
  count. On four makers' products one arm reads
  over, on the room sensor's front, which is held by snaps.

Assumed: the outside belongs to whichever part is nearest it; a cell with no
`wires` said has a pair of AWG 28 leads to the largest other part.
"""
from __future__ import annotations

import math

import numpy as np

from .plugroom import SOURCES as ROOM
from .wiringneeds import SOURCES as NEEDS

SOURCES = {
    "shell": {"what": "a rigid MJF PA12 wall is 2 mm; the wall of a hollowed SLS PA12 model is 2 to 3 mm. A whole product "
                      "is held to the first, a single part to the second. Read for nylon, taken for every plastic",
              "from": "https://www.sculpteo.com/en/materials/jet-fusion-material/jet-fusion-pa12-material/ (search extract); "
                      "https://www.materialise.com/en/academy/industrial/design-am/pa12s", "read": "2026-12-31"},
    "ribs": {"what": "ribs are at most 0.6 of the wall thick and 3 walls tall, and stand at least 2 walls apart, so the most "
                     "plastic a ribbed wall can hold is 1.69 of the plain one",
             "from": "https://hlhrapid.com/knowledge/rib-design-guide-injection-moulding/ (search extract)",
             "read": "2026-12-31"},
    "sink": {"what": "moulded walls vary by at most 25% (amorphous resins; 15% for semi-crystalline ones, which warns)",
             "from": "https://www.ptonline.com/columns/injection-moldingthe-importance-of-nominal-wall-for-lightweighting-"
                     "molded-parts (search extract)", "read": "2026-12-31"},
    "battery": {"what": "from 18 February 2027 the user must be able to take a portable battery out with tools anyone can "
                        "buy, without heat or solvents to take the product apart",
                "from": "Regulation (EU) 2023/1542, article 11; guidance https://eur-lex.europa.eu/eli/C/2025/214/oj/eng "
                        "(search extract)", "read": "2026-12-31"},
    "press": {"what": "10 N, the lightest steady force of IEC 62368-1 (T.2), unless the product's own `press` is given. "
                      "Taking it for a fingertip on the case is a choice",
              "from": "IEC 62368-1 annex T, as listed in published test reports", "read": "2026-12-31"},
    "plate": {"what": "deflection of a clamped round plate under a push at its centre", "from": "Roark, flat circular plates"},
    **ROOM, **NEEDS,
}
RIGID, THICK = 2.0, 3.0     # mm: SOURCES "shell"
RIBBED = 1 + 0.6 * 3 / (2 + 0.6)     # 1.69: ribs 0.6 of the wall thick, 3 walls tall, 2 walls apart (SOURCES "ribs")
IDLE = 1.0                  # % of a part a hollow could take out: a choice (the puck 7.4, ten makers' parts 0 to 0.04)
PRESS = 10.0                # N: SOURCES "press"
PLASTIC = ("fdm", "sls", "mjf", "sla", "dlp", "moulding")
LUMPY = 15.0                # % of the inner face of a wall: a choice (six makers' parts 0 to 6, a tray with filleted ribs 0 to 8, our lumpy ones 18 to 45)
BEND = (0.02, 0.1)          # 1/mm: 0.02 strays 0.25 mm in 10 mm, what a printed face can be out; past 0.1 it is a blend
STAND = 3.0                 # thicknesses a rib may stand: SOURCES "ribs"
SHUT = 10.0                 # % of a drawn slot that may be filled, past the process's accuracy at its edge: a choice (makers 0 to 6)
TOOTH = 0.25                # mm: what a printed face can be out, as BEND; a mesh's own diagonals across an edge make 0.2
TRUE = 0.05                 # mm a rib may stray: a choice, a fifth of what a printed face can be out (docs/INTERIOR.md)
SOFT = 200.0                # MPa: rubber-like (TPU 95A is about 30 to 70); such a wall is meant to give


def _of(b, key, sub):
    v = b.d.get(key)
    return v.get(sub) if isinstance(v, dict) else v


def spread(r) -> list[dict]:
    """Rows: plastic over the outside area, whole and by part."""
    import trimesh
    from scipy.spatial import cKDTree
    from .interior import _mesh_of, _row
    if r.p.get("exterior") is None:
        return [_row("plastic over the outside", None, "info", "no `exterior` given to spread it over")]
    if any(_of(b, "process", "type") not in PLASTIC for b in r.parts):
        return [_row("plastic over the outside", None, "info", "not all plastic; no published wall to hold metal to")]
    ext = _mesh_of(r.p["exterior"], r.base)
    vol = [abs(float(b.mesh.volume)) for b in r.parts]
    near = np.array([cKDTree(trimesh.sample.sample_surface(b.mesh, 40000, seed=1)[0]).query(
        trimesh.sample.sample_surface(ext, 10000, seed=0)[0])[0] for b in r.parts]).argmin(axis=0)
    area = [float((near == i).mean() * ext.area) for i in range(len(r.parts))]
    # a drawn wall says how thick this product means to be: that wall, ribbed as densely as the guides allow
    wall = r.p.get("wall")
    top = [min(x, RIBBED * float(wall)) if wall else x for x in (RIGID, THICK)]
    than = [f"a {wall:g} mm wall ribbed as densely as moulding guides allow is {x:.2f}" if x < y else z for x, y, z in zip(
        top, (RIGID, THICK), (f"a rigid plain shell is {RIGID:g}", f"published walls stop at {THICK:g}"))]
    fix = "hollow what is solid and hold parts on ribs, or show with `conventional` that a plain shell needs as much"
    t = sum(vol) / float(ext.area)
    rows = [_row("all of it", t, "pass" if t <= top[0] else "fail", f"{sum(vol) / 1000:.1f} cm^3 is a {t:.2f} mm skin "
                 f"over the whole outside; {than[0]}", limit={"max": round(top[0], 3)}, fix=fix)]
    for b, v, a in zip(r.parts, vol, area):
        if len(vol) == 1:
            break
        if a < 0.02 * ext.area:
            rows.append(_row(b.id, None, "info", f"{v / 1000:.1f} cm^3, inside: it covers none of the outside"))
            continue
        t = v / a
        rows.append(_row(b.id, t, "pass" if t <= min(RIGID, top[1]) else "warn" if t <= top[1] else "fail",
                         f"{v / 1000:.1f} cm^3 is a {t:.2f} mm skin over the outside it covers; {than[1]}",
                         limit={"max": round(top[1], 3)}, fix=fix))
    return rows + _plain(r)


def _plain(r) -> list[dict]:
    """Rows: each part against the plain ribbed shell skinribs.py sized for
    the same loads, where one was written. Heavier fails: such a shell holds
    on tetrahedra too (67 mm puck, 16.7 g, safety factor 1.70 and 2.65 for a goal
    of 1.5, 2026-12-31; its drop load, a 2 ms half sine, is assumed)."""
    from .interior import _row
    rows = []
    for b in r.parts:
        q = b.d.get("baseline")
        if not q:
            continue
        v, base = abs(float(b.mesh.volume)), float(q.get("volume") or 0.0)
        if not q.get("ok") or base <= 0:
            rows.append(_row(f"{b.id}: against a plain shell", None, "info", "no plain shell was found that holds the loads"))
            continue
        # an STL rounds: the plain shell itself reads 1 + 3e-8
        rows.append(_row(f"{b.id}: against a plain shell", v / base, "pass" if v <= 1.001 * base else "fail",
                         f"{v / 1000:.1f} cm^3; a plain ribbed shell sized for the same loads takes {base / 1000:.1f}",
                         unit="of the plain shell", limit={"max": 1.0}, fix="it should beat the plain design"))
    return rows


def pieces(r) -> dict:
    """Every part in one body; the rest of the report is of the largest."""
    from .interior import _measure, _row
    rows = []
    for b in r.parts:
        q = r.loose[b.id]
        rows.append(_row(b.id, 1 + len(q), "fail" if q else "pass", "one body" if not q else
                         f"{len(q)} loose piece{'s' if len(q) > 1 else ''} beside it, {sum(v for v, _ in q):.1f} mm^3 in all, "
                         "the largest here; the rest of this report is of the largest body",
                         unit="bodies", limit={"max": 1}, at=q[0][1] if q else None, fix="join it or leave it out"))
    return _measure("pieces", "Each part is one piece", rows, ("geometry",))


def seams(r) -> dict:
    """Each printed part located on the others: a lip, a tongue or a groove
    that reaches past the seam stops it sliding along the seam."""
    from .interior import AXES, _gaps, _held, _measure, _row, union
    title = "The halves locate each other"
    if len(r.parts) < 2:
        return _measure("seams", title, [_row(r.parts[0].id, None, "info", "one part, no seam")], ())
    base = max(r.parts, key=lambda b: abs(float(b.mesh.volume)))
    top = 2 * math.hypot(r.accuracy()[0], r.accuracy()[0])         # two printed faces, each out by the process
    rows = []
    for b in r.parts:
        if b is base:
            continue
        slides = {}
        for n, d in enumerate(AXES):
            k = n // 2
            gap = _gaps(r.cols(b.id, k).inner(), union([r.cols(o.id, k) for o in r.parts if o is not b]), 1 if n % 2 else -1)
            slides[d] = float(gap.min(initial=np.inf))
        # one way is how it comes off; `assembly` asks what keeps it from going
        loose = sorted((d for d in AXES if slides[d] > top), key=lambda d: slides[d])
        off = max(loose, key=lambda d: slides[d], default=None)
        loose = [d for d in loose if d != off]
        by = _held(b) or _held(base)
        said = ", ".join(f"{d} " + (f"{slides[d]:.1f} mm" if math.isfinite(slides[d]) else "free") for d in loose)
        v = "pass" if not loose else "pass" if by == "screw" else "fail"
        rows.append(_row(b.id, 5 - len(loose), v, "another printed part stops it every way but the one it comes off" if not loose
                         else f"no printed part stops it sliding {said}" + ("; its screws do" if by == "screw" else ""),
                         unit="directions", limit={"min": 5, "within": round(top, 3)},
                         slides={d: round(x, 3) if math.isfinite(x) else None for d, x in slides.items()},
                         fix="a lip or a tongue that reaches past the seam into the other part"))
        rows += _along_the_seam(r, b, base)
    from .closing import closing_rows
    return _measure("seams", title, rows + closing_rows(r), ("process", "geometry"))


def _along_the_seam(r, b, base) -> list:
    """How much of the seam one part covers behind the other's wall, and in how many pieces (`lipruns.around`). No limit: makers
    butt two halves with one hook (12%) and overlap them all round. What fails is a lip the design drew (the product's `lip`)
    that is left in stubs: shorter than carries a push at one place as well as the rest of it (`lipruns.shortest`)."""
    from . import lipruns
    from .closing import _off, _solid
    from .interior import _row
    A, B = _solid(b.mesh), _solid(base.mesh)
    got = lipruns.around(A, B, "xyz".index(_off(A, B)["way"][1])) if A is not None and B is not None else None
    if got is None:
        return []
    lip, p = r.p.get("lip") or {}, got["pieces"]
    # (the lip is on one part: what of the other stands behind it is a ledge or a rib, as a watch front's three under its board;
    # a piece one sample long is not read. What stands taller than the lip is a hook or a rib, and what runs deeper in from the wall than the lip is thick is a rib that
    # ends at it: a desk hub's four ribs that hold its board, 1.2 mm wide and 4 deep, read as stubs)
    owns = [sum(q["length"] for q in p if q["of"] == k) for k in (0, 1)]
    stubs = [q for q in p if lip.get("height") and q["of"] == int(owns[1] > owns[0]) and q["length"] > 0.25
             and q["tall"] <= 1.1 * lip["height"] and q["thick"] <= 1.1 * lip["width"] + 0.1
             and q["length"] < lipruns.shortest(q["tall"], lip["width"]) - 0.3]
    why = f"one part stands behind the other's wall round {100 * got['cover']:.0f}% of the seam, in {len(p)} piece(s)"
    if stubs:
        why += f"; {len(stubs)} of them a stub of the lip, {min(q['length'] for q in stubs):.1f} mm long"
    return [_row(f"{b.id} on {base.id}", len(p), "fail" if stubs else "pass" if lip else "info", why, unit="pieces", around=got["around"],
                 cover=got["cover"], pieces=p, **({"fix": "end the lip before it, or carry it past what cuts it"} if stubs else {}))]


def lumps(r) -> dict:
    """The largest ball inside each part."""
    from scipy import ndimage
    from .interior import _measure, _row
    from .processcheck import _grid
    rows = []
    for b in r.parts:
        pr = _of(b, "process", "type")
        h = float(np.clip(np.ptp(b.mesh.bounds, axis=0).max() / 250, 0.2, 0.5))
        grid, origin = _grid(b.mesh, np.eye(3), None, h)
        d = ndimage.distance_transform_edt(np.pad(grid, 1))[1:-1, 1:-1, 1:-1] * h
        i = np.unravel_index(int(d.argmax()), d.shape)
        ball, at = max(2 * float(d[i]) - h, 0.0), [round(float(x), 1) for x in np.asarray(origin) + np.array(i) * h]
        if pr == "moulding":
            wall = _typical(r, b)
            if wall is None:
                rows.append(_row(b.id, ball, "unmeasured", "no flat wall to compare the thickest place with", at=at))
                continue
            v = "pass" if ball <= 1.15 * wall + h else "warn" if ball <= 1.25 * wall + h else "fail"
            rows.append(_row(b.id, ball, v, f"the thickest place takes a {ball:.1f} mm ball; the wall is {wall:.2f} mm",
                             limit={"max": round(1.25 * wall, 2)}, at=at, fix="core it out so it cools with the wall"))
        elif pr in PLASTIC:
            # what a hollow leaving RIGID of wall all round, and itself no narrower than a wall, would take out
            seed = d - 0.5 * h >= 1.5 * RIGID
            back = 0.0
            if seed.any():
                back = float(((ndimage.distance_transform_edt(~seed) * h <= 0.5 * RIGID) & (d - 0.5 * h >= RIGID)).sum()) * h ** 3
            share = 100 * back / abs(float(b.mesh.volume))
            rows.append(_row(b.id, share, "pass" if share <= IDLE else "fail",
                             f"thickest place takes a {ball:.1f} mm ball; hollows inside {RIGID:g} mm walls would take out "
                             f"{back / 1000:.2f} cm^3", unit="% of the part", limit={"max": IDLE}, at=at, ball=round(ball, 2),
                             fix="hollow it to walls and ribs"))
        else:
            rows.append(_row(b.id, ball, "info", "thickest place; no limit for metal", at=at))
    return _measure("lumps", "No solid lumps", rows, ("shell", "sink"))


def _nearest(p, mesh, n=60000):
    """(mm, point, normal there) of the closest place on `mesh` to each p: exact on the
    triangles of the 6 nearest of `n` surface samples."""
    import trimesh
    from scipy.spatial import cKDTree
    q, f = trimesh.sample.sample_surface(mesh, n, seed=2)
    near = cKDTree(q).query(p, k=6)[1]
    best, at, n = np.full(len(p), np.inf), np.zeros((len(p), 3)), np.zeros((len(p), 3))
    for j in range(6):
        c = trimesh.triangles.closest_point(mesh.triangles[f[near[:, j]]], p)
        d = np.linalg.norm(c - p, axis=1)
        new = d < best
        best, at = np.where(new, d, best), np.where(new[:, None], c, at)
        n = np.where(new[:, None], mesh.face_normals[f[near[:, j]]], n)
    return best, at, n


def _bends(mesh, ext, reach=1.5, n=1500):
    """(points, 1/mm) on the inner face of the outer walls: how much the face
    bends where it neither runs straight nor follows the outside, past what
    the flats of a mesh can add: heights e (rms) off the fit over a patch of
    radius a may be a bend of 2 e / a^2 (a 21 mm lip, truly round, read 0.03)."""
    import trimesh
    from scipy.spatial import cKDTree
    p, f = trimesh.sample.sample_surface(mesh, int(np.clip(12 * mesh.area, 40000, 150000)), seed=0)
    N = mesh.face_normals[f]
    t, at, out_n = _nearest(p, ext)
    own = cKDTree(p)
    q = t > 0.4                                         # not the outside itself
    p, N, t, at, out_n = p[q], N[q], t[q], at[q], out_n[q]
    faces = np.einsum("ij,ij->i", N, p - at) > 0.7 * t  # its back is to the outside ...
    i = np.flatnonzero(faces)
    i = i[own.query(at[i])[0] < 0.6]                    # ... and that outside is this part's own
    if len(i) < 500:
        return np.zeros((0, 3)), np.zeros(0)
    i = np.random.default_rng(0).choice(i, min(4 * n, len(i)), replace=False)
    tree, keep, out = cKDTree(p), [], []
    for m, a in enumerate(i):
        if m >= n and len(out) >= 300:                  # more only where few places are plain enough to read
            break
        q = np.array(tree.query_ball_point(p[a], reach))
        d = p[q] - p[a]
        up = d @ N[a]
        ok = (N[q] @ N[a] > 0.8) & (np.abs(up) < 0.6 * reach)
        if ok.sum() < 14:
            continue
        # a blend at a rib's foot tilts further across the patch than a gentle bend and the outside's own can, where the inside may
        tilt = np.arccos(np.clip(N[q] @ N[a], -1, 1))
        over = np.arccos(np.clip(out_n[q] @ out_n[a], -1, 1))
        turn = over.max()
        # follow it. One that turns on less than the patch's own radius is a sharp edge, which excuses nothing: the
        # rounding inside it is a blend too (a plain tray's 0.6 mm corners read 10.5% lumpy, #179)
        most = 2 * BEND[1] * reach + (turn if turn < 1.0 else 0.0)
        if ((tilt > most) & (tilt < 1.2)).mean() > 0.02:
            continue
        # past a crease of the outside is another face, read from its own side: the crease inside, blunt by 0.06 mm, read as a
        # bend 1.5 mm either side of it (a room sensor's back beside its 45 degree chamfer, 18% where nothing bends)
        past = over > 2 * BEND[1] * reach
        if past.any() and not past.all():
            ok &= cKDTree(d[past]).query(d)[0] > reach / 3         # (and the blend that runs up to it)
        if ok.sum() < 14:
            continue
        e1 = np.cross(N[a], np.eye(3)[int(np.argmin(np.abs(N[a])))])
        e1 /= np.linalg.norm(e1)
        u, v = d[ok] @ e1, d[ok] @ np.cross(N[a], e1)
        A = np.c_[np.ones(len(u)), u, v, u * u / 2, u * v, v * v / 2]
        y = np.c_[up[ok], t[q[ok]]]
        c = np.linalg.lstsq(A, y, rcond=None)[0]
        off = np.sqrt(np.mean((A @ c - y) ** 2, axis=0))
        if off[0] > 0.04:                                          # an edge runs through it
            continue
        ks, kt = 2 * off / (u * u + v * v).max()
        S, T = (np.array([[c[3, j], c[4, j]], [c[4, j], c[5, j]]]) for j in (0, 1))
        w, V = np.linalg.eigh(S)
        if abs(w[0] - w[1]) < 0.3 * np.abs(w).max():               # as round one way as the other: the wall picks
            V = np.linalg.eigh(T)[1]
        out.append(max(np.minimum(np.abs(np.diag(V.T @ S @ V)) - ks, np.abs(np.diag(V.T @ T @ V)) - kt).max(), 0.0))
        keep.append(a)
    return p[keep], np.array(out)


def smooth(r) -> dict:
    """The inner faces of the outer walls, for lumps nobody drew."""
    from .interior import _mesh_of, _measure, _row
    title, rows = "Inner faces are plain or follow the outside", []
    if r.p.get("exterior") is None:
        return _measure("smooth", title, [_row("inner faces", None, "info", "no `exterior` given to read them against")], ())
    ext = _mesh_of(r.p["exterior"], r.base)
    for b in r.parts:
        p, k = _bends(b.mesh, ext)
        if len(k) < 300:
            rows.append(_row(b.id, None, "info", "too little plain inner wall to read"))
            continue
        bad = (k > BEND[0]) & (k < BEND[1])
        share = 100 * float(bad.mean())
        at = [round(float(x), 1) for x in np.median(p[bad], axis=0)] if bad.any() else None
        rows.append(_row(b.id, share, "pass" if share <= LUMPY else "fail",
                         f"{share:.0f}% of its walls' inner face neither runs straight nor follows the outside",
                         unit="% of the face", limit={"max": LUMPY}, at=at,
                         fix="draw the wall at an even thickness and let ribs carry what it cannot"))
    return _measure("smooth", title, rows, ("process",))


def _opens(r, b) -> int:
    """The axis the product opens along at part b: the one its middle and
    the other parts' lie farthest apart on; alone, its shallowest."""
    c = [o.mesh.bounds.mean(axis=0) for o in r.parts if o is not b]
    if not c:
        return int(np.argmin(np.ptp(b.mesh.bounds, axis=0)))
    return int(np.argmax(np.abs(np.mean(c, axis=0) - b.mesh.bounds.mean(axis=0))))


def _idle(r, b, k):
    """(mm3 of sheet that does no work, the biggest one's area, thickness,
    reach and middle) lying across axis k inside part b."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from .interior import Columns, _gaps, _mesh_of
    c = r.cols(b.id, k)
    n, h, t = len(c.cell), c.h, c.hi - c.lo
    e = Columns.of(_mesh_of(r.p["exterior"], r.base), k, r.frame)
    lo, hi = e.across(c.cell, 0.5 * (c.lo + c.hi))
    thin = np.isfinite(lo) & np.isfinite(hi) & (c.lo - lo > 0.6) & (hi - c.hi > 0.6) & (t <= RIGID) & (t > 0.15)
    if not thin.any():
        return 0.0, None
    near, lim = np.zeros(n, bool), max(r.fit(g)[1] for g in r.groups)
    for o in list(r.groups) + [x.id for x in r.parts if x is not b]:
        for side in (-1, 1):
            near |= _gaps(c, r.cols(o, k), side) <= lim
    rank = np.arange(n) - np.searchsorted(c.cell, c.cell)
    idx = np.full((c.nu * c.nv, int(rank.max()) + 1), -1)
    idx[c.cell, rank] = np.arange(n)
    idx = idx.reshape(c.nu, c.nv, -1)
    E = []
    for A, B in ((idx[:-1], idx[1:]), (idx[:, :-1], idx[:, 1:])):
        for i in range(idx.shape[2]):
            for j in range(idx.shape[2]):
                a, q = A[..., i].ravel(), B[..., j].ravel()
                m = (a >= 0) & (q >= 0)
                a, q = a[m], q[m]
                E.append(np.c_[a, q][np.minimum(c.hi[a], c.hi[q]) - np.maximum(c.lo[a], c.lo[q]) > 0.05])
    E = np.concatenate(E)
    root = np.zeros(n, bool)
    for a, q in ((0, 1), (1, 0)):
        root[E[thin[E[:, a]] & ~thin[E[:, q]], a]] = True
    E = E[thin[E].all(axis=1)]
    G = coo_matrix((np.full(2 * len(E), h), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    lab = connected_components(G, directed=False)[1]

    def away(q):
        return dijkstra(G, indices=np.flatnonzero(q), min_only=True) if q.any() else np.full(n, np.inf)
    reach, load = away(root), away(near & thin)
    idle = thin & np.isfinite(reach) & (reach > STAND * t) & (load > STAND * t)
    if not idle.any():
        return 0.0, None
    vol = float(t[idle].sum()) * h * h
    big = np.bincount(lab[idle]).argmax()
    q = idle & (lab == big)
    u, v = c.uv(c.cell[q])
    at = np.zeros(3)
    at[k], at[(k + 1) % 3], at[(k + 2) % 3] = np.median(0.5 * (c.lo + c.hi)[q]), np.median(u), np.median(v)
    return vol, {"area": float(q.sum()) * h * h, "thick": float(np.median(t[q])), "reach": float(reach[q].max()),
                 "at": [round(float(x), 1) for x in at]}


def shelves(r) -> dict:
    """Sheets across the way the product opens that nothing rests on."""
    from .interior import _measure, _row
    title, rows = "No shelf that carries nothing", []
    if r.p.get("exterior") is None or not r.groups:
        return _measure("shelves", title, [_row("shelves", None, "info", "no `exterior` given to tell inside from outside")], ())
    for b in r.parts:
        k = _opens(r, b)
        vol, big = _idle(r, b, k)
        share = 100 * vol / abs(float(b.mesh.volume))
        why = (f"{vol:.0f} mm^3 of shelf across {'xyz'[k]} with nothing on it; the largest is {big['area']:.0f} mm^2, "
               f"{big['thick']:.1f} mm thick, and reaches {big['reach']:.1f} mm from what carries it") if vol >= 1 else \
            f"every shelf across {'xyz'[k]} is short or carries something"
        rows.append(_row(b.id, share, "pass" if share <= IDLE else "fail", why, unit="% of the part", limit={"max": IDLE},
                         fix="take it out, or stand what it should hold on a rib from the nearest wall",
                         **({"at": big["at"]} if big else {})))
    return _measure("shelves", title, rows, ("ribs",))


def open_rows(r) -> list[dict]:
    """Each opening the product draws, against the housing alone."""
    from scipy import ndimage
    from .interior import Columns, _mesh_of, _row, union
    rows, acc = [], r.accuracy()[0]
    for o in r.p.get("openings") or []:
        way = o.get("inward")
        if o.get("shape") is None or not (isinstance(way, str) and len(way) == 2):
            continue
        k = "xyz".index(way[1])
        housing = union([r.cols(b.id, k) for b in r.parts])
        shape = _mesh_of(o["shape"], r.base)
        slots = list(shape.split(only_watertight=False)) or [shape]
        lost, worst = [], 0.0
        for m in slots:
            c = Columns.of(m, k, r.frame)
            mask = c.mask()
            d = ndimage.distance_transform_edt(mask) * c.h
            core = d > min(acc, 0.5 * float(d.max()))          # its edge may be out by the process
            full = np.zeros(mask.size, bool)
            i = np.searchsorted(housing.cell, c.cell)
            for _ in range(int(np.bincount(housing.cell).max(initial=0))):
                j = np.minimum(i, len(housing.cell) - 1)
                ok = housing.cell[j] == c.cell
                full[c.cell[ok & (np.minimum(housing.hi[j], c.hi) - np.maximum(housing.lo[j], c.lo) > acc)]] = True
                i = i + 1
            share = 100 * float(full.reshape(mask.shape)[core].mean())
            worst = max(worst, share)
            if share > SHUT:
                lost.append([round(float(x), 1) for x in m.bounds.mean(axis=0)])
        size = f"{len(slots)} slots" if len(slots) > 1 else "it is"
        rows.append(_row(f"{o.get('id')}: open", worst, "fail" if lost else "pass",
                         (f"{len(lost)} of {size} closed" if len(slots) > 1 else f"{worst:.0f}% of it is filled") + " by the housing"
                         if lost else f"{size} open right through the housing", unit="% filled", limit={"max": SHUT},
                         fix="cut the opening the brief drew", **({"at": lost[:6]} if lost else {})))
    return rows + shape_rows(r)


def _behind(r, o):
    """The space behind a part that fills the opening `o` but for SHUT of it (a watch's display in its window), a Manifold,
    or None: what stands there is the next part's seat. It is neither seen nor in the way of anything that passes."""
    import manifold3d as m3d
    from .interior import _mesh_of
    from .shapes import manifold_from_trimesh
    from .spec import _frame, _leg_direction
    R = _frame(_leg_direction(o["inward"], f"opening {o.get('id')}"))
    T = np.hstack([R, np.zeros((3, 1))])
    hole = manifold_from_trimesh(_mesh_of(o["shape"], r.base)).transform(T)
    wide = hole.project()
    deep = None
    for b in r.comps.values():
        q = manifold_from_trimesh(b.mesh).transform(T) ^ hole
        if q.volume() > 0 and (q.project() ^ wide).area() >= (1 - SHUT / 100) * wide.area():
            z = q.bounding_box()[5]
            deep = z if deep is None else min(deep, z)
    if deep is None:
        return None
    return wide.offset(5.0, m3d.JoinType.Round).extrude(1e3).translate((0, 0, deep)).transform(np.hstack([R.T, np.zeros((3, 1))]))


def shape_rows(r) -> list[dict]:
    """Each opening's outline in the housing against the one drawn, and a square one in front of a round-ended part."""
    from . import featureshape as fs
    from .interior import _mesh_of, _row
    from .shapes import manifold_from_trimesh
    given = [o for o in r.p.get("openings") or [] if o.get("shape") is not None and o.get("inward") is not None]
    if not given:
        return []
    acc = r.accuracy()[0]
    ext = _mesh_of(r.p["exterior"], r.base) if r.p.get("exterior") is not None else None
    try:
        got = fs.openings({b.id: manifold_from_trimesh(b.mesh) for b in r.parts},
                          [{**o, "shape": _mesh_of(o["shape"], r.base), "behind": _behind(r, o)} for o in given], ext, acc)
    except ValueError as e:                            # a mesh that is not closed has no exact section
        return [_row(f"{o.get('id')}: shape", None, "unmeasured", str(e)) for o in given]
    rows = []
    for g in got:
        rows.append(_row(f"{g['id']}: shape", g.get("worst"), {True: "pass", False: "fail", None: "unmeasured"}[g["ok"]], fs.said(g),
                         limit={"max": g.get("limit")}, fix="cut the outline drawn, and nothing else, through the wall",
                         **{k: g[k] for k in ("at", "share", "into", "beyond", "stands") if k in g}))
        for i, b in r.comps.items():
            if g["id"] not in ((b.d.get("alignTo") or {}).get("opening"), *(b.d.get("through") or [])):
                continue
            words = b.id.lower().replace("-", "").replace("_", "")
            kind = b.d.get("connector") or ("usb-c" if "usbc" in words or "typec" in words else None)
            off = fs.round_part(b.mesh, g["cut"], np.asarray(g["inward"]), kind)
            if off is not None and off > g.get("limit", fs.FILE):
                rows.append(_row(f"{i} in {g['id']}: square opening", off, "warn" if g["drawn"] else "fail",
                                 f"{i} ends round and its opening is a rectangle" + (" the exterior draws" if g["drawn"] else "")
                                 + f": its corners stand {off:.2f} mm farther off than its sides", limit={"max": g.get("limit")},
                                 fix="give the opening the part's own outline and one gap all round"))
    return rows


def _typical(r, b):
    """Median thickness where the part's two faces are flat, mm."""
    t = [c.hi - c.lo for c in (r.cols(b.id, k) for k in range(3))]
    t = [x[_flat(c)] for x, c in zip(t, (r.cols(b.id, k) for k in range(3)))]
    t = np.concatenate(t)
    return float(np.median(t)) if len(t) else None


def _flat(c):
    q = np.ones(len(c.cell), bool)
    for end in (c.lo, c.hi):
        g = np.full(c.nu * c.nv, np.nan)
        g[c.cell] = end
        g = g.reshape(c.nu, c.nv)
        s = np.maximum(np.abs(np.roll(g, 1, 0) - g), np.abs(np.roll(g, 1, 1) - g)).ravel()[c.cell]
        q &= s <= 0.25 * c.h
    return q


def _filled(c, step, z0, nz):
    """The columns `c` as a grid of cells `step` columns wide."""
    p = c.h * step
    i, j = c.cell // c.nv, c.cell % c.nv
    q = (i % step == 0) & (j % step == 0)
    nu, nv = (c.nu + step - 1) // step, (c.nv + step - 1) // step
    a = np.clip(np.ceil((c.lo[q] - z0) / p), 0, nz).astype(int)
    b = np.clip(np.floor((c.hi[q] - z0) / p) + 1, 0, nz).astype(int)
    d = np.zeros((nu, nv, nz + 1), np.int32)
    np.add.at(d, (i[q] // step, j[q] // step, a), 1)
    np.add.at(d, (i[q] // step, j[q] // step, np.maximum(a, b)), -1)
    return np.cumsum(d, axis=2)[:, :, :nz] > 0


def _wires(r):
    """[(id, from, to or None for any, mm across, assumed)]."""
    from .wires import cable
    out = []
    for i, w in enumerate(r.p.get("wires") or []):
        ends = [e.get("body") or e.get("component") if isinstance(e, dict) else e for e in (w.get("from"), w.get("to"))]
        d = w.get("diameter")
        if d is None and w.get("cable") is None:
            continue                                        # wiringneeds.py says that its thickness is not said
        if d is None:
            k = cable(w["cable"])
            d = getattr(k, "od", None) or getattr(k, "thickness", None) or 1.0
        out.append((w.get("id") or f"wire-{i}", ends[0], ends[1], float(d), None))
    said = {e for w in out for e in w[1:3]}
    for g, ids in r.groups.items():
        if r.kind[g] == "pouch-cell" and not said & set(ids):
            out.append((f"{g} leads", g, None, 2 * float(cable("awg28-pvc").od),
                        "a pair of AWG 28 leads; say `wires` to change that"))
    return out


def wiring(r) -> dict:
    """Room for each plug, the fingers on it, and each lead (plugroom.py); then whether every connection the product needs is there and
    fully said (wiringneeds.py)."""
    from .interior import _measure
    from . import leadset, plugroom, wiringneeds
    title = "Every connection made, with room for its plug, cable and fingers"
    if r.p.get("wires"):
        r.p = {**r.p, "wires": wiringneeds.plain(r.p["wires"], r.comps)}
    got = plugroom.rows(r, _wires(r))
    laid = leadset.rows(r)
    there = {q["subject"] for q in laid if q["verdict"] == "pass" and q.get("squeeze", 1.0) <= 0.5 * r.h}
    for q in got:                                           # one that lies there, whole and with both ends on, has a way
        if q["verdict"] == "unmeasured" and f"{q['subject']}: its length" in there:
            q.update(verdict="pass", why=f"{q['why']}; it lies there at its full length, so it does")
    got += laid
    got += wiringneeds.rows(r)
    return _measure("wiring", title, got, ("geometry", "finger", "bend", "jst-ph", "jst-sh", "jst-gh", "u.fl", "ffc"))


def service(r) -> dict:
    """What stands between the user and a cell, taking off what is not glued, by the first printed part to stay put, the
    largest first, that lets it out (`waysin.assembly`)."""
    got = None
    for b in sorted(r.parts, key=lambda b: -abs(float(b.mesh.volume))):
        m = _service(r, b.id)
        got = m if got is None or m["verdict"] != "fail" else got
        if got["verdict"] != "fail":
            break
    return got


def _service(r, base: str) -> dict:
    """`service` with the printed part `base` staying put."""
    from .interior import _declared, _held, _measure, _row
    from .waysin import _carried, _slid_way, _snap_way, _way_out
    title = "The battery can be changed"
    cells = [g for g in r.groups if r.kind[g] and "cell" in r.kind[g]]
    if not cells:
        return _measure("service", title, [_row("battery", None, "info", "none found; say `kind` if there is one")], ())
    printed = {b.id: b for b in r.parts}
    bodies, full, _, said = _carried(r, base)
    bare = {v: k for k, v in full.items()}

    def glued(x):
        x = bare.get(x, x)
        # (keeping the lid that is glued on and taking its tray off undoes the same glue)
        return "glue" in (_held(printed[x]), _held(printed[base])) if x in printed else _declared(r, x) == "glue"

    def stuck_(x):
        # its own split says that its hooks have square backs: a pull bends none of them, and nothing else gets at them
        x = bare.get(x, x)
        return x in printed and any(isinstance(h := printed[q].d.get("held"), dict) and h.get("stuck") for q in (x, base))

    def comes(x, left, slide=False):
        o = [y for y in left if y != x] + [base]
        return bool(_way_out(r, x, o) or _snap_way(r, x, o) or (slide and _slid_way(r, x, o)))

    def reach(g, may):
        """What comes off, in order, until `g` does; None when it never does."""
        left, off = list(bodies), []
        while not comes(g, left, True):
            x = next((x for x in left if x != g and may(x) and comes(x, left)), None)
            if x is None:
                return None
            left.remove(x)
            off.append(x)
        # without what never had to come off
        for x in list(off):
            left, ok = list(bodies), True
            for y in [y for y in off if y != x] + [g]:
                ok = ok and comes(y, left, y == g)
                left.remove(y)
            if ok:
                off.remove(x)
        return off
    rows = []
    for g in cells:
        by = _declared(r, g)
        g_ = full[said[g][0]] if g in said else g      # it comes off with the part it is stuck to
        # as it is meant to come apart; by breaking its snaps; by undoing glue as well (each asked only where the last found none: a search is slow)
        ways = [None if stuck_(g_) else reach(g_, lambda x: not glued(x) and not stuck_(x))]
        ways.append(reach(g_, lambda x: not glued(x)) if ways[0] is None and any(stuck_(x) for x in bodies) else ways[0])
        ways.append(reach(g_, lambda x: True) if ways[1] is None else ways[1])
        opened = [] if g_ == g else [g_]
        stuck = [bare.get(x, x) for x in (ways[2] or []) + opened if glued(x)]
        if ways[0] is not None and not any(glued(x) for x in opened):
            need = [bare.get(x, x) for x in ways[0] + opened]
            rows.append(_row(g, len(need), "warn" if by == "glue" else "pass", (
                f"after {', '.join(need)}" if need else "straight out") + ("; it is glued in itself" if by == "glue" else ""),
                unit="parts", limit={"max": "no glued part"}, fix="hold it with a strap or a pull-tab tape"))
        elif ways[1] is not None and not any(glued(x) for x in opened):
            rows.append(_row(g, None, "fail", "only by breaking the snaps between the halves: their backs are square and nothing reaches them to bend them aside",
                             unit="parts", limit={"max": "no glued part"},
                             fix="slope the backs of the hooks (split.snaps.returnAngle), or close it with a screw"))
        else:
            rows.append(_row(g, None, "fail", f"only by undoing glue ({', '.join(stuck)}), which takes heat or solvent"
                             if stuck else "no way out found with straight pulls, snaps and slides", unit="parts",
                             limit={"max": "no glued part"}, fix="close it with a screw or a snap, or give the cell a door"))
    return _measure("service", title, rows, ("battery", "geometry"))


def _outer(r, k, side):
    """(the stretch of printed wall that is the outside in each column, the
    rest of the printed material), seen from `side` of axis k."""
    from .interior import Columns, _mesh_of, union
    parts = union([r.cols(b.id, k) for b in r.parts])
    e = Columns.of(_mesh_of(r.p["exterior"], r.base), k, r.frame)

    def last(c):
        new = c.cell[1:] != c.cell[:-1]
        return np.r_[new, True] if side > 0 else np.r_[True, new]
    top = np.full(e.nu * e.nv, np.inf)
    q = last(e)
    top[e.cell[q]] = (e.hi if side > 0 else e.lo)[q]
    q = last(parts)
    s, rest = parts.take(q), parts.take(~q)
    on = np.abs((s.hi if side > 0 else s.lo) - top[s.cell]) < 0.3
    return s.take(on), rest


def press(r, travel) -> dict:
    """A push on the outer wall must not squeeze what is behind it."""
    from scipy import ndimage
    from .interior import AXES, _gaps, _measure, _row
    from .materials import MATERIALS
    title = "A push on the case does not reach the parts"
    if r.p.get("exterior") is None:
        return _measure("press", title, [_row("case", None, "info", "no `exterior` given")], ())
    mats = [MATERIALS.get(str(_of(b, "material", "name")).lower()) for b in r.parts]
    if any(m is None for m in mats):
        return _measure("press", title, [_row("case", None, "unmeasured", "a part's material is not in the library")], ())
    m = min(mats, key=lambda x: x.E)
    if m.E < SOFT:
        return _measure("press", title, [_row("case", None, "info", f"{m.name} is soft; it is meant to give (see `feel`)")], ())
    asked = {}
    for q in r.p.get("press") or []:
        asked[q.get("face", "+z")] = max(asked.get(q.get("face", "+z"), 0.0), float(q["force"]))
    rows = []
    for n, face in enumerate(AXES):
        k, side = n // 2, 1 if n % 2 else -1
        F = max(PRESS, asked.get(face, 0.0))
        s, rest = _outer(r, k, side)
        t = s.hi - s.lo
        gap = _gaps(s, rest, -side)
        inner = [g for g in r.groups if not r.comps[g].d.get("external")]
        room = np.full(len(s.cell), np.inf)          # how far the wall can go before it squeezes something
        hit, who = np.full(len(s.cell), np.inf), np.full(len(s.cell), -1)
        back = AXES[2 * k + (0 if side > 0 else 1)]
        for i, g in enumerate(inner):
            x = _gaps(s, r.cols(g, k), -side)
            hit = np.minimum(hit, x)
            y = x + travel[g][back]["gap"]
            who, room = np.where(y < room, i, who), np.minimum(y, room)
        # nothing holding the wall from behind; a wall seen end-on is no wall to press
        free = (np.minimum(gap, hit) > 0.05) & (t <= 2 * THICK)
        mask = np.zeros(s.nu * s.nv, bool)
        mask[s.cell[free]] = True
        d = ndimage.distance_transform_edt(np.pad(mask.reshape(s.nu, s.nv), 1))[1:-1, 1:-1] * s.h
        R = float(d.max())
        if R < 3.0:                                  # a stretch smaller than a fingertip
            continue
        i, j = np.unravel_index(int(d.argmax()), d.shape)
        rho = np.hypot(s.cell // s.nv - i, s.cell % s.nv - j) * s.h / R
        q = free & (rho < 1.0)
        th = float(np.median(t[q]))
        w0 = F * R ** 2 * 12 * (1 - m.nu ** 2) / (16 * math.pi * m.E * th ** 3)
        z = np.maximum(rho[q], 1e-6) ** 2
        w = w0 * (1 - z + z * np.log(z))
        over = w - room[q]
        c = int(np.argmax(over))
        bad = over[c] > 0
        at = s.at(int(s.cell[q][c]), float((s.hi if side > 0 else s.lo)[q][c]))
        touch = bool((w > hit[q]).any())
        rows.append(_row(f"{face} face", w0, "fail" if bad else "pass",
                         f"{F:g} N moves {2 * R:.0f} mm of {th:.1f} mm wall {w0:.2f} mm" + (
                             f", which squeezes {inner[who[q][c]]}" if bad else
                             ", on to a part that has room to move" if touch else ", short of what is behind it"),
                         limit={"max": round(float(room[q][c]), 3)} if np.isfinite(room[q][c]) else None, at=at,
                         fix="rib the wall, thicken it, or leave more room behind it"))
    if not rows:
        rows = [_row("case", None, "info", "every stretch of wall is backed up or narrower than a fingertip")]
    return _measure("press", title, rows, ("press", "plate"))


def _bent(poly) -> float:
    """Stress in a section, MPa per N mm of bending, from the worst side: the largest |I^-1 c| over its corners."""
    c = np.asarray(poly.exterior.coords)[:-1] - np.asarray(poly.centroid.coords[0])
    xx, yy, xy = _moments(poly)
    try:
        return float(np.linalg.norm(np.linalg.solve(np.array([[yy, xy], [xy, xx]]), c.T), axis=0).max())
    except np.linalg.LinAlgError:
        return math.inf


def _moments(poly):
    """(int y^2, int x^2, int x y) of a polygon about its centroid."""
    out = np.zeros(3)
    cx, cy = poly.centroid.coords[0]
    for ring, hole in [(poly.exterior, False)] + [(q, True) for q in poly.interiors]:
        P = np.asarray(ring.coords) - [cx, cy]
        x, y, X, Y = P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]
        a = x * Y - X * y
        m = np.array([(a * (y * y + y * Y + Y * Y)).sum() / 12, (a * (x * x + x * X + X * X)).sum() / 12,
                      (a * (x * Y + 2 * x * y + 2 * X * Y + X * y)).sum() / 24])
        out += m * np.sign(a.sum()) * (-1 if hole else 1)
    return out


def standing(mesh, axis: int, side: int, step: float = 0.3) -> list[dict]:
    """What stands free along `side` of `axis`, tip first: [{at, height (tip to where a push bends it worst), bend (1/mm^2:
    stress per N at the tip), area}]. The part's sections `step` apart, each piece followed from its tip down."""
    import shapely
    import shapely.geometry as sg
    from .shapes import manifold_from_trimesh
    u, v = [(1, 2), (2, 0), (0, 1)][axis]              # so the axis is the third of a right-handed set
    M = np.zeros((3, 4))
    M[0, u] = M[1, v] = M[2, axis] = 1.0
    man = manifold_from_trimesh(mesh).transform(M)
    lo, hi = mesh.bounds[:, axis]
    zs = np.arange(lo + 0.5 * step, hi, step)[::-side]
    tips, above = [], []                               # above: (polygon, the tips it carries)
    for z in zs:
        polys = []
        for c in man.slice(float(z)).decompose():
            rings = [np.asarray(q) for q in c.to_polygons()]
            rings.sort(key=lambda P: -abs(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])))
            if c.area() > 0.05:
                polys.append(shapely.make_valid(sg.Polygon(rings[0], rings[1:])))
        polys = [g for q in polys for g in getattr(q, "geoms", [q]) if g.geom_type == "Polygon"]
        for q in polys:
            shapely.prepare(q)
        here = []
        # a piece that stands on two or more is a bridge, or the floor seen from outside: no cantilever
        bridges = [p for p, _ts in above if sum(q.intersects(p) for q in polys) > 1]
        above = [(p, ts) for p, ts in above if not any(p is b for b in bridges)]
        for q in polys:
            mine = sorted({t for p, ts in above if q.intersects(p) for t in ts})
            if not mine and any(q.intersects(p) for p in bridges):
                here.append((q, []))
                continue
            if not mine:
                c = q.representative_point().coords[0]
                w = np.zeros(3)
                w[[u, v]], w[axis] = c, z
                tips.append({"at": [round(float(x), 2) for x in w], "z": z, "bend": 0.0, "height": 0.0, "area": q.area, "thick": 0.0})
                mine = [len(tips) - 1]
            k = None
            for i in mine:
                d = abs(z - tips[i]["z"]) + 0.5 * step
                k = _bent(q) if k is None else k
                if d * k > tips[i]["bend"]:
                    r = q.minimum_rotated_rectangle
                    e = np.linalg.norm(np.diff(np.asarray(r.exterior.coords), axis=0), axis=1)[:2]
                    if e.min() < step:                 # a mesh's sliver, thinner than any wall and than these sections are apart
                        continue
                    c, far = np.asarray(r.exterior.coords), int(np.argmin(e))
                    way, mid = np.zeros(3), np.zeros(3)
                    way[[u, v]], mid[[u, v]], mid[axis] = (c[far + 1] - c[far]) / e.min(), q.representative_point().coords[0], z
                    tips[i].update(bend=d * k, height=d, area=float(q.area), thick=float(e.min()), way=way, root=mid)
            here.append((q, mine))
        above = here
    return tips


def _along(nv, h, cell, lo, hi, patch, steps) -> np.ndarray:
    """The gaps of `patch` and those `steps` cells on between the same two walls: each wall within a cell's width of where it was
    one cell back (45 degrees), so a gap that ends at the ribs' tops goes no further."""
    at, got, edge = {}, set(patch.tolist()), list(patch)
    for a, q in enumerate(cell.tolist()):
        at.setdefault(q, []).append(a)
    for _ in range(steps):
        new = []
        for a in edge:
            u, v = divmod(int(cell[a]), nv)
            for q in ((u - 1, v), (u + 1, v), (u, v - 1), (u, v + 1)):
                for e in at.get(q[0] * nv + q[1], ()) if 0 <= q[1] < nv else ():
                    if e not in got and abs(lo[e] - lo[a]) <= h and abs(hi[e] - hi[a]) <= h:
                        got.add(e)
                        new.append(e)
        edge = new
    return np.array(sorted(got))


def _corner(nv, h, cell, wide) -> bool:
    """Whether a gap is a corner: its width grows by as much as it is followed, 45 degrees between its walls, read as the slope of
    the plane through it. 0.9 for 1, since a drawn 45 is read on cells. The 45 is a choice: a printed brace's own slope."""
    u, v = np.divmod(np.asarray(cell), nv)
    A = np.column_stack([u * h, v * h, np.ones(len(u))])
    if len(u) < 4 or np.linalg.matrix_rank(A - A.mean(0) * [1, 1, 0]) < 2:
        return False
    (a, b, _), *_ = np.linalg.lstsq(A, wide, rcond=None)
    return bool(np.hypot(a, b) >= 0.9)


def _slots(r, b) -> list[dict]:
    """The narrow air gaps of a part, widest patch first (see `slots`). Only the foot of a gap, where both ribs' blends run in
    under a gap wider than the ribs, is none: powder falls out of what opens upward (read on sections of the 67 mm puck,
    1.2 mm ribs 2.0 apart, 1.1 at the floor). Nor is a corner: two walls that open from each other at 45 degrees or more, as under
    a brace and behind a post's sloped back. Nothing wedges in what widens outward (`_corner`)."""
    from scipy import ndimage

    from .interior import TOUCH, Columns, _shared
    out = []
    for k in range(3):
        c = r.cols(b.id, k)
        i = np.flatnonzero(c.cell[1:] == c.cell[:-1])
        wide, side = c.lo[i + 1] - c.hi[i], np.minimum((c.hi - c.lo)[i], (c.hi - c.lo)[i + 1])
        ok = (wide > TOUCH) & (wide < side)
        every, thick, kept = (c.cell[i], c.hi[i], c.lo[i + 1]), side, np.flatnonzero(ok)
        i, wide, side = i[ok], wide[ok], side[ok]
        air = Columns(k, c.u0, c.v0, c.h, c.nu, c.nv, c.cell[i], c.hi[i], c.lo[i + 1])
        free = np.ones(len(i), bool)                    # a lip's groove or a seat has its part in it
        for o in list(r.groups) + [x.id for x in r.parts if x is not b]:
            free &= _shared(air, r.cols(o, k))[0] <= TOUCH
        if not free.any():
            continue
        air, wide, side, kept = air.take(free), wide[free], side[free], kept[free]
        m = air.mask()
        lab, n = ndimage.label(m)
        own, deep = lab.ravel()[air.cell], (2 * c.h * ndimage.distance_transform_edt(m) - c.h).ravel()[air.cell]
        for q in range(1, n + 1):
            j = np.flatnonzero(own == q)
            w, d = float(np.median(wide[j])), float(deep[j].max())
            if d > w + c.h and not _corner(c.nv, c.h, air.cell[j], wide[j]):
                g = _along(c.nv, c.h, *every, kept[j], int(math.ceil(d / c.h)))
                if np.median((every[2] - every[1])[g]) >= np.median(thick[g]):
                    continue
                a = j[len(j) // 2]
                out.append({"width": round(w, 2), "depth": round(d, 2), "area": round(len(j) * c.h ** 2, 1),
                            "beside": round(float(np.median(side[j])), 2),
                            "at": c.at(air.cell[a], 0.5 * (air.lo[a] + air.hi[a]))})
    return sorted(out, key=lambda q: -q["area"])


def _pairs(r, b) -> list[dict]:
    """Where two walls inside a part stand side by side with less air between them than they are thick together, and no part
    in it: one wall, moved by less than its own width or two, would do for both. Largest first. Not a wall beside the case's
    own, which stays where the outside is. Read 2027-01-02 on a 67 mm puck whose board's and cell's stops were each placed
    alone: two, 1.7 and 1.8 mm apart between walls of 1.2; none once the cell's stood in line with the board's (holders alone,
    no webs yet)."""
    from scipy import ndimage

    from .interior import Columns, _shared
    out = []
    for k in range(3):
        c = r.cols(b.id, k)
        if not len(c.cell):
            continue
        new = np.r_[True, c.cell[1:] != c.cell[:-1], True]
        i = np.flatnonzero(~new[:-2] & ~new[1:-1] & ~new[2:])              # neither the first nor the last in its column
        wide, both = c.lo[i + 1] - c.hi[i], np.stack([(c.hi - c.lo)[i], (c.hi - c.lo)[i + 1]])
        # (narrower than either is `_slots`' own; thinner than the columns are apart is a mesh's sliver)
        ok = (wide >= both.min(axis=0)) & (wide < both.sum(axis=0)) & (both.min(axis=0) > c.h)
        i, wide, both = i[ok], wide[ok], both[:, ok]
        air = Columns(k, c.u0, c.v0, c.h, c.nu, c.nv, c.cell[i], c.hi[i], c.lo[i + 1])
        free = np.ones(len(i), bool)
        for o in list(r.groups) + [x.id for x in r.parts if x is not b]:
            free &= _shared(air, r.cols(o, k))[0] <= 0.02
        if not free.any():
            continue
        air, wide, both = air.take(free), wide[free], both[:, free]
        m = air.mask()
        lab, n = ndimage.label(m)
        own, deep = lab.ravel()[air.cell], (2 * c.h * ndimage.distance_transform_edt(m) - c.h).ravel()[air.cell]
        for q in range(1, n + 1):
            j = np.flatnonzero(own == q)
            w = float(np.median(wide[j]))
            if float(deep[j].max()) > w:                                    # (as deep as it is wide, or it is a corner's blend)
                a = j[len(j) // 2]
                out.append({"apart": round(w, 2), "walls": [round(float(x), 2) for x in np.median(both[:, j], axis=1)],
                            "area": round(len(j) * c.h ** 2, 1), "at": c.at(air.cell[a], 0.5 * (air.lo[a] + air.hi[a]))})
    return sorted(out, key=lambda q: -q["area"])


def slots(r) -> dict:
    """Air between two ribs of a part that is too narrow to clear of powder, and two walls where one would do."""
    from .interior import _measure, _row
    from .processcheck import POWDER
    rows, more = [], []
    for b in r.parts:
        twins = _pairs(r, b)
        if twins:
            q = twins[0]
            more.append(_row(f"{b.id}: pairs", len(twins), "warn", f"{len(twins)} pair{'s' if len(twins) > 1 else ''} of walls stand side by side closer "
                             f"than they are thick together; the largest {q['apart']:g} mm apart, {q['walls'][0]:g} and {q['walls'][1]:g} thick",
                             unit="pairs", limit={"max": 0}, at=q["at"], pairs=twins[:10],
                             fix="stand them in one line, so one wall does for both"))
        got, pr = _slots(r, b), b.d.get("process")
        powder = (pr.get("type") if isinstance(pr, dict) else pr) in POWDER
        if not got:
            rows.append(_row(b.id, 0, "pass" if powder else "info", "no slot narrower than the walls beside it", unit="slots"))
            continue
        q = got[0]
        rows.append(_row(b.id, len(got), "fail" if powder else "info",
                         f"{len(got)} narrow slot{'s' if len(got) > 1 else ''}, the largest {q['width']:g} mm wide and "
                         f"{q['depth']:g} deep between walls of {q['beside']:g}" + (": powder stays in it" if powder else ""),
                         unit="slots", limit={"max": 0}, at=q["at"], slots=got[:10],
                         fix="join the two ribs into one, or part them by more than their thickness"))
    return _measure("slots", "No slot too narrow to clear of powder, and no two walls where one would do", rows + more, ("process",))


def _straightened(p, tol):
    """The corners of polyline `p` that stand farther than `tol` off the line through those kept."""
    keep, todo = {0, len(p) - 1}, [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d, q = p[b] - p[a], p[a + 1:b] - p[a]
        n = np.linalg.norm(d)
        off = np.linalg.norm(q - np.outer(q @ d, d) / n ** 2 if n > 1e-9 else q, axis=1)
        i = int(off.argmax())
        if off[i] > tol:
            keep.add(a + 1 + i)
            todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return p[sorted(keep)]


def _runs(p, turn=30.0, most=2.0, least=5) -> list[tuple]:
    """`_teeth` of one straightened edge line `p`."""
    out = []
    if len(p) < least + 2:
        return out
    d = np.diff(p, axis=0)
    n = np.linalg.norm(d, axis=1)
    x = np.cross(d[:-1], d[1:]) / (n[:-1] * n[1:])[:, None]
    bent = (np.linalg.norm(x, axis=1) > np.sin(np.radians(turn))) & (n[:-1] < most) & (n[1:] < most)
    # (about one normal, within 45 degrees: round the corners of a pendant's stepped 1 mm stop an edge turns about three)
    size = np.linalg.norm(x, axis=1)
    back = bent[:-1] & bent[1:] & (np.einsum("ij,ij->i", x[:-1], x[1:]) < -np.sqrt(0.5) * size[:-1] * size[1:])
    run = 0
    for j, yes in enumerate(np.r_[back, False]):
        if yes:
            run += 1
            continue
        if run + 1 >= least:
            out.append((run + 1, float(n[j - run:j + 2].sum()), [round(float(q), 1) for q in p[j - run // 2]]))
        run = 0
    return out


def _teeth(mesh, sharp=25.0, turn=30.0, most=2.0, least=5) -> list[tuple]:
    """[(teeth, mm long, at)] of the ragged runs of a mesh's sharp edges:
    each edge line, straightened to TOOTH, turning back `least` times or more
    in a row by over `turn` degrees within `most` mm."""
    m = mesh.copy()
    m.merge_vertices(digits_vertex=4)
    v, e = m.vertices, m.face_adjacency_edges[m.face_adjacency_angles > np.radians(sharp)]
    at, used, out = {}, np.zeros(len(e), bool), []
    for i, (a, b) in enumerate(e):
        at.setdefault(a, []).append((b, i))
        at.setdefault(b, []).append((a, i))

    def walk(a, b):
        line = [a, b]
        while True:                                      # on along the straightest edge not walked yet
            d, best = v[line[-1]] - v[line[-2]], (-0.5, None, None)
            for x, j in at[line[-1]]:
                if not used[j]:
                    w = v[x] - v[line[-1]]
                    best = max(best, (float(w @ d) / (np.linalg.norm(w) * np.linalg.norm(d) + 1e-12), x, j),
                               key=lambda q: q[0])
            if best[1] is None:
                return line
            used[best[2]] = True
            line.append(best[1])
    for i, (a, b) in enumerate(e):
        if used[i]:
            continue
        used[i] = True
        p = _straightened(v[walk(b, a)[::-1][:-2] + walk(a, b)], TOOTH)
        out += _runs(p, turn, most, least)
    return sorted(out, key=lambda q: -q[1])


def teeth(r) -> dict:
    """Edges left as saw teeth."""
    from .interior import _measure, _row
    rows = []
    for b in r.parts:
        got = _teeth(b.mesh)
        long = sum(q[1] for q in got)
        rows.append(_row(b.id, long, "fail" if got else "pass", "no ragged edge" if not got else
                         f"{len(got)} edge{'s' if len(got) > 1 else ''} run in saw teeth for {long:.0f} mm in all",
                         limit={"max": 0}, at=got[0][2] if got else None,
                         fix="draw the edge as a line; the teeth are steps of the grid it was made on"))
    return _measure("teeth", "Edges run clean", rows, ("process",))


def _sags(mesh, ext, step: float = 1.0, leave: float = 0.4, least: float = 4.0) -> list[tuple]:
    """[(mm long, at)] of the runs of thin ribs' free edges, on sections `step` apart, that bend slowly one way (over
    1 mm at most a radius of 30 and at least of 2) while their height off `ext`, the outside, changes by over `leave`."""
    import trimesh
    from scipy.spatial import cKDTree
    near = cKDTree(trimesh.sample.sample_surface(ext, 200000, seed=0)[0])
    out, du, k = [], 0.25, 4
    for a in range(3):
        o = [i for i in range(3) if i != a]
        for c in np.arange(mesh.bounds[0][a] + 0.5 * step, mesh.bounds[1][a], step):
            sec = mesh.section(plane_normal=np.eye(3)[a], plane_origin=np.eye(3)[a] * c)
            for line in sec.discrete if sec is not None else []:
                p = line[:, o]
                at = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                if at[-1] < 2 * least or np.linalg.norm(p[0] - p[-1]) > 1e-3:
                    continue
                n = int(at[-1] / du)
                P = np.full((n, 3), float(c))
                for i, j in enumerate(o):
                    P[:, j] = np.interp(np.arange(n) * at[-1] / n, at, p[:, i])
                q, h = P[:, o], near.query(P)[0]
                f, b = np.roll(q, -k, 0) - q, q - np.roll(q, k, 0)
                turn = np.arctan2(f[:, 0] * b[:, 1] - f[:, 1] * b[:, 0], (f * b).sum(1))
                turn = (turn + np.roll(turn, 1) + np.roll(turn, -1)) / 3
                way = np.where((np.abs(turn) > 0.03) & (np.abs(turn) < 0.45) & (h > 1.0), np.sign(turn), 0)
                cut = np.r_[0, np.nonzero(np.diff(way))[0] + 1, n]
                for i, j in zip(cut[:-1], cut[1:]):
                    if not way[i] or (j - i) * du < least or np.ptp(h[i:j]) < leave:
                        continue
                    m = (i + j) // 2
                    t = (f[m] + b[m]) / np.linalg.norm(f[m] + b[m])
                    # a rib: just inside its edge, there is air 2 mm to either side
                    inside = np.repeat(P[m][None], 6, 0)
                    inside[:3, o] += 0.4 * np.array([-t[1], t[0]])
                    inside[3:, o] -= 0.4 * np.array([-t[1], t[0]])
                    inside[:, a] += np.tile([0.0, -2.0, 2.0], 2)
                    if any(x[0] and not x[1] and not x[2] for x in mesh.contains(inside).reshape(2, 3)):
                        out.append(((j - i) * du, [round(float(x), 1) for x in P[m]]))
    return sorted(out, key=lambda x: -x[0])


def sags(r) -> dict:
    """Ribs whose free edge hangs or curls."""
    from .interior import _measure, _mesh_of, _row
    title, rows = "Ribs run level or straight", []
    if r.p.get("exterior") is None:
        return _measure("sags", title, [_row("ribs", None, "info", "no `exterior` given to read them against")], ())
    ext = _mesh_of(r.p["exterior"], r.base)
    for b in r.parts:
        got = _sags(b.mesh, ext)
        rows.append(_row(b.id, max((q[0] for q in got), default=0.0), "fail" if got else "pass", "every rib's edge is level or a straight line"
                         if not got else f"a rib's edge hangs or curls in {len(got)} place{'s' if len(got) > 1 else ''}, the longest {got[0][0]:.0f} mm",
                         unit="mm", limit={"max": 0}, at=got[0][1] if got else None,
                         fix="give each rib one height, and end it in a straight line"))
    return _measure("sags", title, rows, ("process",))


def _strays(line, closed: bool, span=1.5, step=0.1):
    """(mm, at) the farthest a polyline (n, 2) lies off a smooth line through it: a cubic through what is within `span`
    of each point along it. Read between its corners, where it turns by 20 degrees within 2 mm (a steep notch by itself
    reads as two); None where no stretch between two is 2 `span` long."""
    d = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(d)]
    keep = np.r_[True, d > 1e-9]
    line, s = line[keep], s[keep]
    if s[-1] < 2 * span:
        return None
    n = int(s[-1] / step)
    at = np.linspace(0.0, s[-1], n + 1)
    p = np.stack([np.interp(at, s, line[:, i]) for i in range(2)], 1)
    if closed:
        p = np.concatenate([p[:-1], p[:-1], p[:-1]])
    if len(p) < 4.0 / step:
        return None
    # the way it runs over the millimetre before each point and after it
    k, i = int(round(1.0 / step)), np.arange(len(p))
    lo, hi = np.maximum(i - k, 0), np.minimum(i + k, len(p) - 1)
    a, b = p - p[lo], p[hi] - p
    turn = np.where(np.minimum(i - lo, hi - i) < 3, 0.0, np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    bent = np.convolve(turn > np.radians(20.0), np.ones(2 * k + 1), "same") > 0
    w = int(round(span / step))
    u = np.arange(-w, w + 1) / w
    B = np.linalg.pinv(np.vander(u, 4))[-1]                                   # the fit's value at the middle, as weights
    fit = np.stack([np.convolve(p[:, i], B[::-1], "valid") for i in range(2)], 1)
    # square to the way it runs there
    along = p[2 * w:] - p[:-2 * w]
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    e = p[w:-w] - fit
    off = np.abs(e[:, 0] * along[:, 1] - e[:, 1] * along[:, 0])
    clear = np.convolve(bent, np.ones(2 * w + 1), "valid") == 0
    if closed:
        m = len(p) // 3
        mid = np.arange(len(off)) + w
        clear &= (mid >= m) & (mid < 2 * m)
    if not clear.any():
        return None
    i = int(np.argmax(np.where(clear, off, -1.0)))
    return float(off[i]), p[i + w]


def _plates(mesh, least=6.0):
    """The flat ribs and webs of a part: [{n (unit), at (mm along n of its middle), wide}], from its flat faces that
    lie back to back, 0.4 to 3 mm of plastic between them, each at least `least` mm^2."""
    m, a = mesh, mesh.area_faces
    n = m.face_normals
    d = np.einsum("ij,ij->i", n, m.triangles_center)
    first = np.sign(n[np.arange(len(n)), np.argmax(np.abs(n) > 0.05, axis=1)])       # a face and the one it backs share a key
    key = np.column_stack([np.round(n * first[:, None], 2), np.round(d * first / 0.05), first])
    _, tag = np.unique(key, axis=0, return_inverse=True)
    tag = tag.ravel()
    area = np.bincount(tag, a)
    faces = []
    for i in np.flatnonzero(area > 0.5 * least):
        q = tag == i
        faces.append((np.average(n[q] * first[q, None], axis=0, weights=a[q]), float(np.average(d[q] * first[q], weights=a[q])), first[q][0], float(area[i])))
    out = []
    for v, x, sign, ar in sorted((f for f in faces if f[2] > 0), key=lambda f: -f[3]):
        back = [(x - y, ar2) for v2, y, s2, ar2 in faces if s2 < 0 and v @ v2 > 0.9998 and 0.4 < x - y < 3.0]
        for wide, ar2 in back:
            c = x - 0.5 * wide
            if ar + ar2 > least and not any(abs(v @ o["n"]) > 0.9998 and abs(c - o["at"]) < 0.1 and abs(wide - o["wide"]) < 0.2 for o in out):
                out.append({"n": v / np.linalg.norm(v), "at": c, "wide": wide})
    return out


def trued(mesh, outside=None) -> list[dict]:
    """How far the flat ribs, webs and walls of a part, and the round bosses and holes that stand clear, stray from the
    shape they are meant to have: [{kind, line, of, face, wide, long, at}], mm. `line`: a rib's top and ends, along its
    middle and 0.05 mm inside each side, and its root, 0.1 mm outside each side, against a smooth line (`_strays`).
    `face`: its sides in sections every 1.5 mm both ways, against the same; a boss's sections against one circle.
    A wall with a side on `outside`, the product's own surface, is as flat as that was drawn, and is left to `smooth`."""
    import manifold3d as m3d
    import shapely

    from .shapes import manifold_from_trimesh
    man = manifold_from_trimesh(mesh)

    def section(cut, z):
        out = shapely.Polygon()
        for q in sorted((shapely.Polygon(q) for q in cut.slice(float(z)).to_polygons() if len(q) > 2), key=lambda q: -q.area):
            out = out.symmetric_difference(q.buffer(0))
        return out

    def strays(edge):
        edge = shapely.line_merge(edge) if edge.geom_type == "MultiLineString" else edge
        got = [_strays(np.asarray(q.coords), q.is_closed) for q in getattr(edge, "geoms", [edge]) if q.geom_type in ("LineString", "LinearRing") and q.length > 0]
        return [q for q in got if q is not None]
    if outside is not None:
        import trimesh
        from scipy.spatial import cKDTree
        skin, f = trimesh.sample.sample_surface(outside, int(np.clip(8 * outside.area, 20000, 400000)), seed=0)
        tree, up = cKDTree(skin), outside.face_normals[f]

        def off(P):
            d, i = tree.query(P)
            return np.where(d < 1.0, np.abs(np.einsum("ij,ij->i", P - skin[i], up[i])), d)
    out = []
    for q in _plates(mesh):
        n, c, w = q["n"], q["at"], q["wide"]
        u = np.eye(3)[int(np.argmin(np.abs(n)))]
        u = u - (u @ n) * n
        u /= np.linalg.norm(u)
        R = np.stack([u, np.cross(n, u), n])
        cut = man.transform(np.c_[R, np.zeros(3)])
        box = np.array(cut.bounding_box()).reshape(2, 3)
        cut = cut ^ m3d.Manifold.cube([*(box[1] - box[0] + 2)[:2], w + 3.0]).translate([*(box[0] - 1)[:2], c - 0.5 * w - 1.5])
        mid, lo, hi, under, over = (section(cut, c + s) for s in (0.0, -0.35 * w, 0.35 * w, -0.5 * w - 0.5, 0.5 * w + 0.5))
        past = shapely.union_all([under, over])
        # (a rib that runs out on a wall is no swelling of the wall: what goes on from what stands there, down to 0.1 mm,
        # and is no wider than a rib)
        low = [q for s in (-0.5 * w - 0.1, 0.5 * w + 0.1) for t in [section(cut, c + s)] for q in getattr(t, "geoms", [t])]
        tail = shapely.union_all([q.difference(q.buffer(-1.5).buffer(1.5)) for q in low if q.intersects(past)]).buffer(0.3)
        # the plate itself: what stands between two faces, away from the walls and the ribs it meets
        plate = mid.intersection(lo).intersection(hi).difference(past.buffer(0.3)).buffer(-0.35 * w).buffer(0.35 * w)
        for p in getattr(plate, "geoms", [plate]):
            if p.is_empty or p.area < 4.0:
                continue
            if outside is not None:
                g = np.stack(np.meshgrid(*[np.linspace(p.bounds[i], p.bounds[i + 2], 7) for i in (0, 1)]), -1).reshape(-1, 2)
                g = np.vstack([g[shapely.contains_xy(p, g[:, 0], g[:, 1])], p.representative_point().coords])
                if any(np.median(off(np.c_[g, np.full(len(g), c + s)] @ R)) < 0.3 for s in (-0.5 * w, 0.5 * w)):
                    continue
            away, rows = p.buffer(0.45 * w + 0.35).difference(past.buffer(0.6)), []
            for s in (0.0, 0.5 * w - 0.05, 0.05 - 0.5 * w):
                got = section(cut, c + s) if s else mid
                rows += [("top", d, [*x, c + s]) for d, x in strays(got.boundary.intersection(away))]
            foot = p.buffer(0.6).intersection(mid.buffer(-0.3))
            for s in (0.5 * w + 0.1, -0.5 * w - 0.1):
                rows += [("root", d, [*x, c + s]) for d, x in strays(section(cut, c + s).boundary.intersection(foot))]
            faces, b, flat = [], p.bounds, p.buffer(-0.5).difference(tail)
            slab = m3d.Manifold.cube([b[2] - b[0], b[3] - b[1], w + 2.0]).translate([b[0], b[1], c - 0.5 * w - 1.0])
            part = cut ^ slab
            for k in (0, 1):
                turned = part.rotate([90, 0, 0] if k else [0, -90, 0])      # its plane becomes a line of the section
                for x in np.arange(b[k] + 0.75, b[k + 2] - 0.4, 1.5):
                    on = flat.intersection(shapely.LineString([(x, b[1] - 1), (x, b[3] + 1)] if k == 0 else [(b[0] - 1, x), (b[2] + 1, x)]))
                    if on.length < 4.0:
                        continue
                    got = section(turned, x).boundary
                    for piece in getattr(on, "geoms", [on]):
                        e = np.sort(np.asarray(piece.coords)[:, 1 - k])
                        near, far = -c - 0.5 * w - 0.4, -c + 0.5 * w + 0.4
                        zone = shapely.box(e[0], near, e[1], far) if k else shapely.box(near, e[0], far, e[1])
                        faces += [(d, [y[0], x, -y[1]] if k else [x, y[1], -y[0]]) for d, y in strays(got.intersection(zone))]
            if not rows and not faces:
                continue
            top = max(rows, key=lambda r: r[1], default=("top", 0.0, [*p.representative_point().coords[0], c]))
            face = max(faces, key=lambda r: r[0], default=(0.0, top[2]))
            at = top[2] if top[1] >= face[0] else face[1]
            out.append({"kind": "rib", "line": round(top[1], 3), "of": top[0], "face": round(face[0], 3), "wide": round(w, 2),
                        "long": round(math.hypot(b[2] - b[0], b[3] - b[1]), 1), "at": [round(float(t), 1) for t in R.T @ np.array(at)]})
    return out + _round(man)


def _round(man, step=1.0) -> list[dict]:
    """The round bosses and holes along the axes that stand clear for 3 mm or more, as `trued` lists them."""
    out, box = [], np.array(man.bounding_box()).reshape(2, 3)
    for k, turn in enumerate(([0, -90, 0], [90, 0, 0], [0, 0, 0])):               # (as above: k's planes level, seen as (-z, y), (x, -z), (x, y))
        turned, seen = man.rotate(turn), {}
        for z in np.arange(box[0, k] + 0.5 * step, box[1, k], step):
            for p in turned.slice(float(z)).to_polygons():
                p = np.asarray(p)
                if len(p) < 8 or not 1.5 < np.ptp(p[:, 0]) < 20 or abs(np.ptp(p[:, 0]) - np.ptp(p[:, 1])) > 0.5:
                    continue
                c = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p * p).sum(1), rcond=None)[0]
                r = math.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 0.0))
                off = np.abs(np.linalg.norm(p - c[:2], axis=1) - r)
                if np.median(off) < 0.03 and off.max() < 0.6:                # (a shape that is only near round is off all along)
                    near = next((q for q in seen if math.hypot(q[0] - c[0], q[1] - c[1]) < 0.2 and abs(q[2] - r) < 0.2), None)
                    seen.setdefault(near or (c[0], c[1], r), []).append((float(off.max()), float(z)))
        for (x, y, r), rows in seen.items():
            if len(rows) * step < 3.0:
                continue
            d, z = max(rows)
            at = [[z, y, -x], [x, z, -y], [x, y, z]][k]
            out.append({"kind": "round", "line": 0.0, "of": "top", "face": round(d, 3), "wide": round(2 * r, 2), "long": round(len(rows) * step, 1),
                        "at": [round(float(t), 1) for t in at]})
    return out


def ribs(r) -> dict:
    """The ribs and webs of each part run true. A warning, not a fail, until the shared cases have been read with it."""
    from .interior import _measure, _mesh_of, _row
    rows = []
    ext = None if r.p.get("exterior") is None else _mesh_of(r.p["exterior"], r.base)
    for b in r.parts:
        got = trued(b.mesh, ext)
        if not got:                                        # a round pendant's holders are short blocks and rings
            rows.append(_row(b.id, None, "info", "no rib, web or boss long enough to run off true"))
            continue
        w = max(got, key=lambda q: max(q["line"], q["face"]))
        off, bad = max(w["line"], w["face"]), [q for q in got if max(q["line"], q["face"]) > TRUE]
        what = "its sides" if w["face"] >= w["line"] else "its foot" if w["of"] == "root" else "its edge"
        rows.append(_row(b.id, off, "warn" if bad else "pass", f"{len(got)} ribs, webs and bosses, none off its line or its flat by more than {off:.2f} mm" if not bad else
                         f"{len(bad)} of {len(got)} ribs, webs and bosses run off true; the worst is {off:.2f} mm out along {what}",
                         limit={"max": TRUE}, at=w["at"], ribs=sorted(bad, key=lambda q: -max(q["line"], q["face"]))[:10],
                         fix="draw the rib's outline and its faces; these are the steps of the grid it was made on"))
    return _measure("ribs", "Ribs run true", rows, ("process",))


def snap_arms(r) -> list:
    """Where the product's snaps catch, as the closing reading finds them on the solids; [] where it cannot tell."""
    from .closing import closing_rows
    closing_rows(r)
    return [c["at"] for cs in (getattr(r, "_catches", None) or {}).values() for c in cs]


def _foot(man, t, axis: int, side: int) -> tuple | None:
    """(radius, mm, of the corner where what stands free meets what it stands on, its thickness there), the sharper of the two
    sides it bends toward, or None where no corner is there to read."""
    from .snaproot import ROOT, radius
    up = np.zeros(3)
    up[axis] = side
    at = t["root"] + min(0.6 * t["height"], 1.5 * t["thick"]) * up
    got = [radius(man, at, s * t["way"], -up, t["thick"], 0.0, most=ROOT * t["thick"]) for s in (1.0, -1.0)]
    return min((g for g in got if g), key=lambda g: g[0] / g[1], default=None)


def posts(r) -> dict:
    """A sideways push on what stands free inside must not break it off."""
    from .interior import AXES, _gaps, _held, _measure, _row, union
    from .am import build_vector, parse_build_direction
    from .joints import _strengths, _utilization
    from .materials import MATERIALS
    from .shapes import manifold_from_trimesh
    from .waysin import _undercuts
    title = "What stands free inside takes a knock"
    if len(r.parts) < 2:
        return _measure("posts", title, [_row(r.parts[0].id, None, "info", "one part: nothing opens")], ())
    base = max(r.parts, key=lambda b: abs(float(b.mesh.volume)))
    rows = []
    for b in r.parts:
        m = MATERIALS.get(str(_of(b, "material", "name")).lower())
        if m is None:
            rows.append(_row(b.id, None, "unmeasured", "its material is not in the library"))
            continue
        if m.E < SOFT:
            rows.append(_row(b.id, None, "info", f"{m.name} is soft; what stands in it bends and comes back"))
            continue
        # the way it opens, toward the others: where the least stands over it (a snap's tooth, or nothing), and of those the way
        # with most room to go. By room alone a case shut by snaps opened sideways, where only its lip's clearance is
        over = _undercuts(r, b.id, [o.id for o in r.parts if o is not b])
        gap = {d: float(_gaps(r.cols(b.id, n // 2).inner(), union([r.cols(o.id, n // 2) for o in r.parts if o is not b]),
                              1 if n % 2 else -1).min(initial=np.inf)) for n, d in enumerate(AXES)}
        off = max(gap, key=lambda d: (-round(over[d] / (2 * r.h)), gap[d], -gap[('+' if d[0] == '-' else '-') + d[1:]]))      # (of several, away from what it rests on)
        k, side = AXES.index(off) // 2, -1 if AXES.index(off) % 2 else 1
        build = b.d.get("build")
        n3 = np.zeros(3)
        n3[k] = 1.0
        strong = 1.0 / _utilization(np.outer(n3, n3), _strengths(m, _of(b, "process", "type")), None if build in (None, "auto") else build_vector(parse_build_direction(build)))
        found = [dict(t, use=PRESS * t["bend"] / strong) for t in standing(b.mesh, k, side)]
        weak = sorted((t for t in found if t["use"] > 1.0 and t["height"] > STAND * t["thick"]), key=lambda t: -t["use"])
        told = (b.d.get("held") or {}).get("at") if isinstance(b.d.get("held"), dict) else None
        snaps = "snap" in (_held(b), _held(base)) and not told
        arms, near = told or (snap_arms(r) if snaps or any(_held(o) == "snap" for o in r.parts) else []), lambda t: min(np.linalg.norm(np.delete(np.subtract(t["at"], a), k)) for a in arms) <= 4.0     # noqa: E731
        bent = [t for t in weak if near(t)] if arms else []
        weak = [t for t in weak if not any(t is q for q in bent)]
        flex = snaps and not arms                          # its snaps could not be read, so any of these may be one
        if bent and not told:                              # made thin to bend: what holds it in the closed product is its catch, and only an open one meets a finger
            rows.append(_row(f"{b.id}: snap arms", bent[0]["use"], "warn", f"{len(bent)} snap arms would each break at {PRESS / bent[0]['use']:.1f} N on the tip while the product is open; the "
                             f"worst is {bent[0]['height']:.1f} mm tall and {bent[0]['thick']:.1f} thick", unit="stress over strength", limit={"max": 1.0}, at=bent[0]["at"],
                             fix="a wider arm takes more and bends as far"))
        w = weak[0] if weak else max((t for t in found if not any(t is q for q in bent)), key=lambda t: t["use"], default=None)
        if w is None:
            continue
        # how round each foot is, where the peak in its corner would pass what the post itself takes (snaproot.rise). A warning: on
        # tetrahedra, read over the length a printed part averages stress on, a 2.7 mm post was 12 % stronger on a 1.2 mm
        # round than on a square corner (2.09 and 1.87), not the 60 % or so the sharp-corner formula gives
        from .snaproot import rise
        solid = manifold_from_trimesh(b.mesh)
        for t in found:                                     # (a snap's own root is read in closing.py)
            if "way" in t and t["height"] > STAND * t["thick"] and t["use"] <= 1.0 and not (arms and near(t)):
                f = _foot(solid, t, k, side)
                if f and t["use"] * rise(f[0] / f[1]) > 1.0:
                    t["round"] = f
        sharp = sorted((t for t in found if "round" in t), key=lambda t: t["round"][0] / t["round"][1])
        if sharp:
            q = sharp[0]
            rows.append(_row(f"{b.id}: feet", round(q["round"][0], 2), "warn", f"{len(sharp)} of {len(found)} stand on a sharp foot: {q['round'][0]:.2f} mm round under "
                             f"{q['round'][1]:.1f} mm", unit="mm", at=q["at"],
                             fix="round the foot by up to 0.6 of its thickness (a study's preserve takes `blend`)"))
        rows.append(_row(b.id, w["use"], ("warn" if flex else "fail") if weak else "pass",
                         f"{len(weak)} of {len(found)} would break off at {PRESS:g} N; the worst is {w['height']:.1f} mm tall and "
                         f"{w['thick']:.1f} thick" + (" (a snap's own arm may be one)" if flex else "") if weak else
                         f"{len(found) - len(bent)} stand free, and none taller than {STAND:g} of its thickness breaks at {PRESS:g} N", unit="stress over strength",
                         limit={"max": 1.0}, at=w["at"], posts=[{k_: t[k_] for k_ in ("at", "height", "thick", "use")} for t in weak],
                         fix="make it thicker, give it a second leg (a tee), or run it into the wall or rib beside it"))
    return _measure("posts", title, rows, ("press",))
