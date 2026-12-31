"""Modem Dream Recorder as an enclosure case: `python -m loadpath.evals.truth.dream_recorder OUT_DIR`.

Builds, from the two pinned shells (`dream-recorder-front`, `dream-recorder-back`), the exterior (the back shell's outer skin,
sealed with `envelope.seal_mesh` at 0.6 mm), the mouth where the front shell mates, the front as the given door, and
the briefs (`brief-pi-cradle.json` is the one that designs). Then: `loadpath enclosure OUT_DIR/brief-pi-cradle.json
--quick --run`. Run it from a normal working directory, not a network mount (numba caches next to the cwd).

Brief to build (Connor 2026-12-23: the original is a subD Blender model with the components cut out of one dense
mesh, never optimized): the LOOK is the published exterior, cleaned of that construction (sealed, openings declared,
decimated: `clean_exterior`); the FUNCTION is the parts list (Pi 5 + cooler, 7.9 in display, USB-C, touch sensor) and its
use (a bedside device that is handled and dropped); loadpath builds the interior, and the result is compared with the
original's printed shells on mass, six views and exterior deviation. Only the surface is taken from the original.

How it goes together (`FRONT`, `DISPLAY`, `PI`, `PORTS`; read 2026-12-31 by placing the makers' STEP files in the shells): the front
is slid 10.66 mm down its own z, not mirrored, until its rim meets the back's and its 15 tabs (5.80 mm wide, 3.80 tall)
stand in the back's 15 slots (6.07 wide, 3.77 deep), a press fit. The display's glass lies on the front's pocket floor; the Pi stands on 15 mm
stand-offs on the display's 58 x 49 mm bosses, turned half round, off centre. The published openings confirm it: the
cooler's fan falls 0.2 mm from the axis of the fan duct and the USB-C socket under the cable outlet. (Until then the
front was mirrored here, tabs outward, and the Pi centred: 66 mm tall instead of 61.3, the Pi 27 mm from its place.)

Sources of every number: display, 208 x 69.8 mm glass, 7.8 mm to the LCD's back, bosses 14 mm above the glass: Waveshare's 3D
drawing STEP. Pi 5 board, ports and holes: Raspberry Pi's STEP; top of the cooler: Waveshare's outline drawing.
Stand-offs 15 mm and the Pi on the display's back: assembly guide (steps 13-15).
ASSUMED: masses (Pi 5 + cooler 0.085 kg, display 0.19 kg, front 0.09 kg), a 200 g drop on every face.

`grade(back, front)` scores somebody's own pair of shells against the published pair: `python -m
loadpath.evals.truth.dream_recorder --grade back.stl front.stl` (z up out of the back, parting plane at z = 0).
"""
import json
import os
import sys

import numpy as np

FRONT = (0.0, 0.0, -10.66)                              # added to the published front to close it on the published back
DISPLAY = ((6.3, 75.67, -8.66), (214.3, 145.47, -0.86))   # glass and LCD; its circuit board and bosses reach z = 5.34
PI = ((54.75, 80.67, 18.89), (143.25, 138.3, 34.74))     # board, pins, cooler
PORTS = ((54.75, 80.67, 18.89), (76.4, 138.3, 37.87))      # its USB and Ethernet sockets, taller than the cooler


def assembled(front):
    """The published front moved onto the published back (a copy)."""
    f = front.copy()
    f.apply_translation(FRONT)
    return f


def exposed(mesh, points, normals, rays=48, open_=0.5):
    """Which surface points look out into the open: at least `open_` of the directions over the surface leave without
    meeting the mesh. Half: a face on a convex
    outside sees out all round, the wall of a hole or slot at most the half of its view that points up it, a point inside
    only what the grille and slots let through."""
    import igl

    shut = igl.ambient_occlusion(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32),
                                 np.asarray(points, float), np.asarray(normals, float), rays)
    return 1.0 - np.asarray(shut).ravel() >= open_


def grade(back, front, ref_back, ref_front, n=20000):
    """A rebuilt pair of shells, assembled, against the published pair, assembled (all trimesh, mm). `outside`: distance
    from the published outer surface to the rebuilt one, per shell (it cannot see a face the published pair lacks);
    `clash`: how deep the display, the Pi and the other shell reach into each shell, 0 when nothing touches;
    `cm3`: solid volumes. No pass mark: these are the numbers to compare entries by."""
    import igl
    import trimesh

    A = lambda m: (np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))
    gap = lambda P, m: np.sqrt(igl.point_mesh_squared_distance(np.asarray(P, float), *A(m))[0])

    def deep(P, m):
        w = np.asarray(igl.fast_winding_number(*A(m), np.asarray(P, float))) > 0.5
        return float(gap(P[w], m).max()) if w.any() else 0.0

    whole, out = trimesh.util.concatenate([ref_back, ref_front]), {"outside": {}, "clash": {}, "cm3": {}}
    parts = {k: trimesh.creation.box(bounds=b).sample(n, seed=0) for k, b in (("display", DISPLAY), ("pi", PI), ("ports", PORTS))}
    for name, ours, ref, other in (("back", back, ref_back, front), ("front", front, ref_front, back)):
        P, f = ref.sample(n, return_index=True, seed=0)
        d = gap(P[exposed(whole, P, ref.face_normals[f])], ours)
        out["outside"][name] = {"median": float(np.median(d)), "p99": float(np.percentile(d, 99)), "max": float(d.max())}
        out["clash"][name] = {**{k: deep(Q, ours) for k, Q in parts.items()}, "other shell": deep(other.sample(n, seed=0), ours)}
        out["cm3"][name] = {"ours": float(ours.volume / 1e3), "published": float(ref.volume / 1e3)}
    return out


def bridged_openings(union, sealed, pitch=0.6, ball=3.0, min_mm3=20.0, max_span=100.0):
    """The openings the sealed skin bridges, as closed meshes: the region the sealed skin encloses and the original shells
    do not (generalized winding number on a grid of `pitch`), less what a ball of radius `ball` can fill (the product's own
    cavity, thicker than the ball), leaves the grille holes, slots and seams. Pieces under `min_mm3` are noise; pieces over
    `max_span` mm across are the seam between the two shells (a gap, not an opening). Assumption: any 3 mm-wall-thin void a
    shell has and the sealed skin does not is a drawn opening."""
    import igl
    import trimesh
    from scipy import ndimage as ndi
    from skimage import measure

    lo = np.minimum(union.bounds[0], sealed.bounds[0]) - 2
    hi = np.maximum(union.bounds[1], sealed.bounds[1]) + 2
    n = np.ceil((hi - lo) / pitch).astype(int)
    axes = [lo[i] + np.arange(n[i]) * pitch for i in range(3)]

    def inside(m):
        out = np.zeros(n, bool)
        V, F = np.asarray(m.vertices, float), np.asarray(m.faces, np.int32)
        for i in range(0, n[0], 40):
            X, Y, Z = np.meshgrid(axes[0][i:i + 40], axes[1], axes[2], indexing="ij")
            w = igl.fast_winding_number(V, F, np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1))
            out[i:i + 40] = (np.asarray(w) > 0.5).reshape(X.shape)
        return out

    void = inside(sealed) & ~inside(union)
    k = int(np.ceil(ball / pitch))
    g = np.mgrid[-k:k + 1, -k:k + 1, -k:k + 1] * pitch
    b = (g ** 2).sum(0) <= ball * ball
    thin = void & ~ndi.binary_dilation(ndi.binary_opening(void, structure=b), structure=b)
    lab, cnt = ndi.label(thin)
    out = []
    for i in range(1, cnt + 1):
        m = lab == i
        idx = np.argwhere(m)
        if m.sum() * pitch ** 3 < min_mm3 or ((idx.max(0) - idx.min(0) + 1) * pitch).max() > max_span:
            continue
        m = ndi.binary_dilation(m)       # one node past the skin on both sides, so the cut opens it (two cut the webs between neighbours loose)
        pad = np.pad(m, 1)
        v, f, _, _ = measure.marching_cubes(pad.astype(float), 0.5, spacing=(pitch,) * 3)
        h = trimesh.Trimesh(v + lo - pitch, f)
        if h.volume < 0:
            h.invert()                                   # marching cubes of the void came out inside-out (volume < 0)
        if h.bounds[0][2] > -1.0:                       # the front is the given door, cut away whole; only the back's openings matter
            out.append(h)
    return out


def clean_exterior(mesh, reduction=0.9):
    """The intended outer surface without the original's construction: the 0.4 M triangles a subD cage and its cut-outs
    left (voxel facets at 0.6 mm pitch) decimated by `reduction`; returns (mesh, report) with the two-way distance to
    the dense surface. Measured on this exterior: 0.9 leaves 28k triangles, source-to-clean p99 0.013 mm, worst 0.35 mm
    at a few edges; 0.95 loses 0.44 mm, 0.97 half a millimetre and the grille edges. Assumption: a printed shell does
    not carry detail under the 0.4 mm nozzle, so a worst 0.35 mm is below what the part can hold."""
    import fast_simplification as fs
    import igl
    import trimesh

    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)
    v, f = fs.simplify(V.astype(np.float32), F, target_reduction=reduction, agg=5)
    pick = np.random.default_rng(0).choice(len(F), min(20000, len(F)), replace=False)
    d = np.sqrt(igl.point_mesh_squared_distance(V[F[pick]].mean(1), v.astype(float), f)[0])
    return trimesh.Trimesh(v, f), {"faces": int(len(f)), "from": int(len(F)), "p99": float(np.percentile(d, 99)), "max": float(d.max())}


def build(out):
    import manifold3d as mf
    import trimesh

    from ... import envelope

    back, front = published()
    union = trimesh.boolean.union([front, back], engine="manifold")
    sealed, rep = envelope.seal_mesh(union.vertices, union.faces, pitch=0.6)
    M = lambda t: mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))
    box = lambda lo, hi: trimesh.creation.box(bounds=[lo, hi])
    mouth = box([33.1, 75.8, -1.0], [198.9, 148.8, 2.6])   # the back's own cavity mouth at z = 0 (section of the back shell)
    holes = bridged_openings(union, sealed)
    # Decimated first, cut after: a decimator run on the cut skin collapsed edges across the thin grille walls and left
    # 288 open edges round the openings (the design then failed "not a valid manifold" at the first slot, and its pinch
    # fill spent over an hour on the dense skin); the booleans of manifold3d leave every cut closed.
    sealed, rep["clean"] = clean_exterior(sealed)
    r = M(sealed) - M(box([-20, 40, -20], [240, 180, 0.0])) - M(mouth)
    for h in holes:
        r = r - M(h)
    r = r.to_mesh()
    ext = trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts)
    # the cut leaves specks (a few triangles, hundreds of them) that decomposed into 800+ bodies and 12 GB downstream
    ext = trimesh.util.concatenate([p for p in ext.split(only_watertight=False) if len(p.faces) >= 100])
    os.makedirs(out, exist_ok=True)
    ext.export(os.path.join(out, "exterior-with-mouth.stl"))
    mouth.export(os.path.join(out, "mouth.stl"))
    for j, h in enumerate(holes):
        h.export(os.path.join(out, f"opening-{j}.stl"))
    front.export(os.path.join(out, "front-door.stl"))
    box(*DISPLAY).export(os.path.join(out, "display.stl"))
    trimesh.boolean.union([box(*PI), box(*PORTS)], engine="manifold").export(os.path.join(out, "pi5-with-cooler.stl"))
    brief = {"name": "dream-recorder", "description": "Dream Recorder, brief to build: LOOK = the published exterior cleaned of its subD construction (sealed, openings declared, decimated); FUNCTION = hold a 7.9 in display, a Pi 5 with cooler and the front door, and survive a 200 g bedside drop; build the interior and compare with the original shells (443 g and 105 g if printed solid; 142 g and 65 g by the designers' own G-code at 15% infill, supports left out).", "exterior": "exterior-with-mouth.stl", "skin": 2.0,
             "openings": [{"id": "front", "shape": "mouth.stl", "inward": "+z"}] +
                         [{"id": f"opening-{j}", "shape": f"opening-{j}.stl"} for j in range(len(holes))],
             "components": [
                 {"id": "display", "shape": "display.stl", "place": "given", "external": True, "mount": False, "mass": 0.19},
                 {"id": "pi", "shape": "pi5-with-cooler.stl", "place": "given", "mass": 0.085, "watts": 8.0,
                  "mount": {"type": "cradle", "side": "+z"}},
                 {"id": "front", "shape": "front-door.stl", "place": "given", "external": True, "mount": False, "mass": 0.09}],
             "assembly": ["pi", "display", "front"], "rest": "-z",
             "loads": {"drop": {"g": 200, "faces": ["-z", "+z", "-x", "+x", "-y", "+y"]}},
             "material": "pla", "process": "fdm", "minMember": 1.2, "goal": {"safetyFactor": 1.5}, "resolution": {"pitch": 1.2}}
    with open(os.path.join(out, "brief-pi-cradle.json"), "w") as fh:
        json.dump(brief, fh, indent=1)
    return rep


def published():
    """(back, front) as published, assembled."""
    import trimesh

    from . import fetch

    src = {x["id"]: x for x in fetch.load_manifest()["sources"]}
    get = lambda i: trimesh.load(fetch.fetch(src[i])[0])
    return get("dream-recorder-back"), assembled(get("dream-recorder-front"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--grade"]:
        import trimesh

        print(json.dumps(grade(*[trimesh.load(p) for p in sys.argv[2:4]], *published()), indent=1))
    else:
        print(build(sys.argv[1] if len(sys.argv) > 1 else "dream-recorder-case"))
