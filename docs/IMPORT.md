# CAD in: a STEP or STL part as a study

Fusion's generative workspace starts from a body you modelled, and has you
click the faces it bolts on by, the bores its shafts run in and the faces it
must not grow over. Most of that is already in the geometry. `loadpath
import` reads the part, finds it, and writes a study for you to finish:

```bash
pip install "loadpath[step]"                         # OpenCascade, for STEP (STL needs nothing)
loadpath import bracket.step --features-only         # the interfaces, one line each, with ids
loadpath import bracket.step --out draft/ --material pa12 --process sls \
    --support face-1-mount --load bore-0=0,0,-250    # the real setup, no placeholder
loadpath run draft/bracket.study.json --out out/
```

Each `--load` is its own load case. `--space part` (the default) only takes
material away from the part as drawn, so for "lighter, same envelope" use
`--space box` (or `hull`): the `todo` in the output says so. `--ring T` keeps
an exact T mm tube round every bore, written as a cylinder in the study so the
wall is readable, instead of the default ring cut to the part.

Without `--support` / `--load` the draft carries the suggested setup and a
placeholder force, and the command's `todo` says so; without `--material` it
says the material is the default (PETG, FDM).

MCP: `loadpath_import_cad(path, out_dir, material, process, support, loads, product)`. Python: `loadpath.cadimport`
(`load_part`, `detect_features`, `suggest_setup`, `draft_study`,
`import_part`).

## What it finds

- **Bores.** Concave cylinders, merged across the faces CAD splits them into,
  with their coaxial steps stacked into one bore (a counterbored M3 is one bore
  with a 1.7 and a 3.0 mm segment). Each has its axis, ends, radius, whether it
  goes through, and a kind: `bolt` up to M6 clearance (3.6 mm radius), else
  `bore` (a bearing seat, a shaft, a socket). A hole finished by other walls
  counts too (a printed hole's teardrop roof, a D's flat, a keyway): its arcs
  must hold a pin, and seen from its axis the walls must close with the circle
  the larger part of the void. A flat is listed on its segment
  (`flats`: direction and distance from the axis) and the hole kept clear stops
  at it. Fillets, slot ends, open notches, the round corners of a pocket and
  convex cylinders (bosses, listed apart) are not bores.
- **Mounting faces.** Planar faces of at least 1% of the surface that nothing of the
  part covers (rays from the face escape), with the bolt holes that open onto
  each.
- **Interfaces.** A face with two or more bolts (`bolted-face`), bolts that share
  a plane without a face (`bolt-pattern`), or a bore. These are where the part
  meets the rest of the machine.

From a STEP file the surfaces are exact: OpenCascade says which faces are
planes and cylinders, and their radii come out to the micron. From a mesh
they are fitted: smooth patches whose normals lie square to one axis and whose
points sit on a circle (fillets peeled off and trimmed), and coplanar facets
no cylinder claimed. On the robot arm's wrist yoke the two agree bore for bore.

## Which bodies are one part

A STEP file says it: every solid sits in a product, and an assembly places
products. Solids of one product are one part and are joined (the Open Duck
Mini stand is ten); different products are different parts, and a study is
about one of them, so an assembly with none named stops with the list,
largest first:

```bash
loadpath import flipper-one.stp --features-only                  # "an assembly of 7 parts ... name it"
loadpath import flipper-one.stp --part back-plate --out draft/
```

Repeat `--part` for parts made as one piece, `--part NAME/2` takes a product's
second solid (some files put a mouse's shells and buttons in one product: when
the solids do not join, `todo` says so), and `--part all` reads everything as
one solid. A STEP used as a mesh shape in a study is always read whole.

Joining is exact (OpenCascade) where the touching faces are planes, cylinders,
cones, spheres or tori; where many freeform faces meet, which it can take
minutes over, the closed meshes are joined instead. A solid that touches
itself along an edge is written as OBJ, since an STL cannot hold one closed.

## Closing

A solid in the file comes out as a closed mesh by construction: the faces'
triangles are joined through the edges they share in the file, not by how
close their points are, and a face OpenCascade's mesher gives up on (slits
fillets leave, some chamfer cones) is triangulated on its own surface from its
edges' points (`breptess.py`). A face whose boundary crosses itself in the
file closes too, with a `healed.warning`.

Real exports are often not solids. Six of the robot arm's 31 exported STEPs
(forearm, upper arm, turret, wrist link, wrist yoke, gripper palm) are
open shells: unsewn edges, or a face the exporter dropped. Such surfaces, with no
solid round them, are sewn at 1e-3 mm; whatever is still open is closed by fanning each boundary loop
from its centroid. Cracks close with no change worth measuring (the yoke:
-76 mm³ of 166,000). A gap wider than 5 mm means a face was missing, and the
report says so (`healed.warning`), because a flat fan is not what the
designer drew.

## The draft study

- **Design space** (`--space`): `part`, the part as drawn (default; the
  optimizer only takes material away), `hull`, its convex hull, or `box`, its
  bounding box, grown by `--grow` mm.
- **Preserved**, cut to the part, one STL per interface: round each bolt, a
  washer-sized seat (ISO head diameter for its clearance hole) `--pad` (2 mm)
  deep under the head (at a counterbore's step when there is one) and where it
  clamps, as `fasteners` would, not a boss or a plate; round each bore, a ring
  (2 mm plus a tenth of the radius, at most 5). Plain bores under 5 mm radius
  that neither hold nor carry a load (cable passes, pilot holes) stay open
  but are not ringed, or the optimizer grows a strut out to them.
- **Kept out**: every bore, through bores 0.5 mm past their ends (a
  counterbore only past its open end, not into the material its screw
  clamps); when the space grows past the part, through bores (bolts, and
  shafts, whose seat would otherwise be capped over) run on out of it
  (`<interface>-path`; the support or load stays on the hole in the part,
  so nothing hangs off the bore's line far from the bore), each bolt gets a
  `bore: false` head-and-driver path out of its head end, and a slab in front
  of each bolted face keeps material off the mating face.
- **Suggested setup**: the bolted interface with the most bolts holds the
  part (the largest bore when nothing is bolted). The load goes on the
  interface that carries the most farthest away (bore radius x length x
  lever), `--force` N square to the lever, as close to straight down as that
  allows, as a bearing load when it is a plain bore. **This is a placeholder:**
  the force is not the part's; `features.json` lists every interface so the
  real loads go on the right ones.

`<name>.features.json` beside the study has everything found, in mm, in the
file's own frame.

## The robot arm's wrist yoke

`examples/robot-arm/import_yoke.py --repo ../arm` imports the robot arm's exported
`wrist_yoke.step`, keeps the drafted study, swaps the placeholder load for the
yoke's three load cases from the robot arm's hand-written study (rotated from the arm's
frame into the part's) and runs it.

The import, in 2 s: 11 bores (the J5 socket, 61.7 mm; four counterbored M3
horn bolts; two cable passes; two blind pilot holes; two angled screws), 6
mounting faces, 7 interfaces. The suggestion holds the part by the four horn
bolts and loads the J5 socket: the same support and load region the
hand-written study uses.

![the imported yoke: preserved interfaces blue, support bolts green, loaded socket orange](images/import/yoke-features.png)

Run in the cloud (23k cells at the hand-written study's 3 mm minimum member,
PA12-GF card, SF 2 target, 35 min): the lightest passing outcome is
**55.9 g at SF 2.11**, from the original CAD part's 203 g in the same
material. Most of what is left is the socket's preserved 5 mm ring over its
full 29.6 mm depth (about 36 g), which matches the hand-written sleeve's wall;
a shorter ring is the next lever. The first run, which still ringed every
bore, grew a strut out to a 4 mm cable pass and came in at 69 g: that is why
small unloaded bores are no longer preserved.

![original CAD part (grey) and the optimized import (blue)](images/import/yoke-result.png)
