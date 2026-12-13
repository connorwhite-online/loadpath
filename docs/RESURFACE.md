# Resurface: generated mesh in, a few faired patches out

`loadpath resurface mesh.glb --size 110 --out part.step` (Python: `loadpath.resurface.resurface(mesh)`).

An image-to-3D mesh (Tripo, Meshy) is a good reference and a bad surface: lumps of 0.3-1% of its size, melted
edges, no exact symmetry. `loadpath surface` fits a mesh to its own local scatter, and on such a mesh the local
scatter (0.03 mm) says nothing about the lumps (0.4 mm), so it fits them. `resurface` reads the intent first and
then builds a sparse surface that follows the mesh loosely:

| step | module | what decides |
|---|---|---|
| symmetry | `symmetry.py` | mirror planes / axis accepted by a test against random planes, then held to one lump level: a mesh has one lump field, so every accepted symmetry, mirror or axis, competes in one test (the worst ln scale against the mean of the others, spread from a block bootstrap, not an F test on a 1/e N_eff); a lone axis must keep its scale at every rotation angle; mesh-vs-image mismatch / sqrt 2 is the lump size |
| lines | `featurelines.py` | crest lines above what lumps of that size produce; found lines guide the layout and stay smooth, marked lines (`--lines`) are held sharp |
| families | `families.py` | plane / cylinder / revolution / freeform by BIC with the lumps' correlation length setting the sample count |
| cage | `sparsecage.py` | eight star points (the fewest on a closed form), symmetric loops, density from the symmetric part of the misfit |
| fit | `fairfit.py` | least curvature variation, weight from the measured lumps (correlated-noise risk estimate), exactly symmetric |
| patches | `subdlines.py`, `subdg2.py` | rectangles along the cage's lines, curvature-continuous caps at star points |
| gates | `classa.py`, `resurface.deviation`, `resurface.shape_gate` | Class-A check of the STEP faces; deviation to the input mesh; the shape gate (the source, before any seal, against the result: fails past (20/3) tau, see below); wall time against 60 s |

## Measured (2026-12-12, `python -m loadpath.benchmarks.resurface_bench`, pitch 0.5, seeds 0 and 1, 4 shared cores)

Distance to the CLEAN form, mm RMS both ways (`benchmarks/generated.py`; the input's lumps are 0.4 mm at
"typical", 0.9 mm at "rough"), STEP faces, seconds end to end:

| form, level | input mesh | resurface | faces | seconds |
|---|---|---|---|---|
| mouse, typical | 0.376 | 0.144 | 30 | 46 |
| bottle, typical | 0.397 | 0.151 | 30-96 | 79 |
| remote, typical | 0.381 | 0.175 | 30 | 47 |
| mouse, rough | 0.865 | 0.408 | 37-61 | 60 |
| bottle, rough | 0.830 | 0.381 | 30-52 | 110 |
| remote, rough | 0.856 | 0.466 | 41-76 | 80 |

Every result is a valid closed solid with no free edges; patch edges pass the Class-A G0/G1/kink limits. The
baselines on the same bench at pitch 1.0 (`/benchmarks/resurface_bench.py`): no denoiser (Taubin, bilateral,
HC-Laplacian), Instant Meshes quad surface, or today's `loadpath surface` gets under 0.32 mm at "typical"
(they follow the lumps: a low-pass cannot separate lumps from form, the two share a band), and today's fit
takes 70-180 s for about 100 faces.

Later the same day (line read at the resolution the lumps allow; cage tolerance set to the lump left after the
symmetric average, sigma / sqrt(images); flats held exactly in their plane; patches ended on blend edges), typical
lumps, seeds 0 and 1, three runs side by side on the 4 cores:

| form | to truth, mm (seed 0, 1) | STEP faces | seconds | Class-A check |
|---|---|---|---|---|
| mouse | 0.129, 0.159 | 38 | 36-48 | edges pass; 3 faces fail the ripple count |
| bottle | 0.140, 0.148 | 46-86 | 59-67 | edges pass; 12-23 faces fail |
| remote | 0.159, 0.218 | 46-58 | 40-58 | edges pass; 4-16 faces fail |

Marks on a concept image (`--image concept.png --marks marks.json`, viewlines.py): the camera is fitted from the
silhouette (remote, orthographic: 3.5 degrees, 1.7 px) and a marked top edge lands 0.9 mm RMS from the true
loop, which is the melted mesh's own floor.

## Real meshes: sealing the outer skin

A car or a product from a mesh library is not one closed skin: panels and glass with gaps between them, an open
underside, a cabin behind the glass, a kettle's handle. `loadpath resurface` seals such an input first
(`resurface(seal="auto")`, CLI `--seal` / `--no-seal`): `envelope.envelope_mesh` returns the skin a ball rolled
round the outside cannot enter, exact on the source panels where the ball touches them from one side and the
ball's own surface across a gap. `auto` seals when the mesh is not watertight, has more than one shell or an Euler
number other than 2; `--seal` always; `--no-seal` never (the CLI then wraps an open mesh as before). The probe is the
smallest ball on a ladder (1.5 to 32 pitches, pitch 1/300 of the longest extent) that makes one closed shell of
genus 0; if none does, the run stops with that reason. The result's `seal` is `{probe, closed, seconds, pitch,
faces, buried, toSource}`; `toSource` is the output's distance to the input's own triangles, so the gaps the skin
bridged count in it, and the report's `deviation` is to the sealed skin.

Speed: the concept car (145k source triangles, 372 x 244 x 145 grid at 1.45 mm) took 38 s; it takes 8-11 s on
the shared 4 cores (probe found on a grid three times coarser, then confirmed on the fine grid cropped to the
ball's reach; a compiled distance transform, edtjit.py, equal to scipy's). A rung closed on the fine grid is taken
as the probe without rerunning the one below it. Side changes at a one-sided sheet are reverted patch by patch,
only where a patch breaks the skin's topology on its own box: the share of the car's skin within 0.15 mm of its
panels went from 58% to 71% (`/tmp/seal-products/chk.py CarConcept`).

## Generated GLBs and the shape gate (2026-12-12)

Vizcom ran `resurface` on the bench forms (seed 0, typical and rough), on a 1:25 car form (177 mm: a rounded
box with a raked greenhouse and two cut wheel arches, typical lumps), and on one image-to-3D character GLB
(19.8k faces, `--size 100`). Two results came back as valid solids that were no longer the input's shape: the car
as a 52-face pebble (greenhouse and arches gone, 1.96 mm from its form against the input's 0.39) and the
character as a spindle. The report said nothing about either. Four changes followed:

- Intake welds by position (`exterior._weld`). glTF and OBJ split a vertex at every texture seam and normal
  crease, and trimesh's `merge_vertices` kept those splits, so the character read as 1,281 bodies (Euler 1230)
  instead of 10 (Euler 10). Positions are one when equal in float32, the precision glTF and STL store.
- Every accepted symmetry is held to one lump level (`symmetry.py`). The character is mirror-exact (mismatch
  0.056 mm), and an axis 22 times worse (1.24 mm) was accepted beside it because only mirrors through the axis
  were ever compared with it. The exactly-symmetric fit then made a solid of revolution.
- A shape gate (`resurface.shape_gate`, `shapeGate` in the result) measures 30k samples of the source, before
  any seal, against the result's limit surface. It fails when their p99 is past (20/3) tau, tau^2 = sigma^2 +
  tolerance^2: by Gauss's inequality an error with one mode at zero lies past k tau on at most 4/(9 k^2) of the
  surface, 1% at k = 20/3, whatever its tail. Good fits measure 2.3-3.8 tau, the boxed car 14 tau. Source
  samples buried deeper under a sealed skin than the probe radius (a cabin) are left out and reported as
  `buried`. A failed gate makes `quality.pass` false, with a `shape` failure first.
- The quad_cage route is tried when the box cage did not converge, its form error is over tolerance, and the
  gate fails (`cage.fallback`, `cage.routes`). The result that passes the gate is kept, or else the one closer to
  the source.

Measured with `resurface` from the CLI, the bench meshes byte-identical to `generate(name, level, seed=0)`, on 4
cores shared with other runs. Before is a517d84, after is the four changes together:

| case | to intended form, mm (input) before -> after | faces | seconds | Class-A ripple faces | shape gate |
|---|---|---|---|---|---|
| car, typical | 1.955 -> 0.237 (0.391) | 52 -> 285 | 22 -> 44 | 4 -> 68 | fail -> pass |
| car, clean form | 0.032 -> 0.032 | 394 | 66 | 116 | pass |
| character GLB | 2.55 -> 0.60 to its sealed skin | 30 -> 391 | 29 -> 51 | 5 -> 88 | fail -> fail |
| mouse, bottle, remote (typical and rough) | unchanged: 0.134, 0.192, 0.169; 0.318, 0.469, 0.315 | unchanged | unchanged | unchanged | pass |

The character still fails, correctly: the seal (see below) swallows the petals and webs the arms to the
body, and its outline overlaps the source's by 0.79 at worst (it was 0.53 as a spindle).

## Exit codes of `loadpath resurface`

0: a valid closed solid that kept the source's shape. 1: the solid is not valid or has free edges. 2: no result
(the error is in the JSON). 3: the shape gate failed, the result lost part of the source; the JSON carries
`"ok": false` and `"failed"`, and one line goes to stderr. The Class-A grade (`quality`) is not an exit code.

Every mesh file the package reads (study mesh shapes, MCP, the CLI's part loads, interface sources) is welded by
position (`exterior.load_mesh`), so a glTF's or an OBJ's UV and normal splits are not read as shells.

## Not there yet

- REAL MESHES (2026-12-12, /mnt/project-files/resurface/real/, seven free artist meshes wrapped to one skin): the
  one genus-0 mesh, a water bottle, gives a valid 30-face solid but 2.4 mm RMS (8.9 max) off its mesh in 99 s: the
  box cage search stops at 52 quads when the next loop's fit folds on the waist and cap steps, with the form
  error still 1.9 mm against a 0.1 mm tolerance. The other six are not genus 0 after the wrap (open cabins,
  triggers, handles: Euler 0 to -2328) and take the Instant Meshes fallback. The bench's three forms are too
  simple a picture of a product.

- Time: typical lumps 36-67 s with three runs sharing the machine (alone: about 30-45 s); rough 45-61 s
  before the tighter cage tolerance, not re-measured. Symmetry and families still read the full mesh in turn.
- Class A: one bench case passes the whole check (the rough bottle, seed 0: 112 faces, 0.469 mm from its form);
  no other passes the ripple count (three or more curvature extrema along one iso-curve of a face) at the cage
  density the form needs. Found so far: the fairing energy does not fair a sparse cage
  (the risk rule drives its weight to zero, and raising it by hand raises curvature variation), and 8 control
  points round a circle ripple by 4%. What fails is mostly genuine ripple of the sparse bicubic layout: M- or
  W-shaped combs centred on the mirror plane (all six of the mouse's faces, the remote's 4-6 and 8-10) and the
  bottle's round sections, whose curvature varies about 20% either way where it should be constant. A few are
  the open-curve rule reading the form's own curvature (CLASS-A.md, Limits). No resurface face is a closed
  section (they are clamped rectangles), so the closed-curve rule in classa.py does not change these counts.
- A marked crease does not yet improve the result (remote top edge: 0.204 mm with marks, 0.206 without, the edge
  still rounded; the whole true loop held as one crease made it worse, 0.57 mm).
- The remote's sharp top edge comes out as a tight blend unless its line is marked: a melted edge cannot be
  told from a blend on the mesh alone. Concept images are not read yet.
- Forms that one box does not map onto (a through-hole, a car body's arches) take the quad_cage route: when the
  box cage stopped short and lost the shape (the typical car), or when its first fit folds (the clean car). It
  keeps the form (car 0.237 mm) but is not symmetric, has more star points (62 on the clean car), ripples (68 of
  the car's 285 faces and 116 of the clean car's 394 fail the ripple count) and takes 44-66 s.
- A generated character seals badly: welded, one genus-0 skin still needs an 8 to 10.7 mm ball on a 100 mm
  figure (the two files below), which rolls over petals and webs arms to the body; the skin is 2.8 mm RMS from
  the source before any surfacing. The shape gate now fails it (25 to 44 times its noise), but nothing yet seals
  thin parts per part or caps the probe by local feature size. Generated products with handles, triggers or
  straps will meet the same ball.
- Fixed 2026-12-13: a mesh is put in a canonical vertex and face order at intake (`resurface.canonical`), so two
  files of one mesh that differ only in order give the same seal and the same result (the character took a 10.7
  and an 8 mm seal and came out 0.60 and 0.32 mm from its skin before). Not yet re-run on that character.
- Fixed 2026-12-13 (symmetry.py, Vizcom item 7): the one-lump-level test no longer uses an F test on a 1/e N_eff
  against the minimum (it dropped the axis of a true revolution at pitch 1.5, seed 1; now 20 of 20 keep it at
  pitch 1.0 and 1.5), and a lone axis must match its own scale at every turn (a twisted elliptic section, a 2-fold
  turn matching at pi, was accepted at a third of its true mismatch). Open: planes of such a twisted form still
  beat the random-plane null and are reported with their (large) noise; a mirror reads about 0.09 low in ln scale
  against an axis, so the test cannot tell a 10% worse symmetry from a true one.
- The bench's lump sizes are assumed, not measured on real generated meshes (none with a free licence and a
  known truth was at hand).
