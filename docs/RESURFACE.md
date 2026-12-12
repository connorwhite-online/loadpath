# Resurface: generated mesh in, a few faired patches out

`loadpath resurface mesh.glb --size 110 --out part.step` (Python: `loadpath.resurface.resurface(mesh)`).

An image-to-3D mesh (Tripo, Meshy) is a good reference and a bad surface: lumps of 0.3-1% of its size, melted
edges, no exact symmetry. `loadpath surface` fits a mesh to its own local scatter, and on such a mesh the local
scatter (0.03 mm) says nothing about the lumps (0.4 mm), so it fits them. `resurface` reads the intent first and
then builds a sparse surface that follows the mesh loosely:

| step | module | what decides |
|---|---|---|
| symmetry | `symmetry.py` | mirror planes / axis accepted by a test against random planes; mesh-vs-image mismatch / sqrt 2 is the lump size |
| lines | `featurelines.py` | crest lines above what lumps of that size produce; found lines guide the layout and stay smooth, marked lines (`--lines`) are held sharp |
| families | `families.py` | plane / cylinder / revolution / freeform by BIC with the lumps' correlation length setting the sample count |
| cage | `sparsecage.py` | eight star points (the fewest on a closed form), symmetric loops, density from the symmetric part of the misfit |
| fit | `fairfit.py` | least curvature variation, weight from the measured lumps (correlated-noise risk estimate), exactly symmetric |
| patches | `subdlines.py`, `subdg2.py` | rectangles along the cage's lines, curvature-continuous caps at star points |
| gates | `classa.py`, `resurface.deviation` | Class-A check of the STEP faces; deviation to the input mesh; wall time against 60 s |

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

After the line read moved to the resolution the lumps allow (same day, seed 0, typical): mouse 0.119 mm in
34 s, bottle 0.155 mm in 37 s, remote 0.168 mm in 28 s (the table above is before that change; rough was not
re-run).

## Not there yet

- Time: typical lumps are inside a minute (28-37 s); rough meshes were 60-130 s before the line read was made
  coarse and have not been re-measured. Symmetry and families still read the full mesh, one after the other.
- Class A: 3-6 faces of 30 fail the check's ripple count (three or more curvature extrema along one iso-curve).
  The rectangles are as large as the star points allow, so one face crosses a flat, a blend and a flat again.
- The remote's sharp top edge comes out as a tight blend unless its line is marked: a melted edge cannot be
  told from a blend on the mesh alone. Concept images are not read yet.
- Forms that one box does not map onto (a through-hole, a car body's arches) fall back to an Instant Meshes
  cage: not symmetric, more star points.
- The bench's lump sizes are assumed, not measured on real generated meshes (none with a free licence and a
  known truth was at hand).
