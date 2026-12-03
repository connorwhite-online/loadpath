# Speed log

Goal (Connor, 2026-12-03): make end-to-end design runs 100x faster, measured, with
results physically equivalent (same pass/fail, safety factors, masses inside noise).
Every step below records what was timed, on what box, and the accuracy check.

Box: 4-core, 15 GB cloud container, coarse eval tier (`python -m loadpath.evals.run
--tier coarse --jobs 1`), a long baseline run beside it using one core.

## Baseline (coarse tier, main d380eae)

The coarse tier is hours, not minutes: ~6 h for the first 10 of 22 cases at one case at a time.
Per case (wall): arm-link 421 s, arm-link-cast 444, bell-crank 373, arm-link-driven 1066,
enclosure-band-pod 423 (7 min), desk-hub ~7 min, remote ~20 min, smart-button 42 min,
speaker 2 h 23 min, tool-grip > 1 h. Enclosure cases are most of the time.
Profile of arm-link (py-spy, all three pitch-start processes): SIMP optimize 2%, verify_part
23% (hotspot submodels 11%), tet cross-check 22%, reconstruct 9%. ~6 outcomes per search x 3
pitch starts for one delivered part.

## Step 1: exact SDF sign without ray casts (shapes.MeshShape._side)

Profile of enclosure-tool-grip: 85% of the time in trimesh ray parity inside
`MeshShape.exact_sdf` (the enclosure split's cut check). The sign near the surface now comes
from the closest feature's angle-weighted pseudo-normal (Baerentzen and Aanaes 2005): exact for a
closed manifold, no ray casts.

- Accuracy: 0 sign mismatches against `mesh.contains` on box, sphere, capsule, torus
  (8000 points each, half within 0.05 mm of the surface); tests/test_shapes_sign.py.
  47 enclosure and sharp tests pass.
- enclosure-smart-button, coarse: 2520 s -> 469 s (5.4x). Same result: pass, 8/8 checks,
  6.02 g, worst SF 2.52 (baseline 6.02 g).
- Note: py-spy attached to a case run can segfault its check subprocess; profile with
  `py-spy record -p <worker pid>` instead.
