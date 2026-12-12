# Parametric CAD regeneration baseline (not committed)

Script: `bench/regen_cad.py`; raw numbers: `bench/regen_cad_results.json`.
Setup: build123d 0.14.0 (OpenCascade), Python 3.13, 4 vCPU sandbox, 3 reps each (median). build123d is not a
loadpath extra; I `pip install`ed it. FreeCAD: NOT measured, apt has no candidate package in this sandbox
(pip has no official wheel either; I did not try conda).

Model: box plate + N features, each = fused boss cylinder + through-hole cut, applied sequentially like a history.
Edit = move hole 0. "Edit" re-runs the whole script (what history replay does when the first feature is dirty).

| features | faces | cold process build | warm regenerate | edit (rerun all) | edit, last feature only, prefix cached |
|---|---|---|---|---|---|
| 10  | 36  | 0.15 s | 0.14 s | 0.15 s | 0.03 s |
| 50  | 156 | 1.84 s | 1.96 s | 1.99 s | 0.09 s |
| 200 | 606 | 25.0 s | 25.7 s | 27.9 s | 0.27 s |

`import build123d` costs ~1.5 s once per process (excluded above). Cold ~= warm ~= edit: nothing is cached across
runs, so one edit costs a full rebuild. Cost grows super-linearly (about N^2: 4x features gave ~13x, 20x gave ~190x)
because each sequential boolean works on a solid that keeps growing.
The last column is a best case for an engine that caches the prefix and the edited feature is last; real
trees must replay from the edited feature onward, so an early-feature edit is the full column-3 cost.

## Caveats
- Naive sequential booleans with 2 per feature; production kernels (Parasolid, ACIS) and smarter feature ordering
  (cut all holes in one boolean) would be much faster. This is an honest script-level stand-in, not a measurement of Onshape, Fusion or SolidWorks.
- Single machine, 3 reps, no warm-up beyond the first; timing noise ~10%.
- Geometry checked only for validity and that the edit changed the model (volume differs by ~0 for a pure translation of one hole inside the plate, as expected, so that is not evidence of the edit; faces and validity were the checks).

## What parametric CAD does not do
Regeneration replays geometry only. It does not re-evaluate loads, stress, safety factor, or printability; a moved hole can
silently drop a safety factor. Simulation in these tools is a separate, manually re-run study (not verified here per product).

## Vendor behaviour (what I could and could not verify)
- Onshape rollback bar / "Roll to here", "Roll to end" exist: https://www.onshape.com/en/resource-center/tech-tips/tech-tip-roll-to-here-roll-to-end (search snippet only; page not fetched).
- Onshape regeneration scope (which features it recomputes after an edit, any caching): NOT verified, no source found.
- Fusion timeline: only forum/blog/tutorial hits, no official Autodesk doc fetched; they say editing early features can break downstream
  dependents and Autodesk advises small fixes at the end of the timeline: https://www.autodesk.com/products/fusion-360/blog/?p=80566 (secondary, unverified).
- SolidWorks rollback bar for comparison: https://help.solidworks.com/2025/English/SolidWorks/Sldworks/c_rollback_bar.htm
- Claim "regen is dependency-ordered replay of the history" is standard for feature-tree CAD but I did not find a vendor page stating cost.
