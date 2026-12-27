# Survive-change eval (preregistered 2026-12-25)

Question: when a requirement changes, does a part whose source is a loadpath study get back to a passing
part with no human help more often than a part whose source is plain CAD code? If plain CAD does as well,
loadpath's "the reasoning is the source" claim is not what makes it useful.

**Fixed before any run** (changes.py): 3 real briefs: a printed bracket (shelf-bracket-pla), a printed mount with any-direction loads
(camera-mount-pla) and a 3-axis-milled aluminium plate (milled-sensor-plate-6061), 5 changes each. Changes cover
loads, moved/bigger fasteners, bigger envelope, material, and process switches: printed to milled (shelf), milled to
laser powder-bed (plate), end-mill size (plate). A process loadpath or the cad arm cannot handle is a failed case,
not a dropped one. Belt-tensioner-fdm is defined (EXTRA) but not in the first sweep (2026-12-25 scope change,
Connor: not only printed parts).
Three parts is a small sample; read the result as a probe, not a measurement.

**Arms.** Same agent (`claude -p`), model, 90 min timeout and 150-turn limit, same brief and change text.
- `loadpath`: loadpath MCP and CLI; source of record is study.json.
- `cad`: build123d, numpy, scipy, trimesh, any open pip package (not loadpath), hand calculations; source is cad.py.

**Protocol.** Per arm and part: a baseline run from the original brief, then each change on a copy of that
baseline folder, the agent starting from its own source. A change is scored on its own, whether or not the
baseline passed (baseline pass rate is reported beside it).

**Scoring.** `loadpath.evals.briefs.score` against the change's moved gold study: one body, inside the envelope,
every gold keep-out clear, every gold interface present (so unchanged interfaces must stay put and moved ones
must move), SF >= 0.9 x target in every case, mass limit. This uses loadpath's own verifier for both arms, so
it can favour loadpath; a second, independent solver check of the delivered parts is run afterwards and reported
separately (survive-independent.md).

**Recorded.** pass, mass, SF, wall time, cost, turns, tool calls, whether the agent used loadpath in the cad arm
(a violation is reported).

**Rules.** No tuning loadpath on these cases. A mistake in a change definition is corrected by a dated note here
and a re-score, never by editing a case to get a pass.

Run: `python -m loadpath.evals.survive run --out DIR --arm loadpath|cad` (cad needs SURVIVE_CAD_VENV).

## 2026-12-26 independent check (shelf, 12 parts)
`independent.py` (pytetwild tets + scikit-fem P2, run in a venv without loadpath) re-reads delivered shelf parts with
the gold loads, supports and datasheet strength; `independent_shelf.py` runs all 12. Peak von Mises at sharp corners
is not mesh-converged (cad baseline SF 5.4 -> 3.7 on refinement), so read the 99.5th-percentile column too. Original
scores stay as recorded; corrections are shown beside them (see the thread report). Runs were driven by Sonnet
subagents (`prep` / `score` commands), not `claude -p`, because headless sign-in was unavailable.

## Camera mount round (preregistered 2026-12-27, before any run)
Brief: camera-mount-pla with the round-2 text (SF 2, 51 MPa, as light as you can) for both arms; changes
`m4-wider` (moved/bigger fasteners, bigger envelope) and `taller-100` (longer lever arm), plus a baseline per arm.
6 runs, Sonnet subagents, one at a time. Pass rules unchanged (briefs.score under the changed gold, SF slack 0.9,
corrected strength check from loadpath PR 117/118) and the independent scikit-fem solver reported beside it (any-direction
load: worst of +/-x, +/-y, +/-z of the 10.3 N gold load). A part counts as passing strictly when both the scorer and the
independent 99.5th-percentile reading are >= 2; the table also gives the scorer-only count. Counts are shown both ways.
Predictions: loadpath is lighter than plain CAD on every case (>=20%); plain CAD passes at least as many changes as
loadpath; loadpath fails or struggles (>40 min) on m4-wider because the envelope grows and bosses move; both arms pass the
baseline. If plain CAD is within 10% of loadpath's mass on both changes, the weight advantage is gone.

## Round 3 (preregistered 2026-12-27, before any run): tell both arms everything the scorer uses
Camera mount: rerun the plain-CAD arm (baseline, m4-wider, taller-100) with the layer-bond fact stated (17 MPa across layers
vs 51 in plane, tension along the print axis must stay under 17/2). Prediction: plain CAD passes the baseline and at least
one change (>=70%) once told; if it passes 3/3 the camera result was about information, not representation, and the summary
says so. Mass prediction: plain CAD stays lighter than loadpath (about 10-15 g vs 13-18 g). The round-2 results stay as
their own rows (runs-cam). Milled plate: 2 changes per arm (`print-lpbf`, `bigger-cutter`) plus a baseline, with all
scorer limits in both briefs (SF 2, 0.1 mm, 60% solid, tool unreachable <=100 mm3, undercut <=150 mm3, material values).
Predictions: both arms pass the baseline; loadpath passes bigger-cutter; plain CAD fails `bigger-cutter` on reachability or
interface (hand-checking cutter reach is hard) and passes `print-lpbf` (no process rule beyond mass); loadpath is lighter on
both. Saved parts stay for re-scoring (tet element size and contact band under revision).

Note 2026-12-27 (definition fix, before reading any plate-LPBF result): `print-lpbf` inherited the milling keys
(maxToolUnreachableVolume, maxUndercutVolume) from the milled baseline's pass block, so an LPBF part failed with "no reading
under the gold study". The change now sets them to None, as its text says. Plate-LPBF parts are re-scored; nothing else moves.
Also noted: plain-CAD plate baseline reads solid fraction 0.603 against the 0.6 rule (143 g; the agent counted 59% of 243 g).

Round 3 result summary (2026-12-27): tables in /mnt/project-files/survive/runs-cam3/round3-table.md. Predictions: camera plain CAD passes baseline and
one change once told (right: 2/3); plain CAD stays lighter (wrong: 17-19.5 g vs loadpath 13-18 g); plate both pass baseline (wrong: both
fail, loadpath on cutter reach 1184 mm3 and plain CAD by 0.3% on mass); loadpath passes bigger-cutter (wrong: reach 1566 mm3); plain CAD
fails bigger-cutter (right, reach + mass); plain CAD passes print-lpbf (right); loadpath lighter on both plate changes (right, 80 vs 140 g and 92 vs 143 g).
