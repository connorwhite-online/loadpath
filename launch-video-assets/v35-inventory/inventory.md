# Launch video v34: parts inventory (for the G2 surface remake)

Cut: 37 s, 1110 frames, 30 fps. Frames 0-545 (0-18.2 s) are the browser (three.js) layer; 546-1109 are Blender Cycles under an overlay layer. Beats: beads 0-8.2 s, load paths 8.2-14, stress 14-18.8, exchanger 18.8-27.2, pull-back 27.2, card 28.7. Loaded by `web/scene.js` from `web/data/*.bin` (binary mesh: verts, faces, optional scalar), built by `py/*.py`. Poses for Blender come from `blender/poses.cjs` (same scene.js). Library commit that produced everything: loadpath cc696a1d on main (video repo state 7aa35b5b); the hx flow was solved with main e90d317.

## Parts

| Part | Where | Source | Scene loads | To regenerate |
|---|---|---|---|---|
| Arm link: density beads, load paths, design space | 0-14 s | `loadpath/evals/cases/arm-link.json`, optimizer frames and load field from `py/arm.py`, `py/arm_prep.py`, `py/morph.py` | `arm-vox(-smooth).bin`, `arm-lines.bin`, `arm-space.bin`, `morph-*.bin` | Re-run the study. The density frames do not change with surface code, so only the finished part changes. Re-run arm.py, arm_prep.py, morph.py. |
| Arm link, finished, stress | 14-19.7 s (dissolves 18.2-19.7) | The same study's delivered mesh with von Mises per vertex; `py/arm_display.py` trims the bosses | `arm-final.bin` (scalar), baked `.ao` | New delivered mesh, then arm_display.py and `ao.py`. The ramp and dissolve are in scene.js and shot.py. |
| Exchanger housing and gyroid core | 18.8-27.2 s, hero tile later | `lpbf-intercooler-core.json`; part `hx-part.stl`; flow solved by `py/hx_solve.py` (D3Q19 on main) | `hx-core.bin`, `hx-cut` mesh sets in `web/data/cut/`, `hx-lines-*.bin`, `port.bin`, `g-exchanger.bin` | Re-run the study, `hx_solve.py` (the long step; I did not time it), `hx_cut.py` with `FALL=4`, `hx_seal.py`, ao. |
| Closing grid, 12 tiles at 27.2-37 s | | see below | `TILES` in scene.js | Re-run each study, convert with `grid.py` (cosmetic smoothing), ao. About 30 s per part for convert, plus the studies. |

Grid tiles (file, source):
- `g-arm-link`: the finished arm above (arm-final geometry)
- `p-crank`, `p-conrod`, `p-pedal`, `p-upright`: `newparts/<name>/best.stl`, loadpath studies run in the evals repo
- `p-so-servo`, `p-so-base`, `p-so-upper`, `p-so-wrist`, `p-so-bottom`: `loadpath/_so102/results/*.stl` (loadpath redesigns of the SO-102 robot arm)
- `p-driven`: `loadpath-evals/out-main-ff1aa50/arm-link-driven.stl`
- `g-eval-arm-link`: an eval result (arm-link case); **the script that wrote this file is not in `py/`**, so its exact commit and path are unrecorded (the filename suggests loadpath-evals output)

## Not from a loadpath study (flagged)
- `port.bin` port fittings: a hand-made lathe profile (`py/port.py`), assumed sizes, picture only.
- Exchanger housing walls, rim, window and plenum fade (`py/hx_seal.py`, `hx_cut.py`): assumed dimensions around the real core (wall 1.4 mm, rim 2.4 mm). The v34 cut uses the real `hx-part.stl` housing as a phantom, but hx_seal output remains in the older shots.
- Arm bosses in `arm_display.py`: the bore rings are **replaced by exact chamfered cylinders**, a cosmetic repair of the delivered mesh.
- Grid parts are lightly Taubin-smoothed in `grid.py` (volume-preserving, machined edges held); this is cosmetic and is what G2 surfaces would replace.
- Wordmark, titles and the card are not parts.

## Render cost (this Mac, 1920x1080)
- Browser layer: about 0.5 s a frame, so a full 0-545 pass is about 5 min; each shot about 1 min.
- Blender, 64 samples: 15-25 s a frame. Exchanger and arm melt, frames 546-815 (270 frames), about 1.5 h; grid frames 816-1109 (294 frames, heavier meshes), about 2 h; so a full regenerate is about 3.5-4 h.
- Overlay layer: about 1 s a frame. The two-pass encode: about 10 min.
- Stills for checking: about 20 s each at 48 samples.

## Order for a remake
1. Wait for the G2 fixes on main. 2. Re-run arm study and the 11 grid studies, convert (arm_display, grid.py, ao). 3. Re-run exchanger study and `hx_solve.py` only if the geometry changed (otherwise reuse `web/data/solved`). 4. Stills first for each shot, then a detached render of changed ranges. Do not render before this.

## Reusable from the 4K title-shot thread
I have not seen that thread's files; this is a guess to confirm: its higher-resolution wordmark and card render could replace the title layer (`LAYER=text`) with no 3D rerun, and any 4K camera or sample settings could be applied to shot.py. Send the files or paths and I will check.
