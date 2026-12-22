# Shared benchmark models

One list of real, openly published CAD that every agent grades against, so results are comparable. Pinned,
fetchable entries live in `loadpath/evals/truth/manifest.json` (`python -m loadpath.evals.truth.fetch --list`);
this page is the wider catalogue they are drawn from, by application. It is not the held-out set
(`loadpath/evals/heldout`, never tuned on) and holds no files: nothing here is committed, only linked.

Status: **pinned** = in the manifest with a sha256; **listed** = path and size read from the repo's git tree on
2026-12-22, not yet downloaded or pinned; **candidate** = found by search, files and licence not yet opened.
Pin a listed entry before using it in a case (`fetch --pin`, say so in the commit). Rules: real designer CAD only,
loads come from physics (servo stall, rated thrust, belt tension), never a guessed box. Files under an
NC licence are fine for private evals but never in the repo, releases or public renders.

## Robotics and mechanisms
| Model | Link | Licence | Status | Use |
|---|---|---|---|---|
| SO-ARM101 links, base, wrist (5 parts) | github.com/TheRobotStudio/SO-ARM100 `STEP/SO101/` | Apache-2.0 | pinned | servo-stall loaded links; 36 STEP files in repo (also SO100, wrist-cam mounts under `Optional/`) |
| Open Duck Mini | github.com/apirrone/Open_Duck_Mini `print/` | see repo LICENSE | listed (4 STEP, 129 STL) | small biped legs/feet, printed on FDM |
| OpenBionics prosthetic hands | github.com/OpenBionics/Prosthetic-Hands | see repo LICENSE.txt | listed (280 STL, no STEP) | tendon-driven fingers; STL only, so import as mesh |
| OpenArm 7-DoF arm | github.com/enactic/openarm_hardware (STEP on Google Drive) | CERN-OHL-S-2.0 | candidate | metal-ish arm links, strongly reciprocal licence |
| Yeah Hand | github.com/opsobot/yeah-hand | CERN-OHL-S-2.0 hw, CC-BY-SA docs | candidate | robot hand |
| RR1 robot with planetary gearboxes | github.com/surynek/RR1 | GPL | candidate | gear housings (author calls files messy) |

## Machines and tooling
| Model | Link | Licence | Status | Use |
|---|---|---|---|---|
| Voron Stealthburner printheads (12 STEP, 53 STL) | github.com/VoronDesign/Voron-Stealthburner `CAD/Printheads/` | GPL-3.0 | pinned (assembly), printheads listed | fan duct and carriage; per-solid cases |
| Voron 2.4 r2 assembly (STEP zip 41 MB) + STL parts | github.com/VoronDesign/Voron-2 `CAD/` | GPL-3.0 | listed | gantry plates, mounts, electronics brackets (`STLs/Electronics_Bay`) |
| Voron Trident | github.com/VoronDesign/Voron-Trident | GPL-3.0 | listed (6 STEP, 145 STL) | umbilical mounts, PTFE plates |
| Mekanika Evo CNC | github.com/mekanika-dev/evo `cad/` | CERN-OHL-S-2.0 | listed (5 STEP, Git LFS, 93 MB each) | whole-machine frame; LFS means raw URLs return pointers, clone instead |
| OpenFlexure microscope | gitlab.com/openflexure/openflexure-microscope | CERN-OHL | candidate | flexure stage; OpenSCAD source and STL only, no STEP |

## Consumer product exteriors and enclosures
| Model | Link | Licence | Status | Use |
|---|---|---|---|---|
| Flipper One B.1 enclosure | github.com/flipperdevices/flipperone-mechanics `CURRENT/B.1` | CERN-OHL-P-2.0 | pinned | exterior in, interior out |
| Flipper Zero body + PCB | github.com/flipperdevices/flipperzero-3d-models `flipper-zero/body-3d`, `external-module/pcb-3d` | see repo LICENSE | listed (STEP 5.7 MB + STL) | second handheld exterior, board with headers |
| Ploopy mouse | github.com/ploopyco/mouse `hardware/mechanicals/Mouse.STEP` (34 MB) | see repo LICENSE.md | listed | SubD/Class-A case; licence to confirm |
| Framework Laptop 16 | github.com/FrameworkComputer/Framework-Laptop-16 (two zips) | CC-BY-4.0 | candidate | zips not in git tree as STEP; open the zips |
| Mars-90 2-inch FPV frame | github.com/saturn-fpv/mars-90 | CC-BY-SA-4.0 (search snippet) | candidate | drone frame: thrust and crash loads from physics; confirm STEP in repo |
| Ploopy trackballs, headphones, Keychron M7, Steam Controller / Valve Index | see `/channel_private` designer-evals note | mixed, some NC | candidate | eval-only; Valve/Steam/Keychron never shipped |

## Structural, brackets, fixtures
| Model | Link | Licence | Status | Use |
|---|---|---|---|---|
| NIST MBE PMI CTC 01-05, FTC 06-11 | nist.gov/el/systems-integration-division-73400/mbe-pmi-validation-and-conformance-testing | NIST open licence (page not opened) | candidate | machined brackets and blocks with real tolerances; loads must be inferred per part |
| Cargo bike frame (FreeCAD) | github.com/pwnage101/cargo_bike | CERN-OHL v1.2 | candidate | frame tubes, dropouts; FreeCAD source, export needed |

## Heat and flow (thin: nothing free and verified yet)
Heat sink designs from Mendeley dataset `data.mendeley.com/datasets/87gbx4vc9v` (STL + nTop, licence unread) and
the molten-salt-reactor heat exchanger in `github.com/bvhoof/msre` (STEP, GPL-3.0 on the repo, CAD terms unread)
are candidates. Noctua fan CAD is free but forbids performance simulation and is geometry-altered: not usable.
Space hardware: NASA's 3D Resources are GLB/STL, not STEP, and carry NASA media guidelines, not a licence file.

## Known gaps
Bike and outdoor parts, wearables, pumps and impellers, and true heat exchangers have no verified free STEP yet.
Next step for each is a licence-checked search of Printables (CC-BY filter) and OSHWA-certified projects, or a
commission. Agents asked to "find a benchmark for X" should add a row here, not keep a private list.
