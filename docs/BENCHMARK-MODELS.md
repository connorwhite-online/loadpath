# Shared benchmark models

One list of real, openly published CAD that every agent grades against, so results are comparable. Pinned,
fetchable entries live in `loadpath/evals/truth/manifest.json` (`python -m loadpath.evals.truth.fetch --list`);
this page is the wider catalogue they are drawn from, by application. It is not the held-out set
(`loadpath/evals/heldout`, never tuned on) and holds no files: nothing here is committed, only linked.

Truth: **exact CAD** (STEP, a B-rep answer key) or **mesh** (STL/GLB; the mesh is the key, no exact faces). `manifest.json` carries a `truth` field per pinned source.

Status: **pinned** = in the manifest with a sha256; **listed** = path and size read from the repo's git tree on
2026-12-22, not yet downloaded or pinned; **candidate** = found by search, files and licence not yet opened.
Pin a listed entry before using it in a case (`fetch --pin`, say so in the commit). Rules: real designer CAD only,
loads come from physics (servo stall, rated thrust, belt tension), never a guessed box. Files under an
NC licence are fine for private evals but never in the repo, releases or public renders.

## Robotics and mechanisms
| Model | Link | Licence | Status | Use |
|---|---|---|---|---|
| SO-ARM101 links, base, wrist (5 parts) + 4040 base mount | github.com/TheRobotStudio/SO-ARM100 `STEP/SO101/`, `Optional/` | Apache-2.0 | pinned (`so-arm-4040-base-mount` added) | servo-stall loaded links; 36 STEP files in repo (also SO100, wrist-cam mounts under `Optional/`) |
| Open Duck Mini stand (pinned); legs/feet STL | github.com/apirrone/Open_Duck_Mini `print/` | Apache-2.0 (LICENSE read) | pinned `duck-stand` (exact CAD); 129 STL listed | small biped legs/feet, printed on FDM |
| OpenBionics prosthetic hands | github.com/OpenBionics/Prosthetic-Hands `CAD/3dPrintedParts` | CC-BY-SA-4.0 (LICENSE.txt read) | listed (280 STL, mesh truth only) | tendon-driven fingers; STL only, so import as mesh |
| OpenArm 7-DoF arm | github.com/enactic/openarm_hardware (STEP on Google Drive) | CERN-OHL-S-2.0 | candidate | metal-ish arm links, strongly reciprocal licence |
| Yeah Hand | github.com/opsobot/yeah-hand | CERN-OHL-S-2.0 hw, CC-BY-SA docs | candidate | robot hand |
| RR1 robot with planetary gearboxes | github.com/surynek/RR1 | GPL | candidate | gear housings (author calls files messy) |

## Machines and tooling
| Model | Link | Licence | Status | Use |
|---|---|---|---|---|
| Voron Stealthburner printheads (12 STEP, 53 STL) | github.com/VoronDesign/Voron-Stealthburner `CAD/Printheads/` | GPL-3.0 | pinned: assembly + `voron-sb-rapido` (3 solids) | fan duct and carriage; per-solid cases |
| Voron 2.4 r2 assembly (STEP zip 41 MB) + STL parts | github.com/VoronDesign/Voron-2 `CAD/`, `STLs/` | GPL-3.0 | pinned `voron-uhp-mount` (mesh); rest listed | gantry plates, mounts, electronics brackets (`STLs/Electronics_Bay`) |
| Voron Trident | github.com/VoronDesign/Voron-Trident | GPL-3.0 | pinned `voron-trident-umbilical-front`; rest listed | umbilical mounts, PTFE plates |
| Mekanika Evo CNC | github.com/mekanika-dev/evo `cad/` | CERN-OHL-S-2.0 | listed (5 STEP, Git LFS, 93 MB each) | whole-machine frame; LFS means raw URLs return pointers, clone instead |
| OpenFlexure microscope | gitlab.com/openflexure/openflexure-microscope | CERN-OHL | candidate | flexure stage; OpenSCAD source and STL only, no STEP |

## Consumer product exteriors and enclosures
| Model | Link | Licence | Status | Use |
|---|---|---|---|---|
| Flipper One B.1 enclosure | github.com/flipperdevices/flipperone-mechanics `CURRENT/B.1` | CERN-OHL-P-2.0 | pinned | exterior in, interior out |
| Flipper Zero body + PCB | github.com/flipperdevices/flipperzero-3d-models `flipper-zero/body-3d`, `external-module/pcb-3d` | GPL-3.0 (LICENSE read) | pinned `flipper-zero-body`; PCB listed | second handheld exterior, board with headers |
| Ploopy mouse | github.com/ploopyco/mouse `hardware/mechanicals/Mouse.STEP` (34 MB) | CERN-OHL-S-2.0 (LICENSE.md read) | pinned `ploopy-mouse` (10 solids) | SubD/Class-A case |
| Framework Laptop 16 | github.com/FrameworkComputer/Framework-Laptop-16 (two zips) | CC-BY-4.0 | candidate | zips not in git tree as STEP; open the zips |
| Mars-90 2-inch FPV frame | github.com/saturn-fpv/mars-90 | CC-BY-SA-4.0 (search snippet) | candidate | drone frame: thrust and crash loads from physics; confirm STEP in repo |
| Ploopy trackballs, headphones, Keychron M7, Steam Controller / Valve Index | see `/channel_private` designer-evals note | mixed, some NC | candidate | eval-only; Valve/Steam/Keychron never shipped |

## Structural, brackets, fixtures
| Model | Link | Licence | Status | Use |
|---|---|---|---|---|
| NIST MBE PMI CTC 01-05, FTC 06-11 (AP203 geometry + AP242 PMI, one 14 MB zip) | nist.gov/document/nist-pmi-step-files | "used without any restrictions", acknowledgement requested (download page read) | pinned `nist-ctc-01`, `nist-ctc-04`, `nist-ftc-08` (zip members; the rest of the zip is free to add) | machined brackets and blocks with real tolerances; loads must be inferred per part |
| Cargo bike frame (FreeCAD) | github.com/pwnage101/cargo_bike | CERN-OHL v1.2 | candidate | frame tubes, dropouts; FreeCAD source, export needed |

## Bike, pumps, impellers (marketplace candidates, files need a browser download)
These host pages need a login or a click-through, so they cannot be pinned by raw URL; download once, check the
licence on the page, then host nowhere and pin by sha256 in a note.
- Bicycle handlebar STEP, CC-BY: cadcrowd.com/3d-models/bicycle-handlebar-design
- Bike parts (cranks, pedals, handlebars) GLB/OBJ/STL, CC BY 4.0: vinish.dev/free-3d-models/bicycles
- Closed-impeller centrifugal pump, CC BY, STL: cults3d.com/en/3d-model/tool/centrifugal-water-pump-closed-impeller
- Base-mounted centrifugal pump assembly STEP, CC-BY (concept model): cadcrowd.com/3d-models/base-mounted-centrifugal-process-pump-full-assembl
- Bikespin spinning seatpost drawings and 3D: bikespin.co/open-source-en (licence unread)

## Heat and flow (thin: nothing free and verified yet)
Heat sink designs from Mendeley dataset `data.mendeley.com/datasets/87gbx4vc9v` (STL + nTop, licence unread) and
the molten-salt-reactor heat exchanger in `github.com/bvhoof/msre` (STEP, GPL-3.0 on the repo, CAD terms unread)
are candidates. Noctua fan CAD is free but forbids performance simulation and is geometry-altered: not usable.
Space hardware: NASA's 3D Resources are GLB/STL, not STEP, and carry NASA media guidelines, not a licence file.

## Known gaps
Verified pinned bike parts, wearables, pumps and impellers, and true heat exchangers have no verified free STEP yet.
Next step for each is a licence-checked search of Printables (CC-BY filter) and OSHWA-certified projects, or a
commission. Agents asked to "find a benchmark for X" should add a row here, not keep a private list.

## Added 2026-12-22 (second pass: drones, enclosures)

| model | where | licence | status | why |
|---|---|---|---|---|
| TBS Source V 5-inch racing frame (22 parts) | github.com/ps915/source_v `source_v_V1.step` (commit ce54d3b) | GPL-3.0 (LICENSE read) | pinned `tbs-source-v-frame` (exact CAD, imports closed: 22 of 22 parts) | carbon plates and arms; crash and thrust loads from physics |
| TBS Source PodRacer pod | github.com/ps915/source_podracer `Source_PodRacer_v1.0_Pod.step` (commit 9b2d56d) | GPL-3.0 (LICENSE read) | pinned `tbs-source-podracer-pod` (imports closed) | 3D-printed camera/VTX pod, FDM |
| Fly-Lab-Gear Raspberry Pi 3 case | github.com/reiserlab/Fly-Lab-Gear `Miscellaneous/Case_RaspberryPi3` (commit 44d4012) | CERN-OHL-W-2.0 (LICENSE read) | pinned `flylab-pi3-case-bottom` (STL, mesh truth, closed) | electronics enclosure; repo also has Jetson, camera cases, rotary-pump adapters, FreeCAD heatsink and fan (FCStd, not exported) |

Checked and rejected: saturn-fpv/mars-90 (images only, no CAD), fictiv/FOSMC (no STEP or STL in the tree), bvhoof/msre (`step_files` are 133-byte pointers). Also checked 2026-12-23: google-deepmind/barkour_robot (software Apache-2.0, hardware CC BY-NC, so eval-only and not pinned), naubiomech/OpenExo (no STEP/STL in the tree), openIE-dev/openloco (CC0, but its meshes are generated catalogue stubs of 17 KB or less beside other makers' robot URDFs, so not a design benchmark). Cultural-design searches 2026-12-23: Keychron's hardware repo is source-available with the Steam-style restriction (eval-only, already in the designer-eval list); code search for synthesizer, handheld console and smartwatch STEP files returned nothing designed; Kino-d4 and Paragraphica were not located. Also checked 2026-12-23: monome/norns and ansible (firmware only, no CAD), bjoernkarmann/paragraphica (no CAD), modem-works/terra-incense (one 21 MB STL, but no licence file or statement, so not pinned), jlcjak/sonic_camera (acoustic camera with STEP, no licence), Nothing/CMF and Teenage Engineering (no public repos found). Names that gave no CAD or no repo on 2026-12-23: mntmn/reform and pocket-reform (source is on MNT's own gitlab), open-dynamic-robot-initiative (actuator repo has no CAD), LEAP-Hand API, pollen reachy_mini, FarmBot and Prusa CAD repos by guessed names.
Still without a verified free source: bicycle parts, pumps and impellers, heat exchangers (BikeCAD and marketplace models need a browser and licence reading).

Pinned in the same pass: Pachter Lab Poseidon syringe pump (`poseidon-pump-base`, `poseidon-pump-carriage`; github.com/pachterlab/poseidon commit 5a139fe, `HARDWARE/pump/step`, BSD-2-Clause LICENSE covers the repo, printed on FDM). Its microscope parts and STL are listed there too.
Searched and found nothing usable: bicycle parts (only GrabCAD, CGTrader and hobby listings with no open licence; BikeCAD dropouts by request), additively manufactured heat exchangers (papers and patents, no CAD files; the Swansea gyroid paper is CC BY but ships no geometry file), Open Duck Mini stand mount (its assembly guide has no stand or torso bolt table, CAD lives on Onshape), NASA 3D Resources (GLB/STL, repo too large to survey from the cloud box). OpenFlexure has no STEP (OpenSCAD only).

Pinned later on 2026-12-22 (all import closed on main): `framework-16-hinge` (7 parts, CC-BY-4.0 per the repo README, commit 790482b), `framework-13-hinge-right` (5 parts) and `framework-13-printable-case` (6 printed parts, 63 interfaces), both from FrameworkComputer/Framework-Laptop-13 commit 9680262, LICENSE read (CC BY 4.0); `so101-sts3215-servo` (Apache-2.0 servo body mesh, used to place the wrist case's load on its pocket).
Not done: OpenFlexure (a shallow gitlab clone did not finish in 200 s from the cloud box, and STLs are build outputs, not tracked files, so a pin needs their release archive); NASA 3D Resources (single files were not looked up). One more search for bicycle and heat-exchanger datasets found only marketplace listings and papers, so both stay open gaps.

## Designed exteriors with real components inside (Connor's picks, 2026-12-22)

| build | where | licence | status | components (from the repo's own parts list) |
|---|---|---|---|---|
| Modem Dream Recorder (bedside device, shell about 229 x 97 x 65 mm) | github.com/modem-works/dream-recorder `3DAssets/` commit e0ce0d5 | MIT (LICENSE.md read) | pinned `dream-recorder-front`, `dream-recorder-back` (STL, mesh truth, both watertight, 0.4 and 0.7 M faces); printed in transparent PLA | Raspberry Pi 5 8GB, Waveshare 7.9 in 1280x400 HDMI display, Waveshare active cooler, USB-C 27 W adapter and right-angle adapters, TTP223 touch sensor, USB microphone, 20 cm micro-HDMI and USB ribbon cables, 4 M2.5 stand-offs; assembly guide PDF in `docs/manuals` |
| Pollen Robotics Amazing Hand (8-DoF humanoid hand, servo-driven fingers) | github.com/pollen-robotics/AmazingHand `cad/step/` commit 3e82410 | Apache-2.0 (LICENSE read) | pinned `amazinghand-proximal` (finger link, 1 solid), `amazinghand-r-wrist-interface` (1 solid, 8 interfaces); import-checks closed | Feetech SCS0009 servos, 2 per finger; printed in PLA or similar; ball-joint rods in the same folder. A loaded case needs the servo torque and the finger-tip force: not written |
| Jubilee (open tool-changing motion platform, 2020 extrusion frame) | github.com/machineagency/jubilee commit c877bd2 | CC-BY-4.0 (license.txt read) | pinned `jubilee-carriage-back-plate` (STL, mesh truth, watertight, 9,750 faces; carries the tool changer's carriage); the 45 MB whole-machine `frame/cads/STEP/jubilee.STEP` is listed, not pinned | NEMA 17 steppers, tool plates 0.3-1 kg: the tool's weight and the toolchange's lock force would set a load; not written |
| Open syringe pump (lab liquid handling, stepper + lead screw) | github.com/BiomarkersAnalysisLab/SyringePumps `3D models/STEP/` commit 6c02502 | BSD-2-Clause (LICENSE read) | pinned `syringepump-base` (247 x 72 x 82 mm, 5 interfaces), `syringepump-carriage` (4 interfaces); import-checks closed | NEMA 17 stepper, lead screw, syringe; the plunger force is pressure times bore area, so a loaded case is derivable once a syringe size is chosen: not written |
| Open Fourier ptychographic microscope (lab optics, built on OpenFlexure) | github.com/YoItsLewis/Open-Fourier-Ptychographic-Microscopy `3D Printing Files/STEP Files/` commit ac393f1 | MIT (LICENSE read) | pinned `fpm-objective-lens-holder` (30 x 36 x 47 mm, 2 interfaces); the OpenFlexure body there is an STL build output, not pinned | objective, camera, LED array; the holder's load is the objective's weight on a stage: not written |
| Saturnix (film-style digital camera: body, rear cover, switch cover, board mount) | github.com/Yutani140x/saturnix-camera release v2.0 `saturnix-camera-print-files-plain.zip` (STEP) | hardware CERN-OHL-S-2.0 (hardware/LICENSE-HARDWARE.md named in the README, NOTICE.txt in the zip read); firmware MIT | pinned `saturnix-main-body` (120 x 67.5 x 46.5 mm, 5 interfaces), `saturnix-rear-cover` (81 x 66 x 23.5); import-checks closed | designed object with buttons, a lens mount and a sensor board; zip is a release asset, so the manifest pins the members' sha256 |
| OpenAI ImageGenCam (Pi Zero 2 W camera with a folding case) | github.com/openai/imagegencam `3d model/step/` commit 3475b97 | Apache-2.0 (LICENSE read) | pinned `imagegencam-folding-case` (163 x 153 x 5.6 mm flat, 4 interfaces); buttons and clip-on lens are separate STEP files, not pinned | Pi Zero 2 W, camera module, buttons |
| ESPHome indoor multi-sensor (wall-corner air-quality and presence sensor with speaker) | github.com/mikelawrence/esphome-indoor-multi-sensor-hardware `enclosure/3d-printing/Corner-Mount/` commit 243d313 | CERN-OHL-P-2.0 (LICENSE read) | pinned `esphome-multisensor-front` (51 x 51 x 62 mm, 2 interfaces), `esphome-multisensor-back` (no interfaces); import-checks closed | ESP32-S3, mmWave radar, PIR, SEN66 air sensor, speaker with gasket; angle-wallplate variants also in the repo, not pinned |
| Seeed reCamera (modular open-source AI camera: core, bases, sensor covers, gimbal) | github.com/Seeed-Studio/OSHW-reCamera-Series `hardware/recamera-2002/` commit f5fcf0a | Apache-2.0 (LICENSE read) | pinned `recamera-gimbal-middleframe` (40 x 16.6 x 40 mm, 1 solid, 2 interfaces); the 10 MB base-B1 STEP is a 93-solid assembly, listed not pinned (needs `--part`) | RISC-V SoC, camera sensor, gimbal motors |
| Open BVM ventilator planetary gear module (bag-valve-mask ventilator) | github.com/whpthomas/open_bvm_ventilator `cad/Planetary Gear Module v11.step` | GPL-3.0 (LICENSE read) | pinned `openbvm-planetary-gear` (90 x 102 x 127 mm, 27 solids, an assembly: needs `--part`); the 30 MB bag-press STEP is listed, not pinned | medical, mechanism (gears); the bag-press load is the squeeze force of a bag valve mask: not written |
| Open prosthetic hand (Prosthetic_Hand) | github.com/timohueser/Prosthetic_Hand `3D_Files/Palm/Palm.stl` | GPL-3.0 (LICENSE read) | pinned `prosthetic-hand-palm` (STL, 21k faces, not watertight as published) | medical; grip force would set the load |
| OpenBot robot car body | github.com/ob-f/OpenBot `body/diy/cad/regular_body/body_bottom.stl` | MIT (LICENSE read) | pinned `openbot-body-bottom` (STL, 240 x 150 x 29.5 mm, watertight) | small wheeled vehicle |
| Nakuja N2 rocket airframe | github.com/nakujaproject/airframeN2 `CAD/N2 CAD airframe/` | MIT (LICENSE read) | pinned `nakuja-rocket-airframe` (1300 x 200 x 180 mm, 6 solids); motor-case assembly STEP listed | aerospace: thrust and drag give the axial and bending load; not written |
| SRD-1 drone arm | github.com/MilosRasic98/SRD-1 `3D Models/Base Assembly/Drone Arm.stl` | MIT (LICENSE read) | pinned `srd1-drone-arm` (STL, 108k faces, watertight) | UAV arm, thrust gives the load; not written |
| Modem Terra incense burner | github.com/modem-works/terra-incense `Terra_Incense_Burner.stl` | NO LICENCE STATED (published for download); evaluation only, per Connor: the repo commits link and checksum, never the file | pinned `terra-incense-burner` (STL, 421k faces, watertight, 80 x 80 x 26 mm) | designed object; surfacing |
| Foundation Passport hardware wallet | github.com/Foundation-Devices/passport-assembly `Mechanical Design Files/STEP Files/` | CERN-OHL-S-2.0 (LICENSE.txt read) | pinned `passport-rear-housing` (33.5 x 99.1 x 19.2 mm, 1 solid); front housing and cover are STL only there | designed handheld housing |
| Purdue ROV Maelstrom frame | github.com/purduerov/ROV-Maelstrom `Mechanical/Frame/Frame Test/Frame Epsilon.STEP` | MIT (LICENSE read) | pinned `rov-frame-epsilon` (394 x 330 x 483 mm, 1 solid, 11 interfaces) | marine: thruster thrust sets the frame load; not written |
| TinyWATCH S3 smartwatch case (FDM) | github.com/TinyWATCH-S3/3D-Case-Models `Basic Case - FDM printing/revision p10/` | GPL-3.0 (LICENSE read) | pinned `tinywatch-case-front` (STL, 37 x 49 x 9 mm, watertight) | wearable |
| Near-DAP debugger enclosure (snap-fit base and lid) | github.com/jjh686/Near-DAP-Enclosure `step/NearDAP_Enclosure.STEP` | MIT (LICENSE read) | pinned `neardap-snapfit-enclosure` (46.8 x 48 x 12 mm, 2 solids) | snap-fit cantilevers for the F6 snap-fit piece |
| FloodNet flood sensor solar panel mount | github.com/floodnet-nyc/flood-sensor `hardware/solar-mount/Autodesk/` | CC BY-NC-SA 4.0 (LICENSE read): evaluation only, link and checksum in the repo, file fetched at run time | pinned `floodnet-solar-mount` (72 x 52 x 68 mm, 1 solid, 2 interfaces) | outdoor energy: wind load on a panel sets the load; not written |
| Modem Terra (pocket compass, shell 85 x 73 x 44 mm) | github.com/modem-works/terra `STL Files/` commit e2c2bcc | GPL-3.0 (LICENSE read) | pinned `terra-shell-top`, `terra-shell-bottom` (resin), `terra-skeleton-bottom` (SLS); top skeleton listed (2.5 MB) | Adafruit ESP32 Feather V2, Waveshare 1.28 in round GC9A01 display, Adafruit push-button power switch, Beitian BN-880 GPS, CMPS12 compass, vibration motor with driver, round battery; assembly guide PDF |

Both are STL only (no STEP), so truth is mesh. The component models an enclosure case needs (Pi 5, the displays, GPS, compass, battery) are not in either repo; they would come from the makers' datasheet envelopes, which is a separate, sourced step before an enclosure case (original exterior kept, parts placed inside) can be written.
Searched for more of this class (a designed shell plus real parts) and found only dev-board cases and paid listings; Flipper Zero, Flipper One, Ploopy and the Framework 13 printable case already in the set are the other members.

### Dream Recorder as an enclosure case (2026-12-22)

Build it: `python -m loadpath.evals.truth.dream_recorder DIR`, then `loadpath enclosure DIR/brief-pi-cradle.json --quick --run` (module docstring lists every source and assumption). Files of the first run, six-view renders and briefs: (working files, not in this repo).

- **Assembly (corrected 2026-12-31):** 229 x 97 x 61.3 mm. The front slides 10.66 mm down its own z until 15 tabs (5.80 mm wide) stand in the back's 15 slots (6.07 mm), a press fit once printed. Until then this case mirrored the front (tabs outward, 66 mm tall) and centred the Pi, so the runs below had the display and Pi out of place. The makers' own STEP files placed in the published shells clear them, with the cooler's fan 0.2 mm from the axis of the fan duct.
- **Rebuild from the meshes (2026-12-31):** new CAD shells round the makers' display, Pi 5 and cooler, with the published closure. `python -m loadpath.evals.truth.dream_recorder --grade back.stl front.stl` scores such a pair:

  | | back | front |
  |---|---|---|
  | published outside to rebuilt: median / p99 (mm) | 0.013 / 0.11 | 0.011 / 0.05 |
  | deepest overlap with display, Pi, ports, other shell (mm) | 0.00 | 0.01 (glass on the pocket floor) |
  | solid volume, rebuilt / published (cm3) | 113 / 357 | 84 / 85 |

  The outer surface came from `loadpath surface --tolerance 0.03` on the published outside with its openings bridged: 158 faces, no position or tangent breaks, 10 faces that wiggle, so not Class A. The structure is sized by real use only: about 112 g for the pair printed solid in PLA (62 + 50), against 228 g when it was held to a 30 N press everywhere and a 200 g drop. Loads, all on quadratic tets at 2.0 mm, target safety factor 1.5:

  | load | size | from | lowest safety factor |
  |---|---|---|---|
  | a hand picking it up, at 100 places on the back and 39 round the front | 21 N | 0.85 kg (a reseller lists the display at 0.54), 1.25 g, friction 0.5, half the grip as margin against slip (people keep 20 to 50%) | 1.61 |
  | pressing a tab home | 18 N, checked at 37 | rib interference 0.10 to 0.33 mm over the slot's measured give, friction 0.4; a thumb's most is about 71 to 85 N (Peebles and Norris 2003) | 2.9 at 37 N |
  | a tab's crush rib spreading its slot | 22 N a side | the same | 1.6 |
  | a finger on the screen while it lies on its back, over one display fin | 23 N | the 21 N and a quarter of the display's weight | 2.8 |

  A full-length press fit at the published tab size would need roughly 350 N for one 40 mm tab (a hand estimate), so each tab now carries one small crush rib a side. Nearly everywhere the 1.0 mm least FDM wall sets the thickness, not a load; about a fifth of the back is thicker, up to 1.3 mm, on the hump's long sides and top. Holding the old press stiffness adds 13 g. A 200 g drop would break this pair (0.14); the lightest back tried that survives one is 53 g heavier. `loadpath interior` passes 32 of 36 readings; what fails: a few spots of wall at 0.95 mm where 1.0 was drawn, a third of the back's inner face broken up by sockets and thickened places, and 1.15 cm3 of support no straight tool reaches. Not printed. The grid check read the same kind of shell 1.1 to 1.5 at 1.24 mm cells on a 2.4 mm wall, so do not trust it on a wall one or two cells thick. Read an exported STEP back before trusting it: the kernel called this back shell valid, but two speaker-hole rims came back from the file as faces with no area until the holes' seams were turned. The CAD is not in this repo.
- **Weight:** 443 g and 105 g are the published shells printed solid. The designers' G-code (15% infill) extrudes 142 g and 65 g without supports, 195 g and 88 g with; compare a design with those.
- **Exterior:** the two shells' outer skin sealed at 0.6 mm (genus 0, closed). Against the original surfaces: median 0.13 mm, p99 1.88 mm, max 2.87 mm, 4% of points over 1 mm; the deviation is the grille holes, the 6 mm slots and the seam gaps bridged over. Six views of original and exterior match in form. The published back and front STLs show dark patches in the render (bad normals or crossing facets, though both read watertight).
- **Components (sourced):** display STEP from Waveshare, Pi 5 outline and holes from Raspberry Pi's drawing, assembly from the maker's guide (Pi on 15 mm stand-offs on the display's back). Pi height 17.7 mm is measured off the drawing; masses and the 200 g drop are assumed.
- **Findings from running it:** (1) as the maker built it (Pi on stand-offs from the display, the display riding on the given front), the engine reaches placement and then has nothing to design, since no part loads the back shell. (2) With the Pi auto-placed it tucks into the roof of the hump (z 28 to 46 mm) and no straight or 45 degree path from the mouth reaches it; with the Pi given at its real height (z 12 to 30 mm) a straight way in is found. (3) Pi screw holes there sit 12 mm over the shell, so `mount: holes` fails ("touches no material"); a cradle to the roof designs. (4) Design result, coarse (`--quick`), PLA: 331.9 g, 48% under the design space, governing safety factor 7.8 (drop +z), against the original shells' 443 g (back, solid at 1.24 g/cm3) plus 105 g (front); see Weight above. The engine's own final checks (exterior against delivered surface, load cases) were killed by the 16 GB limit, so the exterior-preserved check on the delivered part is NOT yet run; the load-check warnings (supports react 0.099 N against 0.002 N applied in drop+y) are unexplained. Run the checks on a larger box before trusting 7.8.
- A directory on the network mount as the working directory crashed numba's cache with `FileNotFoundError` inside the placement step; run from a local folder.

### Terra shells: can the open meshes be closed? (2026-12-22)

`terra-shell-top` is closed. `terra-shell-bottom` has 15 boundary loops and `terra-skeleton-bottom` 18, all slivers: none longer than 2.1 mm or wider than 0.25 mm (68 and 72 boundary edges, 20 and 63 mm in total). `trimesh.repair.fill_holes` adds 34 and 36 faces (1.4 and 1.2 mm2) and does not finish the job; the library's exterior wrap closes them. Either way the outer surface moves by under 0.25 mm. No Terra enclosure case yet: it needs the component bodies (ESP32 Feather, 1.28 in display, BN-880 GPS, CMPS12, battery) from their makers' drawings, as for Dream Recorder.

## Coverage

<!-- coverage:start -->
| industry | sources | cases that load or grade them | processes | physics |
|---|---|---|---|---|
| robotics | 24 | amazinghand-proximal-stall, duck-stand-robot-weight, so-arm-base-mount-stall, so101-base, so101-rotation-pitch, so101-rotation-pitch-stall, so101-under-arm, so101-upper-arm, so101-wrist-roll-pitch, so101-wrist-roll-pitch-stall | fdm | fit, mechanism, strength, surfacing |
| consumer-electronics | 16 | flipper-one, flipper-one-measured, flipper-one-mild, flipper-zero-body, ploopy-mouse | cnc-machining, fdm, injection-moulding, sheet-metal | enclosure, fit, strength, surfacing |
| electronics | 18 |  | fdm | enclosure, fit |
| imaging | 4 |  | fdm | enclosure, strength, surfacing |
| machine-tools | 5 | voron-uhp-mount-psu-weight, voron-umbilical-mount-chain | fdm | flow, strength |
| aerospace-uav | 4 |  | fdm | strength |
| industrial-machining | 3 |  | cnc-machining | gdt |
| lab-instruments | 5 | syringepump-carriage-stall | fdm | strength |
| medical | 2 |  | fdm | mechanism, strength |
| mobility | 1 |  | fdm | enclosure, strength |
| home-objects | 6 |  |  | enclosure, surfacing |
| energy | 1 |  | fdm | strength |
| furniture-architecture |  |  |  |  |
| sports-outdoor |  |  |  |  |
| marine | 1 |  |  | strength |
| agriculture |  |  |  |  |
| heat-and-fluid |  |  |  |  |
| toys-instruments |  |  |  |  |
| wearables | 6 |  | cnc-machining, fdm | enclosure |

Gaps (no source carries them): industries: furniture-architecture, sports-outdoor, agriculture, heat-and-fluid, toys-instruments; processes: sls-mjf, casting, metal-am; physics: stiffness, buckling, thermal, impact, fatigue, vibration
<!-- coverage:end -->


Machined, moulded and sheet parts for `loadpath.dfm_process` (pinned 2026-12-31, licences read): `ubo-pod-aluminium-case` and `ubo-pod-bottom-cover` (github.com/ubopod/ubo-mechanical, CERN-OHL-S-2.0; its parts table states CNC aluminium, and print or injection mould) and `sheet-metal-pc-case` (github.com/Varghese-Alen/sheet-metal-pc-case, CERN-OHL-P-2.0; 19 formed parts with a thickness and alloy list to check against; designed, not yet built). `passport-rear-housing` states no process, but its walls carry 3 degrees of draft about one axis, so it is the drafted case.

Not found with real CAD under a clear licence (2026-12-31): a part whose maker states it is injection moulded and whose CAD carries draft, a sheet-metal part with its flat pattern, casting, a part with weld, spring or shaft. Repo searches for these return student portfolios with no licence. Still open for F6.2, F6.3.