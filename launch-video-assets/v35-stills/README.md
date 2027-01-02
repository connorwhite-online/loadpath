v35 stills, 2027-01-01. No video rendered. Main 6eefc8a3 (includes b628f533).
- arm-sheet.jpg: browser-layer stills at 3, 6, 9, 12, 15, 16.5 s from the re-run arm-link study (53.8 g, SF 19.9, passes): density frames, load paths, stress. No pasted boss rings.
- arm-best.png: the delivered arm, four views (raw mesh, pyvista shading). Left boss shows a flat chord where the shoulder end was cut.
- crank.png, crank-boss.png: crank-arm on main (143 g, SF 2.56). The big boss has a planar cut across its top, a lumpy outer wall and striped bore (sliver triangles); check it in the path-traced frame.
- upper-arm.png: robot-upper-arm on main (194.7 g, SF 7.43).
- grid-interim.jpg: closing grid, path-traced as the film renders it, eight of twelve tiles: arm, crank-arm, brake-pedal, robot-upper-arm, arm-link-driven, motor-mount (all run on main today, untouched, flats shaded flat) plus the title-shot hook and bracket10 (trial boss-edge mesh). Exchanger tile is still the old one. Four more studies are running.

Update (2027-01-02):
- crank-boss-split.png: same crop as crank-boss.png with normals split at sharp edges. Measured on the mesh: the crank bore is a cylinder to 0.00 mm (R 12.05 vs drawn 12), the boss cap is planar to 0.001 mm. The stripes were shading only (long thin triangles, aspect about 6, averaged normals). The film renders with auto-smooth 38 degrees, which splits those edges; py/grid35.py also gives flats their own vertices.
- grid-v2.jpg: bottom-right tile (bare stubs) is now the conrod; left-middle tile (lumpy end) is now the upright, mounts visible. Turret and the cast parts are not used. Still eight tiles plus the old exchanger; four back tiles wait on wrist link, beam, wall bracket, rocker.
- handoff.jpg: stress shot at 15.6, 16, 17, 17.6 s. The grain is a shader roughness hash (scene.js line 213), not mesh noise; the ragged open end at about 15 s is the dither dissolve of the arm growing in with load-path lines still fading out.
- upright.png (246 g), conrod.png (197.9 g): new parts; both pass. Mounts look clean.

Update 2 (2027-01-02):
- stress-shot-v2.jpg: stress shot at 15.8, 16.6, 17.4, 18.0 s. Roughness grain removed (satin metal, no hash). The shoulder boss's boxed step and chord cut are real geometry in every outcome of the study (arm-link-30 and arm-link-32 both have it), so nothing to swap; instead the camera orbit now targets the wrist end (target x 62, azimuth 215, closer), so the shoulder end is out of frame from about 17 s on and is seen only small and uncoloured at 15.8-16.6 s. Wrist boss is clean.

Update 3 (2027-01-02):
- grid-v3.jpg: closing grid with ten loadpath parts, all run on main today and untouched: arm-link, crank-arm, brake-pedal, robot-upper-arm, upright, conrod, motor-mount, rocker (72 g, SF 2.33), robot-wrist-link-mjf (38.7 g, SF 5.28), plus the title-shot bracket10 (trial boss-edge mesh). Old exchanger tile still in place (exchanger is last). Two left-over slots wait on mbb-beam and wall-bracket runs.

Update 4 (2027-01-02, main 434fefd5 with 18b55d4c):
- arm remeshed from its saved field (`loadpath remesh`, 119950 triangles, no new search). Measured: verts on the back of the shoulder boss r 16.00 to 16.01 mm (was 16.00 to 17.07). shoulder-before-after.png: top row before, bottom row after (three views each, normals split); the flat and step are gone.
- stress-shot-v3.jpg: original camera path restored (target x 4, azimuth 290), grain off. Faint ridge still visible where the body meets the boss on the inner side (the vertical ripples the other thread warned about); not a close-up subject.
- Arm data, AO and morph targets rebuilt from the remesh; grid arm tile is the remesh as well.

Update 5 (2027-01-02): exchanger, provisional (PR 246 geometry, hx-v2 commit 89dacf6; not merged).
- grid-hx2.jpg / hx2-tile-crop.jpg: the closing grid with the new exchanger cut (hx-cut.stl, rotated so the y=14 cut face looks at the camera, flats shaded flat, no AO bake) in the exchanger's tile, path-traced as the film renders it. Old tile replaced. It reads dark against the silver parts (housing material); can lighten.
- hx2-views.png: the cut mesh from both sides.
- Low-res solve test (pitch 1.2 mm, 6000 steps, PR 246 checkout at 8dcd6fdf): design 123 s, each fluid about 5 s, 16k voxels, not converged; only proves the setup runs. py/hx2_solve.py. hx.json carries no duty, so the test assumes water at 3 L/min each side. Full solve (pitch 0.5) not started.

Update 6 (2027-01-02): exchanger cutaway on the PR 246 geometry, solved fields (provisional until 246 merges).
- hx2-cutaway-sheet.jpg: path-traced frames 640 (whole, lattice building), 670 (sawn, before fill), 700 (filling), 790 (filled, push-in), same camera moves as the film with the distance eased out for the taller part. No hand-made fittings or frame: ports are the part's own ducts, the housing is the outer skin only, the sawn section is one face.
- grid-hx2-light.jpg / hx2-tile-crop2.jpg: closing grid with the exchanger tile lightened (satin base, ~2x the albedo).
- Solve: full pitch 0.5 mm on hx-part (hx.json designed by the PR 246 checkout at 8dcd6fdf), both fluids converged (hot 36.5k steps, cold 39k; about 226k / 235k voxels). Assumption: hx.json carries no duty, so both sides are water at 3 L/min (the v34 air/coolant Reynolds convention does not map onto two unnamed fluids). Colours are drawn (hot red to blue along the core axis, cold cyan to green across it); speeds and directions are solved. hx-solve-*.json are the solver reports.
- hx2_solve.py / hx2_cut.py: the solve and the cutaway conversion (object frame: part centre at the origin, core axis along y, saw plane hx.json y=14 at z=0).
- Not yet reworked: the morph from the arm's cloud into the exchanger core (morph-cloud still targets the old box) and the closed-part build-up shots.

Update 7 (2027-01-02): closing grid v4 and a swappable exchanger setup.
- grid-v4.jpg: seven parts plus the exchanger, even spacing, all inside the frame with mounts visible, clear of wordmark and install line. Dropped: the lattice tube (wrist), rocker, motor mount; the conrod is now fully inside. The long lattice arm (crank) moved to bottom centre. The exchanger tile is the travelling cutaway itself (PR 246 geometry, placeholder until the final mesh).
- Exchanger swap: hx-config.json (mesh spec, duty, pitch, paths, fluid axes) and hx_run.sh run design + solve + cutaway data in one command (resumable: a solved fluid is skipped). The scene and Blender read web/data/cut2/cut.json (width, height, depth, fill ranges), so framing, scale and saw range follow the mesh. Assumes a cylinder core on z, saw plane through its axis, fluids on x and z; a different topology (curved flow paths) may need the cut frame generalised. Re-rendered frames 670/790 through the config path match the earlier stills.
- hx2-pull-sheet.jpg: the cutaway travelling to its tile, and the settled grid, before the re-layout.
