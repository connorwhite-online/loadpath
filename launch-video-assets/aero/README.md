# Drone motor arm in the prop's wash (aero act for the launch video)

Part: hum motor arm, 50 mm, hollow printed PA12, 10.8 g. Section designed by hum/src/arm_section.py:
58 mm chord x 17 mm thick teardrop, canted 11.2 deg to the prop swirl; stiffness set by the 546 Hz first-mode limit
(I >= 6065 mm^4 both axes, 23.5 g motor+prop at the tip), swirl from torque (Q = mdot r v_theta), drag from NeuralFoil.

Format (same as the exchanger's scene.json hx block; mm, arm frame, X along the arm, motor axis at x=50, Z up, wash comes down -Z):
- hover/paths.* and cruise/paths.*: pos Float32 xyz per point, tim Float32 arclength (mm), tmp Float32 per point = AIR SPEED m/s
  (the colour channel: map 0-22 m/s through the same turbo LUT the exchanger uses for 30-150 C), off Uint32 (n+1), fl Uint8 (all 0 = air).
  260 RK2 streamlines of the simulated velocity, lightly smoothed (stylised). paths.json = counts.
- mesh-arm / mesh-motor / mesh-prop .pos/.nrm/.idx: arm (clay, opaque), motor and prop disc (ghost, translucent clay, context only).
- hover = prop actuator disk 0.775 N blowing down on the arm (the hero shot). cruise = same plus 8 m/s stream 45 deg to the arm;
  run coarse (3.3 mm cell), so its wash is blown into one big vortex: use for a quick second beat, not as a measurement.
- stills/: reference renders (three.js, particles + 5-step trails like the exchanger, camera views), report.json per case.
