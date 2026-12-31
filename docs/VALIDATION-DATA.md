# Published measurements to match

Wanted by piece F1.1 to F1.4 ([NEXT.md](NEXT.md)). Proof of a model against a physical test does not have to wait for our
own prints: many published tests give geometry, material and measured result, and a model that reproduces one with
nothing fitted has been tested (the label "Matched published experiment" in [VALIDATION.md](VALIDATION.md)). Our own
printed coupons ([CALIBRATION.md](CALIBRATION.md)) stay an optional extra.

**Status of every line below: candidate, 2026-12-31, not opened or checked for licence or numbers, unless it says
matched.** Read the
source, record its citation and licence in the dataset file, and say which values you read from a figure. A claim with no
dataset stays "Simulation only".

## Already matched (see VALIDATION.md)
Printed plates pulled through a pin (16 published tests) and printed lattices (33 published compression tests), both
also datasets of the harness, one measured
patch antenna (Sheen et al. 1990), NIST AM-Bench measurements named in VALIDATION.md. Notched plates, bars in bending,
bars pulled across layers, bowed struts and thin-walled tubes, 53 printed specimens
([results](VALIDATION.md#printed-specimens-against-published-tests)).

## Structural (F1.1)
| Physics | Candidate source (verify) | Matches |
|---|---|---|
| Layer-bond and anisotropic tension of printed ABS and PLA | Ahn et al., "Anisotropic material properties of fused deposition modeling ABS", Rapid Prototyping Journal 2002 | stiffness and strength by raster angle |
| Tension across layers (build direction) | matched: BASF and UltiMaker data sheets, Rivera-López et al. 2024 | the layer-bond check |
| Open-hole and notched tension | matched: Ahmed and Susmel 2018 (PLA). Open: printed ABS and PETG | stress raisers, reading at a hole |
| Three-point bending of printed beams | matched, solid bars only: the same data sheets and Rivera-López et al. 2024. Open: stated infill | deflection and first failure |
| Column buckling | matched: Harvey, Virgin and Tehrani struts, Baranovskyi et al. 2025 tubes. Open: Euler columns of printed and metal bars; shell knockdowns in NASA SP-8007 | buckling factor and its knockdown |
| Metals | allowables in MMPDS or the older MIL-HDBK-5J (public) for 6061, 7075, Ti-6Al-4V | material cards |

## Flow and heat (F1.2)
Done (in `loadpath/evals/published/flow` and `heat`): step, sphere, cylinder, one louvred fin, plates, three heat sinks, a printed
ABS wall's cooling. Still wanted: Ahmed body, more exchanger surfaces, a turbulent case, a melt-pool model to run the AM-Bench tracks.

| Physics | Candidate source (verify) | Matches |
|---|---|---|
| Sphere and cylinder drag against Re | Clift, Grace and Weber, "Bubbles, Drops and Particles"; Tritton 1959 cylinder | external-flow Cd |
| Backward-facing step | Armaly et al., J. Fluid Mech. 127, 1983 | reattachment length against Re |
| Vehicle-like bluff body | Ahmed body with Lienhart and Becker 2003 measurements | external-flow drag and wake |
| Compact heat-exchanger surfaces (one louvred fin done, a miss: Achaichia and Cowell 1988; Kays and London's own tables not opened) | Kays and London, "Compact Heat Exchangers": j and f against Re for tabulated cores | `heatx` ratings |
| Natural convection from plates | Churchill and Chu correlation and its source experiments | `convection.py` |
| Plate-fin heat sinks | published measured thermal resistance against flow for plate-fin sinks | `conjugate.py` |
| Additive-manufacturing thermal histories | NIST AM-Bench measured data (melt pool, bridge distortion) | `buildsim` and thermal |
| NASA turbulence modelling cases | NASA Turbulence Modeling Resource validation cases | solver sanity |

## Antennas (F1.3)
Done 2026-12-31 with four sources (inverted-F, dipole, disc monopole, patches): [ANTENNA.md](ANTENNA.md#published-antennas). Still open: a monopole against ground size, a non-FR-4 board.
| Physics | Candidate source (verify) | Matches |
|---|---|---|
| Inverted-F | published IFA with measured S11 (TI DN007 is a design note; find one with a trace) | resonance, bandwidth |
| Monopole on a ground plane | published measured return loss | resonance against ground size |
| Dipole | closed form plus a measured thin-wire case | input impedance |
| Second patch (different substrate) | Balanis; a measured FR-4 patch paper | substrate loading |

## Fatigue, creep, warp (F1.4): opened and matched 2026-12-31
Seventeen sources, one of them unmatched, are in `loadpath/evals/published/{fatigue,creep,warp}` (results in VALIDATION.md). Still wanted:
| Physics | What is missing | Matches |
|---|---|---|
| Fatigue across the layers | an S-N curve of upright printed bars that states its stress | the bond curve |
| PC fatigue | a second open S-N curve: loadpath's is fitted to the only one found | the PC curve |
| PETG and TPU fatigue | any open S-N curve at 100% infill | design curve scaling |
| Creep rupture and clamp-load relaxation | time to break under a held load; a bolt's force on a printed boss over weeks | `durability.rupture_strength`, `clamp_retention` |
| Warp of PETG, ASA and nylon prints | corner lift with bed, air and layer stated | `buildsim` |
