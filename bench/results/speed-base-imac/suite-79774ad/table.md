| case | state | total s | pass | slowest solve_many (solver, dofs, rhs, iters, s) | max iters | >60 s | flags |
|---|---|---|---|---|---|---|---|
| arm-link-cast | done | 423 | yes | direct, 254028, 2, -, 12.92 | - | 0 |  |
| arm-link-driven | done | 586 | yes | direct, 622785, 8, -, 27.75 | - | 0 |  |
| arm-link-sandwich | done | 434 | yes | direct, 435933, 8, -, 34.34 | - | 0 |  |
| arm-link | done | 110 | yes | direct, 261117, 2, -, 7.29 | - | 0 |  |
| bell-crank | done | 743 | yes | direct, 205770, 1, -, 9.83 | 14 | 0 |  |
| enclosure-band-pod | done | 616 | yes | - | - | 0 |  |
| enclosure-desk-hub | done | 7759 | yes | direct, 399873, 3, -, 27.51 | 33 | 0 |  |
| enclosure-remote | stopped (memory) | 23888 | - | mg, 623772, 9, 63, 99.73 | 77 | 8 |  |
| enclosure-smart-button | done | 433 | yes | - | - | 0 |  |
| enclosure-speaker | done | 8377 | NO | - | - | 0 |  |
| enclosure-tool-grip | done | 50991 | NO | - | - | 0 |  |
| intercooler-pod-core | done | 1 | NO | - | - | 0 |  |
| lpbf-intercooler-core | done | 19 | yes | - | - | 0 |  |
| mbb-beam | done | 393 | yes | direct, 254898, 1, -, 10.15 | - | 0 |  |
| motor-mount | done | 321 | yes | direct, 104454, 2, -, 3.5 | - | 0 |  |
| printed-hook | done | 560 | yes | direct, 218049, 1, -, 12.02 | - | 0 |  |
| robot-turret | done | 1427 | NO | direct, 240900, 3, -, 16.07 | 55 | 0 |  |
| robot-upper-arm | done | 534 | yes | direct, 276048, 3, -, 13.82 | - | 0 |  |
| robot-wrist-link-mjf | done | 1347 | yes | mg, 440361, 3, 2593, 862.19 | 2593 | 1 | **1** (>300 it: 1, >100 s: 1) |
| robot-wrist-yoke | done | 1604 | yes | direct, 289272, 3, -, 14.13 | 188 | 0 |  |
| touch-mic-feel | done | 0 | skipped | - | - | 0 |  |
| touch-mic-pad | done | 1 | skipped | - | - | 0 |  |
| wall-bracket-fasteners | done | 884 | yes | direct, 220257, 2, -, 5.85 | 21 | 0 |  |
| wall-bracket | done | 760 | yes | direct, 236478, 1, -, 6.71 | 18 | 0 |  |

### arm-link-cast
307 solves, 234 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
- direct, 254028, 2, -, 12.92
- direct, 249429, 2, -, 10.26
- direct, 257130, 2, -, 9.27
- direct, 264543, 2, -, 8.61
- direct, 83013, 1, -, 4.17

### arm-link-driven
877 solves, 445 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
- direct, 622785, 8, -, 27.75
- direct, 261720, 8, -, 8.47
- direct, 242631, 8, -, 6.28
- direct, 231597, 8, -, 6.2
- direct, 230823, 8, -, 5.75

### arm-link-sandwich
20 solves, 109 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
- direct, 435933, 8, -, 34.34
- direct, 435933, 8, -, 32.63
- direct, 94182, 1, -, 4.23
- direct, 94182, 1, -, 4.22
- direct, 91260, 1, -, 4.12

### arm-link
120 solves, 52 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
- direct, 261117, 2, -, 7.29
- direct, 60561, 1, -, 2.26
- direct, 62364, 1, -, 2.24
- direct, 60549, 1, -, 2.2
- direct, 59817, 1, -, 2.13

### bell-crank
1090 solves, 452 s in them (summed over processes). mg solve_many: 12 calls, iters min/median/max 6/9/14, per call: [9, 7, 9, 7, 10, 7, 10, 6, 14, 9, 13, 8]
Top (solver, dofs, rhs, iters, s):
- direct, 205770, 1, -, 9.83
- direct, 155277, 1, -, 9.43
- direct, 253830, 1, -, 7.57
- direct, 255063, 1, -, 7.25
- direct, 165468, 1, -, 5.6

### enclosure-band-pod
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):

### enclosure-desk-hub
486 solves, 1509 s in them (summed over processes). mg solve_many: 358 calls, iters min/median/max 1/11/27, per call: [13, 14, 14, 14, 11, 10, 9, 9, 9, 9, 12, 11, 10, 11, 11, 11, 11, 10, 10, 10, 12, 15, 11, 11, 10, 10, 10, 10, 10, 10, 15, 15, 9, 11, 15, 15, 15, 15, 15, 15, 17, 13, 14, 15, 15, 15, 15, 15, 15, 14, 15, 16, 16, 16, 16, 16, 16, 11, 11, 10, 10, 16, 16, 16, 16, 10, 11, 11, 11, 11, 11, 16, 16, 10, 10, 10, 8, 9, 8, 9, 9, 17, 13, 14, 14, 14, 14, 14, 11, 10, 9, 9, 15, 15, 14, 15, 11, 11, 10, 10, 10, 9, 16, 16, 16, 16, 14, 15, 12, 15, 12, 15, 16, 15, 10, 11, 15, 15, 15, 11, 15, 9, 17, 14, 14, 15, 15, 15, 15, 16, 17, 10, 17, 17, 17, 16, 16, 16, 16, 15, 16, 16, 16, 16, 16, 16, 16, 15, 16, 16, 17, 14, 15, 15, 15, 15, 15, 16, 17, 16, 17, 14, 16, 17, 17, 18, 14, 16, 17, 17, 18, 13, 11, 8, 8, 8, 8, 14, 8, 14, 8, 14, 8, 14, 8, 14, 7, 14, 7, 15, 9, 16, 9, 16, 10, 16, 10, 11, 9, 12, 8, 12, 9, 10, 8, 10, 9, 10, 9, 10, 9, 17, 9, 9, 9, 9, 7, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 9, 8, 9, 9, 17, 8, 8, 10, 7, 8, 7, 9, 6, 10, 6, 8, 5, 8, 5, 8, 6, 9, 6, 8, 6, 8, 5, 8, 5, 7, 20, 23, 17, 27, 14, 11, 8, 8, 8, 8, 7, 8, 7, 8, 7, 8, 6, 8, 6, 8, 5, 7, 5, 7, 16, 9, 5, 5, 17, 8, 17, 5, 19, 25, 14, 11, 6, 6, 2, 1, 3, 1, 3, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 16, 9, 5, 3, 17, 8, 17, 5, 19, 25, 14, 11, 6, 6, 16, 9, 17, 8, 17, 5, 19, 25, 14, 11, 6, 6, 16, 9, 17, 8, 17, 5, 19, 25, 14, 11, 6, 6, 16, 9, 17, 8, 17, 5, 19, 25, 19]
Top (solver, dofs, rhs, iters, s):
- direct, 399873, 3, -, 27.51
- direct, 394302, 3, -, 24.17
- direct, 393609, 3, -, 22.83
- direct, 369906, 3, -, 20.42
- mg, 1458630, 3, 20, 17.05

### enclosure-remote
966 solves, 8865 s in them (summed over processes). mg solve_many: 531 calls, iters min/median/max 8/18/77, per call: [16, 25, 19, 18, 14, 12, 12, 12, 11, 11, 17, 16, 12, 12, 11, 11, 10, 10, 10, 10, 18, 18, 18, 12, 13, 17, 11, 12, 13, 12, 18, 12, 11, 11, 11, 11, 11, 11, 9, 10, 22, 19, 19, 18, 19, 17, 18, 12, 18, 11, 10, 22, 19, 18, 18, 18, 18, 11, 11, 10, 10, 10, 22, 19, 12, 18, 18, 18, 10, 11, 10, 9, 10, 22, 63, 64, 17, 18, 24, 40, 21, 18, 18, 19, 14, 14, 25, 21, 19, 17, 17, 18, 17, 13, 13, 13, 21, 19, 19, 19, 17, 12, 12, 12, 12, 11, 20, 13, 18, 12, 12, 12, 11, 11, 11, 11, 23, 21, 22, 21, 21, 21, 21, 21, 11, 10, 11, 23, 21, 21, 11, 12, 13, 11, 11, 11, 10, 10, 23, 24, 16, 16, 22, 21, 13, 12, 13, 12, 12, 25, 59, 62, 30, 48, 32, 22, 19, 14, 13, 12, 12, 12, 22, 19, 19, 14, 14, 14, 13, 13, 12, 11, 25, 25, 24, 21, 19, 19, 14, 14, 13, 14, 19, 18, 13, 12, 13, 12, 12, 12, 12, 12, 22, 23, 23, 22, 22, 22, 22, 22, 21, 20, 14, 23, 41, 43, 41, 40, 39, 39, 39, 39, 25, 35, 36, 56, 60, 35, 41, 51, 77, 38, 39, 40, 40, 40, 36, 36, 23, 21, 22, 37, 55, 40, 67, 20, 20, 21, 21, 21, 21, 21, 12, 12, 19, 23, 56, 35, 41, 51, 49, 39, 37, 37, 36, 26, 25, 41, 41, 41, 41, 40, 40, 38, 26, 25, 24, 40, 40, 40, 40, 38, 25, 40, 25, 27, 22, 40, 38, 35, 24, 23, 22, 21, 20, 20, 20, 36, 38, 26, 36, 39, 24, 37, 23, 24, 18, 23, 35, 57, 58, 39, 67, 17, 17, 17, 17, 17, 17, 17, 10, 9, 9, 23, 17, 17, 18, 10, 18, 9, 9, 9, 9, 9, 23, 17, 17, 18, 10, 10, 9, 9, 9, 8, 8, 23, 56, 59, 17, 18, 24, 31, 23, 22, 21, 15, 15, 15, 29, 26, 22, 19, 18, 19, 19, 13, 12, 12, 20, 19, 19, 19, 18, 19, 19, 13, 19, 12, 19, 14, 12, 12, 13, 13, 13, 14, 13, 11, 23, 19, 15, 14, 13, 12, 12, 12, 13, 12, 13, 23, 19, 12, 13, 13, 13, 12, 11, 12, 12, 13, 23, 19, 14, 14, 14, 13, 12, 12, 12, 12, 12, 23, 57, 61, 39, 68, 17, 17, 17, 17, 17, 11, 11, 11, 10, 9, 23, 17, 17, 17, 10, 10, 9, 9, 9, 9, 9, 23, 57, 59, 17, 18, 24, 34, 26, 22, 22, 16, 14, 14, 30, 27, 23, 20, 20, 20, 19, 14, 14, 14, 23, 22, 21, 21, 21, 21, 21, 14, 21, 13, 21, 15, 14, 13, 13, 13, 12, 13, 13, 13, 23, 23, 14, 13, 14, 12, 11, 12, 11, 11, 11, 28, 24, 24, 24, 14, 15, 13, 14, 14, 14, 12, 28, 57, 60, 39, 68, 20, 20, 21, 21, 13, 20, 11, 11, 10, 12, 23, 20, 13, 21, 21, 12, 14, 20, 10, 11, 11, 23, 56, 59]
Top (solver, dofs, rhs, iters, s):
- mg, 623772, 9, 63, 99.73
- mg, 654243, 9, 62, 75.62
- mg, 588288, 9, 59, 72.56
- mg, 623052, 9, 60, 69.11
- mg, 628416, 9, 59, 67.02
- over 60 s: mg, 623772, 9, 63, 99.73
- over 60 s: mg, 588288, 9, 59, 72.56
- over 60 s: mg, 654243, 9, 62, 75.62
- over 60 s: mg, 632421, 9, 59, 61.17
- over 60 s: mg, 570135, 9, 57, 62.42
- over 60 s: mg, 623052, 9, 60, 69.11
- over 60 s: mg, 568188, 9, 56, 62.67
- over 60 s: mg, 628416, 9, 59, 67.02

### enclosure-smart-button
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):

### enclosure-speaker
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):

### enclosure-tool-grip
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):

### intercooler-pod-core
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):

### lpbf-intercooler-core
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):

### mbb-beam
852 solves, 392 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
- direct, 254898, 1, -, 10.15
- direct, 254049, 1, -, 10.04
- direct, 254862, 1, -, 9.96
- direct, 249963, 1, -, 9.75
- direct, 257307, 1, -, 9.31

### motor-mount
600 solves, 180 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
- direct, 104454, 2, -, 3.5
- direct, 113652, 2, -, 3.31
- direct, 104559, 2, -, 3.18
- direct, 112026, 2, -, 3.05
- direct, 109173, 2, -, 2.9

### printed-hook
679 solves, 407 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
- direct, 218049, 1, -, 12.02
- direct, 201789, 1, -, 10.57
- direct, 201792, 1, -, 8.79
- direct, 145482, 1, -, 5.21
- direct, 144246, 1, -, 5.19

### robot-turret
920 solves, 599 s in them (summed over processes). mg solve_many: 6 calls, iters min/median/max 23/48/55, per call: [55, 29, 51, 26, 48, 23]
Top (solver, dofs, rhs, iters, s):
- direct, 240900, 3, -, 16.07
- direct, 230553, 3, -, 15.36
- direct, 238854, 3, -, 14.67
- direct, 236130, 3, -, 9.33
- direct, 237747, 3, -, 9.28

### robot-upper-arm
385 solves, 269 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
- direct, 276048, 3, -, 13.82
- direct, 274452, 3, -, 13.61
- direct, 281838, 3, -, 10.03
- direct, 273219, 3, -, 8.64
- direct, 58995, 1, -, 3.32

### robot-wrist-link-mjf
571 solves, 1056 s in them (summed over processes). mg solve_many: 1 calls, iters min/median/max 2593/2593/2593, per call: [2593]
Top (solver, dofs, rhs, iters, s):
- mg, 440361, 3, 2593, 862.19
- direct, 284916, 3, -, 7.49
- direct, 172878, 3, -, 3.6
- direct, 162585, 3, -, 3.6
- direct, 141216, 3, -, 2.36
- over 60 s: mg, 440361, 3, 2593, 862.19

### robot-wrist-yoke
1420 solves, 435 s in them (summed over processes). mg solve_many: 7 calls, iters min/median/max 35/149/188, per call: [79, 35, 179, 171, 82, 149, 188]
Top (solver, dofs, rhs, iters, s):
- direct, 289272, 3, -, 14.13
- direct, 289272, 3, -, 14.02
- direct, 289272, 3, -, 13.65
- mg, 289272, 3, 188, 7.53
- mg, 289272, 3, 171, 7.52

### touch-mic-feel
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):

### touch-mic-pad
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):

### wall-bracket-fasteners
1166 solves, 368 s in them (summed over processes). mg solve_many: 26 calls, iters min/median/max 8/13/21, per call: [11, 8, 12, 8, 13, 9, 15, 12, 16, 11, 15, 10, 15, 10, 15, 11, 16, 10, 16, 10, 21, 13, 19, 14, 15, 11]
Top (solver, dofs, rhs, iters, s):
- direct, 220257, 2, -, 5.85
- direct, 218454, 2, -, 5.77
- direct, 211521, 2, -, 5.55
- direct, 213030, 2, -, 5.54
- direct, 215031, 2, -, 5.32

### wall-bracket
1080 solves, 320 s in them (summed over processes). mg solve_many: 22 calls, iters min/median/max 7/12/18, per call: [11, 8, 12, 7, 13, 8, 15, 12, 15, 11, 14, 10, 14, 10, 14, 9, 15, 11, 14, 9, 18, 10]
Top (solver, dofs, rhs, iters, s):
- direct, 236478, 1, -, 6.71
- direct, 235935, 1, -, 6.14
- direct, 207204, 1, -, 5.72
- direct, 205818, 1, -, 5.29
- direct, 207357, 1, -, 5.28
