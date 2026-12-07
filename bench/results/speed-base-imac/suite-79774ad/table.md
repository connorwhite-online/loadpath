| case | state | total s | pass | slowest solve_many (solver, dofs, rhs, iters, s) | max iters | >60 s | flags |
|---|---|---|---|---|---|---|---|
| arm-link-cast | done | 423 | yes | direct, 254028, 2, -, 12.92 | - | 0 |  |
| arm-link-driven | done | 586 | yes | direct, 622785, 8, -, 27.75 | - | 0 |  |
| arm-link-sandwich | done | 434 | yes | direct, 435933, 8, -, 34.34 | - | 0 |  |
| arm-link | done | 110 | yes | direct, 261117, 2, -, 7.29 | - | 0 |  |
| bell-crank | done | 743 | yes | direct, 205770, 1, -, 9.83 | 14 | 0 |  |
| enclosure-band-pod | done | 616 | yes | - | - | 0 |  |
| enclosure-desk-hub | done | 7759 | yes | direct, 399873, 3, -, 27.51 | 33 | 0 |  |
| enclosure-remote | running | 16 | - | - | - | 0 |  |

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
0 solves, 0 s in them (summed over processes). mg solve_many: 0 calls
Top (solver, dofs, rhs, iters, s):
