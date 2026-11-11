
### T1 OMAT-0 medium on SrTiO3, fp32: atom-steps/s (ms per call); FID! = failed the fidelity gate

| atoms | tm graph | tm e2e | mt-cueq13 graph | mt-oeq graph | mt-cueq13 ase | mt-oeq ase | sx012-cap ase | sx012-thr ase | tm graph / best graph competitor | tm e2e / best ASE-scope competitor |
|---|---|---|---|---|---|---|---|---|---|---|
| 40 | 6.77e+04 (0.591 ms) | 2.69e+04 (1.49 ms) | 550 (72.7 ms) | 769 (52 ms) | 475 (84.2 ms) | 714 (56 ms) | 9.97e+03 (4.01 ms) | 1.09e+04 (3.68 ms) | 88.01x | 2.47x |
| 135 | 1.61e+05 (0.837 ms) | 4.47e+04 (3.02 ms) | 2.12e+03 (63.6 ms) | 2.43e+03 (55.6 ms) | 1.32e+03 (102 ms) | 2.13e+03 (63.5 ms) | 3.23e+04 (4.18 ms) | 2.85e+04 (4.73 ms) | 66.49x | 1.38x |
| 320 | 2.49e+05 (1.29 ms) | 9.22e+04 (3.47 ms) | 4.36e+03 (73.3 ms) | 6.17e+03 (51.8 ms) | 3.21e+03 (99.6 ms) | 5.13e+03 (62.4 ms) | 6.14e+04 (5.21 ms) | 6.16e+04 (5.19 ms) | 40.29x | 1.50x |
| 1080 | 3.48e+05 (3.1 ms) | 2.03e+05 (5.33 ms) | 1.47e+04 (73.3 ms) | 1.92e+04 (56.4 ms) | 8.32e+03 (130 ms) | 1.02e+04 (106 ms) | 1.19e+05 (9.08 ms) | 1.32e+05 (8.16 ms) | 18.17x | 1.53x |
| 5000 | 4.9e+05 (10.2 ms) | 3.88e+05 (12.9 ms) | 6.08e+04 (82.2 ms) | 2.18e+04 (229 ms) | 2.16e+04 (231 ms) | 1.48e+04 (337 ms) | 1.74e+05 (28.7 ms) | 1.77e+05 (28.3 ms) | 8.05x | 2.19x |
| 40000 | 5.22e+05 (76.7 ms) | 4.8e+05 (83.3 ms) | 9.2e+04 (435 ms) | oom | 3.28e+04 (1.22e+03 ms) | oom | 2.08e+05 (193 ms) | 2.08e+05 (193 ms) | 5.67x | 2.31x |
| 196520 | 5.18e+05 (380 ms) | 4.93e+05 (399 ms) | oom |  | oom |  | 2.11e+05 (933 ms) | 2.11e+05 (932 ms) |  | 2.34x |
| 975560 | 5.13e+05 (1.9e+03 ms) | 4.89e+05 (2e+03 ms) |  |  |  |  | 2e+05 (4.88e+03 ms) | 2.03e+05 (4.81e+03 ms) |  | 2.41x |

### T1 OMAT-0 medium on SrTiO3, fp64: atom-steps/s (ms per call); FID! = failed the fidelity gate

| atoms | tm graph | tm e2e | mt-cueq13 graph | mt-oeq graph | mt-cueq13 ase | mt-oeq ase | sx012-cap ase | sx012-thr ase | tm graph / best graph competitor | tm e2e / best ASE-scope competitor |
|---|---|---|---|---|---|---|---|---|---|---|
| 40 | 5.69e+04 (0.703 ms) | 2.23e+04 (1.79 ms) | 557 (71.8 ms) | 732 (54.7 ms) | 477 (83.8 ms) | 716 (55.9 ms) | 8.22e+03 (4.86 ms) FID! | 8.26e+03 (4.84 ms) FID! | 77.78x | 2.70x |
| 135 | 1.17e+05 (1.15 ms) | 4.56e+04 (2.96 ms) | 1.85e+03 (73.1 ms) | 2.41e+03 (56.1 ms) | 1.39e+03 (97.4 ms) | 1.84e+03 (73.5 ms) | 1.12e+04 (12.1 ms) FID! | 1.92e+04 (7.02 ms) FID! | 48.59x | 2.37x |
| 320 | 1.58e+05 (2.03 ms) | 8.26e+04 (3.88 ms) | 4.41e+03 (72.6 ms) | 5.69e+03 (56.2 ms) | 3.09e+03 (104 ms) | 4.91e+03 (65.2 ms) | 4.7e+04 (6.81 ms) FID! | 4.4e+04 (7.27 ms) FID! | 27.76x | 1.76x |
| 1080 | 1.96e+05 (5.52 ms) | 1.46e+05 (7.42 ms) | 1.41e+04 (76.6 ms) | 1.59e+04 (67.9 ms) | 8e+03 (135 ms) | 9.41e+03 (115 ms) | 7.57e+04 (14.3 ms) FID! | 7.76e+04 (13.9 ms) FID! | 12.29x | 1.88x |
| 5000 | 2.42e+05 (20.7 ms) | 2.14e+05 (23.3 ms) | 5.77e+04 (86.6 ms) | 1.65e+04 (302 ms) | 2.05e+04 (244 ms) | 1.19e+04 (420 ms) | 8.94e+04 (55.9 ms) | 8.89e+04 (56.2 ms) | 4.19x | 2.40x |
| 40000 | 2.51e+05 (160 ms) | 2.4e+05 (167 ms) | oom | oom | oom | oom | 9.4e+04 (426 ms) | 9.4e+04 (425 ms) |  | 2.56x |
| 196520 | 2.49e+05 (788 ms) | 2.43e+05 (808 ms) |  |  |  |  | 9.64e+04 (2.04e+03 ms) | 9.64e+04 (2.04e+03 ms) |  | 2.52x |
| 975560 | 2.35e+05 (4.16e+03 ms) | 2.3e+05 (4.25e+03 ms) |  |  |  |  | failed | failed |  |  |

### T2 MPA-0 medium on water, fp32: atom-steps/s (ms per call); FID! = failed the fidelity gate

| atoms | tm graph | tm e2e | mt-cueq13 graph | mt-oeq graph | mt-cueq13 ase | mt-oeq ase | sx012-cap ase | sx012-thr ase | tm graph / best graph competitor | tm e2e / best ASE-scope competitor |
|---|---|---|---|---|---|---|---|---|---|---|
| 81 | 1.08e+05 (0.749 ms) | 3.95e+04 (2.05 ms) |  |  | 862 (93.9 ms) | 1.32e+03 (61.5 ms) | 1.8e+04 (4.49 ms) | 1.96e+04 (4.12 ms) |  | 2.01x |
| 648 | 2.73e+05 (2.37 ms) | 1.54e+05 (4.21 ms) |  |  | 6.23e+03 (104 ms) | 8.89e+03 (72.9 ms) | 9.3e+04 (6.97 ms) | 9.91e+04 (6.54 ms) |  | 1.56x |
| 3000 | 4.06e+05 (7.38 ms) | 3.19e+05 (9.4 ms) |  |  | 1.77e+04 (169 ms) | 1.44e+04 (208 ms) | 1.5e+05 (20 ms) | 1.49e+05 (20.1 ms) |  | 2.13x |
| 24000 | 4.48e+05 (53.6 ms) | 4.13e+05 (58 ms) |  |  | 2.34e+04 (1.03e+03 ms) | 1.42e+04 (1.7e+03 ms) | 1.91e+05 (126 ms) | 1.91e+05 (126 ms) |  | 2.16x |
| 192000 | 4.47e+05 (429 ms) | 4.3e+05 (447 ms) |  |  | oom | oom | 1.89e+05 (1.01e+03 ms) | 1.91e+05 (1.01e+03 ms) |  | 2.25x |
| 648000 | 4.45e+05 (1.46e+03 ms) | 4.27e+05 (1.52e+03 ms) |  |  |  |  | 1.87e+05 (3.46e+03 ms) | 1.8e+05 (3.6e+03 ms) |  | 2.28x |

### T2 MPA-0 medium on water, fp64: atom-steps/s (ms per call); FID! = failed the fidelity gate

| atoms | tm graph | tm e2e | mt-cueq13 graph | mt-oeq graph | mt-cueq13 ase | mt-oeq ase | sx012-cap ase | sx012-thr ase | tm graph / best graph competitor | tm e2e / best ASE-scope competitor |
|---|---|---|---|---|---|---|---|---|---|---|
| 81 | 8e+04 (1.01 ms) | 3.51e+04 (2.31 ms) |  |  | 865 (93.6 ms) | 1.3e+03 (62.2 ms) | 1.45e+04 (5.58 ms) FID! | 1.39e+04 (5.84 ms) FID! |  | 2.42x |
| 648 | 1.52e+05 (4.25 ms) | 1.06e+05 (6.13 ms) |  |  | 6.17e+03 (105 ms) | 8.77e+03 (73.9 ms) | 5.15e+04 (12.6 ms) FID! | 6.1e+04 (10.6 ms) FID! |  | 1.73x |
| 3000 | 1.89e+05 (15.9 ms) | 1.68e+05 (17.8 ms) |  |  | 1.67e+04 (179 ms) | 1.18e+04 (255 ms) | 7.78e+04 (38.6 ms) FID! | 7.85e+04 (38.2 ms) FID! |  | 2.14x |
| 24000 | 1.98e+05 (121 ms) | 1.92e+05 (125 ms) |  |  | 1.95e+04 (1.23e+03 ms) | oom | 8.4e+04 (286 ms) | 8.4e+04 (286 ms) |  | 2.28x |
| 192000 | 1.97e+05 (972 ms) | 1.94e+05 (989 ms) |  |  | oom |  | 8.6e+04 (2.23e+03 ms) | 8.6e+04 (2.23e+03 ms) |  | 2.26x |
| 648000 | 1.95e+05 (3.33e+03 ms) | 1.91e+05 (3.4e+03 ms) |  |  |  |  | 8.96e+04 (7.23e+03 ms) | failed |  | 2.13x |

### B1 batching, 60 atoms per structure, fp32: atom-steps/s (ms per call)

| batch | tm graph | mt-cueq13 graph | mt-oeq graph | sx012-cap ase (serial) | tm / best graph competitor | tm / sx |
|---|---|---|---|---|---|---|
| 1 | 9.63e+04 (0.623 ms) | 962 (62.4 ms) | 1.08e+03 (55.4 ms) | 1.45e+04 (4.15 ms) | 88.96x | 6.66x |
| 8 | 2.85e+05 (1.68 ms) | 6.57e+03 (73.1 ms) | 8.91e+03 (53.9 ms) | 1.69e+04 (28.5 ms) | 32.00x | 16.91x |
| 64 | 4.8e+05 (8.01 ms) | 4.97e+04 (77.3 ms) | 2.17e+04 (177 ms) | 1.33e+04 (288 ms) | 9.65x | 35.97x |
| 256 | 5.24e+05 (29.3 ms) | 9.18e+04 (167 ms) | 2.17e+04 (707 ms) |  | 5.71x |  |
| 1024 | 5.29e+05 (116 ms) | 9.4e+04 (654 ms) | oom |  | 5.63x |  |

### B1 batching, 180 atoms per structure, fp32: atom-steps/s (ms per call)

| batch | tm graph | mt-cueq13 graph | mt-oeq graph | sx012-cap ase (serial) | tm / best graph competitor | tm / sx |
|---|---|---|---|---|---|---|
| 1 | 1.9e+05 (0.948 ms) | 2.48e+03 (72.6 ms) | 3.21e+03 (56.1 ms) | 1.52e+04 (11.8 ms) | 59.20x | 12.49x |
| 8 | 3.81e+05 (3.78 ms) | 1.95e+04 (73.9 ms) | 1.99e+04 (72.3 ms) | 4.3e+04 (33.5 ms) | 19.13x | 8.85x |
| 64 | 5.17e+05 (22.3 ms) | 8.75e+04 (132 ms) | 2.16e+04 (533 ms) | 4.17e+04 (276 ms) | 5.91x | 12.40x |
| 256 | 5.24e+05 (88 ms) | 9.31e+04 (495 ms) | oom |  | 5.62x |  |
| 1024 | 5.24e+05 (352 ms) | oom | oom |  |  |  |

### B1 batching, 60 atoms per structure, fp64: atom-steps/s (ms per call)

| batch | tm graph | mt-cueq13 graph | mt-oeq graph | sx012-cap ase (serial) | tm / best graph competitor | tm / sx |
|---|---|---|---|---|---|---|
| 1 | 7.25e+04 (0.827 ms) | 826 (72.7 ms) | 1.09e+03 (55.1 ms) | 1.17e+04 (5.12 ms) FID! | 66.61x | 6.19x |
| 8 | 1.7e+05 (2.83 ms) | 6.43e+03 (74.7 ms) | 9.2e+03 (52.2 ms) | 1.26e+04 (38.2 ms) | 18.45x | 13.50x |
| 64 | 2.39e+05 (16.1 ms) | 4.65e+04 (82.6 ms) | 1.66e+04 (232 ms) | 1.24e+04 (311 ms) | 5.13x | 19.30x |
| 256 | 2.51e+05 (61.2 ms) | 6.29e+04 (244 ms) | 1.64e+04 (937 ms) |  | 3.99x |  |
| 1024 | 2.53e+05 (243 ms) | oom | oom |  |  |  |

### B1 batching, 180 atoms per structure, fp64: atom-steps/s (ms per call)

| batch | tm graph | mt-cueq13 graph | mt-oeq graph | sx012-cap ase (serial) | tm / best graph competitor | tm / sx |
|---|---|---|---|---|---|---|
| 1 | 1.29e+05 (1.39 ms) | 2.55e+03 (70.7 ms) | 3.42e+03 (52.6 ms) | 2.34e+04 (7.69 ms) FID! | 37.78x | 5.52x |
| 8 | 2.12e+05 (6.79 ms) | 2.04e+04 (70.6 ms) | 1.6e+04 (89.9 ms) | 2.99e+04 (48.1 ms) | 10.41x | 7.09x |
| 64 | 2.49e+05 (46.2 ms) | 6.18e+04 (186 ms) | 1.63e+04 (705 ms) | 2.81e+04 (410 ms) | 4.03x | 8.86x |
| 256 | 2.53e+05 (182 ms) | oom | oom |  |  |  |
| 1024 | 2.52e+05 (731 ms) | oom | oom |  |  |  |

### Capacity: largest system completing 3 jittered E+F+S calls (bisection, e2e scope), bytes per atom from the largest ok probe

| row | package | precision | max atoms | ms/call at max | peak device MB | bytes/atom (device peak / atoms) |
|---|---|---|---|---|---|---|
| C1 | mt-cueq13 | fp32 | 60,835 | 2813 | 79752 | 1374637 |
| C1 | mt-cueq13 | fp64 | 29,160 | 2129 | 76696 | 2757942 |
| C1 | mt-oeq | fp32 | 34,295 | 3136 | 78964 | 2414339 |
| C1 | mt-oeq | fp64 | 16,875 | 2550 | 77678 | 4826743 |
| C1 | sx012-cap | fp32 | 1,044,300 | 5028 | 61678 | 61931 |
| C1 | sx012-cap | fp64 | 730,080 | 7183 | 79550 | 114254 |
| C1 | tm | fp32 | 1,595,280 | 5677 | 78750 | 51762 |
| C1 | tm | fp64 | 847,000 | 6087 | 79190 | 98036 |
| C1 | tm-tiled | fp32 | 25,294,320 | 90245 | 79812 | 3309 |
| C1 | tm-tiled | fp64 | 13,045,140 | 104270 | 80018 | 6432 |
| C1T | sx012-cap | fp32 | 0 | None | None | None |
| C1T | sx012-cap | fp64 | 0 | None | None | None |
| C2 | sx012-cap | fp32 | 1,038,741 | 5418 | 62126 | 62714 |
| C2 | tm-tiled | fp32 | 25,707,132 | 135518 | 80498 | 3283 |

### First call (setup + first E/F/S call), seconds, from the T1 records

| atoms | prec | tm setup / first | mt-cueq13 | mt-oeq | sx012-cap |
|---|---|---|---|---|---|
| 40 | fp32 | 1.4 / 0.8 | 11.2 / 16.2 | 7.5 / 1.7 | 2.5 / 2.3 |
| 135 | fp32 | 0.9 / 0.7 | 11.3 / 16.1 | 7.6 / 1.6 | 2.0 / 1.8 |
| 320 | fp32 | 0.9 / 0.7 | 11.3 / 16.3 | 7.3 / 1.6 | 2.0 / 1.7 |
| 1080 | fp32 | 0.9 / 0.6 | 11.3 / 16.6 | 7.9 / 1.7 | 2.3 / 1.3 |
| 5000 | fp32 | 0.8 / 0.6 | 11.5 / 17.6 | 7.3 / 1.7 | 2.3 / 1.2 |
| 40000 | fp32 | 0.9 / 0.7 | 16.5 / 36.5 |  | 2.1 / 1.3 |
| 196520 | fp32 | 2.3 / 1.0 |  |  | 2.5 / 2.0 |
| 975560 | fp32 | 2.4 / 2.5 |  |  | 4.3 / 6.2 |
| 40 | fp64 | 0.9 / 0.9 | 9.9 / 15.9 | 7.7 / 1.6 | 5.6 / 1.8 |
| 135 | fp64 | 0.9 / 0.6 | 9.9 / 16.2 | 7.9 / 1.7 | 2.0 / 6.6 |
| 320 | fp64 | 0.8 / 0.7 | 9.7 / 16.5 | 7.7 / 1.6 | 2.0 / 1.9 |
| 1080 | fp64 | 0.9 / 1.0 | 9.9 / 16.7 | 7.7 / 1.7 | 2.2 / 2.3 |
| 5000 | fp64 | 0.9 / 0.7 | 10.0 / 19.3 | 8.5 / 1.8 | 2.1 / 1.9 |
| 40000 | fp64 | 1.0 / 0.8 |  |  | 2.1 / 2.5 |
| 196520 | fp64 | 1.1 / 1.5 |  |  | 2.4 / 4.0 |
| 975560 | fp64 | 2.4 / 4.8 |  |  |  |

### D1 / D4 driver rows (TurboMACE against torch-sim)

| row | package | case | metric | status |
|---|---|---|---|---|
| D1 | tm | 1080 atoms {'ensemble': 'nve'} | {'atom_steps_per_s': 333343.4359, 'ms_per_call': 3.2399, 'ns_per_day': 53.3349, 'wall_s': 1.2055} | ok  |
| D1 | tm | 1080 atoms {'ensemble': 'nvt_langevin'} | {'atom_steps_per_s': 326530.3096, 'ms_per_call': 3.3075, 'ns_per_day': 52.2448, 'wall_s': 1.2134} | ok  |
| D1 | tm | 98415 atoms {'ensemble': 'nve'} | {'atom_steps_per_s': 481994.434, 'ms_per_call': 204.1829, 'ns_per_day': 0.8463, 'wall_s': 14.943} | ok  |
| D1 | tm | 98415 atoms {'ensemble': 'nvt_langevin'} | {'atom_steps_per_s': 479770.1642, 'ms_per_call': 205.1295, 'ns_per_day': 0.8424, 'wall_s': 15.0038} | ok  |
| D1 | ts-mt | 1080 atoms {'ensemble': 'nve'} | {'atom_steps_per_s': 8870.1555, 'ms_per_call': 121.7566, 'ns_per_day': 1.4192, 'wall_s': 45.6401} | ok  |
| D1 | ts-mt | 1080 atoms {'ensemble': 'nvt_langevin'} | {'atom_steps_per_s': 8954.5233, 'ms_per_call': 120.6094, 'ns_per_day': 1.4327, 'wall_s': 45.0025} | ok  |
| D1 | ts-mt | 98415 atoms {'ensemble': 'nve'} | {} | oom RuntimeError: The following operation failed in the TorchScript interpreter.
Tra |
| D1 | ts-mt | 98415 atoms {'ensemble': 'nvt_langevin'} | {} | oom RuntimeError: The following operation failed in the TorchScript interpreter.
Tra |
| D1 | ts-tm | 1080 atoms {'ensemble': 'nve'} | {'atom_steps_per_s': 217532.5641, 'ms_per_call': 4.9648, 'ns_per_day': 34.8052, 'wall_s': 1.8097} | ok  |
| D1 | ts-tm | 1080 atoms {'ensemble': 'nvt_langevin'} | {'atom_steps_per_s': 206223.1916, 'ms_per_call': 5.237, 'ns_per_day': 32.9957, 'wall_s': 1.8879} | ok  |
| D1 | ts-tm | 98415 atoms {'ensemble': 'nve'} | {'atom_steps_per_s': 450511.6939, 'ms_per_call': 218.4516, 'ns_per_day': 0.791, 'wall_s': 16.0592} | ok  |
| D1 | ts-tm | 98415 atoms {'ensemble': 'nvt_langevin'} | {'atom_steps_per_s': 449142.2936, 'ms_per_call': 219.1176, 'ns_per_day': 0.7886, 'wall_s': 16.0797} | ok  |
| D4 | tm | 0 atoms {'optimizer': 'lbfgs', 'cell': True, 'fmax': 0.05, 'n': 500, 'repeats': 1, 'max_atoms': 120, 'policy': 'serial'} | {'wall_s': 87.5238, 'structures_per_s': 5.7127, 'gpu_util_pct': 75.1494, 'atom_steps_per_s': 13794.0154, 'ms_per_call': 175.0477, 'evals_per_structure': 86.1499} | ok  |
| D4 | tm | 0 atoms {'optimizer': 'lbfgs', 'cell': True, 'fmax': 0.05, 'n': 500, 'repeats': 1, 'max_atoms': 120, 'policy': 'static32'} | {'wall_s': 17.045, 'structures_per_s': 29.3342, 'gpu_util_pct': 74.0323, 'atom_steps_per_s': 71450.7681, 'ms_per_call': 34.0899, 'evals_per_structure': 86.9042} | ok  |
| D4 | tm | 0 atoms {'optimizer': 'lbfgs', 'cell': True, 'fmax': 0.05, 'n': 500, 'repeats': 1, 'max_atoms': 120, 'policy': 'eager'} | {'wall_s': 5.4245, 'structures_per_s': 92.174, 'gpu_util_pct': 78.5, 'atom_steps_per_s': 226840.9338, 'ms_per_call': 10.849, 'evals_per_structure': 87.8053} | ok  |
| D4 | tm | 0 atoms {'optimizer': 'lbfgs', 'cell': True, 'fmax': 0.05, 'n': 500, 'repeats': 1, 'max_atoms': 120, 'policy': 'auto'} | {'wall_s': 5.4305, 'structures_per_s': 92.0724, 'gpu_util_pct': 78.2, 'atom_steps_per_s': 226782.4798, 'ms_per_call': 10.861, 'evals_per_structure': 87.8795} | ok  |
| D4 | ts-mt | 0 atoms {'optimizer': 'lbfgs', 'cell': True, 'fmax': 0.05, 'n': 500, 'repeats': 1, 'max_atoms': 120, 'policy': 'default'} | {} | failed NeighborOverflowError: The number of neighbors is larger than the maximum allowe |
| D4 | ts-tm | 0 atoms {'optimizer': 'lbfgs', 'cell': True, 'fmax': 0.05, 'n': 500, 'repeats': 1, 'max_atoms': 120, 'policy': 'default'} | {'wall_s': 16.2925, 'structures_per_s': 30.689, 'gpu_util_pct': 49.6207, 'atom_steps_per_s': 98593.183, 'ms_per_call': 32.585, 'evals_per_structure': 114.6231} | ok  |

### torch-sim batching, fp32 (plan rows P2, torch-sim 0.6.2; ts-tm drives an earlier TurboMACE build, so compare ts-mt with tm)

| atoms | batch | tm graph (now) | ts-mt (torch-sim + mace-torch e3nn) | ts-tm (torch-sim + earlier TurboMACE) | tm / ts-mt |
|---|---|---|---|---|---|
| 60 | 1 | 9.63e+04 (0.623 ms) | 975 (61.6 ms) | 3.23e+04 (1.86 ms) | 98.85x |
| 60 | 2 |  | 1.94e+03 (61.8 ms) | 5.98e+04 (2.01 ms) |  |
| 60 | 4 |  | 3.86e+03 (62.3 ms) | 1.07e+05 (2.23 ms) |  |
| 60 | 8 | 2.85e+05 (1.68 ms) | 7.7e+03 (62.3 ms) | 1.6e+05 (3.01 ms) | 37.02x |
| 60 | 16 |  | 8.87e+03 (108 ms) | 2.2e+05 (4.37 ms) |  |
| 60 | 32 |  | 9.33e+03 (206 ms) | 2.8e+05 (6.85 ms) |  |
| 60 | 64 | 4.8e+05 (8.01 ms) | 9.56e+03 (402 ms) | 3.4e+05 (11.3 ms) | 50.16x |
| 60 | 128 |  | 9.65e+03 (796 ms) | 3.7e+05 (20.8 ms) |  |
| 60 | 256 | 5.24e+05 (29.3 ms) | oom | 3.87e+05 (39.7 ms) |  |
| 60 | 512 |  |  | 3.98e+05 (77.3 ms) |  |
| 60 | 1024 | 5.29e+05 (116 ms) |  | 4.01e+05 (153 ms) |  |
| 180 | 1 | 1.9e+05 (0.948 ms) | 2.89e+03 (62.4 ms) | 8.12e+04 (2.22 ms) | 65.78x |
| 180 | 2 |  | 5.81e+03 (62 ms) | 1.33e+05 (2.72 ms) |  |
| 180 | 4 |  | 8.31e+03 (86.6 ms) | 1.87e+05 (3.86 ms) |  |
| 180 | 8 | 3.81e+05 (3.78 ms) | 9.02e+03 (160 ms) | 2.62e+05 (5.49 ms) | 42.23x |
| 180 | 16 |  | 9.38e+03 (307 ms) | 3.17e+05 (9.08 ms) |  |
| 180 | 32 |  | 9.54e+03 (604 ms) | 3.52e+05 (16.4 ms) |  |
| 180 | 64 | 5.17e+05 (22.3 ms) | oom | 3.73e+05 (30.9 ms) |  |
| 180 | 128 |  |  | 3.85e+05 (59.8 ms) |  |
| 180 | 256 | 5.24e+05 (88 ms) |  | 3.9e+05 (118 ms) |  |
| 180 | 512 |  |  | 3.9e+05 (236 ms) |  |
| 180 | 1024 | 5.24e+05 (352 ms) |  | 3.9e+05 (473 ms) |  |

### TurboMACE before (6 Nov build, before #71-#88) and after (main 6f4caaf), atom-steps/s

| row | scope | prec | atoms | batch | before | after | after / before |
|---|---|---|---|---|---|---|---|
| B1 | graph | fp32 | 60 | 1 | 4.59e+04 | 9.63e+04 | 2.10x |
| B1 | graph | fp32 | 60 | 8 | 1.97e+05 | 2.85e+05 | 1.45x |
| B1 | graph | fp32 | 60 | 64 | 3.79e+05 | 4.8e+05 | 1.27x |
| B1 | graph | fp32 | 60 | 256 | 4.27e+05 | 5.24e+05 | 1.23x |
| B1 | graph | fp32 | 60 | 1024 | 4.38e+05 | 5.29e+05 | 1.21x |
| B1 | graph | fp32 | 180 | 1 | 1.12e+05 | 1.9e+05 | 1.70x |
| B1 | graph | fp32 | 180 | 8 | 2.79e+05 | 3.81e+05 | 1.36x |
| B1 | graph | fp32 | 180 | 64 | 4.11e+05 | 5.17e+05 | 1.26x |
| B1 | graph | fp32 | 180 | 256 | 4.25e+05 | 5.24e+05 | 1.23x |
| B1 | graph | fp32 | 180 | 1024 | 4.27e+05 | 5.24e+05 | 1.23x |
| B1 | graph | fp64 | 60 | 1 | 3.94e+04 | 7.25e+04 | 1.84x |
| B1 | graph | fp64 | 60 | 8 | 1.26e+05 | 1.7e+05 | 1.34x |
| B1 | graph | fp64 | 60 | 64 | 1.96e+05 | 2.39e+05 | 1.21x |
| B1 | graph | fp64 | 60 | 256 | 2.07e+05 | 2.51e+05 | 1.21x |
| B1 | graph | fp64 | 60 | 1024 | 2.08e+05 | 2.53e+05 | 1.22x |
| B1 | graph | fp64 | 180 | 1 | 8.71e+04 | 1.29e+05 | 1.48x |
| B1 | graph | fp64 | 180 | 8 | 1.75e+05 | 2.12e+05 | 1.21x |
| B1 | graph | fp64 | 180 | 64 | 2.02e+05 | 2.49e+05 | 1.23x |
| B1 | graph | fp64 | 180 | 256 | 2.05e+05 | 2.53e+05 | 1.24x |
| B1 | graph | fp64 | 180 | 1024 | 2.05e+05 | 2.52e+05 | 1.23x |
| T1 | e2e | fp32 | 40 | 1 | 1.78e+04 | 2.69e+04 | 1.51x |
| T1 | e2e | fp32 | 135 | 1 | 3.93e+04 | 4.47e+04 | 1.14x |
| T1 | e2e | fp32 | 320 | 1 | 7.82e+04 | 9.22e+04 | 1.18x |
| T1 | e2e | fp32 | 1080 | 1 | 1.48e+05 | 2.03e+05 | 1.37x |
| T1 | e2e | fp32 | 5000 | 1 | 2.83e+05 | 3.88e+05 | 1.37x |
| T1 | e2e | fp32 | 40000 | 1 | 3.75e+05 | 4.8e+05 | 1.28x |
| T1 | e2e | fp32 | 196520 | 1 | 3.82e+05 | 4.93e+05 | 1.29x |
| T1 | e2e | fp32 | 975560 | 1 | 3.82e+05 | 4.89e+05 | 1.28x |
| T1 | graph | fp32 | 40 | 1 | 3.16e+04 | 6.77e+04 | 2.14x |
| T1 | graph | fp32 | 135 | 1 | 9.01e+04 | 1.61e+05 | 1.79x |
| T1 | graph | fp32 | 320 | 1 | 1.55e+05 | 2.49e+05 | 1.61x |
| T1 | graph | fp32 | 1080 | 1 | 2.59e+05 | 3.48e+05 | 1.34x |
| T1 | graph | fp32 | 5000 | 1 | 3.74e+05 | 4.9e+05 | 1.31x |
| T1 | graph | fp32 | 40000 | 1 | 4.13e+05 | 5.22e+05 | 1.26x |
| T1 | graph | fp32 | 196520 | 1 | 4.11e+05 | 5.18e+05 | 1.26x |
| T1 | graph | fp32 | 975560 | 1 | 4.07e+05 | 5.13e+05 | 1.26x |
| T1 | e2e | fp64 | 40 | 1 | 1.64e+04 | 2.23e+04 | 1.36x |
| T1 | e2e | fp64 | 135 | 1 | 3.59e+04 | 4.56e+04 | 1.27x |
| T1 | e2e | fp64 | 320 | 1 | 6.56e+04 | 8.26e+04 | 1.26x |
| T1 | e2e | fp64 | 1080 | 1 | 1.11e+05 | 1.46e+05 | 1.31x |
| T1 | e2e | fp64 | 5000 | 1 | 1.65e+05 | 2.14e+05 | 1.30x |
| T1 | e2e | fp64 | 40000 | 1 | 1.88e+05 | 2.4e+05 | 1.27x |
| T1 | e2e | fp64 | 196520 | 1 | 1.88e+05 | 2.43e+05 | 1.29x |
| T1 | e2e | fp64 | 975560 | 1 | 1.86e+05 | 2.3e+05 | 1.23x |
| T1 | graph | fp64 | 40 | 1 | 2.83e+04 | 5.69e+04 | 2.01x |
| T1 | graph | fp64 | 135 | 1 | 7.35e+04 | 1.17e+05 | 1.59x |
| T1 | graph | fp64 | 320 | 1 | 1.11e+05 | 1.58e+05 | 1.42x |
| T1 | graph | fp64 | 1080 | 1 | 1.51e+05 | 1.96e+05 | 1.30x |
| T1 | graph | fp64 | 5000 | 1 | 1.93e+05 | 2.42e+05 | 1.25x |
| T1 | graph | fp64 | 40000 | 1 | 1.98e+05 | 2.51e+05 | 1.27x |
| T1 | graph | fp64 | 196520 | 1 | 1.96e+05 | 2.49e+05 | 1.27x |
| T1 | graph | fp64 | 975560 | 1 | 1.9e+05 | 2.35e+05 | 1.23x |
| T2 | graph | fp32 | 81 | 1 | 5.24e+04 | 1.08e+05 | 2.06x |
| T2 | graph | fp32 | 648 | 1 | 2.05e+05 | 2.73e+05 | 1.33x |
| T2 | graph | fp32 | 3000 | 1 | 3.06e+05 | 4.06e+05 | 1.33x |
| T2 | graph | fp32 | 24000 | 1 | 3.43e+05 | 4.48e+05 | 1.31x |
| T2 | graph | fp32 | 192000 | 1 | 3.4e+05 | 4.47e+05 | 1.31x |
| T2 | graph | fp32 | 648000 | 1 | 3.32e+05 | 4.45e+05 | 1.34x |
| T2 | graph | fp64 | 81 | 1 | 4.29e+04 | 8e+04 | 1.86x |
| T2 | graph | fp64 | 648 | 1 | 1.15e+05 | 1.52e+05 | 1.33x |
| T2 | graph | fp64 | 3000 | 1 | 1.47e+05 | 1.89e+05 | 1.29x |
| T2 | graph | fp64 | 24000 | 1 | 1.47e+05 | 1.98e+05 | 1.35x |
| T2 | graph | fp64 | 192000 | 1 | 1.41e+05 | 1.97e+05 | 1.40x |
| T2 | graph | fp64 | 648000 | 1 | 1.48e+05 | 1.95e+05 | 1.31x |
