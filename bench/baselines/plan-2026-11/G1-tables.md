
### P2

| model | struct | atoms | batch | out | mt/fp32/graph | mt-cueq/fp32/graph | sx-cap/fp32/ase | sx-thr/fp32/ase | tm/fp32/graph | ts-mt/fp32/torchsim | ts-tm/fp32/torchsim |
|---|---|---|---|---|---|---|---|---|---|---|---|
| omat0 | srtio3 | 60 | 1 | efs | 1.08e+03 (55.6 ms) | 828 (72.5 ms) | 1.43e+04 (4.21 ms) | 1.58e+04 (3.8 ms) | 4.6e+04 (1.3 ms) | 975 (61.6 ms) | 3.23e+04 (1.86 ms) |
| omat0 | srtio3 | 180 | 1 | efs | 3.22e+03 (55.8 ms) | 2.52e+03 (71.6 ms) | 3.84e+04 (4.69 ms) | 4.02e+04 (4.47 ms) | 1.12e+05 (1.61 ms) | 2.89e+03 (62.4 ms) | 8.12e+04 (2.22 ms) |
| omat0 | srtio3 | 60 | 2 | efs | 2.19e+03 (54.9 ms) | 1.67e+03 (72 ms) | 1.6e+04 (7.51 ms) | 1.59e+04 (7.53 ms) | 8.3e+04 (1.45 ms) | 1.94e+03 (61.8 ms) | 5.98e+04 (2.01 ms) |
| omat0 | srtio3 | 180 | 2 | efs | 6.12e+03 (58.8 ms) | 5.75e+03 (62.6 ms) | 4.01e+04 (8.98 ms) | 4.01e+04 (8.98 ms) | 1.64e+05 (2.19 ms) | 5.81e+03 (62 ms) | 1.33e+05 (2.72 ms) |
| omat0 | srtio3 | 60 | 4 | efs | 4.3e+03 (55.8 ms) | 3.32e+03 (72.2 ms) | 1.64e+04 (14.6 ms) | 1.65e+04 (14.6 ms) | 1.43e+05 (1.68 ms) | 3.86e+03 (62.3 ms) | 1.07e+05 (2.23 ms) |
| omat0 | srtio3 | 180 | 4 | efs | 8.62e+03 (83.6 ms) | 9.96e+03 (72.3 ms) | 4.04e+04 (17.8 ms) | 4.28e+04 (16.8 ms) | 2.23e+05 (3.24 ms) | 8.31e+03 (86.6 ms) | 1.87e+05 (3.86 ms) |
| omat0 | srtio3 | 60 | 8 | efs | 7.72e+03 (62.2 ms) | 7.65e+03 (62.8 ms) | 1.65e+04 (29.1 ms) | 1.69e+04 (28.4 ms) | 1.97e+05 (2.43 ms) | 7.7e+03 (62.3 ms) | 1.6e+05 (3.01 ms) |
| omat0 | srtio3 | 180 | 8 | efs | 9.18e+03 (157 ms) | 2.31e+04 (62.2 ms) | 4.28e+04 (33.6 ms) | 4.3e+04 (33.5 ms) | 2.78e+05 (5.18 ms) | 9.02e+03 (160 ms) | 2.62e+05 (5.49 ms) |
| omat0 | srtio3 | 60 | 16 | efs | 9.05e+03 (106 ms) | 1.32e+04 (72.6 ms) | 1.69e+04 (56.8 ms) | 1.7e+04 (56.6 ms) | 2.59e+05 (3.71 ms) | 8.87e+03 (108 ms) | 2.2e+05 (4.37 ms) |
| omat0 | srtio3 | 180 | 16 | efs | 9.48e+03 (304 ms) | 3.93e+04 (73.2 ms) | 4.3e+04 (67 ms) | 4.28e+04 (67.3 ms) | 3.55e+05 (8.11 ms) | 9.38e+03 (307 ms) | 3.17e+05 (9.08 ms) |
| omat0 | srtio3 | 60 | 32 | efs | 9.43e+03 (204 ms) | 2.65e+04 (72.5 ms) | 1.69e+04 (114 ms) | 1.69e+04 (114 ms) | 3.37e+05 (5.7 ms) | 9.33e+03 (206 ms) | 2.8e+05 (6.85 ms) |
| omat0 | srtio3 | 180 | 32 | efs | 9.6e+03 (600 ms) | 7.02e+04 (82 ms) | 4.28e+04 (134 ms) | 4.33e+04 (133 ms) | 3.9e+05 (14.8 ms) | 9.54e+03 (604 ms) | 3.52e+05 (16.4 ms) |
| omat0 | srtio3 | 60 | 64 | efs | 9.63e+03 (399 ms) | 5.28e+04 (72.7 ms) | 1.54e+04 (249 ms) | 1.71e+04 (225 ms) | 3.79e+05 (10.1 ms) | 9.56e+03 (402 ms) | 3.4e+05 (11.3 ms) |
| omat0 | srtio3 | 180 | 64 | efs | oom: RuntimeError: The following operation failed in th | 8.5e+04 (136 ms) | 4.31e+04 (267 ms) | 4.31e+04 (267 ms) | 4.11e+05 (28 ms) | oom: RuntimeError: The following operation failed in th | 3.73e+05 (30.9 ms) |
| omat0 | srtio3 | 60 | 128 | efs | 9.7e+03 (792 ms) | 8.47e+04 (90.7 ms) |  |  | 4.08e+05 (18.8 ms) | 9.65e+03 (796 ms) | 3.7e+05 (20.8 ms) |
| omat0 | srtio3 | 180 | 128 | efs | oom: RuntimeError: The following operation failed in th | 8.81e+04 (262 ms) |  |  | 4.21e+05 (54.7 ms) |  | 3.85e+05 (59.8 ms) |
| omat0 | srtio3 | 60 | 256 | efs | oom: RuntimeError: The following operation failed in th | 8.84e+04 (174 ms) |  |  | 4.26e+05 (36.1 ms) | oom: RuntimeError: The following operation failed in th | 3.87e+05 (39.7 ms) |
| omat0 | srtio3 | 180 | 256 | efs |  | 8.92e+04 (516 ms) |  |  | 4.24e+05 (109 ms) |  | 3.9e+05 (118 ms) |
| omat0 | srtio3 | 60 | 512 | efs |  | 8.96e+04 (343 ms) |  |  | 4.32e+05 (71 ms) |  | 3.98e+05 (77.3 ms) |
| omat0 | srtio3 | 180 | 512 | efs |  | oom: OutOfMemoryError: CUDA out of memory. Tried to all |  |  | 4.25e+05 (217 ms) |  | 3.9e+05 (236 ms) |
| omat0 | srtio3 | 60 | 1024 | efs |  |  |  |  | 4.37e+05 (141 ms) |  | 4.01e+05 (153 ms) |
| omat0 | srtio3 | 180 | 1024 | efs |  |  |  |  | 4.25e+05 (434 ms) |  | 3.9e+05 (473 ms) |

### D1 MD throughput: atom-steps/s (ms/step, ns/day at dt, rebuild fraction)

| ensemble | atoms | prec | ase-tm | tm | ts-mt | ts-tm |
|---|---|---|---|---|---|---|
| npt_bussi | 1080 | fp32 | 8.98e+04 (12 ms, 14.4 ns/d) | 2.19e+05 (4.93 ms, 35 ns/d, rb 0.106) | 7.43e+03 (145 ms, 1.19 ns/d) | 1.27e+05 (8.53 ms, 20.3 ns/d) |
| npt_bussi | 8640 | fp32 | 1.29e+05 (67 ms, 2.58 ns/d) | 3.56e+05 (24.3 ms, 7.12 ns/d, rb 0.122) | 7.59e+03 (1.14e+03 ms, 0.152 ns/d) | 2.98e+05 (29 ms, 5.96 ns/d) |
| npt_bussi | 98415 | fp32 | 1.21e+05 (815 ms, 0.212 ns/d) | 3.81e+05 (258 ms, 0.669 ns/d, rb 0.125) | oom: RuntimeError: The following operation fa | 3.58e+05 (275 ms, 0.629 ns/d) |
| nve | 1080 | fp32 | 1.68e+05 (6.43 ms, 26.9 ns/d) | 2.32e+05 (4.66 ms, 37.1 ns/d, rb 0.083) | 8.84e+03 (122 ms, 1.41 ns/d) | 1.87e+05 (5.76 ms, 30 ns/d) |
| nve | 8640 | fp32 | 2.48e+05 (34.9 ms, 4.95 ns/d) | 3.61e+05 (23.9 ms, 7.22 ns/d, rb 0.100) | 9.6e+03 (900 ms, 0.192 ns/d) | 3.28e+05 (26.4 ms, 6.56 ns/d) |
| nve | 98415 | fp32 | 2.41e+05 (408 ms, 0.424 ns/d) | 3.85e+05 (256 ms, 0.676 ns/d, rb 0.125) | oom: RuntimeError: The following operation fa | 3.64e+05 (270 ms, 0.64 ns/d) |
| nvt_bussi | 1080 | fp32 | 1.67e+05 (6.46 ms, 26.8 ns/d) | 2.24e+05 (4.82 ms, 35.8 ns/d, rb 0.108) | 8.93e+03 (121 ms, 1.43 ns/d) | 1.59e+05 (6.79 ms, 25.4 ns/d) |
| nvt_bussi | 8640 | fp32 | 2.43e+05 (35.5 ms, 4.86 ns/d) | 3.56e+05 (24.3 ms, 7.12 ns/d, rb 0.122) | 9.59e+03 (901 ms, 0.192 ns/d) | 3.15e+05 (27.5 ms, 6.29 ns/d) |
| nvt_bussi | 98415 | fp32 | 2.29e+05 (430 ms, 0.402 ns/d) | 3.82e+05 (258 ms, 0.67 ns/d, rb 0.125) | oom: RuntimeError: The following operation fa | 3.6e+05 (273 ms, 0.633 ns/d) |
| nvt_langevin | 1080 | fp32 | 1.61e+05 (6.71 ms, 25.8 ns/d) | 2.29e+05 (4.71 ms, 36.7 ns/d, rb 0.106) | 8.72e+03 (124 ms, 1.4 ns/d) | 1.74e+05 (6.21 ms, 27.8 ns/d) |
| nvt_langevin | 8640 | fp32 | 2.36e+05 (36.6 ms, 4.72 ns/d) | 3.56e+05 (24.2 ms, 7.13 ns/d, rb 0.122) | 9.6e+03 (900 ms, 0.192 ns/d) | 3.22e+05 (26.8 ms, 6.45 ns/d) |
| nvt_langevin | 98415 | fp32 | 2.21e+05 (444 ms, 0.389 ns/d) | 3.82e+05 (257 ms, 0.671 ns/d, rb 0.139) | oom: RuntimeError: The following operation fa | 3.62e+05 (272 ms, 0.635 ns/d) |

### D2 MD step breakdown (ms per step; model / neighbour / integrator+other)

| ensemble | atoms | package | total | model | neighbour | integrator+other | note |
|---|---|---|---|---|---|---|---|
| npt_bussi | 1080 | tm | 4.94 | 3.96 | 0.339 | 0.642 |  |
| npt_bussi | 1080 | ts-tm | 8.45 | 4.57 | 0.828 | 3.89 | forward includes the cached-list skin test; rebuild rate not |
| npt_bussi | 8640 | tm | 24.3 | 22.6 | 0.698 | 1.06 |  |
| npt_bussi | 8640 | ts-tm | 29.6 | 24.9 | 1.29 | 4.72 | forward includes the cached-list skin test; rebuild rate not |
| nve | 135 | tm | 1.84 | 1.4 | 0.0807 | 0.359 |  |
| nve | 135 | ts-mt | 61.5 | 53.6 | 2.37 | 5.53 |  |
| nve | 135 | ts-tm | 2.89 | 1.87 | 0.825 | 1.02 | forward includes the cached-list skin test; rebuild rate not |
| nve | 1080 | tm | 4.69 | 3.92 | 0.274 | 0.5 |  |
| nve | 1080 | ts-mt | 123 | 119 | 2.42 | 1.76 |  |
| nve | 1080 | ts-tm | 5.78 | 4.5 | 0.826 | 1.28 | forward includes the cached-list skin test; rebuild rate not |
| nve | 8640 | tm | 23.9 | 22.5 | 0.252 | 1.21 |  |
| nve | 8640 | ts-mt | 901 | 895 | 4.37 | 1.81 |  |
| nve | 8640 | ts-tm | 26.1 | 24.7 | 1.27 | 1.4 | forward includes the cached-list skin test; rebuild rate not |
| nve | 98415 | tm | 257 | 246 | 1.2 | 8.97 |  |
| nve | 98415 | ts-mt | oom: RuntimeError: The following operation failed in th | | | | |
| nve | 98415 | ts-tm | 270 | 267 | 6.69 | 2.51 | forward includes the cached-list skin test; rebuild rate not |
| nvt_langevin | 135 | tm | 2.03 | 1.4 | 0.104 | 0.529 |  |
| nvt_langevin | 135 | ts-mt | 62.5 | 58.2 | 2.39 | 1.88 |  |
| nvt_langevin | 135 | ts-tm | 3.26 | 1.91 | 0.822 | 1.35 | forward includes the cached-list skin test; rebuild rate not |
| nvt_langevin | 1080 | tm | 4.72 | 3.91 | 0.328 | 0.479 |  |
| nvt_langevin | 1080 | ts-mt | 122 | 118 | 2.38 | 1.62 |  |
| nvt_langevin | 1080 | ts-tm | 6.13 | 4.54 | 0.823 | 1.59 | forward includes the cached-list skin test; rebuild rate not |
| nvt_langevin | 8640 | tm | 24.2 | 22.5 | 0.308 | 1.45 |  |
| nvt_langevin | 8640 | ts-mt | 982 | 895 | 4.38 | 83 |  |
| nvt_langevin | 8640 | ts-tm | 26.6 | 24.8 | 1.27 | 1.81 | forward includes the cached-list skin test; rebuild rate not |
| nvt_langevin | 98415 | tm | 258 | 246 | 1.32 | 10.1 |  |
| nvt_langevin | 98415 | ts-mt | oom: RuntimeError: The following operation failed in th | | | | |
| nvt_langevin | 98415 | ts-tm | 272 | 270 | 6.7 | 1.45 | forward includes the cached-list skin test; rebuild rate not |

### D3 relaxation (fp32, fmax per row; wall, calls per structure, structures/s, independent tm-fp64 convergence, energy differences to tm)

| n | fmax | optimizer | cell | policy | ase-tm | tm | ts-mt | ts-tm |
|---|---|---|---|---|---|---|---|---|
| 100 | 0.05 | bfgs | cell | default | 82.7 s, 93.1 calls/struct, 1.21 str/s, conv 84%, dE 2.2e-03/5 other, util 9% | 2.91 s, 95.8 calls/struct, 34.4 str/s, conv 100%, util 44% | 165 s, 461.6 calls/struct, 0.606 str/s, conv 6%, dE 1.9e-01/94 other, util 72% | 52.5 s, 461.6 calls/struct, 1.91 str/s, conv 6%, dE 1.9e-01/94 other, util 87% |
| 100 | 0.05 | bfgs | fixed | default | 19.3 s, 88.6 calls/struct, 5.19 str/s, conv 100%, dE 5.3e-03/6 other, util 33% | 1.57 s, 90.0 calls/struct, 63.9 str/s, conv 100%, util 57% | 43.8 s, 94.8 calls/struct, 2.28 str/s, conv 100%, dE 7.1e-03/12 other, util 71% | 11.2 s, 97.1 calls/struct, 8.96 str/s, conv 100%, dE 5.6e-03/8 other, util 83% |
| 100 | 0.05 | fire | cell | default | 83.9 s, 99.3 calls/struct, 1.19 str/s, conv 89%, dE 3.7e-05/0 other, util 10% | 3.04 s, 99.3 calls/struct, 32.9 str/s, conv 100%, util 50% | 34.3 s, 100.0 calls/struct, 2.92 str/s, conv 100%, dE 1.0e-03/6 other, util 53% | 5.78 s, 100.0 calls/struct, 17.3 str/s, conv 100%, dE 1.0e-03/6 other, util 38% |
| 100 | 0.05 | fire | fixed | default | 14.1 s, 83.0 calls/struct, 7.1 str/s, conv 100%, dE 6.0e-09/0 other, util 42% | 1.3 s, 83.0 calls/struct, 76.7 str/s, conv 100%, util 54% | 29.8 s, 93.8 calls/struct, 3.36 str/s, conv 99%, dE 1.6e-03/8 other, util 51% | 2.26 s, 88.4 calls/struct, 44.3 str/s, conv 100%, dE 1.4e-03/6 other, util 56% |
| 100 | 0.05 | fire2 | cell | default | 103 s, 111.6 calls/struct, 0.972 str/s, conv 91%, dE 4.9e-03/15 other, util 9% | 3.01 s, 90.6 calls/struct, 33.2 str/s, conv 100%, util 50% | unsupported: torch-sim 0.6.2 has no fire2 optimiser ( | unsupported: torch-sim 0.6.2 has no fire2 optimiser ( |
| 100 | 0.05 | fire2 | fixed | default | 15.9 s, 88.9 calls/struct, 6.27 str/s, conv 99%, dE 5.5e-02/7 other, util 39% | 1.58 s, 88.3 calls/struct, 63.3 str/s, conv 100%, util 51% | unsupported: torch-sim 0.6.2 has no fire2 optimiser ( | unsupported: torch-sim 0.6.2 has no fire2 optimiser ( |
| 100 | 0.05 | lbfgs | cell | default | 104 s, 116.9 calls/struct, 0.964 str/s, conv 80%, dE 7.1e-02/29 other, util 9% | 2.44 s, 46.1 calls/struct, 41 str/s, conv 100%, util 39% | 39.7 s, 62.0 calls/struct, 2.52 str/s, conv 100%, dE 6.5e-02/30 other, util 38% | 10.8 s, 59.5 calls/struct, 9.23 str/s, conv 99%, dE 7.7e-02/29 other, util 34% |
| 100 | 0.05 | lbfgs | fixed | default | 21.2 s, 103.4 calls/struct, 4.72 str/s, conv 98%, dE 2.9e-02/28 other, util 36% | 2.12 s, 45.4 calls/struct, 47.2 str/s, conv 100%, util 46% | 17.2 s, 50.0 calls/struct, 5.82 str/s, conv 100%, dE 1.5e-02/30 other, util 39% | 5.29 s, 48.8 calls/struct, 18.9 str/s, conv 100%, dE 1.3e-02/30 other, util 37% |
| 1000 | 0.01 | lbfgs | cell | default |  | 10.6 s, 88.3 calls/struct, 94 str/s, conv 98%, util 68% | failed: NeighborOverflowError: The number of nei | 142 s, 107.5 calls/struct, 7.05 str/s, conv 98%, dE 1.5e+01/366 other, util 10% |
| 1000 | 0.05 | bfgs | cell | default |  | 10.8 s, 116.4 calls/struct, 92.9 str/s, conv 98%, util 70% | 1.61e+03 s, 484.9 calls/struct, 0.623 str/s, conv 3%, dE 8.8e-01/975 other, util 79% | 606 s, 485.1 calls/struct, 1.65 str/s, conv 3%, dE 9.3e-01/975 other, util 77% |
| 1000 | 0.05 | bfgs | fixed | default |  | 7.12 s, 101.5 calls/struct, 140 str/s, conv 100%, util 74% | 288 s, 105.4 calls/struct, 3.47 str/s, conv 99%, dE 2.0e-01/164 other, util 90% | 218 s, 107.1 calls/struct, 4.58 str/s, conv 99%, dE 1.2e-01/161 other, util 42% |
| 1000 | 0.05 | fire | cell | default |  | 10.7 s, 116.7 calls/struct, 93.6 str/s, conv 98%, util 73% | failed: NeighborOverflowError: The number of nei | 153 s, 121.5 calls/struct, 6.55 str/s, conv 99%, dE 4.2e-01/103 other, util 6% |
| 1000 | 0.05 | fire | fixed | default |  | 7.22 s, 103.5 calls/struct, 139 str/s, conv 99%, util 76% | 193 s, 113.2 calls/struct, 5.19 str/s, conv 99%, dE 9.3e-03/167 other, util 92% | 128 s, 109.1 calls/struct, 7.79 str/s, conv 99%, dE 3.6e-03/104 other, util 5% |
| 1000 | 0.05 | fire2 | cell | default |  | 10.5 s, 112.6 calls/struct, 95.5 str/s, conv 97%, util 76% | unsupported: torch-sim 0.6.2 has no fire2 optimiser ( | unsupported: torch-sim 0.6.2 has no fire2 optimiser ( |
| 1000 | 0.05 | fire2 | fixed | default |  | 6.93 s, 97.5 calls/struct, 144 str/s, conv 98%, util 76% | unsupported: torch-sim 0.6.2 has no fire2 optimiser ( | unsupported: torch-sim 0.6.2 has no fire2 optimiser ( |
| 1000 | 0.05 | lbfgs | cell | default |  | 8.77 s, 57.4 calls/struct, 114 str/s, conv 98%, util 65% | failed: NeighborOverflowError: The number of nei | 143 s, 73.8 calls/struct, 6.98 str/s, conv 99%, dE 5.0e+00/415 other, util 9% |
| 1000 | 0.05 | lbfgs | fixed | default |  | 5.76 s, 50.5 calls/struct, 174 str/s, conv 100%, util 68% | 117 s, 58.6 calls/struct, 8.56 str/s, conv 100%, dE 2.2e-01/381 other, util 79% | 143 s, 59.5 calls/struct, 6.98 str/s, conv 100%, dE 1.0e+00/378 other, util 4% |

### D4 relaxation (fp32, fmax per row; wall, calls per structure, structures/s, independent tm-fp64 convergence, energy differences to tm)

| n | fmax | optimizer | cell | policy | tm | ts-mt | ts-tm |
|---|---|---|---|---|---|---|---|
| 500 | 0.05 | lbfgs | cell | auto | 8.54 s, 86.2 calls/struct, 58.6 str/s, conv 99%, util 70% |  |  |
| 500 | 0.05 | lbfgs | cell | default |  | 162 s, 116.3 calls/struct, 3.09 str/s, conv 99%, dE 7.1e-01/215 other, util 89% | 134 s, 114.1 calls/struct, 3.74 str/s, conv 98%, dE 7.1e-01/211 other, util 6% |
| 500 | 0.05 | lbfgs | cell | eager | 8.56 s, 86.3 calls/struct, 58.4 str/s, conv 99%, dE 4.7e-02/15 other, util 70% |  |  |
| 500 | 0.05 | lbfgs | cell | refill0.5 | 10.6 s, 87.2 calls/struct, 47.2 str/s, conv 99%, dE 6.9e-02/17 other, util 68% |  |  |
| 500 | 0.05 | lbfgs | cell | serial | 280 s, 86.9 calls/struct, 1.79 str/s, conv 99%, dE 1.2e-01/26 other, util 38% | 2.64e+03 s, 113.5 calls/struct, 0.189 str/s, conv 99%, dE 7.3e-01/219 other, util 23% | 870 s, 114.2 calls/struct, 0.575 str/s, conv 98%, dE 7.0e+00/212 other, util 28% |
| 500 | 0.05 | lbfgs | cell | static32 | 40.2 s, 87.5 calls/struct, 12.4 str/s, conv 99%, dE 7.5e-02/21 other, util 49% | failed: NeighborOverflowError: The number of nei | 240 s, 114.3 calls/struct, 2.09 str/s, conv 98%, dE 7.0e-01/218 other, util 20% |
| 500 | 0.05 | lbfgs | cell | static8 | failed: timeout after 3600s |  |  |

### D5 interface overhead, fp32, efs: us per call (atom-steps/s)

| atoms | ase-tm/ase | mt/ase | mt/graph | tm/e2e | tm/graph | ts-mt/torchsim | ts-tm/torchsim |
|---|---|---|---|---|---|---|---|
| 5 | 1816 (2.75e+03) | 56997 (87.7) | 52784 (94.7) | 1692 (2.96e+03) | 1030 (4.86e+03) | 62196 (80.4) | 1531 (3.27e+03) |
| 40 | 2113 (1.89e+04) | 62748 (637) | 54162 (739) | 2271 (1.76e+04) | 1271 (3.15e+04) | 62181 (643) | 1792 (2.23e+04) |
| 135 | 2495 (5.41e+04) | 68425 (1.97e+03) | 55120 (2.45e+03) | 3429 (3.94e+04) | 1502 (8.99e+04) | 62237 (2.17e+03) | 2064 (6.54e+04) |
| 320 | 3058 (1.05e+05) | 69225 (4.62e+03) | 59050 (5.42e+03) | 4061 (7.88e+04) | 2071 (1.55e+05) | 61662 (5.19e+03) | 2640 (1.21e+05) |
| 1080 | 5526 (1.95e+05) | 185546 (5.82e+03) | 138251 (7.81e+03) | 6902 (1.56e+05) | 4175 (2.59e+05) | 142017 (7.6e+03) | 4844 (2.23e+05) |
| 2560 | 11116 (2.3e+05) | 372358 (6.88e+03) | 320294 (7.99e+03) | 13816 (1.85e+05) | 7407 (3.46e+05) | 324241 (7.9e+03) | 8498 (3.01e+05) |
| 5000 |  | 753324 (6.64e+03) | 646163 (7.74e+03) |  |  | 647795 (7.72e+03) |  |
| 8640 | 32992 (2.62e+05) |  |  | 26794 (3.22e+05) | 21904 (3.94e+05) |  | 24141 (3.58e+05) |
| 20480 | 80063 (2.56e+05) |  |  | 56725 (3.61e+05) | 49843 (4.11e+05) |  | 54661 (3.75e+05) |
| 69120 | 270389 (2.56e+05) |  |  | 182410 (3.79e+05) | 167311 (4.13e+05) |  | 182648 (3.78e+05) |
| 163840 | 658368 (2.49e+05) |  |  | 428999 (3.82e+05) | 398567 (4.11e+05) |  | 434921 (3.77e+05) |

Overhead over tm graph (us per call): 
| atoms | ase-tm/ase | mt/ase | mt/graph | tm/e2e | tm/graph | ts-mt/torchsim | ts-tm/torchsim |
|---|---|---|---|---|---|---|---|
| 5 | 786 | 55967 | 51755 | 662 | 0 | 61167 | 501 |
| 40 | 841 | 61476 | 52891 | 1000 | 0 | 60910 | 521 |
| 135 | 993 | 66923 | 53618 | 1927 | 0 | 60735 | 562 |
| 320 | 987 | 67155 | 56980 | 1991 | 0 | 59592 | 569 |
| 1080 | 1351 | 181370 | 134076 | 2727 | 0 | 137842 | 668 |
| 2560 | 3709 | 364951 | 312887 | 6408 | 0 | 316834 | 1091 |
| 8640 | 11089 |  |  | 4891 | 0 |  | 2237 |
| 20480 | 30220 |  |  | 6883 | 0 |  | 4818 |
| 69120 | 103078 |  |  | 15099 | 0 |  | 15336 |
| 163840 | 259802 |  |  | 30433 | 0 |  | 36355 |

### U2 dispersion, fp32, efs: ms per call (overhead over MACE alone)

| atoms | scope | tm | tm-d3 | tm-d3-atm | tm-d4 | tm-d4-atm |
|---|---|---|---|---|---|---|
| 40 | ase | 2.11 | 2.37 | 7.37 | 2.92 | 8.33 |
| 40 | e2e | 2.28 | 2.6 | 7.8 | 3.15 | 8.52 |
| 320 | ase | 3.26 | 3.71 | 37.6 | 5.84 | 42.5 |
| 320 | e2e | 4.09 | 4.64 | 38.6 | 6.79 | 43.4 |
| 2560 | ase | 11 | 12.5 | 304 | 31.6 | 347 |
| 2560 | e2e | 12.8 | 14.9 | 306 | 33.8 | 350 |
| 20480 | ase | 79.6 | 91.6 | 2.33e+03 | 1.1e+03 | 3.53e+03 |
| 20480 | e2e | 56.7 | 69.2 | 2.3e+03 | 1.08e+03 | 3.5e+03 |

Overhead of the dispersion term, % of the MACE-only call

| atoms | scope | tm-d3 | tm-d3-atm | tm-d4 | tm-d4-atm |
|---|---|---|---|---|---|
| 40 | ase | 12% | 249% | 38% | 294% |
| 40 | e2e | 14% | 242% | 38% | 273% |
| 320 | ase | 14% | 1052% | 79% | 1204% |
| 320 | e2e | 13% | 843% | 66% | 962% |
| 2560 | ase | 14% | 2675% | 189% | 3070% |
| 2560 | e2e | 17% | 2293% | 164% | 2631% |
| 20480 | ase | 15% | 2820% | 1287% | 4333% |
| 20480 | e2e | 22% | 3963% | 1807% | 6085% |

### F1 accuracy against speed (errors against mace-torch fp64 on the same structure; ms per call)

| atoms | package | prec | variant | ms/call | atom-steps/s | E err (eV/atom) | max F err (eV/A) | max S err | status |
|---|---|---|---|---|---|---|---|---|---|
| 135 | mt | bf16 | {"dtype": "bf16"} | 0 | 0 |  |  |  | unsupported mace-torch 0.3.17 / cuEquivariance 0.11. |
| 135 | mt | fp32 | {"tf32": true} | 56.1 | 2.41e+03 | 2.67e-04 | 5.26e-03 | 6.24e-05 | ok  |
| 135 | mt | fp32 | {} | 55.3 | 2.44e+03 | 6.01e-07 | 2.77e-05 | 5.60e-08 | ok  |
| 135 | mt | fp64 | {} | 53.9 | 2.5e+03 | 1.68e-15 | 6.44e-15 | 7.98e-17 | ok  |
| 135 | mt-cueq | bf16 | {"dtype": "bf16"} | 0 | 0 |  |  |  | unsupported mace-torch 0.3.17 / cuEquivariance 0.11. |
| 135 | mt-cueq | fp32 | {"tf32": true} | 72.1 | 1.87e+03 | 1.40e-04 | 4.80e-02 | 1.09e-03 | ok  |
| 135 | mt-cueq | fp32 | {} | 72 | 1.88e+03 | 6.01e-07 | 2.76e-05 | 5.43e-08 | ok  |
| 135 | mt-cueq | fp64 | {} | 71.8 | 1.88e+03 | 6.74e-15 | 9.21e-15 | 1.98e-16 | ok  |
| 135 | sx-cap | fp32 | {} | 4.21 | 3.21e+04 | 1.14e-07 | 3.97e-05 | 2.39e-07 | ok  |
| 135 | sx-cap | fp64 | {} | 5.78 | 2.34e+04 | 1.32e-07 | 4.16e-05 | 2.01e-07 | ok  |
| 135 | sx-thr | fp32 | {} | 4.19 | 3.22e+04 | 1.14e-07 | 3.97e-05 | 2.39e-07 | ok  |
| 135 | sx-thr | fp64 | {} | 5.78 | 2.34e+04 | 1.32e-07 | 4.16e-05 | 2.01e-07 | ok  |
| 135 | tm | fp32 | {"radial": "exact"} | 2.61 | 5.17e+04 | 1.52e-07 | 7.15e-06 | 9.39e-08 | ok  |
| 135 | tm | fp32 | {"spline_tol": 1e-07} | 1.5 | 9e+04 | 7.51e-08 | 2.76e-06 | 2.19e-08 | ok  |
| 135 | tm | fp64 | {"radial": "exact"} | 3.33 | 4.05e+04 | 6.18e-12 | 6.89e-11 | 4.15e-12 | ok  |
| 135 | tm | fp64 | {"spline_tol": 1e-07} | 1.84 | 7.32e+04 | 6.24e-10 | 7.05e-07 | 8.03e-10 | ok  |
| 1080 | mt | bf16 | {"dtype": "bf16"} | 0 | 0 |  |  |  | unsupported mace-torch 0.3.17 / cuEquivariance 0.11. |
| 1080 | mt | fp32 | {"tf32": true} | 116 | 9.29e+03 | 1.13e-05 | 6.88e-03 | 5.27e-05 | ok  |
| 1080 | mt | fp32 | {} | 138 | 7.82e+03 | 1.13e-05 | 4.11e-05 | 1.25e-07 | ok  |
| 1080 | mt | fp64 | {} | 184 | 5.87e+03 | 0.00e+00 | 8.83e-15 | 5.55e-17 | ok  |
| 1080 | mt-cueq | bf16 | {"dtype": "bf16"} | 0 | 0 |  |  |  | unsupported mace-torch 0.3.17 / cuEquivariance 0.11. |
| 1080 | mt-cueq | fp32 | {"tf32": true} | 69.5 | 1.55e+04 | 1.22e-05 | 6.25e-03 | 7.00e-05 | ok  |
| 1080 | mt-cueq | fp32 | {} | 71.8 | 1.5e+04 | 1.13e-05 | 4.08e-05 | 8.63e-08 | ok  |
| 1080 | mt-cueq | fp64 | {} | 71.8 | 1.5e+04 | 8.42e-15 | 1.48e-14 | 3.43e-16 | ok  |
| 1080 | sx-cap | fp32 | {} | 8.76 | 1.23e+05 | 4.56e-07 | 4.65e-05 | 6.36e-08 | ok  |
| 1080 | sx-cap | fp64 | {} | 14 | 7.72e+04 | 1.33e-07 | 4.52e-05 | 4.96e-08 | ok  |
| 1080 | sx-thr | fp32 | {} | 8.24 | 1.31e+05 | 4.56e-07 | 4.65e-05 | 6.36e-08 | ok  |
| 1080 | sx-thr | fp64 | {} | 14 | 7.73e+04 | 1.33e-07 | 4.52e-05 | 4.96e-08 | ok  |
| 1080 | tm | fp32 | {"graph": 0} | 4.16 | 2.6e+05 | 9.87e-08 | 3.49e-06 | 1.77e-08 | ok  |
| 1080 | tm | fp32 | {"graph": 1} | 4.01 | 2.69e+05 | 9.87e-08 | 3.49e-06 | 1.77e-08 | ok  |
| 1080 | tm | fp32 | {"radial": "exact"} | 10.6 | 1.02e+05 | 1.17e-07 | 9.74e-06 | 9.99e-08 | ok  |
| 1080 | tm | fp32 | {"spline_tol": 0.0001} | 3.73 | 2.9e+05 | 1.96e-06 | 3.46e-04 | 4.70e-07 | ok  |
| 1080 | tm | fp32 | {"spline_tol": 1e-05} | 3.99 | 2.71e+05 | 4.44e-08 | 4.41e-05 | 7.20e-08 | ok  |
| 1080 | tm | fp32 | {"spline_tol": 1e-06} | 3.86 | 2.8e+05 | 8.44e-08 | 7.23e-06 | 1.46e-08 | ok  |
| 1080 | tm | fp32 | {"spline_tol": 1e-07} | 3.82 | 2.83e+05 | 9.87e-08 | 3.49e-06 | 1.77e-08 | ok  |
| 1080 | tm | fp32 | {"spline_tol": 1e-08} | 4.21 | 2.56e+05 | 1.08e-07 | 3.60e-06 | 1.72e-08 | ok  |
| 1080 | tm | fp32 | {"spline_tol": 1e-09} | 4.3 | 2.51e+05 | 1.02e-07 | 3.25e-06 | 2.37e-08 | ok  |
| 1080 | tm | fp32 | {"spline_tol": 1e-10} | 4.45 | 2.43e+05 | 1.28e-07 | 3.39e-06 | 2.19e-08 | ok  |
| 1080 | tm | fp32 | {"tile": 256} | 8.12 | 1.33e+05 | 8.33e-08 | 3.47e-06 | 1.78e-08 | ok  |
| 1080 | tm | fp64 | {"graph": 0} | 7.14 | 1.51e+05 | 6.34e-10 | 7.85e-07 | 1.63e-09 | ok  |
| 1080 | tm | fp64 | {"graph": 1} | 6.97 | 1.55e+05 | 6.34e-10 | 7.85e-07 | 1.63e-09 | ok  |
| 1080 | tm | fp64 | {"radial": "exact"} | 17.4 | 6.21e+04 | 6.20e-12 | 1.24e-10 | 4.15e-12 | ok  |
| 1080 | tm | fp64 | {"spline_tol": 0.0001} | 6.73 | 1.6e+05 | 2.05e-06 | 3.46e-04 | 4.48e-07 | ok  |
| 1080 | tm | fp64 | {"spline_tol": 1e-05} | 6.83 | 1.58e+05 | 1.40e-07 | 4.53e-05 | 9.15e-08 | ok  |
| 1080 | tm | fp64 | {"spline_tol": 1e-06} | 7.02 | 1.54e+05 | 7.00e-09 | 5.54e-06 | 2.76e-09 | ok  |
| 1080 | tm | fp64 | {"spline_tol": 1e-07} | 7.15 | 1.51e+05 | 6.34e-10 | 7.85e-07 | 1.63e-09 | ok  |
| 1080 | tm | fp64 | {"spline_tol": 1e-08} | 6.69 | 1.61e+05 | 2.37e-11 | 8.42e-08 | 3.78e-11 | ok  |
| 1080 | tm | fp64 | {"spline_tol": 1e-09} | 6.92 | 1.56e+05 | 5.40e-12 | 8.72e-09 | 7.47e-12 | ok  |
| 1080 | tm | fp64 | {"spline_tol": 1e-10} | 17.4 | 6.22e+04 | 6.20e-12 | 1.24e-10 | 4.15e-12 | ok  |
| 1080 | tm | fp64 | {"tile": 256} | 10.2 | 1.06e+05 | 6.34e-10 | 7.85e-07 | 1.63e-09 | ok  |
