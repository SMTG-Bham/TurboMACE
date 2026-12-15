# CUDA qualification on Baskerville B200, 15 December 2026

Each comparison used one NVIDIA B200 on a shared node with build `95a64018` as the common reference.
These are within-engine comparisons with `controlled=false`. They do not establish an idle-node regression
gate or a speedup over main. Resident calls return energy, forces and strain derivative. Model loading and
initial graph upload precede warm timings. Existing fp32 spline rounding warnings remained visible.

## First-interaction projection (#776)

Job 1011414 compared automatic fp32 projection with `TM_CONV_BASIS=0 TM_LIN_COMPOSE_DIV=0`.
Times average two process medians in opposite orders, each with 30 warm-ups and 40 timed
frames using `device_graph(repeated=False)`, a 0.012 Å skin, uniform ±0.002 Å coordinate noise
(seed 4) and site energies enabled. MD used 60 NVE steps after 10 warm-up steps at 300 K, 0.5 fs, seed 44.

| Model and atoms | Disabled → automatic (µs) | Time saved | MD steps/s | Warm calls to recover setup |
|---|---:|---:|---:|---:|
| MPA-0 Si 512 | 470.8 → 409.2 | 13.1% | 2,129 → 2,511 | 3,614 |
| MPA-0 Si 4,096 | 1,859 → 1,447 | 22.2% | 541 → 696 | 532 |
| MPA-0 BaTiO₃ 20,480 | 11,331 → 8,793 | 22.4% | 83 → 108 | 106 |
| OMAT FCC 2,048, eight species | 1,608 → 1,552 | 3.5% | 626 → 642 | 11,426 |

The crossover divides additional first-call latency by warm-call savings. On BaTiO₃ the first call rose
from 129 to 397 ms and tracked engine buffer peak from 1,782 to 1,887 MiB. This excludes external
allocations. Over eight real cases, automatic selection saved 8.9–14.5% against the unfolded basis
(`TM_CONV_BASIS_FOLD=0 TM_LIN_COMPOSE_DIV=0`). Across three frames per case, maximum errors against
exact-radial fp64 were 1.77e-7 eV/atom, 4.74e-6 eV/Å and 1.47e-8 eV/Å³.

Job 1011415 varied the first radial hidden width from 16 to 96. Both paths reached about 1.6e-3 eV/Å
force error on synthetic width-96 BaTiO₃, where fitting fell back. Scaling both added weight matrices
by 0.1 in job 1011419 brought automatic errors below 4.5e-6 eV/Å across widths 64–96. These modified
potentials test sensitivity only.

## Fixed-cell relaxation (#785)

Job 1011413 compared `TM_RELAX_LOCAL=0` and `1` with two experimental variants on MP-0 and MPA-0
fp64. Cubic diamond Si (5.43 Å) had 10 or 16 repeats per axis, a central vacancy or free surface,
0.01 Å rattle (seed 8) and mobile radii of 4 or 12 Å. LBFGS and LBFGSLineSearch targeted 0.01 eV/Å.
Median wall time covers six complete relaxations after one warm-up, reversing order in three rounds.

Local evaluation was fastest in all 12 cases, **1.13–2.69×** faster than full evaluation. For MP-0
with 32,767 atoms, 16 mobile, 0.5 Å skin and LBFGS, time fell from 157.16 to 58.51 ms
(3.92 million atom-steps/s). Caching outer features through the halo interface and pruning reverse
edges took 61.22 ms, rising to 62.88 ms with receiver tiling. Median penalties across cases were
7.33% and 9.96%. Halo setup and lost graph replay limit this prototype. All 288 timed runs matched
step and rebuild counts within each case. Maximum deviations from full evaluation were 2.91e-11 eV,
6.83e-12 Å and 7.74e-11 eV/Å in projected force. Fixed positions were unchanged.

## Sender chunks (#786)

Job 1011418 used MPA-0 on `bench.ase_overhead.srtio3(12)` with 8,640 atoms, 0.5 Å skin and
872,278 edges. Set `TM_DETERMINISTIC=1 TM_CONV_GHBUF=1 TM_CONV_FIXED=0 TM_GRAPH=0` and vary
`engine.sender_chunk_rows` (0 for full). Each process measured 50 calls after 30 warm-ups.

| Precision | Full → 512 rows (ms) | Atom-steps/s at 512 | NVML peak (MiB) | Time saved vs recomputation |
|---|---:|---:|---:|---:|
| fp32 | 4.616 → 5.250 | 1,645,763 | 4,287 → 2,695 | 8.67% |
| fp64 | 8.875 → 10.066 | 858,355 | 6,855 → 3,665 | 3.39% |

Chunking already saved memory in `a7a562f0`. The improvement is byte equality with full buffering
at 128, 512 and 2,048 rows in both precisions on the eligible fixed-order path. Recomputation
(`engine.conv_ghbuf=0`) changes reduction order. Other changes separate the builds. NVML sampled
the whole device throughout each process, with a median interval of 0.558 ms and possible missed peaks.

## Forward scheduling (#787)

Job 1011416 built a diagnostic fp32 kernel varying only the paired 64-channel permutation. Job 1011420
ran 2,048 rows, no permutation, 512 and 4,096 rows, then reversed order. Each process used 32 warm-ups
and 40 timed moving frames (±0.003 Å, repeated grouping disabled). Times average both medians per case.
Threshold fitting used Si 4,096, Si 32,768, BaTiO₃ 20,480 and more disordered versions of the latter two,
pooling MP-0 and MPA-0.

The sample counted distinct groups of eight spline rows in 32 ordered slots every 4,096 receivers.
Choosing 512 rows for mean counts ≤11.2 and 2,048 otherwise saved **0.024%** across 22 held-out cases
before selection cost. A full species-pair histogram saved 0.034% and picking
the fastest width in hindsight saved 0.065%. Removing permutation cost 0.87%. Job 1011426 repeated
MP-0 Si 4,096 on another B200 with 160 calls per process and four processes per width. The initial
2.02% advantage disappeared (1,251.212 µs at 2,048 vs 1,251.214 µs at 512).

In job 1011422, five MPA-0 Langevin trajectories (300–1,250 K, 0.15–0.4 Å skins, 0.5 fs)
gave only 0.032% mean hindsight savings. Each timing used the median of three 80-step runs after one
warm-up run. Maximum final position and force differences were 2.23e-8 Å and 2.61e-6 eV/Å.
All 576 deterministic replay array comparisons matched byte for byte. Every paired kernel used
167 registers and zero local bytes. Nsight Compute denied L1/L2 counters (`ERR_NVGPUCTRPERM`).
The data support keeping 2,048 rows. The cache mechanism remains unverified.

### Forward scheduling control on A100

BlueBEAR job 64906558 enabled the paired fp32 forward kernel in a separate SM80 build with the same source baseline. On MP-0 and MPA-0 at Si 4,096, Si 32,768 and BaTiO₃ 20,480, the B200 choice of 2,048 rows raised mean call time by 4.73% relative to ordinary A100 dispatch. Even the unpermuted paired kernel cost 1.94% more. The two process orders were reversed, with 32 warm and 40 timed calls per case. Each of the four variants matched all 96 deterministic output arrays byte for byte, including the 4,095-site tail. The paired kernel used 130 registers with the permutation and 178 without it, with zero local bytes in both cases. Keep the existing architecture guard.

## First-layer projection memory (#776)

Baskerville job 1011928 used the B200 density build on CUDA 13.3 with the
`tm-776` environment. The [projection driver](../../scripts/experiments/projection_776/run.py)
ran each case in a fresh process, first with `TM_CONV_BASIS=0 TM_LIN_COMPOSE_DIV=0`
and then with automatic settings. All cases used fp32 and included node energies,
forces and strain derivatives on moving coordinates. The first call includes
preparation and any kernel compilation. The first Si control started with a
fresh kernel cache. Warm times are medians of 40 calls after 30 warm-ups.
This was one pass on a shared node. Use it to assess storage and setup costs.

NVML sampled whole-device use from before process launch through exit at a
median interval of 0.41 ms. The idle reading was 739 MiB before each run.
The peaks below include this baseline and can miss transient allocations.
The two Si peaks were each sampled only three times. The oxide automatic
peak appeared in 1,522 samples. Startup can set the peak in both arms.

| Model and system | First call off / auto ms | Warm off / auto ms | Peak off / auto MiB | Basis fit ms | P MiB | Q pair MiB | G pair MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MPA-0 Si 512 | 1418.2 / 587.2 | 0.467 / 0.400 | 2083 / 2083 | 70 | 2.00 | 0.25 | 0.25 |
| MPA-0 Si 4,096 | 146.2 / 367.5 | 1.814 / 1.405 | 2109 / 2109 | 70 | 16.00 | 0.25 | 0.25 |
| MPA-0 NaCl 1,000 | 156.9 / 434.5 | 0.651 / 0.543 | 2123 / 2123 | 113 | 7.81 | 0.50 | 1.00 |
| MPA-0 BaTiO₃ 20,480 | 258.8 / 508.1 | 11.148 / 8.591 | 3337 / 3445 | 86 | 240.00 | 0.75 | 2.25 |
| OMAT alloy 2,048 | 230.9 / 884.2 | 1.587 / 1.524 | 3133 / 3133 | 188 | 64.00 | 2.00 | 16.00 |

The last three columns are logical payloads derived from the selected
[CUDA basis layout](../../cpp/src/cuda/cuda_conv.cu). Both models used 64
basis channels, 16 harmonics, four products and 128 output channels.
For N atoms and Z active species, the moments P need N × 16 × Z × 64
floats. Forward and transposed Q together need 2 × 4 × Z × 64 × 128
floats. The two folded G buffers have the same count multiplied by Z for
the receiving element. These counts exclude the compact table, allocator
rounding, cached entries and scratch space. The moment buffer is reused
in backward. Eight species required 16 MiB for the G pair alone, with a
warm saving of about 4%. The oxide saved about 23% and added 108 MiB to
the sampled high-water mark.
