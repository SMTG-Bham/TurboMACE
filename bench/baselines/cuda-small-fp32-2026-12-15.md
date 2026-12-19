# Small CUDA graph transfers and fp32 matrix tiles (#808)

On 15 December 2026 we compared `3d343fb7` with the host-output and matrix changes
on BlueBEAR A100-SXM4-80GB (CUDA 12.6) and Baskerville B200 (CUDA 13.3).
The A100 build included the SM80 changes only. These measurements isolate #808
from the separate convolution and basis changes. Both nodes were shared
(`controlled=false`).

## Native fp32 calls

Each call updated host coordinates on a prepared `device_graph` and requested
energy, forces and the strain derivative through `compute_graph`. The graph used a
0.012 Å skin. The timing excludes neighbour construction and includes the host
results. Displacements varied independently within ±0.003 Å per component from
the initial positions. Both models were medium. Times are in µs per call.
Compare builds within each job because the silicon fixtures and frame seeds differ.

| GPU | Model | Si atoms | Original | Candidate | Time saved | Candidate atom-steps/s | Symmetrix |
|---|---|---:|---:|---:|---:|---:|---:|
| A100 | MP-0 | 511 | 614.38 | 604.45 | 1.62% | 845,394 | — |
| A100 | MP-0 | 512 | 598.54 | 573.18 | 4.24% | 893,255 | — |
| A100 | MP-0 | 513 | 588.28 | 581.84 | 1.09% | 881,678 | — |
| A100 | MP-0 | 768 | 826.40 | 799.78 | 3.22% | 960,268 | — |
| A100 | MPA-0 | 511 | 652.24 | 646.12 | 0.94% | 790,874 | — |
| A100 | MPA-0 | 512 | 632.55 | 609.12 | 3.70% | 840,553 | — |
| A100 | MPA-0 | 513 | 628.72 | 622.66 | 0.96% | 823,883 | — |
| A100 | MPA-0 | 768 | 870.99 | 843.13 | 3.20% | 910,887 | — |
| B200 | MP-0 | 511 | 277.67 | 277.04 | 0.23% | 1,844,481 | — |
| B200 | MP-0 | 512 | 273.40 | 267.16 | 2.28% | 1,916,490 | 314.37 |
| B200 | MP-0 | 513 | 272.58 | 271.89 | 0.25% | 1,886,763 | — |
| B200 | MP-0 | 768 | 358.78 | 348.78 | 2.79% | 2,201,990 | — |
| B200 | MP-0 | 1024 | 451.61 | 438.06 | 3.00% | 2,337,589 | — |
| B200 | MPA-0 | 511 | 293.81 | 292.59 | 0.42% | 1,746,477 | — |
| B200 | MPA-0 | 512 | 273.23 | 266.97 | 2.29% | 1,917,801 | 297.97 |
| B200 | MPA-0 | 513 | 288.10 | 289.08 | −0.34% | 1,774,600 | — |
| B200 | MPA-0 | 768 | 372.79 | 363.37 | 2.53% | 2,113,538 | — |
| B200 | MPA-0 | 1024 | 477.29 | 454.93 | 4.69% | 2,250,908 | — |

## A100

Job 64908181 used the original Si512 comparison fixture (23,496 directed edges)
and frame seed 0. Other cells used 0.02 Å disorder, seed 0. We ran the original,
candidate, candidate with `TM_LIN_SMALL_CTA=2`, candidate and original in that
order in separate processes. Each Si512 process used four rounds of 30 warm-ups
and 100 timed calls. The smaller sweeps used two rounds of 30 and 40. We averaged
the two process medians of round medians for each build.

With complete-tile specialisation disabled, Si512 took 585.24 µs for MP-0 and
621.04 µs for MPA-0. Restoring complete tiles saved another 2.06% and 1.92%.
The middle process is a tuning control. Clock drift and the override can affect
comparisons. In a separate Si512 screen, enabling only mapped outputs saved
1.08% and 0.96% in fp32 and 1.33% and 0.72% in mixed precision. A 64-by-64
matrix tile gave no clear additional benefit on this GPU.

The full sweep included Si at 255, 256, 257, 320, 384, 432, 448, 480, 511, 512,
513, 576, 640, 704, 768 and 769 atoms, Cu500 and BaTiO₃ at 500 and 625 atoms.
The median saving across the 38 cases was 3.14%. Differences outside the
dispatch range, including Si769, cannot be attributed to the new kernels.
Against CUDA fp64 with exact radial functions, maximum absolute differences
across three frames per case were 1.24e−7 eV/atom, 3.68e−6 eV/Å for forces
and 1.53e−8 eV/Å³ for stress. Peak RSS was 1,279 MiB in the original timing
process without the accuracy oracle and 1,283 MiB across the two candidate
processes. Both recorded up to 1,106 MiB of device memory in use after timing.

## B200

Job 1011490 used diamond Si at 5.43 Å, repeated 4 × 4 × n and truncated at the
requested atom count. The initial 0.02 Å rattle used seed 0 and the frames used
seed 29. The original and candidate ran in ABBA order with four rounds per
process, 30 warm-ups and 100 timed calls per round. Times average two process
medians of round medians. Symmetrix 0.3.1 used the public MACEFoundation float32
evaluator with default calculator settings, primed at the initial positions and
timed on the same frames in alternating order. The table uses the two comparisons
in the candidate processes. Native Si512 times were 15.0% and 10.4% lower than
Symmetrix. No matched A100 Symmetrix measurement was part of this sweep.

The 64-by-64 kernel reuses inputs for twice as many output columns. It uses
eight rows per thread, two stages and 32-wide reduction chunks. Across both
models and nine complete sizes from 512 to 1,024 in steps of 64, calls saved
1.84–5.09%. In separate 30-call CUDA profiles, eligible Si512 kernels fell
from 43.25 to 37.61 µs per call for MP-0 and 44.13 to 38.19 µs for MPA-0.
Peak RSS was 1,489 MiB for both builds. Device snapshots reached 1,186 MiB for
both, including comparison models. Device-wide snapshots do not measure a
process peak.

With deterministic mode enabled, energies, forces and stress matched bit for
bit on both models over three changing frames each at 512, 640, 768 and 1,024
atoms. In automatic mode, maximum absolute differences against the original
over all 22 cases were zero for energy, 2.80e−7 eV/Å for forces and
5.88e−10 eV/Å³ for stress. Against fp64 with exact radial functions the maxima
were 1.35e−7 eV/atom, 1.34e−6 eV/Å and 6.68e−9 eV/Å³. The existing sampled
float32 spline warnings persisted.

In job 1011501, `bench.suite compare` passed all three MPA-0 fp32 resident
graph comparisons with 120 warm-up calls and seven samples of 30 calls.
Resident timings include device output allocation and exclude host transfer.

| H/C/O atoms | Original µs | Candidate µs | Candidate atom-steps/s | Candidate peak RSS MiB |
|---:|---:|---:|---:|---:|
| 512 | 298.14 | 292.63 | 1,749,654 | 1,196 |
| 1000 | 472.53 | 472.80 | 2,115,038 | 1,292 |
| 4096 | 1,339.12 | 1,339.18 | 3,058,597 | 1,906 |

Five replay and geometry checks passed in the same job. The synthetic model
export crashed in the CPU tensor product before CUDA execution on both builds
with the preloaded BLAS and OpenMP libraries. In job 1011515 the two matrix
dispatch and crossover checks passed with one OpenMP thread and no library
preload. The native measurements above used exported models throughout.
