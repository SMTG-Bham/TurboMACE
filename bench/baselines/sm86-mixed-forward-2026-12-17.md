# SM86 mixed forward convolution

On large eligible SM86 graphs, default mixed precision now uses the
same 16-channel forward groups as fp32. Each half warp processes one
receiver and keeps the last interval's four fp32 coefficients per path.
The receiver pass already requires this table. Each edge keeps its
own local coordinate. Other layers can still use the compact midpoint
table, and dense products keep their mixed-precision implementation.

## Revisions

RTX 3060 12 GiB, 17 December 2026. Use the [same WSL2 setup](sm86-forward-edges-2026-12-17.md)
with CUDA 12.3, GCC 11 and the local nvcc loop-brace workaround. Compare
PR head `14d31e883012820ef639a2e421a83a979c346f68` (engine
`8396350c7e6603aeba5c5a9ce6421ccafc84f19d`) against
`aa1fa5eca0bf0afe7f17945481f59ee5c6757d54`. The local screen used a separate fp32
convolution object linked into the previous build. Workers recorded
the extension hashes. The desktop was shared. Repeat on an idle
machine for qualification.

| Build | cuda_conv.cu SHA-256 | Extension SHA-256 |
|---|---|---|
| Previous | `7282384f95701cda762ac44f2911a8f6c6cf762d055f96651a3b68b74f440cf0` | `7fd5495d0e7780ab34e216d5776e118539e30a87f2576a767aeec44f5b19a060` |
| Screen | `570c4207b5cfd31b74c886aaa71c7bcb7c20fa8cfb63c00898b6f2fb5cb30fd5` | `40cd955f2065527330507ff87f4027d9a07ceb1be3f9d2a26f6c73754db1d8b5` |
| Candidate | `0a5c7b72505f8364be0a6868e3bc2a319b153a341aa133c9e58b8bef2e8cf963` | `0a9de8ce819dcc03165714d2c08c3d1ecb4de1bb1b487613f5c523db4cade831` |

## Coefficient and launch experiments

Use the [saved ASE trajectories](sm86-thermal-2026-12-17.md), 13,824 Si
atoms with MPA-0 medium and 10,985 SrTiO₃ atoms with OMAt-0 medium.
Include neighbour maintenance, energy, forces and stress. Report the
median of 32 wall times after 30 warm-ups. Profile six steps separately.
In this screen graph replay was off. Keep the same receiver schedule,
tile size of 2,048 receivers for the half-warp runs and default splines.
For compact reuse, decode the two fp16 terms when the interval changes.
For full reuse, retain all four original fp32 terms. Direct variants
read the corresponding table for each edge.

| Mixed forward variant | Quenched Si forward ms | Si step ms | SrTiO₃ 1,200 K forward ms | SrTiO₃ step ms |
|---|---:|---:|---:|---:|
| Original compact | 26.97 | 77.522 | 30.39 | 77.575 |
| Half warp, compact direct | 23.00 | 73.554 | 23.74 | 72.751 |
| Half warp, compact reuse | 21.73 | 72.010 | 22.70 | 70.474 |
| Half warp, fp32 direct | 21.02 | 70.790 | 22.19 | 68.992 |
| Half warp, fp32 reuse | 20.81 | 70.322 | 21.02 | 70.227 |

The fp32 reuse kernel had the lowest forward time on both fixtures
and the fastest complete silicon step. The direct fp32 run was
1.8% quicker over a whole hot oxide step. These variants change the
coefficient layout and polynomial evaluation together, so the
difference cannot be attributed solely to the half decode.

## Moving mixed-precision ASE steps

Both builds used automatic settings in fresh processes, previous first.
The cases ran in table order. Each column shows previous → candidate.
RSS is the peak for the life of the process including earlier cases
and profiling. Each trajectory hash matched across builds.

| Case | Wall ms | Time saved | Atom-steps/s | Forward ms | Peak host RSS MiB |
|---|---:|---:|---:|---:|---:|
| Quenched Si | 77.940 → 72.373 | 7.1% | 177,367 → 191,010 | 27.01 → 20.49 | 1,146 → 1,222 |
| Crystalline Si | 55.133 → 50.108 | 9.1% | 250,740 → 275,883 | 20.07 → 13.44 | 1,165 → 1,242 |
| SrTiO₃ 300 K | 67.500 → 61.796 | 8.5% | 162,742 → 177,763 | 23.29 → 16.41 | 1,433 → 1,509 |
| SrTiO₃ 600 K | 72.767 → 64.613 | 11.2% | 150,962 → 170,013 | 26.94 → 18.57 | 1,433 → 1,509 |
| SrTiO₃ 1,200 K | 78.631 → 70.499 | 10.3% | 139,703 → 155,817 | 30.59 → 21.58 | 1,433 → 1,509 |

On timed frames 1, 16 and 32, maximum absolute changes against the
previous mixed build were below 3.25e-9 eV/atom, 1.55e-6 eV/Å and
5.50e-10 eV/Å³ for energy, forces and stress. The previous OMAt
stored spline error warning persisted at 1.37e-7 against a 1e-7 target.
The eligible mixed forward kernel evaluates the original cubic rather
than the midpoint polynomial. This can change rounding. To isolate the
forward change use `TM_FWD_CPT=2` and leave `TM_MX_H16` unset.
An explicit `TM_MX_H16=2` disables both SM86 mixed schedules.

The focused CUDA and HIP transpilation run passed 27 cases. It covers
partial tiles, graph replay, skin edges, varying graph sizes and the
compact fallback. Unchanged shapes and fp32 retain exact energy
comparisons. Mixed shapes using fp32 coefficients allow rounding.

The first moving ASE comparison had a 76–77 MiB higher candidate peak.
Repeat quenched Si in fresh processes with the kernel cache populated,
candidate first. Peak host RSS before the profiler was 1,041.3 MiB
previously and 1,043.6 MiB with the change. After profiling it was
1,146.0 and 1,146.2 MiB. Step times were 78.910 and 72.363 ms.
The larger difference did not repeat. Its cause was not isolated.

## Exact radial comparison

Use the rattled 512-atom Si and 320-atom SrTiO₃ cells from
`bench.compare_native._reference_atoms` with four repeats along
each axis. Compute the reference with the CPU fp64 exact radial
engine. Replicate each of those cells 3 × 3 × 3 for the CUDA mixed
run and compare the forces on every copy, energy per atom and
strain derivative per volume. Use a 0.5 Å skin and confirm
`SM86 spline row reuse` at 16 channels in the debug log.

| Material | CUDA atoms | Mean edges | Energy eV/atom | Force eV/Å | Stress eV/Å³ |
|---|---:|---:|---:|---:|---:|
| Si | 13,824 | 46 | 1.01e-8 | 5.66e-7 | 7.86e-9 |
| SrTiO₃ | 8,640 | 99.9625 | 3.30e-7 | 3.30e-6 | 3.51e-8 |

## Larger mixed cells

Repeat the [small-displacement sequence](sm86-forward-edges-2026-12-17.md)
for each build, SrTiO₃ first, with the same 30 warm-ups, 32 timed steps
and separate six-step profile. The wall-time differences here fall
within 3%. The forward kernel was quicker on both cells. The two
profiles use separate steps from the wall-time samples, so the
component differences need not sum to the change in median time.
Size and displacement distribution both differ from the thermal cases.

| Case | Wall ms | Time saved | Atom-steps/s | Forward ms | Peak host RSS MiB |
|---|---:|---:|---:|---:|---:|
| SrTiO₃ 40,000 | 194.692 → 190.274 | 2.3% | 205,453 → 210,223 | 50.98 → 42.80 | 1,262 → 1,260 |
| Si 64,000 | 229.469 → 226.893 | 1.1% | 278,905 → 282,071 | 63.33 → 57.53 | 1,436 → 1,435 |

Final-frame differences were below 1.04e-9 eV/atom, 1.65e-6 eV/Å and
4.49e-10 eV/Å³.

## Resident comparisons

Use the [thermal fixture hook](sm86-thermal-2026-12-17.md) on frame
31 with a 6.5 Å list, resident inputs and a cached graph. For mixed
precision only, the local copy of the suite also accepted `mixed`
in the precision list and applied the fp32 repeat tolerances.
Use one thread, fresh workers, alternating build order, 32 warm-ups
and three samples of 30 calls. Check both sets of reports with the
unmodified `python -m bench.suite compare`. A positive delta means a
slower step. RSS covers the worker lifetime. Torch peak allocation
excludes native CUDA workspace.

| Case | Precision | Wall ms | Delta | Atom-steps/s | Peak RSS MiB | Peak Torch MiB |
|---|---|---:|---:|---:|---:|---:|
| Quenched Si | mixed | 77.318 → 71.308 | -7.8% | 178,794 → 193,865 | 4,267 → 4,267 | 25.03 → 25.03 |
| Quenched Si | fp32 | 55.715 → 55.790 | 0.1% | 248,119 → 247,788 | 4,208 → 4,203 | 25.03 → 25.03 |
| Crystalline Si | mixed | 54.982 → 50.612 | -7.9% | 251,426 → 273,136 | 4,251 → 4,252 | 22.1 → 22.1 |
| SrTiO₃ 300 K | mixed | 68.382 → 61.663 | -9.8% | 160,643 → 178,144 | 4,377 → 4,380 | 34.01 → 34.01 |
| SrTiO₃ 600 K | mixed | 73.646 → 64.842 | -12.0% | 149,159 → 169,412 | 4,382 → 4,380 | 33.86 → 33.86 |
| SrTiO₃ 1,200 K | mixed | 79.024 → 69.861 | -11.6% | 139,008 → 157,242 | 4,376 → 4,378 | 33.6 → 33.6 |
| SrTiO₃ 1,200 K | fp32 | 67.662 → 67.790 | 0.2% | 162,350 → 162,044 | 4,375 → 4,371 | 33.6 → 33.6 |

All five mixed cases and both fp32 controls passed the 3% comparison.
Mixed isolated-worker peak RSS changed by at most 3 MiB. Torch
peak allocation stayed constant in all seven cases. No A100 or B200
results are inferred from the RTX 3060 measurements.

## Comparison with previous competitor measurements

The [earlier thermal runs](sm86-thermal-2026-12-17.md) used the same
trajectory hashes and ASE outputs on this GPU. The competitor times
below are those saved fp32 results for Symmetrix 0.3.1 and staged
Symmetrix-XL 0.3.0, both with 1,024 spline points. These are separate
runs with different precision settings. Throughput advantage equals
the competitor time divided by the new mixed time minus one.

| Case | Mixed ms | Symmetrix ms | XL ms | vs Symmetrix | vs XL |
|---|---:|---:|---:|---:|---:|
| Quenched Si | 72.373 | 94.753 | 76.648 | +30.9% | +5.9% |
| Crystalline Si | 50.108 | 76.100 | 65.228 | +51.9% | +30.2% |
| SrTiO₃ 300 K | 61.796 | 109.645 | 90.452 | +77.4% | +46.4% |
| SrTiO₃ 600 K | 64.613 | 116.795 | 97.582 | +80.8% | +51.0% |
| SrTiO₃ 1,200 K | 70.499 | 121.551 | 104.797 | +72.4% | +48.6% |

## Large fp32 graphs

The screening build varied the number of receivers in one forward
tile with the existing fp32 half-warp kernel. Keep the same seed-zero
displacements and run 30 warm-ups and 32 timed steps per size. The
screen ran with graph replay off, Si first, on a shared desktop.
Some runs overlapped CPU compilation. All four settings were within
1.1% of the default wall time on each graph. Retain 2,048.

| Receivers per tile | Si 64,000 step ms | Si forward ms | SrTiO₃ 40,000 step ms | SrTiO₃ forward ms |
|---:|---:|---:|---:|---:|
| 2,048 | 201.446 | 45.33 | 183.471 | 43.96 |
| 512 | 202.101 | 46.25 | 184.756 | 44.15 |
| 4,096 | 203.656 | 47.19 | 185.208 | 42.99 |
| 8,192 | 203.571 | 47.29 | 184.348 | 43.79 |

On the production candidate, count FP32 arithmetic on the first timed
frame with the [CUPTI method](sm86-receiver-reuse-2026-12-17.md).
Both captures reported zero dropped records. Count FFMA twice and
FMUL and FADD once. Use separate uninstrumented median step times
with debug logging off. The percentage uses the nominal RTX 3060
peak of 12.738 TFLOP/s. It excludes indexing and atomic updates and
does not measure the percentage of time the GPU was busy.

| Case | Step ms | Atom-steps/s | Peak RSS MiB | GFLOP/step | TFLOP/s | Nominal peak |
|---|---:|---:|---:|---:|---:|---:|
| SrTiO₃ 40,000 | 184.611 | 216,672 | 1,260 | 548.391 | 2.971 | 23.3% |
| Si 64,000 | 207.606 | 308,276 | 1,435 | 595.655 | 2.869 | 22.5% |

Neither case reached 25% of nominal peak. The production change
targets mixed precision and leaves fp32 scheduling unchanged.
