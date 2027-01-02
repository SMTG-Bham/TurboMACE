# Four-wide harmonic loads in the SM80 joint receiver

19 December 2026. The A100 fp32 atomic receiver accounted for 0.541
of 0.631 ms (MPA-0) and 0.547 of 0.636 ms (OMAT-0) in the two backward
convolutions of the [previous profile](cuda-dense-schedule.md), job
65128262. This trial stages 16 harmonics as four aligned vectors per
edge and uses the known 128-channel stride inside the edge loop.
It retains the receiver gradient loads, edge ownership, cutoff and
reduction scheme. No new workspace, export, spline fit or validation
rule is required.

Keep the SM80 change. All eight A100 static medians fell by 0.61–1.86%.
The receiver itself took 4.05% less time on MPA-0 and 3.01% less on
OMAT-0. At 1,000 atoms, both native fixed-cell comparisons improved on
both models. Symmetrix retained a small lead.

## Matched wall time

All changes below are percentages of old wall time. Negative means
faster. Use the [static samples](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-loads.csv) for each
wall time, atom-steps/s, memory in bytes, maximum errors and comparison
status. The last column gives the largest process peak before validation
across the four cases for each build. Device usage is a snapshot.
Torch peak allocation excludes native CUDA buffers. Native CUDA peak
memory was unavailable.

All 24 comparisons passed the 3% gate. B200 and RTX 3060 keep the old
schedule. The 6.35% drop for one RTX 3060 case is control variation
on the WSL2 desktop. We claim no gains on either control GPU.

| GPU | Model | 512 | 1,000 | 1,000 graph | 1,728 | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A100 | MPA-0 | -0.64% | -1.86% | -1.34% | -1.80% | 1039.1 → 1042.0 |
| A100 | OMAT-0 | -1.11% | -0.61% | -0.61% | -1.17% | 1061.4 → 1059.8 |
| B200 | MPA-0 | -0.14% | +0.09% | -0.03% | -0.07% | 988.7 → 988.0 |
| B200 | OMAT-0 | -0.08% | -0.03% | +0.03% | +0.25% | 986.9 → 987.2 |
| RTX3060 | MPA-0 | -6.35% | -1.44% | +1.08% | -0.06% | 4453.1 → 4456.1 |
| RTX3060 | OMAT-0 | -1.23% | -0.81% | +0.04% | +0.45% | 4474.6 → 4478.1 |

Use two copies of the same [MgO matrix](../configs/cuda_mgo.json)
with the corresponding medium export for each comparison. Set
`defaults.warmup` to 640 on A100 for both builds as in the previous
study. Use the standard 40 on B200 and RTX 3060. One host thread, nine
blocks of 40 fp32 CUDA spline evaluations with energy, forces and stress.
Time the graph case with prebuilt edges. The other calls include list
handling and transfers. Profile separately.

```sh
python -m bench.suite run --config "$CONFIG" --model "$MODEL" --require-all --output "$REPORT"
python -m bench.suite compare base.json trial.json --output diff.json
```

## Native trajectories

[Replay samples](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-replay.csv) give rates, memory, list hits,
time per block and frame hashes. The protocol follows the
[previous study](cuda-dense-schedule.md#protocol) on the same MgO cells.
NVE uses a fixed cell and NPT a changing cell. Time native
`compute([atoms], forces=True, stress=True)` on identical frames, excluding
integration. Symmetrix 0.3.1 uses its public experimental float32
evaluator. The ratio divides Symmetrix time by new TurboMACE time.
Values above one favour TurboMACE.

| GPU | Model | Cell | Atoms | Old ms | New ms | Change | Symmetrix ms | New ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A100 | MPA-0 | nve | 1000 | 1.6404 | 1.6134 | -1.64% | 1.5693 | 0.973× |
| A100 | MPA-0 | npt | 1000 | 1.8843 | 1.9160 | +1.68% | 12.5635 | 6.557× |
| A100 | MPA-0 | nve | 1728 | 2.6605 | 2.6685 | +0.30% | 2.4846 | 0.931× |
| A100 | OMAT-0 | nve | 1000 | 1.6177 | 1.6124 | -0.33% | 1.5611 | 0.968× |
| A100 | OMAT-0 | npt | 1000 | 1.8551 | 1.9043 | +2.65% | 12.3755 | 6.499× |
| A100 | OMAT-0 | nve | 1728 | 2.6628 | 2.6620 | -0.03% | 2.4847 | 0.933× |
| B200 | MPA-0 | nve | 1000 | 0.6811 | 0.6801 | -0.14% | 0.6969 | 1.025× |
| B200 | MPA-0 | npt | 1000 | 0.8498 | 0.8475 | -0.27% | 9.3160 | 10.992× |
| B200 | MPA-0 | nve | 1728 | 1.0887 | 1.0843 | -0.41% | 1.0836 | 0.999× |
| B200 | OMAT-0 | nve | 1000 | 0.6759 | 0.6773 | +0.21% | 0.6967 | 1.029× |
| B200 | OMAT-0 | npt | 1000 | 0.8434 | 0.8444 | +0.12% | 9.3174 | 11.034× |
| B200 | OMAT-0 | nve | 1728 | 1.0828 | 1.0831 | +0.03% | 1.0832 | 1.000× |
| A100 isolated | MPA-0 | nve | 1000 | 1.6165 | 1.6088 | -0.48% | 1.5713 | 0.977× |
| A100 isolated | MPA-0 | npt | 1000 | 1.8817 | 1.8695 | -0.65% | 12.2298 | 6.542× |
| A100 isolated | MPA-0 | nve | 1728 | 2.6538 | 2.6293 | -0.92% | 2.5599 | 0.974× |
| A100 isolated | OMAT-0 | nve | 1000 | 1.6285 | 1.5879 | -2.50% | 1.5746 | 0.992× |
| A100 isolated | OMAT-0 | npt | 1000 | 1.8799 | 1.8551 | -1.32% | 12.2158 | 6.585× |
| A100 isolated | OMAT-0 | nve | 1728 | 2.6466 | 2.6139 | -1.23% | 2.5589 | 0.979× |

A100 and B200 use the original process assignment with the reference
and Symmetrix together. Take medians over the six possible arm orders,
30 warm-up frames followed by 64 timed frames at 1,000 atoms or 48 at
1,728. Synchronise at the start and end of each block. Replay memory
is cumulative in each process. For A100 isolated, launch two identical
workers for the reference and trial, keep Symmetrix in a third process
and repeat the six orders twice after two extra TurboMACE warm-up
blocks. Compare times only within each row. Each allocation generates
its own reference frames and both builds verify the same input hash.

With isolated workers, the fixed-cell A100 savings at 1,000 atoms
were 0.48% and 2.50% for MPA-0 and OMAT-0. At 1,728 atoms they were
0.92% and 1.23%. The original process assignment had little effect
at 1,728 atoms (0.30% slower and 0.03% faster). The moving-cell
comparison changed sign, from 1.68–2.65% slower in the original setup
to 0.65–1.32% faster with isolation. We count no moving-cell gain.

## Verification and profiling

The [Lean proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/ReceiverLoads.lean) covers the scalar and
vector offsets, uniqueness, alignment relative to aligned bases and
bounds through the last partial 32-edge stage. Floating atomic updates
may round differently. The largest absolute changes on the replays
were 0 eV/atom, 5.35e-07 eV/Å, 3.31e-09 eV/Å³ for
energy per atom, force and stress components. The corresponding new
static maxima against TurboMACE CPU exact radial were
1.23e-07 eV/atom, 2.53e-06 eV/Å, 5.71e-09 eV/Å³. This is a backend parity check.
The sampled stored spline errors (about 1.18e-7 and 1.60e-7) match
the old build, including the existing fp32 rounding diagnostic above
the requested 1e-7 fit tolerance.

The [joint receiver test](../../tests/backends/cuda/test_cuda_sm80_joint.py)
checks generation with automatic tuning, explicit atomic override and
determinism. Run it with the [dense schedule test](../../tests/backends/cuda/test_cuda_dense_schedule.py).
Job 65129421 passed the two in-process tests, but its subprocesses
imported an older installation missing `device_graph`. Job 65129615
verified both interpreter paths against the tested candidate package
and passed all five tests with the same extension. B200 and RTX 3060
each passed three tests and skipped the two SM80-specific cases.

Separate CUDA-event medians on the 1,000-atom moving probe, discarding
32 calls before the final 32. Use `TM_PROFILE=1 TM_DEBUG=1` with the
[previous displacement sequence](cuda-dense-schedule.md#why-these-schedules).
The receiver is included in backward convolution. Device sums with
profiling enabled do not measure graph replay wall time.

| GPU | Model | Receiver ms | Backward conv ms | Device sum ms |
| --- | --- | ---: | ---: | ---: |
| A100 | MPA-0 | 0.5430 → 0.5210 | 0.6320 → 0.6100 | 2.3300 → 2.2825 |
| A100 | OMAT-0 | 0.5480 → 0.5315 | 0.6370 → 0.6210 | 2.3320 → 2.2975 |
| B200 | MPA-0 | 0.1940 → 0.1930 | 0.2410 → 0.2410 | 0.9400 → 0.9385 |
| B200 | OMAT-0 | 0.1930 → 0.1930 | 0.2410 → 0.2410 | 0.9360 → 0.9375 |
| RTX3060 | MPA-0 | 2.3480 → 2.3790 | 2.5300 → 2.5615 | 7.9005 → 7.9815 |
| RTX3060 | OMAT-0 | 2.3710 → 2.3440 | 2.5525 → 2.5265 | 7.8865 → 7.8455 |

## Selection and provenance

- Baseline `4fb3cfb1b4d8ec4bb03a245e742160d03655bb2c`. The candidate
  changes only `cpp/src/cuda/cuda_conv.cu` in the engine, Git blob
  `769002b6b39167104b7fd88fd28f51cba343a678`, SHA-256
  `0746ec603de9fe51c437f29a8b9852b3b45fefd730fde07355f0f4fba8b33868`.
  Rebuild the fp32 convolution unit and relink. Check each base
  extension and model against the previous study. Staged cluster
  copies have no Git metadata.
- [Run manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-runs.csv) includes compiler, packages,
  GPU, driver, model and extension hashes. BlueBEAR 65129421,
  Baskerville 1023636 and local WSL2 RTX 3060. The separate A100
  comparison used the same binaries in 65129556. SHA-256 of
  `bench/suite.py` is `33b049a893947cd9e9da4750592fccb4bde52751701e5f3dd6a42e17429b06fa`.
  The native drivers were `cf9194936027c005a70d55149a5ec7920073d2195d5a7b3777ba287eb740a58f`
  and `b6c7303eea078af51643e9d00ebb4a6cd723ed4a2e5cf556f5dce656825cbcfe`. Both used frame generator
  `1594b4ad1b2c8932e822bb7b056e1f2f3a9d827d08524cd1ab488bcde00de8a7`.
- [Exploratory samples](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-screen.csv) use the same base
  with temporary receiver switches, CUDA source SHA-256
  `75c7e7552f3461e34391b03965b936686e07ce08470c94f847056a33e91717c7`.
  Mask bits 1, 2, 4 and 8 choose adjacent edge slices, cubic recovery
  from the angular derivative, vector loads and constant stride.
  Only 4 and 8 together were retained. In job 65129026, alternate the
  baseline and each variant in four pairs of 64 calls after 30 warm-ups
  using the fixed MPA-0 frames in BlueBEAR job 65125840. J is the number
  of receiver groups. The cubic rewrite alone saved under 0.5%.
- Job 65129302 compared mask 12 against zero with automatic splits
  across 20 graph cases. All medians fell by 0.25–2.03%. Use periodic
  cubic MgO (4.21 Å), diamond Si (5.43 Å) and cubic SrTiO3 (3.905 Å),
  0.025 Å rattle with seed 13. Use the padding in the CSV. Run four
  warm-up blocks then two ABBA cycles of 48 calls after 32 warm-ups per
  block. Screen errors compare the final outputs of blocks. Memory
  for these shared-process screens cannot be attributed per arm.
