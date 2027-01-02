# Automatic CUDA neighbour reuse for MPA-0 and OMAT-0

19 December 2026. Eligible CUDA fp32 spline calls now use the existing
MP-0 list policy for 6 Å MPA-0 layouts, including OMAT-0 medium.
This is a change to default native `compute([atoms])` and `compute(atoms)`
force calls at 216–13,824 atoms. The wider SM100 bare-call policy is
unchanged. Existing exports, spline fitting, validation and CUDA
kernels are unchanged. The [earlier comparison](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-mgo-dynamics.md)
found that rebuilding the graph on each sequence call was costly.

Across both models, the fixed-cell advantage over the previous default
holds at 1,000 and 8,000 atoms. At 1,000 atoms TurboMACE overtakes
Symmetrix on the RTX 3060. Symmetrix retains a smaller lead on A100
and B200. Changing the cell favours TurboMACE on all three GPUs.

## Matched native inference

Periodic MgO, energy, forces and stress. Wall times in ms run from the
previous default to the new default. Saved time is 100 × (1 − new/old).
Hits count frames reusing the same list in a separate verification pass.
The final column divides public Symmetrix 0.3.1 time by TurboMACE time
for the old and new defaults. Values above 1 favour TurboMACE.
The timings exclude integration and model loading.

### Fixed cell, 1,000 atoms

| GPU | Model | Wall ms | Saved | Hits | Symmetrix ms | Speedup vs Symmetrix |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | MPA-0 | 9.3024 → 7.0661 | 24.04% | 64/64 | 8.0601 | 0.87× → 1.14× |
| RTX 3060 | OMAT-0 | 8.4252 → 6.4629 | 23.29% | 64/64 | 7.8381 | 0.93× → 1.21× |
| A100 | MPA-0 | 2.4361 → 1.6761 | 31.19% | 64/64 | 1.5615 | 0.64× → 0.93× |
| A100 | OMAT-0 | 2.4179 → 1.6523 | 31.66% | 64/64 | 1.5650 | 0.65× → 0.95× |
| B200 | MPA-0 | 1.3177 → 0.7177 | 45.53% | 64/64 | 0.6959 | 0.53× → 0.97× |
| B200 | OMAT-0 | 1.3023 → 0.7090 | 45.56% | 64/64 | 0.6971 | 0.54× → 0.98× |

### Fixed cell, 8,000 atoms

| GPU | Model | Wall ms | Saved | Hits |
| --- | --- | ---: | ---: | ---: |
| RTX 3060 | MPA-0 | 75.4387 → 60.4117 | 19.92% | 27/32 |
| RTX 3060 | OMAT-0 | 69.6557 → 54.9242 | 21.15% | 27/32 |
| A100 | MPA-0 | 13.0990 → 10.7326 | 18.07% | 27/32 |
| A100 | OMAT-0 | 12.9501 → 10.6719 | 17.59% | 27/32 |
| B200 | MPA-0 | 6.1662 → 3.9788 | 35.47% | 27/32 |
| B200 | OMAT-0 | 6.1048 → 3.9607 | 35.12% | 27/32 |

### Moving cell, 1,000 atoms

| GPU | Model | Wall ms | Saved | Hits | Symmetrix ms | Speedup vs Symmetrix |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | MPA-0 | 9.7045 → 7.6723 | 20.94% | 55/64 | 15.3629 | 1.58× → 2.00× |
| RTX 3060 | OMAT-0 | 9.0509 → 6.9918 | 22.75% | 55/64 | 15.0566 | 1.66× → 2.15× |
| A100 | MPA-0 | 2.6171 → 1.9617 | 25.04% | 55/64 | 12.3549 | 4.72× → 6.30× |
| A100 | OMAT-0 | 2.6056 → 1.9594 | 24.80% | 55/64 | 12.3717 | 4.75× → 6.31× |
| B200 | MPA-0 | 1.4825 → 0.8765 | 40.88% | 55/64 | 9.3255 | 6.29× → 10.64× |
| B200 | OMAT-0 | 1.4693 → 0.8759 | 40.39% | 55/64 | 9.2935 | 6.32× → 10.61× |

### Unrelated displacements, 1,000 atoms

Each frame independently displaces every coordinate by up to 0.25 Å.
The probe adds overhead with no reuse here. Use `skin=0` for unrelated
inputs. Negative savings mean a slowdown.

| GPU | Model | Wall ms | Saved | Hits |
| --- | --- | ---: | ---: | ---: |
| RTX 3060 | MPA-0 | 13.1931 → 13.2412 | -0.36% | 0/32 |
| RTX 3060 | OMAT-0 | 12.6193 → 12.5158 | 0.82% | 0/32 |
| A100 | MPA-0 | 2.4660 → 2.6063 | -5.69% | 0/32 |
| A100 | OMAT-0 | 2.4593 → 2.6012 | -5.77% | 0/32 |
| B200 | MPA-0 | 1.3278 → 1.3331 | -0.40% | 0/32 |
| B200 | OMAT-0 | 1.3129 → 1.3269 | -1.07% | 0/32 |

The A100 jump cases exceeded 3% in separate processes. We repeated
them on the same physical GPU in BlueBEAR job 65125311. We alternated
the control and trial `evaluate` functions on one model, clearing the
cached decision, probe and list before each block. The frame hashes
match the original jumps. Discard two pairs and take the median of
[12 blocks per policy](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-density-probe.csv), each with 30 warm-ups
and 32 timed calls. This isolates the check from differences between
processes. Both policies share allocations, so separate memory peaks
are unavailable for this control.

| GPU | Model | Same-process ms | Saved |
| --- | --- | ---: | ---: |
| A100 | MPA-0 | 2.6201 → 2.6490 | -1.10% |
| A100 | OMAT-0 | 2.4478 → 2.4590 | -0.46% |

The larger penalty did not reproduce in this control. Its cause
remains uncertain. We retain admission for repeated trajectories given
the consistent savings there. Unrelated inputs pay for the check and
get no benefit.

### First calls and profiling

The first three columns of times show the start of the fixed-cell
1,000-atom trace. Each is a median over five repetitions on a warmed
model, resetting just the candidate probe and list. The second call
can cost extra to build the padded list.

For a separate profile, add cumulative independent uniform increments
of ±0.003 Å per coordinate (NumPy default RNG seed 29) to the same
starting geometry. Profile 32 calls after 32 warm-ups using cProfile
and repeat with `TM_PROFILE=1`. The last column reports the median
device sum for the last 32 evaluations, excluding empty flushes.
Profiling changes synchronization. Use the unprofiled wall times above
to compare performance.

| GPU | Model | First ms | Build ms | Hit ms | Device sum ms |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 3060 | MPA-0 | 7.8798 → 7.8485 | 7.7218 → 8.1224 | 7.8282 → 5.6769 | 8.0400 → 8.1290 |
| RTX 3060 | OMAT-0 | 7.5897 → 7.7824 | 7.8987 → 7.9079 | 7.6328 → 5.6465 | 7.8735 → 8.0160 |
| A100 | MPA-0 | 2.7839 → 3.5711 | 2.8232 → 3.6360 | 2.8088 → 1.9000 | 2.1260 → 2.3550 |
| A100 | OMAT-0 | 2.9346 → 3.6374 | 2.8853 → 3.4312 | 2.8283 → 1.9173 | 2.3510 → 2.3590 |
| B200 | MPA-0 | 1.3372 → 1.4749 | 1.3382 → 1.5866 | 1.3327 → 0.8132 | 0.9970 → 0.9925 |
| B200 | OMAT-0 | 1.3264 → 1.4730 | 1.3236 → 1.5707 | 1.3171 → 0.8188 | 0.9955 → 0.9880 |

The baseline host profiles show 32 calls to `batched_neighbor_list`.
The candidate calls `_prepared` 32 times. Rebuilds can still occur
inside that sequence. Avoiding repeated searches and graph preparation
accounts for the wall-time improvement.

## Warm end-to-end gate

Wall time saved (%) on repeated H/C/O structures, seed 13. Each of the
six `python -m bench.suite compare` runs passed all seven cases at the
3% threshold. Both arms used one host thread and identical exports on
the same GPU. The RTX 3060 also drives a desktop. The cluster jobs
used shared hosts with separate GPU allocations.

| GPU | Model | 216 | 512 | 1,000 | 1,728 | 4,096 | 8,000 | 13,824 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | MPA-0 | 41.44 | 25.85 | 19.80 | 15.74 | 13.00 | 10.68 | 14.85 |
| RTX 3060 | OMAT-0 | 35.45 | 28.36 | 21.54 | 17.20 | 12.65 | 10.82 | 14.79 |
| A100 | MPA-0 | 64.09 | 54.49 | 38.00 | 32.86 | 26.03 | 16.94 | 20.31 |
| A100 | OMAT-0 | 64.85 | 54.93 | 35.72 | 34.89 | 24.02 | 15.88 | 19.99 |
| B200 | MPA-0 | 72.41 | 66.24 | 55.49 | 46.33 | 38.96 | 25.73 | 40.13 |
| B200 | OMAT-0 | 72.31 | 66.54 | 54.99 | 46.84 | 38.97 | 25.66 | 40.52 |

The [suite data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-density-auto.csv) give median wall time, atom-steps/s,
block means, errors, peak process RSS before validation, peak PyTorch
allocation and a device-use snapshot after timing. Memory is in bytes.
PyTorch excludes native allocations. Native CUDA peak memory was unavailable.
The [trajectory data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-density-moving.csv) include all six block means,
frame hashes and process high-water marks. The baseline process also held
the Symmetrix evaluator, and device snapshots include other allocations.
Use the suite for memory comparisons.

At 1,000 atoms the warm H/C/O measurements were as follows. Memory is in MiB.

| GPU | Model | Wall ms | Atom-steps/s | Peak RSS | Torch peak | Device snapshot |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 | MPA-0 | 7.5336 → 6.0423 | 132,738 → 165,500 | 4560.54 → 4563.32 | 1.00 → 0.95 | 2210.50 → 2212.50 |
| RTX 3060 | OMAT-0 | 7.7928 → 6.1145 | 128,323 → 163,545 | 4618.16 → 4616.76 | 1.00 → 0.95 | 2272.50 → 2274.50 |
| A100 | MPA-0 | 2.0851 → 1.2928 | 479,598 → 773,542 | 1146.09 → 1145.36 | 1.00 → 0.95 | 832.06 → 906.06 |
| A100 | OMAT-0 | 1.9787 → 1.2720 | 505,388 → 786,175 | 1204.41 → 1202.35 | 1.00 → 0.95 | 896.06 → 970.06 |
| B200 | MPA-0 | 1.0782 → 0.4799 | 927,503 → 2,083,701 | 983.92 → 986.87 | 1.00 → 0.95 | 1083.69 → 1085.69 |
| B200 | OMAT-0 | 1.0707 → 0.4820 | 933,965 → 2,074,805 | 986.26 → 987.18 | 1.00 → 0.95 | 1145.69 → 1147.69 |

## Accuracy

Maximum absolute errors across the new default runs follow. The suite
uses the CPU exact-radial implementation. For every timed trajectory
frame, a separate pass compares to the previous CUDA fp32 spline default
which always performed a fresh search for these sequences.

| Input | Reference | eV/atom | eV/Å | eV/Å³ |
| --- | --- | ---: | ---: | ---: |
| H/C/O | CPU exact | 5.18e-08 | 1.88e-06 | 7.65e-09 |
| MgO | CUDA fresh | 4.81e-08 | 1.14e-06 | 4.31e-09 |

All suite accuracy checks passed. Moving-frame checks used absolute
limits of 1e-6 eV/atom, 1e-5 eV/Å and 1e-7 eV/Å³. These are backend
and path comparisons. Independent checkpoint validation and long-term
trajectory stability are outside this measurement.

[Verlet.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) proves the omitted-pair bound
for fixed cells and for a bound on strain in exact rational arithmetic.
The implementation still checks all positions, species, periodicity and
cell changes. The proof assumes a valid displacement bound. It does
not certify floating-point rounding, neighbour enumeration or bitwise
equality. Extra padded edges can change fp32 reduction order.

## Reproduction

The control is `d3449002d8f9dcc87b8d849174ca9edfb58f551f`. The trial used
the same extension with only these two Python files replaced, identified
by their Git blobs.

- `python/turbomace/_auto_skin.py` — `6674dab1b0a07a33cbbfd1d0484394e02b4163c6`
- `python/turbomace/model.py` — `4bbce8ac172eb3b6c8d0cd86e3987460b522a42e`

The [run manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-density-runs.csv) identifies jobs, hardware,
versions and SHA-256 digests. Cluster runs used staged trees. Each pair
used the same binary, model, fixture and configuration. The BlueBEAR
MPA-0 export differs from the WSL2 and Baskerville exports. The Baskerville
OMAT-0 export differs from the BlueBEAR and WSL2 export, with the same
source checkpoint (`d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a`).
Compare within rows. Baskerville MPA-0 profiling and tests ran separately
after a module name collision and a missing test dependency. The OMAT-0
job also ran the focused tests for all three models.

Run the [matrix](../configs/cuda_density_auto.json) once per revision
and export, then compare the two output files. Use a distinct report
path for each arm.

```sh
python -m bench.suite run --config bench/configs/cuda_density_auto.json \
  --model "$MODEL" --require-all --output "$REPORT"
python -m bench.suite compare base.json trial.json
git show 1d37e3a67:proofs/Verlet.lean | lean --stdin
python -m pytest -q tests/backends/cuda/test_cuda_auto_compute.py -k portable_auto
```

Set `TM_REPEATED_MP0`, `TM_REPEATED_MPA0` and `TM_OMAT_TMACE` to the
medium exports. Lean 4.24.0 passed. All nine focused tests passed on
the RTX 3060, BlueBEAR A100 and Baskerville B200. The full test file
on the RTX 3060 gave 51 passes and three skips.

- The suite warms up 32 times, then takes the median of five blocks
  of 30 calls. The trajectory tests use the same default sequence
  API in separate baseline and trial processes, with identical frames
  verified by hash. All arms first warm up on the whole trace.
- For replay use [the MgO protocol](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-mgo-dynamics.md) with a 4.21 Å
  rocksalt lattice, Gaussian rattle 0.01 Å (seed 13), 300 K velocities
  (RandomState 31), zero centre-of-mass momentum and 1 fs steps.
  Generate frames once with the baseline. Use Velocity Verlet for NVE
  and Berendsen NPT with zero pressure, 100 fs and 500 fs coupling
  times and inverse bulk modulus 1/(160 GPa). For displacements use
  NumPy default RNG seed 43 about the ideal sites.
- Time six blocks per arm with CUDA synchronization around each timed
  loop and a monotonic wall clock. Each block skips the first 30 frames
  after evaluating them, then times 64 calls for 1,000-atom dynamics
  or 32 for jumps and 8,000 atoms. Use every ordering of three arms
  once or alternate two-arm orders three times. Compare median block
  means. Symmetrix uses the public experimental float32 native
  evaluator with Mg and O, positions, cell and periodicity, returning
  energy, forces and virial. There is no 8,000-atom Symmetrix timing
  in this trial.
