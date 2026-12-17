# SM86 receiver grouping and forward spline reuse

RTX 3060 12 GiB under WSL2, CUDA 12.3, GCC 11, 17 December 2026. The
desktop was shared. The numbers below are local measurements. They do
not qualify other SM86 cards or establish an idle-machine timing gate.

## Builds

All revisions used native CPU flags, disabled dispersion and the same
build-only nvcc 12.3 brace workaround in three existing scale loops in
cuda_node_ops.cu. FP32 features, automatic splines, energy, forces and
stress. The extension SHA-256 values were checked in the benchmark workers.

| Build | Git revision | Extension SHA-256 |
|---|---|---|
| Baseline | `d8cd94aef5daa1412dc35d4bf07c4506f841133d` | `089404e4dc6814abbd5608cf77b012fc086b22a5b490dd6d95052e3ff21f2bcc` |
| Receiver | `ba4cfb8c039ecfee7c8e34e9c409ee4a076aaf8a` | `cc32cecdb597426549929d6c294836d7ca11069c29320d1b4c1afacaff942c58` |
| Receiver and reuse | `93cdefc94caa0abd506545aa148f9be0288be5b5` | `08b8cc0b3081e6fb8d0175f3a2b9d4fea35dd9b366fc3cbd443f1feeaf37cf0e` |

The baseline binary was built on c5a0a0578af14255953fb7414a2624a0bc9a2997
with engine commit 47731567dba9fb15ee86097a2af3290d8d2404a9. Only benchmark
documentation changed by d8cd94ae. The last build used cuda_conv.cu blob
`4cacbea77a3d1c5caf5ae150f01e99ede08b22af` before an indentation cleanup.

## Moving ASE steps

The [three-engine benchmark](sm86-threeway-2026-12-17.md) gives the
checkpoints and geometry construction. For each medium model, use the
same seed-zero moving sequence of 30 warm-up and 32 timed frames.
Wall time is the median synchronized step. Forward and backward receiver
times are separate torch.profiler means over six steps. The 128-channel
receiver uses two edge groups. The dense three-species schedule also
splits channels in half and visits groups of 512 receivers.

| Material | Atoms | Build | Step ms | Atom-steps/s | Forward ms | Receiver ms | Peak worker RSS MiB |
|---|---:|---|---:|---:|---:|---:|---:|
| SrTiO₃ | 10,985 | Baseline | 58.601 | 187,454 | 16.017 | 26.844 | 1207 |
| SrTiO₃ | 10,985 | Receiver | 55.622 | 197,494 | 16.093 | 22.650 | 1271 |
| SrTiO₃ | 10,985 | Both | 54.957 | 199,884 | 14.847 | 23.492 | 1270 |
| SrTiO₃ | 40,000 | Baseline | 215.174 | 185,896 | 58.111 | 98.144 | 1261 |
| SrTiO₃ | 40,000 | Receiver | 205.097 | 195,030 | 58.364 | 86.740 | 1493 |
| SrTiO₃ | 40,000 | Both | 196.620 | 203,438 | 51.004 | 85.082 | 1492 |
| Si | 13,824 | Baseline | 47.106 | 293,466 | 12.985 | 18.216 | 1242 |
| Si | 13,824 | Receiver | 45.836 | 301,597 | 12.914 | 18.160 | 1306 |
| Si | 13,824 | Both | 46.297 | 298,594 | 12.263 | 18.049 | 1304 |
| Si | 64,000 | Baseline | 217.895 | 293,719 | 60.510 | 90.042 | 1433 |
| Si | 64,000 | Receiver | 216.104 | 296,154 | 59.666 | 86.712 | 1500 |
| Si | 64,000 | Both | 210.577 | 303,927 | 54.999 | 86.353 | 1492 |

These are separate screening runs. The small and large pairs used
different process lifetimes on the baseline. Both candidates ran all
four sizes together. RSS is cumulative and includes prior cases and
profiling. See the isolated worker measurements below for comparable
memory data. The maximum absolute force and stress differences on the
last frame of the combined build against the baseline were 9.96e-7 eV/Å
and 6.25e-10 eV/Å³. Energies agreed exactly. The OMAt-0 fp32 stored-table
warning remained (1.37e-7 at a target of 1e-7). These checks do not replace
validation against an independent oracle.

## Instruction counts

CUPTI SASS software instrumentation counted active thread instructions on
the first timed frame in a separate process with CUDA graph replay disabled.
Both updated profiles reported zero dropped records. Count FFMA twice and
FADD and FMUL once. Divide by the ordinary uninstrumented moving ASE wall
time above. The denominator is the nominal 12.738 TFLOP/s at 1,777 MHz
and 3,584 cores. Actual clocks vary.

| Material | Atoms | GFLOP/step, both | TFLOP/s before → after | % of peak before → after | Forward 16-byte loads before → after |
|---|---:|---:|---:|---:|---:|
| SrTiO₃ | 40,000 | 548.391 | 2.55 → 2.79 | 20.0 → 21.9 | 3,788,544,000 → 2,750,464,000 |
| Si | 64,000 | 595.655 | 2.73 → 2.83 | 21.5 → 22.2 | 3,742,730,240 → 3,019,540,480 |

The forward kernels executed 27.4% and 19.3% fewer LDG.E.128 instructions
respectively, with unchanged FP32 arithmetic counts. These are logical
loads including cache hits. Off-chip traffic and stall causes were not
measured. The backward receiver retained the same number of scalar
atomic reductions and 16-byte loads.

## Other receiver and forward trials

Exploratory trials on SrTiO₃ OMAt-0 at 10,985 atoms used a separate
instrumented build from the baseline. The experimental cuda_conv.cu
SHA-256 was `a502f2e56cb32d29903bd9501ef23954f6bb4eaefe5eca3f67367449c0342538`
and the extension SHA-256 was
`9562cc24f09a20b122ee594bd77d32e827ff8b1e01fb67533f8fd5255100f68b`.
Each row changes one setting from the first row. The reference already
groups channels in the receiver. Each launch used the same moving ASE
protocol as above. These measurements selected candidates for further
testing. Small differences can be run-to-run variation.

| Trial | Step ms | Forward ms | Receiver ms |
|---|---:|---:|---:|
| 64 channels, two edge groups | 55.491 | 15.716 | 22.851 |
| Combine two warps before distance and harmonic atomics | 55.261 | 15.439 | 23.317 |
| Retain previous forward spline coefficients | 54.333 | 14.368 | 23.063 |
| Vector loads for forward harmonics | 55.893 | 15.560 | 22.973 |
| Share receiver Horner intermediates | 55.793 | 15.953 | 23.369 |
| 512 receivers per forward tile | 56.865 | 15.935 | 22.981 |
| 8,192 receivers per forward tile | 56.431 | 15.899 | 23.058 |

The two-warp reduction halved the distance and harmonic atomic updates
per edge at the cost of two block barriers. Receiver time did not improve.
The shipping path keeps the existing warp atomics and 2,048-row forward
tile. The reuse kernel keeps a per-lane array of ten float4 coefficients,
checks the full row address and recomputes each weight at its own distance.

## Regression checks

Both builds ran one at a time. Each case used a fresh Linux child forked
after importing NumPy and CPU-side PyTorch, before CUDA initialisation or
importing TurboMACE. The first build alternated by case. The standard
cases used bench.suite with bench/configs/cuda.json, 32 warm-ups, nine
samples of 30 evaluations and one CPU thread. For the five additional
resident cases the local fixture selects the reference structures in
bench.compare_native. They used 32 warm-ups and three samples of 30
evaluations. The 512-atom control uses an oracle. The larger resident
cases check repeated computations.

Compare each pair with `python -m bench.suite compare baseline.json candidate.json`.
The original historical baseline omitted the GPU driver version, so a fresh
baseline was collected for this comparison. RSS is the candidate worker
high-water mark. GPU memory is a device-wide snapshot after timing, including
other processes. The desktop was shared and these timings do not meet the
controlled-run requirement.

### Resident graph results

Initial comparison result `pass`. Positive changes indicate longer steps.

| Case | Before ms | After ms | Change | After atom-steps/s | Peak RSS MiB | GPU MiB | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| si512 | 2.11157 | 2.03070 | -3.83% | 252,130 | 4,308 | 1,971 | pass |
| si13824 | 45.63715 | 44.94613 | -1.51% | 307,568 | 4,223 | 2,867 | pass |
| sto10985 | 57.92740 | 53.41987 | -7.78% | 205,635 | 4,418 | 3,087 | pass |
| si32768 | 110.78490 | 107.75517 | -2.73% | 304,097 | 4,323 | 4,079 | pass |
| sto40000 | 215.37062 | 200.61672 | -6.85% | 199,385 | 4,493 | 5,421 | pass |

### Standard CUDA results

Initial comparison result `fail`. Positive changes indicate longer steps.

| Case | Before ms | After ms | Change | After atom-steps/s | Peak RSS MiB | GPU MiB | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| cuda-64-fp64 | 0.89426 | 0.84561 | -5.44% | 75,685 | 4,513 | 1,831 | pass |
| cuda-216-fp64 | 1.78587 | 1.77688 | -0.50% | 121,561 | 4,581 | 1,839 | pass |
| cuda-512-fp64 | 3.76003 | 3.78777 | +0.74% | 135,172 | 4,732 | 1,849 | pass |
| cuda-64-fp32 | 0.16693 | 0.38139 | +128.48% | 167,809 | 4,510 | 1,823 | regression |
| cuda-216-fp32 | 0.25565 | 0.27588 | +7.91% | 782,942 | 4,582 | 1,827 | regression |
| cuda-512-fp32 | 0.42055 | 0.43247 | +2.83% | 1,183,901 | 4,752 | 1,835 | pass |
| cuda-64-batch8 | 3.83136 | 3.84833 | +0.44% | 133,045 | 4,803 | 1,849 | pass |
| cuda-64-batch8-fp32 | 0.47876 | 0.45393 | -5.19% | 1,127,930 | 4,737 | 1,835 | pass |
| cuda-64-energy | 0.42174 | 0.41489 | -1.62% | 154,258 | 4,428 | 1,829 | pass |
| cuda-64-forces | 0.81534 | 0.82072 | +0.66% | 77,981 | 4,440 | 1,831 | pass |
| cuda-64-rebuild | 1.07451 | 1.03814 | -3.38% | 61,649 | 4,438 | 1,829 | pass |
| cuda-density-64 | 0.83792 | 0.89604 | +6.94% | 71,425 | 4,516 | 1,901 | regression |
| cuda-att-64 | 7.81307 | 7.79090 | -0.28% | 8,215 | 4,551 | 1,859 | pass |
| cuda-e2e-64 | 1.31828 | 1.32175 | +0.26% | 48,421 | 4,453 | 1,829 | pass |
| cuda-ase-64 | 0.86966 | 0.93498 | +7.51% | 68,451 | 4,441 | 1,831 | regression |
| cuda-1000-fp64 | 7.35243 | 7.34102 | -0.16% | 136,221 | 5,151 | 1,869 | pass |
| cuda-1000-fp32 | 0.67900 | 0.69410 | +2.22% | 1,440,716 | 5,209 | 1,845 | pass |

For the standard cases flagged by the first comparison, run the same
workloads with two separately loaded workers, one active at a time, for
eight alternating rounds. Lead each round with 12 untimed calls. Measure
nine synchronized samples per round, increasing the number of calls per
sample to cover about 90 ms (30 to 180 calls). Use the median of the
eight round medians per worker. The retry changes timing granularity and
keeps the same case inputs, outputs, precision and accuracy checks.

### Alternating repeats

Repeat comparison result `pass`. Positive changes indicate longer steps.

| Case | Before ms | After ms | Change | After atom-steps/s | Peak RSS MiB | GPU MiB | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| cuda-64-fp32 | 0.15646 | 0.15676 | +0.19% | 408,259 | 4,285 | 1,823 | pass |
| cuda-216-fp32 | 0.25868 | 0.25340 | -2.04% | 852,411 | 4,742 | 1,827 | pass |
| cuda-density-64 | 0.83271 | 0.84302 | +1.24% | 75,918 | 4,603 | 1,901 | pass |
| cuda-ase-64 | 0.85714 | 0.86073 | +0.42% | 74,355 | 4,616 | 1,831 | pass |

All five resident cases passed the 3% timing comparison. Four standard
cases exceeded 3% in the first sweep, including cuda-64-fp32 at +128.48%.
None exceeded the threshold on repeat. These four cases fall below the
8,192-atom minimum for the new schedules. The cause of the initial
outliers was not isolated. Peak worker RSS for the 40,000-atom resident
comparison was 4,495 MiB before and 4,493 MiB after.

The focused local test run passed 25 tests covering SM86 replay and
fallback, the single-pair fp32 grid and HIP transpilation. No physical HIP,
A100 or B200 validation was run for this follow-up.
