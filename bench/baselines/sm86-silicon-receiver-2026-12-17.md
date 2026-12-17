# Single-species atomic receivers on SM86

17 December 2026, RTX 3060 12 GiB under WSL2. On the same 13,824-atom
quenched silicon frames, the median ASE step fell from 81.669 to 58.258 ms.
The backward receiver fell from 44.793 to 21.806 ms. This accounts for
almost all of the 23.412 ms difference, using a separate six-step profile.
Crystalline silicon also improved. No three-species schedule changed.

## Builds and scope

Compare PR revision `ad30fa34eae4234c3fc603d0e3416cf517008c1f`
with `fb2a537b135187dbcae1b0d2efffccca6032fee1`. Both use the
[isolated CUDA build and frame fixtures](sm86-thermal-2026-12-17.md).
The baseline convolution was introduced by
`b71ec87e8057e550434b0ae1b8cabf105306a76b`. The WSL tree kept the
same dependencies, common engine sources, CUDA 12.3, GCC 11 and local
loop-brace workaround for nvcc. Only the convolution source changed.
The working desktop was shared. An idle-machine run remains outstanding.

| Build | cuda_conv.cu SHA-256 | Extension SHA-256 |
|---|---|---|
| Previous | `448b1007fd1315c2d08bb8c2f16566de7afd683482d498b2ddc807ae4b9886f4` | `ca5cd8bebcc198bf6227c1f0f97bbf399c5f3ffefe835d198a33b2e42c1a64d3` |
| Candidate | `a93635e640f4c5f74a47deaa74adb04fa4f78ed0c04434bf14b7e3521f4e1a4b` | `11caf30d346b55c3aa06f64191f1649a714c60af46ca8fc0d9de54d81e704acd` |
| Screening only | `6ad7bcb7824f050249ebe246af2769bac9aebbe14ada08e07d510577f1371fd2` | `1cce0da2f07134236c7ba5cb3f286a9dc4868fc0654c1ffab9def8ea49c8df68` |

## Scheduling trials

The old single-species receiver assigned each of two alternating edge
groups to a block with 128 threads. With the forward permutation available,
the new schedule works on 32 channels at a time across 2,048 receivers.
Four warps per edge group now run in separate blocks. The permutation
selects the original edge for every sender, harmonic and derivative.
There is no extra sort. If ordered execution is unavailable, the original
128-thread schedule still runs. No public option was added.

The screening build used the previous convolution with runtime launch
overrides in a local test harness. Replay 30 warm-up and 32 timed
quenched frames with graph replay off. The first sweep measured
80.715 ms with the original launch, 73.654 ms with 64 channels and 512
receivers, 62.136 ms with 32 channels and 512 receivers, and 58.778 ms
with 32 channels and 2,048 receivers. A second sweep at 32 channels
gave the following medians.

| Receivers per tile | Edge groups | Edge order | Step ms |
|---:|---:|---|---:|
| 512 | 2 | Spline | 63.743 |
| 1,024 | 2 | Spline | 61.699 |
| 2,048 | 2 | Spline | 59.640 |
| 4,096 | 2 | Spline | 59.613 |
| 8,192 | 2 | Spline | 60.486 |
| 16,384 | 2 | Spline | 61.125 |
| 512 | 3 | Spline | 61.001 |
| 512 | 2 | List | 67.827 |

The 2,048 and 4,096 choices were within 0.05% of each other. The smaller
tile matches forward scheduling. Reusing the permutation mattered at
fixed width and tile size. The measurements do not distinguish cache
misses from other stalls.

## Moving ASE evaluations

Replay the [saved thermal sequences](sm86-thermal-2026-12-17.md) in
table order, with a fresh process for each build. Silicon uses MPA-0
medium at 300 K and SrTiO₃ uses OMAt-0 medium on 10,985 atoms. The
quenched fixture repeats a 512-atom melt and quench. Its spatial
correlations limit conclusions about other disordered systems.
Use fp32 features, automatic splines, energy, forces and stress with
ASE neighbour maintenance. Report median wall time over 32 consecutive
frames after 30 warm-ups. Receiver times use the mean of six separate
torch.profiler steps. RSS is cumulative process peak including earlier
cases and profiling. Rates are atom-steps per second.

| Case | Step ms before → after | Rate before → after | Receiver ms before → after | RSS MiB before → after |
|---|---:|---:|---:|---:|
| Quenched Si | 81.669 → 58.258 | 169,268 → 237,291 | 44.793 → 21.806 | 1,108 → 1,106 |
| Crystalline Si | 57.041 → 47.520 | 242,352 → 290,912 | 27.025 → 18.534 | 1,129 → 1,127 |
| SrTiO₃ 300 K | 61.952 → 60.946 | 177,316 → 180,241 | 24.833 → 24.183 | 1,358 → 1,356 |
| SrTiO₃ 1,200 K | 74.958 → 73.160 | 146,548 → 150,149 | 28.333 → 27.732 | 1,358 → 1,356 |

On timed frames 1, 16 and 32, all energies matched exactly between
the builds. Maximum absolute differences on silicon were 3.55e-7 eV/Å
for forces and 8.63e-11 eV/Å³ for stress. Across all four cases they
were 9.64e-7 eV/Å and 3.61e-10 eV/Å³. The OMAt-0 stored-table rounding
diagnostic remained at 1.37e-7 against a 1e-7 target. These are
implementation comparisons on the same inputs.

The focused CUDA and HIP transpilation run passed 25 tests with seven
deselected. It included graph replay with changing density, a partial
tile, an isolated atom, skin lists on either side of 64 and 100 edges
per atom and the fallback with the forward permutation disabled.

## Silicon comparison

Rerun the two public calculators on the same 62 frames with the same
MPA-0 medium checkpoint and [1,024-point exports](sm86-threeway-2026-12-17.md).
Times are median ASE ms per step. The relative throughput is staged XL
time divided by candidate time minus one.

| Silicon | Previous | Candidate | Symmetrix 0.3.1 | Staged XL 0.3.0 | Throughput vs XL |
|---|---:|---:|---:|---:|---:|
| Quenched | 81.669 | 58.258 | 95.120 | 75.794 | +30.1% |
| Crystalline | 57.041 | 47.520 | 76.235 | 65.423 | +37.7% |

Across the two external calculators, maximum differences from the
previous TurboMACE build on the sampled frames were below 1.75e-7
eV/atom, 3.19e-6 eV/Å and 1.44e-8 eV/Å³. XL logged a Kokkos finalization
error at shutdown after saving both timing and numerical records.

## FP32 rate

Use the same [CUPTI method](sm86-thermal-2026-12-17.md) on the first
timed frame in separate, ungraphed runs. Count active-thread FFMA twice
and FADD and FMUL once. The new captures dropped no records. Both
arithmetic counts matched the previous captures exactly. Divide by
each build's uninstrumented median ASE wall time above. This estimates
the executed FP32 rate. GPU busy time is a separate metric.

| Silicon | GFLOP/step | TFLOP/s before → after | % of nominal 12.738 TFLOP/s before → after |
|---|---:|---:|---:|
| Quenched | 127.049 | 1.556 → 2.181 | 12.2 → 17.1 |
| Crystalline | 124.928 | 2.190 → 2.629 | 17.2 → 20.6 |

## Override checks

Use fresh processes on the same quenched silicon frames with unchanged
spline settings. Forcing `TM_RECV_STAGE=32` keeps the single-block
receiver. It also removes the earlier edge split, so the previous build
above is the direct comparison for this change.

| Environment | Wall ms | Forward ms | Receiver ms |
|---|---:|---:|---:|
| Automatic | 58.258 | 20.65 | 21.81 |
| `TM_FWD_CPT=1` | 73.200 | 35.09 | 22.33 |
| `TM_RECV_STAGE=32` | 80.811 | 20.62 | 43.35 |
| Both overrides | 94.732 | 34.82 | 44.28 |

## Resident regression checks

All four comparisons passed `python -m bench.suite compare` at the
3% threshold. Use the [thermal fixture hook](sm86-thermal-2026-12-17.md)
with frame 31, a 6.5 Å neighbour list including skin, GPU-resident inputs,
one CPU thread, 32 warm-ups and three samples of 30 calls. Alternate
build order by case and use a fresh child per build and case. The timing
excludes neighbour construction and host transfers. Peak RSS covers the
worker lifetime. Torch peak allocations exclude native CUDA workspace.

| Case | Directed edges | Step ms before → after | Atom-steps/s before → after | Peak RSS MiB before → after | Peak Torch MiB before → after |
|---|---:|---:|---:|---:|---:|
| Quenched Si | 782,748 | 78.699 → 58.197 | 175,657 → 237,537 | 4,204 → 4,206 | 25.03 → 25.03 |
| Crystalline Si | 661,624 | 55.441 → 48.738 | 249,344 → 283,638 | 4,198 → 4,196 | 22.1 → 22.1 |
| SrTiO₃ 300 K | 1,086,752 | 61.419 → 61.690 | 178,853 → 178,068 | 4,377 → 4,377 | 34.01 → 34.01 |
| SrTiO₃ 1,200 K | 1,073,284 | 73.921 → 72.776 | 148,605 → 150,943 | 4,378 → 4,376 | 33.6 → 33.6 |

## Small-displacement controls

Replay the [seed-zero moving frames](sm86-receiver-reuse-2026-12-17.md)
on the candidate, then the previous build, then repeat the first two
cases on the candidate. All four comparisons between the first two runs
were within 3%. The first candidate timing for SrTiO₃ at 10,985 atoms
was 3.21% slower than the [earlier screen](sm86-thermal-2026-12-17.md)
of 52.026 ms. The fresh pair gave +1.08% and the repeat gave +0.67%.
The three-species receiver stayed at 64 channels throughout.

| Material | Atoms | Previous ms | Candidate ms | Candidate repeat ms | Candidate atom-steps/s | Candidate peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| SrTiO₃ | 10,985 | 53.119 | 53.694 | 53.477 | 204,585 | 1,212 |
| Si | 13,824 | 46.920 | 46.921 | 45.700 | 294,623 | 1,248 |
| SrTiO₃ | 40,000 | 193.849 | 196.595 | — | 203,464 | 1,436 |
| Si | 64,000 | 218.818 | 215.649 | — | 296,779 | 1,442 |
