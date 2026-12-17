# Large silicon cells on SM86

17 December 2026. GeForce RTX 3060 12 GiB under WSL2, CUDA 12.3, GCC 11,
native CPU flags, dispersion disabled. These are shared desktop measurements.
All three builds used the same nvcc 12.3 workaround, adding braces around
three scale loops in `cuda_node_ops.cu`.

| Build | Revision |
|---|---|
| Reference | `5e1829d3735c607141b01faac33a062d7afe11eb` |
| Forward slabs | `e8b5a900c307bd7b9990aeddc3a512fb012ba9c1` |
| Slabs and split receivers | `98f9d7a2a3d137b692ea7cc4c3e4cc365b73cfd7` |

The measured split build predates a comment correction in `cuda_conv.cu`
(blob `9639d8bee430c52b0abbcb4ecae6263007533dca`). Both optimisations
retain the checked single-pair spline grid.

## Resident fp32 graphs

The suite used a local fixture hook to supply the silicon cells from
`bench.compare_native._reference_atoms`. Each isolated worker ran 32 warm-up
calls and five samples of 30 calls with cached graph metadata. All cases
requested energy, forces and stress. The small control used the CPU exact
radial oracle. Larger cases checked repeated evaluations. The separate
SM86 replay test compares the two schedules with explicit overrides.

| Model | Atoms | Reference ms | Slabs ms | Both ms | Change in time | Final atom-steps/s | Peak RSS MiB | GPU after MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MPA-0 | 512 | 2.079 | 2.122 | 2.132 | +2.5% | 240,147 | 4489 | 1970.5 |
| MPA-0 | 13,824 | 49.320 | 47.098 | 44.921 | -8.9% | 307,741 | 4410 | 2866.5 |
| MPA-0 | 32,768 | 118.260 | 111.566 | 110.490 | -6.6% | 296,570 | 4510 | 4078.5 |
| OMat-0 | 13,824 | 49.134 | 46.699 | 46.041 | -6.3% | 300,256 | 4436 | 2892.5 |

All three pairwise `python -m bench.suite compare` runs passed the 3% check.
The 512-atom case is below both dispatch thresholds. RSS covers the worker
lifetime. GPU readings are device-wide snapshots after timing.

## Moving ASE frames

Silicon, MPA-0 medium, fp32 energy, forces and stress. Compare the default
against Symmetrix-XL 0.3.0 staged CUDA with a 1,024-point silicon export.
For each cubic repeat (12, 16 or 20), move the reference positions by
independent uniform displacements of up to 0.003 Å per coordinate using
NumPy `default_rng(0)`. Each of three rounds alternated calculator order
and used the same 30 warm-up frames and 32 timed frames per calculator.
Times are medians of the three round medians.

| Atoms | TurboMACE ms | XL ms | Throughput lead | TurboMACE atom-steps/s | XL atom-steps/s | Combined peak RSS MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 13,824 | 47.579 | 54.370 | +14.3% | 290,548 | 254,256 | 1272 |
| 32,768 | 113.456 | 126.951 | +11.9% | 288,816 | 258,116 | 1328 |
| 64,000 | 223.646 | 246.311 | +10.1% | 286,166 | 259,835 | 1395 |

The maximum force difference against XL over three preflight frames per
size was 1.005e-6 eV/Å. Kokkos reported a finalization error after writing
the samples. These large cells had no independent accuracy oracle.

The saved 32,768-atom CUDA profiles use two rounds of eight moving calls.
The forward kernel went from 35.99 ms with `TM_FWD_CPT=1` to 31.17 ms
with automatic slabs on the forward build. The atomic receiver went
from 46.94 ms on that build to 45.73 ms with the split. The two-block
receiver changes the order of floating-point atomic updates.
