# SM86 fp32 single-pair spline grid

17 December 2026, GeForce RTX 3060 12 GiB under WSL2, CUDA 12.3,
GCC 11, native CPU flags, dispersion disabled. These shared desktop
measurements are indicative. The baseline was
`1f0cfc7e535ba554367b8d2112965a81dbb5d8cf`. The candidate changed only
`cpp/src/cuda/cuda_table_device.cuh` in the engine, to Git blob
`143213c9d2f27dd6bb4f24fa7ee6ac3f60b055eb`. Both build mirrors added
braces to three existing scale loops in `cuda_node_ops.cu` for nvcc 12.3.

## Single-pair grid

For MPA-0 medium on silicon, the adaptive cubic table used 2,248
intervals and 61.5 MiB. The checked grid used 1,792 intervals and
49.1 MiB. The sampled stored error changed from 9.84e-8 to 9.07e-8
at a tolerance of 1e-7. OMAT-0 medium kept its adaptive silicon grid.

The graph comparison used a local copy of `bench.suite` with only its
structure selection changed to `bench.compare_native._reference_atoms`
for si512 and si4096. The original bulk generator chooses up to three
elements. Each case used 32 warm-ups and nine samples of 30 calls.
The fixture and model hashes matched across builds, and
`python -m bench.suite compare` passed the 3% threshold in all four cases.
RSS is the peak for the whole worker, including validation.

| Model | Si atoms | Baseline ms | Candidate ms | Time change | Candidate atom-steps/s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| MPA-0 | 512 | 2.309 | 2.104 | −8.9% | 243,337 | 4,492 |
| MPA-0 | 4,096 | 17.658 | 15.028 | −14.9% | 272,563 | 5,194 |
| OMAT-0 | 512 | 2.056 | 2.099 | +2.1% | 243,925 | 4,495 |
| OMAT-0 | 4,096 | 14.688 | 14.715 | +0.2% | 278,346 | 5,198 |

## Moving silicon

On 4,096 atoms, six alternating rounds compared `TM_GRID_STEPS=1` with
the default in the candidate. Median ASE time fell from 18.13 to 15.44 ms.
Separate eight-call CUDA traces per round placed the receiver kernel at
7.66 and 5.75 ms, and the forward convolution at 5.37 and 4.27 ms.
This isolates the effect of grid selection. Cache misses were not measured.

A five-round `bench.compare_native` comparison with Symmetrix-XL 0.3.0
staged CUDA used ASE fp32 energy, forces and stress on moving frames.
The XL export used silicon and 1,024 spline points. Run each size with
`--competitor xl-staged --mode ase --precision fp32 --first sym --burn 0.3 --rounds 5`.
At 512 atoms the maximum force differences from float64 mace-torch
were 7.04e-7 eV/Å for TurboMACE and 6.82e-7 for XL. At 4,096 atoms
the two engines differed by at most 8.67e-7 eV/Å on three frames.
Kokkos reported a finalization error after writing the measurements.

| Si atoms | TurboMACE ms | XL staged ms |
|---:|---:|---:|
| 512 | 2.181 | 3.160 |
| 4,096 | 15.449 | 16.494 |

For nine additional silicon, aluminium and carbon cells at three
volume and displacement settings, the maximum candidate force error
against the exact fp64 CUDA engine was below 4.85e-6 eV/Å.
