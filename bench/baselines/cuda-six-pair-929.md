# Reusing six-pair fp64 spline grids on CUDA (#929)

17 December 2026. Baskerville B200, CUDA 13.3, MPA-0 medium fp64,
base `4bd0cb68`. The candidate extends the existing grid cache to six
distinct Agnesi pair tables when the angular coefficients use 16 bytes.
Each hit repeats interpolation and storage checks with the current
weights and respects the original spline memory budget. It stores
interval counts only. A corrupted entry triggered a fresh search in
the [focused test](../../tests/backends/cuda/test_cuda_spline_grid_cache.py).

## Fresh ASE evaluation after model loading

Job 1020022 interleaved separate processes on the same GPU. Each
process loaded six fresh models per sequence after one priming load.
The order reversed on alternating repeats. The timer includes the
calculator's first evaluation with energy, forces and stress, followed
by device synchronisation. It excludes imports, loading the model
and priming the kernel cache. The times are medians.

| First structure | Control ms | Checked hit ms | Time saved | Control atoms/s | Hit atoms/s |
|---|---:|---:|---:|---:|---:|
| BaTiO₃ 20,480 | 79.85 | 62.71 | 21.47% | 256,469 | 326,593 |
| Al/Ni/Cu 4,096 | 74.77 | 53.52 | 28.42% | 54,781 | 76,535 |

For the alloy, cycle atomic numbers 13, 28 and 29 through the 4,096-site
silicon benchmark geometry. For both cases use the structures from
`bench.compare_native._reference_atoms` with independent uniform
displacements up to 0.003 Å per coordinate, NumPy seed 159. Reuse the
calculator for 32 calls. The total BaTiO₃ time fell from 472.94 to
455.60 ms. The first 32 calls on the alloy took 144.33 and 123.09 ms.

When alternating species, starting with silicon already gives a union
of four elements by the second evaluation. The ten-pair table already
used the cache and the first two calls took 86.84 and 87.25 ms.
Starting with BaTiO₃ reduced the first two calls from 119.57 to
101.81 ms. Across these four sequences the maximum force difference
on sampled frames was 2.39×10⁻¹⁵ eV/Å. The measured energy per atom
matched and the maximum stress difference was 5.21×10⁻¹⁸ eV/Å³.

The device profile in job 1020010 reported a six-pair interval search
of 31.8 ms on a miss and 10.5 ms on a hit. Filling the table took
6.0 ms in each case. Job 1020021 passed seven focused CUDA tests.

## Cache writes

Job 1020068 used eight separate kernel cache directories per structure,
each primed with compiled kernels. With `TM_TABLE_CACHE=0`, a first write,
and a later hit, BaTiO₃ took 81.21, 86.20 and 64.27 ms respectively.
The alloy took 76.59, 81.36 and 54.50 ms. The first write cost 6.1–6.2%
extra. One hit recovered that cost on this filesystem. For one-off
loads on a slow filesystem, measure with caching disabled as well.

## Warm-call gate

The first comparison used a baseline built in a different Conda prefix
and was incomparable. Both builds were then generated in the same clone.
Job 1020072 flagged a 33.86% slowdown on fp64 SrTiO₃. Its candidate
samples fell from 32.95 through 14.19, 11.06 and 8.38 to 8.28 ms.
The control median was 8.26 ms. Both builds reported the same spline error.

In job 1020140 the candidate ran first on an otherwise idle B200.
All eight `bench.suite compare` cases passed, with a largest slowdown
of 0.58% after rounding up. SrTiO₃ with 8,640 atoms took 8.337 ms
on the control and 8.334 ms with caching, or 1,036,338 and 1,036,724
atom-steps/s respectively. The fastest and slowest samples differed
by less than 0.3% on either build. Across the suite, peak process RSS
was 3,380.7 and 3,381.1 MiB. Both had a PyTorch allocation peak of
13.58 MiB and a largest device-wide memory sample of 2,521.69 MiB.
The device samples exclude transient allocations between readings.
Shared-node clocks were uncontrolled.

The control ran first in job 1020141. All eight comparisons passed.
The largest slowdown was 2.96% on the unchanged fp32 SrTiO₃ path.
The fp64 SrTiO₃ medians were 8.479 and 8.299 ms with sample spreads
of 1.67× and 1.51×. These measurements support a preparation saving.
They provide no evidence for a steady-state speedup.

In job 1020163, 20 additional three-species cells of 4,096 to 5,324
atoms each provided three frames. The control with caching disabled,
the first cache-enabled pass and a repeated load each passed all 60
fp64 mace-torch checks. One grid was present on the first pass and all
20 were reused on the second. Maximum absolute errors were 2.69×10⁻¹⁰
eV/atom, 6.39×10⁻⁷ eV/Å and 5.81×10⁻¹⁰ eV/Å³ after rounding up.

The matched control and candidate extension SHA-256 digests were
`2a347efe959b7187a266ed2c5b27d68c02c27ff2499bbfbc5b0fa66db6571200`
and `6d9149ec741ddf47931abbd821984e7e855df1e2073fd416ce8e25afb979bf52`.
The paired fresh-model test used the original control extension
`0b22cc910f8f24001b75bd92ca9f29f23e6a272a388414922d004ff2e48984a9`.
