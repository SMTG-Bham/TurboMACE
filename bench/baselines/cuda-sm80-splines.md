# CUDA spline preparation and derivative calls on A100

The baseline is #1043 at `0189d0ac`. Both builds use MPA-0 medium, one GPU,
four OpenMP threads and one BLAS thread. The A100 ran CUDA 12.6 on
BlueBEAR and the B200 ran CUDA 13.3 on Baskerville. All changes target SM80.
B200 serves as a control.

## Individual measurements

Using the GPU for held-out reconstruction and retaining the last matching
hidden projection reduced the first compute after a fresh load as follows.
The measurement excludes model loading. The spline interval cache was off.
All seven projection tests passed, including changed weights and elements.

| Elements | Precision | First call, ms | Change |
| ---: | --- | ---: | ---: |
| 2 | fp32 | 668.8 → 402.6 | -39.80% |
| 2 | fp64 | 652.4 → 344.4 | -47.21% |
| 8 | fp32 | 992.8 → 474.4 | -52.22% |
| 8 | fp64 | 1,303.0 → 531.2 | -59.24% |

With paired reads, assigning 128 threads to a complete 1,794-column row
improved derivative throughput but increased energy-only latency by up to
17.8%. The selected version keeps 32 threads per edge for values alone.
These independent timings use the selected version with quintic forced.

| Elements | Precision | Energy only, µs | Energy, forces and stress (EFS), µs | EFS change |
| ---: | --- | ---: | ---: | ---: |
| 2 | fp32 | 2,407.0 → 2,341.5 | 4,034.4 → 3,919.5 | -2.85% |
| 2 | mixed | 2,170.6 → 2,154.3 | 4,658.4 → 4,517.5 | -3.02% |
| 2 | fp64 | 3,267.8 → 3,249.0 | 7,419.9 → 7,233.8 | -2.51% |
| 30 | fp32 | 2,875.1 → 2,812.1 | 4,860.5 → 4,827.0 | -0.69% |
| 30 | mixed | 2,848.8 → 2,837.7 | 5,809.1 → 5,761.6 | -0.82% |
| 30 | fp64 | 4,484.2 → 4,477.4 | 9,746.4 → 9,666.4 | -0.82% |

## Combined measurements

Automatic table selection on A100. EFS rates are million atom-steps/s.
These small element sets also check first-call costs after the search
changes in #1042.

| Elements | Precision | First call, ms | Repeated EFS, µs | Rate |
| ---: | --- | ---: | ---: | ---: |
| 2 | fp32 | 772.5 → 448.0 | 1,657.4 → 1,674.0 | 0.927 → 0.918 |
| 2 | fp64 | 640.9 → 343.6 | 3,375.2 → 3,371.6 | 0.455 → 0.456 |
| 8 | fp32 | 995.1 → 513.1 | 2,196.8 → 2,198.0 | 0.699 → 0.699 |
| 8 | fp64 | 1,285.2 → 531.0 | 4,069.4 → 4,075.0 | 0.377 → 0.377 |

Across eight separate profiled loads the median basis fit went from 408.2 to 2.4 ms.
The projection cache retains at most 512 KiB on the host per thread and feature precision.
All eligible calls still validate reconstruction.

Forced quintic on 1,536 atoms. Each arrow runs from #1043 to this change.

| GPU | Elements | Precision | Energy only, µs | EFS, µs | EFS rate |
| --- | ---: | --- | ---: | ---: | ---: |
| A100 | 2 | fp32 | 2,338.5 → 2,393.6 | 4,134.1 → 3,915.4 | 0.372 → 0.392 |
| A100 | 2 | mixed | 2,150.4 → 2,164.0 | 4,633.8 → 4,530.8 | 0.331 → 0.339 |
| A100 | 2 | fp64 | 3,263.8 → 3,278.8 | 7,399.4 → 7,215.9 | 0.208 → 0.213 |
| A100 | 30 | fp32 | 2,853.2 → 2,813.8 | 4,860.4 → 4,832.2 | 0.316 → 0.318 |
| A100 | 30 | mixed | 2,836.4 → 2,844.1 | 5,792.0 → 5,773.4 | 0.265 → 0.266 |
| A100 | 30 | fp64 | 4,494.8 → 4,508.0 | 9,732.7 → 9,679.8 | 0.158 → 0.159 |
| B200 | 2 | fp32 | 1,237.3 → 1,241.8 | 1,755.9 → 1,756.7 | 0.875 → 0.874 |
| B200 | 2 | mixed | 1,161.4 → 1,167.5 | 1,665.4 → 1,664.5 | 0.922 → 0.923 |
| B200 | 2 | fp64 | 1,747.4 → 1,748.5 | 3,027.0 → 3,026.7 | 0.507 → 0.507 |
| B200 | 30 | fp32 | 1,393.1 → 1,397.1 | 2,014.0 → 2,014.5 | 0.763 → 0.762 |
| B200 | 30 | mixed | 1,285.2 → 1,285.9 | 1,853.2 → 1,853.4 | 0.829 → 0.829 |
| B200 | 30 | fp64 | 1,901.3 → 1,902.5 | 3,255.5 → 3,255.6 | 0.472 → 0.472 |

Sampled peaks in MiB for the 30-element runs, including preparation
for both fp32 and fp64. The GPU figure uses NVML at 1 ms intervals.
Host memory is the process high-water mark.

| GPU | Device | Host RSS |
| --- | ---: | ---: |
| A100 | 7,384.3 → 7,384.3 | 1,181.8 → 1,180.3 |
| B200 | 7,561.1 → 7,561.1 | 1,152.9 → 1,153.1 |

## Method

Use the [fcc fixtures](cuda-quintic-search.md) and run each pair of builds
in baseline, candidate, candidate, baseline order. Each process loads a
fresh model four times per case with `TM_TABLE_CACHE=0` and a warm kernel
cache. Take the median first compute of the last three loads. For repeated
automatic calls move one coordinate by 0.001 Å and back, discard 32 frames,
then take the median of 128 frames. Aggregate the two process medians.
Use [the quintic protocol](cuda-quintic-evaluation.md) for forced tables.
Run the 3% suite checks with automatic and forced quintic selection.
Take separate profiles with `TM_PROFILE=1`.

Set `TM_BASIS_CHECK_DEVICE=0` before loading to use host validation and
disable projection reuse. Set `TM_CUDA_QUINTIC_WIDE=0` to keep one warp
per edge for all quintic rows.
