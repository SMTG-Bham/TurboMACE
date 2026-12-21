# CUDA quintic evaluation and grouped basis launches

Baseline #1042 at `8dbb31e3`, MPA-0 medium, CUDA splines and one GPU per
allocation. The two quintic changes affect evaluation. They keep the same
table, tolerance, memory budget and workspace. The three-element launch
uses the existing grouped first-layer basis kernel for a wider range of
SM80 forward calls. It does not change the order of edges within a sum.

## Independent trials

- Skip derivatives for untiled quintic calls without a backward pass.
  Across two and 30 elements with fp32, mixed and fp64, energy-only time
  fell by 19.8–29.0% on A100 and 8.6–10.6% on B200.
- For 1,794-column fp32 and mixed quintic rows on B200, use 128 threads
  per edge. The isolated change reduced time for energy, force and
  stress (EFS) calls by 1.9–4.0%. A separate three-plane layout was
  slower on most cells and is excluded.
- On A100, group forward warps by sender element on three-element views
  with 2,000–16,383 rows. The four tests used 2,560, 5,000 and 13,720
  atoms of SrTiO₃ (OMAT-0) and 5,000 atoms of BaTiO₃ (MPA-0).
  The forward basis kernel took 17–22% less time in fp32 and mixed.
  The full EFS call improved by 0.05–0.97% across 12 comparisons.
  In fp32 on 5,000 atoms of SrTiO₃ the forward kernel went from
  131.1 to 107.7 µs and the full call from 5,738 to 5,716 µs.

## Combined results

The following cells each contain 1,536 atoms and 30 elements. All timings
are µs per call. Rates are million atom-steps per second. GPU names refer
to BlueBEAR A100 SXM4 80 GB and Baskerville B200.

| GPU | Precision | Outputs | Time before → after | Rate before → after |
| --- | --- | --- | ---: | ---: |
| A100 | fp32 | E | 3,596.0 → 2,856.8 | 0.427 → 0.538 |
| A100 | fp32 | EFS | 4,853.4 → 4,862.4 | 0.316 → 0.316 |
| A100 | mixed | E | 3,616.4 → 2,836.5 | 0.425 → 0.542 |
| A100 | mixed | EFS | 5,799.9 → 5,787.9 | 0.265 → 0.265 |
| A100 | fp64 | E | 6,308.0 → 4,467.7 | 0.244 → 0.344 |
| A100 | fp64 | EFS | 9,724.2 → 9,720.8 | 0.158 → 0.158 |
| B200 | fp32 | E | 1,539.3 → 1,401.1 | 0.998 → 1.096 |
| B200 | fp32 | EFS | 2,052.5 → 2,014.4 | 0.748 → 0.763 |
| B200 | mixed | E | 1,429.5 → 1,286.7 | 1.075 → 1.194 |
| B200 | mixed | EFS | 1,893.4 → 1,853.8 | 0.811 → 0.829 |
| B200 | fp64 | E | 2,134.6 → 1,908.2 | 0.720 → 0.805 |
| B200 | fp64 | EFS | 3,255.6 → 3,255.9 | 0.472 → 0.472 |

Combined A100 EFS timings on the 5,000-atom SrTiO₃ cell in µs were fp32 5,736.4 → 5,724.0, mixed 4,892.0 → 4,884.9, fp64 9,693.9 → 9,702.8.

Separate profile runs sampled GPU memory with NVML every millisecond
and recorded the process high-water mark, including loading and
preparing both precisions. Values are MiB.

| GPU | Build | Peak GPU | Peak RSS |
| --- | --- | ---: | ---: |
| A100 | Baseline | 7,384 | 1,177 |
| A100 | Candidate | 7,384 | 1,177 |
| B200 | Baseline | 7,561 | 1,141 |
| B200 | Candidate | 7,561 | 1,154 |

The fp64 energy-only radial kernel timings from the final three profiled calls were A100 baseline 4093 µs, A100 candidate 2311 µs, B200 baseline 875 µs, B200 candidate 647 µs.

## Method

Use the [same fcc fixtures](cuda-quintic-search.md) and four OpenMP threads
with one BLAS thread. Set `TM_CUDA_QUINTIC=1` before loading for the
quintic measurements. Alternate energy-only and EFS calls on the same
model, including changed and repeated positions. Time both modes separately
with 15 warm-ups and three rounds of 32 moving frames. Use the median
of the three round medians, twice for each independent binary in
baseline, candidate, candidate, baseline order. For the basis measurements,
leave table selection automatic. Use `bench.compare_native` geometries
and resident graphs with 0.012 Å skin. Take four rounds of 64 moving
frames for the 5,000-atom cases after 20 warm-ups. Profile kernels separately.

For the small graph checks use `bench.suite` with structure repeat 5,
fp32 and fp64, E and EFS outputs, 320 warm-ups and 25 samples of
24 iterations. Compare the two builds with the 3% threshold.
The individual rollback switches are `TM_REX_VALUES=0`,
`TM_CUDA_QUINTIC_WIDE=0` and `TM_SM80_BASIS_STRIPE=0`.
