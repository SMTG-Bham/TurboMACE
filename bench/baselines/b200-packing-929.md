# B200 angular packing and matched single-call comparisons

On 16 December 2026, moving MP-0 medium structures on Baskerville benefited
from packing on the three larger systems. Small systems saw little change or
a slowdown. Keep packing disabled by default. All jobs used shared nodes,
so these are screening measurements. Repeat the timing gate on idle hardware.

## Packing with the original checkpoint

MP-0 medium has 38 live channels across the three angular blocks of the
first projection after conversion to float32. The corresponding union is
128 for MPA-0 and OMAT-0. Set `TM_PACK_ANGULAR=1` before loading on SM100.
The weights in the original program remain unchanged.

Job 1016575 measured each of the six orderings of default, packed and
experimental Symmetrix 0.3.1 on the same GPU. Each round used 30 warm-ups
and 96 timed calls through 4,096 atoms or 32 above. The table shows
medians of round medians in µs. Each call requests energy, forces and
stress or the equivalent virial. Native uses a resident TurboMACE graph
and the public Symmetrix evaluator. ASE uses both calculators directly.
Frame offsets are uniform within ±0.003 Å of the same displaced structure.

| Interface | Case | Default | Packed | Symmetrix | Saved vs default | Saved vs Symmetrix |
|---|---|---:|---:|---:|---:|---:|
| Native | Si 64 | 112.18 | 113.00 | 160.45 | −0.73% | 29.57% |
| Native | Si 512 | 168.87 | 168.80 | 297.84 | 0.04% | 43.33% |
| Native | Si 4096 | 638.32 | 625.79 | 1434.87 | 1.96% | 56.39% |
| Native | Si 32768 | 3787.48 | 3627.72 | 9919.80 | 4.22% | 63.43% |
| Native | BaTiO₃ 20480 | 3611.25 | 3327.38 | 8873.04 | 7.86% | 62.50% |
| ASE | Si 64 | 144.54 | 147.46 | 197.86 | −2.02% | 25.47% |
| ASE | Si 512 | 205.17 | 205.48 | 337.11 | −0.15% | 39.05% |
| ASE | Si 4096 | 687.88 | 672.63 | 1497.46 | 2.22% | 55.08% |
| ASE | Si 32768 | 3971.85 | 3814.80 | 10177.68 | 3.95% | 62.52% |
| ASE | BaTiO₃ 20480 | 3795.87 | 3513.38 | 9046.01 | 7.44% | 61.16% |

In a separate comparison to #940 (job 1016557), Si 32768 went from
3.920 to 3.744 ms and 8.35 to 8.74 million atom-steps/s. BaTiO₃ went
from 3.829 to 3.513 ms and 5.34 to 5.82 million atom-steps/s. Peak
process RSS went from 1.468 to 1.469 GB. Peak Torch-tracked device
allocation was 112.37 MB for both, excluding native allocations.
Profiling showed linear kernel time falling from 832 to 548 µs on BaTiO₃.
Job 1016559 passed all three `bench.suite compare` cases. Changes in
elapsed time were +1.36% for Si 512, −3.36% for Si 4096 and −4.28% for
SrTiO₃ 8640. Job 1016558 checked 192 perturbed and strained frames over
three models. Maximum differences from full TurboMACE fp64 were
1.58e-7 eV/atom, 7.77e-6 eV/Å and 5.80e-8 eV/Å³.

## Mixed precision and sparse symmetric contraction

Jobs 1016639 and 1016640 compared the extended implementation with the
previous build using the same packing switch. The old switch applied
only to fp32. The new version extends packing to mixed precision and
skips products with zero angular factors in eligible contracting layers.
Backward still evaluates terms with exactly one angular factor.

Seven alternating rounds used 30 warm-ups and 64 timed frames through
4,096 atoms or 32 frames on the two larger systems. The table shows
paired median ASE call times in µs on shared B200 nodes.

| Case | Previous fp32 | Updated fp32 | Previous mixed | Updated mixed |
| --- | ---: | ---: | ---: | ---: |
| Si 512 | 206.47 | 207.16 | 219.12 | 219.58 |
| Si 4096 | 676.76 | 669.47 | 621.01 | 606.27 |
| Si 32768 | 3763.88 | 3713.16 | 3545.02 | 3417.58 |
| BaTiO₃ 20480 | 3548.14 | 3504.66 | 3387.01 | 3243.25 |

On Si 32768, symmetric contraction time went from 295 to 229 µs in
fp32 and 297 to 231 µs in mixed precision. Throughput rose from 8.69
to 8.81 and 9.23 to 9.58 million atom-steps/s. Across the four cases,
peak host RSS went from 1.406 to 1.413 GB in fp32 and 1.490 to 1.414 GB
in mixed. The peak allocation tracked by Torch was 112.21 MB in all four
arms and excludes native allocations.

Jobs 1016659 and 1016660 tested 192 moving and strained frames per
precision across MP-0, MPA-0 and OMAT-0. Peak differences from TurboMACE
fp64 were 1.59e-7 eV/atom, 7.85e-6 eV/Å and 5.83e-8 eV/Å³ for fp32 and
5.66e-7 eV/atom, 6.72e-6 eV/Å and 1.95e-7 eV/Å³ for mixed precision.
Job 1016655 passed three fp32 bench.suite comparisons. Wall times fell
0.40% on Si 512, 0.47% on Si 4096 and 4.20% on SrTiO₃ 8640.
These timings require confirmation on an otherwise idle B200.

## Separate fp64 research export

`python -m bench.approximate_angular_projection original.tmace research.tmace`
removed eight paths from the tested MP-0 export. Its largest omitted
coefficient was 4.55e-97 or smaller. The guard bounds the local contraction
in real arithmetic. It gives no global bound on energy or derivatives.
The exporter rejected MPA-0 and OMAT-0. On the five MP-0 cases the
approximate model saved a median 62.90% native and 61.87% ASE against
experimental Symmetrix (job 1016497). The largest force difference against
mace-torch was 6.04e-7 eV/Å. Nine extra frames of liquid aluminium, alloy
and amorphous silica showed a maximum force change of 3.11e-15 eV/Å
relative to the original export. Keep the original checkpoint as a control.

## Broader moving inputs

The [60 paired measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-matrix-929.csv) use #940 at `23969fec`
with ordinary exports. Neither of the new MP-0 options applies to these
models. Values are median percentage wall time saved across precisions.
Use [the benchmark instructions](../README.md#warm-cuda-calls-against-a-matching-symmetrix-export)
with matched 1,024-point exports. The upstream experimental comparison
uses fp32, mixed and fp64. [XL](https://github.com/bonan-group/symmetrix-xl/tree/767ebb65858c07d500e82e31a1dd633be212e4ba)
uses ASE fp32 and fp64 on CUDA SM100. No mixed or native XL result is inferred.

| Model | Moving input | Experimental native | Experimental ASE | XL default ASE | XL staged ASE |
|---|---|---:|---:|---:|---:|
| MPA-0 | Si 512 | 14.5 | 13.6 | 78.5 | 63.0 |
| MPA-0 | Liquid Al 4000 | 5.2 | 4.8 | 72.6 | 37.6 |
| MPA-0 | CoCrFeMnNi 4000 | 10.2 | 10.1 | 70.0 | 36.4 |
| MPA-0 | Amorphous SiO₂ 6144 | 11.3 | 10.4 | 75.5 | 38.5 |
| OMAT-0 | SrTiO₃ 5000 | 13.2 | 12.3 | 73.1 | 37.8 |
| OMAT-0 | SrTiO₃ 40000 | 12.7 | 12.8 | 73.3 | 30.6 |

Jobs 1016523, 1016524, 1016550 and 1016551 used the same seed-zero
offsets as the MP-0 comparison, applied to individual snapshots.
The timing excludes initialisation and represents warm calls on changed
coordinates. It does not measure trajectory integration. XL reported a
Kokkos finalisation error at process exit after writing the timed results.

The CSV records maximum absolute errors in eV/atom, eV/Å and eV/Å³.
The optional checkpoint check used float64 mace-torch on three frames.
For SrTiO₃ 40000 the GPU reference exceeded memory, so jobs 1016576
and 1016577 used one CPU reference frame for all modes. All pairs and
both engines passed the screening limits of 5e-5, 1e-3 and 1e-4 in
those units. These limits do not replace the engine qualification tests.

## Combined B200 validation, 16 December 2026

[All 60 moving-structure comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-joint-929.csv) are from
Baskerville job array 1016680. Each comparison timed the same build with
angular packing disabled and enabled against experimental Symmetrix 0.3.1
(`MACEFoundation`). Only MP-0 medium fp32 and mixed qualified for packing.
MPA-0 and fp64 ran the fallback. The approximate exporter was unused.

Native calls use the TurboMACE resident graph and the Symmetrix evaluator.
ASE calls request energy, forces and stress from each calculator. We
perturbed every coordinate by up to 0.003 Å with seed zero. These are
warm single calls with changing coordinates, excluding initialisation and
MD integration. Each of six execution orders used 30 warm-ups followed by
96 calls through 4096 atoms or 32 calls above that size. The CSV gives
the median of round medians in µs and savings as 100 × (1 − TM / reference).
The incremental column uses the unpacked TurboMACE time as reference.

| Scope | Cases | Median savings, default | Median savings, packing enabled | Cases saving ≥50% in either run |
| --- | ---: | ---: | ---: | ---: |
| Native | 30 | 16.26% | 16.48% | 6 |
| ASE | 30 | 15.87% | 16.05% | 6 |

TurboMACE was faster on all 60 comparisons in both runs. Only MP-0 medium
fp32 and mixed on Si 4096, Si 32768 and BaTiO₃ 20480 reached 50%.
Across nine frames per case, maximum differences with packing enabled
relative to full TurboMACE fp64 were 1.97e-7 eV/atom, 7.06e-6 eV/Å and
4.13e-8 eV/Å³. The maximum force-component difference relative to packing
disabled at matching precision was 4.30e-6 eV/Å. The CSV uses these units
for E, F and S respectively. This screening used TurboMACE as the reference.

Job 1016678 compared the preceding build (c49f3930) and the combined
build with packing enabled on both, using MP-0 medium and `bench.suite compare`.

| Scope | System | Precision | Previous µs | Combined µs |
| --- | --- | --- | ---: | ---: |
| ASE | Si 64 | fp32 | 165.22 | 157.45 |
| ASE | Si 512 | fp32 | 236.78 | 234.03 |
| ASE | Si 64 | fp64 | 206.13 | 202.11 |
| ASE | Si 512 | fp64 | 475.50 | 465.20 |
| End to end | Si 4096 | fp32 | 1484.54 | 1467.68 |
| End to end | SrTiO₃ 8640 | fp32 | 4307.56 | 4312.35 |

Si 64 fp32 improved from 387,363 to 406,466 atom-steps/s. Peak worker RSS
for that case went from 1139.31 to 1025.83 MB. Across cases including
validation, peak process RSS went from 3.363 to 3.373 GB. Peak Torch-tracked
GPU allocation stayed at 14.24 MB and excludes native allocations. All six
comparisons passed the 3% gate. These shared-node measurements are indicative.
