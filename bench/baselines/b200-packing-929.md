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

The [60 paired measurements](b200-matrix-929.csv) use #940 at `23969fec`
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
