# Skipping zero angular projections in CUDA inference

Baskerville B200, 16 December 2026. This study covers #929 on top of
#939 at `02d728e4`. The same CUDA extension ran in both arms. The
Python loader builds a smaller program for eligible CUDA float32
and mixed models. The original export stays intact.

In the MP-0 medium export, all eight angular projection matrices after
the second convolution round to zero in float32. Removing the corresponding
convolution outputs reduces the components per channel from 40 to 2.
The scalar contraction retains only products of scalar components. The
MPA-0 export has live angular weights. The fp64 loader keeps the full
program because the MP-0 weights are nonzero in double precision.

## Wall time against experimental Symmetrix

Jobs 1016307 and 1016322 each ran the complete matrix on an exclusive node.
Each pair used one B200. Use Symmetrix 0.3.1 experimental MACEFoundation
with matching precision, and default TurboMACE settings.
The savings are 100 × (1 − TurboMACE time / Symmetrix time) per case.
The median weights each case equally. The 50% target across the matrix
remains open.

| Interface | Cases | Median saved | Repeat | At least 50% in both | Faster in both |
|---|---:|---:|---:|---:|---:|
| Native | All | 16.79% | 17.48% | 6/30 | 30/30 |
| Native | MP-0 fp32 and mixed | 55.42% | 55.50% | 6/10 | 10/10 |
| ASE | All | 14.87% | 14.71% | 6/30 | 30/30 |
| ASE | MP-0 fp32 and mixed | 53.28% | 53.34% | 6/10 | 10/10 |

Use the [same fixtures as the tensor-core study](b200-tensor-929.md#method-and-scope).
Generate independent displacements up to ±0.003 Å with seed 0 from each
reference geometry. No static symmetry shortcut, trajectory prediction or
approximate dynamics is involved. The MP-0 medium and MPA-0 exports have
SHA-256 prefixes `da2a718a5b53` and `786188bd8740`, respectively.

- Native measures `compute_graph` with updated positions on a resident
  graph (0.012 Å skin) against the public `evaluator.compute`. Both return
  host energy, forces and virial. Exclude graph setup. Alternate order over
  five rounds through 4096 atoms and three beyond. Use 30 warm-ups per
  round, then the median of round medians over 100 calls for Si64 and
  Si512 or 32 otherwise.
- ASE measures `calculate` with energy, forces, stress and the calculators'
  own neighbour policies. Use 30 warm-ups and the median of four
  alternating synchronised means of 96 calls through 4096 atoms or 32
  beyond. Neither comparison measures startup or plain `compute(atoms)`.

The tables show microseconds per call in the first job. The repeat column
shows savings in the second job. The final column comes from job 1016308,
a separate comparison to #939 with six alternating pairs of timed batches.
Negative savings indicate a slower run.

### Native

| Model | Precision | Structure | TurboMACE | Symmetrix | Saved | Repeat | Saved vs #939 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | si64 | 114.37 | 161.62 | 29.23% | 28.86% | 12.46% |
| MP-0 | fp32 | si512 | 168.70 | 297.49 | 43.29% | 43.46% | 29.92% |
| MP-0 | fp32 | si4096 | 639.13 | 1435.37 | 55.47% | 55.50% | 46.43% |
| MP-0 | fp32 | bto20480 | 3630.18 | 8867.12 | 59.06% | 59.09% | 49.51% |
| MP-0 | fp32 | si32768 | 3766.38 | 9915.17 | 62.01% | 62.02% | 53.71% |
| MP-0 | mixed | si64 | 116.58 | 166.03 | 29.78% | 29.64% | 14.75% |
| MP-0 | mixed | si512 | 178.96 | 299.37 | 40.22% | 40.25% | 24.75% |
| MP-0 | mixed | si4096 | 548.67 | 1229.40 | 55.37% | 55.50% | 47.34% |
| MP-0 | mixed | bto20480 | 3197.83 | 7782.06 | 58.91% | 58.97% | 51.22% |
| MP-0 | mixed | si32768 | 3390.21 | 8814.62 | 61.54% | 61.58% | 53.87% |
| MP-0 | fp64 | si64 | 158.58 | 211.36 | 24.97% | 24.67% | 0.73% |
| MP-0 | fp64 | si512 | 390.63 | 469.70 | 16.84% | 16.89% | -0.41% |
| MP-0 | fp64 | si4096 | 2085.63 | 2369.74 | 11.99% | 11.99% | -0.11% |
| MP-0 | fp64 | bto20480 | 13722.87 | 15586.72 | 11.96% | 12.09% | 0.02% |
| MP-0 | fp64 | si32768 | 15592.24 | 17519.91 | 11.00% | 10.96% | -0.02% |
| MPA-0 | fp32 | si64 | 138.68 | 164.49 | 15.69% | 15.27% | -1.05% |
| MPA-0 | fp32 | si512 | 255.78 | 299.40 | 14.57% | 14.82% | 0.43% |
| MPA-0 | fp32 | si4096 | 1222.58 | 1436.08 | 14.87% | 15.22% | 0.11% |
| MPA-0 | fp32 | bto20480 | 7333.78 | 8896.37 | 17.56% | 17.70% | 0.13% |
| MPA-0 | fp32 | si32768 | 8332.69 | 9981.76 | 16.52% | 17.36% | 0.04% |
| MPA-0 | mixed | si64 | 143.14 | 174.79 | 18.11% | 17.61% | -0.92% |
| MPA-0 | mixed | si512 | 250.56 | 300.98 | 16.75% | 17.63% | 0.66% |
| MPA-0 | mixed | si4096 | 1083.48 | 1229.34 | 11.86% | 12.08% | 0.27% |
| MPA-0 | mixed | bto20480 | 6685.80 | 7808.03 | 14.37% | 13.75% | -0.14% |
| MPA-0 | mixed | si32768 | 7495.63 | 8823.09 | 15.05% | 14.08% | 0.04% |
| MPA-0 | fp64 | si64 | 173.34 | 215.06 | 19.40% | 19.45% | -0.24% |
| MPA-0 | fp64 | si512 | 408.91 | 473.88 | 13.71% | 13.86% | -0.49% |
| MPA-0 | fp64 | si4096 | 2118.51 | 2373.73 | 10.75% | 10.65% | 0.07% |
| MPA-0 | fp64 | bto20480 | 14177.65 | 15657.59 | 9.45% | 9.98% | -0.07% |
| MPA-0 | fp64 | si32768 | 16171.68 | 17655.82 | 8.41% | 8.78% | 0.02% |

### ASE

| Model | Precision | Structure | TurboMACE | Symmetrix | Saved | Repeat | Saved vs #939 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | si64 | 151.37 | 197.60 | 23.40% | 23.14% | 7.20% |
| MP-0 | fp32 | si512 | 205.41 | 339.96 | 39.58% | 39.22% | 25.85% |
| MP-0 | fp32 | si4096 | 688.85 | 1495.74 | 53.95% | 54.04% | 44.42% |
| MP-0 | fp32 | bto20480 | 3837.28 | 9044.66 | 57.57% | 57.58% | 48.10% |
| MP-0 | fp32 | si32768 | 3976.02 | 10193.94 | 61.00% | 60.98% | 52.31% |
| MP-0 | mixed | si64 | 154.70 | 200.83 | 22.97% | 24.71% | 9.04% |
| MP-0 | mixed | si512 | 212.47 | 340.21 | 37.55% | 37.81% | 20.51% |
| MP-0 | mixed | si4096 | 612.75 | 1293.26 | 52.62% | 52.64% | 45.23% |
| MP-0 | mixed | bto20480 | 3399.03 | 7959.94 | 57.30% | 57.37% | 49.81% |
| MP-0 | mixed | si32768 | 3585.20 | 9056.78 | 60.41% | 60.45% | 52.54% |
| MP-0 | fp64 | si64 | 199.80 | 246.68 | 19.00% | 19.05% | -0.43% |
| MP-0 | fp64 | si512 | 474.13 | 510.75 | 7.17% | 7.00% | -0.34% |
| MP-0 | fp64 | si4096 | 2130.87 | 2428.80 | 12.27% | 12.53% | 0.00% |
| MP-0 | fp64 | bto20480 | 13899.47 | 15774.03 | 11.88% | 11.91% | 0.01% |
| MP-0 | fp64 | si32768 | 15828.13 | 17776.98 | 10.96% | 11.00% | 0.01% |
| MPA-0 | fp32 | si64 | 189.06 | 199.93 | 5.43% | 5.20% | 0.55% |
| MPA-0 | fp32 | si512 | 325.07 | 339.01 | 4.11% | 4.24% | 0.15% |
| MPA-0 | fp32 | si4096 | 1269.54 | 1498.02 | 15.25% | 15.52% | 0.14% |
| MPA-0 | fp32 | bto20480 | 7539.22 | 9079.37 | 16.96% | 16.93% | 0.08% |
| MPA-0 | fp32 | si32768 | 8506.82 | 10227.57 | 16.82% | 16.77% | -0.02% |
| MPA-0 | mixed | si64 | 187.46 | 209.27 | 10.42% | 8.24% | -0.87% |
| MPA-0 | mixed | si512 | 333.77 | 342.12 | 2.44% | 2.08% | -1.95% |
| MPA-0 | mixed | si4096 | 1142.69 | 1292.84 | 11.61% | 11.40% | -0.12% |
| MPA-0 | mixed | bto20480 | 6878.84 | 7954.66 | 13.52% | 13.50% | 0.13% |
| MPA-0 | mixed | si32768 | 7673.41 | 9031.06 | 15.03% | 15.01% | 0.03% |
| MPA-0 | fp64 | si64 | 213.87 | 250.76 | 14.71% | 14.41% | 0.24% |
| MPA-0 | fp64 | si512 | 491.19 | 517.82 | 5.14% | 4.73% | -0.14% |
| MPA-0 | fp64 | si4096 | 2167.77 | 2434.96 | 10.97% | 10.85% | -0.04% |
| MPA-0 | fp64 | bto20480 | 14161.97 | 15805.69 | 10.40% | 9.79% | -0.00% |
| MPA-0 | fp64 | si32768 | 16189.48 | 17807.88 | 9.09% | 8.74% | -0.08% |

## Where the time went

Job 1016308 also sampled CUDA kernel times on 12 separate calls per case.
The table shows selected Si32768 native kernel sums in microseconds.
Profiling and wall timing were separate.

| Model | Precision | Forward before | After | Receiver before | After |
|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 1560.4 | 785.5 | 2998.8 | 991.4 |
| MP-0 | mixed | 1560.6 | 600.7 | 2997.3 | 993.3 |
| MP-0 | fp64 | 3503.7 | 3504.8 | 6278.0 | 6279.0 |
| MPA-0 | fp32 | 1631.0 | 1631.7 | 2988.5 | 2988.0 |
| MPA-0 | mixed | 1645.2 | 1650.3 | 3011.2 | 3018.0 |
| MPA-0 | fp64 | 3701.5 | 3707.1 | 6470.8 | 6485.0 |

## Regression checks

Job 1016321 ran the program-model benchmark suite with mixed support on
one exclusive B200 node. The report records `controlled=false`. The first
suite invocation rejected the mixed label, so this job repeated every
case with the mixed-capable benchmark harness used for #939.
All nine `python -m bench.suite compare` checks passed the 3% gate.
The Si cases have 512 and 4096 atoms. The perovskite has 8640 atoms.
Wall times are milliseconds, throughput is atom-steps/s, and memory is MiB.
RSS is peak process memory including validation. GPU usage is the device
snapshot after timing, which does not measure peak native allocation.

| MP-0 case | Before | After | Saved | Before atom-steps/s | After | Peak RSS before | After | GPU before | After |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mpsi4-fp32 | 0.235449 | 0.156629 | 33.48% | 2174564 | 3268876 | 1052.6 | 1051.8 | 955.7 | 941.7 |
| mpsto12-fp32 | 3.48976 | 1.706668 | 51.09% | 2475815 | 5062495 | 3204.1 | 3203.4 | 1649.7 | 1461.7 |
| mpsi4-fp64 | 0.382382 | 0.382645 | -0.07% | 1338974 | 1338055 | 1017.5 | 1017.9 | 1203.7 | 1203.7 |
| mpsto12-fp64 | 6.16872 | 6.169274 | -0.01% | 1400615 | 1400489 | 3168.4 | 3165.8 | 2453.7 | 2453.7 |
| mpsi4-mixed | 0.233374 | 0.169029 | 27.57% | 2193908 | 3029064 | 1179.8 | 1052.8 | 1111.7 | 1097.7 |
| mpsto12-mixed | 2.974511 | 1.445693 | 51.40% | 2904679 | 5976372 | 3203.0 | 3204.3 | 1807.7 | 1617.7 |
| mpsi8-fp32 | 1.148391 | 0.600859 | 47.68% | 3566731 | 6816902 | 1778.3 | 1776.5 | 1213.7 | 1121.7 |
| mpsi8-fp64 | 2.038512 | 2.038126 | 0.02% | 2009309 | 2009689 | 1740.1 | 1741.1 | 1669.7 | 1669.7 |
| mpsi8-mixed | 1.023693 | 0.525262 | 48.69% | 4001198 | 7798019 | 1901.7 | 1859.4 | 1369.7 | 1277.7 |

## Numerical checks

Maximum absolute errors are per atom for energy (eV), per Cartesian
component for forces (eV/Å), and per stress component (eV/Å³).
The #939 comparison uses four frames per case on both interfaces.
The fp64 exact-radial control is a separate TurboMACE run on four fresh
frames per case (job 1016309). It includes spline and precision errors.

| Reference | Precision | Energy | Force | Stress |
|---|---:|---:|---:|---:|
| #939 | fp32 | 1.18e-08 | 1.71e-06 | 1.46e-09 |
| #939 | mixed | 8.46e-09 | 1.5e-06 | 2.54e-09 |
| #939 | fp64 | 0 | 2.78e-15 | 6.94e-18 |
| fp64 exact radial | fp32 | 1.19e-07 | 6.35e-06 | 1.18e-08 |
| fp64 exact radial | mixed | 1.95e-07 | 5.35e-06 | 4.44e-08 |
| fp64 exact radial | fp64 | 5.9e-10 | 6.56e-07 | 1.66e-09 |

The CUDA tests include a surviving float32 subnormal, a second consumer,
nonstandard path order, save and reload, and comparison to unpruned MP-0.
Job 1016324 passed 66 tests and skipped one. Job 1016325 compared 48 more
moving frames against #939 with both spline and exact radial networks.

A separate same-build check of the #939 fp64 basis derivative compared
automatic dispatch with `TM_CONV_BASIS_J=1` on 160 frames (job 1016278).
Both models covered Si4096, Si32768, BaTiO₃, strained Si, and Si with a
vacancy and carbon substitutions. Energy was unchanged. The largest
force and stress differences were 4.33 × 10⁻¹⁵ eV/Å and 6.94 × 10⁻¹⁸
eV/Å³. The double-precision reduction can change summation order.
