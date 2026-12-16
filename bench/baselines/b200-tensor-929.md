# B200 convolution and split linear products

Baskerville, 16 December 2026. Issue #929, measured against #934 at
`efa1392f` and Symmetrix 0.3.1 experimental MACEFoundation. The 50% target
remains open. Every entry below is a warm call on changing coordinates.

## Median wall time saved

| TurboMACE | Symmetrix | Cases per interface | Native | ASE |
|---|---|---:|---:|---:|
| Default, three precisions | Matching precision | 30 | 16.08% | 12.83% |
| Default fp32 | fp32 | 10 | 17.09% | 16.14% |
| Default mixed | Mixed | 10 | 16.42% | 13.25% |
| Default fp64 | fp64 | 10 | 12.01% | 10.96% |
| fp32 with `TM_LIN_TC=3` | fp32 | 10 | 20.64% | 20.72% |
| fp32 with `TM_LIN_TC=3` | Mixed | 10 | 13.40% | 10.56% |

The last row deliberately compares different arithmetic. The opt-in
uses split-fp16 inputs and fp32 accumulation in eligible linear layers.
All ten fp32 cases include the option, but only six have more than
1,024 atoms. The four smaller cases measure fallback performance.

The independent six-round comparison against #934 (job 1016253)
found median savings of 0.78% native and 0.48% ASE for the defaults.
The opt-in saved 6.95% native and 6.49% ASE on the six eligible fp32 cases.
Small regressions occurred, with worst individual paired median slowdowns
of 0.95% at defaults and 1.21% including the opt-in. Stalls count in
the paired round means.

## Method and scope

Job 1016252 used the [same five fixtures and timings as #934](b200-929.md#method)
on an exclusive B200 node, with one GPU per model and precision combination.
Use the same exports for MP-0 medium and MPA-0. Starting from the reference
structures in `bench.compare_native`, perturb each coordinate independently
by up to 0.003 Å using NumPy seed 0. No static crystal shortcut or
approximate dynamics is involved. Calculate 100 × (1 − TM / Symmetrix)
per case, then take the median across cases.

- Native calls use the resident TurboMACE graph (skin 0.012 Å) with
  position updates and the public Symmetrix evaluator at its defaults.
  Both return energy, forces and virial. Graph creation is excluded.
  Use 30 warm-ups per round and the median of round medians.
- ASE calls use both calculators with default neighbour policies and
  energy, forces and stress. Use 30 warm-ups after three preflight calls,
  then the median of four alternating synchronised round means. Neither
  interface measures first-call startup or plain `compute(atoms)`.

## Timings in microseconds per call

The final columns are the paired improvements against #934 from the
separate run. Negative values mean slower. The cross-precision rerun
uses new Symmetrix and TurboMACE timings, with the same #934 comparison
as the fp32 rerun.

### Default precision pairs

| Model | TM precision | Structure | TM native | Sym native | Saved | TM ASE | Sym ASE | Saved | vs #934 native | vs #934 ASE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | Si 64 | 130.48 | 161.33 | 19.13% | 166.66 | 197.37 | 15.56% | 0.32% | 0.45% |
| MP-0 | fp32 | Si 512 | 247.24 | 298.02 | 17.04% | 310.01 | 340.92 | 9.07% | 1.06% | 0.70% |
| MP-0 | fp32 | Si 4096 | 1189.83 | 1435.77 | 17.13% | 1235.28 | 1492.81 | 17.25% | 0.70% | 0.54% |
| MP-0 | fp32 | BaTiO₃ 20480 | 7171.40 | 8862.64 | 19.08% | 7374.68 | 9034.02 | 18.37% | 0.80% | 0.72% |
| MP-0 | fp32 | Si 32768 | 8142.68 | 9965.17 | 18.29% | 8347.71 | 10191.05 | 18.09% | 0.82% | 0.68% |
| MP-0 | mixed | Si 64 | 136.93 | 165.77 | 17.40% | 175.50 | 201.84 | 13.05% | 0.77% | -0.31% |
| MP-0 | mixed | Si 512 | 244.37 | 301.17 | 18.86% | 317.81 | 342.11 | 7.10% | 0.33% | -0.25% |
| MP-0 | mixed | Si 4096 | 1051.35 | 1232.66 | 14.71% | 1115.91 | 1289.37 | 13.45% | 0.92% | 0.63% |
| MP-0 | mixed | BaTiO₃ 20480 | 6557.60 | 7811.26 | 16.05% | 6755.80 | 7960.70 | 15.14% | 0.85% | 0.75% |
| MP-0 | mixed | Si 32768 | 7358.14 | 8845.09 | 16.81% | 7554.83 | 9054.59 | 16.56% | 0.87% | 0.76% |
| MP-0 | fp64 | Si 64 | 158.61 | 210.94 | 24.81% | 199.83 | 246.64 | 18.98% | 0.78% | 0.27% |
| MP-0 | fp64 | Si 512 | 390.69 | 469.45 | 16.78% | 474.95 | 510.23 | 6.91% | -0.30% | 0.34% |
| MP-0 | fp64 | Si 4096 | 2085.97 | 2370.59 | 12.01% | 2126.25 | 2433.13 | 12.61% | 1.19% | 1.20% |
| MP-0 | fp64 | BaTiO₃ 20480 | 13734.14 | 15608.26 | 12.01% | 13896.63 | 15769.28 | 11.88% | 0.86% | 0.88% |
| MP-0 | fp64 | Si 32768 | 15602.97 | 17537.63 | 11.03% | 15842.90 | 17786.74 | 10.93% | -0.02% | -0.01% |
| MPA-0 | fp32 | Si 64 | 138.99 | 164.58 | 15.55% | 188.10 | 200.42 | 6.15% | -0.95% | 0.05% |
| MPA-0 | fp32 | Si 512 | 255.76 | 299.45 | 14.59% | 322.40 | 340.06 | 5.19% | 1.06% | 0.29% |
| MPA-0 | fp32 | Si 4096 | 1222.09 | 1436.61 | 14.93% | 1266.91 | 1494.93 | 15.25% | 0.72% | 0.46% |
| MPA-0 | fp32 | BaTiO₃ 20480 | 7380.45 | 8918.43 | 17.24% | 7536.76 | 9063.59 | 16.85% | 0.74% | 0.68% |
| MPA-0 | fp32 | Si 32768 | 8354.64 | 9960.00 | 16.12% | 8501.15 | 10207.25 | 16.71% | 0.82% | 0.49% |
| MPA-0 | mixed | Si 64 | 142.96 | 174.24 | 17.96% | 189.16 | 211.48 | 10.55% | -0.60% | -0.11% |
| MPA-0 | mixed | Si 512 | 250.09 | 300.54 | 16.79% | 334.81 | 343.90 | 2.64% | 0.93% | -0.92% |
| MPA-0 | mixed | Si 4096 | 1083.13 | 1229.84 | 11.93% | 1145.28 | 1295.22 | 11.58% | 0.42% | 0.31% |
| MPA-0 | mixed | BaTiO₃ 20480 | 6695.83 | 7788.57 | 14.03% | 6887.23 | 7967.53 | 13.56% | 0.82% | 0.77% |
| MPA-0 | mixed | Si 32768 | 7503.41 | 8794.50 | 14.68% | 7686.11 | 9051.65 | 15.09% | 0.73% | 0.57% |
| MPA-0 | fp64 | Si 64 | 173.13 | 215.01 | 19.48% | 213.35 | 250.19 | 14.72% | -0.12% | -0.48% |
| MPA-0 | fp64 | Si 512 | 408.77 | 474.51 | 13.85% | 490.89 | 517.54 | 5.15% | 0.14% | 0.17% |
| MPA-0 | fp64 | Si 4096 | 2120.64 | 2373.04 | 10.64% | 2166.50 | 2434.23 | 11.00% | 1.25% | 1.23% |
| MPA-0 | fp64 | BaTiO₃ 20480 | 14207.38 | 15741.56 | 9.75% | 14219.45 | 15817.60 | 10.10% | 0.89% | 1.24% |
| MPA-0 | fp64 | Si 32768 | 16201.50 | 17785.57 | 8.91% | 16274.02 | 17871.29 | 8.94% | -0.01% | -0.14% |

### Optional split linears versus fp32

| Model | TM precision | Structure | TM native | Sym native | Saved | TM ASE | Sym ASE | Saved | vs #934 native | vs #934 ASE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | Si 64 | 129.99 | 161.31 | 19.42% | 167.22 | 197.09 | 15.15% | 0.39% | -0.05% |
| MP-0 | fp32 | Si 512 | 246.07 | 297.08 | 17.17% | 310.16 | 337.96 | 8.22% | 0.51% | 0.53% |
| MP-0 | fp32 | Si 4096 | 1114.22 | 1436.22 | 22.42% | 1157.61 | 1495.05 | 22.57% | 6.94% | 7.03% |
| MP-0 | fp32 | BaTiO₃ 20480 | 6794.39 | 8867.75 | 23.38% | 6998.53 | 9038.47 | 22.57% | 5.99% | 5.79% |
| MP-0 | fp32 | Si 32768 | 7527.09 | 9903.18 | 23.99% | 7730.80 | 10202.36 | 24.23% | 8.32% | 8.00% |
| MPA-0 | fp32 | Si 64 | 138.34 | 164.65 | 15.98% | 190.41 | 198.02 | 3.84% | -1.20% | -1.06% |
| MPA-0 | fp32 | Si 512 | 255.53 | 298.79 | 14.48% | 323.10 | 339.49 | 4.83% | 0.92% | -0.02% |
| MPA-0 | fp32 | Si 4096 | 1145.70 | 1437.67 | 20.31% | 1190.60 | 1496.14 | 20.42% | 6.97% | 6.25% |
| MPA-0 | fp32 | BaTiO₃ 20480 | 7026.93 | 8891.02 | 20.97% | 7158.50 | 9064.09 | 21.02% | 5.30% | 5.07% |
| MPA-0 | fp32 | Si 32768 | 7826.94 | 9919.43 | 21.09% | 7890.79 | 10216.76 | 22.77% | 6.97% | 6.74% |

### Optional split linears versus mixed

| Model | TM precision | Structure | TM native | Sym native | Saved | TM ASE | Sym ASE | Saved | vs #934 native | vs #934 ASE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | Si 64 | 131.16 | 167.27 | 21.58% | 167.31 | 201.99 | 17.17% | 0.39% | -0.05% |
| MP-0 | fp32 | Si 512 | 246.96 | 299.63 | 17.58% | 310.68 | 340.64 | 8.79% | 0.51% | 0.53% |
| MP-0 | fp32 | Si 4096 | 1114.95 | 1229.58 | 9.32% | 1156.38 | 1292.25 | 10.51% | 6.94% | 7.03% |
| MP-0 | fp32 | BaTiO₃ 20480 | 6796.40 | 7775.77 | 12.60% | 6999.82 | 7967.86 | 12.15% | 5.99% | 5.79% |
| MP-0 | fp32 | Si 32768 | 7528.40 | 8774.61 | 14.20% | 7725.15 | 8957.51 | 13.76% | 8.32% | 8.00% |
| MPA-0 | fp32 | Si 64 | 138.87 | 174.88 | 20.59% | 187.48 | 209.71 | 10.60% | -1.20% | -1.06% |
| MPA-0 | fp32 | Si 512 | 255.87 | 301.26 | 15.07% | 324.03 | 344.25 | 5.88% | 0.92% | -0.02% |
| MPA-0 | fp32 | Si 4096 | 1144.35 | 1232.49 | 7.15% | 1191.06 | 1298.85 | 8.30% | 6.97% | 6.25% |
| MPA-0 | fp32 | BaTiO₃ 20480 | 7004.64 | 7803.74 | 10.24% | 7150.77 | 7988.80 | 10.49% | 5.30% | 5.07% |
| MPA-0 | fp32 | Si 32768 | 7783.16 | 8784.60 | 11.40% | 7874.87 | 9071.41 | 13.19% | 6.97% | 6.74% |

## Accuracy

Job 1016256 used four additional displaced frames per case with seed
553 and compared against TurboMACE fp64 with exact radial evaluation.
This checks the inference changes against an internal reference.
All 30 default and ten opt-in cases passed. Maximum absolute errors
are rounded up.

| Mode | eV/atom | Force component, eV/Å | Stress component, eV/Å³ |
|---|---:|---:|---:|
| Default | 1.95e-7 | 6.58e-6 | 4.47e-8 |
| Opt-in | 1.20e-7 | 6.94e-6 | 1.17e-8 |

These maxima cover different sets of precisions. The split product
omits the residual-by-residual term. For stress-sensitive workloads,
validate on representative structures before enabling the option.

## Regression checks

All 18 comparisons passed the 3% gate. Each row shows #934 → candidate
on the same hardware. Job 1016257 used the same nine MPA-0 graph cases
and mixed-enabled Si harness as #934. Job 1016258 used the unmodified
suite on six synthetic cases. Job 1016264 used the three fp32 MPA-0
cases with the opt-in on the candidate only. The perovskite in this
table is SrTiO₃. Nodes were reserved exclusively. The CUDA runner
reports controlled=false because it does not apply the CPU environment
test. RSS includes the validation oracle. GPU values are snapshots
after timing, not process peaks. Packing the optional weights cost
48–50 MiB in these device snapshots even on the small fallback case.

| Job | Case | ms/call | atom-steps/s | Peak RSS MiB | GPU MiB | Saved |
|---|---|---:|---:|---:|---:|---:|
| 1016257 | mpasi4-fp32 | 0.246521 → 0.245306 | 2076902 → 2087186 | 1278.8 → 1119.1 | 857.7 → 857.7 | 0.493% |
| 1016257 | mpasto12-fp32 | 3.585502 → 3.559915 | 2409704 → 2427024 | 3358.7 → 3361.2 | 1713.7 → 1713.7 | 0.714% |
| 1016257 | mpasi4-fp64 | 0.397388 → 0.397391 | 1288413 → 1288404 | 1269.2 → 1108.6 | 1007.7 → 1007.7 | -0.001% |
| 1016257 | mpasto12-fp64 | 6.374203 → 6.322212 | 1355464 → 1366610 | 3326.6 → 3327.9 | 2553.7 → 2553.7 | 0.816% |
| 1016257 | mpasi4-mixed | 0.239977 → 0.239929 | 2133540 → 2133961 | 1281.6 → 1118.8 | 955.7 → 955.7 | 0.02% |
| 1016257 | mpasto12-mixed | 3.06409 → 3.038386 | 2819761 → 2843615 | 3361.4 → 3364.0 | 1907.7 → 1907.7 | 0.839% |
| 1016257 | mpasi8-fp32 | 1.182109 → 1.1755 | 3464993 → 3484473 | 1999.3 → 1905.7 | 1115.7 → 1115.7 | 0.559% |
| 1016257 | mpasi8-fp64 | 2.107675 → 2.080454 | 1943374 → 1968801 | 1970.9 → 1808.3 | 1475.7 → 1475.7 | 1.292% |
| 1016257 | mpasi8-mixed | 1.060784 → 1.053968 | 3861297 → 3886266 | 2002.4 → 1907.2 | 1213.7 → 1213.7 | 0.642% |
| 1016258 | cuda-64-fp64 | 0.104572 → 0.104195 | 612017 → 614234 | 1339.2 → 1199.5 | 711.7 → 711.7 | 0.361% |
| 1016258 | cuda-216-fp64 | 0.114436 → 0.114466 | 1887511 → 1887016 | 1421.1 → 1290.0 | 719.7 → 719.7 | -0.026% |
| 1016258 | cuda-512-fp64 | 0.143989 → 0.144004 | 3555832 → 3555464 | 1593.5 → 1455.6 | 729.7 → 729.7 | -0.01% |
| 1016258 | cuda-64-fp32 | 0.088912 → 0.088892 | 719813 → 719973 | 1369.6 → 1236.8 | 703.7 → 703.7 | 0.022% |
| 1016258 | cuda-ase-64 | 0.159502 → 0.159538 | 401248 → 401158 | 1332.4 → 1200.4 | 711.7 → 711.7 | -0.022% |
| 1016258 | cuda-ase-64-fp32 | 0.148951 → 0.148357 | 429671 → 431392 | 1367.5 → 1236.5 | 703.7 → 703.7 | 0.399% |
| 1016264 | mpasi4-fp32 | 0.245794 → 0.24541 | 2083043 → 2086308 | 1117.3 → 1121.2 | 859.7 → 909.7 | 0.156% |
| 1016264 | mpasi8-fp32 | 1.181976 → 1.097359 | 3465382 → 3732597 | 1838.6 → 1842.8 | 1119.7 → 1169.7 | 7.159% |
| 1016264 | mpasto12-fp32 | 3.580507 → 3.157917 | 2413066 → 2735981 | 3364.2 → 3365.1 | 1717.7 → 1765.7 | 11.803% |

## Kernel selection

The automatic paired forward moves a common angular coupling magnitude
outside the neighbour loop. Across twelve large fp32 and mixed cases this
saved a median 3.41% of forward time in the isolated screen.
The fp64 reverse basis kernel multiplies one gradient tile by both spline
values and their derivatives. On MPA-0 Si 32768 the grouped fp64 variant
reduced combined forward and backward basis time from 1,044 to 837 µs.
The fp64 forward tensor-core experiment was slower and was excluded.
Changes to the second-layer receiver did not produce a repeatable wall
time gain. These profiles are separate from the exclusive wall measurements.
