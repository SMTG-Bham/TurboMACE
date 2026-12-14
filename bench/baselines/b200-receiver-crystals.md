# Native CUDA timing on B200, 14 December 2026

Jobs 1011074 and 1011075 on shared Baskerville nodes compared 2f1c16b5 (including upstream 7b9bdef1) with the combined CUDA changes through 235ae7ca including upstream 40a7e123. Each job measured both builds and Symmetrix 0.3.1 on one NVIDIA B200 with CUDA 13.3. The changes target SM100. These numbers cannot establish A100 performance.

The benchmark calls TurboMACE `compute_graph` on an uploaded topology and the public Symmetrix `MACEFoundation` evaluator. Each call reads changing host coordinates and returns energy, forces and the virial or strain derivative to the host. Timings exclude setup, graph upload and compilation. The skin is 0.012 Å. Both neighbour lists start at the same positions. A 0.02 Å rattle is followed by independent coordinate changes of up to 0.003 Å. The models are MP-0 medium and MPA-0. Mixed uses the Symmetrix float32-mixed mode.

Each build ran against Symmetrix with a 0.45 s burn and three alternating rounds of 30 warmups plus 100 calls below 2,000 atoms or 40 above. The table reports the median of the round medians. The original build ran first. The Symmetrix time shown comes from the combined build pairing. The process peak RSS includes both libraries and any earlier cases. Device use is a snapshot of the whole device. Small differences on shared nodes can be noise.

## TurboMACE time divided by Symmetrix time

Below 1.000 means TurboMACE finished sooner.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 0.846 | 0.880 | 0.869 | 0.916 | 0.895 |
| MP-0 | fp64 | 0.764 | 0.845 | 0.905 | 0.897 | 0.895 |
| MP-0 | mixed | 0.851 | 0.835 | 0.901 | 0.875 | 0.885 |
| MPA-0 | fp32 | 0.926 | 0.937 | 0.894 | 0.940 | 0.912 |
| MPA-0 | fp64 | 0.834 | 0.879 | 0.926 | 0.921 | 0.916 |
| MPA-0 | mixed | 0.862 | 0.880 | 0.932 | 0.906 | 0.911 |

## Changing positions on a resident graph

Times are in microseconds. A positive percentage indicates time saved relative to the previous build. Throughput, process peak RSS and device memory refer to the combined run.

| Model | Precision | Structure | Before | Combined | Saved | Symmetrix | Atom-steps/s | RSS MiB | Device MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | Si 512 | 262.91 | 261.69 | +0.46% | 297.31 | 1,956,476 | 1125 | 1147 |
| MP-0 | fp32 | Si 64 | 136.05 | 136.32 | -0.20% | 161.10 | 469,490 | 1125 | 1091 |
| MP-0 | fp32 | Si 4,096 | 1260.55 | 1249.31 | +0.89% | 1437.25 | 3,278,614 | 1158 | 1799 |
| MP-0 | fp32 | Si 32,768 | 9236.85 | 9148.34 | +0.96% | 9986.84 | 3,581,852 | 1339 | 6331 |
| MP-0 | fp32 | BaTiO₃ 20,480 | 8480.24 | 8376.03 | +1.23% | 9358.66 | 2,445,073 | 1635 | 5719 |
| MP-0 | mixed | Si 512 | 252.99 | 250.63 | +0.93% | 300.32 | 2,042,815 | 1703 | 1397 |
| MP-0 | mixed | Si 64 | 139.94 | 140.05 | -0.08% | 164.63 | 456,973 | 1703 | 1341 |
| MP-0 | mixed | Si 4,096 | 1121.90 | 1109.72 | +1.09% | 1232.28 | 3,691,008 | 1703 | 2033 |
| MP-0 | mixed | Si 32,768 | 7865.51 | 7712.03 | +1.95% | 8815.62 | 4,248,944 | 1703 | 6491 |
| MP-0 | mixed | BaTiO₃ 20,480 | 7479.37 | 7311.77 | +2.24% | 8266.19 | 2,800,965 | 1733 | 5853 |
| MP-0 | fp64 | Si 512 | 421.21 | 397.31 | +5.67% | 469.95 | 1,288,670 | 1944 | 1577 |
| MP-0 | fp64 | Si 64 | 162.62 | 160.95 | +1.03% | 210.64 | 397,640 | 1944 | 1473 |
| MP-0 | fp64 | Si 4,096 | 2221.25 | 2147.72 | +3.31% | 2372.84 | 1,907,139 | 1944 | 2775 |
| MP-0 | fp64 | Si 32,768 | 16376.40 | 15788.04 | +3.59% | 17592.77 | 2,075,495 | 1944 | 11479 |
| MP-0 | fp64 | BaTiO₃ 20,480 | 15392.89 | 14768.76 | +4.05% | 16505.21 | 1,386,711 | 1944 | 10269 |
| MPA-0 | fp32 | Si 512 | 277.65 | 278.05 | -0.14% | 296.59 | 1,841,422 | 1026 | 1057 |
| MPA-0 | fp32 | Si 64 | 148.32 | 148.70 | -0.26% | 160.56 | 430,398 | 1107 | 1001 |
| MPA-0 | fp32 | Si 4,096 | 1293.91 | 1282.44 | +0.89% | 1435.27 | 3,193,913 | 1198 | 1711 |
| MPA-0 | fp32 | Si 32,768 | 9429.22 | 9328.40 | +1.07% | 9920.35 | 3,512,715 | 1392 | 6521 |
| MPA-0 | fp32 | BaTiO₃ 20,480 | 8627.25 | 8525.10 | +1.18% | 9352.09 | 2,402,319 | 1882 | 6193 |
| MPA-0 | mixed | Si 512 | 273.18 | 263.62 | +3.50% | 299.59 | 1,942,197 | 1882 | 1257 |
| MPA-0 | mixed | Si 64 | 150.55 | 150.94 | -0.25% | 175.09 | 424,022 | 1882 | 1201 |
| MPA-0 | mixed | Si 4,096 | 1160.45 | 1146.12 | +1.24% | 1230.31 | 3,573,811 | 1882 | 1893 |
| MPA-0 | mixed | Si 32,768 | 8106.58 | 7958.97 | +1.82% | 8783.86 | 4,117,117 | 1882 | 6629 |
| MPA-0 | mixed | BaTiO₃ 20,480 | 7679.70 | 7519.98 | +2.08% | 8255.24 | 2,723,412 | 1885 | 6467 |
| MPA-0 | fp64 | Si 512 | 433.72 | 412.04 | +5.00% | 468.95 | 1,242,607 | 1885 | 1391 |
| MPA-0 | fp64 | Si 64 | 178.24 | 176.80 | +0.81% | 211.98 | 361,999 | 1885 | 1287 |
| MPA-0 | fp64 | Si 4,096 | 2267.13 | 2195.24 | +3.17% | 2371.58 | 1,865,851 | 1885 | 2589 |
| MPA-0 | fp64 | Si 32,768 | 16742.48 | 16186.90 | +3.32% | 17583.75 | 2,024,353 | 1885 | 11831 |
| MPA-0 | fp64 | BaTiO₃ 20,480 | 15722.55 | 15124.82 | +3.80% | 16508.31 | 1,354,065 | 2294 | 11177 |

## Tested changes

- #809 reuses the fp64 spline calculation in the derivative for eligible atomic receivers with paired coefficient planes. The interleaved and deterministic paths retain the previous evaluation.
- #810 places the harmonics next to each edge in shared memory on the paired fp32 and mixed receivers.
- #776 specialises existing folded first-layer products for partial fp32 species rows and fixed mixed channel dimensions. In isolated tests MPA-0 fp32 Si/C 4,096 saved 4.41% and BaTiO₃ with one oxygen vacancy saved 3.38%.
- #788 keeps separate exact displacement dictionaries for each axis, lifts forces into a packed output buffer and admits 512 to 1,048,576 atoms. Automatic grouping bypassed all moving and decimal-lattice cases. Forcing grouping on moving geometries repeatedly incurs classification costs. A larger temporary hash table reduced these costs. The geometry comparisons still require exact double-precision values.

## Deterministic moving-frame checks

Job 1011077 compared 2f1c16b5 and 235ae7ca in deterministic mode. The three frames per case are calls one, five and six with a stable topology and independently perturbed positions. The fp64 reference uses the original spline. These are numerical differences from another TurboMACE evaluation. See the regression suite for CPU exact radial checks.

| Candidate | Reference | Changed frames | Max ΔE eV/atom | Max ΔF eV/Å | Max Δstress eV/Å³ | Max relative force norm | Max relative strain derivative norm |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | fp32 | 0/30 | 0 | 0 | 0 | 0 | 0 |
| fp32 | fp64 | 30/30 | 1.15e-07 | 5.74e-06 | 7.2e-09 | 2.21e-06 | 4.94e-07 |
| mixed | mixed | 0/30 | 0 | 0 | 0 | 0 | 0 |
| mixed | fp64 | 30/30 | 2.01e-07 | 4.65e-06 | 5.22e-08 | 1.76e-06 | 3.1e-06 |
| fp64 | fp64 | 0/30 | 0 | 0 | 0 | 0 | 0 |

Existing warnings about sampled stored fp32 spline coefficients above the requested grid tolerance persisted. No tolerance was relaxed. Ordinary atomic accumulation can also vary between calls.

## Regression suite

Job 1011031 compared 2f1c16b5 and 5609670a across the 15 MPA-0 cases on a single shared-node B200. Each build used 180 warmups and nine samples of 30 iterations. The oxide in this suite is SrTiO₃. The native comparison above uses BaTiO₃. The suite checks energy, forces and stress against the CPU exact radial engine. The benchmark runner marked the node uncontrolled. These times are indicative.

| Case | Baseline ms | Combined ms | Time saved | Atom-steps/s | Peak RSS before validation MiB | Device snapshot MiB | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| mpa1000-fp32 | 0.5174 | 0.5036 | +2.66% | 1,985,642 | 1177 | 1114 | pass |
| mpa1000-fp64 | 0.7496 | 0.7292 | +2.72% | 1,371,366 | 1374 | 1472 | pass |
| mpa1000-mixed | 0.4266 | 0.4217 | +1.16% | 2,371,537 | 1174 | 1340 | pass |
| mpa20480-fp32 | 8.5081 | 8.4018 | +1.25% | 2,437,574 | 1235 | 2674 | pass |
| mpa20480-fp64 | 15.6721 | 15.1033 | +3.63% | 1,355,996 | 1386 | 4352 | pass |
| mpa20480-mixed | 7.5595 | 7.4007 | +2.10% | 2,767,289 | 1232 | 2876 | pass |
| mpa4096-fp32 | 1.4223 | 1.3397 | +5.81% | 3,057,442 | 1206 | 1344 | pass |
| mpa4096-fp64 | 2.4003 | 2.3220 | +3.27% | 1,764,029 | 1407 | 1892 | pass |
| mpa4096-mixed | 1.2200 | 1.2024 | +1.45% | 3,406,556 | 1210 | 1572 | pass |
| mpa5000-fp32 | 2.3393 | 2.2425 | +4.14% | 2,229,635 | 1156 | 1442 | pass |
| mpa5000-fp64 | 3.9822 | 3.8417 | +3.53% | 1,301,490 | 1331 | 2040 | pass |
| mpa5000-mixed | 2.0071 | 1.9733 | +1.68% | 2,533,867 | 1176 | 1646 | pass |
| mpa512-fp32 | 0.3005 | 0.2983 | +0.74% | 1,716,415 | 1174 | 1052 | pass |
| mpa512-fp64 | 0.4593 | 0.4475 | +2.56% | 1,144,083 | 1375 | 1378 | pass |
| mpa512-mixed | 0.2816 | 0.2779 | +1.32% | 1,842,209 | 1173 | 1278 | pass |

Previous build peak process RSS reached 1470 MiB before validation and 6811 MiB including validation. The largest post-timing device snapshot was 4352 MiB.

Combined build peak process RSS reached 1407 MiB before validation and 6808 MiB including validation. The largest post-timing device snapshot was 4352 MiB.

## Final six-case recheck

Job 1011079 compared 2f1c16b5 and 235ae7ca across six MPA-0 cases on a single shared-node B200. Each build used 180 warmups and nine samples of 30 iterations. The suite checks energy, forces and stress against the CPU exact radial engine. The benchmark runner marked the node uncontrolled. These times are indicative.

| Case | Baseline ms | Combined ms | Time saved | Atom-steps/s | Peak RSS before validation MiB | Device snapshot MiB | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| mpa4096-fp32 | 1.4164 | 1.3309 | +6.04% | 3,077,692 | 1206 | 1344 | pass |
| mpa4096-fp64 | 2.3919 | 2.3131 | +3.29% | 1,770,762 | 1409 | 1892 | pass |
| mpa4096-mixed | 1.2138 | 1.1956 | +1.50% | 3,425,917 | 1209 | 1572 | pass |
| mpa512-fp32 | 0.3002 | 0.2983 | +0.65% | 1,716,585 | 1174 | 1052 | pass |
| mpa512-fp64 | 0.4576 | 0.4457 | +2.60% | 1,148,706 | 1377 | 1378 | pass |
| mpa512-mixed | 0.2807 | 0.2770 | +1.30% | 1,848,411 | 1173 | 1278 | pass |

Previous build peak process RSS reached 1408 MiB before validation and 2052 MiB including validation. The largest post-timing device snapshot was 1892 MiB.

Combined build peak process RSS reached 1409 MiB before validation and 2060 MiB including validation. The largest post-timing device snapshot was 1892 MiB.

## Effect of repeated-environment grouping on B200

The same compiled engine and the same GPU were used for each set of four measurements. A ratio below one means a shorter TurboMACE call. The **on** option requests grouping and may fall back. Actual activation is counted from the number of representative rows.

| Fixture | Cases | Auto active | Off wins vs Symmetrix | On wins | Auto wins | Median auto speedup vs off | Median auto speedup vs Symmetrix |
|---|---:|---:|---:|---:|---:|---:|---:|
| moving | 30 | 0 | 30 | 17 | 30 | 1.000× | 1.117× |
| fixed | 30 | 24 | 30 | 30 | 30 | 4.901× | 5.606× |
| decimal | 12 | 0 | 12 | 12 | 12 | 1.000× | 1.114× |
| displaced | 6 | 6 | 6 | 6 | 6 | 3.498× | 3.831× |
| vacancy | 6 | 6 | 6 | 6 | 6 | 3.514× | 3.838× |

Jobs 1011062–1011067 reran grouping on 84 cases. The fixed controls use exactly representable lattice constants. The decimal controls use ordinary decimal lattice constants. Defect controls move or remove one Si atom from a fixed cell. Warm calls exclude the first classification and use two rounds in reverse order. Jobs 1011068–1011073 cover another 24 comparisons on newly eligible inputs.

## Output checks against grouping off

| Setting | Precision | Max energy per atom (eV) | Max force component (eV/Å) | Max stress component (eV/Å³) |
|---|---|---:|---:|---:|
| auto | fp32 | 6.95e-07 | 2.46e-06 | 5.17e-08 |
| auto | mixed | 4.69e-07 | 2.32e-06 | 7.13e-08 |
| auto | fp64 | 1.24e-14 | 4.47e-15 | 2.92e-15 |
| on | fp32 | 6.95e-07 | 2.47e-06 | 5.42e-08 |
| on | mixed | 4.69e-07 | 2.31e-06 | 6.73e-08 |
| on | fp64 | 1.24e-14 | 4.47e-15 | 2.93e-15 |

## Additional repeated silicon cells

Jobs 1011068–1011073 compared the combined CUDA implementation with grouping disabled, requested and automatic, and Symmetrix 0.3.1. Each row uses one shared B200. All wall times are in microseconds after warm-up. The 12,288-atom structure repeats a distorted 24-atom motif with 805 distinct nonzero component magnitudes. Its three axes need 180, 313 and 313 entries. The 74,087-atom system has one vacancy. These cases were outside the previous size or dictionary limits. The comparisons exclude model preparation, graph construction, upload and the initial grouping trial.

| Model | Precision | Atoms | Rows | Off | On | Auto | Symmetrix | Auto vs off | Auto vs Symmetrix | Atom-steps/s | Peak RSS MiB | Device snapshot MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 1,000 | 2 | 463.71 | 213.34 | 213.65 | 460.69 | 2.17× | 2.16× | 4,680,580 | 1315 | 2046 |
| MP-0 | fp64 | 1,000 | 2 | 656.55 | 231.63 | 232.03 | 715.17 | 2.83× | 3.08× | 4,309,778 | 1368 | 2856 |
| MP-0 | mixed | 1,000 | 2 | 364.96 | 216.82 | 216.16 | 422.76 | 1.69× | 1.96× | 4,626,149 | 1230 | 2200 |
| MPA-0 | fp32 | 1,000 | 2 | 472.15 | 224.05 | 223.85 | 461.57 | 2.11× | 2.06× | 4,467,322 | 1261 | 1966 |
| MPA-0 | fp64 | 1,000 | 2 | 669.06 | 240.50 | 239.89 | 711.99 | 2.79× | 2.97× | 4,168,547 | 1150 | 2868 |
| MPA-0 | mixed | 1,000 | 2 | 373.92 | 231.38 | 230.55 | 426.02 | 1.62× | 1.85× | 4,337,496 | 1271 | 2066 |
| MP-0 | fp32 | 12,288 | 24 | 3275.36 | 331.62 | 330.17 | 3871.41 | 9.92× | 11.73× | 37,217,219 | 1315 | 3230 |
| MP-0 | fp64 | 12,288 | 24 | 5972.79 | 353.04 | 353.81 | 6633.98 | 16.88× | 18.75× | 34,730,137 | 1368 | 5180 |
| MP-0 | mixed | 12,288 | 24 | 2981.13 | 345.21 | 344.06 | 3391.95 | 8.66× | 9.86× | 35,715,168 | 1194 | 3384 |
| MPA-0 | fp32 | 12,288 | 24 | 3346.70 | 345.87 | 347.49 | 3879.63 | 9.63× | 11.16× | 35,362,118 | 1219 | 3150 |
| MPA-0 | fp64 | 12,288 | 24 | 6149.48 | 372.17 | 371.61 | 6644.61 | 16.55× | 17.88× | 33,067,170 | 1150 | 5192 |
| MPA-0 | mixed | 12,288 | 24 | 3064.94 | 349.00 | 349.72 | 3388.22 | 8.76× | 9.69× | 35,136,806 | 1235 | 3250 |
| MP-0 | fp32 | 74,087 | 6,878 | 20032.26 | 2999.15 | 2998.39 | 22028.47 | 6.68× | 7.35× | 24,708,925 | 1621 | 13242 |
| MP-0 | fp64 | 74,087 | 6,350 | 35063.15 | 4255.03 | 4255.04 | 38411.78 | 8.24× | 9.03× | 17,411,586 | 1417 | 24532 |
| MP-0 | mixed | 74,087 | 6,878 | 17077.53 | 2698.04 | 2692.43 | 19857.92 | 6.34× | 7.38× | 27,516,814 | 1616 | 13392 |
| MPA-0 | fp32 | 74,087 | 6,878 | 20266.88 | 3043.26 | 3034.24 | 22053.66 | 6.68× | 7.27× | 24,416,951 | 1636 | 13778 |
| MPA-0 | fp64 | 74,087 | 6,350 | 35572.20 | 4288.09 | 4284.71 | 38445.87 | 8.30× | 8.97× | 17,291,016 | 1472 | 25562 |
| MPA-0 | mixed | 74,087 | 6,878 | 17335.66 | 2707.40 | 2705.72 | 19853.83 | 6.41× | 7.34× | 27,381,649 | 1657 | 13878 |
| MP-0 | fp32 | 74,088 | 2 | 19875.99 | 883.08 | 881.23 | 21974.45 | 22.55× | 24.94× | 84,072,968 | 1594 | 13230 |
| MP-0 | fp64 | 74,088 | 2 | 35042.05 | 903.17 | 902.37 | 38395.20 | 38.83× | 42.55× | 82,103,975 | 1370 | 24522 |
| MP-0 | mixed | 74,088 | 2 | 17085.76 | 902.37 | 902.87 | 19876.61 | 18.92× | 22.01× | 82,058,461 | 1591 | 13382 |
| MPA-0 | fp32 | 74,088 | 2 | 20113.52 | 900.40 | 900.09 | 21999.21 | 22.35× | 24.44× | 82,312,066 | 1621 | 13766 |
| MPA-0 | fp64 | 74,088 | 2 | 35570.30 | 939.25 | 937.79 | 38463.49 | 37.93× | 41.01× | 79,002,404 | 1427 | 25554 |
| MPA-0 | mixed | 74,088 | 2 | 17333.62 | 887.78 | 889.68 | 19846.46 | 19.48× | 22.31× | 83,275,026 | 1644 | 13868 |

Maximum absolute differences for automatic grouping relative to the original graph across these 24 cases were 6.97e-07 eV/atom in energy, 7.91e-07 eV/Å in force, 5.77e-08 eV/Å³ in stress.

## Cost of enabling grouping

Job 1011023 used MPA-0 and the isolated #788 patch on a shared B200. Each crystal was rebuilt three times. The table gives the median of the last two runs, after preparing the model. The trial column includes classification, the first compact evaluation and lifting. Warm time is the median of the last 30 calls in each run. All wall times are in microseconds.

| Precision | Atoms | Graph construction | Upload | Trial call number | Trial | Warm |
|---|---:|---:|---:|---:|---:|---:|
| fp32 | 512 | 1553.7 | 360.0 | 8 | 63851.5 | 224.2 |
| mixed | 512 | 1112.9 | 350.1 | 8 | 1053.1 | 233.5 |
| fp64 | 512 | 1151.5 | 345.9 | 8 | 1063.5 | 246.2 |
| fp32 | 1,000 | 1903.9 | 407.0 | 8 | 1477.4 | 231.0 |
| mixed | 1,000 | 1962.6 | 394.8 | 8 | 1049.4 | 239.5 |
| fp64 | 1,000 | 1900.6 | 400.6 | 8 | 1073.6 | 250.6 |
| fp32 | 4,096 | 6987.4 | 730.1 | 5 | 5741.7 | 258.5 |
| mixed | 4,096 | 6794.1 | 709.0 | 5 | 1518.6 | 269.5 |
| fp64 | 4,096 | 7171.2 | 721.0 | 5 | 1564.1 | 280.9 |
| fp32 | 32,768 | 67516.1 | 4012.2 | 3 | 2619.5 | 561.2 |
| mixed | 32,768 | 64387.9 | 3641.4 | 3 | 2625.4 | 564.8 |
| fp64 | 32,768 | 64370.0 | 3596.0 | 3 | 2659.1 | 578.7 |
| fp32 | 74,088 | 166095.1 | 9598.9 | 3 | 4219.0 | 904.6 |
| mixed | 74,088 | 156729.4 | 9158.7 | 3 | 4232.8 | 907.1 |
| fp64 | 74,088 | 166543.8 | 9740.3 | 3 | 4263.0 | 924.5 |

The first setup test showed two unusually long fp32 Si 512 classifications of 53 and 74 ms. Job 1011051 repeated the test. Its first trial took 2.47 ms and the next eight took 1.03 to 1.06 ms. The cause of the earlier spikes is unresolved. These isolated setup tests used the original per-axis table before the final change to reduce failed probes. For short runs, include the classification call when comparing to the ungrouped path.
