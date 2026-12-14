# CUDA single-call and setup measurements on B200, 14 December 2026

The combined build finished ahead of Symmetrix 0.3.1 in **30/30** moving native cases. Its median time relative to Symmetrix was 0.922. On the six large cases per precision, warm compute_graph time savings relative to the previous combined branch ranged from 2.75% to 3.26% for mixed and 0.87% to 1.81% for fp64. The previous branch already won all 30 cases in the first paired run. The comparisons used shared Baskerville B200 nodes and cannot establish performance on A100.

For MPA-0 BaTiO₃ 20,480 the mixed forward convolution fell from 2.370 to 2.124 ms and the fp64 receiver from 7.372 to 7.073 ms in the profile at 6232b308. The two subsequent commits change host preparation. All 90 sampled deterministic frames on the final build matched their same-precision reference. Atomic accumulation and repeated-environment grouping can still change rounding.

## What changed

- #809 selects the destination of each fp64 radial or angular derivative within one warp atomic instruction on eligible SM100 receivers. The deterministic receiver remains unchanged.
- #810 reuses the ordered compact spline records in the large mixed paired forward kernel. Targeting three resident blocks per SM kept register use at 168 with no reported spills on the measured models. An unbounded trial used 170 registers and regressed, so it was dropped.
- #776 reads adjacent first-layer spline columns together and stores the rounded host validation matrix in dot-product order. It leaves the device coefficients and acceptance thresholds unchanged.
- #789 remains experimental. Restricting the spline table to reachable intervals saved 53.5–59.2% of the first MP-0 Si 512 call. Rechecking coverage before replay made warm calls 2.6–8.0% slower. On MPA-0 BaTiO₃ 135 the first call also took 15.5–20.1% longer. The combined build uses the full table.

## First-call cost

Job 1010739 isolated #776 on a B200 with two OpenMP threads, deterministic evaluation and grouping off. The oxide has 135 atoms and each silicon cell has 512. Each binary measured four fresh models, in baseline, candidate, candidate, baseline process order. The first evaluation excludes loading and graph upload. Warm calls use changing positions. RSS peaked at 1,507 MiB before and 1,509 MiB after. The largest device-used snapshot was 1,256 MiB for both. All sampled outputs matched, including after a short contact and recovery.

| Case | Precision | First ref ms | First optimised ms | Time saved | Warm ref μs | Warm optimised μs | Warm change | Optimised atoms/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MPA-0 BaTiO₃ | fp32 | 433.26 | 318.56 | 26.5% | 260.8 | 260.7 | -0.1% | 517819 |
| MPA-0 BaTiO₃ | fp64 | 502.11 | 380.03 | 24.3% | 334.9 | 334.8 | -0.0% | 403177 |
| MPA-0 BaTiO₃ | mixed | 616.60 | 503.03 | 18.4% | 261.1 | 261.0 | -0.0% | 517192 |
| MPA-0 Si | fp32 | 368.77 | 254.25 | 31.1% | 348.4 | 348.6 | +0.1% | 1468611 |
| MPA-0 Si | fp64 | 382.22 | 265.35 | 30.6% | 538.9 | 538.5 | -0.1% | 950873 |
| MPA-0 Si | mixed | 553.39 | 437.03 | 21.0% | 336.5 | 336.4 | -0.0% | 1521827 |
| MP-0 Si | fp32 | 318.71 | 195.83 | 38.6% | 325.9 | 326.4 | +0.1% | 1568818 |
| MP-0 Si | fp64 | 390.35 | 264.39 | 32.3% | 520.9 | 520.7 | -0.1% | 983347 |
| MP-0 Si | mixed | 327.42 | 204.38 | 37.6% | 316.2 | 316.2 | -0.0% | 1619322 |

## Warm single-call protocol

Jobs 1010750 and 1010751 on shared Baskerville nodes compared 8dd920f8 (including upstream 7ed7862a) with the combined CUDA changes through f55db283. Each job measured both builds and Symmetrix 0.3.1 on one NVIDIA B200 with CUDA 13.3. The convolution dispatch changes target SM100. The host basis check also applies to other CUDA architectures. These numbers cannot establish A100 performance.

The benchmark calls TurboMACE `compute_graph` on an uploaded topology and the public Symmetrix `MACEFoundation` evaluator. Each call reads changing host coordinates and returns energy, forces and the virial or strain derivative to the host. Timings exclude setup, graph upload and compilation. The skin is 0.012 Å. Both neighbour lists start at the same positions. A 0.02 Å rattle is followed by independent coordinate changes of up to 0.003 Å. The models are MP-0 medium and MPA-0. Mixed uses the Symmetrix float32-mixed mode.

Each build ran against Symmetrix with a 0.45 s burn and three alternating rounds of 30 warmups plus 100 calls below 2,000 atoms or 40 above. The table reports the median of the round medians. The original build ran first. The Symmetrix time shown comes from the combined build pairing. The process peak RSS includes both libraries and any earlier cases. Device use is a snapshot of the whole device. Small differences on shared nodes can be noise.

## TurboMACE time divided by Symmetrix time

Below 1.000 means TurboMACE finished sooner.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 0.853 | 0.922 | 0.880 | 0.930 | 0.907 |
| MP-0 | fp64 | 0.783 | 0.898 | 0.950 | 0.947 | 0.949 |
| MP-0 | mixed | 0.852 | 0.847 | 0.913 | 0.892 | 0.905 |
| MPA-0 | fp32 | 0.923 | 0.969 | 0.900 | 0.951 | 0.923 |
| MPA-0 | fp64 | 0.874 | 0.926 | 0.967 | 0.967 | 0.965 |
| MPA-0 | mixed | 0.894 | 0.884 | 0.944 | 0.922 | 0.931 |

## Changing positions on a resident graph

Times are in microseconds. A positive percentage indicates time saved relative to the previous build. Throughput, process peak RSS and device memory refer to the combined run.

| Model | Precision | Structure | Before | Combined | Saved | Symmetrix | Atom-steps/s | RSS MiB | Device MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | Si 512 | 273.69 | 274.09 | -0.14% | 297.33 | 1,868,013 | 1123 | 1147 |
| MP-0 | fp32 | Si 64 | 136.32 | 136.87 | -0.40% | 160.40 | 467,594 | 1123 | 1091 |
| MP-0 | fp32 | Si 4,096 | 1261.38 | 1262.07 | -0.06% | 1434.37 | 3,245,464 | 1147 | 1799 |
| MP-0 | fp32 | Si 32,768 | 9235.52 | 9236.46 | -0.01% | 9928.57 | 3,547,681 | 1328 | 6331 |
| MP-0 | fp32 | BaTiO₃ 20,480 | 8479.62 | 8480.60 | -0.01% | 9352.07 | 2,414,924 | 1623 | 5719 |
| MP-0 | mixed | Si 512 | 253.29 | 252.91 | +0.15% | 298.76 | 2,024,476 | 1691 | 1397 |
| MP-0 | mixed | Si 64 | 138.49 | 138.55 | -0.04% | 162.59 | 461,937 | 1691 | 1341 |
| MP-0 | mixed | Si 4,096 | 1158.67 | 1122.34 | +3.14% | 1229.80 | 3,649,523 | 1691 | 2033 |
| MP-0 | mixed | Si 32,768 | 8098.96 | 7852.10 | +3.05% | 8798.80 | 4,173,152 | 1691 | 6491 |
| MP-0 | mixed | BaTiO₃ 20,480 | 7730.66 | 7478.40 | +3.26% | 8265.68 | 2,738,553 | 1721 | 5853 |
| MP-0 | fp64 | Si 512 | 425.53 | 421.44 | +0.96% | 469.17 | 1,214,872 | 1932 | 1577 |
| MP-0 | fp64 | Si 64 | 164.64 | 164.23 | +0.25% | 209.65 | 389,706 | 1932 | 1473 |
| MP-0 | fp64 | Si 4,096 | 2286.28 | 2251.87 | +1.50% | 2370.41 | 1,818,929 | 1932 | 2773 |
| MP-0 | fp64 | Si 32,768 | 16890.51 | 16607.45 | +1.68% | 17543.02 | 1,973,090 | 1932 | 11477 |
| MP-0 | fp64 | BaTiO₃ 20,480 | 15916.35 | 15636.79 | +1.76% | 16475.78 | 1,309,732 | 1932 | 10267 |
| MPA-0 | fp32 | Si 512 | 287.52 | 287.62 | -0.04% | 296.67 | 1,780,142 | 1019 | 1057 |
| MPA-0 | fp32 | Si 64 | 148.20 | 148.42 | -0.15% | 160.85 | 431,196 | 1096 | 1001 |
| MPA-0 | fp32 | Si 4,096 | 1294.26 | 1293.56 | +0.05% | 1436.82 | 3,166,453 | 1186 | 1711 |
| MPA-0 | fp32 | Si 32,768 | 9437.24 | 9443.25 | -0.06% | 9933.19 | 3,469,991 | 1380 | 6521 |
| MPA-0 | fp32 | BaTiO₃ 20,480 | 8634.67 | 8638.47 | -0.04% | 9357.49 | 2,370,789 | 1871 | 6193 |
| MPA-0 | mixed | Si 512 | 272.00 | 266.55 | +2.00% | 301.70 | 1,920,819 | 1871 | 1257 |
| MPA-0 | mixed | Si 64 | 148.49 | 149.02 | -0.36% | 166.65 | 429,473 | 1871 | 1201 |
| MPA-0 | mixed | Si 4,096 | 1194.82 | 1160.54 | +2.87% | 1228.94 | 3,529,382 | 1871 | 1893 |
| MPA-0 | mixed | Si 32,768 | 8337.70 | 8108.13 | +2.75% | 8792.05 | 4,041,376 | 1871 | 6629 |
| MPA-0 | mixed | BaTiO₃ 20,480 | 7933.95 | 7686.50 | +3.12% | 8258.19 | 2,664,412 | 1873 | 6467 |
| MPA-0 | fp64 | Si 512 | 445.53 | 434.48 | +2.48% | 469.27 | 1,178,412 | 1873 | 1389 |
| MPA-0 | fp64 | Si 64 | 184.99 | 184.07 | +0.50% | 210.53 | 347,697 | 1873 | 1285 |
| MPA-0 | fp64 | Si 4,096 | 2336.96 | 2294.76 | +1.81% | 2374.14 | 1,784,935 | 1873 | 2589 |
| MPA-0 | fp64 | Si 32,768 | 17236.96 | 17087.45 | +0.87% | 17678.19 | 1,917,665 | 1873 | 11831 |
| MPA-0 | fp64 | BaTiO₃ 20,480 | 16254.41 | 16011.51 | +1.49% | 16592.50 | 1,279,080 | 2280 | 11177 |

## Deterministic moving-frame checks

Job 1010744 compared both builds in deterministic mode. The three frames per case are calls one, five and six with a stable topology and independently perturbed positions. The fp64 reference uses the original spline. These are numerical differences from another TurboMACE evaluation. See the regression suite for CPU exact radial checks.

| Candidate | Reference | Changed frames | Max ΔE eV/atom | Max ΔF eV/Å | Max Δstress eV/Å³ | Max relative force norm | Max relative strain derivative norm |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | fp32 | 0/30 | 0 | 0 | 0 | 0 | 0 |
| fp32 | fp64 | 30/30 | 1.15e-07 | 5.74e-06 | 7.2e-09 | 2.21e-06 | 4.94e-07 |
| mixed | mixed | 0/30 | 0 | 0 | 0 | 0 | 0 |
| mixed | fp64 | 30/30 | 2.01e-07 | 4.65e-06 | 5.22e-08 | 1.76e-06 | 3.1e-06 |
| fp64 | fp64 | 0/30 | 0 | 0 | 0 | 0 | 0 |

Existing warnings about sampled stored fp32 spline coefficients above the requested grid tolerance persisted. No tolerance was relaxed. Ordinary atomic accumulation can also vary between calls.

## Regression suite

Job 1010730 ran the 15 MPA-0 cases on a single shared-node B200. Each build used 180 warmups and nine samples of 30 iterations. The oxide in this suite is SrTiO₃. The native comparison above uses BaTiO₃. The suite checks energy, forces and stress against the CPU exact radial engine. The benchmark runner marked the node uncontrolled. These times are indicative.

| Case | Baseline ms | Combined ms | Time saved | Atom-steps/s | Peak RSS before validation MiB | Device snapshot MiB | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| mpa1000-fp32 | 0.5155 | 0.5156 | -0.01% | 1,939,569 | 1176 | 1114 | pass |
| mpa1000-fp64 | 0.7757 | 0.7670 | +1.12% | 1,303,727 | 1377 | 1472 | pass |
| mpa1000-mixed | 0.4250 | 0.4249 | +0.03% | 2,353,616 | 1173 | 1340 | pass |
| mpa20480-fp32 | 8.4713 | 8.4731 | -0.02% | 2,417,075 | 1224 | 2674 | pass |
| mpa20480-fp64 | 16.1318 | 15.9821 | +0.93% | 1,281,434 | 1384 | 4352 | pass |
| mpa20480-mixed | 7.7665 | 7.5354 | +2.98% | 2,717,856 | 1224 | 2876 | pass |
| mpa4096-fp32 | 1.4162 | 1.4163 | -0.01% | 2,892,112 | 1205 | 1344 | pass |
| mpa4096-fp64 | 2.4584 | 2.4252 | +1.35% | 1,688,920 | 1411 | 1892 | pass |
| mpa4096-mixed | 1.2441 | 1.2139 | +2.43% | 3,374,377 | 1206 | 1572 | pass |
| mpa5000-fp32 | 2.3312 | 2.3307 | +0.02% | 2,145,293 | 1157 | 1442 | pass |
| mpa5000-fp64 | 4.1467 | 4.0705 | +1.84% | 1,228,364 | 1333 | 2040 | pass |
| mpa5000-mixed | 2.0578 | 1.9978 | +2.92% | 2,502,799 | 1167 | 1646 | pass |
| mpa512-fp32 | 0.3065 | 0.3065 | +0.02% | 1,670,679 | 1173 | 1052 | pass |
| mpa512-fp64 | 0.4696 | 0.4648 | +1.00% | 1,101,454 | 1377 | 1378 | pass |
| mpa512-mixed | 0.2804 | 0.2805 | -0.02% | 1,825,615 | 1176 | 1278 | pass |

Previous build peak process RSS reached 1408 MiB before validation and 7145 MiB including validation. The largest post-timing device snapshot was 4352 MiB.

Combined build peak process RSS reached 1411 MiB before validation and 7144 MiB including validation. The largest post-timing device snapshot was 4352 MiB.

## Repeated environments

Jobs 1010722–1010727 tested #788 with the two convolution changes at 6232b308, before the startup-only changes. The moving cases followed the same displacement protocol as the native tests. Fixed controls used exactly representable 5.43359375 Å and 3.90625 Å lattice constants. Decimal controls used 5.43 Å and 3.905 Å. A displaced site or vacancy changed one site of the fixed silicon supercell. Each comparison used two rounds in opposite orders on one GPU, with the same warmup and call counts as the native matrix. Grouping on requests classification and may fall back. Automatic activation requires reuse. On the sampled cases, grouping changed the largest force component by at most 2.58e-6 eV/Å in fp32, 2.42e-6 in mixed and 4.29e-15 in fp64.

| Fixture | Cases | Auto active | Off wins vs Symmetrix | On wins | Auto wins | Median auto speedup vs off | Median auto speedup vs Symmetrix |
|---|---:|---:|---:|---:|---:|---:|---:|
| moving | 30 | 0 | 30 | 17 | 30 | 1.000× | 1.090× |
| fixed | 30 | 18 | 30 | 30 | 30 | 3.674× | 4.162× |
| decimal | 12 | 0 | 12 | 12 | 12 | 1.000× | 1.085× |
| displaced | 6 | 6 | 6 | 6 | 6 | 3.399× | 3.680× |
| vacancy | 6 | 6 | 6 | 6 | 6 | 3.468× | 3.685× |
