# Native CUDA timing on B200, 14 December 2026

Jobs 1010846 and 1010847 on shared Baskerville nodes compared 4ccdf968 (including upstream a82ded39) with the combined CUDA changes through bb0d93b7. Jobs 1010868 and 1010869 replaced the two affected Si 512 fp32 comparisons with the same protocol after the final scheduling change (CUDA source at 8137bce1). Upstream 2b6c3a89 changed the committee API during testing and left the benchmarked model path unchanged. Each job measured both builds and Symmetrix 0.3.1 on one NVIDIA B200 with CUDA 13.3. The changes target SM100. These numbers cannot establish A100 performance.

The benchmark calls TurboMACE `compute_graph` on an uploaded topology and the public Symmetrix `MACEFoundation` evaluator. Each call reads changing host coordinates and returns energy, forces and the virial or strain derivative to the host. Timings exclude setup, graph upload and compilation. The skin is 0.012 Å. Both neighbour lists start at the same positions. A 0.02 Å rattle is followed by independent coordinate changes of up to 0.003 Å. The models are MP-0 medium and MPA-0. Mixed uses the Symmetrix float32-mixed mode.

Each build ran against Symmetrix with a 0.45 s burn and three alternating rounds of 30 warmups plus 100 calls below 2,000 atoms or 40 above. The table reports the median of the round medians. The original build ran first. The Symmetrix time shown comes from the combined build pairing. The process peak RSS includes both libraries and any earlier cases. Device use is a snapshot of the whole device. Small differences on shared nodes can be noise.

## TurboMACE time divided by Symmetrix time

Below 1.000 means TurboMACE finished sooner.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 0.845 | 0.883 | 0.877 | 0.930 | 0.906 |
| MP-0 | fp64 | 0.780 | 0.897 | 0.933 | 0.934 | 0.935 |
| MP-0 | mixed | 0.853 | 0.847 | 0.912 | 0.892 | 0.906 |
| MPA-0 | fp32 | 0.923 | 0.936 | 0.900 | 0.951 | 0.923 |
| MPA-0 | fp64 | 0.842 | 0.925 | 0.956 | 0.956 | 0.945 |
| MPA-0 | mixed | 0.899 | 0.884 | 0.945 | 0.920 | 0.931 |

## Changing positions on a resident graph

Times are in microseconds. A positive percentage indicates time saved relative to the previous build. Throughput, process peak RSS and device memory refer to the combined run.

| Model | Precision | Structure | Before | Combined | Saved | Symmetrix | Atom-steps/s | RSS MiB | Device MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | Si 512 | 273.38 | 262.46 | +3.99% | 297.21 | 1,950,755 | 1124 | 1147 |
| MP-0 | fp32 | Si 64 | 137.80 | 136.10 | +1.24% | 161.02 | 470,258 | 1124 | 1091 |
| MP-0 | fp32 | Si 4,096 | 1259.84 | 1259.43 | +0.03% | 1435.78 | 3,252,267 | 1153 | 1799 |
| MP-0 | fp32 | Si 32,768 | 9229.01 | 9229.06 | -0.00% | 9922.13 | 3,550,525 | 1333 | 6331 |
| MP-0 | fp32 | BaTiO₃ 20,480 | 8472.66 | 8472.02 | +0.01% | 9354.20 | 2,417,369 | 1606 | 5719 |
| MP-0 | mixed | Si 512 | 253.60 | 253.65 | -0.02% | 299.41 | 2,018,569 | 1696 | 1397 |
| MP-0 | mixed | Si 64 | 148.08 | 140.84 | +4.89% | 165.19 | 454,413 | 1696 | 1341 |
| MP-0 | mixed | Si 4,096 | 1122.72 | 1121.98 | +0.07% | 1229.73 | 3,650,682 | 1696 | 2033 |
| MP-0 | mixed | Si 32,768 | 7844.55 | 7845.53 | -0.01% | 8797.58 | 4,176,643 | 1696 | 6491 |
| MP-0 | mixed | BaTiO₃ 20,480 | 7470.14 | 7470.48 | -0.01% | 8249.43 | 2,741,456 | 1726 | 5853 |
| MP-0 | fp64 | Si 512 | 421.68 | 421.54 | +0.03% | 469.72 | 1,214,588 | 1974 | 1577 |
| MP-0 | fp64 | Si 64 | 172.56 | 164.28 | +4.80% | 210.52 | 389,591 | 1974 | 1473 |
| MP-0 | fp64 | Si 4,096 | 2247.02 | 2212.43 | +1.54% | 2370.79 | 1,851,356 | 1974 | 2773 |
| MP-0 | fp64 | Si 32,768 | 16584.22 | 16362.83 | +1.33% | 17524.25 | 2,002,587 | 1974 | 11477 |
| MP-0 | fp64 | BaTiO₃ 20,480 | 15619.06 | 15377.23 | +1.55% | 16451.74 | 1,331,839 | 1974 | 10269 |
| MPA-0 | fp32 | Si 512 | 287.53 | 278.17 | +3.26% | 297.15 | 1,840,588 | 1020 | 1057 |
| MPA-0 | fp32 | Si 64 | 148.37 | 148.21 | +0.11% | 160.61 | 431,828 | 1099 | 1001 |
| MPA-0 | fp32 | Si 4,096 | 1298.73 | 1293.08 | +0.43% | 1436.27 | 3,167,630 | 1189 | 1711 |
| MPA-0 | fp32 | Si 32,768 | 9436.39 | 9437.32 | -0.01% | 9927.56 | 3,472,174 | 1383 | 6521 |
| MPA-0 | fp32 | BaTiO₃ 20,480 | 8632.52 | 8633.38 | -0.01% | 9357.15 | 2,372,187 | 1874 | 6193 |
| MPA-0 | mixed | Si 512 | 266.01 | 266.12 | -0.04% | 301.00 | 1,923,955 | 1874 | 1257 |
| MPA-0 | mixed | Si 64 | 150.16 | 149.57 | +0.39% | 166.44 | 427,890 | 1874 | 1201 |
| MPA-0 | mixed | Si 4,096 | 1159.82 | 1159.84 | -0.00% | 1227.87 | 3,531,512 | 1874 | 1893 |
| MPA-0 | mixed | Si 32,768 | 8109.09 | 8105.47 | +0.04% | 8809.17 | 4,042,701 | 1874 | 6629 |
| MPA-0 | mixed | BaTiO₃ 20,480 | 7684.92 | 7681.39 | +0.05% | 8252.21 | 2,666,185 | 1876 | 6467 |
| MPA-0 | fp64 | Si 512 | 434.26 | 433.66 | +0.14% | 468.78 | 1,180,654 | 1876 | 1389 |
| MPA-0 | fp64 | Si 64 | 185.14 | 176.85 | +4.48% | 210.03 | 361,881 | 1876 | 1285 |
| MPA-0 | fp64 | Si 4,096 | 2292.83 | 2268.50 | +1.06% | 2372.67 | 1,805,602 | 1876 | 2589 |
| MPA-0 | fp64 | Si 32,768 | 17240.02 | 16934.41 | +1.77% | 17720.44 | 1,934,996 | 1876 | 11831 |
| MPA-0 | fp64 | BaTiO₃ 20,480 | 16072.07 | 15785.50 | +1.78% | 16703.68 | 1,297,393 | 2367 | 11177 |

## Deterministic moving-frame checks

Job 1010843 compared 4ccdf968 and bb0d93b7 in deterministic mode. The three frames per case are calls one, five and six with a stable topology and independently perturbed positions. The fp64 reference uses the original spline. These are numerical differences from another TurboMACE evaluation. See the regression suite for CPU exact radial checks.

| Candidate | Reference | Changed frames | Max ΔE eV/atom | Max ΔF eV/Å | Max Δstress eV/Å³ | Max relative force norm | Max relative strain derivative norm |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | fp32 | 0/30 | 0 | 0 | 0 | 0 | 0 |
| fp32 | fp64 | 30/30 | 1.15e-07 | 5.74e-06 | 7.2e-09 | 2.21e-06 | 4.94e-07 |
| mixed | mixed | 0/30 | 0 | 0 | 0 | 0 | 0 |
| mixed | fp64 | 30/30 | 2.01e-07 | 4.65e-06 | 5.22e-08 | 1.76e-06 | 3.1e-06 |
| fp64 | fp64 | 0/30 | 0 | 0 | 0 | 0 | 0 |

Existing warnings about sampled stored fp32 spline coefficients above the requested grid tolerance persisted. No tolerance was relaxed. Ordinary atomic accumulation can also vary between calls.

## Regression suite

Job 1010842 compared 4ccdf968 and bb0d93b7 across the 15 MPA-0 cases on a single shared-node B200. Each build used 180 warmups and nine samples of 30 iterations. The oxide in this suite is SrTiO₃. The native comparison above uses BaTiO₃. The suite checks energy, forces and stress against the CPU exact radial engine. The benchmark runner marked the node uncontrolled. These times are indicative.

| Case | Baseline ms | Combined ms | Time saved | Atom-steps/s | Peak RSS before validation MiB | Device snapshot MiB | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| mpa1000-fp32 | 0.5185 | 0.5186 | -0.02% | 1,928,362 | 1174 | 1114 | pass |
| mpa1000-fp64 | 0.7710 | 0.7489 | +2.87% | 1,335,239 | 1378 | 1472 | pass |
| mpa1000-mixed | 0.4282 | 0.4282 | -0.00% | 2,335,573 | 1174 | 1340 | pass |
| mpa20480-fp32 | 8.4948 | 8.4950 | -0.00% | 2,410,839 | 1236 | 2674 | pass |
| mpa20480-fp64 | 15.8873 | 15.6129 | +1.73% | 1,311,732 | 1384 | 4352 | pass |
| mpa20480-mixed | 7.5512 | 7.5509 | +0.00% | 2,712,262 | 1238 | 2876 | pass |
| mpa4096-fp32 | 1.4204 | 1.4203 | +0.01% | 2,883,880 | 1209 | 1344 | pass |
| mpa4096-fp64 | 2.4321 | 2.3961 | +1.48% | 1,709,421 | 1409 | 1892 | pass |
| mpa4096-mixed | 1.2175 | 1.2177 | -0.01% | 3,363,746 | 1206 | 1572 | pass |
| mpa5000-fp32 | 2.3357 | 2.3357 | -0.00% | 2,140,675 | 1156 | 1442 | pass |
| mpa5000-fp64 | 4.0781 | 3.9779 | +2.46% | 1,256,950 | 1332 | 2040 | pass |
| mpa5000-mixed | 2.0031 | 2.0034 | -0.01% | 2,495,773 | 1171 | 1646 | pass |
| mpa512-fp32 | 0.3084 | 0.3006 | +2.50% | 1,703,049 | 1174 | 1052 | pass |
| mpa512-fp64 | 0.4678 | 0.4602 | +1.64% | 1,112,664 | 1378 | 1378 | pass |
| mpa512-mixed | 0.2823 | 0.2824 | -0.02% | 1,813,339 | 1172 | 1278 | pass |

Previous build peak process RSS reached 1465 MiB before validation and 6808 MiB including validation. The largest post-timing device snapshot was 4352 MiB.

Combined build peak process RSS reached 1409 MiB before validation and 6811 MiB including validation. The largest post-timing device snapshot was 4352 MiB.

## Final fp32 forward schedule on B200

The original comparison used 4ccdf968 as the baseline. Job 1010887 compared that baseline with 8137bce1, including upstream 2b6c3a89, on Si 512 and Si 1,000. Both builds used the same integration environment and a shared B200. The first size exercises the revised scheduler and the second checks the fallback. Both passed the exact radial reference check.

| Case | Before ms | Final ms | Time saved | Atom-steps/s | Peak process RSS before validation MiB | Device snapshot MiB |
|---|---:|---:|---:|---:|---:|---:|
| mpa1000-fp32 | 0.5169 | 0.5169 | -0.00% | 1,934,737 | 1175 | 1114 |
| mpa512-fp32 | 0.3068 | 0.3001 | +2.17% | 1,706,170 | 1173 | 1052 |

The wider trial slowed MPA-0 Si 1,000 by 1.90%. Restricting the new paired fp32 forward path to three to four rows per SM preserved Si 1,000 performance. Job 1010866 checked the final CUDA source on both models. The 120 deterministic output arrays matched exactly and the 156 arrays with atomic accumulation passed the tolerance check. Three dispatch tests passed in job 1010867.

The isolated fp64 forward trial saved 0.74–1.55% on large calls. The grouped fp64 product trial saved 0.30–0.52% on complete row tiles and 0.96–1.59% on partial tiles. The 32 receiver variants and three density cache trials for #807 produced no reliable end-to-end gain, so this change leaves that path alone.

## Effect of repeated-environment grouping on B200

The same compiled engine and the same GPU were used for each set of four measurements. A ratio below one means a shorter TurboMACE call. The **on** option requests grouping and may fall back. Actual activation is counted from the number of representative rows.

| Fixture | Cases | Auto active | Off wins vs Symmetrix | On wins | Auto wins | Median auto speedup vs off | Median auto speedup vs Symmetrix |
|---|---:|---:|---:|---:|---:|---:|---:|
| moving | 30 | 0 | 30 | 19 | 30 | 1.000× | 1.091× |
| fixed | 30 | 18 | 30 | 30 | 30 | 3.610× | 4.080× |
| decimal | 12 | 0 | 12 | 12 | 12 | 1.000× | 1.085× |
| displaced | 6 | 6 | 6 | 6 | 6 | 3.374× | 3.672× |
| vacancy | 6 | 6 | 6 | 6 | 6 | 3.446× | 3.676× |

Fixed controls use exactly representable lattice constants. The decimal cases use ordinary decimal lattice constants, where rounding can prevent exact matches. Timings cover warm native calls. They exclude initial classification. Each comparison uses the median of two rounds in reverse order. Jobs 1010848–1010853 cover the full matrix and 1010868–1010869 repeat the affected fp32 Si 512 cases. The automatic policy avoided grouping on every moving input. Enabling grouping can change the last bits of the results.

## Output checks against grouping off

| Setting | Precision | Max energy per atom (eV) | Max force component (eV/Å) | Max stress component (eV/Å³) |
|---|---|---:|---:|---:|
| auto | fp32 | 6.95e-07 | 2.57e-06 | 4.7e-08 |
| auto | mixed | 4.69e-07 | 2.45e-06 | 7.52e-08 |
| auto | fp64 | 1.24e-14 | 4.01e-15 | 2.95e-15 |
| on | fp32 | 6.95e-07 | 2.61e-06 | 5.5e-08 |
| on | mixed | 4.69e-07 | 2.41e-06 | 6.52e-08 |
| on | fp64 | 1.24e-14 | 4.32e-15 | 2.95e-15 |
