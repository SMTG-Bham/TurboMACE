# CUDA on moving structures, round 44

16 December 2026 · Baskerville NVIDIA B200 · CUDA 13.3 · issues #929 and #807

Reference is main at `b6dea549`. Each paired comparison ran on the same allocated GPU. The main matrix used shared nodes. The separate suite rerun used an exclusive allocation. The records have `controlled=false`. Warm timings exclude process startup, model loading and compilation. No timing here establishes an advantage on other devices.

## Moving single calls

The median saving over main was **5.99%**, with 53/60 faster. Against experimental Symmetrix 0.3.1 MACEFoundation, 19/60 took at most half the time on all three runs. Taking the median across runs for each case, then across all cases, gives **22.29%**. The runs separately gave 22.30%, 22.09% and 22.45%.

Percent of time saved against experimental Symmetrix, median of three independent runs. Each case uses 100 × (1 − TurboMACE time / reference time).

| Model | Precision | API | Si 64 | Si 512 | Si 4096 | Si 32768 | BaTiO₃ 20480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP-0 | fp32 | native | 49.6 | 52.9 | 59.7 | 66.9 | 64.5 |
| MP-0 | fp32 | ASE | 54.4 | 54.7 | 59.1 | 66.1 | 63.9 |
| MP-0 | mixed | native | 51.1 | 52.2 | 60.7 | 66.3 | 64.3 |
| MP-0 | mixed | ASE | 55.1 | 54.7 | 58.2 | 65.3 | 63.6 |
| MP-0 | fp64 | native | 25.9 | 20.0 | 17.0 | 15.7 | 17.5 |
| MP-0 | fp64 | ASE | 32.5 | 23.0 | 15.9 | 15.7 | 17.8 |
| MPA-0 | fp32 | native | 28.4 | 14.6 | 17.8 | 19.4 | 20.6 |
| MPA-0 | fp32 | ASE | 36.0 | 21.5 | 19.0 | 19.8 | 21.0 |
| MPA-0 | mixed | native | 28.9 | 19.8 | 13.0 | 14.9 | 14.9 |
| MPA-0 | mixed | ASE | 33.6 | 26.1 | 14.0 | 15.8 | 15.3 |
| MPA-0 | fp64 | native | 24.5 | 16.1 | 16.3 | 16.0 | 17.4 |
| MPA-0 | fp64 | ASE | 29.2 | 20.7 | 14.8 | 15.4 | 17.5 |

The inputs use the reference structures from `bench.compare_native` and independent uniform coordinate offsets of ±0.003 Å from NumPy generator seed 0. The model is reused in order Si 64, 512, 4096, BaTiO₃ 20480 and Si 32768, first native then ASE. The native call updates positions on a prepared device graph with 0.012 Å skin and calls `compute_graph` with force and virial outputs. Symmetrix uses its native evaluator with coordinate arrays and handles its own neighbours. This compares warm public interfaces with matched outputs and different list ownership. ASE uses both calculators with energy, forces and stress requested.

Each round warms 30 calls, then times 96 calls through 4096 atoms and 32 above. The separate main comparison alternates six rounds between processes. The three comparisons with Symmetrix cycle through all six orders of the ordinary model, a packing control and the reference. Only the ordinary model is scored. Each run uses the median of six within-round median wall times. The Symmetrix reference is distinct from the XL package.

The new build saved a median 10.45% on MP-0 and 3.34% on MPA-0 against main. The largest slowdown was 0.76%. A separate exclusive allocation (1019825) repeated all 60 comparisons against main with the candidate first. It saved 6.28% overall, with 56 wins and a maximum slowdown of 0.25%. MPA-0 mixed changed little, taking 0.06% more time on the shared node and 0.10% less on the exclusive node.

The three MP-0 Si64 native fp32 savings were 49.58%, 50.96%, 48.81%. All samples are retained.

## Loading and first calls

In separate fresh-model tests, both workers first imported the libraries and initialised CUDA. Each geometry had an untimed priming round, followed by six alternating trials and a separate 12-trial run in reverse structure order. Every trial loaded a model, constructed its ASE calculator, requested energy, forces and stress and timed another 32 moving calls.

Across 30 cases the median time for load plus first evaluation rose 1.32% in run 1. Subsequent calls saved 5.97%. For MPA-0 fp64 BaTiO₃, load plus first evaluation went from 146.39 to 158.30 ms. Subsequent calls went from 14.13 to 12.45 ms. Recovering the setup cost took about 8 additional calls.

In run 2, load plus first evaluation rose 1.74% at the median. Subsequent calls saved 5.88%. For MPA-0 fp64 BaTiO₃, load plus first evaluation went from 145.40 to 160.57 ms. Subsequent calls went from 14.05 to 12.46 ms. Recovering the setup cost took about 10 additional calls.

An exclusive-node repeat of run 2 (1019807) found a 0.51% increase in load plus first evaluation across all 30 cases and a 5.86% saving on subsequent calls. All five MPA-0 fp64 load-plus-first times increased by 4.4–13.8%. BaTiO₃ rose from 138.94 to 158.07 ms and recovered the setup cost after about 13 additional calls. For short runs, measure elapsed time including model load and table construction.

## Thermal trajectories

Here plain `compute(atoms)` and the native reference evaluator receive positions without supplied lists. ASE again requests all three outputs. Use two independently equilibrated seeds, 44103 and 44129. For each seed take 192 successive 1 fs NVE frames after Langevin equilibration. Warm the first 32 of the combined 384 frames. The six alternating wall-clock means include rebuilds, the change of seed, synchronization and stalls. Each case uses the median of the six means.

| API | Wins | At half time | Median saved | Minimum saved |
| --- | ---: | ---: | ---: | ---: |
| compute | 30/30 | 8/30 | 30.34% | 9.60% |
| ase | 30/30 | 10/30 | 32.96% | 9.12% |

Separate native NVE driver timings used 16 alternating 512-step blocks on each of 42 cases, including hot aluminium and an alloy. The median time saving against main was 6.39% with 40/42 faster and a maximum slowdown of 0.07%. These use full forces throughout.

## Regression checks

The first shared-node run passed 15/16. MPA-0 fp64 mpsto12 slowed by 28.79%. The five samples in ms were 13.156, 41.499, 9.699, 9.319 and 9.277 on main and 14.189, 13.147, 8.353, 12.491 and 8.438 on this branch. We repeated both complete suites on an exclusive node (1019745). The table shows that repeat.

The two eight-case `bench.suite compare` reports use the same checkpoint, inputs and GPU within each comparison. Time is µs per call, throughput is millions of atom-steps/s, RSS is process peak MiB and PyTorch peak is allocated MiB. Each pair reads main → candidate. Native allocations are outside the PyTorch peak. Device memory sampled after timing does not measure a peak.

| Model | Case | Time | Throughput | Peak RSS | PyTorch peak | Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPA-0 | si2-fp32 | 165.9 → 146.2 | 0.386 → 0.438 | 1133 → 1136 | 0.16 → 0.16 | 11.9% |
| MPA-0 | si4-fp32 | 325.6 → 321.1 | 1.573 → 1.595 | 1150 → 1159 | 1.26 → 1.26 | 1.4% |
| MPA-0 | si2-fp64 | 194.8 → 191.3 | 0.329 → 0.335 | 1085 → 1095 | 0.16 → 0.16 | 1.8% |
| MPA-0 | si4-fp64 | 483.1 → 455.8 | 1.060 → 1.123 | 1111 → 1122 | 1.26 → 1.26 | 5.6% |
| MPA-0 | mpsi8-fp32 | 2180.2 → 2128.6 | 1.879 → 1.924 | 1863 → 1866 | 4.08 → 4.08 | 2.4% |
| MPA-0 | mpsto12-fp32 | 6389.9 → 6036.4 | 1.352 → 1.431 | 3378 → 3381 | 13.58 → 13.58 | 5.5% |
| MPA-0 | mpsi8-fp64 | 3164.2 → 3040.7 | 1.294 → 1.347 | 1824 → 1828 | 4.08 → 4.08 | 3.9% |
| MPA-0 | mpsto12-fp64 | 9427.1 → 8364.1 | 0.917 → 1.033 | 3336 → 3343 | 13.58 → 13.58 | 11.3% |
| MP-0 | si2-fp32 | 140.1 → 114.2 | 0.457 → 0.560 | 980 → 986 | 0.16 → 0.16 | 18.5% |
| MP-0 | si4-fp32 | 222.3 → 202.6 | 2.303 → 2.527 | 1070 → 1074 | 1.26 → 1.26 | 8.9% |
| MP-0 | si2-fp64 | 184.3 → 176.2 | 0.347 → 0.363 | 936 → 945 | 0.16 → 0.16 | 4.4% |
| MP-0 | si4-fp64 | 450.3 → 424.0 | 1.137 → 1.208 | 1027 → 1029 | 1.26 → 1.26 | 5.8% |
| MP-0 | mpsi8-fp32 | 1552.0 → 1500.4 | 2.639 → 2.730 | 1776 → 1783 | 4.08 → 4.08 | 3.3% |
| MP-0 | mpsto12-fp32 | 4519.9 → 4294.5 | 1.912 → 2.012 | 3213 → 3221 | 13.58 → 13.58 | 5.0% |
| MP-0 | mpsi8-fp64 | 3080.5 → 2975.0 | 1.330 → 1.377 | 1738 → 1732 | 4.08 → 4.08 | 3.4% |
| MP-0 | mpsto12-fp64 | 8838.5 → 8562.7 | 0.978 → 1.009 | 3172 → 3176 | 13.58 → 13.58 | 3.1% |

16/16 passed the 3% gate. Small differences on a shared machine are inconclusive. Compact fp64 angular records can still increase memory if short-distance checks require a denser grid. A successful result must respect the configured budget.

A separate monitor sampled GPU memory for the calculator process every 20 ms in fresh ASE workers (1019748). For Si 32,768 and BaTiO₃ 20,480, the four fp64 comparisons saved 44–176 MiB. Across the eight reduced-precision pairs, six were unchanged and the other two grew by 6 and 44 MiB. This includes the context and may miss transient allocations.

## Accuracy and scope

Against double-precision mace-torch, main passed 58/60 ordinary cases and 15/48 deliberately difficult cases (1019840). The candidate passed 60/60 and 16/48 respectively (1019686). The additional passes were all MP-0 mixed stress comparisons, including both BaTiO₃ 2,560 frames. The maxima below cover the ordinary cases. The two sets have different distributions. Absolute limits for energy per atom, force and stress components are 5e-10 eV, 1e-6 eV/Å and 1e-8 eV/Å³ in fp64, and 5e-7, 1e-5 and 5e-8 in reduced precision. The hard set includes close contacts and strongly disturbed structures. Sampled radial validation is not a universal error bound.

| Precision | Max energy / atom | Max force component | Max stress component |
| --- | ---: | ---: | ---: |
| fp64 | 4.56e-10 | 2.26e-07 | 6.34e-10 |
| mixed | 1.71e-07 | 2.16e-06 | 4.6e-08 |
| fp32 | 1.15e-07 | 4.93e-06 | 1.17e-08 |

The broader 1,309-structure check uses a fresh calculator per element set. Each case must meet all three limits in two fp64 or six reduced-precision repeats. The inputs include distorted solids, hot liquids, surfaces, alloys, short contacts and thermal or strained snapshots. Results depend on summation order and the elements already prepared. Several structures close to the thresholds pass intermittently even on main.

| Model | Precision | Main passed | Candidate passed | New passes | New misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| MP-0 | fp32 | 1227 | 1225 | 1 | 3 |
| MP-0 | mixed | 1205 | 1206 | 2 | 1 |
| MP-0 | fp64 | 1296 | 1296 | 0 | 0 |
| MPA-0 | fp32 | 1200 | 1199 | 1 | 2 |
| MPA-0 | mixed | 1173 | 1173 | 3 | 3 |
| MPA-0 | fp64 | 1234 | 1307 | 73 | 0 |

In the larger screen, nine reduced-precision cases first passed on main and missed on this branch. All nine missed at least once on both builds during two blocks of 2,048 evaluations per build with the order reversed (1019737). Five passed less often on the branch. On one dense MP-0 fp32 structure the number meeting all limits fell from 3,059 to 2,752 despite a smaller worst stress error (5.98e-8 to 5.91e-8 eV/Å³). An already-failing hot MP-0 mixed case dropped from 643 to 483, while another improved from 1,833 to 2,728. The changes do not guarantee equal accuracy on every input.

The rank-32 first convolution requires a compatible three-element model. Reusing the same model across silicon and BaTiO₃ can leave four elements prepared and prevent this reduction. In a separate 20,480-atom BaTiO₃-first comparison the projection saved 4.7% native and 4.6% ASE over the otherwise identical implementation without projection. Fitting and the coverage test can cost more than they save on short runs or rapidly changing neighbourhoods. The table above retains the original order.

An ordered sender pass caused a 45.9% slowdown on a 23-atom MPA-0 native call and introduced a force miss on a three-atom Si₂O contact. The final version drops that change. For up to four atoms and twelve edges it keeps the fp32 spline lookup separate and retains the full angular reduction for the sparse fp32 receiver. Two Si₂O contacts each passed 4,096 consecutive comparisons against the double-precision oracle and two further blocks of 2,048. Across 28 small cases, measured savings against main ranged from 0.4% to 28.2%.

## Profiles and testing

Summed CUDA activity over 14 warmed calls in each profile (1019685, 1019721) places a median 62.9% of large native MPA-0 GPU time in the forward convolution and receiver, against 43.5% for MP-0. This covers Si 32,768 and BaTiO₃ 20,480 across three precisions with a separate process for each structure. These proportions exclude host overhead.

The CUDA backend suite ran 966 tests (1019683). Of these, 932 passed, 27 skipped and seven failed. All seven also failed on main (1018298). They cover atomic energy output, element selection, receiver channel selection, readout and three symmetric-contraction cases. The initial main comparison also lacked the NVRTC helper for three tests. Those passed after deployment. All 17 additional tests are included. A separate focused run passed 132 with one skip and 11 passing subtests. HIP transpilation and provider checks passed 30 with six passing subtests. No AMD device was timed. All 42 deterministic output comparisons with main were identical. Strict documentation builds raised the same 38 warnings on both revisions.

A separate three-atom MP-0 fp32 diagnostic with JIT disabled raised a CUDA invalid-argument error on both main and this branch (1019853). The same test completed with JIT enabled.

The default path excludes approximate dynamics, pruning nonzero coefficients and the single-element low-rank experiment.

Baskerville job identifiers for this snapshot are jetty-1019688, repjetty-1019702, confirmjetty-1019711, livejetty-1019700 and jettymd-1019701.
