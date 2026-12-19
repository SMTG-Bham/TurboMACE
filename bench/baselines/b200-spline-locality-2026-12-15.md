# B200 spline locality and scheduling decision for #787

Baskerville, 15 December 2026, one NVIDIA B200 per job, shared nodes. These are diagnostic measurements with uncontrolled timing.

**Keep the guarded 2,048-receiver schedule in the combined build. No further adaptive selector is planned without new evidence.** The eligible fp32 paired forward kernel visits a 64-channel slab across a complete receiver tile. Partial tiles retain row order. Halo and split launches stay on their existing paths. The experimental selector and diagnostic copies of ordered rows are excluded from production.

## Software locality measurement

Job 1011464 replayed the ordered spline row IDs recorded by the fp32 diagnostic from job 1011416. Use the first perturbed frame on a resident graph with 0.012 Å skin. For both MP-0 and MPA-0, compare Si 32,768, BaTiO₃ 20,480 with and without an additional 0.08 Å rattle, and liquid Al 32,000. For each aligned group of logical warp IDs, count the distinct pairs of spline row and 64-channel slab touched by active edges. Sum over groups. A final incomplete tile uses the original interleaved mapping. Each schedule visits every active edge once for each slab.

Compared with no permutation, the 2,048-row schedule reduced the sum of distinct pairs by 36.5–46.3% in 128-warp groups and 44.9–47.8% in 2,048-warp groups. At 4,096 warps the difference vanished in all eight cases because both schedules cover the same two slabs for each complete tile. On MPA-0 BaTiO₃ the 2,048-warp reductions were 47.8% and 47.4% with the original and extra rattle respectively, even though the number of distinct spline rows rose from 503 to 1,784.

The count measures logical reuse opportunities. Hardware warp interleaving, prefetch, capacity and eviction can alter traffic. Nsight Compute denied L1 and L2 hit-rate metrics in job 1011420. Job 1011463 confirmed restricted performance counters on another B200. The cache hit-rate hypothesis remains unverified.

## Evidence for keeping a fixed width

Job 1011420 compared 512, 2,048 and 4,096 rows and no permutation, each in two processes run in opposite orders with 32 warm-ups and 40 timed moving calls. Across 22 held-out MP-0 and MPA-0 cases the sampled predictor saved 0.024% on average before selection overhead. A full histogram saved 0.034%. Picking the fastest schedule per case after timing saved only 0.065%, while omitting the permutation increased wall time by 0.87%. The earlier device-side selection trial 1010562 cost 0.2–0.6%. An apparent 2.02% gain on MP-0 Si 4,096 disappeared on a second B200 in job 1011426. The 2,048 and 512 schedules took 1,251.212 and 1,251.214 µs respectively.

Even the fastest choice in hindsight saved only 0.032% across the five MPA-0 Langevin cases in job 1011422. They covered 300–1,250 K, 0.15–0.4 Å skins and included liquid aluminium and quenched silica. Each process timed three 80-step runs after one warm-up trajectory. The nonscalar paired kernel used 167 registers and zero local bytes at every width. All 576 deterministic replay comparisons in job 1011420 matched exactly. Earlier job 1010585 checked split and halo ranges separately. Ordinary atomic MD had maximum final differences of 2.23e-8 Å in position and 2.61e-6 eV/Å in force.

Revisit adaptive scheduling if a new architecture or workload shows a reproducible end-to-end benefit after selection cost. Hardware cache counters would help identify the mechanism. The present dispatch decision rests on wall time.
