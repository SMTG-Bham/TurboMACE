# CUDA dense projections on moving MPA-0 structures

17 December 2026 · Round 45 · #929 · Baskerville B200 · CUDA 13.3

**Keep the existing projections.** The receiver improvement from #807 survives a four-way test. After enabling it, changing the reverse order of work saves a median 0.02% across six cases. This does not justify another dispatch path.

## What the engine runs

Trace 1020013 records four maps after load-time composition. Both passes use contiguous channel rows, with a row per atom and magnetic component in each block. Reverse applies the transposed weights. The only output readers in order are the symmetric contraction, readout, convolution and final symmetric contraction. There is no consecutive pair of constant maps left. The two maps with the same input have different output gradients. The second message map has ten paths sharing four gradients, in groups of 2, 3, 3 and 2. MP-0 with exact fp32 zeros follows a smaller two-path scalar version at this point.

Job 1020003 used 32 profiled ASE evaluations after warmup. On mixed MPA-0 Si 4,096 the dense kernels took 212.78 µs in a separate profile of a 1,128.15 µs call. Times below are device activity in µs per call. The 512-channel map uses the same kernel name twice, so its time covers both passes.

| Map | Input → output | Forward | Reverse |
| --- | --- | ---: | ---: |
| First interaction, folded into basis | 2,048 → 2,048 | 19.24 | 18.77 |
| Element readout | 512 → 20 | 4.90 | 6.64 |
| Second interaction input | 512 → 512 | 23.43 combined | included |
| Second message | 5,120 → 2,048 | 70.76 | 69.05 |

Both symmetric contractions consume the existing layout and need its values again for gradients. No layout conversion can simply be removed. Moving the division from the consumer into the projection with `TM_SYMCON_DIVF=0` slowed all twelve large fp32 and mixed comparisons by a median 1.09% (1020041).

## Reverse gradient sharing

* Two products sharing 64 rows per block increased median wall time 0.87% in ten mixed comparisons (1020018). Dense activity on Si 4,096 rose from 213.81 to 223.35 µs (1020038).
* Grouping adjacent blocks that read the same gradient preserved independent products. This saved 0.11% at the median over the same ten comparisons (1020075). These include irregular 4,095 and 4,097 atom shapes. The latter was subsampled from Si 32,768 and is a dispatch control with different density.
* A grouped matrix load from shared memory failed the output check (1020056). After declaring the inline assembly's memory dependency, it passed the screening comparison but slowed all four Si 4,095 and 4,096 calls by a median 0.46% (1020077). Exclude the stale fp32 object in 1020043–44. Both objects were rebuilt for the subsequent trials.

## Interaction with the receiver

Job 1020095 used four separate processes on the same GPU, rotating and reversing the order over eight rounds. Each round has 30 warmups and 96 timed calls for Si 4,096 or 32 for larger cases. Native reuses a device graph with 0.012 Å extra skin. ASE handles its neighbours. Perturbations are uniform within ±0.003 Å. All paths request energy, forces and virial or stress. Wall times are medians of round medians in µs. The final column measures the incremental saving of grouping after enabling the receiver.

| Case | 4bd0cb68 | Receiver | Grouping | Both | Increment |
| --- | ---: | ---: | ---: | ---: | ---: |
| Si 4,096 ASE | 1,127.90 | 1,093.74 | 1,126.53 | 1,094.23 | −0.05% |
| Si 4,096 native | 1,073.27 | 1,038.43 | 1,073.92 | 1,038.73 | −0.03% |
| Si 32,768 ASE | 7,891.45 | 7,579.42 | 7,847.72 | 7,573.39 | 0.08% |
| Si 32,768 native | 7,763.63 | 7,486.22 | 7,765.89 | 7,472.13 | 0.19% |
| BaTiO₃ 20,480 ASE | 6,967.50 | 6,724.06 | 6,938.04 | 6,703.53 | 0.31% |
| BaTiO₃ 20,480 native | 6,930.29 | 6,647.21 | 6,921.94 | 6,673.74 | −0.40% |

Shared nodes, controlled=false. These are experimental comparisons against the Round 44 build. The combined build has its own accuracy, throughput, memory and external-reference checks.
