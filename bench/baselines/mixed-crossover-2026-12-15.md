# Mixed linear crossover on compressed cells, 15 December 2026

The earlier mixed linear crossover on SM80 (256 atoms) and SM100 (512 atoms) now requires at most 64 directed graph edges per atom on average, including skin edges. Above that density the default keeps the existing small-row arithmetic through 768 atoms. Explicit tuning options retain their meaning. This decision uses graph dimensions already available on the host. It adds no device reduction or synchronisation.

The following measurements cover **B200 only**. Each job used a single NVIDIA B200 on a shared Baskerville node, CUDA 13.3 and the tm-810 environment. Main is `40a7e123`, combined is `b8b01ff8`, guarded adds the density condition. Times are indicative. No node was reserved exclusively.

## Isolating the change

Job 1011781 compared each mixed calculation to a common exact radial fp64 reference from the combined build. The first-layer basis and the node linears each use compensated Tensor Core arithmetic. Disabling both at once would conflate their effects. The table reports absolute error in energy per atom in eV on rattled compressed Si512 with a 1.30 Å pair.

| Mixed variant | MPA-0 | OMAT |
|---|---:|---:|
| Main | 9.534e-07 | 1.103e-07 |
| Before wide-tile changes at 9c9a3748 | 1.905e-06 | 1.292e-06 |
| Combined | 1.905e-06 | 1.292e-06 |
| Previous crossover only, `TM_LIN_SMALL_N=768` | 9.534e-07 | 1.103e-07 |
| Basis disabled only, `TM_MX_BFWD=0` | 1.025e-06 | 1.204e-06 |
| Both previous crossover and basis disabled | 5.329e-08 | 3.08e-08 |
| Previous crossover only for linear 2, two paths | 1.372e-06 | 6.3e-07 |
| Previous crossover only for linear 3, ten paths | 1.48e-06 | 7.302e-07 |
| 16-wide scaling, `TM_MX_K32=0` | 1.546e-07 | 1.088e-07 |

Returning either linear 0 or 1 to the earlier selection alone left both energy errors unchanged. Numbers use the zero-based linear indices printed by `TM_DEBUG=1`. The per-layer experiment disabled the earlier crossover for one index at a time after model preparation identified each layer. The two affected layers jointly account for the change introduced by the 512-row crossover in `7a4f9365`. The later wide-tile specialisation did not introduce it.

## Accuracy after the guard

Job 1011793 used the same exact fp64 reference protocol. Si512 at a lattice constant of 5.43 Å has 46.0 edges per atom, 4.60 Å has 84.6 and 4.20 Å has 98.0. The contact case additionally moves atom 1 along the bond to atom 0. The Si640 and Si1000 cells use 4.20 Å. Each cubic diamond supercell uses 0.02 Å Gaussian displacements with seed 917. The graph skin is 0.015 Å. E is absolute energy error in eV/atom. Guarded site energy, force and stress columns are maxima of absolute component differences across two runs, in eV, eV/Å and eV/Å³.

| Model, case | Main E | Combined E | Guarded E | Site | Force | Stress |
|---|---:|---:|---:|---:|---:|---:|
| MPA-0 512 ambient | 4.838e-08 | 1.102e-08 | 1.102e-08 | 7.075e-07 | 4.633e-07 | 1.472e-08 |
| MPA-0 512 at 4.60 Å | 3.989e-07 | 7.176e-07 | 3.989e-07 | 1.911e-06 | 2.654e-06 | 2.192e-07 |
| MPA-0 512 at 4.20 Å | 9.742e-07 | 1.867e-06 | 9.742e-07 | 7.346e-06 | 9.212e-06 | 7.681e-07 |
| MPA-0 512 contact | 9.534e-07 | 1.905e-06 | 9.534e-07 | 7.346e-06 | 1.223e-05 | 7.632e-07 |
| MPA-0 640 compressed | 9.523e-07 | 1.86e-06 | 9.523e-07 | 7.181e-06 | 9.44e-06 | 7.623e-07 |
| MPA-0 1000 compressed | 1.785e-06 | 1.785e-06 | 1.785e-06 | 5.863e-06 | 6.696e-06 | 1.343e-06 |
| OMAT 512 ambient | 1.097e-07 | 6.11e-08 | 6.11e-08 | 8.587e-07 | 7.897e-07 | 9.025e-09 |
| OMAT 512 at 4.60 Å | 2.582e-08 | 4.898e-07 | 2.582e-08 | 1.96e-06 | 2.34e-06 | 9.99e-08 |
| OMAT 512 at 4.20 Å | 8.901e-08 | 1.295e-06 | 8.901e-08 | 4.127e-06 | 4.143e-06 | 2.089e-07 |
| OMAT 512 contact | 1.103e-07 | 1.292e-06 | 1.103e-07 | 4.772e-06 | 1.343e-05 | 1.827e-07 |
| OMAT 640 compressed | 4.841e-09 | 1.268e-06 | 4.841e-09 | 5.071e-06 | 3.978e-06 | 1.874e-07 |
| OMAT 1000 compressed | 1.279e-06 | 1.279e-06 | 1.279e-06 | 3.727e-06 | 3.706e-06 | 6.697e-07 |

The density condition is a scheduling heuristic. It can also trigger when a large skin inflates the edge count and can miss local compression in a heterogeneous batch. It supplies no error guarantee. In particular, both the original and guarded paths exceeded 1e−6 eV/atom for compressed Si1000. The measured `TM_MX_K32=0` control reduced that case to 2.14e−7 on MPA-0 and 7.03e−8 on OMAT at additional cost. We left larger graphs unchanged. For high-pressure work check an exact fp64 reference. The existing OMAT sampled fp32 table warning remains.

The isolated regression test in `tests/backends/cuda/test_cuda_mixed_density.py` passed on SM100. It loads the MPA-0 checkpoint from `TM_REPEATED_MPA0` and checks energy and site energies against the original cutoff exactly, allowing small differences in atomic force and strain reductions. It moves between ordinary and dense graphs at fixed atom count.

## Timing

The profiled compressed contact calls in job 1011793 spent a median 31 µs in forward linears and 30 µs in backward linears on both models. The guard raised these to 41 and 42 µs respectively. These CUDA event times omit element-specific linear layers. A separate ordinary Si512 mixed graph comparison passed `bench.suite compare` in job 1011795, 268.68 to 268.53 µs, a 0.055% change within measurement noise. The separate process timing sweeps in those two jobs showed pronounced host jitter, including occasional medians above 1.5 ms.

Job 1011797 interleaved the same three builds on one B200. It kept separate Python processes resident, timed one at a time, exercised all six possible orders three times and discarded the initial round. Each value is the median of 18 medians of 100 calls, each after 35 warm-ups. Host coordinates change by up to 0.003 Å per component (seed 83). Each call returns energy, site energies, forces and strain derivative using a resident device graph. The final two columns compare guarded wall time to main and to combined before the guard. Negative means shorter.

| Si512 | Main µs | Combined µs | Guarded µs | Guarded atom-steps/s | vs main | vs combined |
|---|---:|---:|---:|---:|---:|---:|
| MPA-0 ambient | 457.35 | 385.56 | 383.35 | 1,335,592 | -16.18% | -0.57% |
| MPA-0 contact | 607.36 | 550.36 | 568.51 | 900,598 | -6.40% | +3.30% |
| OMAT ambient | 461.14 | 382.23 | 381.89 | 1,340,684 | -17.18% | -0.09% |
| OMAT contact | 612.11 | 543.57 | 567.27 | 902,565 | -7.32% | +4.36% |

On the contact workload the guard costs more than 3% compared with the unguarded branch. It restores the earlier energy accuracy and still saves over 6% of main's wall time in all four comparisons. The ambient cases keep the same kernel selection and their sub-percent differences should be treated as noise. Peak host RSS across both models was 1,223, 1,238 and 1,239 MiB respectively for the three builds. The independent device snapshots after the contact calls in job 1011793 were 1,004, 1,006 and 1,006 MiB for MPA-0 and 1,026, 1,032 and 1,032 MiB for OMAT. Snapshots include CUDA context memory and do not measure peak usage.

To repeat job 1011797 with three separate Python roots containing the corresponding compiled packages, invoke this command once per model.

```bash
python scripts/experiments/mixed_810/crossover.py mpa0.tmace --paths MAIN/python COMBINED/python GUARDED/python
```
