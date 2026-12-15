# Independent MPA-0 grids and single-element basis on B200 (#807)

Baskerville, 15 December 2026. CUDA 13.3 on a shared B200.
All measurements are indicative (`controlled=false`). The reference is
8db8d325. The new default skips sender species loads in the first convolution
on eligible full single-element graphs from 4,096 atoms. It pairs fp32
operations and uses the constant harmonic's unused gradient slot to reduce
the radial derivative in fp64. The order of that reduction is unchanged.

For the separate experiment, create a second MPA-0 medium file with
`turbomace bench split-radial mpa0.tmace mpa0-large.tmace` and set
`TM_GRID_STEPS=3` before loading the second file in fp64. The density pass
can compute the last convolution's indices while evaluating the first
grid. The original file is unchanged. The fixed budget applies to single
element pairs. Silicon uses 1,792 intervals for the 514 columns and 1,536
for the final 1,280. BaTiO3 uses the adaptive grids.

## Matched moving coordinates

Jobs 1012876 to 1012881 used a resident graph with a 0.012 angstrom skin.
The outputs are energy, forces and strain derivatives. Silicon used a
5.43 angstrom cubic diamond cell with a 0.02 angstrom rattle (seed 0).
Compressed and displaced cases use a linear scale of 0.88 and a rattle
of 0.12 angstrom, respectively. Each frame adds uniform displacements
of up to 0.003 angstrom per component (seed 29). Each process ran
a half-second burn, then three rounds with 32 warm calls and 100,
60 or 36 timed calls according to size. Times in microseconds are
medians of round medians, then medians over two processes in opposite
orders. Positive savings indicate lower time. RSS is the process high
water mark so far. GPU memory is a live device snapshot. Peak device memory was not sampled.

| MPA-0 fp64 | Previous | New default | Split | Split saving vs previous | Split atom-steps/s | RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Si 512 | 409.15 | 409.27 | 403.89 | 1.29% | 1,267,670 | 982 | 979 |
| Si 4096 | 2192.33 | 2184.34 | 2165.90 | 1.21% | 1,891,130 | 1112 | 1451 |
| Si 32768 | 16221.70 | 16167.24 | 15910.06 | 1.92% | 2,059,578 | 1301 | 4937 |
| BaTiO3 20480 | 15152.90 | 15149.30 | 15033.80 | 0.79% | 1,362,263 | 1301 | 4339 |
| Compressed 4096 | 2977.59 | 2964.48 | 2941.21 | 1.22% | 1,392,626 | 1301 | 1581 |
| Displaced 4096 | 2129.16 | 2115.21 | 2095.29 | 1.59% | 1,954,862 | 1301 | 1517 |

In job 1012886 the median first call on Si 512 with a fresh engine
kernel cache rose from 366 to 417 ms for the split export. With the
kernel cache populated it fell from 273.8 to 252.5 ms. These are three
runs per condition including node energies. For short runs, keep the
standard export unless the extra preparation pays off.

## Native calls against Symmetrix 0.3.1

Jobs 1012900 to 1012903 used the public MACEFoundation evaluator on
the same frames as TurboMACE within each pair. The sets of jobs above
and below have separate timings. Each engine had a 0.45 s burn and
30 warm calls per round, then 100 calls for 64 and 512 atoms and 40
otherwise. The table uses the median of two process medians, each over
three alternating rounds. Ratios below 1 favour TurboMACE.

| Export | Precision | Si 64 | Si 512 | Si 4096 | Si 32768 | BaTiO3 20480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp64 | 0.748 | 0.842 | 0.899 | 0.893 | 0.895 |
| MPA-0 | fp64 | 0.808 | 0.868 | 0.916 | 0.921 | 0.911 |
| MP-0 | mixed | 0.813 | 0.812 | 0.881 | 0.852 | 0.859 |
| MPA-0 | mixed | 0.850 | 0.827 | 0.901 | 0.881 | 0.876 |
| MP-0 | fp32 | 0.814 | 0.840 | 0.850 | 0.902 | 0.874 |
| MPA-0 | fp32 | 0.857 | 0.870 | 0.871 | 0.918 | 0.887 |
| MPA-0 split | fp64 | 0.810 | 0.857 | 0.911 | 0.902 | 0.904 |

## Effect on the fp64 model penalty

Job 1012882 interleaved four fresh processes per configuration on one
B200 with Si 32768. Each ran 32 warm calls, 32 timed calls, then a separate
20-call GPU trace. Times are medians in microseconds. Measure the model
penalty within this job. Separate jobs in the matrix used different GPUs.

| Model | Forward convolution | Reverse receiver | Density and ZBL | Native wall | Symmetrix wall |
|---|---:|---:|---:|---:|---:|
| MP-0 | 3498.90 | 6455.19 | separate | 15706.35 | 17579.95 |
| MPA-0 | 3634.28 | 6512.35 | 80.26 | 16130.22 | 17607.99 |
| MPA-0 split | 3518.32 | 6476.52 | 89.02 | 15895.41 | 17603.29 |

The extra MPA-0 time fell from 423.87 to 189.06 microseconds, a 55.4%
reduction. The forward gap fell from 135.38 to 19.42 microseconds.
Preparing a separate grid added 8.76 microseconds to density and ZBL.
MP-0 used a separate 30.82 microsecond location pass. The two MPA-0
runs use the same Symmetrix model. The small difference between its
wall times indicates run-to-run variability.

## Profile and numerical checks

* Job 1012819 on Si 32768 reduced the fp64 reverse basis kernel
  from 759.0 to 688.9 microseconds. Rewriting the derivative saved
  only another 2.3 microseconds in this kernel and altered rounding.
  The retained kernel keeps the original cubic derivative.
* In job 1012780 the original profiled fp64 MP-0 to MPA-0 difference
  was 279.84 microseconds. Forward convolution accounted for 114.39,
  receiver for 21.85, density and repulsion net of lookup for 48.64,
  scaled matrix kernels for 50.04, other device work for 40.32 and
  gaps for 4.60. Times come from one trace per run. Subtracting
  profiler totals from unrelated wall medians overstated host cost.
* Direct density accumulation in convolution left the repulsion and
  indexing pass in place. Even tuned, the two kernels together took
  1.7 to 2.1 microseconds longer on Si 32768 (1012804). Earlier scale
  loads also slowed large silicon (1012796 and 1012797).
* Quintic interpolation reduced the number of rows touched but added
  11 to 15% to wall time on large silicon (1012798 to 1012800).
  The experimental layout failed numerical checks on some small cells.
  Wider fp64 loads and a separately expanded derivative each cost
  over 1% on large silicon (1012801 and 1012802). None are enabled.
* Jobs 1012858, 1012861 and 1012864 compared 324 deterministic
  output arrays between the previous and new default over three
  moving frames, two models, three precisions and six geometries.
  Every array was bitwise equal. Independent grids change interpolation.
  Against exact CPU radial evaluation, the maximum fp64
  force difference on the tested fixtures was 5.84e-7 eV/angstrom
  (1012904). All 48 standard and split comparisons passed across eight
  fixtures and three precisions. Test the final code with
  `tests/backends/cuda/test_cuda_single_pair_grid.py` and
  `TM_REPEATED_MPA0` set to the original model. This includes
  graph replay, changing species and an exact GPU radial reference.

## Same-model suite comparisons

Standard export, job 1012898. The suite comparison returned `pass`.

| Case | Previous us | New us | New atom-steps/s | Previous peak RSS MiB | New peak RSS MiB | Change |
|---|---:|---:|---:|---:|---:|---:|
| mpasi4-fp32 | 245.65 | 245.80 | 2,082,988 | 1183 | 1186 | +0.06% |
| mpasi4-fp64 | 396.57 | 396.46 | 1,291,422 | 1151 | 1154 | -0.03% |
| mpasi4-mixed | 236.03 | 236.06 | 2,168,922 | 1182 | 1187 | +0.01% |
| mpasi8-fp32 | 1200.42 | 1197.84 | 3,419,501 | 1904 | 1909 | -0.22% |
| mpasi8-fp64 | 2136.25 | 2126.82 | 1,925,881 | 1871 | 1875 | -0.44% |
| mpasi8-mixed | 1078.97 | 1075.90 | 3,807,040 | 2047 | 2051 | -0.28% |
| mpasto12-fp32 | 3619.55 | 3618.83 | 2,387,511 | 3427 | 3430 | -0.02% |
| mpasto12-fp64 | 6404.94 | 6404.70 | 1,349,009 | 3399 | 3399 | -0.00% |
| mpasto12-mixed | 3121.83 | 3122.02 | 2,767,439 | 3562 | 3563 | +0.01% |

Split export with `TM_GRID_STEPS=3`, job 1012899. The suite comparison returned `pass`.

| Case | Previous us | New us | New atom-steps/s | Previous peak RSS MiB | New peak RSS MiB | Change |
|---|---:|---:|---:|---:|---:|---:|
| mpasi4-fp64 | 398.43 | 394.07 | 1,299,268 | 1152 | 1155 | -1.09% |
| mpasi8-fp64 | 2135.72 | 2116.02 | 1,935,711 | 1872 | 1876 | -0.92% |
| mpasto12-fp64 | 6386.51 | 6368.94 | 1,356,583 | 3412 | 3415 | -0.28% |
