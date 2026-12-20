# Sustained CUDA ASE neighbour reuse, 18 December 2026

With `skin="auto"`, try the existing shorter list on eligible call 128
for 384–2,047 atoms. The existing SM80 and sub-1,024 SM100 schedules
take precedence. This changes the Python ASE calculator's selection only.
The A100 path is unchanged. There is no change to the model, native
engine, spline tolerance or numerical acceptance criteria.

## Paired measurements

The baseline was `e46b15728cc56a95eee1c785d7f0753a21df9740`. Both
runs used that native extension. The candidate replaced only
`SkinGraphBuilder._ase_inner` with the implementation in
`python/turbomace/neighbors.py` at Git blob
`d701880beee02df8346387e39ad38279dcd5a08a`. The file hashes matched
across WSL2 (RTX 3060) and Baskerville (B200, job 1022638).
The paired driver had Git blob ID `0502eb44f211f8698e7fa032f835a4ce746634d8`.

Each process reused the same loaded fp32 spline model. Each sequence
started with a fresh calculator and timed 310 calls to `calculate`
for energy, forces and stress. After one setup sequence per version,
the order was A B B A A B. Entries are medians across three sequences.
Warm times use the median of the final 124 calls per sequence. Full
times use the mean from call one, including both searches and graph
changes. Throughput uses the unrounded warm times.

The periodic cells were cubic diamond Si (5.43 Å, MPA-0 medium)
and cubic SrTiO₃ (3.905 Å, OMAt-0 medium). Each cell used an ASE
rattle of 0.03 Å with seed 0, then five cycles of 62 frames with
independent uniform offsets within ±0.003 Å of the rattled positions
per component (`numpy.random.default_rng(0)`).

| GPU | Cell | Edges before → after | Warm ms before → after | Atom-steps/s before → after | Full ms before → after | Torch peak MiB before → after |
|---|---|---:|---:|---:|---:|---:|
| 3060 | Si 512 | 36,636 → 23,552 | 2.08521 → 1.88440 | 245,539 → 271,704 | 2.07328 → 1.98257 | 0.79 → 1.24 |
| 3060 | Si 1,000 | 71,526 → 46,000 | 3.56132 → 3.30463 | 280,795 → 302,606 | 3.56955 → 3.42315 | 1.54 → 2.42 |
| 3060 | SrTiO₃ 625 | 70,262 → 46,620 | 3.38191 → 3.16118 | 184,807 → 197,711 | 3.39352 → 3.26668 | 1.51 → 2.40 |
| 3060 | SrTiO₃ 1,080 | 108,188 → 80,616 | 5.14322 → 4.88553 | 209,985 → 221,061 | 5.15472 → 5.00969 | 2.25 → 3.79 |
| 3060 | SrTiO₃ 1,715 | 171,692 → 128,108 | 8.30290 → 7.81374 | 206,554 → 219,485 | 8.26912 → 7.97264 | 3.57 → 6.02 |
| B200 | SrTiO₃ 1,080 | 108,188 → 80,616 | 0.71446 → 0.66963 | 1,511,638 → 1,612,833 | 0.72019 → 0.69852 | 2.25 → 3.79 |
| B200 | SrTiO₃ 1,715 | 171,692 → 128,108 | 1.01514 → 0.95601 | 1,689,417 → 1,793,918 | 1.02074 → 0.99052 | 3.57 → 6.02 |

Peak allocated Torch memory excludes the engine's native CUDA allocations.
The extra device list stays live alongside the outer list. Peak process
RSS across both versions was 4,735 MiB on WSL2 and 1,018 MiB on B200.
Shared-host timings and the custom ASE transition workload are outside
the isolated native `bench.suite compare` gate.

## Cost of leaving the shorter list

An earlier call-16 trial (Baskerville 1022635, same baseline with
`neighbors.py` blob `c749536a7d2d17bac87405211530acfb6ea32aef`)
cost 7.5% over 40 calls when one atom moved 0.1 Å on call 19 in
SrTiO₃ 1,080. Waiting until call 128 avoids that extra search.
For the final version, the table gives the change in mean wall time
over each complete sequence. Positive values are slower. The drift
adds 0.004 Å per step to one Cartesian component of one atom.

| GPU and cell | Jump on call 19 of 40 | Drift over 40 | Jump on call 131 of 160 |
|---|---:|---:|---:|
| 3060 Si 512 | −1.17% | +1.58% | −0.61% |
| 3060 SrTiO₃ 1,080 | −0.18% | −0.05% | +0.53% |
| B200 SrTiO₃ 1,080 | +0.05% | +0.02% | +2.06% |

## Numerical checks

On the final frame of each sustained sequence the largest absolute
candidate differences from the first baseline were 3.49e-8 eV/atom,
1.74e-6 eV/Å and 2.63e-9 eV/Å³, rounded up. The OMAt-0 export reported
the existing stored fp32 coefficient warning (1.37e-7 vs 1e-7).
The focused CUDA tests compare against the full outer list in fp32,
mixed and fp64 and check graph replacement, motion and fallback.
