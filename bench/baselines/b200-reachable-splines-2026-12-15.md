# Reachable CUDA spline segments (#789), 15 December 2026

**Keep full tables as the default.** The host-checked prototype saved 21% on 1,025 silicon calls and 15% on NaCl. It slowed BaTiO₃ by 14% and every warm benchmark by 4–6%. Exact radial evaluation gave the fastest first result and the fastest short line searches. A selector would need to predict both the number of calls and whether the structure stays inside its original distance range.

## Experiment

Baskerville, one NVIDIA B200 per job, CUDA 13.3, shared nodes, uncontrolled timings. The two archived builds are based on `8dd920f8`, with and without the experimental patch. These numbers measure that experiment only. The full GPU build uses `TM_TABLE_DEVICE=1` (#507). The host control prepares full splines on the CPU then runs inference on CUDA. The exact arm uses `radial="exact"`.

The prototype scans explicit Cartesian graphs before replay. At a 6 Å cutoff it unions 128 distance bins across all pairs, expands by eight bins on each side for a 0.30 Å skin and keeps the full column scales. This conservative union can prepare more segments than a per-table mask. Empty masks and masks covering at least 112 bins fall back. Native lookup rejects a zero interval count. An uncovered bin drops the graph and triggers a full rebuild before evaluation. Each check synchronizes the CUDA stream to read the mask. The pilot masks covered 78 bins on Si, 96 on each oxide and 76 on NaCl.

## First result and reuse

Times are **first result in ms / warm call in µs**. Job 1011513 excluded an initial process per mode, then exact, partial, full, full, partial, exact in fresh processes. The table uses two-run means. Host controls come from job 1011506. The timer starts after loading a fresh model and includes neighbour construction, upload, preparation and a synchronous call returning energy, node energies, forces and strain derivatives. Warm times are medians of 32 position updates after eight warmups. Repeated-crystal grouping was disabled.

| Model, system | Full GPU | Partial GPU | Exact | Host preparation |
| --- | ---: | ---: | ---: | ---: |
| MP-0 fp32, Si 512 | 324 / 410 | 147 / 428 | 48 / 1,065 | 778 / 414 |
| MPA-0 fp32, BaTiO₃ 135 | 436 / 358 | 528 / 378 | 177 / 767 | 2,032 / 350 |
| OMAT-0 fp64, SrTiO₃ 135 | 550 / 432 | 547 / 452 | 239 / 1,023 | 2,488 / 434 |
| OMAT-0 fp64, NaCl 216 | 443 / 395 | 300 / 414 | 170 / 838 | 1,498 / 397 |

The four first calls summed to 1,752 ms full, 1,522 ms partial and 634 ms exact. Extrapolating first cost plus warm cost per additional call with no misses puts partial ahead of both full GPU and exact for roughly 160–10,000 additional Si calls or 310–7,600 NaCl calls. Neither oxide has such a window. The previous oxide profile (1010691) showed that fewer intervals could increase basis fitting time from 194 to 307 ms because the sampling stride changed.

Job 1011519 measured entire sequences of 1,025 evaluations including initial preparation, in order full, exact, partial, partial, exact, full. Values show **wall ms / thousand atom-steps per second**.

| System | Full GPU | Partial GPU | Exact |
| --- | ---: | ---: | ---: |
| Si | 751 / 699 | 594 / 883 | 1,159 / 453 |
| BaTiO₃ | 804 / 172 | 913 / 152 | 973 / 142 |
| SrTiO₃ | 1,001 / 138 | 1,009 / 137 | 1,295 / 107 |
| NaCl | 851 / 260 | 726 / 305 | 1,040 / 213 |

Maximum sampled GPU use across those four cases was 2,517 / 2,255 / 1,965 MiB in column order. Peak host RSS was 1,516 / 1,270 / 1,322 MiB. Device-wide NVML samples include about 739 MiB idle use. The typical polling interval was 1.06 ms and occasional gaps exceeded 80 ms, so brief peaks could be missed. First and final fp64 samples differed from full GPU by at most 1.56e-15 eV/Å in force. In fp32 the partial result differed by up to 5.34e-7 eV/Å in force, comparable to full-run variation. Sampled fp32 energies matched and stress differences were at most 2.46e-9 eV/Å³. Both builds emitted stored-table warnings at a requested 1e-7 tolerance (full up to 1.26e-7, partial up to 1.06e-7).

Fixtures used diamond Si (5.43 Å conventional cell repeated 4³, 0.02 Å rattle, seed 0), `bench.ase_overhead.srtio3(3)` and its Sr→Ba substitution, and conventional rocksalt NaCl (5.64 Å repeated 3³, 0.025 Å rattle, seed 1). Subsequent frames added independent uniform ±0.03 Å offsets to the initial coordinates (NumPy seed 31).

## Changing structures

Job 1011523 repeated the fp64 ASE workflows from 1011519 with compilation caches warm, using the same opposed order. The calculator rebuilt and uploaded the graph each call. Pressure runs used 160 steps of NPT Berendsen at 25 GPa, 500 K, 0.5 fs, velocity seed 43, thermostat/barostat times 20/40 fs and compressibility 0.008 GPa⁻¹. Line searches used ASE LBFGSLineSearch with a 0.01 eV/Å force threshold. Values are mean wall times in ms.

| Workflow | Full | Partial | Exact |
| --- | ---: | ---: | ---: |
| Si pressure | 1,381 | 1,495 | 1,386 |
| Si line search | 457 | 222 | 135 |
| BaTiO₃ pressure | 1,113 | 1,188 | 991 |
| BaTiO₃ line search | 546 | 612 | 233 |

Peak host RSS was 1,368 / 1,347 / 1,092 MiB and sampled GPU use was 2,419 / 2,481 / 2,457 MiB. With cold compilation caches in 1011519 the first exact pressure runs took 2,515 and 2,105 ms respectively. Exact evaluation changes the numerical path.

The deterministic partial and full results matched exactly in final positions, cells, forces, evaluation counts and per-call logs of energy per atom, peak force component, peak stress component and volume per atom. The Si pressure trajectory triggered a full rebuild. Both line searches converged in ten steps (22 Si and 21 BaTiO₃ evaluations). The native MD and relaxation drivers took the unsupported-graph fallback in job 1011506. Their 240-step NVE and 20 GPa NPT runs and line searches matched, with no evidence of acceleration from partial tables on those paths.

Job 1011497 tested deterministic Si fp32 with 4, 32 and 128 MiB coefficient budgets. At 4 and 32 MiB both fell back to exact. At 128 MiB only partial fit and peak force difference versus exact was 1.61e-6 eV/Å before a miss. A 0.45 Å contact triggered a full rebuild on the energy-only evaluation. Contact energy, subsequent complete outputs and restored outputs matched at all budgets. Sampled GPU peaks across the budget sweep were 1,989 MiB full and 2,439 MiB partial. A coefficient budget does not cap total usage. Earlier job 1010715 matched 72 deterministic evaluations across fp32, mixed and fp64 with changed shifts, wrapping, compression, species changes and nine fallbacks.

## CPU transformed-distance control

The shared transformed-distance fallback is CPU-only. These three exported models have `apply_cutoff=True`. Forcing `TM_XTABLE=1` on unmodified OMAT retained the normal per-pair grids (1011520). To isolate an eligible control, job 1011521 changed only the in-memory radial op's `apply_cutoff` to false. **That changes the model** and supplies a synthetic control only. On a Xeon Platinum 8568Y+ with four OpenMP threads, fp64 first-call means across two opposed passes were 927 / 403 / 118 ms for SrTiO₃ and 525 / 307 / 88 ms for NaCl (per-pair / transformed / exact). Diagnostics confirmed one transformed table, reducing reported size from 408 to 76 MB and 215 to 65 MB respectively. CPU timings include debug logging.

## Disposition

Do not ship the host-synchronized selector. The experiment supports a narrower research question for stable, repeated geometries. A production proposal still needs per-table coverage, a safe lifetime contract for graph rebuilds and cached scales, and a device-side check that avoids a host round trip. These measurements do not establish those guarantees or qualify a CPU implementation of partial tables.
