# Automatic Hessian storage for CUDA relaxation (#961)

17 December 2026. Revision `acd5dfcf2d76c4c506bc6a81bbfac69505d81171` added automatic selection. The Python optimiser chooses storage at the start of each fresh batch. This replaces the opt-in policy in the [earlier storage study](relax-compact-961.md). The native engine is unchanged from `b6dea549`.

## Decision

Require CUDA, float64 optimiser state, at least 512 padded rows and at least 144 MiB for the corresponding padded Hessians. This means eight 512-atom systems reach the threshold with a fixed cell. A single sufficiently large system can also qualify. The rule uses allocated dimensions, including padding. No timing or device readback is needed to decide. CPU, HIP, Metal and smaller CUDA cases keep the previous default. Use `TM_RELAX_SUBSPACE=1` to retain projected steps with dense storage, `0` for dense steps or `compact` to request compact storage on smaller problems.

The automatic rule uses the same matrix representation as explicit compact storage. The benchmark traces confirmed the initial and peak basis sizes in each case. Existing states retain their representation across refills and restarts. When a basis overflows, the solver reconstructs the full matrix before inserting the pair. New columns are written to a separate basis so a failed step can be retried with the original state.

## Paired measurements

Baskerville B200 job 1021030, tasks 0–5. The table shows median milliseconds over three full fixed-cell OMAT fp64 Si relaxations per mode after one model call. All structures reached 0.01 eV/Å. Each mode used a fresh process on the same GPU. The first solve can include initialisation. Both modes request the same forces and energies. Timing includes ordinary refills, solver steps and device synchronisation. Small differences on shared nodes are inconclusive.

| Batch | Storage selected | RFO 1 → auto | Saved | Trust 1 → auto | Saved | Batched evaluations RFO / trust |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × 64 | Dense | 67.3 → 67.5 | −0.3% | 215.3 → 217.4 | −1.0% | 24 / 24 |
| 4 × 512 | Dense | 112.2 → 109.3 | 2.6% | 316.7 → 311.4 | 1.7% | 34 / 34 |
| 8 × 512 | Compact | 152.5 → 136.3 | 10.6% | 354.1 → 345.9 | 2.3% | 34 / 34 |
| 12 × 512 | Compact | 191.1 → 167.0 | 12.6% | 396.2 → 377.0 | 4.8% | 34 / 34 |
| 4 × 1,000 | Compact | 173.7 → 140.7 | 19.0% | 373.0 → 350.8 | 6.0% | 35 / 34 |
| 1 × 1,728 | Compact | 124.8 → 100.0 | 19.9% | 335.7 → 321.7 | 4.2% | 34 / 35 |

At 12 × 512 the reported step counts correspond to 197,632 atom-steps. RFO throughput rose from 1.034 to 1.183 million atom-steps/s and trust from 0.499 to 0.524 million. Sampled GPU process peaks fell from 3,036 to 2,078 MiB for RFO and 3,038 to 2,078 MiB for trust. At 1 × 1,728, both methods went from 2,464 to 1,498 MiB. The 20 ms sampling interval may miss short allocations. Both 4 × 64 controls peaked at 1,308 MiB and 4 × 512 at 1,870 MiB with either policy.

[Trial data](relax-auto-961.csv) include revisions, timings, RSS, device memory, rank and capacity. All 72 measured relaxations in the table had matching step and evaluation counts and printed energies to eight decimals within each method and batch. The same OMAT model as the earlier storage study was used. To reproduce, change `--size` (2, 4, 5, 6), `--count` and the method (`rfo` or `trust`).

```sh
python bench/relax_subspace_convergence.py cuda rfo auto MODEL.tmace --trace --count 12 --size 4
python bench/relax_subspace_convergence.py cuda rfo 1 MODEL.tmace --trace --count 12 --size 4
```

## Admission budget and tests

The dense matrix admission bound remains 2 GiB. A fixed-cell 512-atom system needs 18 MiB for a dense Hessian. The bound admits at most 113 such structures before other constraints. At high rank any retained system can require dense fallback, so admission based solely on initial compact bytes could exhaust memory later. This bound covers the Hessian matrices alone. The basis, model and temporary allocations still need space.

Revision `fdc619652288a534a58547c9e7a637e526dc0c4d` also counts three cell rows on the largest retained structure for a variable-cell refill. Previously those rows were counted only for incoming structures. This correction does not affect the fixed-cell comparisons. The boundary tests check the exact byte limit and one byte below it. Job 1021051 passed all 239 CPU relaxation tests with 21 deselected. These include explicit modes, automatic selection boundaries, restart and fallback, mixed refills and a simulated retry from a saved shallow state.

Queued reverse-order and post-guard timing repeats were released before allocation. A100 nodes were unavailable for the new automatic dispatch. The earlier A100 measurements used explicit compact storage and predate the retry change.
