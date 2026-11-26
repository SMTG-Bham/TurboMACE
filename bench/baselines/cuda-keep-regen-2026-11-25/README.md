# Tile keep weighed against regenerate-once (`TM_KEEP_REGEN`, #499 follow-up)

#499's lean L-BFGS step left the engine 19 GiB more at 2.16M atoms, and the 8-step L-BFGS relaxation became 8% slower
(4.90 -> 5.30 s per evaluation): with the extra room the tile planner kept both layers (a 62 GiB plan), which left no
room to materialise the counts-only graph's edges once or for the whole-tile gH rows, so every pass regenerated the
edges. `TM_KEEP_REGEN` (default on) makes `choose_keep` prefer a keep mask that still lets the edges be materialised
once (`regen_once_fits`, the estimate `choose_regen_once` uses) over one with more kept layers that does not.

- **Hardware:** one A100-SXM4-80GB with 503 GB host memory, BlueBEAR, 25 November 2026; jobs 62935245 and 62937316.
- **Code:** branch `cuda-keep-regen` on main `7870f036`; `TM_KEEP_REGEN=0` is main's rule in the same build.
- **Model:** MACE-OMAT-0 medium, rattled SrTiO3.
- **Scripts:** `run.py` (`cuda-large-drivers-2026-11-24`) for the relaxation and `prof.py` (`cuda-tiled-500-2026-11-24`) for
  `compute()` with a new neighbour list per call; job scripts `keep-regen.slurm`, `keep-regen-compute.slurm` (paths
  replaced by `<...>`). Two rounds, the variant order reversed in the second. Records: `relax-62935245.jsonl`,
  `compute-62937316.jsonl` (in job order: per size, round 1 main rule then new, round 2 new then main rule);
  `TM_DEBUG` choices of both variants: `choices.txt`.

## The #499 case: L-BFGS relaxation, 2.16M atoms, fp32, 8 steps (s per step)

| | round 1 | round 2 |
|---|---|---|
| main's rule | 5.305 | 5.312 |
| `TM_KEEP_REGEN` | 4.756 | 4.760 |

-10.4%, below the 4.90 s before #499. Plans (`choices.txt`): main's rule keeps both layers (mask 3, no host keep, no gH
rows) and regenerates per pass ("plan 62.03 + edges 0.78 + ... = 66.41 GiB of 72.83 GiB; ... -> regenerate per pass");
the new rule keeps layer 1 (mask 2), replays layer 0 from the host keep, uses the gH rows and materialises the edges
once (plan 28.69 GiB). The same 9 rebuilds and no out-of-memory retry in either; energies agree to 3e-11 (relative;
different engine plans), position checksums to 4e-14.

## `compute()` controls (s per call, median of two rounds)

| Case | main's rule | `TM_KEEP_REGEN` | change |
|---|---|---|---|
| 2.03M atoms fp32 | 4.173 | 4.170 | -0.1% |
| 4.0M fp32 | 8.773 | 8.777 | +0.1% |
| 10.0M fp32 | 23.051 | 23.097 | +0.2% |
| 6.5M fp64 | 34.597 | 34.742 | +0.4% |

The same plan in every control case (`choices.txt`: at 4M mask 2 and at 10M mask 0 under both rules, with the edges
materialised), so bit-identical results; the times differ by noise. **Kept.**
