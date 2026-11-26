# GPU or host neighbour list in `compute()`: does the crossover depend on the model? (#502 follow-up)

#502 measured the GPU neighbour list faster than the host list for MACE-OMAT-0 medium from about 3000 expected edges,
tried a threshold by expected edges (GPU list from 2500), and dropped it when the bench's small synthetic model lost 19%
at 64 atoms; it proposed a threshold from the model's cost. This set measures the crossover for five models of very
different cost to see what such a rule would need.

- **Hardware:** one A100-SXM4-80GB, BlueBEAR, 25 November 2026; job 62931954's build of main `7870f036`, job 62932231.
- **Models:** the bench suite's synthetic residual model (16x0e+16x1o, H/C/O, r_max 4.5, on its bulk structures),
  MACE-MP-0a small (128x0e), MP-0 medium, MACE-OMAT-0 medium, MACE-MPA-0 medium (r_max 6, on rattled cubic Si
  supercells of 8-216 atoms); fp32 and fp64.
- **Script:** `crossover.py`: per structure, 5 rounds alternating the GPU list forced (`_CUDA_NL_MIN_ATOMS = 0`) and the
  host list forced (`10**9`), order reversed each round, 40 `compute()` calls each with positions jittered by 1e-3 A
  (a new list every call, as an ASE or MD loop); the median of the round medians. Also the engine alone on a prepared
  graph (graph replay) as the model's cost. Records: `crossover-62932231.jsonl`; job script `nl-crossover.slurm`.

## GPU list against host list (ms per `compute()` call, fp32; `gpu_vs_host` > 0: the host list is faster)

| Structure (edges) | synthetic | MP-0a small | MP-0 medium | OMAT-0 medium | MPA-0 medium |
|---|---|---|---|---|---|
| Si 8 (366) / bulk 8 (170) | +39.3% | +29.4% | +20.3% | +21.4% | +23.4% |
| Si 16 (734) | | +24.0% | +16.8% | +18.1% | +18.2% |
| Si 32 (1470) | | +17.0% | +11.5% | +11.9% | +12.3% |
| Si 64 (2938) / bulk 64 (1402) | 0.0% | +8.7% | +6.0% | +7.0% | +8.7% |
| Si 96 (4398) | | +2.1% | +0.8% | +0.3% | +0.7% |
| Si 128 (5858) | | -1.2% | -4.2% | -3.2% | -2.7% |
| Si 216 (9874) / bulk 216 (4696) | -14.1% | -23.4% | -20.6% | -19.2% | -19.7% |
| bulk 512 (11184) | -26.7% | | | | |

fp64 gives the same picture (the four real models cross between 96 and 128 atoms, MP-0 medium already at 96: -4.2%;
the synthetic model at 64). Engine time per call at Si 64 runs from 0.35 ms (MP-0a small) to 0.47 ms (MPA-0 medium)
in fp32: the real models differ little in the fixed cost that the list choice is weighed against.

## Conclusion

With positions that move between calls, every real model crosses between 96 and 128 atoms, in both precisions; the
present rule (GPU list from 128 atoms, half for open structures) sits at the crossover for all four, within 1-4% on
either side of it. The small synthetic model crosses lower (about 64 atoms), the opposite of what the #502 gate run
suggested. A model-dependent threshold has nothing to gain over the current rule: **not built**.

This disagrees with #502's table (`cuda-small-n-2026-11-24`, `meas.py`: the GPU list 4-9% faster for OMAT-0 medium
at 40-64 atoms). The two harnesses differ (here: forced lists by `_CUDA_NL_MIN_ATOMS`, positions jittered every call,
5 rounds of 40 calls; there: `meas.py`'s compute variants, 7 rounds of 40 calls); which difference moves the
crossover was not isolated. For the moving-structure loops `compute()` mostly serves, this set is the relevant one.
