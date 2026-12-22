# Optimiser-inclusive training steps on changing structures (19 December 2026, #798)

`python -m bench.training_changing ~/models/omat-0-medium.tmace --sizes 2 3 4 6 8 10 12` (fp32) and
`--sizes 2 3 4 6 8 --dtype float64` on one NVIDIA B200 (Baskerville `ncr-gpu02`, 16 cores of the node, nothing else on
the GPU; PyTorch 2.9.1+cu130; main d09f25e4). MACE-OMAT-0 medium with the exact radial MLP, cubic SrTiO₃ n × n × n.
Raw rows: [fp32](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-changing-2026-12-19-b200-fp32.json), [fp64](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-changing-2026-12-19-b200-fp64.json).

Every step trains on a new structure, the cell rattled by 0.05 Å with that step's seed, so the edges change from
step to step. A step is the whole update: energies and forces with `create_graph=True`, energy plus force MSE,
backward and fused `Adam.step`. After a process-wide warm-up and two warm-up steps per size and path, the step time
is the median of 8 (slowest over fastest of the 8: within 8% at 40 atoms, 5% at 135 and 1.2% from 1,080 up). The peak is the
largest allocation above the pre-step allocation. The host graph build (0.2–48 ms) and the copy to the device
(0.2–1.9 ms) are not in the step.

| n | atoms | edges | fp32 step ms: reference → projected | speed-up | fp32 peak GiB | fp64 step ms | speed-up | fp64 peak GiB |
|---:|---:|---:|---|---:|---|---|---:|---|
| 2 | 40 | 2.9k | 36.0 → 32.7 | 1.10× | 1.27 → 0.53 | 35.8 → 32.3 | 1.11× | 2.5 → 1.0 |
| 3 | 135 | 10.0k | 38.3 → 32.7 | 1.17× | 4.3 → 1.8 | 42.9 → 34.1 | 1.26× | 8.6 → 3.7 |
| 4 | 320 | 23.6k | 65.0 → 40.6 | 1.60× | 10.2 → 4.4 | 82.7 → 57.8 | 1.43× | 20.5 → 8.8 |
| 6 | 1,080 | 79.8k | 187.9 → 113.3 | 1.66× | 34.6 → 14.8 | 246.8 → 170.4 | 1.45× | 69.2 → 29.6 |
| 8 | 2,560 | 189k | 426.1 → 255.3 | 1.67× | 82.0 → 35.2 | out of memory → 391.1 | | — → 70.3 |
| 10 | 5,000 | 369k | 817.2 → 489.1 | 1.67× | 160.1 → 68.7 | | | |
| 12 | 8,640 | 638k | out of memory → 836.7 | | — → 118.7 | | | |

## Findings

- **The projected path is faster at every size, with the optimiser and with structures that change every step:**
  1.10–1.17× while the step is launch-bound (40–135 atoms), and 1.60–1.67× in fp32 (1.43–1.45× in fp64) from 320
  atoms up. At 5,000 atoms it trains 10,200 atoms/s against 6,100.
- **Its peak is 2.3–2.4× lower at every size and both precisions,** as in the fixed-structure capacity table. On the
  178 GiB card that is the difference between fitting and not: the reference runs out of memory at 638k edges in fp32
  and at 189k edges in fp64, where the projected path still runs (119 and 70 GiB).
- **No case favours the reference path,** so there is no regime that needs an automatic fallback. The explicit one
  stays: `TrainableProgram(..., contraction="reference")`, with the projected path checked against it in
  `tests/interfaces/test_training_projected.py` and `tests/backends/cuda/test_cuda_training_projected.py`.
- Changing structures cost nothing extra in the step itself: the projected path keeps no shape-keyed state, and the
  step times on new structures match the fixed-structure step of the [channel baseline](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-symcon-channels-2026-12-16-b200.md)
  at the small sizes (32.7 ms here, 23.6–31.9 ms there for 72 atoms of a synthetic model).
