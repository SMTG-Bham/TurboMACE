# The projected training path across channel counts (16 December 2026, #798)

`python -m bench.training_symcon_orders --device cuda --channels C --orders 2 3 --hidden 0e+1o 0e+1o+2e` for C = 32,
64 and 256 on one otherwise idle NVIDIA B200 (Baskerville `ncr-gpu08`, PyTorch 2.9.1+cu130, main c279f6f3). The C = 128
rows are those of the [orders baseline](training-symcon-orders-2026-12-16-b200.md), measured the same way earlier
today on a shared node. Synthetic MACE models (H, C, O; two interactions; `max_ell` 3), fp32 force-training step with
Adam on eight ethanols (72 atoms). Per-atom elements are the symmetric contraction's; the step and peak also include
the projected convolution (#798). Raw rows: [`training-symcon-channels-2026-12-16-b200.json`](training-symcon-channels-2026-12-16-b200.json).

| hidden | ν | channels | per atom: reference → projected | monomials | step ms | peak MiB | force diff |
|---|---:|---:|---|---:|---|---|---:|
| 0e+1o | 2 | 32 | 3,424 → 992 | 3,456 | 27.0 → 23.6 | 60 → 27 (2.2×) | 2.4e-07 |
| 0e+1o | 2 | 64 | 6,848 → 1,984 | 6,912 | 26.9 → 23.6 | 122 → 55 (2.2×) | 2.7e-07 |
| 0e+1o | 2 | 128 | 13,696 → 3,968 | 13,824 | 27.2 → 23.9 | 252 → 117 (2.1×) | 2.7e-07 |
| 0e+1o | 2 | 256 | 27,392 → 7,936 | 27,648 | 26.9 → 23.6 | 527 → 262 (2.0×) | 3.6e-07 |
| 0e+1o | 3 | 32 | 71,168 → 7,360 | 23,872 | 27.6 → 24.3 | 226 → 97 (2.3×) | 2.4e-07 |
| 0e+1o | 3 | 64 | 142,336 → 14,720 | 47,744 | 27.6 → 24.3 | 453 → 191 (2.4×) | 3.1e-07 |
| 0e+1o | 3 | 128 | 284,672 → 29,440 | 95,488 | 28.0 → 25.0 | 906 → 385 (2.4×) | 3.1e-07 |
| 0e+1o | 3 | 256 | 569,344 → 58,880 | 190,976 | 27.8 → 24.5 | 1827 → 801 (2.3×) | 3.0e-07 |
| 0e+1o+2e | 2 | 32 | 6,784 → 2,272 | 6,080 | 35.0 → 29.9 | 124 → 44 (2.9×) | 1.9e-07 |
| 0e+1o+2e | 2 | 64 | 13,568 → 4,544 | 12,160 | 35.4 → 30.2 | 249 → 88 (2.8×) | 3.5e-07 |
| 0e+1o+2e | 2 | 128 | 27,136 → 9,088 | 24,320 | 35.7 → 30.6 | 504 → 183 (2.8×) | 3.1e-07 |
| 0e+1o+2e | 2 | 256 | 54,272 → 18,176 | 48,640 | 35.3 → 30.1 | 1031 → 391 (2.6×) | 2.7e-07 |
| 0e+1o+2e | 3 | 32 | 200,832 → 19,040 | 40,160 | 36.3 → 31.0 | 527 → 155 (3.4×) | 3.6e-07 |
| 0e+1o+2e | 3 | 64 | 401,664 → 38,080 | 80,320 | 36.5 → 31.4 | 1056 → 309 (3.4×) | 4.8e-07 |
| 0e+1o+2e | 3 | 128 | 803,328 → 76,160 | 160,640 | 36.6 → 31.9 | 2095 → 623 (3.4×) | 3.3e-07 |
| 0e+1o+2e | 3 | 256 | 1,606,656 → 152,320 | 321,280 | 36.5 → 31.4 | 4200 → 1270 (3.3×) | 2.1e-07 |

## Findings

- **The memory saving does not depend on the channel count.** Every per-atom tensor scales linearly with C, so the
  ratios are fixed by the irreps and the order. The peak falls 2.0–2.4× for `0e+1o` and 2.6–3.4× for `0e+1o+2e`
  from C = 32 to 256 (4.2 → 1.3 GB at C = 256, `0e+1o+2e`, ν = 3).
- **The step time hardly depends on C at 72 atoms:** 23.6–25.0 ms (`0e+1o`) and 29.9–31.9 ms (`0e+1o+2e`)
  projected, about 3–5 ms below the reference at every C. Here the step is launch-bound. For the dependence on
  edge count at fixed C, see the capacity table in the [convolution baseline](training-conv-2026-12-16.md)
  (SrTiO₃ up to 812,890 edges).
- No case here favours the reference path, so there is no regime that would need the fallback. Box 3's "clear
  fallback" exists as `contraction="reference"`.
