# The symmetric contraction's fixed map: dense, factorised and sparse (19 December 2026, #799)

`python -m bench.training_symcon_factor ~/models/omat-0-medium.tmace --device cuda --sizes 3 6 8` on one NVIDIA B200
(Baskerville `ncr-gpu02`, 16 cores of the node, nothing else on the GPU; PyTorch 2.9.1+cu130; main d09f25e4). Raw
rows: [`training-symcon-factor-2026-12-19-b200.json`](training-symcon-factor-2026-12-19-b200.json).

Three evaluations of the symmetric contraction in a force-training step:

- **sparse:** `contraction="reference"`, the sparse couplings expanded over the channels (reference convolution too);
- **dense:** `contraction="projected"` (the default), `mv^T U` with the dense fixed map `U` (`n_mono × O K`);
- **factorised:** `U = A B` from an SVD that keeps every singular value above 1e-12 of the largest, evaluated as
  `(mv^T A) B` (the bench's own executor; projected convolution). Nothing nonzero is discarded: `A B` reproduces `U`
  to 9e-15 relative.

## Ranks of the fixed maps

Multiply-adds per atom and channel: dense `n_mono · O K`, factorised `r (n_mono + O K)`.

| model | block | n_mono | O K | rank | dense | factorised | ratio | plan ms | SVD ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MACE-OMAT-0 medium | L = 0 | 165 | 28 | 13 | 4,620 | 2,509 | 0.54 | 0.09 | 0.4 |
| MACE-OMAT-0 medium | L = 1 | 416 | 174 | 48 | 72,384 | 28,320 | 0.39 | 0.33 | 6.6 |
| synthetic ν = 2 | L = 0 / 1 / 2 | 32 / 44 / 82 | 5 / 21 / 40 | 5 / 12 / 30 | | | 1.16 / 0.84 / 1.12 | ≤ 0.03 | ≤ 0.3 |
| synthetic ν = 3 | L = 0 / 1 / 2 | 165 / 416 / 509 | 28 / 174 / 365 | 17 / 90 / 185 | | | 0.71 / 0.73 / 0.87 | ≤ 0.15 | ≤ 20 |
| synthetic ν = 4 | L = 0 / 1 / 2 | 970 / 2,134 / 2,871 | 186 / 1,026 / 2,155 | 91 / 522 / 1,044 | | | 0.58 / 0.75 / 0.85 | ≤ 5.0 | ≤ 1,046 |

Synthetic models: H, C, O, two interactions, `max_ell` 3, hidden `128x0e+128x1o+128x2e` (MACE-OMAT-0 medium's
second interaction has only the L = 0 block, the same as its first). At ν = 1 every map is an identity-like
1–5 entry block and factorising doubles the work.

## Training steps (fp32)

Forward is energies and forces with `create_graph=True`; backward is the energy plus force MSE back to the weights
(the double backward); optimiser is fused Adam. Medians of 6 after 2 warm-up rounds, with the order rotating every
round. The peak is above the pre-step allocation. Force difference is from the dense path (force scale 0.3–1.7 eV/Å).

| case | atoms | sparse: fwd / bwd / opt ms, peak GiB | dense | factorised | factorised force diff |
|---|---:|---|---|---|---:|
| OMAT SrTiO₃ 3³ | 135 | 14.7 / 22.7 / 0.38, 4.35 | 12.9 / 18.4 / 0.38, 1.88 | 13.1 / 18.6 / 0.38, 1.87 | 3.4e-6 |
| OMAT SrTiO₃ 6³ | 1,080 | 75.5 / 113.9 / 0.39, 34.7 | 41.0 / 73.6 / 0.38, 14.9 | 40.6 / 73.3 / 0.39, 14.9 | 9.3e-6 |
| OMAT SrTiO₃ 8³ | 2,560 | 171.0 / 256.5 / 0.39, 82.1 | 91.9 / 164.8 / 0.39, 35.2 | 91.2 / 164.1 / 0.39, 35.2 | 9.1e-6 |
| synthetic ν = 1, 8 ethanols | 72 | 15.0 / 19.3 / 0.29, 0.43 | 11.9 / 16.6 / 0.29, 0.15 | 12.1 / 16.8 / 0.29, 0.15 | 3.0e-7 |
| synthetic ν = 2 | 72 | 15.5 / 19.8 / 0.29, 0.49 | 12.8 / 17.4 / 0.29, 0.18 | 13.0 / 17.7 / 0.28, 0.18 | 4.8e-7 |
| synthetic ν = 3 | 72 | 16.1 / 20.5 / 0.28, 2.05 | 13.4 / 18.2 / 0.27, 0.61 | 13.6 / 18.4 / 0.28, 0.61 | 3.4e-7 |
| synthetic ν = 4 | 72 | 41.3 / 50.2 / 0.32, 24.7 | 20.6 / 25.2 / 0.31, 3.72 | 20.4 / 24.4 / 0.31, 3.72 | 3.9e-7 |

## Findings

- **The fixed maps are far from full rank** (rank 13–48 for MACE-OMAT-0 medium, about half of `min(n_mono, O K)` at
  ν = 3–4). An exact factorisation therefore cuts the projection's multiply-adds by 13–61% at ν ≥ 3.
- **That saving doesn't reach the step.** The factorised step is within −2.0% to +1.4% of the dense one in every case,
  forward and backward alike, and its peak is the same to 0.2%. `mv^T U` is a small part of the step: the
  monomials, the convolution and the readouts dominate. The factorised form also keeps one more
  `[atoms, channels, r]` tensor for the backward pass and costs up to 1 s of SVD per program at ν = 4.
  **Recommendation: keep the dense map.** The sparse reference stays the fallback (`contraction="reference"`).
- **Construction:** the dense plans take 0.01–5 ms per block, once per program, device and dtype. They are cached
  with the executor's constants per `(device, dtype)` and dropped for the old ones by `TrainableProgram.to(...)`
  (`TrainableProgram._apply`; `tests/interfaces/test_training_inputs.py`).
- **Optimiser overhead:** fused Adam takes 0.27–0.39 ms per step on every path, 0.15–1.2% of the step.
- **Forward and double backward:** the dense path's gain is in both. At 1,080 atoms the forward falls 1.8× and the
  backward 1.5×, and the peak falls 2.3× (4.35 → 1.88 GiB at 135 atoms, 82.1 → 35.2 GiB at 2,560). At ν = 4 the step
  is 2.0× faster and peaks 6.6× lower.
- **Largest usable size:** see `bench.training_capacity` (the dense path fits 10,985 atoms against 5,000 for the
  sparse one, fp32, no optimiser) and the
  [changing-structures baseline](training-changing-2026-12-19-b200.md) (with Adam, the dense path trains 8,640 atoms,
  638k edges, where the sparse one runs out of memory).
