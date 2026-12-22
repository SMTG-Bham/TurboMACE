# Readout force features: the memory of keeping the derivative graph (19 December 2026, #804)

`python -m bench.readout_sweeps omat.tmace DATA --device cuda --dtype float64 float32 --cases ethanol` on one NVIDIA
GeForce RTX 4080 SUPER (16 GiB, driver 620.73.04, PyTorch 2.9.1+cu130, CUDA 13.0), main 5f991cc8 plus the benchmark's
new `forces=False` peak. MACE-OMAT-0 medium, exact radial MLP, 144 readout weights. The cases are the first 192
frames of rMD17 ethanol (split 01) in batches of 32 and 8. Raw rows:
[`readout-sweeps-memory-2026-12-19-rtx4080.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/readout-sweeps-memory-2026-12-19-rtx4080.json).

`readout_features` has three columns of interest here:
- **φ only** (`forces=False`): energies and `φ = dE/dw` from one backward pass, with no derivative graph kept.
- **weights:** energies, forces, `φ` (kept as a graph) and `J = dF/dw` by one double-backward pass per weight.
- **coordinates:** the same, with `J` by one pass per local atom coordinate. This keeps a second graph, the
  coordinate gradient `q` of `sum_s c_s · φ_s`, for the seeded passes.

The peaks are `torch.cuda.max_memory_allocated` over the whole call (all batches). They do not depend on the
GPU's speed: they equal the 15 December B200 peaks ([readout-sweeps-2026-12-15](readout-sweeps-2026-12-15.md))
within 0.5%. The machine was shared, so the times are not comparable with that baseline and are left out.

| dtype | batch | φ only (MiB) | weights (MiB) | coordinates (MiB) | weights / φ only | coordinates / φ only | kept per structure, coordinates (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| float64 | 32 | 1829 | 6954 | 9170 | 3.8× | 5.0× | 229 |
| float64 | 8 | 525 | 1822 | 2386 | 3.5× | 4.5× | 233 |
| float32 | 32 | 994 | 3558 | 4674 | 3.6× | 4.7× | 115 |
| float32 | 8 | 343 | 1003 | 1282 | 2.9× | 3.7× | 117 |

"Kept per structure" is (coordinates − φ only) / batch.

## Findings

- **Cost of keeping the graph:** for force derivatives, the peak is 3.5–3.8× the φ-only peak with the weight sweep
  and 4.5–5.0× with the coordinate sweep in fp64 (2.9–4.7× in fp32). The coordinate sweep's second graph adds about
  30% over the weight sweep, as on the B200.
- **It scales with the batch:** about 230 MiB per 9-atom ethanol in fp64 and 115 MiB in fp32 for the coordinate
  sweep. Memory is what limits `batch_size`. On this 16 GiB card, a batch of 32 ethanols in fp64 takes 9.0 GiB.
- **Results:** the two orientations' designs agree to 2.2e-15 relative in fp64 and 1.1e-6 in fp32, as on the B200.
