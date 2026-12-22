# Readout force features: weight sweeps against coordinate sweeps (15 December 2026, #804)

`python -m bench.readout_sweeps ~/models/omat-0-medium.tmace DATA --device cuda --dtype float64 float32` on one
NVIDIA B200, and `--device cpu --batch-sizes 32 --repeats 1 --cases ethanol` with 10 threads of a Xeon Platinum
8568Y+ (Baskerville `ncr-gpu06`, PyTorch 2.9.1+cu130). MACE-OMAT-0 medium, exact radial MLP, 144
readout weights.

`readout_features(..., orientation=...)` computes energies, forces, `φ = dE/dw` and `J = dF/dw`, plus the stresses
and `dσ/dw` with stress.
- **φ for the whole batch** comes from one backward pass, using a zero-valued copy of the readout weights per
  structure.
- **`"weights"`** then takes one double-backward pass per weight.
- **`"coordinates"`** takes one per local atom coordinate, seeded in every structure of the batch at once, plus six
  for the stress.

The cases are 192 rMD17 frames (split 01) per molecule, and 16 rattled 135-atom SrTiO₃ supercells with stress.
Times are medians of three runs after a warm-up (one run on the CPU) and include building the graphs and copying the
arrays to the host. Raw rows: [`readout-sweeps-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/readout-sweeps-2026-12-15.json).

## B200

| dtype | case | passes (weights / coordinates) | weights s | coordinates s | speed-up | peak MiB (weights / coordinates) | max \|ΔJ\| (relative) | auto |
|---|---|---:|---:|---:|---:|---:|---:|---|
| float64 | ethanol, batch 32 | 144 / 27 | 6.04 | 1.34 | 4.51× | 6959 / 9181 | 1.1e-14 (2e-15) | coordinates |
| float64 | ethanol, batch 8 | 144 / 27 | 24.64 | 4.73 | 5.21× | 1824 / 2388 | 1.2e-14 (2e-15) | coordinates |
| float64 | malonaldehyde, batch 32 | 144 / 27 | 6.03 | 1.33 | 4.52× | 6955 / 9181 | 1.8e-14 (2e-15) | coordinates |
| float64 | malonaldehyde, batch 8 | 144 / 27 | 24.44 | 4.69 | 5.21× | 1824 / 2388 | 1.7e-14 (2e-15) | coordinates |
| float64 | uracil, batch 32 | 144 / 36 | 6.27 | 2.13 | 2.94× | 10078 / 13487 | 2.6e-14 (2e-15) | coordinates |
| float64 | uracil, batch 8 | 144 / 36 | 24.37 | 6.16 | 3.95× | 2605 / 3462 | 2.9e-14 (2e-15) | coordinates |
| float64 | SrTiO3 135 atoms, stress, batch 8 | 144 / 411 | 15.98 | 46.64 | 0.34× | 78599 / 116307 | 9.3e-14 (2e-14) | weights |
| float32 | ethanol, batch 32 | 144 / 27 | 6.19 | 1.24 | 4.98× | 3561 / 4674 | 7.2e-06 (1e-06) | coordinates |
| float32 | ethanol, batch 8 | 144 / 27 | 25.17 | 4.96 | 5.07× | 1003 / 1284 | 6.9e-06 (1e-06) | coordinates |
| float32 | malonaldehyde, batch 32 | 144 / 27 | 6.28 | 1.26 | 4.98× | 3561 / 4674 | 1.2e-05 (1e-06) | coordinates |
| float32 | malonaldehyde, batch 8 | 144 / 27 | 25.15 | 4.93 | 5.10× | 1003 / 1284 | 1.1e-05 (1e-06) | coordinates |
| float32 | uracil, batch 32 | 144 / 36 | 6.48 | 1.95 | 3.33× | 5136 / 6847 | 2.0e-05 (1e-06) | coordinates |
| float32 | uracil, batch 8 | 144 / 36 | 24.97 | 6.31 | 3.95× | 1394 / 1825 | 1.8e-05 (1e-06) | coordinates |
| float32 | SrTiO3 135 atoms, stress, batch 8 | 144 / 411 | 11.40 | 38.79 | 0.29× | 39392 / 58244 | 4.7e-05 (1e-05) | weights |

## CPU, 10 threads

| dtype | case | passes (weights / coordinates) | weights s | coordinates s | speed-up | max \|ΔJ\| (relative) | auto |
|---|---|---:|---:|---:|---:|---:|---|
| float64 | ethanol, batch 32 | 144 / 27 | 368.09 | 32.63 | 11.28× | 1.2e-14 (2e-15) | coordinates |

## Findings

- **Molecules.** For 9–12-atom molecules, sweeping coordinates is 4.5–5.2× faster on the B200 (2.9–4.0× for uracil's
  36 passes) and 11× faster on the CPU. #803's rMD17 features now take 1.3–2.1 s per molecule on the B200 instead of
  6–8 s, and 33 s instead of 6 minutes on the CPU.
- **Large cells.** For 135-atom cells with stress (411 coordinate passes) the weight sweep is about 3× faster, and
  `"auto"` takes it. `"auto"` compares the pass counts: 3 × (largest structure's atoms) + 6 with stress, against the
  number of readout weights.
- **Agreement.** The two designs agree to 2e-15 relative in fp64 and about 1e-6 in fp32. The tests also check them
  against central finite differences of φ, on structures of different sizes in one batch.
- **Memory.** The coordinate sweep keeps a second derivative graph and needs about 30% more peak memory. Large
  periodic cells are memory-bound either way: 79 GiB for eight 135-atom cells with stress in fp64, so use smaller
  batches there.
