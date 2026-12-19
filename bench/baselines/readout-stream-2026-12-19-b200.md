# Readout ridge fits streamed block by block (19 December 2026, #804)

`python -m bench.readout_stream ~/models/omat-0-medium.tmace DATA --device cuda` on one NVIDIA B200 (Baskerville
`ncr-gpu02`, 16 cores of the node, PyTorch 2.9.1+cu130). MACE-OMAT-0 medium, exact radial MLP, fp64 features
(`readout_features`, batch 32), 144 readout weights. rMD17 split 01: train-file frames [0, 950) added in blocks of
50, frames [950, 1000) validate, test-file frames [0, 96) test; the MD17 frame ids of the three sets are disjoint.
One offset per stoichiometry; penalties 1e-10 ... 10 by decades, chosen on validation energy MSE plus force-component
MSE. Raw rows: [`readout-stream-2026-12-19-b200.json`](readout-stream-2026-12-19-b200.json).

After each block the path is solved and scored from the accumulators alone (`RidgeAccumulator.path` and `.errors`).
At the end, `ridge_path` solves the same 950 frames from their features held in memory.

## Streamed against in memory, 950 frames

| molecule | kept: accumulator | kept: `phi` + `J` | solve: streamed | solve: in memory | largest difference (12 penalties) |
|---|---:|---:|---:|---:|---|
| ethanol | 0.34 MB | 30.6 MB | 6.2 ms | 168 ms | d 7.9e-12 rel., 3.6e-9 meV, 2.1e-9 meV/Å |
| malonaldehyde | 0.34 MB | 30.6 MB | 6.2 ms | 166 ms | d 2.4e-11 rel., 8.2e-9 meV, 3.9e-9 meV/Å |
| uracil | 0.35 MB | 40.5 MB | 6.3 ms | 217 ms | d 4.7e-11 rel., 5.8e-8 meV, 2.1e-8 meV/Å |

- **The fits are the same.** The largest weight change differs by 5e-11 relative, and the test predictions by
  6e-8 meV and 2e-8 meV/Å, at every penalty, including the near-unpenalised 1e-10 the validation picks.
- **Memory no longer grows with the data:** the accumulator is (k + P + 1)² + (P + 1)² numbers, 0.34 MB here,
  whatever the frame count. The in-memory features grow by 3 × atoms × 144 numbers per frame (32 kB for 9 atoms).
- **The solve is 27–35× faster** on 950 frames, because it starts from a 148-row factor rather than 27k–35k rows.
  Folding a block costs one QR of its rows: 0.2 s in all for 19 blocks.
- Features dominate the total: 8.3–12.2 s of 8.4–12.4 s cumulative per molecule.

## Learning curve and time to a validation target

Cumulative time (features, folds and solves), the chosen penalty, and RMSE (meV per molecule / meV/Å per component).

| molecule | frames | seconds | λ | validation RMSE | test RMSE |
|---|---:|---:|---:|---|---|
| ethanol | 50 | 0.8 | 1e-10 | 12.3 / 68.0 | 15.3 / 70.7 |
| ethanol | 100 | 1.6 | 1e-10 | 12.2 / 62.7 | 15.1 / 66.1 |
| ethanol | 400 | 4.2 | 1e-10 | 12.7 / 61.7 | 13.3 / 61.7 |
| ethanol | 950 | 9.0 | 1e-10 | 13.1 / 61.2 | 13.0 / 61.0 |
| malonaldehyde | 50 | 0.4 | 1e-8 | 32.7 / 91.6 | 31.0 / 89.7 |
| malonaldehyde | 150 | 1.3 | 1e-8 | 31.6 / 85.2 | 29.4 / 84.3 |
| malonaldehyde | 400 | 3.5 | 1e-8 | 31.7 / 84.1 | 28.9 / 83.1 |
| malonaldehyde | 950 | 8.3 | 1e-9 | 30.9 / 83.2 | 29.1 / 82.8 |
| uracil | 50 | 0.6 | 1e-10 | 25.4 / 95.3 | 24.5 / 91.9 |
| uracil | 100 | 1.3 | 1e-10 | 23.8 / 93.0 | 23.2 / 89.5 |
| uracil | 400 | 5.1 | 1e-10 | 23.7 / 89.3 | 24.0 / 86.0 |
| uracil | 950 | 12.2 | 1e-10 | 23.5 / 89.0 | 24.0 / 85.4 |

- **Time to target** (the first block whose validation score is within 10% of the 950-frame one): 100 frames and
  1.6 s for ethanol, 150 and 1.3 s for malonaldehyde, 100 and 1.3 s for uracil.
- **A 144-weight readout saturates early.** From 100 to 950 frames the test force error falls by 4–8% and the energy
  error changes by at most 2.1 meV. Streaming lets a run stop adding data once the validation curve is flat, which the
  in-memory path can only do by refitting from scratch at each size.
- These are correlated 500 K trajectory frames of one molecule each; the curve says nothing about diverse materials
  datasets (box 4 of #803).
