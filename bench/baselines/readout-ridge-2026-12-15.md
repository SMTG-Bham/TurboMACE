# Ridge fits of the final readouts on rMD17 (15 December 2026, #803)

`python -m bench.readout_ridge ~/models/omat-0-medium.tmace DATA --device cuda|cpu` on one NVIDIA B200 and on 12
threads of a Xeon Platinum 8568Y+ (Baskerville `ncr-gpu06`, PyTorch 2.9.1+cu130). MACE-OMAT-0 medium,
fp64, exact radial MLP. The fitted readouts are found from the data flow: `linear_w#76` (128 × 1, the first layer's
scalar readout) and `linear_w#78` (16 × 1, the non-linear readout's last map), 144 weights.

The protocol is #803's. rMD17 split 01 NPZ files from https://github.com/andersx/rmd17-npz are used, with revised
labels converted to eV and eV/Å. Train-file frames [0, 64) are fitted, [64, 96) validate and test-file frames
[0, 96) evaluate; the original frame ids are disjoint. Each method has one offset per stoichiometry. The ridge
penalty runs over 1e-10 … 10 by decades. Adam is full-batch on the same centred objective from cached normal
products, with rates 1e-4, 1e-3, 0.01 and 0.03 and checkpoints at 20 … 1,000 steps. Both are chosen on validation
energy MSE plus force-component MSE. Raw rows: [`readout-ridge-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/readout-ridge-2026-12-15.json).

## Test MAE, meV per molecule / meV/Å per component (B200 features)

| molecule | offset only | Adam on the readouts | ridge on the readouts | #803 (offset / Adam / ridge) |
|---|---:|---:|---:|---|
| ethanol | 66.75 / 314.22 | 23.82 / 65.73 | **11.41 / 50.32** | 66.75 / 314.22 / 23.82 / 65.73 / 11.41 / 50.31 |
| malonaldehyde | 62.40 / 284.83 | 28.67 / 75.76 | **22.28 / 65.73** | 62.40 / 284.83 / 27.81 / 74.00 / 22.28 / 65.73 |
| uracil | 47.99 / 262.26 | 21.43 / 78.95 | **17.65 / 66.48** | 47.99 / 262.26 / 21.43 / 78.95 / 17.65 / 66.48 |

## Selected settings

| molecule | ridge λ | ridge \|d\| | condition | Adam rate | Adam steps | Adam \|d\| |
|---|---:|---:|---:|---:|---:|---:|
| ethanol | 1e-10 | 463.5 | 1.1e+05 | 0.03 | 1000 | 7.8 |
| malonaldehyde | 1e-08 | 82.8 | 1.3e+05 | 0.01 | 1000 | 6.4 |
| uracil | 1e-09 | 196.2 | 1.1e+05 | 0.03 | 1000 | 8.9 |

## Validation score along the ridge path (energy MSE + force MSE, eV², B200)

| molecule | 1e-10 | 1e-09 | 1e-08 | 1e-07 | 1e-06 | 1e-05 | 1e-04 | 1e-03 | 1e-02 | 1e-01 | 1e+00 | 1e+01 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ethanol | 4.73e-03 | 4.83e-03 | 4.93e-03 | 5.07e-03 | 5.43e-03 | 6.65e-03 | 9.59e-03 | 1.29e-02 | 1.78e-02 | 2.99e-02 | 6.98e-02 | 1.53e-01 |
| malonaldehyde | 8.52e-03 | 8.50e-03 | 8.46e-03 | 8.57e-03 | 8.71e-03 | 9.37e-03 | 1.11e-02 | 1.62e-02 | 2.45e-02 | 3.13e-02 | 6.36e-02 | 1.24e-01 |
| uracil | 8.33e-03 | 8.27e-03 | 8.28e-03 | 8.42e-03 | 8.95e-03 | 1.03e-02 | 1.30e-02 | 1.70e-02 | 2.29e-02 | 3.78e-02 | 7.40e-02 | 1.09e-01 |

## Cost

| hardware | molecule | features s (192 frames) | feature peak MiB | ridge path ms (12 λ) | Adam ms (24,000 steps) | export ΔE eV | export ΔF eV/Å |
|---|---|---:|---:|---:|---:|---:|---:|
| B200 | ethanol | 8.2 | 9258 | 27.6 | 51 | 1.8e-12 | 3.0e-13 |
| B200 | malonaldehyde | 6.1 | 9258 | 23.7 | 52 | 1.8e-12 | 1.1e-13 |
| B200 | uracil | 7.5 | 13559 | 27.9 | 49 | 3.6e-12 | 1.8e-13 |
| CPU, 12 threads | ethanol | 352.1 | – | 26.1 | 51 | 2.7e-12 | 2.9e-13 |
| CPU, 12 threads | malonaldehyde | 352.6 | – | 25.2 | 52 | 1.8e-12 | 6.1e-14 |
| CPU, 12 threads | uracil | 528.9 | – | 30.0 | 54 | 5.5e-12 | 1.3e-13 |

"Export" is the largest difference between the fit's predictions on the 96 test frames and the program written by
`apply_fit`, evaluated by the CPU engine (fp64, exact radial).

## Findings

- **#803 reproduces.** Offset-only and ridge errors equal the issue's to 0.01 meV, and so does Adam for ethanol and
  uracil. The selected Adam run for malonaldehyde differs slightly: 28.7 / 75.8 against 27.8 / 74.0.
- **Ridge beats Adam on every molecule and both metrics,** halving the energy error on ethanol. It takes one solve
  of milliseconds after the features.
- **The exported program is the fit.** The engine reproduces the cached predictions to 6e-12 eV and 3e-13 eV/Å.
  #803's 9.3e-5 eV/Å was an fp32 design.
- **Conditioning.** The design's condition number is about 1e5. The validation choice is the smallest penalties
  (1e-10 … 1e-8), with |d| of 80–460 against unit-scale weights. Ethanol's |d| ≈ 464 matches #803. These weights
  fit this data and are not shown to be stable elsewhere.
- **Feature cost.** The features dominate: a double-backward pass per weight per batch of 32 frames, 6–8 s per
  molecule on the B200 and 6–9 minutes on 12 CPU threads. `is_grads_batched` was no faster on the B200
  (1.08 s either way for 32 ethanol frames).
