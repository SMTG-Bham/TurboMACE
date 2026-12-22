# Force fine-tuning: Adam against Muon on the channel matrices (15–16 December 2026, #806)

`python -m bench.hybrid_muon ~/models/omat-0-medium.tmace DATA --device cuda` on one NVIDIA B200 (Baskerville
`ncr-gpu06`, PyTorch 2.9.1+cu130), fp32, exact radial MLP, MACE-OMAT-0 medium.

The protocol is #806's:
- **Data:** rMD17 split 01 NPZ files (https://github.com/andersx/rmd17-npz), revised labels in eV and eV/Å.
  Train-file frames [512, 576) are fitted, [576, 608) validate and test-file frames [384, 480) evaluate; the
  original frame ids are disjoint.
- **Training:** eight frames per update, drawn per seed and the same in both arms, from identical initial weights.
- **Loss:** the centred energy MSE (batch residuals minus their mean) plus the force-component MSE.
- **Calibration:** the energy offset is the mean training residual at each checkpoint.
- **Search:** rates 3e-5, 1e-4 and 3e-4; checkpoints 40, 80 and 160; seeds 17, 29 and 51. Each choice minimises
  validation energy MSE plus force MSE.
- **Arms:** Adam is fused `torch.optim.Adam` on every weight. The hybrid is
  `turbomace.optim.hybrid_optimizer(net, lr, elements=<the molecule's>, adam_kwargs=dict(fused=True))`: Muon on the
  20 `linear` and 5 `elem_linear` channel tensors (35 matrices for H/C/O, 40 for H/C/N/O), and fused Adam on the
  17 other tensors.

Values are medians across seeds, in meV per molecule and meV/Å per Cartesian component. Times cover 160 updates,
including assembling each batch's graph tensors, and exclude validation. Raw rows:
[`hybrid-muon-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/hybrid-muon-2026-12-15.json).

## Test MAE and time

| molecule | Adam energy / force MAE | hybrid energy / force MAE | Adam → hybrid s per 160 updates | #806 (Adam / hybrid / s) |
|---|---:|---:|---:|---|
| ethanol | 9.96 / 31.62 | **7.71 / 26.66** | 5.787 → 5.970 (+3.2%) | 9.93 / 31.63 / 7.64 / 27.03 / 1.386 → 1.409 |
| malonaldehyde | 11.63 / 43.25 | **9.89 / 43.61** | 5.788 → 5.963 (+3.0%) | 11.61 / 43.36 / 9.94 / 43.68 / 1.399 → 1.410 |
| uracil | 13.23 / 41.09 | **10.31 / 35.60** | 5.793 → 5.968 (+3.0%) | 13.22 / 41.16 / 10.28 / 35.66 / 1.792 → 1.811 |

## Every seed's choice

| molecule | arm | seed | rate | updates | energy MAE | force MAE |
|---|---|---:|---:|---:|---:|---:|
| ethanol | adam | 17 | 1e-04 | 160 | 9.98 | 31.35 |
| ethanol | adam | 29 | 1e-04 | 160 | 9.96 | 33.25 |
| ethanol | adam | 51 | 1e-04 | 160 | 9.86 | 31.62 |
| ethanol | hybrid | 17 | 1e-04 | 160 | 7.84 | 26.66 |
| ethanol | hybrid | 29 | 1e-04 | 160 | 7.07 | 25.31 |
| ethanol | hybrid | 51 | 1e-04 | 160 | 7.71 | 27.23 |
| malonaldehyde | adam | 17 | 3e-05 | 160 | 11.73 | 44.65 |
| malonaldehyde | adam | 29 | 1e-04 | 160 | 10.66 | 40.63 |
| malonaldehyde | adam | 51 | 3e-05 | 160 | 11.63 | 43.25 |
| malonaldehyde | hybrid | 17 | 1e-04 | 160 | 9.89 | 43.61 |
| malonaldehyde | hybrid | 29 | 1e-04 | 160 | 9.79 | 38.85 |
| malonaldehyde | hybrid | 51 | 3e-05 | 160 | 12.65 | 44.58 |
| uracil | adam | 17 | 1e-04 | 160 | 13.14 | 40.96 |
| uracil | adam | 29 | 3e-05 | 160 | 13.64 | 45.94 |
| uracil | adam | 51 | 1e-04 | 160 | 13.23 | 41.09 |
| uracil | hybrid | 17 | 1e-04 | 160 | 10.58 | 36.50 |
| uracil | hybrid | 29 | 1e-04 | 160 | 10.31 | 35.18 |
| uracil | hybrid | 51 | 1e-04 | 160 | 9.80 | 35.60 |

## Findings

- **#806 reproduces.** Adam's medians equal the issue's to 0.1 meV and 0.2 meV/Å. The hybrid's are within 0.1 meV
  and 0.4 meV/Å.
- **The hybrid lowers the median energy error on all three molecules** (by 17–22%). It lowers the force error on
  ethanol and uracil, and matches it on malonaldehyde (0.4 meV/Å higher).
- **Time.** Here an update takes about 36 ms on the reference path; #806's took 9 ms on the #798–#802 path.
  The optimiser step alone (MACE-OMAT-0 medium, fp32, B200) costs 1.2 ms for the hybrid against 0.12 ms for fused
  Adam. Every 128 × 128 matrix (35 for H/C/O) is stacked into one tensor and goes through five batched
  Newton–Schulz iterations. An earlier version that visited each parameter separately cost about 4 ms per update
  (+11%).
- **Not shown:** the alternatives and robustness checks of #806's second and third boxes. Three seeds on short,
  correlated trajectories are weak evidence, so the hybrid remains an option, not a default.
