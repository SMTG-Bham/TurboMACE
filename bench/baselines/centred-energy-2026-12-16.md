# Fine-tuning objectives on rMD17 (16 December 2026, #805)

`python -m bench.centred_energy ~/models/omat-0-medium.tmace DATA` on one NVIDIA B200 (Baskerville `ncr-gpu06`, PyTorch
2.9.1+cu130, fp32).

The protocol is #805's second subset:
- **Model and data.** MACE-OMAT-0 medium with the exact radial MLP, fine-tuned separately on each molecule of
  rMD17 split 01. Train-file frames [256, 320) are for training, [320, 352) for validation, and test-file frames
  [128, 224) for testing.
- **Training.** Fused Adam, eight frames per update, the same batches for every objective. Learning rates are 3e-5,
  1e-4 and 3e-4, with checkpoints at 40, 80 and 160 updates and seeds 17, 29 and 51.
- **Calibration.** The energy offset at each checkpoint is fitted to the training frames only
  (`CompositionOffsets`).
- **Selection.** The checkpoint and rate are chosen per seed on validation energy MSE plus force MSE.

The table gives the median test MAE across seeds, in meV per molecule / meV/Å per Cartesian component. The rows in
italics are #805's figures (RTX 4080 SUPER, with the #798–#802 prototypes). Raw rows:
[`centred-energy-2026-12-16.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/centred-energy-2026-12-16.json).

| Molecule | Total energy + forces | Centred + forces | Per-atom energy + forces | Forces only | centred at 80 beats total at 160 |
|---|---:|---:|---:|---:|---:|
| ethanol | 12.84 / 44.82 | 8.72 / 34.97 | 10.32 / 35.08 | 10.44 / 35.19 | 3 of 3 |
| *#805* | 12.86 / 44.86 | 8.74 / 34.97 | 10.32 / 35.08 | 10.44 / 35.19 | |
| malonaldehyde | 16.46 / 55.98 | 11.94 / 42.59 | 13.18 / 41.91 | 13.43 / 42.40 | 3 of 3 |
| *#805* | 16.47 / 56.01 | 11.95 / 42.58 | 13.18 / 41.91 | 13.43 / 42.39 | |
| uracil | 19.86 / 65.51 | 15.00 / 43.56 | 14.69 / 43.58 | 14.70 / 43.65 | 3 of 3 |
| *#805* | 19.85 / 65.54 | 15.00 / 43.55 | 14.69 / 43.58 | 14.70 / 43.65 | |

Chosen rate and checkpoint per seed:

- ethanol total: 3e-05 at 160, 3e-05 at 160, 3e-05 at 160
- ethanol centred: 0.0001 at 160, 0.0001 at 160, 0.0001 at 160
- ethanol per_atom: 0.0001 at 160, 0.0001 at 160, 0.0001 at 160
- ethanol forces: 0.0001 at 160, 0.0001 at 160, 0.0001 at 160
- malonaldehyde total: 3e-05 at 160, 3e-05 at 160, 3e-05 at 160
- malonaldehyde centred: 3e-05 at 160, 0.0001 at 160, 0.0001 at 160
- malonaldehyde per_atom: 3e-05 at 160, 0.0001 at 160, 0.0001 at 160
- malonaldehyde forces: 3e-05 at 160, 0.0001 at 160, 0.0001 at 160
- uracil total: 3e-05 at 160, 3e-05 at 160, 3e-05 at 160
- uracil centred: 3e-05 at 160, 0.0001 at 160, 0.0001 at 160
- uracil per_atom: 3e-05 at 160, 0.0001 at 160, 0.0001 at 160
- uracil forces: 3e-05 at 160, 0.0001 at 160, 0.0001 at 160

## Findings

- **The issue's table reproduces** to within 0.05 meV and 0.05 meV/Å on another GPU and code path, every cell
  included.
- **Centring gives the lowest energy MAE for ethanol and malonaldehyde.** For uracil, per-atom and force-only are
  marginally lower (14.7 against 15.0 meV).
- **Forces.** All three energy-free-offset objectives (centred, per-atom, forces only) recover most of the force
  gain over the total-energy loss.
- **Envelopes.** On this subset, the best centred validation score at 80 updates beats the best total-energy score
  at 160 in 9 of 9 molecule/seed cases. #805 reports 17 of 18 across both subsets.
- **Rate.** The total-energy objective always chose the lowest rate (3e-5), so its offset fit limits the usable
  learning rate.
