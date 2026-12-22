# Readout ridge fits in dynamics: seven more rMD17 molecules (19 December 2026, #803)

This extends the [16 December baseline](readout-stability-2026-12-16-b200.md) (ethanol, malonaldehyde, uracil) to the
other seven molecules of rMD17 split 01, with the same fits, penalties, bond test and programs.

**Run:** `python -m bench.readout_stability ~/models/omat-0-medium.tmace DATA --molecules M --device cuda --temperatures
1000 --nve-steps 10000`, one process per molecule, seven at once on one NVIDIA B200 (Baskerville `ncr-gpu02`,
PyTorch 2.9.1+cu130). The model is MACE-OMAT-0 medium with the exact radial MLP, in fp64. Azobenzene's features were
rerun alone with `--batch-size 8` after the seven-way run ran out of device memory.

**Changes from 16 December:**
- **NVT:** Langevin at 1000 K (friction 0.01/fs, 0.5 fs) for 10 ps instead of 20, from 16 test frames, checked
  every 1 ps.
- **NVE:** 5 ps from the 500 K test frames.
- **Bond test:** unchanged. A start bond is lost beyond 1.6×, and a new pair bonds below 1.0×, the sum of the covalent
  radii.
- **Programs:** the base model, the validation-selected fit, and λ = 1e-4 and 1e-2.

Raw rows, with the whole λ sweep and the stretched-frame corrections:
[`readout-stability-2026-12-19-b200.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/readout-stability-2026-12-19-b200.json).

## Fits

The condition number is the design's. Correction growth is the RMS of the fitted energy change on test frames
stretched ×2 about the aligned mean training geometry, over that on the test frames. Validation score is energy MSE
plus force-component MSE.

| molecule | atoms | condition | selected λ | ‖d‖ selected | val score selected / 1e-4 | test MAE selected (meV, meV/Å) | test MAE 1e-4 | correction growth ×2 / ×1 (energy) selected, 1e-4, 1e-2 |
|---|---:|---:|---:|---:|---|---|---|---|
| aspirin | 21 | 3.8e+04 | 1e-09 | 143.7 | 1.80e-02 / 2.05e-02 | 39.28 / 91.18 | 40.29 / 94.31 | 6.4 / 2.3 / 1.7 |
| azobenzene | 24 | 9.8e+04 | 1e-10 | 661.1 | 7.24e-03 / 1.38e-02 | 25.56 / 59.41 | 40.28 / 78.83 | 37.6 / 12.2 / 5.8 |
| benzene | 12 | 2.3e+06 | 1e-10 | 267.5 | 1.94e-04 / 1.11e-03 | 1.63 / 9.15 | 5.31 / 24.63 | 2.2 / 2.3 / 2.2 |
| naphthalene | 18 | 2.7e+05 | 1e-10 | 468.4 | 2.98e-03 / 7.16e-03 | 11.68 / 39.17 | 18.03 / 60.15 | 2.1 / 1.9 / 1.9 |
| paracetamol | 20 | 4.4e+04 | 1e-09 | 227.6 | 1.48e-02 / 1.83e-02 | 32.06 / 86.64 | 33.17 / 95.68 | 10.6 / 3.6 / 3.3 |
| salicylic | 16 | 7.1e+04 | 1e-07 | 40.1 | 8.11e-03 / 1.14e-02 | 19.08 / 65.13 | 24.00 / 77.06 | 2.0 / 1.8 / 1.8 |
| toluene | 15 | 1.7e+05 | 1e-10 | 353.8 | 3.22e-03 / 6.02e-03 | 12.27 / 37.74 | 18.61 / 52.80 | 2.8 / 2.0 / 1.9 |

## Dynamics at 1000 K and NVE drift

| molecule | program | 1000 K NVT intact | bond changes (lost; formed) | NVE drift meV/atom/ps, median (max \|.\|) |
|---|---|---:|---|---|
| aspirin | base | 15/16 | C11-O12; — | -0.002 (0.017) |
| aspirin | ridge 1e-09 (selected) | 16/16 | — | 0.001 (0.016) |
| aspirin | ridge 1e-04 | 16/16 | — | 0.003 (0.012) |
| aspirin | ridge 1e-02 | 14/16 | C11-O12; C0-C11 / C11-O12; — | -0.001 (0.018) |
| azobenzene | base | 16/16 | — | 0.000 (0.005) |
| azobenzene | ridge 1e-10 (selected) | 13/16 | N0-C8; — / N0-C8, N1-C2; — / N0-C8, N1-C2; — | 0.000 (0.013) |
| azobenzene | ridge 1e-04 | 16/16 | — | -0.000 (0.010) |
| azobenzene | ridge 1e-02 | 16/16 | — | -0.000 (0.010) |
| benzene | base | 16/16 | — | -0.002 (0.009) |
| benzene | ridge 1e-10 (selected) | 16/16 | — | 0.002 (0.006) |
| benzene | ridge 1e-04 | 16/16 | — | 0.002 (0.016) |
| benzene | ridge 1e-02 | 16/16 | — | -0.000 (0.015) |
| naphthalene | base | 16/16 | — | 0.004 (0.014) |
| naphthalene | ridge 1e-10 (selected) | 16/16 | — | 0.001 (0.013) |
| naphthalene | ridge 1e-04 | 16/16 | — | -0.001 (0.013) |
| naphthalene | ridge 1e-02 | 16/16 | — | 0.002 (0.010) |
| paracetamol | base | 16/16 | — | -0.001 (0.016) |
| paracetamol | ridge 1e-09 (selected) | 16/16 | — | 0.002 (0.013) |
| paracetamol | ridge 1e-04 | 16/16 | — | -0.001 (0.010) |
| paracetamol | ridge 1e-02 | 16/16 | — | 0.002 (0.013) |
| salicylic | base | 14/16 | O3-H10; — / O3-H10; — | -0.002 (0.021) |
| salicylic | ridge 1e-07 (selected) | 15/16 | O3-H10; — | 0.001 (0.012) |
| salicylic | ridge 1e-04 | 13/16 | O3-H10; — / O3-H10; O8-H10 / O3-H10; — | -0.003 (0.013) |
| salicylic | ridge 1e-02 | 14/16 | O3-H10; — / O3-H10; — | 0.001 (0.023) |
| toluene | base | 16/16 | — | -0.001 (0.023) |
| toluene | ridge 1e-10 (selected) | 16/16 | — | 0.001 (0.018) |
| toluene | ridge 1e-04 | 16/16 | — | 0.002 (0.012) |
| toluene | ridge 1e-02 | 16/16 | — | 0.003 (0.020) |

**Bonds named in the table:**
- **Salicylic acid's O3–H10** is the hydroxyl O–H. H10 starts 1.72 Å from the carbonyl O8, so its loss is a proton hop
  across the intramolecular hydrogen bond. One λ = 1e-4 replica records the new O8–H10 bond; in the others the new
  bond stays above the 1.0× threshold.
- **Aspirin's C11–O12** is the ester bond to the ring. The acetyl group leaves, and in one λ = 1e-2 replica its
  carbon bonds to C0.

## Findings, with the 16 December molecules

- **In three of the ten molecules, the validation-selected fits break bonds that the base model keeps:** ethanol,
  uracil and azobenzene, each in 3 of 16 replicas. Azobenzene's selected fit (λ = 1e-10, ‖d‖ = 661) loses the N–phenyl
  bond N0–C8, sometimes together with N1–C2. The base model and λ = 1e-4 keep all 16.
- **λ = 1e-4 broke no bond that the base model keeps, in any molecule.**
  - In eight molecules both are fully intact.
  - In aspirin, λ = 1e-4 keeps all 16 replicas where the base model loses the ester bond once.
  - In salicylic acid every program shows the proton hop, which the base model also makes: base 14/16, λ = 1e-4
    13/16.
  - The λ = 1e-2 fits match the base model's chemistry, though aspirin's loses the ester bond twice.
- **What λ = 1e-4 costs:**
  - test energy MAE rises by 1.0 (aspirin) to 14.7 meV (azobenzene) over the selected fits here, against 4–16 meV for
    the first three molecules;
  - the validation score is 1.1–5.7× worse; benzene's selected fit is already at 1.6 meV.
- **Correction growth on stretched frames does not predict failures.**
  - Among the failing fits: azobenzene's grows 38× and ethanol's 33×, but uracil's only 2.5×.
  - Among the intact ones: malonaldehyde's grows 16× and paracetamol's 11×.
- **NVE drift is at most 0.023 meV/atom/ps** in every program, so the fits stay conservative.
- **For the recipe:** validation picks penalties of 1e-10 to 1e-7 here, essentially unpenalised. With a floor of
  λ = 1e-4, no fit broke a bond that the base model keeps, across all ten molecules. A short hot-dynamics check is
  the alternative.
