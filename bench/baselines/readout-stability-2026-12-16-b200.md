# Readout ridge fits away from their data: penalty, extrapolation and dynamics (16 December 2026, #803)

`python -m bench.readout_stability ~/models/omat-0-medium.tmace DATA --device cuda` on one NVIDIA B200 (Baskerville
`ncr-gpu08`, shared; PyTorch 2.9.1+cu130), MACE-OMAT-0 medium with the exact radial MLP, rMD17 split 01 (ethanol and
malonaldehyde, 9 atoms; uracil, 12). The fits are `readout-ridge`'s: train-file frames [0, 64) fit, [64, 96) validate,
test-file frames [0, 96) evaluate, the penalty chosen on validation energy MSE plus force-component MSE. The designs'
condition numbers are 1.1–1.3 × 10⁵. Raw rows of both runs: [`readout-stability-2026-12-16-b200.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/readout-stability-2026-12-16-b200.json).

Two runs:

- **First run** (`--replicas 16 --steps 40000 --nve-steps 20000 --chunk 4000`): the penalty sweep and extrapolation,
  NVT at 500 K, and NVE. Its intact test compared the covalent graph (natural cutoffs × 1.2) without hysteresis, so
  hot bond vibrations at 1000 K counted as failures: its 1000 K counts are not reported.
- **Hysteresis rerun** (`--nve-steps 0 --temperatures 1000`, one process per molecule): NVT at 1000 K with the
  committed test. A start bond is lost beyond 1.6×, and a new pair bonds below 1.0×, the sum of the covalent radii. The
  bonds lost and formed are recorded.

Dynamics: Langevin NVT (friction 0.01/fs, 0.5 fs, 20 ps) from 16 test frames, checked every 2 ps; NVE (10 ps)
from the 500 K test frames, drift of the conserved energy from a linear fit per replica. Programs: the base model, the
selected fit, and two stronger penalties.

## Penalty sweep and extrapolation

Correction RMS: the fitted change to the base model, energy (meV, centred) / force (meV/Å), on the test frames (×1) and on test frames stretched ×1.5 and ×2 about the aligned mean training geometry.

| molecule | λ | ‖d‖ | validation score | test MAE meV, meV/Å | correction RMS ×1 | ×1.5 | ×2 |
|---|---:|---:|---:|---|---|---|---|
| ethanol | 1e-10 (selected) | 463.5 | 4.73e-03 | 11.41 / 50.32 | 83 / 417 | 1303 / 996 | 2712 / 1132 |
| ethanol | 1e-09 | 213.4 | 4.83e-03 | 11.58 / 50.84 | 83 / 416 | 1376 / 1046 | 2925 / 1217 |
| ethanol | 1e-08 | 102.5 | 4.93e-03 | 11.83 / 51.55 | 82 / 416 | 1430 / 1067 | 3071 / 1262 |
| ethanol | 1e-07 | 46.2 | 5.07e-03 | 13.09 / 52.90 | 82 / 416 | 1433 / 1046 | 2912 / 1252 |
| ethanol | 1e-06 | 23.1 | 5.43e-03 | 15.69 / 54.68 | 81 / 415 | 1433 / 1050 | 2746 / 1250 |
| ethanol | 1e-05 | 11.6 | 6.65e-03 | 20.94 / 59.57 | 79 / 412 | 1219 / 888 | 2375 / 1042 |
| ethanol | 1e-04 | 4.3 | 9.59e-03 | 26.89 / 70.50 | 77 / 409 | 614 / 524 | 1177 / 541 |
| ethanol | 1e-03 | 1.8 | 1.29e-02 | 31.11 / 80.82 | 75 / 404 | 166 / 317 | 314 / 262 |
| ethanol | 1e-02 | 0.8 | 1.78e-02 | 38.59 / 94.18 | 67 / 386 | 72 / 285 | 70 / 222 |
| ethanol | 1e-01 | 0.4 | 2.99e-02 | 47.15 / 125.12 | 54 / 344 | 65 / 270 | 104 / 212 |
| ethanol | 1e+00 | 0.2 | 6.98e-02 | 53.62 / 198.87 | 33 / 206 | 66 / 180 | 113 / 152 |
| ethanol | 1e+01 | 0.0 | 1.53e-01 | 63.68 / 289.34 | 8 / 46 | 22 / 43 | 34 / 39 |
| malonaldehyde | 1e-10 | 200.6 | 8.52e-03 | 22.47 / 65.59 | 77 / 356 | 583 / 1260 | 1321 / 1345 |
| malonaldehyde | 1e-09 | 132.5 | 8.50e-03 | 22.26 / 65.56 | 76 / 356 | 560 / 1216 | 1281 / 1301 |
| malonaldehyde | 1e-08 (selected) | 82.8 | 8.46e-03 | 22.28 / 65.73 | 76 / 356 | 544 / 1175 | 1227 / 1256 |
| malonaldehyde | 1e-07 | 43.8 | 8.57e-03 | 22.77 / 66.66 | 76 / 356 | 494 / 1078 | 1110 / 1175 |
| malonaldehyde | 1e-06 | 22.1 | 8.71e-03 | 23.97 / 68.08 | 74 / 355 | 346 / 766 | 896 / 936 |
| malonaldehyde | 1e-05 | 10.1 | 9.37e-03 | 25.85 / 70.56 | 72 / 350 | 251 / 606 | 853 / 852 |
| malonaldehyde | 1e-04 | 4.5 | 1.11e-02 | 28.84 / 77.45 | 68 / 344 | 169 / 506 | 641 / 709 |
| malonaldehyde | 1e-03 | 1.7 | 1.62e-02 | 33.52 / 92.79 | 62 / 336 | 75 / 310 | 210 / 319 |
| malonaldehyde | 1e-02 | 0.6 | 2.45e-02 | 42.48 / 113.71 | 53 / 324 | 53 / 252 | 74 / 219 |
| malonaldehyde | 1e-01 | 0.3 | 3.13e-02 | 49.17 / 132.87 | 45 / 289 | 48 / 214 | 69 / 188 |
| malonaldehyde | 1e+00 | 0.2 | 6.36e-02 | 55.32 / 191.01 | 23 / 156 | 29 / 117 | 36 / 98 |
| malonaldehyde | 1e+01 | 0.0 | 1.24e-01 | 61.10 / 265.66 | 5 / 30 | 8 / 24 | 7 / 19 |
| uracil | 1e-10 | 340.1 | 8.33e-03 | 17.58 / 66.32 | 61 / 332 | 100 / 352 | 153 / 391 |
| uracil | 1e-09 (selected) | 196.2 | 8.27e-03 | 17.65 / 66.48 | 61 / 331 | 100 / 351 | 152 / 389 |
| uracil | 1e-08 | 110.0 | 8.28e-03 | 17.85 / 66.74 | 61 / 330 | 100 / 351 | 153 / 387 |
| uracil | 1e-07 | 59.4 | 8.42e-03 | 18.39 / 67.59 | 61 / 329 | 99 / 349 | 155 / 385 |
| uracil | 1e-06 | 26.9 | 8.95e-03 | 19.34 / 70.90 | 60 / 326 | 98 / 343 | 158 / 379 |
| uracil | 1e-05 | 10.7 | 1.03e-02 | 20.84 / 76.55 | 60 / 322 | 96 / 337 | 152 / 368 |
| uracil | 1e-04 | 4.3 | 1.30e-02 | 21.92 / 86.12 | 58 / 317 | 88 / 325 | 131 / 344 |
| uracil | 1e-03 | 1.6 | 1.70e-02 | 24.04 / 97.42 | 54 / 310 | 79 / 310 | 107 / 313 |
| uracil | 1e-02 | 0.8 | 2.29e-02 | 27.22 / 111.52 | 45 / 288 | 65 / 279 | 83 / 271 |
| uracil | 1e-01 | 0.4 | 3.78e-02 | 33.91 / 144.05 | 34 / 229 | 47 / 212 | 57 / 198 |
| uracil | 1e+00 | 0.1 | 7.40e-02 | 41.95 / 203.28 | 15 / 107 | 21 / 100 | 28 / 95 |
| uracil | 1e+01 | 0.0 | 1.09e-01 | 47.21 / 250.30 | 3 / 27 | 5 / 25 | 7 / 25 |

## Dynamics

| molecule | program | 500 K NVT intact (first run) | 1000 K NVT intact (hysteresis rerun) | bond changes at 1000 K (lost; formed) | NVE drift meV/atom/ps, median (max \|.\|) |
|---|---|---:|---:|---|---|
| ethanol | base | 16/16 | 16/16 | — | -0.001 (0.008) |
| ethanol | ridge 1e-10 (selected) | 16/16 | 13/16 | C0-O2; — / C0-O2; — / C0-O2; — | 0.000 (0.010) |
| ethanol | ridge 1e-04 | 16/16 | 16/16 | — | 0.001 (0.014) |
| ethanol | ridge 1e-02 | 16/16 | 16/16 | — | -0.001 (0.013) |
| malonaldehyde | base | 16/16 | 16/16 | — | 0.002 (0.011) |
| malonaldehyde | ridge 1e-08 (selected) | 16/16 | 16/16 | — | 0.001 (0.008) |
| malonaldehyde | ridge 1e-04 | 16/16 | 16/16 | — | 0.002 (0.009) |
| malonaldehyde | ridge 1e-02 | 16/16 | 16/16 | — | -0.000 (0.009) |
| uracil | base | 16/16 | 16/16 | — | -0.002 (0.011) |
| uracil | ridge 1e-09 (selected) | 16/16 | 13/16 | N2-C3, N4-C5; — / N4-C5; — / N2-C3, N4-C5; — | -0.001 (0.008) |
| uracil | ridge 1e-04 | 16/16 | 16/16 | — | -0.003 (0.008) |
| uracil | ridge 1e-02 | 16/16 | 16/16 | — | 0.001 (0.007) |

## Findings

- **The validation-selected penalty is essentially no penalty.** The validation score keeps improving down to the
  weakest penalties, so the selection lands at λ = 1e-10 (ethanol), 1e-8 (malonaldehyde) and 1e-9 (uracil), with
  weight changes ‖d‖ of 83–464. λ = 1e-4 scores 1.3–2.0× worse on validation. The test MAE gains are real: energy MAE
  11.4 against 26.9 meV (ethanol), 22.3 against 28.8 (malonaldehyde) and 17.6 against 21.9 (uracil).
- **Those fits break bonds at 1000 K that the base model keeps.** With the hysteresis test, the base model is intact in
  16/16 replicas for all three molecules. The selected fits lose C0–O2 in 3/16 ethanol replicas, and the ring bonds
  N2–C3 and N4–C5 in 3/16 uracil replicas, between 2 and 18 ps. No bonds form. λ = 1e-4 and 1e-2 stay intact in every
  replica of every molecule, as does malonaldehyde's selected fit. At 500 K everything stays intact, and NVE drift is
  ≤ 0.014 meV/atom/ps for every program, so the fits stay conservative.
- **The stretched-frame correction does not predict which fits fail.** For the selected fits, the energy correction's
  RMS grows from the test frames to frames stretched ×2 by 33× (ethanol), 16× (malonaldehyde) and 2.5× (uracil).
  Malonaldehyde, which grows fast, has no failures, and uracil, which grows slowly, does. λ ≥ 1e-2 keeps the growth
  below 2× for all three.
- **The first run's 1000 K counts were artefacts.** Without hysteresis, the base model had lost 1/16 ethanol and 3/16
  malonaldehyde replicas, and malonaldehyde's selected fit 8/16. With hysteresis, all of these are intact.
- **For box 3:** choosing λ on validation error alone selects fits that are accurate near the data but less robust at
  high temperature. A floor of about λ = 1e-4 kept every replica intact here at a cost of 4–16 meV in test energy MAE.
  These are three molecules from one split, so this is not yet a rule.

