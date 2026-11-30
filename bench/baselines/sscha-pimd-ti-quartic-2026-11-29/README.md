# SSCHA against pimd + TI and exact quantum mechanics on an anharmonic crystal (#537, 29 November 2026)

`compare.py` (run from the repository root: `python bench/baselines/sscha-pimd-ti-quartic-2026-11-29/compare.py out.json`)
uses the periodic two-atom quartic bond of `tests/support/crystal_helpers.py` (`PairCrystal`, masses 1 and 2 amu, 10 A
box, V = -1 + |d|^2/2 + q d_x^4 eV), at 300 K and q = 0.1 and 1.0. Its relative x mode is a quartic oscillator of reduced
mass 2/3 amu, so the exact quantum free energy comes from a finite-difference diagonalisation (6,000 points on
[-2.5, 2.5] A; at q = 0 it matches the harmonic formula to 3e-8 eV).

Compared (`compare.json`, `compare.log`):
- **exact**: the diagonalisation, plus the harmonic y and z modes and free translation;
- **Gaussian variational**: the exact optimum of the quantum Gaussian trial (what SSCHA converges to);
- **SSCHA**: `turbomace.sscha.sscha`, 1,400 configurations per population, seed 3, the settings of
  `test_quartic_variational_minimum_and_sample_reuse`;
- **pimd + TI**: `turbomace.pimd.crystal_free_energy` (harmonic reference, classical TI, quantum mass TI), 32 beads,
  6 classical and 6 mass nodes, 8 replicas, 6,000 steps of 0.25 fs, 250 fs discarded, PILE tau 10 fs, seed 7.

| q | exact | Gaussian variational | SSCHA | pimd + TI |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | -1.10496 | -1.10495 | -1.10495 +- 0.00002 | -1.10491 +- 0.00014 |
| 1.0 | -1.10112 | -1.10103 | -1.10097 +- 0.00018 | -1.10110 +- 0.00018 |

Phoenix pcg052 (CPU, 4 threads), `ls_dev` e1152737; about 110 s per pimd + TI case and under a second per SSCHA case.
