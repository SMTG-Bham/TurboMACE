---
orphan: true
---

# Path-integral work on `ls_dev`: state and handover (November 2026)

The RPMD/PIMD issues of the November 2026 survey were worked on `ls_dev` on a CPU-only workstation (WSL2, the GPU
driver hung, 20 logical CPUs, 8 GB). Every item below has tests and a CHANGELOG entry that states what is not done.
This note lists what still needs other hardware or a decision. Delete it once the follow-up is done.

## Done on `ls_dev` (code, tests, guide, CHANGELOG)

| Issue | What | Commits (code / docs) |
| --- | --- | --- |
| #373 | Eco springs: fit, `pimd(path_integral="eco")`, water example, timestep series | `6fdbe569` `b77d8d6b` `d3fe10ff` `88d8360e` `7f349962` |
| #525 | per-atom centroid-virial kinetic-energy tensors, `bond_frame` | `1c2001d5` / `975efd98` |
| #527 | fixed atoms (`FixAtoms`, `FixCartesian`), slab example; `FixCom` | `ac91a57e` `40bee96c` `d712d7c2` `738bdd1b` / `63f24a7c` `87620057` |
| #524 | centroid-virial pressure and stress (`log_stress`) | `0afd9372` / `ac0638ad` |
| #528 | items 1-2: thermodynamic isotope FEP (`method="td"`), site fractionation | `8f4d313a` `f6f074a4` / `0dff5ef2` |
| #530 | PILE-G | `a42de200` / `3ba89e44` |
| #531 | deconvolution of Langevin broadening in spectra | `766724e2` / `4f46c7ea` |
| #536 | kinetic isotope effects by PI-FEP: unbound, bound, along a collective variable; malonaldehyde example | `caa6441e` `a1548825` `9a7870b3` / `81df75a3` `f1bae3c1` `6ea7b6f0` |
| #65 | isotropic constant-pressure PIMD (`CentroidBarostat`); biased NPT and the i-PI comparison added at the merge into `main` | `2ece0176` / `a6694487` |
| #535 | part 1 of 3: `quantum_excess_free_energy` from the classical limit | `ae19e6b6` / `ef0b9f3c` |
| #526 | replica exchange: temperature ladders (internal modes rescaled) and umbrella windows | `09b5afd0` / `ef0b9f3c` |
| #143 | ring-polymer instanton rates | `6307064a` / `ef0b9f3c` |

Runs without any new option are unchanged bit for bit; this was checked after each feature by saving every output
array of fixed Trotter, Eco, frozen-centroid and LJ cases and comparing them (352 arrays, none differed). The last full
`pytest tests/pimd` before the final two features gave 267 passed and 42 skipped; the files of those two features
(`test_pimd_fix_com.py`, `test_pimd_kie.py`, `test_pimd_rates.py`, `test_pimd_cv.py`) passed afterwards.

## Needs a GPU or a bigger machine

- **CUDA tests:** run on 25 November 2026 when `ls_dev` was merged into `main` (RTX 4080 SUPER, CUDA 13.3): all 15
  in `tests/pimd/test_pimd_cuda.py` pass. They found one bug, now fixed: the warm-up before the first capture of a
  half step ran the barostat on the real cells, so CUDA runs rescaled twice in that step.
- **Malonaldehyde KIE convergence (#536).** `examples/pimd/malonaldehyde_kie.py` with MACE-OFF23 small at 300 K gave
  `k_H / k_D` 4.79 +- 0.23 at P = 16 and 5.64 +- 0.13 at P = 32 (classical 1.39), so it is not converged. Run
  `--beads 64` and `--beads 96`, ideally with more replicas, and update the example's docstring, the guide and the
  CHANGELOG with the converged value. A P = 64 run on the CPU takes about 45 minutes and did not survive here.
- **i-PI comparisons** (#524 pressure for water, #527 fixed atoms) and per-backend GPU costs are not done.
- **#137** (contraction): only the GPU water run is left. **#67, #269**: need other hardware.

## Needs a decision

- **#535 part 2, classical thermodynamic integration.** The issue asks for a harmonic-reference Component in
  `turbomace.md` that mixes `V_lambda = (1 - lambda) V_harm + lambda V`. This is not done. An alternative inside
  `turbomace.pimd`: at P = 1, with the new `FixCom`, Frenkel and Ladd's original route adds Einstein springs to the
  full potential, `U(lambda) = V + lambda sum k/2 |r_i - r_i0|^2`. That route never scales the model, so the springs
  could be a centroid bias with one `lambda` per walker. It needs the fixed-centre-of-mass correction and a
  perturbative end point at large `lambda`. Choose one before part 3 (the `crystal_free_energy` workflow and
  benzene polymorphs).
- **#536, optional transmission coefficients.** The heavy isotope's dividing-surface ensemble is the light one's
  barrier-node paths with the internal modes scaled by `sqrt(m0/m1)`, weighted by `exp(-beta dV)`. Shooting from
  those configurations with heavy masses would give `kappa_m1` without a second sampling run. This is not implemented.

## Parked, with reasons

- **#528 item 3 (spring-only exchange moves):** the measured acceptance was 0.10, 0.03 and 0.00 at P = 8, 16 and 32,
  so the moves are not worth adding.
- **#140 (polar models in PIMD):** needs `graph_longrange` and mace-torch 0.3.17 for polar test models.
- **#529, #135, #533:** large, or need inputs from the issue authors. **#532, #534, #539:** research-scale.

## Issue comments not yet posted

Progress comments were posted for the earlier items (#373, #525, #527 fixed atoms, #524, #528, #530, #531, #536
unbound, #65). The later work has no issue comment yet: #535 part 1, #526, #143, #536 (bound reactants, `cv=` and the
example) and #527 `FixCom`. The CHANGELOG entries hold the details for those comments.

## Environment notes for this workstation

The WSL GPU driver hung in `dxgkio_enum_adapters3`: anything that loads `libcuda` (`nvidia-smi`, `torch.cuda`
probes, conda's CUDA virtual package) blocked unkillably. The CPU environment `.conda/dev` was built with
`CONDA_OVERRIDE_CUDA=""`, and examples were run with `--device cpu` so that they never probe CUDA.
