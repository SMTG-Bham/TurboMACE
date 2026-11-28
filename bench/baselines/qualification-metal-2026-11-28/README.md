# Qualification set on Metal (M1 Max, 28 November 2026, #486)

Apple M1 Max (32 GB), macOS 27.2, PyTorch 2.14.1, mace-torch 0.3.16, branch `metal-qualification-486`
(main `cca6bda2` + the Apple clang build fix of #622). Tables are the `results.md` / `results.json` that
`tests/qualification/conftest.py` writes.

- `synthetic-results.*`: `pytest tests/qualification` without a checkpoint: 148 passed, 46 skipped, 1 failed. The failure,
  `test_torchsim_skin.py::test_autobatched_changing_cells_match_fresh_graphs[npt-cpu]`, is the installed torch-sim's
  missing `Integrator.npt_isotropic_crescale` (environment version), not a numerical result. Metal rows: fp32 against
  mace-torch for every architecture variant, bitwise determinism, and translation / rotation / permutation /
  batch-split / large-offset invariances.
- `<checkpoint>-results.*`: `TM_QUAL_CHECKPOINT=<file> pytest tests/qualification/test_q1_parity.py -k foundation`
  (8 passed, 4 CUDA skipped each):

  | file | checkpoint | SHA-256 prefix |
  |---|---|---|
  | `mp0-small` | MACE-MP-0 small, `2023-12-10-mace-128-L0_energy_epoch-249.model` | `2ddb079cee0e131e` |
  | `mp0-medium` | MACE-MP-0 medium, `2023-12-03-mace-128-L1_epoch-199.model` | `01bfe22100139f42` |
  | `mpa0-medium` | MACE-MPA-0 medium, `mace-mpa-0-medium.model` | `75428afe3a1d7d80` |
  | `omat0-medium` | MACE-OMAT-0 medium, `mace-omat-0-medium.model` | `d4b14be9afa294ee` |

Metal fp32 against mace-torch fp64 on a rattled 64-atom cell: at most 2.7e-7 eV/atom, 1.3e-6 eV/Å and 2.3e-8 eV/Å³
(fp32 contract 2e-5, 2e-4, 2e-5; margins 240x and more). Dimer and crowded cutoff scans: at most 1.6e-6 eV/atom and
1.3e-5 eV/Å. That is the fp32 floor; the CPU engine in fp32 gives 1.9e-6 and 5.4e-6 on MP-0 small's dimer. The scan's
Metal bounds were 5e-7 / 1e-5, set on Linux where the case skipped; they are now 5e-6 / 5e-5.

Not covered here: MH-1, OMOL / NonLinear and OFF23 checkpoints (not cached on this Mac) and CUDA (no GPU host).
