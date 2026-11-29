# Trained-checkpoint cutoff scans and a 64-atom cell on an A100 (#488, #486)

Qualification reports (`TM_QUAL_DIR` JSON) of `tests/qualification/test_q1_parity.py` for three trained
checkpoints:

- `test_foundation_model_bond_scan`: dimer and crowded four-atom scans across the cutoff, 67 separations each.
  It has CPU and CUDA rows, exact and spline in fp64, against mace-torch in fp64, and checks the directed-edge
  count from each backend's own neighbour search at every separation.
- `test_spline_on_a_foundation_model`: CPU fp64 spline on a rattled 64-atom diamond cell.
- `cuda-*.json`: `test_cuda_on_a_foundation_model` on the same cell. It compares CUDA fp64 spline with mace-torch
  and with the CPU engine on the same double table, and CUDA fp32 with mace-torch (#486).

| File | Checkpoint | SHA-256 prefix |
| --- | --- | --- |
| `MACE-OFF23_small.json` | MACE-OFF23 small | `73fe8a8eeb30` |
| `20231210mace128L0_energy_epoch249model.json` | MACE-MP-0 small (`2023-12-10-mace-128-L0_energy_epoch-249.model`) | `2ddb079cee0e` |
| `20231203mace128L1_epoch199model.json` | MACE-MP-0 medium (`2023-12-03-mace-128-L1_epoch-199.model`) | `01bfe2210013` |
| `mpa0m.json` | MACE-MPA-0 medium (`mace-mpa-0-medium.model`); scans, CPU cell and CUDA cell in one file | `75428afe3a1d` |
| `omat0m.json` | MACE-OMAT-0 medium (`mace-omat-0-medium.model`); scans, CPU cell and CUDA cell in one file | `d4b14be9afa2` |
| `mh1-<head>.json` | MACE-MH-1 (`mace-mh-1.model`), one run per head with `TM_QUAL_HEAD`; scans, CPU cell and CUDA cell in one file | `a522eb7f59c7` |

All checks passed: 9 per checkpoint with the two Metal rows skipped, plus the CUDA cell test. The largest differences are tabulated in
`docs/accuracy.md` under the cutoff-scan section.

**Run:** ASU Phoenix, one A100-PCIE-40GB (job 22807971), `ls_dev` at `18d8bd9f`, torch 2.8.0+cu126,
mace-torch 0.3.16, CUDA 12.6 build for sm_80, 28 November 2026. The `-m cuda` suite was running on the same GPU
at the time; these are accuracy checks, so timing does not enter.

```sh
TM_QUAL_CHECKPOINT=~/.cache/mace/<file> TM_QUAL_DIR=<dir> python -m pytest -m slow \
    tests/qualification/test_q1_parity.py -k "bond_scan or spline_on_a_foundation"
```
