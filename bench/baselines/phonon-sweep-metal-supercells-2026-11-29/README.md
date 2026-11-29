# Metal phonon sweeps on larger supercells and four checkpoints (M1 Max, 29 November 2026, #487)

Apple M1 Max (32 GB, 10 cores), macOS 27.2, ASE 3.29.0. Branch `metal-phonon-supercells-487` (main `c93e334b` plus
`0f544f09`, which adds the footprint field and `bench.phonon_frontends`). The CPU fp64 exact-radial reference ran with
`OMP_NUM_THREADS=4`. Text and tables: `docs/guide/vibrations.md`, "Metal supercell and checkpoint sweep".

## Inputs

| export | checkpoint | source SHA-256 prefix | `.tmace` SHA-256 prefix |
|---|---|---|---|
| `mp0s.tmace` | MACE-MP-0 small, `2023-12-10-mace-128-L0_energy_epoch-249.model` | `2ddb079cee0e131e` | `7d02eee3b1f2d402` |
| `mp0m.tmace` | MACE-MP-0 medium, `2023-12-03-mace-128-L1_epoch-199.model` | `01bfe22100139f42` | `da2a718a5b5325a7` |
| `mpa0m.tmace` | MACE-MPA-0 medium, `mace-mpa-0-medium.model` | `75428afe3a1d7d80` | `786188bd874031ee` |
| `omat0m.tmace` | MACE-OMAT-0 medium, `mace-omat-0-medium.model` | `d4b14be9afa294ee` | `3a099c99b58620e5` |
| `off23s.tmace` | MACE-OFF23 small, `MACE-OFF23_small.model` | `165cce4cfec5a34b` | `4324e5ee1631e99d` |

`structures/<material>-<model>-conv.xyz` are 8-atom cubic cells (diamond Si, rocksalt MgO). Each lattice constant
solves zero pressure for its model in fp64 exact radial on the CPU (Brent's method, `xtol` 1e-14 Å). After writing and
reading, the largest atomic force is 6.6e-8 eV/Å and the largest stress component 1.3e-9 eV/Å³. `Si.xyz` for the
16-atom control is the 2-atom primitive cell of the CPU and Metal sweeps of #627 (SHA-256 `25f3188b…`).
`structures/CO2-off23s.xyz` is the 12-atom Pa-3 CO₂ cell of the CPU sweep in the guide (written with the guide's
lattice constant and oxygen coordinate; residual force 4.4e-7 eV/Å, stress 3.3e-9 eV/Å³ with OFF23 fp64 exact).

## Files

- `<material>-<model>-<cell><N>-<radial>.json`: `bench.phonon_sweep --device metal --precision fp32 --radial
  <radial> --supercell N N N --max-batch 4 --samples 1 --delta .02 .01 .005 .002 .001 .0002 .00005`. `conv` uses the
  cubic cell, `prim` the primitive cell. Wall times in these reports are single samples taken without the GPU timing
  lock; use the `timing-*` reports instead.
- `Si-mp0s-prim2-spline.json` is a control. It reproduces every error in
  `../phonon-sweep-metal-2026-11-28/Si-mp0s-metal-spline.json` exactly.
- `CO2-off23s-cell<N>-<radial>.json`: the same sweep on CO₂ with OFF23 small, N = 1, 2 (spline and exact) and 3
  (spline).
- `timing-1/`, `timing-2/`: `bench.phonon_frontends --device metal --precision fp32 --radial spline --delta .01 .002`
  with `--samples 3 --rounds 2` (session 1) and `--samples 4 --rounds 3` (session 2). Each configuration held the
  shared GPU timing lock. Other sessions' correctness tests could still use the GPU.
- `timing-co2/`: CO₂ with OFF23 small, one session with `--samples 4 --rounds 3`, batches 4 and 16.
- `onsite-check.txt`: largest Metal fp32 error inside and outside the on-site blocks, with and without the acoustic
  sum rule, for 64 and 512 Si atoms at 0.00005 Å.

## Not covered

- CUDA rows for these supercells and CUDA timing: there is no CUDA host here.
