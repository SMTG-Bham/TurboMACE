# Host-array calls on CUDA at 40-1080 atoms (#104)

`compute(atoms)` and the ASE calculator against the engine call alone, on main at `71bf9685` and on the #104 branch
(one Python-only commit on that main, so one build of the engine served both).

- **Hardware:** one A100-SXM4-80GB, 16 cores of an Ice Lake node (BlueBEAR job 61916805, 16 November 2026).
- **Model:** MACE-OMAT-0 medium, spline radial functions.
- **Structures** (`common.py`): rattled SrTiO3 supercells of 40, 135, 320 and 1080 atoms, Si 64; in the `open` files
  SrTiO3 clusters (`clu*`, no periodic axis), slabs (`slab*`, periodic in x and y), C60 in a box (`c60`), four
  40-atom clusters (`b4clu40`) and eight C60 (`b8c60`) in one call. The 90-atom case that leads each periodic file
  is a warm-up and is not quoted.
- **Procedure** (`meas.py`): the variants of one process are interleaved over 7 rounds of 60 calls after 15
  warm-up calls each; the value is the median of the rounds. Main and the branch ran in separate processes in the
  order main, branch, main, branch (`main-run1`, `branch-run1`, `main-run2`, `branch-run2`).
- **Variants:** `compute` is `tm.compute(atoms)`; `ase` is `calc.reset(); calc.calculate(atoms)` on an unchanged
  structure; `ase_moved` the same after a 1e-3 A rattle (the skin list is reused); `ase_getf` is a move followed
  by `atoms.get_potential_energy()` and `atoms.get_forces()`, the step of an ASE optimiser or MD; `engine` is
  `compute_torch` on a prepared graph, timed with CUDA events.

Milliseconds per call, the mean of the two runs of each side:

| Case | Precision | Engine | `compute` main | `compute` branch | ASE main | ASE branch | `ase_getf` main | `ase_getf` branch |
|---|---|---|---|---|---|---|---|---|
| SrTiO3 40 | fp32 | 0.43 | 1.28 | 1.22 | 0.79 | 0.66 | 1.13 | 0.97 |
| Si 64 | fp32 | 0.39 | 1.19 | 1.11 | 0.74 | 0.61 | 1.11 | 0.92 |
| SrTiO3 135 | fp32 | 0.68 | 1.60 | 1.49 | 1.06 | 0.93 | 1.45 | 1.28 |
| SrTiO3 320 | fp32 | 1.07 | 2.02 | 1.91 | 1.47 | 1.33 | 1.87 | 1.69 |
| SrTiO3 1080 | fp32 | 2.73 | 3.75 | 3.64 | 3.19 | 3.06 | 3.67 | 3.49 |
| SrTiO3 135 | fp64 | 0.96 | 1.89 | 1.78 | 1.35 | 1.22 | 1.72 | 1.56 |
| SrTiO3 1080 | fp64 | 4.73 | 5.87 | 5.75 | 5.34 | 5.21 | 5.80 | 5.64 |

Structures with a non-periodic axis, fp32:

| Case | Atoms | `compute` main | `compute` branch | ASE main | ASE branch |
|---|---|---|---|---|---|
| C60 | 60 | 1.16 | 1.08 | 0.67 | 0.56 |
| cluster | 90 | 1.20 | 1.09 | 0.76 | 0.63 |
| slab | 90 | 1.24 | 1.14 | 0.81 | 0.70 |
| cluster | 135 | 1.92 | 1.26 | 0.86 | 0.74 |
| four 40-atom clusters | 160 | 1.91 | 1.23 | | |
| cluster | 200 | 2.03 | 1.47 | 0.97 | 0.86 |
| cluster | 320 | 2.33 | 1.88 | 1.21 | 1.10 |
| slab | 320 | 2.54 | 2.12 | 1.35 | 1.23 |
| eight C60 | 480 | 2.66 | 2.23 | | |
| cluster | 1080 | 3.82 | 3.42 | 2.72 | 2.60 |

The two runs of a side differ by at most 1.2% in `compute` and `ase`; `ase_getf` at 40 and 64 atoms differs by up
to 5.6%.
