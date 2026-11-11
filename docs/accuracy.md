# Accuracy and validation

TurboMACE computes the same model as mace-torch. This page says how close the results are, what is checked,
what the settings that trade accuracy for speed do, and which inputs are rejected with an error rather than
answered with a number.

## How close to mace-torch

mace-torch in float64 is the reference. The test suite compares TurboMACE with it on every backend, precision
and radial mode, on trained foundation models (MACE-MP-0 medium, MACE-OMAT-0 medium, MACE-OFF23 small and
medium) and on synthetic models covering every supported architecture (see {doc}`guide/export`). Energies,
forces, stresses and per-atom energies are compared on periodic cells, triclinic cells shorter than the cutoff,
and molecules.

Largest errors measured on the trained models (absolute; E per atom):

| Setting | Energy (eV/atom) | Forces (eV/Å) | Stress (eV/Å³) | Source of the difference |
| --- | --- | --- | --- | --- |
| fp64, `radial="exact"` (CPU, CUDA) | ~1e-15 | ~1e-14 | ~1e-15 | summation order only |
| fp64, `radial="spline"` (default) | 1e-10 | 3e-7 | 2e-9 | spline interpolation of the radial functions (`spline_tol=1e-7`) |
| fp32 (CPU, CUDA, Metal) | 1e-7 | 3e-6 | 1e-8 | float32 rounding through the network |
| fp32 with `model.engine.tf32 = True` (CUDA) | 5e-4 | 3e-3 | 4e-5 | TF32 tensor cores round matrix inputs to 10 bits |

The tests pass with these tolerances (the measured errors above sit well inside them):

| Precision | Energy (eV/atom) | Forces (eV/Å) | Stress (eV/Å³) | Per-atom energy (eV) |
| --- | --- | --- | --- | --- |
| fp64 (default splines) | 5e-10 | 1e-6 | 1e-8 | 5e-9 |
| fp32 | 5e-7 | 1e-5 | 5e-8 | 1e-5 |
| fp32 + TF32 | 2e-3 | 1e-2 | 2e-4 | 1e-2 |

Polar models (MACE-POLAR, {doc}`guide/polar`) are compared the same way on MACE-POLAR-1-S (NaCl, a charged
doublet cation, water in a field) and on synthetic `PolarMACE` models covering charges and dipoles, scalar and
vector field features, one and two field steps and both self-interaction flags, on a crystal (k-space), an open
molecule (real space), a slab with the dipole correction and a cell too small for any k-vector, each with its
own charge, spin and field. With `radial="exact"` the CPU and CUDA engines agree with mace-torch to about
1e-12 eV/atom, 2e-10 eV/Å and 3e-12 eV/Å³ in fp64 (rounding level; synthetic models reach 1000 eV per structure)
and to about 1e-7 eV/atom and 2e-6 eV/Å on MACE-POLAR-1-S in fp32; forces and stress also match central finite
differences of the energy. Per-atom energies of polar models include the electrostatic terms, so they sum to the
total energy but differ from mace-torch's `node_energy`, which leaves those terms out. The atomic charges, atomic
dipoles and total dipoles match mace-torch's `charges`, `density_coefficients` and `dipole` to about 1e-13 of
their magnitudes in fp64 and 1.2e-5 in fp32 on the synthetic models (CPU and CUDA), and on MACE-POLAR-1-S to
1e-15 e and 1e-14 e Å in fp64, 4e-7 e and 1e-6 e Å in fp32.

In practice: fp64 with splines is indistinguishable from mace-torch for any simulation; fp32 is well within
the model's own error and is the usual choice for MD and relaxations on GPUs; TF32 is opt-in and suited to
screening.

## The settings that affect accuracy

| Setting | Default | Effect |
| --- | --- | --- |
| `precision` | `"fp64"` | `"fp32"` runs the network in float32. Positions, forces and energies are still assembled in float64 (except resident Metal tensors, which are float32). |
| `radial` | `"spline"` | Splined radial functions. `"exact"` evaluates the radial network directly: slower, matches mace-torch to rounding (CPU and CUDA). |
| `spline_tol` | `1e-7` | Target error of the radial tables, relative to each column's maximum. Smaller means larger tables. Force errors scale roughly with it (`1e-10` gives about 1e-10 eV/Å). |
| `model.engine.tf32` | `False` | CUDA fp32 only: TF32 tensor cores for dense layers. |

If the tables cannot meet `spline_tol` (for example because of float32 rounding), they are still used and a
`TurboMACEWarning` says so. See {doc}`reference/configuration`.

## Other paths give the same numbers

- **CUDA and CPU** agree to about 1e-11 relative in fp64.
- **Batches, tiles, several GPUs.** Batching structures together, receiver tiling of large systems,
  {doc}`guide/multi-gpu` and {doc}`guide/large-systems` change only the summation order: about 1e-15
  relative in fp64 and 1e-6 in fp32.
- **Very large cells.** Positions, the neighbour search and the edge vectors are float64 on CUDA in both precisions,
  so fp32 does not lose accuracy far from the origin: a rattled 135-atom SrTiO3 cell replicated up to 25.0M atoms
  (a 668 Å cube) reproduces the small cell's forces within 4.0e-6 eV/Å and per-atom energies within 3.7e-6 eV at
  every size from 1.1M atoms, the atoms farthest from the origin no worse than the nearest (fp64: 1.9e-12 eV/Å at
  10.7M atoms).
- **LAMMPS** (`pair_style turbomace`) matches the Python API to the same level on 1, 2 and 4 MPI ranks.
- **Intel Gaudi2** (`device="hpu"`, float32, {doc}`guide/gaudi`) against the fp64 CPU engine: MACE-MP-0 medium
  3-5e-8 eV/atom and at most 1.3e-6 eV/Å; MACE-MH-1, MACE-OFF23 small and MACE-OMOL-0 extra large at most
  6e-7 eV/atom and 4e-6 eV/Å. An NVE run follows the CPU trajectory to 5e-8 Å over 200 steps (MP-0) and 1e-5 Å
  over 40 steps (MH-1). Results are bitwise repeatable within a process; about one process in four differs at
  float32 rounding level when its device recipes are compiled cold (#164).
- **Determinism.** Repeating a call gives identical bits on the CPU and on CUDA, including tiled runs.
- **Invariances.** Translation, rotation, permutation and splitting a batch agree to 1e-11; wrapped and
  unwrapped coordinates give the same result.
- **Derivatives.** Forces and stresses are checked against finite differences of the energy, and MD runs
  conserve energy in NVE.
- **Tensor-core linears in fp32 (CUDA, `TM_LIN_TC`).** On graphs above 1280 atoms the linear layers use
  3xTF32 tensor-core products (not the opt-in `tf32` above). In dynamics they cannot be told apart from the
  cuBLAS fp32 path (#122; MACE-OMAT-0 medium, A100, job 61440783, forced on small systems with `TM_LIN_TC=1`
  against `TM_LIN_TC=0`, fp64 as the reference):

  | Check | cuBLAS fp32 | Tensor cores | fp64 |
  | --- | --- | --- | --- |
  | O2 dimer pulled 0.9-3.0 Å in 0.002 Å steps: largest deviation from fp64 | 3.3e-6 eV | 6.0e-6 eV | — |
  | same scan: point-to-point jitter of that deviation (std) | 5.7e-7 eV | 5.6e-7 eV | — |
  | One O of SrTiO3 (135 atoms) moved ±0.3 Å: largest deviation from fp64 | 1.0e-4 eV | 1.8e-4 eV | — |
  | same scan: jitter (std) | 1.5e-5 eV | 9.0e-6 eV | — |
  | NVE 30 ps, SrTiO3 135 atoms, 300 K, 1 fs, three replicas: drift (meV/atom/ps) | ≤1e-5 | ≤2e-5 | ≤1e-5 |
  | same runs: fluctuation of the conserved energy (std, meV/atom) | 0.0021-0.0025 | 0.0021-0.0025 | 0.0019-0.0027 |
  | Relaxation of SrTiO3 (320 atoms, rattled 0.05 Å, five seeds) to fmax 1e-3 eV/Å: FIRE steps | 338/248/241/317/469 | same | same |
  | same, L-BFGS steps | 131/101/114/128/119 | 130/102/115/128/118 | 133/103/124/131/118 |

  The tensor-core runs used the default kernel choice and `TM_LIN_TC2=1`, which gave the same bits; `k_lin_tc` does
  the same arithmetic as `k_lin_tc2` bit for bit (`test_lin_tc2_bit_identical`). The scans' jitter is the float32
  rounding of the total energy, which is the same size on both paths.

## Known limits

- **Chebyshev radial basis.** mace-torch does not differentiate its Chebyshev basis, so its forces miss the
  radial term. TurboMACE's forces are the true derivative and therefore differ from mace-torch's for such
  models.
- **Splines are not twice continuously differentiable.** Energies and forces are smooth to the table
  tolerance, but second derivatives (phonons by finite differences, Hessians) should be checked against
  `radial="exact"` or a displacement sweep.
- **Models that are discontinuous at the cutoff.** Some architectures (non-linear and attention blocks) can
  already jump at the cutoff in mace-torch; TurboMACE reproduces the model, jumps included.
- **Coordinates far from the origin.** Translating a structure by 1e9 Å moves forces by about 1e-7 eV/Å.
  Keep coordinates wrapped in long runs.
- **Coverage.** Multihead models, charge/spin embeddings, the NonLinear block and attention models are
  validated on synthetic models; trained checkpoints of these kinds have not all been run. Metal is validated
  on synthetic models in fp32. Gaudi2 is validated on every synthetic variant except attention, and on the four
  trained checkpoints above.

## Inputs that raise an error

TurboMACE refuses inputs it cannot evaluate meaningfully instead of returning a wrong number. These are the
errors you can meet:

| Condition | Error |
| --- | --- |
| Invalid `device`, `radial` or `precision`; `device="mps"` (use `"metal"`); fp64 or `radial="exact"` on Metal | `ValueError` |
| An element the model was not trained on, in a structure or in `elements=` | `ValueError` |
| Coincident atoms (also with a periodic image), non-finite positions or cell, a singular periodic cell | `RuntimeError` |
| A charge/spin feature the model needs that is missing from `atoms.info` and has no default; non-finite or out-of-range feature values | `ValueError` |
| `radial=` or `spline_tol=` given to an adapter with an already loaded model that uses different values | `ValueError` |
| Second derivatives (`create_graph=True`, Hessians) through the torch op | `RuntimeError` |
| Tensors with the wrong dtype (`compute_torch`) | `TypeError` |
| Tensors on the wrong device, or with the wrong shape or system count | `ValueError` |
| Spline tables over the memory budget on Metal | `RuntimeError` |
| Invalid `relax`/`md` settings (non-positive `fmax` or `timestep`, negative `steps`, an ensemble given as a string, ...) | `ValueError`, before the run starts |
| A `.tmace` file written by a newer TurboMACE | `ValueError` |
| A polar model without `cells` and `pbc`, non-finite charge, spin or field; an open system under `pbc_handling="mixed_periodic"` (molecule in box); a polar model on Metal | `ValueError` |
| A polar model with CUDA tiling, checkpointing or a domain halo; in `pair_style turbomace` | `ValueError` / LAMMPS error |

After a geometry error the model stays usable. A CUDA out-of-memory error is raised as
`torch.cuda.OutOfMemoryError` and also leaves the model usable; `compute`, `relax` and `md` catch it
themselves and retry with smaller batches.

The default CUDA tensor interface (`compute_torch`) is asynchronous and trusts the geometry it is given;
pass `check_geometry=True` for the checks above (see {doc}`guide/compute`). `compute`, `compute_graph`,
the CPU and Metal always check.

## Check your own model

{doc}`guide/export` shows a ten-line comparison of a `.tmace` file with mace-torch on your own structures.
For simulations that depend on fine energy differences, compare a few structures with `radial="exact"` and
fp64 against the setting you plan to use.
