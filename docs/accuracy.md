# Accuracy and validation

Use the original mace-torch checkpoint in float64 as the reference. Compare the same structures, head, charge, spin, dispersion and boundary conditions. For a worked comparison on
your own structures, see [Export a model](guide/export.md).

## How close to mace-torch

The table gives the absolute limits of the trained short-range model parity test. Energy differences are divided by atom count, and the other columns use the largest difference over components or atoms. Other tests use different limits. [Trained-model parity test](https://github.com/SMTG-Bham/TurboMACE/blob/452e07e1/tests/parity/test_parity_mace_torch.py)

| Network precision | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) | Atomic energy (eV) |
| --- | ---: | ---: | ---: | ---: |
| fp64, default splines | 5 × 10⁻¹⁰ | 1 × 10⁻⁶ | 1 × 10⁻⁸ | 5 × 10⁻⁹ |
| fp32 | 5 × 10⁻⁷ | 1 × 10⁻⁵ | 5 × 10⁻⁸ | 1 × 10⁻⁵ |

Synthetic exact-radial CPU qualification uses absolute limits of 10⁻¹⁰ eV/atom, 10⁻⁹ eV/Å and 10⁻¹⁰ eV/Å³. The shared fp32 contract for other test families uses 2 × 10⁻⁵, 2 × 10⁻⁴ and 2 × 10⁻⁵ respectively, with each limit scaled by the larger of one or the corresponding reference magnitude. The CUDA TF32 smoke test compares against fp32 with a relative error threshold of 10⁻². These are test limits, and actual errors depend on the checkpoint and structure. [Qualification tests](https://github.com/SMTG-Bham/TurboMACE/blob/452e07e1/tests/qualification/test_q1_parity.py) · [Shared tolerances](https://github.com/SMTG-Bham/TurboMACE/blob/452e07e1/tests/support/tolerances.py) · [CUDA tests](https://github.com/SMTG-Bham/TurboMACE/blob/452e07e1/tests/backends/cuda/test_cuda.py)

- **Reference calculation.** Use `precision="fp64", radial="exact"` on CPU or CUDA to evaluate the radial network directly. Short-range models typically agree with mace-torch to floating-point rounding.
- **Default calculation.** `radial="spline"` approximates the radial network. The default `spline_tol=1e-7` targets interpolation error relative to each column's maximum. A warning reports the achieved error if a table misses its target.
- **Lower precision.** `precision="fp32"` changes network arithmetic and spline storage. Host geometry and outputs use float64. Resident Metal tensors use float32. On CUDA, `model.engine.tf32 = True` also lowers the precision of dense matrix products.

## Check your own model

Run the foundation-model scan from the checkout with a trusted short-range checkpoint.
It compares dimer and crowded-environment energies, forces and directed edge counts
around the cutoff. Set `TM_QUAL_HEAD` to select a named head.

```bash
TM_QUAL_CHECKPOINT=/path/to/model.model TM_QUAL_DIR=scan-results \
  python -m pytest tests/qualification/test_q1_parity.py -k foundation_model_bond_scan
```

The suite also checks finite-difference forces and stress, periodic images, model heads
and batch composition. [Qualification tests](https://github.com/SMTG-Bham/TurboMACE/tree/main/tests/qualification)

## Known limits

- **Hessians and phonons.** Check a displacement sweep with fp64 exact radial evaluation before interpreting a soft mode. Splines have piecewise curvature, and small displacements amplify force errors. See [Vibrations, phonons and thermochemistry](guide/vibrations.md).
- **Cutoff and basis.** Some attention or nonlinear models already have a jump at the cutoff. The export preserves it. For the Chebyshev basis, TurboMACE differentiates the radial term that mace-torch omits from its forces.
- **Stress on open axes.** TurboMACE divides the strain derivative by the supplied cell volume. In a slab or a molecule in a box, mace-torch may extend the cell before dividing. Compare virials or use the same volume when checking stress.
- **Polar models.** Atomic energies include electrostatic terms and sum to the total. Open-boundary dipolar models inherit an orientation dependence from the finite charge displacement used in real space. For checkpoints trained with pair repulsion, select the export convention used during training. See [Run a MACE-POLAR model](guide/polar.md).
- **AMD GPUs.** The synthetic suite passed on the MI210. Of 60 trained-model cases, MACE-OFF23 small passed all 20. MP-0 and OMAT-0 medium each passed 13 of 20. See issue #202 for the investigation and the cases that also failed on CPU. Radeon coverage remains unqualified. [MI210 qualification investigation](https://github.com/SMTG-Bham/TurboMACE/issues/202)

For repeated calls, use numerical tolerances where reductions can change summation order. For example, the CUDA D3 three-body force is reproducible to rounding, with reported differences up to 3 × 10⁻¹⁷ eV/Å.

CUDA fp32 and fp64 results vary in the last bits between runs by default: the backward pass adds some gradients with atomic operations, whose order varies. Repeating a calculation, or an MD step, can then give forces that differ at the level of rounding, and long trajectories diverge from each other as any chaotic system does. Set `TM_DETERMINISTIC=1` before launching Python for runs that are identical bit for bit, at about 2 ms (fp32) or 3 ms (fp64) per call at 20,000 atoms. Model evaluations on CPU and on Metal are identical between runs by default.

CUDA fp32 does not use tensor cores by default. The compensated TF32 linears (`TM_LIN_TC=1`) are 6-8% faster per call from 4,096 atoms on an A100, but their sums truncate. There, on MACE-MP-0 Si the energy error against fp64 rises about 2x and the stress error 8x; on MACE-MPA-0 BaTiO3 the energy error rises about 30x and the stress error 2.5x.

From 200 atoms in fp32 (at every size in fp64), CUDA evaluates the first interaction layer through the radial MLP's hidden layer, which sums in a different order. On MACE-MP-0 and MACE-MPA-0 its largest fp32 errors against fp64 are within 1.2 times those with `TM_CONV_BASIS=0`, which turns the path off.

For trajectories and free energies, convergence also depends on the timestep, system
size, sampling and, for path integrals, the bead count. See [Molecular dynamics](guide/md.md),
[Path-integral molecular dynamics](guide/pimd.md) and the [qualification tests](https://github.com/SMTG-Bham/TurboMACE/tree/main/tests/qualification).
