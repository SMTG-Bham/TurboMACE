# Accuracy and validation

Use the original mace-torch checkpoint in float64 as the reference. Compare the same
structures, head, charge, spin and boundary conditions. For a worked comparison on
your own structures, see [Export a model](guide/export.md).

## How close to mace-torch

These are the standard absolute regression targets for short-range models. Individual
qualification cases have their own limits. Energy is the total divided by atom count.
The other columns give the largest absolute difference over components or atoms.

| Network precision | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) | Atomic energy (eV) |
| --- | ---: | ---: | ---: | ---: |
| fp64, default splines | 5 × 10⁻¹⁰ | 1 × 10⁻⁶ | 1 × 10⁻⁸ | 5 × 10⁻⁹ |
| fp32 | 5 × 10⁻⁷ | 1 × 10⁻⁵ | 5 × 10⁻⁸ | 1 × 10⁻⁵ |
| fp32 with CUDA TF32 enabled | 2 × 10⁻³ | 1 × 10⁻² | 2 × 10⁻⁴ | 1 × 10⁻² |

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
- **AMD GPUs.** The synthetic suite passed on the MI210. Of 60 trained-model cases, MACE-OFF23 small passed all 20. MP-0 and OMAT medium each exceeded the limits in seven spline or fp32 cases and passed fp64 exact. Radeon coverage remains unqualified. [MI210 trained-model results](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/archive/reports/hip-foundation-2026-11.md)

For trajectories and free energies, convergence also depends on the timestep, system
size, sampling and, for path integrals, the bead count. See [Molecular dynamics](guide/md.md),
[Path-integral molecular dynamics](guide/pimd.md) and the [archived validation reports](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/main/bench/baselines).
