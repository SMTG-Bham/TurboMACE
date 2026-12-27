# Real-space dipoles in open molecules

[Issue #386](https://github.com/SMTG-Bham/TurboMACE/issues/386), CPU reference study, 27 December 2026.

## Reproduce

Use a source checkout with ASE, CPU PyTorch and trusted fp64 exports of
MACE-POLAR-1-S, M and L. The reference parity check used mace-torch 0.3.17
and graph_longrange 0.4.4. Each report records the SHA-256 of its input.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for size in S M L
do
    turbomace-export "MACE-POLAR-1-$size.model" -o "polar-$size.tmace"
    turbomace bench polar --open-limit --model "polar-$size.tmace" --output "$size.json"
done
```

Test SO₂, water (0.02 Å rattle, seed 4) and doublet ethanol with charge +1
(0.05 Å rattle, seed 2). Use the ASE geometries, no PBC and no applied
field. The four rotations after the identity are 157° about z, 157° about
(1, 1, 1), 63° about (1, −2, 0.5) and 241° about (0.3, 1, −0.7). Compare
each rotated energy with its unrotated value. Compare each force with the
unrotated prediction rotated through the same angle. Report the largest
absolute difference over all structures, angles, atoms and Cartesian
components. These are total energies in eV and force components in eV/Å.
The molecule giving the maximum can change between columns.

## What changes

Use the exported 0.1 Å displacement for features and 0.02 Å for energy.
Shrink both displacements together, rescaling the inverse step already in
the vector receiver coefficient. Separately take the analytic limit at the
energy, the features in every iteration, or both. Retain each learned
weight, self term, width, field, normalisation and the regularised kernel.

For an ordered pair with distinct sites, take `x = r_i − r_j`,
`r = |x|` and `g = C erf(r / (2 τ)) / (4 π (r + 10⁻⁶))`. The source
contributes `q_j g − p_j · ∇g` to the potential at i. The receiver gradient
is `q_j ∇g − Hessian(g) p_j`. Sum these terms over all other sites to
obtain `V_i` and `w_i`. The pair contribution at i is
`(q_i V_i + p_i · w_i) / 2`. For field features use the appropriate width
and apply the exported scalar and vector factors to `V_i` and `w_i` in the
model frame. Differentiate the whole prediction through all passes,
including the response of the learned charges and dipoles.

## Rotation residuals

| Displacements | M energy | M force | L energy | L force |
| --- | ---: | ---: | ---: | ---: |
| Released | 4.263e-3 | 1.199e-2 | 3.161e-3 | 9.300e-3 |
| Half both | 2.126e-3 | 5.990e-3 | 1.580e-3 | 4.640e-3 |
| Quarter both | 1.062e-3 | 2.993e-3 | 7.901e-4 | 2.317e-3 |
| Eighth both | 5.306e-4 | 1.496e-3 | 3.951e-4 | 1.158e-3 |
| Analytic energy only | 3.042e-3 | 1.070e-2 | 1.937e-3 | 1.009e-2 |
| Analytic features only | 1.299e-3 | 1.539e-3 | 1.224e-3 | 1.433e-3 |
| Analytic both | 2.733e-8 | 8.017e-8 | 3.099e-8 | 6.936e-8 |

The largest released errors occurred on the ethanol ion. On SO₂ alone
the M and L energy residuals were 2.161 and 1.079 meV. The S charge-only
control gave 2.808e-8 eV and 9.435e-8 eV/Å with either formulation.
The released reference agreed with CPU fp64 exact radial evaluation
within 3.7e-12 eV and 1.9e-12 eV/Å on all 45 model/geometry pairs.

The residual halves with the displacements in these M and L cases. Taking
only the energy limit can even increase the force residual on L. Both
terms matter. The remaining residual includes the rest of the model and
its exported coefficients.

Changing both terms also shifts predictions at **fixed orientation** by
up to 2.335 meV and 5.908 meV/Å for M and 1.755 meV and 6.028 meV/Å for L.
The experiment diagnoses symmetry and makes no comparison with ab initio
data. Keep the released formulation for parity while the
[upstream convention](https://github.com/ACEsuit/mace/issues/1719) remains
open. This study covers neither periodic electrostatics nor the slab
correction.
