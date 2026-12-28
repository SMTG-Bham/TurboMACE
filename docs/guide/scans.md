# Static scans and elastic constants

Use one loaded model for a series of independent structures. The scans retain the
input geometry, evaluate the physical model and apply any ASE constraint
corrections to the requested properties. They perform no internal relaxation.

## Volume and pressure

```python
import turbomace as tm
from ase.build import bulk
from ase.units import GPa
from turbomace.scans import equation_of_state, elastic_tensor, evaluate_frames

model = tm.load("model.tmace")
cu = bulk("Cu", "fcc", a=3.62, cubic=True)
fit = equation_of_state(model, cu, npoints=11, eps=0.04)
print(fit.v0, fit.e0, fit.bulk_modulus / GPa, fit.bulk_derivative)
print(fit.volumes, fit.energies, fit.pressure(fit.volumes) / GPa)
```

The independent variable is volume per input cell. Here the 11 volumes range from
96% to 104% of the input volume, with fixed fractional positions. The default
`eos="sj"` fits a cubic in inverse length. Third-order `eos="birchmurnaghan"`
fits a cubic in inverse length squared. Both use a scaled, linear least-squares
fit and select a stationary point of positive curvature within the scan.
Expand or recenter the volume range if the scan misses the minimum.

For a relaxed-ion curve, first [relax](relax.md) the internal positions at each
volume. Pass the volumes and corresponding energies to `fit_eos`. For dispersion
with a particle mesh, [keep the grid fixed](dispersion.md) over the scan.

## Stress response

```python
C = elastic_tensor(model, cu, h=0.001)
print(C[0, 0, 0, 0] / GPa)
```

The default central differences use 18 deformations and match the index order
of `ase.stress.get_elasticity_tensor`. The first two indices identify the
deformation of a row cell and the last two identify the stress component.
With `symmetric=True`, six central differences suffice. Each off-diagonal
probe puts half the engineering shear in each of the transposed entries.
The symmetric probe excludes a rotation, which can change the response of
a prestressed structure. Check convergence with strain amplitude and model
precision. Neither option imposes crystal symmetry.

## Re-evaluate a trajectory

```python
from ase.io import iread

result = evaluate_frames(model, iread("run.traj", index=":"), forces=True, max_atoms=4096)
print(result.energies, result.calls)
```

`evaluate_frames` takes independent structures in any order, including mixed
sizes. By default it requests just energy. `forces=True` returns a tuple of
force arrays. `stress=True` returns one 3 by 3 matrix per structure. The
optional `batch_size` and `max_atoms` limit the amount of work in one call.
The returned arrays cover all frames. An oversized structure runs alone.
An iterator can reuse an Atoms object between frames.

Existing calculators do not contribute to these results. ASE constraint
callbacks must be able to run using only the requested properties. For raw
model predictions use `apply_constraint=False`. With ASE's own drivers,
[request energy only](interfaces.md#scan-energies-without-derivatives)
when the workload permits.

See the [scan API](../reference/modules/scans.rst).
