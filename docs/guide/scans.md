# Static scans and elastic constants

Use one loaded model for a series of independent structures. The scans retain the
input geometry, evaluate the physical model and apply any ASE constraint
corrections to the requested properties. By default all probes are static.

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
volumes = fit.volume_at_pressure([0., 1., 2.])  # GPa
print(volumes, fit.modulus(volumes) / GPa)
```

The independent variable is volume per input cell. Here the 11 volumes range from
96% to 104% of the input volume, with fixed fractional positions. The default
`eos="sj"` fits a cubic in inverse length. Third-order `eos="birchmurnaghan"`
fits a cubic in inverse length squared. Both use a scaled, linear least-squares
fit and select a stationary point of positive curvature within the scan.
Expand or recenter the volume range if the scan misses the minimum.

Positive external pressure compresses the cell. At each pressure the
solver looks for stable volumes inside the sampled interval and chooses
the one with the lowest enthalpy, E + PV. Only E is fitted. Both the
pressure and the volume-dependent bulk modulus follow from derivatives
of the same fit. Neither sweep needs more model evaluations.

For a periodic repeat such as `cu * (3, 3, 3)`, both the volume and elastic
scans can verify the repeat once, then deform just the basis. Each position,
element and cell vector must reconstruct exactly. This shortcut applies to
unconstrained, fully periodic cells and supported local MP and MPA programs
on the FP64 CPU path without dispersion, extra features or a head selection.
The energy and volume include all copies. The stress is already per unit
volume. Use `reduce_repeats=False` to check numerical roundoff against the
full cell. Defects and unrecognised layouts take the full path automatically.

For fixed-volume energies you already have, pass volumes and corresponding
energies to `fit_eos`. For dispersion with a particle mesh,
[keep the grid fixed](dispersion.md) over the scan.

### Relax internal coordinates

Use `IonicRelaxation` for a relaxed-ion volume curve or elastic tensor.
Each imposed cell starts with the reference fractional coordinates. The
[relaxation driver](relax.md) solves the internal coordinates in batches.
The volume fit uses the converged energies directly. `fit.relaxed` then
contains the equilibrated structures, in volume order, for a subsequent
[quasiharmonic calculation](thermochemistry.md#thermal-expansion-from-a-volume-series).

```python
from turbomace.scans import IonicRelaxation

ions = IonicRelaxation(fmax=1.e-5, steps=300)
fit = equation_of_state(model, cu, relax=ions, batch_size=6)
print(fit.v0, [a.get_volume() for a in fit.relaxed])
C = elastic_tensor(model, cu, relax=ions, h=0.001)
```

For the tensor, relax the reference structure at the desired cell first.
The driver evaluates stress at the end of each independent fixed-cell
relaxation. At internal stationarity a small motion of the free coordinates
does no work to first order. Tighten the force tolerance as you decrease
the strain. Compare several steps and check for changes of local minimum
or crystal phase. One failed or unconverged probe stops the calculation.

Relaxed scans use the full cell and all requested probes. A smaller basis
can suppress a distortion, and independently minimised structures can land
in distinct basins. `FixAtoms` and `FixCartesian` apply to the positions
after imposing each cell deformation.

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

For an unstrained periodic crystal try `elastic_tensor(model, cu, symmetry=True)`.
This separate switch looks for operations that relate the actual signed probes.
For example, an axis-aligned cubic cell may need just three evaluations,
one expansion, one compression and one shear. If an operation with Cartesian
matrix `Q` maps a strain `D` onto `Q @ D @ Q.T`, the second stress is
`Q @ stress @ Q.T`. This works with ordered and symmetric strains.

Symmetry detection uses `symprec=1e-8` Å by default. Keep it small as the
finite difference divides stress errors by `2*h`. Compare against
`symmetry=False` for a new system, especially one near a distortion.
Constraints, partial periodicity or a nonzero external field disable the
search. A custom potential must respect translations, reflections, rotations
and permutations of equivalent atoms. The search checks per-atom inputs. It
is disabled for a custom potential if the atoms carry vectors, such as
magnetic moments.
For very small models its cost can outweigh the saved probes.

## Surface energies and translations

```python
from ase.build import add_adsorbate, fcc100
from turbomace.scans import adsorption_grid, stacking_fault_grid, surface_energies

slab = fcc100("Al", size=(3, 3, 4), a=4.05, vacuum=8.)
al = bulk("Al", "fcc", a=4.05)
surface = surface_energies(model, slab, bulk=al)
print(surface.excess)  # eV per square Angstrom

primitive = slab.cell.array[:2] / 3
fault = stacking_fault_grid(model, slab, slab.get_tags() <= 2,
                            vectors=primitive, shape=(9, 9), faults=1)
print(fault.values.max())  # highest sampled excess per area, unrelaxed

add_adsorbate(slab, "Al", 2., "hollow")
sites = adsorption_grid(model, slab, -1, vectors=primitive, shape=(9, 9))
print(sites.shifts[sites.minimum], sites.values[sites.minimum])
```

For slab energy the default divisor is twice the area of the parallelogram
spanned by the in-plane cell rows. This gives the mean of two exposed faces.
Choose the same strain and reference state for bulk and slab. To compare
non-stoichiometric surfaces supply per-element `chemical_potentials` in eV
instead of a bulk structure.

The same repeat check as in a volume scan can reduce the cost per
structure for a slab built with `base.repeat((3, 2, 1))`. Only periodic
directions can be reduced. On a rigid grid the moving indices must repeat
with the basis. This works for translating every copy of a top layer.
Selecting one adsorbate from a repeated overlayer instead keeps the full
cell. The surface drivers allow `FixAtoms` on stationary atoms. They
retain the original area, displacements and total energies. Compare with
`reduce_repeats=False` for a full-cell check.

Both grids keep the cell fixed. Moving atoms are chosen by index or boolean
mask. A grid with shape (n, m) takes shifts i/n and j/m along the two
vectors, starting at zero and omitting the repeated endpoint. Choose the
vectors to span the desired primitive surface or slip period. An axis with
one point gives a line scan. A positional constraint that changes the imposed
displacement raises an error.

Set `symmetry=True` on either grid to evaluate representatives only.
For example, `adsorption_grid(model, slab, -1, shape=(9, 9), symmetry=True)`
can exploit both the shorter period of the clean surface and rotations
about the first moving atom. `grid.evaluations` counts sampled structures.
The returned energies and Cartesian shifts always have the full grid shape.

The search checks that every site maps onto an equivalent site with the
same model inputs. A relative translation may preserve the host or the
moving block. A rotation or reflection must preserve both, along with
the periodic lattice. A shifted sample must land on the requested grid.
The default site tolerance is `symprec=1e-8` Å. The search is conservative
and can miss an operation. It needs both in-plane directions periodic and
supports `FixAtoms` on the stationary block. A nonzero external field,
other constraints or, for a custom potential, vectors on the atoms select
the full grid. Check against `symmetry=False`
when using a custom potential or an approximate crystal symmetry.

- Fault values are relative to zero shift. The divisor uses the **full**
  cell area times the number of slip planes. The default assumes two for
  normal periodicity, one for an open surface. Use `faults=1` for a periodic
  slab separated from its images by vacuum.
- Adsorption values are relative to the first site unless you give
  `reference=clean_slab_energy + isolated_adsorbate_energy`. Negative
  values then indicate binding with respect to that reference.

### Relax the height at each site

For surface energies, `surface_energies(model, slab, bulk=al, relax=ions)`
relaxes all free coordinates in each slab and the bulk reference at
their respective fixed cells. The result's `relaxed` tuple contains the
final slabs in input order.

On a translation grid it matters which directions can move. A free
lateral relaxation can leave the sampled site or remove an imposed slip.
Pass `relax_normal=ions` to relax each unfixed atom independently along
the surface normal while keeping its in-plane coordinates fixed.

```python
from ase.constraints import FixAtoms

# The final atom of the slab above is the adsorbate.
fixed = slab.copy()
fixed.set_constraint(FixAtoms(indices=range(len(fixed) - 1)))
heights = adsorption_grid(model, fixed, -1, shape=(5, 5), vectors=primitive,
                          relax_normal=ions, batch_size=8)
print(heights.minimum, heights.relaxed_minimum.positions[-1])
print(heights.relaxation_steps)
```

Only `FixAtoms` on the stationary block is supported. To include slab
relaxation, fix just the bottom layers. With several atoms in a moving
group, each has its own height degree of freedom. The normal comes from
the two selected cell rows, including for a tilted surface. A relaxed
fault grid uses the relaxed zero-shift energy for its reference.

These calculations solve every site independently, with no reduction
by symmetry or repeats. `evaluations` counts sites. The driver retains
the step counts and one relaxed geometry at the minimum, with the normal
constraints attached. The other geometries are released between batches.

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

The default limits are 32 structures and 4,096 atoms. On a single CPU
thread, frames with at least 24 atoms use one structure per call by
default. To try a larger group, pass `batch_size` explicitly. Set
`max_atoms` too if you want an atom limit with that batch size.
Compare the elapsed time for the same requested properties. A smaller
call count can come with a larger working set.

To bound **output** memory as well, consume one batch at a time. This
example finds the maximum force over a trajectory without saving all the
force arrays.

```python
import numpy as np
from turbomace.scans import iter_frame_batches

peak = 0.0
for batch in iter_frame_batches(model, iread("run.traj", index=":"), forces=True):
    peak = max(peak, max(np.linalg.norm(f, axis=1).max() for f in batch.forces))
print(peak)
```

For consecutive frames with small displacements on a CPU or CUDA model,
try `skin=0.5` in Angstrom to keep a neighbour list. This selects one frame
per model call. The same option works for `elastic_tensor` across small
deformations. Compare with ordinary batching on the target system.

Existing calculators do not contribute to these results. ASE constraint
callbacks must be able to run using only the requested properties. For raw
model predictions use `apply_constraint=False`. With ASE's own drivers,
[request energy only](interfaces.md#scan-energies-without-derivatives)
when the workload permits.

See the [scan API](../reference/modules/scans.rst).
