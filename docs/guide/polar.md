# Run a MACE-POLAR model

MACE-POLAR adds charge equilibration and long-range electrostatics to the local energy. It returns atomic charges and dipoles as well as energy and forces. CPU and CUDA support fp64 and fp32. Metal runs in fp32 with the polar operations on the host. Experimental paths are available for [HIP](hip.md#check-an-experimental-mace-polar-model) and [Gaudi2](gaudi.md#experimental-mace-polar-evaluation). Both need hardware qualification.

## Prepare the model and structure

Export the checkpoint in an environment with mace-torch's `polar` extra and the matching `graph_longrange`. For a checkpoint trained with pair repulsion, match the training convention. The exporter omits ZBL for compatibility with mace-torch through 0.3.17. Use `--polar-pair-repulsion include` for a model trained with the upstream ZBL fix.

```bash
turbomace-export MACE-POLAR-1-S.model -o polar.tmace
```

```python
from ase.build import molecule
import turbomace as tm

model = tm.load("polar.tmace")
water = molecule("H2O")
water.info.update(charge=0, spin=1, external_field=[0.0, 0.0, 0.05])
out = model.compute(water)
print(out["energy"], out["charges"], out["dipole"])
```

`charge` is the system charge in elementary charges. `spin` is the multiplicity, with 1 for a singlet. The uniform external field is in V/Å. Defaults are a neutral singlet and zero field. For explicit graphs, supply `cells` and `pbc`, and pass any nondefault `total_charges`, `total_spins` or `external_fields`.

## Check precision in compressed cells

Use `precision="fp64"` on CPU for stress-sensitive calculations in small, compressed
periodic cells. On 25 two-atom H/O structures the fp32 CPU engine exceeded the
scaled stress limit on three frames with MACE-POLAR-1-M and seven with
MACE-POLAR-1-L. The S model passed all 25. In that run, exact and cubic radial
evaluation gave the same failure counts, although the failing frames could change. These
are [numerical stress tests](https://github.com/SMTG-Bham/TurboMACE/issues/1119).
Check the geometries and model you plan to use separately.

From the source checkout, compare your exported H/O model with the float64
PyTorch reference executor. Each frame starts from the same cell, with a
separate displacement or rescaling.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m bench.polar_precision \
    --model polar.tmace --output polar-precision.json
```

The default is fp32 with exact radial evaluation. Add `--precision fp64` for
a control with the same error limits. Use `--radial spline` to test splines.
The JSON report records each frame, component and error, along with the
radial methods, table sizes and preparation notices. The command exits with
a nonzero status if a comparison fails or if the engine switches even one
radial operator to exact evaluation during a spline check.

With `--radial spline`, add `--require-table` to check one format on every
operator and frame. This checks what ran without changing table selection.
For example, use `--require-table bspline` on CPU or CUDA, or
`--require-table cubic` for a matched HIP check. The report records
the native device under `radial_check.device`, including for ROCm devices
requested through a PyTorch `cuda` name. See the [supported table formats](../reference/capabilities.md).
Gaudi reports buffers per convolution, so this check is unavailable there.

The
[CPU table comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/polar-tables-2026-12-30.md)
covers 101 cells for each of S, M and L. In fp64, exact and B-spline
evaluation passed all three limits. Two L stresses exceeded the limit with
cubic tables at `--spline-tol 1e-7` and passed at `1e-8`. In fp32 both
M and L had force and stress failures with all three radial methods.

On CPU the JSON also identifies the loaded module by its name, vector
features and SHA-256. Compare these fields across builds. A local
`-march=native` build and a portable build can both select `base` and
accumulate the same sums in different orders. In the
[CPU target comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/polar-targets-2026-12-27.md)
requesting the packed linear kernel on portable `base` brought the original
L cell below the limit. Across the 25 frames, stress failures rose from
five to eight.

Use `--split-stress` with CPU fp32 and exact radial weights to compare
the contribution of each energy term in both precisions. The
[stress decomposition](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/polar-channels-2026-12-30.md)
found that the local-electron term alone exceeded the same scale on 104
of 105 failed M and L cells. Keep checking the full stress. Separate
backward calls can round differently.

In a [CPU precision experiment](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/polar-stages-2027-01-02.md),
promoting just the charge normalizations left 104 failures in the 303
fixed cases. Keeping the geometry, features and charges through the first
update in fp64 passed those cases and 192 fresh ones. This used two
instrumented engines. Use fp64 for sensitive cells in ordinary runs.

To isolate the first input lookup, add `--precision fp64 --round-embedding O`.
This uses exact CPU evaluation and rounds only the oxygen row of `h0` to
fp32 in a copy. The reference keeps the original weights. Use `H` for
hydrogen or `HO` for both. The
[input sensitivity report](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/polar-inputs-2026-12-26.md)
shows why the original and displaced cells can fail for different reasons.

To separate weight precision from arithmetic, use
`--precision fp64 --round-weights fp32`. Add `--nearby` to include 12 more displacements, or
`--holdout` for a separate set of 64. The
[weight storage study](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/polar-storage-2026-12-29.md)
also tests restoring each rounded coefficient with a signed byte before
running the CPU model. All three controls leave the model file unchanged.

For example, on CPU both M and L passed all 25 frames with fp64 and the
default spline tolerance of 1e-7. With `--spline-tol 1e-9` each model
exceeded the default 4 GiB budget and fell back to exact evaluation.
`--spline-mem-budget` sets the per-operator limit in bytes. Check free memory
before increasing it. See [radial memory reporting](compute.md#inspect-radial-tables) for details.

Both precisions use the fp32 contract. Limits are 2 × 10⁻⁵ for energy per atom in eV and stress in
eV/Å³, and 2 × 10⁻⁴ for forces in eV/Å. Each limit scales by the larger of
one and the largest absolute reference component for that observable on
that frame.

## Check CPU domain results

For a periodic cell, compare the total energy, each rank's owned forces
and the stress with a single-process run at the same precision.
The [two-rank water example](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/polar-domains-2027-01-02.md)
shows how to check the sums in charge equilibration separately from the
exchange of ghost atoms. Packing the spin sums reduces the number of
collectives. It leaves the fp32 accuracy limits above unchanged.

## Choose the periodic convention

In the model's automatic mode, an isolated molecule uses the real-space pair sum. Periodic systems use a reciprocal-space sum. An xy slab with periodic flags `(True, True, False)` receives the slab dipole correction. Stress is available for fully periodic structures.

An export can instead specify a fixed electrostatic treatment. For a fully open structure evaluated under `pbc` or `slab`, the ASE calculator and `compute` use mace-torch's box around the molecule by default. Set `polar_open_cell="given"` to evaluate the supplied cell. This matters for charged systems. The torch-sim adapter defaults to the given cell.

## Check the orientation of open molecules

MACE-POLAR-1-M and L represent a dipole with charges displaced along fixed
Cartesian axes in real space. Rotating an isolated molecule can therefore
change its energy and the forces in the molecular frame, even in fp64. On
three small molecules we measured a force component difference of up to
0.012 eV/Å with M. Check more than one orientation if that is large on the
scale of the signal you want to resolve. This effect comes from the
[upstream approximation](https://github.com/ACEsuit/mace/issues/1719).

From the checkout, compare both finite displacements with the analytic
limit of the same kernel using a trusted fp64 export and PyTorch on CPU.

```console
turbomace bench polar --open-limit --model polar-M.tmace --output rotations.json
```

The report separates errors in the field features from those in the
energy. It includes the native fp64 check, deviations from released
predictions and the largest component difference after rotating forces
into the same frame. Lower `--batch-atoms` to reduce reference memory.
The comparison leaves the model unchanged. The limit changes predictions
and has no accuracy guarantee against physical data. See the
[rotation study](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/polar-open-rotation-2026-12-27.md).

## Compare polar slabs

The slab dipole correction in graph_longrange 0.4.4 uses absolute height for
the potential at each atom. Translating a neutral slab with a dipole along z
adds a constant to these potentials. The correction energy for **fixed**
neutral charges is invariant, but the model uses those potentials to predict
new charges. Its total energy can change and its z forces can have a nonzero
sum. See the [upstream report](https://github.com/WillBaldwin0/graph_electrostatics/issues/11)
and the [measurements on water on MgO](https://github.com/SMTG-Bham/TurboMACE/issues/1079).

TurboMACE preserves the released models' convention. This affects `auto`,
`slab` and `mixed_periodic` when they apply the slab correction.

For single-point comparisons, use a common origin such as zero mean height. For a neutral
xy slab with no applied field, the following defines a centred energy and its forces.

```python
centred = slab.copy()
centred.positions[:, 2] -= centred.positions[:, 2].mean()
out = model.compute(centred, stress=False)
energy = out["energy"]
forces = out["forces"].copy()
forces[:, 2] -= forces[:, 2].mean()
```

The last line applies the chain rule. Moving one atom along z also moves the
origin by that displacement divided by the atom count. For a batch, subtract
a separate mean for each structure, both before and after evaluation.

```python
import numpy as np

inputs = [slab.copy() for slab in slabs]
for a in inputs:
    a.positions[:, 2] -= a.positions[:, 2].mean()
out = model.compute(inputs, stress=False)
cuts = np.cumsum([len(a) for a in inputs])[:-1]
forces = np.split(out["forces"].copy(), cuts)
for f in forces:
    f[:, 2] -= f[:, 2].mean()
```

Use these projected forces only with the centred energy evaluated at **every**
configuration. Centring the initial positions alone allows a free trajectory
to drift again. This convention changes the energy function and needs separate
validation for the observable of interest. It does not address the separate
charged-slab energy terms discussed upstream or define a stress correction.
Full periodicity changes the boundary conditions.

<a id="polar-field-response"></a>

## Measure field response

```python
response = model.compute(water, response=True)
print(response["becs"].shape, response["polarizability"].shape)
```

Response uses six additional evaluations, one positive and negative perturbation along each field axis.

| Output | Physical quantity | Unit |
| --- | --- | --- |
| `dipole` | Total dipole for each structure | e Å |
| `dipoles` | Cartesian atomic dipoles | e Å |
| `spins` | Up-minus-down charge on each atom for spin-resolved models | e |
| `spin_charge_density` | Charge and dipole multipoles for each spin channel | e and e Å |
| `becs[i, a, b]` | Change of force on atom i along b per field along a | e |
| `polarizability[a, b]` | Change of dipole along a per field along b | e Å²/V |
| `polarization` | Dipole per cell volume | e/Å² |
| `susceptibility` | Polarisability divided by cell volume and vacuum permittivity | dimensionless |

Polarisation and susceptibility require a fully periodic cell and otherwise return NaN. For periodic polar models, the dipole depends on the images used for the charged atoms. Keep their positions on a consistent branch when comparing nearby structures.

## Add a field contribution to an existing potential

To add only the field-induced change in energy, forces and stress to another ASE potential, combine `FieldContributionCalculator(model)` from `turbomace.ase` with the base calculator using ASE's `SumCalculator`.

The native polar model supports charges and dipoles through angular order one. Per-atom energies include electrostatics. Per-atom virials are unavailable. For limits in MPI and KOKKOS workflows, see [Run a model in LAMMPS](lammps.md) and [Distribute one structure across GPUs](large-systems.md).
