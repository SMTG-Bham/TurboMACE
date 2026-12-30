# Vibrations, phonons and thermochemistry

Use `Vibrations` for the normal modes of a molecule or a selected group of atoms: the independent vibrational motions and their frequencies. Use `Phonons` for the vibrations of a periodic crystal as a function of wavevector. Both build force constants from the forces on slightly displaced copies of the structure, so start from a structure relaxed with the same model.

## Molecular vibrations

```python
from ase.io import read
import turbomace as tm
from turbomace.vibrations import Vibrations

model = tm.load("model.tmace", device="cuda", precision="fp64")
water = read("water-relaxed.xyz")
vib = Vibrations(model, delta=0.01, nfree=2).run(water)
if vib.failed:
    raise RuntimeError(vib.error)
print(vib.get_frequencies())  # cm⁻¹; unstable modes are imaginary
```

`delta` is the displacement in Å. The default two-point stencil (`nfree=2`) displaces each coordinate in both directions; set `nfree=4` for a four-point stencil. Compare more than one displacement when small or imaginary modes affect the interpretation. Masses set on the input structure, such as isotopes, enter the normal modes.

`vib.get_energies()` returns the mode energies in eV and `vib.get_modes()` the Cartesian displacements. `vib.to_ase()` returns an ASE `VibrationsData` for further analysis. Pass a list of structures to `run` to evaluate them together; it returns one result per input. Pass `checkpoint_dir=` to `run` to keep completed force evaluations and resume an interrupted calculation.

For soft modes, also compare with a model loaded in fp64 with `radial="exact"` on CPU or CUDA. The spline force tolerance alone does not bound the error in its derivative.

For an adsorbate, pass `indices=[...]` to `run` to displace only those atoms and keep the rest of the system fixed. Without indices, atoms fixed with ASE `FixAtoms` are excluded, and `FixCartesian`, `FixedLine` and `FixedPlane` restrict displacements to the free directions. Other constraints raise an error. Model inputs such as charge, spin and per-atom features are read from the structure as for single-point calculations.

For infrared intensities, use `vib.get_ir_intensities(becs, units="km/mol")` with Born effective charges from the same model and geometry, in input atom order. See [field response](polar.md#measure-field-response) for its tensor convention.

### Use molecular symmetry

For an isolated molecule, set `symmetry=True` to evaluate only the displacements that its rotations and reflections cannot supply. Both stencils support this option. The molecule can be translated or rotated arbitrarily. The orientation can change the number of Cartesian directions needed.

```python
calc = Vibrations(model, delta=0.003, nfree=4, symmetry=True, symprec=1.e-8)
vib, stats = calc.run(water, return_stats=True)
if vib.failed:
    raise RuntimeError(vib.error)
print(stats.evaluations, stats.rebuilt)
```

For example, the following counts include the equilibrium geometry. The structures come from `ase.build.molecule` in ASE 3.30.0, in the supplied orientation.

| Molecule | Full four-point stencil | `symprec=1e-5` Å | `symprec=1e-8` Å |
| --- | ---: | ---: | ---: |
| H2O | 37 | 19 | 19 |
| CH4 | 61 | 7 | 7 |
| NH3 | 49 | 17 | 33 |
| C6H6 | 145 | 17 | 37 |

The coordinates in these examples have finite precision. At 1e-5 Å, the approximate threefold axis of ammonia shifted an internal mode by 0.035 meV against the full stencil. At 1e-8 Å the remaining mirror plane still saved 16 evaluations, with agreement within 1e-8 meV. This check used MACE-MP-0b2 small on CPU in fp64 with exact radial weights and `delta=0.003` Å. The comparison projects out rigid translations and rotations at the same geometry. Relax the molecule on your model before interpreting its spectrum.

You can check a particular geometry against the full stencil from a source checkout.

```bash
turbomace bench phonon-displacements model.tmace --molecule water-relaxed.xyz \
    --nfree 4 --delta 0.003 --radial exact --symprec 1e-8 --json vibration-check.json
```

Read `energy_error_mev` and `internal_energies_mev` in the JSON. The benchmark projects out translations and rotations for both strategies. It keeps 3N − 5 internal modes for a linear molecule and 3N − 6 otherwise, with negative energies for imaginary frequencies. The public `vib.get_energies()` still returns all modes. Check both the timing and the evaluation count, since many displacements can share a single batch.

Each operation must map every atom within `symprec` of a site of the same species and model inputs. Subsets, constraints, partial periodicity, ambiguous matches, a nonzero external field or an open-boundary PolarMACE model keep the full plan. For a custom potential, check invariance to translations, rotations and reflections, including any auxiliary inputs. Compare with `symmetry=False` before using the reduced calculation for small frequency differences.

### All-atom vibrations of one crystal cell

For the full Cartesian Hessian of a relaxed periodic cell, including a supercell you have built yourself, use `Vibrations` with every atom active. It samples the zone centre of the supplied cell. To obtain a dispersion curve, use [periodic phonons](#periodic-phonons).

```python
calc = Vibrations(model, delta=0.003, nfree=4, symmetry=True)
vib, stats = calc.run(crystal, return_stats=True)
if vib.failed:
    raise RuntimeError(vib.error)
print(stats.evaluations, stats.rebuilt)
hessian = vib.to_ase().get_hessian_2d()
```

`symmetry=True` uses the same [crystal operations](#use-crystal-symmetry) as `Phonons`. It reconstructs forces at each displacement distance separately. Both stencils support symmetry. Only the two-point stencil supports grouping distant displacements. A subset of atoms, constraints or partial periodicity keeps the original displacement plan. Symmetry is off by default.

Keep `symprec` (default 1e-5 Å) small compared to `delta`. For a new system, compare the smallest internal modes against a run with `symmetry=False` at the same geometry. Directions built from several rotated forces can differ by the finite-difference error, even at exact symmetry.

## Periodic phonons

For a complete example that builds its own crystal and saves the dispersion plot, follow [Plot the phonon bands of copper](../tutorials/copper-phonons.md).

```python
from ase.io import read
import turbomace as tm
from turbomace.phonons import Phonons

model = tm.load("model.tmace", device="cuda", precision="fp64")
crystal = read("crystal-relaxed.extxyz")
calc = Phonons(model, supercell=(3, 3, 3), delta=0.01)
phonons = calc.run(crystal, checkpoint_dir="phonon-checkpoint")
if phonons.failed:
    raise RuntimeError(phonons.error)
bands = phonons.get_band_structure(crystal.cell.bandpath(npoints=100))
dos = phonons.get_dos(kpts=(12, 12, 12))
```

`supercell` gives the number of repeats along each lattice vector. `bands` is an ASE band structure with energies in eV. `dos` is the phonon density of states (DOS), the number of modes per energy, sampled on a 12 × 12 × 12 wavevector grid; its weights sum to three times the number of atoms in the input cell.

Phonons require full periodicity, three positive repeats and unconstrained atoms. Increase the supercell until the branches of interest converge, then check the DOS sampling grid. Repeating the call with compatible input and settings reuses completed displacements from the checkpoint. `max_batch` limits the number of displaced structures evaluated together. `phonons.get_force_constants()` returns the real-space force constants in eV/Å².

In a polar insulator, long-range dipole interactions split longitudinal and transverse optical modes near Γ, the zero-wavevector point. To include this, supply Born effective charges and a clamped-ion relative permittivity as `becs=...` and `dielectric=...` to `get_band_structure` or `get_dos`. For the directional limit at Γ itself, call `phonons.gamma_limit(q_cart, becs=..., dielectric=...)` with a Cartesian direction `q_cart`. The cell must be neutral, and the force constants must represent the short-circuit limit. See [Run a MACE-POLAR model](polar.md) for the response conventions.

The dipole correction uses an Ewald sum in the dielectric metric. On a given result, bands and DOS share the real-space image blocks and supercell correction when the geometry and response tensors match. The cache holds one response. If the image blocks alone would exceed 64 MiB, the sum evaluates them a pair at a time for each wavevector.

### Project the density of states

Compute several selections together to diagonalise each wave vector
once. The weights measure the share of the squared Cartesian mode
amplitudes on the selected atoms. Indices refer to the input cell.

```python
elements = sorted(set(crystal.get_chemical_symbols()))
groups = [[i for i, atom in enumerate(crystal) if atom.symbol == symbol]
          for symbol in elements]
projected = phonons.get_projected_dos(groups, kpts=(12, 12, 12))
for symbol, raw in zip(elements, projected):
    print(symbol, raw.get_weights().sum())
```

The group weights add up to the total when every atom appears once.
For degenerate modes, compare the sum over the degenerate subspace.
Projected spectra use panels of Cartesian modes, including on ASE 3.23.
For a single projection use `get_dos(indices=[...])`. Total and projected
densities use the same [mesh calculation](thermochemistry.md#crystal-thermodynamics)
as thermochemistry. Conjugate modes at opposite wave vectors have the
same squared amplitudes, so each pair needs one diagonalisation.
Set `method="ase"` to recover the conventional band calculation and its
choice of basis for degenerate modes. Verbose output, polar corrections
and averaged minimum images automatically select that path.

### Use crystal symmetry

In a symmetric crystal, most displaced cells are rotated or mirrored copies of a few others. With `symmetry=True` only those few are evaluated, and their forces give the rest:

```python
calc = Phonons(model, supercell=(4, 4, 4), symmetry=True)
phonons, stats = calc.run(crystal, return_stats=True)
print(stats.evaluations, stats.rebuilt)
```

| Crystal | All displacements | Distinct, n × n × n | Distinct, 2 × 2 × 1 | Time, 4 × 4 × 4 |
|---|---:|---:|---:|---:|
| Si, diamond | 12 | 1 | 3 | 0.30 → 0.08 s |
| MgO, rock salt | 12 | 2 | 4 | 0.53 → 0.14 s |
| SrTiO₃, cubic | 30 | 4 | 9 | 2.7 → 0.37 s |
| TiO₂, rutile | 36 | 5 | 5 | 3.5 → 0.58 s |
| ZnO, wurtzite | 24 | 6 | 6 | 1.3 → 0.38 s |

The times are for MACE-MPA-0 medium in fp64 on four CPU cores (`turbomace bench phonon-displacements`). They have not been measured on CUDA, where displaced cells already share batches. `stats.evaluations` also counts two undisplaced cells.

- **Supercell.** An operation counts only if it maps the supercell lattice onto itself too, so a 2 × 2 × 1 cell of a cubic crystal has more distinct displacements than a 2 × 2 × 2 cell.
- **Tolerance.** `symprec` (default 1e-5 Å) is the largest distance between an atom and the image an operation maps onto it. A crystal further from symmetry than that falls back to all its displacements. Relax it with [`FixSymmetry`](constraints.md) or raise `symprec`. For atoms 1e-3 Å from their symmetric positions, `symprec=1e-2` changed phonon energies by up to 0.35 meV and force constants by up to 0.12 eV/Å², about 1% of the largest.
- **Accuracy.** In fp64, force constants of ideal crystals agree with those from all displacements to about 1e-11 eV/Å². In fp32 they agree to 1e-3 eV/Å², the rounding of the forces divided by `2 * delta`. In trigonal and hexagonal crystals some directions are combined from rotated ones. The finite-displacement error then differs slightly: by 1e-3 eV/Å² and 1e-3 meV for ZnO, falling with `delta²`.
- **What breaks symmetry.** In an external field all displacements are evaluated. Atoms that differ in a per-atom model input, such as a spin, are not treated as equivalent. A potential of your own must give the same energy for rotated, mirrored and translated structures, and any extra array on the atoms counts as an input to it. If such an array holds several numbers per atom, such as a magnetic moment vector, all displacements are evaluated unless it is zero.
- **Checkpoints and colouring.** You can switch `symmetry` or `symprec` on resume. With `coloring=True`, only the distinct displacements are grouped.

## Phonons at a few wave vectors

A diagonal supercell of n × n × n cells serves every point of an n × n × n grid. If you need only a few commensurate points, `CommensuratePhonons` uses the smallest cell that contains each point's phases instead: q = (1, 2, 1)/5 needs a cell of 5 input cells, not 125. The same cell also serves every multiple of the point, including −q.

```python
from turbomace.phonons import CommensuratePhonons

calc = CommensuratePhonons(model, delta=0.01)
result = calc.run(crystal, [[0, 0, 0], [0.2, 0.4, 0.2], [0.5, 0.5, 0]])
print(result.energies)  # eV, shape (points, 3N), negative for unstable modes
print([c.size for c in result.supercells], result.atoms_evaluated)
```

The coordinates are scaled reciprocal coordinates, as for `band_structure`. Each must be within 1e-8 of a fraction with a denominator of at most 64 by default. The calculation uses that fraction modulo a reciprocal lattice vector for both planning and phases. `result.qpoints` keeps the supplied coordinates. At these points the result is the harmonic dynamical matrix up to the finite displacement, with no interpolation.

- **Planning.** By default, points related by the crystal's rotations or by time reversal are computed once, and each cell evaluates only its [distinct displacements](#use-crystal-symmetry) (`symmetry=True`, with the same `symprec`). Points join one cell when that cell is no larger than their separate cells. If a single diagonal cell commensurate with every point needs fewer atoms evaluated, that cell is used instead (`plan="auto"`). For mixed denominators, inspect `cells, _ = calc.plan(crystal, qpoints)` first. Each `c.size` is the number of input cells. Even small denominators can have a very large least common multiple. A batch limit cannot split a single supercell.
- **Modes.** `run(..., modes=True)` also returns displacement patterns. It computes every point directly instead of relating them by symmetry, and `result.dynamical_matrix(i)` gives the matrix.
- **When to use it.** It helps most for a few points, and for crystals with little symmetry. The small cells are less symmetric than a diagonal one, so in a crystal like silicon they gain little for many points. With MACE-MPA-0 medium on four CPU cores, 48 points of a 5 × 5 × 5 grid took 87 ms in eight 10-atom cells and 85 ms in one 250-atom cell, but 18 points with denominator 8 along a band path took 125 ms against 264 ms in one 1,024-atom cell. An [earlier comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/phonon-commensurate-2026-12-15.md) shows the plans with all displacements evaluated. Energies on a mesh are only energies at its points. For a smooth band structure or a DOS on a denser mesh, use `Phonons`, which interpolates its force constants anywhere.
- **Conventions.** Masses come from the input cell. `acoustic=True` (the default) imposes the translational sum rule in each supercell. At Γ it also projects out the three mass-weighted translations on both sides of the dynamical matrix. This keeps them at zero to numerical precision even when finite differences give slightly different mixed derivatives. A genuine unstable mode can still have a negative energy. `result.hermitian_error` measures the discrepancy before projection and symmetrisation. The polar non-analytic correction vanishes at every commensurate point except Gamma, so for its directional limit use `PhononResult.gamma_limit`.

## Force constants at any wave vector

`Phonons` interpolates between the wave vectors its supercell contains, so a branch converges only as the supercell grows. `turbomace.bloch` gives the exact second derivative at any wave vector from the primitive cell alone:

```python
from turbomace.bloch import BlochHessian, dynamical_matrices

path = crystal.cell.bandpath(npoints=60)
D, energies = dynamical_matrices("model.tmace", crystal, path.kpts, device="cuda")  # eV, one column per mode
phi = BlochHessian("model.tmace", crystal, [[0.01, 0, 0]]).matrices()  # force constants, eV/Å²
```

- **Wave vectors** are fractional reciprocal coordinates, as in `band_structure`. `energies` are ascending, and an unstable mode is negative. `phi[k]` is `Σ_R Φ(a 0, b R) exp(2πi q·R)`, with rows and columns ordered `3 a + i`.
- **How it works.** The primitive cell's graph carries the phase `exp(2πi q·R)` of each edge's lattice translation `R` in its message passing, so a wave vector costs no larger cell. All requested wave vectors share one forward pass. `BlochHessian.matvec(v)` applies `Φ(q)` to vectors, for example to follow a few soft modes, without building the whole matrix.
- **Equivalent wave vectors.** Adding integers to a fractional wave vector leaves the product unchanged up to rounding. Both methods reduce these translations before evaluating the phase. Supply fractional coordinates with enough precision to retain the part after the decimal point.
- **Direction shapes.** For `n` atoms, pass `(3*n, k)` for `k` shared directions or `(nq, 3*n)` for one direction per wave vector. When `nq == 3*n` a square array has the latter meaning. Use `(1, 3*n, k)` to make the shared interpretation explicit.
- **Batch the derivatives.** Pass `method="tangent"` to `BlochHessian` or `dynamical_matrices` to build the primitive cell’s energy and force graph once. Each direction uses two real components, mixed at sender gathers by the forward phase and its conjugate. `batch_size=4` limits each derivative pass to four pairs of wave vectors and directions. Decrease it to reduce temporary memory. The default `method="copies"` uses three copies per wave vector and one pass per column for the entire set. Both methods apply to complex directions and use the exact radial MLP.
- **Exactness.** The result is exact: at wave vectors that a supercell contains, it equals the Fourier sum of that supercell's Hessian to 1e-14 eV/Å². Supercell phonons converge to it as the supercell grows. On a 60-point path in MACE-OMAT-0 medium, the largest gap from the supercell result (with `use_mean_minimum_images=True`) is:

  | Supercell | Si | SrTiO₃ |
  |---|---:|---:|
  | 3 × 3 × 3 | 1.0 meV | 15.7 meV |
  | 6 × 6 × 6 | 0.05 meV | 0.7 meV |

  See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/phonon-bloch-2026-12-15.md) (`turbomace bench phonon-bloch`).
- **Against finite displacements.** Central differences of the engine's forces approach the exact result with `delta²`. For a distorted SrTiO₃ cell in MACE-MPA-0 medium, the largest gap at Γ is 0.02 eV/Å² (of 15) at the default `delta=0.01`. Below 0.001 Å the engine's radial splines keep it near 4e-4 eV/Å². To go further, load the model with `spline_tol=1e-11`.
- **Near-zero energies.** The signed square root that converts eigenvalues to energies amplifies small errors near zero. In the [triclinic displacement sweep](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/phonon-gamma-2026-12-27.md), halving the displacement halved the largest error on a translation at Γ and cut the errors at the two nonzero probes by a factor of four. Use `--probes-only --commensurate --json result.json` to compare the same rational points and inspect the worst mode’s translation weight.
- **Polar insulators.** Without long-range interactions, `Φ(q)` is continuous at Γ and does not split longitudinal from transverse optical modes. `turbomace.bloch.gamma_limit("model.tmace", crystal, direction, becs=..., dielectric=...)` gives the phonon energies as q approaches Γ along a Cartesian direction, with the inputs and conventions of [`phonons.gamma_limit`](#periodic-phonons). No other wave vector is corrected.
- **Cost.** Compare the two methods with `turbomace bench phonon-bloch MODEL.tmace --method tangent --batch-size 4` and `--method copies`. The three-copy reference usually costs more than converged supercell phonons, at about 50 ms per wave vector on a B200 for a 2–5-atom cell (0.2–2.8 s on 12 CPU threads). Memory grows with the number of wave vectors in one call (about 0.3 GB each for 2 atoms and 1.2 GB for 5), so evaluate a long path in pieces.
- **Use it for:** long wavelengths, exact soft-mode wave vectors, and checking supercell convergence.
- **Limits:** local, single-head models only, with no long-range, field or joint-embedding inputs. The cell must be fully periodic.

## Group distant displacements

For a long molecule or a large low-symmetry crystal, try `coloring=True` on
`Vibrations` or `Phonons`. It is off by default. For a crystal with a known
smaller repeating cell, use that cell and the corresponding supercell first.

```python
calc = Phonons(model, supercell=(1, 1, 1), coloring=True, max_batch=32)
result, stats = calc.run(crystal, return_stats=True)
print(stats.colored_columns, stats.color_groups, stats.evaluations)
```

Each group displaces several sites at once. The planner includes periodic
images and pairs that could enter the cutoff as both endpoints move. It
groups sites only when their possible force responses share no atom.
Unaffected rows come from equilibrium. Each displacement gets its own
raw force record before ASE applies any corrections. Checkpoints keep
these records without assigning the group's energy to individual sites.
Keep the coloring setting unchanged on resume. The planner also tries
interleaving distant sections of the input order, which can reduce the
number of groups in repeated cells. It checks the same disjoint force
rows for every ordering. If several plans tie, it keeps the first.

The optimization accepts the local two-interaction MP-0 and MPA-0 operator
sequences at a 6 Å cutoff in fp64 on a single CPU or CUDA model. CPU also
supports the MP-0b2-small sequence at 5 Å and OFF23-small at 4.5 Å.
It uses unconstrained two-point displacements up to 0.1 Å and requires at least
32 selected sites. The planner limits the simulation cell to 8192 atoms
and the union graph to 1,048,576 directed edges. Ordinary batching
handles other cases, including dispersion, additional model inputs,
MPI, four-point stencils, and plans needing at least 90% as many groups
as columns. The usual input checks still apply.

`colored_columns` counts Cartesian columns with a missing sign in accepted
plans. `color_groups` counts their groups before separating signs. Both are
zero on fallback. `evaluations` includes equilibrium and retries. A failed
group is retried one displacement at a time. Check small or imaginary
frequencies against a displacement sweep because the order of floating-point
reductions can differ between batches.

### Accept approximate groups

A displacement can change forces up to four message-passing hops away, as far as 24 Å, so exact groups only help in cells much longer than that. With `coloring_hops=2` or `3`, `coloring=True` assumes that it changes only the forces within that many hops. More atoms then share a group, and the force constants become approximate:

```python
calc = Phonons(model, supercell=(1, 1, 1), coloring=True, coloring_hops=2)
result, stats = calc.run(crystal, return_stats=True)
print(stats.evaluations, result.coloring_error)  # largest error found, eV/Å²
```

Couplings beyond those hops are dropped, which causes nearly all of the error. The forces within them also respond, weakly, to the other atoms of the group. To estimate the error, the run also displaces one grouped atom of each element alone along x, y and z. `coloring_error` is the largest difference this finds in the raw force constants. It is `None` when the run was exact, for example because it fell back to ordinary batching.

| Cell | Hops | Structures | Largest error, eV/Å² | Phonon energies, largest (mean) error, meV | Heat capacity at 30, 100 and 300 K |
|---|---|---:|---:|---:|---:|
| Albite, 364 atoms, 100 Å long | 4, exact | 1,093 | 0 | 0 | 0 |
| | 3 | 1,117 | 0.0005 | 0.00 (0.00) | 0.0, 0.0, 0.0% |
| | 2 | 613 | 0.057 | 0.34 (0.04) | +1.6, +0.2, 0.0% |
| SrTiO₃, 520 atoms, 102 Å long | 4, exact | 1,573 | 0 | 0 | 0 |
| | 3 | 1,423 | 0.0024 | 0.18 (0.01) | +0.2, 0.0, 0.0% |
| | 2 | 841 | 0.17 | 5.85 (0.47) | −4.2, −0.3, +0.6% |
| MOF-5, 848 atoms, 36 Å long | 4, exact | 5,089 | 0 | 0 | 0 |
| | 2 | 1,261 | 0.008 | 0.07 (0.01) | −0.1, 0.0, 0.0% |

These runs used MACE-MPA-0 medium in fp64 at `delta=0.01`. The largest force constants are 53, 19 and 58 eV/Å². `coloring_error` found the whole of the largest error in four of the five approximate runs and two thirds of it in the other. On four CPU cores, albite took 238 s without groups, 129 s with exact ones, 139 s with three hops and 67 s with two, always with a peak memory of 1.5 GB. It has not been timed on CUDA.

- **Do not use it for soft or unstable modes.** Two hops made the octahedral rotations of cubic SrTiO₃ stable: from −5.5, −4.0 and −2.8 meV they went to +4.0, +5.5 and +6.3 meV. Three hops kept all of its unstable modes. Expect the same of other polar oxides.
- **Use a smaller repeating cell if there is one.** The three crystals above have one. It gave their exact force constants in 3 to 11 s with [`symmetry=True`](#use-crystal-symmetry).
- **Sum rule.** Raw approximate force constants miss the acoustic sum rule, by up to 0.7 eV/Å² for SrTiO₃ with two hops. Keep `acoustic=True`, the default of `Phonons`, which restores it.
- **Checkpoints.** Approximate and exact records never mix. A checkpoint resumes only with the same `coloring_hops`, and a group with a missing record is evaluated again as a whole.

### Check the grouping on a new crystal

Use `turbomace bench phonon-displacements MODEL.tmace --structure CELL.extxyz
--supercells 1 --strategies all coloring hops3 hops2`. The first strategy
provides the reference. Check for the group count in each grouping row.
`ungrouped` means the planner used ordinary displacements for that run.
With `--supercells 1`, every wave vector gives the same folded Γ spectrum
up to roundoff.
The JSON flags this with `single_cell`. Use e.g. `--supercell-shape 2 1 1`
to include inter-cell blocks along the first lattice vector. Increase the
repetitions along each direction to check convergence.
Add `--no-acoustic` to switch off only the acoustic correction. Use
`--raw` to disable Frederiksen and symmetrisation as well. With `--json modes.json`,
`submissions` records each timed repeat's batch sizes, total atoms per
batch, number of model calls and wall time in those calls. For separate
process memory peaks run one strategy per process without the audit below.

To find out where the grouping error comes from, run a separate check
on the same cell. This also works for `--molecule` with two-point differences.

```bash
turbomace bench phonon-displacements MODEL.tmace --structure CELL.extxyz \
    --supercells 1 --strategies all coloring hops3 hops2 --repeats 1 \
    --max-batch 4 --audit-columns --json modes.json
```

`--audit-columns` repeats the joint displacements and moves each member
alone, in bounded batches after timing. It excludes singletons, which keep
all their forces. It cannot check `both`, where symmetry changes the groups.
In `raw_columns`, compare these maxima **before** any corrections, in eV/Å².

- `omitted_error` measures the largest isolated coupling outside a site's retained rows.
- `retained_error` measures interference from the other sites on the retained rows.
- `maximum_error` is the larger of the two. For a shortened support, compare
  it with `sampled_error` for the first jointly moved site of each element.
  The driver's `estimated_error` uses that sample during the original run.
  Different batch layouts can change the last digits.

The audit records its own calls and evaluations. Its memory contributes
to the process peak. A full reference still needs `all` first.

To check the sign of a soft mode, compare **all corrected blocks** with a
reference on the same structure, masses and lattice images. This takes a
second calculation. You can reuse its result for several choices of grouping.

```python
reference = Phonons(model, supercell=(1, 1, 1)).run(crystal)
bound = result.mode_error_bound(reference)
energies = result.band_structure([[0.5, 0.5, 0.5]])
lower, upper = bound.intervals(energies)  # signed eV, same shape as energies
print(bound.squared_energy, bound.uncertain(energies))  # eV² and a mask
print(bound.instability_counts(energies, threshold=5e-5))  # lower and upper counts per q
```

For each coordinate pair, add up the absolute block differences over all
lattice images and divide by the square root of the two masses' product.
Use the larger of each entry and its transpose to cover either Hermitian
triangle off the commensurate grid. Every Fourier phase has magnitude one,
so the largest row sum times ℏ² bounds the change in each **ordered** value
of `E * abs(E)` at any common wave vector. This compares the same rank,
even when modes cross.

The default tightens this bound using up to eight weight updates.
For the matrix B above and any strictly positive vector w, the largest
ratio (Bw)ᵢ / wᵢ can replace the largest row sum. Start with all weights
equal to one. The [Lean proof](https://github.com/osoulas/mace-lean/blob/3828ed2/MaceLean/PhononError.lean)
shows why the damped update preserves the bound and states the common
min–max hypothesis. Use `result.mode_error_bound(reference, iterations=0)`
for the original row sum. Both methods use the same force calculations.

An interval including zero leaves the sign undecided. For a count of
instabilities below −0.05 meV, `instability_counts` takes the threshold
in **eV**. Its lower count includes only intervals with the upper endpoint
strictly below the cut. Its upper count includes any interval with the
lower endpoint strictly below it. This saves diagonalising the second
matrix when the counts agree. The [Lean proof](https://github.com/osoulas/mace-lean/blob/f96c4949/MaceLean/PhononError.lean)
uses the same strict test in signed squared energies.

The bound can be
loose, especially for soft modes. It compares the two finite matrices in
exact arithmetic and excludes roundoff, common model errors and polar
corrections. Both results must use the same `use_mean_minimum_images`
setting. Averages of equivalent unit phases also have magnitude at most
one, so the bound holds with averaging on both sides. Mixing conventions
can change a spectrum even when the real-space blocks agree exactly.
For `VibrationResult`, use the
same method with identical active directions and pass `get_energies()` or
`get_internal_energies()` from either result. The common projection onto
internal motions cannot increase the operator norm.

In the benchmark JSON, compare `squared_energy_error_mev2` at the sampled
points with `squared_energy_bound_mev2` for the whole spectrum.
`uncertain_signs` counts intervals around the measured strategy's
`sampled_modes` that include zero. `bound_excess_mev2` shows any observed
excess over the bound, including roundoff. Compare the unweighted `row_sum_bound_mev2` and
`row_sum_uncertain_signs` on those same modes. See the [vacancy, chain
and SrTiO₃ results](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/phonon-weights-2026-12-29.md).

Use the zero-based indices in `uncertain_indices`, `lost_instabilities` and
`gained_instabilities` to look up signed `energies_mev` at `scaled_qpoints`.
Each crystal index is a pair of wave vector and ordered mode. The `gamma`
record reports Γ separately, so adding it does not change the sampled heat
capacity. Γ and molecular `internal_energies_mev` have just the mode index.
The instability lists track crossings of −0.05 meV, including movement
into or out of the near-zero band. The `stabilized` and `destabilized`
counts require both magnitudes to exceed 0.05 meV and opposite signs.
Check the full calculation against `reference_instability_range`, a pair
of lower and upper counts per wave vector or a single pair for Γ or a
molecule. The range uses the same threshold.

For example, in a strained, disordered 96-atom Si–Ge cell the shorter
supports both used 144 groups and 301 structures, including checks. Exact
grouping fell back to all 577 structures. On one CPU thread the full and
exact strategies took 45.6 and 45.7 s, against 30.8 and 26.3 s at three and
two hops. Each process peaked at 678–679 MiB. These are individual runs
of MACE-OMAT-0 medium in fp64 on a shared machine, with up to five
structures per batch. At two hops the largest phonon energy difference
was 0.0124 meV. In an 80-atom SrTiO₃ cell it was 4.64 meV even though the
300 K heat capacity changed by only 0.31%. The largest raw sum rule
violation there was 0.63 eV/Å². A sampled column error is an estimate.
Recheck sensitive modes with the full displacements. In a separate
[2×1×1 test on SrTiO₃](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/phonon-columns-2026-12-30.md),
two hops preserved the count of unstable modes at Γ but lost four away
from it. Exact grouping preserved all modes with 272 instead of 482 evaluations.

## ASE thermochemistry

For a direct temperature sweep from the calculated spectrum, see
[Thermochemistry from vibrational modes](thermochemistry.md).

For the relaxed nonlinear water molecule above, ASE combines the normal modes with translation and rotation to obtain the ideal-gas Gibbs energy in eV.

```python
from ase.thermochemistry import IdealGasThermo

gas = IdealGasThermo(
    vib_energies=vib.get_energies(), potentialenergy=vib.energy, atoms=vib.atoms,
    geometry="nonlinear", symmetrynumber=2, spin=0,
)
print(gas.get_gibbs_energy(temperature=298.15, pressure=101325))  # K, Pa
```

Use the geometry, symmetry number and spin of your molecule. For a localised periodic crystal, [Crystal free energies](crystal-free-energy.md) shows how to build a harmonic reference. The [vibrations API](../reference/modules/vibrations.rst) and [phonons API](../reference/modules/phonons.rst) list every option. For anharmonic phonons and free energies of a crystal at finite temperature, see the [SSCHA API](../reference/modules/sscha.rst).
