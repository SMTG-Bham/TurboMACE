# Constraints and restraints

Both batched drivers, {class}`turbomace.relax.Relaxation` and {class}`turbomace.md.MD`, take a `constraints=`
argument. Use it to fix atoms, keep atoms on lines or planes, hold bond lengths, angles and dihedrals, keep
the space group in MD or a relaxation, or add springs and constant pulling forces. Constraints that ASE structures
already carry are converted for you.

The examples on this page assume a model file `model.tmace` that covers the elements used (for example
MACE-MP-0 or MACE-OMAT-0, exported as in {doc}`export`), and that ASE is installed.

## Fix the bottom of a slab

```python
from ase.build import add_adsorbate, fcc111
from ase.constraints import FixAtoms as AseFixAtoms

import turbomace as tm
from turbomace.relax import FIRE, NoCell, Relaxation

model = tm.load("model.tmace")                      # or device="cuda"
slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0)
add_adsorbate(slab, "O", height=1.5, position="fcc")
bottom = [a.index for a in slab if a.tag == 3]      # the lowest layer
slab.set_constraint(AseFixAtoms(indices=bottom))    # an ordinary ASE constraint

r = Relaxation(model, optimizer=FIRE(), cell=NoCell()).run(slab, fmax=0.02)
print(r.converged, r.energy)
print(abs(r.atoms.positions[bottom] - slab.positions[bottom]).max())   # 0.0
```

The default `constraints="auto"` reads each structure's `atoms.constraints` and converts it to the
TurboMACE equivalent. You can also pass TurboMACE constraint objects yourself, which leaves the structures
untouched:

```python
from turbomace.constraints import FixAtoms

slab.set_constraint()                                # no ASE constraint
r = Relaxation(model, cell=NoCell(), constraints=[FixAtoms(indices=bottom)]).run(slab)
```

## How the argument works

| `constraints=` | Meaning |
| --- | --- |
| `"auto"` (default) | Convert each structure's `atoms.constraints`. An ASE constraint without an exact equivalent raises `ValueError`. |
| `None` or `[]` | No constraints; any ASE constraints on the structures are ignored. |
| a list of constraints | The same constraints for every structure. Atom indices refer to each structure's own atoms. |
| a list of lists | One list (or `None`) per structure, in input order. |

Import constraint classes from {mod}`turbomace.constraints`; the drivers also re-export most of them
(`FixSymmetry` is not re-exported by `turbomace.md`). A constraint object is plain configuration: it is checked when you create it (repeated
indices, zero vectors and negative spring constants raise `ValueError`), and checked against each structure
(indices in range) when a run starts. Its `repr` is the constructor call, and `to_dict()` /
`Constraint.from_dict()` round-trip it.

Many structures with different constraint lists run together in one batch on the device, as unconstrained
structures do.

Support also depends on the cell filter, barostat and execution mode; check
[unsupported combinations](#what-is-not-supported) when combining them.

## Available constraints

| Class | What it does | Degrees of freedom removed | `Relaxation` | `MD` |
| --- | --- | --- | --- | --- |
| `FixAtoms(indices=None, mask=None)` | Atoms do not move (zero force and velocity). | 3 per atom | yes, also with a variable cell | yes |
| `FixCartesian(indices, mask=(True, True, True))` | Fix the Cartesian components marked `True` for the listed atoms. | 1 per fixed component | yes, also with a variable cell | yes |
| `FixedLine(indices, direction)` | Atoms move only along `direction` through their starting positions. | 2 per atom | yes, also with a variable cell | yes |
| `FixedPlane(indices, direction)` | Atoms move only in the plane with normal `direction`. | 1 per atom | yes, also with a variable cell | yes |
| `FixCom()` | The centre of mass stays where it is. | 3 | yes, also with a variable cell | yes |
| `FixBondLengths(pairs, bondlengths=None, tolerance=1e-10, maxiter=500)` | Rigid bonds (SHAKE/RATTLE in MD), for example rigid water. Lengths default to the starting ones. | 1 per pair | yes, also with a variable cell (not `StrainCell`) | yes |
| `FixInternals(bonds=, angles_deg=, dihedrals_deg=, bondcombos=, ...)` | Fix bond lengths, angles, dihedrals and linear combinations of bond lengths, with ASE's argument layout. | 1 per coordinate | yes, also with a variable cell (not `StrainCell`) | yes |
| `FixSymmetry(symprec=0.01, adjust_positions=True, adjust_cell=True, angle_tolerance=None, rotations=None, translations=None)` | Keep the space group of the starting structure (forces, steps, velocities and the cell are symmetrised). | `3n` less the rank of the group average | yes, also with a variable cell | yes, also with a barostat (equal masses within each orbit) |
| `Hookean(a1, a2, k, rt=0.0)` | A spring pulling atom `a1` towards atom `a2` or a point `a2` (3 floats) when their distance exceeds `rt`; energy `k (d - rt)^2 / 2`. | none (adds energy) | yes, also with a variable cell | yes; between two atoms also with a barostat |
| `ExternalForce(a1, a2, f_ext)` | A constant force `f_ext` pulling atoms `a1` and `a2` apart (negative pushes them together). | none (adds energy) | yes, also with a variable cell | yes, also with a barostat |

Units are Angstrom, eV and amu: spring constants in eV/Å², forces in eV/Å, `symprec` and distances in Å,
angles in degrees. Directions are normalised for you. Distances between atoms use the minimum image of the
starting structure in periodic directions.

`Hookean` and `ExternalForce` add their energy to the reported potential energy. `FixBondLengths` and
`FixInternals` iterate until every constraint is within `tolerance`; if `maxiter` sweeps are not enough they
warn once with a `RuntimeWarning`. Constraints must be independent of each other (for example, not four
bonds that over-determine a triangle).

## Examples

### Rigid water in NVT

```python
import numpy as np
from ase.build import molecule

import turbomace as tm
from turbomace.constraints import FixBondLengths
from turbomace.md import NVT, Langevin, MD

model = tm.load("model.tmace")
water = molecule("H2O")
water.center(vacuum=5.0)
water.pbc = True

r = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=1.0, constraints=[FixBondLengths([(0, 1), (0, 2), (1, 2)])]).run(water, temperature=300, steps=500)
pos = r.atoms.positions
print(np.linalg.norm(pos[1] - pos[0]), np.linalg.norm(water.positions[1] - water.positions[0]))
```

The temperature and the thermostats count `3n` minus the constrained degrees of freedom (minus 3 more when
`fix_com=True` and no constraint anchors the structure).

### Larger time steps: rigid X-H bonds and heavier hydrogens

The fastest motions in organic and biological systems are the bonds to hydrogen. Constraining them and moving
mass from each heavy atom onto its hydrogens (hydrogen mass repartitioning: Feenstra, Hess and Berendsen 1999;
Hopkins et al. 2015) lets the time step grow from 0.5 fs to 4 fs (pure water to 5 fs; see the measurements below):

```python
from turbomace.constraints import FixBondLengths, hydrogen_bonds
from turbomace.md import MD, NVT, Bussi, repartition_masses

system = repartition_masses(water_box, hydrogen_mass=3.024)  # a copy; total mass unchanged
rigid = FixBondLengths(hydrogen_bonds(system))                 # every X-H bond
r = MD(model, ensemble=NVT(Bussi(tau=100)), timestep=4.0, constraints=[rigid]).run(system, temperature=300, steps=25000)
```

- `hydrogen_bonds(atoms, scale=1.2)` pairs each hydrogen with its nearest non-hydrogen atom within `scale` times the
  sum of the covalent radii (minimum image across periodic boundaries); H2 and isolated hydrogens get none. A
  hydrogen with several non-hydrogen atoms in range (bridging H as in B2H6, metal hydrides, H on a metal surface)
  is paired with the nearest one and a warning names it: there is no single X-H bond to make rigid there, so check
  those pairs or pass your own list to `FixBondLengths`.
- `FixBondLengths` keeps each pair at its length in the starting structure, so start from a relaxed or
  representative geometry: from a thermal snapshot every X-H bond is frozen at a slightly different length. To
  impose chosen lengths instead, pass them: `FixBondLengths(pairs, bondlengths=[...])`.
- Default equilibrium lengths: `FixBondLengths(*hydrogen_bonds(system, return_lengths=True))` freezes each bond at
  a tabulated length, so the start need not be relaxed. The table (`turbomace.constraints.XH_LENGTHS`, by the element
  of X) holds the AMBER force field's bond parameters (parm99/ff99SB; Cornell et al.,
  J. Am. Chem. Soc. 117, 5179 (1995); Wang, Cieplak and Kollman, J. Comput. Chem. 21, 1049 (2000)): C-H (sp3,
  `CT-HC`/`CT-H1`) 1.090 A, N-H 1.010 A, O-H (hydroxyl, `OH-HO`) 0.960 A, S-H (thiol, `SH-HS`) 1.336 A. One value
  per element: an aromatic C-H (AMBER 1.080 A) and water's O-H (TIP3P 0.9572 A) take the sp3 and hydroxyl values.
  These are force-field lengths, not the minima of the MACE model, so a relaxation first, or the starting
  geometry's lengths (the default without `return_lengths`), give bonds that sit closer to the model's own.
  `lengths={"O": 0.9572}` (element symbol or atomic number of X) overrides the table, and so does
  `bondlengths=` of `FixBondLengths` for single pairs. An X without a tabulated length (B-H, Si-H, P-H, ...) raises
  `ValueError`, unless you give its length or pass `missing="current"` (the pair's length in the structure).
  `hydrogen_bond_lengths(atoms, pairs, lengths=None, missing="error")` gives the lengths of any pair list.
- `repartition_masses(atoms, hydrogen_mass=3.024, scale=1.2)` returns a copy whose bonded hydrogens weigh
  `hydrogen_mass`, the difference taken from their heavy atom. It starts from the current masses (deuterium already
  set is respected), keeps the velocities of a structure that has them (for example the atoms of an earlier run's
  result), and raises if a heavy atom would end up lighter than its hydrogens. `MD(...).run` and `domains=` both
  take the structure's masses. A structure read out of core (`turbomace.domain_decomposition.io.convert`, `read_gro`,
  `read_pdb`) gets per-element masses by default; to carry repartitioned ones, pass them per atom, in file order:
  `read_gro("s.gro", masses=repartitioned.get_masses())` (an array, or the path of a `.npy` file, which is
  memory-mapped), or `convert(source, "s.tmd", masses=array)`. Repartition a representative in-memory copy of the
  structure (or compute the masses by your own pass over the bonds) since `repartition_masses` takes an `ase.Atoms`.
- An explicit `constraints=` list replaces the default `"auto"`, so the structure's own ASE constraints (a
  `FixAtoms` on a slab, say) are dropped unless you add them:
  `constraints=[rigid, *constraints_from_ase(system)]` (`turbomace.constraints.constraints_from_ase`).
- In a batch each structure has its own pairs: pass one list per structure. `FixBondLengths` needs at least one
  pair, so give a structure without X-H bonds an empty list:

  ```python
  per = [[FixBondLengths(p)] if (p := hydrogen_bonds(a)) else [] for a in batch]
  r = MD(model, ensemble=NVT(Bussi(tau=100)), timestep=4.0, constraints=per).run(batch, temperature=300, steps=1000)
  ```
- Static properties do not depend on the masses; dynamical ones (diffusion, spectra) do.
- Keep to 4 fs with organic molecules: repartitioning makes their heavy atoms light (a methyl carbon drops to
  about 6 amu), so their C-C, C=O and C-N stretches get faster; 5 fs blew up with acetamide in water.

Measured on water (216 molecules, MACE-OFF23 small, fp64, one A100, 2 ps per run; #42):

| Time step | Setup | NVE drift (meV/atom/ps) | NVT mean T at 300 K (K) |
| --- | --- | --- | --- |
| 0.5 fs | plain | -0.008 | 307.9 +- 10.4 |
| 2 fs | plain | blows up | |
| 2 fs | heavier H + rigid O-H | -0.0007 | 309.8 +- 12.0 |
| 5 fs | heavier H + rigid O-H | +0.0009 | 304.7 +- 10.4 |

With a peptide group (one acetamide, CH3CONH2, in 207 waters; rigid C-H, N-H and O-H):

| Time step | Setup | NVE drift (meV/atom/ps) | NVT mean T at 300 K (K) |
| --- | --- | --- | --- |
| 0.5 fs | plain | -0.005 | 307.4 +- 11.0 |
| 2 fs | plain | blows up | |
| 2 fs | heavier H + rigid X-H | +0.002 | 311.2 +- 11.7 |
| 3 fs | heavier H + rigid X-H | -0.014 | 302.8 +- 11.8 |
| 4 fs | heavier H + rigid X-H | -0.019 | 304.5 +- 12.1 |
| 5 fs | heavier H + rigid X-H | blows up | |

### Hold a dihedral during a relaxation

```python
from ase.build import molecule

from turbomace.constraints import FixInternals
from turbomace.relax import LBFGS, NoCell, Relaxation

butane = molecule("trans-butane")
butane.center(vacuum=6.0)
# (value, (a, b, c, d)); None keeps the starting value
fix = FixInternals(dihedrals_deg=[(None, (0, 1, 2, 3))])
r = Relaxation(model, optimizer=LBFGS(), cell=NoCell(), constraints=[fix]).run(butane)
print(r.atoms.get_dihedral(0, 1, 2, 3), butane.get_dihedral(0, 1, 2, 3))
```

### Keep the space group while relaxing the cell

```python
from ase.build import bulk

from turbomace.constraints import FixSymmetry
from turbomace.relax import ExpCell, Relaxation

atoms = bulk("Si", "diamond", a=5.5, cubic=True)
r = Relaxation(model, cell=ExpCell(), constraints=[FixSymmetry(symprec=1e-3)]).run(atoms)
print(r.atoms.cell.cellpar())
```

`FixSymmetry` finds the operations itself (no spglib needed) and needs a structure periodic in all three
directions. A structure that is only nearly symmetric keeps its asymmetric part unchanged; move it onto the
exact symmetric structure first with `symmetrize`. `angle_tolerance` (degrees) matches the cell angles as
angles when searching; `rotations` and `translations` (fractional, e.g. from spglib or moyopy, in the
structure's own cell and atom order) give the operations instead of searching. The search lists every
lattice point within the longest cell vector; a cell so thin or skewed that these exceed 2^26 (a needle of
1000 Å by 0.1 Å, say) raises `ValueError: symmetry search: ...` before anything is allocated (#490):
reduce the cell first (`ase.geometry.minkowski_reduce`) or pass the operations.

### Symmetric MD, a fixed-symmetry anneal

```python
from turbomace.constraints import FixSymmetry, space_group, symmetrize
from turbomace.md import NPT, NVT, BerendsenBarostat, Bussi, Langevin, MD
from turbomace.relax import ExpCell, Relaxation

start = symmetrize(atoms, symprec=0.01)          # exact symmetric structure, same cell orientation
fix = FixSymmetry(symprec=0.01)
hot = MD(model, ensemble=NVT(Langevin()), constraints=[fix]).run(start, temperature=1500.0, steps=20000)
# or with the cell free and kept symmetric:
# MD(model, ensemble=NPT(Bussi(), BerendsenBarostat(mode="anisotropic")), constraints=[fix]).run(start)
r = Relaxation(model, cell=ExpCell(), constraints=[fix]).run(hot.atoms)
print(r.symmetry_kept, r.space_group_start, r.space_group_end)
```

In MD the velocities are averaged over the group after every kick and thermostat stage, which is the
mass-weighted projection when the atoms each operation maps onto each other have equal masses (checked:
`ValueError` otherwise). The allowed degrees of freedom are the rank of the group-average projection;
`3n` minus that rank is the number removed. With `fix_com`, the temperature count also subtracts the
translations every rotation keeps (none with an inversion centre). With a barostat the cell's
deformation is averaged over the group too, so the cell keeps its shape class (anisotropic barostats included).

Results of runs with `FixSymmetry` carry `symmetry_kept` (whether the starting operations still map the final
structure within `symprec`) and, when moyopy is installed (`pip install moyopy`, or the `symmetry` extra), `space_group_start` and
`space_group_end` as `(number, symbol)`; `turbomace.constraints.space_group(atoms, symprec)` gives the same
for any structure. Without `FixSymmetry` these fields stay `None`.

### Different constraints per structure

```python
from turbomace.constraints import FixAtoms, Hookean

structures = [slab.copy(), slab.copy(), slab.copy()]
for s in structures:
    s.set_constraint()
per_structure = [
    [FixAtoms(indices=bottom)],
    [FixAtoms(indices=bottom), Hookean(a1=len(slab) - 1, a2=[4.0, 4.0, 14.0], k=5.0)],
    None,                                            # this one is unconstrained
]
results = Relaxation(model, cell=NoCell(), constraints=per_structure).run(structures)
```

`turbomace.MultiGPU` splits per-structure lists together with the structures ({doc}`multi-gpu`).

## Converting ASE constraints

`constraints="auto"` (and {func}`turbomace.constraints.constraints_from_ase`) converts these ASE classes:
`FixAtoms`, `FixCom`, `FixCartesian`, `FixedLine`, `FixedPlane`, `FixBondLength` and `FixBondLengths`,
`FixInternals`, `Hookean` (to an atom or a point, with `rt` set), `ExternalForce` and `FixSymmetry`. Anything
else, including `Hookean` to a plane and filters or constraints without a `todict()`, raises:

```text
ValueError: structure 0: the ASE constraint ... has no unambiguous TurboMACE equivalent; pass
constraints=[] to ignore the structures' constraints or give them explicitly (turbomace.constraints)
```

## With a variable cell

A variable-cell relaxation (`ExpCell`, `FrechetCell`, `UnitCell`) takes every constraint and restraint, and
follows ASE's cell filters (`UnitCellFilter` and `FrechetCellFilter`, ASE 3.29) step for step (#514). Each step
first moves every atom with the cell (ASE's `set_cell(..., scale_atoms=True)`: the atoms keep their fractional
coordinates), then applies the constraints to the rest of the step in Cartesian coordinates, starting from those
scaled positions (ASE's `set_positions`). The forces on the atoms are projected in Cartesian coordinates at the
current cell, as at a fixed cell. What each constraint means under a changing cell:

| Constraint | Under a changing cell |
| --- | --- |
| `FixAtoms` | The atom moves with the cell: its fractional coordinates stay fixed. |
| `FixCom` | The centre of mass moves with the cell (it stays fixed in fractional coordinates). |
| `FixSymmetry` | The cell step and the atoms' steps are symmetrised; the structure keeps its space group. |
| `FixCartesian` | The fixed components do not change in the non-affine part of the step. A fixed `z` still changes when the cell strains along `z`: the atom rides the strain. |
| `FixedLine`, `FixedPlane` | The direction (or the normal) stays the same Cartesian vector, while the line (or plane) moves with the atom's scaled position: the atom rides the strain, then moves along the line or in the plane. |
| `FixBondLengths`, `FixInternals` | The scaling stretches the bonds; the constraint then restores the lengths, angles and dihedrals in Cartesian coordinates (SHAKE from the scaled positions, at the new cell's minimum images). They hold at every step. |
| `Hookean` to a point | The point stays where it is in Cartesian coordinates; the spring adds its force on the atom. |
| `Hookean` between atoms, `ExternalForce` | Their forces act on the atoms as at a fixed cell, and their virial enters the cell force (below). |

**The cell force: the restraints' virial, no constraint term.** As in ASE, no constraint contributes to the cell
force: it comes from the engine's stress and the pressure. For FixCartesian, FixedLine and FixedPlane this makes the
path matter under shear (where an atom ends up depends on how the cell got there), and the line-search optimisers
(`LBFGSLineSearch`, `BFGSLineSearch`), which assume an exact gradient, are not verified with these constraints under
a variable cell.

Unlike ASE, the virial of the atom-pair restraints (`Hookean` between atoms and `ExternalForce`, see "Restraints in
the virial" below) is part of the cell force (#559). Their energy is part of the one being minimised, so the
relaxation minimises the enthalpy including it. A spring to a point has no such virial and adds nothing.
ASE's cell filters leave this virial out, and then a relaxation can run away where the restraints matter for the cell.
Measured on an 8-atom Lennard-Jones argon cell with a stretched spring between two atoms and a pulling force on two
others (`k = 0.5`, `rt = 3`, `f_ext = 0.02`): ASE's `LBFGS` and `BFGS` with `FrechetCellFilter` grew the volume 3
and 1500 times in 2000 steps without converging. TurboMACE converges in 16 L-BFGS steps with `ExpCell`.
`TM_RELAX_RESTRAINT_VIRIAL=0` leaves the virial out, as ASE does, for comparisons with ASE: then TurboMACE's
`LBFGS`, `FIRE` and `BFGS` stop that argon cell as failed at the volume guard.

Checked against ASE 3.29 with the TurboMACE ASE calculator on the same synthetic MACE model, one constraint type at a
time on a 16-atom periodic structure with equal masses (`tests/constraints/test_constraints.py`; the restraints with
`TM_RELAX_RESTRAINT_VIRIAL=0`): steepest descent
takes ASE's steps for every constraint except `FixInternals` (6 steps, 2e-15 Angstrom with `UnitCell` and 5e-13 with
`FrechetCell`, whose `logm`/`expm` round trip adds rounding), and so does BFGS with `UnitCell` (20 steps, 6e-13
Angstrom). BFGS on Lennard-Jones argon reaches ASE's end points with both filters, in the same number of steps and
4e-11 Angstrom apart, except `FrechetCell` with `FixedPlane`, which stopped one step before ASE (6e-5 Angstrom
apart, within the threshold). Differences from ASE that remain, all as at a fixed cell:

- `FixBondLengths`, `FixInternals` and the position steps of `FixCom` use unit weights in a relaxation, where ASE
  weights them by the masses (and shifts the atoms uniformly for `FixCom`), so they take ASE's steps only for equal
  masses; the constrained minimum does not depend on the weights.
- ASE's `FixInternals` also removes the whole structure's rigid translations and rotations from the forces, which
  TurboMACE's does not (in a periodic structure at a given cell a rotation is not a symmetry). Without that
  projection ASE takes TurboMACE's steps to 5e-11 Angstrom; with it the first step already differs by 4e-3 Angstrom
  (reasoned, not measured: the two may then end at different structures).
- ASE applies several constraints on one structure in one pass, TurboMACE alternates the projections until they
  agree (only combinations that share atoms differ), and ASE takes the minimum image of the anchor of a `Hookean`
  spring to a point, TurboMACE the plain difference.

`FixSymmetry` together with a Cartesian-step constraint is symmetrised in Cartesian coordinates with the starting
structure's operations, which is exact while the cell's deformation keeps the symmetry (the default
`adjust_cell=True` symmetrises it).

`StrainCell` moves only the cell (the atoms keep their fractional coordinates, as ASE's `StrainFilter`, which never
applies position constraints). Fixed atoms, components, lines, planes and the centre of mass hold trivially there,
and restraints add their forces and energy; `FixBondLengths` and `FixInternals` are refused, as the strain would
stretch them.

## With a barostat and over many GPUs

Position and bond constraints also work with supported barostats (`MD(model, ensemble=NPT(...), constraints=[...])`). After
each barostat step the positions are moved back onto the constraints by the same rule as a variable-cell
relaxation: the atoms are first scaled with the cell, then the constraints act in Cartesian coordinates on the rest
of the step, so fixed atoms, the centre of mass and the symmetrised displacements hold in the reference frame of
the cell, and bond lengths and internal coordinates hold as they are (SHAKE after the coordinate scaling).
The barostat sees the virial of the bond constraints' forces, so the pressure of rigid molecules is the one of
the constrained system.

At a fixed cell every constraint also works with `domains=` (one structure over many GPUs); changing-cell
restrictions are listed below. Each constraint call gathers the
whole structure's field on every rank (an `N x 3` all-reduce), so bonds may cross domain boundaries; the cost
grows with the structure, not the number of constrained atoms. `TM_DD_CONS_SPARSE=1` (#514, opt-in) exchanges only
the rows of the atoms the constraints touch (`C x 3` instead of `N x 3`; bonds spanning domains and atoms that
change rank are handled the same way, because the rows travel by atom id). It applies when no constraint reads every
atom (not with `FixCom` or `FixSymmetry`), and it is not bit-identical in general (the tolerance of the velocity
projection is relative to the field's root mean square over all rows), so it stays off by default; in the
two-rank tests it gave the same trajectory as the gathered exchange to the last bit. It does not make runs faster:
on two A100 with NCCL one `N x 3` float64 all-reduce takes 0.12 ms at 3000 atoms and 0.42 ms at a million, and
with 8 constrained atoms in 31929 the step took 73.4 ms sparse against 73.7 ms gathered; the time of a constraint
call is the bond solver's own fixed cost (about 5 ms per call with SHAKE/RATTLE), not the exchange
([`constraints_dd.py`, `allreduce_rows.py`](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/main/archive/bench-retired-2026-11/bench/domain), #514). With `DistributedAtoms` input, the structure the
constraints bind to (numbers, masses, positions, cell) is gathered from the ranks once at the start (#430); the
default `"auto"` finds no ASE constraints there, so pass them explicitly.

## What is not supported

| Combination | What to do instead |
| --- | --- |
| `FixBondLengths` or `FixInternals` with `StrainCell` (`NotImplementedError`) | Use `UnitCell`, `ExpCell` or `FrechetCell`, which relax the atoms too. |
| A variable-cell relaxation under `domains=` with `FixCartesian`, `FixedLine`, `FixedPlane`, `FixBondLengths` or `FixInternals` (`NotImplementedError`) | Run on one device; `FixAtoms`, `FixCom` and `FixSymmetry` work there. |
| `FixSymmetry`, or `FixBondLengths` / `FixInternals` together with `FixAtoms`, `FixCartesian`, `FixedLine`, `FixedPlane` or `FixCom`, with `MonteCarloBarostat` or any barostat with `molecular=True` (`NotImplementedError`); bond constraints with those and `domains=` | Use another barostat, or atomic scaling (`molecular=False`). |
| `molecular=True` without `FixBondLengths` / `FixInternals` (`ValueError`), `Melchionna(molecular=True)` (`NotImplementedError`) | Leave `molecular` off. |
| `FixSymmetry` with anisotropic `LangevinPiston` or masked `Melchionna` (`NotImplementedError`), or with `MaskedMTK` whose mask the space group does not leave invariant (`ValueError`) | Use `CRescale`, `BerendsenBarostat`, `MTK`, a `MaskedMTK` mask the group maps onto itself, or an isotropic barostat. |
| A `Hookean` spring to a point with any barostat (`NotImplementedError`) | Spring two atoms instead: the point does not move with the cell, so the spring has no well-defined virial. |
| `Hookean` or `ExternalForce` with a barostat or a variable cell under `domains=` (`NotImplementedError`) | Run on one device. |
| `FixSymmetry` in MD with unequal masses on atoms its operations swap (`ValueError`) | Give those atoms equal masses, or lower the symmetry. |

**Restraints in the virial (#514).** A spring between two atoms and `ExternalForce` depend on the atoms' separation
`r`, so a homogeneous strain changes their energy: their virial `dE/d eps_ab = -f_a r_b` (`f` the force on the first
atom) is added to the engine's, which is what the barostats read and what the variable-cell relaxation turns into
its cell forces and stress (ASE's cell filters leave it out; `TM_RELAX_RESTRAINT_VIRIAL=0` does too, see "With a
variable cell"). A spring to
a point has no such virial (the point stays where it is while the cell changes, so the result would depend on the
origin), hence its refusal with a barostat.

**`MonteCarloBarostat` with constraints.** The volume move scales every atom, with its cell, about the origin, so
fixed atoms, components, lines, planes and the centre of mass keep their place in the reference frame of the cell
(lines and planes scale with it) and no projection is needed. `N` in the acceptance rule
`w = U' - U + P dV - (N + 1) kT ln(V'/V)` becomes the number of position degrees of freedom the constraints leave,
over three: `(3 n - removed) / 3`, each free Cartesian coordinate scaling with `V^(1/3)` and each fixed one not at
all. The restraints' energy is part of `U` and `U'`. Check: an ideal gas with three fixed atoms, an atom in a plane
or on a line, a fixed component or a fixed centre of mass samples a Gamma distribution of shape
`(3 n - removed) / 3 + 1`. With bond-length and internal-coordinate constraints (rigid water, X-H bonds) the move
is molecular (#514): it scales the centre of mass of every bonded cluster, made whole along its bonds, and carries
the cluster's atoms rigidly with it, so the bonds keep their lengths exactly, and `N` is the number of scaled
centres, the clusters plus the atoms in none. Check: an ideal gas of rigid dimers (alone or with free atoms)
samples a Gamma distribution of shape `clusters + free atoms + 1`. These constraints combine with atom-pair
restraints but not with fixed atoms, lines, planes or `FixCom` (a fixed atom inside a moving cluster has no
meaning), and not with `domains=`. `FixSymmetry` is refused (not tested with the move).

**Molecular scaling for the time-stepping barostats (`molecular=True`, #514).** `CRescale`, `BerendsenBarostat`,
`LangevinPiston`, `MTK`, `IsotropicMTK` and `MaskedMTK` scale every atom with the cell by default and add the
virial of the bond constraints' forces (SHAKE after the scaling). With `molecular=True` they act on the same centres
as the Monte-Carlo move: the centre of mass of every cluster held by `FixBondLengths` or `FixInternals`, made whole
along its bonds, scales by the cell deformation `M` (`R <- R M`) and the atoms move rigidly with it, so bond lengths
and internal coordinates are exact after every cell move; atoms in no cluster scale on their own. Velocities follow:
only each cluster's centre-of-mass velocity is multiplied (`V <- V M^-1` for `CRescale`, the friction of `MTK`, the
drift term of the piston), its internal motion is not. The pressure is the molecular one,
`P V = 2 K_com - W_mol`, with `K_com = sum m V V^T / 2` over the centres' velocities and
`W_mol = W_engine + sum_i f_i (x) (x_i - R_i)`, the engine's atomic virial corrected by the intramolecular part of
the physical forces; the bond constraints' own virial drops out (the constraint forces cancel inside a molecule), and
so does the SHAKE-step virial. The logged pressure and stress use it too. `N_f` of the MTK mass and friction, and `N` of
the piston force `(N kT - tr W / 3)/V - P`, count the centres: `3 (clusters + free atoms)` less the translations the
run removes. Checks (`tests/md/test_md_molecular_barostats.py`): an ideal gas of rigid dimers has the volume statistics
of the same number of free atoms for every barostat, the piston samples the exact Gamma law of shape
`(3 centres - 3)/3 + 1`, and interacting rigid dimers (Lennard-Jones argon, nearest-neighbour pairs bonded) have the
same mean volume with atomic and molecular scaling; `W_mol` is the finite-difference derivative of the energy
under the rigid-molecule strain (`tests/constraints/test_constraints_molecular.py`).

It needs bond constraints (`ValueError` without), is refused with `domains=`, fixed atoms, components, lines, planes,
`FixCom` and `FixSymmetry` (`NotImplementedError`, as for `MonteCarloBarostat`), and `Melchionna(molecular=True)` raises
`NotImplementedError`. The anisotropic `LangevinPiston` and masked `Melchionna` stay refused with `FixSymmetry`: that is
a decision, not a to-do. The default (`molecular=False`) is unchanged to the last bit.

**`FixSymmetry` with a masked barostat.** `FixSymmetry` averages the cell deformation over the space group after
every barostat move. `MaskedMTK` works with it when the group maps every fluctuating cell axis onto a fluctuating one
(up to sign): the strain subspace of the mask is then invariant, the averaged deformation is the barostat's own and
its momenta stay symmetric (for example `mask=(False, False, True)` with a 4-fold axis along `z`, or
`(True, True, False)` where the axis exchanges `x` and `y`; `(True, False, False)` there raises `ValueError`).
Anisotropic `LangevinPiston` (per-length noise whose average over the group changes its variance, so the sampled
ensemble is unclear) and masked `Melchionna` (its mask is in the triangular frame of the cell, whose strain is not
symmetric) stay refused. Use `CRescale`, `BerendsenBarostat`, `MTK`, an isotropic barostat or `Melchionna` without
a mask instead.

When several constraint types act on the same atoms (a bond whose atom also sits in a fixed plane), the
projections are applied in turn until they agree; incompatible constraints that never agree produce a
`RuntimeWarning`.
