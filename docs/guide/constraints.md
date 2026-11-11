# Constraints and restraints

Both batched drivers, {class}`turbomace.relax.Relaxation` and {class}`turbomace.md.MD`, take a `constraints=`
argument. Use it to fix atoms, keep atoms on lines or planes, hold bond lengths, angles and dihedrals, keep
the space group in a relaxation, or add springs and constant pulling forces. Constraints that ASE structures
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

The constraint classes live in {mod}`turbomace.constraints` and are also importable from `turbomace.md` and
`turbomace.relax`. A constraint object is plain configuration: it is checked when you create it (repeated
indices, zero vectors and negative spring constants raise `ValueError`), and checked against each structure
(indices in range) when a run starts. Its `repr` is the constructor call, and `to_dict()` /
`Constraint.from_dict()` round-trip it.

Many structures with different constraint lists run together in one batch on the device, as unconstrained
structures do.

## Available constraints

| Class | What it does | Degrees of freedom removed | `relax` | `md` |
| --- | --- | --- | --- | --- |
| `FixAtoms(indices=None, mask=None)` | Atoms do not move (zero force and velocity). | 3 per atom | yes, also with a variable cell | yes |
| `FixCartesian(indices, mask=(True, True, True))` | Fix the Cartesian components marked `True` for the listed atoms. | 1 per fixed component | yes | yes |
| `FixedLine(indices, direction)` | Atoms move only along `direction` through their starting positions. | 2 per atom | yes | yes |
| `FixedPlane(indices, direction)` | Atoms move only in the plane with normal `direction`. | 1 per atom | yes | yes |
| `FixCom()` | The centre of mass stays where it is. | 3 | yes, also with a variable cell | yes |
| `FixBondLengths(pairs, bondlengths=None, tolerance=1e-10, maxiter=500)` | Rigid bonds (SHAKE/RATTLE in MD), for example rigid water. Lengths default to the starting ones. | 1 per pair | yes | yes |
| `FixInternals(bonds=, angles_deg=, dihedrals_deg=, bondcombos=, ...)` | Fix bond lengths, angles, dihedrals and linear combinations of bond lengths, with ASE's argument layout. | 1 per coordinate | yes | yes |
| `FixSymmetry(symprec=0.01, adjust_positions=True, adjust_cell=True)` | Keep the space group of the starting structure (forces, steps and the cell are symmetrised). | | yes, also with a variable cell | no |
| `Hookean(a1, a2, k, rt=0.0)` | A spring pulling atom `a1` towards atom `a2` or a point `a2` (3 floats) when their distance exceeds `rt`; energy `k (d - rt)^2 / 2`. | none (adds energy) | yes | yes |
| `ExternalForce(a1, a2, f_ext)` | A constant force `f_ext` pulling atoms `a1` and `a2` apart (negative pushes them together). | none (adds energy) | yes | yes |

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
directions. A structure that is only nearly symmetric keeps its asymmetric part unchanged.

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

## What is not supported

These combinations raise `NotImplementedError` before a run starts:

| Combination | What to do instead |
| --- | --- |
| Any constraint with a barostat (`MD(..., ensemble=NPT(...)).run(...)`) | Equilibrate the cell first, then run NVT with the constraints. |
| Any constraint with `domains=` (one structure over many GPUs) | Pass `constraints=[]` if the structure carries ASE constraints you do not need. |
| `FixSymmetry` in `md` | Use it in `relax` only. |
| A variable-cell relaxation (`ExpCell`, `FrechetCell`, ...) with anything other than `FixAtoms`, `FixCom` or `FixSymmetry` | Use `cell=NoCell()`. |

`Hookean` and `ExternalForce` forces are not in the virial, which is why they cannot be combined with a
changing cell.

When several constraint types act on the same atoms (a bond whose atom also sits in a fixed plane), the
projections are applied in turn until they agree; incompatible constraints that never agree produce a
`RuntimeWarning`.
