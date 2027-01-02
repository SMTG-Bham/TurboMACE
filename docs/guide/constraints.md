# Constraints and restraints

`MD` and `Relaxation` read supported ASE constraints from each input structure by default. Here the bottom copper layer stays in place while the upper layers and an adsorbed oxygen relax. The model must support Cu and O.

```python
from ase.build import add_adsorbate, fcc111
from ase.constraints import FixAtoms
from turbomace.relax import NoCell, Relaxation

slab = fcc111("Cu", size=(3, 3, 3), vacuum=10)
add_adsorbate(slab, "O", height=1.5, position="fcc")
bottom = [atom.index for atom in slab if atom.tag == 3]
slab.set_constraint(FixAtoms(indices=bottom))

result = Relaxation("model.tmace", cell=NoCell()).run(slab, fmax=0.02)
print(result.converged, result.energy)
```

## Assign constraints to a batch

| Driver argument | Which atoms it affects |
| --- | --- |
| `constraints="auto"` | Converts each structure’s own ASE constraints. An unrecognised type raises `ValueError`. |
| `constraints=[]` or `None` | Ignores constraints carried by the input structures. |
| `constraints=[fix]` | Uses the same TurboMACE constraint on every structure, with local atom indices. |
| `constraints=[[fix], []]` | Constrains only the first of two structures. |

Import native constraints from `turbomace.constraints`. `FixCartesian`, `FixedLine` and `FixedPlane` restrict components of a displacement. `FixCom` fixes the centre of mass. `FixInternals` fixes bonds, angles, dihedrals or bond combinations. `FixSymmetry` preserves the initial space group. `Hookean` and `ExternalForce` add a restraint energy that contributes to the reported potential.

## Rigid water in MD

Fix all three pair distances to hold the starting geometry of an isolated water molecule. The solver uses SHAKE/RATTLE, and the thermostat accounts for the constrained degrees of freedom.

Each connected group of up to 32 bonds or internal coordinates is solved together, all groups of a batch in one loop on the CPU and one or two kernels on CUDA. A Newton update restores the lengths along the original bond directions, and a single linear solve projects the velocities. Atoms held by `FixAtoms` have zero weight. Larger groups, singular systems and corrections that still exceed the tolerance after the Newton updates use iterative sweeps. A warning means the sweeps also missed the tolerance. On CUDA it comes at the end of the run. Check the timestep and the compatibility of the constrained distances.

```python
from ase.build import molecule
from turbomace.constraints import FixBondLengths
from turbomace.md import MD

water = molecule("H2O")
bonds = FixBondLengths([(0, 1), (0, 2), (1, 2)])
result = MD("water.tmace", constraints=[bonds], timestep=1.0).run(
    water, temperature=300, steps=500,
)
```

## With a variable cell

Position constraints act on the displacement after the atoms move with the cell. Thus a fixed atom follows the cell deformation. Pair restraints contribute to the virial. So do fixed bonds and internal coordinates in MD with a barostat, with the force of a bond on an atom that `FixAtoms` holds. A spring to a fixed point cannot be used with a barostat. `StrainCell` excludes bond and internal-coordinate constraints. In a variable-cell relaxation across domains, supported constraints are `FixAtoms`, `FixCom` and `FixSymmetry`.

[Path-integral molecular dynamics](pimd.md) has its own constraint support. See the [constraints API](../reference/modules/constraints.rst) for constructor arguments and tolerances.

## Preserve a crystal symmetry

Use `symmetrize(atoms, symprec=0.01)` from `turbomace.constraints` before applying `FixSymmetry`
to a nearly symmetric cell. Check the returned structure and space group first. The constraint
projects forces and motion onto the symmetric directions and leaves any initial distortion in place.
The search matches atoms modulo lattice vectors. If only some operations pass the tolerance,
it tightens the tolerance until the operations form a group. This can give a subgroup with more
free coordinates. When moving atoms onto ideal sites, `symmetrize` can also restore missing
products within 1.25 times the position tolerance when a majority already match.
Supplied fractional operations must include the identity and every product exactly once
modulo lattice translations.

## Repartition hydrogen masses

To study longer timesteps, `turbomace.md.repartition_masses(water, hydrogen_mass=3.024)` makes a copy that transfers mass from bonded heavy atoms to hydrogen. Apply `FixBondLengths(hydrogen_bonds(system))` to that copy after importing `hydrogen_bonds` from `turbomace.constraints`. Inspect the bond pairs and test energy drift as the timestep increases. Repartitioning preserves total mass and changes dynamical observables such as diffusion and spectra.
