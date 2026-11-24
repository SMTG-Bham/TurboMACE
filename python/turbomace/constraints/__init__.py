"""Constraints and restraints for :class:`turbomace.md.MD` and :class:`turbomace.relax.Relaxation` (#45).

A constraint is configuration (its constructor arguments, validated, with a ``repr`` that is the constructor call and
``to_dict`` / :meth:`Constraint.from_dict`); the data it needs from a structure (atom indices checked against its
size, bond lengths, space-group operations) is taken when a run starts (:meth:`Constraint.bind`), and the constraints
of every structure of a batch are packed into device tensors (:class:`BatchConstraints`), so many structures with
different constraint lists run together without host synchronisation (except the convergence checks of the
iterative bond solvers).

Both drivers use the same four operations, all batched over the structures:

* ``add_forces``: restraint forces and energies (:class:`Hookean`, :class:`ExternalForce`);
* ``project``: project a displacement-like field (velocities, steps, forces divided by the metric) onto the
  constraint's tangent space, orthogonally in the metric ``w`` (the inverse masses in MD, so the projection removes
  exactly the constraint forces; ones in a relaxation);
* ``adjust_positions``: move new positions back onto the constraint surface from the old ones (SHAKE for bond
  lengths, a projection of the displacement for the linear constraints);
* ``cell``: symmetrise a cell gradient or step (:class:`FixSymmetry`).

Methods, from the papers:

* holonomic bond constraints in velocity Verlet: RATTLE, H. C. Andersen, J. Comput. Phys. 52, 24 (1983), eqs. 2.4-2.9
  (positions, with the SHAKE iteration of J.-P. Ryckaert, G. Ciccotti and H. J. C. Berendsen, J. Comput. Phys. 23,
  327 (1977), eqs. 11-13 and the iterative scheme of their Sec. 4) and eqs. 2.10-2.12 (velocities). The pairs are
  processed colour by colour (no atom twice in a colour), which is the sequential SHAKE sweep run in parallel;
* constrained Langevin dynamics: the noise step followed by the velocity projection, as in the geodesic BAOAB scheme of
  B. Leimkuhler and C. Matthews, Proc. R. Soc. A 472, 20160138 (2016), Sec. 3;
* :class:`FixSymmetry`: forces, displacements and the cell gradient averaged over the space group,
  ``f'_i = (1/|G|) sum_g Q_g^T f_{g(i)}``, the Reynolds (group-average) projector onto the invariant subspace
  (e.g. M. Hamermesh, Group Theory and its Application to Physical Problems, Addison-Wesley 1962, Sec. 3-4). The
  operations are found here (:func:`find_symmetry`), without spglib.

Units: Angstrom, eV, amu; spring constants in eV/Angstrom^2, external forces in eV/Angstrom, ``symprec`` in Angstrom.

Modules: :mod:`.base` (:class:`Constraint`, the class registry, shared argument checks), :mod:`.atoms` (constraints
on single atoms and the restraints), :mod:`.bonds` (:class:`FixBondLengths`), :mod:`.internals`
(:class:`FixInternals`), :mod:`.symmetry` (:class:`FixSymmetry`, :func:`find_symmetry`), :mod:`.ase`
(:func:`constraints_from_ase`) and :mod:`.batch` (:class:`BatchConstraints` and the drivers' ``constraints``
argument). Every module is imported here: a class registers itself (for :meth:`Constraint.from_dict`) when it is
defined.
"""

from .ase import constraints_from_ase
from .atoms import ExternalForce, FixAtoms, FixCartesian, FixCom, FixedLine, FixedPlane, Hookean
from .base import Constraint
from .batch import BatchConstraints, per_structure
from .batch import anchors, bind_all, fixes_com, free_translations, is_per_structure, removed_dof  # noqa: F401 - used by the drivers
from .bonds import FixBondLengths
from .hydrogens import XH_LENGTHS, hydrogen_bond_lengths, hydrogen_bonds
from .internals import FixInternals, internal_coordinate
from .symmetry import FixSymmetry, find_symmetry, space_group, symmetrize
from .symmetry import annotate as annotate_symmetry  # noqa: F401 - used by the drivers

__all__ = ["BatchConstraints", "Constraint", "ExternalForce", "FixAtoms", "FixBondLengths", "FixCartesian", "FixCom",
           "FixInternals", "FixSymmetry", "FixedLine", "FixedPlane", "Hookean", "XH_LENGTHS", "constraints_from_ase", "find_symmetry",
           "hydrogen_bond_lengths", "hydrogen_bonds", "internal_coordinate", "per_structure", "space_group", "symmetrize"]
