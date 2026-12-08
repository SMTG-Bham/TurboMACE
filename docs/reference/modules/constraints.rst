turbomace.constraints
=====================

Constraints and restraints for :class:`turbomace.relax.Relaxation` and :class:`turbomace.md.MD`
(:doc:`../../guide/constraints`). The same classes are importable from ``turbomace.relax`` and
``turbomace.md``.

.. contents:: On this page
   :local:
   :depth: 1

.. automodule:: turbomace.constraints
   :no-members:

Atomic motion and centre of mass
--------------------------------

.. autoclass:: FixAtoms

.. autoclass:: FixCartesian

.. autoclass:: FixedLine

.. autoclass:: FixedPlane

.. autoclass:: FixCom

Bonds and internal coordinates
------------------------------

.. autoclass:: FixBondLengths

.. autoclass:: FixInternals

.. autofunction:: internal_coordinate

.. autofunction:: hydrogen_bonds

.. autofunction:: hydrogen_bond_lengths

.. py:data:: XH_LENGTHS

   Default X–H bond lengths in angstroms, keyed by the symbol of the heavy atom.

Crystal symmetry
----------------

.. autoclass:: FixSymmetry

.. autofunction:: find_symmetry

.. autofunction:: space_group

.. autofunction:: symmetrize

Restraints and external forces
------------------------------

.. autoclass:: Hookean

.. autoclass:: ExternalForce

ASE conversion and batching
---------------------------

.. autofunction:: constraints_from_ase

.. autofunction:: per_structure

.. autoclass:: BatchConstraints

.. autoclass:: Constraint
