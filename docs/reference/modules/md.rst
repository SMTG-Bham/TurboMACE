turbomace.md
============

Batched molecular dynamics (:doc:`../../guide/md`). The constraint classes that this package re-exports are
documented in :doc:`constraints`.

See :doc:`md-internals` for lower-level operations.

.. automodule:: turbomace.md
   :members:
   :exclude-members: Constraint, ExternalForce, FixAtoms, FixBondLengths, FixCartesian, FixCom, FixInternals,
                     FixedLine, FixedPlane, Hookean
   :show-inheritance:

.. currentmodule:: turbomace.md

.. py:data:: LOG_DTYPE

   NumPy record layout for a standard MD log. Optional observables add fields.
