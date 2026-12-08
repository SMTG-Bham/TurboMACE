turbomace.domain_decomposition
==============================

One periodic structure over many GPUs (:doc:`../../guide/large-systems`). Most runs only need
``MD(..., domains=...).run(...)`` or ``Relaxation(..., domains=...).run(...)`` and :func:`init_from_slurm`.

See :doc:`domain-internals` for lower-level operations.

.. automodule:: turbomace.domain_decomposition
   :members:
   :show-inheritance:

.. autofunction:: turbomace.domain_decomposition.run_md

.. currentmodule:: turbomace.domain_decomposition

.. py:data:: DIRECTIONS

   The 26 integer offsets to neighbouring domains in the three-dimensional grid.

Structure files
---------------

.. automodule:: turbomace.domain_decomposition.io
   :members:

Trajectories
------------

.. automodule:: turbomace.domain_decomposition.traj
   :members:
