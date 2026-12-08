turbomace.domain_decomposition
==============================

One periodic structure over many GPUs (:doc:`../../guide/large-systems`). Most runs only need
``MD(..., domains=...).run(...)`` or ``Relaxation(..., domains=...).run(...)`` and :func:`init_from_slurm`.

See :doc:`domain-internals` for lower-level operations.

.. contents:: On this page
   :local:
   :depth: 1

.. automodule:: turbomace.domain_decomposition
   :no-members:

Start and resume distributed dynamics
-------------------------------------

.. autofunction:: init_from_slurm

.. autofunction:: run_md

.. autofunction:: checkpoint

.. autofunction:: restart

Domain grids and communication
------------------------------

.. autofunction:: choose_grid

.. autoclass:: Grid

.. autoclass:: Comm

.. autoclass:: DomainSystem

.. autoclass:: DistributedAtoms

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
