Distributed simulation helpers
==============================

Configure communication, partition a distributed structure and work with rank-local state.

turbomace.domain_decomposition.comm
-----------------------------------

.. currentmodule:: turbomace.domain_decomposition.comm

.. autofunction:: connect_timeout

.. autofunction:: cpu_ranks

turbomace.domain_decomposition.constraints
------------------------------------------

.. currentmodule:: turbomace.domain_decomposition.constraints

.. autoclass:: DomainConstraints
   :members:

.. autofunction:: constraint_structure

.. autofunction:: domain_constraints

turbomace.domain_decomposition.execution
----------------------------------------

.. currentmodule:: turbomace.domain_decomposition.execution

.. py:data:: GATHER_AUTO_ATOMS

   Atom-count threshold for gathering distributed structures automatically.

.. py:data:: CPU_MIN_ATOMS_PER_RANK

   Below this average number of atoms per CPU rank, rank zero warns that a single process may run faster.

.. py:data:: ENSEMBLE_FILE

   Name of the ensemble checkpoint file.

.. autofunction:: setup

.. autoclass:: SkinRule
   :members:

.. autoclass:: RunawayStep
   :members:

.. autofunction:: gather_rows

.. autofunction:: unwrapped

   Return unwrapped local Cartesian positions using each atom’s periodic image and the domain cell.

.. autofunction:: want_gather

   Resolve the gather setting to a Boolean. In automatic mode, gather when the total atom count is at most :data:`GATHER_AUTO_ATOMS`.

.. autofunction:: read_checkpoint_ensemble

turbomace.domain_decomposition.grid
-----------------------------------

.. currentmodule:: turbomace.domain_decomposition.grid

.. autofunction:: balanced_cuts

turbomace.domain_decomposition.md
---------------------------------

.. currentmodule:: turbomace.domain_decomposition.md

.. autoclass:: CellRejected
   :members:

turbomace.domain_decomposition.relax
------------------------------------

.. currentmodule:: turbomace.domain_decomposition.relax

.. py:data:: DOMAIN_OPTIMIZERS

   Optimizer classes supported by domain-decomposed relaxation.

.. autoclass:: DistLayout
   :members:

.. autofunction:: split_rows

.. autofunction:: join_rows

turbomace.domain_decomposition.driver
-------------------------------------

.. currentmodule:: turbomace.domain_decomposition.driver

.. autofunction:: check_ids

turbomace.domain_decomposition.shm
----------------------------------

.. currentmodule:: turbomace.domain_decomposition.shm

.. autofunction:: shm_wanted

.. autoclass:: ShmHalo
   :members:

turbomace.domain_decomposition.system
-------------------------------------

.. currentmodule:: turbomace.domain_decomposition.system

.. autofunction:: write_meta
