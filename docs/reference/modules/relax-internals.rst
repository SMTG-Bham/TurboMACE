Relaxation and constraint helpers
=================================

Work with cell updates, optimizer state and constraints on batched structures.

turbomace.constraints.batch
---------------------------

.. currentmodule:: turbomace.constraints.batch

.. autofunction:: is_per_structure

.. autofunction:: bind_all

.. py:data:: SYMMETRY_DOF_MAX_ATOMS

   Atom-count limit for the dense rank calculation when symmetry and other constraints are combined.

.. autofunction:: removed_dof

.. autofunction:: anchors

   Return whether any bound constraint anchors the structure.

.. autofunction:: fixes_com

   Return whether a bound constraint fixes the centre of mass.

.. autofunction:: free_translations

turbomace.constraints.symmetry
------------------------------

.. currentmodule:: turbomace.constraints.symmetry

.. autofunction:: annotate

turbomace.relax.cell
--------------------

.. currentmodule:: turbomace.relax.cell

.. py:data:: EXPM_SQUARINGS

   Number of squarings in the cell matrix exponential.

.. py:data:: EXPM_DEGREE

   Taylor polynomial degree used for the cell matrix exponential.

.. py:data:: MAX_LOG_STRAIN

   Clamp on individual log-strain components.

.. py:data:: VOLUME_RANGE

   Allowed volume relative to the starting cell volume.

.. autofunction:: expm

.. autofunction:: frechet_basis

.. autofunction:: det33

.. autofunction:: inv33

.. autofunction:: cell_gradient

turbomace.relax.driver
----------------------

.. currentmodule:: turbomace.relax.driver

.. py:data:: LOOKAHEAD

   Maximum number of queued structures examined after one does not fit in a batch.

.. py:data:: BFGS_BUDGET

   Memory budget in bytes for padded inverse Hessians in a relaxation batch.

.. py:data:: DEFAULT_OPTIMIZER

   Optimizer supplied by the relaxation driver when none is specified.

.. py:data:: DEFAULT_CELL

   Cell filter supplied by the relaxation driver when none is specified.

.. py:data:: MPS_STATE_ATOMS

   Atom-count threshold used for automatic Metal state placement.

.. py:data:: MPS_STATE_ATOMS_DENSE

   Atom-count threshold for Metal state placement with a dense optimizer.

turbomace.relax.filters
-----------------------

.. currentmodule:: turbomace.relax.filters

.. py:data:: MAX_DEFORMATION

   Clamp on individual components of the linear cell deformation relative to the identity.

.. py:data:: VOLUME_NEWTON_STEPS

   Number of Newton iterations for restoring unit determinant in a constant-volume cell step.

.. autofunction:: as_cell_filter

   Return the supplied cell filter. An unsupported object raises ``ValueError``.

turbomace.relax.optimizers
--------------------------

.. currentmodule:: turbomace.relax.optimizers

.. py:data:: OPTIMIZERS

   Registered string names for optimizer selection.

.. py:data:: CURVATURE_EPS

   Threshold used in curvature checks for optimizer updates.

.. autoclass:: Layout
   :members:

.. autofunction:: cap_norm

.. autofunction:: cap_rows

.. autofunction:: cell_row_mask

.. py:data:: GPA_PER_EV_A3

   Conversion factor from eV per cubic angstrom to GPa.

.. autofunction:: make_optimizer

turbomace.relax.gpmin
---------------------

.. currentmodule:: turbomace.relax.gpmin

.. py:data:: GPMIN_BUDGET

   GPMin memory budget, in bytes, for kernel matrices per step.

turbomace.relax.precon
----------------------

.. currentmodule:: turbomace.relax.precon

.. autofunction:: as_preconditioner

   Return a copy of a preconditioner or construct one from its serialized dictionary.

turbomace.relax.hessian
-----------------------

.. currentmodule:: turbomace.relax.hessian

.. py:data:: SUBSPACE_MIN_ROWS

   Minimum matrix dimension for a subspace step. Smaller matrices are diagonalised directly.
