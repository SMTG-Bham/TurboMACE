Path-integral logs and checkpoints
==================================

Inspect log layouts, validate a run configuration and read or write checkpoint files.

turbomace.pimd.checkpoint
-------------------------

.. currentmodule:: turbomace.pimd.checkpoint

.. py:data:: SCHEMA

   Schema identifier stored in checkpoint metadata.

.. py:data:: VERSION

   Version of the checkpoint file format.

.. autofunction:: latest

.. autofunction:: load

.. autofunction:: read_meta

.. autofunction:: save

.. autofunction:: truncate_outputs

.. autofunction:: driver_record

turbomace.pimd.config
---------------------

.. currentmodule:: turbomace.pimd.config

.. autofunction:: dispersion_identity

.. py:data:: CONFIG_SCHEMA

   Schema identifier for a serialized run configuration.

.. py:data:: CONFIG_VERSION

   Version of the run configuration format.

.. autoclass:: PIMDConfig
   :members:

.. autofunction:: array_digest

.. autofunction:: model_identity

turbomace.pimd.driver
---------------------

.. currentmodule:: turbomace.pimd.driver

.. py:data:: RESTORED_BIAS_RTOL

   Relative tolerance for comparing the restored bias energy with its checkpoint value.
   The scale is the larger of one and the absolute saved energy.

.. py:data:: TI_MIN_SAMPLE_FRACTION

   Effective sample fraction below which Takahashi–Imada reweighting issues a warning.

.. py:data:: LOG_SC_DTYPE

   NumPy record dtype for the Suzuki–Chin log, including thermodynamic potential and operator kinetic energy.

.. py:data:: PIMD_AUTO_SKIN

   Automatic PIMD neighbour-list skin in angstroms, for runs whose calls read the whole list.

.. py:data:: PATH_INTEGRALS

   Path-integral factorizations accepted by the driver.

.. autofunction:: fixed_coordinates

.. autofunction:: com_fixed

.. py:data:: RUNAWAY_FORCE

   Bead force threshold in eV/Å for stopping a runaway walker.

.. py:data:: SYNC_DEFAULT

   Default maximum step count between host synchronizations by device.

.. py:data:: LOG_NPT_DTYPE

   NumPy record dtype for a constant-pressure PIMD log, including stress and volume.

.. py:data:: LOG_STRESS_DTYPE

   NumPy record dtype for a run that logs stress.
