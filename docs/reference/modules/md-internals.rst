MD integration and scheduling
=============================

Build simulation components or inspect the operations used by the molecular dynamics driver.

turbomace.md.component
----------------------

.. currentmodule:: turbomace.md.component

.. autoclass:: Component
   :members:

.. autoclass:: RestartableBath
   :members:

turbomace.md.driver
-------------------

.. currentmodule:: turbomace.md.driver

.. py:data:: LOG_STRESS_DTYPE

   NumPy record dtype for a run that logs stress.

.. py:data:: DEFAULT_ENSEMBLE

   Ensemble supplied by the MD driver when none is specified.

.. py:data:: MPS_STATE_ATOMS

   Atom-count threshold used for automatic Metal state placement.

.. py:data:: PACKED_SKIN
             PACKED_SKIN_NEIGHBOURS

   Widest automatic skin (Å) where the CUDA engine reads only the edges inside the cutoff, and the largest average
   number of neighbours per atom that this skin may give the list.

.. py:data:: PACKED_SKIN_GPUS

   Compute capabilities, as (major, minor), of the GPUs that use this skin by default.

.. py:data:: SYNC_DEFAULT

   Default maximum step count between host synchronizations by device.

.. autofunction:: degrees_of_freedom

.. autofunction:: check_npt_constraints

turbomace.md.hma
----------------

.. currentmodule:: turbomace.md.hma

.. py:data:: HMA_FIELDS

   Extra log fields and NumPy dtypes for harmonic mapping analysis.

.. autofunction:: check_hma

turbomace.md.integrators
------------------------

.. currentmodule:: turbomace.md.integrators

.. autofunction:: system_sum

.. autofunction:: kinetic_energy

.. autofunction:: temperature

.. autofunction:: pressure

.. autofunction:: stress

.. autofunction:: half_kick

.. autofunction:: langevin_o

.. autofunction:: bussi_rescale

.. autofunction:: chi_square_mask

.. autofunction:: maxwell_boltzmann

.. autofunction:: atom_keys

.. autofunction:: hashed_normals

.. autofunction:: langevin_stream

   Return the random stream ID for Langevin noise at the given seed.

.. autofunction:: bussi_streams

.. autofunction:: langevin_o_hash

.. autofunction:: bussi_alpha

.. autofunction:: bussi_hash_terms

.. autofunction:: barostat_stream

   Return the random stream ID for barostat noise at the given seed.

.. autofunction:: mc_barostat_stream

.. autofunction:: crescale_deps

.. autofunction:: crescale_mu_aniso

.. autofunction:: barostat_normals_aniso

.. autofunction:: unrotate

.. autofunction:: vec_stream

.. autofunction:: andersen_streams

.. autofunction:: andersen_collide

turbomace.md.qtb
----------------

.. currentmodule:: turbomace.md.qtb

.. autoclass:: BathState
   :members:

turbomace.md.schedule
---------------------

.. currentmodule:: turbomace.md.schedule

.. autofunction:: target_at

.. autofunction:: is_schedule

   Return whether a value carries the MD schedule marker.

.. autofunction:: resolve

.. autofunction:: warn_unfollowed

.. autofunction:: check_positive

.. autofunction:: checkpoint_record

.. autofunction:: check_resumed

.. autoclass:: KtSchedule
   :members:

turbomace.md.stepper
--------------------

.. currentmodule:: turbomace.md.stepper

.. autoclass:: MDState
   :members:

.. autofunction:: compensated_drift

.. autoclass:: MDStepper
   :members:

turbomace.md.ensembles
----------------------

.. currentmodule:: turbomace.md.ensembles

.. autofunction:: as_ensemble

turbomace.md.exchange
---------------------

.. currentmodule:: turbomace.md.exchange

.. autofunction:: exchange_stream

   Return the random stream ID used for replica-exchange draws at this seed.

.. autofunction:: hash_uniform

.. autofunction:: metropolis

.. py:data:: BALANCE_BLOCKS

   The number of block sums kept per ladder pair for the exchange balance; when every block is full, the block
   length doubles.

.. py:data:: BALANCE_MIN_ATTEMPTS

   The attempts a pair needs, with 16 whole blocks, before the balance summary may warn.

.. py:data:: BALANCE_WARN_Z

   The ``|z|`` above which the balance summary warns.

.. autofunction:: balance_rows

.. autofunction:: balance_add

.. autofunction:: balance_z

.. autofunction:: balance_summary

.. autofunction:: with_exchange

.. autofunction:: summary

turbomace.md.melchionna
-----------------------

.. currentmodule:: turbomace.md.melchionna

.. autofunction:: triangular_frame

turbomace.md.bias
-----------------

.. autoclass:: turbomace.md.bias.BoundBias

turbomace.md.plumed
-------------------

.. autoclass:: turbomace.md.plumed.Session

.. autofunction:: turbomace.md.plumed.check_run

.. autofunction:: turbomace.md.plumed.check_structures

turbomace.md.surrogate_swap
---------------------------

.. autoclass:: turbomace.md.surrogate_swap.SurrogateFit

Sampling history and kernels
----------------------------

.. currentmodule:: turbomace.md.sampling

.. autoclass:: SamplingBias
   :members:

.. autoclass:: History
   :members:

.. autoclass:: Hills
   :members:

.. py:data:: TAIL

   Gaussian value at the truncation boundary used for stretched hills.

.. currentmodule:: turbomace.md.hill_grid

.. autoclass:: GridHills
   :members:

.. currentmodule:: turbomace.md.opes

.. autoclass:: Kernels
   :members:
