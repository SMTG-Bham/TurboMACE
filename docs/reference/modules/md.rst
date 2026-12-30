turbomace.md
============

Batched molecular dynamics (:doc:`../../guide/md`). The constraint classes that this package re-exports are
documented in :doc:`constraints`.

See :doc:`md-internals` for lower-level operations.

.. contents:: On this page
   :local:
   :depth: 1

.. automodule:: turbomace.md
   :no-members:

Run dynamics and read results
-----------------------------

.. autoclass:: MD

.. autofunction:: sample_frames

.. autofunction:: fit_fast_model

.. autoclass:: QuarticNVE
   :members:

.. autoclass:: MDResult

.. autoclass:: MDFrame

.. autoclass:: MDStats

.. autofunction:: timestep_error

.. autoclass:: TimestepError

.. py:data:: LOG_DTYPE

   NumPy record layout for a standard MD log. Optional observables add fields.

Ensembles and schedules
-----------------------

.. autoclass:: NVE

.. autoclass:: NVT

.. autoclass:: NPT

.. autoclass:: Ensemble

.. autoclass:: Ramp

.. autofunction:: ensemble_from_dict

.. autofunction:: checkpoint_ensemble

Thermostats
-----------

.. autoclass:: Langevin

.. autoclass:: Bussi

.. autoclass:: NoseHooverChain

.. autoclass:: Andersen

.. autoclass:: Berendsen

.. autoclass:: GJF

.. autoclass:: VECLangevin

.. autoclass:: GLE

.. autoclass:: QTB

.. autoclass:: AdaptiveQTB

.. autoclass:: MelchionnaThermostat

.. autoclass:: Thermostat

Barostats
---------

.. autoclass:: CRescale

.. autoclass:: BerendsenBarostat

.. autoclass:: LangevinPiston

.. autoclass:: MonteCarloBarostat

.. autoclass:: IsotropicMTK

.. autoclass:: MTK

.. autoclass:: MaskedMTK

.. autoclass:: Melchionna

.. autoclass:: Barostat

Replica exchange, swaps and contour exploration
-----------------------------------------------

.. autoclass:: ReplicaExchange

.. autoclass:: SwapMonteCarlo

.. autoclass:: SwapResult

.. autoclass:: SurrogateSwapMonteCarlo
   :members: fit, run, run_many

.. autoclass:: SurrogateSwapResult

.. autoclass:: ShellSurrogate
   :members: fit, energy, delta, features

.. autoclass:: GrandCanonicalMonteCarlo
   :members: fit, run

.. autoclass:: AdsorptionPairFit

.. autoclass:: GrandCanonicalResult

.. autoclass:: Contour

.. autoclass:: ContourExploration

Native collective variable biases
---------------------------------

Use :doc:`cv` to define each coordinate. Pass a :class:`NativeBias` to :meth:`MD.run` to apply its restraints.

.. autoclass:: NativeBias

.. autoclass:: Restraint

.. autoclass:: MovingRestraint

.. autoclass:: Wall

Native enhanced sampling
------------------------

See :doc:`../../guide/native-sampling` for setup and restarts,
:doc:`../../guide/hill-grid` for grid deposition and
:doc:`../../guide/expanded` for temperature and pressure ladders.

.. autoclass:: Metadynamics
   :members:

.. autoclass:: GridMetadynamics
   :members:

.. autoclass:: OPES
   :members:

.. autoclass:: MultiThermal
   :members:

.. autoclass:: MultiThermalMultiBaric
   :members:

.. autoclass:: OPESExpanded
   :members:

Biasing with PLUMED
-------------------

``MD.run(..., bias=PlumedBias(...))`` takes the :class:`turbomace.pimd.PlumedBias` of the PIMD driver, with one input
per structure (:doc:`pimd`).

.. automodule:: turbomace.md.plumed
   :no-members:

Harmonic mapping, masses and integration stages
-----------------------------------------------

.. currentmodule:: turbomace.md

.. autoclass:: HMA

.. autofunction:: repartition_masses

.. autofunction:: stiffness_masses

.. autoclass:: StiffnessMasses
   :members:

.. autoclass:: Stage
