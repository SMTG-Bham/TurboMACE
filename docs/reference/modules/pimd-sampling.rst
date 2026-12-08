Ring-polymer state and forces
=============================

Work with bead coordinates, normal modes, thermostat noise and force evaluations.

turbomace.pimd.barostat
-----------------------

.. currentmodule:: turbomace.pimd.barostat

.. autofunction:: barostat_from_dict

turbomace.pimd.eco
------------------

.. currentmodule:: turbomace.pimd.eco

.. py:data:: GRID_DENSITY

   Number of midpoint grid points per unit of dimensionless frequency in an Eco fit.

.. py:data:: SOLVER

   Eco solver identity and settings recorded in the run configuration.

.. autoclass:: EcoSprings
   :members:

.. autoclass:: EcoFit
   :members:

.. py:data:: MAX_ITERATIONS

   Maximum number of Newton iterations for an Eco fit.

.. py:data:: RMS_TARGET

   Target RMS fractional error for the Eco fit.

.. autofunction:: reduced_cutoff

turbomace.pimd.forces
---------------------

.. currentmodule:: turbomace.pimd.forces

.. autofunction:: bead_inputs

.. autofunction:: bead_input_identity

.. autofunction:: resolve_contraction

.. autoclass:: BeadForces
   :members:

.. autoclass:: ContractedForces
   :members:

.. autofunction:: path_forces

turbomace.pimd.gle
------------------

.. currentmodule:: turbomace.pimd.gle

.. autofunction:: require_canonical

.. autoclass:: ModeGLE
   :members:

turbomace.pimd.noise
--------------------

.. currentmodule:: turbomace.pimd.noise

.. py:data:: MAX_WALKER_ID

   Exclusive upper bound on the walker ID encoded in a noise key.

.. py:data:: MAX_BEADS

   Upper bound used when encoding normal-mode indices in noise keys.

.. py:data:: MAX_ATOMS

   Upper bound used when encoding per-walker atom indices in noise keys.

.. py:data:: BAROSTAT

   Random stream identifier for barostat noise.

.. py:data:: INIT_MOMENTA

   Random stream identifier for initial bead momenta.

.. py:data:: INIT_POSITIONS

   Random stream identifier for initial bead positions.

.. py:data:: THERMOSTAT

   Random stream identifier for thermostat noise.

.. autofunction:: counter_tag

.. autofunction:: hashed_keys

.. autofunction:: mode_keys

.. autofunction:: normals

.. autofunction:: normals_tagged

.. autofunction:: seed_tag

.. autofunction:: stage_seed

turbomace.pimd.normal_modes
---------------------------

.. currentmodule:: turbomace.pimd.normal_modes

.. py:data:: FREE_RING_SCHEMES

   Supported free-ring propagators.

.. autofunction:: contract

.. autofunction:: contraction

.. autofunction:: expand_forces

.. autofunction:: frequencies

.. autofunction:: free_ring_coefficients

.. autofunction:: free_ring_step

.. autofunction:: from_modes

.. autofunction:: to_modes

.. autofunction:: transform

turbomace.pimd.parallel
-----------------------

.. currentmodule:: turbomace.pimd.parallel

.. autofunction:: dispatch_pimd

.. autofunction:: run

turbomace.pimd.state
--------------------

.. currentmodule:: turbomace.pimd.state

.. autofunction:: resolve_pbc

.. autofunction:: mass_key

.. autofunction:: check_mass_elements

.. autoclass:: RingPolymerState
   :members:

.. autofunction:: resolve_masses

turbomace.pimd.suzuki_chin
--------------------------

.. currentmodule:: turbomace.pimd.suzuki_chin

.. autoclass:: SuzukiChinForces
   :members:

turbomace.pimd.thermostats
--------------------------

.. currentmodule:: turbomace.pimd.thermostats

.. autofunction:: check_thermostat

   Return a PILE thermostat, a PIGLET thermostat or ``None``. An unsupported type raises ``TypeError``.

.. autofunction:: mode_frequencies

.. autofunction:: thermostat_from_dict

turbomace.pimd.bias
-------------------

.. currentmodule:: turbomace.pimd.bias

.. autofunction:: original_walkers

turbomace.pimd.cv
-----------------

.. currentmodule:: turbomace.pimd.cv

.. autoclass:: CentroidCV
   :members:

.. autofunction:: cv_from_dict

   Build a Cartesian or distance collective variable from its serialized dictionary.

turbomace.pimd.exchange
-----------------------

.. currentmodule:: turbomace.pimd.exchange

.. autofunction:: uniforms

turbomace.pimd.rpmd
-------------------

.. currentmodule:: turbomace.pimd.rpmd

.. py:data:: C_CM_PER_FS

   Speed of light in centimetres per femtosecond, used for frequency conversion.

.. autofunction:: check_trotter
