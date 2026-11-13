turbomace.pimd
==============

Batched path-integral molecular dynamics (:doc:`../../guide/pimd`).

.. automodule:: turbomace.pimd
   :members:
   :show-inheritance:

Building blocks
---------------

Not part of the top-level namespace (#101); import them from their submodules.

.. autosummary::

   turbomace.pimd.state.RingPolymerState
   turbomace.pimd.state.resolve_masses
   turbomace.pimd.forces.BeadForces
   turbomace.pimd.normal_modes.transform
   turbomace.pimd.normal_modes.frequencies
   turbomace.pimd.normal_modes.free_ring_coefficients
   turbomace.pimd.normal_modes.free_ring_step
   turbomace.pimd.thermostats.thermostat_from_dict
   turbomace.pimd.config.PIMDConfig
   turbomace.pimd.checkpoint.latest
   turbomace.pimd.estimators.FIELDS
   turbomace.pimd.analysis.mbar
   turbomace.pimd.analysis.wham
   turbomace.pimd.analysis.overlap_matrix
   turbomace.pimd.analysis.harmonic_bias
   turbomace.pimd.umbrella.PROTON_TRANSFER_TEMPLATE
   turbomace.pimd.isotopes.mass_path
   turbomace.pimd.rpmd.autocorrelation
   turbomace.pimd.noise.stage_seed

turbomace.units
---------------

.. automodule:: turbomace.units
   :members:
