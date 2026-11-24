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

   state.RingPolymerState
   state.resolve_masses
   forces.BeadForces
   normal_modes.transform
   normal_modes.frequencies
   normal_modes.free_ring_coefficients
   normal_modes.free_ring_step
   eco.eco_fit
   eco.EcoFit
   eco.reduced_cutoff
   thermostats.thermostat_from_dict
   barostat.barostat_from_dict
   instanton.bead_hessians
   config.PIMDConfig
   checkpoint.latest
   estimators.FIELDS
   estimators.kinetic_cv_tensors
   estimators.bond_frame
   analysis.mbar
   analysis.wham
   analysis.overlap_matrix
   analysis.harmonic_bias
   umbrella.PROTON_TRANSFER_TEMPLATE
   isotopes.mass_path
   rpmd.autocorrelation
   rpmd.langevin_kernel
   rpmd.deconvolve
   noise.stage_seed

turbomace.units
---------------

.. automodule:: turbomace.units
   :members:
