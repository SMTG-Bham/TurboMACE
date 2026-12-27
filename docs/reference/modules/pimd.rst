turbomace.pimd
==============

Batched path-integral molecular dynamics (:doc:`../../guide/pimd`).

.. contents:: On this page
   :local:
   :depth: 1

.. automodule:: turbomace.pimd
   :no-members:

Run a path-integral simulation
------------------------------

.. autofunction:: pimd

.. autoclass:: PILE

.. autoclass:: PIGLET

.. autoclass:: CentroidBarostat

.. autoclass:: ReplicaExchange

.. autofunction:: turbomace.pimd.eco.eco_fit

.. autoclass:: turbomace.pimd.forces.Contraction

Results, trajectories and uncertainty
-------------------------------------

.. autoclass:: PIMDResult

.. autoclass:: PIMDStats

.. autofunction:: timestep_error

The result for each column is a :class:`~turbomace.md.TimestepError`.

.. autoclass:: PIMDFrame

.. autofunction:: read_log

.. autofunction:: read_trajectory

.. py:data:: LOG_DTYPE

   NumPy record layout for a standard fixed-cell PIMD log.

.. autofunction:: mean_and_error

.. autofunction:: pooled_mean

.. autofunction:: replica_mean

.. autofunction:: statistical_inefficiency

.. autofunction:: subsample

Biases, umbrella sampling and free-energy profiles
--------------------------------------------------

.. autoclass:: CartesianCV

.. autoclass:: DistanceCV

.. autoclass:: CentroidBias

.. autoclass:: NativeCentroidBias
   :members:

.. autoclass:: DistanceRestraint

.. autoclass:: PlumedBias

.. autoclass:: PlumedReplicas

.. autoexception:: ReplicaError

.. autofunction:: umbrella

.. autoclass:: UmbrellaWindows

.. autofunction:: umbrella_pmf

.. autofunction:: free_energy_profile

.. autoclass:: PMF

.. autofunction:: read_colvar

.. autofunction:: turbomace.pimd.analysis.mbar

.. autofunction:: turbomace.pimd.analysis.wham

.. autofunction:: turbomace.pimd.analysis.overlap_matrix

.. autofunction:: turbomace.pimd.analysis.harmonic_bias

Isotope effects and quantum free energies
-----------------------------------------

.. autofunction:: isotope_free_energy

.. autoclass:: IsotopeTI

.. autofunction:: isotope_fep

.. autoclass:: IsotopeFEP

.. autoclass:: IsotopeFEPComparison

.. autofunction:: quantum_excess_free_energy

.. autoclass:: QuantumExcess

.. autofunction:: umbrella_isotope_effect

.. autoclass:: UmbrellaIsotopeEffect

.. autofunction:: kinetic_isotope_effect

.. autoclass:: KineticIsotopeEffect

.. autoclass:: IsotopeTransmission

.. autofunction:: turbomace.pimd.isotopes.mass_path

Crystal thermodynamics
----------------------

.. autoclass:: HarmonicCrystal
   :members: site_distances

.. autoclass:: turbomace.pimd.crystal.CrystalSiteDistances

.. autofunction:: crystal_free_energy

.. autoclass:: CrystalFreeEnergy

.. autofunction:: crystal_gibbs_free_energy

.. autoclass:: CrystalGibbsEnergy

.. autoclass:: HMA

.. autoclass:: HarmonicEstimates

Spectra, rate constants and tunnelling
--------------------------------------

.. autofunction:: rpmd

.. autoclass:: RPMDCorrelation

.. autofunction:: spectrum

.. autofunction:: turbomace.pimd.rpmd.autocorrelation

.. autofunction:: turbomace.pimd.rpmd.langevin_kernel

.. autofunction:: turbomace.pimd.rpmd.deconvolve

.. autofunction:: rpmd_rate

.. autoclass:: RPMDRate

.. autofunction:: instanton_rate

.. autoclass:: InstantonRate

.. autofunction:: instanton_splitting

.. autoclass:: InstantonSplitting

.. autofunction:: pimd_splitting

.. autoclass:: PIMDSplitting

Building blocks
---------------

For lower-level APIs see :doc:`pimd-sampling`, :doc:`pimd-analysis` and :doc:`pimd-restarts`.

turbomace.units
---------------

.. automodule:: turbomace.units
   :members:
