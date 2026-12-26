Path-integral estimators and analysis
=====================================

Analyse trajectories, compute estimators and compare free energies or centroid forces.

turbomace.pimd.coarse_graining
------------------------------

.. currentmodule:: turbomace.pimd.coarse_graining

.. autofunction:: conditional_paths

.. autofunction:: replica_mean_force

.. autofunction:: harmonic_replica_force

.. autofunction:: fit_replica_weights

.. autofunction:: export_centroid_forces

.. autofunction:: replica_force_series

turbomace.pimd.crystal
----------------------

.. currentmodule:: turbomace.pimd.crystal

.. autofunction:: integrate_gibbs

.. autoclass:: CrystalPhaseDifference
   :members:

.. autofunction:: compare_crystal_phases

turbomace.pimd.estimators
-------------------------

.. currentmodule:: turbomace.pimd.estimators

.. py:data:: FIELDS

   Names of the scalar estimators in the standard PIMD log.

.. py:data:: STRESS_FIELDS

   Voigt stress names and their Cartesian tensor indices.

.. py:data:: STRESS_LOG_FIELDS

   Pressure and stress column names appended when stress logging is enabled.

.. py:data:: TI_FIELDS

   Multipliers of the Takahashi–Imada correction for each supported estimator.

.. autofunction:: bond_frame

.. autofunction:: estimators

.. autofunction:: kinetic_cv_atoms

.. autofunction:: kinetic_cv_tensors

.. autofunction:: radius_of_gyration

.. autofunction:: takahashi_imada

turbomace.pimd.instanton
------------------------

.. currentmodule:: turbomace.pimd.instanton

.. autofunction:: bead_hessians

turbomace.pimd.plumed
---------------------

.. currentmodule:: turbomace.pimd.plumed

.. py:data:: PLUMED_EV_KJMOL

   Energy conversion used by PLUMED, in kJ/mol per eV.

.. py:data:: PLUMED_TESTED

   PLUMED version used to qualify the interface.

.. autofunction:: parse_input

.. autofunction:: plumed_kernel

.. autofunction:: validate_input

turbomace.pimd.rigid_partition
------------------------------

.. currentmodule:: turbomace.pimd.rigid_partition

.. autofunction:: fragment_indices

.. autofunction:: external_modes

.. autofunction:: check_external

turbomace.pimd.statistics
-------------------------

.. currentmodule:: turbomace.pimd.statistics

.. autofunction:: effective_sample_fraction

.. autofunction:: reweighted_mean

turbomace.pimd.umbrella
-----------------------

.. currentmodule:: turbomace.pimd.umbrella

.. autofunction:: harmonic_window_problem

.. autofunction:: require_harmonic_windows

.. py:data:: PROTON_TRANSFER_TEMPLATE

   PLUMED input template for a proton-transfer umbrella window.

turbomace.pimd.isotopes
-----------------------

.. currentmodule:: turbomace.pimd.isotopes

.. autofunction:: gauss_legendre

.. autofunction:: exponential_average

.. autofunction:: bead_energies
