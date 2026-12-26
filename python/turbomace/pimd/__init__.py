"""Path-integral molecular dynamics: nuclear quantum effects with batched MACE forces.

Each atom is a ring polymer of ``P`` beads coupled by harmonic springs; every bead of every walker is one system of
the engine's batched force call. :func:`pimd` samples the quantum canonical ensemble with the PILE-L thermostat and
reports the centroid-virial estimators; :class:`PlumedBias` and :class:`DistanceRestraint` bias the centroids;
:func:`umbrella` and :func:`umbrella_pmf` run batched umbrella windows and reconstruct the centroid PMF;
:func:`isotope_free_energy` integrates isotope substitution free energies over the masses
(:func:`isotope_fep` perturbs from one run); :func:`rpmd`
runs RPMD and TRPMD and returns centroid correlation functions (:func:`spectrum` transforms them);
:func:`rpmd_rate` gives RPMD rate constants along a Cartesian coordinate or a :class:`DistanceCV` of the
centroid. See ``docs/guide/pimd.md``.

This namespace holds the user API. The building blocks stay in their submodules:
:mod:`~turbomace.pimd.state` (``RingPolymerState``, ``resolve_masses``), :mod:`~turbomace.pimd.forces`
(``BeadForces``), :mod:`~turbomace.pimd.normal_modes`, :mod:`~turbomace.pimd.eco` (``eco_fit``, the economised
spring frequencies of ``pimd(path_integral="eco")``), :mod:`~turbomace.pimd.thermostats`
(``thermostat_from_dict``), :mod:`~turbomace.pimd.config` (``PIMDConfig``), :mod:`~turbomace.pimd.checkpoint`,
:mod:`~turbomace.pimd.analysis` (``mbar``, ``wham``, ``overlap_matrix``, ``harmonic_bias``),
:mod:`~turbomace.pimd.umbrella` (``PROTON_TRANSFER_TEMPLATE``), :mod:`~turbomace.pimd.estimators`,
:mod:`~turbomace.pimd.isotopes` (``mass_path``), :mod:`~turbomace.pimd.rpmd` (``autocorrelation``) and
:mod:`~turbomace.pimd.cv` (``CentroidCV``, the base of the collective variables).
"""

from .analysis import PMF, free_energy_profile, read_colvar
from .barostat import CentroidBarostat
from .bias import CentroidBias, DistanceRestraint
from .native import NativeCentroidBias
from .crystal import CrystalFreeEnergy, CrystalGibbsEnergy, HarmonicCrystal, crystal_free_energy, crystal_gibbs_free_energy
from .cv import CartesianCV, DistanceCV
from .exchange import ReplicaExchange
from .._timestep import timestep_error
from .driver import LOG_DTYPE, PIMDFrame, PIMDResult, PIMDStats, pimd, read_log, read_trajectory
from .gle import PIGLET
from .hma import HMA, HarmonicEstimates
from .instanton import InstantonRate, instanton_rate
from .isotopes import (IsotopeFEP, IsotopeFEPComparison, IsotopeTI, QuantumExcess, isotope_fep, isotope_free_energy,
                       quantum_excess_free_energy)
from .kie import IsotopeTransmission, KineticIsotopeEffect, kinetic_isotope_effect
from .plumed import PlumedBias, ReplicaError
from .replicas import PlumedReplicas
from .rates import RPMDRate, rpmd_rate
from .rpmd import RPMDCorrelation, rpmd, spectrum
from .splitting import InstantonSplitting, instanton_splitting
from .statistics import mean_and_error, pooled_mean, replica_mean, statistical_inefficiency, subsample
from .thermostats import PILE
from .twisted import PIMDSplitting, pimd_splitting
from .umbrella import UmbrellaWindows, umbrella, umbrella_pmf
from .umbrella_isotopes import UmbrellaIsotopeEffect, umbrella_isotope_effect

__all__ = [
    "timestep_error", "pimd_splitting", "PIMDSplitting",
    "CartesianCV", "CentroidBarostat", "CentroidBias", "CrystalFreeEnergy", "CrystalGibbsEnergy", "DistanceCV",
    "DistanceRestraint", "NativeCentroidBias", "HMA", "HarmonicCrystal", "HarmonicEstimates", "InstantonRate", "InstantonSplitting",
    "IsotopeFEP", "IsotopeFEPComparison", "IsotopeTI", "IsotopeTransmission", "KineticIsotopeEffect", "LOG_DTYPE", "PIGLET", "PILE",
    "PIMDFrame", "PIMDResult", "PIMDStats", "PMF", "PlumedBias", "PlumedReplicas", "ReplicaError",
    "QuantumExcess", "RPMDCorrelation", "RPMDRate",
    "ReplicaExchange", "UmbrellaIsotopeEffect", "UmbrellaWindows", "crystal_free_energy", "crystal_gibbs_free_energy", "free_energy_profile",
    "instanton_rate", "instanton_splitting", "isotope_fep", "isotope_free_energy", "kinetic_isotope_effect",
    "mean_and_error", "pimd", "pooled_mean", "quantum_excess_free_energy", "read_colvar", "read_log", "read_trajectory",
    "replica_mean", "rpmd", "rpmd_rate", "spectrum", "statistical_inefficiency", "subsample", "umbrella",
    "umbrella_isotope_effect", "umbrella_pmf",
]
