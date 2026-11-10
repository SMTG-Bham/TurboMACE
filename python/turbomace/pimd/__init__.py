"""Path-integral molecular dynamics: nuclear quantum effects with batched MACE forces (#47).

Each atom is a ring polymer of ``P`` beads coupled by harmonic springs; every bead of every walker is one system of
the engine's batched force call. :func:`pimd` samples the quantum canonical ensemble with the PILE-L thermostat and
reports the centroid-virial estimators; :class:`PlumedBias` and :class:`DistanceRestraint` bias the centroids;
:func:`umbrella` and :func:`umbrella_pmf` run batched umbrella windows and reconstruct the centroid PMF;
:func:`isotope_free_energy` integrates isotope substitution free energies over the masses; :func:`rpmd`
runs RPMD and TRPMD and returns centroid correlation functions; :func:`rpmd_rate` gives RPMD rate
constants. See
``docs/guide/pimd.md``.
"""

from .analysis import PMF, free_energy_profile, harmonic_bias, mbar, overlap_matrix, read_colvar, wham
from .bias import CentroidBias, DistanceRestraint
from .checkpoint import latest as latest_checkpoint
from .config import PIMDConfig
from .driver import LOG_DTYPE, PIMDResult, PIMDStats, pimd, read_log
from .estimators import FIELDS
from .forces import BeadForces
from .isotopes import IsotopeTI, isotope_free_energy, mass_path
from .normal_modes import free_ring_coefficients, free_ring_step, frequencies, transform
from .plumed import PlumedBias
from .rates import RPMDRate, rpmd_rate
from .rpmd import RPMDCorrelation, autocorrelation, rpmd
from .state import RingPolymerState, resolve_masses
from .statistics import mean_and_error, statistical_inefficiency
from .thermostats import PILE, thermostat_from_dict
from .umbrella import PROTON_TRANSFER_TEMPLATE, UmbrellaWindows, umbrella, umbrella_pmf

__all__ = ["BeadForces", "CentroidBias", "DistanceRestraint", "FIELDS", "IsotopeTI", "LOG_DTYPE", "PILE", "PIMDConfig",
           "PIMDResult", "PIMDStats", "PMF", "PROTON_TRANSFER_TEMPLATE", "PlumedBias", "RPMDCorrelation", "RPMDRate",
           "RingPolymerState", "UmbrellaWindows", "autocorrelation", "free_energy_profile", "free_ring_coefficients",
           "free_ring_step", "frequencies", "harmonic_bias", "isotope_free_energy", "latest_checkpoint", "mass_path",
           "mbar", "mean_and_error", "overlap_matrix", "pimd", "read_colvar", "read_log", "resolve_masses", "rpmd",
           "rpmd_rate", "statistical_inefficiency", "thermostat_from_dict", "transform", "umbrella", "umbrella_pmf",
           "wham"]
