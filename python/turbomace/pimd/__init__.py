"""Path-integral molecular dynamics: nuclear quantum effects with batched MACE forces (#47).

Each atom is a ring polymer of ``P`` beads coupled by harmonic springs; every bead of every walker is one system of
the engine's batched force call. :func:`pimd` samples the quantum canonical ensemble with the PILE-L thermostat and
reports the centroid-virial estimators. See ``docs/guide/pimd.md``.
"""

from .analysis import PMF, free_energy_profile, harmonic_bias, mbar, overlap_matrix, read_colvar, wham
from .bias import CentroidBias, DistanceRestraint
from .checkpoint import latest as latest_checkpoint
from .config import PIMDConfig
from .driver import LOG_DTYPE, PIMDResult, PIMDStats, pimd, read_log
from .estimators import FIELDS
from .forces import BeadForces
from .plumed import PlumedBias
from .normal_modes import free_ring_coefficients, free_ring_step, frequencies, transform
from .state import RingPolymerState, resolve_masses
from .statistics import mean_and_error, statistical_inefficiency
from .thermostats import PILE, thermostat_from_dict
from .umbrella import PROTON_TRANSFER_TEMPLATE, UmbrellaWindows, umbrella, umbrella_pmf

__all__ = ["PMF", "PROTON_TRANSFER_TEMPLATE", "UmbrellaWindows", "free_energy_profile", "harmonic_bias", "mbar",
           "overlap_matrix", "umbrella", "umbrella_pmf", "wham", "BeadForces", "CentroidBias", "DistanceRestraint", "FIELDS", "LOG_DTYPE", "PILE", "PIMDConfig", "PIMDResult", "PIMDStats", "PlumedBias", "RingPolymerState",
           "free_ring_coefficients", "free_ring_step", "frequencies", "latest_checkpoint", "mean_and_error", "pimd",
           "read_colvar", "read_log", "resolve_masses", "statistical_inefficiency", "thermostat_from_dict", "transform"]
