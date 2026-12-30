"""Batched molecular dynamics on the TurboMACE engine, without torch-sim.

``MD(model, ensemble=NVT(Langevin(friction=0.01))).run(structures)`` runs many structures at once, one engine call per
step. Ensembles (:class:`NVE`, :class:`NVT`, :class:`NPT`) are built from thermostats (:class:`Langevin`,
:class:`Bussi`, :class:`Berendsen`, :class:`Andersen`, :class:`GJF`, :class:`NoseHooverChain`,
:class:`MelchionnaThermostat`) and barostats (:class:`CRescale`, :class:`BerendsenBarostat`, :class:`LangevinPiston`,
:class:`Melchionna`, :class:`MonteCarloBarostat`; the Martyna-Tobias-Klein :class:`IsotropicMTK`, :class:`MTK` and :class:`MaskedMTK`); see
:class:`turbomace.md.MD`, :class:`ReplicaExchange` (temperature replica exchange between the structures of a run),
:mod:`turbomace.md.component` (how to add a method) and the MD guide (``docs/guide/md.md``).

Units are :mod:`ase.units` (``md.swap``'s ``kB`` excepted), not :mod:`turbomace.units` (which the path-integral
code uses): the two agree only to about 1e-15 relative, and MD trajectories and their golden fixtures depend on
ASE's values to the last bit.
"""

from ..constraints import (Constraint, ExternalForce, FixAtoms, FixBondLengths, FixCartesian, FixCom, FixInternals, FixedLine,
                           FixedPlane, Hookean)
from ._adsorption_pairs import AdsorptionPairFit
from .barostats import Barostat, BerendsenBarostat, CRescale, LangevinPiston
from .bias import MovingRestraint, NativeBias, Restraint, Wall
from .component import Stage
from .contour import Contour, ContourExploration
from .._timestep import TimestepError, timestep_error
from .driver import LOG_DTYPE, MD, MDFrame, MDResult, MDStats
from .ensembles import NPT, NVE, NVT, Ensemble, ensemble_from_dict
from .exchange import ReplicaExchange
from .expanded import MultiThermal, MultiThermalMultiBaric, OPESExpanded
from .fast_model import fit_fast_model, sample_frames
from .gle import GLE
from .grand_canonical import GrandCanonicalMonteCarlo, GrandCanonicalResult
from .hill_grid import GridMetadynamics
from .hma import HMA
from .hmr import StiffnessMasses, repartition_masses, stiffness_masses
from .melchionna import Melchionna, MelchionnaThermostat
from .montecarlo import MonteCarloBarostat
from .mtk import MTK, IsotropicMTK, MaskedMTK
from .opes import OPES
from .quartic import QuarticNVE
from .sampling import Metadynamics
from .schedule import Ramp
from .surrogate_swap import ShellSurrogate, SurrogateSwapMonteCarlo, SurrogateSwapResult
from .swap import SwapMonteCarlo, SwapResult
from .thermostats import AdaptiveQTB, GJF, QTB, Andersen, Berendsen, Bussi, Langevin, NoseHooverChain, Thermostat, VECLangevin

__all__ = [
    "timestep_error", "TimestepError",
    "AdaptiveQTB", "Andersen", "Barostat", "Berendsen", "BerendsenBarostat", "Bussi", "checkpoint_ensemble",
    "Constraint", "Contour", "ContourExploration", "CRescale", "Ensemble", "ensemble_from_dict", "ExternalForce",
    "fit_fast_model", "FixAtoms", "FixBondLengths", "FixCartesian", "FixCom", "FixedLine", "FixedPlane",
    "FixInternals", "GJF", "GLE",
    "AdsorptionPairFit", "GrandCanonicalMonteCarlo", "GrandCanonicalResult",
    "GridMetadynamics", "HMA", "Hookean", "IsotropicMTK", "Langevin", "LangevinPiston", "LOG_DTYPE", "MaskedMTK", "MD",
    "MDFrame", "MDResult", "MDStats", "Melchionna", "MelchionnaThermostat", "Metadynamics", "MonteCarloBarostat",
    "MovingRestraint", "MTK", "MultiThermal", "MultiThermalMultiBaric", "NativeBias", "NoseHooverChain", "NPT", "NVE",
    "NVT", "OPES", "OPESExpanded", "QTB", "QuarticNVE", "Ramp", "repartition_masses", "ReplicaExchange", "Restraint", "sample_frames",
    "stiffness_masses", "StiffnessMasses",
    "ShellSurrogate", "Stage", "SurrogateSwapMonteCarlo", "SurrogateSwapResult", "SwapMonteCarlo", "SwapResult",
    "Thermostat", "VECLangevin", "Wall",
]


def checkpoint_ensemble(checkpoint_dir):
    """The ensemble saved with the latest checkpoint of ``MD(..., domains=...).run(..., checkpoint_dir=...)``, or ``None``."""
    from ..domain_decomposition.execution import read_checkpoint_ensemble

    saved = read_checkpoint_ensemble(checkpoint_dir)
    return None if saved is None else ensemble_from_dict(saved["ensemble"])
