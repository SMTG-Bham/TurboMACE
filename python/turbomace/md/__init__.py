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
from .barostats import Barostat, BerendsenBarostat, CRescale, LangevinPiston
from .component import Stage
from .contour import Contour, ContourExploration
from .driver import LOG_DTYPE, MD, MDFrame, MDResult, MDStats
from .ensembles import NPT, NVE, NVT, Ensemble, ensemble_from_dict
from .gle import GLE
from .hma import HMA
from .hmr import repartition_masses
from .melchionna import Melchionna, MelchionnaThermostat
from .montecarlo import MonteCarloBarostat
from .mtk import MTK, IsotropicMTK, MaskedMTK
from .exchange import ReplicaExchange
from .quartic import QuarticNVE
from .schedule import Ramp
from .surrogate_swap import ShellSurrogate, SurrogateSwapMonteCarlo, SurrogateSwapResult
from .swap import SwapMonteCarlo, SwapResult
from .thermostats import AdaptiveQTB, GJF, QTB, Andersen, Berendsen, Bussi, Langevin, NoseHooverChain, Thermostat, VECLangevin


def checkpoint_ensemble(checkpoint_dir):
    """The ensemble saved with the latest checkpoint of ``MD(..., domains=...).run(..., checkpoint_dir=...)``, or ``None``."""
    from ..domain_decomposition.execution import read_checkpoint_ensemble

    saved = read_checkpoint_ensemble(checkpoint_dir)
    return None if saved is None else ensemble_from_dict(saved["ensemble"])


from .bias import MovingRestraint, NativeBias, Restraint, Wall

from .opes import OPES
from .expanded import MultiThermal, MultiThermalMultiBaric, OPESExpanded
from .sampling import Metadynamics

__all__ = ["MultiThermal", "MultiThermalMultiBaric", "OPESExpanded", "OPES", "Metadynamics", "MovingRestraint", "NativeBias", "Restraint", "Wall", "AdaptiveQTB", "Andersen", "Barostat", "Berendsen", "BerendsenBarostat", "Bussi", "CRescale", "Constraint", "Contour",
           "ContourExploration", "Ensemble",
           "ExternalForce", "FixAtoms", "FixBondLengths", "FixCartesian", "FixCom", "FixInternals", "FixedLine", "FixedPlane", "GJF", "GLE",
           "HMA", "Hookean", "IsotropicMTK", "LOG_DTYPE", "Langevin", "LangevinPiston", "MDFrame", "MDResult", "MDStats", "MTK",
           "MaskedMTK", "Melchionna", "MelchionnaThermostat", "MonteCarloBarostat", "NPT", "NVE", "NVT", "NoseHooverChain", "QTB", "QuarticNVE", "Ramp", "ReplicaExchange", "ShellSurrogate", "Stage", "SurrogateSwapMonteCarlo", "SurrogateSwapResult", "SwapMonteCarlo", "SwapResult", "Thermostat", "VECLangevin",
           "checkpoint_ensemble", "ensemble_from_dict", "MD", "repartition_masses"]

from .hill_grid import GridMetadynamics
__all__.append("GridMetadynamics")
