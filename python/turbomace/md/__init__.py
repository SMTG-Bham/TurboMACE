"""Batched molecular dynamics on the TurboMACE engine, without torch-sim.

``md(structures, model, ensemble=NVT(Langevin(friction=0.01)))`` runs many structures at once, one engine call per
step. Ensembles (:class:`NVE`, :class:`NVT`, :class:`NPT`) are built from thermostats (:class:`Langevin`,
:class:`Bussi`, :class:`Berendsen`) and barostats (:class:`CRescale`); see :func:`turbomace.md.driver.md`,
:mod:`turbomace.md.component` (how to add a method) and ``docs/workflow/md.md``.
"""

from ..constraints import (Constraint, ExternalForce, FixAtoms, FixBondLengths, FixCartesian, FixCom, FixedLine,
                           FixedPlane, Hookean)
from .barostats import Barostat, CRescale
from .component import Stage
from .driver import LOG_DTYPE, MDFrame, MDResult, MDStats, md
from .ensembles import NPT, NVE, NVT, Ensemble, ensemble_from_dict
from .thermostats import Berendsen, Bussi, Langevin, Thermostat


def checkpoint_ensemble(checkpoint_dir):
    """The ensemble saved with the latest checkpoint of ``md(..., domains=..., checkpoint_dir=...)``, or ``None``."""
    from .domains import read_checkpoint_ensemble

    saved = read_checkpoint_ensemble(checkpoint_dir)
    return None if saved is None else ensemble_from_dict(saved["ensemble"])


__all__ = ["Barostat", "Berendsen", "Bussi", "CRescale", "Constraint", "Ensemble", "ExternalForce", "FixAtoms",
           "FixBondLengths", "FixCartesian", "FixCom", "FixedLine", "FixedPlane", "Hookean", "LOG_DTYPE", "Langevin",
           "MDFrame", "MDResult", "MDStats", "NPT", "NVE", "NVT", "Stage", "Thermostat", "checkpoint_ensemble",
           "ensemble_from_dict", "md"]
