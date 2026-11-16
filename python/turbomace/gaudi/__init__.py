"""Gaudi2 (Intel HPU) backend, in development: see archive/reports/gaudi.md.

:class:`GaudiModel` computes energies and forces with the conv layers on the card (first stage of G2).
"""

from .model import GaudiModel
from .multi import MultiHPU

__all__ = ["GaudiModel", "MultiHPU"]
