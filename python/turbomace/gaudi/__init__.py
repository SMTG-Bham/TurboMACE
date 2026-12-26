"""Gaudi2 (Intel HPU) backend, in development: see docs/guide/gaudi.md.

:class:`GaudiModel` runs a model on one card. :class:`MultiHPU` spreads batches of structures over several.
"""

from ._polar import GaudiPolarModel
from .model import GaudiModel
from .multi import MultiHPU

__all__ = ["GaudiModel", "GaudiPolarModel", "MultiHPU"]
