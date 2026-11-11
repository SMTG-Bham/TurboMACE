"""Statistical ensembles for :class:`turbomace.md.MD`: :class:`NVE`, :class:`NVT` and :class:`NPT`.

An ensemble is a velocity-Verlet integrator plus the components that act on it: a thermostat
(:mod:`turbomace.md.thermostats`) and a barostat (:mod:`turbomace.md.barostats`), each configured with its own
arguments::

    from turbomace.md import MD, NVE, NVT, NPT, Langevin, Bussi, CRescale

    MD(model, ensemble=NVT(Langevin(friction=0.01))).run(structures)
    MD(model, ensemble=NPT(Bussi(tau=100), CRescale(pressure=0, compressibility=0.006, tau=500))).run(structures)

Ensembles validate their combination and the structures (``NPT`` needs fully periodic ones) and round-trip through
:meth:`Ensemble.to_dict` / :func:`ensemble_from_dict`, which checkpoints of ``MD(..., domains=...).run(...)`` store.
"""

from __future__ import annotations

from typing import List

import warnings
import numpy as np

from .barostats import Barostat
from .component import Component
from .thermostats import Thermostat

__all__ = ["Ensemble", "NPT", "NVE", "NVT", "ensemble_from_dict"]


class Ensemble:
    """Base class: the thermostat (or ``None``) and barostat (or ``None``) acting on velocity Verlet."""

    thermostat = None
    barostat = None

    @property
    def components(self) -> List[Component]:
        """The components in the order they act at a shared stage: thermostat, barostat."""
        return [c for c in (self.thermostat, self.barostat) if c is not None]

    @property
    def needs_virial(self) -> bool:
        return any(c.needs_virial for c in self.components)

    @property
    def varies_cell(self) -> bool:
        return any(c.varies_cell for c in self.components)

    def check_structure(self, index: int, pbc) -> None:
        """Raise ``ValueError`` if the structure (number ``index``, periodicity ``pbc``) cannot run here."""

    def to_dict(self) -> dict:
        d = {"type": type(self).__name__}
        if self.thermostat is not None:
            d["thermostat"] = self.thermostat.to_dict()
        if self.barostat is not None:
            d["barostat"] = self.barostat.to_dict()
        return d

    @staticmethod
    def from_dict(d: dict) -> "Ensemble":
        return ensemble_from_dict(d)

    def __eq__(self, other):
        return isinstance(other, Ensemble) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


def _thermostat(t):
    if not isinstance(t, Thermostat):
        raise ValueError(f"thermostat must be a turbomace.md Thermostat (e.g. Langevin(), Bussi()), got {t!r}")
    return t


class NVE(Ensemble):
    """Microcanonical ensemble: velocity Verlet (Swope et al. 1982) without thermostat or barostat."""

    def __repr__(self):
        return "NVE()"


class NVT(Ensemble):
    """Canonical ensemble: velocity Verlet with ``thermostat`` (e.g. ``Langevin(friction=0.01)``, ``Bussi(tau=100)``).

    The default ``md`` ensemble is ``NVT(Langevin())``."""

    def __init__(self, thermostat):
        if isinstance(thermostat, Barostat):
            raise ValueError("NVT takes a thermostat; for a barostat use NPT(thermostat, barostat)")
        self.thermostat = _thermostat(thermostat)

    def __repr__(self):
        return f"NVT({self.thermostat!r})"


class NPT(Ensemble):
    """Isothermal-isobaric ensemble: velocity Verlet with ``thermostat`` and ``barostat``
    (e.g. ``NPT(Bussi(tau=100), CRescale(pressure=0, compressibility=0.006, tau=500))``).

    Every structure must be periodic in all three directions."""

    def __init__(self, thermostat, barostat):
        self.thermostat = _thermostat(thermostat)
        if not isinstance(barostat, Barostat):
            raise ValueError(f"barostat must be a turbomace.md Barostat (e.g. CRescale()), got {barostat!r}")
        self.barostat = barostat
        if type(barostat).__name__ == "LangevinPiston" and type(self.thermostat).__name__ != "GJF":
            from .._warn import TurboMACEWarning
            warnings.warn("LangevinPiston is derived for the G-JF thermostat; with "
                          f"{self.thermostat!r} it samples the isothermal-isobaric ensemble only as the time "
                          "step goes to zero", TurboMACEWarning, stacklevel=2)

    def check_structure(self, index, pbc):
        if not np.asarray(pbc, dtype=bool).all():
            raise ValueError(f"structure {index}: NpT needs periodic boundaries in all three directions")

    def __repr__(self):
        return f"NPT({self.thermostat!r}, {self.barostat!r})"


def ensemble_from_dict(d: dict) -> Ensemble:
    """The ensemble of :meth:`Ensemble.to_dict` (components are found by class name, see
    :class:`turbomace.md.component.Component`)."""
    kind = d.get("type")
    if kind == "NVE":
        return NVE()
    if kind == "NVT":
        return NVT(Thermostat.from_dict(d["thermostat"]))
    if kind == "NPT":
        return NPT(Thermostat.from_dict(d["thermostat"]), Barostat.from_dict(d["barostat"]))
    if kind == "Contour":
        from .contour import Contour

        return Contour(Component.from_dict(d["explorer"]))
    raise ValueError(f"unknown ensemble {kind!r}; expected NVE, NVT, NPT or Contour")


def as_ensemble(ensemble) -> Ensemble:
    """Check ``md``'s ``ensemble`` argument (the string API was removed in #48)."""
    if isinstance(ensemble, Ensemble):
        return ensemble
    if isinstance(ensemble, str):
        raise ValueError(f"ensemble={ensemble!r}: ensembles are objects now, e.g. NVE(), NVT(Langevin(friction=0.01)), "
                         "NVT(Bussi(tau=100)) or NPT(Bussi(tau=100), CRescale(pressure=0)) from turbomace.md")
    raise ValueError(f"ensemble must be NVE(), NVT(thermostat) or NPT(thermostat, barostat), got {ensemble!r}")
