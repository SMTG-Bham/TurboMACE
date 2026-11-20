"""PILE-L, the path-integral Langevin equation in normal-mode coordinates (#59).

Ceriotti, Parrinello, Markland and Manolopoulos, J. Chem. Phys. 133, 124104 (2010): every normal mode of the free
ring polymer gets its own Ornstein-Uhlenbeck thermostat, critically damped for the internal modes,
``gamma_k = 2 lambda omega_k`` (``lambda = 1`` is the paper's optimum for harmonic modes), and a Langevin thermostat
of relaxation time ``tau`` for the centroid, ``gamma_0 = 1/tau``. The O step over an interval ``delta`` is exact:

``P_k <- c_k P_k + sqrt(m P kB T (1 - c_k^2)) xi``, with ``c_k = exp(-gamma_k delta)``,

in normal-mode momenta, whose stationary variance is ``m P kB T`` (the ring polymer is sampled at ``P T``; the user
temperature ``T`` stays the physical one). The driver splits a step as O(dt/2) B(dt/2) A(dt) B(dt/2) O(dt/2).

``PILE(tau=None)`` leaves the centroid unthermostatted (the internal modes keep theirs, as in thermostatted RPMD);
``thermostat=None`` in :func:`turbomace.pimd.pimd` runs the ring polymer at constant ``H_P``.
"""

from __future__ import annotations

import math

from .. import units
from .._validation import number, positive

__all__ = ["PILE", "thermostat_from_dict"]


class PILE:
    """Local path-integral Langevin thermostat (PILE-L).

    Parameters
    ----------
    tau : float or None
        Centroid relaxation time (fs); ``None`` for no centroid thermostat.
    pile_lambda : float
        Scale of the internal-mode friction, ``gamma_k = 2 lambda omega_k`` (default 1, critical damping).
    """

    params = ("tau", "pile_lambda")

    def __init__(self, tau=100.0, pile_lambda=1.0):
        self.tau = None if tau is None else positive("tau", tau)
        self.pile_lambda = number("pile_lambda", pile_lambda, positive=False, minimum=0.0)

    def coefficients(self, omega, masses, kt, P: int, delta: float):
        """``(c, sigma)``, each ``[P, A, 1]``, of an O step over ``delta`` (internal time).

        ``omega``: mode frequencies ``[P, A]`` (internal units); ``masses`` ``[A]``; ``kt`` the physical ``kB T`` of
        each atom's walker ``[A]`` (eV)."""
        import torch

        gamma = 2.0 * self.pile_lambda * omega
        gamma[0] = 0.0 if self.tau is None else 1.0 / (self.tau * units.fs)
        c = torch.exp(-gamma * delta)
        sigma = torch.sqrt(masses[None, :] * P * kt[None, :] * (1.0 - c * c))
        return c[..., None], sigma[..., None]

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: getattr(self, p) for p in self.params}}

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={getattr(self, p)!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


def thermostat_from_dict(d):
    """The thermostat of :meth:`PILE.to_dict` (``None`` for none)."""
    if d is None:
        return None
    d = dict(d)
    name = d.pop("type", None)
    if name != "PILE":
        raise ValueError(f"unknown path-integral thermostat {name!r}")
    return PILE(**d)


def check_thermostat(thermostat):
    if thermostat is not None and not isinstance(thermostat, PILE):
        raise TypeError(f"thermostat must be a turbomace.pimd.PILE or None, got {thermostat!r}")
    return thermostat


def mode_frequencies(P: int, temperature, walker):
    """``omega_k`` of every (mode, atom) ``[P, A]`` in internal units: ``2 omega_P sin(pi k/P)``, ``omega_P = P kB T /
    hbar`` with ``T`` the atom's walker temperature."""
    import torch

    wP = P * units.kB * temperature / units.hbar  # [W]
    k = torch.arange(P, dtype=torch.float64, device=temperature.device)
    return 2.0 * torch.sin(math.pi * k / P)[:, None] * wP[walker][None, :]
