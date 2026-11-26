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

**PILE-G** (``PILE(tau, centroid="global")``, #530; the same paper): the internal modes keep their Langevin
thermostats, and each walker's centroid momenta are rescaled together by stochastic velocity rescaling (Bussi,
Donadio and Parrinello, J. Chem. Phys. 126, 014101 (2007), eq. A7) with ``c = exp(-delta/tau)``, on the centroid
kinetic energy of its ``N_f`` free centroid coordinates (``3n``, less fixed components and frozen centroid
coordinates, and less three with ``FixCom``) with target ``N_f P kB T/2`` in normal-mode momenta. Its normal and
chi-square variate come from the centroid mode's counter-based normals of the same O step, which a local thermostat
would use (one normal of the walker's first free coordinate and the squares of the others; with ``FixCom`` not those
of its last atom), so a walker's noise does not depend on the batch.
A global thermostat disturbs each atom's centroid velocity far less than a local one, so dynamics of the sampling run
stay closer to the unthermostatted ones.
"""

from __future__ import annotations

import math

from .. import units
from .._validation import Params, number, positive

__all__ = ["PILE", "thermostat_from_dict"]


class PILE(Params):
    """Local path-integral Langevin thermostat (PILE-L).

    Parameters
    ----------
    tau : float or None
        Centroid relaxation time (fs); ``None`` for no centroid thermostat.
    pile_lambda : float
        Scale of the internal-mode friction, ``gamma_k = 2 lambda omega_k`` (default 1, critical damping).
    centroid : str
        ``"local"`` (PILE-L, a Langevin thermostat on every centroid coordinate) or ``"global"`` (PILE-G, stochastic
        rescaling of each walker's centroid momenta with relaxation time ``tau``; module docstring, #530).
    """

    params = ("tau", "pile_lambda", "centroid")

    def __init__(self, tau=100.0, pile_lambda=1.0, centroid="local"):
        self.tau = None if tau is None else positive("tau", tau)
        self.pile_lambda = number("pile_lambda", pile_lambda, positive=False, minimum=0.0)
        if centroid not in ("local", "global"):
            raise ValueError(f"centroid must be 'local' (PILE-L) or 'global' (PILE-G), got {centroid!r}")
        self.centroid = centroid

    @property
    def rescales(self) -> bool:
        """Whether the centroid is rescaled globally (PILE-G with a finite ``tau``)."""
        return self.centroid == "global" and self.tau is not None

    def to_dict(self) -> dict:
        """The configuration record; PILE-L's has no ``centroid`` key, as before PILE-G, so older checkpoints
        restart."""
        d = super().to_dict()
        if self.centroid == "local":
            d.pop("centroid")
        return d

    def __repr__(self):
        extra = "" if self.centroid == "local" else f", centroid={self.centroid!r}"
        return f"PILE(tau={self.tau!r}, pile_lambda={self.pile_lambda!r}{extra})"

    def coefficients(self, omega, masses, kt, P: int, delta: float):
        """``(c, sigma)``, each ``[P, A, 1]``, of an O step over ``delta`` (internal time); with PILE-G the centroid's
        are ``(1, 0)`` (the driver rescales it).

        ``omega``: mode frequencies ``[P, A]`` (internal units); ``masses`` ``[A]``; ``kt`` the physical ``kB T`` of
        each atom's walker ``[A]`` (eV)."""
        import torch

        gamma = 2.0 * self.pile_lambda * omega
        gamma[0] = 0.0 if self.tau is None or self.centroid == "global" else 1.0 / (self.tau * units.fs)
        c = torch.exp(-gamma * delta)
        sigma = torch.sqrt(masses[None, :] * P * kt[None, :] * (1.0 - c * c))
        return c[..., None], sigma[..., None]


def thermostat_from_dict(d):
    """The thermostat of :meth:`PILE.to_dict` (``None`` for none)."""
    if d is None:
        return None
    d = dict(d)
    name = d.pop("type", None)
    if name == "PIGLET":
        from .gle import PIGLET

        return PIGLET(**d)
    if name != "PILE":
        raise ValueError(f"unknown path-integral thermostat {name!r}")
    return PILE(**d)


def check_thermostat(thermostat):
    from .gle import PIGLET

    if thermostat is not None and not isinstance(thermostat, (PILE, PIGLET)):
        raise TypeError(f"thermostat must be PILE, PIGLET or None, got {thermostat!r}")
    return thermostat


def mode_frequencies(P: int, temperature, walker, ratios=None):
    """``omega_k`` of every (mode, atom) ``[P, A]`` in internal units: ``2 omega_P sin(pi k/P)`` (Trotter), or
    ``ratios[w, k] omega_P`` for per-walker ratios ``[W, P]`` such as the Eco ones (:mod:`turbomace.pimd.eco`);
    ``omega_P = P kB T / hbar`` with ``T`` the atom's walker temperature."""
    import torch

    wP = P * units.kB * temperature / units.hbar  # [W]
    if ratios is not None:
        return ratios[walker].T * wP[walker][None, :]
    k = torch.arange(P, dtype=torch.float64, device=temperature.device)
    return 2.0 * torch.sin(math.pi * k / P)[:, None] * wP[walker][None, :]
