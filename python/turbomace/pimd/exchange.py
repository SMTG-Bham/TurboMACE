"""Replica exchange for path-integral runs (#526): a temperature ladder, or umbrella windows.

Walkers of one structure (same atoms, masses and cell) form a group; every ``interval`` steps neighbours in the
group try to swap their configurations (bead positions and momenta), so each walker keeps its temperature or window
and its log, frames and estimators stay those of that temperature or window. Attempts alternate between the pairs
``(0, 1), (2, 3), ...`` and ``(1, 2), (3, 4), ...`` of the group (by temperature, or by window centre), as in
:class:`turbomace.md.ReplicaExchange` (Sugita and Okamoto, Chem. Phys. Lett. 314, 141 (1999)). The decision's uniform
random number is a counter-based hash of ``(seed, attempt, group, pair)``.

**Temperature ladder.** A ring polymer at temperature ``T`` is sampled at ``exp(-(beta/P) [V(q) + U_T(q)])`` with
``V`` the bead sum of the potential and ``U_T = sum_k m omega_k(T)^2 |Q_k|^2 / 2`` the spring energy in normal modes.
The spring frequencies depend on ``T`` (``omega_P = P kB T / hbar``), so a plain swap of paths carries a spring term
that grows with ``P`` and the system size (measured on a harmonic ladder, 300 to 330 K, four atoms: acceptance 0.70
at P = 8 and 0.37 at P = 32). The swap therefore maps each path onto its new temperature: the centroid is kept and
every internal mode is scaled, ``Q_k -> s_k Q_k`` with ``s_k^2 = beta_old omega_k(T_old)^2 / (beta_new
omega_k(T_new)^2)``, which makes ``(beta/P) U_T`` of the moved path equal to its value before (``s_k^2 = beta_new /
beta_old`` for Trotter springs; per mode with the Eco tables). The two paths' Jacobians are inverse, so the
acceptance of swapping path ``a`` (at ``T_i``) and ``b`` (at ``T_j``) is ``min(1, exp(D))`` with

``D = (beta_i/P) (V(q_a) - V(q_a')) + (beta_j/P) (V(q_b) - V(q_b'))``,

``q_a'`` the path that moves into ``a``'s place (``b``'s, scaled to ``T_i``). That needs the potential of the moved
paths: one force call per attempt, whose forces the accepted walkers keep. Bead momenta are scaled by
``sqrt(T_new / T_old)``.

**Umbrella windows.** Walkers at one temperature with a :class:`~turbomace.pimd.DistanceRestraint` of one centre per
walker (Sugita, Kitao and Okamoto, J. Chem. Phys. 113, 6042 (2000)): the potential and springs are the same in every
window, so a plain swap needs only the restraints, ``D = -beta [B_a(x_b) + B_b(x_a) - B_a(x_a) - B_b(x_b)]`` with
``B_w(x) = kappa_w/2 (r(x) - at_w)^2`` of the centroid distance or the generated PLUMED proton-transfer coordinate.
The selected paths are evaluated with their own bias before recording a frame or committing a PLUMED update.

**Isotropic pressure.** The volume moves with its path at the shared external pressure ``p0``. On a temperature
ladder the log acceptance gains ``(beta_a - beta_b) * p0 * (V_a - V_b)``. The two fractional-centroid volume
Jacobians cancel when entire configurations of equal atom count swap. At a common temperature the pressure terms
cancel as well. Frozen components or constrained collective variables require a shared surface within each group.
Internal-mode scaling preserves the centroid and the momentum rescaling preserves its tangent plane.

The thermostat's heat absorbs each swap's jump of ``H_P`` (plus ``P B``), so ``conserved`` stays continuous.
"""

from __future__ import annotations

from .._validation import Params, count

__all__ = ["ReplicaExchange"]

_STREAM = (1 << 23) + (1 << 21)  # the path-integral exchange draws (apart from turbomace.md's exchange streams)


class ReplicaExchange(Params):
    """Replica exchange for :func:`turbomace.pimd.pimd` (module docstring).

    Parameters
    ----------
    interval : int
        Steps between attempts (default 100).
    groups : sequence of sequences of int, optional
        The exchanging walkers, as indices into the structures (default: all of them, one group). Every walker of a
        group must have the same atoms, masses and cell.
    """

    params = ("interval", "groups")

    def __init__(self, interval: int = 100, groups=None):
        self.interval = count("interval", interval)
        if groups is not None:
            groups = [[int(i) for i in g] for g in groups]
            if any(len(g) < 2 for g in groups) or len({i for g in groups for i in g}) != sum(len(g) for g in groups):
                raise ValueError("groups must hold at least two walkers each and no walker twice")
        self.groups = groups
        self._group_ids = None  # global group ordinals for RNG on a device holding a subset of the call


def uniforms(keys, attempt: int, seed: int):
    """Uniforms in ``(0, 1)`` of the exchange decisions: a counter-based hash of ``(keys, attempt, seed)``."""
    from ..md.exchange import hash_uniform

    return hash_uniform(keys, int(attempt), _STREAM + int(seed))
