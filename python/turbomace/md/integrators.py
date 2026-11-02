"""Integrator steps on packed batches (torch, float64, no host synchronisation).

Written from the papers, not from other MD codes:

* velocity Verlet: W. C. Swope, H. C. Andersen, P. H. Berens and K. R. Wilson, J. Chem. Phys. 76,
  637 (1982). Half kick, drift, force evaluation, half kick.
* Langevin dynamics, BAOAB splitting: B. Leimkuhler and C. Matthews, Appl. Math. Res. Express 2013,
  34 (2013) and J. Chem. Phys. 138, 174102 (2013). B (half kick), A (half drift), O (exact
  Ornstein-Uhlenbeck step ``v <- c1 v + sqrt((1 - c1^2) kT/m) xi`` with ``c1 = exp(-gamma dt)``),
  A, force evaluation, B.
* stochastic velocity rescaling: G. Bussi, D. Donadio and M. Parrinello, J. Chem. Phys. 126, 014101
  (2007), appendix (eq. A7). After each velocity Verlet step the kinetic energy ``K`` of a system
  is rescaled by ``alpha`` with
  ``alpha^2 = c + (1 - c) (R1^2 + S) Kt/(Nf K) + 2 R1 sqrt(c (1 - c) Kt/(Nf K))``,
  ``c = exp(-dt/tau)``, ``Kt = Nf kT/2``, ``R1`` a standard normal, ``S`` a chi-square variate
  with ``Nf - 1`` degrees of freedom and the sign of ``alpha`` that of
  ``R1 + sqrt(c Nf K / ((1 - c) Kt))``.
* Maxwell-Boltzmann velocities and centre-of-mass momentum removal: D. Frenkel and B. Smit,
  Understanding Molecular Simulation (2nd ed., 2002), ch. 4 and 6.

Units are ASE's: Angstrom, eV, amu and ASE time (``ase.units.fs`` per femtosecond), so ``kT/m``
is a squared velocity in (Angstrom / ASE time)^2.

Atoms are packed by system (``system`` maps atoms to systems). By default the random numbers come from one
``torch.Generator`` per batch, so a trajectory depends on the inputs and on how they were batched;
deterministic steps (velocity Verlet) do not. With counter-based noise (``noise="hash"``, the functions at the
end) they depend only on the seed, the atom and the step.
"""

from __future__ import annotations

import numpy as np
import torch


def system_sum(values, system, n_systems):
    """Per-system sum of per-atom ``values`` (shape ``(N,)`` or ``(N, k)``)."""
    out = torch.zeros((n_systems,) + tuple(values.shape[1:]), dtype=values.dtype, device=values.device)
    return out.index_add_(0, system, values)


def kinetic_energy(vel, mass, system, n_systems):
    """Kinetic energy of every system, ``sum m v^2 / 2`` (eV)."""
    return 0.5 * system_sum(mass * (vel * vel).sum(1), system, n_systems)


def remove_com_velocity(vel, mass, system, n_systems, total_mass):
    """Subtract each system's centre-of-mass velocity in place."""
    p = system_sum(mass[:, None] * vel, system, n_systems)
    vel.sub_((p / total_mass[:, None])[system])


def half_kick(vel, forces, inv_mass, h):
    """``v += h f / m`` in place (``h`` is half a time step)."""
    vel.addcmul_(forces, inv_mass[:, None], value=h)


def langevin_o(vel, c1, sigma, generator):
    """Exact Ornstein-Uhlenbeck step ``v <- c1 v + sigma xi`` in place, with ``sigma`` per atom
    ``(N, 1)`` (``sqrt((1 - c1^2) kT/m)``)."""
    noise = torch.randn(vel.shape, dtype=vel.dtype, device=vel.device, generator=generator)
    vel.mul_(c1).addcmul_(noise, sigma)


def bussi_rescale(vel, mass, system, n_systems, dof, kt, c, chi_mask, generator):
    """Stochastic velocity rescaling of every system in place (Bussi et al. 2007, eq. A7).

    ``dof`` and ``kt`` are per system; ``chi_mask`` ``(N, 3)`` selects ``dof - 1`` velocity
    components of each system, whose squared normals give the chi-square variate. Systems with no
    degrees of freedom or no kinetic energy are left unchanged.
    """
    k = kinetic_energy(vel, mass, system, n_systems)
    shape = vel.shape
    normals = torch.randn(shape, dtype=vel.dtype, device=vel.device, generator=generator)
    chi = system_sum((normals * normals * chi_mask).sum(1), system, n_systems)
    r1 = torch.randn((n_systems,), dtype=vel.dtype, device=vel.device, generator=generator)
    alpha = bussi_alpha(k, dof, kt, c, chi, r1)
    vel.mul_(alpha[system][:, None])


def chi_square_mask(counts, dof):
    """``(N, 3)`` float mask that keeps ``dof - 1`` velocity components of every system (the last
    ones of its block), for the chi-square variate of :func:`bussi_rescale`."""
    parts = []
    for n, f in zip(counts, dof):
        keep = max(int(f) - 1, 0)
        flat = np.zeros(3 * n)
        if keep:
            flat[3 * n - keep:] = 1.0
        parts.append(flat.reshape(n, 3))
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def maxwell_boltzmann(masses, kt, rng, fix_com=True):
    """Velocities ``(n, 3)`` drawn at ``kT`` (eV) for ``masses`` (amu), centre-of-mass momentum
    removed if ``fix_com``. ``rng`` is a ``numpy.random.Generator``."""
    masses = np.asarray(masses, dtype=np.float64)
    vel = rng.standard_normal((len(masses), 3)) * np.sqrt(kt / masses)[:, None]
    if fix_com and len(masses):
        vel -= (masses[:, None] * vel).sum(0) / masses.sum()
    return vel


# ---------------------------------------------------------------- counter-based noise (#44)
# With ``noise="hash"`` the random numbers depend only on (seed, atom key, step), not on how atoms are batched or
# distributed: a run of one structure on one GPU and over many GPUs (``domains=``) draws the same numbers. An
# atom's key is ``(structure id << 32) + atom index``; the normals come from turbomace.dd.system._hash_normal.
_STEP_MUL = 1_000_003


def atom_keys(structure_id: int, index):
    """Noise keys of atoms ``index`` (int64 tensor) of structure ``structure_id``."""
    return (int(structure_id) << 32) + index.to(torch.int64)


def hashed_normals(keys, step: int, stream: int):
    """Standard normals ``(len(keys), 3)`` for ``keys`` at ``step`` in ``stream``."""
    from ..dd.system import _hash_normal

    return _hash_normal(keys * _STEP_MUL + int(step), int(stream))


def langevin_stream(seed: int) -> int:
    return 2 * int(seed) + 2


def bussi_streams(seed: int):
    """(per-component normals for the chi-square variate, the per-system R1)."""
    return 2 * int(seed) + 3, 2 * int(seed) + 4


def langevin_o_hash(vel, c1, sigma, keys, step, seed):
    """:func:`langevin_o` with counter-based noise."""
    vel.mul_(c1).addcmul_(hashed_normals(keys, step, langevin_stream(seed)), sigma)


def bussi_alpha(k, dof, kt, c, chi, r1):
    """The Bussi rescaling factor of systems with kinetic energy ``k``, chi-square variate ``chi`` (``dof - 1``
    squared normals) and normal ``r1`` (all per system); see :func:`bussi_rescale`."""
    ok = (dof > 0) & (k > 0)
    k_safe = torch.where(ok, k, torch.ones_like(k))
    nf = torch.where(ok, dof, torch.ones_like(dof))
    target = 0.5 * nf * kt
    ratio = target / (nf * k_safe)
    alpha2 = c + (1 - c) * (r1 * r1 + chi) * ratio + 2 * r1 * torch.sqrt(c * (1 - c) * ratio)
    sign = torch.sign(r1 + torch.sqrt(c * nf * k_safe / ((1 - c) * target).clamp_min(1e-300)))
    one = torch.ones_like(k)
    return torch.where(ok, torch.where(sign < 0, -one, one) * torch.sqrt(alpha2.clamp_min(0)), one)


def bussi_hash_terms(keys, flat_index, n_atoms, dof, step, seed, system_keys):
    """Counter-based inputs of :func:`bussi_alpha` from this process's atoms: their partial chi-square sum (keep
    a component if its index ``3 * atom index + c`` within its structure is at least ``3 n - (dof - 1)``, the
    components :func:`chi_square_mask` keeps) and R1 of each system (from ``system_keys``). ``flat_index``,
    ``n_atoms`` and ``dof`` are per atom; the caller sums the chi-square over atoms of a system (and ranks)."""
    s_chi, s_r1 = bussi_streams(seed)
    z = hashed_normals(keys, step, s_chi)
    comp = flat_index[:, None] * 3 + torch.arange(3, device=keys.device)[None, :]
    keep = comp >= (3 * n_atoms - (dof - 1).clamp_min(0))[:, None]
    chi_atom = (z * z * keep.to(z.dtype)).sum(1)
    r1 = hashed_normals(system_keys, step, s_r1)[:, 0]
    return chi_atom, r1


# ---------------------------------------------------------------- stochastic cell rescaling (NpT)
# M. Bernetti and G. Bussi, J. Chem. Phys. 153, 114107 (2020), eq. 5, isotropic, integrated with the Euler scheme of
# their Sec. II.4 (the volume moves once per step after velocity Verlet; forces are not recomputed after the
# change): for eps = ln V,
#   d eps = -(beta_T / tau_P) (P0 - P_int) dt + sqrt(2 kT beta_T / (V tau_P)) dW,
#   P_int = 2K / (3V) - dU/dV = (2K - tr W) / (3V)   (W = dE/dstrain, the engine's virial),
# positions and the cell scale by exp(d eps / 3), velocities (momenta) by exp(-d eps / 3). Any beta_T > 0 samples
# the isothermal-isobaric distribution; it and tau_P set how fast the volume relaxes.


def barostat_stream(seed: int) -> int:
    return 2 * int(seed) + 5


def crescale_deps(k, tr_w, volume, kt, p0, beta, tau_p, dt, xi):
    """``d eps`` of every system (all per-system tensors; ``xi`` standard normals)."""
    p_int = (2 * k - tr_w) / (3 * volume)
    drift = -(beta / tau_p) * (p0 - p_int) * dt
    return drift + torch.sqrt(2 * kt * beta * dt / (volume * tau_p)) * xi
