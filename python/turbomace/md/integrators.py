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

from .. import _core
from .._hashrng import STEP_MUL, fold_step
from .._segsum import Segments


def system_sum(values, system, n_systems):
    """Per-system sum of per-atom ``values`` (shape ``(N, ...)``). ``system`` is the system of every atom, or its
    :class:`~turbomace._segsum.Segments` plan (reused; on CUDA the sum then has a fixed order, so runs repeat bit
    for bit; with a bare index a plan is built for this call). The CPU sums sequentially (``index_add_``)."""
    seg = system if isinstance(system, Segments) else Segments(system, n_systems)
    return seg.sum(values)


def kinetic_energy(vel, mass, system, n_systems):
    """Kinetic energy of every system, ``sum m v^2 / 2`` (eV)."""
    return 0.5 * system_sum(mass * (vel * vel).sum(1), system, n_systems)


def temperature(k, dof, kB):
    """Instantaneous temperature (K) ``2 K / (dof kB)``, 0 without degrees of freedom: per system for a tensor or
    an array ``k`` (``dof`` the same shape), or one float."""
    if torch.is_tensor(k):
        return torch.where(dof > 0, 2 * k / (dof.clamp_min(1) * kB), torch.zeros_like(k))
    if isinstance(k, np.ndarray):
        return np.where(dof > 0, 2 * k / (np.maximum(dof, 1) * kB), 0.0)
    return 2 * k / (dof * kB) if dof > 0 else 0.0


def pressure(k, tr_w, volume):
    """Pressure with the kinetic term, ``(2 K - tr W) / (3 V)`` (eV/A^3; ``W = dE/dstrain``), per system or one
    float."""
    return (2 * k - tr_w) / (3 * volume)


def stress(w, kinetic_tensor, volume):
    """Stress with the kinetic term, ``(W - sum m v v^T) / V`` (eV/A^3), from ``W`` and the kinetic tensor
    ``sum m v v^T / 2``; ``volume`` broadcasts against them."""
    return (w - 2 * kinetic_tensor) / volume


def on_host(t):
    """Whether ``t`` (a state tensor or the forces) is a contiguous float64 CPU tensor, which the native loops
    (``cpp/src/cpu/md_host.cpp``) take as it is. They give the same bits as the PyTorch operations here, whose fixed
    costs (a few microseconds each) add up to the model's own time for a molecule."""
    return t.device.type == "cpu" and t.dtype == torch.float64 and t.is_contiguous()


def half_kick(vel, forces, inv_mass, h):
    """``v += h f / m`` in place (``h`` is half a time step)."""
    if on_host(vel) and on_host(forces):
        _core._md_kick(vel.numpy(), forces.numpy(), inv_mass.numpy(), h)
        return
    # Plain multiply then add, not torch's fused add_(alpha=)/addcmul_/lerp: on arm64 those round differently in
    # their vector loop and scalar tail, so an atom's bits would depend on the batch it runs in.
    vel.add_(forces * inv_mass[:, None] * h)


def langevin_o(vel, c1, sigma, generator):
    """Exact Ornstein-Uhlenbeck step ``v <- c1 v + sigma xi`` in place, with ``sigma`` per atom
    ``(N, 1)`` (``sqrt((1 - c1^2) kT/m)``)."""
    noise = torch.randn(vel.shape, dtype=vel.dtype, device=vel.device, generator=generator)
    if on_host(vel) and sigma.numel() == vel.shape[0]:
        _core._md_ou(vel.numpy(), c1, sigma.numpy(), noise.numpy())
        return
    vel.mul_(c1).add_(noise * sigma)


def bussi_rescale(vel, mass, system, n_systems, dof, kt, c, chi_mask, generator):
    """Stochastic velocity rescaling of every system in place (Bussi et al. 2007, eq. A7).

    ``dof`` and ``kt`` are per system; ``chi_mask`` ``(N, 3)`` selects ``dof - 1`` velocity
    components of each system, whose squared normals give the chi-square variate. Systems with no
    degrees of freedom or no kinetic energy are left unchanged. Return the initial energies and scale factors.
    """
    seg = system if isinstance(system, Segments) else Segments(system, n_systems)
    k = kinetic_energy(vel, mass, seg, n_systems)
    shape = vel.shape
    normals = torch.randn(shape, dtype=vel.dtype, device=vel.device, generator=generator)
    chi = system_sum((normals * normals * chi_mask).sum(1), seg, n_systems)
    r1 = torch.randn((n_systems,), dtype=vel.dtype, device=vel.device, generator=generator)
    alpha = bussi_alpha(k, dof, kt, c, chi, r1)
    vel.mul_(alpha[seg.index][:, None])
    return k, alpha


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


# ---------------------------------------------------------------- counter-based noise
# With ``noise="hash"`` the random numbers depend only on (seed, atom key, step), not on how atoms are batched or
# distributed: a run of one structure on one GPU and over many GPUs (``domains=``) draws the same numbers. An
# atom's key is ``(structure id << 32) + atom index``; the normals come from
# turbomace.domain_decomposition.system._hash_normal.
_STEP_MUL = STEP_MUL  # turbomace._hashrng.STEP_MUL


def atom_keys(structure_id: int, index):
    """Noise keys of atoms ``index`` (int64 tensor) of structure ``structure_id``."""
    return (int(structure_id) << 32) + index.to(torch.int64)


def hashed_normals(keys, step: int, stream: int):
    """Standard normals ``(len(keys), 3)`` for ``keys`` at ``step`` in ``stream``."""
    from ..domain_decomposition.system import _hash_normal

    # ``step`` may be a 0-d int64 device tensor (the captured MD step graphs count steps on the device)
    step = step if isinstance(step, torch.Tensor) else int(step)
    return _hash_normal(keys * _STEP_MUL + fold_step(step), int(stream))


def langevin_stream(seed: int) -> int:
    return 2 * int(seed) + 2


def bussi_streams(seed: int):
    """(per-component normals for the chi-square variate, the per-system R1)."""
    return 2 * int(seed) + 3, 2 * int(seed) + 4


def langevin_o_hash(vel, c1, sigma, keys, step, seed):
    """:func:`langevin_o` with counter-based noise."""
    vel.mul_(c1).add_(hashed_normals(keys, step, langevin_stream(seed)) * sigma)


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


_MC_BASE = 1 << 22  # the Monte-Carlo barostat's draws (two uniforms per system and move, from hashed normals)


def mc_barostat_stream(seed: int) -> int:
    """Noise stream of :class:`turbomace.md.MonteCarloBarostat` with ``noise="hash"``."""
    return _MC_BASE + int(seed)


def crescale_deps(k, tr_w, volume, kt, p0, beta, tau_p, dt, xi):
    """``d eps`` of every system (all per-system tensors; ``xi`` standard normals)."""
    p_int = pressure(k, tr_w, volume)
    drift = -(beta / tau_p) * (p0 - p_int) * dt
    return drift + torch.sqrt(2 * kt * beta * dt / (volume * tau_p)) * xi


# Anisotropic (full-cell) stochastic cell rescaling: V. Del Tatto, P. Raiteri, M. Bernetti and G. Bussi, Appl. Sci.
# 12, 1139 (2022) (arXiv:2111.06402), eqs. 2.16-2.17 and the Euler step 2.27-2.29 for a hydrostatic target P0. With
# the box vectors as the columns of h, one step rescales h -> mu h, positions q -> mu q and momenta p^T -> p^T mu^-1,
#   mu = I - (beta_T / (3 tau_P)) [(P0 - kT/V) I - P_int] dt + sqrt(2 beta_T kT dt / (3 V tau_P)) R,
# R a 3x3 matrix of standard normals and P_int = (2 K - W) / V the pressure tensor (K = sum m v v^T / 2, W = dE/dstrain).
# Rotations of the box are removed by symmetrising P_int and the noise (their Sec. 2.6). The kT/V drift belongs to the
# full noise: symmetric noise has less variance off the diagonal, and with that drift the volume samples N instead of
# N + 1 in P<V>/kT of an ideal gas. Here the symmetric generator
#   A = -(beta_T / (3 tau_P)) (P0 I - P_int) dt + sqrt(2 beta_T kT dt / (3 V tau_P)) (R + R^T) / 2
# acts through its exponential to second order, mu = I + A + A^2 / 2, whose A^2 supplies the drift of whatever noise
# is used, also noise projected on a crystal's symmetry (FixSymmetry). A symmetric mu acts identically on row vectors,
# the convention here: cell -> cell mu, positions -> x mu, velocities -> v mu^-1.


def crescale_mu_aniso(k_tensor, w, volume, kt, p0, beta, tau_p, dt, r):
    """Symmetric rescaling matrices ``(S, 3, 3)`` (``k_tensor``, ``w``, ``r`` per system ``(S, 3, 3)``; ``volume``
    and ``kt`` per system)."""
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    v = volume[:, None, None]
    pint = (2 * k_tensor - w) / v
    pint = 0.5 * (pint + pint.transpose(1, 2))
    kt3 = kt[:, None, None] if torch.is_tensor(kt) else kt
    a = (p0 * eye - pint) * (-(beta / (3 * tau_p)) * dt) + torch.sqrt(2 * beta * kt3 * dt / (3 * v * tau_p)) * r
    a = 0.5 * (a + a.transpose(1, 2))
    return eye + a + 0.5 * a @ a


def barostat_normals_aniso(sys_keys, step, seed):
    """Counter-based ``(S, 3, 3)`` standard normals for the anisotropic barostat."""
    keys = (sys_keys[:, None] * 3 + torch.arange(3, device=sys_keys.device)[None, :]).reshape(-1)
    return hashed_normals(keys, step, barostat_stream(seed)).reshape(-1, 3, 3)


def unrotate(cell, ref_cell):
    """Rotations ``Q`` ``(S, 3, 3)`` that make each ``ref_cell^-1 (cell Q)`` symmetric (row convention).

    Symmetric rescaling steps add no rotation of their own, but their product is not symmetric, so the box would
    slowly turn; rotating the whole system (cell, positions, velocities, forces) by ``Q`` after each step removes
    it exactly. ``Q = V W^T`` from the SVD ``ref^-1 cell = W Sigma V^T`` (the polar decomposition)."""
    g = torch.linalg.solve(ref_cell, cell)
    w, _, vh = torch.linalg.svd(g)
    return vh.transpose(1, 2) @ w.transpose(1, 2)


# ---------------------------------------------------------------- Andersen stochastic collisions
# H. C. Andersen, J. Chem. Phys. 72, 2384 (1980), constant-temperature MD: every particle suffers stochastic
# collisions with a heat bath, a Poisson process of rate nu; at a collision its momentum is replaced by one drawn
# from the Maxwell-Boltzmann distribution at the bath temperature, and between collisions it follows Newton's
# equations. With a time step dt the probability that an atom collides during one step is 1 - exp(-nu dt).
#
# With fix_com the dynamics keeps each system's total momentum at zero, so the stationary velocity distribution is
# the Maxwell-Boltzmann one restricted to zero momentum. The colliding atoms C of a system then draw their new
# velocities from that distribution conditioned on the velocities of the others (a heat-bath, or Gibbs, update, the
# conditional form of Andersen's collision): w_i ~ N(0, kT/m_i) for i in C, shifted by the same vector so that
# sum_C m_i w_i = sum_C m_i v_i (the conditional of a Gaussian under a linear constraint). It leaves the total
# momentum unchanged and the constrained Maxwell-Boltzmann distribution invariant; removing the centre-of-mass
# velocity after plain collisions instead would cool the system by a relative O(1/N).

_ANDERSEN_BASE = 1 << 20  # streams far from the other thermostats' 2 seed + 2 .. 2 seed + 5


_VEC_BASE = 1 << 21  # the second normal of the Vanden-Eijnden-Ciccotti step (its first is langevin_stream)


def vec_stream(seed: int) -> int:
    """Noise stream of the second normal ``eta`` of :class:`turbomace.md.VECLangevin`."""
    return _VEC_BASE + int(seed)


def andersen_streams(seed: int):
    """(collision decisions, new velocities) noise streams of the Andersen thermostat."""
    return _ANDERSEN_BASE + 2 * int(seed), _ANDERSEN_BASE + 2 * int(seed) + 1


def andersen_collide(vel, hit, normals, sigma, mass, sum_fn, system, conserve_momentum):
    """Replace the velocities of the atoms with ``hit`` (bool ``(N,)``) by Maxwell-Boltzmann ones ``sigma * normals``
    (``sigma = sqrt(kT/m)`` ``(N, 1)``, ``normals`` ``(N, 3)``), in place. With ``conserve_momentum`` the new
    velocities of each system's colliding atoms are shifted so that their total momentum is unchanged (see above);
    ``sum_fn`` sums per-atom values over the atoms of each system (on every process)."""
    w = normals * sigma
    hitf = hit.to(vel.dtype)
    if conserve_momentum:
        m_hit = mass * hitf
        m_c = sum_fn(m_hit)
        dp = sum_fn(m_hit[:, None] * (w - vel))
        shift = dp / torch.where(m_c > 0, m_c, torch.ones_like(m_c))[:, None]
        w = w - shift[system]
    vel.copy_(torch.where(hit[:, None], w, vel))
