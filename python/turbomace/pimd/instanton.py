"""Ring-polymer instanton rates below the crossover temperature (#143).

Ring-polymer instanton theory (Richardson and Althorpe, J. Chem. Phys. 131, 214106 (2009); the rate expression below
is Eq. 22 of J. O. Richardson, J. Chem. Phys. 144, 114106 (2016), arXiv:1512.04292) gives deep-tunnelling rates from
the first-order saddle point of the ring-polymer potential of ``N`` beads,

``U_N(x) = sum_i [ m/(2 beta_N^2 hbar^2) |x_i - x_(i+1)|^2 + V(x_i) ]``, ``beta_N = beta/N``,

the instanton ``x~``: a closed orbit that spans the barrier. In mass-weighted coordinates
(``Lambda = sqrt(2 pi beta_N hbar^2)``),

``k Z_r = (1/(beta_N hbar)) sqrt(B_N) / Lambda * prod'_k 1/(beta_N hbar |eta_k|) * exp(-beta_N U_N(x~))``,

with ``B_N = sum_i m |x~_i - x~_(i-1)|^2``, ``eta_k^2`` the eigenvalues of the mass-weighted Hessian of ``U_N`` at
the instanton (the unstable one by its modulus) and the prime leaving out the instanton's own zero mode, the shift
of the beads along the orbit (found as the eigenvector closest to the orbit's tangent).

**The reactant** in the same discretization:

* ``reactant="bound"``: the ring polymer collapsed at the reactant minimum in the harmonic approximation of ``U_N``,
  ``Z_r = prod_k 1/(beta_N hbar eta_k) exp(-N beta_N V(x_r))`` (exact finite-N for a harmonic well);
* ``reactant="unbound"``: a single atom free along the reaction direction (a scattering problem such as the Eckart
  barrier), the rate per unit reactant density along it (A/fs, as :func:`turbomace.pimd.rpmd_rate` reports it):
  ``Z_r`` per unit length is the ring polymer at the reactant geometry with its free translation integrated per
  unit length.

Global translations along which the potential is invariant are zero modes of both: they are projected out of both
Hessians, and their integrals (the same in both) cancel. For isolated gas-phase reactions an optional rigid-rotor
partition restores the rotational integrals of the instanton and each reactant. Hessians of the potential are finite differences of the forces, bead by bead (``2 f`` displaced
geometries per bead, all in one batched call). The saddle point is found by Newton steps in the Hessian's eigenbasis
from a ring spread along the transition state's unstable mode, with the zero mode left out of the step and a trust
radius: eigenvector following, uphill along the lowest mode and downhill along every other, which converges to
a first-order saddle point.

**Crossover.** Above ``T_c = hbar omega_b / (2 pi kB)`` (``omega_b`` the transition state's imaginary frequency) the
ring collapses onto the transition state and instanton theory does not apply: the rate is refused there. Near
``T_c`` instanton theory overestimates the rate; deep below it, it is within tens of percent of exact rates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import units

__all__ = ["InstantonRate", "bead_hessians", "instanton_rate"]


@dataclass
class InstantonRate:
    """Result of :func:`instanton_rate`.

    Attributes
    ----------
    k : float
        The instanton rate: 1/fs for a bound reactant, A/fs (per unit reactant density) for an unbound one.
    log_k : float
        Its natural logarithm (in the same units), for rates too small to print.
    crossover : float
        The crossover temperature ``T_c`` (K).
    path : numpy.ndarray
        The instanton ``[N, n, 3]`` (A).
    action : float
        ``beta_N U_N(x~)`` less the reactant's ``N beta_N V(x_r)``.
    B : float
        ``B_N`` (amu A^2).
    eigenvalues : numpy.ndarray
        The mass-weighted Hessian's eigenvalues at the instanton, without the projected translations (internal
        units: eV / (amu A^2)); one negative, one (the zero mode) near zero.
    iterations : int
        Newton steps taken.
    """

    k: float
    log_k: float
    crossover: float
    path: np.ndarray
    action: float
    B: float
    eigenvalues: np.ndarray
    iterations: int


def _evaluate(tm, atoms, X, masses, max_atoms=None, *, strain=False):
    """Batched energies [S] (eV), forces [S, n, 3] and, if requested, affine strain derivatives [S, 3, 3] (eV)."""
    import torch

    from .forces import BeadForces, bead_inputs
    from .state import RingPolymerState, resolve_pbc

    X = np.asarray(X, dtype=np.float64)
    S, n = X.shape[:2]
    dev = torch.device(tm.device) if getattr(tm, "is_cuda", False) else torch.device("cpu")
    st = RingPolymerState.build([atoms.positions] * S, [atoms.numbers] * S, [masses] * S,
                                np.repeat(atoms.cell.array[None], S, 0), [resolve_pbc(atoms)] * S, np.arange(S),
                                np.full(S, 300.0), 1, dev)
    st.q.copy_(torch.as_tensor(X.reshape(1, S * n, 3), device=dev))
    E, F, W = BeadForces(tm, st, max_atoms=max_atoms,
                         **bead_inputs(tm, [atoms] * S))(st, rebuild=True, virial=strain)
    result = E[0].detach().cpu().numpy().copy(), F[0].detach().cpu().numpy().reshape(S, n, 3).copy()
    return (*result, W[0].detach().cpu().numpy().copy()) if strain else result


def _check_model_inputs(model, first, second, endpoints):
    """Require both endpoint configurations to use the same Hamiltonian."""
    from .forces import bead_input_identity

    a = bead_input_identity(model, first)
    b = bead_input_identity(model, second)
    changed = sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))
    if changed:
        raise ValueError(f"{endpoints} must have matching model inputs (differing {', '.join(changed)})")


def bead_hessians(model, atoms, beads, step: float = 1e-3, masses=None, max_atoms=None):
    """Hessians of the potential ``[N, 3n, 3n]`` (eV/A^2) at every geometry of ``beads`` ``[N, n, 3]``, by central
    differences of the forces with displacements ``step`` (A), all ``6 n N`` displaced geometries in one batched
    call; symmetrised. Also returns the energies ``[N]`` and forces ``[N, n, 3]`` at the geometries themselves."""
    from ..model import resolve_potential
    from .state import resolve_masses

    tm = resolve_potential(model, "bead_hessians", needs=(("compute_torch", "engine"),))
    m = resolve_masses(atoms, masses)
    x = np.asarray(beads, dtype=np.float64)
    N, n = x.shape[:2]
    f = 3 * n
    disp = np.zeros((2 * f, n, 3))
    for d in range(f):
        disp[2 * d].reshape(-1)[d] = step
        disp[2 * d + 1].reshape(-1)[d] = -step
    X = np.concatenate([x, (x[:, None] + disp[None]).reshape(N * 2 * f, n, 3)])
    E, F = _evaluate(tm, atoms, X, m, max_atoms)
    Fd = F[N:].reshape(N, f, 2, f)
    H = -(Fd[:, :, 0] - Fd[:, :, 1]) / (2.0 * step)  # H[b, d, :] = d^2 V / dx_d dx_:
    return 0.5 * (H + H.transpose(0, 2, 1)), E[:N], F[:N]


def _spring(N):
    lap = 2.0 * np.eye(N) - np.roll(np.eye(N), 1, 0) - np.roll(np.eye(N), -1, 0)
    return lap


def _ring_hessian(Hb, mvec, N, k_spring):
    """The mass-weighted Hessian of ``U_N`` ``[N f, N f]`` from the bead Hessians ``Hb`` ``[N, f, f]``."""
    f = Hb.shape[1]
    H = np.kron(_spring(N), np.eye(f)) * k_spring
    w = 1.0 / np.sqrt(np.outer(mvec, mvec))
    for i in range(N):
        H[i * f:(i + 1) * f, i * f:(i + 1) * f] += Hb[i] * w
    return H


def _translations(Hb_ref, mvec, N, tol):
    """Orthonormal mass-weighted translation vectors ``[N f, t]`` of the Cartesian axes along which the potential is
    invariant (judged from a classical Hessian ``Hb_ref`` ``[f, f]``)."""
    f = len(mvec)
    out = []
    scale = max(1.0, np.abs(Hb_ref).max())
    for a in range(3):
        t = np.zeros(f)
        t[a::3] = np.sqrt(mvec[a::3])
        if np.linalg.norm(Hb_ref @ (t / np.sqrt(mvec))) < tol * scale:  # the force does not change along it
            v = np.tile(t, N)
            out.append(v / np.linalg.norm(v))
    return np.array(out).T if out else np.zeros((N * f, 0))


def _projected_eigh(H, T):
    """Eigenvalues and vectors of ``H`` on the complement of the columns of ``T`` (removed)."""
    if T.shape[1] == 0:
        return np.linalg.eigh(H)
    complement = np.linalg.qr(T, mode="complete")[0][:, T.shape[1]:]
    lam, vec = np.linalg.eigh(complement.T @ H @ complement)
    return lam, complement @ vec


def instanton_rate(ts, model, beads: int, temperature: float, reactant="unbound", reactant_atoms=None,
                   masses=None, spread: float = 0.3, step: float = 1e-3, tol: float = 1e-8, max_iter: int = 200,
                   trust: float = 0.05, max_atoms=None, *, rigid_rotor=False, fragments=None, initial_path=None) -> InstantonRate:
    """The ring-polymer instanton rate of ``N = beads`` beads at ``temperature`` (K) below the crossover (module
    docstring).

    Parameters
    ----------
    ts : ase.Atoms
        The (classical) transition state, a first-order saddle point of the potential.
    model : TurboMACE, str or os.PathLike
        The potential.
    beads : int
        ``N``; converge the rate in it (more beads at lower temperatures).
    temperature : float
        K, below the crossover temperature.
    reactant : str
        ``"unbound"`` (a single atom free along the reaction direction; rate per unit length, A/fs) or ``"bound"``
        (``reactant_atoms`` is the reactant minimum; rate in 1/fs). For isolated gas-phase association, use
        ``"fragments"`` with a list of disjoint atom-index lists for the separated reactants. The rate is in
        Å^(3(K-1))/fs for K fragments (Å³/fs for a bimolecular reaction).
    rigid_rotor : bool
        Treat the isolated bound reactant and the instanton as freely translating, rigidly rotating systems.
        Enabled automatically for ``reactant="fragments"``. Rotational partition functions count labelled
        orientations, for a single reaction channel. Apply reaction-specific symmetry multiplicities separately.
    initial_path : array, optional
        A previously converged cyclic path, resampled in imaginary time to the requested bead count.
    reactant_atoms : ase.Atoms, optional
        The reactant geometry: the minimum of a bound reactant, or a geometry in the asymptotic region of an unbound
        one (its energy is the reactant's). Its resolved masses and per-system model inputs must match the
        transition state's.
    masses : dict or array_like, optional
        Atomic masses, as :func:`turbomace.pimd.pimd` takes them.
    spread, step, tol, max_iter, trust :
        The starting ring's amplitude along the unstable mode (A), the finite-difference displacement (A), the
        convergence threshold on the largest gradient component in the Hessian's eigenbasis (eV/(A amu^1/2)), the
        most Newton steps, and the trust radius of a step (A amu^1/2).

    Raises
    ------
    ValueError
        Above the crossover temperature, for a ``ts`` that is not a first-order saddle point, an unconverged
        search, a bound reactant that is not a minimum, an invalid fragment partition or unresolved zero modes.
    """
    from ..model import resolve_potential
    from .state import resolve_masses
    from .rigid_partition import check_external, external_modes, fragment_indices
    from .._validation import count, positive

    tm = resolve_potential(model, "instanton_rate", needs=(("compute_torch", "engine"),))
    N = count("beads", beads)
    if N < 2:
        raise ValueError("an instanton needs at least 2 beads")
    if reactant not in ("bound", "unbound", "fragments"):
        raise ValueError("reactant must be bound, unbound, or fragments")
    if reactant_atoms is None:
        raise ValueError("instanton_rate needs reactant_atoms (the reactant geometry)")
    if reactant == "unbound" and len(ts) != 1:
        raise ValueError("an unbound reactant is supported for a single atom free along the reaction direction")
    if not (np.array_equal(ts.numbers, reactant_atoms.numbers) and np.array_equal(ts.pbc, reactant_atoms.pbc)
            and np.array_equal(ts.cell.array, reactant_atoms.cell.array)):
        raise ValueError("reactant and transition state must have matching atoms, periodicity and cell")
    if ts.constraints or reactant_atoms.constraints:
        raise ValueError("instanton rates need unconstrained Cartesian structures")
    if fragments is not None and reactant != "fragments":
        raise ValueError("fragments requires reactant='fragments'")
    if not isinstance(rigid_rotor, (bool, np.bool_)):
        raise TypeError("rigid_rotor must be boolean")
    gas = rigid_rotor or reactant == "fragments"
    if gas and (ts.pbc.any() or reactant == "unbound"):
        raise ValueError("rigid rotations need an isolated bound molecule or gas-phase fragments")
    whole = [np.arange(len(ts))]
    reactants = fragment_indices(fragments, len(ts)) if reactant == "fragments" else whole
    m = resolve_masses(ts, masses)
    if not np.array_equal(m, resolve_masses(reactant_atoms, masses)):
        raise ValueError("reactant and transition state must have matching masses")
    _check_model_inputs(tm, ts, reactant_atoms, "reactant and transition state")
    mvec = np.repeat(m, 3)
    n, f = len(ts), 3 * len(ts)
    T = positive("temperature", temperature)
    beta = 1.0 / (units.kB * T)
    hb = units.hbar
    bN = beta / N
    k_spring = 1.0 / (bN * hb) ** 2

    # the transition state: its unstable mode and the crossover temperature
    Hts, Ets, Fts = bead_hessians(tm, ts, ts.positions[None], step, m, max_atoms)
    if gas:
        Tts, _ = external_modes(ts.positions[None], m, whole, bN)
        check_external(Hts[0], mvec, Tts, Fts, "the transition state")
    else:
        Tts = _translations(Hts[0], mvec, 1, 1e-6)
    lam, vec = _projected_eigh(Hts[0] / np.sqrt(np.outer(mvec, mvec)), Tts)
    if not len(lam) or (lam < -1e-8 * np.abs(lam).max()).sum() != 1:
        raise ValueError("ts must be a first-order saddle point of the potential (one negative curvature)")
    wb = np.sqrt(-lam[0])
    crossover = hb * wb / (2 * np.pi * units.kB)
    if T >= crossover:
        raise ValueError(f"{T:g} K is not below the crossover temperature {crossover:.1f} K: the ring collapses onto "
                         "the transition state and instanton theory does not apply")
    unstable = vec[:, 0] / np.sqrt(mvec)  # Cartesian direction of the unstable mode
    unstable /= np.linalg.norm(unstable)
    trans = _translations(Hts[0], mvec, N, 1e-6)

    # Newton search for the saddle point of U_N, in mass-weighted coordinates
    phase = np.cos(2 * np.pi * np.arange(N) / N)
    x = ts.positions[None] + spread * phase[:, None, None] * unstable.reshape(n, 3)[None]
    if initial_path is not None:
        path = np.asarray(initial_path, dtype=float)
        if path.ndim != 3 or path.shape[1:] != (n, 3) or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError("initial_path needs finite bead positions [beads, atoms, 3]")
        phase = np.arange(N) / N
        old = np.arange(len(path)) / len(path)
        x = np.stack([np.interp(phase, old, v, period=1.) for v in path.reshape(len(path), f).T], axis=1)
    y = (x.reshape(N, f) * np.sqrt(mvec)).reshape(-1)
    it, converged = 0, False
    for it in range(1, int(max_iter) + 1):
        Hb, E, F = bead_hessians(tm, ts, (y.reshape(N, f) / np.sqrt(mvec)).reshape(N, n, 3), step, m, max_atoms)
        yb = y.reshape(N, f)
        g = (k_spring * (2 * yb - np.roll(yb, 1, 0) - np.roll(yb, -1, 0)) - F.reshape(N, f) / np.sqrt(mvec))
        g = g.reshape(-1)
        if gas:
            trans, log_external = external_modes((yb / np.sqrt(mvec)).reshape(N, n, 3), m, whole, bN)
        lam, vec = _projected_eigh(_ring_hessian(Hb, mvec, N, k_spring), trans)
        tau = (np.roll(yb, -1, 0) - np.roll(yb, 1, 0)).reshape(-1)
        zero = int(np.argmax(np.abs(vec.T @ (tau / max(np.linalg.norm(tau), 1e-300)))))
        gk = vec.T @ g
        gk[zero] = 0.0
        if np.abs(gk).max() < tol:
            converged = True
            break
        # eigenvector following: uphill along the lowest mode, downhill along every other, whatever its curvature
        order = [k for k in np.argsort(lam) if k != zero]
        mag = np.maximum(np.abs(lam), 1e-12 * np.abs(lam).max())
        dk = -gk / mag
        dk[order[0]] = gk[order[0]] / mag[order[0]]
        dk[zero] = 0.0
        d = vec @ dk
        nrm = np.linalg.norm(d)
        if nrm > trust:
            d *= trust / nrm
        y = y + d
    if not converged:
        raise ValueError(f"the instanton search did not converge in {max_iter} steps; try more beads, another spread "
                         "or a smaller trust radius")
    neg = np.delete(lam, zero)
    if (neg < 0).sum() != 1:
        raise ValueError("the stationary ring polymer is not a first-order saddle point (not an instanton)")
    if np.ptp(y.reshape(N, f), axis=0).max() < 1e-6:
        raise ValueError("the ring collapsed onto the transition state")
    yb = y.reshape(N, f)
    B = float(np.sum((yb - np.roll(yb, 1, 0)) ** 2))
    U = float(0.5 * k_spring * np.sum((yb - np.roll(yb, 1, 0)) ** 2) + E.sum())
    eta = np.sqrt(np.abs(neg))
    log_kz = (-np.log(bN * hb) - 0.5 * np.log(2 * np.pi * bN * hb ** 2) + 0.5 * np.log(B)
              - np.sum(np.log(bN * hb * eta)) - bN * U)

    # the reactant in the same discretization
    xr = np.asarray(reactant_atoms.positions, dtype=np.float64)
    Hr, Er, Fr = bead_hessians(tm, reactant_atoms, xr[None], step, m, max_atoms)
    if gas:
        rigid, _ = external_modes(xr[None], m, reactants, bN)
        check_external(Hr[0], mvec, rigid, Fr, "the reactant fragments")
        if reactant == "fragments":
            labels = np.empty(n, dtype=int)
            for j, group in enumerate(reactants):
                labels[group] = j
            coupling = Hr[0].reshape(n, 3, n, 3).transpose(0, 2, 1, 3)[labels[:, None] != labels[None, :]]
            if np.max(np.abs(coupling)) > 1e-5 * max(1., np.max(np.abs(Hr))):
                raise ValueError("reactant fragments must be separated with negligible interfragment force constants")
        Tr, log_external_ref = external_modes(np.broadcast_to(xr, (N, n, 3)), m, reactants, bN)
        log_kz += log_external - log_external_ref
    elif reactant == "bound":
        Tr = _translations(Hr[0], mvec, N, 1e-6)
        if Tr.shape[1] != trans.shape[1]:
            raise ValueError("the reactant and the transition state have different translational symmetry")
    else:  # every translation of the free atom: its free direction is integrated per unit length below
        Tr = _translations(np.zeros((f, f)), mvec, N, 1e-6)
    lam_r, _ = _projected_eigh(_ring_hessian(np.repeat(Hr, N, 0), mvec, N, k_spring), Tr)
    if (lam_r <= 0).any():
        raise ValueError("the reactant geometry is not a minimum (it has non-positive curvatures besides "
                         "translations)" if reactant == "bound" else "the unbound reactant is not free")
    log_zr = -np.sum(np.log(bN * hb * np.sqrt(lam_r))) - N * bN * Er[0]
    if reactant == "unbound":  # the free translation per unit length: (2 pi beta_N hbar^2)^(-1/2) sqrt(N m)
        log_zr += -0.5 * np.log(2 * np.pi * bN * hb ** 2) + 0.5 * np.log(N * m[0])
    extra = (np.abs(lam) < 1e-9 * np.abs(lam).max()).sum() - 1
    if extra > 0:
        raise ValueError("the instanton has zero modes besides translations and its own (rotations are not "
                         "supported without rigid_rotor=True)")
    log_k = float(log_kz - log_zr + np.log(units.fs))
    return InstantonRate(k=float(np.exp(log_k)), log_k=log_k, crossover=float(crossover),
                         path=(yb / np.sqrt(mvec)).reshape(N, n, 3), action=float(bN * (U - N * Er[0])), B=B,
                         eigenvalues=lam, iterations=it)
