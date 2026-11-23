"""Physical estimators of a path-integral run (#59).

With ``P`` beads, physical masses and ``beta = 1/(kB T)``, sampled at ``exp(-beta H_P / P)``:

* ``potential``: ``(1/P) sum_s V(q_s)``, the estimator of the potential energy;
* ``kinetic_cv``: the centroid-virial kinetic energy ``3N/(2 beta) - 1/(2P) sum_{s,i} (q_si - qbar_i) . F^V_si``
  with ``F^V`` the forces of the potential alone (no bias, no springs) (Herman, Bruskin and Berne, J. Chem. Phys.
  76, 5150 (1982); Ceriotti et al. 2010);
* ``kinetic_prim``: the primitive estimator ``3NP/(2 beta) - (1/P) U`` with ``U`` the spring energy
  (``sum_{s,i} m_i omega_P^2/2 |q_si - q_{s+1,i}|^2`` for Trotter springs, ``sum_{k,i} m_i omega_ki^2/2 |Q_ki|^2`` in
  normal modes for any other circulant springs, such as Eco's, :mod:`turbomace.pimd.eco`), equal on average but
  with a variance that grows with ``P`` (a diagnostic);
* ``energy``: ``kinetic_cv + potential``, the quantum total energy;
* ``spring``, ``kinetic_md``: the ring polymer's spring energy and the kinetic energy of its fictitious momenta (bead
  sums, not physical observables);
* ``temperature``: ``2 kinetic_md / (3 N P^2 kB)``, the physical-scale temperature of the fictitious momenta (``T``
  on average);
* ``conserved``: ``H_P + P B + heat``, the extended Hamiltonian with the bias plus the energy the thermostat took
  out (constant up to integration error);
* ``bias``, ``bias_ext``: the physical bias ``B(qbar)`` and ``P B`` in ``H_P``;
* ``rgyr``: the mean over atoms of the radius of gyration ``sqrt((1/P) sum_s |q_si - qbar_i|^2)``;
* ``ti_correction``: the Takahashi-Imada correction ``dV = (eps^2 hbar^2/(24 P)) sum_{s,i} |F^V_si|^2/m_i`` with
  ``eps = beta/P`` (eV), from the forces already computed (#136). The Takahashi-Imada partition function, fourth
  order in ``1/P`` against Trotter's second, is the Trotter one reweighted by ``exp(-beta dV)``; derivatives of its
  logarithm give the fourth-order estimators of :func:`takahashi_imada` (Takahashi and Imada, J. Phys. Soc. Jpn.
  53, 3765 (1984); Jang, Jang and Voth, J. Chem. Phys. 115, 7832 (2001)). It is derived for Trotter springs, so an
  Eco run logs NaN.

:func:`kinetic_cv_atoms` splits ``kinetic_cv`` by atom, ``K_i = 3/(2 beta) - 1/(2P) sum_s (q_si - qbar_i) . F^V_si``
(the per-atom terms sum to ``kinetic_cv``); with the mass derivative ``dF/dm_i = -<K_i>/m_i`` it gives isotope free
energies by thermodynamic integration (Ceriotti and Markland, J. Chem. Phys. 138, 014112 (2013)).

All estimators are per walker and computed on the device. Unconstrained three-dimensional nuclei are assumed (``3N``
degrees of freedom); a biased run's averages are biased-ensemble averages and need reweighting.
"""

from __future__ import annotations

from .. import units

__all__ = ["FIELDS", "TI_FIELDS", "estimators", "kinetic_cv_atoms", "radius_of_gyration", "takahashi_imada"]

FIELDS = ("potential", "kinetic_cv", "kinetic_prim", "energy", "spring", "kinetic_md", "temperature", "conserved",
          "bias", "bias_ext", "rgyr", "ti_correction")

#: Log fields with a Takahashi-Imada estimator, and the multiple of ``ti_correction`` each adds (#136).
TI_FIELDS = {"potential": 2.0, "kinetic_prim": 1.0, "energy": 3.0, "rgyr": 0.0}


def radius_of_gyration(state):
    """Per-atom radius of gyration ``[A]`` (Angstrom)."""
    d = state.q - state.centroid()[None]
    return (d * d).sum(-1).mean(0).sqrt()


def kinetic_cv_atoms(state, forces):
    """Per-atom centroid-virial kinetic energy ``[A]`` (eV), from the potential's own forces ``[P, A, 3]``."""
    virial_atom = ((state.q - state.centroid()[None]) * forces).sum(-1).sum(0)
    return 1.5 * state.kt_atom() - virial_atom / (2 * state.P)


def estimators(state, energy, forces, heat, bias=None, springs=None):
    """Dictionary of per-walker tensors ``[W]`` (see the module docstring).

    ``energy`` ``[P, W]`` and ``forces`` ``[P, A, 3]`` are the potential's own (without bias); ``heat`` ``[W]`` the
    energy removed by the thermostat; ``bias`` ``[W]`` the physical centroid bias or ``None``. ``springs``: ``None``
    for Trotter springs, or ``(C, omega, blocks)`` (the normal-mode transform, the mode frequencies ``[P, A]`` and the
    walkers' atom ranges, as the integrator uses them) for any other circulant springs."""
    import torch

    P = state.P
    n = torch.as_tensor(state.counts(), dtype=torch.float64, device=state.device)
    kt = state.kt()
    m = state.masses
    if springs is None:
        wP = P * kt / units.hbar  # omega_P per walker
        dq = state.q - state.q.roll(-1, 0)
        spring_atom = 0.5 * m * wP[state.walker] ** 2 * (dq * dq).sum(-1).sum(0)  # [A]
    else:
        from .normal_modes import to_modes

        C, omega, blocks = springs
        Q = to_modes(C, state.q, blocks)
        spring_atom = 0.5 * m * (omega * omega * (Q * Q).sum(-1)).sum(0)  # [A]
    spring = state.walker_sum(spring_atom)
    kinetic_cv = state.walker_sum(kinetic_cv_atoms(state, forces))
    kinetic_prim = 1.5 * n * P * kt - spring / P
    potential = energy.mean(0)
    kinetic_md = state.walker_sum(0.5 * (state.p * state.p).sum(-1).sum(0) / m)
    b = torch.zeros_like(potential) if bias is None else bias
    rg = state.walker_sum(radius_of_gyration(state)) / n
    f2m = state.walker_sum((forces * forces).sum(-1).sum(0) / m)  # sum_{s,i} |F_si|^2 / m_i
    eps_hbar = units.hbar / (P * kt)  # eps hbar = beta hbar / P per walker
    ti = eps_hbar * eps_hbar * f2m / (24.0 * P)
    if springs is not None:  # derived for Trotter springs only
        ti = torch.full_like(ti, float("nan"))
    return {
        "potential": potential,
        "kinetic_cv": kinetic_cv,
        "kinetic_prim": kinetic_prim,
        "energy": kinetic_cv + potential,
        "spring": spring,
        "kinetic_md": kinetic_md,
        "temperature": 2.0 * kinetic_md / (3.0 * n * P * P * units.kB),
        "conserved": kinetic_md + spring + energy.sum(0) + P * b + heat,
        "bias": b,
        "bias_ext": P * b,
        "rgyr": rg,
        "ti_correction": ti,
    }


def takahashi_imada(log, name: str, temperature: float):
    """Takahashi-Imada estimator of log field ``name`` (#136): ``(values, log_weights)``, the per-row estimator and
    ``-beta ti_correction``, for :func:`~turbomace.pimd.statistics.reweighted_mean`.

    With ``Z_TI = Z_Trotter <exp(-beta dV)>``, the mass derivative gives the kinetic energy
    ``<w (kinetic_prim + dV)>/<w>`` and the temperature derivative the total ``<w (kinetic_prim + potential +
    3 dV)>/<w>``, so the potential is ``<w (potential + 2 dV)>/<w>`` (``w = exp(-beta dV)``). Each is fourth order
    in ``1/P``. ``energy`` here is the primitive form, not the logged ``kinetic_cv +
    potential``. For ``rgyr`` the weighted mean gives the geometry of the finite-P TI paths.
    Use ``PIMDResult.mean("kinetic_cv", reweight="ti")`` for the virial estimator, which also has an
    unweighted term."""
    import numpy as np

    if name not in TI_FIELDS:
        hint = " (use PIMDResult.mean for the centroid-virial estimator)" if name == "kinetic_cv" else ""
        raise ValueError(f"no Takahashi-Imada estimator for {name!r}{hint}; available: {', '.join(TI_FIELDS)}")
    if "ti_correction" not in log.dtype.names or np.isnan(log["ti_correction"]).any():
        raise ValueError("the log has no ti_correction: it was written by an older TurboMACE (rerun to reweight) or "
                         "by an Eco run (path_integral='eco'), which has no Takahashi-Imada estimator")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    dv = log["ti_correction"]
    if not np.isfinite(dv).all():
        raise ValueError("nonfinite ti_correction in log")
    base = log["kinetic_prim"] + log["potential"] if name == "energy" else log[name]
    return base + TI_FIELDS[name] * dv, -dv / (units.kB * float(temperature))
