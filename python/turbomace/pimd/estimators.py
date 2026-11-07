"""Physical estimators of a path-integral run (#59).

With ``P`` beads, physical masses and ``beta = 1/(kB T)``, sampled at ``exp(-beta H_P / P)``:

* ``potential``: ``(1/P) sum_s V(q_s)``, the estimator of the potential energy;
* ``kinetic_cv``: the centroid-virial kinetic energy ``3N/(2 beta) - 1/(2P) sum_{s,i} (q_si - qbar_i) . F^V_si``
  with ``F^V`` the forces of the potential alone (no bias, no springs) (Herman, Bruskin and Berne, J. Chem. Phys.
  76, 5150 (1982); Ceriotti et al. 2010);
* ``kinetic_prim``: the primitive estimator ``3NP/(2 beta) - (1/P) sum_{s,i} m_i omega_P^2/2 |q_si - q_{s+1,i}|^2``,
  equal on average but with a variance that grows with ``P`` (a diagnostic);
* ``energy``: ``kinetic_cv + potential``, the quantum total energy;
* ``spring``, ``kinetic_md``: the ring polymer's spring energy and the kinetic energy of its fictitious momenta (bead
  sums, not physical observables);
* ``temperature``: ``2 kinetic_md / (3 N P^2 kB)``, the physical-scale temperature of the fictitious momenta (``T``
  on average);
* ``conserved``: ``H_P + P B + heat``, the extended Hamiltonian with the bias plus the energy the thermostat took
  out (constant up to integration error);
* ``bias``, ``bias_ext``: the physical bias ``B(qbar)`` and ``P B`` in ``H_P``;
* ``rgyr``: the mean over atoms of the radius of gyration ``sqrt((1/P) sum_s |q_si - qbar_i|^2)``.

All estimators are per walker and computed on the device. Unconstrained three-dimensional nuclei are assumed (``3N``
degrees of freedom); a biased run's averages are biased-ensemble averages and need reweighting.
"""

from __future__ import annotations

from .. import units

__all__ = ["FIELDS", "estimators", "radius_of_gyration"]

FIELDS = ("potential", "kinetic_cv", "kinetic_prim", "energy", "spring", "kinetic_md", "temperature", "conserved",
          "bias", "bias_ext", "rgyr")


def radius_of_gyration(state):
    """Per-atom radius of gyration ``[A]`` (Angstrom)."""
    d = state.q - state.centroid()[None]
    return (d * d).sum(-1).mean(0).sqrt()


def estimators(state, energy, forces, heat, bias=None):
    """Dictionary of per-walker tensors ``[W]`` (see the module docstring).

    ``energy`` ``[P, W]`` and ``forces`` ``[P, A, 3]`` are the potential's own (without bias); ``heat`` ``[W]`` the
    energy removed by the thermostat; ``bias`` ``[W]`` the physical centroid bias or ``None``."""
    import torch

    P = state.P
    n = torch.as_tensor(state.counts(), dtype=torch.float64, device=state.device)
    kt = state.kt()
    m = state.masses
    qbar = state.centroid()
    wP = P * kt / units.hbar  # omega_P per walker
    dq = state.q - state.q.roll(-1, 0)
    spring_atom = 0.5 * m * wP[state.walker] ** 2 * (dq * dq).sum(-1).sum(0)  # [A]
    spring = state.walker_sum(spring_atom)
    virial_atom = ((state.q - qbar[None]) * forces).sum(-1).sum(0)  # [A]
    kinetic_cv = 1.5 * n * kt - state.walker_sum(virial_atom) / (2 * P)
    kinetic_prim = 1.5 * n * P * kt - spring / P
    potential = energy.mean(0)
    kinetic_md = state.walker_sum(0.5 * (state.p * state.p).sum(-1).sum(0) / m)
    b = torch.zeros_like(potential) if bias is None else bias
    rg = state.walker_sum(radius_of_gyration(state)) / n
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
    }
