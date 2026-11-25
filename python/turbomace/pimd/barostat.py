"""Isotropic constant-pressure path-integral MD: stochastic cell rescaling of the centroids (#65).

**Which coordinates scale.** Write every bead as its centroid plus an internal displacement,
``q_si = qbar_i + u_si``. A volume change scales the cell and the centroids (``qbar = L s`` with fractional
centroids ``s``) and leaves the internal displacements and every momentum unchanged. The derivation below is this
module's own; Martyna, Hughes and Tuckerman, J. Chem. Phys. 110, 3275 (1999) treat constant-pressure path
integrals with the centroid-virial pressure. Sampled at ``exp(-beta H_P / P)`` with
``exp(-beta P0 V)``, the joint density of ``eps = ln V``, ``s``, ``u`` and the momenta is

``pi ~ exp(-beta P0 V) V^(N+1) exp(-(beta/P) [K + Phi(L s, u; L)])``,

``V^N`` from the centroids' fractional coordinates and ``V`` from ``dV = V d eps``. Its derivative,

``d ln pi / d eps = beta V [P_cv + kB T/V - P0]``,

contains exactly the instantaneous centroid-virial pressure ``P_cv = N kB T/V + (1/(3 V P)) sum_s [tr W_s -
sum_i u_si . F_si]`` (``W_s = -dE_s/dstrain``): the trace of :mod:`turbomace.pimd`'s ``pressure_cv`` tensor
(#524), which is therefore the generalised force on the volume, not only its average.

**The step** (Bernetti and Bussi, J. Chem. Phys. 153, 114107 (2020): first-order stochastic cell rescaling, here on
the centroids alone). Overdamped Langevin dynamics of ``eps`` at fixed ``s``, ``u`` and momenta, with the diffusion
``D = kB T beta_T / (V tau)`` of a barostat compressibility ``beta_T`` and time constant ``tau``, is
``d eps = [D d ln pi/d eps + dD/d eps] dt + sqrt(2 D dt) xi``; the Ito term ``dD/d eps = -D`` cancels the
``kB T/V``, leaving

``d eps = -(beta_T / tau) (P0 - P_cv) dt + sqrt(2 kB T beta_T dt / (V tau)) xi``,

then ``cell -> mu cell`` and ``qbar -> mu qbar`` (every bead of an atom moves with its centroid) with
``mu = exp(d eps / 3)``. It samples the isothermal-isobaric ensemble up to the time step's error for any positive
``beta_T`` and ``tau``, which only set how fast the volume relaxes. ``xi`` is one counter-based normal per walker
and step. The step uses the forces and strain derivative of the configuration it scales; as in
:class:`turbomace.md.CRescale`, they are not recomputed after it (the next force call, after the free ring-polymer
step, is at the new cell).

**A centroid bias** ``B(qbar)`` enters the density once, as ``exp(-beta B)`` (it is ``P B`` in ``H_P + P B``, sampled
at ``exp(-beta (H_P + P B)/P)``). At fixed fractional centroids ``d B / d eps = (1/3) tr(dB/dstrain)``, so the
barostat's pressure is ``P_cv - tr(dB/dstrain)/(3 V)``, with the ``dB/dstrain`` every bias returns (PLUMED's virial).
The logged ``pressure_cv`` stays the model's.

Isotropic and fully periodic only, on the CPU and CUDA (not Metal models). The extended quantity
``conserved`` does not include the barostat's exchange of energy, so it is not conserved under the barostat.
"""

from __future__ import annotations

from .. import units
from .._validation import Params, finite, positive

__all__ = ["CentroidBarostat", "barostat_from_dict"]


class CentroidBarostat(Params):
    """Isotropic stochastic cell rescaling of the centroids for :func:`turbomace.pimd.pimd` (module docstring).

    Parameters
    ----------
    pressure : float
        Target pressure in GPa (default 0).
    compressibility : float
        The barostat's estimate of the isothermal compressibility in 1/GPa (default 0.45, water; about
        0.005-0.03 for solids).
    tau : float
        Time constant in fs (default 1000).
    """

    params = ("pressure", "compressibility", "tau")

    def __init__(self, pressure: float = 0.0, compressibility: float = 0.45, tau: float = 1000.0):
        self.pressure = finite("pressure", pressure)
        self.compressibility = positive("compressibility", compressibility)
        self.tau = positive("tau", tau)

    def deps(self, p_cv, volume, kt, dt, xi):
        """``d eps`` of every walker: ``p_cv`` the centroid-virial pressure (eV/A^3), ``volume`` (A^3), ``kt``
        (eV), ``dt`` (internal time) and ``xi`` (standard normals), all ``[W]`` tensors but ``dt``."""
        import torch

        p0, beta, tau = self.pressure * units.GPa, self.compressibility / units.GPa, self.tau * units.fs
        return -(beta / tau) * (p0 - p_cv) * dt + torch.sqrt(2.0 * kt * beta * dt / (volume * tau)) * xi


def barostat_from_dict(d):
    """The barostat of :meth:`CentroidBarostat.to_dict` (``None`` for none)."""
    if d is None:
        return None
    d = dict(d)
    name = d.pop("type", None)
    if name != "CentroidBarostat":
        raise ValueError(f"unknown path-integral barostat {name!r}")
    return CentroidBarostat(**d)
