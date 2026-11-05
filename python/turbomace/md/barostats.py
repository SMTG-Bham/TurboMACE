"""Barostats for :func:`turbomace.md.md` (components of :class:`turbomace.md.NPT`).

Written from the papers (formulas in :mod:`turbomace.md.integrators`):

* :class:`CRescale`, isotropic: stochastic cell rescaling, M. Bernetti and G. Bussi, J. Chem. Phys. 153, 114107
  (2020), eq. 5 with the Euler scheme of their Sec. II.4;
* :class:`CRescale`, ``anisotropic=True``: V. Del Tatto, P. Raiteri, M. Bernetti and G. Bussi, Appl. Sci. 12, 1139
  (2022), eqs. 2.16-2.17 and 2.27-2.29 under a hydrostatic target, rotations removed.

Units: pressure in GPa, compressibility in 1/GPa, times in fs.
"""

from __future__ import annotations

import torch
from ase import units

from . import integrators as integ
from .component import Barostat, Stage, finite, positive

__all__ = ["Barostat", "CRescale"]


class CRescale(Barostat):
    """Stochastic cell rescaling (Bernetti and Bussi 2020; anisotropic: Del Tatto et al. 2022).

    After the velocity-Verlet step (and the thermostat), the cell, positions and velocities of every system are
    rescaled once by a stochastic step of the volume (isotropic: ``ln V`` with
    ``P_int = (2K - tr W)/(3V)``, the cell keeps its shape) or of the whole cell (anisotropic: a symmetric 3x3
    rescaling from the pressure tensor ``(2 K - W)/V``, so every length and angle fluctuates, then a rigid rotation
    back to the input cell's orientation). Forces are not recomputed after the change. Samples the
    isothermal-isobaric ensemble with any positive ``compressibility``; it and ``tau`` set how fast the volume
    relaxes. Needs structures periodic in all three directions.

    Parameters
    ----------
    pressure : float
        Target (hydrostatic) pressure in GPa (default 0).
    compressibility : float
        The barostat's estimate of the isothermal compressibility in 1/GPa (default 0.45, water; about 0.005-0.03
        for solids).
    tau : float
        Barostat time constant in fs (default 1000).
    anisotropic : bool
        Fluctuate the full cell instead of only the volume (default ``False``).
    """

    stages = (Stage.POST_STEP,)
    params = ("pressure", "compressibility", "tau", "anisotropic")

    def __init__(self, pressure: float = 0.0, compressibility: float = 0.45, tau: float = 1000.0,
                 anisotropic: bool = False):
        self.pressure = finite("pressure", pressure)
        self.compressibility = positive("compressibility", compressibility)
        self.tau = positive("tau", tau)
        if not isinstance(anisotropic, bool):
            raise ValueError(f"anisotropic must be True or False, got {anisotropic!r}")
        self.anisotropic = anisotropic

    def apply(self, st, stage):
        p0, beta, tau_p = self.pressure * units.GPa, self.compressibility / units.GPa, self.tau * units.fs
        dt, f64 = st.dt, torch.float64
        if self.anisotropic:
            k_tensor = st.kinetic_tensor()
            if st.hash_noise:
                r = integ.barostat_normals_aniso(st.sys_keys, st.nstep, st.seed)
            else:
                r = torch.randn((st.S, 3, 3), dtype=f64, device=st.vel.device, generator=st.gen)
            mu = integ.crescale_mu_aniso(k_tensor, st.W, st.volume, st.kt, p0, beta, tau_p, dt, r)
            st.pos.copy_(torch.einsum("ni,nij->nj", st.pos, mu[st.system]))
            st.vel.copy_(torch.einsum("ni,nij->nj", st.vel, torch.linalg.inv(mu)[st.system]))
            cell = st.cell @ mu
            q = integ.unrotate(cell, st.cell_ref)  # keep the box's orientation (a rigid rotation of everything)
            cell = cell @ q
            for x in (st.pos, st.vel, st.forces):
                x.copy_(torch.einsum("ni,nij->nj", x, q[st.system]))
            st.set_cell(cell, torch.linalg.det(cell).abs())
        else:
            k = st.kinetic()
            tr_w = st.W.diagonal(dim1=1, dim2=2).sum(1)
            if st.hash_noise:
                xi = integ.hashed_normals(st.sys_keys, st.nstep, integ.barostat_stream(st.seed))[:, 0]
            else:
                xi = torch.randn((st.S,), dtype=f64, device=st.vel.device, generator=st.gen)
            deps = integ.crescale_deps(k, tr_w, st.volume, st.kt, p0, beta, tau_p, dt, xi)
            mu = torch.exp(deps / 3)
            st.pos.mul_(mu[st.system][:, None])
            st.vel.div_(mu[st.system][:, None])
            st.set_cell(st.cell * mu[:, None, None], st.volume * mu ** 3)
