"""Single-bead generalised Langevin equation for quantum thermostat sampling."""

import numpy as np
import torch

from ..pimd.gle import PIGLET, _factor
from . import integrators as integ
from .component import RestartableBath, Stage, Thermostat


class GLE(RestartableBath, Thermostat):
    """Single-bead GLE applied at the middle of velocity Verlet (BAOAB).

    A (fs⁻¹) and C (kelvin) are square matrices for the scaled velocity and its
    auxiliary momenta. The fit belongs to a fixed temperature. A single-bead
    GLE4MD i-PI thermostat can also be read with from_xml.
    """

    params = ("A", "C", "temperature")
    stages = (Stage.MID,)
    state_tags = {"aux": "atom", "heat": "atom"}
    graph_safe = True
    restart_key = "turbomace_gle"

    def __init__(self, A, C, temperature):
        self.fit = PIGLET(np.asarray(A)[None], np.asarray(C)[None], temperature)
        self.A, self.C = self.fit.A[0].tolist(), self.fit.C[0].tolist()
        self.temperature = self.fit.temperature
        if self.fit.C[0, 0, 0] <= 0:
            raise ValueError("GLE requires a positive physical momentum variance")

    @classmethod
    def from_xml(cls, file, *, temperature=None):
        fit = PIGLET.from_xml(file, temperature=temperature)
        if len(fit.A) != 1:
            raise ValueError("classical MD requires a single-bead GLE fit")
        return cls(fit.A[0], fit.C[0], fit.temperature)

    def restart_shape(self, field, atoms):
        return (atoms, 3, len(self.A) - 1) if field == "aux" else (atoms,)

    def _draw(self, st, n, step, initialise=False):
        shape = (len(st.mass), 3, n)
        if not st.hash_noise and not initialise:
            return torch.randn(shape, dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
        base = integ.langevin_stream(st.seed)
        return torch.stack([integ.hashed_normals(st.keys, step, base + i) for i in range(n)], dim=-1)

    def init_state(self, st):
        from ase import units

        if st.kt_schedule is not None or not torch.allclose(st.kt, torch.full_like(st.kt, units.kB * self.temperature)):
            raise ValueError("GLE fit requires its fixed physical temperature")
        # Preserve supplied velocities. Initialise auxiliaries from their conditional Gaussian
        # given the physical mass-scaled momentum y = sqrt(m)*v.
        cov = self.fit.C[0] * units.kB
        coupling = cov[1:, 0] / cov[0, 0]
        if len(coupling):
            conditional = cov[1:, 1:] - np.outer(coupling, cov[0, 1:])
            root = st.vel.new_tensor(_factor(conditional[None])[0])
            z = self._draw(st, len(coupling), -1, initialise=True)
            y = st.mass.sqrt()[:, None] * st.vel
            aux = y[..., None] * st.vel.new_tensor(coupling) + z @ root.T
        else:
            aux = st.vel.new_empty((len(st.mass), 3, 0))
        return dict(aux=aux, heat=st.mass.new_zeros(len(st.mass)))

    def apply(self, st, stage):
        def coefficients():
            drift, noise = self.fit.propagator(st.timestep)
            return st.vel.new_tensor(drift[0]), st.vel.new_tensor(noise[0]), st.mass.sqrt()[:, None]

        drift, noise, sqrt_mass = st.cached(("gle", id(self)), coefficients)
        aux, heat = st.cstate["aux"], st.cstate["heat"]
        old = torch.cat(((st.vel * sqrt_mass)[..., None], aux), dim=-1)
        normal = self._draw(st, len(drift), st.nstep)
        new = old @ drift.T + normal @ noise.T
        aux.copy_(new[..., 1:])
        st.vel.copy_(new[..., 0] / sqrt_mass)
        if st.fix_com:
            st.remove_com_velocity()
        heat.add_(0.5 * (old.square().sum((1, 2)) - aux.square().sum((1, 2))
                         - st.mass * st.vel.square().sum(1)))

    def energy(self, st):
        return st.sum(st.cstate["heat"] + 0.5 * st.cstate["aux"].square().sum((1, 2)))
