"""Test helpers for the MTK barostats: a deterministic particle Nose-Hoover chain built on the private chain helper
(a fixed test thermostat, not the public :class:`turbomace.md.NoseHooverChain`), a no-op thermostat for NPH runs, and
a cheap analytic Lennard-Jones model for the statistical tests."""

import torch
from ase import units

from support.stub_model import StubModel
from turbomace.md import Stage, Thermostat
from turbomace.md import _chain


class ChainNVTForTests(Thermostat):
    """Nose-Hoover chain on the particle momenta (Martyna, Klein and Tuckerman 1992), half steps at PRE_STEP and
    POST_STEP; its energy enters the log's conserved quantity.

    The same propagator (``turbomace.md._chain``) as the public :class:`turbomace.md.NoseHooverChain`, kept apart on
    purpose so the MTK tests do not move with it: one Trotter step of order 3 per half step (no ``n_respa`` or
    ``n_yoshida``), chain masses from the unclamped ``st.dof``, made once per batch (they do not follow a
    target-temperature ramp), and no check of the target temperature."""

    stages = (Stage.PRE_STEP, Stage.POST_STEP)
    params = ("tau", "length")
    state_tags = {"xi": "sys", "pxi": "sys"}

    def __init__(self, tau=100.0, length=3):
        self.tau, self.length = float(tau), int(length)

    def _q(self, st):
        return st.cached(("test_nhc", self.tau, self.length),
                         lambda: _chain.masses(st.dof, st.kt, self.tau * units.fs, self.length))

    def init_state(self, st):
        z = torch.zeros((st.S, self.length), dtype=torch.float64, device=st.kt.device)
        return {"xi": z, "pxi": z.clone()}

    def apply(self, st, stage):
        cs = st.cstate
        scale = _chain.half_step(cs["xi"], cs["pxi"], self._q(st), 2 * st.kinetic(), st.dof, st.kt, 0.5 * st.dt)
        st.vel.mul_(scale[st.system][:, None])

    def energy(self, st):
        cs = st.cstate
        return _chain.energy(cs["xi"], cs["pxi"], self._q(st), st.dof, st.kt)


class NoThermostatForTests(Thermostat):
    """No thermostat (NPH with an MTK barostat)."""

    stages = ()
    params = ()


class FastLJ(StubModel):
    """Shifted-force Lennard-Jones (argon) with analytic forces and virial and a short cutoff (two neighbour
    shells): the duck-typed model interface of ``relax_helpers.LJModel``, a few times cheaper, for statistical
    tests that need many steps."""

    def __init__(self, rc=6.0, sigma=3.4, eps=0.0104):
        super().__init__()
        self.r_max, self.sigma, self.eps = rc, sigma, eps
        s6 = (sigma / rc) ** 6
        self._erc = 4 * eps * (s6 * s6 - s6)
        self._drc = 4 * eps * (-12 * s6 * s6 + 6 * s6) / rc

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True):
        snd, rcv = sender.long(), receiver.long()
        vec = positions[rcv] - positions[snd] + shifts
        r = torch.linalg.vector_norm(vec, dim=-1)
        inside = r < self.r_max
        rr = torch.where(inside, r, torch.full_like(r, self.r_max))
        s6 = (self.sigma / rr) ** 6
        e = 4 * self.eps * (s6 * s6 - s6) - self._erc - (rr - self.r_max) * self._drc
        de = 4 * self.eps * (-12 * s6 * s6 + 6 * s6) / rr - self._drc
        e = torch.where(inside, 0.5 * e, torch.zeros_like(e))
        g = torch.where(inside, 0.5 * de / rr, torch.zeros_like(de))[:, None] * vec  # dE/dvec (each pair twice)
        sysk = system.long()[snd]
        out = {"energy": positions.new_zeros(n_systems).index_add(0, sysk, e)}
        if forces:
            out["forces"] = positions.new_zeros(positions.shape).index_add(0, snd, g).index_add(0, rcv, -g)
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, sysk, vec[:, :, None] * g[:, None, :])
        return out
