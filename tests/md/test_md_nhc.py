"""Nose-Hoover chain thermostat (turbomace.md.NoseHooverChain).

Checks the class contract (validation, repr, to_dict/from_dict), the Suzuki-Yoshida weights, the conserved quantity
of the extended system (its formula, with the second-order dt^2 error of the reversible integrator of Martyna,
Tuckerman, Tobias and Klein 1996), time reversibility of the step, the canonical kinetic-energy distribution and
independence of the batching. The ``md`` driver runs on Lennard-Jones argon (``relax_helpers``); the long
statistical runs drive ``MDStepper`` directly on batches of trapped Lennard-Jones clusters (the same step code
without the neighbour list, so they stay short on a shared CPU).
"""

import math

import numpy as np
import pytest
import torch
from ase import units

from support.devices import requires_cuda
from support.relax_helpers import EPS, SIGMA, LJModel, thermal_argon
from turbomace.md import NVT, NoseHooverChain, Stage, Thermostat, ensemble_from_dict, MD
from turbomace.md import _chain, thermostats
from turbomace.md.stepper import MDState, MDStepper

torch.set_default_dtype(torch.float64)

T = 60.0


def argon(cells=(2, 2, 2), temperature=T, seed=0):
    return thermal_argon(cells, temperature, seed)


# ---------------------------------------------------------------- the class

@pytest.mark.parametrize("nhc", [NoseHooverChain(tau=50.0, chain_length=1, n_respa=4, n_yoshida=7)], ids=repr)
def test_round_trip_and_repr(nhc):
    assert eval(repr(nhc)) == nhc
    assert Thermostat.from_dict(nhc.to_dict()) == nhc
    ens = NVT(nhc)
    assert ensemble_from_dict(ens.to_dict()) == ens and eval(repr(ens)) == ens
    assert nhc.stages == (Stage.PRE_STEP, Stage.POST_STEP)
    assert repr(NoseHooverChain()) == "NoseHooverChain(tau=100.0, chain_length=3, n_respa=1, n_yoshida=3)"


@pytest.mark.parametrize("kw", [dict(chain_length=2.0), dict(chain_length=True), dict(n_respa=1.5), dict(n_yoshida=2),
                                dict(n_yoshida=None)])
def test_invalid_arguments(kw):
    with pytest.raises(ValueError):
        NoseHooverChain(**kw)


@pytest.mark.parametrize("n", [1, 3, 5, 7])
def test_suzuki_yoshida_weights(n):
    """Symmetric, summing to one; the higher orders cancel the third (and for 7, fifth) power error terms."""
    w = np.array(thermostats._yoshida_weights(n))
    assert len(w) == n and np.allclose(w, w[::-1]) and math.isclose(w.sum(), 1.0, abs_tol=1e-14)
    if n > 1:
        assert abs((w ** 3).sum()) < 1e-12
    if n == 7:
        assert abs((w ** 5).sum()) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, requires_cuda])])
@pytest.mark.parametrize("length,steps,order", [(1, 1, 1), (3, 1, 3), (4, 2, 7)])
def test_native_half_step_matches_the_tensor_operations(device, length, steps, order, monkeypatch):
    """The CPU loop and the CUDA kernel give the values of the PyTorch operations to rounding, for every system of a
    batch and over many steps, and a system's values do not depend on the batch."""
    S = 70  # (more than one block of the kernel)
    rng = np.random.default_rng(0)
    f64 = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)  # noqa: E731
    kt = f64(units.kB * rng.uniform(50, 900, S))
    ndof = f64(rng.integers(3, 300, S))
    q = _chain.masses(ndof, kt, 40.0 * units.fs, length)
    start = [f64(rng.normal(size=(S, length))), f64(rng.normal(size=(S, length))) * q.sqrt() * kt.sqrt()[:, None]]
    ke2 = ndof * kt * f64(rng.uniform(0.5, 1.5, S))

    def run(rows=slice(None)):
        xi, p = (x[rows].clone() for x in start)
        k, scales = ke2[rows].clone(), []
        for _ in range(20):
            scales.append(_chain.half_step(xi, p, q[rows], k, ndof[rows], kt[rows], 0.5 * units.fs, steps, order))
            k = k * scales[-1] ** 2
        return xi, p, torch.stack(scales)

    assert _chain._native_half_step(*start, q, ke2, ndof, kt, 1, [0.0]) is not None
    assert _chain._native_half_step(*(x.float() for x in (*start, q, ke2, ndof, kt)), 1, [0.0]) is None  # (double only)
    native, alone = run(), run(slice(66, 67))
    monkeypatch.setattr(_chain, "_native_half_step", lambda *a: None)
    tensor = run()
    assert (native[2] != 1).all()
    for a, b, c in zip(native, tensor, alone):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-13)
        assert torch.equal((a[:, 66:67] if a is native[2] else a[66:67]), c)


# ---------------------------------------------------------------- conserved quantity and reversibility

class _TrappedLJ(MDState):
    """``S`` independent clusters of ``n`` Lennard-Jones argon atoms (the parameters of ``relax_helpers``, no
    cutoff) in a weak harmonic trap, driven by MDStepper directly: no neighbour list, so long runs are cheap. The
    trap breaks translation invariance, so every system has ``N_f = 3n``."""

    K_TRAP = 0.002  # eV/A^2

    def __init__(self, nhc, S=1, n=8, temperature=T, timestep=4.0, seed=0):
        rng = np.random.default_rng(seed)
        grid = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)], dtype=float)[:n]
        pos = (grid - grid.mean(0)) * 3.8
        self.S, self.n, self.timestep = S, n, timestep
        self.dt = timestep * units.fs
        self.pos = torch.as_tensor(np.concatenate([pos + rng.normal(scale=0.1, size=pos.shape) for _ in range(S)]))
        self.mass = torch.full((S * n,), 39.948)
        self.inv_mass = 1.0 / self.mass
        kt = units.kB * temperature
        self.vel = torch.as_tensor(rng.normal(size=(S * n, 3))) * torch.sqrt(kt * self.inv_mass)[:, None]
        self.system = torch.arange(S).repeat_interleave(n)
        self.kt = torch.full((S,), kt)
        self.dof = torch.full((S,), 3.0 * n)
        self.comp_state = [nhc.init_state(self)]
        self.forces = self.force()

    @classmethod
    def energy_of(cls, x):
        """Energy of every cluster, ``x`` ``(S, n, 3)``."""
        d = x[:, :, None, :] - x[:, None, :, :]
        n = x.shape[1]
        off = ~torch.eye(n, dtype=torch.bool)
        r2 = (d * d).sum(-1)[:, off]
        s6 = (SIGMA ** 2 / r2) ** 3
        return 2 * EPS * (s6 * s6 - s6).sum(1) + 0.5 * cls.K_TRAP * (x * x).sum((1, 2))

    def potential(self):
        return self.energy_of(self.pos.reshape(self.S, self.n, 3))

    def force(self):
        x = self.pos.detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(self.energy_of(x.reshape(self.S, self.n, 3)).sum(), x)
        return -g

    def run(self, stepper, steps, every=0):
        out = []
        for i in range(steps):
            self.nstep = i + 1
            stepper.before_forces(self)
            self.forces = self.force()
            stepper.after_forces(self)
            if every and (i + 1) % every == 0:
                out.append(self.kinetic().clone())
        return torch.stack(out).numpy() if out else None


@pytest.mark.parametrize("nhc", [NoseHooverChain(tau=40.0, chain_length=4, n_respa=2, n_yoshida=7)], ids=repr)
def test_time_reversible(nhc):
    """Integrate forward, reverse the particle and thermostat momenta, integrate back: the start returns.

    The chain dynamics is chaotic (rounding is amplified exponentially), so the check runs 60 steps, long enough
    for the particles and the chains of both systems to move, and compares relative to the excursion."""
    st = _TrappedLJ(nhc, S=2, temperature=40.0, seed=1)
    stepper = MDStepper(NVT(nhc))
    x0, v0 = st.pos.clone(), st.vel.clone()
    st.run(stepper, 60)
    dx, dv = (st.pos - x0).abs().max(), (st.vel - v0).abs().max()
    xi = st.comp_state[0]["xi"].abs().max()
    assert dx > 0.05 and dv > 0.1 * v0.abs().max() and xi > 0
    st.vel.neg_()
    st.comp_state[0]["p_xi"].neg_()
    st.run(stepper, 60)
    assert (st.pos - x0).abs().max() < 1e-6 * dx
    assert (st.vel + v0).abs().max() < 1e-6 * dv
    assert st.comp_state[0]["xi"].abs().max() < 1e-6 * xi  # the thermostat positions are back at zero too


def test_conserved_quantity_of_the_stepper_matches_the_formula():
    """``energy`` returns sum p^2/2Q + N_f kT xi_1 + kT sum_{j>1} xi_j per system, and H' is conserved per system
    with a second-order error."""
    nhc = NoseHooverChain(tau=100.0)
    drift = {}
    for dt in (4.0, 2.0):
        st = _TrappedLJ(nhc, S=3, temperature=20.0, timestep=dt, seed=2)
        st.kt = units.kB * torch.tensor([30.0, 60.0, 90.0])  # each system its own target
        stepper = MDStepper(NVT(nhc))

        def h():
            return st.potential() + st.kinetic() + stepper.extended_energy(st)

        h0, k0 = h(), st.kinetic()
        st.run(stepper, int(800 / dt))
        cs, q = st.comp_state[0], nhc._masses(st)
        expect = (cs["p_xi"] ** 2 / (2 * q)).sum(1) + st.dof * st.kt * cs["xi"][:, 0] + st.kt * cs["xi"][:, 1:].sum(1)
        torch.testing.assert_close(stepper.extended_energy(st), expect, rtol=1e-12, atol=0)
        tau = 100.0 * units.fs
        torch.testing.assert_close(q[:, 0], st.dof * st.kt * tau ** 2, rtol=1e-14, atol=0)
        torch.testing.assert_close(q[:, 2], st.kt * tau ** 2, rtol=1e-14, atol=0)
        drift[dt] = float((h() - h0).abs().max())
        assert float((st.kinetic() - k0).abs().min()) > 20 * drift[dt]  # the bath did move energy in
    assert drift[4.0] < 1e-3 * float(units.kB * 90 * 24)
    assert 2.5 < drift[4.0] / drift[2.0] < 6.0


# ---------------------------------------------------------------- batching

def test_batching_does_not_change_the_trajectories():
    """The chains are per system: three structures together follow the trajectories they follow alone."""
    starts = [argon(temperature=t, seed=s) for s, t in enumerate((30.0, 60.0, 90.0))]
    temps = [50.0, 70.0, 40.0]
    ens = NVT(NoseHooverChain(tau=60.0, chain_length=2))
    together = MD(LJModel(), ensemble=ens, timestep=4.0, log_interval=20).run(starts, temperature=temps, steps=60)
    for at, t, r in zip(starts, temps, together):
        alone = MD(LJModel(), ensemble=ens, timestep=4.0, log_interval=20).run([at], temperature=t, steps=60)[0]
        np.testing.assert_allclose(r.atoms.positions, alone.atoms.positions, rtol=0, atol=1e-11)
        np.testing.assert_allclose(r.log["conserved"], alone.log["conserved"], rtol=0, atol=1e-11)


# ---------------------------------------------------------------- sampling

N_F = 24  # 8 trapped atoms


@pytest.fixture(scope="module")
def nhc_kinetic():
    """Kinetic energies of 64 trapped clusters (one batch, one chain each), after 400 fs, every 5 steps."""
    st = _TrappedLJ(NoseHooverChain(tau=100.0), S=64, temperature=T, seed=7)
    stepper = MDStepper(NVT(NoseHooverChain(tau=100.0)))
    st.run(stepper, 100)
    return st.run(stepper, 1500, every=5).ravel()


def test_canonical_kinetic_energy_distribution(nhc_kinetic):
    """Kinetic energy is Gamma(N_f/2, kT): mean N_f kT/2, variance N_f (kT)^2/2, skewness 2/sqrt(N_f/2)."""
    k, kt, shape = nhc_kinetic, units.kB * T, 0.5 * N_F
    assert abs(k.mean() / (shape * kt) - 1) < 0.02
    assert abs(k.var() / (shape * kt * kt) - 1) < 0.1
    skew = ((k - k.mean()) ** 3).mean() / k.std() ** 3
    assert abs(skew - 2 / math.sqrt(shape)) < 0.15
