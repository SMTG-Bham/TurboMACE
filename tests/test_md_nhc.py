"""Nose-Hoover chain thermostat (turbomace.md.NoseHooverChain, #45).

Checks the class contract (validation, repr, to_dict/from_dict), the Suzuki-Yoshida weights, the conserved quantity
of the extended system (bounded, with the second-order dt^2 error of the reversible integrator of Martyna, Tuckerman,
Tobias and Klein 1996), time reversibility of the step, the canonical kinetic-energy distribution, independence of
the batching (also when a batch is requeued), and the sampled kinetic-energy moments against ASE's
``NoseHooverChainNVT`` used as a black box. The ``md`` driver runs on Lennard-Jones argon (``relax_helpers``); the
long statistical runs drive ``MDStepper`` directly on batches of trapped Lennard-Jones clusters (the same step
code without the neighbour list, so they stay short on a shared CPU).
"""

import math

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from relax_helpers import EPS, SIGMA, LJModel
from turbomace.md import NVE, NVT, NoseHooverChain, Stage, Thermostat, ensemble_from_dict, md
from turbomace.md import thermostats
from turbomace.md.stepper import MDState, MDStepper

torch.set_default_dtype(torch.float64)

T = 60.0


def argon(cells=(2, 2, 2), temperature=T, seed=0):
    at = bulk("Ar", "fcc", a=5.26, cubic=True) * cells
    MaxwellBoltzmannDistribution(at, temperature_K=temperature, rng=np.random.default_rng(seed))
    Stationary(at)
    return at


# ---------------------------------------------------------------- the class

@pytest.mark.parametrize("nhc", [NoseHooverChain(), NoseHooverChain(tau=50.0, chain_length=1, n_respa=4, n_yoshida=7),
                                 NoseHooverChain(25, 5, 2, 5)], ids=repr)
def test_round_trip_and_repr(nhc):
    assert eval(repr(nhc)) == nhc
    assert Thermostat.from_dict(nhc.to_dict()) == nhc
    ens = NVT(nhc)
    assert ensemble_from_dict(ens.to_dict()) == ens and eval(repr(ens)) == ens
    assert nhc.stages == (Stage.PRE_STEP, Stage.POST_STEP)
    assert repr(NoseHooverChain()) == "NoseHooverChain(tau=100.0, chain_length=3, n_respa=1, n_yoshida=3)"


@pytest.mark.parametrize("kw", [dict(tau=0), dict(tau=-1), dict(tau=float("nan")), dict(tau="x"),
                                dict(chain_length=0), dict(chain_length=2.0), dict(chain_length=True),
                                dict(n_respa=0), dict(n_respa=1.5), dict(n_yoshida=2), dict(n_yoshida=9),
                                dict(n_yoshida=None)])
def test_invalid_arguments(kw):
    with pytest.raises(ValueError):
        NoseHooverChain(**kw)


def test_zero_temperature_is_rejected():
    with pytest.raises(ValueError, match="positive temperature"):
        md([argon()], LJModel(), ensemble=NVT(NoseHooverChain()), temperature=0.0, steps=1)


@pytest.mark.parametrize("n", [1, 3, 5, 7])
def test_suzuki_yoshida_weights(n):
    """Symmetric, summing to one; the higher orders cancel the third (and for 7, fifth) power error terms."""
    w = np.array(thermostats._yoshida_weights(n))
    assert len(w) == n and np.allclose(w, w[::-1]) and math.isclose(w.sum(), 1.0, abs_tol=1e-14)
    if n > 1:
        assert abs((w ** 3).sum()) < 1e-12
    if n == 7:
        assert abs((w ** 5).sum()) < 1e-12


# ---------------------------------------------------------------- conserved quantity and reversibility

def test_nve_logs_the_total_energy_as_conserved():
    r = md([argon()], LJModel(), ensemble=NVE(), steps=20, log_interval=5)[0]
    np.testing.assert_allclose(r.log["conserved"], r.log["energy"] + r.log["kinetic"], rtol=0, atol=1e-14)


def test_conserved_quantity_is_bounded_and_second_order():
    """The extended energy H' (MKT 1992) of a structure started far from the target temperature stays within a
    small band while the kinetic energy changes by much more, and the band shrinks as dt^2."""
    starts = [argon(temperature=20.0, seed=s) for s in range(2)]
    drift = {}
    for dt in (4.0, 2.0):
        res = md(starts, LJModel(), ensemble=NVT(NoseHooverChain(tau=100.0)), temperature=T, timestep=dt,
                 steps=int(1200 / dt), log_interval=5)
        c = np.stack([r.log["conserved"] for r in res])
        k = np.stack([r.log["kinetic"] for r in res])
        drift[dt] = np.abs(c - c[:, :1]).max()
        assert np.ptp(k, axis=1).min() > 50 * drift[dt]  # the thermostat really moved energy in and out
        e_tot = np.stack([r.log["energy"] + r.log["kinetic"] for r in res])
        assert np.ptp(e_tot, axis=1).min() > 50 * drift[dt]  # E + K alone is not conserved
    kt = units.kB * T
    assert drift[4.0] < 0.02 * kt * 32  # far below the thermal energy of the system
    assert 2.5 < drift[4.0] / drift[2.0] < 6.0  # second order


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


@pytest.mark.parametrize("nhc", [NoseHooverChain(tau=40.0), NoseHooverChain(tau=40.0, chain_length=4, n_respa=2,
                                                                              n_yoshida=7)], ids=repr)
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


# ---------------------------------------------------------------- batching and requeueing

def test_batching_does_not_change_the_trajectories():
    """The chains are per system: three structures together follow the trajectories they follow alone."""
    starts = [argon(temperature=t, seed=s) for s, t in enumerate((30.0, 60.0, 90.0))]
    temps = [50.0, 70.0, 40.0]
    ens = NVT(NoseHooverChain(tau=60.0, chain_length=2))
    together = md(starts, LJModel(), ensemble=ens, temperature=temps, timestep=4.0, steps=60, log_interval=20)
    for at, t, r in zip(starts, temps, together):
        alone = md([at], LJModel(), ensemble=ens, temperature=t, timestep=4.0, steps=60, log_interval=20)[0]
        np.testing.assert_allclose(r.atoms.positions, alone.atoms.positions, rtol=0, atol=1e-11)
        np.testing.assert_allclose(r.log["conserved"], alone.log["conserved"], rtol=0, atol=1e-11)


class _LateNaN(LJModel):
    """LJModel whose krypton-containing systems turn NaN from the ``after``-th evaluation on."""

    def __init__(self, after):
        super().__init__()
        self.after = after

    def compute_torch(self, positions, species, *args, **kw):
        out = super().compute_torch(positions, species, *args, **kw)
        if self.calls > self.after:
            system, n_systems = args[0], args[4]
            marked = torch.zeros(n_systems, dtype=torch.bool).index_fill_(0, system.long()[species == 36], True)
            out["energy"] = torch.where(marked, float("nan"), out["energy"])
        return out


def test_chain_state_survives_a_requeued_batch():
    """A structure that fails at step 25 sends its batch mates back to the queue at their last completed step with
    their chain state (xi, p_xi rows); they finish as if run alone."""
    good = [argon(seed=s) for s in range(2)]
    bad = argon(seed=5)
    bad.numbers[:] = 36
    ens = NVT(NoseHooverChain(tau=60.0))
    res = md([good[0], bad, good[1]], _LateNaN(after=25), ensemble=ens, timestep=4.0, steps=40, log_interval=10)
    assert res[1].failed and not res[0].failed and not res[2].failed
    for at, r in zip(good, (res[0], res[2])):
        alone = md([at], LJModel(), ensemble=ens, timestep=4.0, steps=40, log_interval=10)[0]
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


class _TrappedLJCalculator(Calculator):
    """The trapped cluster's potential for ASE."""

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = torch.as_tensor(atoms.positions)[None].requires_grad_(True)
        e = _TrappedLJ.energy_of(x).sum()
        (g,) = torch.autograd.grad(e, x)
        self.results["energy"] = float(e)
        self.results["forces"] = -g[0].numpy()


def _ase_nhc_kinetic(n_rep=8, steps=1600, tau=100.0):
    from ase.md.nose_hoover_chain import NoseHooverChainNVT

    ks = []
    for s in range(n_rep):
        st = _TrappedLJ(NoseHooverChain(), temperature=T, seed=100 + s)
        at = Atoms("Ar8", positions=st.pos.numpy(), masses=st.mass.numpy())
        at.set_velocities(st.vel.numpy())
        at.calc = _TrappedLJCalculator()
        dyn = NoseHooverChainNVT(at, timestep=4.0 * units.fs, temperature_K=T, tdamp=tau * units.fs, tchain=3)
        for i in range(steps // 5):
            dyn.run(5)
            if 5 * (i + 1) > 100:
                ks.append(at.get_kinetic_energy())
    return np.array(ks)


def test_sampled_kinetic_energy_matches_ase(nhc_kinetic):
    """ASE's NoseHooverChainNVT (a black box) samples the same kinetic-energy mean and variance on the same
    trapped Lennard-Jones clusters (statistical agreement, not trajectory equality)."""
    ref = _ase_nhc_kinetic()
    ours = nhc_kinetic
    kt = units.kB * T
    assert abs(ref.mean() / (0.5 * N_F * kt) - 1) < 0.04  # the oracle itself is canonical here
    assert abs(ours.mean() / ref.mean() - 1) < 0.04
    assert abs(ours.var() / ref.var() - 1) < 0.3
