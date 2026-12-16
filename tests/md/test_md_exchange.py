"""Replica exchange in ``MD(...).run(..., exchange=ReplicaExchange(...))``.

The statistical tests run toy potentials through the real driver: every atom sits in its own well (a harmonic
oscillator, an asymmetric double well, or a flat potential with a fixed energy), 6 A from its neighbours, so no
neighbour pairs exist and the exact distributions are known. Independent replica groups in one batch give independent
estimates, whose spread is the error bar. Bit-for-bit tests (batches, speculative chunks, requeues, the MultiGPU
split) use the Lennard-Jones stand-in with counter-based noise. The comparison with i-PI's replica exchange (slow) needs
``TM_IPI``, an ``i-pi`` executable (a venv with ``pip install ipi``), as ``tests/pimd/test_pimd_ipi.py``.
"""

import contextlib
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms, units

from support.relax_helpers import LJModel, thermal_argon
from support.devices import requires_cuda
from support.stub_model import StubModel
from turbomace.md import (MD, MTK, NPT, NVE, NVT, Bussi, CRescale, Langevin, MonteCarloBarostat, NoseHooverChain,
                          Ramp, ReplicaExchange)
from turbomace.md.exchange import _Exchanger, exchange_stream, hash_uniform

torch.set_default_dtype(torch.float64)

SPACING = 6.0  # A between the wells of neighbouring atoms: no neighbour pairs within r_max + skin


class SiteModel(StubModel):
    """A TurboMACE stand-in: atom ``i`` of every structure moves in its own well centred at ``(SPACING i, 0, 0)``,
    ``U = sum_i phi(r_i - centre_i)``; subclasses give ``phi`` (energies per atom and forces)."""

    r_max = 0.1

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        s = system.long()
        counts = torch.bincount(s, minlength=n_systems)
        start = torch.cumsum(counts, 0) - counts
        idx = torch.arange(len(positions), device=positions.device) - start[s]
        d = positions.clone()
        d[:, 0] -= SPACING * idx.to(d.dtype)
        e, f = self.phi(d)
        out = {"energy": positions.new_zeros(n_systems).index_add(0, s, e), "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3))
        return out


class Harmonic(SiteModel):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def phi(self, d):
        return 0.5 * self.k * (d * d).sum(1), -self.k * d


class DoubleWell(SiteModel):
    """``h ((x/b)^2 - 1)^2 + c x`` along x (the well at ``x = -b`` is the lower one for ``c > 0``), harmonic ``kt/2``
    across."""

    def __init__(self, h, b, c, kt):
        super().__init__()
        self.h, self.b, self.c, self.kt = h, b, c, kt

    def ux(self, x):
        return self.h * ((x / self.b) ** 2 - 1) ** 2 + self.c * x

    def phi(self, d):
        x, yz = d[:, 0], d[:, 1:]
        e = self.ux(x) + 0.5 * self.kt * (yz * yz).sum(1)
        f = torch.empty_like(d)
        f[:, 0] = -(4 * self.h * (x / self.b) * ((x / self.b) ** 2 - 1) / self.b + self.c)
        f[:, 1:] = -self.kt * yz
        return e, f


class Flat(SiteModel):
    """A fixed energy ``a x`` per atom and no force: with zero velocities nothing moves, so every structure keeps its
    energy and only the exchanges act."""

    def __init__(self, a):
        super().__init__()
        self.a = a

    def phi(self, d):
        return self.a * d[:, 0], torch.zeros_like(d)


def sites(n, symbol, offsets=None, velocities=None):
    """``n`` atoms at their well centres (plus ``offsets``), in a large non-periodic box."""
    pos = np.zeros((n, 3))
    pos[:, 0] = SPACING * np.arange(n)
    if offsets is not None:
        pos = pos + offsets
    at = Atoms(symbol * n, positions=pos, cell=[SPACING * n + 20, 20, 20], pbc=False)
    if velocities is not None:
        at.set_velocities(velocities)
    return at


# ---------------------------------------------------------------- the swap itself (no dynamics)

class _State:
    """The parts of :class:`turbomace.md.stepper.MDState` the exchanger reads."""

    def __init__(self, kt, energy, volume, counts, sids, nstep, seed=0):
        self.S = len(kt)
        self.kt = torch.as_tensor(kt, dtype=torch.float64)
        self.energy = torch.as_tensor(energy, dtype=torch.float64)
        self.volume = torch.as_tensor(volume, dtype=torch.float64)
        self.system = torch.repeat_interleave(torch.arange(self.S), torch.as_tensor(counts))
        self.vel = torch.randn(int(sum(counts)), 3, generator=torch.Generator().manual_seed(1))
        self.items = [SimpleNamespace(sid=s) for s in sids]
        self.nstep, self.seed = nstep, seed
        self._cache = {}

    def cached(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]


def _swap_once(kt, energy, volume=None, pressure=None, nstep=1):
    """Apply the exchanger once to two groups (sids 10, 11 and 20, 21) and a structure outside them (sid 5), with a
    Nose-Hoover chain's state rows; returns the state before and after."""
    counts = [2, 2, 3, 2, 2]
    st = _State(kt, energy, np.ones(5) if volume is None else volume, counts, [10, 11, 5, 20, 21], nstep)
    members = {10: (0, 10, 0), 11: (0, 10, 1), 20: (1, 20, 0), 21: (1, 20, 1)}
    thermo = NoseHooverChain(tau=50.0, chain_length=2)
    ex = _Exchanger(1, members, pressure, thermo)
    xi = torch.arange(10.0).reshape(5, 2)
    st.comp_state = [{"xi": xi.clone(), "p_xi": -xi.clone()}, ex.init_state(st)]
    st.cstate = st.comp_state[1]
    before = (st.kt.clone(), st.vel.clone())
    ex.apply(st, None)
    return before, st


def test_swap_moves_targets_velocities_and_thermostat_state():
    """Group 0: D = (b0 - b1)(U0 - U1) > 0, always accepted; group 1: D << 0, rejected (Sugita and Okamoto eq. for
    the acceptance). The accepted pair swaps its targets and its chain rows and scales the velocities by
    sqrt(T_new/T_old); everything else is untouched; the counters sit on the group's first member."""
    kb = units.kB
    kt = kb * np.array([100.0, 200.0, 300.0, 100.0, 200.0])
    energy = np.array([1.0, 0.0, 7.0, 0.0, 50.0])
    (kt0, v0), st = _swap_once(kt, energy)
    assert torch.equal(st.kt, kt0[[1, 0, 2, 3, 4]])
    assert torch.equal(st.cstate["kt"], st.kt)
    scale = torch.sqrt(st.kt / kt0)[st.system][:, None]
    assert torch.allclose(st.vel, v0 * scale, rtol=0, atol=1e-15)
    assert torch.equal(st.vel[4:], v0[4:])  # the structure outside the groups and the rejected group
    xi = torch.arange(10.0).reshape(5, 2)
    assert torch.equal(st.comp_state[0]["xi"], xi[[1, 0, 2, 3, 4]])
    assert torch.equal(st.comp_state[0]["p_xi"], -xi[[1, 0, 2, 3, 4]])
    assert st.cstate["attempts"].tolist() == [1, 0, 0, 1, 0]
    assert st.cstate["accepted"].tolist() == [1, 0, 0, 0, 0]


def test_pv_term_under_npt():
    """Okabe et al. (2001): with equal energies the volumes decide, D = (b_i - b_j) P (V_i - V_j)."""
    kt = units.kB * np.array([100.0, 200.0, 300.0, 100.0, 200.0])
    energy = np.zeros(5)
    volume = np.array([1000.0, 900.0, 1.0, 900.0, 1000.0])  # group 0: D > 0 under pressure; group 1: D < 0
    (kt0, _), st = _swap_once(kt, energy, volume, pressure=1.0 * units.GPa)
    assert torch.equal(st.kt, kt0[[1, 0, 2, 3, 4]])  # group 1: D = -36, rejected
    (kt0, _), st = _swap_once(kt, energy, volume, pressure=None)  # no barostat: D = 0, always accepted
    assert torch.equal(st.kt, kt0[[1, 0, 2, 4, 3]])


def test_parity_alternates_and_draws_are_keyed():
    """Attempt a = step/interval tries pairs (0,1), (2,3) when odd and (1,2) when even; the uniforms depend only on
    (seed, step, group key, pair)."""
    ex = _Exchanger(5, {k: (0, 7, k) for k in range(5)})
    st = SimpleNamespace(items=[SimpleNamespace(sid=k) for k in range(5)], kt=torch.ones(5), S=5)
    tab = ex.table(st)
    assert tab["pairs"][0][1].tolist() == [0, 2] and tab["pairs"][1][1].tolist() == [1, 3]
    assert tab["pairs"][0][2].tolist() == [(7 << 32) + 0, (7 << 32) + 2]
    u = hash_uniform(torch.tensor([3, 3, 4]), 100, exchange_stream(1))
    assert u[0] == u[1] and u[0] != u[2] and 0 < float(u.min()) and float(u.max()) < 1
    assert u[0] != hash_uniform(torch.tensor([3]), 101, exchange_stream(1))[0]
    assert u[0] != hash_uniform(torch.tensor([3]), 100, exchange_stream(2))[0]
    many = hash_uniform(torch.arange(200000), 3, exchange_stream(0))
    assert abs(float(many.mean()) - 0.5) < 0.003 and abs(float((many < 0.1).double().mean()) - 0.1) < 0.003


# ---------------------------------------------------------------- the acceptance rule in the driver

def _perm_index(temps, ladder):
    return tuple(int(np.abs(ladder - t).argmin()) for t in temps)


def test_detailed_balance_of_the_exchange_chain():
    """Fixed energies (nothing moves), an attempt every step: the acceptance of every (state, pair) is
    min(1, exp(D)), the flux between two ladder assignments is the same both ways (detailed balance, for each of
    the two alternating kernels), and the assignments are visited with the Boltzmann weights
    pi(sigma) ~ exp(-sum_r U_r / kT_sigma(r))."""
    ladder = np.array([100.0, 200.0, 300.0, 400.0])
    offsets = [0.0, 0.4, 1.0, 0.6]  # U = a x: 0, 0.02, 0.05, 0.03 eV
    a, G, steps = 0.05, 16, 5000
    structures, temps, groups = [], [], []
    for g in range(G):
        groups.append(list(range(4 * g, 4 * g + 4)))
        for r in range(4):
            off = np.zeros((1, 3))
            off[0, 0] = offsets[r]
            structures.append(sites(1, "H", off, velocities=np.zeros((1, 3))))
            temps.append(ladder[(r + g) % 4])  # groups start from different assignments
    res = MD(Flat(a), ensemble=NVT(Bussi(tau=100.0)), noise="hash", fix_com=False, log_interval=1, seed=3).run(
        structures, temperature=temps, steps=steps, exchange=ReplicaExchange(interval=1, groups=groups))
    U = a * np.array(offsets)
    beta = 1.0 / (units.kB * ladder)
    states = list(__import__("itertools").permutations(range(4)))
    w = np.array([math.exp(-sum(U[r] * beta[s[r]] for r in range(4))) for s in states])
    pi = dict(zip(states, w / w.sum()))
    freq = dict.fromkeys(states, 0)
    trials = {}  # (rung pair m, D rounded) -> [accepted, attempts]
    flux = [{}, {}]
    for g in range(G):
        T = np.stack([res[k].log["target_temperature"] for k in groups[g]], 1)  # (steps + 1, 4)
        assert np.array_equal(res[groups[g][0]].log["step"], np.arange(steps + 1))
        seq = [_perm_index(row, ladder) for row in T]
        for s in seq[1:]:
            freq[s] += 1
        for n in range(1, steps + 1):
            pre, post = seq[n - 1], seq[n]
            rung_of = {rung: r for r, rung in enumerate(pre)}  # replica holding each rung
            for m in range(0 if n % 2 == 1 else 1, 3, 2):
                i, j = rung_of[m], rung_of[m + 1]
                d = (beta[m] - beta[m + 1]) * (U[i] - U[j])
                swapped = post[i] == m + 1
                assert swapped == (post[j] == m)
                t = trials.setdefault((m, round(d, 9)), [0, 0])
                t[0] += swapped
                t[1] += 1
            f = flux[n % 2]
            f[(pre, post)] = f.get((pre, post), 0) + 1
        info = res[groups[g][0]].exchange
        assert info["attempts"].tolist() == [(steps + 1) // 2, steps // 2, (steps + 1) // 2]
        assert info["members"] == groups[g] and np.array_equal(info["temperatures"], ladder)
    assert len(trials) > 6
    for (m, d), (acc, n) in trials.items():
        p = min(1.0, math.exp(d))
        assert abs(acc / n - p) <= 5 * math.sqrt(p * (1 - p) / n) + 1e-12, (m, d, acc, n, p)
    for f in flux:
        for (s, t), n in f.items():
            if s != t:
                back = f.get((t, s), 0)
                assert abs(n - back) <= 5 * math.sqrt(n + back) + 2, (s, t, n, back)
    total = sum(freq.values())
    err = max(abs(freq[s] / total - pi[s]) for s in states)
    print("largest |frequency - pi|", err, "largest pi", max(pi.values()))
    assert err < 0.03, err


# ---------------------------------------------------------------- exact distributions

def _group_means(results, groups, value, ladder, discard):
    """Per group and temperature, the mean of ``value(result, rows)`` over the rows past ``discard`` at that
    temperature; ``(G, len(ladder))``."""
    out = np.full((len(groups), len(ladder)), np.nan)
    for g, members in enumerate(groups):
        vals = {T: [] for T in ladder}
        for k in members:
            r = results[k]
            keep = r.log["step"] >= discard
            for T in ladder:
                rows = keep & np.isclose(r.log["target_temperature"], T, rtol=1e-12, atol=0)
                if rows.any():
                    vals[T].append(value(r, rows))
        for q, T in enumerate(ladder):
            v = np.concatenate(vals[T]) if vals[T] else np.zeros(0)
            out[g, q] = v.mean() if len(v) else np.nan
    return out


def _check(est, exact, what, slack=0.0):
    mean = est.mean(0)
    se = est.std(0, ddof=1) / math.sqrt(est.shape[0])
    print(what, "estimate", np.round(mean, 5), "+-", np.round(se, 5), "exact", np.round(exact, 5))
    assert np.all(np.abs(mean - exact) <= 4.5 * se + slack * np.abs(exact)), (what, mean, se, exact)


@pytest.mark.slow  # 48 replicas x 12000 steps; detailed balance and the double well cover the exchange
def test_harmonic_oscillators_sample_each_temperature_exactly():
    """Two argon atoms in harmonic wells per replica (6 degrees of freedom, fix_com off), 4 temperatures, 12 groups:
    at every temperature the potential energy has the Gamma(3, kT) moments, <U> = 3 kT and <U^2> = 12 (kT)^2
    (BAOAB samples a harmonic configuration exactly at any time step). Exchanges are accepted."""
    ladder = np.array([150.0, 225.0, 340.0, 500.0])
    G, steps, discard = 12, 12000, 1000
    structures, temps, groups = [], [], []
    rng = np.random.default_rng(0)
    for g in range(G):
        groups.append(list(range(4 * g, 4 * g + 4)))
        for r in range(4):
            structures.append(sites(2, "Ar", rng.normal(0, 0.05, (2, 3))))
            temps.append(ladder[r])
    res = MD(Harmonic(1.0), ensemble=NVT(Langevin(friction=0.01)), timestep=5.0, noise="hash", fix_com=False,
             log_interval=5, seed=11).run(structures, temperature=temps, steps=steps,
                                          exchange=ReplicaExchange(interval=10, groups=groups))
    kt = units.kB * ladder
    m1 = _group_means(res, groups, lambda r, rows: r.log["energy"][rows], ladder, discard)
    m2 = _group_means(res, groups, lambda r, rows: r.log["energy"][rows] ** 2, ladder, discard)
    _check(m1 / kt, np.full(4, 3.0), "<U>/kT", 0.004)
    _check(m2 / kt ** 2, np.full(4, 12.0), "<U^2>/kT^2", 0.008)
    acc = np.array([res[g[0]].exchange["acceptance"] for g in groups]).mean(0)
    print("acceptance per pair", acc)
    assert np.all(acc > 0.2)


def _double_well_exact(model, T):
    """``P(x < 0)`` and ``<U_x>`` of one atom's x coordinate at temperature ``T`` (quadrature)."""
    x = np.linspace(-4 * model.b, 4 * model.b, 400001)
    u = model.h * ((x / model.b) ** 2 - 1) ** 2 + model.c * x
    w = np.exp(-(u - u.min()) / (units.kB * T))
    return w[x < 0].sum() / w.sum(), (u * w).sum() / w.sum()


def test_double_well_populations_and_energies_are_exact():
    """One hydrogen in an asymmetric double well per replica (barrier 0.066-0.094 eV, 150-860 K, every replica
    started in the upper well): with exchanges every temperature gets the exact well populations and <U_x>; without
    them the coldest replicas stay in the well they started in. 32 groups of 12000 steps (#741: half the time of 16
    groups of 24000): over seeds 1-8 the largest |z| is 2.4 for the populations and 1.7 for <U_x>, at most 53% of
    the 4.5-standard-error gate."""
    model = DoubleWell(h=0.08, b=0.7, c=0.02, kt=1.0)
    ladder = np.array([150.0, 270.0, 480.0, 860.0])
    G, steps, discard, every = 32, 12000, 2000, 10
    start = np.array([[model.b, 0.0, 0.0]])
    structures = [sites(1, "H", start) for _ in range(4 * G)]
    groups = [list(range(4 * g, 4 * g + 4)) for g in range(G)]
    temps = [ladder[r] for _ in range(G) for r in range(4)]
    kw = dict(ensemble=NVT(Langevin(friction=0.02)), timestep=0.5, noise="hash", fix_com=False, log_interval=every,
              trajectory_interval=every, seed=5)
    res = MD(model, **kw).run(structures, temperature=temps, steps=steps,
                              exchange=ReplicaExchange(interval=20, groups=groups))

    def frames_x(r, rows):  # trajectory frames are at the log steps after step 0
        steps_rows = r.log["step"][rows]
        sel = np.searchsorted(r.trajectory_steps, steps_rows)
        return r.trajectory[sel, 0, 0]

    for r in res:
        assert np.array_equal(r.trajectory_steps, r.log["step"][1:])
    left = _group_means(res, groups, lambda r, rows: (frames_x(r, rows) < 0).astype(float), ladder, discard)
    ux = _group_means(res, groups, lambda r, rows: model.ux(frames_x(r, rows)), ladder, discard)
    exact = np.array([_double_well_exact(model, T) for T in ladder])
    _check(left, exact[:, 0], "P(lower well)", 0.0)
    _check(ux, exact[:, 1], "<U_x>", 0.01)
    assert exact[0, 0] > 0.85
    plain = MD(model, **kw).run(structures[:8], temperature=[ladder[0]] * 8, steps=4000)
    stuck = np.mean([(r.trajectory[r.trajectory_steps > 1000, 0, 0] < 0).mean() for r in plain])
    print("lower well without exchange at", ladder[0], "K:", stuck)
    assert stuck < 0.5


# ---------------------------------------------------------------- i-PI's replica exchange as a black box

IPI = os.environ.get("TM_IPI")

_IPI_SYSTEM = """  <system prefix='S{r}'>
    <initialize nbeads='1'>
      <file mode='xyz' units='angstrom'> init.xyz </file>
      <velocities mode='thermal' units='kelvin'> {T} </velocities>
    </initialize>
    <forces><force forcefield='tm'/></forces>
    <ensemble><temperature units='kelvin'> {T} </temperature></ensemble>
    <motion mode='dynamics'>
      <fixcom> False </fixcom>
      <dynamics mode='nvt'>
        <timestep units='femtosecond'> {dt} </timestep>
        <thermostat mode='langevin'><tau units='femtosecond'> {tau} </tau></thermostat>
      </dynamics>
    </motion>
  </system>
"""

_IPI_INPUT = """<simulation verbosity='low'>
  <output prefix='sim'>
    <properties stride='{every}' filename='out'> [ step, potential{{electronvolt}}, ensemble_temperature{{kelvin}},
      atom_x{{angstrom}}(atom=0) ] </properties>
  </output>
  <total_steps> {steps} </total_steps>
  <prng><seed> {seed} </seed></prng>
  <ffsocket name='tm' mode='unix' pbc='false'><address> {address} </address></ffsocket>
{systems}  <smotion mode='remd'><remd><stride> {stride} </stride></remd></smotion>
</simulation>
"""


def _run_ipi_remd(tmp_path, model, ladder, steps, dt, tau, stride, every, seed=31415):
    """i-PI's REMD (its documented input, ``smotion mode='remd'``) of one hydrogen in ``model``'s well per
    temperature, forces from an ASE calculator over i-PI's socket; rows ``(step, U, T, x - centre)`` of every system."""
    import subprocess
    import time
    from pathlib import Path

    from ase.calculators.calculator import Calculator, all_changes
    from ase.calculators.socketio import SocketClient

    centre = np.array([10.0, 10.0, 10.0])

    class Well(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f = model.phi(torch.as_tensor(self.atoms.positions - centre))
            self.results = {"energy": float(e.sum()), "forces": f.numpy()}

    address = f"tm_remd_{os.getpid()}"
    systems = "".join(_IPI_SYSTEM.format(r=r, T=T, dt=dt, tau=tau) for r, T in enumerate(ladder))
    (tmp_path / "input.xml").write_text(_IPI_INPUT.format(every=every, steps=steps, seed=seed, address=address,
                                                          systems=systems, stride=stride))
    x0 = centre + [model.b, 0, 0]
    (tmp_path / "init.xyz").write_text("1\n# CELL(abcABC): 20.0 20.0 20.0 90.0 90.0 90.0 positions{angstrom} "
                                       f"cell{{angstrom}}\nH {x0[0]:.12f} {x0[1]:.12f} {x0[2]:.12f}\n")
    sock = Path(f"/tmp/ipi_{address}")
    if sock.exists():
        sock.unlink()
    with open(tmp_path / "ipi.log", "w") as log:
        proc = subprocess.Popen([IPI, "input.xml"], cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if sock.exists():
                    break
                if proc.poll() is not None:
                    raise RuntimeError((tmp_path / "ipi.log").read_text())
                time.sleep(0.1)
            at = Atoms("H", positions=[x0], cell=[20, 20, 20])
            at.calc = Well()
            SocketClient(unixsocket=address).run(at)
            proc.wait(timeout=3600)
        finally:
            if proc.poll() is None:
                proc.kill()
    out = []
    for r in range(len(ladder)):
        d = np.loadtxt(tmp_path / f"S{r}_sim.out")
        out.append(np.stack([d[:, 0], d[:, 1], d[:, 2], d[:, 3] - centre[0]], 1))
    return out


@pytest.mark.slow
@pytest.mark.skipif(not IPI or not os.path.exists(IPI or ""), reason="set TM_IPI to an i-pi executable")
def test_double_well_statistics_agree_with_ipi(tmp_path):
    """The asymmetric double well at four temperatures, every replica started in the upper well: i-PI's replica
    exchange (Langevin, tau = 1/friction) and ours give the same well populations, <U_x> and <U> at every
    temperature, and both match the quadrature."""
    model = DoubleWell(h=0.08, b=0.7, c=0.02, kt=1.0)
    ladder = np.array([150.0, 270.0, 480.0, 860.0])
    dt, tau, steps, every, discard = 1.0, 50.0, 40000, 10, 4000
    ipi = np.concatenate(_run_ipi_remd(tmp_path, model, ladder, steps, dt, tau, stride=20, every=every))
    ipi = ipi[ipi[:, 0] >= discard]
    G = 16
    structures = [sites(1, "H", np.array([[model.b, 0, 0]])) for _ in range(4 * G)]
    groups = [list(range(4 * g, 4 * g + 4)) for g in range(G)]
    res = MD(model, ensemble=NVT(Langevin(friction=1.0 / tau)), timestep=dt, noise="hash", fix_com=False,
             log_interval=every, trajectory_interval=every, seed=8).run(
        structures, temperature=[ladder[r] for _ in range(G) for r in range(4)], steps=steps // 2,
        exchange=ReplicaExchange(interval=20, groups=groups))

    def ours(value):
        def f(r, rows):
            sel = np.searchsorted(r.trajectory_steps, r.log["step"][rows])
            return value(r.trajectory[sel, 0, 0], r.log["energy"][rows])
        est = _group_means(res, groups, f, ladder, discard)
        return est.mean(0), est.std(0, ddof=1) / math.sqrt(G)

    def theirs(value, blocks=10):
        mean, se = [], []
        for T in ladder:
            rows = ipi[ipi[:, 2] == T]
            rows = rows[np.argsort(rows[:, 0], kind="stable")]
            v = value(rows[:, 3], rows[:, 1])
            parts = np.array([p.mean() for p in np.array_split(v, blocks)])
            mean.append(v.mean())
            se.append(parts.std(ddof=1) / math.sqrt(blocks))
        return np.array(mean), np.array(se)

    exact = np.array([_double_well_exact(model, T) for T in ladder])
    for name, value, ref in (("P(lower well)", lambda x, u: (x < 0).astype(float), exact[:, 0]),
                             ("<U_x>", lambda x, u: model.ux(x), exact[:, 1]),
                             ("<U>", lambda x, u: u, exact[:, 1] + units.kB * ladder)):
        a, ea = ours(value)
        b, eb = theirs(value)
        print(f"{name}: ours {np.round(a, 5)} +- {np.round(ea, 5)}; i-PI {np.round(b, 5)} +- {np.round(eb, 5)}; "
              f"exact {np.round(ref, 5)}")
        assert np.all(np.abs(a - b) <= 4.5 * np.hypot(ea, eb) + 0.01 * np.abs(ref)), name
        assert np.all(np.abs(b - ref) <= 4.5 * eb + 0.01 * np.abs(ref)), name


# ---------------------------------------------------------------- bit for bit

def _same(a, b, tol=0.0):
    """The same results: bit for bit (``tol`` 0), or for runs whose batches differ (the Lennard-Jones stand-in sums
    a system's pairs in an order that depends on the batch, so energies and forces differ at rounding level) the
    same swaps and logged targets, with positions, velocities and logged values within ``tol``."""
    for x, y in zip(a, b):
        assert x.failed == y.failed and x.steps == y.steps
        if tol == 0.0:
            assert np.array_equal(x.atoms.positions, y.atoms.positions)
            assert np.array_equal(x.atoms.get_velocities(), y.atoms.get_velocities())
            assert np.array_equal(x.atoms.cell.array, y.atoms.cell.array)
            assert x.log.tobytes() == y.log.tobytes()
            if x.trajectory is not None:
                assert np.array_equal(x.trajectory, y.trajectory)
        else:
            assert np.abs(x.atoms.positions - y.atoms.positions).max() < tol
            assert np.abs(x.atoms.get_velocities() - y.atoms.get_velocities()).max() < tol
            assert np.array_equal(x.log["step"], y.log["step"])
            assert np.array_equal(x.log["target_temperature"], y.log["target_temperature"])
            for f in ("energy", "kinetic", "conserved"):
                assert np.abs(x.log[f] - y.log[f]).max() < tol
        if x.exchange is None:
            assert y.exchange is None
        else:
            assert np.array_equal(x.exchange["accepted"], y.exchange["accepted"])
            assert np.array_equal(x.exchange["attempts"], y.exchange["attempts"])


def _argon_groups(G=3, R=4, base=40.0):
    structures = [thermal_argon((2, 2, 2), temperature=base, seed=10 * g + r) for g in range(G) for r in range(R)]
    temps = [base * 1.06 ** r for g in range(G) for r in range(R)]
    groups = [list(range(R * g, R * g + R)) for g in range(G)]
    return structures, temps, groups


def _accepted(results):
    """Accepted swaps of the groups among ``results``."""
    seen = {id(r.exchange): r.exchange for r in results if r.exchange is not None}
    return sum(int(e["accepted"].sum()) for e in seen.values())


def test_any_batching_gives_the_same_trajectories():
    """Counter-based noise and exchange draws: three argon groups give the same trajectories, logs and exchange
    counters in one batch, one group per batch (max_systems), with the call's structures in another order (ids kept),
    and as one group alone (what each device of a MultiGPU runs)."""
    structures, temps, groups = _argon_groups()
    kw = dict(ensemble=NVT(Langevin(0.02)), timestep=4.0, noise="hash", log_interval=5, seed=7)
    run = dict(steps=150, exchange=ReplicaExchange(interval=10, groups=groups))
    one = MD(LJModel(), **kw).run(structures, temperature=temps, **run)
    assert _accepted(one) > 3
    per_group = MD(LJModel(), max_systems=4, **kw).run(structures, temperature=temps, **run)
    _same(one, per_group, 1e-8)
    order = [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7]
    pos = {k: q for q, k in enumerate(order)}
    shuffled = MD(LJModel(), **kw).run([structures[k] for k in order], temperature=[temps[k] for k in order],
                                       structure_ids=order, steps=150,
                                       exchange=ReplicaExchange(10, [[pos[k] for k in g] for g in groups]))
    _same(one, [shuffled[pos[k]] for k in range(12)], 1e-8)
    alone = MD(LJModel(), **kw).run(structures[4:8], temperature=temps[4:8], structure_ids=[4, 5, 6, 7], steps=150,
                                    exchange=ReplicaExchange(10))
    _same(one[4:8], alone, 1e-8)


@pytest.mark.parametrize("ensemble", [pytest.param(NVT(Langevin(0.02)), id="langevin"),
                                      pytest.param(NVT(NoseHooverChain(50.0)), id="nhc"),
                                      pytest.param(NPT(Bussi(100.0), CRescale(pressure=0.05, compressibility=0.3,
                                                                              tau=200.0)), id="npt")])
def test_speculative_chunks_give_the_same_swaps(monkeypatch, ensemble):
    """TM_MD_SYNC: chunks as long as allowed, with rebuilds (a small skin) and exchanges inside them, undone and taken
    again; the trajectories, the replica-to-temperature map and the counters are those of one sync per step."""
    import turbomace.md.driver as drv

    monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    structures, temps, groups = _argon_groups(G=2, base=60.0)
    kw = dict(ensemble=ensemble, timestep=4.0, steps=150, skin=0.25, log_interval=3, trajectory_interval=5, seed=2,
              temperature=temps, return_stats=True, exchange=ReplicaExchange(interval=6, groups=groups))
    out = {}
    for n in (1, 16):
        monkeypatch.setenv("TM_MD_SYNC", str(n))
        out[n] = MD._run_with_options(structures, LJModel(), **kw)
    (a, sa), (b, sb) = out[1], out[16]
    _same(a, b)
    assert sb.replays > 0 and sa.rebuilds == sb.rebuilds > 2
    assert _accepted(a) > 2
    assert any(len(np.unique(r.log["target_temperature"])) > 1 for r in a)


def test_requeued_batch_keeps_the_exchange_state(monkeypatch):
    """A structure outside the group goes non-finite at step 23: the batch goes back to the state before that step
    (the exchanger's targets and counters, the chain's rows) and goes on without it; the group's trajectories are
    those of a run without that structure. Also with chunks (TM_MD_SYNC=8)."""
    structures, temps, groups = _argon_groups(G=1, base=60.0)
    kw = dict(ensemble=NVT(NoseHooverChain(40.0)), timestep=4.0, noise="hash", log_interval=1, seed=4)

    class Breaks(LJModel):
        """The fifth structure's energy is NaN from the 24th evaluation of the five-structure batch on."""

        def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, *a, **k):
            out = LJModel.compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, *a, **k)
            if n_systems == 5 and self.calls >= 24:
                out["energy"] = out["energy"].clone()
                out["energy"][4] = float("nan")
            return out

    other = thermal_argon((2, 2, 2), temperature=60.0, seed=99)
    for sync in ("1", "8"):
        monkeypatch.setenv("TM_MD_SYNC", sync)
        alone = MD(LJModel(), **kw).run(structures, temperature=temps, steps=80, exchange=ReplicaExchange(4))
        with_other = MD(Breaks(), **kw).run(structures + [other], temperature=temps + [60.0], steps=80,
                                            structure_ids=[0, 1, 2, 3, 77],
                                            exchange=ReplicaExchange(4, groups=[[0, 1, 2, 3]]))
        assert with_other[4].failed and with_other[4].exchange is None
        _same(alone, with_other[:4], 1e-8)
        assert _accepted(alone) > 0


def test_continuing_a_run_keeps_the_temperature_map():
    """A second call given the first call's final structures and target temperatures continues on the same ladder:
    every structure keeps the temperature it held."""
    structures, temps, groups = _argon_groups(G=1, base=60.0)
    kw = dict(ensemble=NVT(Langevin(0.02)), timestep=4.0, noise="hash", log_interval=5)
    first = MD(LJModel(), seed=1, **kw).run(structures, temperature=temps, steps=200, exchange=ReplicaExchange(5))
    held = [float(r.log["target_temperature"][-1]) for r in first]
    # the log holds kT / kB, which can differ from the given temperature in the last bit
    assert np.allclose(sorted(held), sorted(temps), rtol=1e-12, atol=0)
    assert not np.allclose(held, temps, rtol=1e-12, atol=0)
    second = MD(LJModel(), seed=2, **kw).run([r.atoms for r in first], temperature=held, steps=50,
                                             exchange=ReplicaExchange(5))
    for r1, r2, t in zip(first, second, held):
        assert r2.log["target_temperature"][0] == pytest.approx(t, rel=1e-12)
        assert r2.log["energy"][0] == pytest.approx(r1.log["energy"][-1], rel=1e-12)  # a fresh neighbour list
    assert np.allclose(second[0].exchange["temperatures"], np.sort(temps), rtol=1e-12, atol=0)


def test_multigpu_split_keeps_groups_together(monkeypatch):
    """MultiGPU puts each group on one device (renumbered there); with counter-based noise the results are those
    of one device. The devices here are two CPU stand-ins."""
    from turbomace.multi_gpu import MultiGPU

    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    structures, temps, groups = _argon_groups(G=3)
    extra = thermal_argon((2, 2, 2), temperature=40.0, seed=123)
    structures, temps = structures + [extra], temps + [45.0]
    groups = [groups[1], groups[0], groups[2]]
    kw = dict(ensemble=NVT(Langevin(0.02)), timestep=4.0, noise="hash", log_interval=5, seed=7)
    run = dict(temperature=temps, steps=60, exchange=ReplicaExchange(6, groups))
    one = MD(LJModel(), **kw).run(structures, **run)

    class Dev(LJModel):
        def __init__(self, name):
            super().__init__()
            self.device = name

    seen = []
    orig = MD.run

    def spy(self, sub, **k):
        seen.append((len(sub), k.get("structure_ids"), k.get("exchange")))
        return orig(self, sub, **k)

    monkeypatch.setattr(MD, "run", spy)
    multi = MD(MultiGPU([Dev("cuda:0"), Dev("cuda:1")]), **kw).run(structures, **run)
    monkeypatch.undo()
    _same(one, multi, 1e-8)
    devices = [s for s in seen if s[1] is not None]
    assert len(devices) == 2
    for n, ids, ex in devices:
        assert ex is not None and all(len(g) == 4 for g in ex.groups)
        for g in ex.groups:
            assert sorted(ids[k] for k in g) in [sorted(x) for x in groups]
    for r in multi[:12]:
        assert r.exchange["members"] in groups


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_chunks_give_the_same_swaps(monkeypatch, precision):
    """A MACE engine on CUDA: replicas of a periodic structure with exchanges; chunks (TM_MD_SYNC=16, as long as
    allowed, rebuilds inside) give the trajectories and swaps of one sync per step bit for bit."""
    import turbomace.md.driver as drv
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), device="cuda",
              precision=precision)
    base = [a for a in sample_structures() if a.pbc.all()][0]
    replicas = []
    for r in range(6):
        at = base.copy()
        at.rattle(0.01, seed=r)
        replicas.append(at)
    monkeypatch.setattr(drv, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))
    kw = dict(ensemble=NVT(Langevin(0.05)), timestep=1.0, steps=120, skin=0.3, log_interval=4, trajectory_interval=8,
              seed=4, noise="hash", return_stats=True, temperature=[300 * 1.04 ** r for r in range(6)],
              exchange=ReplicaExchange(interval=4))
    runs = {}
    for n in (1, 16):
        monkeypatch.setenv("TM_MD_SYNC", str(n))
        runs[n] = MD._run_with_options(replicas, tm, **kw)
    (a, sa), (b, sb) = runs[1], runs[16]
    _same(a, b)
    assert sb.replays > 0 and sa.rebuilds == sb.rebuilds > 1
    assert _accepted(a) > 0


# ---------------------------------------------------------------- arguments

def test_rejected_arguments():
    at = [sites(1, "H") for _ in range(4)]
    model = Harmonic(1.0)
    ok = dict(temperature=[100, 200, 300, 400], steps=2)
    with pytest.raises(ValueError, match="ReplicaExchange"):
        MD(model).run(at, exchange={"interval": 5}, **ok)
    with pytest.raises(ValueError, match="interval"):
        ReplicaExchange(0)
    with pytest.raises(ValueError, match="at least two"):
        ReplicaExchange(5, [[0]])
    with pytest.raises(ValueError, match="one replica group only"):
        ReplicaExchange(5, [[0, 1], [1, 2]])
    with pytest.raises(ValueError, match="refers to structure"):
        MD(model).run(at, exchange=ReplicaExchange(5, [[0, 9]]), **ok)
    with pytest.raises(ValueError, match="thermostat"):
        MD(model, ensemble=NVE()).run(at, exchange=ReplicaExchange(5), **ok)
    with pytest.raises(ValueError, match="Ramp"):
        MD(model).run(at, temperature=Ramp(100, 200), steps=2, exchange=ReplicaExchange(5))
    with pytest.raises(ValueError, match="positive temperatures"):
        MD(model).run(at, temperature=[0, 200, 300, 400], steps=2, exchange=ReplicaExchange(5))
    with pytest.raises(ValueError, match="same atomic numbers"):
        MD(model).run(at[:3] + [sites(1, "He")], exchange=ReplicaExchange(5), **ok)
    box = [thermal_argon(seed=s) for s in range(2)]
    for baro in (MonteCarloBarostat(), MTK()):
        with pytest.raises(NotImplementedError, match="replica exchange"):
            MD(LJModel(), ensemble=NPT(Bussi(), baro)).run(box, temperature=[50, 60], steps=2,
                                                            exchange=ReplicaExchange(5))
    with pytest.raises(NotImplementedError, match="domains"):
        MD(model, domains=(1, 1, 1)).run(at, exchange=ReplicaExchange(5), **ok)


@pytest.mark.parametrize("groups, message", [
    ([5], "groups must be a sequence of sequences of structure indices"),
    ([[0, 1.5]], "groups must hold integer structure indices"),
    ([[0, True]], "groups must hold integer structure indices"),
    ([[-1, 0]], "structure indices in groups must be non-negative"),
])
def test_rejected_groups(groups, message):
    with pytest.raises(ValueError, match=message):
        ReplicaExchange(5, groups)


def test_repr_names_the_groups():
    assert repr(ReplicaExchange(7, [(0, 2), [1, 3]])) == "ReplicaExchange(interval=7, groups=[[0, 2], [1, 3]])"
    assert repr(ReplicaExchange(7)) == "ReplicaExchange(interval=7, groups=None)"


def test_rejected_restartable_baths():
    """QTB and GLE keep per-atom bath state, which a swap of temperatures would need its own rule for."""
    from turbomace.md import GLE, QTB

    at = [sites(1, "H") for _ in range(2)]
    ok = dict(temperature=[100, 200], steps=2, exchange=ReplicaExchange(5))
    with pytest.raises(ValueError, match="QTB supports constant-temperature NVT without replica exchange"):
        MD(Harmonic(1.0), ensemble=NVT(QTB(segment=16))).run(at, **ok)
    with pytest.raises(NotImplementedError, match=r"replica exchange with GLE\(.*\) \(per-atom thermostat state\)"):
        MD(Harmonic(1.0), ensemble=NVT(GLE([[0.1]], [[300.0]], 300.0))).run(at, **ok)


def test_a_group_shares_a_batch_beyond_max_systems():
    """max_systems=2 still runs the group of four in one batch; the structure outside the group gets its own."""
    at = [sites(1, "H") for _ in range(5)]
    res, st = MD(Harmonic(1.0), max_systems=2, fix_com=False).run(
        at, temperature=[100, 200, 300, 400, 250], steps=3, return_stats=True,
        exchange=ReplicaExchange(1, [[0, 1, 2, 3]]))
    assert st.batch_atoms == [4, 1]
    assert res[4].exchange is None and res[0].exchange["attempts"].sum() == 5


# ---------------------------------------------------------------- exchange balance and bookkeeping (#736)
#
# At equilibrium p(-D) = exp(D) p(D) over a pair's attempts, so the uphill attempts' acceptances sum to the number of
# downhill ones (turbomace.md.exchange). The runs start from equilibrium (harmonic wells: positions and velocities
# drawn at each replica's temperature; an ideal gas: Gamma volumes), so no burn-in biases the sums. Groups are
# independent, and their spread gives the error of the pooled balance per ladder pair.

BALANCE_LADDER = np.array([150.0, 225.0, 340.0, 500.0])


def _harmonic_ladder(G, seed, k=1.0, mass=39.948):
    """``G`` groups of four replicas of two argon atoms in harmonic wells (6 degrees of freedom), each drawn from
    the canonical distribution of its temperature."""
    rng = np.random.default_rng(seed)
    structures, temps, groups = [], [], []
    for g in range(G):
        groups.append(list(range(4 * g, 4 * g + 4)))
        for T in BALANCE_LADDER:
            kt = units.kB * T
            structures.append(sites(2, "Ar", rng.normal(0, math.sqrt(kt / k), (2, 3)),
                                    velocities=rng.normal(0, math.sqrt(kt / mass), (2, 3))))
            temps.append(T)
    return structures, temps, groups


def _pooled_balance_z(results, groups):
    """Per ladder pair: the mean over groups of (downhill - uphill acceptance) per attempt, over its standard
    error."""
    info = [results[g[0]].exchange for g in groups]
    x = np.array([(e["downhill"] - e["uphill_acceptance"]) / e["attempts"] for e in info])
    return x.mean(0) / (x.std(0, ddof=1) / math.sqrt(len(groups)))


def _log_balance_z(results, groups, pressure=0.0):
    """The same balance from the logs alone, as an outside checker would compute it: at every logged frame the
    replicas holding neighbouring temperatures, with ``D`` recomputed from the logged energies and volumes
    (``pressure`` in eV/A^3). Independent of the exchanger's own ``D``."""
    beta = 1.0 / (units.kB * BALANCE_LADDER)
    x = []
    for g in groups:
        T = np.stack([results[k].log["target_temperature"] for k in g], 1)[1:]
        order = np.argsort(np.abs(T[:, :, None] - BALANCE_LADDER).argmin(-1), 1)
        U = np.take_along_axis(np.stack([results[k].log["energy"] for k in g], 1)[1:], order, 1)
        d = U[:, :-1] - U[:, 1:]
        if pressure:
            V = np.take_along_axis(np.stack([results[k].log["volume"] for k in g], 1)[1:], order, 1)
            d = d + pressure * (V[:, :-1] - V[:, 1:])
        d = (beta[:-1] - beta[1:]) * d
        x.append(((d > 0) - np.where(d < 0, np.exp(np.minimum(d, 0.0)), 0.0)).mean(0))
    x = np.array(x)
    return x.mean(0) / (x.std(0, ddof=1) / math.sqrt(len(groups)))


def _exact_acceptance(shape, scale, weight):
    """``E[min(1, exp(D))]`` per ladder pair with ``D = (b_i - b_j) * weight * (X_i - X_j)`` and ``X`` Gamma(``shape``,
    ``scale(T)``) at each temperature: a two-dimensional integral on a quantile grid."""
    from scipy import stats

    q = (np.arange(4000) + 0.5) / 4000
    beta = 1.0 / (units.kB * BALANCE_LADDER)
    x = [stats.gamma(shape, scale=scale(T)).ppf(q) for T in BALANCE_LADDER]
    return np.array([np.exp(np.minimum((beta[m] - beta[m + 1]) * weight * (x[m][:, None] - x[m + 1][None, :]), 0.0))
                     .mean() for m in range(3)])


class _Exp2D(_Exchanger):
    """A wrong rule: accepts with min(1, exp(2 D))."""

    @staticmethod
    def _accept(delta, u):
        return _Exchanger._accept(2.0 * delta, u)


class _NoRescale(_Exchanger):
    """A wrong rule: the velocities keep their old temperature's scale."""

    @staticmethod
    def _rescale(st, kt_new, kt):
        pass


class _NoPdV(_Exchanger):
    """A wrong rule under NpT: D without the P dV term."""

    def __init__(self, interval, members, pressure=None, thermostat=None):
        super().__init__(interval, members, None, thermostat)


def _harmonic_run(G=16, steps=8000, seed=0):
    structures, temps, groups = _harmonic_ladder(G, seed)
    res = MD(Harmonic(1.0), ensemble=NVT(Langevin(friction=0.01)), timestep=5.0, noise="hash", fix_com=False,
             log_interval=4, seed=seed).run(structures, temperature=temps, steps=steps,
                                            exchange=ReplicaExchange(interval=4, groups=groups))
    return res, groups


def test_exchange_balance_and_acceptance_of_harmonic_replicas(recwarn):
    """16 groups of four harmonic replicas (two argon atoms, 6 degrees of freedom: U is Gamma(3, kT)), an attempt
    every 4 steps, 8000 steps (1000 attempts per pair and group). Per ladder pair:
    - the exchange balance pooled over the groups, from the exchanger's sums and from the logs, is zero within 5
      standard errors (a t statistic with 15 degrees of freedom; largest |z| over twelve seed sets 1.6 and 4.2);
    - the expected acceptance (downhill + uphill acceptance) / attempts agrees with the exact two-dimensional
      integral within 4.5 standard errors (largest |z| 2.9);
    - the exchanger's own z-scores (block errors) are calibrated: their mean square over groups and pairs is about
      one (0.85-1.26 over the seed sets; the bound is 0.5-2.0), and no balance warning is raised."""
    res, groups = _harmonic_run()
    z = _pooled_balance_z(res, groups)
    z_log = _log_balance_z(res, groups)
    info = [res[g[0]].exchange for g in groups]
    rb = np.array([(e["downhill"] + e["uphill_acceptance"]) / e["attempts"] for e in info])
    exact = _exact_acceptance(3.0, lambda T: units.kB * T, 1.0)
    z_acc = (rb.mean(0) - exact) / (rb.std(0, ddof=1) / math.sqrt(len(groups)))
    reported = np.array([e["balance_z"] for e in info])
    print("balance z", z, "from the logs", z_log, "acceptance", rb.mean(0), "exact", exact,
          "mean square of the reported z", float((reported ** 2).mean()))
    assert np.all(np.abs(z) < 5.0) and np.all(np.abs(z_log) < 5.0)
    assert np.all(np.abs(z_acc) < 4.5), (rb.mean(0), exact)
    assert np.isfinite(reported).all() and 0.5 < float((reported ** 2).mean()) < 2.0
    assert all(e["attempts"].tolist() == [1000, 1000, 1000] for e in info)
    assert not [w for w in recwarn if "replica exchange group" in str(w.message)]


@pytest.mark.parametrize("rule", [_Exp2D, _NoRescale], ids=["exp-2D", "no-rescale"])
def test_wrong_exchange_rules_fail_the_balance(monkeypatch, rule):
    """The run of the test above with a wrong exchanger: the pooled balance of some ladder pair is off by more than 8
    standard errors (smallest largest-|z| over twelve seed sets: 12.9 for exp(2D), 26.5 without the velocity
    rescaling). Without the rescaling the exchanger's own warning fires as well (23-28 of the 48 pairs)."""
    import turbomace.md.exchange as rex

    monkeypatch.setattr(rex, "_Exchanger", rule)
    with warnings_recorded() as rec:
        res, groups = _harmonic_run()
    z = _pooled_balance_z(res, groups)
    print(rule.__name__, "balance z", z)
    assert np.abs(z).max() > 8.0, z
    if rule is _NoRescale:
        assert any("replica exchange group" in str(w.message) for w in rec)


@contextlib.contextmanager
def warnings_recorded():
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        yield rec


def _gas_run(G, steps, seed, n_atoms=4, pressure=0.02):
    """``G`` groups of four ideal-gas replicas (``n_atoms`` argon atoms, isotropic CRescale at ``pressure`` GPa),
    volumes drawn from Gamma(N + 1, kT / P)."""
    from support.md_helpers import IdealGasModel

    rng = np.random.default_rng(seed)
    p = pressure * units.GPa
    structures, temps, groups = [], [], []
    for g in range(G):
        groups.append(list(range(4 * g, 4 * g + 4)))
        for T in BALANCE_LADDER:
            kt = units.kB * T
            side = rng.gamma(n_atoms + 1, kt / p) ** (1 / 3)
            at = Atoms("Ar" * n_atoms, scaled_positions=rng.random((n_atoms, 3)), cell=[side] * 3, pbc=True)
            at.set_velocities(rng.normal(0, math.sqrt(kt / 39.948), (n_atoms, 3)))
            structures.append(at)
            temps.append(T)
    res = MD(IdealGasModel(), ensemble=NPT(Langevin(0.02), CRescale(pressure, compressibility=60.0, tau=100.0)),
             timestep=5.0, noise="hash", fix_com=False, skin=0.0, log_interval=4, seed=seed).run(
        structures, temperature=temps, steps=steps, exchange=ReplicaExchange(interval=4, groups=groups))
    return res, groups, p


def test_npt_exchange_balance_of_an_ideal_gas(monkeypatch):
    """Okabe et al.'s P dV term: 16 groups of four ideal-gas replicas (U = 0, so D = (b_i - b_j) P (V_i - V_j)) at
    0.02 GPa, an attempt every 4 steps, 8000 steps. The pooled balance from the exchanger and from the logs is zero
    within 5 standard errors (largest |z| over twelve seed sets 2.7 and 3.4). Without the P dV term every swap is
    accepted (D = 0), so the exchanger's own sums are empty and cannot show it: the logs' balance, with the right D,
    is off by more than 20 standard errors (64-110 over six seed sets at this run's 4000 steps)."""
    import turbomace.md.exchange as rex

    res, groups, p = _gas_run(16, 8000, 0)
    z, z_log = _pooled_balance_z(res, groups), _log_balance_z(res, groups, p)
    print("balance z", z, "from the logs", z_log)
    assert np.all(np.abs(z) < 5.0) and np.all(np.abs(z_log) < 5.0)
    assert all((res[g[0]].exchange["downhill"] > 100).all() for g in groups)
    monkeypatch.setattr(rex, "_Exchanger", _NoPdV)
    res, groups, p = _gas_run(16, 4000, 1)
    z_log = _log_balance_z(res, groups, p)
    print("without P dV, from the logs", z_log)
    assert all(res[g[0]].exchange["downhill"].sum() == 0 for g in groups)
    assert z_log.min() > 20.0, z_log


def test_exchange_bookkeeping_matches_the_logged_energies():
    """Every attempt of a logged run, replayed from the log alone: the pairs of neighbouring temperatures held
    before the step (alternating parity), D from the logged energies of the step, the counter-based uniform, and
    the decision u < min(1, exp(D)). The temperatures held after the step are those before with exactly the accepted
    swaps applied, and the exchanger's counters (attempts, accepted, downhill, uphill acceptance) are the replay's."""
    G, steps, interval, seed = 3, 400, 4, 7
    structures, temps, groups = _harmonic_ladder(G, seed)
    res = MD(Harmonic(1.0), ensemble=NVT(Langevin(friction=0.01)), timestep=5.0, noise="hash", fix_com=False,
             log_interval=1, seed=seed).run(structures, temperature=temps, steps=steps,
                                            exchange=ReplicaExchange(interval=interval, groups=groups))
    beta = 1.0 / (units.kB * BALANCE_LADDER)
    swaps = 0
    for g in groups:
        T = np.stack([res[k].log["target_temperature"] for k in g], 1)
        U = np.stack([res[k].log["energy"] for k in g], 1)
        rung = np.abs(T[:, :, None] - BALANCE_LADDER).argmin(-1)  # (steps + 1, replica)
        att, acc, down, up = np.zeros(3, int), np.zeros(3, int), np.zeros(3, int), np.zeros(3)
        for n in range(1, steps + 1):
            before, after = rung[n - 1], rung[n]
            if n % interval:
                assert np.array_equal(after, before)
                continue
            expect = before.copy()
            holder = {int(r): q for q, r in enumerate(before)}
            for m in range(0 if (n // interval) % 2 == 1 else 1, 3, 2):
                i, j = holder[m], holder[m + 1]
                d = (beta[m] - beta[m + 1]) * (U[n, i] - U[n, j])
                key = torch.tensor([(g[0] << 32) + m])
                u = float(hash_uniform(key, n, exchange_stream(seed))[0])
                ok = u < math.exp(min(d, 0.0))
                if ok:
                    expect[i], expect[j] = m + 1, m
                att[m] += 1
                acc[m] += ok
                down[m] += d > 0
                up[m] += math.exp(d) if d < 0 else 0.0
            assert np.array_equal(after, expect), (g, n, before, after, expect)
        info = res[g[0]].exchange
        assert info["attempts"].tolist() == att.tolist() and info["accepted"].tolist() == acc.tolist()
        assert info["downhill"].tolist() == down.tolist()
        assert np.allclose(info["uphill_acceptance"], up, rtol=1e-12, atol=1e-12)
        swaps += acc.sum()
    assert swaps > 50


def test_parallel_tempering_metadynamics_acceptance_reads_the_cross_biases():
    """With biases tied to temperatures (a ``plumed`` hook), D = (b_i - b_j)(U_i - U_j) + b_i (V_i(x_i) - V_i(x_j))
    + b_j (V_j(x_j) - V_j(x_i)) on the unbiased energies U (Bussi et al. 2006), and accepted pairs are reported to the
    hook. Group 0's cross biases turn a certain acceptance into a certain rejection; group 1's the opposite."""
    kb = units.kB
    kt = kb * np.array([100.0, 200.0, 300.0, 100.0, 200.0])
    bias = np.array([0.5, 0.0, 0.0, 0.0, 0.0])  # each structure's own bias V_i(x_i)
    u = np.array([1.0, 0.0, 7.0, 0.0, 50.0])  # unbiased: D > 0 for group 0, D << 0 for group 1

    class Hook:
        swapped = None

        def cross(self, st, pairs, step):
            assert pairs == [(0, 1), (3, 4)]  # rows held by the colder and the hotter member of each group
            v_ij = torch.tensor([60.0, -60.0], dtype=torch.float64)  # V_i(x_j)
            v_ji = torch.tensor([0.0, 60.0], dtype=torch.float64)  # V_j(x_i)
            return v_ij, v_ji

        def swap(self, pairs):
            self.swapped = pairs

    counts = [2, 2, 3, 2, 2]
    st = _State(kt.copy(), u + bias, np.ones(5), counts, [10, 11, 5, 20, 21], 1)
    st.bias_energy = torch.tensor(bias, dtype=torch.float64)
    members = {10: (0, 10, 0), 11: (0, 10, 1), 20: (1, 20, 0), 21: (1, 20, 1)}
    ex = _Exchanger(1, members, None, NoseHooverChain(tau=50.0, chain_length=2))
    ex.plumed = hook = Hook()
    xi = torch.arange(10.0).reshape(5, 2)
    st.comp_state = [{"xi": xi.clone(), "p_xi": -xi.clone()}, ex.init_state(st)]
    st.cstate = st.comp_state[1]
    ex.apply(st, None)
    b = 1.0 / kt
    d0 = (b[0] - b[1]) * (u[0] - u[1]) + b[0] * (bias[0] - 60.0) + b[1] * (bias[1] - 0.0)
    d1 = (b[3] - b[4]) * (u[3] - u[4]) + b[3] * (bias[3] + 60.0) + b[4] * (bias[4] - 60.0)
    assert d0 < -100 and d1 > 100  # the cross terms decide both
    assert hook.swapped == [(3, 4)]
    assert torch.equal(st.kt, torch.as_tensor(kt)[[0, 1, 2, 4, 3]])
