"""Ring-polymer contraction operator: ``contraction``, ``contract`` and ``expand_forces``.

Contraction is trigonometric interpolation of the bead path by its ``P2`` lowest normal modes, evaluated at the
contracted beads (Markland and Manolopoulos, J. Chem. Phys. 129, 024105 (2008)). Checked here: identity at
``P2 = P``, the centroid at ``P2 = 1``, exact reproduction of a path made of the kept modes only, the kept modes
in normal-mode space, the centroid kept at every ``P2``, and the force map as the exact gradient of the contracted
potential.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import Crash, HarmonicTrap, NaNBeyond, VolumeEinstein, crash_after
from support.devices import cuda_available
from turbomace import units
from turbomace.pimd import PILE, CentroidBias, ReplicaExchange, pimd
from turbomace.pimd.forces import Contraction

from turbomace.pimd.normal_modes import contract, contraction, expand_forces, transform

torch.set_default_dtype(torch.float64)


@pytest.mark.parametrize("P", [1, 2, 3, 4, 5, 8, 16, 32])
def test_contraction_to_all_beads_is_the_identity(P):
    np.testing.assert_allclose(contraction(P, P), np.eye(P), atol=1e-13)


@pytest.mark.parametrize("P", [1, 4, 7, 32])
def test_contraction_to_one_bead_is_the_centroid(P):
    rng = np.random.default_rng(P)
    q = torch.as_tensor(rng.normal(size=(P, 5, 3)))
    T = torch.as_tensor(contraction(P, 1))
    torch.testing.assert_close(contract(T, q)[0], q.mean(0), rtol=0, atol=1e-13)
    f = torch.as_tensor(rng.normal(size=(1, 5, 3)))
    F = expand_forces(T, f)
    assert F.shape == (P, 5, 3)
    torch.testing.assert_close(F, f.expand(P, 5, 3), rtol=0, atol=1e-13)  # every bead feels the centroid force


@pytest.mark.parametrize("P,P2", [(32, 1), (32, 2), (32, 4), (32, 5), (32, 8), (32, 16), (12, 6), (9, 4), (9, 3)])
def test_band_limited_path_is_reproduced_at_the_contracted_beads(P, P2):
    """A path made only of the modes contraction keeps is sampled exactly at the contracted beads' times."""
    rng = np.random.default_rng(10 * P + P2)

    def path(tau):  # [len(tau), 4, 3]
        out = np.zeros((len(tau), 4, 3)) + a0
        for f, (b, c) in enumerate(zip(bs, cs), start=1):
            out += b * np.cos(2 * np.pi * f * tau)[:, None, None]
            if 2 * f < P2:
                out += c * np.sin(2 * np.pi * f * tau)[:, None, None]
        return out

    a0 = rng.normal(size=(4, 3))
    nf = P2 // 2  # frequencies 1 .. P2/2 (the cosine only at P2/2 for even P2)
    bs = [rng.normal(size=(4, 3)) for _ in range(nf)]
    cs = [rng.normal(size=(4, 3)) for _ in range(nf)]
    q = torch.as_tensor(path(np.arange(P) / P))
    q2 = contract(torch.as_tensor(contraction(P, P2)), q)
    np.testing.assert_allclose(q2.numpy(), path(np.arange(P2) / P2), atol=1e-12)


@pytest.mark.parametrize("P,P2", [(32, 4), (32, 7), (16, 8), (9, 4)])
def test_contraction_keeps_the_lowest_modes_and_the_centroid(P, P2):
    T = contraction(P, P2)
    C = transform(P)
    TC = T @ C  # the contracted beads' dependence on each normal mode of the full ring
    f = np.minimum(np.arange(P), P - np.arange(P))
    sine = np.arange(P) * 2 > P
    kept = (2 * f < P2) | ((2 * f == P2) & ~sine)
    assert kept.sum() == P2
    np.testing.assert_allclose(TC[:, ~kept], 0.0, atol=1e-13)
    assert np.linalg.matrix_rank(TC[:, kept]) == P2
    np.testing.assert_allclose(T.sum(1), 1.0, atol=1e-13)  # rigid translations pass through: centroid kept
    np.testing.assert_allclose(T.mean(0), 1.0 / P, atol=1e-13)  # the contracted beads' mean is the full centroid


@pytest.mark.parametrize("P,P2", [(8, 8), (16, 4), (16, 3), (32, 1), (6, 4)])
def test_expanded_forces_are_the_gradient_of_the_contracted_potential(P, P2):
    """``expand_forces`` is ``-d/dq`` of ``(P/P2) sum_s' V(T q)_s'`` for a smooth anharmonic ``V``."""
    rng = np.random.default_rng(P * P2)
    T = torch.as_tensor(contraction(P, P2))
    w = torch.as_tensor(rng.normal(size=(3,)))

    def V(x):  # per contracted bead, summed over atoms
        return (torch.sin(x @ w) + 0.3 * (x * x).sum(-1) ** 2).sum(-1)

    q = torch.tensor(rng.normal(size=(P, 6, 3)), requires_grad=True)
    E = (P / P2) * V(contract(T, q)).sum()
    (grad,) = torch.autograd.grad(E, q)
    q2 = contract(T, q.detach()).requires_grad_(True)
    (g2,) = torch.autograd.grad(V(q2).sum(), q2)
    torch.testing.assert_close(expand_forces(T, -g2), -grad, rtol=1e-12, atol=1e-12)


def test_contraction_rejects_more_beads_than_the_ring():
    with pytest.raises(ValueError, match="1 <= P2 <= P"):
        contraction(4, 5)
    with pytest.raises(ValueError, match="1 <= P2 <= P"):
        contraction(4, 0)


K1, K2 = 1.0, 0.4  # model: K1; full: K1 + K2, so the contracted difference is a K2 trap


def _hydrogens(W=2, n=3):
    return [Atoms("H" * n, positions=0.2 * np.arange(3 * n).reshape(n, 3) / n) for _ in range(W)]


def test_contraction_to_all_beads_reproduces_the_full_model():
    kw = dict(beads=8, temperature=300.0, timestep=0.5, steps=200, thermostat=PILE(tau=20.0), seed=4, init="free",
              log_interval=20)
    ref = pimd(_hydrogens(), HarmonicTrap(K1 + K2), **kw)
    out = pimd(_hydrogens(), HarmonicTrap(K1), contraction=Contraction(HarmonicTrap(K1 + K2), beads=8), **kw)
    for a, b in zip(out, ref):
        np.testing.assert_allclose(a.beads, b.beads, rtol=0, atol=1e-9)
        np.testing.assert_allclose(a.log["potential"], b.log["potential"], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(a.log["kinetic_cv"], b.log["kinetic_cv"], rtol=1e-9, atol=1e-12)
    assert out[0].config["contraction"]["beads"] == 8


def test_equilibrium_report_pairs_walkers_for_uncertainty():
    from examples.pimd.dispersion_contraction import paired_comparisons

    def sample(value, **identity):
        return dict(potential_meV_per_molecule=value, kinetic_cv_meV_per_molecule=2 * value,
                    rdf={"OO": [0.0, value]}, **identity)

    runs = dict(full=dict(ms_per_step=6, samples=[sample(10), sample(30)]),
                four=dict(ms_per_step=2, samples=[sample(35, walker=1), sample(11, walker=0)]))
    result = paired_comparisons(runs)["four"]
    assert result["speedup"] == 3
    assert result["potential_meV_per_molecule"] == dict(mean=3.0, sem=pytest.approx(2.0))
    np.testing.assert_allclose(result["rdf"]["OO"]["sem"], [0., 2.])
    reverse = paired_comparisons(runs, "four")["full"]
    assert reverse["speedup"] == pytest.approx(1/3)
    assert reverse["potential_meV_per_molecule"] == dict(mean=-3.0, sem=pytest.approx(2.0))
    runs["four"]["samples"].pop()
    with pytest.raises(ValueError, match="same walkers"):
        paired_comparisons(runs)
    runs["full"]["samples"].pop(0)
    runs["full"]["samples"][0]["walker"] = 1
    assert paired_comparisons(runs)["four"]["kinetic_cv_meV_per_molecule"] == dict(mean=10.0, sem=None)


def test_equilibrium_cases_name_beads_and_interval():
    from examples.pimd.dispersion_contraction import contraction_case

    assert [contraction_case(c) for c in ("base", "full", "4", "32", "4/8")] == ["base", "full", "4", "32", "4/8"]
    for bad in ("0", "33", "4/", "4/0", "/4", "x", "4/x", "-1"):
        with pytest.raises(ValueError, match="a case is"):
            contraction_case(bad)


def test_fixed_path_screen_matches_analytic_centroid_contraction():
    from examples.pimd.dispersion_contraction import screen_path

    base, full = HarmonicTrap(K1), HarmonicTrap(K1 + K2)
    run, = pimd(_hydrogens(1, 2), base, beads=4, steps=3, init="free", structure_ids=[17])
    record = screen_path(run, base, full, [1, 4], molecules=2)
    d = run.beads - run.beads.mean(axis=0)
    # Both changes are -k2/2 times the discarded mean squared displacement, per molecule.
    expected = -0.5 * K2 * np.square(d).sum(axis=(1, 2)).mean() * 1000 / 2
    results = record["contracted_minus_full"]
    assert results["1"]["potential_meV_per_molecule"] == pytest.approx(expected)
    assert results["1"]["kinetic_cv_meV_per_molecule"] == pytest.approx(expected)
    assert results["1"]["force_component_rms_eV_per_A"] == pytest.approx(K2 * np.sqrt(np.square(d).mean()))
    np.testing.assert_allclose(list(results["4"].values()), 0., atol=1e-12)
    assert record["walker"] == 17 and record["rms_bead_spread_A"] > 0


@pytest.mark.parametrize("P2", [1, 2, 3])
def test_contracted_run_conserves_its_hamiltonian(P2):
    """Without a thermostat ``H_P`` (the log's ``conserved``, with the contracted potential) drifts no more than in
    the uncontracted run: the expanded forces are the gradient of the contracted energy."""
    kw = dict(beads=8, temperature=300.0, timestep=0.1, steps=2000, thermostat=None, seed=6, init="free",
              log_interval=10)
    ref = pimd(_hydrogens(1), HarmonicTrap(K1 + K2), **kw)[0].log["conserved"]
    out = pimd(_hydrogens(1), HarmonicTrap(K1), contraction=Contraction(HarmonicTrap(K1 + K2), beads=P2),
               **kw)[0].log["conserved"]
    spread_ref, spread = np.ptp(ref), np.ptp(out)
    assert spread < 3 * spread_ref + 1e-8, (spread, spread_ref)


def test_one_contracted_bead_puts_the_centroid_difference_force_on_every_bead():
    from turbomace.pimd.forces import ContractedForces
    from turbomace.pimd.state import RingPolymerState

    P = 6
    at = _hydrogens(1, 2)[0]
    st = RingPolymerState.build([at.positions], [at.numbers], [at.get_masses()], np.array([at.cell.array]), [False],
                                np.array([0]), np.array([300.0]), P, torch.device("cpu"))
    st.q.add_(torch.as_tensor(np.random.default_rng(1).normal(scale=0.05, size=(P, 2, 3))))
    cf = ContractedForces(HarmonicTrap(K1), HarmonicTrap(K1 + K2), st, 1)
    e, f, _ = cf(st, rebuild=True)
    centroid = st.q.mean(0)
    expected = -K1 * st.q - K2 * centroid[None]
    torch.testing.assert_close(f, expected, rtol=0, atol=1e-12)
    e_exp = 0.5 * K1 * (st.q ** 2).sum((1, 2)) + 0.5 * K2 * (centroid ** 2).sum()
    torch.testing.assert_close(e[:, 0], e_exp, rtol=0, atol=1e-12)


@pytest.mark.parametrize("interval", [1, 4])
def test_all_bead_correction_keeps_exact_full_observables_without_a_transform(monkeypatch, interval):
    from turbomace.pimd import forces
    from turbomace.pimd.state import RingPolymerState

    def unexpected(*args):
        pytest.fail("the all-bead map is the identity")

    for name in ("contraction", "contract", "expand_forces"):
        monkeypatch.setattr(forces, name, unexpected)
    p = 7
    at = _hydrogens(1, 2)[0]
    state = RingPolymerState.build([at.positions], [at.numbers], [at.get_masses()], np.array([at.cell.array]), [False],
                                   np.array([0]), np.array([300.0]), p, torch.device("cpu"))
    state.q.add_(torch.as_tensor(np.random.default_rng(42).normal(scale=.05, size=(p, 2, 3))))
    model = forces.ContractedForces(HarmonicTrap(K1), HarmonicTrap(K1 + K2), state, p, interval=interval)
    ref = forces.BeadForces(HarmonicTrap(K1 + K2), state)
    actual = model(state, rebuild=True, virial=True, step=0)
    expected = ref(state, rebuild=True, virial=True)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.testing.assert_close(model.kicks.view_as(state.q), -(K1 + interval * K2) * state.q)
    state.q.add_(.01)
    assert model.skin_bound(state) > 0
    if interval > 1:
        _, fast, _ = model(state, step=1)
        torch.testing.assert_close(fast, -K1 * state.q)
        saved = model.kicks.clone()
        _, full, _ = model(state)
        torch.testing.assert_close(full, ref(state)[1], rtol=0, atol=0)
        torch.testing.assert_close(model.kicks, saved, rtol=0, atol=0)


def test_contraction_arguments_are_checked():
    with pytest.raises(ValueError, match="positive integer"):
        Contraction(HarmonicTrap(K1), beads=0)
    with pytest.raises(ValueError, match="must not exceed"):
        pimd(_hydrogens(1), HarmonicTrap(K1), beads=4, steps=1, contraction=Contraction(HarmonicTrap(K1), beads=8))
    with pytest.raises(TypeError, match="Contraction"):
        pimd(_hydrogens(1), HarmonicTrap(K1), beads=4, steps=1, contraction=2)


@pytest.mark.parametrize("P2, interval", [(1, 4), (2, 3), (8, 4)])
def test_interval_is_multiple_time_stepping(P2, interval):
    """Kicks with ``interval`` times the correction at its multiples and without it between them (#1069), against the
    harmonic ring propagated with a matrix exponential. The logged energies and forces hold the correction once."""
    from scipy.linalg import expm

    P, T, dt, steps = 8, 300.0, 0.4, 24
    kw = dict(beads=P, temperature=T, timestep=dt, thermostat=None, seed=6, init="free", log_interval=interval,
              trajectory_interval=interval, beads_in_trajectory=True)
    base, full = HarmonicTrap(K1), HarmonicTrap(K1 + K2)
    start = pimd(_hydrogens(), HarmonicTrap(K1), steps=0, **kw)
    res = pimd(_hydrogens(), base, steps=steps, contraction=Contraction(full, beads=P2, interval=interval), **kw)
    # The correction costs one call of each model on its beads, or of the full model alone on all beads.
    assert full.calls == steps // interval + 1
    assert base.calls == steps + 1 + (full.calls if P2 < P else 0)

    m, one, zero = _hydrogens()[0].get_masses()[0], np.eye(P), np.zeros((P, P))
    ring = m * (P * units.kB * T / units.hbar) ** 2 * (2 * one - np.roll(one, 1, 0) - np.roll(one, -1, 0))
    free = expm(dt * units.fs * np.block([[zero, one / m], [-ring, zero]]))
    T2 = contraction(P, P2)
    change = K2 * P / P2 * T2.T @ T2

    def kick(n):
        k = K1 * one + (0 if n % interval else interval) * change
        return np.block([[one, zero], [-0.5 * dt * units.fs * k, one]])

    total = np.eye(2 * P)
    for n in range(steps):
        total = kick(n + 1) @ free @ kick(n) @ total
    for a, b in zip(res, start):
        expected = total @ np.concatenate([b.beads, b.bead_momenta]).reshape(2 * P, -1)
        np.testing.assert_allclose(np.concatenate([a.beads, a.bead_momenta]).reshape(2 * P, -1), expected,
                                   atol=1e-10)
        q = a.trajectory  # [frames, P, atoms, 3]
        f = -np.einsum("st,ftia->fsia", K1 * one + change, q)
        np.testing.assert_allclose(a.log["potential"], -0.5 * (q * f).sum((1, 2, 3)) / P, rtol=1e-11)
        virial = 0.5 * ((q - q.mean(1, keepdims=True)) * f).sum((1, 2, 3)) / P
        np.testing.assert_allclose(a.log["kinetic_cv"], 4.5 * units.kB * T - virial, rtol=1e-11)
        np.testing.assert_allclose(a.centroid_forces, f.mean(1), atol=1e-11)


def test_interval_keeps_the_energy_and_the_pressure():
    """Without a thermostat the logged ``conserved`` is flatter with the correction every 4 steps of 0.1 fs than with
    every force at steps of 0.4 fs. The last row of energies and pressures is that of the same path on its own."""
    kw = dict(beads=8, temperature=300.0, thermostat=None, seed=6, init="free")
    spread = []
    for M in (1, 4):
        run, = pimd(_hydrogens(1), HarmonicTrap(K1), contraction=Contraction(HarmonicTrap(K1 + K2), 2, M),
                    timestep=0.4 / M, steps=500 * M, log_interval=5 * M, **kw)
        spread.append(np.ptp(run.log["conserved"]))
    assert spread[1] < 0.5 * spread[0], spread

    sites = 2.5 * (np.indices((2, 2, 2)).reshape(3, -1).T + 0.25)
    crystal = Atoms("H8", positions=sites, cell=5 * np.eye(3), pbc=True)
    weak, strong = (VolumeEinstein(k, 1.5, sites, crystal.cell.array) for k in (K1, K1 + K2))
    kw = dict(beads=4, temperature=300.0, timestep=0.5, init="free", thermostat=PILE(tau=20.0), log_interval=4,
              log_stress=True)
    run = pimd(crystal, weak, steps=8, contraction=Contraction(strong, beads=2, interval=4), **kw)
    alone = pimd(crystal, weak, steps=0, contraction=Contraction(strong, beads=2), initial_beads=[run.beads], **kw)
    for name in ("potential", "kinetic_cv", "kinetic_prim", "ti_correction", "pressure_cv", "stress_cv_xy"):
        np.testing.assert_allclose(run.log[name][-1], alone.log[name][0], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("calls, saved", [(10, 6), (12, 8), (14, 10)])
@pytest.mark.parametrize("mode_state", [False, True])
def test_interval_continues_from_any_checkpoint(calls, saved, tmp_path, mode_state):
    """A checkpoint between two applications of the correction, or at one, continues bit for bit."""
    from turbomace.pimd.checkpoint import latest, read_meta

    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=16, thermostat=PILE(tau=20.0), seed=4, init="free",
              log_interval=4, contraction=Contraction(HarmonicTrap(K1 + K2), beads=2, interval=4))
    kw.update(mode_state=mode_state)
    ref = pimd(_hydrogens(), HarmonicTrap(K1), **kw)
    kw.update(checkpoint_dir=tmp_path, checkpoint_interval=2)
    with pytest.raises(Crash):
        pimd(_hydrogens(), crash_after(HarmonicTrap(K1), calls), **kw)
    assert read_meta(latest(tmp_path))["step"] == saved
    with pytest.raises(ValueError, match="different contraction"):
        pimd(_hydrogens(), HarmonicTrap(K1), **dict(kw, contraction=Contraction(HarmonicTrap(K1 + K2), beads=2)))
    for a, b in zip(pimd(_hydrogens(), HarmonicTrap(K1), **kw), ref):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.bead_momenta, b.bead_momenta)
        np.testing.assert_array_equal(a.log, b.log)


def test_restart_takes_the_forces_to_modes_as_the_steps_do(tmp_path, monkeypatch):
    """PyTorch's product may round otherwise than the native step's, as on arm64, so a run that continues from a
    checkpoint must not take its forces from it."""
    from turbomace.pimd import _mode_state

    product = _mode_state.to_modes
    monkeypatch.setattr(_mode_state, "to_modes", lambda *a: product(*a) * (1 + 1e-12))
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=8, thermostat=PILE(tau=20.0), seed=4, init="free",
              mode_state=True)
    ref = pimd(_hydrogens(), HarmonicTrap(K1), **kw)
    kw.update(checkpoint_dir=tmp_path, checkpoint_interval=2)
    with pytest.raises(Crash):
        pimd(_hydrogens(), crash_after(HarmonicTrap(K1), 6), **kw)
    for a, b in zip(pimd(_hydrogens(), HarmonicTrap(K1), **kw), ref):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.bead_momenta, b.bead_momenta)


class _StopsWalkerZero(CentroidBias):
    """No bias. The first of three walkers asks to stop at step ``at``."""

    def __init__(self, at):
        self.at, self.asks = at, []

    def describe(self):
        return {"type": "stop", "at": self.at}

    def evaluate(self, step, state, checkpoint=False, centroids=None):
        return torch.zeros(state.W), torch.zeros(state.A, 3), None

    def commit(self, step):
        self.asks = [0] if step == self.at else []

    def stopped(self):
        return self.asks

    def drop(self, walkers):
        self.asks = []


@pytest.mark.parametrize("sync", [1, 8])
def test_interval_when_walkers_end(sync, monkeypatch):
    """Walkers that fail or stop, between two applications of the correction or at one, leave the others' bits alone. A
    stopped walker's energy holds the correction."""
    monkeypatch.setenv("TM_PIMD_SYNC", str(sync))
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=24, thermostat=PILE(tau=20.0), seed=4, init="free",
              log_interval=4, contraction=Contraction(HarmonicTrap(K1 + K2), beads=2, interval=4))
    good = _hydrogens(3)
    ref = pimd(good, HarmonicTrap(K1), structure_ids=[1, 2, 3], **kw)
    ended = []
    for radius in (0.38, 0.39, 0.41):
        walkers = [Atoms("HeH2", positions=good[0].positions + 0.1)] + good
        failed, *rest = pimd(walkers, NaNBeyond(radius, K1), structure_ids=[0, 1, 2, 3], **kw)
        assert failed.failed
        ended.append(failed.steps + 1)
        for a, b in zip(rest, ref):
            np.testing.assert_array_equal(a.beads, b.beads)
            np.testing.assert_array_equal(a.log["energy"], b.log["energy"])
    assert {n % 4 == 0 for n in ended} == {True, False}, ended  # failures at both kinds of step
    for at in (6, 8):
        stopped, *rest = pimd(good, HarmonicTrap(K1), structure_ids=[1, 2, 3], bias=_StopsWalkerZero(at), **kw)
        assert stopped.stopped and stopped.steps == at
        q, q2 = stopped.beads, np.einsum("st,tia->sia", contraction(4, 2), stopped.beads)
        assert stopped.energy == pytest.approx(0.5 * K1 * (q * q).sum() / 4 + 0.5 * K2 * (q2 * q2).sum() / 2, rel=1e-12)
        for a, b in zip(rest, ref[1:]):
            np.testing.assert_array_equal(a.beads, b.beads)


def test_interval_with_replica_exchange():
    """After a swap both walkers go on with the correction of their new paths: ``conserved`` stays continuous, and the
    logged energies are those of the paths."""
    kw = dict(beads=4, temperature=[240.0, 300.0, 340.0], timestep=0.1, seed=10, init="free", steps=80, log_interval=4,
              thermostat=None, trajectory_interval=4, beads_in_trajectory=True, exchange=ReplicaExchange(interval=8))
    res = pimd(_hydrogens(3), HarmonicTrap(K1), contraction=Contraction(HarmonicTrap(K1 + K2), 1, interval=4), **kw)
    assert sum(r.exchanges[1] for r in res) > 3
    for r in res:
        q, centroid = r.trajectory, r.trajectory.mean(1)
        energy = 0.5 * K1 * (q ** 2).sum((-1, -2)).mean(1) + 0.5 * K2 * (centroid ** 2).sum((-1, -2))
        np.testing.assert_allclose(r.log["potential"], energy, rtol=1e-12)
        assert np.ptp(r.log["conserved"]) < 0.01 * r.log["conserved"].mean()


def test_interval_arguments_are_checked():
    full = HarmonicTrap(K1 + K2)
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="interval must be a positive integer"):
            Contraction(full, beads=1, interval=bad)
    kw = dict(beads=4, steps=8, log_interval=4, contraction=Contraction(full, beads=1, interval=4))
    for name, value in (("steps", 6), ("log_interval", 2), ("trajectory_interval", 6)):
        with pytest.raises(ValueError, match=f"{name} must be a multiple"):
            pimd(_hydrogens(1), HarmonicTrap(K1), **dict(kw, **{name: value}))
    with pytest.raises(ValueError, match="exchange interval must be a multiple"):
        pimd(_hydrogens(2), HarmonicTrap(K1), temperature=[300.0, 330.0], exchange=ReplicaExchange(interval=2), **kw)

    class ReadsTheEnergy(_StopsWalkerZero):
        def evaluate_with_model(self, step, state, energy, forces, checkpoint=False, centroids=None):
            return self.evaluate(step, state)

    with pytest.raises(ValueError, match="one bead with a bias"):
        pimd(_hydrogens(1), HarmonicTrap(K1), bias=ReadsTheEnergy(0), **dict(kw, beads=1))
    same = [pimd(_hydrogens(1), full, **dict(kw, contraction=c))[0].beads for c in (None, Contraction(full, 1, 4))]
    np.testing.assert_array_equal(*same)  # one model is its own correction
    assert "interval" not in Contraction(full, beads=1).to_dict()  # as in manifests from before there was one
    assert Contraction(full, beads=1, interval=4).to_dict()["interval"] == 4


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_charged_dispersion_correction_and_restart(device, variant_cases, tmp_path):
    """The contracted models read their own dispersion and embedding inputs, also on restart."""
    from ase.build import molecule
    from turbomace import Dispersion, _core, load

    if device == "cuda" and not cuda_available():
        pytest.skip("requires CUDA")
    if not getattr(_core, "has_dispersion" if device == "cuda" else "has_host_dispersion", False):
        pytest.skip("requires native dispersion")
    (program, _), = variant_cases("embedding")
    base = load(program, device=device, radial="exact", dispersion=Dispersion(model="d3", method="pbe"))
    full = load(program, device=device, radial="exact", dispersion=Dispersion(model="d4", method="pbe"))
    waters = [molecule("H2O"), molecule("H2O")]
    for i, atoms in enumerate(waters):
        atoms.info.update(total_charge=(-1.0, 1.0)[i], total_spin=2.0)
    opts = dict(beads=4, contraction=Contraction(full, beads=1), init="classical", max_atoms=4,
                steps=1, checkpoint_dir=tmp_path, log_interval=1)
    out = pimd(waters, base, **opts)
    # At step zero all beads start at their centroid, so the full correction is exact.
    np.testing.assert_allclose([r.log["potential"][0] for r in out], full.compute(waters)["energy"],
                               rtol=0, atol=1e-9)
    resumed = pimd(waters, base, **dict(opts, steps=2))
    direct = pimd(waters, base, **dict(opts, steps=2, checkpoint_dir=None))
    for r, d in zip(resumed, direct):
        np.testing.assert_array_equal(r.beads, d.beads)
    with pytest.raises(ValueError, match="contraction"):
        pimd(waters, base, **dict(opts, steps=3, contraction=Contraction(base, beads=1)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("method, beads, interval, max_atoms", [("d3", 2, 1, None), ("d3", 4, 1, None), ("d4", 1, 2, 7),
                                                                ("d4", 4, 2, None)])
def test_a_dispersion_correction_needs_no_network(device, method, beads, interval, max_atoms, variant_cases, monkeypatch,
                                                  tmp_path):
    """A full model that adds dispersion to the base model evaluates the correction alone, and a ``Dispersion`` needs no
    second model. Results and checkpoints are the same."""
    from ase.build import molecule
    from turbomace import Dispersion, _core, load
    from turbomace.pimd import forces

    if device == "cuda" and not cuda_available():
        pytest.skip("requires CUDA")
    if not getattr(_core, "has_dispersion" if device == "cuda" else "has_host_dispersion", False):
        pytest.skip("requires native dispersion")
    (program, _), = variant_cases("embedding")
    waters = [molecule("H2O", cell=[6.0, 6.5, 7.0], pbc=True) for _ in range(2)]
    for i, atoms in enumerate(waters):
        atoms.info.update(total_charge=(-1.0, 1.0)[i], total_spin=2.0)

    dispersion = Dispersion(model=method, method="pbe")

    def run(steps=4, loaded=True, **options):
        base = load(program, device=device, radial="exact")
        full = load(program, device=device, radial="exact", dispersion=dispersion) if loaded else dispersion
        out = pimd(waters, base, beads=4, steps=steps, contraction=Contraction(full, beads=beads, interval=interval),
                   max_atoms=max_atoms, log_interval=2, log_stress=True, seed=3, temperature=300, timestep=0.3, **options)
        assert np.ptp(out[0].beads, axis=0).max() > 0.01
        assert base.dispersion is None
        np.testing.assert_array_equal(base.compute(waters)["energy"],
                                      load(program, device=device, radial="exact").compute(waters)["energy"])
        return out

    def compare(runs, others):
        for a, b in zip(runs, others):
            np.testing.assert_allclose(a.beads, b.beads, rtol=0, atol=1e-9)
            for key in a.log.dtype.names:
                np.testing.assert_allclose(a.log[key], b.log[key], rtol=1e-8, atol=1e-8, err_msg=key)

    with monkeypatch.context() as patch:
        patch.setattr(forces, "_adds_correction", lambda *models: False)
        expected = run()
    monkeypatch.setattr(forces, "_twin", None)  # no further model
    compare(run(), expected)
    run(steps=2, checkpoint_dir=tmp_path)
    compare(run(checkpoint_dir=tmp_path, loaded=False), expected)


def test_a_dispersion_contraction_needs_a_plain_model(variant_cases):
    from turbomace import Dispersion, load

    dispersion = Dispersion(model="d2", method="pbe")
    (program, _), = variant_cases("residual")
    for model in (HarmonicTrap(K1), load(program, dispersion=dispersion)):
        with pytest.raises(ValueError, match="without one"):
            pimd(_hydrogens(1), model, beads=4, steps=1, contraction=Contraction(dispersion, beads=1))


def test_common_contraction_intervals():
    from examples.pimd.dispersion_contraction import common_intervals

    assert common_intervals(["full", "1", "4"], 4000) == (4, 80)
    assert common_intervals(["4", "4/2", "4/4", "4/8"], 4000) == (8, 80)
    assert common_intervals(["4/3", "4/4"], 120) == (12, 72)
    assert common_intervals(["4/2", "4/4"], 8) == (4, 8)
    with pytest.raises(ValueError, match="multiple of 12"):
        common_intervals(["4/3", "4/4"], 16)


def test_contraction_interval_summary(tmp_path, capsys):
    import json
    from examples.pimd.dispersion_contraction import main

    sample = dict(walker=2, potential_meV_per_molecule=10., kinetic_cv_meV_per_molecule=7., rdf={"OO": [0., 1.]})
    runs = {"four": dict(ms_per_step=8, samples=[sample]),
            "4/8": dict(ms_per_step=4, samples=[dict(sample, potential_meV_per_molecule=12.)])}
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"runs": runs}))
    main(["--summarize", str(path), "--reference", "4"])
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"4/8"}
    assert result["4/8"]["speedup"] == 2
    assert result["4/8"]["potential_meV_per_molecule"] == {"mean": 2., "sem": None}
    path.write_text(json.dumps({"runs": runs, "reference": "four"}))
    main(["--summarize", str(path)])
    assert json.loads(capsys.readouterr().out) == result
    for options in (["--summarize", str(path), "--reference", "full"], ["--reference", "4", "--cases", "base"],
                    ["--steps", "13", "--cases", "4/8"], ["--molecules", "1"]):
        with pytest.raises(SystemExit):
            main(options)



def _contraction_example(monkeypatch):
    import turbomace
    from examples.pimd import dispersion_contraction as example
    from examples.pimd._common import _place_water

    base = HarmonicTrap(.1)
    base.program = None
    monkeypatch.setattr(example, "load_model", lambda _: base)
    monkeypatch.setattr(turbomace, "load", lambda *a, **kw: HarmonicTrap(.12))
    monkeypatch.setattr(example, "water_box", lambda base, n, *a, **kw: _place_water(n, 0))
    return example


def test_contraction_resume_preserves_preparation_samples_and_paired_results(tmp_path, monkeypatch, capsys):
    import json
    import turbomace.pimd as driver
    from bench.pimd import main

    example = _contraction_example(monkeypatch)
    path = tmp_path / "subdir" / "sweep.json"
    args = ["contraction", "--synthetic", "--molecules", "2", "--walkers", "2", "--walker-batch", "1",
            "--steps", "8", "--reference", "4", "--cases", "4", "4/2", "4/8", "--output", str(path)]

    def interrupt(*a, **kw):
        if kw["contraction"].interval == 8:
            raise InterruptedError
        return pimd(*a, **kw)

    monkeypatch.setattr(driver, "pimd", interrupt)
    with pytest.raises(InterruptedError):
        main(args)
    first = json.loads(path.read_text())
    assert list(first["runs"]) == ["four", "4/2"]
    assert first["box"]["molecules"] == 2 and first["trajectory_interval"] == 8

    def finish(boxes, *a, **kw):
        assert kw["contraction"].interval == 8
        for atoms in boxes:
            np.testing.assert_array_equal(atoms.positions, first["box"]["positions_A"])
        return pimd(boxes, *a, **kw)

    monkeypatch.setattr(driver, "pimd", finish)
    monkeypatch.setattr(example, "water_box", lambda *a, **kw: pytest.fail("repeated equilibration"))
    main([*args, "--resume"])
    saved = path.read_bytes()
    after = json.loads(saved)
    assert all(after["runs"][key] == run for key, run in first["runs"].items())
    assert after["box"] == first["box"]
    assert [s["walker"] for s in after["runs"]["4/8"]["samples"]] == [0, 1]
    assert set(after["case_minus_four"]) == {"4/2", "4/8"}
    assert after["case_minus_four"]["4/2"] == first["case_minus_four"]["4/2"]
    monkeypatch.setattr(driver, "pimd", lambda *a, **kw: pytest.fail("repeated completed case"))
    main([*args, "--resume"])
    assert path.read_bytes() == saved
    capsys.readouterr()
    main(["contraction", "--summarize", str(path)])
    assert json.loads(capsys.readouterr().out) == after["case_minus_four"]
    for flags in (["--steps", "16"], ["--max-atoms", "96"], ["--reference", "4/2"], ["--cases", "4", "4/2"]):
        with pytest.raises(SystemExit):
            main([*args, "--resume", *flags])
        assert "different settings" in capsys.readouterr().err
        assert path.read_bytes() == saved

    after["box"]["positions_A"][0][1] += .01
    path.write_text(json.dumps(after))
    with pytest.raises(SystemExit):
        main([*args, "--resume"])
    assert "edited" in capsys.readouterr().err
    assert json.loads(path.read_text()) == after


def test_contraction_resume_needs_equilibrium_output(tmp_path, capsys):
    from examples.pimd.dispersion_contraction import main

    out = str(tmp_path / "run.json")
    for flags in ([], ["--fixed-paths", "--output", out], ["--summarize", out, "--output", out]):
        with pytest.raises(SystemExit):
            main(["--resume", *flags])
        assert "--resume requires" in capsys.readouterr().err



@pytest.mark.parametrize("fault, match", [("walker", "walkers"), ("log", "log entries"),
                                          ("trajectory", "nonfinite"), ("energy", "nonfinite")])
def test_contraction_keeps_start_when_first_case_fails(tmp_path, monkeypatch, fault, match):
    import json
    import turbomace.pimd as driver

    example = _contraction_example(monkeypatch)
    path = tmp_path / "start.json"
    args = ["--resume", "--output", str(path), "--synthetic", "--molecules", "2",
            "--cases", "4", "--walkers", "1", "--steps", "5"]

    def fail(*a, **kw):
        runs = pimd(*a, **kw)
        if "structure_ids" in kw:
            if fault == "walker":
                return []
            if fault == "log":
                runs[0].log["step"][-1] = 0
            if fault == "trajectory":
                runs[0].trajectory[-1, 0, 0, 0] = np.nan
            if fault == "energy":
                runs[0].log["kinetic_cv"][-1] = np.nan
        return runs

    monkeypatch.setattr(driver, "pimd", fail)
    with pytest.raises(RuntimeError, match=match):
        example.main(args)
    first = json.loads(path.read_text())
    assert first["runs"] == {}
    monkeypatch.setattr(example, "water_box", lambda *a, **kw: pytest.fail("repeated equilibration"))
    monkeypatch.setattr(driver, "pimd", pimd)
    example.main(args)
    saved = json.loads(path.read_text())
    assert saved["box"] == first["box"] and list(saved["runs"]) == ["four"]
