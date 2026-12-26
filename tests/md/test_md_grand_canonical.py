"""Rigid adsorption, ideal gas and Lennard-Jones checks (#1102)."""

import math

import numpy as np
import pytest
from ase import Atoms
from turbomace.md import GrandCanonicalMonteCarlo
from turbomace.units import GPa, kB


class Gas:
    """An offset per atom and a constant host energy. Offsets must cancel in every move."""

    def __init__(self):
        self.batches = []

    def energy(self, at):
        return -3.5 * len(at) - 2. * (at.numbers == 6).sum()

    def compute(self, structures, *, forces, stress, max_atoms):
        assert not forces and not stress and all(len(a) for a in structures)
        self.batches.append(len(structures))
        return {"energy": [self.energy(a) for a in structures]}


def box(empty=False):
    return Atoms("" if empty else "C", cell=[[7., 0., 0.], [1.1, 6., 0.], [0., 1., 5.]], pbc=True)


def bar(host, mean, temperature=300.):
    return mean * kB * temperature / (1.e-4 * GPa * host.get_volume())


def _batch_stats(values):
    batches = values.reshape(24, -1, values.shape[-1]).mean(axis=1)
    return batches.mean(axis=0), batches.std(axis=0, ddof=1) / math.sqrt(len(batches))


def test_ideal_gas_poisson_with_bad_surrogate_and_gas_reference():
    """Three chains of 4,800 blocks. Eight grouped probabilities and two moments
    must agree with a Poisson law to five standard errors over 24 batches.
    """
    host, guest = box(), Atoms("H2", positions=[[0., 0., 0.], [0., .74, 0.]])
    target = 2.3
    model = Gas()
    trace = []
    for seed in range(3):
        model.batches.clear()
        mc = GrandCanonicalMonteCarlo(model, guest, seed=seed)
        result = mc.run(host, temperature=300., pressure=bar(host, target), blocks=5000,
                        surrogate=lambda x: .013 * len(x), steps=5)
        n = result.counts[:, 0]
        trace.extend(n[200:])
        assert result.gas_energy == -7.
        np.testing.assert_allclose(result.energies[:, 0], -5.5 - 7 * n, atol=1.e-12)
        assert result.model_calls == len(model.batches) == 1 + result.proposed[0]
        assert result.evaluations == sum(model.batches) == 2 + result.proposed[0]
        assert 0 < result.accepted[0] < result.proposed[0] < len(n)
        assert result.structures[0].get_potential_energy() == result.energies[-1, 0]
        assert len(result.structures[0]) == len(host) + len(guest) * n[-1]
    n = np.array(trace)
    values = np.column_stack([n, (n - target)**2, np.eye(8)[np.minimum(n, 7)]])
    mean, error = _batch_stats(values)
    p = [math.exp(-target) * target**i / math.factorial(i) for i in range(7)]
    expected = np.array([target, target, *p, 1 - sum(p)])
    assert (np.abs(mean - expected) < 5 * error).all(), (mean - expected) / error
    assert len(host) == 1 and len(guest) == 2


def test_rigid_moves_wrap_centres_and_sample_isotropic_orientations():
    from turbomace.md.grand_canonical import _Box

    host = box()
    guest = Atoms("H2O", positions=[[.7, .65, 0.], [-.7, .65, 0.], [0., 0., 0.]])
    moves = _Box(host, guest)
    rng = np.random.default_rng(734)
    xyz = moves.insert(moves.empty, rng)
    directions = []
    for _ in range(4000):
        update, ratio = moves.trial(xyz, 0., 13., rng)
        if len(update) == 1:
            assert ratio == 0.
            xyz = update
            directions.append((xyz[0, 0] - xyz[0, 1]) / 1.4)
            fractional = xyz[0].mean(axis=0) @ moves.inverse
            assert ((fractional >= 0) & (fractional < 1)).all()
            np.testing.assert_allclose(np.linalg.norm(xyz[0, :2] - xyz[0, 2], axis=1),
                                       np.hypot(.7, .65), rtol=0, atol=1.e-12)
    u = np.array(directions)
    np.testing.assert_allclose(u.mean(axis=0), 0., atol=.08)
    np.testing.assert_allclose(u.T @ u / len(u), np.eye(3) / 3, atol=.05)


def lj(positions):
    if len(positions) < 2:
        return 0.
    d = positions[:, None, :] - positions[None, :, :]
    d -= 9 * np.rint(d / 9)
    r2 = np.sum(d*d, axis=-1)
    x = (4. / np.maximum(r2[np.triu((r2 < 4.5**2), k=1)], 1.e-8))**3
    return float(.056 * (x * (x - 1)).sum())


class LennardJones(Gas):
    def energy(self, at):
        return lj(at.positions) - 2. * len(at)


def test_lennard_jones_cheap_blocks_match_direct_sampling():
    """Three independent 4,800-block chains per method. Check mean number, second moment
    and interaction energy within five combined standard errors from 24 batches.
    """
    host, guest = Atoms(cell=[9.]*3, pbc=True), Atoms("Ar")
    stats = []
    for steps, cheap in ((1, None), (4, lambda x: .6 * lj(x[:, 0]))):
        traces = []
        for i in range(3):
            model = LennardJones()
            driver = GrandCanonicalMonteCarlo(model, guest, seed=9 * steps + i, gas_energy=-2.)
            r = driver.run(host, temperature=300., pressure=bar(host, 3.5), blocks=5200,
                           steps=steps, surrogate=cheap)
            n = r.counts[:, 0]
            traces.append(np.column_stack((n, n*n, r.energies[:, 0] + 2*n))[400:])
            assert r.evaluations <= r.proposed[0]
            assert r.energies[-1, 0] == pytest.approx(model.energy(r.structures[0]), abs=1.e-13)
        stats.append(_batch_stats(np.concatenate(traces)))
    (direct, de), (cheap, ce) = stats
    assert 1 < direct[0] < 6
    assert (np.abs(direct - cheap) < 5 * np.hypot(de, ce)).all(), (direct, cheap, de, ce)


def test_rejects_invalid_gas_or_settings():
    with pytest.raises(ValueError, match="guest"):
        GrandCanonicalMonteCarlo(Gas(), Atoms())
    driver = GrandCanonicalMonteCarlo(Gas(), Atoms("Ar"))
    opts = dict(temperature=300., pressure=2., blocks=3)
    with pytest.raises(ValueError, match="periodic"):
        driver.run(Atoms("C"), **opts)
    with pytest.raises(ValueError, match="volume"):
        driver.run(Atoms("C", pbc=True), **opts)
    with pytest.raises(ValueError, match="steps"):
        driver.run(box(), steps=2, **opts)
    with pytest.raises(TypeError, match="callable"):
        driver.run(box(), surrogate=2., **opts)
    with pytest.raises(ValueError, match="finite"):
        driver.run(box(), surrogate=lambda x: np.nan, **opts)
    for key, value in [("temperature", 0), ("pressure", -1), ("shift", np.nan), ("blocks", True)]:
        with pytest.raises(ValueError, match=key):
            driver.run(box(), **{**opts, key: value})


def test_pressure_replicas_exchange_and_keep_their_ideal_gas_laws():
    """Three 4,800-observation chains at three fugacities. Means and variances
    must match the independent Poisson targets within five batch errors.
    """
    target = np.array([.6, 1.8, 4.])
    host = box()
    values = []
    for seed in range(3):
        model = Gas()
        driver = GrandCanonicalMonteCarlo(model, Atoms("H"), seed=seed)
        r = driver.run(host, temperature=300., pressure=bar(host, target), blocks=5000,
                       exchange_interval=2, surrogate=lambda x: -.009 * len(x), steps=3)
        assert r.model_calls == len(model.batches) <= 5001
        assert max(model.batches) == 3
        np.testing.assert_array_equal(r.exchange_attempts, [1250, 1250])
        assert (r.exchange_accepted > 0).all() and (r.exchange_accepted < r.exchange_attempts).all()
        np.testing.assert_array_equal(r.energies, -3.5 * r.counts - 5.5)
        np.testing.assert_array_equal([len(s) for s in r.structures], 1 + r.counts[-1])
        n = r.counts[200:]
        values.append(np.column_stack((n, (n - target)**2)))
    mean, error = _batch_stats(np.concatenate(values))
    assert (np.abs(mean - np.tile(target, 2)) < 5 * error).all(), (mean, error)


def test_exchange_schedule_and_validation():
    driver = GrandCanonicalMonteCarlo(Gas(), Atoms("H"))
    opts = dict(temperature=300., blocks=15, exchange_interval=3)
    r = driver.run(box(), pressure=[1., 1.], **opts)
    assert r.exchange_attempts[0] == r.exchange_accepted[0] == 5
    r = driver.run(box(), pressure=[.1, 1., 10.], **{**opts, "exchange_interval": None})
    assert not r.exchange_attempts.any()
    for pressure in (1., [], [[2.]], [1., np.inf], [1., -1.]):
        with pytest.raises(ValueError, match="pressure"):
            driver.run(box(), pressure=pressure, **opts)
    with pytest.raises(ValueError, match="exchange_interval"):
        driver.run(box(), pressure=[1., 2.], **{**opts, "exchange_interval": 0})


class PairModel(Gas):
    """Triclinic crystal with linearly decaying pair energies, enumerating images explicitly."""

    shifts = np.indices((5, 5, 5)).reshape(3, -1).T - 2

    def energy(self, at):
        e = super().energy(at)
        if not at.pbc.all() or len(at) == 1:
            return e
        i, j = np.triu_indices(len(at), 1)
        mask = (i == 0) | ((i - 1) // 3 != (j - 1) // 3)
        i, j = i[mask], j[mask]
        diff = at.positions[i] - at.positions[j]
        d = np.linalg.norm(diff[:, None] + self.shifts @ at.cell.array, axis=2)
        species = at.numbers[i] + at.numbers[j]
        amplitude = np.where(i == 0, -.002, .006) * species
        return e + (np.maximum(1 - d / 4.2, 0.) * amplitude[:, None]).sum()


def test_frozen_pair_fit_resolves_host_contacts_and_guest_pairs_through_periodic_faces():
    from turbomace.md.grand_canonical import _Box

    host = box()
    guest = Atoms("H2O", positions=[[.7, .65, 0.], [-.7, .65, 0.], [0., 0., 0.]])
    model = PairModel()
    mc = GrandCanonicalMonteCarlo(model, guest, seed=43)
    fit = mc.fit(host, samples=301, cutoff=4.2, knots=3, max_guests=3, ridge=1.e-12, batch=10)
    assert fit.samples == 301 and fit.rmse < 1.e-9
    assert model.batches == [2] + [10] * 30 + [1]
    pilot_calls = len(model.batches)
    moves = _Box(host, guest)
    rng = np.random.default_rng(91)
    xyz = moves.empty
    assert fit(xyz) == 0.
    for n in range(1, 6):
        xyz = moves.insert(xyz, rng)
        expected = model.energy(moves.structure(xyz)) - model.energy(host) - n * model.energy(guest)
        assert fit(xyz) == pytest.approx(expected, abs=1.e-9)
        translated = xyz.copy()
        translated[0] += host.cell[2] - host.cell[1]
        assert fit(translated) == pytest.approx(expected, abs=1.e-9)
    assert len(model.batches) == pilot_calls
    before = fit(xyz)
    r = mc.run(host, blocks=60, steps=6, pressure=bar(host, 1.5), temperature=300., surrogate=fit)
    assert r.proposed[0] > 0 and r.proposed[0] == r.accepted[0]
    assert fit(xyz) == before
    wrong = host.copy()
    wrong.positions[0, 0] += .1
    with pytest.raises(ValueError, match="same host"):
        mc.run(wrong, blocks=5, pressure=1., temperature=300., surrogate=fit)


def test_frozen_pair_fit_and_trajectory_reproduce_for_empty_host():
    host = box(empty=True)
    driver = GrandCanonicalMonteCarlo(Gas(), Atoms("He"), seed=7)
    fit = driver.fit(host, samples=12)
    assert fit.rmse == 0.
    opts = dict(temperature=300., pressure=bar(host, 1.5), blocks=100, steps=3)
    a = driver.run(host, **opts, surrogate=fit)
    b = driver.run(host, **opts, surrogate=lambda xyz: 0.)
    np.testing.assert_array_equal(a.counts, b.counts)
    np.testing.assert_array_equal(a.structures[0].positions, b.structures[0].positions)
    with pytest.raises(ValueError, match="ridge"):
        driver.fit(host, ridge=0.)
