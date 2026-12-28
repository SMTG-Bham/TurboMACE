"""Global searches against exact double wells, through the native drivers."""

import math

import numpy as np
import pytest
from ase import Atoms, units
from ase.constraints import FixAtoms, FixBondLength, FixCartesian
from support.stub_model import StubModel
from turbomace.hopping import BasinHopping


class Wells(StubModel):
    """Minima at x = -1 and +1 with energies 0 and 0.1 eV per atom."""

    r_max = .1

    def __init__(self):
        super().__init__()
        self.batches = []

    def checkpoint_fingerprint(self):
        return "analytic-wells-v1"

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1, **options):
        self.batches.append(n_systems)
        x = positions[:, 0]
        e = .2 * (1 - x**2)**2 + .025 * (2 + x * (3 - x**2)) + (positions[:, 1:]**2).sum(1)
        f = -2 * positions
        f[:, 0] = (.8 * x - .075) * (1 - x**2)
        return {"energy": positions.new_zeros(n_systems).index_add_(0, system.long(), e), "forces": f,
                "dE_dstrain": positions.new_zeros((n_systems, 3, 3))}


def point(x=1.):
    return Atoms("H", positions=[[x, 0., 0.]])


def flip(a, rng, d):
    return -2 * a.positions


def test_quench_best_current_cold_and_hot():
    model = Wells()
    a = point()
    a.set_momenta([[.1, .2, .3]])
    cold = BasinHopping(model, temperature=0, proposal=flip)
    r = cold.run(a, steps=2)
    assert r.accepted == 1 and [h.outcome for h in r.history] == ["accepted", "rejected"]
    assert r.energy == r.current_energy == r.atoms.get_potential_energy() == 0.
    assert r.current.positions[0, 0] == -1
    assert a.positions[0, 0] == 1 and a.has("momenta") and not r.atoms.has("momenta")
    hot = BasinHopping(model, temperature=1.e8, proposal=flip).run(a, steps=2)
    assert hot.accepted == 2 and hot.current_energy == pytest.approx(.1) and hot.energy == 0.
    assert hot.current.get_potential_energy() == hot.current_energy
    assert hot.current is not hot.atoms


def test_batched_streams_resume_retire_and_adapt():
    model = Wells()
    search = BasinHopping(model, displacement=1.35, temperature=750., seed=67, adapt_interval=2)
    ids = [12, 7, 35]
    starts = [point(-1.), point(), point(.85)]
    all_at_once = search.run(starts, steps=5, structure_ids=ids)
    assert 3 in model.batches

    def observe(snapshot):
        snapshot.atoms.positions[:] = 10
        if snapshot.structure_id == 12:
            return False

    partial = search.run(starts, steps=3, structure_ids=ids, callback=observe)
    assert [len(r.history) for r in partial] == [1, 3, 3]
    assert np.max(partial[0].atoms.positions) < 2.
    later = search.resume(partial[:1], steps=4) + search.resume(partial[1:], steps=2)
    serial = [search.run(a, steps=5, structure_ids=[i]) for a, i in zip(starts, ids)]
    for x, y, z in zip(all_at_once, later, serial):
        assert x.history == y.history == z.history
        assert x.displacement == y.displacement == z.displacement
        np.testing.assert_array_equal(x.atoms.positions, z.atoms.positions)
    assert len(partial[0].history) == 1
    assert any(r.displacement != 1.35 for r in all_at_once)


def test_metropolis_log_and_zero_attempts():
    temperature = 1320.
    search = BasinHopping(Wells(), proposal=flip, temperature=temperature, seed=87)
    ids = range(12)
    rs = search.run([point(-1.) for _ in ids], structure_ids=ids, steps=1)
    expected = [np.random.default_rng(np.random.SeedSequence(87, spawn_key=(i, 0))).random()
                < math.exp(-.1 / (units.kB * temperature)) for i in ids]
    assert any(expected) and not all(expected)
    assert [r.accepted for r in rs] == expected
    assert not search.run(point(), steps=0).history
    assert [len(r.history) for r in search.run([point(-1.), point()], steps=4, target_energy=0.)] == [0, 1]


def test_constraints_and_failed_quench_never_accepted():
    a = Atoms("HH", positions=[[-1., 2., 0.], [1., 0., 0.]])
    a.set_constraint([FixAtoms([0]), FixCartesian(1, mask=[False, True, True])])
    result = BasinHopping(Wells(), proposal=lambda a, r, d: np.full((2, 3), -2.)).run(a, steps=1)
    np.testing.assert_array_equal(result.atoms.positions, [[-1., 2., 0.], [-1., 0., 0.]])
    assert result.energy == 4 and result.accepted == 1
    search = BasinHopping(Wells(), proposal=lambda a, r, d: np.full_like(a.positions, .55))
    failed = search.run(point(), steps=2, relax_steps=1, fmax=1.e-7)
    assert all(h.outcome == "quench_failed" and h.energy is None for h in failed.history)
    assert failed.accepted == 0 and failed.current_energy == pytest.approx(.1)
    with pytest.raises(RuntimeError, match="initial quench"):
        search.run([point(.6)], steps=1, relax_steps=1, fmax=1.e-7)


def test_invalid_inputs():
    m = Wells()
    for option in ({"seed": -1}, {"displacement": 0}, {"adapt_interval": -1}, {"temperature": -1}):
        with pytest.raises(ValueError):
            BasinHopping(m, **option)
    b = BasinHopping(m)
    for entries, ids in (([], None), ([point(), point()], [1, 1]), ([point()], [-2])):
        with pytest.raises(ValueError):
            b.run(entries, structure_ids=ids)
    with pytest.raises(ValueError, match="FixCartesian"):
        b.run(Atoms("HH", constraint=FixBondLength(0, 1)))
    with pytest.raises(ValueError, match="free coordinate"):
        b.run(Atoms("H", constraint=FixAtoms([0])))
    with pytest.raises(ValueError, match="proposal"):
        BasinHopping(m, proposal=lambda a, r, d: np.zeros(3)).run(point(), steps=1)
    with pytest.raises(ValueError, match="same seed"):
        b.resume(BasinHopping(m, seed=123).run(point(), steps=0))


def escape(**options):
    from turbomace.hopping import MinimaHopping

    kw = {"temperature": 4300., "timestep": .6, "mdmin": 1, "max_md_steps": 128, "chunk_size": 16, "seed": 0}
    return MinimaHopping(Wells(), **(kw | options))


def test_escaped_geometry_is_the_actual_minimum_across_chunk_boundary():
    from types import SimpleNamespace

    from turbomace.hopping import _observe, _Trial

    def segment(positions, energies):
        return SimpleNamespace(failed=False, steps=len(positions), log={"energy": energies},
                               atoms=point(positions[-1]), trajectory=np.array(positions)[:, None, None] * [[[1., 0, 0]]])

    first = segment([1, 2, 3, 4], [0., 3., 1., 4., .75])
    second = segment([5, 6, 7], [.75, 2., 1., 1.])
    t = _Trial(point(0.))
    _observe(t, first, 2)
    assert t.dips == 1 and t.turn_step is None
    _observe(t, second, 2)
    assert t.turn_step == 4 and t.md_steps == 7
    assert t.atoms.positions[0, 0] == 4.
    t = _Trial(point(0.))
    _observe(t, first, 1)
    assert t.turn_step == 2 and t.atoms.positions[0, 0] == 2.
    t = _Trial(point(0.))
    _observe(t, segment([1, 2, 3, 4], [0., 3., 1., 1., 3.]), 1)
    assert t.turn_step is None  # no strict minimum in a plateau
    _observe(t, SimpleNamespace(failed=True, steps=3), 1)
    assert t.failure == "md_failed" and t.atoms is None


def test_minima_hopping_batched_vs_serial_resumed_and_chunk_boundaries():
    starts, ids = [point(-1.), point(-1.)], [3, 7]
    opts = {"fmax": 1.e-5, "structure_ids": ids}
    driver = escape()
    r, s = driver.run(starts, steps=2, **opts)
    assert [h.outcome for h in r.history] == ["same", "accepted"]
    assert r.minima_count == 2 and r.current_energy == pytest.approx(.1)
    assert r.energy == 0 and r.window == pytest.approx(.5 / 1.02)
    assert r.temperature == pytest.approx(4300.)
    assert s.minima_count == 1 and s.temperature == pytest.approx(4300. * 1.1**2)
    short = driver.run(starts[0], steps=1, fmax=1.e-5, structure_ids=[3])
    resumed = driver.resume(short, steps=1, fmax=1.e-5)
    assert r.history == resumed.history
    assert short.minima_count == 1 and resumed.minima_count == 2
    for chunk in (31, 128):
        # For walker 3 the second escape turns exactly at step 31.
        run = escape(chunk_size=chunk).run(starts[0], steps=2, fmax=1.e-5, structure_ids=[3])
        assert [h.turn_step for h in run.history] == [38, 31]
        assert [h.outcome for h in run.history] == ["same", "accepted"]
        np.testing.assert_allclose(run.current.positions, r.current.positions, atol=2.e-12)
        assert not run.current.has("momenta")


def test_unresolved_escapes_and_window_rejection():
    low = escape(window=.01).run(point(-1.), steps=2, fmax=1.e-5, structure_ids=[3])
    assert [h.outcome for h in low.history] == ["same", "rejected"]
    assert low.minima_count == 1 and low.current_energy == 0
    assert low.window == pytest.approx(.0102) and low.temperature == pytest.approx(4300.)
    limit = escape(max_md_steps=2, max_temperature=4550.).run(point(), steps=1)
    assert limit.history[0].outcome == "md_limit" and limit.history[0].relax_steps == 0
    assert limit.history[0].energy is None and limit.history[0].turn_step is None
    assert limit.temperature == 4550. and limit.accepted == 0
    with pytest.raises(ValueError, match="same type"):
        BasinHopping(Wells()).resume(limit)


def test_minima_identity_respects_species_and_periodic_images():
    from types import SimpleNamespace

    from turbomace.hopping import _signature

    a = Atoms("AlCuCu", positions=[[0., 2., .5], [1., 2., 1.], [2., 2., .5]], cell=[6, 6, 6], pbc=True)
    key = _signature(a, a.positions)
    b = a[[0, 2, 1]]
    b.positions[2] += b.cell[0]
    b.positions += [0., 0., 2.]
    np.testing.assert_allclose(key, _signature(b, b.positions))
    c = a[[1, 0, 2]]
    assert not np.allclose(key, _signature(a, c.positions))
    driver = escape()
    state = driver._start(SimpleNamespace(atoms=a, steps=0, energy=0.), 0)
    trial = SimpleNamespace(atoms=a.copy(), energy=0.)
    trial.atoms.positions[:] = c.positions
    assert driver._decide(state, None, trial) == (True, "accepted")
    assert driver._decide(state, None, SimpleNamespace(atoms=b, energy=0.)) == (False, "revisit")


def test_minima_validation():
    for options in ({"mdmin": 0}, {"mdmin": 3, "max_md_steps": 5}, {"temperature": 0.},
                    {"window_factor": .9}, {"chunk_size": 0}, {"distance_tolerance": -.2}):
        with pytest.raises(ValueError):
            escape(**options)


def test_coincident_trial_retires_only_that_proposal():
    def clash(a, rng, d):
        return np.zeros_like(a.positions) if len(a) == 1 else -a.positions

    pair = Atoms("HH", positions=[[-1., 0., 0.], [1., 0., 0.]])
    r, s = BasinHopping(Wells(), proposal=clash).run([pair, point()], steps=1)
    assert r.history[0].outcome == "quench_failed" and r.accepted == 0
    assert s.history[0].accepted
    np.testing.assert_array_equal(r.current.positions, pair.positions)


def test_cpu_stream_matches_trajectory_at_strict_turns(tmp_path):
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.hopping import MinimaHopping

    model = load(export_model(make_model()), radial="exact")
    a, b, c = sample_structures()
    a.set_constraint([FixAtoms([0, 2]), FixCartesian(3, mask=[True, False, True])])
    b.set_constraint(FixCartesian(0, mask=[False, True, True]))
    opts = {"temperature": 500., "mdmin": 1, "timestep": .65, "max_md_steps": 48, "max_atoms": 19}
    # A loose quench threshold leaves the turning geometry intact.
    ref = MinimaHopping(model, escape_backend="md", chunk_size=11, **opts).run([a, b, c], steps=1, fmax=1.e6)
    assert any(x.history[0].turn_step is not None for x in ref)
    for skin in (0., .35):
        search = MinimaHopping(model, skin=skin, **opts)
        assert search.escape_backend == "stream"
        results = search.run([a, b, c], steps=1, fmax=1.e6)
        path = tmp_path / "stream.json.gz"
        search.save_checkpoint(path, results)
        original = search.resume(results, steps=1, fmax=1.e6)
        loaded = search.resume(search.load_checkpoint(path), steps=1, fmax=1.e6)
        assert [w.history for w in loaded] == [w.history for w in original]
        for x, y in zip(original, loaded, strict=True):
            np.testing.assert_array_equal(x.current.positions, y.current.positions)
        for r, baseline in zip(results, ref):
            x, y = r.history[0], baseline.history[0]
            assert x.outcome == y.outcome and x.turn_step == y.turn_step
            if x.turn_step is not None:
                assert x.md_steps == x.turn_step + 1 <= y.md_steps
                assert x.energy == pytest.approx(y.energy, abs=1.e-10)
            np.testing.assert_allclose(r.current.positions, baseline.current.positions, atol=2.e-10)
        assert results[1].current.positions[0, 1] == b.positions[0, 1]
    with pytest.raises(ValueError, match="escape_backend"):
        escape(escape_backend="stream")


def test_proposal_metadata_is_private_and_seed_preserves_all_bits():
    a = point()
    a.info["embedded"] = {"values": np.array([.3, .4])}
    draws = []

    def mutate(trial, rng, distance):
        trial.info["embedded"]["values"][0] = 99.
        draws.append(rng.random())
        return np.zeros_like(trial.positions)

    for seed in (2**100, 2**100 + 1, np.uint64(2**64 - 1)):
        result = BasinHopping(Wells(), seed=seed, proposal=mutate).run(a, steps=1)
        assert result.seed == int(seed)
        expected = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(0, 0)))
        assert draws[-1] == expected.random()
        assert a.info["embedded"]["values"][0] == .3
        assert result.current.info["embedded"]["values"][0] == .3
        assert result.atoms.info["embedded"]["values"][0] == .3
    assert len(set(draws)) == 3
    for bad in (True, np.bool_(False), 3.5, -7):
        with pytest.raises(ValueError, match="seed"):
            BasinHopping(Wells(), seed=bad)


@pytest.mark.parametrize("method", ["basin", "minima"])
def test_disk_resume_reuses_physical_state_and_accepted_history(tmp_path, method):
    path = tmp_path / "search.json.gz"
    driver = escape() if method == "minima" else BasinHopping(Wells(), adapt_interval=2, seed=2**100 + 1)
    a = point(-1.)
    a.info["values"] = {"array": np.array([.25, .75])}
    b = point(-1.)
    b.set_constraint(FixCartesian(0, mask=(False, True, True)))
    results = driver.run([a, b], steps=2, fmax=1.e-5, structure_ids=[3, 7])
    before = list(driver.model.batches)
    driver.save_checkpoint(path, results)
    other = escape() if method == "minima" else BasinHopping(Wells(), adapt_interval=2, seed=2**100 + 1)
    loaded = other.load_checkpoint(path)
    assert driver.model.batches == before and other.model.batches == []
    np.testing.assert_array_equal(loaded[0].current.info["values"]["array"], [.25, .75])
    assert isinstance(loaded[1].current.constraints[0], FixCartesian)
    for original, copy in zip(results, loaded, strict=True):
        assert original.history == copy.history and original.minima_count == copy.minima_count
        assert original.current == copy.current and original.atoms == copy.atoms
        np.testing.assert_array_equal(original.current.get_forces(), copy.current.get_forces())
    for x, y in zip(driver.resume(results, steps=1, fmax=1.e-5),
                    other.resume(loaded, steps=1, fmax=1.e-5), strict=True):
        assert x.history == y.history and x.current == y.current and x.minima_count == y.minima_count
    driver.save_checkpoint(path, results[0])
    assert other.load_checkpoint(path).history == results[0].history
    with pytest.raises(ValueError, match="same model"):
        BasinHopping(Wells(), seed=11).load_checkpoint(path)
    other.model.checkpoint_fingerprint = lambda: "different"
    with pytest.raises(ValueError, match="same model"):
        other.load_checkpoint(path)
    path.write_bytes(path.read_bytes()[:-3])
    with pytest.raises(ValueError, match="truncated"):
        driver.load_checkpoint(path)


def test_checkpoint_keeps_previous_file_on_unsupported_proposal(tmp_path):
    path = tmp_path / "walker.json.gz"
    driver = BasinHopping(Wells())
    result = driver.run(point(), steps=0)
    driver.save_checkpoint(path, result)
    first = path.read_bytes()
    driver = BasinHopping(Wells(), proposal=flip)
    with pytest.raises(ValueError, match="checkpoint_fingerprint"):
        driver.save_checkpoint(path, driver.run(point(), steps=1))
    assert path.read_bytes() == first


@pytest.mark.parametrize("n, cell, pbc", [
    (1, [4, 5, 6], False),
    (320, [4, 5, 6], False),
    (526, [[0, -4, 0], [6, 0, 0], [0, 0, 7]], True),
    (522, [[4, 0, 0], [0, 5, 0], [5, 2, 3]], [True, True, False]),
    (149, [[4, 0, 0], [1.4, 5, 0], [.5, 2, 6]], True),
    (149, [[4, 0, 0], [.4, 5, 0], [0, 0, 0]], [True, True, False]),
])
def test_fingerprint_matches_species_sorted_minimum_images(n, cell, pbc):
    from ase.geometry import find_mic
    from turbomace.hopping import _signature

    rng = np.random.default_rng(16)
    atoms = Atoms(numbers=np.resize([29, 13], n), positions=rng.normal(size=(n, 3)) * 5,
                  cell=cell, pbc=pbc)
    # Compare against a single all-pairs calculation, including pairs
    # across tile boundaries and several images away from the home cell.
    i, j = np.triu_indices(n, 1)
    d = atoms.positions[i] - atoms.positions[j]
    basis = atoms.cell.uncomplete(atoms.pbc)
    dist = find_mic(d, basis, atoms.pbc)[1] if atoms.pbc.any() else np.linalg.norm(d, axis=1)
    a, b = atoms.numbers[i], atoms.numbers[j]
    order = np.lexsort((dist, np.maximum(a, b), np.minimum(a, b)))
    np.testing.assert_allclose(_signature(atoms, atoms.positions), dist[order], rtol=0, atol=3.e-14)


def test_minima_distances_ignore_vacuum_vector_and_match_brute_force():
    from turbomace.hopping import _signature

    atoms = Atoms("Cu3", positions=[[0, 0, 0], [.1, .2, 10.3], [6, 7, 14.3]],
                  cell=[[4, 0, 0], [1.5, 5, 0], [5, 2, 3]], pbc=[True, True, False])
    shifts = np.array([(i, j) for i in range(-4, 5) for j in range(-4, 5)]) @ atoms.cell.array[:2]
    d = np.diff(atoms.positions[np.array([[0, 1], [0, 2], [1, 2]])], axis=1)
    expected = np.sort(np.linalg.norm(d + shifts, axis=2).min(axis=1))
    for vector in ([5, 2, 3], [0, 0, 28], [0, 0, 0]):
        atoms.cell[2] = vector
        np.testing.assert_allclose(_signature(atoms, atoms.positions), expected, atol=1.e-14, rtol=0)
