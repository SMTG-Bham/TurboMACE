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
