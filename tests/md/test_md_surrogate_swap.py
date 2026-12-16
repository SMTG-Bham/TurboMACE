"""Block surrogate swaps with a corrected model energy (#794): exact kernel, sampling, the shell surrogate."""

import itertools

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms
from turbomace.md import ShellSurrogate, SurrogateSwapMonteCarlo
from turbomace.md.surrogate_swap import (
    _cheap_acceptance,
    _correction_acceptance,
    _proposals,
)
from turbomace.units import kB


class Toy:
    """A deterministic occupation energy at fixed sites: a site term and an unlike-pair term over distance."""

    calls = 0

    def compute(self, structures, **kwargs):
        type(self).calls += 1
        out = []
        for at in structures:
            z, x = at.numbers, at.positions
            site = np.sum(np.sin(0.01 * z * (1.3 * x[:, 0] + 0.7 * x[:, 1] - 0.4 * x[:, 2])))
            r = np.linalg.norm(x[:, None] - x[None], axis=-1) + np.eye(len(x))
            unlike = (z[:, None] != z[None]) * (1 - np.eye(len(x)))
            out.append(site + 0.4 * np.sum(np.triu(unlike / r, 1)))
        return {"energy": np.array(out)}


def cluster(numbers, seed=0):
    rng = np.random.default_rng(seed)
    return Atoms(numbers=numbers, positions=rng.uniform(0, 3.0, (len(numbers), 3)))


def states_of(numbers):
    return sorted(set(itertools.permutations(numbers)))


def poor_surrogate(energy, states, seed):
    """Anti-correlated with the energy plus noise of its size: a deliberately bad H."""
    noise = dict(zip(states, np.random.default_rng(seed).normal(0, np.std(list(energy.values())), len(states))))
    return lambda y: -0.7 * energy[tuple(y)] + noise[tuple(y)]


def block_kernel(states, energy, H, beta, steps, correct=True):
    index = {s: k for k, s in enumerate(states)}
    K = np.zeros((len(states), len(states)))
    for x in states:
        for i, j, p in _proposals(np.array(x)):
            y = list(x)
            y[i], y[j] = y[j], y[i]
            y = tuple(y)
            a = _cheap_acceptance(H(y) - H(x), beta)
            K[index[x], index[y]] += p * a
            K[index[x], index[x]] += p * (1 - a)
    Kk = np.linalg.matrix_power(K, steps)
    P = np.zeros_like(K)
    for x in states:
        for y in states:
            if x != y:
                surrogate = H(y) - H(x) if correct else 0.0
                P[index[x], index[y]] = Kk[index[x], index[y]] * _correction_acceptance(energy[y] - energy[x],
                                                                                        surrogate, beta)
        P[index[x], index[x]] = 1 - P[index[x]].sum()
    return P


def boltzmann(states, energy, beta):
    e = np.array([energy[s] for s in states])
    w = np.exp(-beta * (e - e.min()))
    return w / w.sum()


@pytest.mark.parametrize("numbers,steps", [((29, 29, 29, 28, 28, 28), 1), ((29, 29, 29, 28, 28, 28), 4),
                                           ((29, 29, 28, 28, 79, 79), 4)])
def test_block_kernel_is_reversible_for_the_model_energy_with_a_poor_surrogate(numbers, steps):
    """The exact transition matrix of a block (k surrogate steps, then the correction) on every occupation of a
    six-site cluster satisfies detailed balance and leaves exp(-beta E) stationary to 1e-12, with a surrogate that
    is anti-correlated with E. Without the surrogate term in the correction it is not stationary."""
    at = cluster(numbers)
    states = states_of(numbers)
    energy = {}
    for s in states:
        trial = at.copy()
        trial.numbers = s
        energy[s] = float(Toy().compute([trial])["energy"][0])
    beta = 1 / (kB * 3000)
    H = poor_surrogate(energy, states, 1)
    pi = boltzmann(states, energy, beta)
    P = block_kernel(states, energy, H, beta, steps)
    assert np.all(P >= -1e-15) and np.allclose(P.sum(1), 1, atol=1e-14)
    flow = pi[:, None] * P
    assert np.abs(flow - flow.T).max() < 1e-12
    assert np.abs(pi @ P - pi).max() < 1e-12
    assert 0.005 < 1 - np.diag(P) @ pi < 0.95  # it moves, and not always
    wrong = block_kernel(states, energy, H, beta, steps, correct=False)
    assert np.abs(pi @ wrong - pi).max() > 1e-3


def lattice():
    """Eight sites of a periodic fcc cell (two conventional cells), half Cu and half Ni: 70 occupations."""
    at = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
    at.numbers = [29, 28] * 4
    at.rattle(0.02, seed=4)
    return at


def shell_surrogate(at, seed):
    s = ShellSurrogate(at, shells=2)
    J = np.random.default_rng(seed).normal(0, 0.05, s.J.shape)
    s.J = J + J.transpose(0, 2, 1)
    return s


@pytest.mark.parametrize("case,steps", [("cluster", 1), ("cluster", 4), ("lattice", 4)])
def test_long_run_samples_the_model_boltzmann_distribution(case, steps):
    """A seeded run of the implemented sampler visits each occupation with its Boltzmann frequency (batch means over
    25 batches, every |z| < 5): six cluster sites with the poor callable surrogate, and eight periodic fcc sites
    (second-shell self-images) with a random shell surrogate through its incremental swap changes."""
    if case == "cluster":
        numbers = (29, 29, 29, 28, 28, 28)
        at = cluster(numbers)
    else:
        at = lattice()
        numbers = tuple(at.numbers)
    states = states_of(numbers)
    energy = {}
    for s in states:
        trial = at.copy()
        trial.numbers = s
        energy[s] = float(Toy().compute([trial])["energy"][0])
    surrogate = poor_surrogate(energy, states, 1) if case == "cluster" else shell_surrogate(at, 2)
    temperature = 3000
    pi = boltzmann(states, energy, 1 / (kB * temperature))
    index = {s: k for k, s in enumerate(states)}
    blocks = 25000
    out = SurrogateSwapMonteCarlo(Toy(), seed=7).run(at, temperature=temperature, blocks=blocks, steps=steps,
                                                     surrogate=surrogate, observe=lambda y: index[tuple(y)])
    visits = np.array(out.observations).reshape(25, -1)
    freq = np.stack([np.bincount(b, minlength=len(states)) / b.size for b in visits])
    z = (freq.mean(0) - pi) / (freq.std(0, ddof=1) / np.sqrt(len(freq)) + 1e-12)
    assert np.abs(z).max() < 5, np.abs(z).max()
    assert out.model_calls == 1 + blocks - out.returns and 0 < out.accepted < blocks - out.returns
    np.testing.assert_allclose(out.energies, [energy[states[k]] for k in np.ravel(visits)], rtol=0, atol=1e-12)
    assert out.energy == pytest.approx(energy[tuple(out.atoms.numbers)], abs=1e-12)


def alloy(repeat=2, seed=3):
    at = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(repeat)
    numbers = at.numbers.copy()
    numbers[np.random.default_rng(seed).permutation(len(at))[: len(at) // 2]] = 28
    at.numbers = numbers
    at.rattle(0.02, seed=seed)
    return at


@pytest.mark.parametrize("repeat", [1, 2])
def test_shell_surrogate_deltas_and_fit(repeat):
    """The swap change of the shell surrogate equals its energy difference, including the one-cell fcc box whose
    second shell is the sites' own images; a fit on pair-model energies recovers the model."""
    at = alloy(repeat)
    s = ShellSurrogate(at, shells=2)
    assert len(s.radii) == 2 and abs(s.radii[0] - 3.6 / np.sqrt(2)) < 0.1 and abs(s.radii[1] - 3.6) < 0.1
    rng = np.random.default_rng(0)
    s.J = rng.normal(size=s.J.shape)
    s.J = s.J + s.J.transpose(0, 2, 1)
    x = at.numbers.copy()
    for _ in range(20):
        i, j = map(int, rng.choice(len(x), 2, replace=False))
        y = x.copy()
        y[i], y[j] = x[j], x[i]
        assert s.delta(x, i, j) == pytest.approx(s.energy(y) - s.energy(x), abs=1e-10)
        x = y
    occupations = [rng.permutation(at.numbers) for _ in range(30)]
    target = [s.energy(o) for o in occupations]
    fresh = ShellSurrogate(at, shells=2)
    assert fresh.fit(occupations, target) < 1e-9
    test = [rng.permutation(at.numbers) for _ in range(5)]
    np.testing.assert_allclose([fresh.energy(o) for o in test], [s.energy(o) for o in test], atol=1e-9)


def test_fit_and_run_with_a_model():
    """fit() spends a discarded pilot on model energies; run() with the fitted surrogate keeps counts consistent and
    returns the model energy of its final occupation."""
    from support.model_cases import variant_export
    from turbomace import load

    model = load(variant_export("residual"))
    at = bulk("C", "diamond", a=3.57, cubic=True).repeat((1, 1, 2))
    at.numbers = np.where(np.arange(len(at)) % 2, 6, 8)
    at.rattle(0.03, seed=1)
    mc = SurrogateSwapMonteCarlo(model, seed=2)
    fitted = mc.fit(at, samples=24)
    assert fitted.samples == 24 and np.isfinite(fitted.rmse) and fitted.seconds > 0
    out = mc.run(at, temperature=2000, blocks=40, steps=3, surrogate=fitted)
    assert out.model_calls == 1 + 40 - out.returns and len(out.energies) == 40
    ref = model.compute(out.atoms, forces=False, stress=False)["energy"]
    assert out.energy == pytest.approx(float(np.ravel(ref)[0]), abs=1e-9)
    assert sorted(out.atoms.numbers) == sorted(at.numbers)
    np.testing.assert_array_equal(out.atoms.positions, at.positions)


def test_rejects_what_it_cannot_sample():
    at = cluster((29, 28, 29, 28))
    mc = SurrogateSwapMonteCarlo(Toy())
    H = lambda y: 0.0
    with pytest.raises(ValueError, match="positive temperature"):
        mc.run(at, temperature=0, blocks=1, surrogate=H)
    with pytest.raises(ValueError, match="surrogate is required"):
        mc.run(at, temperature=300, blocks=1, surrogate=None)
    with pytest.raises(ValueError, match="steps positive"):
        mc.run(at, temperature=300, blocks=1, steps=0, surrogate=H)
    with pytest.raises(ValueError, match="two elements"):
        mc.run(cluster((29, 29)), temperature=300, blocks=1, surrogate=H)
    heavy = at.copy()
    heavy.set_masses([1, 2, 3, 4])
    with pytest.raises(ValueError, match="per-atom data"):
        mc.run(heavy, temperature=300, blocks=1, surrogate=H)
    fixed = at.copy()
    fixed.set_constraint(FixAtoms([0]))
    with pytest.raises(NotImplementedError, match="unconstrained"):
        mc.run(fixed, temperature=300, blocks=1, surrogate=H)
    with pytest.raises(TypeError, match="one ase.Atoms"):
        mc.run([at], temperature=300, blocks=1, surrogate=H)
