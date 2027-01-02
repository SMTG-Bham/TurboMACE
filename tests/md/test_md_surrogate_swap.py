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


def block_kernel(states, energy, H, beta, steps, correct=True, sites=None):
    index = {s: k for k, s in enumerate(states)}
    K = np.zeros((len(states), len(states)))
    for x in states:
        if sites is None:
            pairs = _proposals(np.array(x))
        else:
            pairs = ((i, j, 1 / len(sites)**2) for i in sites for j in sites)
        for i, j, p in pairs:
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


@pytest.mark.parametrize("shells", [1, 8])
def test_shell_swap_keeps_edge_order_with_unequal_rows_and_periodic_images(shells):
    at = Atoms("CuNiAlCuNi", positions=[[0., 0., 0.], [.8, 0., 0.], [1.6, 0., 0.], [0., 1.7, 0.],
                                       [0., 8., 0.]], cell=[2., 12., 14.], pbc=[True, False, False])
    shell = ShellSurrogate(at, shells=shells, cutoff=2.1, gap=.05)
    assert np.ptp(np.diff(shell.ptr)) > 0
    assert np.any(shell.src == shell.dst) == (shells == 8)
    rng = np.random.default_rng(107)
    w = rng.normal(size=shell.J.shape)
    shell.J[:] = w + w.transpose(0, 2, 1)
    old = shell.lut[at.numbers]
    for i, j in itertools.permutations(range(len(at)), 2):
        new = old.copy()
        new[i], new[j] = new[j], new[i]
        terms = []
        for a in (i, j):
            for e in range(shell.ptr[a], shell.ptr[a + 1]):
                b, J = shell.dst[e], shell.J[shell.shell[e]]
                terms.append((J[new[a], new[b]] - J[old[a], old[b]]) * (.5 if b in (i, j) else 1.))
        assert shell.delta(at.numbers, i, j) == np.sum(terms)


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


class _ShortRange:
    """Two three-site chains. A site term and a bond term over nearest neighbours."""
    r_max = 1.1
    calls = 0

    @staticmethod
    def species_of(numbers):
        return np.asarray(numbers, dtype=np.int32) - 1

    @staticmethod
    def sites(numbers):
        x = np.asarray(numbers, dtype=float) - 1
        nodes = .01 * x * np.array([1., -.5, -.2, -.8, .9, -.2])
        first = np.array([0, 1, 3, 4])
        nodes[first] += .014 * (x[first] != x[first + 1])
        return nodes

    def compute(self, structures, *, node_energy, **kwargs):
        self.calls += 1
        assert node_energy and len(structures) == 1
        nodes = self.sites(structures[0].numbers)
        return dict(energy=np.array([nodes.sum()]), node_energy=nodes)


def _two_regions():
    return Atoms(numbers=[1, 2]*3, positions=[[i, 0, 0] for i in (0, 1, 2, 7, 8, 9)])


def test_regional_swaps_sample_every_occupation_with_one_call_per_block(monkeypatch):
    """Exact balance on all 20 states, then four chains of 6,000 observations.
    Each frequency must agree within five standard errors from 24 batches of 1,000.
    """
    from turbomace.md import _swap_regions

    # Only this analytic test double has the one-hop guarantee. The production
    # guard requires a local energy program, checked separately below.
    monkeypatch.setattr(_swap_regions, "_local_layers", lambda model: 1)
    model = _ShortRange()
    at = _two_regions()
    shell = ShellSurrogate(at, shells=1, cutoff=1.1)
    shell.J[0, 0, 1] = shell.J[0, 1, 0] = -.012  # favours exactly the wrong bonds
    states = states_of(at.numbers)
    energy = {s: model.sites(s).sum() for s in states}
    labels = {s: i for i, s in enumerate(states)}
    beta = 1 / (kB * 330.)
    p = boltzmann(states, energy, beta)
    left, right, whole = [block_kernel(states, energy, shell.energy, beta, steps=3, sites=r)
                          for r in (range(3), range(3, 6), range(6))]
    regional = left @ right
    np.testing.assert_allclose(regional, right @ left, rtol=0, atol=1.e-14)
    for kernel in (regional, whole):
        flow = p[:, None] * kernel
        np.testing.assert_allclose(flow, flow.T, rtol=0, atol=1.e-14)
    np.testing.assert_allclose(p @ np.linalg.matrix_power(regional, 3) @ whole, p, rtol=0, atol=1.e-14)
    visits = []
    for seed in range(4):
        model.calls = 0
        run = SurrogateSwapMonteCarlo(model, seed=seed).run(
            at, temperature=330., blocks=6400, steps=3, surrogate=shell, region_radius=2.1,
            global_interval=4, observe=lambda z: labels[tuple(z)])
        visits.extend(run.observations[400:])
        np.testing.assert_allclose(run.energies, [energy[states[i]] for i in run.observations], rtol=0, atol=1.e-13)
        assert run.model_calls == model.calls == 1 + run.blocks - run.returns
        assert run.region_attempts == 2 * 4800 + 1600
        assert 0 < run.region_accepted < run.region_proposals
        assert run.region_accepted > run.accepted
        assert run.changed_sites >= 2 * run.region_accepted
    batches = np.asarray(visits).reshape(24, -1)
    freq = np.stack([np.bincount(b, minlength=len(states)) / b.size for b in batches])
    assert (freq.sum(axis=0) > 0).all()
    assert (np.abs(freq.mean(axis=0) - p) < 5 * freq.std(axis=0, ddof=1) / np.sqrt(len(batches))).all()
    np.testing.assert_array_equal(at.numbers, [1, 2]*3)


def test_endpoint_dependent_groups_obey_detailed_balance(monkeypatch):
    """Enumerate every joint endpoint and every correction outcome on all twenty occupations."""
    from turbomace.md import _swap_regions

    class Coupled(_ShortRange):
        r_max = 1.75

        @staticmethod
        def sites(numbers):
            # Site 2 reads both 1 and 3. A move at 3 may have to share a correction with
            # one at 1 even if neither changed site is within one edge of the other.
            x = np.asarray(numbers) - 1
            nodes = _ShortRange.sites(numbers)
            nodes[2] += .023 * x[1] * x[3] - .011 * x[2] * x[3]
            return nodes

    at = _two_regions()
    at.positions[3:, 0] -= 3.5
    shell = ShellSurrogate(at, shells=1, cutoff=1.1)
    shell.J[0, 0, 1] = shell.J[0, 1, 0] = -.007
    model = Coupled()
    graph = _swap_regions.SiteGraph(model, at)
    states = states_of(at.numbers)
    labels = {s: i for i, s in enumerate(states)}
    energy = {s: model.sites(s).sum() for s in states}
    cheap = {s: shell.energy(s) for s in states}
    beta = 1 / (kB * 320.)
    regions = [np.arange(3), np.arange(3, 6)]
    left, right = [block_kernel(states, cheap, shell.energy, beta, 2, sites=r) for r in regions]
    proposal = left @ right
    kernel = np.zeros_like(proposal)
    outcomes = set()
    for i, j in zip(*np.nonzero(proposal)):
        x, y = np.array(states[i]), np.array(states[j])
        changes, reaches = [], []
        for r in regions:
            sites = r[x[r] != y[r]]
            if len(sites):
                alone = x.copy()
                alone[sites] = y[sites]
                changes.append(shell.energy(alone) - cheap[states[i]])
                reaches.append(np.flatnonzero(graph.hops(sites, 1) >= 0))
        if not changes:
            kernel[i, i] += proposal[i, j]
            continue
        owner = np.full(len(at), -1)
        groups = _swap_regions._partition(owner, reaches)
        rows = owner >= 0
        delta = np.bincount(owner[rows], weights=(model.sites(y) - model.sites(x))[rows])
        costs = np.bincount(groups, weights=changes)
        accept = np.array([_correction_acceptance(d, h, beta) for d, h in zip(delta, costs)])
        outcomes.add((len(changes), len(costs)))
        for take in itertools.product([False, True], repeat=len(costs)):
            mask = rows & np.array(take)[owner]
            result = tuple(np.where(mask, y, x))
            prob = np.prod(np.where(take, accept, 1 - accept))
            kernel[i, labels[result]] += proposal[i, j] * prob
            assert np.isclose(energy[result] - energy[states[i]], delta[list(take)].sum(), rtol=0, atol=1e-14)
    assert outcomes == {(1, 1), (2, 1), (2, 2)}
    p = boltzmann(states, energy, beta)
    flow = p[:, None] * kernel
    np.testing.assert_allclose(kernel.sum(axis=1), 1., atol=1e-14, rtol=0)
    np.testing.assert_allclose(flow, flow.T, atol=1e-14, rtol=0)

    monkeypatch.setattr(_swap_regions, "_local_layers", lambda _: 1)
    run = SurrogateSwapMonteCarlo(model, seed=2).run(
        at, temperature=320., blocks=150, steps=3, surrogate=shell, region_radius=1.1, region_gap=0.,
        global_interval=5, observe=tuple)
    assert run.max_group_size == 2 and run.correction_groups < run.region_proposals
    assert run.region_accepted > run.accepted
    np.testing.assert_allclose(run.energies, [energy[x] for x in run.observations], rtol=0, atol=1e-14)


@pytest.mark.parametrize("tilt,full", [(0., True), (0., False), (2.5, True), (2.5, False)])
def test_region_gap_uses_shortest_distance_across_cell_faces(tilt, full):
    from turbomace.md import _swap_regions

    at = _two_regions()
    at.cell = [[12, 0, 0], [tilt, 9, 0], [0, 0, 8]]
    at.pbc = [True, True, full]
    at.positions[3:] += at.cell[1]
    at.positions[0, 0] = -1.e-17
    shell = ShellSurrogate(at, shells=1, cutoff=1.1)
    graph = _swap_regions.SiteGraph(_ShortRange(), at)
    for gap, expected in [(0., 2), (4.1, 1)]:
        layout = _swap_regions._Regions(at, graph, 1, shell, 1.1, gap)
        for seed in range(5):
            assert len(list(layout.choose(np.random.default_rng(seed)))) == expected


@pytest.mark.parametrize("periodic", [True, False])
def test_region_spacing_keeps_boundary_and_shuffled_order(periodic):
    from turbomace.md._swap_regions import _Regions

    below, above = np.nextafter(5., [0., np.inf])
    at = Atoms("Cu6", positions=[[0., 0., 0.], [below, 0., 0.], [above, 0., 0.], [0., 3., 4.],
                                 [0., 0., 15.], [0., 0., 16.]], cell=[12., 14., 20.], pbc=periodic)
    layout = _Regions(at, None, 1, None, radius=2., gap=1.)
    candidates = np.array([4, 1, 3, 0, 5, 2])
    expected = [4, 3, 2] if periodic else [4, 3, 5, 2]
    np.testing.assert_array_equal(layout._spaced(0, candidates), expected)
    np.testing.assert_array_equal(layout._spaced(0, candidates[:0]), [])
    np.testing.assert_array_equal(layout._spaced(0, candidates[-1:]), [2])


def test_shared_rows_join_regions_transitively_and_leave_other_decisions_independent():
    from turbomace.md._swap_regions import _partition

    labels = np.full(10, -1)
    reaches = [[0, 1], [6, 8], [2, 3], [4, 5], [1, 4], [3, 5], [7, 8]]
    np.testing.assert_array_equal(_partition(labels, reaches), [0, 1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(labels, [0, 0, 0, 0, 0, 0, 1, 1, 1, -1])


@pytest.mark.parametrize("gap", [None, 0.])
def test_long_surrogate_edges_exclude_otherwise_independent_regions(monkeypatch, gap):
    from turbomace.md import _swap_regions

    monkeypatch.setattr(_swap_regions, "_local_layers", lambda model: 1)
    at = _two_regions()
    # The third shell includes the edge from site 2 to site 3.
    shell = ShellSurrogate(at, shells=3, cutoff=5.2)
    run = SurrogateSwapMonteCarlo(_ShortRange()).run(
        at, temperature=330., blocks=20, surrogate=shell, region_radius=2.1, region_gap=gap, global_interval=None)
    assert run.region_attempts == 20


@pytest.mark.parametrize("gap", [None, 0., 8.])
def test_regional_blocks_with_several_swaps_agree_with_stored_sums(gap):
    from support.model_cases import variant_export
    from turbomace import load
    from md.test_md_swap import chain

    at = chain(20)
    model = load(variant_export("density"), spline_tol=1e-10)  # the sums have radial tables of their own
    shell = ShellSurrogate(at, shells=1, cutoff=2.1)
    shell.J[0, 0, 1] = shell.J[0, 1, 0] = .01
    opts = dict(temperature=3000., blocks=30, steps=5, surrogate=shell, region_radius=2.4,
                global_interval=7, region_gap=gap, observe=lambda x: tuple(x))
    driver = SurrogateSwapMonteCarlo(model, seed=34)
    full = driver.run(at, **opts)
    local = driver.run(at, **opts, local=True)
    assert full.region_attempts > full.blocks and full.region_accepted > 0
    assert 0 < full.correction_groups <= full.region_proposals
    assert full.correction_groups == local.correction_groups and full.max_group_size == local.max_group_size
    if gap is None:
        assert full.max_group_size == 1 and full.correction_groups == full.region_proposals
    else:
        assert full.max_group_size > 1 and full.correction_groups < full.region_proposals
    assert full.region_accepted == local.region_accepted
    assert full.observations == local.observations
    np.testing.assert_allclose(full.energies, local.energies, rtol=0, atol=1.e-9)
    for b in range(full.blocks):
        trial = at.copy()
        trial.numbers = full.observations[b]
        assert full.energies[b] == pytest.approx(model.compute(trial, forces=False, stress=False)["energy"], abs=1.e-9)


def test_regions_require_known_locality_for_both_energies():
    at = _two_regions()
    shell = ShellSurrogate(at, shells=1, cutoff=1.1)
    driver = SurrogateSwapMonteCarlo(Toy())
    kw = dict(temperature=300., blocks=2)
    with pytest.raises(TypeError, match="ShellSurrogate"):
        driver.run(at, region_radius=2., surrogate=lambda x: 0., **kw)
    with pytest.raises(ValueError, match="local site energies"):
        driver.run(at, region_radius=2., surrogate=shell, **kw)
    with pytest.raises(ValueError, match="region_radius"):
        driver.run(at, local=True, surrogate=shell, **kw)
    with pytest.raises(ValueError, match="region_radius"):
        driver.run(at, region_gap=0., surrogate=shell, **kw)
    for gap in (-1, True, np.inf, np.nan):
        with pytest.raises(ValueError, match="region_gap"):
            driver.run(at, region_radius=2., region_gap=gap, surrogate=shell, **kw)
    with pytest.raises(ValueError, match="global_interval"):
        driver.run(at, region_radius=2., global_interval=0, surrogate=shell, **kw)
    shell.J[0, 0, 1] = .3
    with pytest.raises(ValueError, match="symmetric"):
        driver.run(at, region_radius=2., surrogate=shell, **kw)


def test_batched_walkers_pack_only_changed_endpoints_and_match_serial_streams():
    class Batches(Toy):
        def __init__(self):
            self.sizes = []

        def compute(self, structures, **kwargs):
            self.sizes.append(len(structures))
            return super().compute(structures, **kwargs)

    model = Batches()
    sampler = SurrogateSwapMonteCarlo(model, seed=51)
    starts = [cluster([1, 8]), cluster([29, 28, 29, 28]), cluster([6, 1, 1, 8, 1], 9)]
    original = [at.numbers.copy() for at in starts]
    # The first walker always returns after two accepted cheap swaps.
    surrogates = [lambda y: 0., lambda y: np.sin(y).sum(), lambda y: .03 * y[1]]
    temps = [300., 510., 1240.]
    seeds = [44, 10, 181]
    kw = dict(blocks=80, steps=2, observe=lambda y: y)
    results = sampler.run_many(starts, temperature=temps, surrogate=surrogates, seeds=seeds, **kw)
    assert model.sizes[0] == 3 and set(model.sizes[1:]) == {1, 2}
    assert sum(model.sizes) == sum(r.model_calls for r in results)
    assert results[0].returns == kw["blocks"] and results[0].model_calls == 1
    assert len({r.seconds for r in results}) == 1
    for i, r in enumerate(results):
        ref = SurrogateSwapMonteCarlo(Toy(), seed=seeds[i]).run(
            starts[i], temperature=temps[i], surrogate=surrogates[i], **kw)
        for attr in ("model_calls", "accepted", "cheap_accepted", "returns", "energy"):
            assert getattr(r, attr) == getattr(ref, attr)
        np.testing.assert_array_equal(starts[i].numbers, original[i])
        np.testing.assert_array_equal(r.atoms.numbers, ref.atoms.numbers)
        np.testing.assert_array_equal(r.energies, ref.energies)
        np.testing.assert_array_equal(r.observations, ref.observations)
        for energy, numbers in zip(r.energies, r.observations):
            a = starts[i].copy()
            a.numbers = numbers
            assert Toy().compute([a])["energy"][0] == energy
    # Moving a walker in the batch cannot change its random stream.
    back = sampler.run_many(starts[::-1], temperature=temps[::-1], surrogate=surrogates[::-1],
                            seeds=seeds[::-1], **kw)
    for r, b in zip(results, back[::-1]):
        np.testing.assert_array_equal(r.observations, b.observations)


def test_run_many_uses_frozen_fit_and_default_seeds_on_periodic_cells():
    from support.model_cases import variant_export
    from turbomace import load

    model = load(variant_export("residual"))
    at = bulk("C", "diamond", a=3.57, cubic=True)
    at.numbers[::2] = 8
    other = at.copy()
    other.numbers = at.numbers[::-1].copy()
    mc = SurrogateSwapMonteCarlo(model, seed=24)
    fit = mc.fit(at, samples=8)
    old = fit.surrogate.J.copy()
    kwargs = dict(blocks=12, steps=3, temperature=500., surrogate=fit, observe=lambda y: y)
    batch = mc.run_many([at, other], **kwargs)
    for seed, start, row in zip((24, 25), (at, other), batch):
        serial = SurrogateSwapMonteCarlo(model, seed=seed).run(start, **kwargs)
        np.testing.assert_array_equal(row.observations, serial.observations)
        np.testing.assert_allclose(row.energies, serial.energies, rtol=0., atol=1.e-10)
    np.testing.assert_array_equal(fit.surrogate.J, old)


def test_run_many_return_only_empty_and_invalid_inputs():
    at = cluster([29, 28])
    mc = SurrogateSwapMonteCarlo(Toy())
    kw = dict(temperature=300, blocks=5, steps=2, surrogate=lambda y: 0.)
    assert mc.run_many([], **kw) == []
    Toy.calls = 0
    r, = mc.run_many([at], **kw)
    assert Toy.calls == 1 and r.model_calls == 1 and r.returns == 5
    r, = mc.run_many([at], **{**kw, "blocks": 0})
    assert r.accepted == 0 and not len(r.energies) and r.atoms.get_potential_energy() == r.energy
    for seeds in ([-1, 0], [1, 1], [0]):
        with pytest.raises(ValueError, match="seed"):
            mc.run_many([at, at], **kw, seeds=seeds)
    with pytest.raises(ValueError, match="one surrogate per walker"):
        mc.run_many([at, at], **{**kw, "surrogate": [kw["surrogate"]]})
    with pytest.raises(ValueError, match="positive temperature"):
        mc.run_many([at, at], **{**kw, "temperature": [300., np.nan]})
    with pytest.raises(ValueError, match="non-finite"):
        mc.run_many([at], **{**kw, "surrogate": lambda y: np.nan})
    shell = ShellSurrogate(_two_regions(), shells=1, cutoff=1.1)
    with pytest.raises(ValueError, match="site count"):
        mc.run_many([at], **{**kw, "surrogate": shell})


@pytest.mark.parametrize("variant", ["density", "agnesi_zbl"])
def test_separate_swaps_follow_serial_acceptances_on_the_same_draws(variant):
    """One uniformly drawn pair per sphere, compared to full energies after each previous decision."""
    from md.test_md_swap import chain
    from support.model_cases import variant_export
    from turbomace import load
    from turbomace.md._swap_regions import _Regions
    from turbomace.md._swap_sums import SiteGraph

    model = load(variant_export(variant), spline_tol=1e-10)  # the sums have radial tables of their own
    at, seed, temperature = chain(24), 71, 850.
    zero = ShellSurrogate(at, shells=1, cutoff=2.1)
    kw = dict(surrogate=zero, temperature=temperature, blocks=24, steps=1,
              region_radius=2.4, global_interval=6, observe=lambda z: z.copy())
    sampler = SurrogateSwapMonteCarlo(model, seed=seed)
    full = sampler.run(at, **kw)
    stored = sampler.run(at, local=True, **kw)
    layout = _Regions(at, SiteGraph(model, at), 2, zero, kw["region_radius"])
    geometry = np.random.default_rng([seed, 0, 3])
    stream = np.random.default_rng([seed, 0, 4])
    state = at.copy()

    def energy(x):
        return float(model.compute(x, forces=False, stress=False)["energy"])

    initial = energy(state)
    attempts = proposed = accepted = mixed = 0
    for b in range(kw["blocks"]):
        whole = (b + 1) % kw["global_interval"] == 0
        groups = [layout.all] if whole else [g for g, _ in layout.choose(geometry)]
        attempts += len(groups)
        pairs = [stream.choice(g, size=2) for g in groups]
        outcomes = set()
        for i, j in pairs:
            if state.numbers[i] == state.numbers[j]:
                continue
            proposed += 1
            trial = state.copy()
            trial.numbers[[i, j]] = state.numbers[[j, i]]
            after = energy(trial)
            accept = after - initial < -kB * temperature * np.log(stream.random())
            if accept:
                state, initial = trial, after
                accepted += 1
            outcomes.add(bool(accept))
        mixed += len(outcomes) == 2
        for out in (full, stored):
            np.testing.assert_array_equal(out.observations[b], state.numbers)
            assert out.energies[b] == pytest.approx(initial, rel=1.e-12, abs=1.e-9)
    assert 0 < accepted < proposed < attempts and mixed >= 1
    for out in (full, stored):
        assert (out.region_attempts, out.region_proposals, out.region_accepted) == (attempts, proposed, accepted)
