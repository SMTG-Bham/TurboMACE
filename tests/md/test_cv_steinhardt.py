"""Steinhardt bond-orientational order (``turbomace.cv.Steinhardt``, #963) on packed structures.

The oracle is independent: complex spherical harmonics from SciPy, the rational switch written out from its
formula, and every periodic image within the cutoff enumerated by brute force.
"""

import itertools

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk

from turbomace import cv

# First-shell values for ideal lattices (Steinhardt, Nelson and Ronchetti 1983; bcc with 8 and with 8 + 6 neighbours).
IDEAL = {
    "fcc": (0.19094, 0.57452),
    "hcp": (0.09722, 0.48476),
    "bcc8": (0.50918, 0.62854),
    "bcc14": (0.03637, 0.51069),
    "sc": (0.76376, 0.35355),
}


def _lattice(name):
    """A supercell and a sharp switch (d0, r0) that weighs the first shell 1 and the rest 0."""
    if name == "fcc":
        return bulk("Cu", "fcc", a=4.0, cubic=True) * (3, 3, 3), 3.1, 0.05
    if name == "hcp":
        return bulk("Mg", "hcp", a=3.0, c=np.sqrt(8 / 3) * 3.0) * (3, 3, 3), 3.2, 0.05
    if name == "bcc8":
        return bulk("Fe", "bcc", a=3.0, cubic=True) * (4, 4, 4), 2.65, 0.04  # cutoff 2.92 Å, second shell 3.0 Å
    if name == "bcc14":
        return bulk("Fe", "bcc", a=3.0, cubic=True) * (4, 4, 4), 3.2, 0.02
    return bulk("Po", "sc", a=3.0) * (5, 5, 5), 3.3, 0.05


def _evaluate(variable, atoms, pbc=True, dtype=torch.float64):
    cell = torch.tensor(atoms.cell.array[None], dtype=dtype)
    x = torch.tensor(atoms.positions, dtype=dtype)
    return variable.bind([0, len(atoms)], cell, np.full((1, 3), pbc))(x, cell)


def _switch(r, r0, d0, n, m, cutoff):
    def raw(r):
        z = np.maximum((r - d0) / r0, 0.0)
        return np.where(np.abs(z - 1) < 1e-9, n / m, (1 - z**n) / (1 - z**m + (np.abs(z - 1) < 1e-9)))

    last = raw(np.asarray(cutoff, dtype=float))
    return np.where(r < cutoff, (raw(r) - last) / (1 - last), 0.0)


def _reference(atoms, sites, neighbours, l, r0, d0=0.0, n=6, m=12, cutoff=None, mode="local", pbc=True):
    """Q_l from complex harmonics over every image within the cutoff."""
    from scipy.special import sph_harm_y

    if cutoff is None:
        cutoff = d0 + r0 * 1.0e-5 ** (1.0 / (n - m))
    cell = atoms.cell.array
    shifts = [np.zeros(3)]
    if pbc:
        reach = int(np.ceil(cutoff / min(abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[(k + 1) % 3],
                                                                                         cell[(k + 2) % 3]))
                                           for k in range(3)))) + 1
        shifts = [np.array(s) @ cell for s in itertools.product(range(-reach, reach + 1), repeat=3)]
    per_site = []
    for i in sites:
        acc, total = np.zeros(2 * l + 1, dtype=complex), 0.0
        for j in neighbours:
            for shift in shifts:
                if i == j and not shift.any():
                    continue
                d = atoms.positions[j] + shift - atoms.positions[i]
                r = np.linalg.norm(d)
                if r >= cutoff:
                    continue
                w = float(_switch(r, r0, d0, n, m, cutoff))
                theta, phi = np.arccos(np.clip(d[2] / r, -1, 1)), np.arctan2(d[1], d[0])
                acc += w * np.array([sph_harm_y(l, k, theta, phi) for k in range(-l, l + 1)])
                total += w
        per_site.append((acc, total))
    c = 4 * np.pi / (2 * l + 1)
    if mode == "global":
        acc, total = sum(a for a, _ in per_site), sum(t for _, t in per_site)
        return np.sqrt(c * np.sum(np.abs(acc / total) ** 2)) if total > 0 else 0.0
    return np.mean([np.sqrt(c * np.sum(np.abs(a / t) ** 2)) if t > 0 else 0.0 for a, t in per_site])


@pytest.mark.parametrize("name", list(IDEAL))
def test_ideal_lattices_give_the_known_values(name):
    atoms, d0, r0 = _lattice(name)
    for l, expected in zip((4, 6), IDEAL[name]):
        for mode in ("local", "global"):
            value = _evaluate(cv.Steinhardt(list(range(len(atoms))), r0, l=l, d0=d0, mode=mode), atoms)[0]
            assert value.item() == pytest.approx(expected, abs=6e-6), (l, mode)


CUT = 4.2  # under half the disordered cell's smallest width (8.56 Å)


def _disordered(seed=963, n=40):
    """A random triclinic cell at liquid-like density with no pair closer than 1.6 Å."""
    rng = np.random.default_rng(seed)
    cell = np.array([[9.0, 0.0, 0.0], [1.2, 8.6, 0.0], [-0.8, 0.9, 9.3]])
    frac = []
    while len(frac) < n:
        f = rng.uniform(size=3)
        if all(np.linalg.norm(((f - g + 0.5) % 1 - 0.5) @ cell) > 1.6 for g in frac):
            frac.append(f)
    return Atoms("Ar" * n, scaled_positions=frac, cell=cell, pbc=True)


@pytest.mark.parametrize("mode", ["local", "global"])
@pytest.mark.parametrize("l", [3, 4, 6, 8])
def test_values_match_an_independent_reference(l, mode):
    rattled = bulk("Cu", "fcc", a=3.7, cubic=True) * (3, 3, 3)
    rattled.rattle(0.15, seed=7)
    cases = [
        (_disordered(), list(range(40)), None, dict(r0=1.2, d0=2.0, cutoff=CUT)),
        (_disordered(), [3, 5, 8, 13, 21], list(range(0, 40, 2)), dict(r0=2.5, n=8, m=14, cutoff=CUT)),
        (rattled, list(range(0, 108, 3)), None, dict(r0=0.4, d0=2.6, cutoff=3.4)),
    ]
    for atoms, sites, neighbours, kw in cases:
        variable = cv.Steinhardt(sites, l=l, neighbours=neighbours, mode=mode, **kw)
        expected = _reference(atoms, sites, sites if neighbours is None else neighbours, l, mode=mode, **kw)
        value = _evaluate(variable, atoms)[0].item()
        assert value == pytest.approx(expected, rel=1e-11, abs=1e-13)


def test_open_boundaries_match_the_reference():
    rng = np.random.default_rng(5)
    atoms = Atoms("C" * 13, positions=rng.uniform(0, 4.5, (13, 3)), cell=np.eye(3) * 30.0)
    for mode in ("local", "global"):
        variable = cv.Steinhardt(list(range(13)), 1.5, l=6, mode=mode)
        expected = _reference(atoms, range(13), range(13), 6, 1.5, mode=mode, pbc=False)
        assert _evaluate(variable, atoms, pbc=False)[0].item() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("mode", ["local", "global"])
def test_translation_rotation_permutation_and_images(mode):
    atoms = _disordered(11, 36)
    variable = cv.Steinhardt(list(range(36)), 1.4, l=6, d0=1.8, mode=mode, cutoff=CUT)
    value = _evaluate(variable, atoms)[0].item()
    shifted = atoms.copy()
    shifted.positions += [3.1, -7.4, 12.9]  # crosses periodic faces
    assert _evaluate(variable, shifted)[0].item() == pytest.approx(value, rel=1e-12)
    rotation, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    rotated = Atoms(atoms.numbers, positions=atoms.positions @ rotation, cell=atoms.cell.array @ rotation, pbc=True)
    assert _evaluate(variable, rotated)[0].item() == pytest.approx(value, rel=1e-12)
    order = np.random.default_rng(4).permutation(36)
    permuted = atoms[order]
    assert _evaluate(variable, permuted)[0].item() == pytest.approx(value, rel=1e-12)
    # a subset of sites follows its atoms through the permutation
    sites, inverse = [1, 4, 9, 30], np.argsort(order)
    sub = cv.Steinhardt(sites, 1.4, l=4, d0=1.8, mode=mode, cutoff=CUT)
    moved = cv.Steinhardt(inverse[sites].tolist(), 1.4, l=4, d0=1.8, mode=mode, cutoff=CUT)
    assert _evaluate(moved, permuted)[0].item() == pytest.approx(_evaluate(sub, atoms)[0].item(), rel=1e-12)
    # a supercell repeats every environment
    big = atoms * (2, 1, 1)
    whole = cv.Steinhardt(list(range(72)), 1.4, l=6, d0=1.8, mode=mode, cutoff=CUT)
    assert _evaluate(whole, big)[0].item() == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize("mode", ["local", "global"])
@pytest.mark.parametrize("periodic", [True, False])
def test_gradients_and_strain_match_central_differences(mode, periodic):
    """Includes pairs placed just inside the cutoff and an atom whose only bond is near it."""
    atoms = _disordered(17, 30)
    variable = cv.Steinhardt(list(range(30)), 0.9, l=6, d0=2.2, mode=mode, cutoff=CUT)
    cutoff = variable.prepare(torch.zeros(1, 3, 3, dtype=torch.float64))[0]
    x = atoms.positions.copy()
    x[1] = x[0] + np.array([cutoff - 2e-3, 0.0, 0.0])
    x[2] = x[0] + np.array([0.0, cutoff - 0.05, 0.0])
    cell = torch.tensor(atoms.cell.array[None])
    pbc = np.full((1, 3), periodic)
    for l in (4, 6):
        variable.l = l
        f = cv.from_dict(variable.to_dict()).bind([0, 30], cell, pbc)
        pos = torch.tensor(x)
        v, g, tensor = f(pos, cell)
        assert torch.isfinite(g).all() and torch.isfinite(tensor).all()
        rng = np.random.default_rng(l)
        velocity = torch.from_numpy(rng.normal(size=x.shape))
        strain = torch.from_numpy(rng.normal(size=(3, 3)))
        eye = torch.eye(3, dtype=torch.float64)
        eps = 1.0e-6
        vp, vm = f(pos + eps * velocity, cell)[0], f(pos - eps * velocity, cell)[0]
        torch.testing.assert_close((vp - vm) / (2 * eps), (g * velocity).sum().reshape(1), atol=2e-8, rtol=2e-7)
        plus, minus = eye + eps * strain, eye - eps * strain
        vp, vm = f(pos @ plus, cell @ plus)[0], f(pos @ minus, cell @ minus)[0]
        torch.testing.assert_close((vp - vm) / (2 * eps), (tensor * strain).sum((1, 2)), atol=2e-8, rtol=2e-7)
        # the near-cutoff pair alone: move atom 1 along the bond
        e = torch.zeros_like(pos)
        e[1, 0] = 1.0
        vp, vm = f(pos + eps * e, cell)[0], f(pos - eps * e, cell)[0]
        torch.testing.assert_close((vp - vm) / (2 * eps), g[1, 0].reshape(1), atol=2e-8, rtol=2e-7)


def test_mixed_batches_follow_the_offsets():
    a, b = _disordered(21, 32), _disordered(22, 40)
    b.cell[0] *= 1.1
    b.positions[:, 0] *= 1.1
    variables = [cv.Steinhardt(list(range(30)), 1.3, l=6, d0=1.9, cutoff=CUT),
                 cv.Steinhardt(list(range(30)), 1.3, l=4, d0=1.9, mode="global", cutoff=CUT), cv.Distance(0, 5)]
    cells = torch.tensor(np.stack((a.cell.array, b.cell.array)))
    x = torch.tensor(np.concatenate((a.positions, b.positions)))
    values, grads, strains = cv.bind_many(variables, [0, 32, 72], cells, np.ones((2, 3), bool))(x, cells)
    for k, variable in enumerate(variables):
        for s, atoms, rows in ((0, a, slice(0, 32)), (1, b, slice(32, 72))):
            v, g, t = _evaluate(variable, atoms)
            torch.testing.assert_close(values[s, k], v[0], rtol=1e-14, atol=0)
            torch.testing.assert_close(grads[rows, k], g, rtol=1e-12, atol=1e-15)
            torch.testing.assert_close(strains[s, k], t[0], rtol=1e-12, atol=1e-15)


def _all_pairs(variable, offsets, cells, pbc):
    """The evaluation with fixed shapes that CUDA graphs capture. The CPU uses it for small clusters."""
    return cv._Bound(variable, offsets, cells, pbc)


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.float32, 1e-5)])
@pytest.mark.parametrize("mode", ["local", "global"])
def test_cpu_bonds_equal_the_all_pairs_evaluation(mode, dtype, tol):
    """Bulk, slab, open and unwrapped batches with subsets of sites and neighbours."""
    structures = [_disordered(61, 30), _disordered(62, 40)]
    structures[1].positions[7] += 3 * structures[1].cell[2] - structures[1].cell[0]  # an image far outside the cell
    offsets = [0, 30, 70]
    x = torch.tensor(np.concatenate([at.positions for at in structures]), dtype=dtype)
    cells = torch.tensor(np.stack([at.cell.array for at in structures]), dtype=dtype)
    switch = dict(l=6, r0=1.3, d0=1.9, cutoff=CUT, mode=mode)
    subsets = dict(sites=[29, 3, 11, 17], neighbours=list(range(28, 0, -3)))
    for pbc in (True, [True, True, False], False, [[True] * 3, [False] * 3]):
        for kw in (dict(sites=list(range(30))), subsets, dict(sites=list(range(30)), mic=False)):
            variable = cv.Steinhardt(**switch | kw)
            f = cv._Bonds(variable, offsets, cells, pbc)
            assert type(variable.bind(offsets, cells, pbc)) is (cv._Bound if kw is subsets else cv._Bonds)
            for a, b in zip(f(x, cells), _all_pairs(variable, offsets, cells, pbc)(x, cells)):
                assert a.dtype == dtype and a.shape == b.shape
                torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def test_a_cell_that_shrinks_after_bind_keeps_one_image_per_pair():
    """A barostat can make a cell narrower than twice the cutoff, which bind refuses: a pair then has two images in
    reach, of which the closest counts, as in the all-pairs evaluation."""
    atoms = _disordered(63, 36)
    variable = cv.Steinhardt(list(range(36)), 1.2, l=6, d0=2.0, cutoff=CUT)
    x, cell = torch.tensor(atoms.positions), torch.tensor(atoms.cell.array[None])
    f = variable.bind([0, 36], cell, True)
    wide = f(x, cell)[0]
    for scale in (0.85, 1.0, 0.8):
        now = x * scale, cell * scale
        assert (cv._periodic_width(now[1], True) < 2 * CUT) == (scale < 1)
        for a, b in zip(f(*now), _all_pairs(variable, [0, 36], cell, True)(*now)):
            torch.testing.assert_close(a, b, rtol=1e-13, atol=1e-13)
    images = _reference(Atoms(atoms.numbers, positions=atoms.positions * 0.8, cell=atoms.cell.array * 0.8, pbc=True),
                        range(36), range(36), 6, 1.2, d0=2.0, cutoff=CUT)
    assert abs(f(x * 0.8, cell * 0.8)[0].item() - images) > 1e-6  # counting every image would give another value
    torch.testing.assert_close(f(x, cell)[0], wide, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["local", "global"])
def test_a_structure_that_blew_up_leaves_the_others_of_its_batch(mode):
    """It gets NaN, by which the MD and PIMD drivers know it. The search alone would raise an error for the batch."""
    structures = [_disordered(71, 30), _disordered(72, 34), _disordered(73, 32)]
    offsets, whole = [0, 30, 64, 96], slice(30, 64)
    x = torch.tensor(np.concatenate([at.positions for at in structures]))
    cells = torch.tensor(np.stack([at.cell.array for at in structures]))
    variable = cv.Steinhardt(list(range(30)), 1.3, l=6, d0=1.9, mode=mode, cutoff=CUT)
    f = variable.bind(offsets, cells, True)
    good = f(x, cells)
    for bad in (np.nan, np.inf, -1e12, "cell"):
        y, lattice = x.clone(), cells.clone()
        if bad == "cell":
            lattice[1, 2, 2] = np.nan
        else:
            y[35, 1] = bad
        value, gradient, strain = f(y, lattice)
        assert value[1].isnan() and gradient[whole][:30].isnan().all() and strain[1].isnan().all()
        for kept, structure in ((slice(0, 30), 0), (slice(64, 96), 2)):
            assert torch.equal(value[structure], good[0][structure]) and torch.equal(gradient[kept], good[1][kept])
            assert torch.equal(strain[structure], good[2][structure])
    y = x.clone()
    y[62] = np.nan  # not one of the atoms that take part
    assert torch.equal(f(y, cells)[0], good[0])


def test_empty_neighbourhoods_and_vanishing_order_give_zero_without_nan():
    cell = np.eye(3) * 40.0
    # three atoms in a bonded row and one isolated site
    atoms = Atoms("C4", positions=[[0, 0, 0], [1.4, 0, 0], [2.8, 0.2, 0], [20, 20, 20]], cell=cell)
    local = cv.Steinhardt([0, 1, 2, 3], 1.0, l=6, d0=1.5)
    v, g, t = _evaluate(local, atoms, pbc=False)
    expected = _reference(atoms, [0, 1, 2, 3], [0, 1, 2, 3], 6, 1.0, d0=1.5, pbc=False)
    assert v.item() == pytest.approx(expected, rel=1e-12)  # the isolated site counts as zero in the mean
    assert torch.count_nonzero(g[3]) == 0 and torch.isfinite(g).all() and torch.isfinite(t).all()
    for mode in ("local", "global"):
        alone = cv.Steinhardt([3], 1.0, l=6, d0=1.5, mode=mode)
        v, g, t = _evaluate(alone, atoms, pbc=False)
        assert v.item() == 0 and torch.count_nonzero(g) == 0 and torch.count_nonzero(t) == 0
    # an icosahedron has no l = 4 (or 2) order at its centre
    phi = (1 + 5**0.5) / 2
    vertices = np.array([p for s1 in (-1, 1) for s2 in (-1, 1)
                         for p in ([0, s1, s2 * phi], [s1, s2 * phi, 0], [s2 * phi, 0, s1])], dtype=float)
    cluster = Atoms("Cu13", positions=np.vstack(([0, 0, 0], 2.5 * vertices / np.linalg.norm(vertices[0]))) + 20,
                    cell=cell)
    centre = cv.Steinhardt([0], 0.4, l=4, neighbours=list(range(13)), d0=2.6)
    v, g, t = _evaluate(centre, cluster, pbc=False)
    assert v.item() < 1e-7 and torch.isfinite(g).all() and torch.isfinite(t).all()
    six = cv.Steinhardt([0], 0.4, l=6, neighbours=list(range(13)), d0=2.6)
    assert _evaluate(six, cluster, pbc=False)[0].item() == pytest.approx(0.66332, abs=5e-6)


def test_round_trip_and_argument_checks():
    import json

    variable = cv.Steinhardt([0, 2, 4], 1.2, l=4, neighbours=[1, 2, 3, 4], mode="global", d0=0.5, n=8, m=16,
                             cutoff=4.0)
    again = cv.from_dict(json.loads(json.dumps(variable.to_dict())))
    assert again == variable
    atoms = _disordered(1, 12)  # cutoff 4.0 Å
    torch.testing.assert_close(_evaluate(again, atoms)[0], _evaluate(variable, atoms)[0], rtol=0, atol=0)
    cell = torch.eye(3, dtype=torch.float64)[None] * 12
    for bad, match in (
        (dict(l=0), "l must"),
        (dict(l=True), "l must"),
        (dict(mode="mean"), "mode"),
        (dict(sites=[1, 1]), "distinct"),
        (dict(neighbours=[]), "distinct"),
        (dict(r0=-1.0), "r0"),
        (dict(n=12, m=6), "rational"),
    ):
        options = dict(sites=[0, 1], r0=1.0) | bad
        with pytest.raises(ValueError, match=match):
            cv.Steinhardt(**options).bind([0, 4], cell, True)
    with pytest.raises(ValueError, match="twice the Steinhardt cutoff"):
        cv.Steinhardt([0, 1], 3.0).bind([0, 4], cell, True)  # cutoff 6.8 Å in a 12 Å cell
    cv.Steinhardt([0, 1], 3.0).bind([0, 4], cell, False)  # open boundaries: any cell
    cv.Steinhardt([0, 1], 3.0, mic=False).bind([0, 4], cell, True)  # no images taken


def test_float32_follows_float64():
    atoms = _disordered(31, 36)
    variable = cv.Steinhardt(list(range(36)), 1.3, l=6, d0=1.9, cutoff=CUT)
    v64, g64, t64 = _evaluate(variable, atoms)
    v32, g32, t32 = _evaluate(variable, atoms, dtype=torch.float32)
    assert v32.dtype == torch.float32
    torch.testing.assert_close(v32.double(), v64, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(g32.double(), g64, rtol=1e-3, atol=1e-5)
    torch.testing.assert_close(t32.double(), t64, rtol=1e-3, atol=1e-5)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graph capture")
@pytest.mark.parametrize("mode", ["local", "global"])
def test_cuda_matches_cpu_and_replays_with_new_positions_and_cells(mode):
    atoms = _disordered(41, 36)
    variable = cv.Steinhardt(list(range(36)), 1.3, l=6, d0=1.9, mode=mode, cutoff=CUT)
    x = torch.tensor(atoms.positions)
    cell = torch.tensor(atoms.cell.array[None])
    axes = np.ones((1, 3), dtype=bool)
    dev, dc = x.cuda(), cell.cuda()
    f = variable.bind([0, 36], dc, axes)
    for a, b in zip(f(dev, dc), variable.bind([0, 36], cell, axes)(x, cell)):
        torch.testing.assert_close(a.cpu(), b, rtol=1e-12, atol=1e-14)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        f(dev, dc)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = f(dev, dc)
    rng = np.random.default_rng(42)
    for _ in range(3):  # new positions, then a strained cell, replayed into the same buffers
        x = x + torch.from_numpy(rng.normal(scale=0.05, size=x.shape))
        strain = torch.eye(3, dtype=torch.float64) + torch.from_numpy(rng.normal(scale=0.01, size=(3, 3)))
        cell = cell @ strain
        x = x @ strain
        dev.copy_(x)
        dc.copy_(cell)
        graph.replay()
        reference = variable.bind([0, 36], cell, axes)(x, cell)
        for output, expected in zip(outputs, reference):
            torch.testing.assert_close(output.cpu(), expected, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("l", [4, 6])
def test_local_mode_matches_plumed_q_mean(tmp_path, l):
    """PLUMED's Q4/Q6 MEAN (symfunc module) as a black box: its per-atom value omits the 4 pi/(2l+1) factor.

    With D_MAX equal to our cutoff PLUMED stretches the rational switch as Coordination does, so values agree after
    the factor sqrt((2l+1)/(4 pi)), and forces from a restraint on the mean agree with the gradient.
    """
    from turbomace.pimd.plumed import _Context, plumed_kernel

    pytest.importorskip("plumed")
    kernel = plumed_kernel()
    if not kernel:
        pytest.skip("set PLUMED_KERNEL (with the symfunc module) for the PLUMED oracle")
    atoms = _disordered(51, 40)
    xyz = atoms.positions.copy()
    xyz[3] += atoms.cell[1]  # an image outside the cell
    variable = cv.Steinhardt(list(range(40)), 1.2, l=l, d0=2.0, cutoff=CUT)
    inp = tmp_path / "input"
    out = tmp_path / "COLVAR"
    inp.write_text(
        f"UNITS LENGTH=A ENERGY=eV TIME=fs\n"
        f"q: Q{l} SPECIES=1-40 SWITCH={{RATIONAL R_0=1.2 D_0=2.0 NN=6 MM=12 D_MAX={CUT}}} MEAN\n"
        f"bias: RESTRAINT ARG=q.mean AT=0 KAPPA=1\nPRINT ARG=q.mean FILE={out} STRIDE=1 FMT=%.17g\n"
    )
    ctx = None
    try:
        ctx = _Context(40, np.ones(40), atoms.cell.array.copy(), 0.025, 1.0, inp, tmp_path / "log", False, kernel)
        energy = ctx.calc(0, xyz, False)
        forces = ctx.forces.copy()
        ctx.kernel.cmd("update")
    except Exception as exc:  # noqa: BLE001 - the binding raises a generic error for an unknown action
        if "not known" in str(exc):
            pytest.skip("this PLUMED kernel lacks the symfunc module (Q4, Q6)")
        raise
    finally:
        if ctx is not None:
            ctx.close()
    cell = torch.tensor(atoms.cell.array[None])
    v, g, _ = variable.bind([0, 40], cell, np.ones((1, 3), bool))(torch.tensor(xyz), cell)
    scale = np.sqrt((2 * l + 1) / (4 * np.pi))
    np.testing.assert_allclose(np.loadtxt(out, ndmin=2)[:, 1], scale * v.numpy(), rtol=1e-10)
    np.testing.assert_allclose(energy, 0.5 * (scale * v.numpy()) ** 2, rtol=1e-10)
    np.testing.assert_allclose(forces, -(scale**2) * v.numpy() * g.numpy(), rtol=1e-8, atol=1e-11)
