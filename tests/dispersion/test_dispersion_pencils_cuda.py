"""D3, D2 and the pairs of D4 on CUDA without a neighbour list (TM_D3_LIST=0): the same energies, forces, virials and atom energies as
over the list, to rounding, in cells of every kind, and the same errors for geometries that make no sense."""

import numpy as np
import pytest
import torch

from turbomace import Dispersion, _core

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not getattr(_core, "has_dispersion", False) or bool(torch.version.hip) or not torch.cuda.is_available(),
    reason="needs a native CUDA dispersion build and a device")]


def _filled(cell, pbc, n, numbers, seed, least=1.4):
    """Random atoms in a cell, at least ``least`` Å apart. Some are moved into other cells along periodic directions."""
    rng = np.random.default_rng(seed)
    cell, pbc = np.array(cell, dtype=float), np.array(pbc)
    shifts = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                       if not ((np.array([a, b, c]) != 0) & ~pbc).any()]) @ cell
    atoms = np.zeros((0, 3))
    while len(atoms) < n:
        x = rng.random(3) @ cell
        if not len(atoms) or (np.linalg.norm(atoms[:, None] + shifts - x, axis=-1) > least).all():
            atoms = np.vstack([atoms, x])
    away = rng.integers(-3, 4, size=(n, 3)) * pbc
    return rng.choice(numbers, n).astype(np.int32), atoms + away @ cell, cell, pbc


CELLS = {
    "cubic": lambda: _filled(np.diag([15.0, 15, 15]), [True] * 3, 300, [1, 1, 8], 1),
    "triclinic": lambda: _filled([[13, 0, 0], [6, 12, 0], [-5, 4, 11.5]], [True] * 3, 200, [1, 6, 7, 8], 2),
    "sharp angles": lambda: _filled([[8, 1, 0], [-7, 8.5, 0.5], [7.4, -4.8, 10]], [True] * 3, 60, [22, 38, 8], 3),
    "left-handed": lambda: _filled([[0, 10.6, 0], [9.5, 0, 0], [0.5, 1, 13.2]], [True] * 3, 120, [6, 1], 4),
    "long": lambda: _filled([[48, 2.6, 0], [0, 8.5, 1], [1.6, 0, 9]], [True] * 3, 250, [1, 8], 5),
    "slab": lambda: _filled([[18, 0, 0], [5.3, 16, 0], [0, 0, 11]], [True, True, False], 250, [78, 6, 8, 1], 6),
    "wire": lambda: _filled([[9.5, 0, 1.6], [0, 21, 0], [0, 0, 21]], [True, False, False], 200, [6, 1], 7),
    "cluster": lambda: _filled(np.diag([32.0, 32, 32]), [False] * 3, 300, [1, 6, 8], 8),
    "two atoms": lambda: _filled(np.diag([37.0, 37, 37]), [False] * 3, 2, [8, 6], 9),
    "an atom": lambda: (np.array([29], dtype=np.int32), np.array([[7.0, -3, 2]]),
                        np.array([[2.6, 0, 0], [0, 2.9, 0], [0.5, 0, 3.2]]), np.ones(3, dtype=bool)),
}
FORMS = {
    "bj": Dispersion(method="pbe"),
    "zero": Dispersion(method="pbe", damping="zero"),
    "bjm": Dispersion(method="pbe0", damping="bjm"),
    "d2": Dispersion(model="d2", method="pbe"),
    "short": Dispersion(method="b3lyp", cutoff={"cn": 8, "disp2": 14, "disp3": 8}),
}


def _evaluate(monkeypatch, config, structure, listed, **options):
    monkeypatch.setenv("TM_D3_LIST", str(int(listed)))
    numbers, positions, cell, pbc = structure
    context = config.create_context(numbers, device=0, **options)
    out = [context.evaluate(positions, cell, pbc.tolist(), True, True, True) for _ in range(2)]
    for key in ("energy", "forces", "virial", "node_energy"):
        assert np.array_equal(out[0][key], out[1][key]), key  # no result depends on the order of the threads
    assert listed or context.stats["capacity_edges"] == 0
    return out[0]


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("form", FORMS)
def test_pencils_match_the_list(form, cell, monkeypatch):
    structure = CELLS[cell]()
    if form == "d2" and max(structure[0]) > 54:
        pytest.skip("D2 ends with xenon")
    expected, actual = (_evaluate(monkeypatch, FORMS[form], structure, listed) for listed in (True, False))
    assert abs(actual["energy"] - expected["energy"]) <= 1e-12 * abs(expected["energy"])
    for key, least in (("forces", 1e-13), ("virial", 1e-13), ("node_energy", 1e-14)):
        most = np.abs(expected[key]).max()
        assert np.abs(actual[key] - expected[key]).max() <= 1e-11 * most + least, key
    assert np.abs(actual["forces"].sum(axis=0)).max() <= 1e-10


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("cell", ["cubic", "sharp angles", "left-handed", "slab", "cluster", "an atom"])
def test_pairs_in_single_precision(form, cell, monkeypatch):
    """The terms of the pairs in fp32 and their sums in fp64, by the context's option or TM_D3_FP32."""
    structure = CELLS[cell]()
    if form == "d2" and max(structure[0]) > 54:
        pytest.skip("D2 ends with xenon")
    expected = _evaluate(monkeypatch, FORMS[form], structure, False)
    actual = _evaluate(monkeypatch, FORMS[form], structure, False, single_pairs=True)
    for value, same in (("1", actual), ("0", expected)):
        monkeypatch.setenv("TM_D3_FP32", value)
        again = _evaluate(monkeypatch, FORMS[form], structure, False, single_pairs=value == "0")
        assert all(np.array_equal(again[key], same[key]) for key in ("energy", "forces", "virial", "node_energy"))
    assert abs(actual["energy"] - expected["energy"]) <= 1e-6 * abs(expected["energy"])
    for key, least in (("forces", 1e-9), ("virial", 1e-9), ("node_energy", 1e-10)):
        assert np.abs(actual[key] - expected[key]).max() <= 1e-5 * np.abs(expected[key]).max() + least, key
    if cell != "an atom":
        assert not np.array_equal(actual["forces"], expected["forces"])


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("cell", ["cubic", "sharp angles", "left-handed", "slab", "cluster", "an atom"])
def test_three_body_term_with_a_list_of_its_own(cell, single, monkeypatch):
    """Beside pencils the list ends at the cutoff of the three-body term and holds each pair of sites once."""
    numbers, positions, cell_vectors, pbc = CELLS[cell]()
    cutoff = {"cn": 8, "disp2": 14, "disp3": 8}
    config, pairs = (Dispersion(method="pbe", atm=atm, cutoff=cutoff) for atm in (True, False))
    monkeypatch.setenv("TM_D3_FP32", str(int(single)))
    contexts = []
    for listed in (False, True):
        monkeypatch.setenv("TM_D3_LIST", str(int(listed)))
        context = config.create_context(numbers, device=0)
        for x in (positions, positions + 0.1 * np.sin(5 * positions)):  # within the skin, so the list stays
            actual = context.evaluate(x, cell_vectors, pbc.tolist(), True, True, True)
            host, without = (c.create_context(numbers, device="cpu").evaluate(x, cell_vectors, pbc.tolist(), True, True, True)
                             for c in (config, pairs))
            for key in ("energy", "forces", "virial", "node_energy"):
                scale = np.abs(without[key]).max() + np.abs(host[key] - without[key]).max()
                np.testing.assert_allclose(actual[key], host[key], rtol=0, atol=(1e-5 if single else 1e-9) * scale + 1e-9, err_msg=key)
        assert context.stats["rebuilds"] == 1
        energy = context.evaluate(x, cell_vectors, pbc.tolist(), False, False, False)["energy"]
        assert abs(energy - actual["energy"]) <= 1e-12 * abs(energy) + 1e-12
        contexts.append(context)
    if cell != "an atom":
        assert contexts[0].stats["capacity_edges"] < 0.3 * contexts[1].stats["capacity_edges"]


@pytest.mark.parametrize("atm", [True, False])
@pytest.mark.parametrize("cell", ["cubic", "sharp angles", "left-handed", "slab", "cluster", "an atom"])
def test_d4_pairs_in_pencils(cell, atm, monkeypatch):
    """The pair term of D4 finds its sites in pencils too, so that the list ends with the coordination numbers."""
    numbers, positions, cell_vectors, pbc = CELLS[cell]()
    config = Dispersion(model="d4", method="pbe", atm=atm, cutoff={"cn": 14, "disp2": 19.9, "disp3": 8})  # (no image on them)
    edges = []
    for listed in (False, True):
        monkeypatch.setenv("TM_D3_LIST", str(int(listed)))
        context = config.create_context(numbers, device=0)
        for x in (positions, positions + 0.1 * np.sin(5 * positions)):  # within the skin, so the list stays
            actual, host = (c.evaluate(x, cell_vectors, pbc.tolist(), True, True, True)
                            for c in (context, config.create_context(numbers, device="cpu")))
            for key in ("energy", "forces", "virial", "node_energy"):
                np.testing.assert_allclose(actual[key], host[key], rtol=0, atol=1e-9 * (1 + np.abs(host[key]).max()), err_msg=key)
        assert context.stats["rebuilds"] == 1
        energy = context.evaluate(x, cell_vectors, pbc.tolist(), False, False, False)["energy"]
        assert abs(energy - actual["energy"]) <= 1e-12 * abs(energy) + 1e-12
        edges.append(context.stats["capacity_edges"])
    if cell not in ("an atom", "cluster"):
        assert edges[0] < 0.75 * edges[1]


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("model", ["d3", "d4"])
@pytest.mark.parametrize("cell", ["cubic", "sharp angles", "slab"])
def test_atoms_many_cells_away(cell, model, listed, monkeypatch):
    """Atoms that drifted out of the cell, each to another one, have the same results, also while the list stays."""
    numbers, positions, cell_vectors, pbc = CELLS[cell]()
    monkeypatch.setenv("TM_D3_LIST", str(int(listed)))
    config = Dispersion(model=model, method="pbe", atm=True, cutoff={"cn": 12, "disp2": 14, "disp3": 8})
    cells = np.random.default_rng(5).integers(-300, 301, positions.shape) * pbc
    near, far = (config.create_context(numbers, device=0) for _ in range(2))
    for step in range(3):
        x = positions + 0.05 * step * np.sin(5 * positions)
        expected, actual = (c.evaluate(y, cell_vectors, pbc.tolist(), True, True, True)
                            for c, y in ((near, x), (far, x + cells @ cell_vectors)))
        for key in ("energy", "forces", "virial", "node_energy"):
            np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-8 * (1 + np.abs(expected[key]).max()), err_msg=key)
    assert far.stats["rebuilds"] == near.stats["rebuilds"] == 1


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("model", ["d3", "d4"])
def test_three_body_term_of_dense_cells(model, single, monkeypatch):
    """Rows of thousands of sites, which are several pieces of work each. All of them add to the few atoms of the cell."""
    monkeypatch.setenv("TM_D3_FP32", str(int(single)))
    monkeypatch.delenv("TM_D3_LIST", raising=False)
    cell = 3.567 / 2 * np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])  # diamond, and 3C-SiC on its lattice
    positions = np.array([[0.0, 0, 0], [0.95, 0.85, 0.93]])
    for numbers in ([6, 6], [6, 14]):
        numbers = np.array(numbers, dtype=np.int32)
        device, host = (Dispersion(model=model, method="pbe", atm=True, cutoff={"disp2": 10.0}).create_context(numbers, device=d)
                        for d in (0, "cpu"))
        actual, expected = (c.evaluate(positions, cell, [True] * 3, True, True, True) for c in (device, host))
        for key in ("energy", "forces", "virial", "node_energy"):
            np.testing.assert_allclose(actual[key], expected[key], rtol=0, err_msg=key,
                                       atol=(1e-6 if single else 1e-11) * np.abs(expected[key]).max() + single * 2e-8)
        for wanted in ((False, False, False), (True, False, False), (False, False, True)):
            assert device.evaluate(positions, cell, [True] * 3, *wanted)["energy"] == actual["energy"]


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_forces_of_a_triangle_without_energy(model, monkeypatch):
    """The three-body energy of an isosceles triangle with the cosine (1 - sqrt(11 / 3)) / 2 is 0, in single precision often
    exactly, but its forces are not."""
    monkeypatch.setenv("TM_D3_FP32", "1")
    monkeypatch.delenv("TM_D3_LIST", raising=False)
    numbers, cell, cosine = np.array([8, 8, 8], dtype=np.int32), np.diag([50.0, 50, 50]), (1 - np.sqrt(11 / 3)) / 2
    with_term, without = (Dispersion(model=model, method="pbe", atm=atm) for atm in (True, False))
    exact = 0
    for k in range(120):
        half, side = (np.arccos(cosine) + (k % 11) * 1e-8) / 2, 4 + 0.005 * k
        positions = side * np.array([[0, 0, 0], [np.cos(half), np.sin(half), 0], [np.cos(half), -np.sin(half), 0]])
        device, host = ([c.create_context(numbers, device=d).evaluate(positions, cell, [False] * 3, True, False, False)
                         for c in (with_term, without)] for d in (0, "cpu"))
        actual, expected = (a["forces"] - b["forces"] for a, b in (device, host))
        exact += abs(float(device[0]["energy"] - device[1]["energy"])) < 1e-14  # eV; the next number is about 1e-12
        assert np.abs(actual - expected).max() <= 1e-4 * np.abs(expected).max() + 1e-15
    assert exact  # otherwise the cases are not those that the test is for


def test_sites_at_the_cutoff(monkeypatch):
    """Both ends of a pair agree on whether it is within the cutoff. Here images lie on it: 15 cells of 4 bohr."""
    bohr = 0.529177210903
    rng = np.random.default_rng(3)
    cell = np.diag([4.0, 7.5, 8.5]) * bohr
    numbers, positions = np.array([29, 8, 13], dtype=np.int32), rng.random((3, 3)) @ cell
    structure = numbers, positions, cell, np.ones(3, dtype=bool)
    actual = _evaluate(monkeypatch, FORMS["bj"], structure, False)
    assert np.abs(actual["forces"].sum(axis=0)).max() <= 1e-12 * max(1.0, np.abs(actual["forces"]).max())


def test_larger_cells_take_pencils_by_themselves(monkeypatch):
    """From 2,048 atoms, or from 512 with the three-body term, which has a short list. An MD-like sequence needs no state."""
    monkeypatch.delenv("TM_D3_LIST", raising=False)
    numbers, positions, cell, pbc = _filled(np.diag([30.0, 31, 32]), [True] * 3, 2100, [1, 1, 8], 11, least=1.0)
    config = Dispersion(method="pbe", cutoff={"cn": 9, "disp2": 14, "disp3": 6})
    context = config.create_context(numbers, device=0)
    host = config.create_context(numbers, device="cpu")
    for step in range(3):
        x = positions + 0.3 * step * np.sin(positions)
        actual, expected = (c.evaluate(x, cell, pbc.tolist(), True, True, True) for c in (context, host))
        for key in ("energy", "forces", "virial", "node_energy"):
            np.testing.assert_allclose(actual[key], expected[key], rtol=1e-9, atol=1e-11, err_msg=key)
    assert context.stats["capacity_edges"] == 0 and context.stats["evaluations"] == 3
    small = config.create_context(numbers[:2000], device=0)
    small.evaluate(positions[:2000], cell, pbc.tolist(), True, True, True)
    triples = Dispersion(method="pbe", atm=True, cutoff={"cn": 9, "disp2": 14, "disp3": 6})
    triples = triples.create_context(numbers, device=0)
    triples.evaluate(positions, cell, pbc.tolist(), True, True, True)
    assert 0 < triples.stats["capacity_edges"] < small.stats["capacity_edges"] / 4


@pytest.mark.parametrize("periodic", [True, False])
def test_geometries_without_a_result(periodic, monkeypatch):
    monkeypatch.setenv("TM_D3_LIST", "0")
    cell, pbc = np.diag([6.0, 6, 6]), [periodic] * 3
    good = np.array([[0.0, 0, 0], [1.6, 0, 0], [0.5, 1, 2]])
    context = FORMS["bj"].create_context([8, 8, 6], device=0)
    expected = context.evaluate(good, cell, pbc, True, True, True)
    bad = [([6.0 * periodic, 0, 0], "closer than"), ([np.nan, 0, 0], "finite"), ([0, np.inf, 0], "finite")]
    if periodic:
        bad.append(([1e12, 0, 0], "too far"))
    for site, match in bad:
        with pytest.raises((ValueError, RuntimeError), match=match):
            context.evaluate(np.vstack([good[:2], site]), cell, pbc, True, True, True)
        again = context.evaluate(good, cell, pbc, True, True, True)
        assert all(np.array_equal(again[key], expected[key]) for key in ("energy", "forces", "virial", "node_energy"))
