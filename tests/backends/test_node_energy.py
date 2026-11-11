"""Atomic energies retain input order and sum correctly through public APIs."""

import numpy as np
import pytest
import torch

from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph


@pytest.fixture(scope="module")
def model_and_reference():
    from mace.calculators import MACECalculator

    model = make_model()
    return (load(export_model(model), radial="exact"),
            MACECalculator(models=[model], device="cpu", default_dtype="float64"))


@pytest.mark.parametrize("derivatives", [False, True])
def test_atomic_energies_match_mace_across_apis(model_and_reference, derivatives):
    tm, oracle = model_and_reference
    # Ragged, reordered systems with mixed species exercise native sorting.
    structures = sample_structures()[::-1]
    expected = []
    for atoms in structures:
        atoms.calc = oracle
        expected.append(atoms.get_potential_energies())
    expected = np.concatenate(expected)
    graph, _, _ = build_graph(structures, tm.r_max, tm.species_of)
    tensor = lambda a, dtype: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype)
    results = [
        tm.compute(structures, forces=derivatives, stress=derivatives, node_energy=True),
        tm.compute_graph(graph, forces=derivatives, virial=derivatives, node_energy=True),
        tm.compute_torch(
            tensor(graph.positions, torch.float64), tensor(graph.species, torch.int32),
            tensor(graph.system, torch.int32), tensor(graph.sender, torch.int32),
            tensor(graph.receiver, torch.int32), tensor(graph.shifts, torch.float64),
            graph.n_systems, forces=derivatives, virial=derivatives, node_energy=True),
    ]
    for result in results:
        atomic = np.asarray(result["node_energy"])
        np.testing.assert_allclose(atomic, expected, rtol=0, atol=1e-10)
        totals = np.bincount(graph.system, weights=atomic, minlength=graph.n_systems)
        np.testing.assert_allclose(totals, result["energy"], rtol=0, atol=1e-12)
    single = tm.compute(structures[0], node_energy=True)
    np.testing.assert_allclose(single["node_energy"], expected[:len(structures[0])],
                               rtol=0, atol=1e-10)
    assert "node_energy" not in tm.compute(structures[0])


def test_compute_accepts_any_iterable_of_structures(model_and_reference):
    tm, _ = model_and_reference
    structures = sample_structures()
    expected = tm.compute(structures, node_energy=True)
    for batch in (tuple(structures), iter(structures), (a for a in structures)):
        got = tm.compute(batch, node_energy=True)
        assert got["energy"].shape == (len(structures),)
        for k in expected:
            np.testing.assert_array_equal(got[k], expected[k])
