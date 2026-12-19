"""Check the shared Bessel spline refinement and its memory limit (#929)."""

import os
import re

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from turbomace import TurboMACEWarning, load
from turbomace.neighbors import build_graph

pytestmark = pytest.mark.cuda


def test_mp0_bessel_tail(monkeypatch, capfd):
    from ase import Atoms

    skip_unless_cuda()
    path = os.getenv("TM_REPEATED_MP0")
    if not path:
        pytest.skip("requires TM_REPEATED_MP0 medium")
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_TABLE_DEVICE", "1")
    monkeypatch.setenv("TM_CUDA_QUINTIC", "0")  # isolate the cubic grid and its exact fallback
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    # A near-cutoff shell repeats the same interpolation error at many sites.
    atoms = Atoms("BaTiO3", cell=4 * np.eye(3), pbc=True,
                  scaled_positions=[[0, 0, 0], [.5, .5, .5], [0, .5, .5],
                                    [.5, 0, .5], [.5, .5, 0]]) * 4
    atoms.positions += np.random.default_rng(553).uniform(-.003, .003, atoms.positions.shape)
    ref = load(path, device="cuda", precision="fp64", radial="exact")
    graph, *_ = build_graph([atoms], ref.r_max + .012, ref.species_of)
    oracle = ref.compute_graph(graph, forces=True, virial=True)

    def evaluate(precision, budget=None):
        capfd.readouterr()
        model = load(path, device="cuda", precision=precision, spline_mem_budget=budget)
        result = model.compute_graph(graph, forces=True, virial=True)
        log = capfd.readouterr().err
        match = re.search(r"1 pair tables x (\d+) intervals x 1792 cols", log)
        return result, int(match[1]) if match else None

    # The interpolation search uses fp64 in all three modes. Deterministic
    # execution keeps the original fp32 and mixed grids.
    _, original = evaluate("fp32")
    assert original
    _, mixed = evaluate("mixed")
    assert mixed == original
    result, count = evaluate("fp64")
    assert count and original < count <= original * 1.01
    assert np.max(abs(result["energy"] - oracle["energy"])) / len(atoms) < 5e-10
    assert np.max(abs(result["forces"] - oracle["forces"])) < 1e-6
    assert np.max(abs(result["dE_dstrain"] - oracle["dE_dstrain"])) / atoms.get_volume() < 1e-8
    row_bytes = 4 * 1792 * 8
    # Do not force exact MLP execution when the old table still fits.
    _, tight = evaluate("fp64", original * row_bytes)
    assert tight == original
    _, full = evaluate("fp64", count * row_bytes)
    assert full == count
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
        _, fallback = evaluate("fp64", original * row_bytes - 1)
    assert fallback is None

    # The ordinary mixed-precision path can refine the last eighth of the
    # cutoff. Keep the original tolerance, including the cell-normalised stress.
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    mixed_result, refined = evaluate("mixed")
    assert refined and original < refined <= original * 1.01
    assert np.max(abs(mixed_result["energy"] - oracle["energy"])) / len(atoms) < 5e-7
    assert np.max(abs(mixed_result["forces"] - oracle["forces"])) < 1e-5
    virial = mixed_result["dE_dstrain"] - oracle["dE_dstrain"]
    assert np.max(abs(virial)) / atoms.get_volume() < 5e-8
    _, tight_mixed = evaluate("mixed", original * row_bytes // 2)
    assert tight_mixed == original
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    _, restored = evaluate("mixed")
    assert restored == original
