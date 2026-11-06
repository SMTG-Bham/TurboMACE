"""One TurboMACE model (one engine) can serve the ASE calculator, torch-sim and the native batch API at once.

The engine reuses its cached neighbour graph while the caller's graph version is unchanged, so every front
end must draw its versions from one process-wide counter; with separate counters two front ends evaluating
same-sized systems could present the same version and be handed each other's stale topology.
"""

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def prog():
    return export_model(make_model())


def _same_size_systems():
    """Two systems with the same atom, edge and system counts but different species per atom: the engine's
    cached node ordering (atoms are sorted by element) is wrong for the other one."""
    a = sample_structures()[0]
    b = a.copy()
    b.set_atomic_numbers(a.get_atomic_numbers()[::-1])
    assert not np.array_equal(a.get_atomic_numbers(), b.get_atomic_numbers())
    return a, b


def test_ase_calculator_native_batch_and_torchsim_share_one_engine(prog):
    ts = pytest.importorskip("torch_sim")
    import torch
    from turbomace.torchsim import TorchSimModel

    a, b = _same_size_systems()
    shared = load(prog)
    ref_a = load(prog).compute([a])  # each reference gets a fresh engine
    ref_b = load(prog).compute([b])

    calc = TurboMACECalculator(shared)
    a1 = a.copy()
    a1.calc = calc
    f_a = a1.get_forces()                                         # ASE: version 1, system a
    st = ts.io.atoms_to_state([b.copy()], device=torch.device("cpu"), dtype=torch.float64)
    out_b = TorchSimModel(shared)(st)                              # torch-sim: system b, same N, same S
    nat_b = shared.compute([b])                                    # native batch API: system b
    nat_a = shared.compute([a])                                    # and back to system a
    f_a_again = a1.get_forces()                                    # cached ASE result must still be a's

    np.testing.assert_allclose(f_a, ref_a["forces"], atol=1e-9)
    np.testing.assert_allclose(out_b["forces"].numpy(), ref_b["forces"], atol=1e-9)
    np.testing.assert_allclose(nat_b["forces"], ref_b["forces"], atol=1e-9)
    np.testing.assert_allclose(nat_a["forces"], ref_a["forces"], atol=1e-9)
    np.testing.assert_allclose(f_a_again, ref_a["forces"], atol=1e-9)


def test_two_ase_calculators_share_one_engine(prog):
    a, b = _same_size_systems()
    shared = load(prog)
    ref = {"a": load(prog).compute([a])["forces"], "b": load(prog).compute([b])["forces"]}
    at_a, at_b = a.copy(), b.copy()
    at_a.calc, at_b.calc = TurboMACECalculator(shared), TurboMACECalculator(shared)
    for _ in range(2):  # interleave: each calculator's graph must survive the other's evaluations
        np.testing.assert_allclose(at_a.get_forces(), ref["a"], atol=1e-9)
        np.testing.assert_allclose(at_b.get_forces(), ref["b"], atol=1e-9)
        at_a.rattle(0.0), at_b.rattle(0.0)
        at_a.positions = a.positions + 1e-3 * np.random.default_rng(1).normal(size=a.positions.shape)
        at_b.positions = b.positions + 1e-3 * np.random.default_rng(2).normal(size=b.positions.shape)
        ref = {"a": load(prog).compute([at_a])["forces"], "b": load(prog).compute([at_b])["forces"]}
