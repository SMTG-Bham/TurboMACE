"""Host-array calls on CUDA (W4 e2e-small): packed transfers (`TM_PACKED_IO`), the one-block small-system neighbour search
(`TM_NL_FUSE_SMALL`) and the ASE calculator's engine-owned skin-list path give the bits of the per-array, multi-kernel,
Cartesian-shift paths they replace."""

import numpy as np
import pytest
from ase.build import bulk, molecule

import turbomace._core as core

HAS_GPU = False
try:
    import torch

    HAS_GPU = bool(core.has_cuda and torch.cuda.is_available())
except ImportError:  # pragma: no cover
    pass

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not HAS_GPU, reason="needs a CUDA build and device")]


@pytest.fixture(scope="module", params=["fp64", "fp32"])
def model(request):
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    return load(export_model(make_model(seed=3)), device="cuda", precision=request.param)


def _structures():
    rng = np.random.default_rng(0)
    a = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    a.set_atomic_numbers(rng.choice([1, 6, 8], size=len(a)))
    a.rattle(0.1, seed=1)
    b = bulk("C", "diamond", a=3.57, cubic=True) * (3, 2, 2)
    b.set_atomic_numbers(rng.choice([1, 6, 8], size=len(b)))
    b.rattle(0.1, seed=2)
    mol = molecule("CH3CH2OH")  # not periodic
    return a, b, mol


def _same(x, y):
    assert x.keys() == y.keys()
    for k in x:
        np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)


@pytest.mark.parametrize("nl_threshold", [0, 10 ** 9])
def test_compute_packed_io_is_bit_identical(model, monkeypatch, nl_threshold):
    import turbomace.model as M

    monkeypatch.setattr(M, "_CUDA_NL_MIN_ATOMS", nl_threshold)
    a, b, mol = _structures()
    for atoms in (a, b, [a, b], [a, mol, b]):
        monkeypatch.setenv("TM_PACKED_IO", "1")
        got = model.compute(atoms)
        again = model.compute(atoms)  # buffers and the search preparation are reused
        monkeypatch.setenv("TM_PACKED_IO", "0")
        want = model.compute(atoms)
        _same(got, want)
        _same(again, want)


def test_small_search_matches_the_general_one(monkeypatch):
    from turbomace.neighbors import batched_neighbor_list

    a, b, mol = _structures()
    dev = torch.device("cuda")
    for atoms in ([a], [a, b], [mol], [mol, a]):
        pos = torch.as_tensor(np.concatenate([x.positions for x in atoms]), dtype=torch.float64, device=dev)
        cell = np.stack([x.cell.array for x in atoms]).astype(np.float64)
        pbc = np.stack([x.pbc for x in atoms])
        system = torch.as_tensor(np.repeat(np.arange(len(atoms)), [len(x) for x in atoms]), device=dev)
        out = []
        for fuse in ("1", "0"):
            monkeypatch.setenv("TM_NL_FUSE_SMALL", fuse)
            snd, rcv, _, sh = batched_neighbor_list(pos, cell, pbc, 5.0, system, len(atoms), compact=True,
                                                    trusted_system=True)
            out.append([t.cpu().numpy() for t in (snd, rcv, sh)])
        for x, y in zip(*out):
            np.testing.assert_array_equal(x, y)


def test_search_errors_survive_the_small_path():
    from turbomace.neighbors import batched_neighbor_list

    dev = torch.device("cuda")
    pos = torch.tensor([[0.0, 0, 0], [0.0, 0, 0], [1.0, 1, 1]], dtype=torch.float64, device=dev)
    system = torch.zeros(3, dtype=torch.int64, device=dev)
    cell = np.eye(3)[None] * 6.0
    with pytest.raises(RuntimeError, match="coincident"):
        batched_neighbor_list(pos, cell, np.ones((1, 3), bool), 3.0, system, 1, compact=True, trusted_system=True)
    pos[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite"):
        batched_neighbor_list(pos, cell, np.ones((1, 3), bool), 3.0, system, 1, compact=True, trusted_system=True)


def test_ase_owned_graph_path_matches_the_cartesian_path(model, monkeypatch):
    from turbomace.ase import TurboMACECalculator

    a, _, _ = _structures()
    fast, slow = TurboMACECalculator(model), TurboMACECalculator(model)
    x, y = a.copy(), a.copy()
    rng = np.random.default_rng(5)
    base = a.positions.copy()
    for step in range(10):  # small moves reuse the list, the large ones rebuild it
        d = rng.normal(scale=0.004 if step < 6 else 0.15, size=base.shape)
        x.positions = base + d
        y.positions = base + d
        if step == 3:  # a strain under the skin rule
            x.set_cell(x.cell * 1.001, scale_atoms=True)
            y.set_cell(y.cell * 1.001, scale_atoms=True)
        monkeypatch.setenv("TM_PACKED_IO", "1")
        fast.calculate(x, ["energy", "forces", "stress"])
        monkeypatch.setenv("TM_PACKED_IO", "0")
        slow.calculate(y, ["energy", "forces", "stress"])
        assert fast.neighbors.n_builds == slow.neighbors.n_builds
        for k in ("energy", "forces", "stress"):
            np.testing.assert_allclose(fast.results[k], slow.results[k], rtol=1e-12, atol=1e-12, err_msg=k)
