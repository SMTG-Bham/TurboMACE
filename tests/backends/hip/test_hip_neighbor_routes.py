"""Public neighbour-list formats and device selection with host-resident test buffers."""
from contextlib import contextmanager

from ase import Atoms
import numpy as np
import pytest
import torch

from turbomace import _hip_backend, neighbors


def test_hip_requires_runtime_and_model(monkeypatch):
    from pathlib import Path
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    model = load(Path(__file__).resolve().parents[3] / "python/turbomace_doctor/data/doctor.tmace", device="cpu")
    with pytest.raises(ValueError, match="requires a HIP model"):
        TurboMACECalculator(model, neighbor_backend="hip")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    with pytest.raises(RuntimeError, match="ROCm PyTorch"):
        _hip_backend.check_tensor_runtime(None, torch, 0)


def test_ase_images_keep_integer_shifts_and_selected_card(monkeypatch):
    atoms = Atoms("HO", positions=[[.1, 0., 0.], [3.8, 0., 0.]], cell=[4, 5, 6], pbc=True)
    expected = neighbors._single_nl(atoms, .5, "native", images=True)
    assert len(expected[0]) == 2 and np.any(expected[2])
    active, seen = [], []

    @contextmanager
    def card(index):
        active.append(index)
        try:
            yield
        finally:
            active.pop()

    def search(structure, cutoff):
        assert structure is atoms and cutoff == .5
        seen.append(active[-1])
        return tuple(torch.tensor(v, dtype=torch.int32) for v in expected)

    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "device", card)
    monkeypatch.setattr(neighbors, "_cuda_nl_device", search)
    image = neighbors._single_nl(atoms, .5, "hip", images=True, hip_device=1)
    ordinary = neighbors._single_nl(atoms, .5, "hip")
    assert seen == [1, 3] and not active
    assert [a.dtype for a in image] == [np.int32] * 3
    assert [a.dtype for a in ordinary] == [np.int64, np.int64, np.float64]
    for i in range(3):
        np.testing.assert_array_equal(image[i], expected[i])
        np.testing.assert_array_equal(ordinary[i], expected[i])


@pytest.mark.parametrize("self_interaction", [False, True])
def test_hip_public_and_batched_formats(monkeypatch, self_interaction):
    class Resident(torch.Tensor):
        # Only dispatch sees a device tensor. The paired native boundaries
        # below take and return ordinary CPU tensors.
        is_cuda = True
        device = torch.device("cuda:2")

    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    x = torch.zeros((4, 3), dtype=torch.float64)
    systems = torch.tensor([1, 0, 1, 0])
    cells = torch.eye(3).repeat(2, 1, 1)
    pbc = torch.ones((2, 3), dtype=torch.bool)
    resident = x.as_subclass(Resident)
    calls = []

    def inputs(pos, cell, periodic, idx):
        assert pos is resident and cell is cells and periodic is pbc and idx is systems
        return x, cell.numpy(), periodic.numpy(), idx

    def core(pos, cell, periodic, cutoff, idx, include_self):
        assert pos is x and cutoff == .8 and idx is systems
        calls.append(include_self)
        return (torch.tensor([0, 3, 2], dtype=torch.int32), torch.tensor([2, 1, 0], dtype=torch.int32),
                torch.tensor([[1, 0, 0], [0, -1, 0], [-1, 0, 0]], dtype=torch.int32))

    monkeypatch.setattr(neighbors, "_cuda_nl_args", inputs)
    monkeypatch.setattr(neighbors, "_cuda_nl_core", core)
    monkeypatch.setattr(neighbors, "cuda_neighbor_list", lambda *args: pytest.fail("selected NVIDIA search"))
    mapping, batch, images = neighbors.hip_neighbor_list(resident, cells, pbc, .8, systems, self_interaction)
    assert mapping.dtype == batch.dtype == images.dtype == torch.int64
    assert mapping.tolist() == [[0, 3, 2], [2, 1, 0]]
    assert batch.tolist() == [1, 0, 1]
    src, dst, edge_system, shifts = neighbors.batched_neighbor_list(resident, cells, pbc, .8, systems, 2)
    assert calls == [self_interaction, False]
    assert src.dtype == dst.dtype == torch.int32 and shifts.dtype == torch.float64
    torch.testing.assert_close(torch.stack((src, dst)), mapping.int())
    torch.testing.assert_close(edge_system, batch)
    torch.testing.assert_close(shifts, images.double())
