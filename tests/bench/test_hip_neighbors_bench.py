import numpy as np
import pytest

from bench import hip_neighbors as bench


@pytest.mark.parametrize("mode,builds", [("rebuild", 3), ("reuse", 0)])
@pytest.mark.parametrize("backend", ["native", "hip"])
def test_skin_motion_and_selected_device(monkeypatch, mode, builds, backend):
    from ase.build import bulk
    from turbomace import neighbors

    seen = []

    def mock_search(atoms, cutoff, *, images, device):
        seen.append((device, cutoff, images))
        return neighbors._single_nl(atoms, cutoff, "native", images=images)

    monkeypatch.setattr(neighbors, "_hip_nl_numpy", mock_search)
    atoms = bulk("Si", cubic=True)
    work = bench.skin_workload(atoms, 3.0, mode, backend, 2)
    report = bench.measure(atoms, 3.0, mode, 3, *work, None)
    assert report["timed_searches"] == builds
    assert len(report["timing"]["samples_seconds"]) == 3
    assert report["torch_device_bytes"] == {}
    assert report["verified_edge_counts"] == [32, 32]
    expected = 7 if mode == "rebuild" else 1
    assert seen == ([(2, 3.5, True)] * expected if backend == "hip" else [])


def test_resident_oracle_rejects_wrong_image_and_system():
    torch = pytest.importorskip("torch")
    from ase.build import bulk
    from turbomace.neighbors import _single_nl

    atoms = bulk("Si", cubic=True)
    i, j, shifts = _single_nl(atoms, 3.0, "native", images=True)
    mapping = torch.tensor(np.stack([i, j]))
    systems = torch.zeros(len(i), dtype=torch.long)
    image = torch.tensor(shifts)
    result = mapping, systems, image
    assert bench.check_result(atoms, 3.0, "resident", result) == 32
    systems[0] = 1
    with pytest.raises(ValueError, match="system"):
        bench.check_result(atoms, 3.0, "resident", result)
    systems.zero_()
    image[0, 1] += 1
    with pytest.raises(AssertionError):
        bench.check_result(atoms, 3.0, "resident", result)
