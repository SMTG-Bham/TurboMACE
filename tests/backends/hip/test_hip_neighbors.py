"""Device list acceptance on ROCm. Run separately on wave32 and wave64."""
import numpy as np
import pytest

pytestmark = pytest.mark.hip


@pytest.fixture
def rocm_search():
    torch = pytest.importorskip("torch")
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        pytest.skip("neighbour search requires an AMD GPU and ROCm PyTorch")
    from turbomace import _hip_backend, neighbors

    assert _hip_backend.load_backend().has_experimental_neighbors
    return torch, neighbors.hip_neighbor_list


@pytest.mark.parametrize("radius", [0.4, 1.7, 3.7])
def test_mixed_systems_and_owned_buffers(rocm_search, radius):
    from ase import Atoms
    from turbomace.neighbors import _single_nl, batched_neighbor_list

    torch, search = rocm_search
    cells = np.array([[[3., .7, .1], [0., 2.6, .2], [0., 0., 3.1]],
                      [[2.5, 0., .2], [.4, 2.9, 0.], [0., 0., 0.]], np.zeros((3, 3))])
    pbc = [[1, 1, 1], [1, 1, 0], [0, 0, 0]]
    x = np.random.default_rng(42).uniform(-5., 5., (33, 3))
    systems = np.arange(len(x)) % 3
    reference = []
    for k in range(3):
        ids = np.flatnonzero(systems == k)
        atoms = Atoms(numbers=[1] * len(ids), positions=x[ids], cell=cells[k], pbc=pbc[k])
        i, j, shifts = _single_nl(atoms, radius, "native", images=True)
        reference.extend(zip(ids[i], ids[j], map(tuple, shifts)))

    def run():
        return search(torch.as_tensor(x, device="cuda"), cells, pbc, radius, torch.as_tensor(systems, device="cuda"))

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        mapping, system, image = run()
        repeat = run()
        retained = {}
        src, dst, edge_sys, shift = batched_neighbor_list(
            torch.as_tensor(x, device="cuda"), cells, pbc, radius, torch.as_tensor(systems, device="cuda"),
            3, compact=True, cells=retained)
    stream.synchronize()
    for a, b in zip((mapping, system, image), repeat):
        assert a.is_cuda and a.dtype == torch.int64 and torch.equal(a, b)
    assert torch.equal(torch.stack((src, dst)).long(), mapping)
    assert torch.equal(edge_sys.long(), system)
    assert torch.equal(shift.long(), image)
    assert all(retained[k].is_cuda for k in ("order", "bin_id", "tab", "bin_start", "wrap", "xw", "positions"))
    i, j = mapping.cpu().numpy()
    np.testing.assert_array_equal(system.cpu().numpy(), systems[i])
    assert sorted(zip(i, j, map(tuple, image.cpu().numpy()))) == sorted(reference)


def test_cutoff_and_invalid_geometry_recovery(rocm_search):
    torch, search = rocm_search
    pos = torch.tensor([[0., 0., 0.], [1., 0., 0.]], device="cuda", dtype=torch.float64)
    cells = np.eye(3) * 4
    index = torch.zeros(2, device="cuda", dtype=torch.int64)

    def run():
        return search(pos, cells, [True] * 3, 1., index)[0]

    assert run().shape == (2, 0)
    for value, message in ((0., "coincident"), (float("inf"), "nonfinite"), (2.**40, "wrap count")):
        pos[1, 0] = value
        with pytest.raises(RuntimeError, match=message):
            run()
    pos[1, 0] = np.nextafter(1., 0.).item()
    index[1] = 1
    with pytest.raises(ValueError, match="system_idx"):
        run()
    index[1] = 0
    assert run().shape == (2, 2)


@pytest.mark.parametrize("mode", ["resident", "rebuild", "reuse"])
def test_measured_search_and_rebuild_counts(rocm_search, mode):
    from argparse import Namespace
    from bench.hip_neighbors import benchmark

    torch, _ = rocm_search
    args = Namespace(device=torch.cuda.current_device(), backend="hip", mode=mode,
                     repeat=2, cutoff=5.0, samples=3)
    report = benchmark(args)
    assert report["timed_searches"] == (0 if mode == "reuse" else args.samples)
    assert min(report["verified_edge_counts"]) > 0
    assert report["torch_device_bytes"]["peak_increase"] >= 0
