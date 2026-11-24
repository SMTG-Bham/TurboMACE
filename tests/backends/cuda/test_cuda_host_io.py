"""Host-array calls on CUDA (W4 e2e-small): packed transfers (`TM_PACKED_IO`), the one-block small-system neighbour search
(`TM_NL_FUSE_SMALL`) and the ASE calculator's engine-owned skin-list path give the bits of the per-array, multi-kernel,
Cartesian-shift paths they replace."""

import numpy as np
import pytest
import torch
from ase.build import bulk, molecule

import turbomace._core as core
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(scope="module", params=["fp32"])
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


def test_compute_picks_the_list_by_size_and_periodicity(model, monkeypatch):
    """compute() takes the GPU list from _CUDA_NL_MIN_ATOMS atoms, the atoms of a structure with a non-periodic axis
    counting 1 / _CUDA_NL_OPEN_FACTOR (#104: there the host list is faster for longer). TM_NL_EDGES=0: the rule by
    atoms alone (periodic cells by their expected edges: test_compute_picks_the_list_by_expected_edges)."""
    import turbomace.model as M

    monkeypatch.setenv("TM_NL_EDGES", "0")

    assert (M._CUDA_NL_MIN_ATOMS, M._CUDA_NL_OPEN_FACTOR) == (128, 2)
    a, _, mol = _structures()  # 64 atoms, periodic; a 9-atom molecule
    bulk128, bulk256 = a * (2, 1, 1), a * (2, 2, 1)
    open64, open128, open256 = a.copy(), bulk128.copy(), bulk256.copy()
    open64.pbc = open128.pbc = False
    open256.pbc = (True, True, False)
    calls = []
    orig = M.TurboMACE._compute_cuda

    def spy(self, *args, **kwargs):
        calls.append(1)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(M.TurboMACE, "_compute_cuda", spy)
    cases = [(a, False), (bulk128, True), (open128, False), (open256, True), ([a, a], True), ([bulk128, mol], True),
             ([a, open64], False), ([a, open128], True), ([mol] * 20, False), ([mol] * 30, True)]
    for atoms, gpu_list in cases:
        calls.clear()
        model.compute(atoms, stress=False)
        assert bool(calls) == gpu_list
        assert M._cuda_gpu_list(atoms if isinstance(atoms, list) else [atoms]) == gpu_list


def test_compute_picks_the_list_by_expected_edges(model, monkeypatch):
    """#502: a periodic cell counts by its expected edges N^2 / V * 4/3 pi r_max^3 at _CUDA_NL_MIN_EDGES / 128 per
    atom (the lists cross near 7000 edges): dense small cells take the GPU list, sparse ones the host list longer;
    open structures count by their atoms as before."""
    import numpy as np
    from ase.build import bulk

    import turbomace.model as M

    monkeypatch.delenv("TM_NL_EDGES", raising=False)
    assert M._CUDA_NL_MIN_EDGES == 7000
    r = 6.0
    sto = bulk("Cu", "fcc", a=3.6, cubic=True)  # 4 atoms in 46.7 A^3: 4/3 pi 6^3 / 11.66 = 77.6 neighbours per atom
    per_atom = 4 / sto.get_volume() * 4 / 3 * np.pi * r ** 3

    def edges_of(n):
        return n * per_atom

    for rep, want in (((3, 3, 2), edges_of(72) >= 7000), ((3, 3, 3), True), ((2, 2, 2), False)):
        at = sto * rep
        assert M._cuda_gpu_list([at], r) == want, (len(at), edges_of(len(at)))
    assert not M._cuda_gpu_list([sto * (3, 3, 3)], 3.0)  # a short cutoff: 8x fewer edges
    loose = bulk("Cu", "fcc", a=7.2, cubic=True) * (4, 4, 4)  # 256 atoms at 1/8 of the density: ~2500 edges
    assert not M._cuda_gpu_list([loose], r)
    assert M._cuda_gpu_list([loose], r) != M._cuda_gpu_list([loose], None)  # by atoms it would take the GPU list
    big = bulk("Cu", "fcc", a=20.0) * (11, 10, 10)  # 1100 atoms: the GPU list whatever the density
    assert M._cuda_gpu_list([big], r)
    mol = sto.copy()
    mol.pbc = False
    assert M._cuda_gpu_list([mol * (4, 4, 4)], r) == M._cuda_gpu_list([mol * (4, 4, 4)], None)  # open: by atoms
    monkeypatch.setenv("TM_NL_EDGES", "0")
    assert M._cuda_gpu_list([sto * (3, 3, 2)], r) is False  # 72 atoms: under 128
    calls = []
    orig = M.TurboMACE._compute_cuda

    def spy(self, *args, **kwargs):
        calls.append(1)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(M.TurboMACE, "_compute_cuda", spy)
    monkeypatch.delenv("TM_NL_EDGES")
    dense = bulk("C", "diamond", a=3.57, cubic=True) * (3, 3, 2)  # 144 atoms... (and a model's own cutoff)
    model.compute(dense, stress=False)
    assert bool(calls) == M._cuda_gpu_list([dense], model.r_max)


def test_host_extent_gives_the_device_search_edges(model, monkeypatch):
    """A structure with a non-periodic axis: the search takes the extent of the atoms from the caller's host positions,
    or from one kernel when the positions are on the device only, where that is exact (#104), with the edges of the
    torch read bit for bit; a tilted slab keeps the torch read."""
    import turbomace.model as M
    import turbomace.neighbors as nb

    a, b, mol = _structures()
    slab = a.copy()
    slab.pbc = (True, True, False)
    slab.center(vacuum=4.0, axis=2)
    tilted = slab.copy()  # the non-periodic coordinate mixes x and z: not a single product
    cell = tilted.cell.array.copy()
    cell[0] += [0.0, 0.0, 0.5]
    tilted.set_cell(cell)
    cluster = b.copy()
    cluster.pbc = False
    seen = []
    orig = nb._host_extent

    def spy(*args):
        res = orig(*args)
        seen.append(res is not None)
        return res

    monkeypatch.setattr(nb, "_host_extent", spy)
    kernel_calls = []
    kernel = core.nl_extent

    def kernel_spy(*args):
        kernel_calls.append(1)
        return kernel(*args)

    monkeypatch.setattr(core, "nl_extent", kernel_spy)
    dev = torch.device("cuda")
    cases = [([mol], True), ([cluster], True), ([slab], True), ([tilted], False), ([mol, a, slab], True),
             ([cluster, tilted], False)]
    for atoms, on_host in cases:
        pos_h = np.ascontiguousarray(np.concatenate([x.positions for x in atoms]), dtype=np.float64)
        counts = np.array([len(x) for x in atoms])
        pos = torch.as_tensor(pos_h, device=dev)
        cells = np.stack([x.cell.array for x in atoms]).astype(np.float64)
        pbc = np.stack([x.pbc for x in atoms])
        system = torch.as_tensor(np.repeat(np.arange(len(atoms)), counts), device=dev)
        out = []
        for host in ("1", "0"):
            monkeypatch.setenv("TM_NL_HOST_EXTENT", host)
            seen.clear()
            snd, rcv, _, sh = nb.batched_neighbor_list(pos, cells, pbc, 5.0, system, len(atoms), compact=True,
                                                       trusted_system=True, host_extent=(pos_h, counts))
            assert seen == [on_host and host == "1"]
            out.append([t.cpu().numpy() for t in (snd, rcv, sh)])
        assert len(out[0][0]) > 0
        for x, y in zip(*out):
            np.testing.assert_array_equal(x, y)
        # positions known on the device only (the drivers' rebuilds): one kernel reads the extent where that is
        # exact, the torch chain otherwise; the same edges again
        for use_kernel in ("1", "0"):
            monkeypatch.setenv("TM_NL_EXTENT_KERNEL", use_kernel)
            kernel_calls.clear()
            snd, rcv, _, sh = nb.batched_neighbor_list(pos, cells, pbc, 5.0, system, len(atoms), compact=True,
                                                       trusted_system=True)
            assert bool(kernel_calls) == (on_host and use_kernel == "1")
            for x, y in zip([t.cpu().numpy() for t in (snd, rcv, sh)], out[0]):
                np.testing.assert_array_equal(x, y)
    monkeypatch.setattr(M, "_CUDA_NL_MIN_ATOMS", 0)  # compute() passes its host positions to the search
    for atoms in (mol, cluster, slab, [mol, a, slab]):
        monkeypatch.setenv("TM_NL_HOST_EXTENT", "1")
        got = model.compute(atoms, stress=False)
        monkeypatch.setenv("TM_NL_HOST_EXTENT", "0")
        _same(got, model.compute(atoms, stress=False))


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
