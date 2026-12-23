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
    if nl_threshold:  # the host list for both (the packed call would search in the engine on SM100)
        monkeypatch.setenv("TM_NL_ENGINE", "0")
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
    counting 1 / _CUDA_NL_OPEN_FACTOR (there the host list is faster for longer). Below that SM100 takes the engine's
    own search (TM_NL_ENGINE) for periodic structures, and from _ENGINE_SEARCH_OPEN_ATOMS atoms for the others."""
    import torch
    import turbomace.model as M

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
             ([a, open64], False), ([a, open128], True), ([mol] * 20, False), ([mol] * 30, True),
             (mol, False), ([mol] * 7, False), (a[:20], False)]
    sm100 = torch.cuda.get_device_capability(0) == (10, 0)
    for atoms, gpu_list in cases:
        for engine in ("0", "1"):
            monkeypatch.setenv("TM_NL_ENGINE", engine)
            calls.clear()
            model.compute(atoms, stress=False, skin=0.0)
            structures = atoms if isinstance(atoms, list) else [atoms]
            own = sum(map(len, structures)) >= 64 or all(x.pbc.all() for x in structures)
            assert bool(calls) == (gpu_list or (engine == "1" and sm100 and own))
        assert M._cuda_gpu_list(atoms if isinstance(atoms, list) else [atoms]) == gpu_list


def test_host_extent_gives_the_device_search_edges(model, monkeypatch):
    """A structure with a non-periodic axis: the search takes the extent of the atoms from the caller's host positions,
    or from one kernel when the positions are on the device only, where that is exact, with the edges of the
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


def test_ase_fast_path_survives_slow_calls_on_the_same_list(model, monkeypatch):
    """Per-atom stresses or energies (the slow path: Cartesian edge arrays) between fast calls on one list: the engine
    rebuilds its graph at each switch instead of taking the other path's graph for its own (an illegal address before
    #762), and every call gives what the slow path alone gives. (One calculator's run at a time: calls of another
    calculator in between would make the engine rebuild anyway.)"""
    from turbomace.ase import TurboMACECalculator

    a, _, _ = _structures()
    # three fast calls on each list first (eager, capture, replay), then slow calls, then fast calls again
    extra = {4: ["stresses"], 5: ["energies"], 12: ["stresses"]}
    runs = {}
    for packed in ("1", "0"):  # the fast path where it applies, then the slow path for every call
        monkeypatch.setenv("TM_PACKED_IO", packed)
        calc, x = TurboMACECalculator(model), a.copy()
        rng = np.random.default_rng(11)
        out = []
        for step in range(16):
            if step % 8 == 0:  # a large move: a new list
                moved = a.positions + rng.normal(scale=0.2, size=a.positions.shape)
            x.positions = moved + rng.normal(scale=0.004, size=moved.shape)  # (small moves keep it)
            calc.calculate(x, ["energy", "forces", "stress"] + extra.get(step, []))
            out.append({k: np.copy(v) for k, v in calc.results.items()})
        runs[packed] = (calc.neighbors.n_builds, out)
    assert runs["1"][0] == runs["0"][0] == 2
    for got, want in zip(runs["1"][1], runs["0"][1]):
        assert got.keys() == want.keys()
        for k in got:
            np.testing.assert_allclose(got[k], want[k], rtol=1e-12, atol=1e-12, err_msg=k)


def test_ase_device_list_gives_the_bits_of_the_host_copy(model, monkeypatch):
    """The ASE calculator's GPU skin list goes to the engine as the search leaves it (#762); copied to the host and
    back (TM_ASE_DEVICE_LIST=0) it gives the same rebuilds and the same bits, also with the slow path's host arrays
    read from the device list (per-atom stresses) between fast calls."""
    from turbomace.ase import TurboMACECalculator

    a, _, _ = _structures()  # (identical-run mode, tests/conftest.py: equal inputs give equal bits)
    calcs = {}
    for flag in ("1", "0"):
        monkeypatch.setenv("TM_ASE_DEVICE_LIST", flag)
        calc, x = TurboMACECalculator(model), a.copy()
        rng = np.random.default_rng(7)
        base, out = a.positions.copy(), []
        for step in range(12):  # small moves reuse the list, the large ones rebuild it
            x.positions = base + rng.normal(scale=0.004 if step % 4 else 0.2, size=base.shape)
            props = ["energy", "forces", "stress"] + (["stresses"] if step == 5 else [])
            calc.calculate(x, props)
            out.append({k: np.copy(v) for k, v in calc.results.items()})
        assert ("dev" in calc.neighbors._ref) == (flag == "1")
        calcs[flag] = (calc.neighbors.n_builds, out)
    assert calcs["1"][0] == calcs["0"][0] > 2
    for got, want in zip(calcs["1"][1], calcs["0"][1]):
        _same(got, want)


@pytest.mark.parametrize("embedding", [False, True])
def test_ase_fast_path_launch_gives_the_bits_of_compute_torch(model, monkeypatch, embedding):
    """The ASE fast path launches the engine without compute_torch's argument checks (#749). Sent through
    compute_torch instead (the route of buffers on another device), the same calls give the same bits; also with a
    joint embedding (total charge and spin from atoms.info)."""
    from turbomace.ase import TurboMACECalculator

    if embedding:
        from support.helpers import make_model
        from turbomace import load
        from turbomace.export.mace_export import export_model

        model = load(export_model(make_model(seed=3, embedding=True)), device="cuda", precision="fp32")
    a, _, _ = _structures()
    if embedding:
        a.info.update(total_charge=1, total_spin=2.0)
    trusted, checked = TurboMACECalculator(model), TurboMACECalculator(model)
    x, y = a.copy(), a.copy()
    calls = []
    compute_torch = model.compute_torch
    monkeypatch.setattr(model, "compute_torch", lambda *args, **kw: calls.append(1) or compute_torch(*args, **kw))
    route, index = {"checked": False}, model._cuda_index
    # not the buffers' device: the call goes through compute_torch
    monkeypatch.setattr(model, "_cuda_index", lambda: -1 if route["checked"] else index())
    rng = np.random.default_rng(7)
    base = a.positions.copy()
    for step in range(8):  # list reuse, a strain under the skin rule, then rebuilds
        d = rng.normal(scale=0.004 if step < 5 else 0.15, size=base.shape)
        x.positions = y.positions = base + d
        if step == 2:
            x.set_cell(x.cell * 1.001, scale_atoms=True)
            y.set_cell(y.cell * 1.001, scale_atoms=True)
        if embedding and step == 4:
            x.info["total_charge"] = y.info["total_charge"] = -2
        route["checked"] = False
        trusted.calculate(x, ["energy", "forces", "stress"])
        assert not calls
        route["checked"] = True
        checked.calculate(y, ["energy", "forces", "stress"])
        assert len(calls) == 1
        calls.clear()
        for k in ("energy", "forces", "stress"):
            np.testing.assert_array_equal(trusted.results[k], checked.results[k], err_msg=k)


def test_ase_launch_first_gives_the_bits_of_snapshot_first(model, monkeypatch):
    """The ASE fast path launches the engine before it copies the atoms and reads the results back after
    (TM_ASE_LAUNCH_FIRST); the copy-first order gives the same bits, the same list builds and the same snapshot."""
    from turbomace.ase import TurboMACECalculator

    a, _, _ = _structures()
    first, later = TurboMACECalculator(model), TurboMACECalculator(model)
    x, y = a.copy(), a.copy()
    rng = np.random.default_rng(11)
    base = a.positions.copy()
    for step in range(10):  # list reuse, a strain under the skin rule, rebuilds
        d = rng.normal(scale=0.004 if step < 6 else 0.15, size=base.shape)
        x.positions = y.positions = base + d
        if step == 3:
            x.set_cell(x.cell * 1.001, scale_atoms=True)
            y.set_cell(y.cell * 1.001, scale_atoms=True)
        monkeypatch.setenv("TM_ASE_LAUNCH_FIRST", "1")
        first.calculate(x, ["energy", "forces", "stress"])
        monkeypatch.setenv("TM_ASE_LAUNCH_FIRST", "0")
        later.calculate(y, ["energy", "forces", "stress"])
        assert first.neighbors.n_builds == later.neighbors.n_builds
        assert first.atoms is not x and np.array_equal(first.atoms.positions, x.positions)
        assert np.array_equal(first.atoms.cell.array, x.cell.array)
        for k in ("energy", "forces", "stress"):
            np.testing.assert_array_equal(first.results[k], later.results[k], err_msg=k)


def test_ase_calculators_sharing_a_model_alternate(model):
    """Two ASE calculators on one model (a crystal with stress, a molecule without) called in turn replace each
    other's prepared graph and staging layout; each gets the bits of its calls alone."""
    from turbomace.ase import TurboMACECalculator

    a, b, mol = _structures()

    def run(structs, steps=4):
        calcs = [TurboMACECalculator(model) for _ in structs]
        out = [[] for _ in structs]
        for k in range(steps):
            for i, (s, c) in enumerate(zip(structs, calcs)):
                x = s.copy()
                x.positions = s.positions + 0.001 * k
                c.calculate(x, ["energy", "forces", "stress"])
                out[i].append({k: np.array(v) for k, v in c.results.items()})
        return out

    alone = [run([s])[0] for s in (a, mol, b)]
    together = run([a, mol, b])
    for want, got in zip(alone, together):
        for w, g in zip(want, got):
            assert w.keys() == g.keys()
            for k in w:
                np.testing.assert_array_equal(w[k], g[k], err_msg=k)
