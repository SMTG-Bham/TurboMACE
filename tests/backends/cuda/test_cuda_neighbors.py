"""GPU cell-list neighbour search (cuda_neighbor_list): agreement with the CPU list."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk

from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

from support.helpers import make_model, sample_structures  # noqa: E402
from turbomace import load  # noqa: E402
from turbomace.ase import TurboMACECalculator  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402
from turbomace.neighbors import SkinGraphBuilder, _single_nl, cuda_neighbor_list  # noqa: E402

DEV = torch.device("cuda")


def gpu_pairs(positions, cell, pbc, cutoff, sysidx, **kw):
    m, sm, sh = cuda_neighbor_list(torch.as_tensor(positions, device=DEV), torch.as_tensor(cell, device=DEV),
                                   torch.as_tensor(pbc, device=DEV), cutoff,
                                   torch.as_tensor(sysidx, device=DEV), **kw)
    m, sm, sh = m.cpu().numpy(), sm.cpu().numpy(), sh.cpu().numpy()
    assert m.dtype == np.int64 and sm.dtype == np.int64 and sh.dtype == np.int64
    assert m.shape == (2, len(sm)) and sh.shape == (len(sm), 3)
    return set(zip(m[0].tolist(), m[1].tolist(), map(tuple, sh.tolist()))), len(sm)


def cpu_pairs(atoms_list, cutoff, index_lists=None, self_interaction=False):
    """Pairs of several systems from the native CPU list, as global (i, j, S) tuples."""
    out, off = set(), 0
    for k, at in enumerate(atoms_list):
        i, j, S = _single_nl(at, cutoff, "native")
        ids = np.arange(len(at)) + off if index_lists is None else np.asarray(index_lists[k])
        out |= set(zip(ids[i].tolist(), ids[j].tolist(), map(tuple, np.rint(S).astype(np.int64).tolist())))
        if self_interaction:
            out |= {(int(a), int(a), (0, 0, 0)) for a in ids}
        off += len(at)
    return out


def single(atoms, cutoff, **kw):
    return gpu_pairs(atoms.positions, atoms.cell.array, atoms.pbc, cutoff, np.zeros(len(atoms), dtype=np.int64), **kw)


def rattled(at, amp=0.1, seed=0):
    at = at.copy()
    at.rattle(amp, seed=seed)
    return at


CASES = {
    "cubic": lambda: rattled(bulk("Cu", cubic=True) * (3, 3, 3)),
    "triclinic": lambda: Atoms("H64", positions=np.random.default_rng(1).uniform(0, 1, (64, 3))
                               @ np.array([[7.0, 0, 0], [2.0, 6.5, 0], [1.0, 1.5, 8.0]]),
                               cell=[[7.0, 0, 0], [2.0, 6.5, 0], [1.0, 1.5, 8.0]], pbc=True),
    "cell_shorter_than_cutoff": lambda: rattled(bulk("Cu", cubic=True), 0.05),  # 3.6 A cell, many images
    "partial_pbc": lambda: Atoms("H40", positions=np.random.default_rng(2).uniform(0, 1, (40, 3)) * [9, 9, 6],
                                 cell=[9, 9, 30], pbc=[True, True, False]),
    "molecule_zero_cell": lambda: Atoms("H25", positions=np.random.default_rng(3).normal(size=(25, 3)) * 2.5, pbc=False),
    "unwrapped": lambda: rattled(bulk("Cu", cubic=True) * (3, 3, 3)).copy(),
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("cutoff", [6.5])
def test_matches_the_cpu_list(name, cutoff):
    at = CASES[name]()
    if name == "unwrapped":
        at.positions += np.array([53.0, -27.3, 4.1]) * 3.6  # many cells away from the origin
    got, n = single(at, cutoff)
    assert got == cpu_pairs([at], cutoff) and n == len(got)  # no duplicates either


def test_batched_systems_in_any_order_with_different_cells():
    systems = [rattled(bulk("Cu", cubic=True) * (2, 2, 2)), CASES["triclinic"](), CASES["molecule_zero_cell"](),
               CASES["partial_pbc"]()]
    sizes = [len(a) for a in systems]
    sysidx = np.repeat(np.arange(4), sizes)
    perm = np.random.default_rng(5).permutation(len(sysidx))  # atoms of different systems interleaved
    pos = np.concatenate([a.positions for a in systems])[perm]
    cell = np.stack([a.cell.array for a in systems])
    pbc = np.stack([a.pbc for a in systems])
    got, _ = gpu_pairs(pos, cell, pbc, 4.0, sysidx[perm])
    # expected: per-system CPU pairs mapped to the permuted global indices
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    expected = set()
    for s, at in enumerate(systems):
        i, j, S = _single_nl(at, 4.0, "native")
        expected |= set(zip(inv[offsets[s] + i].tolist(), inv[offsets[s] + j].tolist(),
                            map(tuple, np.rint(S).astype(np.int64).tolist())))
    assert got == expected
    system_mapping = cuda_neighbor_list(torch.as_tensor(pos, device=DEV), torch.as_tensor(cell, device=DEV),
                                        torch.as_tensor(pbc, device=DEV), 4.0,
                                        torch.as_tensor(sysidx[perm], device=DEV))[1].cpu().numpy()
    assert set(np.unique(system_mapping)) <= set(range(4))


def test_self_interaction_adds_the_zero_shift_self_pairs():
    at = CASES["cubic"]()
    got, _ = single(at, 3.0, self_interaction=True)
    assert got == cpu_pairs([at], 3.0, self_interaction=True)


def test_same_inputs_give_the_same_edges_in_the_same_order():
    at = CASES["cubic"]()
    args = (torch.as_tensor(at.positions, device=DEV), torch.as_tensor(at.cell.array, device=DEV),
            torch.tensor([True] * 3, device=DEV), 5.0, torch.zeros(len(at), dtype=torch.int64, device=DEV))
    a, b = cuda_neighbor_list(*args), cuda_neighbor_list(*args)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_empty_and_isolated_inputs():
    e = cuda_neighbor_list(torch.zeros((0, 3), device=DEV), torch.eye(3, device=DEV) * 5, torch.ones(3, dtype=bool, device=DEV),
                           3.0, torch.zeros(0, dtype=torch.int64, device=DEV))
    assert [tuple(x.shape) for x in e] == [(2, 0), (0,), (0, 3)]
    got, n = gpu_pairs(np.zeros((1, 3)), np.eye(3) * 20, [True] * 3, 3.0, [0])
    assert n == 0
    got, n = gpu_pairs(np.zeros((1, 3)), np.eye(3) * 2.0, [True] * 3, 2.5, [0])  # periodic self images
    assert n == 6 and got == {(0, 0, s) for s in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]}


def test_float32_positions_are_evaluated_in_float64():
    at = CASES["cubic"]()
    pos32 = torch.as_tensor(at.positions, device=DEV, dtype=torch.float32)
    m, _, _ = cuda_neighbor_list(pos32, torch.as_tensor(at.cell.array, device=DEV), torch.ones(3, dtype=bool, device=DEV),
                                 4.0, torch.zeros(len(at), dtype=torch.int64, device=DEV))
    assert m.shape[1] > 0


@pytest.mark.parametrize("coincident_image", [False, True])
def test_coincident_atoms_are_rejected(coincident_image):
    pos = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0] if coincident_image else [0.0, 0.0, 0.0]])
    with pytest.raises(RuntimeError, match="coincident atoms 0 and 1"):
        gpu_pairs(pos, np.eye(3) * 5.0, [True] * 3, 2.0, [0, 0])


@pytest.mark.parametrize("value", [np.nan])
def test_nonfinite_positions_and_cells_are_rejected(value):
    pos = np.zeros((2, 3))
    pos[1, 0] = value
    with pytest.raises(RuntimeError, match="nonfinite position"):
        gpu_pairs(pos, np.eye(3) * 5.0, [True] * 3, 2.0, [0, 0])
    cell = np.eye(3) * 5.0
    cell[0, 0] = value
    with pytest.raises(RuntimeError, match="cell must contain only finite values"):
        gpu_pairs(np.zeros((2, 3)) + [[0, 0, 0], [1, 0, 0]], cell, [True] * 3, 2.0, [0, 0])


def test_singular_periodic_cells_are_rejected():
    with pytest.raises(RuntimeError, match="singular cell"):
        gpu_pairs(np.zeros((1, 3)), np.diag([2.0, 2.0, 0.0]), [True] * 3, 1.0, [0])
    with pytest.raises(RuntimeError, match="periodic cell vectors are linearly dependent"):
        gpu_pairs(np.zeros((1, 3)), np.diag([2.0, 0.0, 0.0]) + np.diag([0, 0, 3.0]), [True, True, False], 1.0, [0])


def test_partial_pbc_singular_cells_match_the_cpu_list():
    """Slabs and wires whose cell is singular along their open directions take the search frame the CPU list
    uses: the same edges as the CPU list and as the structure with that frame written out."""
    from support.helpers import open_cell_cases

    for name, (bad, frame, _) in open_cell_cases().items():
        got = single(bad, 4.5)
        assert got == single(frame, 4.5), name
        assert got[0] == cpu_pairs([bad], 4.5) and got[1] == len(got[0]), name


@pytest.mark.parametrize("cutoff", [0.0, float("nan"), 1e-200])
def test_invalid_cutoffs_are_rejected(cutoff):
    with pytest.raises(RuntimeError, match="cutoff"):
        gpu_pairs(np.zeros((1, 3)), np.eye(3), [False] * 3, cutoff, [0])


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("value", [np.nan])
def test_empty_inputs_still_validate_cells(periodic, value):
    cell = np.eye(3)
    cell[0, 0] = value
    with pytest.raises(RuntimeError, match="cell must contain only finite values"):
        gpu_pairs(np.empty((0, 3)), cell, [periodic] * 3, 1.0, np.empty(0, dtype=np.int64))
    pairs, count = gpu_pairs(np.empty((0, 3)), np.zeros((3, 3)), [False] * 3,
                             1.0, np.empty(0, dtype=np.int64))
    assert not pairs and count == 0


def test_empty_periodic_input_rejects_singular_cell():
    with pytest.raises(RuntimeError, match="singular cell"):
        gpu_pairs(np.empty((0, 3)), np.zeros((3, 3)), [True] * 3,
                  1.0, np.empty(0, dtype=np.int64))


@pytest.mark.parametrize("cell", [np.zeros(9)])
def test_cell_shape_is_validated_without_reshaping(cell):
    with pytest.raises(ValueError, match="cell must have shape"):
        gpu_pairs(np.zeros((1, 3)), cell, [False] * 3, 1.0, [0])


@pytest.mark.parametrize("separation", [1e-320])
def test_positive_distance_is_not_a_neighbor_collision(separation):
    pairs, count = gpu_pairs(np.array([[0., 0., 0.], [separation, 0., 0.]]),
                             np.zeros((3, 3)), [False] * 3, 1.0, [0, 0])
    assert count == 2
    assert pairs == {(0, 1, (0, 0, 0)), (1, 0, (0, 0, 0))}


def test_invalid_search_extent_then_valid_retry():
    with pytest.raises(RuntimeError, match="finite search box"):
        gpu_pairs(np.array([[-1e308, 0., 0.], [1e308, 0., 0.]]),
                  np.zeros((3, 3)), [False] * 3, 1.0, [0, 0])
    _, count = gpu_pairs(np.array([[0., 0., 0.], [0.5, 0., 0.]]),
                         np.zeros((3, 3)), [False] * 3, 1.0, [0, 0])
    assert count == 2


def test_input_validation():
    ok = dict(cell=torch.eye(3, device=DEV), pbc=torch.zeros(3, dtype=bool, device=DEV), cutoff=1.0)
    with pytest.raises(ValueError, match="CUDA tensor"):
        cuda_neighbor_list(torch.zeros((1, 3)), ok["cell"], ok["pbc"], 1.0, torch.zeros(1, dtype=torch.int64, device=DEV))
    with pytest.raises(ValueError, match=r"shape \(N, 3\)"):
        cuda_neighbor_list(torch.zeros((3,), device=DEV), ok["cell"], ok["pbc"], 1.0, torch.zeros(3, dtype=torch.int64, device=DEV))
    with pytest.raises(ValueError, match="system_idx"):
        cuda_neighbor_list(torch.zeros((2, 3), device=DEV), ok["cell"], ok["pbc"], 1.0, torch.tensor([0, 1], device=DEV))
    with pytest.raises(ValueError, match="pbc must have shape"):
        cuda_neighbor_list(torch.zeros((1, 3), device=DEV), ok["cell"], torch.zeros(4, dtype=bool, device=DEV), 1.0,
                           torch.zeros(1, dtype=torch.int64, device=DEV))


def test_torch_sim_adapter_with_the_gpu_list_matches_the_default():
    ts = pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    tm = load(export_model(make_model(zs=(1, 6, 8, 12, 14, 26))), device="cuda", radial="spline")
    state = ts.io.atoms_to_state(sample_structures()[:2], device=DEV, dtype=torch.float64)
    gpu = TorchSimModel(tm, skin=0.5, neighbor_list_fn=cuda_neighbor_list)(state)
    default = TorchSimModel(tm, skin=0.5, neighbor_list_fn=ts.neighbors.torchsim_nl)(state)
    for name in ("energy", "forces", "stress"):
        torch.testing.assert_close(gpu[name], default[name], atol=1e-9, rtol=0)
    assert TorchSimModel(tm).nl_fn is cuda_neighbor_list
    assert TorchSimModel(tm, neighbor_list_fn=len).nl_fn is len


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_torchsim_engine_list_follows_the_state(precision):
    """The engine keeps the adapter's list: calls that reuse it follow positions and cells, and a call of another user
    of the model makes the adapter build its own again."""
    ts = pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    tm = load(export_model(make_model(zs=(1, 6, 8, 12, 14, 26))), device="cuda", precision=precision)
    atoms = [a for a in sample_structures() if a.pbc.all()]
    state = ts.io.atoms_to_state(atoms, device=DEV, dtype=torch.float64)
    other = load(tm.program, device="cuda", precision=precision)
    e_tol, f_tol = (1e-9, 1e-8) if precision == "fp64" else (1e-4, 1e-4)
    model, rng, versions = TorchSimModel(tm, skin=0.6), np.random.default_rng(0), []
    for step in range(5):
        if step == 3:
            tm.compute(atoms[0])  # the engine now holds this list
        out = model(state)
        versions.append(model._cache["version"])
        assert "sender" not in model._cache and tm._prepared[0] == versions[-1]
        now, start = [], 0
        for a, cell in zip(atoms, state.row_vector_cell.cpu().numpy()):
            now.append(a.copy())
            now[-1].set_cell(cell)
            now[-1].positions[:] = state.positions[start:start + len(a)].cpu().numpy()
            start += len(a)
        fresh = [other.compute(a) for a in now]
        np.testing.assert_allclose(out["energy"].cpu().numpy(), [r["energy"] for r in fresh], rtol=0, atol=e_tol)
        np.testing.assert_allclose(out["forces"].cpu().numpy(), np.concatenate([r["forces"] for r in fresh]), rtol=0,
                                   atol=f_tol)
        np.testing.assert_allclose(out["stress"].cpu().numpy() * 100, [r["stress"] * 100 for r in fresh], rtol=0,
                                   atol=f_tol)
        state.positions.add_(torch.as_tensor(rng.uniform(-0.02, 0.02, tuple(state.positions.shape)), device=DEV))
        state.cell.mul_(1.001)
    assert versions[0] == versions[2] != versions[3] == versions[4]


def test_ase_cuda_backend_matches_the_native_one():
    prog = export_model(make_model())
    model = load(prog, device="cuda")
    assert TurboMACECalculator(model).neighbors.backend == "cuda"
    assert TurboMACECalculator(model, neighbor_backend="native").neighbors.backend == "native"
    assert TurboMACECalculator(load(prog, device="cpu")).neighbors.backend == "native"
    at = sample_structures()[0]
    gpu_graph, _, _ = SkinGraphBuilder(model.r_max, model.species_of, skin=0.5, backend="cuda")(at)
    cpu_graph, _, _ = SkinGraphBuilder(model.r_max, model.species_of, skin=0.5, backend="native")(at)
    key = lambda g: set(zip(g.sender.tolist(), g.receiver.tolist(), map(tuple, np.rint(g.shifts @ np.linalg.inv(at.cell.array)).astype(int).tolist())))  # noqa: E731
    assert key(gpu_graph) == key(cpu_graph)
    results = []
    for backend in ("cuda", "native"):
        a = at.copy()
        a.calc = TurboMACECalculator(model, neighbor_backend=backend)
        results.append((a.get_potential_energy(), a.get_forces(), a.get_stress()))
    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-9)
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-9)
    np.testing.assert_allclose(results[0][2], results[1][2], atol=1e-10)


def test_stacked_host_preparation_matches_the_per_system_loop(monkeypatch):
    """The search and skin reference prepare their cells with stacked LAPACK calls and one host read (TM_NL_PREP):
    same edges bit for bit, same reference, same errors as the per-system path (TM_NL_PREP=0)."""
    from turbomace.neighbors import batched_neighbor_list, skin_reference

    rng = np.random.default_rng(3)
    ats = [rattled(bulk("Si", cubic=True) * (1 + k % 2, 1, 1), 0.05, k) for k in range(5)]
    ats.append(Atoms("H4", positions=rng.uniform(0, 4, (4, 3)), pbc=False))  # nothing periodic: identity frame
    ats[1].set_pbc([True, False, True])
    pos = torch.as_tensor(np.concatenate([a.positions for a in ats]), device=DEV)
    cell = torch.as_tensor(np.stack([a.cell.array for a in ats]), device=DEV)
    pbc = torch.as_tensor(np.stack([a.pbc for a in ats]), device=DEV)
    sysidx = torch.as_tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats]), device=DEV)

    def run():
        out = batched_neighbor_list(pos, cell, pbc, 5.0, sysidx, len(ats), compact=True, with_system=False)
        m = sysidx < 5  # the skin reference of the periodic systems (the molecule has no invertible cell)
        ref = skin_reference(pos[m], cell[:5], pbc[:5], sysidx[m])
        return [t.cpu() for t in (out[0], out[1], out[3])], ref

    new, ref_new = run()
    monkeypatch.setenv("TM_NL_PREP", "0")
    old, ref_old = run()
    for a, b in zip(new, old):
        assert torch.equal(a, b)
    assert ref_new["mode"] == ref_old["mode"] == "strain"
    assert torch.equal(ref_new["cinv"], ref_old["cinv"]) and torch.equal(ref_new["frac"], ref_old["frac"])
    bad = cell.clone()
    bad[2] = 0.0  # a singular periodic cell: the same error from both
    for flag in ("1", "0"):
        monkeypatch.setenv("TM_NL_PREP", flag)
        with pytest.raises(RuntimeError, match="singular cell"):
            batched_neighbor_list(pos, bad, pbc, 5.0, sysidx, len(ats), compact=True, with_system=False)
        assert skin_reference(pos[sysidx < 5], bad[:5], pbc[:5], sysidx[sysidx < 5])["mode"] == "cell_must_match"
    monkeypatch.setenv("TM_NL_PREP", "1")
    assert skin_reference(pos, cell, torch.zeros_like(pbc), sysidx)["mode"] == "free"


def test_driver_rebuild_host_reference_and_trusted_search(monkeypatch):
    """The drivers' rebuild (``_driver_graph.build_graph``) takes one host copy of the cells for the search and the
    skin reference and marks ``system`` as trusted (fused search up to 4096 atoms). The edges are bit for bit those of
    the untrusted search with the device reference (TM_NL_TRUSTED=0, TM_SKIN_HOST=0); the reference has the same mode
    and inverses equal to rounding; the modes of singular, molecular and empty batches match."""
    from turbomace._driver_graph import build_graph
    from turbomace.neighbors import skin_reference

    rng = np.random.default_rng(5)
    tm = load(export_model(make_model()), device="cuda")
    for n_rep in (1, 40):  # 1: the fused small path; 40 (> 4096 atoms): the general path in both settings
        ats = [rattled(bulk("Si", cubic=True) * (1 + k % 3, 2, 2), 0.05, k) for k in range(n_rep * 3)]
        ats[1].set_pbc([True, False, True])
        pos = torch.as_tensor(np.concatenate([a.positions for a in ats]), device=DEV)
        cell = torch.as_tensor(np.stack([a.cell.array for a in ats]), device=DEV)
        pbc = torch.as_tensor(np.stack([a.pbc for a in ats]), device=DEV)
        sysidx = torch.as_tensor(np.repeat(np.arange(len(ats)), [len(a) for a in ats]), device=DEV)
        outs = {}
        for flag in ("1", "0"):
            monkeypatch.setenv("TM_NL_TRUSTED", flag)
            monkeypatch.setenv("TM_SKIN_HOST", flag)
            outs[flag] = build_graph(tm, pos, cell, pbc, sysidx, len(ats), 5.0)
        new, old = outs["1"], outs["0"]
        for k in ("sender", "receiver", "shifts_idx"):
            assert torch.equal(new[k], old[k]), k
        assert new["ref"]["mode"] == old["ref"]["mode"] == "strain"
        torch.testing.assert_close(new["ref"]["cinv"], old["ref"]["cinv"], rtol=1e-13, atol=1e-15)
        torch.testing.assert_close(new["ref"]["frac"], old["ref"]["frac"], rtol=1e-12, atol=1e-13)
    monkeypatch.delenv("TM_NL_TRUSTED")
    monkeypatch.delenv("TM_SKIN_HOST")
    mol = torch.as_tensor(rng.uniform(0, 4, (3, 3)), device=DEV)
    sys0 = torch.zeros(3, dtype=torch.int64, device=DEV)
    zero = torch.zeros((1, 3, 3), dtype=torch.float64, device=DEV)
    for c, p in ((zero, np.zeros((1, 3), bool)), (zero, np.ones((1, 3), bool)), (cell[:1], np.ones((1, 3), bool))):
        pt = torch.as_tensor(p, device=DEV)
        host = (c.cpu().numpy(), p)
        assert (skin_reference(mol, c, pt, sys0, host=host)["mode"] == skin_reference(mol, c, pt, sys0)["mode"])
        e = mol[:0]
        assert (skin_reference(e, c, pt, sys0[:0], host=host)["mode"] == skin_reference(e, c, pt, sys0[:0])["mode"])


def _table_inputs(rng, S, kind):
    """Frames, inverses, pbc, extents and used flags of S random systems (``kind``: periodic, mixed, sparse, skewed)."""
    cell = np.empty((S, 3, 3))
    for s in range(S):
        a = rng.uniform(2.0, 30.0 if kind != "sparse" else 400.0, 3)
        c = np.diag(a) + (rng.normal(0, 0.4 if kind == "skewed" else 0.05, (3, 3)) * a[:, None])
        cell[s] = c
    pbc = np.ones((S, 3), dtype=bool) if kind in ("periodic", "skewed") else rng.random((S, 3)) < 0.5
    per = pbc.any(axis=1)
    frame, cinv = cell.copy(), np.empty_like(cell)
    frame[~per] = np.eye(3)
    cinv[~per] = np.eye(3)
    cinv[per] = np.linalg.inv(cell[per])
    fmin = rng.uniform(-5.0, 1.0, (S, 3))
    fmax = fmin + rng.uniform(0.0, 60.0, (S, 3)) * (rng.random((S, 3)) < 0.9)
    used = rng.random(S) < 0.9
    fmin[~used], fmax[~used] = np.inf, -np.inf  # as the scatter reductions leave systems without atoms
    return frame, cinv, pbc, fmin, fmax, used


@pytest.mark.parametrize("kind", ["periodic", "mixed", "sparse", "skewed"])
def test_host_bin_table_matches_numpy(kind):
    """``_core.nl_table`` builds the search's bin table bit for bit as the numpy code it replaced
    (``TM_NL_TABLE=0``), including the bin cap by atom count (sparse systems: numpy's cube root) and its errors."""
    from turbomace.neighbors import _nl_table, _nl_table_numpy

    rng = np.random.default_rng(11)
    capped = 0
    for trial in range(40):
        S = int(rng.integers(1, 300))
        args = _table_inputs(rng, S, kind)
        N = int(rng.integers(1, 20 * S)) if kind != "sparse" else int(rng.integers(1, 4 * S))
        cutoff = float(rng.uniform(1.0, 9.0))
        t_new, n_new = _nl_table(*args, cutoff, N)
        t_old, n_old = _nl_table_numpy(*args, cutoff, N)
        assert n_new == n_old
        assert t_new.tobytes() == t_old.tobytes()
        frame, cinv, pbc, fmin, fmax, used = args
        ext = np.where(used[:, None], np.where(pbc, 1.0, np.maximum(fmax - fmin, 0.0)), 0.0)
        bins = np.clip(np.floor(ext / np.linalg.norm(cinv, axis=1) / (cutoff / 2.0)), 1, 1024).prod(axis=1).sum()
        capped += int(bins > 8.0 * N + 64.0 * S)
    if kind == "sparse":
        assert capped > 0  # the cube-root cap was exercised
    frame, cinv, pbc, fmin, fmax, used = _table_inputs(rng, 4, "mixed")
    pbc[:] = False
    used[:] = True
    fmin[1], fmax[1] = -1e308, 1e308  # no finite search box
    for f in (_nl_table, _nl_table_numpy):
        with pytest.raises(RuntimeError, match="finite search box"):
            f(frame, cinv, pbc, fmin, fmax, used, 5.0, 10)
    frame, cinv, pbc, fmin, fmax, used = _table_inputs(rng, 2, "periodic")
    cinv[0] = np.eye(3) * 1e8  # lattice planes 1e-8 apart: more than 2^20 images within the cutoff
    for f in (_nl_table, _nl_table_numpy):
        with pytest.raises(RuntimeError, match="image count"):
            f(frame, cinv, pbc, fmin, fmax, used, 5.0, 10)
