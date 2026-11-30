"""Per-system joint-embedding rows gathered by the engines, the cached rows and CUDA graph replay (#23)."""

import os

import numpy as np
import pytest
import torch

from support.helpers import make_model, sample_structures
from support.devices import requires_cuda, requires_metal
from turbomace import load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

CHARGES = [[1.0, -2.0, 0.0], [1.0, -2.0, 0.0], [2.0, 0.0, -1.0], [1.0, -2.0, 0.0]]
SPINS = [[1.0, 3.0, 2.0], [1.0, 3.0, 2.0], [1.0, 1.0, 4.0], [1.0, 3.0, 2.0]]


@pytest.fixture(autouse=True)
def _default_switches(monkeypatch):
    """These tests cover the new paths: the A/B switches must not turn them off (TM_EMB_SYSTEM is read at load)."""
    monkeypatch.delenv("TM_EMB_SYSTEM", raising=False)


@pytest.fixture(scope="module")
def program():
    return export_model(make_model(embedding=True))


def _graph(model, structs):
    g = build_graph(structs, model.r_max, model.species_of)[0]
    g.version = next_graph_version()
    return g


def _run(model, g, per_system, k):
    model._hx_per_system = per_system
    feats = {"total_charge": np.array(CHARGES[k]), "total_spin": np.array(SPINS[k])}
    return model.compute_graph(g, forces=True, virial=True, node_energy=True, features=feats)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cpu_per_system_rows_match_per_atom_rows(program, precision):
    model = load(program, precision=precision)
    assert model._hx_per_system
    g = _graph(model, sample_structures())
    for k in range(len(CHARGES)):  # cache misses, a hit, a changed feature and back
        model._hx_cache = None  # a hit would skip set_input and silently reuse the other layout's rows
        b = _run(model, g, False, k)
        model._hx_cache = None
        a = _run(model, g, True, k)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


def test_cached_rows_follow_feature_values(program):
    model = load(program)
    g = _graph(model, sample_structures())
    first = _run(model, g, True, 0)
    rows = model._hx_cache[1]
    assert _run(model, g, True, 1)["energy"].tolist() == first["energy"].tolist()
    assert model._hx_cache[1] is rows  # same features: the rows are reused
    changed = _run(model, g, True, 2)
    assert model._hx_cache[1] is not rows
    assert np.abs(changed["energy"] - first["energy"]).max() > 1e-8


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_embedding_rows_and_graph_replay_match_cpu(program, precision):
    """Small systems replay a CUDA graph with the staged node input; it must follow changed rows and layouts."""
    cpu = load(program)
    gpu = load(program, device="cuda", precision=precision)
    structs = sample_structures()
    g = _graph(gpu, structs)
    tol = 1e-9 if precision == "fp64" else 2e-4
    # warm-up, capture, replay, changed features (new rows), back, then the per-atom layout (recapture) and back
    for k, per_system in [(0, True), (0, True), (1, True), (2, True), (3, True), (3, False), (2, False), (0, True)]:
        got = _run(gpu, g, per_system, k)
        ref = _run(cpu, g, True, k)
        for key in ref:
            scale = max(1.0, float(np.abs(ref[key]).max()))
            assert np.abs(got[key] - ref[key]).max() <= tol * scale, (k, per_system, key)


@pytest.mark.cuda
@requires_cuda
def test_cuda_per_system_rows_with_device_system_tensor(program):
    """compute_torch with the per-system rows reads no system array on the host."""
    gpu = load(program, device="cuda")
    cpu = load(program)
    g = _graph(gpu, sample_structures())
    t = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device="cuda").contiguous()  # noqa: E731
    feats = {"total_charge": torch.tensor(CHARGES[2]), "total_spin": torch.tensor(SPINS[2])}
    res = gpu.compute_torch(t(g.positions, torch.float64), t(g.species, torch.int32), t(g.system, torch.int32),
                            t(g.sender, torch.int32), t(g.receiver, torch.int32), t(g.shifts, torch.float64),
                            g.n_systems, g.version, True, True, feats)
    ref = _run(cpu, g, True, 2)
    np.testing.assert_allclose(res["energy"].cpu().numpy(), ref["energy"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(res["forces"].cpu().numpy(), ref["forces"], rtol=1e-9, atol=1e-9)


@pytest.mark.cuda
@requires_cuda
def test_cuda_graph_with_node_inputs_replays_without_recapture(program, monkeypatch, capfd):
    """The captured graph records what node inputs it reads (st_in_cap); repeated calls, and new feature values in
    the same layout, replay it; only a layout change recaptures (guards the merge with the graph-update path)."""
    if os.environ.get("TM_GRAPH", "") == "0" or os.environ.get("TM_INPUT_GRAPH", "") == "0":
        pytest.skip("CUDA graphs with node inputs switched off (read once per process)")
    gpu = load(program, device="cuda")
    g = _graph(gpu, sample_structures())
    assert len(g.positions) < 256  # small enough for graph replay by default
    monkeypatch.setenv("TM_DEBUG", "1")
    capfd.readouterr()
    for k in [0, 0, 0, 0, 1, 2, 1]:
        _run(gpu, g, True, k)
    assert capfd.readouterr().err.count("cuda graph: captured with node inputs") == 1
    for k in [0, 0, 0]:
        _run(gpu, g, False, k)
    assert capfd.readouterr().err.count("cuda graph: captured with node inputs") == 1


@pytest.mark.metal
@requires_metal
def test_metal_embedding_rows_match_per_atom_rows_and_cpu(program):
    """Metal gathers the per-system rows itself (#508): the same outputs as the per-atom rows, through cache hits,
    changed features and layout switches, and within fp32 tolerance of the CPU."""
    cpu = load(program)
    metal = load(program, device="metal", precision="fp32")
    assert metal._hx_per_system
    g = _graph(metal, sample_structures())
    for k in [0, 0, 1, 2, 3, 2]:
        metal._hx_cache = None
        a = _run(metal, g, True, k)
        rows = metal._hx_cache[1]
        assert rows.shape[0] == g.n_systems  # one row per system reaches the engine
        hit = _run(metal, g, True, k)
        assert metal._hx_cache[1] is rows  # same features: the engine keeps the rows, no new upload
        metal._hx_cache = None
        b = _run(metal, g, False, k)
        ref = _run(cpu, g, True, k)
        for key in ref:
            np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(a[key], hit[key])
            scale = max(1.0, float(np.abs(ref[key]).max()))
            assert np.abs(a[key] - ref[key]).max() <= 2e-4 * scale, (k, key)
    changed = _run(metal, g, True, 2)
    first = _run(metal, g, True, 0)
    assert np.abs(changed["energy"] - first["energy"]).max() > 1e-6


@pytest.mark.metal
@requires_metal
@pytest.mark.parametrize("graph", ["explicit", "search"])
def test_metal_per_system_rows_with_mps_tensors(program, graph):
    """compute_torch on mps tensors, with explicit edges and with the engine-owned GPU-built graph (whose system
    index the engine keeps in host memory): the gathered rows match the CPU."""
    if not torch.backends.mps.is_available():
        pytest.skip("needs torch MPS")
    metal = load(program, device="metal", precision="fp32")
    cpu = load(program)
    structs = sample_structures()
    g = _graph(metal, structs)
    t = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt).contiguous().to("mps")  # noqa: E731
    pos, sp, sy = t(g.positions, torch.float32), t(g.species, torch.int32), t(g.system, torch.int32)
    for k in [2, 0]:
        feats = {"total_charge": torch.tensor(CHARGES[k]), "total_spin": torch.tensor(SPINS[k])}
        if graph == "explicit":
            res = metal.compute_torch(pos, sp, sy, t(g.sender, torch.int32), t(g.receiver, torch.int32),
                                      t(g.shifts, torch.float32), g.n_systems, g.version, True, True, feats)
        else:
            cells = torch.as_tensor(np.stack([np.asarray(a.cell.array) for a in structs]), dtype=torch.float64)
            pbc = np.stack([np.asarray(a.pbc, dtype=bool) for a in structs])
            v = next_graph_version()
            metal.prepare_graph_search(pos, sp, sy, cells, pbc, g.n_systems, v)
            res = metal.compute_torch(pos, sp, sy, None, None, None, g.n_systems, v, True, True, feats,
                                      cells=cells)
        ref = _run(cpu, g, True, k)
        for key in ("energy", "forces"):
            got = res[key].cpu().numpy()
            scale = max(1.0, float(np.abs(ref[key]).max()))
            assert np.abs(got - ref[key]).max() <= 2e-4 * scale, (graph, k, key)
