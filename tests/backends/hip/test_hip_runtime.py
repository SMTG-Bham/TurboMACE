"""HIP discovery, subgroup boundary graphs and engine storage lifetime."""

from importlib import import_module

import numpy as np
import pytest


@pytest.fixture(scope="module")
def hip_module():
    from turbomace._hip_backend import _import_torch_first

    _import_torch_first()  # as load_backend does; importing _hip first would leave PyTorch no GPU
    try:
        return import_module("turbomace._hip")
    except ModuleNotFoundError as error:
        if error.name == "turbomace._hip":
            pytest.skip("the optional HIP development extension was not built")
        raise


def test_hip_build_metadata(hip_module):
    info = hip_module.build_info()
    assert info["backend"] == "hip"
    assert info["has_inference"] and hip_module.has_inference
    assert callable(hip_module.HipEngine) and callable(hip_module.HipEngineF32)
    assert issubclass(hip_module.OutOfMemoryError, RuntimeError)
    assert callable(hip_module.mem_get_info) and callable(hip_module.check_device)
    assert info["fp32_feature_bytes"] == 4
    assert info["fp64_feature_bytes"] == 8
    assert info["compiled_hip_version"] > 0
    assert info["architectures"]


@pytest.mark.hip
def test_hip_device_discovery(hip_module):
    count = hip_module.device_count()
    if count == 0:
        pytest.skip("no AMD HIP device is available")
    assert hip_module.runtime_version() > 0
    hip_module.check_device(0)  # discovery alone does not guarantee a compatible kernel image
    for index in range(count):
        device = hip_module.device_info(index)
        assert device["index"] == index
        assert device["name"] and device["architecture"].startswith("gfx")
        assert device["total_memory"] > 0
        assert device["wave_size"] in (32, 64)
        free, total = hip_module.mem_get_info(index)
        assert 0 <= free <= total and total > 0
    with pytest.raises((IndexError, ValueError)):
        hip_module.device_info(count)
    for invalid in (-1, count):
        with pytest.raises((IndexError, ValueError)):
            hip_module.mem_get_info(invalid)


@pytest.mark.hip
def test_backend_before_torch_shares_one_hip_runtime(hip_module):
    """Loading the backend and using the device before PyTorch initializes must leave PyTorch a GPU."""
    torch = pytest.importorskip("torch")
    if not getattr(torch.version, "hip", None):
        pytest.skip("needs a ROCm PyTorch")
    if hip_module.device_count() == 0:
        pytest.skip("an AMD HIP device is required")
    from support.process_helpers import run_python

    result = run_python(r'''
from turbomace._hip_backend import load_backend
count = load_backend().device_count()
import torch
torch.cuda.init()
runtimes = {line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64" in line}
assert count > 0 and torch.cuda.device_count() > 0, (count, torch.cuda.device_count())
assert len(runtimes) == 1, runtimes
print("devices", count, torch.cuda.device_count())
''')
    assert "devices" in result.stdout


# One system per centre. Its degree reaches the last inactive lane, fills
# a complete wave, or starts the next wave. The leaves have degree one.
DEGREES = (0, 1, 31, 32, 33, 63, 64, 65, 129)


def _stars(degrees, seed):
    from turbomace import Graph, next_graph_version

    rng = np.random.default_rng(seed)
    counts = np.asarray(degrees, dtype=np.int32) + 1
    base = np.cumsum(counts, dtype=np.int32) - counts
    n = int(counts.sum())
    centers = np.repeat(base, degrees)
    tips = np.delete(np.arange(n, dtype=np.int32), base)
    positions = rng.normal(size=(n, 3))
    positions[base] = 0.
    positions[tips] *= rng.uniform(1.4, 2.6, size=(len(tips), 1)) / np.linalg.norm(positions[tips], axis=1)[:, None]
    order = rng.permutation(2 * len(tips))
    return Graph(positions=positions, species=np.arange(n, dtype=np.int32) % 2,
                 system=np.repeat(np.arange(len(degrees), dtype=np.int32), counts),
                 sender=np.concatenate((centers, tips))[order], receiver=np.concatenate((tips, centers))[order],
                 shifts=np.zeros((len(order), 3)), n_systems=len(degrees), version=next_graph_version())


def test_subgroup_fixture_has_unordered_bidirectional_edges():
    g = _stars(DEGREES, 0)
    expected = np.ones(len(g.positions), dtype=np.int32)
    expected[np.unique(g.system, return_index=True)[1]] = DEGREES
    for edge in (g.receiver, g.sender):
        assert np.any(np.diff(edge) < 0)
        np.testing.assert_array_equal(np.bincount(edge, minlength=len(expected)), expected)
    np.testing.assert_array_equal(g.system[g.sender], g.system[g.receiver])
    assert set(zip(g.sender, g.receiver)) == set(zip(g.receiver, g.sender))


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_subgroup_workspace_lifetime(hip_module, variant_cases, monkeypatch, precision, radial):
    """Interleave two live engines, including rejected topology and reallocation on each."""
    import gc
    from contextlib import nullcontext
    from dataclasses import replace
    from support.helpers import assert_spline_tables_used, gpu_spline_table
    from turbomace import load, next_graph_version

    if not hip_module.device_count():
        pytest.skip("an AMD HIP device is required")
    program, _ = variant_cases("residual")[0]
    graphs = [_stars(DEGREES, 1), _stars((0, 1, 3), 2), _stars(DEGREES[::-1], 3)]
    bad = replace(graphs[1], sender=graphs[1].sender.copy(), version=next_graph_version())
    bad.sender[0] = len(bad.positions)
    opts = dict(precision=precision, radial=radial, spline_tol=1e-10 if precision == "fp64" else 1e-7,
                spline_mem_budget=1536 << 20)
    cpu = load(program, **opts)
    # Compare against the full double coefficients uploaded by HIP (#456).
    with gpu_spline_table() if (radial, precision) == ("spline", "fp64") else nullcontext():
        expected = [cpu.compute_graph(g, node_energy=True) for g in graphs]
    if radial == "spline":
        assert_spline_tables_used(cpu)
    tolerance = 1e-9 if precision == "fp64" else 2e-5

    def owned():
        return hip_module.memory_stats(0)["current_bytes"]

    def exercise():
        engines = []
        for sender in ("block", "wave"):
            monkeypatch.setenv("TM_HIP_SENDER", sender)
            engines.append(load(program, device="hip:0", **opts))
        assert engines[0].engine.memory_report()["hip_sender_width"] == 0
        assert engines[1].engine.memory_report()["hip_sender_width"] == hip_module.device_info(0)["wave_size"]
        seen = {}
        for i in (0, 1, 2, 1, 0, 2):
            for model in engines:
                actual = model.compute_graph(graphs[i], node_energy=True)
                assert actual.keys() == expected[i].keys()
                for key, value in actual.items():
                    assert np.isfinite(value).all()
                    np.testing.assert_allclose(value, expected[i][key], rtol=tolerance, atol=tolerance)
                    np.testing.assert_array_equal(value, seen.setdefault((i, key), value.copy()))
                if radial == "spline":
                    assert_spline_tables_used(model)
                if i == 1:
                    with pytest.raises((ValueError, RuntimeError), match="sender|index|range"):
                        model.compute_graph(bad)
                if i != 0:
                    model.engine.release_workspace()
            engines.reverse()
        assert owned() > baseline

    gc.collect()
    baseline = owned()
    exercise()
    gc.collect()
    assert owned() == baseline
