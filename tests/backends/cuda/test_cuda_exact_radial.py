"""Exact radial MLP on CUDA: ``radial="exact"`` and the fallback when the spline tables exceed the budget.

The exact MLP is evaluated per edge on the device (value and d/dr in forward mode) and fed to the conv as
materialised weights, so it must agree with the CPU exact engine to rounding in fp64 and with mace-torch to
the fp32 tolerances in fp32, for every radial variant (Bessel/Gaussian/Chebyshev bases, Agnesi/Soft
transforms, element-pair inputs, LayerNorm, tanh(x^2) post-processing, cutoff on the output, density
normalisation through edge_sum, attention blocks).
"""

import warnings

import numpy as np
import pytest

from support.model_cases import engine_on_oracle_graph
from support.tolerances import FP32_CONTRACT
from turbomace import TurboMACEWarning, load

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]


def rel(a, b):
    return np.abs(a - b).max() / max(1.0, np.abs(a).max())


@pytest.mark.parametrize("name", ["residual", "density", "agnesi_zbl", "no_apply_cutoff", "nonlinear_mixed",
                                  "gaussian_basis", "chebyshev_basis", "soft_transform", "att", "att_mixed",
                                  "embedding_density", "hidden_l2", "scalar_only"])
def test_cuda_exact_fp64_matches_cpu_exact(name, variant_cases):
    for prog, o in variant_cases(name, reference_forces=True):
        a = engine_on_oracle_graph(load(prog, radial="exact"), o)
        with warnings.catch_warnings():
            warnings.simplefilter("error", TurboMACEWarning)  # radial="exact" is a choice: no notice
            gpu = load(prog, device="cuda", radial="exact")
            b = engine_on_oracle_graph(gpu, o)
        assert gpu.notices == []
        for k in ("energy", "forces", "stress", "node_energy"):
            if k in a:
                assert rel(a[k], b[k]) < 1e-9, (k, rel(a[k], b[k]))


@pytest.mark.parametrize("name", ["density", "agnesi_zbl", "nonlinear_mixed", "att_mixed"])
def test_cuda_exact_fp32_matches_mace(name, variant_cases):
    for prog, o in variant_cases(name, reference_forces=True):
        r = engine_on_oracle_graph(load(prog, device="cuda", precision="fp32", radial="exact"), o)
        n_atoms = np.bincount(o["batch"])
        de = np.abs((o["energy"] - r["energy"]) / n_atoms).max() / max(1.0, np.abs(o["energy"] / n_atoms).max())
        df = np.abs(o["forces"] - r["forces"]).max() / max(1.0, np.abs(o["forces"]).max())
        # stress of the periodic systems only, as check(): mace-torch 0.3.17 reports 0 for the open-boundary
        # molecule (0.3.16 reported dE/dstrain over its 40 A box)
        ds = np.abs(o["stress"][:2] - r["stress"][:2]).max() / max(1.0, np.abs(o["stress"][:2]).max())
        tol_e, tol_f, tol_s = FP32_CONTRACT
        assert de < tol_e and df < tol_f and ds < tol_s, (de, df, ds)


@pytest.mark.parametrize("precision", ["fp32"])
def test_cuda_spline_budget_falls_back_to_exact_with_a_notice(precision, variant_cases):
    prog, o = variant_cases("density")[0]
    tm = load(prog, device="cuda", precision=precision, spline_mem_budget=1)
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1
    msg = str(rec[0].message)  # the CPU's cost figure is replaced by the GPU's
    assert "on an A100" in msg and "on the CPU" not in msg and "KB per edge" in msg, msg
    exact = engine_on_oracle_graph(load(prog, device="cuda", precision=precision, radial="exact"), o)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(res[k], exact[k]), k
    # raising the budget switches back to the tables
    tm.engine.set_options(True, tm.spline_tol, 1 << 30)
    sp = engine_on_oracle_graph(tm, o, version=2)
    ref = engine_on_oracle_graph(load(prog, device="cuda", precision=precision), o)
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(sp[k], ref[k]), k


@pytest.mark.parametrize("name", ["density", "att"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_exact_tiled_and_graph_replay_match(name, precision, variant_cases):
    """Receiver tiles (the exact MLP keeps graph-sized geometry) and CUDA-graph replay give the same result."""
    prog, o = variant_cases(name, reference_forces=True)[0]
    base = engine_on_oracle_graph(load(prog, device="cuda", precision=precision, radial="exact"), o)
    tm = load(prog, device="cuda", precision=precision, radial="exact")
    tm.engine.tile_rows = 4
    tiled = engine_on_oracle_graph(tm, o)
    tol = 1e-12 if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "stress"):
        assert rel(base[k], tiled[k]) < tol, (k, rel(base[k], tiled[k]))
    tm = load(prog, device="cuda", precision=precision, radial="exact")
    first = engine_on_oracle_graph(tm, o, version=7)
    again = engine_on_oracle_graph(tm, o, version=7)  # same graph: replayed
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(first[k], again[k]), k


_CHUNKED = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.model_cases import engine_on_oracle_graph, make_variant_cases
from turbomace import load
out = {{}}
for name in {names!r}:
    prog, o = make_variant_cases(name)[0]
    for precision in ("fp64", "fp32"):
        r = engine_on_oracle_graph(load(prog, device="cuda", precision=precision, radial="exact"), o)
        out.update({{f"{{name}}/{{precision}}/{{k}}": r[k] for k in ("energy", "forces", "stress")}})
np.savez({out!r}, **out)
"""


@pytest.mark.parametrize("env,names", [("TM_REX_CHUNK=7", ("att", "no_apply_cutoff")),
                                       ("TM_REX_DIRECT=0", ("no_apply_cutoff", "density")),
                                       ("TM_REX_TC=1", ("residual", "att", "agnesi_zbl"))])
def test_cuda_exact_chunked_forward_matches(env, names, tmp_path, variant_cases):
    """The exact MLP runs in chunks of edges through one shared scratch: tiny chunks (TM_REX_CHUNK, read
    once per process, so in a subprocess) give the single-chunk result. The last layer writing straight into the
    weights with the cutoff folded into its input matches the old layer path (TM_REX_DIRECT=0).
    The fp32 MLP GEMMs on the 3xTF32 tensor-core kernel (TM_REX_TC=1, opt-in since #747) match cuBLAS; fp64 is
    unaffected."""
    import os
    import subprocess
    import sys

    out = tmp_path / "chunked.npz"
    tests = os.path.join(os.path.dirname(__file__), "..", "..")
    code = _CHUNKED.format(tests=tests, names=names, out=str(out))
    key, val = env.split("=")
    subprocess.run([sys.executable, "-c", code], env=dict(os.environ, **{key: val}), check=True)
    got = np.load(out)
    for name in names:
        prog, o = variant_cases(name)[0]
        for precision in ("fp64", "fp32"):
            base = engine_on_oracle_graph(load(prog, device="cuda", precision=precision, radial="exact"), o)
            tol = (1e-12 if key == "TM_REX_CHUNK" else 1e-11) if precision == "fp64" else 1e-5
            for k in ("energy", "forces", "stress"):
                g = got[f"{name}/{precision}/{k}"]
                assert rel(base[k], g) < tol, (name, precision, k, rel(base[k], g))


def test_cuda_exact_memory_is_reported_and_bounded(variant_cases):
    """Only the per-edge weights Wm and dWm grow with the graph; the forward scratch is shared and capped."""
    prog, o = variant_cases("residual")[0]
    tm = load(prog, device="cuda", precision="fp64", radial="exact")
    engine_on_oracle_graph(tm, o)
    rep = tm.engine.memory_report()
    n_e = rep["n_edges"]
    n_out = sum(op.attrs["n_out"] for op in prog.ops if op.op == "radial")
    weights = 2 * 8 * n_out * n_e  # Wm and dWm: 2 x n_out fp64 values per edge and radial op
    assert n_e > 0 and weights > 0
    assert weights <= rep["op_workspaces"] <= 1.25 * weights  # (buffers hold at most a quarter more, for growth)
    assert 0 < rep["radial_exact_scratch"] <= 1 << 30


_VIEW = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.model_cases import engine_on_oracle_graph, make_variant_cases
from turbomace import load
out = {{}}
for name in {names!r}:
    prog, o = make_variant_cases(name)[0]
    for precision in ("fp64", "fp32"):
        for keep in (0, 1):
            tm = load(prog, device="cuda", precision=precision, radial="exact")
            tm.engine.tile_rows = 4
            tm.engine.keep_tiles = keep
            r = engine_on_oracle_graph(tm, o)
            tag = f"{{name}}/{{precision}}/{{keep}}"
            out[tag + "/ws"] = tm.engine.memory_report()["op_workspaces"]
            out.update({{f"{{tag}}/{{k}}": r[k] for k in ("energy", "forces", "stress")}})
np.savez({out!r}, **out)
"""


def test_cuda_exact_per_tile_weights_match_graph_sized(tmp_path):
    """Tiled calls compute the exact radial weights per tile, only the groups each conv or edge_sum reads (
    TM_REX_VIEW=0: graph-sized, as before, read once per process, so in subprocesses), replaying or keeping the
    tiled layers: same result to rounding (the GEMMs see other row counts), and the weights held are a tile's, not
    the graph's."""
    import os
    import subprocess
    import sys

    names = ("density", "agnesi_zbl")
    tests = os.path.join(os.path.dirname(__file__), "..", "..")
    got = {}
    for flag in ("1", "0"):
        out = tmp_path / f"view{flag}.npz"
        code = _VIEW.format(tests=tests, names=names, out=str(out))
        subprocess.run([sys.executable, "-c", code], env=dict(os.environ, TM_REX_VIEW=flag), check=True)
        got[flag] = np.load(out)
    for name in names:
        for precision in ("fp64", "fp32"):
            tol = 1e-12 if precision == "fp64" else 1e-5
            for keep in (0, 1):
                tag = f"{name}/{precision}/{keep}"
                for k in ("energy", "forces", "stress"):
                    a, b = got["0"][f"{tag}/{k}"], got["1"][f"{tag}/{k}"]
                    assert rel(a, b) < tol, (tag, k, rel(a, b))
                ws1, ws0 = int(got["1"][tag + "/ws"]), int(got["0"][tag + "/ws"])
                assert ws1 < ws0, (tag, ws1, ws0)


@pytest.mark.slow
def test_cuda_exact_large_system_runs_in_tiles():
    """A system whose graph-sized exact radial weights exceed the GPU runs in tiles that compute them per tile:
    it agrees with the spline radial on the same structure. With TM_REX_VIEW=0 (graph-sized weights) it
    still fails up front with an out-of-memory error naming the remedies, and the engine stays usable."""
    import os
    import subprocess
    import sys

    import torch

    from support.helpers import omat_checkpoint

    model = omat_checkpoint()
    bench = os.path.join(os.path.dirname(__file__), "..", "..", "..", "bench")
    sys.path.insert(0, bench)
    from memory_breakdown import perovskite

    tm = load(model, device="cuda", precision="fp64", radial="exact")
    free, _ = torch.cuda.mem_get_info()
    small = perovskite(3)
    tm.compute(small, forces=True, stress=True)
    per_edge = tm.engine.memory_report()["op_workspaces"] / tm.engine.memory_report()["n_edges"]
    n = 4
    while perovskite(1).get_global_number_of_atoms() * n**3 * 74 * per_edge < 1.5 * free:  # about 74 edges per atom
        n += 2
    big = perovskite(n)
    res = tm.compute(big, forces=True, stress=True, max_atoms=10**9)
    assert tm.engine.memory_report()["tile_rows_active"] > 0
    tm.engine.release_workspace()
    ref = load(model, device="cuda", precision="fp64").compute(big, forces=True, stress=True, max_atoms=10**9)
    # spline tables agree with the exact radial to ~1e-8 eV/atom and 2e-6 eV/A on this model
    assert abs(res["energy"] - ref["energy"]) / len(big) < 1e-6, (res["energy"], ref["energy"])
    assert np.abs(res["forces"] - ref["forces"]).max() < 1e-4
    code = (f"import sys; sys.path.insert(0, {bench!r}); import torch\n"
            "from memory_breakdown import perovskite\nfrom turbomace import load\n"
            f"tm = load({model!r}, device='cuda', precision='fp64', radial='exact')\n"
            "try:\n"
            f"    tm.compute(perovskite({n}), forces=True, stress=True, max_atoms=10**9)\n"
            "except torch.cuda.OutOfMemoryError as e:\n"
            "    assert 'spline_mem_budget' in str(e) and 'exact radial MLP' in str(e), str(e)\n"
            "    print('OOM-OK')\n")
    p = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, TM_REX_VIEW="0"), check=True,
                       capture_output=True, text=True)
    assert "OOM-OK" in p.stdout, p.stdout + p.stderr


@pytest.mark.parametrize("precision", ["fp32"])
def test_cuda_tiled_exact_to_spline_releases_weights(precision, variant_cases):
    """Changing a tiled exact engine to splines releases its per-view weight buffers."""
    prog, o = variant_cases("density")[0]
    tm = load(prog, device="cuda", precision=precision, radial="exact")
    tm.engine.tile_rows = 4
    engine_on_oracle_graph(tm, o, version=1)
    exact = tm.engine.memory_report()
    assert exact["spline_tables"] == 0
    assert any(k.startswith("radial ") and k.endswith(" exact") for k in exact)
    exact_workspace = exact["op_workspaces"]
    assert exact_workspace > 0

    tm.engine.set_options(True, tm.spline_tol, 1 << 30)
    got = engine_on_oracle_graph(tm, o, version=2)
    fresh = load(prog, device="cuda", precision=precision)
    fresh.engine.tile_rows = 4
    expected = engine_on_oracle_graph(fresh, o, version=2)
    report = tm.engine.memory_report()
    rows = {k: v for k, v in report.items() if k.startswith("radial ")}
    assert rows and all(not k.endswith(" exact") and v > 0 for k, v in rows.items())
    assert report["spline_tables"] == sum(rows.values()) == fresh.engine.memory_report()["spline_tables"]
    workspace = report["op_workspaces"]
    assert workspace == fresh.engine.memory_report()["op_workspaces"]
    assert workspace < exact_workspace
    tol = 1e-12 if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "stress"):
        assert rel(expected[k], got[k]) < tol, k


@pytest.mark.parametrize("name", ["att"])
@pytest.mark.parametrize("precision", ["fp32"])
def test_cuda_partial_tiling_budgets_graph_sized_exact_weights(name, precision, variant_cases):
    """Attention's first convolution stays untiled, so its radial budget must still cover every edge."""
    prog, o = variant_cases(name)[0]
    untiled = load(prog, device="cuda", precision=precision, radial="exact")
    untiled.engine.auto_tile = False
    expected = engine_on_oracle_graph(untiled, o)
    full_report = untiled.engine.memory_report()
    assert full_report["tile_rows_active"] == 0
    assert full_report["radial_exact_planned"] > 0

    tiled = load(prog, device="cuda", precision=precision, radial="exact")
    tiled.engine.tile_rows = 4
    got = engine_on_oracle_graph(tiled, o)
    report = tiled.engine.memory_report()
    assert report["tile_rows_active"] == 4
    assert report["radial_exact_planned"] == full_report["radial_exact_planned"]
    # DeviceBuffer reserves up to 25% above each requested size for subsequent growth.
    assert report["radial_exact_held"] <= report["radial_exact_planned"] * 1.25
    tol = 1e-12 if precision == "fp64" else 1e-5
    for k in ("energy", "forces", "stress"):
        assert rel(expected[k], got[k]) < tol, k
