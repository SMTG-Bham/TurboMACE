"""SM75 source-build qualification on a T4 or RTX 20-series device."""

import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python


_CASE = r"""
import sys

import numpy as np
from ase.build import bulk

from turbomace import load
from turbomace.neighbors import build_graph

path, precision = sys.argv[1:]
tol = 1e-10 if precision == "fp64" else 1e-7
cpu = load(path, device="cpu", precision="fp64", radial="spline", spline_tol=1e-10)
gpu = load(path, device="cuda", precision=precision, radial="spline", spline_tol=tol)
atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
del atoms[7]
atoms.rattle(0.03, seed=76)
g, *_ = build_graph([atoms], cpu.r_max + 0.5, cpu.species_of)
dg = gpu.device_graph(g)
for step in range(8):
    x = atoms.positions.copy()
    x[0, 1] += 0.005 * step
    g.positions = x
    dg.positions = x
    ref = cpu.compute_graph(g, forces=True, virial=True)
    val = gpu.compute_graph(dg, forces=True, virial=True)
    for key, divisor, limit in (("energy", len(atoms), 2e-5), ("forces", 1, 2e-4),
                                ("dE_dstrain", atoms.get_volume(), 2e-5)):
        a, b = ref[key] / divisor, val[key] / divisor
        if precision == "fp64":
            limit = 1e-9
        error = np.max(np.abs(a - b))
        assert error <= limit * max(1, np.max(np.abs(a))), (key, step, precision, error)
report = gpu.engine.memory_report()
assert report["cuda_graph_captures"] == 1 and report["cuda_graph_replays"] > 0, report
"""


@pytest.mark.cuda
@requires_cuda
def test_sm75_source_build(tmp_path):
    import torch

    if torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("requires SM75 hardware")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = tmp_path / "si.tmace"
    export_model(make_model(hidden="64x0e+64x1o", max_ell=2, correlation=2, zs=(14,), r_max=5.5)).save(str(path))
    for precision in ("fp64", "fp32", "mixed"):
        for jit in ("0", "1"):
            options = {"TM_GRAPH": "1", "TM_JIT": jit, "TM_DEBUG": "1", "TM_SPLINE_PACK": "0"}
            if jit == "0":
                # Overrides must also respect device capability.
                options.update(TM_LIN_TC="2", TM_LIN_BIG="1", TM_LIN_SMALL="1", TM_REX_TC="1")
            env = python_env(options, remove=("TM_PROFILE", "TM_DETERMINISTIC", "TM_GRAPH_MAX", "TM_NVRTC_LIBRARY",
                                              "TM_LIN_TC", "TM_LIN_BIG", "TM_LIN_SMALL", "TM_REX_TC"))
            result = run_python(_CASE, path, precision, env=env, cwd=ROOT)
            assert ("conv: NVRTC kernels" in result.stderr) == (jit == "1"), result.stderr
            assert result.stderr.count("cuda graph: instantiated") == 1, result.stderr
