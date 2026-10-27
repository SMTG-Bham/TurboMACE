"""CUDA backend: parity with the CPU engine and with mace-torch (run on a GPU node)."""

import numpy as np
import pytest
import torch

import turbomace._core as core

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (core.has_cuda and torch.cuda.is_available()), reason="needs CUDA build and device")]

from helpers import FEATURES, make_model, mace_oracle, sample_structures  # noqa: E402
from test_engine_cpu import check, engine_on_oracle_graph  # noqa: E402
from test_export_reference import ENERGY_ONLY, VARIANTS  # noqa: E402
from turbomace import load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402
from turbomace.reference.executor import compute as ref_compute  # noqa: E402


@pytest.mark.parametrize("name", list(VARIANTS))
def test_cuda_matches_cpu_and_mace(name):
    kw = VARIANTS[name]
    model = make_model(**kw)
    for head in (kw.get("heads") or [None]):
        prog = export_model(model, head=head)
        cpu = load(prog, radial="spline", spline_tol=1e-10)
        gpu = load(prog, device="cuda", spline_tol=1e-10)
        o = mace_oracle(model, sample_structures(), head=head,
                        features=FEATURES if kw.get("embedding") else None)
        a = engine_on_oracle_graph(cpu, o)
        b = engine_on_oracle_graph(gpu, o)
        for k in ("energy", "forces", "stress"):
            # 1e-11 absolute, scaled up only for models with huge outputs (summation order differs)
            tol = 1e-11 * max(1.0, np.abs(a[k]).max())
            assert np.abs(a[k] - b[k]).max() < tol, (name, k)
        if name in ENERGY_ONLY:  # mace-torch forces are wrong here: use the FD-checked reference
            ref = ref_compute(prog, o["positions"], o["species"], o["edge_index"],
                              o["unit_shifts"], o["cell"], o["batch"], o["n_systems"])
            o = dict(o, forces=ref["forces"], stress=ref["stress"])
        check(o, b, 1e-6, 1e-5, 1e-6)


def test_cuda_deterministic():
    model = make_model()
    gpu = load(export_model(model), device="cuda")
    o = mace_oracle(model, sample_structures())
    r1 = engine_on_oracle_graph(gpu, o, version=3)
    r2 = engine_on_oracle_graph(gpu, o, version=3)
    assert np.array_equal(r1["forces"], r2["forces"])
    assert np.array_equal(r1["energy"], r2["energy"])


def test_cuda_torchsim():
    import torch_sim as ts
    from torch_sim.models.interface import validate_model_outputs
    from turbomace.torchsim import TorchSimModel

    model = make_model(zs=(1, 6, 8, 12, 14, 26))
    gpu = load(export_model(model), device="cuda")
    validate_model_outputs(TorchSimModel(gpu), torch.device("cuda"), torch.float64)


FP32_VARIANTS = ["residual", "density", "agnesi_zbl", "corr4", "three_layers", "nonlinear", "att",
                 "per_layer_corr", "embedding"]


@pytest.mark.parametrize("name", FP32_VARIANTS)
def test_cuda_fp32_matches_mace(name):
    """fp32 features: energy/forces/stress within fp32 tolerances of mace-torch (fp64)."""
    kw = VARIANTS[name]
    model = make_model(**kw)
    for head in (kw.get("heads") or [None]):
        prog = export_model(model, head=head)
        gpu = load(prog, device="cuda", precision="fp32")
        o = mace_oracle(model, sample_structures(), head=head,
                        features=FEATURES if kw.get("embedding") else None)
        b = engine_on_oracle_graph(gpu, o)
        check(o, b, 2e-5, 2e-4, 2e-5)


def test_cuda_fp32_deterministic():
    model = make_model()
    gpu = load(export_model(model), device="cuda", precision="fp32")
    o = mace_oracle(model, sample_structures())
    r1 = engine_on_oracle_graph(gpu, o, version=3)
    r2 = engine_on_oracle_graph(gpu, o, version=3)
    assert np.array_equal(r1["forces"], r2["forces"])
    assert np.array_equal(r1["energy"], r2["energy"])


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_atomic_energy_output_modes(precision):
    """Run in a fresh process with TM_GRAPH=1 to force capture and replay."""
    from turbomace.neighbors import build_graph

    prog = export_model(make_model())
    gpu = load(prog, device="cuda", precision=precision)
    cpu = load(prog)
    structures = sample_structures()[::-1]
    graph, _, _ = build_graph(structures, gpu.r_max, gpu.species_of)
    graph.version = 19
    expected = cpu.compute_graph(graph, node_energy=True)
    # The third consecutive call exercises replay when CUDA graphs are enabled:
    # the first call changes the key, and the second captures and launches.
    for derivatives in (False, True):
        for want_atomic in (False, False, False, True, True, True, False, False, False):
            result = gpu.compute_graph(graph, forces=derivatives, virial=derivatives,
                                       node_energy=want_atomic)
            assert ("node_energy" in result) == want_atomic
            if want_atomic:
                np.testing.assert_allclose(result["node_energy"], expected["node_energy"],
                                           rtol=0, atol=2e-5 if precision == "fp32" else 1e-11)
                totals = np.bincount(graph.system, weights=result["node_energy"])
                np.testing.assert_allclose(totals, result["energy"], rtol=0, atol=1e-10)
