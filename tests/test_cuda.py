"""CUDA backend: parity with the CPU engine and with mace-torch (run on a GPU node)."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import turbomace._core as core

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not (core.has_cuda and torch.cuda.is_available()), reason="needs CUDA build and device")]

from helpers import (FEATURES, assert_spline_tables_used, load_spline_for_accuracy,
                     make_model, mace_oracle, sample_structures)  # noqa: E402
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
        cpu = load_spline_for_accuracy(prog)
        gpu = load_spline_for_accuracy(prog, device="cuda")
        o = mace_oracle(model, sample_structures(), head=head,
                        features=FEATURES if kw.get("embedding") else None)
        a = engine_on_oracle_graph(cpu, o)
        b = engine_on_oracle_graph(gpu, o)
        assert_spline_tables_used(cpu)
        assert_spline_tables_used(gpu)
        for k in ("energy", "forces", "stress"):
            # Relative to the output magnitude. The CPU modules built with FMA and AVX (TM_ISA=v3, v4)
            # sum in a different order from CUDA: about 2e-11 for ordinary models and up to 1e-9
            # where outputs reach 1e29 (chebyshev with random weights). TM_ISA=base meets 1e-11.
            tol = 1e-9 * max(1.0, np.abs(a[k]).max())
            assert np.abs(a[k] - b[k]).max() < tol, (name, k)
        if name in ENERGY_ONLY:  # mace-torch forces are wrong here: use the FD-checked reference
            ref = ref_compute(prog, o["positions"], o["species"], o["edge_index"],
                              o["unit_shifts"], o["cell"], o["batch"], o["n_systems"])
            o = dict(o, forces=ref["forces"], stress=ref["stress"])
        check(o, b, 1e-6, 1e-5, 1e-6)


@pytest.mark.parametrize("hidden", ["64x0e+64x1o", "96x0e", "96x0e+96x1o", "128x0e+128x1o"])
def test_cuda_wide_channels_match_cpu(hidden):
    """Channel counts that select several channels per thread in the specialised conv kernels (2 for multiples
    of 64, 3 for multiples of 96, e.g. MACE-OFF23 small) agree with the CPU engine."""
    model = make_model(hidden=hidden, max_ell=2, correlation=2)
    prog = export_model(model)
    cpu = load_spline_for_accuracy(prog)
    gpu = load_spline_for_accuracy(prog, device="cuda")
    o = mace_oracle(model, sample_structures())
    a = engine_on_oracle_graph(cpu, o)
    b = engine_on_oracle_graph(gpu, o)
    for k in ("energy", "forces", "stress"):
        tol = 1e-9 * max(1.0, np.abs(a[k]).max())
        assert np.abs(a[k] - b[k]).max() < tol, (hidden, k)


def test_cuda_tf32_switch():
    """engine.tf32 (opt-in) runs the dense layers on TF32 tensor cores: float32 results move by about the TF32
    rounding, switching it off restores the same bits, and float64 is unaffected."""
    model = make_model(hidden="32x0e+32x1o", max_ell=2, correlation=2)
    prog = export_model(model)
    structures = sample_structures()
    for precision in ("fp32", "fp64"):
        tm = load(prog, device="cuda", precision=precision)
        assert tm.engine.tf32 is False
        ref = tm.compute(structures)
        tm.engine.tf32 = True
        on = tm.compute(structures)
        tm.engine.tf32 = False
        off = tm.compute(structures)
        for k in ("energy", "forces", "stress"):
            assert np.array_equal(np.asarray(ref[k]), np.asarray(off[k])), (precision, k)
            d = np.abs(np.asarray(on[k]) - np.asarray(ref[k])).max() / (np.abs(np.asarray(ref[k])).max() + 1e-30)
            if precision == "fp64":
                assert d == 0, (k, d)
            else:
                assert d < 1e-2, (k, d)


def test_cuda_spline_budget_error_names_the_option():
    """Over the spline budget CUDA cannot fall back to the exact MLP: the error says how much the tables need
    and how to raise the budget (#21)."""
    tm = load(export_model(make_model()), device="cuda", spline_mem_budget=1)
    with pytest.raises(RuntimeError, match=r"spline_mem_budget=bytes.*need .* MB"):
        tm.compute(sample_structures()[0])
    assert load(export_model(make_model()), device="cuda").spline_mem_budget >= 512 << 20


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


def test_cuda_generic_convolution_fallback():
    """Keep generic kernels qualified even when JIT kernels are the default."""
    test_file = Path(__file__).resolve()
    cases = [
        "test_cuda_fp32_matches_mace[corr4]",
        "test_cuda_fp32_matches_mace[residual]",
        "test_cuda_matches_cpu_and_mace[corr4]",
        "test_cuda_matches_cpu_and_mace[att]",
    ]
    env = os.environ.copy()
    env.update(TM_JIT="0", TM_GRAPH="0")
    env.pop("TM_PROFILE", None)
    # Kernel switches can be cached on first use, so isolate this configuration.
    # Explicit existing node IDs also prevent recursive execution of this test.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-W", "ignore",
         *(f"{test_file}::{case}" for case in cases)],
        cwd=test_file.parent.parent, env=env, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, (
        f"Generic CUDA convolution parity failed (exit {result.returncode}).\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def _mixed_structures(seed=0):
    """Periodic, triclinic-with-self-images and non-periodic structures, plus a partially periodic slab."""
    from ase.build import bulk

    out = sample_structures(seed=seed)
    slab = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 1)
    slab.set_atomic_numbers(np.random.default_rng(seed).choice((1, 6, 8), size=len(slab)))
    slab.rattle(0.05, seed=seed)
    slab.pbc = (True, True, False)
    slab.center(vacuum=4.0, axis=2)
    return out + [slab]


@pytest.mark.parametrize("variant", ["default", "embedding"])
def test_cuda_compute_matches_host_graph(variant):
    """compute() on CUDA (GPU neighbour list, chunks) gives the outputs of the host-graph path."""
    from turbomace.neighbors import build_graph

    kw = VARIANTS.get(variant, {})
    gpu = load(export_model(make_model(**kw)), device="cuda", spline_tol=1e-10)
    structures = (_mixed_structures(0) + _mixed_structures(1) + _mixed_structures(2))[::-1]
    assert sum(len(a) for a in structures) >= 128  # enough atoms for the GPU path (below 128, the host list)
    for s, at in enumerate(structures):
        at.info.update(total_charge=float(s % 3) - 1.0, total_spin=1.0 + s % 2)
    g, cells, pbcs = build_graph(structures, gpu.r_max, gpu.species_of)
    expected = gpu._compute_built(structures, g, cells, pbcs, True, True, True, False)
    n_max = max(len(a) for a in structures)
    for max_atoms in (None, n_max, 1):  # one call, several chunks, one structure per chunk
        got = gpu.compute(structures, node_energy=True, max_atoms=max_atoms)
        assert set(got) == set(expected)
        for k in expected:
            assert got[k].shape == expected[k].shape, k
            tol = 1e-9 * max(1.0, np.abs(expected[k]).max())
            assert np.abs(got[k] - expected[k]).max() < tol, (variant, max_atoms, k)
    assert not np.any(got["stress"][[i for i, a in enumerate(structures) if not a.pbc.all()]])
    one = gpu.compute(structures[0], node_energy=True)
    assert np.ndim(one["energy"]) == 0 and one["stress"].shape == (3, 3)
    assert abs(one["energy"] - expected["energy"][0]) < 1e-9 * max(1.0, abs(expected["energy"][0]))
    gen = gpu.compute(a for a in structures)  # any iterable is a batch
    assert gen["energy"].shape == (len(structures),)


def test_cuda_compute_backs_off_on_out_of_memory(monkeypatch):
    """An out-of-memory chunk is retried at half the size; one structure that does not fit raises."""
    gpu = load(export_model(make_model()), device="cuda")
    structures = _mixed_structures(0) * 3
    expected = gpu.compute(structures)
    real = type(gpu)._compute_chunk_cuda
    sizes, limit = [], [40]  # the largest structure (the slab) has 32 atoms

    def limited(self, atoms_list, *args):
        n = sum(len(a) for a in atoms_list)
        sizes.append(n)
        if n > limit[0]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
        return real(self, atoms_list, *args)

    monkeypatch.setattr(type(gpu), "_compute_chunk_cuda", limited)
    got = gpu.compute(structures, max_atoms=10_000)
    assert sizes[0] == sum(len(a) for a in structures) and max(sizes[1:]) < sizes[0]
    for k in expected:
        np.testing.assert_allclose(got[k], expected[k], rtol=0, atol=1e-9 * max(1.0, np.abs(expected[k]).max()))
    limit[0] = 20
    with pytest.raises(torch.cuda.OutOfMemoryError):
        gpu._compute_cuda([max(structures, key=len)], True, True, False, True, None)


def test_cuda_compute_small_calls_use_host_neighbour_list(monkeypatch):
    """Under 128 atoms per call the host list is faster, so compute() does not take the GPU path."""
    gpu = load(export_model(make_model()), device="cuda")
    structures = _mixed_structures(0)
    assert sum(len(a) for a in structures) < 128
    calls = []
    real = type(gpu)._compute_cuda
    monkeypatch.setattr(type(gpu), "_compute_cuda", lambda self, *a: calls.append(1) or real(self, *a))
    gpu.compute(structures)
    assert not calls
    gpu.compute(structures * 3)
    assert calls
