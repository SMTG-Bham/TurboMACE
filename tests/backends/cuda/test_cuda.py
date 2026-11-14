"""CUDA backend: kernel paths, switches, fallbacks and front ends (run on a GPU node). Parity of every variant
with the CPU engine and mace-torch, and determinism, are tests/qualification/test_q1_parity.py."""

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

from support.helpers import (gpu_spline_table, load_spline_for_accuracy, mace_oracle, make_model,  # noqa: E402
                             sample_structures)
from support.model_cases import engine_on_oracle_graph  # noqa: E402
from turbomace import load  # noqa: E402
from turbomace.export.mace_export import export_model  # noqa: E402


@pytest.mark.parametrize("hidden", ["96x0e+96x1o", "128x0e+128x1o"])  # three and two channels per thread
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


def test_cuda_spline_budget_notice_names_the_option():
    """Over the spline budget CUDA falls back to the exact MLP (#23) with a notice that says how much the tables
    need and how to raise the budget (#21)."""
    from turbomace import TurboMACEWarning

    tm = load(export_model(make_model()), device="cuda", spline_mem_budget=1)
    with pytest.warns(TurboMACEWarning, match=r"need .* MB.*exact radial MLP.*set_options"):
        tm.compute(sample_structures()[0])
    assert load(export_model(make_model()), device="cuda").spline_mem_budget >= 512 << 20


def test_cuda_torchsim():
    from torch_sim.models.interface import validate_model_outputs
    from turbomace.torchsim import TorchSimModel

    model = make_model(zs=(1, 6, 8, 12, 14, 26))
    gpu = load(export_model(model), device="cuda")
    validate_model_outputs(TorchSimModel(gpu), torch.device("cuda"), torch.float64)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_atomic_energy_output_modes(precision, variant_cases):
    """Run in a fresh process with TM_GRAPH=1 to force capture and replay."""
    from turbomace.neighbors import build_graph

    (prog, _), = variant_cases()
    gpu = load(prog, device="cuda", precision=precision)
    cpu = load(prog)
    structures = sample_structures()[::-1]
    graph, _, _ = build_graph(structures, gpu.r_max, gpu.species_of)
    graph.version = 19
    with gpu_spline_table():  # fp64 compared at 1e-11: the CPU reference reads the GPU's double table (#294)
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
    """Keep generic kernels qualified even when JIT kernels are the default: the parity test (fp64 against the
    CPU engine, fp32 against mace-torch) of corr4, residual and att with TM_JIT=0 in a fresh process."""
    test_file = Path(__file__).resolve().parents[2] / "qualification" / "test_q1_parity.py"
    cases = [f"test_cuda_fp64_against_cpu_and_fp32_against_mace[{n}]" for n in ("corr4", "residual", "att")]
    env = os.environ.copy()
    env.update(TM_JIT="0", TM_GRAPH="0")
    env.pop("TM_PROFILE", None)
    # Kernel switches can be cached on first use, so isolate this configuration.
    # Explicit existing node IDs also prevent recursive execution of this test.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-W", "ignore",
         *(f"{test_file}::{case}" for case in cases)],
        cwd=test_file.parents[2], env=env, capture_output=True, text=True, timeout=300,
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
def test_cuda_compute_matches_host_graph(variant, variant_cases):
    """compute() on CUDA (GPU neighbour list, chunks) gives the outputs of the host-graph path."""
    from turbomace.neighbors import build_graph

    (prog, _), = variant_cases("residual" if variant == "default" else variant)
    gpu = load(prog, device="cuda", spline_tol=1e-10)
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


def test_cuda_compute_backs_off_on_out_of_memory(monkeypatch, variant_cases):
    """An out-of-memory chunk is retried at half the size; one structure that does not fit raises."""
    (prog, _), = variant_cases()
    gpu = load(prog, device="cuda")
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


def test_cuda_compute_small_calls_use_host_neighbour_list(monkeypatch, variant_cases):
    """Under 128 atoms per call the host list is faster, so compute() does not take the GPU path."""
    (prog, _), = variant_cases()
    gpu = load(prog, device="cuda")
    structures = _mixed_structures(0)
    assert sum(len(a) for a in structures) < 128
    calls = []
    real = type(gpu)._compute_cuda
    monkeypatch.setattr(type(gpu), "_compute_cuda", lambda self, *a: calls.append(1) or real(self, *a))
    gpu.compute(structures)
    assert not calls
    gpu.compute(structures * 3)
    assert calls
