"""Alchemical mixing on the CUDA engine against the native CPU engine (tests/parity/test_alchemical_native.py
checks the CPU engine against the reference executor).

fp64 with exact radial functions matches the CPU to rounding (the summation orders differ); fp64 with spline tables
matches a CPU engine that reads the GPU's table; fp32 agrees to float32 rounding. Ordinary calls before and after a
weighted call give the same bits (also when they replay a CUDA graph). Where the forward convolution shares angular
products, the first weighted call replaces it for good, and later ordinary calls agree to rounding."""

import os

import numpy as np
import pytest
import torch
from ase import Atoms

from support.devices import requires_cuda
from support.helpers import gpu_spline_table
from turbomace import TurboMACE
from turbomace._testing import make_model
from turbomace.alchemical import Alchemical
from turbomace.export.mace_export import export_model
from turbomace.program import Program

pytestmark = [pytest.mark.cuda, requires_cuda]

KEYS = ("energy", "forces", "stress", "dE_dlambda")
FP64 = dict.fromkeys(KEYS, 1e-10)
FP32 = dict.fromkeys(KEYS, 5e-5)
KW = dict(reference_element="H", candidates=["H", "C"])
ATOMS = Atoms("HOHO", positions=[[0, 0, 0], [1.1, 0.1, 0], [2, 1, 0.2], [0.2, 1.7, 0.5]],
              cell=[[3.7, 0, 0], [0.3, 4.1, 0], [0.4, 0.1, 4.3]], pbc=True)
ZBL_ATOMS = Atoms("HOH", positions=[[0, 0, 0], [.65, .05, 0], [.39, .52, .15]], cell=[4, 4, 4], pbc=True)
FRACTIONS = ([1.0, 0.0], [0.0, 1.0], [0.35, 0.65], [[0.35, 0.65], [0.8, 0.2]], [[0.0, 1.0], [0.5, 0.5]])


@pytest.fixture(scope="module", autouse=True)
def fp64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def _model(**options):
    model = make_model(hidden="3x0e+3x1o", max_ell=1, correlation=2, r_max=3.1, radial_MLP=(4,), mlp="3x0e", seed=21,
                       **options)
    with torch.no_grad():
        for interaction in model.interactions:
            if hasattr(interaction, "beta"):
                interaction.alpha.fill_(1.7)
                interaction.beta.fill_(0.45)
    return export_model(model)


CASES = {
    "plain": {},
    "agnesi": dict(distance_transform="Agnesi"),
    "density": dict(block="RealAgnosticDensityResidualInteractionBlock",
                    first_block="RealAgnosticDensityInteractionBlock"),
    "density-nocut": dict(block="RealAgnosticDensityResidualInteractionBlock",
                          first_block="RealAgnosticResidualInteractionBlock", apply_cutoff=False),
    "nonlinear-density": dict(block="RealAgnosticResidualNonLinearInteractionBlock",
                              first_block="RealAgnosticDensityInteractionBlock", apply_cutoff=False),
    "nonlinear": dict(block="RealAgnosticResidualNonLinearInteractionBlock",
                      first_block="RealAgnosticResidualNonLinearInteractionBlock"),
    "zbl": dict(pair_repulsion=True),
    # attention: the first block folded into the radial op (export default), and only in the second layer (edge_mlp)
    "attention": dict(block="RealAgnosticAttResidualInteractionBlock",
                      first_block="RealAgnosticAttResidualInteractionBlock"),
    "attention-second": dict(block="RealAgnosticAttResidualInteractionBlock", apply_cutoff=False),
}


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_attention_unfolded_matches_cpu(monkeypatch, precision):
    # both attention blocks with their own edge networks (TM_ATT_PAIR=0): edge_mlp in both layers
    monkeypatch.setenv("TM_ATT_PAIR", "0")
    program = _model(**CASES["attention"])
    gpu = Alchemical(TurboMACE(program, device="cuda", precision=precision, radial="exact"), ATOMS, **KW)
    cpu = Alchemical(TurboMACE(program, radial="exact"), ATOMS, **KW)
    for fractions in FRACTIONS:
        _check(gpu, cpu, fractions, FP64 if precision == "fp64" else FP32)


def _diff(got, want):
    return {k: float(np.max(np.abs(np.asarray(got[k]) - np.asarray(want[k])))) for k in KEYS}


def _check(gpu, cpu, fractions, tol):
    got, want = gpu.compute(fractions), cpu.compute(fractions)
    d = _diff(got, want)
    print(fractions, " ".join(f"{k} {v:.2e}" for k, v in d.items()))
    for k, atol in tol.items():
        np.testing.assert_allclose(got[k], want[k], rtol=0, atol=atol, err_msg=k)
    return got


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("case", list(CASES))
def test_cuda_matches_cpu_exact(case, precision):
    program = _model(**CASES[case])
    atoms = ZBL_ATOMS if case == "zbl" else ATOMS
    gpu = Alchemical(TurboMACE(program, device="cuda", precision=precision, radial="exact"), atoms, **KW)
    cpu = Alchemical(TurboMACE(program, radial="exact"), atoms, **KW)
    for fractions in FRACTIONS:
        _check(gpu, cpu, fractions, FP64 if precision == "fp64" else FP32)


def test_cuda_spline_matches_cpu_on_the_gpu_table():
    program = _model()
    gpu = Alchemical(TurboMACE(program, device="cuda"), ATOMS, **KW)
    with gpu_spline_table():  # (the CPU engine builds its table at its first call)
        cpu = Alchemical(TurboMACE(program), ATOMS, **KW)
        cpu.compute([0.5, 0.5])
    for fractions in FRACTIONS:
        got, want = gpu.compute(fractions), cpu.compute(fractions)
        for k in KEYS:
            np.testing.assert_allclose(got[k], want[k], rtol=0, atol=1e-9 * max(1.0, np.abs(want[k]).max()),
                                       err_msg=k)


def test_cuda_weighted_call_after_shared_angular_products():
    # lmax 3: an ordinary forward assumes the harmonics of unit vectors, which edge weights scale
    program = export_model(make_model(seed=3))
    gpu = Alchemical(TurboMACE(program, device="cuda"), ATOMS, **KW)
    with gpu_spline_table():
        cpu = Alchemical(TurboMACE(program), ATOMS, **KW)
        cpu.compute([0.5, 0.5])
    before = gpu.model.compute([ATOMS])
    for fractions in FRACTIONS:
        got, want = gpu.compute(fractions), cpu.compute(fractions)
        for k in KEYS:
            np.testing.assert_allclose(got[k], want[k], rtol=0, atol=1e-9 * max(1.0, np.abs(want[k]).max()),
                                       err_msg=k)
    after = gpu.model.compute([ATOMS])
    for k in ("energy", "forces", "stress"):
        np.testing.assert_allclose(after[k], before[k], rtol=0, atol=1e-10, err_msg=k)


@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_cuda_finite_differences(radial):
    gpu = Alchemical(TurboMACE(_model(), device="cuda", radial=radial), ATOMS, **KW)
    fractions = np.array([[0.35, 0.65], [0.8, 0.2]])
    result = gpu.compute(fractions)
    h = 1e-5
    for site in range(2):
        delta = np.zeros_like(fractions)
        delta[site] = [-h, h]
        fd = (gpu.compute(fractions + delta)["energy"] - gpu.compute(fractions - delta)["energy"]) / (2 * h)
        np.testing.assert_allclose(fd, np.diff(result["dE_dlambda"][site])[0], rtol=1e-7, atol=1e-9)
    energies = []
    for sign in (1, -1):
        moved = ATOMS.copy()
        moved.positions[1, 0] += sign * h
        energies.append(Alchemical(gpu.model, moved, **KW).compute(fractions)["energy"])
    np.testing.assert_allclose((energies[0] - energies[1]) / (2 * h), -result["forces"][1, 0], rtol=1e-6, atol=1e-8)


def test_cuda_isolated_and_all_mixed():
    program = _model()
    for atoms, fractions in ((Atoms("H"), ([0.3, 0.7],)),
                             (Atoms("H3", positions=[[0, 0, 0], [0.8, 0.1, 0], [0.2, 1.1, 0]]),
                              ([0.4, 0.6], [[0.4, 0.6], [1, 0], [0.5, 0.5]]))):
        gpu = Alchemical(TurboMACE(program, device="cuda", radial="exact"), atoms, **KW)
        cpu = Alchemical(TurboMACE(program, radial="exact"), atoms, **KW)
        for f in fractions:
            _check(gpu, cpu, f, FP64)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_ordinary_calls_unchanged(precision):
    # weighted calls run directly and untiled; ordinary calls around them keep their bits, also the third call of a
    # graph version (CUDA-graph replay at this size unless TM_GRAPH=0)
    from turbomace.neighbors import build_graph

    model = TurboMACE(_model(pair_repulsion=True), device="cuda", precision=precision)
    other = Atoms("HOOH", positions=[[0, 0, 0], [0.9, 0.1, 0], [1.4, 1.2, 0.3], [2.2, 1.4, 0.1]],
                  cell=[4.1, 3.9, 4.0], pbc=True)
    graph, cells, pbcs = build_graph([other], model.r_max, model.species_of)
    graph.version = 4242
    before = [model.compute_graph(graph, cells=cells, pbc=pbcs, forces=True, virial=True) for _ in range(3)]
    scan = Alchemical(model, ATOMS, **KW)
    scan.compute([0.3, 0.7])
    after = [model.compute_graph(graph, cells=cells, pbc=pbcs, forces=True, virial=True) for _ in range(3)]
    scan.compute([[0.3, 0.7], [0.6, 0.4]])
    after += [model.compute_graph(graph, cells=cells, pbc=pbcs, forces=True, virial=True) for _ in range(3)]
    assert not model.engine.alchemical
    for got in after:
        for k in before[0]:
            np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(before[0][k]), err_msg=k)


def test_cuda_refusals():
    program = _model()
    model = TurboMACE(program, device="cuda", radial="exact")
    scan = Alchemical(model, ATOMS, **KW)
    engine = model.engine
    with pytest.raises(ValueError, match="finite"):
        engine.set_alchemical_weights(np.array([np.nan]), np.zeros(0))
    scan.compute([0.5, 0.5])  # clears the weights when it returns
    (_, arrays), = scan._arrays.values()
    with pytest.raises(RuntimeError, match="no alchemical edge gradient"):
        engine.alchemical_edge_grad(np.zeros(len(arrays["sender"])))
    engine.tile_rows = 2
    try:
        with pytest.raises(ValueError, match="untiled"):
            scan.compute([0.5, 0.5])
        assert not engine.alchemical
    finally:
        engine.tile_rows = 0
    with pytest.raises(ValueError, match="one node weight per atom"):
        engine.set_alchemical_weights(np.ones(2), np.ones(3))
        try:
            scan._compute_cuda(arrays, np.zeros(1), np.zeros((4, 3)), np.zeros((1, 3, 3)), np.zeros(4))
        finally:
            engine.set_alchemical_weights(np.zeros(0), np.zeros(0))
    scan.compute([0.5, 0.5])  # usable after the refusals


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("TM_OMAT_TMACE"), reason="set TM_OMAT_TMACE to MACE-OMAT-0 medium")
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_trained_omat_srtio3(precision):
    from bench.suite import perovskite

    program = Program.load(os.environ["TM_OMAT_TMACE"])
    atoms = perovskite(1, seed=0, rattle=0.02)
    kw = dict(reference_element="Sr", candidates=["Sr", "Ba"])
    gpu = Alchemical(TurboMACE(program, device="cuda", precision=precision, radial="exact"), atoms, **kw)
    cpu = Alchemical(TurboMACE(program, radial="exact"), atoms, **kw)
    tol = FP64 if precision == "fp64" else dict(energy=1e-3, forces=1e-3, stress=1e-4, dE_dlambda=1e-3)
    for fractions in ([1.0, 0.0], [0.0, 1.0], [0.65, 0.35]):
        got = _check(gpu, cpu, fractions, tol)
    if precision == "fp64":
        h = 1e-5
        delta = np.array([-h, h])
        fr = np.array([0.65, 0.35])
        fd = (gpu.compute(fr + delta)["energy"] - gpu.compute(fr - delta)["energy"]) / (2 * h)
        np.testing.assert_allclose(np.diff(got["dE_dlambda"])[0], fd, rtol=1e-7, atol=1e-8)
