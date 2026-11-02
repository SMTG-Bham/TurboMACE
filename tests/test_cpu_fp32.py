"""CPU fp32 engine: float32 features and activations, float64 geometry and outputs."""

import numpy as np
import pytest

from helpers import sample_structures
from model_cases import VARIANTS, check, engine_on_oracle_graph
from turbomace import load

@pytest.mark.parametrize("radial", ["spline", "exact"])
@pytest.mark.parametrize("name", list(VARIANTS))
def test_cpu_fp32_every_variant_matches_mace(name, radial, variant_cases):
    """Every architecture variant and head, splined and exact radial functions, against mace-torch (#23, V1).

    The tolerances scale with the outputs (2e-5 eV/atom, 2e-4 eV/A, 2e-5 eV/A^3 times max(1, |reference|)), as
    for CUDA fp32 in tests/qualification/test_q1_parity.py; chebyshev's forces and stress come from the
    finite-difference-checked reference executor (mace-torch's Chebyshev basis has no autograd).
    """
    for prog, o in variant_cases(name, reference_forces=True):
        tm = load(prog, precision="fp32", radial=radial)
        check(o, engine_on_oracle_graph(tm, o), 2e-5, 2e-4, 2e-5)


@pytest.mark.parametrize("name", ["residual", "corr4", "att"])
def test_cpu_fp32_close_to_fp64_engine(name, variant_cases):
    (prog, o), = variant_cases(name)
    a = engine_on_oracle_graph(load(prog, spline_tol=1e-10), o)
    b = engine_on_oracle_graph(load(prog, precision="fp32", spline_tol=1e-10), o)
    for k, tol in (("energy", 2e-5), ("forces", 2e-4), ("stress", 2e-5)):
        scale = max(1.0, np.abs(a[k]).max())
        assert np.abs(a[k] - b[k]).max() < tol * scale, (name, k)
        assert b[k].dtype == np.float64


def test_cpu_fp32_exact_radial_matches_mace(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, precision="fp32", radial="exact")
    check(o, engine_on_oracle_graph(tm, o), 2e-5, 2e-4, 2e-5)


def test_cpu_fp32_deterministic(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, precision="fp32")
    r1 = engine_on_oracle_graph(tm, o, version=3)
    r2 = engine_on_oracle_graph(tm, o, version=3)
    assert np.array_equal(r1["forces"], r2["forces"])
    assert np.array_equal(r1["energy"], r2["energy"])
    assert np.array_equal(r1["stress"], r2["stress"])


def test_cpu_fp32_node_energy_sums_to_total(variant_cases):
    (prog, _), = variant_cases()
    tm = load(prog, precision="fp32")
    atoms = sample_structures()
    res = tm.compute(atoms, node_energy=True)
    sizes = np.cumsum([0] + [len(a) for a in atoms])
    sums = [res["node_energy"][i:j].sum() for i, j in zip(sizes[:-1], sizes[1:])]
    np.testing.assert_allclose(sums, res["energy"], atol=1e-9)


def test_cpu_fp32_spline_options_rebuild_tables(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, precision="fp32", spline_tol=1e-4)
    coarse = engine_on_oracle_graph(tm, o, version=1)
    tm.engine.set_options(True, 1e-9, 512 << 20)
    fine = engine_on_oracle_graph(tm, o, version=2)
    fresh = engine_on_oracle_graph(load(prog, precision="fp32", spline_tol=1e-9), o, version=1)
    assert np.array_equal(fine["forces"], fresh["forces"])
    assert tm.spline_error <= 1e-4
    assert coarse["forces"].shape == fine["forces"].shape
