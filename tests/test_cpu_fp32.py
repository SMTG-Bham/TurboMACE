"""CPU fp32 engine: float32 features and activations, float64 geometry and outputs."""

import numpy as np
import pytest

from helpers import FEATURES, make_model, mace_oracle, sample_structures
from test_engine_cpu import check, engine_on_oracle_graph
from test_export_reference import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model

FP32_VARIANTS = ["residual", "density", "agnesi_zbl", "corr4", "three_layers", "nonlinear", "att",
                 "per_layer_corr", "embedding"]


@pytest.mark.parametrize("name", FP32_VARIANTS)
def test_cpu_fp32_matches_mace(name):
    """fp32 features: energy/forces/stress within fp32 tolerances of mace-torch (fp64)."""
    kw = VARIANTS[name]
    model = make_model(**kw)
    for head in (kw.get("heads") or [None]):
        prog = export_model(model, head=head)
        tm = load(prog, precision="fp32")
        o = mace_oracle(model, sample_structures(), head=head,
                        features=FEATURES if kw.get("embedding") else None)
        check(o, engine_on_oracle_graph(tm, o), 2e-5, 2e-4, 2e-5)


@pytest.mark.parametrize("name", ["residual", "corr4", "att"])
def test_cpu_fp32_close_to_fp64_engine(name):
    model = make_model(**VARIANTS[name])
    prog = export_model(model)
    o = mace_oracle(model, sample_structures())
    a = engine_on_oracle_graph(load(prog, spline_tol=1e-10), o)
    b = engine_on_oracle_graph(load(prog, precision="fp32", spline_tol=1e-10), o)
    for k, tol in (("energy", 2e-5), ("forces", 2e-4), ("stress", 2e-5)):
        scale = max(1.0, np.abs(a[k]).max())
        assert np.abs(a[k] - b[k]).max() < tol * scale, (name, k)
        assert b[k].dtype == np.float64


def test_cpu_fp32_exact_radial_matches_mace():
    model = make_model()
    o = mace_oracle(model, sample_structures())
    tm = load(export_model(model), precision="fp32", radial="exact")
    check(o, engine_on_oracle_graph(tm, o), 2e-5, 2e-4, 2e-5)


def test_cpu_fp32_deterministic():
    model = make_model()
    tm = load(export_model(model), precision="fp32")
    o = mace_oracle(model, sample_structures())
    r1 = engine_on_oracle_graph(tm, o, version=3)
    r2 = engine_on_oracle_graph(tm, o, version=3)
    assert np.array_equal(r1["forces"], r2["forces"])
    assert np.array_equal(r1["energy"], r2["energy"])
    assert np.array_equal(r1["stress"], r2["stress"])


def test_cpu_fp32_node_energy_sums_to_total():
    model = make_model()
    tm = load(export_model(model), precision="fp32")
    atoms = sample_structures()
    res = tm.compute(atoms, node_energy=True)
    sizes = np.cumsum([0] + [len(a) for a in atoms])
    sums = [res["node_energy"][i:j].sum() for i, j in zip(sizes[:-1], sizes[1:])]
    np.testing.assert_allclose(sums, res["energy"], atol=1e-9)


def test_cpu_fp32_spline_options_rebuild_tables():
    model = make_model()
    prog = export_model(model)
    o = mace_oracle(model, sample_structures())
    tm = load(prog, precision="fp32", spline_tol=1e-4)
    coarse = engine_on_oracle_graph(tm, o, version=1)
    tm.engine.set_options(True, 1e-9, 512 << 20)
    fine = engine_on_oracle_graph(tm, o, version=2)
    fresh = engine_on_oracle_graph(load(prog, precision="fp32", spline_tol=1e-9), o, version=1)
    assert np.array_equal(fine["forces"], fresh["forces"])
    assert tm.spline_error <= 1e-4
    assert coarse["forces"].shape == fine["forces"].shape
