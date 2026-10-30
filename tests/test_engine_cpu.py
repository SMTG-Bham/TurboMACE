"""C++ CPU engine vs mace-torch, exact-MLP and spline radial modes."""

import numpy as np
import pytest

from helpers import assert_spline_tables_used, load_spline_for_accuracy
from model_cases import VARIANTS, check, engine_on_oracle_graph
from turbomace import load


@pytest.mark.parametrize("name", list(VARIANTS))
def test_engine_exact(name, variant_cases):
    for prog, o in variant_cases(name, reference_forces=True):
        tm = load(prog, radial="exact")
        check(o, engine_on_oracle_graph(tm, o), 1e-10, 1e-9, 1e-10)


@pytest.mark.parametrize("name", ["residual", "density", "agnesi_zbl", "no_apply_cutoff",
                                  "three_layers", "nonlinear", "nonlinear_mixed",
                                  "gaussian_basis", "soft_transform", "att", "att_mixed",
                                  "embedding"])
def test_engine_spline(name, variant_cases):
    (prog, o), = variant_cases(name)
    tm = load_spline_for_accuracy(prog)
    check(o, engine_on_oracle_graph(tm, o), 1e-6, 1e-5, 1e-6)
    assert_spline_tables_used(tm)
    assert tm.spline_error <= 1e-10


def test_graph_cache_reuse(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, radial="exact")
    r1 = engine_on_oracle_graph(tm, o, version=7)
    r2 = engine_on_oracle_graph(tm, o, version=7)  # cached graph metadata
    assert np.array_equal(r1["forces"], r2["forces"])  # bitwise deterministic
    assert np.array_equal(r1["energy"], r2["energy"])
