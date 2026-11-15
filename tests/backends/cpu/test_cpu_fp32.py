"""CPU fp32 engine: float32 features and activations, float64 geometry and outputs. Parity of every variant with
mace-torch is tests/qualification/test_q1_parity.py::test_cpu_fp32_against_mace."""

import numpy as np

from support.model_cases import engine_on_oracle_graph
from turbomace import load


def test_cpu_fp32_deterministic(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, precision="fp32")
    r1 = engine_on_oracle_graph(tm, o, version=3)
    r2 = engine_on_oracle_graph(tm, o, version=3)  # cached graph metadata
    assert np.array_equal(r1["forces"], r2["forces"])
    assert np.array_equal(r1["energy"], r2["energy"])
    assert np.array_equal(r1["stress"], r2["stress"])
