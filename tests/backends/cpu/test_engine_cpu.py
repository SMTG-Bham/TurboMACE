"""C++ CPU engine: graph-cache reuse. Parity with mace-torch for every variant (exact and spline radials) is
tests/qualification/test_q1_parity.py::test_cpu_against_mace."""

import numpy as np

from support.model_cases import engine_on_oracle_graph
from turbomace import load


def test_graph_cache_reuse(variant_cases):
    (prog, o), = variant_cases()
    tm = load(prog, radial="exact")
    r1 = engine_on_oracle_graph(tm, o, version=7)
    r2 = engine_on_oracle_graph(tm, o, version=7)  # cached graph metadata
    assert np.array_equal(r1["forces"], r2["forces"])  # bitwise deterministic
    assert np.array_equal(r1["energy"], r2["energy"])
