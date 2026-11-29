"""MPS GEMM results near 2 GiB-aligned GPU addresses (#508).

MPSMatrixMultiplication writes NaN into about 4 MiB of a large result in the 8 MiB below a 2 GiB-aligned GPU virtual
address when the result covers it (macOS 27.2, M1 Max). A 1728-atom attention model hit it whenever its 121 MB
edge-MLP activations happened to cover one: NaN energy and forces from the first engine built after a large residual
call. The engine computes such results into a scratch buffer away from those addresses and blits them into place
(MetalEngineImpl::kMpsBoundary)."""

import numpy as np
import pytest

from support.devices import requires_metal
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

pytestmark = [pytest.mark.metal, requires_metal]


def test_mps_gemm_result_across_a_2gib_boundary():
    """A result buffer with a 2 GiB-aligned GPU address inside it: finite and equal to a plain kernel's result to fp32
    rounding with the guard on (the default, and for every GEMM); an input buffer there needs no guard. Without the
    guard MPS gives NaN there on the machine this was found on; that is reported, not asserted, so a fixed MPS does not
    fail the test. This is the deterministic regression test: it searches for such a buffer."""
    tm = load(export_model(make_model(**VARIANTS["residual"])), device="metal", precision="fp32")
    r = tm.engine._mps_boundary_selftest()
    if not r["found"]:
        pytest.skip("no buffer with a 2 GiB-aligned GPU address inside it was allocated")
    for mode in ("auto", "always"):
        assert r[f"nonfinite_{mode}"] == 0, r
        assert r[f"max_rel_diff_{mode}"] <= 1e-5, r
    assert r["nonfinite_input"] == 0 and r["max_rel_diff_input"] <= 1e-5, r  # an input there is read correctly
    print(f"unguarded MPS: {int(r['nonfinite_off'])} nonfinite values")
    assert tm.engine.memory_report()["op_workspaces"] == 0  # the test's scratch is released


@pytest.mark.parametrize("name", ["att", "residual"])
@pytest.mark.parametrize("replay", ["1", "0"])
def test_gemm_guard_gives_the_same_bits(name, replay, monkeypatch):
    """Every MPS GEMM through the scratch buffer (TM_TEST_METAL_GEMM_GUARD=1) gives the same bits as the direct one:
    the same MPS kernel, then a copy (also for results with columns between their rows, and accumulating ones)."""
    monkeypatch.setenv("TM_METAL_REPLAY", replay)
    monkeypatch.setenv("TM_METAL_LIN_FUSED", "0")  # every linear layer on MPS
    monkeypatch.setenv("TM_METAL_FAST_GEMM", "0")
    prog = export_model(make_model(**VARIANTS[name]))
    tm = load(prog, device="metal", precision="fp32")
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    a = tm.compute_graph(g)
    monkeypatch.setenv("TM_TEST_METAL_GEMM_GUARD", "1")
    b = tm.compute_graph(g)
    assert tm.engine.memory_report()["op_workspaces"] > 0  # the scratch buffer
    c = load(prog, device="metal", precision="fp32").compute_graph(g)
    for k in ("energy", "forces", "dE_dstrain"):
        assert np.array_equal(a[k], b[k]), k
        assert np.array_equal(a[k], c[k]), k
    tm.engine.release_workspace()
    assert tm.engine.memory_report()["op_workspaces"] == 0


def test_attention_engine_after_a_large_residual_call():
    """The case that found it: a residual model's 1728-atom call, then attention-model engines on the same structure.
    Each is finite and they agree bitwise (the first one gave NaN energy and forces on an M1 Max). Whether a result
    lands on a boundary depends on what the process allocated before: without the guard this fails after the other
    Metal tests but passes alone; test_mps_gemm_result_across_a_2gib_boundary is the deterministic test."""
    from support.lammps_helpers import lammps_structure

    atoms = lammps_structure() * (2, 2, 2)
    load(export_model(make_model(**VARIANTS["residual"])), device="metal", precision="fp32").compute(
        atoms, forces=True, stress=True)
    prog = export_model(make_model(**VARIANTS["att"]))
    tm = load(prog, device="metal", precision="fp32")
    g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)
    first = tm.compute_graph(g)
    second = load(prog, device="metal", precision="fp32").compute_graph(g)
    for k in ("energy", "forces", "dE_dstrain"):
        assert np.isfinite(first[k]).all(), k
        assert np.array_equal(first[k], second[k]), k
