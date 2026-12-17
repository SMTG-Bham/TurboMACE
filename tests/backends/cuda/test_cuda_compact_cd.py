"""The fp64 angular spline may change representation after a table rebuild."""
import os

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from turbomace import TurboMACEWarning, load
from turbomace.neighbors import build_graph

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("checkpoint", ["TM_REPEATED_MP0", "TM_REPEATED_MPA0"])
def test_compact_angular_spline_rebuild(checkpoint, monkeypatch, capfd):
    from ase.build import bulk

    skip_unless_cuda()
    path = os.getenv(checkpoint)
    if not path or not os.path.isfile(path):
        pytest.skip(f"requires {checkpoint}")
    if any(os.getenv(k) == "0" for k in ("TM_TABLE_DEVICE", "TM_SPLINE_PLANES", "TM_JIT")):
        pytest.skip("requires the default CUDA table layout and JIT")
    monkeypatch.setenv("TM_DEBUG", "1")
    # conv_atomic_on caches its setting for the process. Preserve the
    # suite's fixed-order sums even when this is its first CUDA model.
    if os.getenv("TM_DETERMINISTIC", "1") == "1" and not os.getenv("TM_CONV_ATOMIC"):
        monkeypatch.setenv("TM_CONV_ATOMIC", "0")
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    atoms.rattle(0.019, seed=7353)
    tol = 1e-7
    budget = 1 << 30
    msg = "spline (device): compact fp64 columns"
    capfd.readouterr()
    tm = load(path, device="cuda", precision="fp64", spline_tol=tol, spline_mem_budget=budget)
    graph, *_ = build_graph([atoms], tm.r_max + 0.012, tm.species_of)

    def evaluate(compact):
        result = tm.compute_graph(graph, forces=True, virial=True)
        assert (msg in capfd.readouterr().err) == compact
        return result

    reference = evaluate(True)
    assert 0 < tm.spline_error <= tol
    tm.engine.set_options(True, tol, 1)
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
        evaluate(False)

    # This changes the loaded convolution from exact weights to ordinary
    # fp64 cubic coefficients, then back to the compact representation.
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    tm.engine.set_options(True, tol, budget)
    full = evaluate(False)
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    tm.engine.set_options(True, tol, 2 * budget)
    recovered = evaluate(True)
    for key, limit in (("energy", 5e-10 * len(atoms)), ("forces", 1e-6),
                       ("dE_dstrain", 1e-8 * atoms.get_volume())):
        np.testing.assert_allclose(reference[key], full[key], rtol=0, atol=limit)
        np.testing.assert_allclose(reference[key], recovered[key], rtol=0, atol=limit)
    assert 0 < tm.spline_error <= tol
