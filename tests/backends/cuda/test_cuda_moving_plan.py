"""Changing edge counts can reuse an untiled decision, never the old neighbour list."""
import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda


def test_smaller_graph_reuses_untiled_decision(monkeypatch, capfd):
    skip_unless_cuda()
    from ase.build import bulk

    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    program = export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2))
    model = load(program, device="cuda", precision="fp64")

    def run(a, expected_query):
        atoms = bulk("C", "diamond", a=a, cubic=True) * 3
        graph, *_ = build_graph([atoms], model.r_max, model.species_of)
        capfd.readouterr()
        out = model.compute_graph(graph, forces=True, virial=True)
        assert ("room[tiles]" in capfd.readouterr().err) == expected_query
        fresh = load(program, device="cuda", precision="fp64")
        ref = fresh.compute_graph(graph, forces=True, virial=True)
        for key in ("energy", "forces", "dE_dstrain"):
            np.testing.assert_allclose(out[key], ref[key], rtol=0, atol=1e-10)
        return len(graph.sender)

    big = run(3.30, True)
    small = run(4.05, False)
    middle = run(3.60, False)
    grown = run(3.00, True)
    assert big // 2 <= small < middle < big < grown
