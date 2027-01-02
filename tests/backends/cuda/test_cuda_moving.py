"""CUDA Verlet reuse through compute(skin=...)."""
import os

import numpy as np
import pytest
from ase.build import bulk

from support.devices import requires_cuda
from turbomace import load

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(scope="module")
def model():
    source = os.getenv("TM_MOVING_MODEL")
    if not source:
        from support.helpers import make_model
        from turbomace.export.mace_export import export_model

        source = export_model(make_model(seed=4, zs=(6, 14), r_max=5.0))
    return load(source, device="cuda", precision="fp64")


def test_skin_moving(model):
    a = bulk("Si", "diamond", cubic=True) * 3
    for i in range(8):
        a.positions[1] += .001
        a.cell[1, 0] += .002
        if i == 4:
            a.positions[3] += a.cell[1]
        if i == 6:
            a.numbers[0] = 6
        for kwargs in ({}, {"stress": False}, {"forces": False, "stress": False},
                       {"node_energy": True}, {"atom_virial": True}, {}):
            actual = model.compute(a, skin=.55, **kwargs)
            ref = model.compute(a, **kwargs)
            assert actual.keys() == ref.keys()
            for key in ref:
                np.testing.assert_allclose(actual[key], ref[key], rtol=1e-9, atol=1e-10, err_msg=key)
        assert model._skin_nl.n_builds == 1 + int(i >= 4) + int(i >= 6)
    result = model.compute([a], skin=.55)
    assert result["energy"].shape == (1,) and result["stress"].shape == (1, 3, 3)
    with pytest.raises(ValueError):
        model.compute([a, a], skin=.5)
    a.positions[1] = a.positions[0]
    with pytest.raises((RuntimeError, ValueError), match="coincident"):
        model.compute(a, skin=.55)


def test_skin_empty_edges(model):
    a = bulk("Si", "diamond", cubic=True)[:1]
    a.pbc = False
    for key, ref in model.compute(a).items():
        np.testing.assert_allclose(model.compute(a, skin=.5)[key], ref, atol=1e-10)


@pytest.mark.parametrize("skin", [0.5, "auto"])
def test_ase_keeps_large_lists_on_the_device(skin):
    """Above 2^18 atoms every ASE call used to send the whole edge list from the host again. A given skin keeps the list
    on the device, the automatic one takes none: each call counts the neighbours again."""
    from support.helpers import make_model
    from turbomace.ase import TurboMACECalculator
    from turbomace.export.mace_export import export_model

    m = load(export_model(make_model(seed=4, zs=(14,), r_max=3.0)), device="cuda", precision="fp64")
    a = bulk("Si", "diamond", cubic=True) * 33
    assert len(a) > 1 << 18
    a.rattle(0.02, seed=1)
    a.calc = TurboMACECalculator(m, skin=skin)
    a.get_forces()
    ref = a.calc.neighbors._ref
    assert (ref is None) == (skin == "auto")
    version = ref and ref["version"]
    a.rattle(0.001, seed=2)
    f, e, s = a.get_forces(), a.get_potential_energy(), a.get_stress(voigt=False)
    ref = a.calc.neighbors._ref
    assert ref is None if skin == "auto" else "dev" in ref and ref["version"] == version
    ref = m.compute(a, skin=0.0)
    np.testing.assert_allclose(f, ref["forces"], atol=1e-9)
    np.testing.assert_allclose(s, ref["stress"], atol=1e-10)
    assert e == pytest.approx(ref["energy"], abs=1e-9 * len(a))


@pytest.mark.parametrize("skin", ["auto", 0.0])
def test_ase_counts_before_topology(monkeypatch, skin):
    import turbomace.ase as interface
    from ase.stress import full_3x3_to_voigt_6_stress
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_REGEN_ONCE", "0")
    monkeypatch.setenv("TM_COUNTS_GRAPH", "1")
    m = load(export_model(make_model(seed=4, zs=(6, 14), r_max=5.0)), device="cuda", precision="fp64")
    m.engine.regen_edges = 1
    m.engine.tile_rows = 32
    m.engine.tile_geometry = 1
    m.engine.lazy_tile_lists = 1
    m.engine.regrow_tiles = False
    m.engine.keep_tiles = 0
    monkeypatch.setattr(interface, "_REGEN_CHECK_ATOMS", 128)
    a = bulk("Si", "diamond", cubic=True) * 3
    a.calc = interface.TurboMACECalculator(m, skin=skin)
    assert a.calc._large_cuda_search(len(a))
    assert not interface.TurboMACECalculator(m, skin=.5)._large_cuda_search(len(a))
    assert not interface.TurboMACECalculator(m, neighbor_backend="native")._large_cuda_search(len(a))

    def unexpected(*args, **kwargs):
        pytest.fail("ASE built the full topology before counting edges")

    monkeypatch.setattr(a.calc.neighbors, "topology", unexpected)
    for i in range(3):
        a.positions[1] += .001
        a.cell[1, 0] += .002
        if i == 2:
            a.numbers[0] = 6
        f = a.get_forces()
        assert m.engine.memory_report()["graph_counts_only"]
        assert not a.calc.calculation_required(a, ["energy", "forces", "stress"])
        ref = m.compute(a, forces=True, stress=True, node_energy=True, atom_virial=True)
        np.testing.assert_allclose(f, ref["forces"], atol=1e-9)
        np.testing.assert_allclose(a.get_stress(), full_3x3_to_voigt_6_stress(ref["stress"]), atol=1e-9)
        np.testing.assert_allclose(a.get_potential_energies(), ref["node_energy"], atol=1e-9)
        np.testing.assert_allclose(a.get_stresses().sum(axis=0), a.get_stress(), atol=1e-9)
