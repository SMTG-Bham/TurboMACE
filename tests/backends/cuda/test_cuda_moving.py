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
