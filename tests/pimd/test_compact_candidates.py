"""CUDA PIMD benchmark validation, including graph ownership and splitting."""

import numpy as np
import pytest
import torch

from support.devices import cuda_available
from support.pimd_helpers import state_from
from bench.pimd import water_box
from turbomace.pimd.forces import BeadForces

pytestmark = pytest.mark.cuda


@pytest.fixture
def experiment():
    if not cuda_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from bench import _pimd_compact
    return _pimd_compact


def _edges(adapter):
    rows = []
    for p in adapter.parts:
        g = p["graph"]
        left = p["r"][0]
        endpoints = torch.stack([g["sender"] + left, g["receiver"] + left], 1)
        rows.extend(torch.cat([endpoints, g["shifts_idx"]], 1).cpu().tolist())
    return sorted(rows)


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_compact_lists(experiment, precision, variant_cases, tmp_path):
    from ase.build import molecule
    from turbomace import load
    from turbomace.pimd import pimd

    model = load(variant_cases("residual")[0][0], device="cuda", precision=precision, radial="exact")
    box = water_box(4)
    box.set_cell(box.cell.array @ np.array([[1, .2, 0], [0, 1, .1], [0, 0, 1]]), scale_atoms=True)
    state = state_from([box, molecule("CH3OH"), molecule("H2O")], P=4, device="cuda")
    state.q += torch.as_tensor(np.random.default_rng(9).normal(scale=.04, size=state.q.shape), device="cuda")
    for budget in (None, 18):
        with experiment.path("plain"):
            plain = BeadForces(model, state, skin=.4, max_atoms=budget)
            plain.rebuild(state)
            expected = _edges(plain)
            outputs = [a.clone() for a in plain(state, virial=True)]
        with experiment.path("compact"):
            compact = BeadForces(model, state, skin=.4, max_atoms=budget)
            compact.rebuild(state)
            assert hasattr(compact, "_screen_cache")
            assert _edges(compact) == expected
            for _ in range(2):
                for got, ref in zip(compact(state, virial=True), outputs):
                    tol = 1e-9 if precision == "fp64" else 1e-5
                    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
                model.engine.release_workspace()
    with experiment.path("compact"):
        kw = dict(beads=4, seed=45, timestep=.1, log_interval=1)
        direct = pimd(box, model, steps=6, **kw)
        pimd(box, model, steps=3, checkpoint_dir=tmp_path, checkpoint_interval=3, **kw)
        resumed = pimd(box, model, steps=6, checkpoint_dir=tmp_path, checkpoint_interval=3, **kw)
        assert direct.steps == resumed.steps == 6
        np.testing.assert_allclose(direct.beads, resumed.beads, atol=1e-8, rtol=0)


def test_limits(experiment):
    assert not experiment._fits(2**30, 4, 1, 1)
    assert not experiment._fits(2**24, 64, 1, 1)
    assert experiment._fits(0, 32, 512, 3)
