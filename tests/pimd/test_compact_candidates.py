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
@pytest.mark.parametrize("mode", ["compact", "buffered"])
def test_compact_lists(experiment, precision, mode, variant_cases, tmp_path):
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
        with experiment.path(mode):
            compact = BeadForces(model, state, skin=.4, max_atoms=budget)
            compact.rebuild(state)
            assert hasattr(compact, "_screen_cache")
            assert _edges(compact) == expected
            for _ in range(2):
                for got, ref in zip(compact(state, virial=True), outputs):
                    tol = 1e-9 if precision == "fp64" else 1e-5
                    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
                model.engine.release_workspace()
    with experiment.path(mode):
        kw = dict(beads=4, seed=45, timestep=.1, log_interval=1)
        direct = pimd(box, model, steps=6, **kw)
        pimd(box, model, steps=3, checkpoint_dir=tmp_path, checkpoint_interval=3, **kw)
        resumed = pimd(box, model, steps=6, checkpoint_dir=tmp_path, checkpoint_interval=3, **kw)
        assert not direct.failed and not resumed.failed
        assert direct.steps == resumed.steps == 6
        np.testing.assert_allclose(direct.energy, resumed.energy, atol=1e-7, rtol=0)
        np.testing.assert_allclose(direct.beads, resumed.beads, atol=1e-8, rtol=0)


def test_limits(experiment):
    assert not experiment._fits(2**30, 4, 1, 1)
    assert not experiment._fits(2**24, 64, 1, 1)
    assert experiment._fits(0, 32, 512, 3)


def test_skin_fallback_and_retry(experiment, variant_cases, monkeypatch):
    from ase import Atoms
    from turbomace import load

    model = load(variant_cases("residual")[0][0], device="cuda", precision="fp64", radial="exact")
    skin = .5
    pair = Atoms("H2", positions=[[0, 0, 0], [model.r_max + skin - .01, 0, 0]])
    with experiment.path("compact"):
        state = state_from([pair], P=4, device="cuda")
        compact = BeadForces(model, state, skin=skin)
        compact.rebuild(state)
        assert len(_edges(compact)) == 8
        # At the old radius these were outside the model but inside the skin.
        # Only the first bead enters the cutoff.
        state.q[0, 0, 0] += .249
        state.q[0, 1, 0] -= .249
        assert float(compact.skin_bound(state)) < skin
        with experiment.path("plain"):
            fresh = BeadForces(model, state, skin=0.)
            fresh.rebuild(state, wrap=False)
            assert len(_edges(fresh)) == 2
            assert all(e in _edges(compact) for e in _edges(fresh))
        state.q[0, 0, 0] += .002
        assert float(compact.skin_bound(state)) >= skin
        state.q[0, 0, 0] += 20.
        compact.rebuild(state)
        assert compact._centroid is None

        state = state_from([Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])], P=2, device="cuda")
        state.q[1] = state.q[0].flip(0)
        compact = BeadForces(model, state, skin=skin)
        compact.rebuild(state)
        assert compact._centroid is None
        state.q[1] = state.q[0]
        compact.rebuild(state)
        assert _edges(compact)
        with monkeypatch.context() as mp:
            mp.setattr(experiment, "_fits", lambda *args: False)
            independent = BeadForces(model, state, skin=skin)
            independent.rebuild(state)
            assert _edges(compact) == _edges(independent)
        original = compact._call

        def fail_once(p, x, virial):
            if compact.n_parts == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")
            return original(p, x, virial)

        monkeypatch.setattr(compact, "_call", fail_once)
        split = compact(state, virial=True)
        assert compact.retries == 1 and compact.n_parts == 2
        with experiment.path("plain"):
            plain = BeadForces(model, state, skin=skin)
            for got, ref in zip(split, plain(state, virial=True)):
                torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-9)

        empty = state_from([Atoms("H")], P=4, device="cuda")
        bf = BeadForces(model, empty, skin=skin)
        bf.rebuild(empty)
        assert _edges(bf) == []
        # A non-empty candidate list can also screen down to zero edges.
        apart = state_from([Atoms("H2", positions=[[0, 0, 0], [model.r_max + skin + .1, 0, 0]])],
                           P=4, device="cuda")
        apart.q[0, :, 0] += .25
        bf = BeadForces(model, apart, skin=skin)
        bf.rebuild(apart)
        assert len(bf._centroid[0]) and _edges(bf) == []
        model.engine.regen_edges = 1
        monkeypatch.setenv("TM_MD_REGEN", "1")
        regen = BeadForces(model, state, skin=skin)
        regen.rebuild(state)
        assert regen._centroid is None and regen.parts[0]["graph"]["counts_only"]


def test_reused_centroid_shell_and_refresh(experiment, variant_cases):
    from turbomace import load

    model = load(variant_cases("residual")[0][0], device="cuda", precision="fp64", radial="exact")
    state = state_from([water_box(4)], P=4, device="cuda")
    with experiment.path("buffered"):
        buffered = BeadForces(model, state, skin=.4)
        for move, hits in [(0., 0), (.30, 1), (.70, 1)]:
            state.q[0, 0, 0] += move
            buffered.rebuild(state, wrap=False)
            assert buffered._hits == hits
            with experiment.path("plain"):
                fresh = BeadForces(model, state, skin=.4)
                fresh.rebuild(state, wrap=False)
                assert _edges(buffered) == _edges(fresh)
