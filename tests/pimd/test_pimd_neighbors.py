"""Centroid candidate lists preserve per-bead forces and a complete Verlet skin (#138)."""

import numpy as np
import pytest
import torch

from support.pimd_helpers import CudaLikeOOM, state_from
from support.relax_helpers import LJModel
from turbomace.pimd.forces import BeadForces


def _state(device="cpu", beads=8):
    from ase.build import molecule
    from bench.pimd import water_box

    periodic = water_box(4)
    periodic.set_cell(periodic.cell.array @ np.array([[1, .2, 0], [0, 1, .1], [0, 0, 1]]), scale_atoms=True)
    isolated = molecule("CH3OH")
    state = state_from([periodic, isolated, molecule("H2O")], P=beads, device=device)
    rng = np.random.default_rng(7)
    state.q += torch.as_tensor(rng.normal(scale=.04, size=state.q.shape), device=device)
    return state


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("max_atoms", [None, 18, 1])
def test_shared_lists_match_per_bead(variant_cases, device, precision, max_atoms, monkeypatch):
    from turbomace import _core, load

    if device == "cuda" and not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    program, _ = variant_cases("residual")[0]
    state = _state(device)
    tm = load(program, device=device, precision=precision, radial="exact")
    monkeypatch.setenv("TM_PIMD_CENTROID", "0")
    plain = BeadForces(tm, state, skin=.4, max_atoms=max_atoms)
    reference = [a.clone() for a in plain(state, virial=True)]
    monkeypatch.setenv("TM_PIMD_CENTROID", "1")
    shared = BeadForces(tm, state, skin=.4, max_atoms=max_atoms)
    got = shared(state, virial=True)
    assert shared._centroid is not None
    tol = 2e-5 if precision == "fp32" else 1e-9
    for a, b in zip(got, reference):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
    # Retained engine-owned graphs and explicit microbatch graphs both survive another call and release.
    tm.engine.release_workspace()
    for a, b in zip(shared(state, virial=True), reference):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def _edges(adapter, state, cutoff):
    """Canonical global edges from the retained lists, restricted to a physical radius."""
    from turbomace.neighbors import image_shifts

    x = adapter.inputs(state)
    out = set()
    for part in adapter.parts:
        graph = part["graph"]
        r0 = part["r"][0]
        snd, rcv = graph["sender"].long() + r0, graph["receiver"].long() + r0
        images = graph["shifts_idx"]
        d = x[rcv] - x[snd] + image_shifts(images, part["cells"], graph["esys"])
        keep = (d * d).sum(-1) < cutoff ** 2
        rows = torch.cat([snd[:, None], rcv[:, None], images.long()], dim=1)
        out.update(map(tuple, rows[keep].cpu().tolist()))
    return out


def test_shared_skin_covers_centroid_motion_and_spread(monkeypatch):
    """Every force pair remains present while the unchanged skin bound permits reusing the lists."""
    monkeypatch.setenv("TM_PIMD_CENTROID", "1")
    state = _state(beads=8)
    tm = LJModel()
    shared = BeadForces(tm, state, skin=.5, max_atoms=18)
    shared.rebuild(state)
    assert shared._centroid is not None
    # Continuous paths include atoms on either side of periodic cell faces.
    for step in range(5):
        state.q[:, 0, 0] += .01                 # centroid motion
        state.q[0, 1, 1] += .015               # internal spread with almost fixed centroid
        state.q[1, 1, 1] -= .015
        assert float(shared.skin_bound(state)) < shared.skin
        monkeypatch.setenv("TM_PIMD_CENTROID", "0")
        plain = BeadForces(tm, state, skin=0., max_atoms=18)
        plain.rebuild(state, wrap=False)
        assert _edges(shared, state, tm.r_max) == _edges(plain, state, tm.r_max)
    state.q[0, 1, 1] += .3
    assert float(shared.skin_bound(state)) >= shared.skin
    shared.rebuild(state)
    assert shared._centroid is not None and float(shared.skin_bound(state)) == 0


def test_shared_lists_fallback_and_oom_split(monkeypatch):
    monkeypatch.setenv("TM_PIMD_CENTROID", "1")
    state = _state(beads=4)
    tm = LJModel()
    shared = BeadForces(tm, state)
    ref = [v.clone() for v in shared(state, virial=True)]
    retry = BeadForces(CudaLikeOOM(tm, oom_above=18), state)
    for a, b in zip(retry(state, virial=True), ref):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-10)
    assert retry.retries > 0 and retry._centroid is not None
    # Widely spread rings avoid an inflated shared list; P=1 keeps the existing search too.
    state.q[0, 0, 0] += 20
    shared.rebuild(state)
    assert shared._centroid is None
    single = _state(beads=1)
    shared = BeadForces(tm, single)
    shared.rebuild(single)
    assert shared._centroid is None


def test_coincident_centroids_do_not_reject_valid_beads(monkeypatch):
    from ase import Atoms

    monkeypatch.setenv("TM_PIMD_CENTROID", "1")
    state = state_from([Atoms("Ar2", positions=[[0, 0, 0], [1, 0, 0]])], P=2)
    state.q[1] = state.q[0].flip(0)
    bf = BeadForces(LJModel(), state)
    bf.rebuild(state)
    assert bf._centroid is None
