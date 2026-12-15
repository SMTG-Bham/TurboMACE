"""Automatic list reuse is exclusive to eligible single-structure CUDA calls."""
import os

import numpy as np
import pytest
from ase.build import bulk

from support.devices import requires_cuda
from turbomace import load

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(scope="module", params=["synthetic", "TM_REPEATED_MP0", "TM_REPEATED_MPA0"])
def potential(request):
    if request.param == "synthetic":
        from support.helpers import make_model
        from turbomace.export.mace_export import export_model

        source = export_model(make_model(seed=9, zs=(6, 8, 14, 22, 56), r_max=6.,
                                         num_interactions=2, avg_num_neighbors=50.))
    else:
        source = os.getenv(request.param)
        if not source:
            pytest.skip(f"set {request.param} to an exported model")
    model = load(source, device="cuda", precision="fp64")
    # Establish process-wide reduction settings before testing the dispatch switch.
    model.compute(_atoms(), skin=0.)
    return model


@pytest.fixture
def model(potential, monkeypatch):
    monkeypatch.setattr(type(potential), "_sm100_repeated", lambda self: True)
    for name in ("TM_DETERMINISTIC", "TM_PACKED_IO", "TM_CRYSTAL_AUTO"):
        monkeypatch.delenv(name, raising=False)
    potential._auto_nl = potential._auto_probe = None
    return potential


def _atoms(repeat=4):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    atoms.rattle(.025, seed=1)
    return atoms


def _compare(model, a, **kw):
    got = model.compute(a, **kw)
    fresh = model.compute(a, skin=0., **kw)
    assert got.keys() == fresh.keys()
    for key in fresh:
        np.testing.assert_allclose(got[key], fresh[key], rtol=0, atol=1.e-10 * (len(a) if key == "energy" else 1))
    return got


@pytest.mark.parametrize("repeat", [2, 4, 8])
def test_automatic_build_and_reuse(model, repeat):
    a = _atoms(repeat)
    _compare(model, a)
    assert model._auto_nl is None
    a.positions += .001
    first = _compare(model, a)
    nl = model._auto_nl
    assert nl is not None and nl.n_builds == 1
    first["forces"].fill(np.nan)
    a.positions[-1] += .002
    _compare(model, a, stress=False)
    assert model._auto_nl is nl and model._auto_hits == 1
    model.compute(a, skin=.5)
    explicit = model._skin_nl
    _compare(model, a)
    assert model._skin_nl is explicit and model._auto_nl is nl
    assert model._auto_hits == 2


def test_auto_revalidates_all_atoms_and_cell(model):
    a = _atoms()
    model.compute(a)
    _compare(model, a)
    nl = model._auto_nl
    # The last site is outside the admission sample. Its motion can
    # bring a previously omitted neighbour through the physical cutoff.
    a.positions[-1, 0] += .4
    _compare(model, a)
    assert model._auto_nl is not nl
    nl = model._auto_nl
    a.set_cell(a.cell.array * .999, scale_atoms=True)
    _compare(model, a)
    assert model._auto_nl is nl
    a.set_cell(a.cell.array * .90, scale_atoms=True)
    _compare(model, a)
    assert model._auto_nl is not nl
    for field in ("species", "pbc"):
        _compare(model, a)
        nl = model._auto_nl
        assert nl is not None
        if field == "species":
            a.numbers[-1] = 6
        else:
            a.pbc[1] = False
        _compare(model, a)
        assert model._auto_nl is not nl


def test_auto_ignores_ineligible_calls(model, monkeypatch):
    a = _atoms()
    for _ in range(2):
        model.compute([a])
        model.compute(a, skin=0.)
        model.compute(a, max_atoms=len(a))
        model.compute(a, node_energy=True)
        model.compute(a, forces=False)
        for key, value in (("TM_DETERMINISTIC", "1"), ("TM_PACKED_IO", "0")):
            with monkeypatch.context() as m:
                m.setenv(key, value)
                model.compute(a)
    assert model._auto_nl is None and model._auto_probe is None
    model.compute(a)
    _compare(model, a)
    assert model._auto_nl is not None
    # Unrelated structures and a change in size must not reuse the graph.
    _compare(model, a[np.arange(len(a))[::-1]])
    assert model._auto_nl is None
    _compare(model, _atoms(2))
    assert model._auto_nl is None


def test_auto_prioritises_crystal_and_recovers_from_oom(model, monkeypatch):
    import torch

    a = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    model.compute(a)
    model.compute(a)
    assert model._crystal_plan is not None and model._auto_nl is None
    a.rattle(.025)
    model.compute(a)

    def fail(*args):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    with monkeypatch.context() as m:
        m.setattr(type(model), "_compute_skin_cuda", fail)
        _compare(model, a)
    assert model._auto_nl is None
    model.compute(a)
    _compare(model, a)
    assert model._auto_nl is not None
