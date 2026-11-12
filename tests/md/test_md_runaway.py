"""A structure that blows up in MD finishes as failed instead of stopping the run (#42 validation).

Water at 2 fs without constraints with MACE-OFF threw its atoms so far that the neighbour search raised
``RuntimeError: neighbour list: periodic wrap count exceeds int32 range`` before any energy was computed, and the
whole ``MD.run`` stopped. Here a Lennard-Jones argon cell given absurd velocities does the same in its first step;
it must come back with ``failed=True`` while the structure batched with it runs to the end as it does alone, with one
sync per step and with speculative chunks.
"""

import numpy as np
import pytest
import torch

from support.relax_helpers import LJModel, thermal_argon
from turbomace.md import MD, NVE, NVT, Langevin

torch.set_default_dtype(torch.float64)


def _structures():
    ok = thermal_argon((2, 2, 2), 40.0, 1, 5.26)
    wild = thermal_argon((2, 2, 2), 40.0, 2, 5.26)
    wild.set_velocities(wild.get_velocities() * 1e12)  # one step moves the atoms ~1e11 cells away
    return [ok, wild]


@pytest.mark.parametrize("sync", ["1", "8"])
@pytest.mark.parametrize("ens", [NVE(), NVT(Langevin(0.02))], ids=repr)
def test_runaway_structure_fails_alone(monkeypatch, sync, ens):
    monkeypatch.setenv("TM_MD_SYNC", sync)
    md = MD(LJModel(), ensemble=ens, timestep=4.0, log_interval=5, seed=3, noise="hash")
    ok, wild = _structures()
    res = md.run([ok, wild], temperature=40.0, steps=20, structure_ids=[0, 1])
    assert not res[0].failed and res[0].steps == 20
    assert res[1].failed and res[1].steps < 20
    (alone,) = md.run([ok], temperature=40.0, steps=20, structure_ids=[0])
    assert np.abs(res[0].atoms.positions - alone.atoms.positions).max() < 1e-10


def test_other_errors_are_still_raised(monkeypatch):
    """Only a failed search on runaway positions is turned into a failed structure."""
    import turbomace.md.driver as drv

    def boom(*a, **k):
        raise RuntimeError("something else")

    md = MD(LJModel(), ensemble=NVE(), timestep=4.0, seed=3)
    monkeypatch.setattr(drv.BatchedEvaluator, "evaluate", boom)
    with pytest.raises(RuntimeError, match="something else"):
        md.run([_structures()[0]], temperature=40.0, steps=2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("graph", ["0", "1"])
def test_cuda_runaway_structure_fails_alone(monkeypatch, graph):
    """The same on a CUDA MACE engine (speculative chunks by default, with and without the step graphs)."""
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_MD_GRAPH", graph)
    tm = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)), device="cuda",
              precision="fp64")
    ok = [a for a in sample_structures() if a.pbc.all()][0] * (2, 2, 2)
    wild = ok.copy()
    md = MD(tm, ensemble=NVT(Langevin(0.02)), timestep=1.0, log_interval=5, seed=3, noise="hash")
    (ref,) = md.run([ok], temperature=300.0, steps=30, structure_ids=[0])
    wild.set_velocities(ref.atoms.get_velocities() * 1e12)
    res = md.run([ok, wild], temperature=300.0, steps=30, structure_ids=[0, 1])
    assert res[1].failed and not res[0].failed and res[0].steps == 30
    assert np.abs(res[0].atoms.positions - ref.atoms.positions).max() < 1e-9
