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
def test_runaway_structure_fails_alone(monkeypatch, sync):
    monkeypatch.setenv("TM_MD_SYNC", sync)
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=3, noise="hash")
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
def test_cuda_runaway_structure_fails_alone():
    """The same on a CUDA MACE engine (speculative chunks and step graphs, the defaults; the eager chunks run on the
    CPU above with TM_MD_SYNC=8)."""
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model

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


def test_structure_blown_up_on_input_fails_alone(monkeypatch):
    """A structure whose positions are already astronomically far fails in the batch's first evaluation: it
    finishes as failed with a warning quoting the error, the other one runs to the end as it does alone."""
    md = MD(LJModel(), ensemble=NVT(Langevin(0.02)), timestep=4.0, log_interval=5, seed=3, noise="hash")
    ok, wild = _structures()
    wild.set_velocities(wild.get_velocities() * 0)
    wild.positions[0] = [1e11, 0.0, 0.0]
    with pytest.warns(UserWarning, match=r"structure\(s\) \[1\] blew up"):
        res = md.run([ok, wild], temperature=40.0, steps=20, structure_ids=[0, 1])
    assert res[1].failed and res[1].steps == 0
    assert not res[0].failed and res[0].steps == 20
    (alone,) = md.run([ok], temperature=40.0, steps=20, structure_ids=[0])
    assert np.array_equal(res[0].atoms.positions, alone.atoms.positions)


@pytest.mark.parametrize("sync", ["1", "8"])
def test_runaway_mid_run_keeps_the_others_state(monkeypatch, sync):
    """A structure that runs away after several steps, beside one with a stateful thermostat: the survivor goes on
    from before the failing step (positions, velocities, Bussi state, step counter, hash noise) and ends where it
    ends alone, bit for bit; the failed one keeps its log up to its last completed step."""
    from turbomace.md import Bussi

    monkeypatch.setenv("TM_MD_SYNC", sync)
    # the velocity test of #382 would stop this structure at its first step; this test is about the neighbour search
    monkeypatch.setattr("turbomace.md.driver._RUNAWAY_STEP", float("inf"))
    md = MD(LJModel(), ensemble=NVT(Bussi(100.0)), timestep=4.0, log_interval=1, seed=3, noise="hash")
    from ase import units

    ok, wild = _structures()
    # the fastest atom moves an eighth of the neighbour search's int32 wrap range per step: the search fails some
    # steps in, not at the first
    v = thermal_argon((2, 2, 2), 40.0, 2, 5.26).get_velocities()
    per_step = np.abs(v).max() * 4.0 * units.fs
    wild.set_velocities(v * (2**31 * wild.cell.lengths().max() / 8) / per_step)
    with pytest.warns(UserWarning, match="blew up"):
        res = md.run([ok, wild], temperature=40.0, steps=20, structure_ids=[0, 1])
    assert res[1].failed and 1 < res[1].steps < 20, res[1].steps
    assert list(res[1].log["step"]) == list(range(0, res[1].steps + 1))
    assert not res[0].failed and res[0].steps == 20
    (alone,) = md.run([ok], temperature=40.0, steps=20, structure_ids=[0])
    # batched and alone agree to rounding (the per-system sums of a batch of two round differently); a survivor
    # restarted from a wrong state (a zero-force half kick, a stale Bussi state or step) would be far off
    assert np.abs(res[0].atoms.positions - alone.atoms.positions).max() < 1e-10
    assert np.abs(res[0].atoms.get_velocities() - alone.atoms.get_velocities()).max() < 1e-12
    assert np.allclose(res[0].log["temperature"], alone.log["temperature"], rtol=1e-10, atol=0)
