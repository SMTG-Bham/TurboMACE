"""The ASE calculator on a rescaled NPT endpoint must match its own geometry."""
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from turbomace import load
from turbomace.cv import Distance
from turbomace.md import (MD, NPT, NVE, BerendsenBarostat, CRescale, Langevin,
                          Metadynamics, NativeBias, Restraint)

PROGRAM = Path(__file__).resolve().parents[2] / "python/turbomace_doctor/data/doctor.tmace"


def frames():
    a = Atoms("HOH", positions=[[1., 1., 1.], [1.9, 1.2, 1.], [2.3, 2., 1.2]],
              cell=[5.4, 5.7, 6.], pbc=True)
    b = Atoms("CO", positions=[[.4, .2, .4], [4.5, .2, .3]],
              cell=[[5.2, .3, .1], [.2, 5.5, .3], [0, .1, 5.9]], pbc=True)
    return [a, b]


def config(model, barostat, **kwargs):
    ensemble = NPT(Langevin(), barostat) if barostat is not None else NVE()
    return MD(model, ensemble=ensemble, noise="hash", seed=37, timestep=.2,
              log_interval=1, trajectory_interval=1, **kwargs)


def check_calculator(model, item):
    assert not item.failed
    a = item.atoms
    ref = model.compute([a])
    assert item.energy == a.get_potential_energy() == pytest.approx(ref["energy"][0], abs=1e-12, rel=0.)
    np.testing.assert_allclose(a.get_forces(), ref["forces"], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(a.get_stress(voigt=False), ref["stress"][0], atol=1e-12, rtol=0.)


def test_final_log_waits_for_pending_host_copy(monkeypatch):
    """Make asynchronous log copies visible only at the next blocking transfer."""
    import torch

    model = load(PROGRAM, radial="exact")
    md = config(model, CRescale(), skin=0.)
    monkeypatch.setenv("TM_MD_SYNC", "1")
    to, cpu = torch.Tensor.to, torch.Tensor.cpu
    pending = []
    queued = []

    def transfer(tensor, *args, **kwargs):
        if args == ("cpu",) and kwargs.get("non_blocking") and tensor.shape == (2, 7):
            host = torch.full_like(tensor, float("nan"))
            pending.append((host, tensor.clone()))
            queued.append(host)
            return host
        return to(tensor, *args, **kwargs)

    def blocking(tensor, *args, **kwargs):
        for host, row in pending:
            host.copy_(row)
        pending.clear()
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", transfer)
    monkeypatch.setattr(torch.Tensor, "cpu", blocking)
    results = md.run(frames(), steps=3, temperature=200.)
    assert len(queued) == 4 and not pending
    for j, out in enumerate(results):
        np.testing.assert_array_equal(out.log["volume"], [row[j, 4].item() for row in queued])
        assert out.log["volume"][-1] == pytest.approx(out.atoms.get_volume(), rel=1e-12)


@pytest.mark.parametrize("barostat", [CRescale(), CRescale(anisotropic=True), BerendsenBarostat(),
                                      BerendsenBarostat(mode="orthorhombic"), BerendsenBarostat(mode="anisotropic")])
@pytest.mark.parametrize("skin,sync", [(0., 1), (.5, 4)])
def test_rescaled_frame_matches_exact_evaluation(monkeypatch, barostat, skin, sync):
    model = load(PROGRAM, radial="exact")
    monkeypatch.setenv("TM_MD_SYNC", str(sync))
    md = config(model, barostat, skin=skin)
    with monkeypatch.context() as patch:
        patch.setattr(type(barostat), "refresh_final", False)
        reference = md.run(frames(), steps=5, temperature=200.)
    actual, stats = md.run(frames(), steps=5, temperature=200., return_stats=True)
    assert stats.atom_steps == 25
    for out, old, start in zip(actual, reference, frames()):
        check_calculator(model, out)
        assert not np.array_equal(start.cell.array, out.atoms.cell.array)
        np.testing.assert_array_equal(out.trajectory, old.trajectory)
        np.testing.assert_array_equal(out.atoms.get_velocities(), old.atoms.get_velocities())
        np.testing.assert_array_equal(out.atoms.cell.array, old.atoms.cell.array)
        for name in out.log.dtype.names:
            np.testing.assert_array_equal(out.log[name], old.log[name])


@pytest.mark.parametrize("barostat", [None, CRescale()])
def test_one_extra_force_call_only_for_post_step_scaling(monkeypatch, barostat):
    model = load(PROGRAM, radial="exact")
    original, calls, logged = model.compute_torch, [], []

    def compute(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "compute_torch", compute)
    result = config(model, barostat).run(frames(), steps=5, temperature=200.,
                                         callback=lambda frame: logged.append(frame.step))
    assert logged == list(range(6))
    assert len(calls) == 6 + int(barostat is not None)
    for item in result:
        check_calculator(model, item)


def test_static_restraint_at_rescaled_geometry(tmp_path):
    model = load(PROGRAM, radial="exact")
    path = tmp_path / "COLVAR"
    bias = NativeBias(Restraint(Distance(0, 1), 0., .5), colvar=path)
    item = config(model, CRescale()).run(frames()[0], steps=5, temperature=200., bias=bias)
    assert not item.failed
    atoms = item.atoms
    d = atoms.positions[1] - atoms.positions[0]
    ref = model.compute([atoms])
    expected = .25 * np.dot(d, d)
    assert item.bias == pytest.approx(expected, abs=1e-12)
    assert item.energy == pytest.approx(ref["energy"][0] + expected, abs=1e-12)
    f = ref["forces"].copy()
    f[0] += .5 * d
    f[1] -= .5 * d
    np.testing.assert_allclose(atoms.get_forces(), f, atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(np.loadtxt(path)[:, 0], .2 * item.log["step"])


def test_endpoint_readout_does_not_add_metadynamics_hills(tmp_path):
    model = load(PROGRAM, radial="exact")
    path = tmp_path / "HILLS"
    bias = Metadynamics(Distance(0, 1), .2, .01, 200., 5., 2, hills=path)
    result = config(model, CRescale()).run(frames()[0], steps=6, temperature=200., bias=bias)
    assert not result.failed
    np.testing.assert_allclose(np.loadtxt(path)[:, 0], [.4, .8, 1.2])
    assert result.energy == pytest.approx(model.compute([result.atoms])["energy"][0] + result.bias, abs=1e-12)


def test_expanded_bias_uses_committed_weights_on_the_returned_cell(tmp_path):
    from ase.units import GPa, kB
    from turbomace.md import MultiThermalMultiBaric, OPESExpanded

    model = load(PROGRAM, radial="exact")
    grid = MultiThermalMultiBaric(200., 0., [190., 210.], [-.001, .001])
    spec = OPESExpanded(grid, 2, 1, deltafs=tmp_path / "DELTAFS")
    item = config(model, CRescale()).run(frames()[0], steps=6, temperature=200., bias=spec)
    assert not item.failed
    data = np.loadtxt(tmp_path / "DELTAFS")
    np.testing.assert_allclose(data[:, 0], .2 * np.arange(spec.end, 7, 2))
    atoms = item.atoms
    ref = model.compute([atoms])
    u, vol = ref["energy"][0], atoms.get_volume()
    t, p = spec.rows[0][3].T
    a, c = 1 / (kB * t) - 1 / spec.kt, p * GPa / (kB * t)
    weights = np.exp(data[-1, 2:] / spec.kt - a * u - c * vol)
    bias = -spec.kt * np.log(weights.mean())
    assert item.bias == pytest.approx(bias, abs=1e-12)
    assert item.energy == pytest.approx(u + bias, abs=1e-12)
    scale = 1 + spec.kt * np.average(a, weights=weights)
    expected = ref["stress"][0] * scale + np.eye(3) * spec.kt * np.average(c, weights=weights)
    np.testing.assert_allclose(atoms.get_forces(), ref["forces"] * scale, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(atoms.get_stress(voigt=False), expected, atol=1e-12, rtol=0.)


@pytest.mark.parametrize("count,persistent", [(1, False), (2, False), (1, True)])
def test_retry_does_not_repeat_the_last_step(monkeypatch, count, persistent):
    model = load(PROGRAM, radial="exact")
    monkeypatch.setenv("TM_MD_SYNC", "1")
    md = config(model, CRescale())
    reference = md.run(frames()[:count], steps=5, temperature=200.)
    original, calls, logged = model.compute_torch, [], []

    class AllocError(RuntimeError):
        device_oom = True

    def compute(*args, **kwargs):
        calls.append(len(args[0]))
        if len(calls) == 7 or (persistent and len(calls) > 7):
            raise AllocError("injected during final readout")
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "compute_torch", compute)
    actual, stats = md.run(frames()[:count], steps=5, temperature=200., return_stats=True,
                           callback=lambda frame: logged.append(frame.step))
    assert stats.atom_steps == 5 * sum(map(len, frames()[:count]))
    assert logged == list(range(6))
    if persistent:
        assert stats.oom_retries == 2 and len(calls) == 8
        assert actual[0].failed and actual[0].steps == 5
        return
    assert stats.oom_retries == 1
    for out, old in zip(actual, reference):
        check_calculator(model, out)
        np.testing.assert_array_equal(out.trajectory, old.trajectory)
        np.testing.assert_array_equal(out.atoms.get_velocities(), old.atoms.get_velocities())


@pytest.mark.parametrize("error", ["runaway", "unrelated"])
def test_only_the_failed_endpoint_is_lost(monkeypatch, error):
    from turbomace.md import driver

    model = load(PROGRAM, radial="exact")
    md = config(model, CRescale())
    reference = md.run(frames(), steps=5, temperature=200.)
    original = driver._BatchedMDRun.evaluate

    def evaluate(run, batch, *args, **kwargs):
        if kwargs.get("final") and batch.S == 2:
            if error == "unrelated":
                raise RuntimeError("unexpected readout failure")
            batch.runaway_error = "rejected endpoint"
            batch.bad = batch.energy.new_tensor([True, False]) > 0
            raise driver._Runaway("rejected endpoint")
        return original(run, batch, *args, **kwargs)

    monkeypatch.setattr(driver._BatchedMDRun, "evaluate", evaluate)
    if error == "unrelated":
        with pytest.raises(RuntimeError, match="unexpected readout failure"):
            md.run(frames(), steps=5, temperature=200.)
        return
    with pytest.warns(UserWarning, match="rejected endpoint"):
        (bad, good), stats = md.run(frames(), steps=5, temperature=200., return_stats=True)
    assert bad.failed and bad.steps == good.steps == 5
    assert stats.atom_steps == 5 * sum(map(len, frames())) and not stats.oom_retries
    check_calculator(model, good)
    np.testing.assert_array_equal(good.trajectory, reference[1].trajectory)
    np.testing.assert_array_equal(good.atoms.get_velocities(), reference[1].atoms.get_velocities())


def test_shared_walkers_stay_together_on_endpoint_oom(monkeypatch, tmp_path):
    from turbomace.md import driver

    model = load(PROGRAM, radial="exact")
    history = tmp_path / "HILLS"
    bias = Metadynamics(Distance(0, 1), .2, .01, 200., 5., 2, hills=[history], walkers=[0, 0])
    md = config(model, CRescale())
    original = driver._BatchedMDRun.evaluate

    class AllocError(RuntimeError):
        device_oom = True

    def evaluate(run, batch, *args, **kwargs):
        if kwargs.get("final"):
            raise AllocError("endpoint allocation")
        return original(run, batch, *args, **kwargs)

    monkeypatch.setattr(driver._BatchedMDRun, "evaluate", evaluate)
    with pytest.warns(UserWarning, match="replica group"):
        results, stats = md.run(frames(), steps=5, temperature=200., bias=bias, return_stats=True)
    assert all(item.failed and item.steps == 5 for item in results)
    assert stats.oom_retries == 1 and stats.batches == 1
    assert not history.exists()  # failed walkers cannot publish a successful restart history
    for item in results:
        np.testing.assert_array_equal(item.log["step"], np.arange(6))
