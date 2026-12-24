"""SM100 automatic fixed-cell scheduling. Compare the same numerical skin."""
import os

import numpy as np
import pytest
from ase.build import bulk
from support.devices import requires_cuda

from turbomace.md import MD, NVE, NVT, Bussi, Langevin

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(autouse=True)
def list_order(monkeypatch):
    """The widths below are those of lists read in full. Packed rows take a wide skin (test_cuda_skin_rows.py)."""
    monkeypatch.setenv("TM_SKIN_ROWS", "0")


@pytest.fixture(scope="module", params=["TM_REPEATED_MP0", "TM_REPEATED_MPA0"])
def model(request):
    import torch
    from turbomace import load

    if torch.version.hip is not None or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("needs SM100")
    path = os.getenv(request.param)
    if not path:
        pytest.skip(f"set {request.param} to an exported model")
    return load(path, device="cuda", precision="fp64")


@pytest.mark.parametrize("steps,log_interval", [(137, 32), (128, 128)])
def test_tuned_nve_preserves_log_and_final_state(model, monkeypatch, steps, log_interval):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    atoms.rattle(.02, seed=17)
    atoms.set_velocities(np.random.default_rng(4).normal(0., .024, (len(atoms), 3)))

    def run(switch, skin):
        if switch is None:
            monkeypatch.delenv("TM_MD_NVE_TUNE", raising=False)
        else:
            monkeypatch.setenv("TM_MD_NVE_TUNE", switch)
        md = MD(model, ensemble=NVE(), timestep=1., fix_com=False, log_interval=log_interval,
                skin=skin, trajectory_interval=0, log_stress=True)
        r, st = md.run(atoms.copy(), steps=steps, return_stats=True)
        assert not r.failed and r.steps == steps
        return r, st

    # The native convolution caches its deterministic mode on first use. Keep
    # pytest's process-wide setting intact and exercise the schedule in Python.
    from turbomace.md import driver

    env_set = driver.env_set
    monkeypatch.setattr(driver, "env_set", lambda key: key != "TM_DETERMINISTIC" and env_set(key))
    a, sa = run(None, "auto")
    b, sb = run("0", .64)
    assert sa.skin == sb.skin == .64
    for field in ("energy", "temperature", "pressure", "stress"):
        np.testing.assert_allclose(a.log[field], b.log[field], rtol=0, atol=1.e-9)
    for key in ("get_positions", "get_velocities", "get_forces", "get_stress"):
        np.testing.assert_allclose(getattr(a.atoms, key)(), getattr(b.atoms, key)(), rtol=0, atol=1.e-9)
    assert run(None, .42)[1].skin == .42
    assert run("0", "auto")[1].skin == 1.


@pytest.mark.parametrize("bath", [Langevin, Bussi])
@pytest.mark.parametrize("noise,fix_com", [("torch", True), ("hash", False)])
def test_tuned_nvt_replay(model, monkeypatch, bath, noise, fix_com):
    """Stress is sparse. A rejected chunk must still restore the thermostat RNG."""
    from turbomace.md import driver

    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    atoms.rattle(.02, seed=17)
    atoms.set_velocities(np.random.default_rng(4).normal(0., .036, (len(atoms), 3)))
    # Keep the native deterministic setting as in the NVE check above.
    env_set = driver.env_set
    monkeypatch.setattr(driver, "env_set", lambda key: key != "TM_DETERMINISTIC" and env_set(key))
    monkeypatch.delenv("TM_MD_NVT_TUNE", raising=False)
    monkeypatch.setenv("TM_MD_SYNC", "16")
    monkeypatch.setattr(driver, "_plan_chunk", lambda last, step, bound, vmax, cfg:
                        ((step, bound, step if bound == 0.0 else last[2]), 1 << 20))

    def run(skin):
        md = MD(model, ensemble=NVT(bath()), seed=54, noise=noise, fix_com=fix_com,
                log_stress=True, skin=skin)
        r, stats = md.run(atoms.copy(), temperature=600., steps=137, return_stats=True)
        assert not r.failed and r.steps == 137
        assert stats.skin == .64 and stats.rebuilds > 1 and stats.replays > 0
        return r

    tuned, given = run("auto"), run(.64)
    monkeypatch.setenv("TM_MD_NVT_TUNE", "0")  # stress at every step
    control = run(.64)
    for key in ("get_positions", "get_velocities", "get_forces", "get_stress"):
        np.testing.assert_array_equal(getattr(given.atoms, key)(), getattr(tuned.atoms, key)())
    for field in ("energy", "kinetic", "temperature", "pressure", "stress"):
        np.testing.assert_allclose(tuned.log[field], control.log[field], rtol=0, atol=1.e-9)
    for key in ("get_positions", "get_velocities", "get_forces", "get_stress"):
        np.testing.assert_allclose(getattr(tuned.atoms, key)(), getattr(control.atoms, key)(), rtol=0, atol=1.e-9)


@pytest.mark.parametrize("var", ["TM_REPEATED_MP0", "TM_REPEATED_MPA0"])
@pytest.mark.parametrize("precision,skin", [("fp64", .64), ("fp32", 1.), ("mixed", 1.)])
def test_narrow_nvt_skin_is_fp64_only(monkeypatch, var, precision, skin):
    """In fp32 and mixed a 0.64 Å list is no cheaper per call, so small NVT cells keep the ordinary skin (#1025)."""
    import torch
    from turbomace import load
    from turbomace.md import driver

    if torch.version.hip is not None or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("needs SM100")
    path = os.getenv(var)
    if not path:
        pytest.skip(f"set {var} to an exported model")
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    atoms.rattle(.02, seed=17)
    atoms.set_velocities(np.random.default_rng(4).normal(0., .036, (len(atoms), 3)))
    env_set = driver.env_set
    monkeypatch.setattr(driver, "env_set", lambda key: key != "TM_DETERMINISTIC" and env_set(key))
    monkeypatch.delenv("TM_MD_NVT_TUNE", raising=False)
    md = MD(load(path, device="cuda", precision=precision), ensemble=NVT(Langevin()), seed=54, skin="auto")
    r, stats = md.run(atoms.copy(), temperature=600., steps=137, return_stats=True)
    assert not r.failed and r.steps == 137
    assert stats.skin == skin
