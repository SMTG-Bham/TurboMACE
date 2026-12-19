"""Device umbrella windows, speculative PRINT rollback and backend selection."""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, NaNBeyond
from support.relax_helpers import LJModel, thermal_argon
from turbomace.pimd import PILE, UmbrellaWindows, pimd, umbrella
from turbomace.pimd.analysis import read_colvar
from turbomace.pimd.checkpoint import latest, read_meta
from turbomace.pimd.plumed import PlumedBias, plumed_kernel
from turbomace.pimd.umbrella import _window_bias

_DISTANCE = """UNITS LENGTH=A ENERGY=eV TIME=fs
r: DISTANCE ATOMS=1,2 NOPBC
b: RESTRAINT ARG=r AT={AT} KAPPA={KAPPA}
PRINT ARG=r,b.bias STRIDE={STRIDE} FILE={DIR}/COLVAR
"""


@pytest.fixture(autouse=True)
def double_precision():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_replay_and_restart(tmp_path, monkeypatch):
    crystal = thermal_argon((2, 2, 2), 60., seed=3)
    opts = dict(beads=4, temperature=60., timestep=6., seed=2, skin=.3, log_interval=7,
                trajectory_interval=3, init="free", return_stats=True, checkpoint_interval=37)
    whole, split = [UmbrellaWindows.proton_transfer(0, 1, 2, [-.1, .1], [.01, .02], tmp_path / d, stride=3)
                    for d in ("whole", "split")]
    monkeypatch.setenv("TM_PIMD_SYNC", "1")
    reference, _ = umbrella(crystal, LJModel(), whole, steps=150, **opts)
    monkeypatch.setenv("TM_PIMD_SYNC", "16")
    _, first = umbrella(crystal, LJModel(), split, steps=75, **opts)
    for i in range(2):
        with split.colvar(i).open("a") as stream:
            stream.write("stale tail\n")
    results, second = umbrella(crystal, LJModel(), UmbrellaWindows.load(split.run_dir), steps=150, **opts)
    assert first.replays + second.replays > 0
    for i, result in enumerate(results):
        np.testing.assert_array_equal(result.beads, reference[i].beads)
        assert whole.colvar(i).read_bytes() == split.colvar(i).read_bytes()
        rows = read_colvar(split.colvar(i))
        q = result.trajectory
        pt = np.linalg.norm(q[:, 1] - q[:, 0], axis=1) - np.linalg.norm(q[:, 1] - q[:, 2], axis=1)
        np.testing.assert_array_equal(rows["time"], result.trajectory_steps * 6)
        np.testing.assert_allclose(rows["pt"], pt, atol=6e-7)
        np.testing.assert_allclose(rows["umbrella.bias"], .5 * split.kappa[i] * (pt - split.centres[i])**2,
                                   atol=6e-7)


def test_distance_drop(tmp_path, monkeypatch):
    monkeypatch.setenv("TM_PIMD_SYNC", "8")
    walkers = [Atoms(name, positions=[[0, 0, 0], [.3, 0, 0]]) for name in ("H2", "HeH", "H2")]
    windows = UmbrellaWindows(_DISTANCE, [.7, .75, .8], 2., tmp_path, cv="r", stride=1)
    opts = dict(beads=3, timestep=.5, seed=1, thermostat=PILE(tau=20.), trajectory_interval=1)
    umbrella(walkers, NaNBeyond(.25), windows, steps=40, **opts)
    results = umbrella(walkers, NaNBeyond(.25), windows, steps=45, **opts)
    assert [r.failed for r in results] == [False, True, False]
    for i, result in enumerate(results):
        rows = read_colvar(windows.colvar(i))
        np.testing.assert_array_equal(rows["time"], np.arange(result.steps + 1) * .5)
        np.testing.assert_allclose(rows["b.bias"], (rows["r"] - windows.centres[i])**2, atol=2e-6)


def test_fallback_and_zero_steps(tmp_path, monkeypatch):
    model = HarmonicTrap(1)
    monkeypatch.setattr(PlumedBias, "__init__", lambda self, inputs: None)
    ck = tmp_path / "checkpoint"
    custom = UmbrellaWindows(_DISTANCE.replace(" NOPBC", ""), [1.], 2., tmp_path / "custom", cv="r")
    assert type(_window_bias(custom, ck, None, model)) is PlumedBias
    windows = UmbrellaWindows.proton_transfer(0, 1, 2, [0.], 2., tmp_path)
    atoms = Atoms("OHO", positions=[[-1., 0, 0], [.1, 0, 0], [1., 0, 0]])
    umbrella(atoms, model, windows, beads=2, steps=0)
    assert read_colvar(windows.colvar(0))["time"].tolist() == [0.]
    umbrella(atoms, model, windows, beads=2, steps=2)
    assert windows.colvar(0).with_name("bck.0.COLVAR").exists()
    assert read_meta(latest(ck))["config"]["bias"]["type"] == "NativeWindowBias"


def test_plumed_restart_and_parity(tmp_path):
    pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("requires PLUMED kernel")
    legacy, native = [UmbrellaWindows.proton_transfer(0, 1, 2, [-.2, .1], [1., 2.], tmp_path / d, stride=1)
                      for d in ("legacy", "native")]
    atoms = Atoms("OHO", positions=[[-1., 0, 0], [.1, .2, 0], [1., 0, 0]])
    opts = dict(beads=4, timestep=.2, seed=5, checkpoint_interval=4, trajectory_interval=1)
    ck = legacy.run_dir / "checkpoint"
    pimd([atoms, atoms], HarmonicTrap(1), steps=4, bias=PlumedBias(legacy.write()), checkpoint_dir=ck, **opts)
    reference = umbrella(atoms, HarmonicTrap(1), legacy, steps=10, **opts)
    assert read_meta(latest(ck))["config"]["bias"]["type"] == "PlumedBias"
    results = umbrella(atoms, HarmonicTrap(1), native, steps=10, **opts)
    for i, result in enumerate(results):
        np.testing.assert_allclose(result.trajectory, reference[i].trajectory, atol=1e-12, rtol=0.)
        rows = read_colvar(native.colvar(i))
        expected = read_colvar(legacy.colvar(i))
        for field in ("time", "pt", "umbrella.bias"):
            np.testing.assert_allclose(rows[field], expected[field], atol=1e-6, rtol=0.)
