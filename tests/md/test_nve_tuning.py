"""Check CUDA fixed-cell scheduling decisions without a GPU or checkpoint."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from turbomace._repeated import _MP, _MPA
from turbomace.md import Berendsen, Bussi, Langevin, NVE, NVT
from turbomace.md.driver import _fixed_cell_tuning
from turbomace.model import TurboMACE


@pytest.mark.parametrize("ops", [_MP, _MPA])
def test_tuning_scope(monkeypatch, ops):
    model = object.__new__(TurboMACE)
    model.program = SimpleNamespace(ops=[SimpleNamespace(op=op) for op in ops.split()])
    model.r_max = 6.
    model.radial = "spline"
    model.dispersion = None
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.delenv("TM_MD_NVE_TUNE", raising=False)
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    cfg = dict(ensemble=NVE(), skin="auto", fix_com=False, traj_interval=0, callback=None,
               steps=128, log_interval=40, force_dev=False, hma=None, timestep=1., dt=.1)
    item = SimpleNamespace(n=512, pbc=np.ones(3, bool), velocities=np.zeros((512, 3)),
                           cons=[], steps_done=0, schedule=None)
    dev = torch.device("cuda")
    assert _fixed_cell_tuning(cfg, [item], dev, model) == .64
    monkeypatch.delenv("TM_MD_NVT_TUNE", raising=False)
    for bath in (Langevin(), Bussi()):
        nvt = dict(cfg, ensemble=NVT(bath), fix_com=True, log_interval=10)
        with monkeypatch.context() as mp:
            mp.setenv("TM_MD_NVE_TUNE", "0")
            assert _fixed_cell_tuning(nvt, [item], dev, model) == .64
            assert _fixed_cell_tuning(nvt, [item, item], dev, model) is None
            fast = SimpleNamespace(**{**vars(item), "velocities": np.full((512, 3), .12)})
            assert _fixed_cell_tuning(nvt, [fast], dev, model) is None
            large = SimpleNamespace(**{**vars(item), "n": 4096})
            assert _fixed_cell_tuning(nvt, [large], dev, model) == .5
            for key, val in [("log_interval", 9), ("exchange_index", 0), ("ensemble", NVT(Berendsen())),
                             ("skin", 0.), ("callback", object()), ("traj_interval", 50)]:
                assert _fixed_cell_tuning({**nvt, key: val}, [item], dev, model) is None
            for one in (item, fast, large):  # a given skin stays and the unused virials are left out
                assert _fixed_cell_tuning({**nvt, "skin": .8}, [one], dev, model) == .8
            mp.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
            assert _fixed_cell_tuning(nvt, [item], dev, model) is None
        with monkeypatch.context() as mp:
            mp.setenv("TM_MD_NVT_TUNE", "0")
            assert _fixed_cell_tuning(nvt, [item], dev, model) is None
            assert _fixed_cell_tuning(cfg, [item], dev, model) == .64

    # The narrow NVT skin is fp64 only (#1025), fp32 and mixed keep the usual width. NVE and large NVT cells keep their
    # schedule in every precision.
    nvt = dict(cfg, ensemble=NVT(Langevin()), log_interval=10)
    large = SimpleNamespace(**{**vars(item), "n": 4096})
    for precision, narrow in [("fp64", .64), ("fp32", 1.), ("mixed", 1.)]:
        with monkeypatch.context() as patch:
            patch.setattr(model, "precision", precision, raising=False)
            assert _fixed_cell_tuning(nvt, [item], dev, model) == narrow
            assert _fixed_cell_tuning(nvt, [large], dev, model) == .5
            assert _fixed_cell_tuning(cfg, [item], dev, model) == .64

    for attr, value in [("r_max", 5.), ("radial", "exact"), ("dispersion", object()),
                        ("program", SimpleNamespace(ops=[]))]:
        with monkeypatch.context() as patch:
            patch.setattr(model, attr, value)
            assert _fixed_cell_tuning(cfg, [item], dev, model) is None
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
        assert _fixed_cell_tuning(cfg, [item], dev, model) is None
    with monkeypatch.context() as patch:
        patch.setattr(torch.version, "hip", "test")
        assert _fixed_cell_tuning(cfg, [item], dev, model) is None
    item.velocities[-1, 1] = .2
    assert _fixed_cell_tuning(cfg, [item], dev, model) == 1.
    assert _fixed_cell_tuning(cfg, [item, item], dev, model) is None
    for key, val in [("fix_com", True), ("traj_interval", 10), ("skin", .4), ("log_interval", 31),
                     ("callback", object()), ("ensemble", None), ("timestep", 2.)]:
        assert _fixed_cell_tuning({**cfg, key: val}, [item], dev, model) is None
    for key, val in [("steps", 127), ("force_dev", True), ("hma", object())]:
        assert _fixed_cell_tuning({**cfg, key: val}, [item], dev, model) is None
    assert _fixed_cell_tuning(cfg, [item], torch.device("cpu"), model) is None
    for key, val in [("cons", [object()]), ("steps_done", 1), ("schedule", (1., 2., 0, 20)),
                     ("n", 255), ("n", 32769), ("pbc", np.array([True, False, True]))]:
        other = SimpleNamespace(**{**vars(item), key: val})
        assert _fixed_cell_tuning(cfg, [other], dev, model) is None
    for n in (1024, 32768):
        large = SimpleNamespace(**{**vars(item), "n": n})
        assert _fixed_cell_tuning(cfg, [large], dev, model) == .5
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    assert _fixed_cell_tuning(cfg, [item], dev, model) is None
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    assert _fixed_cell_tuning(cfg, [item], dev, model) == 1.
    monkeypatch.setenv("TM_MD_NVE_TUNE", "0")
    assert _fixed_cell_tuning(cfg, [item], dev, model) is None
