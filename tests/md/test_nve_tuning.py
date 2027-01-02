"""Check CUDA fixed-cell scheduling decisions without a GPU or checkpoint."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from turbomace import Dispersion
from turbomace._repeated import _MP, _MPA
from turbomace.md import Berendsen, Bussi, Langevin, NVE, NVT
from turbomace.md.driver import _fixed_cell_tuning, _packed_skin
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


@pytest.mark.parametrize("ops", [_MP, _MPA])
def test_wide_skin_scope(monkeypatch, ops):
    """``skin="auto"`` widens where the engine moves the active edges to the front of each row (TM_SKIN_ROWS)."""
    model = object.__new__(TurboMACE)
    model.program = SimpleNamespace(ops=[SimpleNamespace(op=op) for op in ops.split()])
    model.r_max = 6.
    model.radial = "spline"
    model.dispersion = None
    gpu = [(10, 0)]
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: gpu[0])
    free = [160 << 30]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free[0], 180 << 30))
    for name in ("memory_reserved", "memory_allocated"):  # what earlier tests left in PyTorch's cache is free too
        monkeypatch.setattr(torch.cuda, name, lambda device: 0)
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    monkeypatch.delenv("TM_SKIN_ROWS", raising=False)
    dev, cfg = torch.device("cuda"), dict(skin="auto")

    def item(n=512, density=.085, pbc=(True, True, True)):
        return SimpleNamespace(n=n, cell=np.eye(3) * (n / density) ** (1 / 3), pbc=np.array(pbc), numbers=np.arange(1, 3))

    for n in (8, 512, 4096, 65536):
        assert _packed_skin(cfg, [item(n)], dev, model) == 2.
    assert _packed_skin(cfg, [item(density=.1)], dev, model) == pytest.approx((150 / np.pi / .1) ** (1 / 3) - 6)
    assert _packed_skin(cfg, [item(density=.176)], dev, model) < .5  # diamond: the usual width stays
    for one in (item(7), item(65537), item(pbc=(True, True, False))):
        assert _packed_skin(cfg, [one], dev, model) == 0
    for gpu[0], width in (((8, 6), 0.), ((8, 0), 2.), ((10, 0), 2.)):
        assert _packed_skin(cfg, [item()], dev, model) == width
    assert _packed_skin(cfg, [item(), item(64)], dev, model) == 2.  # a batch, by its densest structure
    assert _packed_skin(cfg, [item(), item(density=.1)], dev, model) == _packed_skin(cfg, [item(density=.1)], dev, model)
    assert _packed_skin(cfg, [item(), item(density=.3)], dev, model) == 0.
    with np.errstate(divide="raise", invalid="raise"):
        assert _packed_skin(cfg, [item(), item(0)], dev, model) == 0.
    assert _packed_skin(cfg, [item(), item(pbc=(False,) * 3)], dev, model) == 0
    assert _packed_skin(cfg, [item(4)] * 2, dev, model) == 2. and _packed_skin(cfg, [item(4)] * 2, dev, model, 4) == 0
    assert _packed_skin(cfg, [item(40000)] * 2, dev, model) == 0
    assert _packed_skin(cfg, [item(40000)] * 2, dev, model, 40000) == 2.  # one structure per call
    assert _packed_skin(dict(skin=1.), [item()], dev, model) == 0
    assert _packed_skin(cfg, [item()], torch.device("cpu"), model) == 0
    for attr, value in [("radial", "exact"), ("dispersion", object()), ("program", SimpleNamespace(ops=[]))]:
        with monkeypatch.context() as patch:
            patch.setattr(model, attr, value)
            assert _packed_skin(cfg, [item()], dev, model) == 0
    with monkeypatch.context() as patch:  # a correction that finds its own pairs, and those that keep large lists
        patch.setattr(model, "engine", SimpleNamespace(packs_rows=lambda *a: True), raising=False)
        patch.setattr(model, "species_of", lambda numbers: np.asarray(numbers) + 3, raising=False)
        for correction, width in ((Dispersion(method="pbe"), 2.), (Dispersion(model="d2", method="pbe"), 2.),
                                  (Dispersion(method="pbe", atm=True), 0.), (Dispersion(model="d4", method="pbe"), 0.)):
            patch.setattr(model, "dispersion", correction)
            assert _packed_skin(cfg, [item()], dev, model) == width
    with monkeypatch.context() as patch:  # another model: the engine tells
        patch.setattr(model, "program", SimpleNamespace(ops=[]))
        patch.setattr(model, "species_of", lambda numbers: np.asarray(numbers) + 3, raising=False)
        for packs in (True, False):
            asked = []
            patch.setattr(model, "engine", SimpleNamespace(packs_rows=lambda *a: asked.append(a) or packs), raising=False)
            assert _packed_skin(cfg, [item(), item(64)], dev, model) == 2. * packs and asked == [(576, [4, 5])]
    model._wide_room.clear()
    free[0] = 10 << 30  # room for 6,710 atoms in fp64 and 26,843 in fp32
    for precision, n in (("fp64", 6710), ("fp32", 26843)):
        model.precision = precision
        assert [_packed_skin(cfg, [item(k)], dev, model) for k in (n + 1, n)] == [0., 2.]
    free[0] = 1 << 30  # the engine holds the memory of a size that ran
    assert [_packed_skin(cfg, [item(k)], dev, model) for k in (n + 1, n)] == [0., 2.]
    for name in ("TM_JIT", "TM_CONV_ATOMIC"):  # their kernels read every stored edge
        with monkeypatch.context() as patch:
            patch.setenv(name, "0")
            assert _packed_skin(cfg, [item()], dev, model) == 0
    gpu[0] = (8, 6)
    monkeypatch.setenv("TM_SKIN_ROWS", "1")  # on every GPU
    assert _packed_skin(cfg, [item()], dev, model) == 2.
    monkeypatch.setenv("TM_DETERMINISTIC", "1")
    assert _packed_skin(cfg, [item()], dev, model) == 0
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setenv("TM_SKIN_ROWS", "0")
    assert _packed_skin(cfg, [item()], dev, model) == 0
