"""Host-side CUDA ASE list transitions with a recording neighbour search."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.build import bulk

from turbomace import neighbors as nl


@pytest.fixture
def search(monkeypatch):
    calls = []

    def record(atoms, cutoff, *, positions=None):
        xyz = atoms.positions if positions is None else positions
        calls.append((cutoff, xyz.copy()))
        edge = SimpleNamespace(device=torch.device("cuda:0"), shape=(32 * len(atoms),))
        return (edge, edge, edge)

    monkeypatch.setattr(nl, "_cuda_nl_device", record)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2 << 30, 4 << 30))
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1")
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    return calls


def make_case(skin="auto"):
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 6
    builder = nl.SkinGraphBuilder(6., lambda z: z, skin=skin, cuda=True, backend="cuda")
    builder.device_lists = len(a)
    return a, builder


def move(a, distance):
    a.positions[0, 0] += distance
    a.positions[-1, 0] -= distance


@pytest.mark.parametrize("distance,width", [(.3, .625), (.35, .75), (.4, 1.), (.54, 1.25)])
def test_widen_at_original_anchor(search, distance, width):
    a, builder = make_case()
    initial = a.positions.copy()
    first = builder._ase_topology(a)[0]
    version = builder.version
    first.update(i=np.zeros(1), i32=np.zeros(1))
    move(a, distance)
    wide = builder._ase_topology(a)[0]
    assert builder.version != version and first["version"] != wide["version"]
    assert "i" not in wide and "i32" not in wide
    assert search[1][0] == 6. + width
    np.testing.assert_array_equal(search[1][1], initial)
    assert not np.shares_memory(wide["pos"], a.positions)
    for delta in (distance, -distance, 0., distance):
        a.positions[:] = initial
        move(a, delta)
        assert builder._ase_topology(a)[0] is wide
    assert builder.n_builds == len(search) == 2
    assert copy.copy(builder)._ref is None
    a.positions[:] = initial
    move(a, width / 2 + .001)
    assert builder._ase_topology(a)[0] is not wide
    np.testing.assert_array_equal(search[-1][1], a.positions)


@pytest.mark.parametrize("change", ["species", "pbc", "strain", "late", "explicit", "deterministic",
                                     "memory", "translation", "unrelated", "oom"])
def test_widening_is_optional(search, change, monkeypatch):
    a, b = make_case(.5 if change == "explicit" else "auto")
    first = b._ase_topology(a)[0]
    if change == "late":
        assert b._ase_topology(a)[0] is first
    if change == "species":
        a.numbers[-1] = 8
    if change == "pbc":
        a.pbc[0] = False
    if change == "strain":
        a.cell[0, 0] *= .90
    if change == "deterministic":
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    if change == "memory":
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1, 4 << 30))
    if change == "oom":
        original = nl._cuda_nl_device

        def fail(atoms, cutoff, **kwargs):
            if cutoff > 6.5:
                raise torch.cuda.OutOfMemoryError
            return original(atoms, cutoff, **kwargs)

        monkeypatch.setattr(nl, "_cuda_nl_device", fail)
    if change == "translation":
        a.positions[:, 0] += .31
        assert b._ase_topology(a)[0] is first
        assert len(search) == 1
        return
    move(a, .7 if change == "unrelated" else .3)
    assert b._ase_topology(a)[0] is not first
    assert len(search) == 2 and search[-1][0] == 6.5
    np.testing.assert_array_equal(search[-1][1], a.positions)


@pytest.mark.parametrize("change", ["pbc", "species", "deterministic", "strain", "size"])
def test_wide_reference_invalidated(search, monkeypatch, change):
    a, b = make_case()
    b._ase_topology(a)
    move(a, .3)
    wide = b._ase_topology(a)[0]
    if change == "pbc":
        a.pbc[0] = False
    elif change == "species":
        a.numbers[-1] = 8
    elif change == "deterministic":
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    elif change == "strain":
        a.cell[1, 0] = .01
    else:
        del a[-1]
    assert b._ase_topology(a)[0] is not wide
    assert b.n_builds == 3


@pytest.mark.parametrize("distance,shorter", [(0.2, True), (0.3125, False), (0.4, False)])
def test_delayed_inner_trial_keeps_original_anchor(search, monkeypatch, distance, shorter):
    class Edges:
        device = torch.device("cuda:0")

        def __init__(self, count):
            self.shape = (count,)

        def __len__(self):
            return self.shape[0]

    def record(atoms, cutoff, *, positions=None):
        search.append((cutoff, (atoms.positions if positions is None else positions).copy()))
        edge = Edges((100 if cutoff == 7. else 90) * len(atoms))
        return (edge, edge, edge)

    monkeypatch.setattr(nl, "_cuda_nl_device", record)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    builder = nl.SkinGraphBuilder(6., lambda z: z, skin="auto", cuda=True, backend="cuda")
    builder.device_lists = len(a)
    origin = a.positions.copy()

    def current():
        return builder._ase_topology(a)[0]

    outer = current()
    move(a, distance)
    for _ in range(254):
        assert current() is outer
    result = current()
    if shorter:
        assert result is outer["inner"] and result["version"] != outer["version"]
        assert search[1][0] == 6.625
        np.testing.assert_array_equal(search[1][1], origin)
    else:
        assert result is outer and outer["inner"] is None
    a.positions[:] = origin
    move(a, -distance)
    assert current() is result
    a.positions[:] = origin
    # Three small components can exceed the sphere. Falling back retains
    # the original, still valid 1 Å list and ends the trial.
    a.positions[0] += .19
    a.positions[-1] -= .19
    assert current() is outer
    a.positions[:] = origin
    assert current() is outer
    assert len(search) == 1 + int(shorter) and builder.n_builds == 1
    a.positions[0, 0] += .51
    a.positions[-1, 0] -= .51
    assert current() is not outer and builder.n_builds == 2
