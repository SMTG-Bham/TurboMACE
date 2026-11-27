"""Capacity probes only count calls with complete, finite physical outputs."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from bench.plan import probe


@pytest.mark.parametrize("name,value", [
    ("energy", np.nan), ("energy", [1.0]), ("forces", [[0., np.inf, 0.]]), ("forces", np.empty((0, 3))),
    ("stress", [0., 0., 0., 0., 0., -np.inf]), ("stress", np.zeros((3, 3))), ("stress", None),
])
def test_probe_rejects_incomplete_or_invalid_later_call(name, value, monkeypatch, capsys):
    monkeypatch.delenv("PROBE_NOSTRESS", raising=False)
    atoms = Atoms("H", positions=[[0., 0., 0.]], cell=[4] * 3, pbc=True)
    monkeypatch.setattr(probe, "perovskite", lambda *args, **kw: atoms)
    monkeypatch.setattr(probe, "DriverWatch", lambda: SimpleNamespace(finish=lambda: 0.))
    monkeypatch.setattr(probe, "make_calc", lambda args: (object(), "ase"))
    valid = dict(energy=0., forces=np.zeros((1, 3)), stress=np.zeros(6))
    invalid = {**valid, name: value}
    if value is None:
        del invalid[name]
    results = iter((valid, invalid))
    monkeypatch.setattr(probe, "evaluate", lambda *args: next(results))
    monkeypatch.setattr(probe, "versions", lambda: {})
    monkeypatch.setattr(probe.os, "_exit", lambda code: None)
    monkeypatch.setattr(sys, "argv", ["probe", "--package", "sx-cap", "--atoms", "1", "--calls", "2"])
    probe.main()
    row = json.loads(capsys.readouterr().out.removeprefix("PROBE_JSON "))
    assert row["status"] == "failed" and row["outputs"] == "efs"
    assert len(row["call_s"]) == 1
    assert name in row["reason"] and "call 2" in row["reason"]


def test_stress_matches_requested_calculator_outputs(monkeypatch):
    atoms = Atoms("H", cell=[4] * 3, pbc=True)
    calc = SinglePointCalculator(atoms, energy=0., forces=np.zeros((1, 3)), stress=np.eye(3))
    monkeypatch.delenv("PROBE_NOSTRESS", raising=False)
    ase = probe.evaluate(calc, atoms, "mt")
    probe._validate_result(ase, len(atoms), probe._stress_shape(atoms, "mt"), 1)
    assert ase["stress"].shape == (6,)

    monkeypatch.setenv("PROBE_NOSTRESS", "1")
    no_stress_calc = SinglePointCalculator(atoms, energy=0., forces=np.zeros((1, 3)))
    optional = probe.evaluate(no_stress_calc, atoms, "mt")
    assert optional["stress"] is None
    probe._validate_result(optional, len(atoms), probe._stress_shape(atoms, "mt"), 1)

    def compute(at, *, forces, stress, max_atoms):
        assert forces and stress and max_atoms == len(at)
        return dict(energy=0., forces=np.zeros((len(at), 3)), stress=np.eye(3))

    native = probe.evaluate(SimpleNamespace(compute=compute), atoms, "tm-tiled")
    probe._validate_result(native, len(atoms), probe._stress_shape(atoms, "tm-tiled"), 1)
    with pytest.raises(ValueError, match="stress shape"):
        probe._validate_result(ase, len(atoms), probe._stress_shape(atoms, "tm-tiled"), 1)


def test_zero_calls_rejected_before_device_initialization(monkeypatch, capsys):
    monkeypatch.setattr(probe, "DeviceWatch", lambda: pytest.fail("initialized GPU"))
    monkeypatch.setattr(sys, "argv", ["probe", "--package", "tm", "--atoms", "5", "--calls", "0"])
    with pytest.raises(SystemExit) as caught:
        probe.main()
    assert caught.value.code == 2 and "--calls" in capsys.readouterr().err


@pytest.mark.parametrize("error,status", [
    (MemoryError(), "oom"),
    (RuntimeError("CUDA error from cudaMalloc: out of memory"), "oom"),
    (RuntimeError("Kokkos ERROR: Cuda memory space failed to allocate 14.13 GiB"), "oom"),
    (RuntimeError("std::bad_alloc"), "oom"),
    (RuntimeError("cudaMalloc returned cudaErrorMemoryAllocation"), "oom"),
    (RuntimeError("cudaMalloc: an illegal memory access was encountered"), "failed"),
    (RuntimeError("Kokkos ERROR: Cuda memory space: invalid device ordinal"), "failed"),
])
def test_probe_distinguishes_exhaustion_from_other_device_errors(error, status, monkeypatch, capsys):
    def device_error():
        raise error

    monkeypatch.setattr(probe, "DriverWatch", device_error)
    monkeypatch.setattr(probe, "versions", lambda: {})
    monkeypatch.setattr(probe.os, "_exit", lambda code: None)
    monkeypatch.setattr(sys, "argv", ["probe", "--package", "sx-cap", "--atoms", "5"])
    probe.main()
    row = json.loads(capsys.readouterr().out.removeprefix("PROBE_JSON "))
    assert row["status"] == status and row["reason"] == repr(error)
