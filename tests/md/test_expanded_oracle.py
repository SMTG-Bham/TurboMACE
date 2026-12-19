"""Replay prescribed U and volume traces through PLUMED's expanded ensemble."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.units import GPa

from turbomace.md import MultiThermal, MultiThermalMultiBaric, OPESExpanded


@pytest.mark.parametrize("baric", [False, True])
def test_expanded_plumed_replay(tmp_path, monkeypatch, baric):
    plumed = pytest.importorskip("plumed")
    if not os.getenv("PLUMED_KERNEL"):
        pytest.skip("requires PLUMED with OPES")
    monkeypatch.chdir(tmp_path)
    temps = [270.0, 330.0]
    pressures = [-0.1, 0.1]
    expansion = (
        MultiThermalMultiBaric(300.0, 0.0, temps, pressures)
        if baric
        else MultiThermal(300.0, temps)
    )
    spec = OPESExpanded(expansion, 2, 3, deltafs="native")
    spec.start(1, 0, 20, 1.0)
    batch = SimpleNamespace(
        S=1,
        items=[SimpleNamespace(index=0)],
        pos=torch.zeros((3, 3), dtype=torch.float64),
        system=torch.zeros(3, dtype=torch.long),
    )
    batch.comp_state = [spec.init_state(batch)]
    bound = spec.bind(batch)
    # Feed the two scalars via distance actions in internal PLUMED units.
    # Preserve the temperature ratios using PLUMED 2.10's internal kB.
    ladder = ",".join(str(t * spec.kt / (300 * 0.0083144621)) for t in temps)
    action = "ECV_MULTITHERMAL ARG=u"
    if baric:
        ps = ",".join(str(p * GPa) for p in pressures)
        action = (
            "ECV_MULTITHERMAL_MULTIBARIC ARG=u,vol PRESSURE=0 PRESSURE_SET_ALL=" + ps
        )
    kernel = plumed.Plumed(kernel=os.environ["PLUMED_KERNEL"])
    cmd = kernel.cmd
    bias = []
    positions = np.zeros((3, 3))
    masses, virial, forces = np.ones(3), np.zeros((3, 3)), np.zeros((3, 3))
    try:
        cmd("setNatoms", 3)
        cmd("setTimestep", 1.0)
        cmd("setKbT", float(spec.kt))
        cmd("setLogFile", "plumed.log")
        cmd("init")
        if os.getenv("PLUMED_EXPANDED_PLUGIN"):
            cmd("readInputLine", "LOAD FILE=" + os.environ["PLUMED_EXPANDED_PLUGIN"])
        cmd("readInputLine", "u: DISTANCE ATOMS=1,2 NOPBC")
        cmd("readInputLine", "vol: DISTANCE ATOMS=1,3 NOPBC")
        try:
            cmd("readInputLine", f"ecv: {action} TEMP_SET_ALL={ladder}")
        except plumed.PlumedError as exc:
            if "is not known" in str(exc):
                pytest.skip("PLUMED built without OPES")
            raise
        cmd(
            "readInputLine",
            "op: OPES_EXPANDED ARG=ecv.* PACE=2 OBSERVATION_STEPS=3 "
            "PRINT_STRIDE=1 FILE=oracle FMT=%26.17g",
        )
        cmd("readInputLine", "PRINT ARG=op.bias FILE=trace FMT=%26.17g STRIDE=1")
        for step in range(21):
            batch.step = step
            u = positions[1, 0] = 1 + 0.05 * np.sin(step)
            volume = positions[2, 1] = 10 + np.cos(step)
            batch.volume = batch.pos.new_tensor([volume])
            energy = batch.pos.new_tensor([u])
            bound.apply(
                batch,
                step,
                energy,
                torch.zeros_like(batch.pos),
                None,
                initial=step == 0,
            )
            bias.append(energy.item() - u)
            if step == spec.end:
                bound.initialize(batch)
            cmd("setStep", step)
            cmd("setPositions", positions)
            cmd("setMasses", masses)
            cmd("setForces", forces)
            cmd("setVirial", virial)
            cmd("calc")
    finally:
        kernel.finalize()
    bound.save(batch)
    spec.write(0)
    np.testing.assert_allclose(
        np.loadtxt("native"), np.loadtxt("oracle"), atol=1e-13, rtol=1e-10
    )
    np.testing.assert_allclose(bias, np.loadtxt("trace")[:, 1], atol=1e-13, rtol=1e-10)
