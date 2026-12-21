"""Replay identical Cartesian frames through PLUMED and the native CPU bias.

Set PLUMED_KERNEL to a PLUMED 2.10.2 library. For builds without OPES,
PLUMED_OPES_PLUGIN may point to OPESmetad.cpp compiled as a shared library.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase.units import kB
from turbomace.cv import Distance
from turbomace.md import OPES, Metadynamics


def _oracle(frames, action, fields):
    plumed = pytest.importorskip("plumed")
    kernel = plumed.Plumed(kernel=os.environ["PLUMED_KERNEL"])
    cmd = kernel.cmd
    forces = np.zeros_like(frames)
    masses = np.ones(2)
    virial = np.zeros((3, 3))
    try:
        # Use the same numerical units for coordinates, energy and time by
        # passing all inputs (including kBT) directly in PLUMED internal units.
        cmd("setNatoms", 2)
        cmd("setTimestep", 1.0)
        cmd("setKbT", float(kB * 300))
        cmd("setLogFile", "plumed.log")
        cmd("init")
        if action.startswith("opes") and os.getenv("PLUMED_OPES_PLUGIN"):
            cmd("readInputLine", "LOAD FILE=" + os.environ["PLUMED_OPES_PLUGIN"])
        cmd("readInputLine", "cv: DISTANCE ATOMS=1,2 NOPBC")
        try:
            cmd(
                "readInputLine",
                action + " ARG=cv PACE=2 BIASFACTOR=5 FILE=history FMT=%26.17g",
            )
        except plumed.PlumedError as exc:
            if 'module "opes"' in str(exc) and "is not known" in str(exc):
                pytest.skip("PLUMED built without OPES")
            raise
        cmd(
            "readInputLine",
            f"PRINT ARG={','.join(fields)} FILE=trace FMT=%26.17g STRIDE=1",
        )
        for step, frame in enumerate(frames):
            cmd("setStep", step)
            cmd("setPositions", frame)
            cmd("setMasses", masses)
            cmd("setForces", forces[step])
            cmd("setVirial", virial)
            cmd("calc")
    finally:
        kernel.finalize()
    return np.loadtxt("trace"), np.loadtxt("history"), forces


def _native(frames, bias):
    positions = torch.from_numpy(frames.copy())
    batch = SimpleNamespace(
        S=1,
        pos=positions[0],
        cell=torch.eye(3, dtype=torch.float64)[None],
        offsets=np.array([0, 2]),
        system=torch.zeros(2, dtype=torch.long),
        items=[SimpleNamespace(index=0, pbc=np.zeros(3, dtype=bool))],
    )
    bias.start(1, 0, len(frames) - 1, 1.0)
    state = bias.init_state(batch)
    batch.comp_state = [state]
    bound = bias.bind(batch)
    forces = torch.zeros_like(positions)
    trace = []
    for step, frame in enumerate(positions):
        batch.step = step
        batch.pos = frame
        bound.apply(
            batch, step, frame.new_zeros(1), forces[step], None, initial=step == 0
        )
        trace.append([step, *(state[key].item() for key in bias.fields)])
    bound.save(batch)
    bias.write(0)
    return np.array(trace), np.loadtxt("native"), forces.numpy()


pytestmark = pytest.mark.skipif(
    not os.getenv("PLUMED_KERNEL"), reason="requires PLUMED_KERNEL"
)


def _replay(bias, action):
    # Cross the same region repeatedly, including excursions past the cutoff.
    frames = np.zeros((33, 2, 3))
    t = np.arange(len(frames))
    frames[:, 1, 0] = 2 + 0.32 * np.sin(t * 0.43) + 0.07 * np.cos(t * 1.3)
    trace, history, forces = _oracle(frames, action, bias.fields)
    actual, records, applied = _native(frames, bias)
    np.testing.assert_allclose(
        records, history, rtol=1e-10, atol=1e-14, err_msg="depositions"
    )
    np.testing.assert_allclose(
        applied, forces, rtol=1e-10, atol=1e-14, err_msg="forces"
    )
    if "opes.nker" in bias.fields:
        np.testing.assert_array_equal(actual[:, -1], trace[:, -1])
    for i, name in enumerate(["time", *bias.fields]):
        np.testing.assert_allclose(
            actual[:, i], trace[:, i], rtol=1e-10, atol=1e-14, err_msg=name
        )


def test_metad_oracle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bias = Metadynamics(Distance(0, 1), 0.2, 0.01, 300, 5, 2, hills="native")
    _replay(bias, "metad: METAD HEIGHT=0.01 SIGMA=0.2")


@pytest.mark.parametrize("method", ["OPES_METAD", "OPES_METAD_EXPLORE"])
@pytest.mark.parametrize("compression", [0, 1])
@pytest.mark.parametrize("adaptive", [0, 6])
def test_opes_oracle(tmp_path, monkeypatch, method, compression, adaptive):
    monkeypatch.chdir(tmp_path)
    bias = OPES(
        Distance(0, 1),
        0.2,
        300,
        5,
        0.3,
        2,
        explore=method.endswith("EXPLORE"),
        compression=compression,
        adaptive=adaptive,
        minimum=0.025,
        kernels="native",
    )
    sigma = f"ADAPTIVE_SIGMA_STRIDE={adaptive}" if adaptive else "SIGMA=0.2"
    _replay(
        bias,
        f"opes: {method} BARRIER=0.3 COMPRESSION_THRESHOLD={compression} SIGMA_MIN=0.025 {sigma}",
    )


def test_grid_against_direct_plumed(tmp_path, monkeypatch):
    from turbomace.md import GridMetadynamics

    monkeypatch.chdir(tmp_path)
    bias = GridMetadynamics(
        Distance(0, 1),
        0.2,
        0.01,
        300,
        5,
        2,
        hills="native",
        axes=[np.linspace(1, 3, 1001)],
        capacity=16,
    )
    frames = np.zeros((33, 2, 3))
    frames[:, 1, 0] = 2 + 0.3 * np.sin(np.arange(len(frames)) * 0.43)
    trace, history, forces = _oracle(
        frames, "metad: METAD HEIGHT=0.01 SIGMA=0.2", ["cv", "metad.bias"]
    )
    actual, records, applied = _native(frames, bias)
    # The grid spacing is 1% of sigma. Hermite interpolation is fourth
    # order for values and third order for derivatives inside the cutoff.
    np.testing.assert_allclose(actual[:, :3], trace, rtol=0, atol=1e-10)
    np.testing.assert_allclose(records, history, rtol=0, atol=1e-10)
    np.testing.assert_allclose(applied, forces, rtol=0, atol=1e-8)
