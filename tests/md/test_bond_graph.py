"""Replay of MD steps with constraints: the CUDA step bodies with CPU tensors as well as on hardware."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from support.devices import requires_cuda
from support.hip_drivers import CHECKPOINT, structures
from support.md_helpers import argon
from support.relax_helpers import LJModel
from torch.utils._python_dispatch import TorchDispatchMode

from turbomace import _graphed, load
from turbomace.constraints import (ExternalForce, FixAtoms, FixBondLengths, FixCartesian, FixCom, FixedPlane,
                                   FixInternals, FixSymmetry, Hookean)
from turbomace.md import (MD, MTK, NPT, NVE, NVT, BerendsenBarostat, Bussi, CRescale, IsotropicMTK, Langevin,
                          LangevinPiston, MaskedMTK, Melchionna, MelchionnaThermostat, MonteCarloBarostat,
                          NoseHooverChain, driver)
from turbomace.md._stepgraph import StepGraph


class DeviceOnly(TorchDispatchMode):
    """Reject synchronization through bool, float or item inside either half."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func is not torch.ops.aten._local_scalar_dense.default, "host scalar read during replay"
        return func(*args, **(kwargs or {}))


@pytest.fixture
def host(monkeypatch):
    model = load(CHECKPOINT, radial="exact")
    original = model.compute_torch

    def evaluate(*args, **kwargs):
        outputs = kwargs.pop("out", None)
        values = original(*args, **kwargs)
        if outputs is not None:
            for name, dst in zip(("energy", "forces", "dE_dstrain"), outputs, strict=True):
                if dst is not None:
                    dst.copy_(values[name])
                    values[name] = dst
        return values

    # Run the same graph bodies in order, including warmup, but no CUDA API.
    monkeypatch.setattr(model, "compute_torch", evaluate)
    replays, enabled = driver._replays_constraints, driver._step_graph_on
    monkeypatch.setattr(driver, "_replays_constraints", lambda kind, *args: replays("cuda", *args))
    monkeypatch.setenv("TM_MD_OVERLAP", "0")
    monkeypatch.setattr(driver, "_step_graph_on", lambda kind: enabled("cuda"))
    monkeypatch.setattr(_graphed, "run_pool", lambda owner, dev: SimpleNamespace(side=torch.cuda.Stream(dev)))
    monkeypatch.setattr(torch.cuda, "Stream", lambda dev: SimpleNamespace(wait_stream=lambda other: None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: torch.cuda.Stream(dev))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)

    def capture(graph, fn, noise=True):
        def replay():
            with DeviceOnly():
                fn()

        return SimpleNamespace(replay=replay)

    monkeypatch.setattr(StepGraph, "_capture", capture)
    return model


BONDS = [[FixBondLengths(pairs)] for pairs in ([(0, 1), (1, 2), (0, 2)], [(0, 1)], [(0, 1), (1, 2)])]
CONSTRAINTS = {
    "bonds": BONDS,
    "atoms": [[FixAtoms([0])], [FixAtoms([1])], [FixAtoms([0, 2])]],
    "some atoms": [[FixAtoms([0])], None, None],
    "both": [[FixBondLengths([(0, 1), (1, 2)]), FixAtoms([0])], None, [FixAtoms([2])]],
    "components": [[FixCartesian([0], (True, False, True))], None, [FixCartesian([1])]],
    "planes": [[FixedPlane([1], (0, 1, 1))], [FixedPlane([0], (1, 0, 0))], None],
    "apart": [[FixAtoms([0]), FixedPlane([1], (0, 1, 1))], [FixBondLengths([(0, 1)])], [FixCartesian([2])]],
    "coordinates": [[FixInternals(bonds=[(None, (0, 1))], angles_deg=[(None, (0, 1, 2))])], None,
                    [FixInternals(bondcombos=[(None, ((0, 1, 1.), (1, 2, -1.)))])]],
    "coordinates and atoms": [[FixInternals(angles_deg=[(None, (0, 1, 2))]), FixAtoms([0])], None, None],
    "centre": [[FixCom()], None, [FixCom()]],
    "springs": [[Hookean(0, 1, 5., .5)], [ExternalForce(0, 1, .3)], [Hookean(1, 2, 4.), FixAtoms([0])]],
    "symmetry": [[FixSymmetry()], [FixSymmetry(adjust_cell=False)], None],
}


def crystals():
    from ase.spacegroup import crystal

    out = [crystal(["C", "O"], [(0, 0, 0), (u, u, 0)], spacegroup=136, cellpar=[4.6, 4.6, 3.1, 90, 90, 90])
           for u in (.3, .29)]
    for atoms in out:
        atoms.set_velocities(np.arange(len(atoms) * 3).reshape(-1, 3) * .002)
    return out


def run(model, monkeypatch, graph, ensemble, noise="hash", *, constraints="bonds", single=True, skin=.3, steps=24):
    monkeypatch.setenv("TM_MD_GRAPH", "1" if graph else "0")
    monkeypatch.setenv("TM_MD_GRAPH_SINGLE", "1" if single else "0")
    monkeypatch.setenv("TM_MD_SYNC", "4")
    inputs = structures() if constraints != "symmetry" else crystals()
    inputs.append(inputs[0].copy())
    md = MD(model, ensemble=ensemble, constraints=CONSTRAINTS[constraints], timestep=.25, log_interval=3,
            log_stress=True, seed=1085, noise=noise, skin=skin, trajectory_interval=2)
    return md.run(inputs, steps=steps, temperature=300., return_stats=True)


def compare(expected, actual):
    for a, b in zip(expected, actual, strict=True):
        assert not a.failed and not b.failed and b.steps == a.steps == 24
        np.testing.assert_array_equal(a.trajectory_steps, b.trajectory_steps)
        np.testing.assert_array_equal(a.trajectory, b.trajectory)
        np.testing.assert_array_equal(a.atoms.positions, b.atoms.positions)
        np.testing.assert_array_equal(a.atoms.get_velocities(), b.atoms.get_velocities())
        np.testing.assert_array_equal(a.atoms.get_forces(), b.atoms.get_forces())
        for key in a.log.dtype.names:
            np.testing.assert_array_equal(a.log[key], b.log[key], err_msg=key)


def verify(model, monkeypatch, ensemble, noise, constraints):
    eager, base = run(model, monkeypatch, False, ensemble, noise, constraints=constraints)
    replay, stats = run(model, monkeypatch, True, ensemble, noise, constraints=constraints)
    compare(eager, replay)
    assert base.graph_steps == stats.graph_fallbacks == 0
    assert stats.graph_captures == 1 and stats.steps == 24
    moves = getattr(getattr(ensemble, "barostat", None), "interval", 24)  # steps that move the volume stay eager
    assert stats.graph_chunks > 0 and stats.graph_post_steps >= 24 - max(24 // moves, 1)
    for frames, cons in zip(replay, CONSTRAINTS[constraints] if not isinstance(ensemble, NPT) else ()):
        for c in cons or ():
            if isinstance(c, FixAtoms):
                x = np.asarray(frames.trajectory)[:, list(c.indices)]
                np.testing.assert_array_equal(x, x[:1].repeat(len(x), 0))
    return stats


CASES = [(NVE(), "hash"), (NVT(Langevin()), "torch"), (NVT(Langevin()), "hash"),
         (NVT(Bussi()), "torch"), (NVT(NoseHooverChain()), "hash")]


@pytest.mark.parametrize("ensemble,noise", CASES)
def test_replayed_bonds(host, monkeypatch, ensemble, noise):
    verify(host, monkeypatch, ensemble, noise, "bonds")


@pytest.mark.parametrize("constraints", list(CONSTRAINTS)[1:])
def test_replayed_constraints(host, monkeypatch, constraints):
    verify(host, monkeypatch, NVT(Langevin()), "torch", constraints)


CELLS = {  # barostats that act after the step, in the middle of it, and on a few steps only
    "rescale": lambda: NPT(Langevin(), CRescale(tau=20.)),
    "piston": lambda: NPT(Langevin(), LangevinPiston(tau=20.)),
    "monte-carlo": lambda: NPT(Langevin(), MonteCarloBarostat(interval=7, max_dv=.001)),
}


@pytest.mark.parametrize("constraints", list(CONSTRAINTS))
@pytest.mark.parametrize("barostat", list(CELLS))
def test_replayed_cells(host, monkeypatch, barostat, constraints):
    if barostat == "monte-carlo" and constraints in ("both", "coordinates and atoms", "symmetry"):
        pytest.skip("a volume move takes neither bonds with fixed atoms nor FixSymmetry")
    verify(host, monkeypatch, CELLS[barostat](), "torch", constraints)


@pytest.mark.parametrize("ensemble", [
    NPT(Langevin(), CRescale(tau=20.)), NPT(Langevin(), BerendsenBarostat(tau=20.)),
    NPT(Langevin(), LangevinPiston(tau=20.)), NPT(Langevin(), MonteCarloBarostat(interval=3, max_dv=.001)),
    NPT(NoseHooverChain(), IsotropicMTK()), NPT(NoseHooverChain(), MTK()), NPT(NoseHooverChain(), MaskedMTK()),
    NPT(MelchionnaThermostat(), Melchionna())], ids=lambda e: type(e.barostat).__name__)
def test_barostats_tell_when_they_move_the_cell(ensemble, monkeypatch):
    """The constraints follow the cell only at the stages that ``moves_cell`` names."""
    kind, moved = type(ensemble.barostat), []
    apply = kind.apply

    def spy(self, st, stage):
        told, cell = self.moves_cell(st, stage), st.cell.clone()
        apply(self, st, stage)
        moved.append(not torch.equal(cell, st.cell))
        assert told or not moved[-1], stage

    monkeypatch.setattr(kind, "apply", spy)
    MD(LJModel(), ensemble=ensemble, timestep=4.).run([argon()], temperature=60, steps=9)
    assert any(moved)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("constraints", CONSTRAINTS)
@pytest.mark.parametrize("barostat", list(CELLS))
def test_captured_cells(monkeypatch, barostat, constraints):
    if barostat == "monte-carlo" and constraints in ("both", "coordinates and atoms", "symmetry"):
        pytest.skip("a volume move takes neither bonds with fixed atoms nor FixSymmetry")
    verify(load(CHECKPOINT, device="cuda", radial="exact"), monkeypatch, CELLS[barostat](), "torch", constraints)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("constraints", CONSTRAINTS)
@pytest.mark.parametrize("ensemble,noise", CASES)
def test_captured_steps(monkeypatch, ensemble, noise, constraints):
    stats = verify(load(CHECKPOINT, device="cuda", radial="exact"), monkeypatch, ensemble, noise, constraints)
    # atoms at rest need no other kernels than a free run: no force, no noise
    fused = constraints == "atoms" and noise == "torch" and isinstance(getattr(ensemble, "thermostat", None), Langevin)
    if fused:
        assert stats.fused_pre_steps == stats.graph_steps and stats.fused_post_steps == stats.graph_post_steps


@pytest.mark.parametrize("args", [{"skin": 0.0}, {"constraints": "tensor operations"}])
def test_other_batches_keep_eager_steps(host, monkeypatch, args):
    if args.get("constraints"):  # these check their residuals on the host
        monkeypatch.setenv("TM_BONDS_FUSED", "0")
        args = {}
    expected, _ = run(host, monkeypatch, False, NVE(), **args)
    actual, stats = run(host, monkeypatch, True, NVE(), **args)
    assert stats.graph_steps == stats.graph_fallbacks == stats.graph_captures == 0
    compare(expected, actual)
