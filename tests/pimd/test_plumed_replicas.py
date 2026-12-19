"""Shared OPES. The MPI test has an external timeout so a missing peer fails CI."""

from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from turbomace.pimd import PlumedBias, PlumedReplicas, ReplicaError
from turbomace.pimd.replicas import _SharedBias, _check_opes, _checkpoint_files


def test_no_implicit_mpi(tmp_path):
    dat = tmp_path / "input.dat"
    dat.write_text("o: OPES_METAD ARG=d PACE=2 BARRIER=0.3 WALKERS_MPI FILE=KERNELS\n")
    with pytest.raises(ValueError, match="PlumedReplicas.run"):
        PlumedBias(dat, policy="passthrough")._validate()


@pytest.mark.parametrize("text, match", [
    ("OPES_METAD ARG=d FILE=/tmp/a", "WALKERS_MPI"),
    ("METAD ARG=d WALKERS_MPI", "unsupported"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=/tmp/a RESTART=YES", "restart"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=KERNELS", "absolute"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=/tmp/a STATE_RFILE=/tmp/b", "restart"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=/tmp/a\n" * 2, "exactly one"),
])
def test_protocol_rejections(text, match):
    with pytest.raises(ValueError, match=match):
        _check_opes(text)


@pytest.mark.parametrize("change", [
    {"STATE_RFILE": "/tmp/different"}, {"SIGMA": ""}, {"PACE": "1"}, {"STATE_WSTRIDE": "3"},
    {"STATE_WSTRIDE": "8"}, {"FILE": "/tmp/state"},
])
def test_unsafe_state_schedule(change):
    keys = dict(FILE="/tmp/kernels", STATE_WFILE="/tmp/state", STATE_RFILE="/tmp/state",
                PACE="2", STATE_WSTRIDE="4", SIGMA="0.12")
    with pytest.raises(ValueError):
        _checkpoint_files({**keys, **change}, 8, 4)


def test_shared_opes(tmp_path):
    kernel = os.environ.get("TM_PLUMED_MPI_KERNEL")
    if not kernel:
        pytest.skip("set TM_PLUMED_MPI_KERNEL to a PLUMED kernel with MPI and OPES")
    # Import mpi4py only in the launched workers. Its presence in sys.modules
    # makes ASE initialise MPI in the parent during unrelated serial tests.
    if find_spec("mpi4py") is None:
        pytest.skip("needs mpi4py")
    launcher = os.environ.get("MPIEXEC", "mpiexec")
    if not shutil.which(launcher):
        pytest.skip("needs an MPI launcher (MPIEXEC)")
    env = dict(os.environ, PLUMED_KERNEL=kernel)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    # Two independent pairs in the same MPI job. mpi4py aborts the job on an
    # unhandled exception so an assertion failure cannot strand the other ranks.
    subprocess.run([launcher, "-n", "4", sys.executable, "-m", "mpi4py", __file__, str(tmp_path)],
                   env=env, check=True, timeout=90)


def _input(root, comm, shared=True):
    root.mkdir(exist_ok=True)
    dat = root / f"input{comm.rank}.dat"
    dat.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                   f"o: OPES_METAD ARG=d SIGMA=0.12 PACE=2 BARRIER=0.3 FILE={root}/KERNELS "
                   + ("WALKERS_MPI" if shared else "") + "\n"
                   f"PRINT ARG=d,o.bias STRIDE=1 FILE={root}/col FMT=%.17g\n")
    return dat


def _replay(root, comm, atoms, frames, shared):
    """Feed the measured centroids directly to the PLUMED binding, outside TurboMACE."""
    from mpi4py import MPI
    from plumed import Plumed

    from turbomace import units
    from turbomace.pimd.plumed import PLUMED_EV_KJMOL

    dat = _input(root, comm, shared)
    kernel = Plumed(kernel=os.environ["PLUMED_KERNEL"])
    cmd = kernel.cmd
    values, forces = [], []
    masses = atoms.get_masses()
    try:
        cmd("setMDEngine", "replay")
        if shared:
            cmd("GREX setMPIFIntercomm", np.array([comm.py2f()], dtype=np.intc))
            cmd("GREX setMPIFIntracomm", np.array([MPI.COMM_SELF.py2f()], dtype=np.intc))
            cmd("GREX init")
            cmd("setMPIFComm", np.array([MPI.COMM_SELF.py2f()], dtype=np.intc))
        cmd("setMDLengthUnits", 0.1)
        cmd("setMDEnergyUnits", PLUMED_EV_KJMOL)
        cmd("setMDTimeUnits", 0.001)
        cmd("setMDMassUnits", 1.0)
        cmd("setNatoms", len(atoms))
        cmd("setTimestep", 0.1)
        cmd("setKbT", float(300 * units.kB))
        cmd("setLogFile", str(root / f"log{comm.rank}"))
        cmd("setPlumedDat", str(dat))
        cmd("init")
        for step, xyz in enumerate(frames):
            force = np.zeros_like(xyz)
            virial, energy = np.zeros((3, 3)), np.zeros(1)
            cmd("setStep", step)
            cmd("setPositions", xyz)
            cmd("setMasses", masses)
            cmd("setForces", force)
            cmd("setVirial", virial)
            cmd("calc")
            cmd("getBias", energy)
            values.append(energy[0])
            forces.append(force)
    finally:
        kernel.finalize()
    return np.asarray(values), np.asarray(forces)


def _restart(group, path, atoms, beads, opts, full):
    from support.pimd_helpers import HarmonicTrap

    comm = group.comm
    dat = _input(path, comm)
    state = path / "STATE"
    dat.write_text(dat.read_text().replace(
        "WALKERS_MPI", f"WALKERS_MPI STATE_WFILE={state} STATE_RFILE={state} STATE_WSTRIDE=4"))
    directory = path / f"ck{comm.rank}"

    def run(stop, resume, folder=directory):
        bias = PlumedBias(dat, policy="passthrough", continuation=resume)
        return group.run(atoms, HarmonicTrap(.01), bias=bias, beads=beads, checkpoint_dir=folder,
                         checkpoint_interval=4, **{**opts, "steps": stop})

    with pytest.raises(ReplicaError, match="separate checkpoint"):
        run(4, False, path)
    run(4, False)
    with pytest.raises(ReplicaError, match="continuation=True"):
        run(8, True, path / "missing" if comm.rank else directory)
    split = run(8, True)
    np.testing.assert_allclose(split.log["bias"], full.log["bias"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(split.beads, full.beads, atol=1e-11, rtol=0)
    np.testing.assert_allclose(np.loadtxt(path / "KERNELS"), np.loadtxt(path.parent / "run/KERNELS"),
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.loadtxt(path / f"col.{comm.rank}")[:, 0], np.arange(9) * .1)
    comm.Barrier()
    if not comm.rank:
        with (path / "KERNELS").open("ab") as stream:
            stream.write(b"extra record\n")
    comm.Barrier()
    with pytest.raises(ReplicaError, match="does not match"):
        run(12, True)
    comm.Barrier()
    if not comm.rank:
        kernels = path / "KERNELS"
        kernels.write_bytes(kernels.read_bytes().removesuffix(b"extra record\n"))
        state.write_text("wrong history")
    comm.Barrier()
    with pytest.raises(ReplicaError, match="does not match"):
        run(12, True)


def _worker(root):
    from ase import Atoms
    from mpi4py import MPI

    from support.pimd_helpers import HarmonicTrap, NaNLater

    world = MPI.COMM_WORLD
    with pytest.raises(ValueError, match="at least two"):
        PlumedReplicas(MPI.COMM_SELF)
    colour = world.rank % 2
    comm = world.Split(colour, world.rank)
    root = root / f"group{colour}"
    root.mkdir(exist_ok=True)
    group = PlumedReplicas(comm)
    start = 1.0 + colour
    atoms = Atoms("HHe", positions=[[0, 0, 0], [start + 0.22 * comm.rank, 0, 0]])
    opts = dict(steps=8, timestep=0.1, temperature=300, log_interval=1, trajectory_interval=1, seed=123)
    for beads in (1, 8):
        path = root / f"p{beads}"
        path.mkdir(exist_ok=True)
        dat = _input(path / "run", comm)
        bias = PlumedBias(dat, policy="passthrough")
        measured = []
        evaluate = _SharedBias.evaluate

        def record(self, *args, **kwargs):
            result = evaluate(self, *args, **kwargs)
            measured.append(result[1].cpu().numpy().copy())
            return result

        with patch.object(_SharedBias, "evaluate", record):
            result = group.run(atoms, HarmonicTrap(.01), bias=bias, beads=beads, **opts)
        ref, forces = _replay(path / "ref", comm, atoms, result.trajectory, True)
        control, _ = _replay(path / f"single{comm.rank}", comm, atoms, result.trajectory, False)
        comm.Barrier()
        np.testing.assert_allclose(result.log["bias"], ref, atol=1.e-11, rtol=0)
        np.testing.assert_allclose(measured, forces, atol=1.e-10, rtol=0)
        assert np.max(abs(ref - control)) > 1.e-6
        kernels = np.loadtxt(path / "run/KERNELS")
        assert len(kernels) == 8  # two deposits at each of steps 2, 4, 6, 8
        np.testing.assert_allclose(kernels[:, 0], np.repeat([0.2, 0.4, 0.6, 0.8], 2))
        np.testing.assert_allclose(kernels[:, 1], np.tile([start, start + 0.22], 4), atol=0.05)
        col = np.loadtxt(path / f"run/col.{comm.rank}")
        np.testing.assert_allclose(col[:, 2], ref, atol=1.e-11, rtol=0)
        np.testing.assert_allclose(kernels, np.loadtxt(path / "ref/KERNELS"), atol=1.e-10, rtol=0)
        _restart(group, path / "split", atoms, beads, opts, result)

    with pytest.raises(ReplicaError, match="checkpoint"):
        group.run(atoms, HarmonicTrap(.01), beads=1, bias=bias, checkpoint_dir=root if comm.rank else None, **opts)
    with pytest.raises(ReplicaError, match="inputs and ensemble"):
        group.run(atoms, HarmonicTrap(.01), beads=1 + comm.rank, bias=bias, **opts)
    model = HarmonicTrap(.01)
    model.r_max += comm.rank
    with pytest.raises(ReplicaError, match="model and inputs"):
        group.run(atoms, model, beads=1, bias=bias, **opts)
    assert model.calls == 0
    dat = _input(root / "mismatch", comm)
    if comm.rank:
        dat.write_text(dat.read_text().replace("PACE=2", "PACE=3"))
    with pytest.raises(ReplicaError, match="inputs and ensemble"):
        group.run(atoms, HarmonicTrap(.01), beads=1, bias=PlumedBias(dat, policy="passthrough"), **opts)
    assert not (dat.parent / "KERNELS").exists()
    # A failure on one rank just before communicator setup must reach its
    # peers once, even through the PLUMED context's exception handling.
    connect = PlumedReplicas._connect

    def fail_one(self, kernel):
        if self.rank:
            raise RuntimeError("kernel unavailable")
        connect(self, kernel)

    with patch.object(PlumedReplicas, "_connect", fail_one), pytest.raises(ReplicaError, match="kernel unavailable"):
        group.run(atoms, HarmonicTrap(.01), beads=1, bias=bias, **opts)
    with pytest.raises(ReplicaError, match="cannot drop"):
        group.run(atoms, NaNLater(2 if comm.rank else 100), beads=1,
                  bias=PlumedBias(_input(root / "fail", comm), policy="passthrough"), **opts)
    comm.Free()


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
