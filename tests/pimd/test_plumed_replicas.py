"""PlumedReplicas over MPI. The MPI test has an external timeout so a missing peer fails CI."""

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
from turbomace.pimd.replicas import _SharedBias, _WindowBias, _checkpoint_files, _shared_history


def test_no_implicit_mpi(tmp_path):
    dat = tmp_path / "input.dat"
    dat.write_text("o: OPES_METAD ARG=d PACE=2 BARRIER=0.3 WALKERS_MPI FILE=KERNELS\n")
    with pytest.raises(ValueError, match="PlumedReplicas.run"):
        PlumedBias(dat, policy="passthrough")._validate()


@pytest.mark.parametrize("text, match", [
    ("OPES_METAD ARG=d FILE=/tmp/a", "WALKERS_MPI"),
    ("METAD ARG=d WALKERS_MPI", "absolute FILE"),
    ("METAD ARG=d FILE=/tmp/a", "WALKERS_MPI"),
    ("PBMETAD ARG=d WALKERS_MPI FILE=/tmp/a", "OPES_METAD or METAD"),
    ("COMMITTOR ARG=d BASIN_LL1=0 BASIN_UL1=1", "unsupported"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=/tmp/a RESTART=YES", "restart"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=KERNELS", "absolute"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=/tmp/a STATE_RFILE=/tmp/b", "restart"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=/tmp/a\n" * 2, "exactly one"),
    ("OPES_METAD ARG=d WALKERS_MPI FILE=/tmp/a\nMETAD ARG=d WALKERS_MPI FILE=/tmp/b", "exactly one"),
])
def test_protocol_rejections(text, match):
    with pytest.raises(ValueError, match=match):
        _shared_history(text)


@pytest.mark.parametrize("change", [
    {"STATE_RFILE": "/tmp/different"}, {"SIGMA": ""}, {"PACE": "1"}, {"STATE_WSTRIDE": "3"},
    {"STATE_WSTRIDE": "8"}, {"FILE": "/tmp/state"},
])
def test_unsafe_state_schedule(change):
    keys = dict(FILE="/tmp/kernels", STATE_WFILE="/tmp/state", STATE_RFILE="/tmp/state",
                PACE="2", STATE_WSTRIDE="4", SIGMA="0.12")
    with pytest.raises(ValueError):
        _checkpoint_files("OPES_METAD", {**keys, **change}, 8, 4)


def test_mpi_ranks(tmp_path):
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


ACTIONS = {
    "opes": "OPES_METAD ARG=d SIGMA=0.12 PACE=2 BARRIER=0.3",
    "metad": "METAD ARG=d SIGMA=0.12 HEIGHT=0.05 PACE=2 BIASFACTOR=8 GRID_MIN=0 GRID_MAX=5 GRID_BIN=400 CALC_RCT",
}


def _input(root, comm, action="opes", shared=True):
    root.mkdir(exist_ok=True)
    dat = root / f"input{comm.rank}.dat"
    printed = "d,o.bias" if action == "opes" else "d,o.bias,o.rct"
    dat.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                   f"o: {ACTIONS[action]} FILE={root}/HISTORY " + ("WALKERS_MPI" if shared else "") + "\n"
                   f"PRINT ARG={printed} STRIDE=1 FILE={root}/col FMT=%.17g\n")
    return dat


def _kernel(dat, log, comm, atoms, shared=True):
    """A PLUMED context through the binding alone, with the ranks of ``comm`` as its replicas."""
    from mpi4py import MPI
    from plumed import Plumed

    from turbomace import units
    from turbomace.pimd.plumed import PLUMED_EV_KJMOL

    kernel = Plumed(kernel=os.environ["PLUMED_KERNEL"])
    cmd = kernel.cmd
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
    cmd("setLogFile", str(log))
    cmd("setPlumedDat", str(dat))
    cmd("init")
    return kernel


def _calc(kernel, step, xyz, masses):
    force, virial, energy = np.zeros_like(xyz), np.zeros((3, 3)), np.zeros(1)
    kernel.cmd("setStep", step)
    kernel.cmd("setPositions", xyz)
    kernel.cmd("setMasses", masses)
    kernel.cmd("setForces", force)
    kernel.cmd("setVirial", virial)
    kernel.cmd("calc")
    kernel.cmd("getBias", energy)
    return energy[0], force


def _replay(root, comm, atoms, frames, action, shared):
    """Feed the measured centroids directly to the PLUMED binding, outside TurboMACE."""
    kernel = _kernel(_input(root, comm, action, shared), root / f"log{comm.rank}", comm, atoms, shared)
    try:
        values, forces = zip(*[_calc(kernel, step, xyz, atoms.get_masses()) for step, xyz in enumerate(frames)])
    finally:
        kernel.finalize()
    return np.asarray(values), np.asarray(forces)


def _restart(group, path, atoms, action, beads, opts, full):
    from support.pimd_helpers import HarmonicTrap

    comm = group.comm
    dat = _input(path, comm, action)
    state = path / ("STATE" if action == "opes" else "HISTORY")
    if action == "opes":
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
    history = path / "HISTORY"
    np.testing.assert_allclose(np.loadtxt(history), np.loadtxt(path.parent / "run/HISTORY"), atol=1e-10, rtol=0)
    # Both runs print the same values: the reweighting factor of METAD too.
    np.testing.assert_allclose(np.loadtxt(path / f"col.{comm.rank}"),
                               np.loadtxt(path.parent / f"run/col.{comm.rank}"), atol=1e-10, rtol=0)
    comm.Barrier()
    size = history.stat().st_size
    comm.Barrier()
    if not comm.rank:
        with history.open("ab") as stream:
            stream.write(b"extra record\n")
    comm.Barrier()
    with pytest.raises(ReplicaError, match=f"back to its first {size} bytes"):
        run(12, True)
    comm.Barrier()
    if not comm.rank:
        history.write_bytes(history.read_bytes().removesuffix(b"extra record\n"))
        state.write_text("wrong history")
    comm.Barrier()
    with pytest.raises(ReplicaError, match="does not match"):
        run(12, True)


def _exchange(comm, root):
    """Four windows on four ranks against one process, with the bias differences of PLUMED's own GREX."""
    from ase import Atoms

    from support.pimd_helpers import HarmonicTrap
    from turbomace.pimd import DistanceRestraint, ReplicaExchange, pimd

    centres, kappa, rank = [1.0, 1.1, 1.2, 1.3], 3.0, comm.rank
    walkers = [Atoms("HHe", positions=[[0, 0, 0], [c, .1, 0]]) for c in centres]
    dat = root / f"window{rank}.dat"
    dat.write_text(f"UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                   f"r: RESTRAINT ARG=d AT={centres[rank]} KAPPA={kappa}\nPRINT ARG=d,r.bias FILE={root}/col{rank}\n")
    opts = dict(beads=4, steps=60, timestep=.5, temperature=300, seed=9, log_interval=1, trajectory_interval=1)
    group, before, changes = PlumedReplicas(comm), [], []
    exchange, gather = _WindowBias.exchange, PlumedReplicas._gather

    def record_exchange(self, run, step):
        before.append((step, run.state.centroid().numpy().copy()))
        exchange(self, run, step)

    def record_gather(self, stage, value=None, error=None):
        values = gather(self, stage, value, error)
        if stage == "bias differences":
            changes.append(values)
        return values

    with patch.object(_WindowBias, "exchange", record_exchange), patch.object(PlumedReplicas, "_gather", record_gather):
        result = group.run(walkers[rank], HarmonicTrap(.01), bias=PlumedBias(dat), exchange=ReplicaExchange(5), **opts)
    one = pimd(walkers, HarmonicTrap(.01), bias=DistanceRestraint(0, 1, centres, kappa), exchange=ReplicaExchange(5),
               **opts)[rank]
    assert result.exchanges == one.exchanges
    np.testing.assert_allclose(result.beads, one.beads, rtol=0, atol=1e-12)
    for field in one.log.dtype.names:
        np.testing.assert_allclose(result.log[field], one.log[field], rtol=0, atol=1e-10, err_msg=field)
    attempted, accepted = comm.allreduce(np.array(result.exchanges))
    assert 0 < accepted < attempted

    # Restart immediately before and on an exchange attempt. Check both the
    # rank-local statistics and the trajectory, including the force after a swap.
    for split in (24, 25):
        folder = root / f"split{split}.{rank}"
        folder.mkdir()
        window = folder / "window.dat"
        window.write_text(dat.read_text().replace(str(root / f"col{rank}"), str(folder / "COLVAR")))

        def run(steps, directory):
            return group.run(walkers[rank], HarmonicTrap(.01), bias=PlumedBias(window),
                             exchange=ReplicaExchange(5), checkpoint_dir=directory,
                             checkpoint_interval=split, **{**opts, "steps": steps})

        directory = folder / "checkpoints"
        run(split, directory)
        if split == 24:  # one missing rank must fail the whole group before propagation
            with pytest.raises(ReplicaError, match="different steps"):
                run(opts["steps"], directory if rank else folder / "missing")
        resumed = run(opts["steps"], directory)
        assert resumed.exchanges == result.exchanges
        np.testing.assert_allclose(resumed.beads, result.beads, rtol=0, atol=1e-12)
        np.testing.assert_allclose(resumed.bead_momenta, result.bead_momenta, rtol=0, atol=1e-12)
        np.testing.assert_allclose(resumed.trajectory, result.trajectory, rtol=0, atol=1e-12)
        for field in result.log.dtype.names:
            np.testing.assert_allclose(resumed.log[field], result.log[field], rtol=0, atol=1e-10, err_msg=field)

    kernel = _kernel(dat, root / f"grex{rank}.log", comm, walkers[rank])
    try:
        for (step, xyz), measured in zip(before, changes):
            _calc(kernel, step, xyz, walkers[rank].get_masses())
            kernel.cmd("GREX savePositions")
            lower = rank - (rank - (step // 5 - 1) % 2) % 2
            if not 0 <= lower < comm.size - 1:
                assert measured[rank] == 0
                continue
            partner = 2 * lower + 1 - rank
            local, foreign = np.zeros(1), np.zeros(1)
            kernel.cmd("GREX setPartner", np.array([partner], dtype=np.intc))
            kernel.cmd("GREX calculate")
            kernel.cmd("GREX getLocalDeltaBias", local)
            kernel.cmd("GREX getForeignDeltaBias", foreign)
            np.testing.assert_allclose([local[0], foreign[0]], [measured[rank], measured[partner]], rtol=0, atol=1e-12)
    finally:
        kernel.finalize()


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
    for action, beads in (("opes", 1), ("opes", 8), ("metad", 1), ("metad", 8)):
        path = root / f"{action}{beads}"
        path.mkdir(exist_ok=True)
        dat = _input(path / "run", comm, action)
        bias = PlumedBias(dat, policy="passthrough")
        measured = []
        evaluate = _SharedBias.evaluate

        def record(self, *args, **kwargs):
            result = evaluate(self, *args, **kwargs)
            measured.append(result[1].cpu().numpy().copy())
            return result

        with patch.object(_SharedBias, "evaluate", record):
            result = group.run(atoms, HarmonicTrap(.01), bias=bias, beads=beads, **opts)
        ref, forces = _replay(path / "ref", comm, atoms, result.trajectory, action, True)
        control, _ = _replay(path / f"single{comm.rank}", comm, atoms, result.trajectory, action, False)
        comm.Barrier()
        np.testing.assert_allclose(result.log["bias"], ref, atol=1.e-11, rtol=0)
        np.testing.assert_allclose(measured, forces, atol=1.e-10, rtol=0)
        assert np.max(abs(ref - control)) > 1.e-6
        history = np.loadtxt(path / "run/HISTORY")
        assert len(history) == 8  # two deposits at each of steps 2, 4, 6, 8
        np.testing.assert_allclose(history[:, 0], np.repeat([0.2, 0.4, 0.6, 0.8], 2))
        np.testing.assert_allclose(history[:, 1], np.tile([start, start + 0.22], 4), atol=0.05)
        col = np.loadtxt(path / f"run/col.{comm.rank}")
        np.testing.assert_allclose(col[:, 2], ref, atol=1.e-11, rtol=0)
        np.testing.assert_allclose(history, np.loadtxt(path / "ref/HISTORY"), atol=1.e-10, rtol=0)
        _restart(group, path / "split", atoms, action, beads, opts, result)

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
    assert not (dat.parent / "HISTORY").exists()
    # A failure on one rank just before communicator setup must reach its
    # peers once, even through the PLUMED context's exception handling.
    connect = PlumedReplicas._connect

    def missing_capability(command, message):
        def fail_one(self, kernel):
            class Kernel:
                def cmd(self, name, arg=None):
                    if name == command:
                        if name.startswith("checkAction"):
                            arg.fill(0)
                            return
                        raise RuntimeError("built without MPI" if name == "setMPIFComm" else "GREX binding failed")
                    return kernel.cmd(name) if arg is None else kernel.cmd(name, arg)

            connect(self, Kernel() if self.rank else kernel)

        dat = _input(root / command.split()[0], comm, "opes")
        with patch.object(PlumedReplicas, "_connect", fail_one), pytest.raises(ReplicaError, match=message):
            group.run(atoms, HarmonicTrap(.01), beads=1, bias=PlumedBias(dat, policy="passthrough"), **opts)

    missing_capability("checkAction OPES_METAD", "PLUMED_OPES=1")
    missing_capability("setMPIFComm", "MPI-enabled PLUMED kernel")
    missing_capability("GREX setMPIFIntracomm", "GREX binding failed")
    with pytest.raises(ReplicaError, match="cannot drop"):
        group.run(atoms, NaNLater(2 if comm.rank else 100), beads=1,
                  bias=PlumedBias(_input(root / "fail", comm), policy="passthrough"), **opts)
    comm.Free()
    _exchange(world, root.parent)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
