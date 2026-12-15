"""Optional two-rank qualification. See the PLUMED section of the PIMD guide."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from support.pimd_helpers import HarmonicTrap, NaNLater
from turbomace.pimd import PlumedBias, PlumedReplicas, ReplicaError, pimd, read_colvar


def test_plumed_communicators(tmp_path):
    kernel = os.environ.get("TM_PLUMED_MPI_KERNEL")
    if not kernel:
        pytest.skip("set TM_PLUMED_MPI_KERNEL to the MPI + OPES kernel")
    pytest.importorskip("mpi4py")
    launcher = os.environ.get("MPIEXEC", "mpiexec")
    if not shutil.which(launcher):
        pytest.skip("needs mpiexec")
    env = dict(os.environ, PLUMED_KERNEL=kernel)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    subprocess.run([launcher, "-n", "2", sys.executable, __file__, str(tmp_path)], env=env, check=True, timeout=90)


def _job(root, comm, name, backend, stop, resume=None, fail=False):
    rank = comm.rank
    root.mkdir(exist_ok=True)
    group = PlumedReplicas(comm, exchange_interval=2 if name == "grex" else None)
    dat = root / f"input{rank}.dat"
    actions = {
        "grex": f"RESTRAINT ARG=d AT={1+rank} KAPPA=3",
        "metad": f"m: METAD ARG=d SIGMA=.1 HEIGHT=.01 PACE=2 BIASFACTOR=8 WALKERS_MPI FILE={root}/hills",
        "opes": f"m: OPES_METAD ARG=d SIGMA=.1 PACE=2 BARRIER=.3 WALKERS_MPI FILE={root}/kernels "
                f"STATE_WFILE={root}/state STATE_RFILE={root}/state STATE_WSTRIDE=2",
    }
    dat.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n" + actions[name]
                   + f"\nPRINT ARG=d FILE={root}/col FMT=%20.15f\n")
    atoms = Atoms("H2", positions=[[0, 0, 0], [2.-rank, 0, 0]])
    bias = PlumedBias(dat, backend=backend, mode="passthrough", restart_step=resume)
    files = [] if name == "grex" else [root / ("state" if name == "opes" else "hills")]
    model = NaNLater(2) if fail else HarmonicTrap(.001)
    if fail:
        atoms.numbers[1] = 2
        model.after = 2 if rank else 100
    result = group.run(atoms, model, beads=1, timestep=.01, steps=stop, log_interval=1, bias=bias,
                       state_files=files, checkpoint_dir=root / f"ck{rank}")
    comm.Barrier()
    return result, group.decisions


def _single_opes(root, rank):
    directory = root / str(rank)
    directory.mkdir()
    atoms = Atoms("H2", positions=[[0, 0, 0], [1., 0, 0]])

    def run(name, steps, restart_step=None):
        p = directory / name
        p.mkdir(exist_ok=True)
        dat = p / "input.dat"
        dat.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                       f"m: OPES_METAD ARG=d SIGMA=.1 PACE=2 BARRIER=.3 FILE={p}/kernels "
                       f"STATE_WFILE={p}/state STATE_RFILE={p}/state STATE_WSTRIDE=2\n")
        return pimd(atoms, HarmonicTrap(.001), beads=1, steps=steps, timestep=.01, log_interval=1,
                    checkpoint_dir=p / "ck", bias=PlumedBias(dat, mode="passthrough", restart_step=restart_step))

    whole = run("whole", 8)
    run("split", 4)
    resumed = run("split", 8, 4)
    np.testing.assert_allclose(resumed.log["bias"], whole.log["bias"], rtol=0, atol=1e-12)


def _worker(root):
    from mpi4py import MPI
    from importlib.util import find_spec

    comm = MPI.COMM_WORLD
    rank = comm.rank
    compiled = "native" if find_spec("turbomace._plumed_native") else "python"
    if os.environ.get("TM_PLUMED_SERIAL_KERNEL"):
        kernel = os.environ["PLUMED_KERNEL"]
        os.environ["PLUMED_KERNEL"] = os.environ["TM_PLUMED_SERIAL_KERNEL"]
        try:
            with pytest.raises(ReplicaError, match="MPI"):
                _job(root / "serial", comm, "grex", compiled, 4)
        finally:
            os.environ["PLUMED_KERNEL"] = kernel
    _single_opes(root, rank)
    # Only rank 1 starts inside the basin. Its stop request must also stop rank 0.
    path = root / f"stop{rank}.dat"
    path.write_text("UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n"
                    f"m: METAD ARG=d SIGMA=.1 HEIGHT=.01 PACE=2 BIASFACTOR=8 WALKERS_MPI FILE={root}/stop.hills\n"
                    f"COMMITTOR ARG=d BASIN_LL1=.9 BASIN_UL1=1.1 FILE={root}/basin\n")
    stopped = PlumedReplicas(comm).run(
        Atoms("H2", positions=[[0, 0, 0], [2.-rank, 0, 0]]), HarmonicTrap(.001), beads=1, steps=8,
        bias=PlumedBias(path, backend=compiled, mode="passthrough"))
    assert comm.allgather(stopped.steps) == [0, 0]
    for name in ("grex", "metad", "opes"):
        full, decisions = _job(root / (name + "_whole"), comm, name, "python", 8)
        path = root / name
        _, first = _job(path, comm, name, compiled, 4)
        resumed, last = _job(path, comm, name, compiled, 8, 4)
        np.testing.assert_allclose(resumed.log["bias"], full.log["bias"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(resumed.beads, full.beads, rtol=0, atol=1e-12)
        rows = read_colvar(path / f"col.{rank}")
        np.testing.assert_allclose(rows["time"], .01 * np.arange(9), atol=1e-12)
        if name == "grex":
            assert decisions == first + last
            assert [take for _, _, take in decisions] == [True, False, False, False]
            # Independently check each bias difference using the selected states.
            other = read_colvar(path / f"col.{1-rank}")
            for step, delta, take in decisions:
                q0, q1 = (rows["d"][step], other["d"][step]) if not rank else (other["d"][step], rows["d"][step])
                assert delta == pytest.approx((-1 if take else 1) * 3*(q1-q0), abs=1e-11)
        elif name == "metad":
            assert len(read_colvar(path / "hills")) == 8
    # An error on a single rank must reach the other rank before its next collective.
    if rank:
        (root / "grex" / "ck1" / "latest").unlink()
    comm.Barrier()
    with pytest.raises(ReplicaError, match="restart_step"):
        _job(root / "grex", comm, "grex", compiled, 10, 8)
    with pytest.raises(ReplicaError, match="cannot drop"):
        _job(root / "failed", comm, "metad", compiled, 8, fail=True)
    with pytest.raises(ReplicaError, match="skips deposition"):
        _job(root / "metad", comm, "metad", compiled, 10, 7)
    if not rank:
        (root / "opes" / "state").write_text("wrong checkpoint")
    comm.Barrier()
    with pytest.raises(ReplicaError, match="does not match"):
        _job(root / "opes", comm, "opes", compiled, 10, 8)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
