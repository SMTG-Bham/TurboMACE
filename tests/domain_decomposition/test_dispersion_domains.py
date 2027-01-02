"""Dispersion corrections over several ranks (``turbomace/domain_decomposition/dispersion.py``) against one process.

Two gloo processes, on the CPU or on the GPUs there are. On CUDA they share the pairs and the triangles; on the CPU
each evaluates the whole structure and keeps its own atoms. The structure is then moved along the cell, so that
atoms change their ranks, and the last run is MD from ``turbomace.md`` on a charged structure with D4, whose charge comes
from ``atoms.info``."""

import os

import numpy as np
import pytest
from support.devices import skip_unless_cuda

SKIN, STEPS = 0.4, 6
CUTOFF = {"cn": 10, "disp2": 16, "disp3": 7}
FORMS = {
    "d3": dict(model="d3", method="pbe", cutoff=CUTOFF),
    "d3 atm": dict(model="d3", method="pbe", atm=True, cutoff=CUTOFF),
    "d3 zero": dict(model="d3", method="pbe", damping="zero", cutoff=CUTOFF),
    "d2": dict(model="d2", method="pbe", cutoff=CUTOFF),
    "d4": dict(model="d4", method="pbe", charge=2.0, cutoff=CUTOFF),
}
MD_KW = dict(timestep=2.0, skin=SKIN, log_interval=STEPS, fix_com=False)


def _structure():
    """576 atoms: CUDA evaluates D2 to D4 without a list of all pairs from 512 atoms."""
    from ase import units
    from support.helpers import sample_structures

    a = sample_structures()[0] * (6, 3, 2)
    a.rattle(0.05, seed=3)
    # No two atoms come closer than 0.9 Å in the MD. D4's charges diverge where two atoms of H are 0.41 Å apart.
    a.set_velocities(np.random.default_rng(3).normal(size=(len(a), 3)) * np.sqrt(units.kB * 600 / a.get_masses())[:, None])
    a.info["total_charge"] = 1.0
    return a


def _worker(rank, size, port, model_path, kind, precision, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="2")
    import torch
    import torch.distributed as dist
    from turbomace import Dispersion, load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm
    from turbomace.md import MD, NVE

    _, _, dev = init_from_slurm("gloo", device="cpu" if kind == "cpu" else None)
    comm, out, at = Comm(), {}, _structure()

    def gather(atoms, rows):
        every = torch.zeros((len(at), 3), dtype=torch.float64, device=dev)
        every[atoms.ids] = rows.to(torch.float64)
        return comm.allreduce(every).cpu().numpy()

    for name, form in FORMS.items():
        tm = load(model_path, device=dev, precision=precision, dispersion=Dispersion(**form))
        correction = tm.dispersion
        atoms = DistributedAtoms.from_replicated(at, Grid(at.cell.array, size, tm.r_max + SKIN), rank, dev)
        dom = DomainSystem(tm, atoms, comm, skin=SKIN)
        for when in ("first", "again", "moved"):
            if when == "moved":  # by a tenth of the cell: atoms change their ranks
                before = set(atoms.ids.tolist())
                atoms.positions += torch.as_tensor(0.1 * at.cell.array.sum(0), dtype=torch.float64, device=dev)
                dom.version = None  # (a first build sends the atoms to their ranks)
                dom.build()
                assert set(atoms.ids.tolist()) != before
            r = dom.compute()
            out.update({f"{name}/{when}/energy": r["energy"], f"{name}/{when}/forces": gather(atoms, r["forces"]),
                        f"{name}/{when}/stress": r["stress"].cpu().numpy()})
        out[f"{name}/only energy"] = dom.compute(forces=False, stress=False)["energy"]
        assert tm.dispersion is correction
        assert dom._dispersion.shares == (kind == "cuda")
    tm = load(model_path, device=dev, precision=precision, dispersion=Dispersion(model="d4", method="pbe", cutoff=CUTOFF))
    r = MD(tm, ensemble=NVE(), domains="auto", **MD_KW).run(at, steps=STEPS)
    assert not r.failed
    if rank == 0:
        np.savez(os.path.join(out_dir, "got.npz"), x=r.atoms.positions, v=r.atoms.get_velocities(), **out)
    dist.destroy_process_group()


@pytest.mark.parametrize("kind,precision", [("cpu", "fp64"), *(
    pytest.param("cuda", p, marks=pytest.mark.cuda) for p in ("fp64", "fp32", "mixed"))])
def test_two_ranks_match_one_process(tmp_path, kind, precision):
    import torch.multiprocessing as mp
    from support.helpers import make_model
    from turbomace import Dispersion, load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD, NVE

    if kind == "cuda":
        skip_unless_cuda()
    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    mp.start_processes(_worker, args=(2, 29500 + os.getpid() % 90, path, kind, precision, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / "got.npz")
    device, tol, at = "cpu" if kind == "cpu" else "cuda:0", 1e-11 if precision == "fp64" else 2e-5, _structure()
    bare = load(path, device=device, precision=precision).compute(at)
    for name, form in FORMS.items():
        here = _structure()
        if name == "d4":
            del here.info["total_charge"]  # (that of the correction, which DomainSystem takes too)
        ref = load(path, device=device, precision=precision, dispersion=Dispersion(**form)).compute(here)
        for when in ("first", "again", "moved"):
            for key in ("energy", "forces", "stress"):
                error = np.abs(got[f"{name}/{when}/{key}"] - ref[key]).max()
                assert error <= tol * np.abs(ref[key]).max() + 1e-12, (name, when, key, error)
                share = np.abs(np.asarray(ref[key]) - bare[key]).max()
                assert error <= (1e-9 if precision == "fp64" else 1e-2) * share, (name, when, key, error, share)
        assert abs(got[f"{name}/only energy"] - ref["energy"]) <= tol * abs(ref["energy"]), name
    one = load(path, device=device, precision=precision, dispersion=Dispersion(model="d4", method="pbe", cutoff=CUTOFF))
    run = MD(one, ensemble=NVE(), **MD_KW).run(at, steps=STEPS)
    close = 1e-8 if precision == "fp64" else 2e-6
    assert np.abs(got["x"] - run.atoms.positions).max() < close
    assert np.abs(got["v"] - run.atoms.get_velocities()).max() < close


def test_what_several_ranks_refuse():
    from types import SimpleNamespace

    from turbomace import FourierD3
    from turbomace.domain_decomposition import DomainSystem

    comm, atoms = SimpleNamespace(nccl=False, size=2, rank=0), SimpleNamespace(grid=None)
    model = SimpleNamespace(device="cpu", is_cuda=False, is_metal=False, dispersion=FourierD3(method="pbe"))
    with pytest.raises(NotImplementedError, match="FourierD3"):
        DomainSystem(model, atoms, comm)
