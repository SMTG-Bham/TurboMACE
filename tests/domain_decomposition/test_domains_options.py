"""Options that ``domains=`` used to reject (#430), with two ranks sharing one GPU through gloo.

* ``relax(domains=)`` with the linear cell variables ``UnitCell`` and ``StrainCell`` takes the single-GPU steps to
  the same positions, cell and energy.
* ``Contour`` MD runs over the ranks as on one GPU, and a run checkpointed and resumed (its per-atom directions
  saved with the atoms) equals an unbroken one: the state is written with each rank's atoms and restored with them.
* Constraints with a ``DistributedAtoms`` input bind to the structure gathered from the ranks and give the same
  relaxation as the ``ase.Atoms`` input.
"""
import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

SKIN = 0.4
RELAX_KW = dict(fmax=0.05, skin=SKIN, steps=25)  # a fixed number of FIRE steps compares the paths step by step
CONTOUR_KW = dict(timestep=1.0, skin=SKIN, log_interval=5, seed=3, noise="hash", fix_com=False,
                  trajectory_interval=0)


def _relax_structure():
    from support.helpers import sample_structures

    a = sample_structures()[0] * (8, 8, 4)
    a.rattle(0.12, seed=11)
    return a


def _contour():
    from turbomace.md import Contour, ContourExploration

    return Contour(ContourExploration(maxstep=0.05, parallel_drift=0.1))


def _fixed(at):
    from turbomace.constraints import FixAtoms

    return [FixAtoms(list(range(0, len(at), max(1, len(at) // 12))))]


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from support.domain_helpers import domain_structure
    from turbomace import load
    from turbomace.domain_decomposition import DistributedAtoms, Grid, init_from_slurm
    from turbomace.md import MD
    from turbomace.relax import FIRE, NoCell, Relaxation, StrainCell, UnitCell

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    save = {}
    for name, cell in (("unit", UnitCell()), ("strain", StrainCell())):
        r = Relaxation._run_with_options(_relax_structure(), tm, domains="auto", optimizer=FIRE(), cell=cell,
                                         **RELAX_KW)
        assert not r.failed, name
        save.update({f"{name}_x": r.atoms.positions, f"{name}_cell": r.atoms.cell.array, f"{name}_e": r.energy,
                     f"{name}_steps": r.steps, f"{name}_dims": np.asarray(r.domain.grid.dims)})
    # per-atom ensemble state through a checkpoint: 20 steps unbroken, and 10 + a resumed 10
    r = MD._run_with_options(domain_structure(), tm, domains="auto", ensemble=_contour(), steps=20, **CONTOUR_KW)
    assert not r.failed
    save["contour_x"], save["contour_v"] = r.atoms.positions, r.atoms.get_velocities()
    ck = os.path.join(out_dir, "ck")
    kw = dict(CONTOUR_KW, checkpoint_dir=ck, checkpoint_interval=10)
    MD._run_with_options(domain_structure(), tm, domains="auto", ensemble=_contour(), steps=10, **kw)
    r = MD._run_with_options(domain_structure(), tm, domains="auto", ensemble=_contour(), steps=20, **kw)
    assert not r.failed
    save["resumed_x"], save["resumed_v"] = r.atoms.positions, r.atoms.get_velocities()
    save["resumed_first_step"] = r.log["step"][0]
    # constraints with a DistributedAtoms input (the structure gathered to bind them) against the ase.Atoms input
    at = _relax_structure()
    r = Relaxation._run_with_options(at, tm, domains="auto", optimizer=FIRE(), cell=NoCell(),
                                     constraints=_fixed(at), **RELAX_KW)
    save["fixed_atoms_x"] = r.atoms.positions
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    r = Relaxation._run_with_options(da, tm, domains="auto", optimizer=FIRE(), cell=NoCell(),
                                     constraints=_fixed(at), **RELAX_KW)
    assert not r.failed
    save["fixed_da_x"] = r.atoms.positions
    if rank == 0:
        np.savez(os.path.join(out_dir, "options.npz"), **save)
    dist.destroy_process_group()


def test_domains_options_on_two_ranks(tmp_path):
    import torch
    import torch.multiprocessing as mp

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.relax import FIRE, Relaxation, StrainCell, UnitCell

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    mp.start_processes(_worker, args=(2, 29400 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / "options.npz")
    one = load(path, device="cuda:0", precision="fp64")
    for name, cell in (("unit", UnitCell()), ("strain", StrainCell())):
        assert int(np.prod(got[f"{name}_dims"])) == 2, name
        ref = Relaxation(one, optimizer=FIRE(), cell=cell, skin=SKIN).run(_relax_structure(), fmax=RELAX_KW["fmax"],
                                                                         steps=RELAX_KW["steps"])
        assert int(got[f"{name}_steps"]) == ref.steps, name
        assert abs(float(got[f"{name}_e"]) - ref.energy) <= 1e-9 * abs(ref.energy), name
        assert np.abs(got[f"{name}_x"] - ref.atoms.positions).max() < 1e-7, name
        assert np.abs(got[f"{name}_cell"] - ref.atoms.cell.array).max() < 1e-8, name
        assert np.abs(ref.atoms.cell.array - _relax_structure().cell.array).max() > 1e-6, name  # the cell moved
    start = _relax_structure()
    strain_frac = np.linalg.solve(got["strain_cell"].T, got["strain_x"].T).T
    np.testing.assert_allclose(strain_frac, start.get_scaled_positions(wrap=False), atol=1e-9)  # StrainCell
    from support.domain_helpers import domain_structure
    from turbomace.md import MD

    ref = MD(one, ensemble=_contour(), **CONTOUR_KW).run(domain_structure(), steps=20)  # Contour on one GPU
    assert np.abs(got["contour_x"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(got["contour_x"] - domain_structure().positions).max() > 1e-3  # the walk moved the atoms
    assert int(got["resumed_first_step"]) == 15  # logs of the resumed part only (from the step-10 checkpoint)
    assert np.abs(got["resumed_x"] - got["contour_x"]).max() < 1e-9
    assert np.abs(got["resumed_v"] - got["contour_v"]).max() < 1e-9
    assert np.abs(got["fixed_da_x"] - got["fixed_atoms_x"]).max() < 1e-9
    fixed = _fixed(start)[0].indices
    assert np.abs(got["fixed_da_x"][list(fixed)] - start.positions[list(fixed)]).max() < 1e-12
