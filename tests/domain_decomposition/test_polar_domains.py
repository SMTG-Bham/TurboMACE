"""Polar models over domains (#427, step 4): two ranks sharing one GPU through gloo against one GPU.

The long-range sums over the structure's atoms (structure factors, Fukui totals and their gradients) are each rank's
owned atoms all-reduced over the ranks, ghosts take no part, and the per-k-vector strain terms count on one rank; so
an MD trajectory (forces) and a variable-cell relaxation's energy and stress must match one GPU to rounding, for a
periodic polar structure with its own charge and spin. An external field is refused under domains=.
"""
import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

SKIN = 0.4
# the seeded random-weight polar model has forces of thousands of eV/A on some atoms (#425): a tiny time step
MD_KW = dict(timestep=0.01, skin=SKIN, log_interval=5, fix_com=False)


def _structure():
    from support.polar_cases import structures, with_inputs

    base = with_inputs(structures())[3]
    a = base * (2, 2, 2)
    a.info.update(base.info)
    a.info["external_field"] = [0.0, 0.0, 0.0]
    rng = np.random.default_rng(3)
    a.set_velocities(0.01 * rng.normal(size=(len(a), 3)))
    return a


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm
    from turbomace.md import MD, NVE
    from turbomace.relax import FIRE, ExpCell, Relaxation

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64", radial="exact")
    rr = Relaxation._run_with_options(_structure(), tm, domains="auto", optimizer=FIRE(), cell=ExpCell(), fmax=1e6,
                                      skin=SKIN, steps=1)
    if rank == 0:  # saved first, so that a failing MD below still leaves the single-point comparison
        np.savez(os.path.join(out_dir, "relax.npz"), failed=rr.failed, dims=np.asarray(rr.domain.grid.dims),
                 relax_e=rr.energy, relax_f=rr.atoms.get_forces(), relax_stress=rr.atoms.get_stress(voigt=False))
    r = MD(tm, ensemble=NVE(), domains="auto", **MD_KW).run(_structure(), steps=10)
    if rank == 0:
        np.savez(os.path.join(out_dir, "md.npz"), failed=r.failed, md_x=r.atoms.positions,
                 md_v=r.atoms.get_velocities(), md_e=r.log["energy"])
    dist.destroy_process_group()


def test_two_ranks_on_one_gpu_match_one_gpu_for_a_polar_model(tmp_path):
    import torch
    import torch.multiprocessing as mp

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")
    try:
        from turbomace._testing import make_polar_model
        from turbomace.export.mace_export import export_model

        torch.set_default_dtype(torch.float64)
        program = export_model(make_polar_model(num_interactions=2, recursion_steps=2))
    except ImportError as exc:  # graph_longrange / PolarMACE are optional
        pytest.skip(f"polar model unavailable ({exc})")
    from turbomace import load
    from turbomace.md import MD, NVE
    from turbomace.relax import FIRE, ExpCell, Relaxation

    path = str(tmp_path / "polar.tmace")
    program.save(path)
    mp.start_processes(_worker, args=(2, 29300 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = dict(np.load(tmp_path / "relax.npz"))
    assert int(np.prod(got["dims"])) == 2 and not got["failed"]

    one = load(path, device="cuda:0", precision="fp64", radial="exact")
    rr = Relaxation(one, optimizer=FIRE(), cell=ExpCell(), skin=SKIN).run(_structure(), fmax=1e6, steps=1)
    assert abs(float(got["relax_e"]) - rr.energy) <= 1e-10 * abs(rr.energy)
    f_ref = rr.atoms.get_forces()
    assert np.abs(got["relax_f"] - f_ref).max() <= 1e-9 * max(1.0, np.abs(f_ref).max())
    np.testing.assert_allclose(got["relax_stress"], rr.atoms.get_stress(voigt=False), rtol=1e-8, atol=1e-10)
    md = dict(np.load(tmp_path / "md.npz"))
    ref = MD(one, ensemble=NVE(), **MD_KW).run(_structure(), steps=10)
    assert not ref.failed and not md["failed"]
    np.testing.assert_allclose(md["md_e"], ref.log["energy"], rtol=1e-10, atol=1e-10)
    assert np.abs(md["md_x"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(md["md_v"] - ref.atoms.get_velocities()).max() < 1e-8

    a = _structure()
    neutral = a.copy()
    neutral.info.update(total_charge=0.0, total_spin=1.0)
    assert abs(one.compute(neutral)["energy"] - one.compute(a)["energy"]) > 1e-4  # the charge and spin matter

    from turbomace.domain_decomposition.execution import _polar_inputs

    a.info["external_field"] = [0.1, 0.0, 0.0]
    with pytest.raises(NotImplementedError, match="external field"):
        _polar_inputs(one, a)
