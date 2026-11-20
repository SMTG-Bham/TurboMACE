"""Polar models over domains (#427, step 4): two ranks sharing one GPU through gloo against one GPU.

The long-range sums over the structure's atoms (structure factors, Fukui totals and their gradients) are each rank's
owned atoms all-reduced over the ranks, ghosts take no part, and the per-k-vector strain terms count on one rank; so
the energy, forces and stress of a periodic polar structure with its own charge and spin, and of a rattled copy, must
match one GPU to rounding (single points through a variable-cell relaxation of one step). The seeded random-weight
polar model has forces of thousands of eV/A on some atoms (#425), so even one GPU's MD blows up at 0.01 fs: no MD
here. An external field is refused under domains=.
"""
import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

SKIN = 0.4


def _structure(rattle=0.0):
    from support.polar_cases import structures, with_inputs

    base = with_inputs(structures())[3]
    a = base * (2, 2, 2)
    a.info.update(base.info)
    a.info["external_field"] = [0.0, 0.0, 0.0]
    if rattle:
        a.rattle(rattle, seed=5)
    return a


def _single_point(tm, rattle, domains):
    from turbomace.relax import FIRE, ExpCell, Relaxation

    kw = dict(domains="auto") if domains else {}
    return Relaxation._run_with_options(_structure(rattle), tm, optimizer=FIRE(), cell=ExpCell(), fmax=1e6,
                                        skin=SKIN, steps=1, **kw)


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64", radial="exact")
    save = {}
    for k, rattle in enumerate((0.0, 0.05)):
        r = _single_point(tm, rattle, True)
        save.update({f"failed{k}": r.failed, f"dims{k}": np.asarray(r.domain.grid.dims), f"e{k}": r.energy,
                     f"f{k}": r.atoms.get_forces(), f"s{k}": r.atoms.get_stress(voigt=False)})
    if rank == 0:
        np.savez(os.path.join(out_dir, "dd.npz"), **save)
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

    path = str(tmp_path / "polar.tmace")
    program.save(path)
    mp.start_processes(_worker, args=(2, 29300 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / "dd.npz")
    one = load(path, device="cuda:0", precision="fp64", radial="exact")
    for k, rattle in enumerate((0.0, 0.05)):
        assert int(np.prod(got[f"dims{k}"])) == 2 and not got[f"failed{k}"], k
        ref = _single_point(one, rattle, False)
        assert abs(float(got[f"e{k}"]) - ref.energy) <= 1e-10 * abs(ref.energy), k
        f_ref = ref.atoms.get_forces()
        assert np.abs(got[f"f{k}"] - f_ref).max() <= 1e-9 * max(1.0, np.abs(f_ref).max()), k
        np.testing.assert_allclose(got[f"s{k}"], ref.atoms.get_stress(voigt=False), rtol=1e-8, atol=1e-10)

    a = _structure()
    neutral = a.copy()
    neutral.info.update(total_charge=0.0, total_spin=1.0)
    assert abs(one.compute(neutral)["energy"] - one.compute(a)["energy"]) > 1e-4  # the charge and spin matter

    from turbomace.domain_decomposition.execution import _polar_inputs

    a.info["external_field"] = [0.1, 0.0, 0.0]
    with pytest.raises(NotImplementedError, match="external field"):
        _polar_inputs(one, a)
