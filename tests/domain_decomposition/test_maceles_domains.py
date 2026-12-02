"""MACELES models over domains (#544): two ranks sharing one GPU through gloo against one GPU.

The latent Ewald op sums the structure factors of each rank's owned atoms and all-reduces them over the ranks, ghosts
take no part, and the per-k-vector strain terms count on one rank, as for the polar models (#427). So the energy, forces
and stress of a periodic MACELES structure, and of a rattled copy, must match one GPU to rounding (single points
through a variable-cell relaxation of one step). The charges depend on the positions through the message passing,
so the forces include the dE/dq dq/dr term across the domain boundaries.
"""
import os

import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

SKIN = 0.4


def _structure(rattle=0.0):
    from ase.build import bulk

    a = bulk("C", "diamond", a=3.57, cubic=True) * (4, 2, 2)
    a.set_atomic_numbers(np.random.default_rng(11).choice((1, 6, 8), size=len(a)))
    a.rattle(0.03 + rattle, seed=5)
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


def test_two_ranks_on_one_gpu_match_one_gpu_for_a_maceles_model(tmp_path):
    import torch
    import torch.multiprocessing as mp

    skip_unless_cuda()
    try:
        import les  # noqa: F401
        from mace.modules.extensions import MACELES  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"MACELES oracle unavailable ({exc})")
    from turbomace._testing import make_les_model
    from turbomace.export.mace_export import export_model

    torch.set_default_dtype(torch.float64)
    program = export_model(make_les_model(seed=3))
    from turbomace import load

    path = str(tmp_path / "les.tmace")
    program.save(path)
    mp.start_processes(_worker, args=(2, 29400 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / "dd.npz")
    one = load(path, device="cuda:0", precision="fp64", radial="exact")
    assert abs(float(one.compute(_structure())["les_energy"])) > 1e-3, "the long-range energy must matter here"
    for k, rattle in enumerate((0.0, 0.05)):
        assert int(np.prod(got[f"dims{k}"])) == 2 and not got[f"failed{k}"], k
        ref = _single_point(one, rattle, False)
        assert abs(float(got[f"e{k}"]) - ref.energy) <= 1e-10 * abs(ref.energy), k
        f_ref = ref.atoms.get_forces()
        assert np.abs(got[f"f{k}"] - f_ref).max() <= 1e-9 * max(1.0, np.abs(f_ref).max()), k
        np.testing.assert_allclose(got[f"s{k}"], ref.atoms.get_stress(voigt=False), rtol=1e-8, atol=1e-10)
