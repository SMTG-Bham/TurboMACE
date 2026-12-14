"""Polar and MACELES models over CPU domains (#577): two gloo processes against one process.

The CPU engine's long-range ops sum each rank's owned atoms over the ranks through ``Engine.set_halo_allreduce``
(the callback all-reduces the host values with gloo) and count the per-k-vector strain terms on rank 0, as the CUDA
engine does and as the LAMMPS CPU pair style already did. So the energy, forces and stress of a periodic polar
structure with its own charge and spin, and of a MACELES model, rattled or not, must match one process to rounding
(single points through a variable-cell relaxation of one step, as the CUDA tests).
"""

import os

import numpy as np
import pytest

SKIN = 0.4


def _polar_structure(rattle=0.0):
    from support.polar_cases import structures, with_inputs

    base = with_inputs(structures())[3]
    a = base * (2, 2, 2)
    a.info.update(base.info)
    a.info["external_field"] = [0.0, 0.0, 0.0]
    if rattle:
        a.rattle(rattle, seed=5)
    return a


def _les_structure(rattle=0.0):
    from ase.build import bulk

    a = bulk("C", "diamond", a=3.57, cubic=True) * (4, 2, 2)
    a.set_atomic_numbers(np.random.default_rng(11).choice((1, 6, 8), size=len(a)))
    a.rattle(0.03 + rattle, seed=5)
    return a


STRUCTURES = {"polar": _polar_structure, "les": _les_structure}


def _single_point(tm, kind, rattle, domains):
    from turbomace.relax import FIRE, ExpCell, Relaxation

    kw = dict(domains="auto") if domains else {}
    return Relaxation._run_with_options(STRUCTURES[kind](rattle), tm, optimizer=FIRE(), cell=ExpCell(), fmax=1e6,
                                        skin=SKIN, steps=1, **kw)


def _worker(rank, size, port, model_path, kind, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="2")
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm

    _, _, dev = init_from_slurm("gloo", device="cpu")
    tm = load(model_path, device=dev, precision="fp64", radial="exact")
    save = {}
    for k, rattle in enumerate((0.0, 0.05)):
        r = _single_point(tm, kind, rattle, True)
        assert r.domain.cpu and r.domain.polar is not None
        save.update({f"failed{k}": r.failed, f"dims{k}": np.asarray(r.domain.grid.dims), f"e{k}": r.energy,
                     f"f{k}": r.atoms.get_forces(), f"s{k}": r.atoms.get_stress(voigt=False),
                     f"ghosts{k}": r.domain.stats["ghosts"]})
    if rank == 0:
        np.savez(os.path.join(out_dir, f"dd-{kind}.npz"), **save)
    dist.destroy_process_group()


def _program(kind):
    import torch

    from turbomace.export.mace_export import export_model

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        if kind == "polar":
            from turbomace._testing import make_polar_model

            return export_model(make_polar_model(num_interactions=2, recursion_steps=2))
        import les  # noqa: F401
        from mace.modules.extensions import MACELES  # noqa: F401

        from turbomace._testing import make_les_model

        return export_model(make_les_model(seed=3))
    except ImportError as exc:  # graph_longrange / PolarMACE / les are optional
        pytest.skip(f"{kind} model unavailable ({exc})")
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("kind", ["polar", "les"])
def test_two_cpu_domains_match_one_process_for_long_range_models(tmp_path, kind):
    import torch.multiprocessing as mp

    from turbomace import load

    path = str(tmp_path / f"{kind}.tmace")
    _program(kind).save(path)
    port = 29600 + (os.getpid() % 45) + (0 if kind == "polar" else 45)
    mp.start_processes(_worker, args=(2, port, path, kind, str(tmp_path)), nprocs=2, start_method="spawn")
    got = np.load(tmp_path / f"dd-{kind}.npz")
    one = load(path, device="cpu", precision="fp64", radial="exact")
    if kind == "les":
        assert abs(float(one.compute(_les_structure())["les_energy"])) > 1e-3, "the long-range energy must matter"
    for k, rattle in enumerate((0.0, 0.05)):
        assert int(np.prod(got[f"dims{k}"])) == 2 and not got[f"failed{k}"] and int(got[f"ghosts{k}"]) > 0, k
        ref = _single_point(one, kind, rattle, False)
        assert abs(float(got[f"e{k}"]) - ref.energy) <= 1e-10 * abs(ref.energy), k
        f_ref = ref.atoms.get_forces()
        assert np.abs(got[f"f{k}"] - f_ref).max() <= 1e-9 * max(1.0, np.abs(f_ref).max()), k
        np.testing.assert_allclose(got[f"s{k}"], ref.atoms.get_stress(voigt=False), rtol=1e-8, atol=1e-10)
