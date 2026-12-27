"""MACEField models over domains: two ranks sharing one GPU through gloo against one GPU.

A MACEField model's field blocks act on each atom's own features, so every rank evaluates its atoms with the
structure's field from ``atoms.info["external_field"]``. The energy, forces and stress of a periodic structure at a
general field and at zero field (single points through a variable-cell relaxation of one step), and a short NVE run
at the field, must match one GPU to rounding. The model is the synthetic MACEField of
``tests/support/macefield_oracle.py synthetic`` (built by mace-field's public constructor, exported for one head),
made in a subprocess with ``TM_MACEFIELD_OVERLAY`` first on the path; without it the test skips.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

_OVERLAY = os.environ.get("TM_MACEFIELD_OVERLAY", "")
SKIN = 0.4
FIELD = (0.125, -0.25, 0.375)


def _structure(field, rattle=0.0):
    from ase import Atoms

    rng = np.random.default_rng(3)
    cell = np.array([[5.0, 0.2, 0.0], [0.0, 4.8, 0.3], [0.1, 0.0, 5.2]])
    a = Atoms("Si3O6", scaled_positions=rng.random((9, 3)), cell=cell, pbc=True) * (3, 2, 2)
    a.info["external_field"] = list(field)
    if rattle:
        a.rattle(rattle, seed=5)
    return a


def _single_point(tm, field, domains):
    from turbomace.relax import FIRE, ExpCell, Relaxation

    kw = dict(domains="auto") if domains else {}
    return Relaxation._run_with_options(_structure(field, 0.02), tm, optimizer=FIRE(), cell=ExpCell(), fmax=1e6,
                                        skin=SKIN, steps=1, **kw)


def _nve(tm, domains):
    from turbomace.md import MD, NVE

    kw = dict(domains="auto") if domains else dict(noise="hash")  # (the counter-based draws domains= uses)
    return MD._run_with_options(_structure(FIELD, 0.02), tm, ensemble=NVE(), steps=20, timestep=0.5,
                                temperature=300.0, seed=1, skin=SKIN, log_interval=20, **kw)


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64", radial="exact")
    save = {}
    for k, field in enumerate((FIELD, (0.0, 0.0, 0.0))):
        r = _single_point(tm, field, True)
        save.update({f"failed{k}": r.failed, f"dims{k}": np.asarray(r.domain.grid.dims), f"e{k}": r.energy,
                     f"f{k}": r.atoms.get_forces(), f"s{k}": r.atoms.get_stress(voigt=False)})
    md = _nve(tm, True)
    save.update(md_failed=md.failed, md_pos=md.atoms.get_positions(), md_e=md.energy)
    if rank == 0:
        np.savez(os.path.join(out_dir, "dd.npz"), **save)
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    skip_unless_cuda()
    if not (_OVERLAY and Path(_OVERLAY).is_dir()):
        pytest.skip("set TM_MACEFIELD_OVERLAY (mace-field's package directory)")
    out = tmp_path_factory.mktemp("macefield_domains")
    script = Path(__file__).resolve().parents[1] / "support" / "macefield_oracle.py"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [_OVERLAY, os.environ.get("PYTHONPATH", "")])),
               CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-W", "ignore", str(script), "synthetic", str(out)],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return str(out / "program_b.tmace")


def test_two_ranks_on_one_gpu_match_one_gpu_for_a_field_model(program, tmp_path):
    import torch.multiprocessing as mp

    from turbomace import load
    from turbomace.domain_decomposition.execution import _polar_inputs

    one = load(program, device="cuda:0", precision="fp64", radial="exact")
    assert one.is_field and not one.is_polar
    a = _structure(FIELD)
    zero = _structure((0.0, 0.0, 0.0))
    assert abs(one.compute(a)["energy"] - one.compute(zero)["energy"]) > 1e-4  # the field matters
    assert _polar_inputs(one, a)["external_field"] == list(FIELD)
    assert _polar_inputs(one, None)["external_field"] == [0.0, 0.0, 0.0]  # a DistributedAtoms input: no field

    mp.start_processes(_worker, args=(2, 29500 + (os.getpid() % 90), program, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / "dd.npz")
    for k, field in enumerate((FIELD, (0.0, 0.0, 0.0))):
        assert int(np.prod(got[f"dims{k}"])) == 2 and not got[f"failed{k}"], k
        ref = _single_point(one, field, False)
        assert abs(float(got[f"e{k}"]) - ref.energy) <= 1e-10 * max(1.0, abs(ref.energy)), k
        f_ref = ref.atoms.get_forces()
        assert np.abs(got[f"f{k}"] - f_ref).max() <= 1e-9 * max(1.0, np.abs(f_ref).max()), k
        np.testing.assert_allclose(got[f"s{k}"], ref.atoms.get_stress(voigt=False), rtol=1e-8, atol=1e-10)

    ref = _nve(one, False)
    assert not got["md_failed"] and not ref.failed
    assert abs(float(got["md_e"]) - ref.energy) <= 1e-8 * max(1.0, abs(ref.energy))
    assert np.abs(got["md_pos"] - ref.atoms.get_positions()).max() <= 1e-8
