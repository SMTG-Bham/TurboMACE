"""One structure across two GPUs (#38): DomainDecomposition against a single-GPU evaluation."""

import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda


def _structure():
    from helpers import sample_structures

    diamond = sample_structures()[0]
    a = diamond * (8, 3, 2)  # long along x: two slabs fit with the cutoff
    a.rattle(0.05, seed=4)  # atoms just outside the cell along the split direction
    return a


def _worker(rank, size, port, model_path, precision, tile_rows, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain import DomainDecomposition, init_from_slurm

    _, _, dev = init_from_slurm()
    tm = load(model_path, device=dev, precision=precision)
    tm.engine.tile_rows = tile_rows
    out = DomainDecomposition(tm).compute(_structure())
    np.savez(os.path.join(out_dir, f"rank{rank}.npz"), energy=out["energy"], forces=out["forces"],
             stress=out["stress"])
    dist.destroy_process_group()


@pytest.mark.parametrize("precision,tile_rows", [("fp64", 64), ("fp32", 0)])  # tiled with the halo; fp32
def test_domain_decomposition_matches_one_gpu(tmp_path, precision, tile_rows):
    import torch
    import torch.multiprocessing as mp
    if not (_core.has_cuda and torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")
    import sys
    from pathlib import Path

    from helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    prog = export_model(make_model())
    path = str(tmp_path / "model.tmace")
    prog.save(path)
    port = 29600 + (os.getpid() % 300)
    mp.start_processes(_worker, args=(2, port, path, precision, tile_rows, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    ref = load(path, device="cuda:0", precision=precision).compute(_structure())
    tol = 1e-11 if precision == "fp64" else 2e-5
    for rank in range(2):  # every rank returns the whole result
        got = np.load(tmp_path / f"rank{rank}.npz")
        assert abs(float(got["energy"]) - float(ref["energy"])) <= tol * abs(float(ref["energy"]))
        for k in ("forces", "stress"):
            assert np.abs(got[k] - ref[k]).max() <= tol * (np.abs(ref[k]).max() + 1e-12), k
