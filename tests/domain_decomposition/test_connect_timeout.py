"""init_from_slurm waits for late ranks (#120): the start-up connect has its own timeout (TM_DD_CONNECT_TIMEOUT,
default 30 min) instead of torch.distributed's 10 minutes, which ranks on freshly allocated nodes ran out of while the
first rank was still importing from a slow shared file system (Sulis, 6 GPUs on two nodes)."""

import os

import pytest

from turbomace.domain_decomposition.comm import connect_timeout


def test_connect_timeout_value(monkeypatch):
    monkeypatch.delenv("TM_DD_CONNECT_TIMEOUT", raising=False)
    assert connect_timeout() == 1800.0
    monkeypatch.setenv("TM_DD_CONNECT_TIMEOUT", "90")
    assert connect_timeout() == 90.0
    assert connect_timeout(12.5) == 12.5  # an explicit value wins
    for bad in ("soon", "0", "-5"):
        monkeypatch.setenv("TM_DD_CONNECT_TIMEOUT", bad)
        with pytest.raises(ValueError, match="TM_DD_CONNECT_TIMEOUT"):
            connect_timeout()


def _late_worker(rank, size, port, delay, timeout, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    os.environ.pop("TORCHELASTIC_RUN_ID", None)
    import time

    import torch
    import torch.distributed as dist

    from turbomace.domain_decomposition import init_from_slurm

    if rank == 0:
        time.sleep(delay)  # the rank that hosts the store starts late
    try:
        init_from_slurm("gloo", connect_timeout_s=timeout)
        t = torch.ones(1)
        dist.all_reduce(t)
        result = f"ok {int(t.item())}"
        dist.destroy_process_group()
    except Exception as exc:  # (the timeout surfaces as a DistStoreError / RuntimeError)
        result = f"fail {type(exc).__name__}"
    with open(os.path.join(out_dir, f"rank{rank}.txt"), "w") as f:
        f.write(result)


@pytest.mark.cuda
@pytest.mark.parametrize("timeout,expect", [(60.0, "ok 2"), (5.0, "fail")])
def test_late_rank_zero_within_the_connect_timeout(tmp_path, timeout, expect):
    """Rank 0 starts 15 s after rank 1: with a 60 s connect timeout both connect and all-reduce; with 5 s rank 1 gives
    up (so the timeout is the one init_from_slurm sets, not torch's default)."""
    import torch
    import torch.multiprocessing as mp
    if not torch.cuda.is_available():
        pytest.skip("init_from_slurm selects a CUDA device")
    port = 29800 + (os.getpid() % 90) + (0 if expect.startswith("ok") else 90)
    mp.start_processes(_late_worker, args=(2, port, 15.0, timeout, str(tmp_path)), nprocs=2, start_method="spawn")
    got = (tmp_path / "rank1.txt").read_text()
    assert got.startswith(expect), got
