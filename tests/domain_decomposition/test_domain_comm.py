"""Comm on the CPU: a one-rank gloo group (a rank's segments to itself, reductions, Grid.balance with a comm), the
gloo host staging of segments to other ranks through a loopback transport, and init_from_slurm's choice of rank,
world size and device."""

import datetime
import types

import numpy as np
import pytest


@pytest.fixture
def gloo_world(tmp_path):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    if dist.is_initialized():
        pytest.skip("a process group is already initialised in this process")
    store = dist.FileStore(str(tmp_path / "store"), 1)
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_one_rank_exchange_copies_segments_to_itself(gloo_world):
    import torch

    from turbomace.domain_decomposition import Comm

    comm = Comm()
    assert (comm.rank, comm.size, comm.nccl) == (0, 1, False)
    sends = [torch.arange(6, dtype=torch.float64).reshape(2, 3), torch.zeros(0, 3, dtype=torch.float64),
             torch.tensor([[7.0, 8.0, 9.0]], dtype=torch.float64)]
    recvs = [torch.full((2, 3), -1.0, dtype=torch.float64), torch.zeros(0, 3, dtype=torch.float64),
             torch.full((1, 3), -1.0, dtype=torch.float64)]
    comm.exchange(sends, [0, 0, 0], recvs, [0, 0, 0])
    for s, r in zip(sends, recvs):
        assert torch.equal(s, r)
    assert recvs[0].data_ptr() != sends[0].data_ptr()  # copied into the preallocated buffers


def test_one_rank_allreduce(gloo_world):
    import torch

    from turbomace.domain_decomposition import Comm

    comm = Comm()
    for op in ("sum", "max", "min"):
        t = torch.tensor([1.5, -2.0, 3.0], dtype=torch.float64)
        out = comm.allreduce(t, op)
        assert out is t and torch.equal(t, torch.tensor([1.5, -2.0, 3.0], dtype=torch.float64))
    with pytest.raises(KeyError):
        comm.allreduce(torch.ones(2), "mean")


def test_balance_with_a_comm_matches_the_local_histogram(gloo_world):
    import torch

    from turbomace.domain_decomposition import Comm, Grid

    grid = Grid(np.eye(3) * 40, 4, 3.0, dims=(1, 4, 1))
    rng = np.random.default_rng(0)
    frac = torch.as_tensor(rng.uniform(size=(2000, 3)) ** 1.5)
    w = torch.as_tensor(rng.uniform(0.5, 1.5, size=2000))
    local = grid.balance(frac, w, bins=128)
    reduced = grid.balance(frac, w, comm=Comm(), bins=128)  # one rank: the summed histogram is the local one
    for a, b in zip(local, reduced):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(reduced[1], np.linspace(0, 1, 5))


class _Loopback:
    """A stand-in for ``torch.distributed``'s point-to-point calls in which every other rank sends back, in order,
    the segments it receives from this one (the i-th send to a peer pairs with the i-th receive from it)."""

    def __init__(self):
        self.posted, self.waited = [], 0

    def P2POp(self, op, tensor, peer, group=None):
        return types.SimpleNamespace(op=op, tensor=tensor, peer=peer, group=group)

    def batch_isend_irecv(self, ops):
        import torch.distributed as dist

        self.posted.extend(ops)
        sent = {}
        for o in ops:
            if o.op is dist.isend:
                sent.setdefault(o.peer, []).append(o.tensor)
        for o in ops:
            if o.op is dist.irecv:
                o.tensor.copy_(sent[o.peer].pop(0))
        assert not any(sent.values()), "unmatched sends"
        loop = self

        class _Req:
            def wait(self):
                loop.waited += 1

        return [_Req() for _ in ops]


def test_gloo_exchange_stages_other_ranks_segments_through_host_buffers(gloo_world, monkeypatch):
    import torch
    import torch.distributed as dist

    from turbomace.domain_decomposition import Comm

    loop = _Loopback()
    monkeypatch.setattr(dist, "P2POp", loop.P2POp)
    monkeypatch.setattr(dist, "batch_isend_irecv", loop.batch_isend_irecv)
    comm = Comm()
    a = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    sends = [a.T,  # not contiguous: sent as a contiguous copy
             torch.tensor([[5, 6]], dtype=torch.int64),
             torch.zeros(0, 2, dtype=torch.int64),  # empty: not posted
             torch.tensor([1.0, 2.0], dtype=torch.float64)]  # to itself: copied locally
    send_rank = [1, 2, 1, 0]
    recv_rank = [1, 2, 1, 0]
    recvs = [torch.zeros(4, 3, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.int64),
             torch.zeros(0, 2, dtype=torch.int64), torch.zeros(2, dtype=torch.float64)]
    comm.exchange(sends, send_rank, recvs, recv_rank)
    for s, r in zip(sends, recvs):
        assert torch.equal(s, r)
    isends = [o for o in loop.posted if o.op is dist.isend]
    irecvs = [o for o in loop.posted if o.op is dist.irecv]
    assert [o.peer for o in isends] == [1, 2] and [o.peer for o in irecvs] == [1, 2]
    assert all(o.tensor.is_contiguous() and o.tensor.device.type == "cpu" for o in isends)
    # gloo: the receive buffers handed to the transport are host copies, not the caller's tensors
    assert all(o.tensor.data_ptr() != r.data_ptr() for o, r in zip(irecvs, recvs[:2]))
    assert loop.waited == 4

    # segments only to itself: nothing is posted
    loop.posted.clear()
    out = [torch.zeros(2)]
    comm.exchange([torch.ones(2)], [0], out, [0])
    assert loop.posted == [] and torch.equal(out[0], torch.ones(2))


@pytest.fixture
def fake_init(monkeypatch):
    """init_from_slurm without a GPU or a real rendezvous: records the device it selects, the store and the
    process-group call."""
    import torch
    import torch.distributed as dist

    from turbomace.domain_decomposition import comm

    monkeypatch.setattr(comm, "_CPU_RANKS", False)  # restore the process's choice after the simulated job
    rec = types.SimpleNamespace(device=None, store=None, init=None, initialized=False, gpus=4)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: rec.gpus)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: setattr(rec, "device", d))
    monkeypatch.setattr(dist, "is_initialized", lambda: rec.initialized)

    def tcp_store(host, port, size, is_master, timeout):
        rec.store = dict(host=host, port=port, size=size, is_master=is_master, timeout=timeout)
        return "store"

    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    monkeypatch.setattr(dist, "init_process_group", lambda backend, **kw: setattr(rec, "init", (backend, kw)))
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID",
              "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID", "TM_DD_CONNECT_TIMEOUT"):
        monkeypatch.delenv(k, raising=False)
    return rec


def test_init_from_slurm_reads_slurm_tasks(fake_init, monkeypatch):
    import os

    import torch

    from turbomace.domain_decomposition import init_from_slurm

    monkeypatch.setenv("SLURM_PROCID", "5")
    monkeypatch.setenv("SLURM_NTASKS", "8")
    monkeypatch.setenv("SLURM_LOCALID", "1")
    assert init_from_slurm("gloo", connect_timeout_s=42.0) == (5, 8, "cuda:1")
    assert fake_init.device == "cuda:1"
    assert os.environ["MASTER_ADDR"] == "127.0.0.1" and os.environ["MASTER_PORT"] == "29517"
    assert fake_init.store == dict(host="127.0.0.1", port=29517, size=8, is_master=False,
                                   timeout=datetime.timedelta(seconds=42.0))
    backend, kw = fake_init.init
    assert backend == "gloo" and kw == dict(store="store", rank=5, world_size=8, device_id=torch.device("cuda:1"))


def test_init_from_slurm_cpu_ranks(fake_init, monkeypatch):
    """device="cpu": gloo ranks on the CPU (#577): no GPU selected, no device_id for the process group."""
    from turbomace.domain_decomposition import init_from_slurm

    monkeypatch.setenv("SLURM_PROCID", "1")
    monkeypatch.setenv("SLURM_NTASKS", "2")
    assert init_from_slurm("gloo", device="cpu") == (1, 2, "cpu")
    assert fake_init.device is None
    backend, kw = fake_init.init
    assert backend == "gloo" and kw == dict(store="store", rank=1, world_size=2)
    with pytest.raises(ValueError, match="gloo"):
        init_from_slurm("nccl", device="cpu")
    with pytest.raises(ValueError, match="device"):
        init_from_slurm("gloo", device="cuda:0")


def test_cpu_ranks_follow_the_last_successful_init(fake_init):
    from turbomace.domain_decomposition.comm import cpu_ranks, init_from_slurm

    with pytest.raises(ValueError, match="must be positive"):
        init_from_slurm("gloo", device="cpu", connect_timeout_s=0)
    assert not cpu_ranks()
    init_from_slurm("gloo", device="cpu")
    assert cpu_ranks()
    init_from_slurm()
    assert not cpu_ranks()


def test_init_from_slurm_prefers_explicit_ranks(fake_init, monkeypatch):
    from turbomace.domain_decomposition import init_from_slurm

    monkeypatch.setenv("SLURM_PROCID", "5")  # ignored when RANK and WORLD_SIZE are set
    monkeypatch.setenv("SLURM_NTASKS", "8")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "3")
    monkeypatch.setenv("LOCAL_RANK", "6")
    monkeypatch.setenv("MASTER_ADDR", "10.0.0.7")
    monkeypatch.setenv("MASTER_PORT", "4000")
    monkeypatch.setenv("TM_DD_CONNECT_TIMEOUT", "90")
    assert init_from_slurm() == (0, 3, "cuda:2")  # local rank 6 on a node with 4 GPUs
    assert fake_init.store == dict(host="10.0.0.7", port=4000, size=3, is_master=True,
                                   timeout=datetime.timedelta(seconds=90.0))
    assert fake_init.init[0] == "nccl"


def test_init_from_slurm_under_torchrun_and_when_already_initialised(fake_init, monkeypatch):
    import torch

    from turbomace.domain_decomposition import init_from_slurm

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "job")
    fake_init.gpus = 0  # no GPU visible: device 0
    assert init_from_slurm("gloo") == (1, 2, "cuda:0")
    assert fake_init.store is None  # torchrun's agent serves the store
    assert fake_init.init == ("gloo", dict(rank=1, world_size=2, device_id=torch.device("cuda:0")))

    fake_init.init, fake_init.initialized = None, True
    assert init_from_slurm("gloo") == (1, 2, "cuda:0")
    assert fake_init.init is None and fake_init.device == "cuda:0"


def test_shm_halo_rejects_mismatched_segments_and_cleans_up_on_peer_failure(tmp_path, monkeypatch):
    """A peer with a different row count fails before mapping. A lost peer at the barrier leaves no outbox."""
    import torch.distributed as dist

    from turbomace.domain_decomposition import shm

    monkeypatch.setattr(shm, "_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(shm, "shm_wanted", lambda: True)
    peer_rows = 2

    def gather(out, mine, group):
        out[0] = mine
        if len(mine) == 3:  # host, availability and group key
            out[1] = mine
        else:
            out[1] = ([0, peer_rows], [0], [0, 1], [0], 16)

    def lost_peer(group):
        assert len(list(tmp_path.glob("turbomace-dd-*"))) == 1
        raise RuntimeError("lost peer")

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "barrier", lost_peer)
    halo = shm.ShmHalo(types.SimpleNamespace(rank=0, size=2, group=None))
    with pytest.raises(RuntimeError, match="disagree on their segments"):
        halo.setup([0, 1], [1], [0, 1], [1], 8)
    peer_rows = 1
    with pytest.raises(RuntimeError, match="lost peer"):
        halo.setup([0, 1], [1], [0, 1], [1], 8)
    assert not list(tmp_path.iterdir())


def test_hip_ranks_map_visible_devices_and_stage_over_gloo(fake_init, monkeypatch):
    import torch
    from turbomace.domain_decomposition import init_from_slurm

    monkeypatch.setenv("RANK", "6")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "2")
    with pytest.raises(ValueError, match="gloo"):
        init_from_slurm("nccl", device="hip")
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="ROCm"):
        init_from_slurm("gloo", device="hip")
    monkeypatch.setattr(torch.version, "hip", "6.3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert init_from_slurm("gloo", device="hip") == (6, 8, "cuda:2")
    assert fake_init.device == "cuda:2" and "device_id" not in fake_init.init[1]
    fake_init.gpus = 2
    with pytest.raises(ValueError, match="local rank"):
        init_from_slurm("gloo", device="hip")
    fake_init.gpus = 1  # a scheduler can expose only this rank's GPU
    assert init_from_slurm("gloo", device="hip") == (6, 8, "cuda:0")
