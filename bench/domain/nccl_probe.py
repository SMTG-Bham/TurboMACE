"""nccl_probe.py -- NCCL point-to-point bandwidth between the job's ranks (one per GPU), the way the #120 halo
exchange moves data (``batch_isend_irecv`` of float32 tensors, waited, then a stream sync).

Patterns, each at several message sizes, timed with CUDA events over 10 iterations after 3 warm-ups:
- ``pair a->b``: one rank sends, one receives (every ordered pair; other ranks idle);
- ``pair a<->b``: both send to each other at once;
- ``ring``: every rank sends to rank+1 and rank-1 and receives from both (the 1xNx... slab halo pattern).
Rank 0 prints one ``PROBE {json}`` line per measurement (GB/s = bytes one rank sends / time). Run it under several NCCL
environments (``NCCL_P2P_LEVEL`` etc.) to compare transports; ``--tag`` labels the lines."""
import argparse, json, os, sys

import torch
import torch.distributed as dist

from turbomace.domain_decomposition import init_from_slurm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="default")
ap.add_argument("--mb", default="4,64,256")
a = ap.parse_args()

rank, size, device = init_from_slurm()
sizes = [int(float(x) * 2**20) // 4 for x in a.mb.split(",")]
if rank == 0:
    n = torch.cuda.device_count()
    peer = {f"{i}->{j}": torch.cuda.can_device_access_peer(i, j) for i in range(n) for j in range(n) if i != j}
    print("PROBE " + json.dumps(dict(tag=a.tag, kind="peer_access", nodes=os.environ.get("SLURM_JOB_NODELIST"),
                                     ranks=size, peer=peer, env={k: v for k, v in os.environ.items()
                                                                  if k.startswith("NCCL_")})), flush=True)


def run(ops_of_rank, nel, label):
    """Time ``ops_of_rank(buf_s, buf_r)`` (a list of P2POps for this rank, maybe empty) on every rank together."""
    sbuf = torch.ones(nel, dtype=torch.float32, device=device)
    rbufs = [torch.empty(nel, dtype=torch.float32, device=device) for _ in range(2)]
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for it in range(13):
        dist.barrier()
        torch.cuda.synchronize(device)
        ev0.record()
        ops = ops_of_rank(sbuf, rbufs)
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        ev1.record()
        torch.cuda.synchronize(device)
        if it >= 3:
            times.append(ev0.elapsed_time(ev1) / 1e3)
    t = torch.tensor([min(times), sum(times) / len(times)], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)  # the slowest rank
    if rank == 0:
        mb = nel * 4 / 2**20
        print("PROBE " + json.dumps(dict(tag=a.tag, kind=label, mb=round(mb, 1), best_ms=round(1e3 * float(t[0]), 3),
                                         mean_ms=round(1e3 * float(t[1]), 3),
                                         gbps=round(nel * 4 / float(t[0]) / 1e9, 2))), flush=True)


P2P = dist.P2POp
for nel in sizes:
    for src in range(size):
        for dst in range(size):
            if src == dst:
                continue

            def one(s, r, src=src, dst=dst):
                if rank == src:
                    return [P2P(dist.isend, s, dst)]
                if rank == dst:
                    return [P2P(dist.irecv, r[0], src)]
                return []
            run(one, nel, f"pair {src}->{dst}")
            if src < dst:
                def both(s, r, src=src, dst=dst):
                    if rank in (src, dst):
                        o = dst if rank == src else src
                        return [P2P(dist.isend, s, o), P2P(dist.irecv, r[0], o)]
                    return []
                run(both, nel, f"pair {src}<->{dst}")
    if size > 2:
        def ring(s, r):
            up, dn = (rank + 1) % size, (rank - 1) % size
            return [P2P(dist.isend, s, up), P2P(dist.isend, s, dn), P2P(dist.irecv, r[0], dn), P2P(dist.irecv, r[1], up)]
        run(ring, nel, "ring")
dist.destroy_process_group()
