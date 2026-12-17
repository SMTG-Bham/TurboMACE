"""Measure synchronised batched optimiser steps, tensor state size and peak memory."""
import argparse
import os
import resource
from statistics import median
from time import perf_counter

import torch
from turbomace.relax import hessian
from turbomace.relax.optimizers import Layout

p = argparse.ArgumentParser()
p.add_argument("device", choices=["cpu", "cuda"])
p.add_argument("method", choices=["rfo", "trust"])
p.add_argument("mode", choices=["0", "1"])
p.add_argument("--atoms", type=int, default=64)
args = p.parse_args()
os.environ["TM_RELAX_SUBSPACE"] = args.mode
device = args.device
torch.set_default_dtype(torch.float64)
torch.manual_seed(781)
n, batch = args.atoms, 4
systems = torch.arange(batch, device=device).repeat_interleave(n)
layout = Layout(systems, batch, torch.arange(n, device=device).repeat(batch), n)
initial = torch.rand(batch * n, 3, device=device)
live = torch.ones(batch, dtype=torch.bool, device=device)
times = []
for round_id in range(4):
    opt = (hessian.RFO if args.method == "rfo" else hessian.TrustRegionQuasiNewton)()
    x = initial.clone()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    st = opt.new_state(len(x), batch, n, x)
    for step in range(12):
        a, b, c = x.T
        residual = b - a.square()
        energy = layout.ssum((1-a).square() + 10*residual.square() + 0.5*c.square())
        grad = torch.stack((2*(a-1)-40*a*residual, 20*residual, c), 1)
        x = x + opt.step(st, layout, x, -grad, live, **({"energy": energy} if opt.needs_energy else {}))
    if device == "cuda":
        torch.cuda.synchronize()
    times.append(perf_counter()-start)
    assert x.isfinite().all()
    state_bytes = sum(t.numel()*t.element_size() for t in st.values())
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    del st
print(f"{device} {args.method} subspace={args.mode} batch={batch} atoms={n} wall_ms={median(times[1:])*1000:.2f} "
      f"peak_MiB={peak/2**20:.2f} state_MiB={state_bytes/2**20:.2f} checksum={x.sum().item():.12g}")
