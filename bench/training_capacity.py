"""Largest SrTiO3 supercell whose force-training step fits on the GPU, reference against projected contraction
(#798, #799).

``python -m bench.training_capacity MODEL.tmace [--sizes 6 8 9 10 11 12 13 14] [--json OUT]``

Cubic SrTiO3 n x n x n (5 n^3 atoms, rattled 0.02 Angstrom, seed 0), MACE-OMAT-0 medium with the exact radial MLP,
fp32. One step: energies and forces with ``create_graph=True`` and the backward pass of energy plus force MSE (no
optimiser). For each contraction the sizes are tried in order until one runs out of memory. Reports the peak
allocation above the pre-step allocation, and the bytes of the projected plans (fp32).
"""

import argparse
import json

import numpy as np


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--sizes", type=int, nargs="+", default=[6, 8, 9, 10, 11, 12, 13, 14])
    p.add_argument("--json")
    a = p.parse_args(argv)
    import torch
    from ase import Atoms

    from turbomace import load
    from turbomace.neighbors import build_graph
    from turbomace.program import Program
    from turbomace.reference.projected import conv_plan_bytes, symcon_plan_bytes
    from turbomace.training import TrainableProgram

    prog = Program.load(a.model)
    tm = load(prog, radial="exact")
    lat = 3.905
    sto = Atoms("SrTiO3", scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]], cell=[lat] * 3, pbc=True)
    dt = torch.float32
    out = dict(plan_bytes_fp32=dict(symcon=symcon_plan_bytes(prog), conv=conv_plan_bytes(prog)), total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30, rows=[])
    print(out["plan_bytes_fp32"], flush=True)
    for way in ("reference", "projected"):
        net = TrainableProgram(prog, contraction=way).to("cuda", dt)
        for n in a.sizes:
            s = sto * (n, n, n); s.rattle(0.02, seed=0)
            g, _, _ = build_graph([s], tm.r_max, tm.species_of)
            t = lambda x, d=dt: torch.as_tensor(np.asarray(x), dtype=d, device="cuda")
            args = (t(g.positions), t(g.species, torch.long), t(g.system, torch.long), t(g.sender, torch.long), t(g.receiver, torch.long), t(g.shifts), 1)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
            try:
                for p in net.parameters(): p.grad = None
                e, f = net.energy_forces(*args)
                ((e ** 2).mean() + (f ** 2).mean()).backward()
                torch.cuda.synchronize()
                peak = (torch.cuda.max_memory_allocated() - base) / 2**30
                ok = True
            except torch.OutOfMemoryError:
                peak, ok = None, False
            del args
            for p in net.parameters(): p.grad = None
            e = f = None
            torch.cuda.empty_cache()
            out["rows"].append(dict(way=way, n=n, atoms=5 * n ** 3, edges=int(len(g.sender)), ok=ok, peak_gib=peak))
            print(way, n, 5 * n ** 3, len(g.sender), ok, peak, flush=True)
            if not ok:
                break
        del net
        torch.cuda.empty_cache()
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
