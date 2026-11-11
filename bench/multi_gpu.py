"""Throughput of turbomace.MultiGPU against one GPU (#37): a batch of SrTiO3 cells of mixed sizes.

python bench/multi_gpu.py model.tmace [--precision fp32] [--count 24] [--relax-steps 20]
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--relax-steps", type=int, default=20)
    args = ap.parse_args()

    import numpy as np
    import torch

    from memory_breakdown import perovskite
    from turbomace import MultiGPU, load
    from turbomace.relax import NoCell, Relaxation

    sizes = [10 + (k * 7) % 11 for k in range(args.count)]  # 5k to 40k atoms each
    atoms = [perovskite(n, seed=k) for k, n in enumerate(sizes)]
    n_atoms = sum(len(a) for a in atoms)
    print(f"{len(atoms)} structures, {n_atoms} atoms", flush=True)

    def timed(fn, reps=3):
        fn()
        torch.cuda.synchronize()
        best = float("inf")
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            for d in range(torch.cuda.device_count()):
                torch.cuda.synchronize(d)
            best = min(best, time.perf_counter() - t)
        return best

    one = load(args.model, device="cuda:0", precision=args.precision)
    multi = MultiGPU.load(args.model, precision=args.precision)
    for m in [one] + multi.models:  # MACE-OMAT-0's spline tables exceed the default budget (#21)
        m.engine.set_options(True, m.spline_tol, 4 << 30)
    print(f"devices: {[str(m.device) for m in multi.models]}", flush=True)
    t1 = timed(lambda: one.compute(atoms))
    t2 = timed(lambda: multi.compute(atoms))
    print(f"compute: 1 GPU {t1:.2f} s, {len(multi)} GPUs {t2:.2f} s, speed-up {t1 / t2:.2f}x "
          f"({n_atoms / t1 / 1e6:.2f} vs {n_atoms / t2 / 1e6:.2f} M atoms/s)", flush=True)
    if args.relax_steps:
        kw = dict(steps=args.relax_steps, fmax=1e-6, cell=NoCell())
        t1 = timed(lambda: Relaxation._run_with_options(atoms, one, **kw), reps=1)
        t2 = timed(lambda: multi.relax(atoms, **kw), reps=1)
        print(f"relax {args.relax_steps} steps: 1 GPU {t1:.2f} s, {len(multi)} GPUs {t2:.2f} s, "
              f"speed-up {t1 / t2:.2f}x", flush=True)


if __name__ == "__main__":
    main()
