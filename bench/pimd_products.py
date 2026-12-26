"""Compare batched and per-walker fp64 ring transforms in both directions.

Run with the CPU torch build on Linux and macOS, and with --device cuda on
a GPU. A disagreement rules out substituting the product unconditionally.
A finite sample of equal results cannot establish bitwise equivalence.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np


def compare(device, beads, atoms, walkers, repeat, seed=13):
    import torch

    from bench.pimd import _sync
    from turbomace.pimd.normal_modes import _bead_product, transform

    matrix = torch.as_tensor(transform(beads), device=device)
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((beads, atoms * walkers, 3), generator=generator, dtype=torch.float64).to(device)
    blocks = [(i * atoms, (i + 1) * atoms) for i in range(walkers)]

    def batch(c):
        data = x.view(beads, walkers, -1).transpose(0, 1)
        values = torch.bmm(c.expand(walkers, -1, -1), data)
        return values.transpose(0, 1).reshape_as(x)

    def loop(c):
        return _bead_product(c, x, blocks)

    def bits(v):
        return v.contiguous().view(torch.int64)

    for direction, c in (("to_modes", matrix.T), ("from_modes", matrix)):
        ref, candidate = loop(c), batch(c)
        alone = torch.cat([_bead_product(c, x[:, a:b].contiguous(), None) for a, b in blocks], dim=1)
        times = {"loop": [], "bmm": []}
        for i in range(repeat):
            for func in ((loop, batch) if i % 2 == 0 else (batch, loop)):
                _sync(device)
                start = time.perf_counter_ns()
                func(c)
                _sync(device)
                times["loop" if func is loop else "bmm"].append((time.perf_counter_ns() - start) * .001)
        yield {"direction": direction, "walkers": walkers, "atoms": atoms, "beads": beads,
               "loop_us": float(np.median(times["loop"])), "bmm_us": float(np.median(times["bmm"])),
               "loop_vs_alone": int((bits(ref) != bits(alone)).sum()),
               "bmm_vs_loop": int((bits(ref) != bits(candidate)).sum()),
               "bmm_vs_alone": int((bits(alone) != bits(candidate)).sum()),
               "max_abs": float((ref - candidate).abs().max())}


def main(argv=None):
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--atoms", nargs="+", type=int, default=[3, 7, 24])
    p.add_argument("--beads", nargs="+", type=int, default=[4, 8, 16, 32])
    p.add_argument("--walkers", type=int, default=64)
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--output")
    args = p.parse_args(argv)
    if min(*args.atoms, *args.beads, args.walkers, args.repeat) < 1:
        p.error("all counts must be positive")
    meta = {"platform": platform.platform(), "torch": torch.__version__, "device": args.device,
            "threads": torch.get_num_threads(), "repeat": args.repeat,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "build": torch.__config__.show()}
    rows = [row for n in args.atoms for b in args.beads
            for row in compare(args.device, b, n, args.walkers, args.repeat)]
    print(json.dumps(meta))
    for row in rows:
        print(json.dumps(row, allow_nan=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
