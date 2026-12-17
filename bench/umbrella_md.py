"""Benchmark independent classical umbrella windows (#962)."""

import argparse
import gc
import json
import resource
from statistics import median
from time import perf_counter

import numpy as np
import torch
from ase.build import bulk

from turbomace import load
from turbomace.cv import Distance
from turbomace.md import MD, NVT, Langevin, NativeBias, Restraint


def run(md, atoms, n, steps, packed, cuda):
    centres = np.linspace(2.32, 2.38, n)
    springs = np.linspace(1.5, 2.5, n)
    ids = list(range(n))
    groups = [ids] if packed else [[i] for i in ids]
    stats, results = [], []
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for group in groups:
        c, k = (centres, springs) if packed else (centres[group[0]], springs[group[0]])
        bias = NativeBias(Restraint(Distance(0, 1), c, k))
        runs, stat = md.run(
            [atoms] * len(group), structure_ids=group, bias=bias, temperature=300.,
            steps=steps, return_stats=True,
        )
        results.extend(runs)
        stats.append(stat)
    if cuda:
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    if any(r.failed or r.steps != steps for r in results):
        raise RuntimeError("Incomplete window")
    return dict(seconds=seconds, ms_per_window=1e3 * seconds / n,
                windows_per_s=n / seconds, atom_steps_per_s=n * len(atoms) * steps / seconds,
                syncs=sum(s.host_syncs for s in stats),
                chunks=sum(s.graph_chunks for s in stats), batches=sum(s.batches for s in stats),
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                torch_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--memory-check", action="store_true", help="sample CUDA allocations after collection")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeat-cell", type=int, default=1, help="cubic Si cells per side")
    parser.add_argument("--windows", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.repeat_cell, args.steps, args.repeats, *args.windows) < 1:
        parser.error("repeat-cell, windows, steps and repeats must be positive")
    cuda = args.device == "cuda"
    atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((args.repeat_cell,) * 3)
    model = load(args.model, device=args.device, precision="fp64", elements=[14])
    md = MD(model, ensemble=NVT(Langevin(0.02)), noise="hash", seed=962,
            timestep=0.5, log_interval=8, skin=1.0)
    print(json.dumps(dict(device=torch.cuda.get_device_name() if cuda else "cpu",
                          torch=torch.__version__, threads=torch.get_num_threads(),
                          steps=args.steps, repeats=args.repeats, atoms=len(atoms))))
    for n in args.windows:
        timings = {"packed": [], "separate": []}
        for packed in (False, True):
            run(md, atoms, n if packed else 1, 32, packed, cuda)
        errors = []
        for i in range(args.repeats):
            output = {}
            for packed in ((True, False) if i % 2 else (False, True)):
                name = "packed" if packed else "separate"
                metrics, output[name] = run(md, atoms, n, args.steps, packed, cuda)
                if args.memory_check and cuda:
                    metrics["live_before_gc_mib"] = torch.cuda.memory_allocated() / 2**20
                    gc.collect()
                    torch.cuda.synchronize()
                    metrics["live_after_gc_mib"] = torch.cuda.memory_allocated() / 2**20
                timings[name].append(metrics["seconds"])
                print(json.dumps(dict(n=n, mode=name, repeat=i, **metrics)), flush=True)
            for a, b in zip(output["packed"], output["separate"], strict=True):
                errors.append(np.max(np.abs(a.atoms.positions - b.atoms.positions)))
                for k in ("bias", "cv"):
                    np.testing.assert_allclose(a.log[k], b.log[k], atol=1e-9, rtol=0)
            if not max(errors) < 1e-9:
                raise RuntimeError(f"Position mismatch {max(errors)}")
        print(json.dumps(dict(n=n, max_final_position_error=float(max(errors)),
                              speedup=median(timings["separate"]) / median(timings["packed"]))))


if __name__ == "__main__":
    main()
