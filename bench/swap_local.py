"""Swap Monte Carlo with local site-energy changes against full evaluations, by cell size (#774).

``SwapMonteCarlo.run(local=True)`` evaluates each swap's energy change on a patch of the cached graph: the site
energies within two message-passing hops of either swapped site, from the receiver rows within three hops and their
senders. This times complete runs of each mode on the structure of #774: cubic fcc Cu at 3.60 A repeated ``r`` times
per axis (``4 r^3`` atoms), rattled by 0.03 A with seed 3, the first ``--ni`` of the sites of
``default_rng(23).permutation`` set to Ni, one walker at ``--temperature``, no dynamics.

Each timed run makes ``--attempts`` attempts and includes everything ``run`` does: the initial energy, the local
cache (graph, site energies, adjacency), the proposals, accepted moves and their bookkeeping, and the final full
energy. The rows give the median ms per attempt over ``--rounds`` rounds (seeds 342, 343, ...; the mode order alternates
between rounds, after one warm-up round), the acceptance, whether every final position and acceptance count matched
the full path with the same seed and the largest final-energy difference from it. Each round also runs a quarter of
the attempts, which splits a run's time into a fixed part (the energies and the cache) and a marginal cost per
attempt. Also given: one full energy and one cache build timed apart, the median patch as a fraction of the cell,
the cache's host memory and, on CUDA, the peak device memory of a run.

    python -m bench.swap_local MODEL.tmace --device cuda:0 --precision fp64 fp32 --repeats 8 11 14 17 22 \\
        --prefetch 1 auto --output bench/results/swap-local.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np


def structure(repeat, ni):
    from ase.build import bulk

    at = bulk("Cu", "fcc", a=3.60, cubic=True).repeat(repeat)
    numbers = at.numbers.copy()
    numbers[np.random.default_rng(23).permutation(len(at))[: round(ni * len(at))]] = 28
    at.numbers = numbers
    at.rattle(0.03, seed=3)
    return at


def one(model, at, local, prefetch, temperature, attempts, seed):
    from turbomace.md import SwapMonteCarlo

    mc = SwapMonteCarlo(model, seed=seed)
    t0 = time.perf_counter()
    out = mc.run(at, temperature=temperature, swaps_per_cycle=attempts, prefetch=prefetch, local=local)
    return dict(wall=time.perf_counter() - t0, accepted=out.accepted, energy=out.energy,
                positions=out.atoms.positions.copy())


def setup_costs(model, at, samples=24):
    from turbomace.md.swap import _local_layers, _Sites

    t0 = time.perf_counter()
    model.compute([at], forces=False, stress=False)
    t1 = time.perf_counter()
    sites = _Sites(model, at, _local_layers(model))
    t2 = time.perf_counter()
    rng = np.random.default_rng(0)
    sizes = [len(sites.patch(*map(int, rng.choice(len(at), 2, replace=False)))[0]) / len(at) for _ in range(samples)]
    cache = sum(v.nbytes for v in vars(sites).values() if isinstance(v, np.ndarray))
    return dict(full_ms=1e3 * (t1 - t0), cache_ms=1e3 * (t2 - t1), patch_fraction=statistics.median(sizes),
                cache_mib=cache / 2**20)


def measure(model, at, prefetch, temperature, attempts, rounds, peak=None):
    modes, short = [False, True], max(1, attempts // 4)
    for local in modes:  # warm-up round
        one(model, at, local, prefetch, temperature, short, 341)
    runs = {m: [] for m in modes}
    for r in range(rounds):
        for local in (modes if r % 2 == 0 else modes[::-1]):
            runs[local].append((one(model, at, local, prefetch, temperature, attempts, 342 + r),
                                one(model, at, local, prefetch, temperature, short, 342 + r)))
    rows = []
    for local in modes:
        long_ = statistics.median(x["wall"] for x, _ in runs[local])
        short_ = statistics.median(y["wall"] for _, y in runs[local])
        marginal = (long_ - short_) / (attempts - short)
        same = all(np.array_equal(x["positions"], y["positions"]) and x["accepted"] == y["accepted"]
                   for (x, _), (y, _) in zip(runs[local], runs[False]))
        difference = max(abs(x["energy"] - y["energy"]) for (x, _), (y, _) in zip(runs[local], runs[False]))
        rows.append(dict(atoms=len(at), local=local, prefetch=prefetch, temperature=temperature, attempts=attempts,
                         rounds=rounds, ms_per_attempt=1e3 * long_ / attempts, marginal_ms=1e3 * marginal,
                         fixed_ms=1e3 * (long_ - attempts * marginal),
                         acceptance=sum(x["accepted"] for x, _ in runs[local]) / (attempts * rounds),
                         matches_full=same, energy_difference=difference))
    if peak is not None:
        for row in rows:
            peak(reset=True)
            one(model, at, row["local"], prefetch, temperature, attempts, 342)
            row["peak_torch_mib"] = peak()
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="a .tmace file (#774 used MACE-OMAT-0 medium)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", nargs="+", default=["fp64"])
    parser.add_argument("--repeats", nargs="+", type=int, default=[8, 11, 14, 17])
    parser.add_argument("--ni", type=float, default=0.5, help="fraction of Ni sites (default 0.5)")
    parser.add_argument("--temperature", type=float, default=1000.0)
    parser.add_argument("--prefetch", nargs="+", type=lambda v: v if v == "auto" else int(v), default=[1])
    parser.add_argument("--attempts", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    import torch
    import turbomace

    def peak(reset=False):
        if reset:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            return None
        return torch.cuda.max_memory_allocated() / 2**20

    peak = peak if args.device.startswith("cuda") else None
    rows = []
    for precision in args.precision:
        model = turbomace.load(args.model, device=args.device, precision=precision)
        for repeat in args.repeats:
            at = structure(repeat, args.ni)
            costs = setup_costs(model, at)
            for prefetch in args.prefetch:
                for row in measure(model, at, prefetch, args.temperature, args.attempts, args.rounds, peak):
                    row.update(costs, precision=precision, ni=args.ni)
                    rows.append(row)
                full, local = rows[-2], rows[-1]
                memory = f", peak {full['peak_torch_mib']:.0f} / {local['peak_torch_mib']:.0f} MiB" if peak else ""
                print(f"{precision} {len(at):6d} atoms k={prefetch!s:>4} per attempt: full "
                      f"{full['ms_per_attempt']:7.2f} "
                      f"local {local['ms_per_attempt']:7.2f} ms; marginal {full['marginal_ms']:7.2f} / "
                      f"{local['marginal_ms']:7.2f} ms (x{full['marginal_ms'] / local['marginal_ms']:.2f}); fixed "
                      f"{full['fixed_ms']:.0f} / {local['fixed_ms']:.0f} ms; p {local['acceptance']:.3f} same "
                      f"{local['matches_full']} dE {local['energy_difference']:.1e} | patch "
                      f"{100 * costs['patch_fraction']:.0f}%, cache {costs['cache_mib']:.0f} MiB{memory}", flush=True)
    meta = dict(model=args.model, device=args.device, host=platform.node(), torch=torch.__version__,
                turbomace=getattr(turbomace, "__version__", "?"), threads=torch.get_num_threads(),
                gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else platform.processor())
    if args.output:
        with open(args.output, "w") as f:
            json.dump(dict(meta=meta, rows=rows), f, indent=1)
    return rows


if __name__ == "__main__":
    main()
