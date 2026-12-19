"""Swap Monte Carlo with prefetched rejection paths against one proposal per call (#793).

``SwapMonteCarlo.run(prefetch=k)`` evaluates up to ``k`` proposals per walker in one model call, speculating that
the earlier ones are rejected, and consumes them in order up to the first acceptance. This times it on the four
cases of #793 (one walker unless ``--walkers`` says otherwise, no dynamics):

* ``nacl8``: rocksalt NaCl at 5.64 A, the cubic cell (8 atoms), 300 K, no move is downhill;
* ``nacl64``: the same cell repeated twice per axis with atoms 1 and 2 exchanged (an antisite pair), 600 K;
* ``cuni32-cold`` and ``cuni32-hot``: cubic fcc Cu at 3.60 A repeated twice per axis, the first 16 sites of
  ``default_rng(5).permutation(32)`` set to Ni, at 50 K and 2000 K.

Each structure is rattled by 0.03 A with seed 3. Each timed run makes ``--attempts`` swap attempts per walker,
including the initial energy, copying, stream bookkeeping and discarded candidates. The rows give the median ms per
consumed attempt over ``--rounds`` rounds (seeds 342, 343, ...; the order of ``k`` alternates between rounds, after one
warm-up round), the candidate energies evaluated per consumed attempt (1 is no waste), the model calls, the
acceptance, the measured mean block (consumed attempts per call) against ``(1 - (1 - p)^k) / p`` at the measured
acceptance ``p``, and whether every final position and acceptance count matched ``k = 1`` with the same seed.
``k = auto`` is the sampler's own choice of ``k``.

``--walkers W`` packs ``W`` independent walkers into each call instead (the alternative to prefetching that #793 asks
to compare). Its rows are per consumed attempt over all walkers.

    python -m bench.swap_prefetch MODEL.tmace --device cuda:0 --precision fp32 fp64 --k 1 2 4 8 16 auto \\
        --walkers 1 8 --output bench/results/swap-prefetch.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np

CASES = {"nacl8": 300.0, "nacl64": 600.0, "cuni32-cold": 50.0, "cuni32-hot": 2000.0}


def structure(case):
    from ase.build import bulk

    if case.startswith("nacl"):
        at = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
        if case == "nacl64":
            at = at.repeat(2)
            at.positions[[1, 2]] = at.positions[[2, 1]]
    else:
        at = bulk("Cu", "fcc", a=3.60, cubic=True).repeat(2)
        numbers = at.numbers.copy()
        numbers[np.random.default_rng(5).permutation(32)[:16]] = 28
        at.numbers = numbers
    at.rattle(0.03, seed=3)
    return at


class Counting:
    """The model, with its energy calls and candidate structures counted."""

    def __init__(self, model):
        self.model, self.calls, self.structures = model, 0, 0

    def compute(self, structures, **kwargs):
        self.calls += 1
        self.structures += len(structures)
        return self.model.compute(structures, **kwargs)


def one(model, case, k, walkers, attempts, seed):
    from turbomace.md import SwapMonteCarlo

    at = structure(case)
    counting = Counting(model)
    mc = SwapMonteCarlo(counting, seed=seed)
    t0 = time.perf_counter()
    out = mc.run([at] * walkers, temperature=CASES[case], swaps_per_cycle=attempts, prefetch=k)
    wall = time.perf_counter() - t0
    accepted = sum(r.accepted for r in out)
    return dict(wall=wall, accepted=accepted, calls=counting.calls, structures=counting.structures,
                final=[(r.atoms.positions.copy(), r.accepted) for r in out])


def measure(model, case, ks, walkers, attempts, rounds, peak=None):
    for k in ks:  # warm-up round (compilation, allocator)
        one(model, case, k, walkers, min(attempts, 16), 341)
    runs = {k: [] for k in ks}
    for r in range(rounds):
        for k in (ks if r % 2 == 0 else ks[::-1]):
            runs[k].append(one(model, case, k, walkers, attempts, 342 + r))
    consumed = walkers * attempts
    rows = []
    for k in ks:
        p = sum(x["accepted"] for x in runs[k]) / (consumed * rounds)
        calls = statistics.mean(x["calls"] - 1 for x in runs[k])  # less the initial energy call
        same = all(np.array_equal(a[0], b[0]) and a[1] == b[1] for x, y in zip(runs[k], runs[ks[0]])
                   for a, b in zip(x["final"], y["final"]))
        rows.append(dict(case=case, temperature=CASES[case], k=k, walkers=walkers, attempts=attempts,
                         ms_per_attempt=1e3 * statistics.median(x["wall"] for x in runs[k]) / consumed,
                         candidates_per_attempt=statistics.mean(x["structures"] - walkers for x in runs[k]) / consumed,
                         calls=calls, acceptance=p, block=attempts / calls if walkers == 1 else None,
                         block_model=None if k == "auto" else (1 - (1 - p) ** k) / p if p > 0 else float(k),
                         matches_first=same, rounds=rounds))
    if peak is not None:  # one untimed run per k for its peak device memory
        for row in rows:
            peak(reset=True)
            one(model, case, row["k"], walkers, attempts, 342)
            row["peak_torch_mib"] = peak()
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="a .tmace file (#793 used MACE-OMAT-0 medium)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", nargs="+", default=["fp32", "fp64"])
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--k", nargs="+", type=lambda v: v if v == "auto" else int(v),
                        default=[1, 2, 4, 8, 16, "auto"])
    parser.add_argument("--walkers", nargs="+", type=int, default=[1])
    parser.add_argument("--attempts", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=4)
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
        for case in args.cases:
            for w in args.walkers:
                ks = args.k if w == 1 else [1]
                for row in measure(model, case, ks, w, args.attempts, args.rounds, peak):
                    row["precision"] = precision
                    rows.append(row)
                    print(f"{precision} {case:12s} W={w:2d} k={row['k']!s:>4} {row['ms_per_attempt']:7.3f} ms/attempt "
                          f"cand/att {row['candidates_per_attempt']:5.2f} p {row['acceptance']:.3f} "
                          f"block {row['block'] or 0:5.2f} model {row['block_model'] or 0:5.2f} "
                          f"same-as-k1 {row['matches_first']}", flush=True)
    meta = dict(model=args.model, device=args.device, host=platform.node(), torch=torch.__version__,
                turbomace=getattr(turbomace, "__version__", "?"),
                gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else platform.processor())
    if args.output:
        with open(args.output, "w") as f:
            json.dump(dict(meta=meta, rows=rows), f, indent=1)
    return rows


if __name__ == "__main__":
    main()
