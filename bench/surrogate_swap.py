"""Block surrogate swaps with a corrected model energy against serial, prefetched and local swap MC (#794).

``SurrogateSwapMonteCarlo`` makes ``k`` cheap Metropolis swaps on a frozen shell pair surrogate, then accepts the
block's endpoint with the model energy and a correction. This measures what it buys per second on disordered CuNi:
cubic fcc Cu at 3.60 A repeated ``r`` times per axis, half the sites Ni, rattled 0.02 A with seed 3, at
``--temperature``.

Statistics: ``--chains`` independent chains, each from its own random occupation (seeds 0, 1, ...), with the first
quarter discarded. The serial chain is the same sampler with ``H = 0`` and one step per block, which is the serial
Metropolis kernel of ``SwapMonteCarlo`` (one model energy per attempt). For each method the integrated
autocorrelation time ``tau`` (Sokal's automatic window, c = 5, on the autocorrelation averaged over chains) of the
model energy and of the first-shell unlike-pair count is given in blocks (attempts for serial), with ``tau``'s
statistical error, and so are both means with their standard errors (every method samples the same distribution).

With ``--equilibrate N``, one serial chain of ``N`` attempts from a random occupation is run first, and every chain
then starts from its final configuration with its own seed (``--burn`` sets the discarded fraction): at 2,048 atoms
and above, chains from random starts do not relax within a practical run. Each row reports the means of the unlike
count over the first and second halves of the kept blocks, as a stationarity check.

Speed: the seconds per block (per attempt for serial) come from separate runs without observations: the surrogate
sampler's own run, and ``SwapMonteCarlo.run`` with ``prefetch=1``, ``prefetch="auto"`` and ``local=True`` for the serial
chain (all three make the serial chain's decisions, so they share its ``tau``). Effective samples per second are
``1 / (tau x seconds per block)``. The surrogate's fit (pilot energies plus the least-squares solve) is reported
apart, as a one-off cost. Each speed run is ``--timing`` attempts or blocks (default 10,000) after a warm-up, so a
run's fixed setup is a small part of it; the timings need an otherwise idle host. ``--retime OUT.json`` measures the
speeds again for a previous output's rows and recomputes the effective samples per second, keeping its chains.

    python -m bench.surrogate_swap MODEL.tmace --device cuda:0 --repeats 4 8 --k 1 4 16 \\
        --output bench/results/surrogate-swap.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np


def structure(repeat, seed=3):
    from ase.build import bulk

    at = bulk("Cu", "fcc", a=3.60, cubic=True).repeat(repeat)
    numbers = at.numbers.copy()
    numbers[np.random.default_rng(seed).permutation(len(at))[: len(at) // 2]] = 28
    at.numbers = numbers
    at.rattle(0.02, seed=seed)
    return at


class Zero:
    """H = 0: every surrogate step is accepted, so a one-step block is a serial Metropolis attempt on the model."""

    def energy(self, numbers):
        return 0.0

    def delta(self, numbers, i, j):
        return 0.0


def unlike_counter(at):
    from turbomace.md import ShellSurrogate

    shell = ShellSurrogate(at, shells=1)
    src, dst = shell.src, shell.dst
    return lambda numbers: int(np.count_nonzero(numbers[src] != numbers[dst])) // 2


def tau(chains, c=5.0):
    """Integrated autocorrelation time of the chains (rows, equal length) and its error, Sokal's window."""
    x = np.asarray(chains, dtype=float)
    x = x - x.mean(axis=1, keepdims=True)
    n = x.shape[1]
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:, :n].mean(axis=0)
    if acf[0] <= 0:
        return float("nan"), float("nan")
    rho = acf / acf[0]
    t = 1.0
    for w in range(1, n):
        t = 1 + 2 * rho[1:w + 1].sum()
        if w >= c * t:
            break
    error = t * np.sqrt(2 * (2 * w + 1) / (n * len(x)))
    return float(t), float(error)


def chains_of(mc, at, k, surrogate, temperature, blocks, chains, counter, common=None, burn_fraction=0.25):
    """``chains`` chains, each from its own random occupation, or with ``common`` (an equilibrated configuration)
    all from that one with their own seeds; the first ``burn_fraction`` of each is discarded."""
    energies, counts, info = [], [], dict(calls=0, accepted=0, returns=0, blocks=0)
    halves = []
    for c in range(chains):
        start = at.copy()
        if common is None:
            start.numbers = np.random.default_rng([c, 99]).permutation(at.numbers)
        else:
            start.numbers = common.numbers.copy()
        mc.seed = 1000 + c
        out = mc.run(start, temperature=temperature, blocks=blocks, steps=k, surrogate=surrogate, observe=counter)
        burn = int(blocks * burn_fraction)
        energies.append(out.energies[burn:])
        counts.append(np.array(out.observations[burn:]))
        for key in ("accepted", "returns"):
            info[key] += getattr(out, key)
        info["calls"] += out.model_calls - 1
        info["blocks"] += blocks
    te, te_err = tau(energies)
    tc, tc_err = tau(counts)
    half = len(counts[0]) // 2  # stationarity check: the two halves' means of the unlike count
    halves = [float(np.mean([x[:half] for x in counts])), float(np.mean([x[half:] for x in counts]))]

    def error(series, t):  # standard error of the mean: the spread within chains over the effective sample count
        x = np.asarray(series, dtype=float)
        return float(np.sqrt(np.mean(x.var(axis=1, ddof=1)) * t / x.size))

    return dict(tau_energy=te, tau_energy_error=te_err, tau_unlike=tc, tau_unlike_error=tc_err,
                call_fraction=info["calls"] / info["blocks"], acceptance=info["accepted"] / max(info["calls"], 1),
                mean_energy=float(np.mean(energies)), mean_energy_error=error(energies, te),
                mean_unlike=float(np.mean(counts)), mean_unlike_error=error(counts, tc), unlike_halves=halves)


def seconds_per_block(mc, at, k, surrogate, temperature, blocks):
    mc.seed = 7
    mc.run(at, temperature=temperature, blocks=max(4, blocks // 10), steps=k, surrogate=surrogate)  # warm-up
    t0 = time.perf_counter()
    mc.run(at, temperature=temperature, blocks=blocks, steps=k, surrogate=surrogate)
    return (time.perf_counter() - t0) / blocks


def seconds_per_attempt(model, at, temperature, attempts, **kw):
    from turbomace.md import SwapMonteCarlo

    SwapMonteCarlo(model, seed=6).run(at, temperature=temperature, swaps_per_cycle=max(8, attempts // 10), **kw)
    t0 = time.perf_counter()
    SwapMonteCarlo(model, seed=7).run(at, temperature=temperature, swaps_per_cycle=attempts, **kw)
    return (time.perf_counter() - t0) / attempts


SERIAL = {"serial": dict(prefetch=1), "prefetch auto": dict(prefetch="auto"), "local": dict(local=True)}


def _finish(group, n):
    """Effective samples per second and the gains over the serial row of one system size; prints the rows."""
    ref = next(r for r in group if r["method"] == "serial")
    for row in group:
        for obs in ("energy", "unlike"):
            row[f"ess_per_second_{obs}"] = 1 / (row[f"tau_{obs}"] * row["seconds_per_block"])
            row[f"gain_{obs}"] = row[f"ess_per_second_{obs}"] / ref[f"ess_per_second_{obs}"]
        print(f"{n:5d} {row['method']:13s} k={row['k']:2d} {1e3 * row['seconds_per_block']:7.3f} ms/block "
              f"calls/block {row['call_fraction']:.3f} acc {row['acceptance']:.3f} tau E {row['tau_energy']:8.1f}"
              f"±{row['tau_energy_error']:.1f} unlike {row['tau_unlike']:8.1f}±{row['tau_unlike_error']:.1f} "
              f"gain E {row['gain_energy']:5.2f} unlike {row['gain_unlike']:5.2f} | <E>/atom "
              f"{row['mean_energy'] / n:.5f} <unlike> {row['mean_unlike']:.1f}"
              f"±{row['mean_unlike_error']:.1f} halves {row['unlike_halves'][0]:.1f} / "
              f"{row['unlike_halves'][1]:.1f}", flush=True)
    return group


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="a .tmace file (#794 used MACE-OMAT-0 medium)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", default="fp64")
    parser.add_argument("--repeats", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--k", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=16000, help="serial attempts per chain")
    parser.add_argument("--blocks", type=int, default=4000, help="surrogate blocks per chain")
    parser.add_argument("--samples", type=int, default=64, help="pilot energies for the surrogate fit")
    parser.add_argument("--equilibrate", type=int, default=0,
                        help="serial attempts from one random occupation; every chain then starts from the result "
                             "(default 0: each chain from its own random occupation)")
    parser.add_argument("--burn", type=float, default=0.25, help="fraction of each chain discarded")
    parser.add_argument("--timing", type=int, default=10000,
                        help="attempts (serial) or blocks (surrogate) of each speed measurement, after a warm-up")
    parser.add_argument("--retime", help="a previous --output: measure the speeds again for its rows and recompute "
                                         "effective samples per second, keeping its chain statistics")
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    import torch
    import turbomace
    from turbomace.md import SurrogateSwapMonteCarlo

    model = turbomace.load(args.model, device=args.device, precision=args.precision)
    rows = []
    if args.retime:
        with open(args.retime) as f:
            old = json.load(f)["rows"]
        args.repeats = sorted({round((r["atoms"] / 4) ** (1 / 3)) for r in old})
        args.k = sorted({r["k"] for r in old if r["method"] == "surrogate"})
    for repeat in args.repeats:
        at = structure(repeat)
        counter = unlike_counter(at)
        mc = SurrogateSwapMonteCarlo(model)
        fit = mc.fit(at, samples=args.samples)
        print(f"{len(at)} atoms: surrogate fit {fit.seconds:.2f} s on {fit.samples} pilot energies, rmse "
              f"{1e3 * fit.rmse / len(at):.3f} meV/atom", flush=True)
        if args.retime:
            group = [dict(r) for r in old if r["atoms"] == len(at)]
            for row in group:
                if row["method"] == "surrogate":
                    row["seconds_per_block"] = seconds_per_block(mc, at, row["k"], fit.surrogate, row["temperature"],
                                                                 args.timing)
                else:
                    row["seconds_per_block"] = seconds_per_attempt(model, at, row["temperature"], args.timing,
                                                                   **SERIAL[row["method"]])
                row["timing"] = args.timing
            rows += _finish(group, len(at))
            continue
        common, equilibrate_s = None, 0.0
        if args.equilibrate:
            start = at.copy()
            start.numbers = np.random.default_rng([0, 99]).permutation(at.numbers)
            mc.seed = 99
            t0 = time.perf_counter()
            eq = mc.run(start, temperature=args.temperature, blocks=args.equilibrate, steps=1, surrogate=Zero(),
                        observe=counter)
            equilibrate_s = time.perf_counter() - t0
            common = eq.atoms
            obs = np.asarray(eq.observations, dtype=float)
            tenth = max(1, len(obs) // 10)
            print(f"{len(at)} atoms: equilibrated by {args.equilibrate} serial attempts in {equilibrate_s:.0f} s; "
                  f"unlike count {obs[0]:.0f} -> mean of last tenth {obs[-tenth:].mean():.1f} "
                  f"(second-last tenth {obs[-2 * tenth:-tenth].mean():.1f})", flush=True)
        chain_kw = dict(common=common, burn_fraction=args.burn)
        serial = chains_of(mc, at, 1, Zero(), args.temperature, args.attempts, args.chains, counter, **chain_kw)
        base = dict(atoms=len(at), temperature=args.temperature, chains=args.chains,
                    start="equilibrated" if common is not None else "random", equilibrate_attempts=args.equilibrate,
                    equilibrate_seconds=equilibrate_s)
        group = []
        for name, kw in SERIAL.items():
            sec = seconds_per_attempt(model, at, args.temperature, args.timing, **kw)
            group.append(dict(base, method=name, k=1, seconds_per_block=sec, **serial, fit_seconds=0.0,
                              timing=args.timing))
        for k in args.k:
            stats = chains_of(mc, at, k, fit.surrogate, args.temperature, args.blocks, args.chains, counter, **chain_kw)
            sec = seconds_per_block(mc, at, k, fit.surrogate, args.temperature, args.timing)
            group.append(dict(base, method="surrogate", k=k, seconds_per_block=sec, **stats, fit_seconds=fit.seconds,
                              fit_rmse=fit.rmse, fit_samples=fit.samples, timing=args.timing))
        rows += _finish(group, len(at))
    meta = dict(model=args.model, device=args.device, precision=args.precision, host=platform.node(),
                timing=args.timing, retimed_from=args.retime,
                torch=torch.__version__, gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else
                platform.processor())
    if args.output:
        with open(args.output, "w") as f:
            json.dump(dict(meta=meta, rows=rows), f, indent=1)
    return rows


if __name__ == "__main__":
    main()
