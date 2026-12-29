"""Block surrogate swaps with a corrected model energy against serial, prefetched and local swap MC (#794).

``SurrogateSwapMonteCarlo`` makes ``k`` cheap Metropolis swaps on a frozen shell pair surrogate, then accepts the
block's endpoint with the model energy and a correction. This measures what it buys per second on disordered CuNi:
cubic fcc Cu at 3.60 A repeated ``r`` times per axis, half the sites Ni, rattled 0.02 A with seed 3, at
``--temperature``.

Statistics: ``--chains`` independent chains, each from its own random occupation (seeds 0, 1, ...), with the first
quarter discarded. The serial chain is the same sampler with ``H = 0`` and one step per block, which is the serial
Metropolis kernel of ``SwapMonteCarlo`` (one model energy per attempt). For each method the integrated
autocorrelation time ``tau`` (Sokal's automatic window, c = 5, on the autocorrelation averaged over chains) of the
model energy, of the first-shell unlike-pair count and of the long-wave amplitude (:func:`long_wave`, the box's
longest concentration wave, through which clustering coarsens) is given in blocks (attempts for serial), with
``tau``'s statistical error, and so are the means with their standard errors (every method samples the same
distribution). A missing window or zero variance gives NaN (null in JSON).

With ``--equilibrate N``, one serial chain of ``N`` attempts from a random occupation is run first, and every chain
then starts from its final configuration with its own seed (``--burn`` sets the discarded fraction): at 2,048 atoms
and above, chains from random starts do not relax within a practical run. ``--independent`` equilibrates one start per
chain, each from its own random occupation, and every method's chain ``c`` starts from start ``c``. Each row reports
the means of the unlike count and of the long wave over the first and second halves of the kept blocks, as a
stationarity check.

Use ``--batch-chains`` to submit independent chains in a single batch, with separate seeds and the same pilot.
Each width uses the same correlation times. Inspect the split R-hat and halves before using the rates for
production planning. Between-chain scatter contributes a floor to the standard errors of the means. Pass
``--max-rhat 1.05`` to withhold rates without independent starts and usable diagnostics for all three observables.

``--region-radii`` adds one-pair and fitted blocks in separated spheres, timed one chain at a time. Each sampled
block counts once, even if only some regions changed. Every ``--global-interval`` blocks the whole cell is one
region. Use ``--region-eval both`` on CPU for full evaluations and stored message sums.
With ``--region-gaps``, also try closer spheres, correcting overlapping model reaches in groups.

Speed: the seconds per block (per attempt for serial) come from separate runs without observations: the surrogate
sampler's own run, and ``SwapMonteCarlo.run`` with ``prefetch=1``, ``prefetch="auto"`` and ``local=True`` for the serial
chain (all three make the serial chain's decisions, so they share its ``tau``). Effective samples per second are
``1 / (tau x seconds per block)``. The surrogate's fit (pilot energies plus the least-squares solve) is reported
apart, as a one-off cost. Each speed run is ``--timing`` attempts or blocks (default 10,000) after a warm-up, so a
run's fixed setup is a small part of it; the timings need an otherwise idle host. ``--retime OUT.json`` measures the
speeds again for a previous output's rows and recomputes the effective samples per second, keeping its chains.
Timings use the same starting occupations as those chains, first chain only for one walker. Older JSON files
without saved starts keep their original timing scheme (the same fixed disordered occupation for all walkers).

    python -m bench.surrogate_swap MODEL.tmace --device cuda:0 --repeats 4 8 --k 1 4 16 \\
        --output bench/results/surrogate-swap.json
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from itertools import product
import json
from pathlib import Path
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


def long_wave(at):
    """The box's longest concentration wave: ``|sum_i s_i exp(i k . r_i)|^2 / N`` with ``s = +-1`` by species, averaged
    over the three smallest nonzero wave vectors of the cell (one per axis). Clustering coarsens through it, so it is
    the slowest mode a chain of this cell can show."""
    phases = np.exp(2j * np.pi * at.get_scaled_positions(wrap=True))  # [N, 3]
    first = at.numbers.max()

    def value(numbers):
        s = np.where(numbers == first, 1.0, -1.0)
        return float(np.mean(np.abs(s @ phases) ** 2) / len(s))

    return value


def observer(at):
    """Per block: the first-shell unlike-pair count and the long-wave amplitude :func:`long_wave`."""
    unlike, wave = unlike_counter(at), long_wave(at)
    return lambda numbers: (unlike(numbers), wave(numbers))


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
    else:  # no window: the chains are too short for this observable
        return float("nan"), float("nan")
    if t <= 0:
        return float('nan'), float('nan')
    error = t * np.sqrt(2 * (2 * w + 1) / (n * len(x)))
    return float(t), float(error)


def split_rhat(chains):
    """Classical split R-hat. Report between-start or within-chain drift even when the within-chain tau is small."""
    x = np.asarray(chains, dtype=float)
    n = x.shape[1] // 2
    if n < 2:
        return float("nan")
    half = np.concatenate([x[:, :n], x[:, -n:]])
    within = half.var(axis=1, ddof=1).mean()
    if within <= 0:
        return float("nan")
    return float(np.sqrt((n - 1) / n + half.mean(axis=1).var(ddof=1) / within))


def _chain_starts(at, chains, common):
    starts = []
    for c in range(chains):
        start = at.copy()
        if common is None:
            start.numbers = np.random.default_rng([c, 99]).permutation(at.numbers)
        else:
            start.numbers = (common[c] if isinstance(common, list) else common).numbers.copy()
        starts.append(start)
    return starts


def chains_of(mc, at, k, surrogate, temperature, blocks, chains, counter, common=None, burn_fraction=0.25,
              batched=False, region=None):
    """``chains`` chains, each from its own random occupation, or with ``common`` (an equilibrated configuration, or a
    list of one per chain) from that with their own seeds; the first ``burn_fraction`` of each is discarded."""
    energies, counts, waves, info = [], [], [], dict(calls=0, accepted=0, returns=0, blocks=0)
    starts = _chain_starts(at, chains, common)
    args = dict(temperature=temperature, blocks=blocks, steps=k, surrogate=surrogate, observe=counter)
    mc.seed = 1000
    if region:
        if batched:
            raise ValueError("regional blocks use one structure per call")
        args.update(region)
    if batched:
        results = mc.run_many(starts, **args)
    else:
        results = []
        for c, start in enumerate(starts):
            mc.seed = 1000 + c
            results.append(mc.run(start, **args))
    burn = int(blocks * burn_fraction)
    for out in results:
        energies.append(out.energies[burn:])
        observed = np.asarray(out.observations[burn:], dtype=float)
        counts.append(observed[:, 0])
        waves.append(observed[:, 1])
        for key in ("accepted", "returns"):
            info[key] += getattr(out, key)
        info["calls"] += out.model_calls - 1
        info["blocks"] += blocks
    te, te_err = tau(energies)
    tc, tc_err = tau(counts)
    tw, tw_err = tau(waves)
    half = len(counts[0]) // 2  # stationarity check: the two halves' means of the unlike count
    halves = [float(np.mean([x[:half] for x in counts])), float(np.mean([x[half:] for x in counts]))]

    def error(series, t):
        x = np.asarray(series, dtype=float)
        within = float(np.sqrt(np.mean(x.var(axis=1, ddof=1)) * t / x.size)) if t > 0 else float("nan")
        if len(x) == 1 or not np.isfinite(within):
            return within
        return max(within, float(x.mean(1).std(ddof=1) / np.sqrt(len(x))))

    extra = {}
    if region:
        # The global block counts as one proposal region. Null proposals and
        # mixed accept/reject outcomes all contribute just one observation.
        global_blocks = chains * (blocks // region["global_interval"])
        attempts = sum(r.region_attempts for r in results)
        proposals = sum(r.region_proposals for r in results)
        kept = sum(r.region_accepted for r in results)
        corrections = sum(r.correction_groups for r in results)
        changed = sum(r.changed_sites for r in results)
        regional = blocks * chains - global_blocks
        extra = dict(global_blocks=global_blocks, regional_blocks=regional, region_attempts=attempts,
                     regions_per_local_block=(attempts - global_blocks) / regional if regional else None,
                     region_proposals=proposals, region_accepted=kept, region_acceptance=kept / proposals if proposals else None,
                     correction_groups=corrections, max_group_size=max(r.max_group_size for r in results),
                     regions_per_correction=proposals / corrections if corrections else None,
                     changed_sites=changed, changed_per_block=changed / info["blocks"],
                     block_returns=info["returns"], block_accepted=info["accepted"])
    return dict(**extra, rhat_energy=split_rhat(energies), rhat_unlike=split_rhat(counts), rhat_wave=split_rhat(waves),
                tau_energy=te, tau_energy_error=te_err, tau_unlike=tc, tau_unlike_error=tc_err,
                tau_wave=tw, tau_wave_error=tw_err,
                call_fraction=info["calls"] / info["blocks"], acceptance=info["accepted"] / max(info["calls"], 1),
                mean_energy=float(np.mean(energies)), mean_energy_error=error(energies, te),
                mean_unlike=float(np.mean(counts)), mean_unlike_error=error(counts, tc), unlike_halves=halves,
                mean_wave=float(np.mean(waves)), mean_wave_error=error(waves, tw),
                wave_halves=[float(np.mean([x[:half] for x in waves])), float(np.mean([x[half:] for x in waves]))])


def _timing_atoms(at, walkers):
    if not isinstance(at, list):
        return [at] * walkers
    if len(at) < walkers:
        raise ValueError("too few timing starts")
    return at[:walkers]


def _restore_starts(at, numbers):
    """Only occupations vary between chains. Validate that the stored starts have the right composition."""
    result = []
    for z in numbers:
        if not np.array_equal(np.sort(z), np.sort(at.numbers)):
            raise ValueError("invalid occupation in saved timing starts")
        start = at.copy()
        start.numbers = z
        result.append(start)
    return result


def seconds_per_block(mc, at, k, surrogate, temperature, blocks, walkers=1, region=None):
    atoms = _timing_atoms(at, walkers)
    mc.seed = 7

    def run(count):
        args = dict(temperature=temperature, blocks=count, steps=k, surrogate=surrogate)
        if region:
            if walkers != 1:
                raise ValueError("regional blocks use one structure per call")
            args.update(region)
        if walkers == 1:
            return mc.run(atoms[0], **args)
        return mc.run_many(atoms, **args)

    run(max(4, blocks // 10))
    t0 = time.perf_counter()
    run(blocks)
    return (time.perf_counter() - t0) / (blocks * walkers)


def seconds_per_attempt(model, at, temperature, attempts, walkers=1, **kw):
    from turbomace.md import SwapMonteCarlo

    atoms = _timing_atoms(at, walkers)
    if walkers == 1:
        atoms = atoms[0]
    SwapMonteCarlo(model, seed=6).run(atoms, temperature=temperature, swaps_per_cycle=max(8, attempts // 10), **kw)
    t0 = time.perf_counter()
    SwapMonteCarlo(model, seed=7).run(atoms, temperature=temperature, swaps_per_cycle=attempts, **kw)
    return (time.perf_counter() - t0) / (attempts * walkers)


class _FixedEnergyCache:
    """Energy-only control for a single fixed CuNi geometry. Discard the cache between timing runs."""

    def __init__(self, model, at, capacity):
        self.model, self.geometry = model, at.copy()
        self.capacity = capacity
        self.entries = OrderedDict()
        self.requested = self.evaluated = 0

    def compute(self, structures, *, forces, stress, **kwargs):
        if forces or stress:
            raise ValueError("the occupation cache only stores energies")
        self.requested += len(structures)
        keys, energies, todo = [], {}, {}
        for at in structures:
            if (not np.array_equal(at.positions, self.geometry.positions)
                    or not np.array_equal(at.cell.array, self.geometry.cell.array)
                    or not np.array_equal(at.pbc, self.geometry.pbc)):
                raise ValueError("the occupation cache requires fixed sites")
            key = at.numbers.tobytes()
            keys.append(key)
            if key in self.entries:
                energies[key] = self.entries[key]
            else:
                todo[key] = at
        if todo:
            result = self.model.compute(list(todo.values()), forces=False, stress=False, **kwargs)
            values = np.asarray(result["energy"], dtype=float).reshape(-1)
            if values.shape != (len(todo),) or not np.isfinite(values).all():
                raise ValueError("the occupation cache needs one finite energy per configuration")
            self.evaluated += len(todo)
            energies.update(zip(todo, values))
        for key in keys:
            self.entries[key] = energies[key]
            self.entries.move_to_end(key)
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)
        return {"energy": np.array([energies[key] for key in keys])}


def time_cache(model, at, temperature, attempts, walkers, capacity):
    from turbomace.md import SurrogateSwapMonteCarlo

    atoms = _timing_atoms(at, walkers)

    def run(n, seed):
        control = _FixedEnergyCache(model, atoms[0], capacity)
        mc = SurrogateSwapMonteCarlo(control, seed=seed)
        mc.run_many(atoms, temperature=temperature, blocks=n, steps=1, surrogate=Zero())
        return control

    run(max(4, attempts // 10), 6)
    start = time.perf_counter()
    cache = run(attempts, 7)
    return dict(seconds_per_block=(time.perf_counter() - start) / (attempts * walkers), cache_capacity=capacity,
                cache_evaluations=cache.evaluated, cache_requests=cache.requested, cache_entries=len(cache.entries))


SERIAL = {"serial": dict(prefetch=1), "prefetch auto": dict(prefetch="auto"), "local": dict(local=True)}


def _single_pair_control(at):
    """A zero-energy frozen surrogate proposes a single random pair per region, including like pairs."""
    from turbomace.md import ShellSurrogate

    t0 = time.perf_counter()
    shell = ShellSurrogate(at)
    return shell, time.perf_counter() - t0


def _regional_rows(args, base, mc, at, timing_at, common, counter, fit):
    if not args.region_radii:
        return
    zero, overhead = _single_pair_control(at)
    variants = [("region pairs", 1, zero, overhead, 0, None)]
    variants.extend(("region fit", k, fit.surrogate, fit.seconds, fit.samples, fit.rmse) for k in args.k)
    for radius, gap in product(args.region_radii, [None, *args.region_gaps]):
        for local in ([False, True] if args.region_eval == "both" else [args.region_eval == "sums"]):
            region = dict(region_radius=radius, region_gap=gap, global_interval=args.global_interval, local=local)
            for method, k, surrogate, cost, samples, rmse in variants:
                stats = chains_of(mc, at, k, surrogate, args.temperature, args.blocks, args.chains, counter,
                                  common=common, burn_fraction=args.burn, region=region)
                sec = seconds_per_block(mc, timing_at, k, surrogate, args.temperature, args.timing, region=region)
                yield dict(base, method=method, k=k, seconds_per_block=sec, **stats, fit_seconds=cost,
                           fit_rmse=rmse, fit_samples=samples, walkers=1, timing=args.timing, **region)


def _reasons(row, limit):
    """Diagnostic exclusions, not a test that the retained samples have equilibrated."""
    if limit is None:
        return []
    reasons = []
    if row.get("chains", 0) < 2 or row.get("start") not in ("random", "equilibrated, independent"):
        reasons.append("need independent starts")
    for obs in ("energy", "unlike", "wave"):
        if not 0 < row.get(f"rhat_{obs}", float("nan")) <= limit:
            reasons.append(f"rhat_{obs}")
        if not 0 < row.get(f"tau_{obs}", float("nan")) < np.inf:
            reasons.append(f"tau_{obs}")
    return reasons


def _finish(group, n, max_rhat=None):
    """Effective samples per second and the gains over the serial row of one system size; prints the rows."""
    for row in group:  # read missing estimates from strict JSON as floats for arithmetic and formatting
        for key, value in row.items():
            if value is None and key.startswith(("tau_", "rhat_", "mean_")):
                row[key] = float("nan")
    ref = next(r for r in group if r["method"] == "serial" and r.get("walkers", 1) == 1)
    serial_failed = bool(_reasons(ref, max_rhat))
    for row in group:
        reasons = _reasons(row, max_rhat)
        if max_rhat is not None:
            row.update(rate_exclusions=reasons, reference_excluded=serial_failed)
        for obs in ("energy", "unlike", "wave"):
            if f"tau_{obs}" not in row:  # outputs from before the long-wave observable
                continue
            t = row[f"tau_{obs}"]
            rate = 1. / (t * row["seconds_per_block"]) if t > 0 and not reasons else float("nan")
            baseline = ref.get(f"tau_{obs}", float("nan")) * ref["seconds_per_block"]
            gain = rate * baseline if baseline > 0 and not serial_failed else float("nan")
            row[f"ess_per_second_{obs}"] = rate
            row[f"ess_per_second_error_{obs}"] = rate * row[f"tau_{obs}_error"] / t if t > 0 else float("nan")
            row[f"gain_{obs}"] = gain
            # Total wall time at which the faster arm catches up to serial after paying its one-off pilot.
            row[f"break_even_s_{obs}"] = row["fit_seconds"] / (1 - 1 / gain) if gain > 1 else None
        name = row["method"]
        if "region_radius" in row:
            path = "sums" if row["local"] else "full"
            name += f" {row['region_radius']:g} A {path}"
            if row.get("region_gap") is not None:
                name += f" gap {row['region_gap']:g} A"
        if reasons:
            print(f"{n:5d} {name} k={row['k']} rate withheld ({', '.join(reasons)})", flush=True)
        print(f"{n:5d} {name:13s} walkers={row.get('walkers', 1)} k={row['k']:2d} {1e3 * row['seconds_per_block']:7.3f} ms/block "
              f"calls/block {row['call_fraction']:.3f} acc {row['acceptance']:.3f} tau E {row['tau_energy']:8.1f}"
              f"±{row['tau_energy_error']:.1f} unlike {row['tau_unlike']:8.1f}±{row['tau_unlike_error']:.1f} "
              f"gain E {row['gain_energy']:5.2f} unlike {row['gain_unlike']:5.2f} | <E>/atom "
              f"{row['mean_energy'] / n:.5f} <unlike> {row['mean_unlike']:.1f}"
              f"±{row['mean_unlike_error']:.1f} halves {row['unlike_halves'][0]:.1f} / "
              f"{row['unlike_halves'][1]:.1f}" + (
                  f" | wave tau {row['tau_wave']:.1f}±{row['tau_wave_error']:.1f} gain {row['gain_wave']:.2f} "
                  f"<wave> {row['mean_wave']:.2f}±{row['mean_wave_error']:.2f}" if "tau_wave" in row else ""),
              flush=True)
    return group


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="a .tmace file (#794 used MACE-OMAT-0 medium)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", help="default fp64, or the saved precision when retiming")
    parser.add_argument("--repeats", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--k", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--batch-chains", action="store_true",
                        help="sample the chains together and time both single walkers and batches of --chains")
    parser.add_argument("--max-rhat", type=float,
                        help="withhold rates if any split R-hat exceeds this bound or any diagnostic is missing")
    parser.add_argument("--region-radii", nargs="+", type=float,
                        help="also compare a single pair per region with fitted regional blocks at these radii in A")
    parser.add_argument("--region-gaps", nargs="+", type=float, default=[],
                        help="also try these minimum gaps between sphere surfaces in A, grouping overlapping reaches")
    parser.add_argument("--region-eval", choices=("full", "sums", "both"), default="full",
                        help="use full site energies, CPU stored message sums, or both")
    parser.add_argument("--global-interval", type=int, default=10,
                        help="use a whole-cell proposal every N regional blocks")
    parser.add_argument("--cache", type=int, default=0,
                        help="also time storing this many previously visited occupations at the same sites")
    parser.add_argument("--attempts", type=int, default=16000, help="serial attempts per chain")
    parser.add_argument("--blocks", type=int, default=4000, help="surrogate blocks per chain")
    parser.add_argument("--samples", type=int, default=64, help="pilot energies for the surrogate fit")
    parser.add_argument("--equilibrate", type=int, default=0,
                        help="serial attempts from one random occupation; every chain then starts from the result "
                             "(default 0: each chain from its own random occupation)")
    parser.add_argument("--independent", action="store_true",
                        help="with --equilibrate: equilibrate every chain from its own random occupation, and start "
                             "each method's chain c from configuration c")
    parser.add_argument("--burn", type=float, default=0.25, help="fraction of each chain discarded")
    parser.add_argument("--timing", type=int, default=10000,
                        help="attempts (serial) or blocks (surrogate) of each speed measurement, after a warm-up")
    parser.add_argument("--retime", help="a previous --output: measure the speeds again for its rows and recompute "
                                         "effective samples per second, keeping its chain statistics")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if (min(args.chains, args.attempts, args.blocks, args.timing, args.samples, *args.repeats, *args.k) <= 0
            or args.equilibrate < 0 or args.cache < 0 or not 0 <= args.burn < 1):
        parser.error("use positive sizes, nonnegative equilibration and a burn fraction in [0, 1)")
    if not args.retime and any(n - int(n * args.burn) < 4 for n in (args.attempts, args.blocks)):
        parser.error("keep at least four samples per chain for the split diagnostics")

    if args.region_radii:
        if args.retime:
            parser.error("--retime reuses the saved regional settings")
        if len(set(args.region_radii)) != len(args.region_radii) or not all(0 < r < np.inf for r in args.region_radii):
            parser.error("region radii must be distinct, positive and finite")
        if len(set(args.region_gaps)) != len(args.region_gaps) or not all(0 <= g < np.inf for g in args.region_gaps):
            parser.error("region gaps must be distinct, nonnegative and finite")
        if args.region_eval != "full" and args.device != "cpu":
            parser.error("stored regional sums require --device cpu")
        if not 2 <= args.global_interval <= args.blocks:
            parser.error("include local and whole-cell proposals in the sampled blocks")
        if args.timing % args.global_interval:
            parser.error("use a whole number of regional periods in --timing")
    elif args.region_eval != "full" or args.global_interval != 10 or args.region_gaps:
        parser.error("supply --region-radii for regional settings")

    import torch
    import turbomace
    from turbomace.md import SurrogateSwapMonteCarlo

    from bench.suite import _file_hash

    source = Path(args.model)
    if args.output and Path(args.output).exists() and source.is_file() and source.samefile(args.output):
        parser.error("choose a different output file from the model")
    digest = _file_hash(source) if source.is_file() else None
    rows, timing_starts = [], {}
    if args.retime:
        with open(args.retime) as f:
            saved = json.load(f)
            old = saved["rows"]
            meta = saved.get("meta", {})
            timing_starts = meta.get("timing_starts", {})
        if meta.get("model_sha256") and meta["model_sha256"] != digest:
            parser.error("cannot reuse chain statistics from a different model")
        if args.precision is not None and meta.get("precision", args.precision) != args.precision:
            parser.error("retime with the original precision")
        args.precision = args.precision or meta.get("precision")
        if args.max_rhat is None:
            args.max_rhat = meta.get("options", {}).get("max_rhat")
        for row in old:
            if row.get("method") in ("region pairs", "region fit"):
                if row["local"] and args.device != "cpu":
                    parser.error("stored regional sums require --device cpu")
                if not meta.get("precision") or not meta.get("model_sha256"):
                    parser.error("regional timings require the original model hash and precision")
                starts = timing_starts.get(str(row["atoms"]), [])
                if not starts or len(starts) != row.get("chains"):
                    parser.error("regional timings require the saved occupation for each chain")
                if row["method"] == "region fit" and not row.get("fit_samples"):
                    parser.error("regional timings require the original pilot sample count")
                if row.get("global_interval", 0) < 2 or args.timing % row["global_interval"]:
                    parser.error("use a whole number of saved regional periods in --timing")
        args.repeats = sorted({round((r["atoms"] / 4) ** (1 / 3)) for r in old})
        args.k = sorted({r["k"] for r in old if r["method"] == "surrogate"})
    if args.max_rhat is not None and not 1 <= args.max_rhat < np.inf:
        parser.error("--max-rhat must be finite and at least one")
    args.precision = args.precision or "fp64"
    model = turbomace.load(args.model, device=args.device, precision=args.precision)
    for repeat in args.repeats:
        at = structure(repeat)
        counter = observer(at)
        mc = SurrogateSwapMonteCarlo(model)
        samples = args.samples
        if args.retime:
            pilot = {r["fit_samples"] for r in old if r["atoms"] == len(at) and r.get("fit_samples")}
            if len(pilot) > 1:
                parser.error("cannot reuse chains from different pilots at one size")
            samples = next(iter(pilot), samples)
        fit = mc.fit(at, samples=samples)
        print(f"{len(at)} atoms: surrogate fit {fit.seconds:.2f} s on {fit.samples} pilot energies, rmse "
              f"{1e3 * fit.rmse / len(at):.3f} meV/atom", flush=True)
        if args.retime:
            group = [dict(r) for r in old if r["atoms"] == len(at)]
            numbers = timing_starts.get(str(len(at)))
            timing_at = at if numbers is None else _restore_starts(at, numbers)
            if args.cache:
                widths = {r.get("walkers", 1) for r in group if r["method"] == "cached"}
                group.extend(dict(r, method="cached") for r in list(group)
                             if r["method"] == "serial" and r.get("walkers", 1) not in widths)
            pairs = _single_pair_control(at) if any(r["method"] == "region pairs" for r in group) else None
            for row in group:
                if row["method"] in ("region pairs", "region fit"):
                    region = {key: row[key] for key in ("region_radius", "global_interval", "local")}
                    region["region_gap"] = row.get("region_gap")
                    surrogate, cost = pairs if row["method"] == "region pairs" else (fit.surrogate, fit.seconds)
                    row["seconds_per_block"] = seconds_per_block(mc, timing_at, row["k"], surrogate, row["temperature"],
                                                                 args.timing, row["walkers"], region=region)
                    row["fit_seconds"] = cost
                elif row["method"] == "cached":
                    row.update(time_cache(model, timing_at, row["temperature"], args.timing, row.get("walkers", 1),
                                          args.cache or row["cache_capacity"]))
                elif row["method"] == "surrogate":
                    row["seconds_per_block"] = seconds_per_block(mc, timing_at, row["k"], fit.surrogate, row["temperature"],
                                                                 args.timing, row.get("walkers", 1))
                    row.update(fit_seconds=fit.seconds, fit_rmse=fit.rmse, fit_samples=fit.samples)
                else:
                    row["seconds_per_block"] = seconds_per_attempt(model, timing_at, row["temperature"], args.timing,
                                                                   walkers=row.get("walkers", 1), **SERIAL[row["method"]])
                row["timing"] = args.timing
            rows += _finish(group, len(at), args.max_rhat)
            continue
        common, equilibrate_s = None, 0.0
        if args.equilibrate:
            common = []
            for c in range(args.chains if args.independent else 1):
                start = at.copy()
                start.numbers = np.random.default_rng([c, 99]).permutation(at.numbers)
                mc.seed = 99 + c
                t0 = time.perf_counter()
                eq = mc.run(start, temperature=args.temperature, blocks=args.equilibrate, steps=1, surrogate=Zero(),
                            observe=counter)
                equilibrate_s += time.perf_counter() - t0
                common.append(eq.atoms)
                obs = np.asarray(eq.observations, dtype=float)
                if len(obs) < 2:
                    continue
                tenth = max(1, len(obs) // 10)
                print(f"{len(at)} atoms: start {c} equilibrated by {args.equilibrate} serial attempts; unlike count "
                      f"{obs[0, 0]:.0f} -> mean of last tenth {obs[-tenth:, 0].mean():.1f} (second-last tenth "
                      f"{obs[-2 * tenth:-tenth, 0].mean():.1f}); long wave {obs[0, 1]:.2f} -> "
                      f"{obs[-tenth:, 1].mean():.2f} ({obs[-2 * tenth:-tenth, 1].mean():.2f})", flush=True)
            common = common if args.independent else common[0]
        timing_at = _chain_starts(at, args.chains, common)
        timing_starts[str(len(at))] = [start.numbers.tolist() for start in timing_at]
        chain_kw = dict(common=common, burn_fraction=args.burn, batched=args.batch_chains)
        serial = chains_of(mc, at, 1, Zero(), args.temperature, args.attempts, args.chains, counter, **chain_kw)
        base = dict(atoms=len(at), temperature=args.temperature, chains=args.chains,
                    start=("random" if common is None else "equilibrated, independent" if args.independent
                           else "equilibrated"), equilibrate_attempts=args.equilibrate,
                    equilibrate_seconds=equilibrate_s)
        group = []
        widths = [1, args.chains] if args.batch_chains and args.chains > 1 else [1]
        for walkers in widths:
            for name, kw in SERIAL.items():
                sec = seconds_per_attempt(model, timing_at, args.temperature, args.timing, walkers=walkers, **kw)
                group.append(dict(base, method=name, k=1, seconds_per_block=sec, **serial, fit_seconds=0.0,
                                  walkers=walkers, timing=args.timing))
            if args.cache:
                timing = time_cache(model, timing_at, args.temperature, args.timing, walkers, args.cache)
                group.append(dict(base, method="cached", k=1, **timing, **serial, fit_seconds=0.,
                                  walkers=walkers, timing=args.timing))
        for k in args.k:
            stats = chains_of(mc, at, k, fit.surrogate, args.temperature, args.blocks, args.chains, counter, **chain_kw)
            for walkers in widths:
                sec = seconds_per_block(mc, timing_at, k, fit.surrogate, args.temperature, args.timing, walkers)
                group.append(dict(base, method="surrogate", k=k, seconds_per_block=sec, **stats, fit_seconds=fit.seconds,
                                  fit_rmse=fit.rmse, fit_samples=fit.samples, walkers=walkers, timing=args.timing))
        group.extend(_regional_rows(args, base, mc, at, timing_at, common, counter, fit))
        rows += _finish(group, len(at), args.max_rhat)
    meta = dict(model=args.model, model_sha256=digest, device=args.device, precision=args.precision, host=platform.node(),
                timing=args.timing, retimed_from=args.retime, options=vars(args), timing_starts=timing_starts,
                torch=torch.__version__, gpu=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else
                platform.processor())
    if args.output:
        with open(args.output, "w") as f:
            clean = [{k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in row.items()}
                     for row in rows]
            json.dump(dict(meta=meta, rows=clean), f, indent=1, allow_nan=False)
    return rows


if __name__ == "__main__":
    main()
