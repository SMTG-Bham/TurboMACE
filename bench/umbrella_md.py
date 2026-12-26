"""Benchmark independent classical umbrella windows (#962)."""

import argparse
import gc
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch
from ase.build import bulk, molecule

from bench.suite import _peak_rss_bytes

from turbomace import load
from turbomace.cv import Distance
from turbomace.md import MD, NVT, Langevin, NativeBias, Restraint


def run(md, atoms, n, steps, packed, cuda, windows=None):
    if windows is None:
        centres = np.linspace(2.32, 2.38, n)
        springs = np.linspace(1.5, 2.5, n)
    else:
        centres, springs = windows
    ids = list(range(n))
    groups = [ids] if packed else [[i] for i in ids]
    stats, results = [], []
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for group in groups:
        c, k = (centres, springs) if packed else (centres[group[0]], springs[group[0]])
        bias = NativeBias(Restraint(Distance(0, 1, mic=bool(atoms.pbc.any())), c, k))
        runs, stat = md.run(
            [atoms] * len(group), structure_ids=group, bias=bias, temperature=300.,
            steps=steps, return_stats=True,
        )
        results.extend(runs)
        stats.append(stat)
    if cuda:
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    if len(results) != n or any(r.failed or r.steps != steps for r in results):
        raise RuntimeError("Incomplete window")
    peak = _peak_rss_bytes()
    return dict(seconds=seconds, ms_per_window=1e3 * seconds / n,
                windows_per_s=n / seconds, atom_steps_per_s=n * len(atoms) * steps / seconds,
                syncs=sum(s.host_syncs for s in stats),
                chunks=sum(s.graph_chunks for s in stats), batches=sum(s.batches for s in stats),
                rss_mib=peak / 2**20 if peak is not None else None,
                torch_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0), results


def _sample_metrics(samples, centres, springs, seconds):
    """Measure overlap, distance autocorrelation and agreement of two estimators."""
    from turbomace.pimd.analysis import free_energy_profile, harmonic_bias
    from turbomace.pimd.statistics import statistical_inefficiency

    edges = np.linspace(centres[0] - .04, centres[-1] + .04, 41)
    bias = harmonic_bias(centres, springs)
    mbar, wham = (free_energy_profile(samples, bias, 300., bins=edges, method=m) for m in ("mbar", "wham"))
    adjacent = np.minimum(np.diag(mbar.overlap, 1), np.diag(mbar.overlap, -1))
    lengths = np.array(list(map(len, samples)))
    effective = lengths / mbar.statistical_inefficiency
    # A bond length can oscillate rapidly while its amplitude relaxes slowly.
    g2 = np.array([statistical_inefficiency((x - np.mean(x))**2) for x in samples])
    width_effective = lengths / g2
    core = (mbar.free_energy < .1) & np.isfinite(wham.free_energy)
    if not np.any(core):
        raise RuntimeError("no common bins within 0.1 eV of the profile minimum")
    discrepancy = np.abs(mbar.free_energy[core] - wham.free_energy[core])
    report = dict(overlap=adjacent.tolist(), min_overlap=float(adjacent.min()),
                  inefficiency=mbar.statistical_inefficiency.tolist(),
                  distance_ess=effective.tolist(), distance_ess_per_s=float(effective.sum() / seconds),
                  variance_ess=width_effective.tolist(), variance_ess_per_s=float(width_effective.sum() / seconds),
                  retained=mbar.samples.tolist(), core_bins=int(core.sum()),
                  max_mbar_wham_mev=float(1000 * discrepancy.max()),
                  grid=mbar.grid.tolist(), pmf_ev=[float(x) if np.isfinite(x) else None for x in mbar.free_energy])
    return report, mbar.free_energy


def molecular_profile(model, atoms, n, steps, seeds, cuda):
    """Validate a short packed prefix, then sample independently seeded full profiles."""
    if n < 2 or steps < 20 or steps % 4:
        raise ValueError("use at least two windows and a multiple of four steps >= 20")
    centres = atoms.get_distance(0, 1) + np.linspace(-.13, .13, n)
    springs = np.full(n, 30.)
    windows = (centres, springs)
    prefix = min(240, steps)
    curves = []
    for i, seed in enumerate(seeds):
        md = MD(model, ensemble=NVT(Langevin(.02)), noise="hash", seed=seed, timestep=.5, log_interval=4, skin=1.)
        if not i:
            run(md, atoms, n, 8, True, cuda, windows)
            separate, a = run(md, atoms, n, prefix, False, cuda, windows)
            packed, b = run(md, atoms, n, prefix, True, cuda, windows)
            errors = {}
            for field in ("bias", "cv"):
                errors[field] = float(max(np.max(np.abs(x.log[field] - y.log[field]))
                                          for x, y in zip(a, b, strict=True)))
                if not errors[field] < 1e-9:
                    raise RuntimeError(f"packed {field} mismatch {errors[field]}")
            yield dict(n=n, prefix_steps=prefix, max_difference=errors, centres=centres.tolist(),
                       prefix_speedup=separate["seconds"] / packed["seconds"])
        metrics, runs = run(md, atoms, n, steps, True, cuda, windows)
        samples = [r.log["cv"][r.log["step"] > steps // 5] for r in runs]
        report, curve = _sample_metrics(samples, centres, springs, metrics["seconds"])
        curves.append(curve)
        yield dict(n=n, seed=seed, **report, **metrics)
    if len(curves) > 1:
        # Each curve uses the same distance bins, with its own minimum set to zero.
        core = np.all(np.array(curves) < .1, axis=0)
        if not np.any(core):
            raise RuntimeError("independent profiles have no common populated core")
        rms = [float(1e3 * np.sqrt(np.mean((x[core] - curves[0][core])**2))) for x in curves[1:]]
        yield dict(n=n, common_bins=int(core.sum()), rms_from_first_mev=rms)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--memory-check", action="store_true", help="sample CUDA allocations after collection")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeat-cell", type=int, default=1, help="cubic Si cells per side")
    parser.add_argument("--molecule", choices=["H2O", "CO2"], help="measure distance-profile overlap and sampling")
    parser.add_argument("--windows", type=int, nargs="+", help="default 1 8 32 for Si, 8 for molecular profiles")
    parser.add_argument("--steps", type=int, help="default 64 for Si, 2000 for molecular profiles")
    parser.add_argument("--repeats", type=int, help="default 3 for Si, 2 independent seeds for profiles")
    args = parser.parse_args(argv)
    if args.windows is None:
        args.windows = [8] if args.molecule else [1, 8, 32]
    if args.steps is None:
        args.steps = 2000 if args.molecule else 64
    if args.repeats is None:
        args.repeats = 2 if args.molecule else 3
    if min(args.repeat_cell, args.steps, args.repeats, *args.windows) < 1:
        parser.error("repeat-cell, windows, steps and repeats must be positive")
    cuda = args.device == "cuda"
    if args.molecule and (args.repeat_cell != 1 or args.memory_check):
        parser.error("--repeat-cell and --memory-check only apply to the silicon benchmark")
    if args.molecule and (min(args.windows) < 2 or args.steps < 20 or args.steps % 4):
        parser.error("molecular profiles need at least two windows and a multiple of four steps >= 20")
    atoms = molecule(args.molecule) if args.molecule else bulk("Si", "diamond", a=5.43, cubic=True).repeat(
        (args.repeat_cell,) * 3)
    model = load(args.model, device=args.device, precision="fp64", elements=sorted(set(map(int, atoms.numbers))))
    print(json.dumps(dict(device=torch.cuda.get_device_name() if cuda else "cpu",
                          torch=torch.__version__, threads=torch.get_num_threads(),
                          steps=args.steps, repeats=args.repeats, atoms=len(atoms), molecule=args.molecule)))
    if args.molecule:
        seeds = [962 + 64 * i for i in range(args.repeats)]
        for n in args.windows:
            for row in molecular_profile(model, atoms, n, args.steps, seeds, cuda):
                print(json.dumps(row, allow_nan=False), flush=True)
        return
    md = MD(model, ensemble=NVT(Langevin(0.02)), noise="hash", seed=962,
            timestep=0.5, log_interval=8, skin=1.0)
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
