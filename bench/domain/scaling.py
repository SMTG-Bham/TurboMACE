"""Summarise a matched strong or weak scaling series from domain MD records.

Select one experiment by tag. Use separate inputs for different machines and builds.
The single-GPU measurement is always the reference for throughput per GPU.
"""
import argparse
from collections import defaultdict
from fnmatch import fnmatchcase
import json
import math
import os
from pathlib import Path
from statistics import median

from bench.domain import check_energies as ce


def protocol(args, torch, core, device):
    """Collect rank-zero provenance outside the measurement interval."""
    from bench.suite import _file_hash

    switches = ("TM_HALO_OVERLAP", "TM_HALO_TIME", "HX_OVERLAP_FROM", "TM_GRAPH", "TM_JIT", "TM_TILE_HOST",
                "TM_FUSE", "TM_REGEN_EDGES", "TM_CONV_GHBUF", "TM_PROFILE", "OMP_NUM_THREADS",
                "NCCL_ALGO", "NCCL_PROTO", "NCCL_P2P_DISABLE", "NCCL_IB_DISABLE")
    return dict(model_sha256=_file_hash(args.model), extension_sha256=_file_hash(core.__file__),
                gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda,
                backend=torch.distributed.get_backend(), timer="max rank", precision="fp32",
                overrides=args.set, tile_rows=args.tile_rows,
                settings={key: os.environ[key] for key in switches if key in os.environ})


def _positive(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"expected a finite, positive {label}")
    return value


def _same(values, label):
    first, *others = values
    if any(value != first for value in others):
        raise ValueError(f"mixed {label} in the selected series")
    return first


def summarise(sources, tag, gpus, repeats, weak_atoms=None, target=None, jobs=()):
    """Check every repeat and report medians. Weak scaling checks energies within each cell size."""
    if 1 not in gpus or len(gpus) < 2 or repeats < 1:
        raise ValueError("need one GPU, a larger GPU count and at least one repeat")
    if weak_atoms is not None:
        _positive(weak_atoms, "target atom count per GPU")
    if target is not None:
        _positive(target, "efficiency target in percent")
    by_gpu = defaultdict(list)
    traces, seen = [], set()
    for data, where in ce.records(sources):
        if not fnmatchcase(data.get("tag", ""), tag) or data.get("gpus") not in gpus:
            continue
        if jobs and str(data.get("job")) not in jobs:
            continue
        trace = ce.energy_run(data, where)
        count = trace["gpus"]
        if data.get("prof") is not False:
            raise ValueError(f"{where} needs unprofiled timing")
        steps = data.get("steps")
        if (type(steps) is not int or steps <= 0 or steps % 10 or len(trace["energy"]) != steps // 10 + 1
                or any(step != i * 10 for i, step in enumerate(trace["energy"], 1))):
            raise ValueError(f"{where} needs all energy samples from step 10 to the last timed step")
        reps, nodes, grid = data.get("reps"), data.get("nodes"), data.get("grid")
        if type(reps) is not int or trace["atoms"] != 5 * reps ** 3:
            raise ValueError(f"{where} needs the SrTiO3 atom count for its cell size")
        if (type(nodes) is not int or not 1 <= nodes <= count or not isinstance(grid, list) or len(grid) != 3
                or any(type(d) is not int or d <= 0 for d in grid) or math.prod(grid) != count):
            raise ValueError(f"{where} has inconsistent node count or domain grid")
        rate = _positive(data.get("atom_steps_per_s"), "atom-steps/s")
        ms = _positive(data.get("ms_per_step"), "step time")
        # dd.py rounds throughput to 1 atom-step/s and time to 0.01 ms.
        if abs(rate * ms - 1000 * trace["atoms"]) > 0.5 * ms + 0.005 * rate + 0.003:
            raise ValueError(f"{where} has inconsistent throughput and step time")
        if not data.get("engine", {}).get("mode"):
            raise ValueError(f"{where} needs the requested engine mode")
        key = (where, count, trace["tag"], data.get("job"))
        if key in seen:
            raise ValueError(f"{where} repeats a run label at {count} GPUs")
        seen.add(key)
        traces.append(trace)
        by_gpu[count].append((data, where))

    for count in gpus:
        if len(by_gpu[count]) < repeats:
            raise ValueError(f"{count} GPU(s) have {len(by_gpu[count])} runs, need {repeats}")
    runs = [d for rows in by_gpu.values() for d, _ in rows]
    steps = _same((d["steps"] for d in runs), "timed step counts")
    mode = _same((d["engine"]["mode"] for d in runs), "engine modes")
    protocol = _same((d.get("protocol") for d in runs), "run protocols")
    errors = ce.check(traces)
    if protocol is not None:
        if (not isinstance(protocol, dict) or protocol.get("backend") not in ("nccl", "gloo")
                or not all(protocol.get(k) for k in ("model_sha256", "extension_sha256", "gpu", "timer", "precision"))):
            raise ValueError("incomplete timing protocol")
    reference = by_gpu[1][0][0]["atoms"]
    rows = []
    for count in sorted(gpus):
        samples, names = zip(*by_gpu[count])
        atoms = _same((d["atoms"] for d in samples), "cell sizes at one GPU count")
        if weak_atoms is not None:
            # Older runs round the side up or down depending on the
            # allocation. Accept only the two integers framing the target.
            side = samples[0]["reps"]
            if not 5 * (side - 1)**3 < count * weak_atoms < 5 * (side + 1)**3:
                raise ValueError("weak scaling needs a cubic repeat bracketing the requested atoms per GPU")
        elif atoms != reference:
            raise ValueError("strong scaling needs a fixed cell size")
        error, worst = errors[atoms]["gpus"][count]
        if error > ce.DEFAULT_TOL:
            raise ValueError(f"{worst['source']} exceeds the energy limit at {count} GPU(s), {error:.3g} eV/atom")
        rates = [d["atom_steps_per_s"] for d in samples]
        per_gpu = median(rates) / count
        if count == 1:
            baseline = per_gpu
        paired = (count != 1 and weak_atoms is None) or len(samples) > 1
        peaks = {name: max(d[name] for d in samples) if all(d.get(name) is not None for d in samples) else None
                 for name in ("peak_rss_bytes_max", "peak_torch_gib_max", "device_used_gib_max", "owned_max", "ghosts_max")}
        rows.append(dict(gpus=count, nodes=_same((d["nodes"] for d in samples), "node counts"),
                         grid=_same((d["grid"] for d in samples), "domain grids"),
                         atoms=atoms, atoms_per_gpu=atoms / count, runs=len(samples), sources=list(names), **peaks,
                         tags=[d["tag"] for d in samples], ms=median(d["ms_per_step"] for d in samples),
                         atom_steps_per_s=median(rates), per_gpu=per_gpu, efficiency_pct=100 * per_gpu / baseline,
                         spread_pct=100 * (max(rates) - min(rates)) / median(rates),
                         max_delta_ev_per_atom=error if paired else None))
    return dict(kind="weak" if weak_atoms else "strong", weak_atoms=weak_atoms, mode=mode, steps=steps,
                protocol=protocol, rows=rows,
                target_pct=target, meets_target=None if target is None else rows[-1]["efficiency_pct"] >= target)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources", nargs="+", help="collect.py records (.jsonl) or DD job logs")
    ap.add_argument("--tag", required=True, help="one series of DD tags, e.g. 'strong170-rep[12]'")
    ap.add_argument("--jobs", nargs="+", help="restrict to these Slurm job IDs")
    ap.add_argument("--gpus", type=ce.counts, default=(1, 2, 4, 8))
    ap.add_argument("--repeats", type=int, default=2, help="minimum repeats at each GPU count")
    ap.add_argument("--weak-atoms", type=int, help="weak scaling at this many atoms per GPU (round cubic repeats up or down)")
    ap.add_argument("--target", type=float, help="minimum efficiency in percent at the largest GPU count")
    ap.add_argument("--output", type=Path, help="also write a JSON report including the selected sources")
    args = ap.parse_args(argv)
    try:
        result = summarise(args.sources, args.tag, args.gpus, args.repeats, args.weak_atoms, args.target, args.jobs)
        if args.output:
            args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError) as exc:
        print("FAIL", exc)
        return 1
    print(result["kind"], result["mode"], result["steps"], "timed steps per run")
    if result["protocol"] is None:
        print("Historical records lack protocol metadata. Check the model, build and hardware independently.")
    print("GPUs nodes   atoms/GPU runs   ms/step   atom-steps/s    per GPU   eff.    spread   max |dE|/atom")
    for r in result["rows"]:
        error = r["max_delta_ev_per_atom"]
        delta = f"{error:.2e}" if error is not None else "unpaired"
        print(f"{r['gpus']:4} {r['nodes']:5} {r['atoms_per_gpu']:11,.0f} {r['runs']:4} {r['ms']:9.2f}"
              f" {r['atom_steps_per_s']:14,.0f} {r['per_gpu']:10,.0f} {r['efficiency_pct']:6.2f}%"
              f" {r['spread_pct']:7.2f}% {delta:>13}")
    if args.target is not None:
        print("PASS" if result["meets_target"] else "FAIL", f"{args.target:g}% target at {max(args.gpus)} GPUs")
    return int(result["meets_target"] is False)


if __name__ == "__main__":
    raise SystemExit(main())
