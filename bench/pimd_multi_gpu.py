"""Path-integral walkers or shared bead forces on one CUDA device against a ``MultiGPU`` pool: throughput, scaling and memory.

Use ``--split-beads`` to measure one ring on several devices (default: 32 beads of 64, 128 and 256 waters).
With ``--walkers 4 --exchange-interval 10``, share the force calculations of one exchange ladder.

Every case runs ``W`` water walkers (``P`` beads each, liquid density, ``bench.pimd.water_box`` with
another seed per walker, keeping boxes whose walkers survive a warm-up) for the same number of steps, first all on
the first GPU and then split over the pool's devices by bead-atom count. Each timing is the best of ``--repeat``
runs after warming up the same walkers on each layout. Compare each pooled run with the fastest single-device run
outside the timed section. Use the same structure IDs and noise streams. Check final beads, logged kinetic and
potential energies and exchanges, as differences in rounding can affect an exchange decision.

Reported per case: wall time per step, walker-steps and bead-atom-steps per second, the speed-up of the pool over one
device, the parallel efficiency (speed-up / devices), each device's torch allocator peak and engine buffers, and
the GPU-hours per nanosecond of all walkers. With independent walkers the statistical error of an average over
walkers falls as ``1 / sqrt(W)``, so for a matched error the wall time scales as ``1 / speed-up`` and the GPU-hours
as ``1 / efficiency``.

    python -m bench.pimd_multi_gpu --model ~/.cache/mace/MACE-OFF23_small.tmace --precision fp32 \\
        --molecules 64 --beads 32 --walkers 2 4 8 --steps 100 --output bench/results/pimd-multi-gpu.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np


def _sync_all(devices):
    import torch

    for d in devices:
        torch.cuda.synchronize(d)


def _engine_bytes(model):
    from bench.pimd import engine_device_bytes

    return engine_device_bytes(model)


def _release(model):
    # Drop the previous case's arena before sizing the next batch or shard.
    if getattr(model, "is_cuda", False):
        import torch

        with torch.cuda.device(model.device):
            model.engine.release_workspace()
            torch.cuda.empty_cache()


def usable_boxes(model, n_mol, count, kw, steps):
    """``count`` water boxes from consecutive seeds whose walkers survive ``steps`` warm-up steps with the case's
    settings ``kw``. The random orientations on a grid can put atoms of two molecules very close
    (``water_box(32, seed=4)`` has a 0.67 A contact); at many beads such a walker runs away within ten steps and is
    dropped, which would change the timed work."""
    from bench.pimd import water_box
    from turbomace.pimd import pimd

    boxes, seed = [None] * count, 0
    pending = list(range(count))
    while pending:
        if seed > 4 * count + 8:
            raise RuntimeError(f"fewer than {count} usable {n_mol}-molecule water boxes")
        trial = [water_box(n_mol, seed=seed + k) for k in range(len(pending))]
        seed += len(trial)
        # The random stream is keyed by walker ID. Replacing one bad box must not renumber the others.
        runs = pimd(trial, model, steps=steps, **dict(kw, structure_ids=pending))
        for i, box, run in zip(pending, trial, runs, strict=True):
            if not run.failed and run.steps == steps:
                boxes[i] = box
        pending = [i for i in pending if boxes[i] is None]
    return boxes


def _check_layout(split_beads, exchange_interval, walkers, beads, steps):
    if exchange_interval and not (split_beads and walkers >= 2 and 0 < exchange_interval <= steps):
        raise ValueError("one exchange ladder needs --split-beads, at least two walkers and an interval within --steps")
    if split_beads and beads < 2:
        raise ValueError("sharing a ring needs at least two beads")


def _check_run(results, walkers, count, exchange_interval):
    ids = [r.structure_id for r in results]
    bad = [r.structure_id for r in results if r.failed or r.steps != count]
    if ids != list(range(walkers)) or bad:
        raise RuntimeError(f"incomplete PIMD batch at step {count}, got IDs {ids}, failed walkers {bad}")
    for r in results:
        if not (len(r.log) and r.log["step"][-1] == count and np.isfinite(r.beads).all()
                and np.isfinite(r.log["kinetic_cv"]).all() and np.isfinite(r.log["potential"]).all()):
            raise RuntimeError(f"incomplete or non-finite samples for walker {r.structure_id}")
    if exchange_interval:
        # Adjacent pairs alternate, starting with (0, 1) at the first attempt.
        rounds = count // exchange_interval
        for i, r in enumerate(results):
            expected = (rounds + 1 - i % 2) // 2 if i < walkers - 1 else 0
            if r.exchanges is None or r.exchanges[0] != expected or not 0 <= r.exchanges[1] <= expected:
                raise RuntimeError(f"invalid exchange counts for walker {i}, expected {expected} attempts")


def _compare(reference, results):
    bead, potential, kinetic, relative = 0., 0., 0., 0.
    for a, b in zip(reference, results, strict=True):
        if a.beads.shape != b.beads.shape or not np.array_equal(a.log["step"], b.log["step"]):
            raise RuntimeError(f"different frames or bead shapes for walker {a.structure_id}")
        bead = max(bead, float(np.max(np.abs(a.beads - b.beads))))
        potential = max(potential, float(np.max(np.abs(a.log["potential"] - b.log["potential"]))))
        ka, kb = a.log["kinetic_cv"], b.log["kinetic_cv"]
        kinetic = max(kinetic, float(np.max(np.abs(ka - kb))))
        scale = abs(float(np.mean(ka)))
        delta = abs(float(np.mean(ka) - np.mean(kb)))
        if not scale and delta:
            raise RuntimeError(f"zero mean kinetic reference for walker {a.structure_id}")
        relative = max(relative, delta / scale if scale else 0.)
    return {"max_bead_error_angstrom": bead, "max_logged_potential_error_ev": potential,
            "max_logged_kinetic_cv_error_ev": kinetic, "kinetic_cv_max_rel_diff": relative,
            "exchange_counts_match": all(a.exchanges == b.exchanges for a, b in zip(reference, results))}


def run_case(single, pool, devices, n_mol, beads, walkers, steps, warmup, repeat, skin,
             *, split_beads=False, exchange_interval=0):
    import torch

    from bench.suite import _array_hash
    from turbomace.pimd import PILE, pimd

    _check_layout(split_beads, exchange_interval, walkers, beads, steps)
    kw = dict(beads=beads, temperature=300.0, timestep=0.25, thermostat=PILE(tau=100.0), skin=skin,
              log_interval=max(1, steps // 4), init="classical")
    boxes = usable_boxes(single, n_mol, walkers, kw, max(warmup, 20))
    kw["structure_ids"] = list(range(walkers))
    structure_hash = _array_hash({f"{i}/{name}": np.asarray(getattr(box, name)) for i, box in enumerate(boxes)
                                  for name in ("numbers", "positions", "cell", "pbc")})

    def timed(model, reference=None):
        def run(count):
            extra = {}
            if exchange_interval:
                from turbomace.pimd import ReplicaExchange

                extra.update(temperature=np.linspace(280., 320., walkers), exchange=ReplicaExchange(exchange_interval))
            return pimd(boxes, model, steps=count, **dict(kw, **extra), split_beads=split_beads and model is pool)

        _check_run(run(warmup), walkers, warmup, exchange_interval)
        for d in devices:
            torch.cuda.reset_peak_memory_stats(d)
        best, fastest = float("inf"), None
        samples = []
        for _ in range(repeat):
            _sync_all(devices)
            t0 = time.perf_counter()
            results = run(steps)
            _sync_all(devices)
            elapsed = time.perf_counter() - t0
            _check_run(results, walkers, steps, exchange_interval)
            if reference is None:
                reference = results
            sample = {"seconds": elapsed, **_compare(reference, results)}
            if exchange_interval:
                sample["exchanges"] = [list(map(int, r.exchanges)) for r in results]
            samples.append(sample)
            if elapsed < best:
                best, fastest = elapsed, results
        peaks = {d: int(torch.cuda.max_memory_allocated(d)) for d in devices}
        return best, fastest, peaks, samples

    t1, fastest, p1, singles = timed(single)
    single_bytes = _engine_bytes(single)
    _release(single)
    tn, _, pn, shared = timed(pool, fastest)
    pool_bytes = {m.device: _engine_bytes(m) for m in pool.models}
    for m in pool.models:
        _release(m)
    atoms = len(boxes[0])
    ns = steps * kw["timestep"] * 1e-6  # ns of every walker in one timed run
    speedup = t1 / tn
    work = beads if split_beads else walkers
    shares = [work // len(devices) + int(d < work % len(devices)) for d in range(len(devices))]
    metrics = ("max_bead_error_angstrom", "max_logged_potential_error_ev",
               "max_logged_kinetic_cv_error_ev", "kinetic_cv_max_rel_diff")
    return {
        "molecules": n_mol, "atoms": atoms, "beads": beads, "walkers": walkers, "steps": steps,
        "warmup": warmup, "skin": skin, "structure_sha256": structure_hash,
        "split_beads": split_beads, "exchange_interval": exchange_interval,
        "beads_per_device": shares if split_beads else None,
        "walkers_per_device": None if split_beads else shares,
        "scheduled_devices": min(work, len(devices)),
        **{key: max(row[key] for row in shared) for key in metrics},
        "exchange_counts_match": all(row["exchange_counts_match"] for row in singles + shared),
        "one_device": {"samples": singles, "ms_per_step": 1e3 * t1 / steps, "walker_steps_per_s": walkers * steps / t1,
                       "bead_atom_steps_per_s": walkers * beads * atoms * steps / t1,
                       "gpu_hours_per_walker_ns": t1 / 3600 / (walkers * ns),
                       "peak_torch_bytes": p1[devices[0]], "engine_device_bytes": single_bytes},
        "pool": {"devices": len(devices), "samples": shared, "ms_per_step": 1e3 * tn / steps,
                 "walker_steps_per_s": walkers * steps / tn,
                 "bead_atom_steps_per_s": walkers * beads * atoms * steps / tn,
                 "gpu_hours_per_walker_ns": len(devices) * tn / 3600 / (walkers * ns),
                 "peak_torch_bytes": pn,
                 "engine_device_bytes": pool_bytes},
        "speedup": speedup, "efficiency": speedup / len(devices),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp64"])
    p.add_argument("--devices", nargs="+", help="pool devices (default: every visible CUDA device)")
    p.add_argument("--molecules", type=int, nargs="+")
    p.add_argument("--split-beads", action="store_true", help="share each ring across the pool")
    p.add_argument("--exchange-interval", type=int, default=0, help="steps between exchanges of one ladder")
    p.add_argument("--beads", type=int, nargs="+", default=[32])
    p.add_argument("--walkers", type=int, nargs="+")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--skin", type=float, default=0.5)
    p.add_argument("--output")
    args = p.parse_args(argv)
    args.molecules = args.molecules or ([64, 128, 256] if args.split_beads else [64])
    args.walkers = args.walkers or ([1] if args.split_beads else [2, 4, 8])
    if min(args.steps, args.repeat, args.warmup, *args.molecules, *args.beads, *args.walkers) < 1:
        p.error("steps, repeats, warmup and all sizes must be positive")
    try:
        _check_layout(args.split_beads, args.exchange_interval, min(args.walkers), min(args.beads), args.steps)
    except ValueError as e:
        p.error(str(e))
    if not np.isfinite(args.skin) or args.skin < 0:
        p.error("skin must be finite and non-negative")

    import torch

    from bench.suite import _file_hash, _peak_rss_bytes
    from turbomace.multi_gpu import MultiGPU

    visible = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    devices = args.devices or visible
    if len(devices) < 2:
        sys.exit(f"needs at least two CUDA devices, found {devices}")
    if len(set(devices)) != len(devices) or not set(devices).issubset(visible):
        p.error(f"choose distinct visible CUDA devices from {visible}")
    model_sha = _file_hash(args.model)
    pool = MultiGPU.load(args.model, devices=devices, precision=args.precision)
    single = pool.models[0]
    cases = []
    for n_mol in args.molecules:
        for beads in args.beads:
            for walkers in args.walkers:
                case = run_case(single, pool, devices, n_mol, beads, walkers, args.steps, args.warmup,
                                args.repeat, args.skin, split_beads=args.split_beads,
                                exchange_interval=args.exchange_interval)
                cases.append(case)
                print(f"{n_mol} H2O x {beads} beads x {walkers} walkers: "
                      f"1 GPU {case['one_device']['ms_per_step']:.2f} ms/step, "
                      f"{len(devices)} GPUs {case['pool']['ms_per_step']:.2f} ms/step, "
                      f"speed-up {case['speedup']:.2f} (efficiency {case['efficiency']:.2f}), "
                      f"max |dK_cv|/K_cv {case['kinetic_cv_max_rel_diff']:.1e}, "
                      f"max bead error {case['max_bead_error_angstrom']:.2e} A, "
                      f"scheduled {case['scheduled_devices']}/{len(devices)}", flush=True)
                if not case["exchange_counts_match"]:
                    print("WARNING: exchange counts differ across runs", file=sys.stderr)
    report = {"benchmark": "pimd_multi_gpu", "model": args.model, "precision": args.precision,
              "devices": [torch.cuda.get_device_name(d) for d in devices], "host": platform.node(),
              "device_ids": devices, "model_sha256": model_sha, "process_peak_rss_bytes": _peak_rss_bytes(),
              "device_uuids": [str(getattr(torch.cuda.get_device_properties(d), "uuid", "")) for d in devices],
              "torch": torch.__version__, "cases": cases}
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
